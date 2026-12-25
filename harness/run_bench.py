#!/usr/bin/env python3
"""Run examples/bench.py for one benchmark profile and emit metrics JSON.

Metrics:
  total_time_ms        - wall time of the generated case (primary, lower is better)
  output_tokens_per_s  - batch * output_len / total_time_ms
  total_tokens_per_s   - batch * (input_len + output_len) / total_time_ms
  peak_gpu_used_mib    - peak device memory used sampled via nvidia-smi (if available)
  peak_host_rss_mib    - peak RSS of the benchmark child process
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

TOTAL_TIME_RE = re.compile(r"total_time:\s*([0-9]+(?:\.[0-9]+)?)\s*ms")


def _arg_value(args: list[str], name: str, default: int) -> int:
    try:
        idx = args.index(name)
    except ValueError:
        return default
    raw = args[idx + 1]
    raw = raw.strip("[]")
    first = raw.split(",")[0].strip()
    try:
        return int(first)
    except ValueError:
        return default


def _parse_gpu_mem_used(text: str, mode: str = "auto") -> list[int]:
    """Extract per-GPU used memory (MiB) from an SMI command's output.

    * table (HT-SMI / Mars / mx-smi): lines containing "865/65536 MiB"
    * csv (nvidia-smi --query-gpu=memory.used ...): one integer per line
    """
    pairs = re.findall(r"(\d+)\s*/\s*(\d+)\s*MiB", text or "")
    if pairs and mode in ("auto", "table"):
        return [int(used) for used, _ in pairs]
    if mode in ("auto", "csv"):
        vals = []
        for line in (text or "").splitlines():
            line = line.strip().replace(",", "")
            if re.fullmatch(r"\d+(?:\.\d+)?", line):
                vals.append(int(float(line)))
        if vals:
            return vals
    return []


def _gpu_smi_candidates() -> list[tuple[list[str], str]]:
    """GPU memory query candidates: (command, parse_mode).

    nvidia-smi supports --query-gpu=memory.used; MetaX/Mars SMIs (mx-smi/ht-smi)
    may reject that flag, so they are invoked plainly and their standard table
    ("used/total MiB") is parsed. Override with env AGENT_GPU_SMI_CMD.
    """
    override = os.environ.get("AGENT_GPU_SMI_CMD", "").strip()
    if override:
        return [(shlex.split(override), "auto")]
    cmds: list[tuple[list[str], str]] = []
    if shutil.which("nvidia-smi"):
        cmds.append((["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], "csv"))
    for tool in ("mx-smi", "ht-smi"):
        if shutil.which(tool):
            cmds.append(([tool], "table"))
    return cmds


def _sample_gpu(stop: threading.Event, out: dict) -> None:
    cmds = _gpu_smi_candidates()
    if not cmds:
        return
    peak = 0
    while not stop.is_set():
        for cmd, mode in cmds:
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
                if r.returncode == 0:
                    vals = _parse_gpu_mem_used(r.stdout, mode)
                    if vals:
                        peak = max(peak, max(vals))
                        break
            except Exception:  # noqa: BLE001
                continue
        stop.wait(0.15)
    out["peak_gpu_used_mib"] = peak if peak > 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="nvidia")
    ap.add_argument("--prompt", default="Explain the theory of relativity in simple terms.")
    ap.add_argument("--profile-name", default="default")
    ap.add_argument("--profile-args-json", default="[]")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    bench = ws / "examples" / "bench.py"
    if not bench.is_file():
        print(f"bench.py not found: {bench}", file=sys.stderr)
        return 2
    extra = json.loads(args.profile_args_json)

    cmd = [
        sys.executable,
        str(bench),
        "--model",
        args.model,
        "--device",
        args.device,
        "--prompt",
        args.prompt,
        *extra,
    ]

    gpu_out: dict = {}
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_gpu, args=(stop, gpu_out), daemon=True)
    sampler.start()
    t0 = time.time()
    child_env = os.environ.copy()
    shim_dir = str(Path(__file__).resolve().parent / "shims")
    child_env["PYTHONPATH"] = shim_dir + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        cmd, cwd=str(ws), capture_output=True, text=True, errors="replace", env=child_env
    )
    wall_s = time.time() - t0
    stop.set()
    sampler.join(timeout=2)
    child_maxrss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    matches = TOTAL_TIME_RE.findall(text)
    if proc.returncode != 0 or not matches:
        tail = "\n".join(text.splitlines()[-40:])
        print(f"bench failed rc={proc.returncode} matches={len(matches)}\n{tail}", file=sys.stderr)
        return 1
    total_time_ms = float(matches[-1])
    input_len = _arg_value(extra, "--input-len", 128)
    output_len = _arg_value(extra, "--output-len", 128)
    batch_size = _arg_value(extra, "--batch-size", 1)
    secs = total_time_ms / 1000.0
    metrics = {
        "profile": args.profile_name,
        "total_time_ms": round(total_time_ms, 3),
        "output_tokens_per_s": round(batch_size * output_len / secs, 2) if secs > 0 else None,
        "total_tokens_per_s": round(batch_size * (input_len + output_len) / secs, 2) if secs > 0 else None,
        "peak_gpu_used_mib": gpu_out.get("peak_gpu_used_mib"),
        "peak_host_rss_mib": round(child_maxrss_kb / 1024.0, 1),
        "wall_s": round(wall_s, 2),
        "input_len": input_len,
        "output_len": output_len,
        "batch_size": batch_size,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
