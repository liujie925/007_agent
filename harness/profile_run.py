#!/usr/bin/env python3
"""Fine-grained profiling wrapper for one benchmark profile.

Collects:
  * engine : prefill TTFT, decode avg ITL / throughput, total_time from the
             benchmark's own phase timers (platform independent)
  * nsys   : Nsight Systems kernel summary, API summary (launch/sync/malloc),
             memory ops (H2D/D2H bytes), GPU busy/idle gaps (NVIDIA)
  * ncu    : Nsight Compute per-kernel DRAM/SM throughput, occupancy, L2 hit
             rate for a bounded number of kernel launches (NVIDIA)
  * vendor : configured vendor sampler command (MetaX / other platforms)

The parsed result is written as JSON to --output and summarized on stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from profilers.adapters import get_profiler, run_capture  # noqa: E402

TOTAL_TIME_RE = re.compile(r"total_time:\s*([0-9]+(?:\.[0-9]+)?)\s*ms")
TTFT_RE = re.compile(r"Prefill TTFT:\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s+Throughput:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s")
ITL_RE = re.compile(r"Decode\s+Avg ITL:\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s+Throughput:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s")
GEN_TOTAL_RE = re.compile(r"Generation completed in\s*([0-9]+(?:\.[0-9]+)?)\s*ms")


def parse_engine_timing(text: str) -> dict:
    out: dict = {"available": False}
    m = TOTAL_TIME_RE.findall(text or "")
    if m:
        out["total_time_ms"] = float(m[-1])
    m = TTFT_RE.findall(text or "")
    if m:
        out["prefill_ttft_ms"] = float(m[-1][0])
        out["prefill_tok_per_s"] = float(m[-1][1])
    m = ITL_RE.findall(text or "")
    if m:
        out["decode_avg_itl_ms"] = float(m[-1][0])
        out["decode_tok_per_s"] = float(m[-1][1])
    m = GEN_TOTAL_RE.findall(text or "")
    if m:
        out["generation_total_ms"] = float(m[-1])
    out["available"] = "total_time_ms" in out
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="nvidia")
    ap.add_argument("--prompt", default="Explain the theory of relativity in simple terms.")
    ap.add_argument("--profile-name", default="default")
    ap.add_argument("--profile-args-json", default="[]")
    ap.add_argument("--output", required=True)
    ap.add_argument("--profile-dir", required=True)
    ap.add_argument("--platform", default="nvidia")
    ap.add_argument("--profiler-config-json", default="{}")
    ap.add_argument("--modes", default="engine,nsys,ncu")
    ap.add_argument("--ncu-launch-count", type=int, default=None)
    ap.add_argument("--ncu-launch-skip", type=int, default=None)
    ap.add_argument("--timeout-s", type=float, default=600.0)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    bench = ws / "examples" / "bench.py"
    if not bench.is_file():
        print(f"bench.py not found: {bench}", file=sys.stderr)
        return 2
    extra = json.loads(args.profile_args_json)
    bench_cmd = [
        sys.executable, str(bench),
        "--model", args.model, "--device", args.device, "--prompt", args.prompt,
        *extra,
    ]

    child_env = os.environ.copy()
    shim_dir = str(HERE / "shims")
    child_env["PYTHONPATH"] = shim_dir + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    out_dir = Path(args.profile_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profiler = get_profiler(args.platform, json.loads(args.profiler_config_json or "{}"))

    result: dict = {
        "profile_name": args.profile_name,
        "profile_args": extra,
        "platform": args.platform,
        "modes": modes,
        "timestamp": time.time(),
        "engine": {"available": False},
        "nsys": {"available": False, "reason": "not requested"},
        "ncu": {"available": False, "reason": "not requested"},
        "vendor": {"available": False, "reason": "not requested"},
    }
    t0 = time.time()
    ok = True

    if "engine" in modes:
        res = run_capture(bench_cmd, ws, child_env, args.timeout_s)
        log_path = out_dir / "engine_bench.log"
        log_path.write_text((res.stdout or "") + ("\n" + res.stderr if res.stderr else ""), encoding="utf-8")
        eng = parse_engine_timing(res.stdout or "")
        eng["returncode"] = res.returncode
        eng["raw_log"] = str(log_path)
        if res.returncode != 0 or not eng.get("available"):
            ok = False
            eng["available"] = False
            eng["stderr_tail"] = ((res.stderr or "") + "\n" + (res.stdout or ""))[-2000:]
        result["engine"] = eng

    # Profiling modes skip the benchmark warm-up so kernel counts/timeline cover only the measured case.
    prof_extra = [a for a in extra if a != "--warmup"]
    prof_bench_cmd = [
        sys.executable, str(bench),
        "--model", args.model, "--device", args.device, "--prompt", args.prompt,
        *prof_extra,
    ]

    if "nsys" in modes:
        if hasattr(profiler, "run_nsys"):
            result["nsys"] = profiler.run_nsys(prof_bench_cmd, ws, child_env, out_dir, timeout_s=args.timeout_s)
        else:
            result["nsys"] = {"available": False, "reason": f"platform {args.platform} has no nsys backend"}

    if "ncu" in modes:
        if hasattr(profiler, "run_ncu"):
            result["ncu"] = profiler.run_ncu(
                prof_bench_cmd, ws, child_env, out_dir, timeout_s=args.timeout_s,
                launch_count=args.ncu_launch_count, launch_skip=args.ncu_launch_skip,
            )
        else:
            result["ncu"] = {"available": False, "reason": f"platform {args.platform} has no ncu backend"}

    if ("vendor" in modes) or hasattr(profiler, "run_vendor"):
        if hasattr(profiler, "run_vendor"):
            result["vendor"] = profiler.run_vendor(prof_bench_cmd, ws, child_env, out_dir, timeout_s=args.timeout_s)

    result["wall_s"] = round(time.time() - t0, 2)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary = {
        "ok": ok,
        "engine": result["engine"] if result["engine"].get("available") else result["engine"].get("stderr_tail", "")[-400:],
        "nsys_available": bool(result["nsys"].get("available")),
        "ncu_available": bool(result["ncu"].get("available")),
        "vendor_available": bool(result["vendor"].get("available")),
        "wall_s": result["wall_s"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
