"""Platform profiling adapters.

Every platform always supports engine-level phase timing (TTFT / decode ITL /
throughput), captured from the benchmark's own timer output.

  * nvidia : Nsight Systems (`nsys`) + Nsight Compute (`ncu`)
  * metax  : vendor sampler command configured via `profiler.vendor_cmd`
             (or $METAX_PROFILE_CMD); falls back to engine timing only
  * generic: engine timing only
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from . import ncu_parser, nsys_parser


def run_capture(cmd: list[str] | str, cwd: str | Path, env: dict | None, timeout: float):
    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})
    shell = isinstance(cmd, str)
    try:
        return subprocess.run(
            cmd,
            cwd=str(cwd),
            env=full_env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            shell=shell,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=-9,
            stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
            stderr=(exc.stderr or "") + f"\n[timeout after {timeout}s]"
            if isinstance(exc.stderr, str)
            else f"[timeout after {timeout}s]",
        )


class NvidiaProfiler:
    name = "nvidia"

    def __init__(self, config: dict | None = None):
        self.cfg = dict(config or {})

    def capabilities(self) -> list[str]:
        return ["engine_timing", "nsys", "ncu"]

    # ------------------------------------------------------------------ nsys
    def run_nsys(self, bench_cmd: list[str], workspace: str | Path, env: dict | None,
                 output_dir: str | Path, timeout_s: float = 600.0) -> dict:
        nsys_bin = str(self.cfg.get("nsys", "nsys"))
        if not shutil.which(nsys_bin):
            return {"available": False, "reason": f"{nsys_bin} not found on PATH"}
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rep_prefix = out_dir / "nsys_profile"
        cmd = [
            nsys_bin, "profile",
            "--trace=cuda", "--sample=none", "--cpuctxsw=none",
            "--force-overwrite=true",
            "-o", str(rep_prefix),
            *bench_cmd,
        ]
        res = run_capture(cmd, workspace, env, timeout_s)
        rep = Path(str(rep_prefix) + ".nsys-rep")
        if not rep.is_file():
            return {
                "available": False,
                "reason": f"nsys produced no report (rc={res.returncode})",
                "stdout_tail": (res.stdout or "")[-1200:],
                "stderr_tail": (res.stderr or "")[-1500:],
            }
        stats_base = out_dir / "stats"
        cmd_stats = [
            nsys_bin, "stats", "--force-export", "true",
            "-r", "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_size_sum",
            "-f", "json", "-o", str(stats_base), str(rep),
        ]
        res_stats = run_capture(cmd_stats, workspace, env, timeout_s)
        sqlite_path = Path(str(rep_prefix) + ".sqlite")
        summary = nsys_parser.summarize_nsys(stats_base, sqlite_path)
        summary.update(
            {
                "available": True,
                "returncode": res.returncode,
                "stats_returncode": res_stats.returncode,
                "bench_stdout_tail": (res.stdout or "")[-1500:],
                "raw": {
                    "nsys_rep": str(rep),
                    "sqlite": str(sqlite_path) if sqlite_path.is_file() else None,
                    "stats_dir": str(out_dir),
                },
            }
        )
        return summary

    # ------------------------------------------------------------------ ncu
    def run_ncu(
        self,
        bench_cmd: list[str],
        workspace: str | Path,
        env: dict | None,
        output_dir: str | Path,
        timeout_s: float = 600.0,
        launch_count: int | None = None,
        launch_skip: int | None = None,
    ) -> dict:
        ncu_bin = str(self.cfg.get("ncu", "ncu"))
        if not shutil.which(ncu_bin):
            return {"available": False, "reason": f"{ncu_bin} not found on PATH"}
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        count = int(launch_count if launch_count is not None else self.cfg.get("ncu_launch_count", 30))
        skip = int(launch_skip if launch_skip is not None else self.cfg.get("ncu_launch_skip", 0))
        metrics = self.cfg.get("ncu_metrics") or ncu_parser.DEFAULT_NCU_METRICS

        def make_cmd(metric_list: list[str]) -> list[str]:
            return [
                ncu_bin, "--csv", "--target-processes", "all",
                "--kernel-name-base", "demangled",
                "--clock-control", "none",
                "--launch-skip", str(skip), "--launch-count", str(count),
                "--metrics", ",".join(metric_list),
                *bench_cmd,
            ]

        res = run_capture(make_cmd(metrics), workspace, env, timeout_s)
        used_metrics = metrics
        if res.returncode != 0:
            # Fallback: some GPUs/drivers reject individual metrics; retry with duration only.
            fallback = ["gpu__time_duration.sum"]
            res2 = run_capture(make_cmd(fallback), workspace, env, timeout_s)
            if res2.returncode == 0:
                res = res2
                used_metrics = fallback
            else:
                return {
                    "available": False,
                    "reason": f"ncu failed rc={res.returncode}",
                    "stderr_tail": ((res.stderr or "") + "\n" + (res.stdout or ""))[-1500:],
                }
        csv_text = res.stdout or ""
        csv_path = out_dir / "ncu_profile.csv"
        csv_path.write_text(csv_text, encoding="utf-8")
        parsed = ncu_parser.parse_ncu_csv(csv_text)
        parsed["available"] = bool(parsed.get("available"))
        parsed["metrics_requested"] = used_metrics
        parsed["raw"] = {"csv": str(csv_path)}
        if res.stderr:
            parsed["stderr_tail"] = res.stderr[-800:]
        return parsed


class MetaxProfiler:
    """MetaX (沐曦 MACA) profiling adapter.

    Engine-level timing is always available. Vendor sampling/timeline tools are
    plugged in through `profiler.vendor_cmd` in configs/platforms/metax.yaml (or
    the METAX_PROFILE_CMD environment variable), a shell command template with
    `{output_dir}` and `{bench_cmd}` placeholders. When unset, only engine
    timing is captured and the profile result explains how to enable the vendor
    tool.
    """

    name = "metax"

    def __init__(self, config: dict | None = None):
        self.cfg = dict(config or {})

    def capabilities(self) -> list[str]:
        return ["engine_timing", "vendor"]

    def run_vendor(self, bench_cmd: list[str], workspace: str | Path, env: dict | None,
                   output_dir: str | Path, timeout_s: float = 600.0) -> dict:
        template = str(self.cfg.get("vendor_cmd") or os.environ.get("METAX_PROFILE_CMD", "")).strip()
        if not template:
            return {
                "available": False,
                "reason": (
                    "MetaX vendor profiler not configured. Set profiler.vendor_cmd in "
                    "configs/platforms/metax.yaml (or $METAX_PROFILE_CMD) to a command template "
                    "using {output_dir} and {bench_cmd}, e.g. the MACA sampler/timeline tool. "
                    "Engine-level phase timing is still collected."
                ),
            }
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_str = " ".join(shlex.quote(c) for c in bench_cmd)
        cmdline = template.replace("{output_dir}", shlex.quote(str(out_dir))).replace("{bench_cmd}", bench_str)
        res = run_capture(cmdline, workspace, env, timeout_s)
        files = [str(p) for p in sorted(out_dir.rglob("*")) if p.is_file()]
        parsed_json = {}
        for p in files:
            if p.endswith(".json"):
                try:
                    parsed_json[p] = __import__("json").load(open(p, encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    pass
        return {
            "available": res.returncode == 0,
            "returncode": res.returncode,
            "command": cmdline,
            "stdout_tail": (res.stdout or "")[-1500:],
            "stderr_tail": (res.stderr or "")[-1000:],
            "raw": {"output_dir": str(out_dir), "files": files},
            "parsed_json_files": list(parsed_json),
        }


def get_profiler(platform: str, config: dict | None = None):
    p = (platform or "").lower()
    if p in ("nvidia", "cuda"):
        return NvidiaProfiler(config)
    if p in ("metax", "maca", "沐曦"):
        return MetaxProfiler(config)
    return MetaxProfiler({})  # generic: engine timing only, no vendor command configured
