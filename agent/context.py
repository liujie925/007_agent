"""Shared agent context and state helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import LlmConfig, TaskConfig
from .llm import LLMClient
from .memory import MemoryStore, RunLogger
from .workspace import Workspace


@dataclass
class AgentContext:
    task: TaskConfig
    llm_cfg: LlmConfig
    project_root: Path
    workspace: Workspace
    memory: MemoryStore
    logger: RunLogger
    state: dict
    llm: LLMClient | None = None
    experiment: Any = None  # ExperimentManager, set by orchestrator


def new_state(run_id: str, task: TaskConfig, ws: Workspace, memory: MemoryStore) -> dict:
    best = memory.load_best() or {}
    baseline = memory.load_baseline() or {}
    branch = best.get("ref") or ws.current_branch()
    return {
        "run_id": run_id,
        "task_name": task.name,
        "status": "running",
        "best_ref": branch,
        "best_commit": best.get("commit", ws.head()),
        "best_submodules": best.get("submodules", ws.submodule_heads()),
        "best_revision": best.get("revision"),
        "best_metrics": best.get("metrics", {}),
        "baseline_metrics": {
            p: {"metrics": v.get("metrics", {})} for p, v in (baseline.get("profiles") or {}).items()
        },
        "experiment": None,
        "records": {},
        "counters": {"experiments": 0, "llm_calls": 0, "tool_calls": 0},
        "experiments_history": [],
        "started_at": time.time(),
        "finished_summary": None,
        "stop_reason": None,
    }


_DISPLAY_METRICS = (
    "total_time_ms",
    "output_tokens_per_s",
    "peak_gpu_used_mib",
    "peak_host_rss_mib",
)


def format_metrics_table(metrics: dict[str, dict]) -> str:
    """Render {'profile': {'metrics': {name: stats}}} as a compact text table."""
    if not metrics:
        return "(none)"
    lines = []
    for pname, pdata in metrics.items():
        md = pdata.get("metrics", pdata)
        parts = []
        for mname, st in md.items():
            if mname not in _DISPLAY_METRICS:
                continue
            if isinstance(st, dict) and st.get("median") is not None:
                parts.append(f"{mname}={st['median']} (spread {st.get('spread_pct')}%)")
        lines.append(f"  {pname}: " + "; ".join(parts))
    return "\n".join(lines)
