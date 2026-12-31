"""CLI entry point: python -m agent {baseline|run|status}."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import PROJECT_ROOT, LlmConfig, apply_platform_to_llm_config, load_task_config
from .context import AgentContext, format_metrics_table, new_state
from .experiment import ExperimentManager, ExperimentError
from .llm import create_llm_client
from .memory import MemoryStore, RunLogger
from .orchestrator import AgentOrchestrator
from .workspace import Workspace


def _load_common(args):
    project_root = Path(args.project_root).resolve() if args.project_root else PROJECT_ROOT
    task = load_task_config(args.task, project_root=project_root)
    llm_cfg = LlmConfig.from_yaml(
        Path(args.llm) if Path(args.llm).is_absolute() else project_root / args.llm,
        project_root,
        env_root=task.env_root,
    )
    apply_platform_to_llm_config(llm_cfg, task.platform, task.repo_path)
    if args.model:
        task.model = args.model
    if args.goal:
        task.goal = args.goal
    if args.max_llm_calls is not None:
        task.budget["max_llm_calls"] = args.max_llm_calls
    if args.max_tool_calls is not None:
        task.budget["max_tool_calls"] = args.max_tool_calls
    if args.max_wall_minutes is not None:
        task.budget["max_wall_minutes"] = args.max_wall_minutes
    if args.budget_cny is not None:
        llm_cfg.budget_cny = args.budget_cny
    ws = Workspace(task.repo_path)
    memory = MemoryStore(project_root)
    return project_root, task, llm_cfg, ws, memory


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--project-root", default=None, help="项目根目录（默认：本仓库根目录）")
    p.add_argument("--task", default="configs/task.yaml", help="任务配置文件")
    p.add_argument("--llm", default="configs/llm.yaml", help="LLM 网关配置文件")


def cmd_baseline(args) -> int:
    project_root, task, llm_cfg, ws, memory = _load_common(args)
    run_id = args.run_id or ("baseline_" + time.strftime("%Y%m%d_%H%M%S"))
    logger = RunLogger(project_root / "runs", run_id)
    state = new_state(run_id, task, ws, memory)
    state["best_ref"] = ws.current_branch()
    state["best_commit"] = ws.head()
    state["best_submodules"] = ws.submodule_heads()
    ctx = AgentContext(
        task=task, llm_cfg=llm_cfg, project_root=project_root, workspace=ws,
        memory=memory, logger=logger, state=state, llm=None,
    )
    manager = ExperimentManager(ctx)
    try:
        baseline = manager.run_baseline()
    except ExperimentError as exc:
        print(f"[baseline] FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"[baseline] OK commit={baseline['commit'][:12]} branch={baseline['branch']} run={run_id}")
    print(format_metrics_table({p: {"metrics": v["metrics"]} for p, v in baseline["profiles"].items()}))
    return 0


def cmd_run(args) -> int:
    project_root, task, llm_cfg, ws, memory = _load_common(args)
    if not memory.has_baseline():
        print("[run] No baseline found. Run `python -m agent baseline` first.", file=sys.stderr)
        return 2
    run_id = args.run_id or time.strftime("run_%Y%m%d_%H%M%S")
    logger = RunLogger(project_root / "runs", run_id)
    if args.resume and logger.state_path.is_file():
        state = json.loads(logger.state_path.read_text(encoding="utf-8"))
        state["status"] = "running"
        state["stop_reason"] = None
        logger.log("run_resumed", run_id=run_id)
    else:
        state = new_state(run_id, task, ws, memory)
    llm = create_llm_client(llm_cfg)
    ctx = AgentContext(
        task=task, llm_cfg=llm_cfg, project_root=project_root, workspace=ws,
        memory=memory, logger=logger, state=state, llm=llm,
    )
    try:
        report = AgentOrchestrator(ctx, resume=args.resume).run()
    finally:
        llm.close()
    print(f"[run] finished: run_id={run_id} stop_reason={state.get('stop_reason')}")
    print(f"[run] LLM calls={state['counters']['llm_calls']} tool_calls={state['counters']['tool_calls']} cost_cny={round(llm.cost_cny, 4)}")
    print(f"[run] report: {report}")
    return 0


def cmd_analyze(args) -> int:
    """Profile + deterministic diagnosis on the current best state (no LLM needed)."""
    project_root, task, llm_cfg, ws, memory = _load_common(args)
    if not memory.has_baseline():
        print("[analyze] No baseline found. Run `python -m agent baseline` first.", file=sys.stderr)
        return 2
    run_id = args.run_id or ("analyze_" + time.strftime("%Y%m%d_%H%M%S"))
    logger = RunLogger(project_root / "runs", run_id)
    state = new_state(run_id, task, ws, memory)
    best_rev = state.get("best_revision")
    if best_rev and ws.revision() != best_rev:
        print("[analyze] workspace differs from the best snapshot; restore/discard first.", file=sys.stderr)
        return 2
    ctx = AgentContext(
        task=task, llm_cfg=llm_cfg, project_root=project_root, workspace=ws,
        memory=memory, logger=logger, state=state, llm=None,
    )
    manager = ExperimentManager(ctx)
    out = manager.run_analysis(args.profiles)
    state["status"] = "finished"
    state["stop_reason"] = "analyze"
    logger.save_state(state)
    for r in out["results"]:
        if r.get("ok"):
            print(r["diagnosis"]["text"])
            print()
        else:
            print(f"[analyze] profile {r.get('profile')} FAILED: {r.get('error')}", file=sys.stderr)
    print(f"[analyze] recommendations: {out['recommendations_path']}")
    return 0 if any(r.get("ok") for r in out["results"]) else 1


def cmd_status(args) -> int:
    project_root, task, llm_cfg, ws, memory = _load_common(args)
    print(f"repo: {ws.path} branch={ws.current_branch()} head={ws.head()[:12]} dirty={not ws.is_clean()}")
    print("best:", json.dumps(memory.load_best() or {}, ensure_ascii=False)[:800])
    print("baseline metrics:")
    baseline = memory.load_baseline() or {}
    print(format_metrics_table({p: {"metrics": v.get("metrics", {})} for p, v in (baseline.get("profiles") or {}).items()}))
    exps = memory.load_experiments()
    print(f"experiments recorded: {len(exps)}")
    for e in exps[-5:]:
        print(f"  {e.get('exp_id')} {e.get('decision')} rev={str(e.get('workspace_revision'))[:10]} hyp={str(e.get('hypothesis'))[:80]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent", description="007_agent: autonomous InfiniLM optimization agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_base = sub.add_parser("baseline", help="构建并测量基线（黄金输出 + 性能基线）")
    _add_common(p_base)
    p_base.add_argument("--run-id", default=None)
    p_base.add_argument("--model", default=None)
    p_base.add_argument("--goal", default=None)
    p_base.add_argument("--max-llm-calls", type=int, default=None)
    p_base.add_argument("--max-tool-calls", type=int, default=None)
    p_base.add_argument("--max-wall-minutes", type=float, default=None)
    p_base.add_argument("--budget-cny", type=float, default=None)
    p_base.set_defaults(func=cmd_baseline)

    p_run = sub.add_parser("run", help="运行一次自主优化任务")
    _add_common(p_run)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--resume", action="store_true", help="从同 run-id 的 state.json 恢复")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--goal", default=None)
    p_run.add_argument("--max-llm-calls", type=int, default=None)
    p_run.add_argument("--max-tool-calls", type=int, default=None)
    p_run.add_argument("--max-wall-minutes", type=float, default=None)
    p_run.add_argument("--budget-cny", type=float, default=None)
    p_run.set_defaults(func=cmd_run)

    p_an = sub.add_parser("analyze", help="对当前最优状态做细粒度 profile 与确定性瓶颈诊断，输出 recommendations.json（不调用 LLM）")
    _add_common(p_an)
    p_an.add_argument("--run-id", default=None)
    p_an.add_argument("--profiles", nargs="*", default=None, help="要分析的 bench profile 名称（默认全部）")
    p_an.add_argument("--model", default=None)
    p_an.add_argument("--goal", default=None)
    p_an.add_argument("--max-llm-calls", type=int, default=None)
    p_an.add_argument("--max-tool-calls", type=int, default=None)
    p_an.add_argument("--max-wall-minutes", type=float, default=None)
    p_an.add_argument("--budget-cny", type=float, default=None)
    p_an.set_defaults(func=cmd_analyze)

    p_status = sub.add_parser("status", help="查看工作区与记忆状态")
    _add_common(p_status)
    p_status.add_argument("--model", default=None)
    p_status.add_argument("--goal", default=None)
    p_status.add_argument("--max-llm-calls", type=int, default=None)
    p_status.add_argument("--max-tool-calls", type=int, default=None)
    p_status.add_argument("--max-wall-minutes", type=float, default=None)
    p_status.add_argument("--budget-cny", type=float, default=None)
    p_status.set_defaults(func=cmd_status)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
