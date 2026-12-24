"""Single-agent orchestrator: ReAct-style tool loop with deterministic gates and budgets."""

from __future__ import annotations

import json
import time
from pathlib import Path

from .analysis import build_recommendations
from .context import AgentContext, format_metrics_table
from .experiment import ExperimentManager, register_experiment_tools
from .llm import LLMClient, LLMError, create_llm_client
from .registry import ToolRegistry, ToolResult
from .tools_code import register_code_tools


def build_system_prompt(ctx: AgentContext) -> str:
    task = ctx.task
    state = ctx.state
    budget = task.budget
    exp = state.get("experiment")
    exp_desc = "无活动实验" if not exp else f"{exp['id']} ({exp['branch']}) 假设: {exp['hypothesis']}"
    constraints = "\n".join(f"- {c}" for c in task.constraints)
    profiles_desc = "\n".join(
        f"- {name}: args={' '.join(p.args)}, repeats={p.repeats}"
        + ("  [PRIMARY]" if name == task.primary_profile else "")
        for name, p in task.bench_profiles.items()
    )
    return f"""你是 007_agent，一名自主优化大模型推理引擎（InfiniLM）的 AI 研发工程师。你通过调用工具完成“分析代码 → 定位瓶颈 → 修改代码 → 编译 → 正确性验证 → 性能测试 → 保留/回退实验”的闭环。

# 任务目标
{task.goal}

# 当前环境
- 项目根目录: {task.project_root}
- 代码仓库: {ctx.workspace.path}（git branch={ctx.workspace.current_branch()}, HEAD={ctx.workspace.head()[:10]}）
- 目标模型: {task.model}
- 平台: {task.platform.name}（device={task.platform.device}）
- 基准 profile:
{profiles_desc}
- 门禁参数: {json.dumps(task.gates, ensure_ascii=False)}
- 预算: 最多 {budget.get('max_llm_calls')} 次 LLM 调用、{budget.get('max_tool_calls')} 次工具调用、外部 API 费用上限 ¥{ctx.llm_cfg.budget_cny}、总时长约 {budget.get('max_wall_minutes')} 分钟。
- 活跃实验: {exp_desc}
- 当前最优 ({state['best_ref']} @ {state['best_commit'][:10]}):
{format_metrics_table(state.get('best_metrics') or {})}
- 基线:
{format_metrics_table(state.get('baseline_metrics') or {})}

# 约束
{constraints}

# 实验协议（必须严格遵守）
1. 探索：repo_overview / search_code / read_file / git_diff / git_status / get_status。
1b. repo_kb：获取仓库知识索引（模型权重估算、CLI 配置开关、关键代码锚点），建议每次实验探索前先调用一次。
2. start_experiment(hypothesis)：基于当前最优状态开始一次实验（直接修改工作区，不创建 git 分支/提交）。修改代码前必须先调用它。
3. 修改代码：优先 edit_file（精确替换），也可用 apply_patch（unified diff）。每次只做一个明确假设对应的最小改动。
4. build：编译。失败时根据报错修复后重新 build；无法修复则 discard_experiment。
5. run_correctness：贪心解码输出与黄金基线对比；不通过必须修复或 discard_experiment。
6. run_bench：运行基准，返回相对当前最优的 delta% 与结论（improved / neutral / regressed）。主 profile（{task.primary_profile}）需提升 ≥ {task.gates.get('min_improve_pct')}% 且其他 profile 与显存/内存不回退超过 {task.gates.get('max_regress_pct')}% 才算 improved。
6b. profile：细粒度性能画像与确定性瓶颈诊断（prefill TTFT/decode ITL、kernel 数/时长、GPU 空闲间隙、H2D/D2H 拷贝、sync/alloc 调用、ncu DRAM/SM 吞吐与 occupancy 等）。在 build+run_correctness 通过后、或 run_bench 之后调用，用证据指导下一步；profile 失败不影响 bench 门禁。
7. keep_experiment(lesson)：仅当 build 成功、正确性通过、run_bench 覆盖全部 profile 且结论为 improved 时才允许；成功后工作区修改保留并保存为新的最优快照（不做 git 提交）。否则用 discard_experiment(reason) 恢复到最优快照并记录原因。
8. 每轮实验结束（keep 或 discard）后可继续下一轮实验；预算将尽或没有新方向时调用 finish(summary) 结束并总结。

# 工作节奏（非常重要）
- 调用预算有限（见上方预算与每次工具结果末尾的 budget 提示）。只读探索应控制在约 8~12 次工具调用内：先想清楚要验证什么，再用 search_code 精确定位、用 read_file 只读关键片段（每次 ≤150 行），不要逐文件通读大文件。
- 硬性限制：只读工具（repo_overview/search_code/read_file/git_diff/git_status）每次 start_experiment 之后合计最多调用 {task.budget.get('max_explore_reads', 20)} 次，超出后会被系统直接拒绝。请提前规划好要看的文件，及时 start_experiment 进入实验。
- 尽早提出一个具体、低风险、可测量的假设并 start_experiment，按 edit_file -> build -> run_correctness -> run_bench 快速验证。先拿到一个小而确定的改进（哪怕只有一处冗余拷贝、一次多余同步、一个配置默认值），再考虑继续迭代。
- 一次实验失败（编译失败/正确性不通过/无收益或退化）时，立刻 discard_experiment 并在 reason 中记录教训，然后换一个思路。
- 当剩余 LLM 调用不足约 5 次时，停止探索：确保没有悬而未决的实验（keep 或 discard），然后调用 finish 总结。
- 不做无法验证的大改；不要反复阅读相同文件。

# 工作方法
- 先读代码、再改代码。用 search_code/read_file 找到实际执行路径，引用具体文件路径与行号作为依据。
- 优化要基于证据（代码路径分析、实测数据）；避免盲目大改；优先低风险、可验证的改动。
- 不要重复失败的尝试；在 hypothesis/lesson/reason 中写清洞察与教训。
- 所有工具都返回 JSON（ok/summary/data）；以工具返回结果为准，不要编造指标或结论。
- 现在请开始工作。"""


def compact_messages(
    messages: list[dict],
    *,
    keep_recent_tools: int = 6,
    max_total_chars: int = 60000,
    stub_chars: int = 300,
) -> int:
    """Bound context growth by stubbing old large tool outputs (keeps messages valid)."""
    total = sum(len(str(m.get("content", ""))) for m in messages)
    if total <= max_total_chars:
        return 0
    tool_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    older = [
        i
        for i in tool_idxs[:-keep_recent_tools]
        if len(str(messages[i].get("content", ""))) > stub_chars + 80
    ]
    compacted = 0
    for i in older:
        if total <= max_total_chars * 0.6:
            break
        content = str(messages[i]["content"])
        new_content = (
            content[:stub_chars]
            + f"\n...[older tool output compacted; originally {len(content)} chars. Re-call the tool if you need it again]"
        )
        messages[i]["content"] = new_content
        total -= len(content) - len(new_content)
        compacted += 1
    return compacted


class AgentOrchestrator:
    def __init__(self, ctx: AgentContext, resume: bool = False):
        self.ctx = ctx
        self.task = ctx.task
        self.state = ctx.state
        self.logger = ctx.logger
        self.resume = resume
        self.manager = ExperimentManager(ctx)
        ctx.experiment = self.manager
        self.registry = ToolRegistry()
        register_code_tools(self.registry, ctx)
        register_experiment_tools(self.registry, self.manager)

    def _initial_messages(self) -> list[dict]:
        if self.resume and self.logger.messages_path.is_file():
            return json.loads(self.logger.messages_path.read_text(encoding="utf-8"))
        return [
            {"role": "system", "content": build_system_prompt(self.ctx)},
            {
                "role": "user",
                "content": (
                    "请开始执行任务。先了解现状（get_status / repo_overview），分析代码与基线数据，"
                    "提出假设并开始实验。记住：所有改动必须通过 build -> run_correctness -> run_bench 门禁，"
                    "结束时调用 finish。"
                ),
            },
        ]

    def run(self) -> Path:
        ctx = self.ctx
        llm = ctx.llm
        if llm is None:
            llm = create_llm_client(ctx.llm_cfg)
            ctx.llm = llm
        state = self.state
        logger = self.logger
        task = self.task
        messages = self._initial_messages()
        logger.save_messages(messages)
        logger.log("run_started", run_id=state["run_id"], task=task.name, best_ref=state["best_ref"])

        max_llm = int(task.budget.get("max_llm_calls", 60))
        max_tools = int(task.budget.get("max_tool_calls", 250))
        max_explore_reads = int(task.budget.get("max_explore_reads", 20))
        wall_limit = float(task.budget.get("max_wall_minutes", 90)) * 60.0
        t_start = time.time()
        stop_reason: str | None = None

        while True:
            if state.get("finished_summary") is not None:
                stop_reason = "agent_finish"
                break
            if state["counters"]["llm_calls"] >= max_llm:
                stop_reason = "max_llm_calls"
                break
            if state["counters"]["tool_calls"] >= max_tools:
                stop_reason = "max_tool_calls"
                break
            if time.time() - t_start > wall_limit:
                stop_reason = "max_wall_time"
                break
            if llm.budget_exceeded():
                stop_reason = "budget_cny"
                break

            try:
                resp = llm.chat(messages, tools=self.registry.schemas())
            except LLMError as exc:
                logger.log("llm_error", error=str(exc))
                stop_reason = f"llm_error: {exc}"
                break

            state["counters"]["llm_calls"] += 1
            logger.log(
                "llm_response",
                content=resp.content[:2000],
                reasoning=resp.reasoning[:2000],
                tool_calls=resp.tool_calls,
                usage=resp.usage.to_dict(),
                cost_cny=round(resp.cost_cny, 6),
                total_cost_cny=round(llm.cost_cny, 6),
                latency_s=resp.latency_s,
                finish_reason=resp.finish_reason,
            )
            assistant_msg: dict = {"role": "assistant", "content": resp.content or ""}
            if resp.tool_calls:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)

            if not resp.tool_calls:
                state["finished_summary"] = resp.content.strip() or "(empty final message)"
                stop_reason = "final_message"
                logger.log("final_answer", content=resp.content[:4000])
                break

            for call in resp.tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name", "")
                args = fn.get("arguments", "")
                state["counters"]["tool_calls"] += 1
                logger.log("tool_call", id=call.get("id"), name=name, arguments=(args[:3000] if isinstance(args, str) else args))
                tool_spec = self.registry.get(name)
                explore_reads = state["counters"].setdefault("explore_reads", 0)
                if (
                    tool_spec is not None
                    and tool_spec.side_effect == "read"
                    and name not in ("get_status", "repo_kb")
                ):
                    if explore_reads >= max_explore_reads:
                        result = ToolResult(
                            False,
                            f"只读探索预算已用完（{explore_reads}/{max_explore_reads} 次只读工具调用）。"
                            "不能再调用只读工具。请立即采取行动：若尚无活动实验，调用 start_experiment(hypothesis=...) "
                            "开始一个具体假设；否则直接 edit_file/build/run_correctness/run_bench 或 keep_experiment/discard_experiment/finish。",
                        )
                    else:
                        state["counters"]["explore_reads"] = explore_reads + 1
                        result = self.registry.execute(name, args)
                else:
                    result = self.registry.execute(name, args)
                if name == "start_experiment" and result.ok:
                    state["counters"]["explore_reads"] = 0
                art = logger.write_artifact(
                    f"tool_{state['counters']['tool_calls']:04d}_{name}.json",
                    json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str),
                )
                logger.log(
                    "tool_result",
                    name=name,
                    ok=result.ok,
                    summary=result.summary[:2000],
                    artifacts=result.artifacts[:10],
                )
                budget_note = (
                    f"\n[budget: llm_calls {state['counters']['llm_calls']}/{max_llm}, "
                    f"tool_calls {state['counters']['tool_calls']}/{max_tools}, "
                    f"explore_reads {state['counters'].get('explore_reads', 0)}/{max_explore_reads}, "
                    f"cost_cny {llm.cost_cny:.3f}/{ctx.llm_cfg.budget_cny:.1f}]"
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id") or "",
                        "content": result.to_model_text() + budget_note,
                    }
                )
                logger.save_state(state)
                if state.get("finished_summary") is not None:
                    stop_reason = "agent_finish"
                    break
            n_compacted = compact_messages(messages)
            if n_compacted:
                logger.log("context_compacted", compacted_tool_messages=n_compacted)
            logger.save_messages(messages)
            logger.save_state(state)
            if stop_reason == "agent_finish":
                break

        # A run must never leave an unresolved experiment behind.
        if state.get("experiment") is not None:
            res = self.manager.discard_experiment(f"session ended ({stop_reason}) with unresolved experiment")
            logger.log("auto_discard", ok=res.ok, detail=res.summary)

        state["status"] = "finished"
        state["stop_reason"] = state.get("stop_reason") or stop_reason
        state["ended_at"] = time.time()
        logger.save_messages(messages)
        logger.save_state(state)
        logger.log(
            "run_finished",
            stop_reason=state["stop_reason"],
            llm_calls=state["counters"]["llm_calls"],
            tool_calls=state["counters"]["tool_calls"],
            cost_cny=round(llm.cost_cny, 4),
        )
        return self._write_report(llm)

    # ------------------------------------------------------------------ report
    def _write_report(self, llm: LLMClient) -> Path:
        state = self.state
        task = self.task
        lines = ["# 007_agent Run Report", ""]
        lines.append(f"- run_id: `{state['run_id']}`")
        lines.append(f"- task: {task.name}")
        lines.append(f"- stop_reason: {state.get('stop_reason')}")
        lines.append(
            f"- LLM: calls={state['counters']['llm_calls']}, tool_calls={state['counters']['tool_calls']}, "
            f"usage={llm.total_usage.to_dict()}, cost_cny={round(llm.cost_cny, 4)}"
        )
        lines.append(f"- best: `{state['best_ref']}` @ `{state['best_commit'][:12]}`")
        lines += ["", "## Metrics", "", "Baseline:", "```", format_metrics_table(state.get("baseline_metrics") or {}), "```"]
        lines += ["", "Best:", "```", format_metrics_table(state.get("best_metrics") or {}), "```"]
        baseline = state.get("baseline_metrics") or {}
        best = state.get("best_metrics") or {}
        metric = task.gates.get("metric", "total_time_ms")
        if baseline and best:
            lines += ["", "| profile | baseline median | best median | change |", "|---|---|---|---|"]
            for pname in task.bench_profiles:
                bmed = ((baseline.get(pname) or {}).get("metrics", {}).get(metric) or {}).get("median")
                cmed = ((best.get(pname) or {}).get("metrics", {}).get(metric) or {}).get("median")
                if bmed is not None and cmed is not None and bmed:
                    pct = (cmed - bmed) / bmed * 100.0
                    lines.append(f"| {pname} | {bmed} | {cmed} | {pct:+.2f}% |")
        lines += ["", "## Experiments", ""]
        hist = state.get("experiments_history") or []
        if hist:
            lines.append("| exp | hypothesis | decision | primary delta | revision | lesson / reason |")
            lines.append("|---|---|---|---|---|---|")
            for h in hist:
                ev = h.get("evaluation") or {}
                prim = (ev.get("profiles") or {}).get(task.primary_profile) or {}
                delta = prim.get("delta_pct")
                delta_s = f"{delta:+.2f}%" if isinstance(delta, (int, float)) else "-"
                lesson = str(h.get("lesson") or "").replace("\n", " ").replace("|", "/")[:180]
                hyp = str(h.get("hypothesis") or "").replace("\n", " ").replace("|", "/")[:140]
                rev_s = str(h.get("workspace_revision") or "-")[:10]
                lines.append(
                    f"| {h['exp_id']} | {hyp} | {h['decision']} | {delta_s} | {rev_s} | {lesson} |"
                )
        else:
            lines.append("(no experiments)")
        # ---- profiling & diagnosis
        profiles_hist = state.get("profiles_history") or []
        lines += ["", "## Profiling & Diagnosis", ""]
        if profiles_hist:
            for entry in profiles_hist:
                diag = entry.get("diagnosis") or {}
                lines.append(
                    f"### profile={entry.get('profile')} (target={entry.get('exp_id') or 'best'}, rev={str(entry.get('rev'))[:10]})"
                )
                lines.append("")
                lines.append("```")
                lines.append(diag.get("text") or "")
                lines.append("```")
                lines.append(f"- diagnosis artifact: `{entry.get('artifact')}`")
                lines.append(f"- raw profile json: `{entry.get('raw_path')}`")
                lines.append("")
        else:
            lines.append("(no profiling collected in this run; call the `profile` tool to collect kernel/op, launch-gap, copy/sync, bandwidth and occupancy data)")
            lines.append("")
        # ---- recommendations.json
        recs = build_recommendations(
            [e["diagnosis"] for e in profiles_hist if e.get("diagnosis")],
            state.get("experiments_history"),
        )
        recs_path = self.logger.dir / "recommendations.json"
        recs_path.write_text(json.dumps(recs, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        lines += ["## Recommendations", ""]
        if recs.get("recommendations"):
            for rec in recs["recommendations"]:
                lines.append(
                    f"{rec['rank']}. `{rec['strategy_id']}` {rec['title']} (confidence {rec['confidence']}): {'; '.join(rec['why'])}"
                )
                if rec.get("evidence"):
                    lines.append(f"   - evidence: {'; '.join(rec['evidence'])[:300]}")
                if rec.get("idea"):
                    lines.append(f"   - idea: {rec['idea']}")
        else:
            lines.append("(no bottlenecks diagnosed yet; run profiling to generate recommendations)")
        lines.append("")
        lines.append(f"Structured recommendations: `{recs_path}`")
        lines += ["", "## Final summary", "", state.get("finished_summary") or "(none)", ""]
        lines.append(f"Artifacts directory: `{self.logger.dir}`")
        path = self.logger.dir / "report.md"
        path.write_text("\n".join(lines), encoding="utf-8")
        return path
