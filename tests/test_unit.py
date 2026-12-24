"""Unit and end-to-end tests for 007_agent using a fake LLM and a toy git repo."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from agent import gate
from agent.config import LlmConfig, load_task_config
from agent.context import AgentContext, new_state
from agent.experiment import ExperimentManager
from agent.llm import LLMResponse, Usage
from agent.memory import MemoryStore, RunLogger
from agent.orchestrator import AgentOrchestrator
from agent.registry import ToolRegistry, ToolResult
from agent.workspace import Workspace


# --------------------------------------------------------------------------- helpers
def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _write_exec(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _tool_call(call_id: str, name: str, **args) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeLLM:
    def __init__(self, script: list[dict]):
        self.script = list(script)
        self.calls = 0
        self.total_usage = Usage()
        self.cost_cny = 0.0

    def budget_exceeded(self) -> bool:
        return False

    def chat(self, messages, tools=None, **kwargs) -> LLMResponse:  # noqa: ANN001
        assert self.calls < len(self.script), "FakeLLM script exhausted"
        step = self.script[self.calls]
        self.calls += 1
        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        self.total_usage.add(usage)
        self.cost_cny += 0.001
        return LLMResponse(
            content=step.get("content", ""),
            reasoning="",
            tool_calls=step.get("tool_calls", []),
            usage=usage,
            model="fake",
            latency_s=0.01,
            finish_reason="tool_calls" if step.get("tool_calls") else "stop",
            cost_cny=0.001,
        )


@pytest.fixture()
def toy_project(tmp_path: Path):
    project = tmp_path / "proj"
    repo = project / "repo"
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "engine.txt").write_text("version: 1\nMODE = safe\n", encoding="utf-8")
    (repo / "bench_number.txt").write_text("100\n", encoding="utf-8")
    (repo / "fake_out.txt").write_text("hello\n", encoding="utf-8")
    (repo / "README.md").write_text("# Toy Engine\n", encoding="utf-8")
    (repo / "csrc" / "models" / "qwen3").mkdir(parents=True)
    (repo / "csrc" / "models" / "qwen3" / "qwen3_model.cpp").write_text("int x = 1;\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.log\nbuild/\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "initial")

    build_script = project / "build.sh"
    _write_exec(
        build_script,
        "#!/usr/bin/env bash\nset -e\n"
        'if grep -q "BROKEN" engine.txt; then echo "error: BROKEN marker found" >&2; exit 1; fi\n'
        'echo "toy build ok"\n',
    )

    _write_exec(
        project / "harness" / "run_correctness.py",
        """import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ('--model', '--device', '--prompts', '--max-new-tokens', '--output'):
    ap.add_argument(a)
a = ap.parse_args()
text = Path('fake_out.txt').read_text().strip()
ids = [json.loads(l)['id'] for l in open(a.prompts) if l.strip()]
payload = {'outputs': [{'id': i, 'prompt': '', 'text': text} for i in ids], 'elapsed_ms': 1.0}
Path(a.output).write_text(json.dumps(payload))
""",
    )
    _write_exec(
        project / "harness" / "run_bench.py",
        """import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ('--workspace', '--model', '--device', '--prompt', '--profile-name', '--profile-args-json', '--output'):
    ap.add_argument(a)
a = ap.parse_args()
val = float(Path('bench_number.txt').read_text().strip())
payload = {'profile': a.profile_name, 'total_time_ms': val, 'output_tokens_per_s': round(10000.0 / val, 2), 'peak_gpu_used_mib': 1000.0, 'peak_host_rss_mib': 500.0}
Path(a.output).write_text(json.dumps(payload))
""",
    )

    (project / "prompts.jsonl").write_text(
        json.dumps({"id": "p1", "prompt": "q1"}) + "\n" + json.dumps({"id": "p2", "prompt": "q2"}) + "\n",
        encoding="utf-8",
    )
    (project / "configs" / "platforms").mkdir(parents=True)
    (project / "configs" / "platforms" / "testplat.yaml").write_text(
        f"name: testplat\n"
        f"device: testdev\n"
        f'python: "{sys.executable}"\n'
        f"env: {{}}\n"
        f"build:\n"
        f'  script: "{build_script}"\n'
        f"  timeout_s: 60\n",
        encoding="utf-8",
    )
    (project / "configs" / "task.yaml").write_text(
        "name: toy\n"
        "repo: repo\n"
        "model: toy-model\n"
        "platform: testplat\n"
        "goal: make the toy benchmark faster\n"
        "constraints:\n"
        "  - no cheating\n"
        "prompts_file: prompts.jsonl\n"
        "max_new_tokens: 4\n"
        'bench_prompt: "hi"\n'
        "primary_profile: main\n"
        "bench_profiles:\n"
        "  main:\n"
        '    args: ["--input-len", "8", "--output-len", "8"]\n'
        "    repeats: 1\n"
        "gates:\n"
        "  metric: total_time_ms\n"
        "  greedy_match_min: 1.0\n"
        "  min_improve_pct: 3.0\n"
        "  max_regress_pct: 2.0\n"
        "  correctness_timeout_s: 60\n"
        "  bench_timeout_s: 60\n"
        "budget:\n"
        "  max_llm_calls: 30\n"
        "  max_tool_calls: 80\n"
        "  max_wall_minutes: 5\n",
        encoding="utf-8",
    )
    return project


def _make_ctx(project: Path, run_id: str = "run1"):
    task = load_task_config(project / "configs" / "task.yaml", project_root=project)
    ws = Workspace(task.repo_path, submodules=())
    memory = MemoryStore(project)
    logger = RunLogger(project / "runs", run_id)
    state = new_state(run_id, task, ws, memory)
    llm_cfg = LlmConfig(provider="fake", base_url="http://localhost", model="fake", api_key="sk-fake", budget_cny=1.0)
    ctx = AgentContext(
        task=task, llm_cfg=llm_cfg, project_root=project, workspace=ws,
        memory=memory, logger=logger, state=state, llm=FakeLLM([]),
    )
    return ctx


# --------------------------------------------------------------------------- gate tests
def test_gate_correctness():
    golden = {"a": "hello world", "b": "42"}
    ok = gate.evaluate_correctness(golden, {"a": "  hello   world ", "b": "42"}, 1.0)
    assert ok["pass"] and ok["match_rate"] == 1.0
    bad = gate.evaluate_correctness(golden, {"a": "hello", "b": "42"}, 1.0)
    assert not bad["pass"] and bad["match_rate"] == 0.5
    half = gate.evaluate_correctness(golden, {"a": "hello", "b": "42"}, 0.5)
    assert half["pass"]


def test_gate_bench_verdicts():
    profiles = {"prim": object(), "other": object()}
    gates = {"metric": "total_time_ms", "min_improve_pct": 3.0, "max_regress_pct": 2.0}

    def stats(prim_med, other_med, gpu=1000.0):
        return {
            "prim": {"metrics": {"total_time_ms": {"median": prim_med},
                                 "peak_gpu_used_mib": {"median": gpu}}},
            "other": {"metrics": {"total_time_ms": {"median": other_med},
                                  "peak_gpu_used_mib": {"median": gpu}}},
        }

    ref = stats(100.0, 50.0)
    assert gate.evaluate_bench(stats(95.0, 50.0), ref, profiles, gates, "prim")["verdict"] == "improved"
    assert gate.evaluate_bench(stats(98.0, 50.0), ref, profiles, gates, "prim")["verdict"] == "neutral"
    assert gate.evaluate_bench(stats(95.0, 52.0), ref, profiles, gates, "prim")["verdict"] == "regressed"
    assert gate.evaluate_bench(stats(95.0, 50.0, gpu=1050.0), ref, profiles, gates, "prim")["verdict"] == "regressed"
    assert gate.evaluate_bench(stats(100.0, 45.0), ref, profiles, gates, "prim")["verdict"] == "improved_non_primary"
    assert gate.summarize([1.0, 2.0, 3.0])["median"] == 2.0


def test_registry_validation():
    reg = ToolRegistry()

    def add(a: int, b: int = 1) -> ToolResult:
        if a < 0:
            raise ValueError("negative")
        return ToolResult(True, f"sum={a + b}")

    reg.register_tool(
        "add", "add numbers",
        {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a"]},
        "read", add,
    )
    assert reg.schemas()[0]["function"]["name"] == "add"
    assert reg.execute("add", '{"a": 2}').summary == "sum=3"
    assert not reg.execute("add", '{"a": "x"}').ok
    assert not reg.execute("add", "not json").ok
    assert not reg.execute("add", '{"a": -1}').ok
    assert not reg.execute("missing", "{}").ok


def test_workspace_revision_and_rollback(toy_project: Path):
    ws = Workspace(toy_project / "repo", submodules=())
    r0 = ws.revision()
    assert ws.is_clean()
    ws.create_branch("agent/exp-001", "main")
    f = ws.path / "bench_number.txt"
    f.write_text("80\n", encoding="utf-8")
    r1 = ws.revision()
    assert r1 != r0 and not ws.is_clean()
    assert "bench_number.txt" in ws.changed_files()
    ws.checkout_branch("main")
    ws.clean_untracked()
    ws.delete_branch("agent/exp-001")
    assert ws.revision() == r0 and ws.is_clean()


# --------------------------------------------------------------------------- e2e tests
def _script_happy() -> list[dict]:
    return [
        {"tool_calls": [_tool_call("c1", "start_experiment", hypothesis="speed up bench by lowering latency number")]},
        {"tool_calls": [_tool_call("c2", "edit_file", path="bench_number.txt", old_string="100", new_string="80")]},
        {"tool_calls": [_tool_call("c3", "build")]},
        {"tool_calls": [_tool_call("c4", "run_correctness")]},
        {"tool_calls": [_tool_call("c5", "run_bench")]},
        {"tool_calls": [_tool_call("c6", "keep_experiment", lesson="reduced latency 20%")]},
        {"tool_calls": [_tool_call("c7", "start_experiment", hypothesis="broken build attempt")]},
        {"tool_calls": [_tool_call("c8", "edit_file", path="engine.txt", old_string="MODE = safe", new_string="MODE = safe\nBROKEN")]},
        {"tool_calls": [_tool_call("c9", "build")]},
        {"tool_calls": [_tool_call("c10", "discard_experiment", reason="build failed with BROKEN marker")]},
        {"tool_calls": [_tool_call("c11", "start_experiment", hypothesis="wrong output attempt")]},
        {"tool_calls": [_tool_call("c12", "edit_file", path="fake_out.txt", old_string="hello", new_string="goodbye")]},
        {"tool_calls": [_tool_call("c13", "build")]},
        {"tool_calls": [_tool_call("c14", "run_correctness")]},
        {"tool_calls": [_tool_call("c15", "discard_experiment", reason="correctness mismatch")]},
        {"tool_calls": [_tool_call("c16", "finish", summary="All done: kept exp-001 (20% faster), discarded 2 failed experiments.")]},
    ]


def test_baseline_and_full_loop(toy_project: Path):
    ctx = _make_ctx(toy_project)
    manager = ExperimentManager(ctx)
    baseline = manager.run_baseline()
    assert baseline["profiles"]["main"]["metrics"]["total_time_ms"]["median"] == 100.0
    assert ctx.memory.load_golden() == {"p1": "hello", "p2": "hello"}
    assert ctx.memory.load_best()["source"] == "baseline"

    # Fresh run context using persisted baseline.
    ctx2 = _make_ctx(toy_project, run_id="run2")
    ctx2.llm = FakeLLM(_script_happy())
    report = AgentOrchestrator(ctx2).run()

    state = ctx2.state
    assert state["stop_reason"] == "agent_finish"
    decisions = [h["decision"] for h in state["experiments_history"]]
    assert decisions == ["kept", "discarded", "discarded"]
    assert state["best_ref"] == "working-tree:exp-001"
    assert state["best_metrics"]["main"]["metrics"]["total_time_ms"]["median"] == 80.0
    # No git commit is made: the kept change stays in the working tree on the original branch.
    assert ctx2.workspace.current_branch() == "main"
    assert ctx2.workspace.head() == _git(toy_project / "repo", "rev-parse", "main")
    assert (toy_project / "repo" / "bench_number.txt").read_text() == "80\n"
    assert (toy_project / "repo" / "fake_out.txt").read_text() == "hello\n"
    assert (toy_project / "repo" / "engine.txt").read_text() == "version: 1\nMODE = safe\n"
    assert not ctx2.workspace.is_clean()
    assert ctx2.workspace.changed_files() == ["bench_number.txt"]
    # Best snapshot + memory records
    snap = toy_project / "memory" / "best_snapshot"
    assert (snap / "meta.json").is_file()
    assert (snap / "files" / "bench_number.txt").read_text() == "80\n"
    best = ctx2.memory.load_best()
    assert best["source"] == "exp-001" and best["snapshot"] == "best_snapshot" and best["revision"]
    recs = ctx2.memory.load_experiments()
    assert recs[0]["decision"] == "kept" and "commit" not in recs[0]
    assert recs[0]["workspace_revision"] == state["best_revision"]
    assert (toy_project / "runs" / "run2" / "report.md").is_file()
    text = report.read_text(encoding="utf-8")
    assert "kept exp-001" in text and "exp-001" in text
    assert len(recs) == 3
    assert state["counters"]["llm_calls"] == len(_script_happy())
    patched = json.loads((toy_project / "runs" / "run2" / "state.json").read_text())
    assert patched["status"] == "finished"


def test_keep_rejected_without_improvement(toy_project: Path):
    ctx = _make_ctx(toy_project, run_id="run1")
    manager = ExperimentManager(ctx)
    manager.run_baseline()

    ctx2 = _make_ctx(toy_project, run_id="run2")
    ctx2.llm = FakeLLM(
        [
            {"tool_calls": [_tool_call("c1", "start_experiment", hypothesis="slow it down")]},
            {"tool_calls": [_tool_call("c2", "edit_file", path="bench_number.txt", old_string="100", new_string="120")]},
            {"tool_calls": [_tool_call("c3", "build")]},
            {"tool_calls": [_tool_call("c4", "run_correctness")]},
            {"tool_calls": [_tool_call("c5", "run_bench")]},
            # keep must be rejected by the deterministic gate
            {"tool_calls": [_tool_call("c6", "keep_experiment", lesson="should not be allowed")]},
            {"tool_calls": [_tool_call("c7", "discard_experiment", reason="regression rejected")]},
            {"tool_calls": [_tool_call("c8", "finish", summary="no improvement found")]},
        ]
    )
    AgentOrchestrator(ctx2).run()
    state = ctx2.state
    assert [h["decision"] for h in state["experiments_history"]] == ["discarded"]
    assert state["best_ref"] == "main"
    assert state["best_metrics"]["main"]["metrics"]["total_time_ms"]["median"] == 100.0
    trace = (toy_project / "runs" / "run2" / "trace.jsonl").read_text(encoding="utf-8")
    assert "Cannot keep" in trace
    assert ctx2.workspace.is_clean() and ctx2.workspace.current_branch() == "main"


def test_budget_stops_and_auto_discards(toy_project: Path):
    ctx = _make_ctx(toy_project, run_id="run1")
    ExperimentManager(ctx).run_baseline()
    ctx2 = _make_ctx(toy_project, run_id="run2")
    ctx2.task.budget["max_llm_calls"] = 2
    ctx2.llm = FakeLLM(
        [
            {"tool_calls": [_tool_call("c1", "start_experiment", hypothesis="unfinished")]},
            {"tool_calls": [_tool_call("c2", "edit_file", path="bench_number.txt", old_string="100", new_string="90")]},
        ]
    )
    report = AgentOrchestrator(ctx2).run()
    assert ctx2.state["stop_reason"] == "max_llm_calls"
    assert ctx2.state["experiment"] is None
    assert ctx2.state["experiments_history"][-1]["decision"] == "discarded"
    assert ctx2.workspace.is_clean() and ctx2.workspace.current_branch() == "main"
    assert "max_llm_calls" in report.read_text(encoding="utf-8")


def test_context_compaction_bounds_size():
    from agent.orchestrator import compact_messages

    messages = [{"role": "system", "content": "sys"}]
    for i in range(12):
        messages.append({"role": "assistant", "content": "", "tool_calls": [_tool_call(f"c{i}", "read_file")]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 9000})
    n = compact_messages(messages, keep_recent_tools=4, max_total_chars=30000, stub_chars=200)
    assert n > 0
    # most recent 4 tool messages stay intact
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert all(len(m["content"]) == 9000 for m in tool_msgs[-4:])
    # structure preserved: tool_call_id still present
    assert all(m.get("tool_call_id") for m in tool_msgs)
    total = sum(len(str(m.get("content", ""))) for m in messages)
    assert total < 40000


def test_llm_pricing_uses_cached_discount():
    from agent.llm import LLMClient

    cfg = LlmConfig(provider="fake", base_url="http://localhost", model="fake", api_key="sk-fake")
    cfg.price_input_per_mtok = 3.0
    cfg.price_cached_input_per_mtok = 0.6
    cfg.price_output_per_mtok = 12.0
    client = LLMClient.__new__(LLMClient)
    client.cfg = cfg
    cost = client._price(Usage(prompt_tokens=100000, completion_tokens=10000, cached_tokens=80000))
    expected = 20000 / 1e6 * 3.0 + 80000 / 1e6 * 0.6 + 10000 / 1e6 * 12.0
    assert abs(cost - expected) < 1e-9


def test_anthropic_message_conversion_and_parsing():
    from agent.llm import parse_anthropic_response, to_anthropic_messages, to_anthropic_tools

    msgs = [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}},
                {"id": "c2", "type": "function", "function": {"name": "build", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "file body"},
        {"role": "tool", "tool_call_id": "c2", "content": "ok"},
        {"role": "assistant", "content": "done"},
    ]
    system, out = to_anthropic_messages(msgs)
    assert system == "sys prompt"
    assert out[0] == {"role": "user", "content": [{"type": "text", "text": "hi"}]}
    assert out[1]["role"] == "assistant"
    assert out[1]["content"][1] == {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "a"}}
    # both tool results merged into one user message
    assert out[2]["role"] == "user" and len(out[2]["content"]) == 2
    assert out[2]["content"][0]["type"] == "tool_result" and out[2]["content"][0]["tool_use_id"] == "c1"

    tools = to_anthropic_tools([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}])
    assert tools[0]["name"] == "f" and tools[0]["input_schema"] == {"type": "object"}

    data = {
        "content": [
            {"type": "thinking", "thinking": "hmm"},
            {"type": "text", "text": "answer"},
            {"type": "tool_use", "id": "t1", "name": "build", "input": {"x": 1}},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50},
        "stop_reason": "tool_use",
    }
    text, reasoning, calls, usage, stop = parse_anthropic_response(data)
    assert text == "answer" and reasoning == "hmm" and stop == "tool_use"
    assert calls[0]["function"]["name"] == "build" and json.loads(calls[0]["function"]["arguments"]) == {"x": 1}
    assert usage.prompt_tokens == 150 and usage.cached_tokens == 50 and usage.completion_tokens == 20


def test_env_root_config_resolution(tmp_path: Path):
    from agent.config import load_task_config

    proj = tmp_path / "agent"
    env = tmp_path / "envdir"
    (proj / "configs" / "platforms").mkdir(parents=True)
    env.mkdir()
    (proj / "configs" / "platforms" / "p.yaml").write_text(
        'name: p\ndevice: cpu\npython: "{env_root}/.venv/bin/python"\nenv:\n  ROOT: "{env_root}/stack"\nbuild:\n  script: "{project}/b.sh"\n'
    )
    (proj / "configs" / "task.yaml").write_text(
        f"env_root: {env}\nname: t\nrepo: \"{{env_root}}/repo\"\nmodel: m\nplatform: p\ngoal: g\nbench_profiles:\n  a:\n    args: []\n    repeats: 1\n"
    )
    task = load_task_config(proj / "configs" / "task.yaml", project_root=proj)
    assert task.env_root == env.resolve()
    assert task.repo_path == (env / "repo")
    assert task.platform.python == f"{env}/.venv/bin/python"
    assert task.platform.env["ROOT"] == f"{env}/stack"
    assert task.platform.build_script == f"{proj}/b.sh"


def test_explore_read_budget_blocks_read_only_tools(toy_project: Path):
    ctx = _make_ctx(toy_project, run_id="run1")
    ExperimentManager(ctx).run_baseline()
    ctx2 = _make_ctx(toy_project, run_id="run2")
    ctx2.task.budget["max_explore_reads"] = 2
    ctx2.llm = FakeLLM(
        [
            {"tool_calls": [_tool_call("c1", "read_file", path="README.md")]},
            {"tool_calls": [_tool_call("c2", "read_file", path="README.md")]},
            {"tool_calls": [_tool_call("c3", "read_file", path="README.md")]},
            {"tool_calls": [_tool_call("c4", "start_experiment", hypothesis="h")]},
            {"tool_calls": [_tool_call("c5", "read_file", path="README.md")]},
            {"tool_calls": [_tool_call("c6", "discard_experiment", reason="done")]},
            {"tool_calls": [_tool_call("c7", "finish", summary="x")]},
        ]
    )
    AgentOrchestrator(ctx2).run()
    trace = [json.loads(l) for l in (toy_project / "runs" / "run2" / "trace.jsonl").read_text().splitlines()]
    results = [e for e in trace if e["type"] == "tool_result"]
    assert [r["ok"] for r in results[:6]] == [True, True, False, True, True, True]
    assert "只读探索预算已用完" in results[2]["summary"]
    assert ctx2.state["stop_reason"] == "agent_finish"


def test_workspace_snapshot_restore_with_untracked_and_deletion(toy_project: Path):
    ws = Workspace(toy_project / "repo", submodules=())
    (ws.path / "bench_number.txt").write_text("80\n", encoding="utf-8")
    (ws.path / "newfile.py").write_text("print(1)\n", encoding="utf-8")
    snap = toy_project / "snap"
    ws.snapshot(snap)
    kept_rev = ws.revision()
    # experiment breaks things: modifies, deletes a tracked file, adds junk
    (ws.path / "bench_number.txt").write_text("999\n", encoding="utf-8")
    (ws.path / "README.md").unlink()
    (ws.path / "junk.txt").write_text("junk", encoding="utf-8")
    assert ws.revision() != kept_rev
    ws.restore(snap)
    assert (ws.path / "bench_number.txt").read_text() == "80\n"
    assert (ws.path / "newfile.py").read_text() == "print(1)\n"
    assert (ws.path / "README.md").read_text() == "# Toy Engine\n"
    assert not (ws.path / "junk.txt").exists()
    assert ws.revision() == kept_rev


def test_profile_tool_repo_kb_and_report(toy_project: Path, monkeypatch):
    from agent.experiment import ExperimentManager as EM

    ctx = _make_ctx(toy_project, run_id="run1")
    EM(ctx).run_baseline()

    raw_profile = {
        "profile_name": "main",
        "profile_args": ["--input-len", "128", "--output-len", "128", "--batch-size", "1"],
        "platform": "testplat",
        "engine": {"available": True, "total_time_ms": 508.0, "decode_avg_itl_ms": 3.9,
                   "decode_tok_per_s": 256.0, "prefill_ttft_ms": 95.0, "prefill_tok_per_s": 1347.0},
        "nsys": {
            "available": True,
            "kernels": {"total_instances": 5120, "total_kernel_time_ms": 120.0, "short_kernel_pct": 80.0,
                        "avg_kernel_us": 23.4, "kernels": [{"name": "gemm_kernel", "instances": 2048,
                        "total_time_ms": 90.0, "time_pct": 75.0}],
                        "timeline": {"span_ms": 450.0, "busy_pct": 26.7, "gap_pct": 73.3, "gap_count": 4096,
                                     "avg_gap_us": 80.0, "max_gap_us": 300.0}},
            "api": {"launch_calls": 5120, "sync_calls": 128, "sync_breakdown": {"cudaStreamSynchronize": 128},
                    "blocking_memcpy_calls": 0, "mem_alloc_calls": 256},
            "memory": {"htod_mb": 1.28, "dtoh_mb": 0.0, "dtod_mb": 0.0},
            "timeline": {"available": True},
        },
        "ncu": {"available": True, "overall": {"dram_throughput_pct": 25.0, "sm_throughput_pct": 18.0,
                                                "occupancy_pct": 12.0, "l2_hit_rate_pct": 60.0}, "kernels": []},
    }
    qwen_cfg = {
        "model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 1024, "intermediate_size": 3072,
        "vocab_size": 151936, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
        "tie_word_embeddings": True, "torch_dtype": "bfloat16",
    }

    def fake_run_profile(self, profile_name, out_dir, modes=None):
        return {"ok": True, "data": raw_profile, "log": "", "raw_path": str(Path(out_dir) / "profile.json")}

    monkeypatch.setattr(EM, "_run_profile_script", fake_run_profile)
    monkeypatch.setattr("agent.experiment.load_model_config", lambda p: qwen_cfg)

    ctx2 = _make_ctx(toy_project, run_id="run2")
    ctx2.llm = FakeLLM(
        [
            {"tool_calls": [_tool_call("c0", "repo_kb")]},
            {"tool_calls": [_tool_call("c1", "start_experiment", hypothesis="h")]},
            {"tool_calls": [_tool_call("c2", "edit_file", path="bench_number.txt", old_string="100", new_string="80")]},
            {"tool_calls": [_tool_call("c3", "build")]},
            {"tool_calls": [_tool_call("c4", "profile", profile_name="main")]},
            {"tool_calls": [_tool_call("c5", "run_correctness")]},
            {"tool_calls": [_tool_call("c6", "run_bench")]},
            {"tool_calls": [_tool_call("c7", "keep_experiment", lesson="l")]},
            {"tool_calls": [_tool_call("c8", "finish", summary="done")]},
        ]
    )
    report = AgentOrchestrator(ctx2).run()
    state = ctx2.state
    assert state["stop_reason"] == "agent_finish"
    assert len(state["profiles_history"]) == 1
    diag = state["profiles_history"][0]["diagnosis"]
    assert diag["bottlenecks"][0]["type"] == "launch_bound"
    recs = json.loads((toy_project / "runs" / "run2" / "recommendations.json").read_text())
    assert recs["recommendations"] and recs["recommendations"][0]["strategy_id"] == "s1_graph"
    text = report.read_text(encoding="utf-8")
    assert "## Profiling & Diagnosis" in text and "launch_bound" in text
    assert "## Recommendations" in text and "s1_graph" in text
    trace = [json.loads(l) for l in (toy_project / "runs" / "run2" / "trace.jsonl").read_text().splitlines()]
    results = [e for e in trace if e["type"] == "tool_result"]
    assert results[0]["name"] == "repo_kb" and results[0]["ok"]
    assert state["counters"]["explore_reads"] == 0  # repo_kb does not consume the read budget
