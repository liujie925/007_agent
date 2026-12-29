"""Experiment lifecycle manager: baseline, build, correctness, bench, keep, discard.

Every gate here is deterministic Python; the LLM can only request actions through tools.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import gate
from .analysis import (
    analyze_profile,
    build_recommendations,
    build_repo_kb,
    load_model_config,
    render_repo_kb,
)
from .exec import run_cmd, truncate_tail
from .registry import ToolRegistry, ToolResult


class ExperimentError(RuntimeError):
    pass


class ExperimentManager:
    def __init__(self, ctx):
        self.ctx = ctx
        self.ws = ctx.workspace
        self.mem = ctx.memory
        self.log = ctx.logger
        self.task = ctx.task
        self.state = ctx.state

    # ------------------------------------------------------------------ helpers
    def _save(self) -> None:
        self.log.save_state(self.state)

    def _rev(self) -> str:
        return self.ws.revision()

    def _env(self, extra: dict | None = None) -> dict[str, str]:
        env = dict(self.task.platform.env)
        env.update(
            {
                "PROJECT_ROOT": str(self.task.project_root),
                "ENV_ROOT": str(self.task.env_root),
                "WORKSPACE": str(self.ws.path),
                "VENV_PYTHON": self.task.platform.python,
                "PLATFORM": self.task.platform.name,
            }
        )
        if extra:
            env.update({str(k): str(v) for k, v in extra.items()})
        return env

    def _active_exp(self) -> dict | None:
        return self.state.get("experiment")

    def _best_snapshot_dir(self) -> Path:
        return self.mem.dir / "best_snapshot"

    def _ensure_best_snapshot(self) -> None:
        """Create memory/best_snapshot if missing (migrating older best.json) and sync state."""
        snap = self._best_snapshot_dir()
        best = self.mem.load_best() or {}
        if not (snap / "meta.json").is_file():
            self.ws.snapshot(snap)
            best["snapshot"] = "best_snapshot"
            best["revision"] = self.ws.revision()
            self.mem.save_best(best)
        rev = best.get("revision") or self.ws.revision()
        if not best.get("revision"):
            best["revision"] = rev
            best["snapshot"] = best.get("snapshot", "best_snapshot")
            self.mem.save_best(best)
        self.state["best_revision"] = rev

    # ------------------------------------------------------------------ low-level runners
    def _do_build(self, artifact_name: str) -> dict:
        env = self._env(self.task.platform.build_env)
        cmd = ["bash", self.task.platform.build_script]
        res = run_cmd(cmd, cwd=self.ws.path, env=env, timeout=self.task.platform.build_timeout_s)
        out = res.combined()
        art = self.log.write_artifact(artifact_name, out)
        rev = self._rev()
        return {
            "rev": rev,
            "ok": res.ok,
            "exit_code": res.exit_code,
            "timed_out": res.timed_out,
            "duration_s": round(res.duration_s, 2),
            "log": art,
            "error_excerpt": "" if res.ok else truncate_tail(out, 4000),
        }

    def _run_correctness_script(self, artifact_prefix: str) -> dict:
        out_json = self.log.dir / "artifacts" / f"{artifact_prefix}_result.json"
        cmd = [
            self.task.platform.python,
            str(self.task.project_root / "harness" / "run_correctness.py"),
            "--model",
            self.task.model,
            "--device",
            self.task.platform.device,
            "--prompts",
            str(self.task.prompts_file),
            "--max-new-tokens",
            str(self.task.max_new_tokens),
            "--output",
            str(out_json),
        ]
        res = run_cmd(
            cmd,
            cwd=self.ws.path,
            env=self._env(),
            timeout=float(self.task.gates.get("correctness_timeout_s", 900)),
        )
        art = self.log.write_artifact(f"{artifact_prefix}.log", res.combined())
        if not res.ok or not out_json.is_file():
            return {
                "ok": False,
                "log": art,
                "error_excerpt": truncate_tail(res.combined(), 3000),
            }
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
            outputs = {item["id"]: item["text"] for item in data["outputs"]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "log": art, "error_excerpt": f"bad correctness output: {exc}"}
        return {
            "ok": True,
            "outputs": outputs,
            "elapsed_ms": data.get("elapsed_ms"),
            "log": art,
        }

    def _run_bench_once(self, profile, artifact_prefix: str) -> dict:
        out_json = self.log.dir / "artifacts" / f"{artifact_prefix}_result.json"
        cmd = [
            self.task.platform.python,
            str(self.task.project_root / "harness" / "run_bench.py"),
            "--workspace",
            str(self.ws.path),
            "--model",
            self.task.model,
            "--device",
            self.task.platform.device,
            "--prompt",
            self.task.bench_prompt,
            "--profile-name",
            profile.name,
            "--profile-args-json",
            json.dumps(profile.args),
            "--output",
            str(out_json),
        ]
        res = run_cmd(
            cmd,
            cwd=self.ws.path,
            env=self._env(),
            timeout=float(self.task.gates.get("bench_timeout_s", 900)),
        )
        art = self.log.write_artifact(f"{artifact_prefix}.log", res.combined())
        if not res.ok or not out_json.is_file():
            return {"ok": False, "log": art, "error_excerpt": truncate_tail(res.combined(), 3000)}
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "log": art, "error_excerpt": f"bad bench output: {exc}"}
        return {"ok": True, "metrics": data, "log": art}

    def _run_bench_profiles(self, profiles: list[str], artifact_prefix: str) -> dict:
        runs: dict[str, list[dict]] = {}
        logs: list[str] = []
        for pname in profiles:
            prof = self.task.bench_profiles[pname]
            runs[pname] = []
            for i in range(max(1, prof.repeats)):
                r = self._run_bench_once(prof, f"{artifact_prefix}_{pname}_{i}")
                logs.append(r.get("log", ""))
                if not r["ok"]:
                    raise ExperimentError(
                        f"bench profile {pname} run {i} failed: {r.get('error_excerpt', '')}"
                    )
                runs[pname].append(r["metrics"])
        stats = gate.aggregate_bench(runs)
        return {"runs": runs, "stats": stats, "logs": logs}

    # ------------------------------------------------------------------ baseline
    def run_baseline(self) -> dict:
        if not self.ws.is_clean():
            raise ExperimentError(
                f"Workspace must be clean for baseline; dirty: {self.ws.changed_files()}"
            )
        head = self.ws.head()
        branch = self.ws.current_branch()
        self.log.log("baseline_start", branch=branch, commit=head)

        build_rec = self._do_build("baseline_build.log")
        if not build_rec["ok"]:
            self._save()
            raise ExperimentError("Baseline build failed:\n" + build_rec["error_excerpt"])

        corr = self._run_correctness_script("baseline_correctness")
        if not corr["ok"]:
            raise ExperimentError("Baseline correctness run failed: " + corr.get("error_excerpt", ""))
        golden = corr["outputs"]
        self.mem.save_golden(golden)

        bench = self._run_bench_profiles(list(self.task.bench_profiles), "baseline_bench")
        stats = bench["stats"]
        now = time.time()
        baseline = {
            "created_at": now,
            "commit": head,
            "branch": branch,
            "submodules": self.ws.submodule_heads(),
            "platform": self.task.platform.name,
            "device": self.task.platform.device,
            "model": self.task.model,
            "profiles": stats,
            "build_s": build_rec["duration_s"],
        }
        self.mem.save_baseline(baseline)
        metrics_only = {p: {"metrics": stats[p]["metrics"]} for p in stats}
        best = {
            "ref": branch,
            "commit": head,
            "submodules": baseline["submodules"],
            "metrics": metrics_only,
            "source": "baseline",
            "updated_at": now,
        }
        self.ws.snapshot(self._best_snapshot_dir())
        best["snapshot"] = "best_snapshot"
        best["revision"] = self.ws.revision()
        self.mem.save_best(best)
        self.state.update(
            {
                "best_ref": branch,
                "best_commit": head,
                "best_submodules": baseline["submodules"],
                "best_revision": best["revision"],
                "best_metrics": metrics_only,
                "baseline_metrics": metrics_only,
            }
        )
        self.log.log("baseline_done", commit=head, metrics=metrics_only)
        self._save()
        return baseline

    # ------------------------------------------------------------------ experiment actions
    def start_experiment(self, hypothesis: str) -> ToolResult:
        if self._active_exp():
            e = self._active_exp()
            return ToolResult(
                False,
                f"Experiment {e['id']} is still active; call keep_experiment or discard_experiment first.",
            )
        if not self.state.get("best_metrics"):
            return ToolResult(False, "No baseline/best metrics found; run `python -m agent baseline` first.")
        self._ensure_best_snapshot()
        current_rev = self.ws.revision()
        best_rev = self.state.get("best_revision")
        if best_rev and current_rev != best_rev:
            return ToolResult(
                False,
                "Workspace differs from the recorded best snapshot; cannot start a new experiment. "
                f"Dirty files: {self.ws.changed_files()[:20]}",
            )
        next_n = len(self.mem.load_experiments()) + 1
        exp_id = f"exp-{next_n:03d}"
        self.state["experiment"] = {
            "id": exp_id,
            "hypothesis": hypothesis,
            "base_ref": self.state["best_ref"],
            "base_commit": self.state["best_commit"],
            "base_revision": current_rev,
            "started_at": time.time(),
        }
        self.state["records"] = {}
        self.state["counters"]["experiments"] += 1
        self._save()
        self.log.log("experiment_started", exp_id=exp_id, hypothesis=hypothesis)
        return ToolResult(
            True,
            f"Started {exp_id} on the current working tree (based on best '{self.state['best_ref']}' "
            f"@ {self.state['best_commit'][:10]}). No git branch or commit is created: your edits stay in the "
            "working tree; keep_experiment snapshots them as the new best, discard_experiment restores the best snapshot. "
            "Next steps: edit -> build -> run_correctness -> run_bench -> keep_experiment/discard_experiment.",
            data={"exp_id": exp_id, "base_commit": self.state["best_commit"]},
        )

    def build(self) -> ToolResult:
        exp = self._active_exp()
        if not exp:
            return ToolResult(False, "No active experiment. Call start_experiment first.")
        rec = self._do_build(f"{exp['id']}_build.log")
        self.state["records"]["build"] = rec
        # Any change invalidates downstream records automatically because they carry a rev.
        self._save()
        changed = self.ws.changed_files()
        self.log.log("build", exp_id=exp["id"], ok=rec["ok"], duration_s=rec["duration_s"], exit_code=rec["exit_code"])
        if rec["ok"]:
            return ToolResult(
                True,
                f"Build succeeded in {rec['duration_s']}s. Modified files: {changed or '(none)'}.",
                data={"duration_s": rec["duration_s"], "changed_files": changed},
                artifacts=[rec["log"]],
            )
        return ToolResult(
            False,
            f"Build FAILED (exit={rec['exit_code']}, {rec['duration_s']}s). Error tail:\n{rec['error_excerpt']}",
            data={"exit_code": rec["exit_code"], "changed_files": changed},
            artifacts=[rec["log"]],
        )

    def run_correctness(self) -> ToolResult:
        exp = self._active_exp()
        if not exp:
            return ToolResult(False, "No active experiment. Call start_experiment first.")
        rev = self._rev()
        b = self.state["records"].get("build")
        if not b or not b.get("ok") or b.get("rev") != rev:
            return ToolResult(
                False,
                "Build is missing, failed, or stale for the current workspace state; call build first.",
            )
        golden = self.mem.load_golden()
        if not golden:
            return ToolResult(False, "No golden baseline found; run `python -m agent baseline` first.")
        res = self._run_correctness_script(f"{exp['id']}_correctness")
        if not res["ok"]:
            rec = {"rev": rev, "ok": False, "error_excerpt": res.get("error_excerpt", ""), "log": res.get("log")}
            self.state["records"]["correctness"] = rec
            self._save()
            self.log.log("correctness", exp_id=exp["id"], ok=False, error=rec["error_excerpt"][:500])
            return ToolResult(
                False,
                f"Correctness run failed to execute (runtime error):\n{rec['error_excerpt']}",
                artifacts=[rec["log"]] if rec.get("log") else [],
            )
        min_match = float(self.task.gates.get("greedy_match_min", 1.0))
        ev = gate.evaluate_correctness(golden, res["outputs"], min_match=min_match)
        rec = {
            "rev": rev,
            "ok": ev["pass"],
            "match_rate": ev["match_rate"],
            "matched": ev["matched"],
            "total": ev["total"],
            "elapsed_ms": res.get("elapsed_ms"),
            "log": res["log"],
        }
        self.state["records"]["correctness"] = rec
        detail = self.log.write_artifact(
            f"{exp['id']}_correctness_gate.json", json.dumps(ev, ensure_ascii=False, indent=2)
        )
        self._save()
        self.log.log("correctness", exp_id=exp["id"], ok=ev["pass"], match_rate=ev["match_rate"])
        if ev["pass"]:
            return ToolResult(
                True,
                f"Correctness PASS: {ev['matched']}/{ev['total']} greedy outputs match golden "
                f"(match_rate={ev['match_rate']}, {rec['elapsed_ms']} ms). Next: run_bench.",
                data={"match_rate": ev["match_rate"], "elapsed_ms": rec["elapsed_ms"]},
                artifacts=[res["log"], detail],
            )
        mism = [it for it in ev["items"] if not it["matched"]][:3]
        preview = " | ".join(
            f"{it['id']}: golden={it['golden']!r} vs candidate={it['candidate']!r}" for it in mism
        )
        return ToolResult(
            False,
            f"Correctness FAIL: {ev['matched']}/{ev['total']} match golden. First mismatches: {preview}. "
            "Fix the regression or discard_experiment.",
            data={"match_rate": ev["match_rate"], "mismatches": mism},
            artifacts=[res["log"], detail],
        )

    def run_bench(self, profiles: list[str] | None = None) -> ToolResult:
        exp = self._active_exp()
        if not exp:
            return ToolResult(False, "No active experiment. Call start_experiment first.")
        rev = self._rev()
        c = self.state["records"].get("correctness")
        if not c or not c.get("ok") or c.get("rev") != rev:
            return ToolResult(
                False,
                "Correctness gate is missing, failed, or stale for the current workspace state; "
                "call build then run_correctness first.",
            )
        names = list(profiles) if profiles else list(self.task.bench_profiles)
        unknown = [n for n in names if n not in self.task.bench_profiles]
        if unknown:
            return ToolResult(False, f"Unknown bench profiles {unknown}; available: {list(self.task.bench_profiles)}")
        try:
            out = self._run_bench_profiles(names, f"{exp['id']}_bench")
        except ExperimentError as exc:
            rec = {"rev": rev, "ok": False, "error_excerpt": str(exc)}
            self.state["records"]["bench"] = rec
            self._save()
            self.log.log("bench", exp_id=exp["id"], ok=False, error=str(exc)[:500])
            return ToolResult(False, f"Benchmark failed: {exc}")
        stats = out["stats"]
        metrics_only = {p: {"metrics": stats[p]["metrics"]} for p in stats}
        evaluation = gate.evaluate_bench(
            metrics_only,
            self.state["best_metrics"],
            self.task.bench_profiles,
            self.task.gates,
            self.task.primary_profile,
        )
        all_profiles = set(names) == set(self.task.bench_profiles)
        rec = {
            "rev": rev,
            "ok": True,
            "profiles": names,
            "all_profiles": all_profiles,
            "runs": out["runs"],
            "metrics": metrics_only,
            "evaluation": evaluation,
        }
        self.state["records"]["bench"] = rec
        art = self.log.write_artifact(
            f"{exp['id']}_bench_gate.json",
            json.dumps({"stats": stats, "evaluation": evaluation}, ensure_ascii=False, indent=2),
        )
        self._save()
        self.log.log("bench", exp_id=exp["id"], verdict=evaluation["verdict"], evaluation=evaluation)
        lines = []
        for pname, entry in evaluation["profiles"].items():
            if entry.get("status") == "missing":
                lines.append(f"  {pname}: (not measured/failed)")
            else:
                lines.append(
                    f"  {pname}: {entry['metric']} median={entry['candidate_median']} vs best={entry['reference_median']} "
                    f"({entry['delta_pct']:+.2f}%) -> {entry['status']}"
                )
        verdict = evaluation["verdict"]
        eligible = all_profiles and verdict == "improved"
        summary = (
            f"Bench done. Comparison vs current best (negative delta = faster):\n"
            + "\n".join(lines)
            + f"\nVerdict: {verdict}. Keep eligible: {eligible}."
        )
        if not eligible:
            if not all_profiles:
                summary += " (run_bench must cover ALL profiles before keep_experiment.)"
            elif verdict == "improved_non_primary":
                summary += f" (primary profile {self.task.primary_profile} did not improve enough.)"
            elif verdict == "regressed":
                summary += f" (regressions: {evaluation['regressions']}.)"
        return ToolResult(
            True,
            summary,
            data={"evaluation": evaluation, "all_profiles": all_profiles, "keep_eligible": eligible},
            artifacts=out["logs"] + [art],
        )

    def keep_experiment(self, lesson: str) -> ToolResult:
        exp = self._active_exp()
        if not exp:
            return ToolResult(False, "No active experiment to keep.")
        rev = self._rev()
        recs = self.state["records"]
        b = recs.get("build")
        c = recs.get("correctness")
        bn = recs.get("bench")
        if not (b and b.get("ok") and b.get("rev") == rev):
            return ToolResult(False, "Cannot keep: build is missing, failed, or stale for current workspace state.")
        if not (c and c.get("ok") and c.get("rev") == rev):
            return ToolResult(False, "Cannot keep: correctness gate not passed for current workspace state.")
        if not (bn and bn.get("rev") == rev):
            return ToolResult(False, "Cannot keep: bench results missing or stale for current workspace state.")
        if not bn.get("all_profiles"):
            return ToolResult(False, "Cannot keep: run_bench must cover all configured profiles.")
        ev = bn["evaluation"]
        if ev["verdict"] != "improved":
            return ToolResult(
                False,
                f"Cannot keep: bench verdict is '{ev['verdict']}' (requires 'improved': primary profile "
                f"'{self.task.primary_profile}' improved >= {self.task.gates.get('min_improve_pct')}% with no regression). "
                "Improve further within this experiment or discard_experiment.",
            )
        patch_text = self.ws.diff_text()
        patch_path = self.log.write_patch(exp["id"], patch_text)
        # No git commit: keep the modified files in the working tree and snapshot them as the new best.
        try:
            self.ws.snapshot(self._best_snapshot_dir())
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, f"Snapshot failed: {exc}")
        new_rev = self._rev()
        old_best_commit = self.state["best_commit"]
        new_metrics = bn["metrics"]
        new_ref = f"working-tree:{exp['id']}"
        self.state["best_ref"] = new_ref
        self.state["best_revision"] = new_rev
        self.state["best_submodules"] = self.ws.submodule_heads()
        self.state["best_metrics"] = new_metrics
        now = time.time()
        self.mem.save_best(
            {
                "ref": new_ref,
                "commit": old_best_commit,
                "submodules": self.state["best_submodules"],
                "revision": new_rev,
                "snapshot": "best_snapshot",
                "metrics": new_metrics,
                "source": exp["id"],
                "updated_at": now,
            }
        )
        record = {
            "exp_id": exp["id"],
            "run_id": self.state["run_id"],
            "hypothesis": exp["hypothesis"],
            "decision": "kept",
            "lesson": lesson,
            "base_commit": old_best_commit,
            "workspace_revision": new_rev,
            "snapshot": "best_snapshot",
            "evaluation": ev,
            "metrics": new_metrics,
            "patch": patch_path,
            "timestamp": now,
        }
        self.mem.append_experiment(record)
        self.state["experiments_history"].append(
            {
                "exp_id": exp["id"],
                "hypothesis": exp["hypothesis"],
                "decision": "kept",
                "lesson": lesson,
                "workspace_revision": new_rev,
                "evaluation": ev,
            }
        )
        self.state["experiment"] = None
        self._save()
        self.log.log("experiment_kept", exp_id=exp["id"], revision=new_rev, patch=patch_path)
        return ToolResult(
            True,
            f"{exp['id']} KEPT as new best (changes kept in working tree, no git commit; snapshot saved). "
            f"Workspace revision {new_rev[:10]}. Patch saved to {patch_path}. "
            "You can start a new experiment or call finish.",
            data={"revision": new_rev, "patch": patch_path},
        )

    def discard_experiment(self, reason: str) -> ToolResult:
        exp = self._active_exp()
        if not exp:
            return ToolResult(False, "No active experiment to discard.")
        patch_text = self.ws.diff_text()
        patch_path = self.log.write_patch(exp["id"], patch_text) if patch_text.strip() else ""
        try:
            self._ensure_best_snapshot()
            self.ws.restore(self._best_snapshot_dir())
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, f"Rollback failed: {exc}")
        record = {
            "exp_id": exp["id"],
            "run_id": self.state["run_id"],
            "hypothesis": exp["hypothesis"],
            "decision": "discarded",
            "reason": reason,
            "base_commit": self.state["best_commit"],
            "workspace_revision": self.state.get("best_revision"),
            "evaluation": (self.state["records"].get("bench") or {}).get("evaluation"),
            "patch": patch_path,
            "timestamp": time.time(),
        }
        self.mem.append_experiment(record)
        self.state["experiments_history"].append(
            {
                "exp_id": exp["id"],
                "hypothesis": exp["hypothesis"],
                "decision": "discarded",
                "lesson": reason,
                "evaluation": record["evaluation"],
            }
        )
        self.state["experiment"] = None
        self.state["records"] = {}
        self._save()
        self.log.log("experiment_discarded", exp_id=exp["id"], reason=reason, patch=patch_path)
        return ToolResult(
            True,
            f"{exp['id']} DISCARDED; workspace restored to the best snapshot '{self.state['best_ref']}' "
            f"(revision {str(self.state.get('best_revision'))[:10]}). Patch saved to {patch_path or '(none)'}.",
            data={"patch": patch_path},
        )

    def finish(self, summary: str) -> ToolResult:
        if self._active_exp():
            e = self._active_exp()
            return ToolResult(
                False,
                f"Experiment {e['id']} is still active. Call keep_experiment or discard_experiment before finish.",
            )
        self.state["finished_summary"] = summary
        self.state["stop_reason"] = "agent_finish"
        self._save()
        self.log.log("finish", summary=summary)
        return ToolResult(True, "Session finished. Final summary recorded.")

    # ------------------------------------------------------------------ profiling & analysis
    def _default_profile_modes(self) -> list[str]:
        backend = str((self.task.platform.profiler or {}).get("backend", self.task.platform.name)).lower()
        if backend in ("nvidia", "cuda"):
            return ["engine", "nsys", "ncu"]
        if backend in ("metax", "maca", "沐曦", "mars"):
            return ["engine", "vendor"]
        return ["engine"]

    def _run_profile_script(self, profile_name: str, out_dir: Path, modes: list[str] | None = None) -> dict:
        prof = self.task.bench_profiles[profile_name]
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "profile.json"
        prof_cfg = dict(self.task.platform.profiler or {})
        timeout_s = float(self.task.gates.get("profile_timeout_s", 900))
        cmd = [
            self.task.platform.python,
            str(self.task.project_root / "harness" / "profile_run.py"),
            "--workspace", str(self.ws.path),
            "--model", self.task.model,
            "--device", self.task.platform.device,
            "--prompt", self.task.bench_prompt,
            "--profile-name", profile_name,
            "--profile-args-json", json.dumps(prof.args),
            "--output", str(out_json),
            "--profile-dir", str(out_dir),
            "--platform", self.task.platform.name,
            "--profiler-config-json", json.dumps(prof_cfg),
            "--modes", ",".join(modes or self._default_profile_modes()),
            "--timeout-s", str(timeout_s),
        ]
        res = run_cmd(cmd, cwd=self.ws.path, env=self._env(), timeout=timeout_s + 120)
        log_art = self.log.write_artifact(f"{out_dir.name}_run.log", res.combined())
        if not out_json.is_file():
            return {"ok": False, "error": truncate_tail(res.combined(), 2500), "log": log_art}
        try:
            data = json.loads(out_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"bad profile json: {exc}", "log": log_art}
        return {"ok": bool((data.get("engine") or {}).get("available")), "data": data, "log": log_art,
                "raw_path": str(out_json)}

    def profile(self, profile_name: str | None = None, modes: list[str] | None = None) -> ToolResult:
        pname = profile_name or self.task.primary_profile
        if pname not in self.task.bench_profiles:
            return ToolResult(False, f"Unknown bench profile {pname!r}; available: {list(self.task.bench_profiles)}")
        exp = self._active_exp()
        rev = self._rev()
        if exp:
            b = self.state["records"].get("build")
            if not b or not b.get("ok") or b.get("rev") != rev:
                return ToolResult(False, "Build is missing, failed, or stale for the current workspace state; call build first.")
            label = exp["id"]
        else:
            best_rev = self.state.get("best_revision")
            if best_rev and rev != best_rev:
                return ToolResult(False, "Workspace differs from the best snapshot; start_experiment or discard first.")
            label = "best"
        out_dir = self.log.dir / "artifacts" / f"profile_{label}_{pname}"
        run = self._run_profile_script(pname, out_dir, modes)
        if not run.get("ok"):
            err = run.get("error") or ""
            self.log.log("profile", profile=pname, ok=False, error=str(err)[:500])
            return ToolResult(False, f"Profile failed for {pname}: {err}", artifacts=[run["log"]] if run.get("log") else [])
        raw = run["data"]
        diag = analyze_profile(
            raw, load_model_config(self.task.model), hardware=self.task.platform.hardware,
            profile_args=self.task.bench_profiles[pname].args,
        )
        diag_art = self.log.write_artifact(
            f"profile_{label}_{pname}_diagnosis.json",
            json.dumps({"profile": raw, "diagnosis": diag}, ensure_ascii=False, indent=2, default=str),
        )
        entry = {
            "rev": rev,
            "profile": pname,
            "exp_id": exp["id"] if exp else None,
            "label": label,
            "raw_path": run.get("raw_path"),
            "artifact": diag_art,
            "diagnosis": diag,
            "timestamp": time.time(),
        }
        self.state.setdefault("profiles_history", []).append(entry)
        if exp:
            self.state["records"]["profile"] = {"rev": rev, "profile": pname, "artifact": diag_art}
        self._save()
        self.log.log("profile", profile=pname, ok=True,
                     bottlenecks=[b["type"] for b in diag["bottlenecks"]], artifact=diag_art)
        return ToolResult(
            True,
            diag["text"],
            data={"bottlenecks": [b["type"] for b in diag["bottlenecks"]],
                  "collected": {"engine": diag["engine_available"], "nsys": diag["nsys_available"], "ncu": diag["ncu_available"]}},
            artifacts=[run.get("raw_path") or "", diag_art],
        )

    def repo_kb(self, refresh: bool = False) -> ToolResult:
        cache_path = self.mem.dir / "repo_kb.json"
        kb = None
        if not refresh and cache_path.is_file():
            try:
                kb = json.loads(cache_path.read_text(encoding="utf-8"))
                if kb.get("commit") != self.ws.head():
                    kb = None
            except (OSError, json.JSONDecodeError):
                kb = None
        if kb is None:
            kb = build_repo_kb(self.ws, self.task.model)
            self.mem.save_json("repo_kb.json", kb)
        return ToolResult(True, render_repo_kb(kb))

    def run_analysis(self, profiles: list[str] | None = None) -> dict:
        """Profile the given profiles (default all) on the current best state and write recommendations.json."""
        names = [p for p in (profiles or list(self.task.bench_profiles)) if p in self.task.bench_profiles]
        diagnoses: list[dict] = []
        results: list[dict] = []
        for pname in names:
            out_dir = self.log.dir / "artifacts" / f"profile_best_{pname}"
            run = self._run_profile_script(pname, out_dir)
            if not run.get("ok"):
                results.append({"profile": pname, "ok": False, "error": str(run.get("error"))[:1200], "log": run.get("log")})
                continue
            raw = run["data"]
            diag = analyze_profile(
                raw, load_model_config(self.task.model), hardware=self.task.platform.hardware,
                profile_args=self.task.bench_profiles[pname].args,
            )
            art = self.log.write_artifact(
                f"profile_best_{pname}_diagnosis.json",
                json.dumps({"profile": raw, "diagnosis": diag}, ensure_ascii=False, indent=2, default=str),
            )
            diagnoses.append(diag)
            results.append({"profile": pname, "ok": True, "diagnosis": diag, "artifact": art, "raw_path": run.get("raw_path")})
        recs = build_recommendations(diagnoses)
        recs["profiles"] = [d.get("profile_name") for d in diagnoses]
        recs_path = self.log.dir / "recommendations.json"
        recs_path.write_text(json.dumps(recs, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        self.log.log("analysis_done", profiles=[d.get("profile_name") for d in diagnoses],
                     recommendations=len(recs.get("recommendations", [])))
        return {"recommendations_path": str(recs_path), "results": results, "recommendations": recs}

    def status(self) -> ToolResult:
        recs = self.state.get("records", {})
        exp = self._active_exp()
        lines = [f"active_experiment: {exp['id'] + ' hypothesis=' + exp['hypothesis'] if exp else 'none'}"]
        lines.append(
            f"best_ref: {self.state['best_ref']} @ base {self.state['best_commit'][:10]} "
            f"revision={str(self.state.get('best_revision'))[:10]}"
        )
        lines.append(f"workspace_branch: {self.ws.current_branch()} @ {self.ws.head()[:10]} dirty={not self.ws.is_clean()}")
        lines.append(f"changed_files: {self.ws.changed_files()[:10]}")
        b = recs.get("build")
        if b:
            lines.append(f"build: ok={b.get('ok')} rev_match={b.get('rev') == self._rev()} duration={b.get('duration_s')}s")
        c = recs.get("correctness")
        if c:
            lines.append(f"correctness: ok={c.get('ok')} match_rate={c.get('match_rate')} rev_match={c.get('rev') == self._rev()}")
        bn = recs.get("bench")
        if bn:
            lines.append(
                f"bench: ok={bn.get('ok')} verdict={(bn.get('evaluation') or {}).get('verdict')} "
                f"all_profiles={bn.get('all_profiles')} rev_match={bn.get('rev') == self._rev()}"
            )
        return ToolResult(True, "; ".join(lines), data={"records": list(recs)})


def register_experiment_tools(registry: ToolRegistry, manager: ExperimentManager) -> None:
    registry.register_tool(
        "start_experiment",
        "开始一次新的优化实验（基于当前最优状态修改工作区；不创建 git 分支/提交）。修改代码前必须先调用本工具。",
        {
            "type": "object",
            "properties": {
                "hypothesis": {"type": "string", "description": "本次实验的明确假设（瓶颈是什么、打算怎么改、预期收益）。"},
            },
            "required": ["hypothesis"],
        },
        "write",
        manager.start_experiment,
    )
    registry.register_tool(
        "build",
        "编译当前工作区代码（修改代码后必须调用；编译失败时返回错误日志尾部）。",
        {"type": "object", "properties": {}, "required": []},
        "exec",
        manager.build,
    )
    registry.register_tool(
        "run_correctness",
        "正确性门禁：运行固定 prompt 的贪心解码并与黄金基线对比，返回通过/失败及各 prompt 的差异。",
        {"type": "object", "properties": {}, "required": []},
        "exec",
        manager.run_correctness,
    )
    registry.register_tool(
        "run_bench",
        "性能门禁：运行基准测试（可指定 profiles，默认全部），返回各指标中位数、相对当前最优的变化百分比和结论（improved/neutral/regressed）。",
        {
            "type": "object",
            "properties": {
                "profiles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选的 profile 名称列表；默认运行全部 profile。keep 前必须跑完全部 profile。",
                }
            },
            "required": [],
        },
        "gpu",
        lambda profiles=None: manager.run_bench(profiles),
    )
    registry.register_tool(
        "keep_experiment",
        "保留当前实验：仅当 build、run_correctness 通过且 run_bench 结论为 improved（覆盖全部 profile）时允许；保留工作区修改并保存为新的最优快照（不做 git 提交）。",
        {
            "type": "object",
            "properties": {
                "lesson": {"type": "string", "description": "本次实验的经验总结（改动要点、收益数据、适用条件）。"},
            },
            "required": ["lesson"],
        },
        "write",
        manager.keep_experiment,
    )
    registry.register_tool(
        "discard_experiment",
        "放弃当前实验：把工作区恢复为当前最优快照（会保存补丁以便查阅），并记录放弃原因。",
        {
            "type": "object",
            "properties": {
                "reason": {"type": "string", "description": "放弃原因（如：编译失败无法修复 / 正确性不通过 / 性能无提升或退化）。"},
            },
            "required": ["reason"],
        },
        "write",
        manager.discard_experiment,
    )
    registry.register_tool(
        "finish",
        "结束本次 Agent 任务（必须先处理完活动实验）。summary 需总结实验过程、结果与当前最优状态。",
        {
            "type": "object",
            "properties": {"summary": {"type": "string", "description": "最终总结。"}},
            "required": ["summary"],
        },
        "write",
        manager.finish,
    )
    registry.register_tool(
        "get_status",
        "查看当前实验状态：活动实验、构建/正确性/基准记录是否对当前工作区有效、当前最优。",
        {"type": "object", "properties": {}, "required": []},
        "read",
        manager.status,
    )
    registry.register_tool(
        "profile",
        "细粒度性能画像与确定性瓶颈诊断：采集指定 bench profile 的引擎阶段耗时（prefill TTFT/decode ITL/吞吐）、nsys（kernel 汇总、launch/sync/拷贝 API、H2D/D2H 字节、GPU 空闲间隙）、ncu（DRAM/SM 吞吐、occupancy、L2 命中）等，并返回带证据的瓶颈结论与优化方向。实验内有活动实验时要求 build 通过；无活动实验时针对当前最优状态。",
        {
            "type": "object",
            "properties": {
                "profile_name": {"type": "string", "description": "bench profile 名称（默认主 profile）。"},
                "modes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "可选：采集模式子集，如 ['engine','nsys'] 或 ['engine','nsys','ncu']；默认按平台自动选择。",
                },
            },
            "required": [],
        },
        "gpu",
        lambda profile_name=None, modes=None: manager.profile(profile_name, modes),
    )
    registry.register_tool(
        "repo_kb",
        "获取/刷新仓库知识索引：模型配置与权重估算、CLI 配置开关、关键代码锚点（生成循环/模型前向/注意力后端/模型文件等）。只读且低成本，建议在探索前先调用。",
        {
            "type": "object",
            "properties": {"refresh": {"type": "boolean", "description": "默认 false 使用缓存；代码大改后设 true 重建。"}},
            "required": [],
        },
        "read",
        lambda refresh=False: manager.repo_kb(refresh),
    )
