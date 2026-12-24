"""Code exploration and editing tools exposed to the LLM."""

from __future__ import annotations

import re
from pathlib import Path

from .context import AgentContext, format_metrics_table
from .exec import run_cmd, truncate_middle
from .registry import ToolRegistry, ToolResult


def _require_experiment(ctx: AgentContext) -> ToolResult | None:
    if not ctx.state.get("experiment"):
        return ToolResult(False, "No active experiment. Call start_experiment before modifying code.")
    return None


def _resolve_in_repo(repo: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    candidate = p if p.is_absolute() else (repo / p)
    resolved = candidate.resolve()
    repo_r = repo.resolve()
    if resolved != repo_r and repo_r not in resolved.parents:
        raise ValueError(f"path escapes repository: {rel_or_abs}")
    if ".git" in resolved.parts:
        raise ValueError(f"access to .git is not allowed: {rel_or_abs}")
    return resolved


_DIFF_PATH_RE = re.compile(r"^(?:diff --git a/(.+?) b/(.+?)|--- a/(.+?)(?:\t.*)?$|\+\+\+ b/(.+?)(?:\t.*)?$)")


def _extract_diff_paths(diff: str) -> list[str]:
    paths: list[str] = []
    for line in diff.splitlines():
        m = _DIFF_PATH_RE.match(line)
        if not m:
            continue
        for g in m.groups():
            if g and g not in ("/dev/null",):
                paths.append(g)
    # Preserve order, drop duplicates
    seen: set[str] = set()
    out = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def register_code_tools(registry: ToolRegistry, ctx: AgentContext) -> None:
    ws = ctx.workspace
    repo = ws.path
    task = ctx.task

    # ------------------------------------------------------------------ repo_overview
    def repo_overview() -> ToolResult:
        def names(path: Path, dirs_only: bool = False, limit: int = 80) -> list[str]:
            if not path.is_dir():
                return []
            items = []
            for p in sorted(path.iterdir(), key=lambda x: x.name):
                if p.name in (".git", "__pycache__", ".xmake", "build"):
                    continue
                if dirs_only and not p.is_dir():
                    continue
                items.append(p.name + ("/" if p.is_dir() else ""))
            suffix = [f"... (+{len(items) - limit} more)"] if len(items) > limit else []
            return items[:limit] + suffix

        lines = []
        lines.append(f"repo: {repo}")
        lines.append(f"git: branch={ws.current_branch()} head={ws.head()[:10]} dirty={not ws.is_clean()}")
        if ws.changed_files():
            lines.append(f"changed_files: {ws.changed_files()[:20]}")
        lines.append("top-level: " + " ".join(names(repo)))
        lines.append("csrc/: " + " ".join(names(repo / "csrc", dirs_only=True)))
        lines.append("csrc/models/: " + " ".join(names(repo / "csrc" / "models", dirs_only=True)))
        py_files = []
        py_root = repo / "python" / "infinilm"
        if py_root.is_dir():
            for p in sorted(py_root.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(py_root)
                if len(rel.parts) <= 2:
                    py_files.append(str(rel))
        lines.append("python/infinilm/: " + " ".join(py_files[:60]))
        lines.append("examples/: " + " ".join(names(repo / "examples")))
        lines.append("test/: " + " ".join(names(repo / "test", dirs_only=True)))
        for f in ("README.md", "MODELS.md", "docs/tool-calling.md"):
            if (repo / f).is_file():
                lines.append(f"doc: {f}")
        readme = repo / "README.md"
        if readme.is_file():
            head = "\n".join(readme.read_text(encoding="utf-8", errors="ignore").splitlines()[:25])
            lines.append("README head:\n" + head)
        lines.append("submodules: " + (", ".join(f"{s}@{sha[:10]}" for s, sha in ws.submodule_heads().items()) or "none"))
        lines.append("baseline metrics:\n" + format_metrics_table(ctx.state.get("baseline_metrics", {})))
        lines.append("current best metrics:\n" + format_metrics_table(ctx.state.get("best_metrics", {})))
        lines.append(f"primary profile: {task.primary_profile}; gates: {task.gates}")
        return ToolResult(True, "\n".join(lines))

    registry.register_tool(
        "repo_overview",
        "查看仓库结构与当前状态概览（目录、模型实现、文档、git 状态、基线/最优指标）。",
        {"type": "object", "properties": {}, "required": []},
        "read",
        repo_overview,
    )

    # ------------------------------------------------------------------ search_code
    def search_code(pattern: str, path_prefix: str = "", max_results: int = 30) -> ToolResult:
        try:
            re.compile(pattern)
        except re.error as exc:
            return ToolResult(False, f"Invalid regex pattern: {exc}")
        max_results = max(1, min(int(max_results), 100))
        roots: list[tuple[Path, str]] = [(repo, "")]
        for s in ws.submodules:
            roots.append((repo / s, s + "/"))
        if path_prefix:
            selected = None
            for s in ws.submodules:
                if path_prefix.startswith(s + "/"):
                    selected = (repo / s, s + "/")
                    break
            if selected is None:
                selected = (repo, "")
            roots = [selected]
        matches: list[str] = []
        truncated = False
        for root, prefix in roots:
            sub_prefix = path_prefix[len(prefix):] if (prefix and path_prefix.startswith(prefix)) else path_prefix
            cmd = ["git", "grep", "-n", "-I", "-E", "-e", pattern]
            if sub_prefix:
                cmd += ["--", sub_prefix]
            res = run_cmd(cmd, cwd=root, timeout=60)
            if res.exit_code not in (0, 1):
                return ToolResult(False, f"git grep failed: {res.stderr.strip()[:500]}")
            for line in res.stdout.splitlines():
                if len(matches) >= max_results:
                    truncated = True
                    break
                text = prefix + line
                if len(text) > 300:
                    text = text[:300] + "…"
                matches.append(text)
            if truncated:
                break
        header = f"{len(matches)} match(es)" + (" (truncated; narrow the pattern or path)" if truncated else "")
        body = "\n".join(matches) if matches else "(no matches)"
        return ToolResult(True, f"{header} for {pattern!r}:\n{body}", data={"count": len(matches)})

    registry.register_tool(
        "search_code",
        "用正则表达式在仓库（含已初始化的 InfiniCore 子模块）中搜索代码，返回 path:line:text。",
        {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "扩展正则表达式（git grep -E）。"},
                "path_prefix": {"type": "string", "description": "可选路径前缀过滤，如 csrc/models/qwen3。"},
                "max_results": {"type": "integer", "description": "最多返回的匹配行数（默认 30，上限 100）。"},
            },
            "required": ["pattern"],
        },
        "read",
        search_code,
    )

    # ------------------------------------------------------------------ read_file
    def read_file(path: str, start_line: int = 1, end_line: int = 120) -> ToolResult:
        try:
            resolved = _resolve_in_repo(repo, path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        if not resolved.is_file():
            return ToolResult(False, f"Not a file: {path}")
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line))
        end = min(int(end_line), total, start + 149)
        if start > total:
            return ToolResult(False, f"start_line {start} beyond end of file ({total} lines)")
        shown = []
        for i in range(start, end + 1):
            text = lines[i - 1]
            if len(text) > 300:
                text = text[:300] + "…"
            shown.append(f"{i:5d}\t{text}")
        header = f"{path} (lines {start}-{end} of {total}):"
        return ToolResult(True, header + "\n" + "\n".join(shown), data={"total_lines": total})

    registry.register_tool(
        "read_file",
        "读取仓库内文件的指定行范围（带行号，单次最多 150 行；请用精确范围减少上下文消耗）。",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对仓库根目录的路径。"},
                "start_line": {"type": "integer", "description": "起始行号（从 1 开始）。"},
                "end_line": {"type": "integer", "description": "结束行号（含）。"},
            },
            "required": ["path"],
        },
        "read",
        read_file,
    )

    # ------------------------------------------------------------------ apply_patch
    def apply_patch(diff: str) -> ToolResult:
        guard = _require_experiment(ctx)
        if guard:
            return guard
        if not diff.strip():
            return ToolResult(False, "Empty diff.")
        paths = _extract_diff_paths(diff)
        if not paths:
            return ToolResult(
                False,
                "No file paths found in diff; provide a standard unified diff (diff --git a/... b/... / --- a/... / +++ b/...).",
            )
        target_root = repo
        target_text = diff
        matched_sub = None
        for s in ws.submodules:
            if all(p.startswith(s + "/") for p in paths):
                matched_sub = s
                break
        if matched_sub:
            if any(not p.startswith(matched_sub + "/") for p in paths):
                return ToolResult(False, "Patch mixes submodule and non-submodule paths; split into separate patches.")
            target_root = repo / matched_sub
            target_text = diff.replace(f"a/{matched_sub}/", "a/").replace(f"b/{matched_sub}/", "b/")
            rel_paths = [p[len(matched_sub) + 1:] for p in paths]
        else:
            if any(p.startswith(s + "/") for s in ws.submodules for p in paths):
                return ToolResult(False, "Patch mixes submodule and non-submodule paths; split into separate patches.")
            rel_paths = paths
        for rel in rel_paths:
            try:
                _resolve_in_repo(target_root, rel)
            except ValueError as exc:
                return ToolResult(False, str(exc))
        chk = run_cmd(
            ["git", "apply", "--check", "--whitespace=nowarn", "-"],
            cwd=target_root,
            input_text=target_text,
            timeout=60,
        )
        if not chk.ok:
            return ToolResult(False, f"git apply --check failed:\n{chk.stderr.strip()[:1500]}")
        res = run_cmd(
            ["git", "apply", "--whitespace=nowarn", "-"],
            cwd=target_root,
            input_text=target_text,
            timeout=60,
        )
        if not res.ok:
            return ToolResult(False, f"git apply failed:\n{res.stderr.strip()[:1500]}")
        stat = ws.diff_stat()
        return ToolResult(
            True,
            f"Patch applied to {', '.join(rel_paths[:20])}.\nCurrent diff stat:\n{truncate_middle(stat, 2000)}",
            data={"files": rel_paths},
        )

    registry.register_tool(
        "apply_patch",
        "对仓库应用 unified diff 补丁（修改代码前必须先 start_experiment）。",
        {
            "type": "object",
            "properties": {"diff": {"type": "string", "description": "标准 unified diff 文本。"}},
            "required": ["diff"],
        },
        "write",
        apply_patch,
    )

    # ------------------------------------------------------------------ edit_file
    def edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> ToolResult:
        guard = _require_experiment(ctx)
        if guard:
            return guard
        if not old_string:
            return ToolResult(False, "old_string must not be empty.")
        try:
            resolved = _resolve_in_repo(repo, path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        if not resolved.is_file():
            return ToolResult(False, f"Not a file: {path}")
        text = resolved.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_string)
        if count == 0:
            return ToolResult(False, f"old_string not found in {path}. Read the file again and copy the exact text.")
        if count > 1 and not replace_all:
            return ToolResult(
                False,
                f"old_string occurs {count} times in {path}; provide more context or set replace_all=true.",
            )
        new_text = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        resolved.write_text(new_text, encoding="utf-8")
        stat = ws.diff_stat()
        return ToolResult(
            True,
            f"Edited {path} ({count if replace_all else 1} replacement(s)).\nCurrent diff stat:\n{truncate_middle(stat, 2000)}",
            data={"path": path, "replacements": count if replace_all else 1},
        )

    registry.register_tool(
        "edit_file",
        "在仓库内文件中把 old_string 精确替换为 new_string（比 apply_patch 更简单可靠；修改前必须先 start_experiment）。",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对仓库根目录的文件路径。"},
                "old_string": {"type": "string", "description": "要被替换的原文（必须与文件内容完全一致，包含空白与缩进）。"},
                "new_string": {"type": "string", "description": "替换后的新文本。"},
                "replace_all": {"type": "boolean", "description": "是否替换所有出现（默认 false，要求唯一匹配）。"},
            },
            "required": ["path", "old_string", "new_string"],
        },
        "write",
        edit_file,
    )

    # ------------------------------------------------------------------ git read-only
    def git_diff() -> ToolResult:
        stat = ws.diff_stat() or "(no changes)"
        diff = ws.diff_text()
        body = truncate_middle(diff, 8000, tail_chars=3000) if diff else "(no diff)"
        return ToolResult(True, f"diff stat:\n{stat}\n\n{diff if len(diff) <= 7000 else body}")

    registry.register_tool(
        "git_diff",
        "查看当前工作区（相对最优分支）的未提交改动（diff stat 与内容）。",
        {"type": "object", "properties": {}, "required": []},
        "read",
        git_diff,
    )

    def git_status() -> ToolResult:
        lines = [
            f"branch: {ws.current_branch()}",
            f"head: {ws.head()}",
            f"clean: {ws.is_clean()}",
            f"changed: {ws.changed_files()[:30]}",
            f"submodules: {ws.submodule_heads()}",
        ]
        return ToolResult(True, "\n".join(lines))

    registry.register_tool(
        "git_status",
        "查看当前 git 分支、HEAD、改动文件与子模块状态。",
        {"type": "object", "properties": {}, "required": []},
        "read",
        git_status,
    )
