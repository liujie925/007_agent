"""Git workspace management: experiment branches, revision fingerprinting, rollback."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from .exec import ExecResult, run_cmd


class GitError(RuntimeError):
    pass


class Workspace:
    """A git repo plus optionally initialized submodule repos (e.g. third_party/InfiniCore)."""

    def __init__(self, path: str | Path, submodules: tuple[str, ...] = ("third_party/InfiniCore",)):
        self.path = Path(path).resolve()
        if not (self.path / ".git").exists():
            raise GitError(f"{self.path} is not a git repository")
        self.submodules = [s for s in submodules if self._is_git_repo(self.path / s)]

    @staticmethod
    def _is_git_repo(path: Path) -> bool:
        if not path.is_dir():
            return False
        res = run_cmd(["git", "rev-parse", "--is-inside-work-tree"], cwd=path, timeout=30)
        return res.ok and res.stdout.strip() == "true"

    # ------------------------------------------------------------------ git plumbing
    def git(self, *args, cwd: Path | None = None, input_text: str | None = None, timeout: int = 120, check: bool = True) -> ExecResult:
        res = run_cmd(
            ["git", *[str(a) for a in args]],
            cwd=self.path if cwd is None else cwd,
            timeout=timeout,
            input_text=input_text,
        )
        if check and not res.ok:
            raise GitError(f"git {' '.join(str(a) for a in args)} failed ({res.exit_code}): {res.stderr.strip()[:800]}")
        return res

    # ------------------------------------------------------------------ read-only
    def head(self, rev: str = "HEAD") -> str:
        return self.git("rev-parse", rev).stdout.strip()

    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()

    def status_porcelain(self, cwd: Path | None = None) -> list[str]:
        out = self.git("status", "--porcelain", cwd=cwd, check=False).stdout
        return [line for line in out.splitlines() if line.strip()]

    def is_clean(self) -> bool:
        if self.status_porcelain():
            return False
        return all(not self.status_porcelain(cwd=self.path / s) for s in self.submodules)

    def changed_files(self) -> list[str]:
        files: list[str] = []
        for root, prefix in [(self.path, "")] + [(self.path / s, s + "/") for s in self.submodules]:
            for line in self.status_porcelain(cwd=root):
                path = line[3:].strip()
                if " -> " in path:
                    path = path.split(" -> ", 1)[1]
                files.append(prefix + path)
        return files

    def submodule_heads(self) -> dict[str, str]:
        heads = {}
        for s in self.submodules:
            res = self.git("rev-parse", "HEAD", cwd=self.path / s, check=False)
            if res.ok:
                heads[s] = res.stdout.strip()
        return heads

    def _untracked(self, cwd: Path) -> list[str]:
        out = self.git("ls-files", "--others", "--exclude-standard", cwd=cwd, check=False).stdout
        return [line for line in out.splitlines() if line.strip()]

    def diff_text(self) -> str:
        parts: list[str] = []
        main = self.git("diff", "HEAD", check=False).stdout
        if main.strip():
            parts.append(main)
        for s in self.submodules:
            sub = self.git("diff", "HEAD", cwd=self.path / s, check=False).stdout
            if sub.strip():
                parts.append(f"# submodule {s}\n{sub}")
        return "".join(p if p.endswith("\n") else p + "\n" for p in parts)

    def diff_stat(self) -> str:
        parts: list[str] = []
        main = self.git("diff", "HEAD", "--stat", check=False).stdout.rstrip()
        if main:
            parts.append(main)
        for s in self.submodules:
            sub = self.git("diff", "HEAD", "--stat", cwd=self.path / s, check=False).stdout.rstrip()
            if sub:
                parts.append(f"[submodule {s}]\n{sub}")
        return "\n".join(parts)

    def revision(self) -> str:
        """Content fingerprint of the whole workspace (superproject + submodules).

        Two working trees with the same revision have identical tracked diffs,
        untracked non-ignored files and submodule states.
        """
        h = hashlib.sha1()
        h.update(b"head:" + self.head().encode())
        h.update(b"diff:" + self.diff_text().encode())
        for root, label in [(self.path, ".")] + [(self.path / s, s) for s in self.submodules]:
            head = self.git("rev-parse", "HEAD", cwd=root, check=False).stdout.strip()
            h.update(f"sub:{label}:{head}".encode())
            for rel in self._untracked(root):
                h.update(b"untracked:" + rel.encode())
                f = root / rel
                try:
                    if f.is_file():
                        h.update(hashlib.sha1(f.read_bytes()).digest())
                except OSError:
                    pass
        return h.hexdigest()

    # ------------------------------------------------------------------ mutations
    def create_branch(self, branch: str, start_ref: str) -> None:
        self.git("checkout", "-b", branch, start_ref)

    def checkout_branch(self, branch: str) -> None:
        self.git("checkout", "-f", branch)

    def reset_hard(self, rev: str) -> None:
        self.git("reset", "--hard", rev)

    def clean_untracked(self) -> None:
        self.git("clean", "-fd")
        for s in self.submodules:
            self.git("clean", "-fd", cwd=self.path / s, check=False)

    def reset_submodules(self, heads: dict[str, str]) -> None:
        for s, sha in heads.items():
            sub = self.path / s
            if not sub.is_dir():
                continue
            self.git("reset", "--hard", sha, cwd=sub)
            self.git("clean", "-fd", cwd=sub, check=False)

    def commit_all(self, message: str) -> str:
        # Commit submodule edits first so the superproject records the new gitlink.
        for s in self.submodules:
            sub = self.path / s
            if self.status_porcelain(cwd=sub):
                self.git("add", "-A", cwd=sub)
                self.git("commit", "-m", f"{message} [submodule {s}]", cwd=sub)
        if not self.status_porcelain():
            raise GitError("nothing to commit")
        self.git("add", "-A")
        self.git("commit", "-m", message)
        return self.head()

    def delete_branch(self, branch: str) -> None:
        self.git("branch", "-D", branch, check=False)


    # ------------------------------------------------------------------ snapshots (no git commits)
    def snapshot(self, dest: str | Path) -> dict:
        """Save the working-tree state (tracked edits, deletions, untracked files) into dest.

        No commit is created. Restoring a snapshot brings back exactly the saved files.
        """
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        files_dir = dest / "files"
        files_dir.mkdir(parents=True)
        saved: list[str] = []
        deleted: list[str] = []
        roots = [(self.path, "")] + [(self.path / s, s + "/") for s in self.submodules]
        for root, prefix in roots:
            diff_out = self.git("diff", "HEAD", "--name-status", cwd=root, check=False).stdout
            for line in diff_out.splitlines():
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                status, paths = parts[0], parts[1:]
                if status.startswith("D"):
                    deleted.append(prefix + paths[0])
                    continue
                for rel in paths:
                    src = root / rel
                    if not src.is_file():
                        continue
                    key = prefix + rel
                    dst = files_dir / key
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    saved.append(key)
            for rel in self._untracked(root):
                src = root / rel
                if not src.is_file():
                    continue
                key = prefix + rel
                dst = files_dir / key
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                if key not in saved:
                    saved.append(key)
        meta = {
            "head": self.head(),
            "submodules": self.submodule_heads(),
            "files": sorted(set(saved)),
            "deleted": sorted(set(deleted)),
            "created_at": time.time(),
        }
        (dest / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    def restore(self, snapshot_dir: str | Path) -> dict:
        """Reset the workspace to base HEAD and re-apply the files stored in snapshot_dir."""
        snapshot_dir = Path(snapshot_dir)
        meta_path = snapshot_dir / "meta.json"
        if not meta_path.is_file():
            raise GitError(f"snapshot meta not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.reset_hard(meta.get("head", "HEAD"))
        self.clean_untracked()
        self.reset_submodules(meta.get("submodules") or {})
        for rel in meta.get("deleted", []):
            p = self.path / rel
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
        files_dir = snapshot_dir / "files"
        for rel in meta.get("files", []):
            src = files_dir / rel
            dst = self.path / rel
            if not src.is_file():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return meta
