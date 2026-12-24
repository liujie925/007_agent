"""Subprocess execution helpers with timeout, process-group kill and output caps."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass
class ExecResult:
    cmd: list[str] | str
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def combined(self) -> str:
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(self.stderr)
        return "\n".join(parts)


def run_cmd(
    cmd: Sequence[str] | str,
    *,
    cwd: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 120.0,
    input_text: str | None = None,
    shell: bool = False,
) -> ExecResult:
    """Run a command and always return an ExecResult (never raises on non-zero exit)."""
    full_env = os.environ.copy()
    if env:
        full_env.update({str(k): str(v) for k, v in env.items()})

    cmd_repr: list[str] | str = cmd if isinstance(cmd, str) else list(cmd)
    popen_kwargs: dict = dict(
        cwd=str(cwd) if cwd is not None else None,
        env=full_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    if shell:
        popen_kwargs["shell"] = True

    t0 = time.time()
    proc = subprocess.Popen(cmd_repr, **popen_kwargs)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        stdout, stderr = proc.communicate()
    duration = time.time() - t0
    return ExecResult(
        cmd=cmd_repr,
        exit_code=int(proc.returncode if proc.returncode is not None else -9),
        stdout=stdout or "",
        stderr=stderr or "",
        duration_s=duration,
        timed_out=timed_out,
    )


def truncate_middle(text: str, max_chars: int = 4000, tail_chars: int | None = None) -> str:
    """Truncate text keeping the head and (by default) a tail, marking the cut."""
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    if tail_chars is None:
        tail_chars = max_chars // 2
    head_chars = max_chars - tail_chars
    if head_chars <= 0:
        return text[-max_chars:]
    omitted = len(text) - head_chars - tail_chars
    return f"{text[:head_chars]}\n... [truncated {omitted} chars] ...\n{text[-tail_chars:]}"


def truncate_tail(text: str, max_chars: int = 4000) -> str:
    """Keep only the last max_chars characters (useful for build error logs)."""
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    return f"... [truncated {len(text) - max_chars} chars] ...\n" + text[-max_chars:]
