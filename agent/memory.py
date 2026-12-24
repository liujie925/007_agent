"""Run logging (trace/state/artifacts) and persistent memory (baseline/golden/best/experiments)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2, default=str))


class MemoryStore:
    """Persistent, cross-run memory stored under <project>/memory."""

    def __init__(self, root: Path):
        self.dir = Path(root) / "memory"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.dir / name

    def load_json(self, name: str, default: Any = None) -> Any:
        p = self._path(name)
        if not p.is_file():
            return default
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_json(self, name: str, obj: Any) -> None:
        _atomic_write_json(self._path(name), obj)

    def has_baseline(self) -> bool:
        return self._path("baseline.json").is_file() and self._path("golden.json").is_file()

    def load_baseline(self) -> dict | None:
        return self.load_json("baseline.json")

    def save_baseline(self, obj: dict) -> None:
        self.save_json("baseline.json", obj)

    def load_golden(self) -> dict | None:
        return self.load_json("golden.json")

    def save_golden(self, obj: dict) -> None:
        self.save_json("golden.json", obj)

    def load_best(self) -> dict | None:
        return self.load_json("best.json")

    def save_best(self, obj: dict) -> None:
        self.save_json("best.json", obj)

    def append_experiment(self, record: dict) -> None:
        p = self._path("experiments.jsonl")
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def load_experiments(self) -> list[dict]:
        p = self._path("experiments.jsonl")
        if not p.is_file():
            return []
        out = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return out


class RunLogger:
    """Per-run directory: trace.jsonl, state.json, messages.json, artifacts/, patches/."""

    def __init__(self, runs_dir: Path, run_id: str):
        self.run_id = run_id
        self.dir = Path(runs_dir) / run_id
        for sub in ("", "artifacts", "patches"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.trace_path = self.dir / "trace.jsonl"
        self.state_path = self.dir / "state.json"
        self.messages_path = self.dir / "messages.json"

    def log(self, event_type: str, **fields: Any) -> None:
        rec = {"ts": round(time.time(), 3), "type": event_type}
        rec.update(fields)
        with open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def save_state(self, state: dict) -> None:
        _atomic_write_json(self.state_path, state)

    def save_messages(self, messages: list[dict]) -> None:
        _atomic_write_json(self.messages_path, messages)

    @staticmethod
    def _safe_name(name: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
        return safe or "artifact"

    def write_artifact(self, name: str, text: str) -> str:
        safe = self._safe_name(name)
        path = self.dir / "artifacts" / safe
        _atomic_write_text(path, text)
        return str(path)

    def write_patch(self, name: str, text: str) -> str:
        safe = self._safe_name(name)
        if not safe.endswith(".diff") and not safe.endswith(".patch"):
            safe += ".diff"
        path = self.dir / "patches" / safe
        _atomic_write_text(path, text)
        return str(path)
