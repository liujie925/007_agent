"""Configuration loading for 007_agent."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_DIR_NAME = "007_agent_env"


def default_env_root(project_root: Path = PROJECT_ROOT) -> Path:
    """External runtime environment directory (InfiniLM checkout, InfiniCore stack, venv, secrets).

    Defaults to a sibling directory `<parent>/007_agent_env`; override with $AGENT_ENV_ROOT.
    """
    env = os.environ.get("AGENT_ENV_ROOT")
    if env:
        return Path(env).resolve()
    return (Path(project_root).resolve().parent / DEFAULT_ENV_DIR_NAME).resolve()


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


def _fmt(value: Any, ctx: dict[str, str]) -> Any:
    if isinstance(value, str):
        return value.format(**ctx)
    if isinstance(value, list):
        return [_fmt(v, ctx) for v in value]
    if isinstance(value, dict):
        return {k: _fmt(v, ctx) for k, v in value.items()}
    return value


@dataclass
class LlmConfig:
    provider: str
    base_url: str
    model: str
    api_key: str
    temperature: float = 0.2
    max_tokens: int = 4096
    timeout_s: int = 180
    max_retries: int = 3
    price_input_per_mtok: float = 0.0
    price_cached_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    budget_cny: float = 10.0

    @classmethod
    def from_yaml(cls, path: Path, project_root: Path = PROJECT_ROOT, env_root: Path | None = None) -> "LlmConfig":
        env_root = Path(env_root) if env_root else default_env_root(project_root)
        raw = _fmt(_load_yaml(path), {"project": str(project_root), "env_root": str(env_root)})
        key = ""
        env_name = raw.get("api_key_env")
        if env_name:
            key = os.environ.get(env_name, "").strip()
        if not key:
            key_file = raw.get("api_key_file")
            if key_file:
                kf = Path(key_file)
                if not kf.is_absolute():
                    kf = project_root / kf
                if kf.is_file():
                    m = re.search(r"sk-[A-Za-z0-9_-]+", kf.read_text(encoding="utf-8", errors="ignore"))
                    if m:
                        key = m.group(0)
        if not key:
            raise ValueError(
                f"No API key found: set ${env_name or 'DASHSCOPE_API_KEY'} or put it in {raw.get('api_key_file')}"
            )
        pricing = raw.get("pricing_cny_per_mtok") or {}
        return cls(
            provider=str(raw.get("provider", "openai-compatible")),
            base_url=str(raw["base_url"]).rstrip("/"),
            model=str(raw["model"]),
            api_key=key,
            temperature=float(raw.get("temperature", 0.2)),
            max_tokens=int(raw.get("max_tokens", 4096)),
            timeout_s=int(raw.get("timeout_s", 180)),
            max_retries=int(raw.get("max_retries", 3)),
            price_input_per_mtok=float(pricing.get("input", 0.0)),
            price_cached_input_per_mtok=float(pricing.get("cached_input", pricing.get("input", 0.0))),
            price_output_per_mtok=float(pricing.get("output", 0.0)),
            budget_cny=float(raw.get("budget_cny", 10.0)),
        )


@dataclass
class PlatformConfig:
    name: str
    device: str
    python: str
    env: dict[str, str]
    build_script: str
    build_env: dict[str, str]
    build_timeout_s: int = 1800
    profiler: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path, project_root: Path = PROJECT_ROOT, env_root: Path | None = None) -> "PlatformConfig":
        env_root = Path(env_root) if env_root else default_env_root(project_root)
        raw = _fmt(_load_yaml(path), {"project": str(project_root), "env_root": str(env_root)})
        build = raw.get("build") or {}
        return cls(
            name=str(raw["name"]),
            device=str(raw.get("device", "nvidia")),
            python=str(raw["python"]),
            env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
            build_script=str(build["script"]),
            build_env={str(k): str(v) for k, v in (build.get("env") or {}).items()},
            build_timeout_s=int(build.get("timeout_s", 1800)),
            profiler=dict(raw.get("profiler") or {}),
            hardware=dict(raw.get("hardware") or {}),
        )


@dataclass
class BenchProfile:
    name: str
    args: list[str]
    repeats: int


@dataclass
class TaskConfig:
    name: str
    goal: str
    project_root: Path
    env_root: Path
    task_path: Path
    repo_path: Path
    model: str
    platform: PlatformConfig
    constraints: list[str]
    prompts_file: Path
    max_new_tokens: int
    bench_prompt: str
    primary_profile: str
    bench_profiles: dict[str, BenchProfile]
    gates: dict
    budget: dict

    def resolve(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.project_root / p)


def load_platform(project_root: Path, name: str, env_root: Path | None = None) -> PlatformConfig:
    return PlatformConfig.from_yaml(
        project_root / "configs" / "platforms" / f"{name}.yaml", project_root, env_root
    )


def load_task_config(
    path: Path | str, project_root: Path = PROJECT_ROOT, env_root: Path | None = None
) -> TaskConfig:
    path = Path(path)
    if not path.is_absolute():
        path = project_root / path
    raw_peek = _load_yaml(path)
    if env_root is None:
        if raw_peek.get("env_root"):
            cand = Path(str(raw_peek["env_root"]))
            env_root = cand if cand.is_absolute() else (project_root / cand)
        else:
            env_root = default_env_root(project_root)
    env_root = Path(env_root).resolve()
    raw = _fmt(raw_peek, {"project": str(project_root), "env_root": str(env_root)})
    platform = load_platform(project_root, str(raw.get("platform", "nvidia")), env_root)
    profiles: dict[str, BenchProfile] = {}
    for pname, pcfg in (raw.get("bench_profiles") or {}).items():
        profiles[pname] = BenchProfile(
            name=pname,
            args=[str(a) for a in pcfg.get("args", [])],
            repeats=int(pcfg.get("repeats", 1)),
        )
    if not profiles:
        raise ValueError(f"{path}: bench_profiles must not be empty")
    primary = str(raw.get("primary_profile", next(iter(profiles))))
    if primary not in profiles:
        raise ValueError(f"{path}: primary_profile {primary!r} is not in bench_profiles")

    def _abs(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else project_root / pp

    return TaskConfig(
        name=str(raw.get("name", path.stem)),
        goal=str(raw.get("goal", "")).strip(),
        project_root=project_root,
        env_root=env_root,
        task_path=path,
        repo_path=_abs(str(raw.get("repo", "InfiniLM"))),
        model=str(raw["model"]),
        platform=platform,
        constraints=[str(c) for c in raw.get("constraints") or []],
        prompts_file=_abs(str(raw.get("prompts_file", "configs/prompts.jsonl"))),
        max_new_tokens=int(raw.get("max_new_tokens", 32)),
        bench_prompt=str(raw.get("bench_prompt", "Explain the theory of relativity in simple terms.")),
        primary_profile=primary,
        bench_profiles=profiles,
        gates=dict(raw.get("gates") or {}),
        budget=dict(raw.get("budget") or {}),
    )
