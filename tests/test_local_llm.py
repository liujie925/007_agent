"""Tests for local-model download and the InfiniLM-backed local LLM client."""

from __future__ import annotations

import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

from agent.config import LlmConfig, apply_platform_to_llm_config, load_task_config
from agent.llm import LLMClient, LLMError, LocalInfiniLMClient, build_local_server_cmd, create_llm_client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import download_model as dm  # noqa: E402


# --------------------------------------------------------------------------- model downloader
def test_is_model_complete_heuristics(tmp_path: Path):
    d = tmp_path / "model"
    d.mkdir()
    assert not dm.is_model_complete(d)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s-1.safetensors", "b": "s-2.safetensors"}}),
        encoding="utf-8",
    )
    # tokenizer files missing
    assert not dm.is_model_complete(d)
    (d / "tokenizer.json").write_text("tok", encoding="utf-8")
    # shards missing
    assert not dm.is_model_complete(d)
    (d / "s-1.safetensors").write_text("w", encoding="utf-8")
    (d / "s-2.safetensors").write_text("w", encoding="utf-8")
    assert dm.is_model_complete(d)

    # Manifest wins only when every recorded file matches its size.
    manifest = {
        "files": {
            "config.json": {"size": (d / "config.json").stat().st_size},
            "s-1.safetensors": {"size": 999},
        }
    }
    (d / dm.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    # Manifest mismatch falls back to the heuristic, which still passes.
    assert dm.is_model_complete(d)
    (d / "s-1.safetensors").unlink()
    assert not dm.is_model_complete(d)


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    data = b"0123456789abcdefghijklmnopqrstuvwxyz"

    def do_GET(self):  # noqa: N802
        rng = self.headers.get("Range")
        payload = self.data
        if rng and rng.startswith("bytes="):
            start = int(rng.split("=", 1)[1].split("-", 1)[0])
            payload = self.data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.data) - 1}/{len(self.data)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # noqa: D401
        pass


def test_download_one_resume_and_sha(tmp_path: Path):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_address[1]}"
        entry = {
            "path": "sub/file.bin",
            "size": len(_RangeHandler.data),
            "sha256": hashlib.sha256(_RangeHandler.data).hexdigest(),
        }
        local = tmp_path / "model"
        assert dm.download_one(endpoint, "Qwen/Qwen3.5-27B", "master", entry, local) is True
        target = local / "sub/file.bin"
        assert target.read_bytes() == _RangeHandler.data
        # already complete -> skipped
        assert dm.download_one(endpoint, "Qwen/Qwen3.5-27B", "master", entry, local) is False
        # truncated file resumes with Range
        target.write_bytes(_RangeHandler.data[:10])
        assert dm.download_one(endpoint, "Qwen/Qwen3.5-27B", "master", entry, local) is True
        assert target.read_bytes() == _RangeHandler.data
        # bad sha triggers failure (after retries exhausted)
        bad = dict(entry, sha256="0" * 64)
        target.unlink()
        with pytest.raises(RuntimeError):
            dm.download_one(endpoint, "Qwen/Qwen3.5-27B", "master", bad, local, retries=1)
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- local config/client
def _write_local_project(tmp_path: Path, platform: str = "mars", extra_local: str = "") -> Path:
    proj = tmp_path / "proj"
    env = tmp_path / "env"
    (proj / "configs" / "platforms").mkdir(parents=True)
    env.mkdir()
    (proj / "configs" / "platforms" / "mars.yaml").write_text(
        "name: mars\ndevice: mars\npython: \"{env_root}/.venv/bin/python\"\n"
        "env:\n  HPCC_PATH: /opt/hpcc\n  INFINI_ROOT: \"{env_root}/infini_stack\"\n"
        "build:\n  script: \"{project}/b.sh\"\n",
        encoding="utf-8",
    )
    (proj / "configs" / "task.yaml").write_text(
        f"env_root: {env}\nname: t\nrepo: \"{{env_root}}/InfiniLM\"\nmodel: /data/models/Qwen3-0.6B\n"
        "platform: mars\ngoal: g\nbench_profiles:\n  a:\n    args: []\n    repeats: 1\n",
        encoding="utf-8",
    )
    (proj / "configs" / "llm.yaml").write_text(
        "provider: infinilm-local\nmodel: /data/models/Qwen3.5-27B\nhost: 127.0.0.1\nport: 18000\n"
        "max_retries: 1\nbudget_cny: 1000.0\n"
        "extra_body:\n  chat_template_kwargs:\n    enable_thinking: false\n"
        "local:\n  tp: 1\n  dtype: bfloat16\n  tool_call_parser: qwen3_coder\n"
        "  max_cache_len: 32768\n  disable_prefix_caching: true\n"
        f"{extra_local}",
        encoding="utf-8",
    )
    return proj


def test_local_llm_config_inherits_platform_and_overrides(tmp_path: Path):
    proj = _write_local_project(
        tmp_path,
        extra_local="  platforms:\n    mars:\n      tp: 2\n      env:\n        EXTRA: \"1\"\n",
    )
    task = load_task_config(proj / "configs" / "task.yaml", project_root=proj)
    cfg = LlmConfig.from_yaml(proj / "configs" / "llm.yaml", project_root=proj, env_root=task.env_root)
    assert cfg.provider == "infinilm-local" and cfg.api_key == ""
    assert cfg.base_url == "http://127.0.0.1:18000/v1"
    assert cfg.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    apply_platform_to_llm_config(cfg, task.platform, task.repo_path)
    assert cfg.local["device"] == "mars"
    assert cfg.local["tp"] == 2
    assert cfg.local["python"].endswith(".venv/bin/python")
    assert cfg.local["env"]["HPCC_PATH"] == "/opt/hpcc"
    assert cfg.local["env"]["EXTRA"] == "1"
    assert cfg.local["cwd"] == str(task.repo_path)
    cmd = build_local_server_cmd(cfg)
    assert cmd[:4] == [cfg.local["python"], "-m", "infinilm.server.inference_server", "--model"]
    assert "/data/models/Qwen3.5-27B" in cmd
    for flag in ("--device", "mars", "--tp", "2", "--dtype", "bfloat16", "--tool-call-parser", "qwen3_coder", "--disable-prefix-caching"):
        assert flag in cmd
    assert "--max-cache-len" in cmd and "32768" in cmd


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload


class _FakeHttp:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, headers=None, json=None):
        self.calls.append({"url": url, "headers": headers or {}, "json": json})
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def close(self):
        pass


def test_llm_client_extra_body_and_nonretryable_protocol_error():
    cfg = LlmConfig(
        provider="infinilm-local",
        base_url="http://127.0.0.1:18000/v1",
        model="/data/models/Qwen3.5-27B",
        api_key="",
        max_retries=3,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    ok = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_status", "arguments": "{}"}}
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        "model": "Qwen3.5-27B",
    }
    client = LLMClient(cfg)
    fake = _FakeHttp([_FakeResponse(200, ok)])
    client._client = fake
    resp = client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "get_status"}}])
    req = fake.calls[0]
    assert "Authorization" not in req["headers"]
    assert req["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert req["json"]["tools"][0]["function"]["name"] == "get_status"
    assert resp.tool_calls[0]["function"]["name"] == "get_status"
    assert resp.cost_cny == 0.0

    # A 502 invalid_model_output must fail immediately (no retry loop).
    err = _FakeResponse(502, {"error": {"message": "Invalid arguments", "type": "invalid_model_output"}})
    client2 = LLMClient(cfg)
    fake2 = _FakeHttp([err])
    client2._client = fake2
    with pytest.raises(LLMError):
        client2.chat([{"role": "user", "content": "hi"}])
    assert len(fake2.calls) == 1


def test_local_client_reuses_running_server_and_factory(monkeypatch, capsys):
    cfg = LlmConfig(
        provider="infinilm-local",
        base_url="http://127.0.0.1:18000/v1",
        model="/data/models/Qwen3.5-27B",
        local={"auto_start": True, "host": "127.0.0.1", "port": 18000},
    )
    monkeypatch.setattr(LocalInfiniLMClient, "_server_alive", lambda self, timeout=2.0: True)
    client = create_llm_client(cfg)
    assert isinstance(client, LocalInfiniLMClient)
    assert client.server_started is False and client._proc is None
    assert "already-running InfiniLM server" in capsys.readouterr().out
    client.close()

    cfg_off = LlmConfig(provider="local", base_url="http://127.0.0.1:18000/v1", model="m", local={"auto_start": False})
    client_off = create_llm_client(cfg_off)
    assert isinstance(client_off, LocalInfiniLMClient) and client_off._proc is None
    client_off.close()
