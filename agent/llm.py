"""LLM clients: OpenAI-compatible HTTP gateway, Anthropic-compatible API, and local InfiniLM server."""

from __future__ import annotations

import atexit
import copy
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from .config import LlmConfig, is_local_llm_provider


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self) -> dict:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    content: str
    reasoning: str
    tool_calls: list[dict]
    usage: Usage
    model: str
    latency_s: float
    finish_reason: str = ""
    cost_cny: float = 0.0
    raw: dict = field(default_factory=dict)


def normalize_tool_calls(message: dict) -> list[dict]:
    calls = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args if args is not None else {}, ensure_ascii=False)
        calls.append(
            {
                "id": tc.get("id") or f"call_{i}",
                "type": "function",
                "function": {"name": fn.get("name", ""), "arguments": args},
            }
        )
    return calls


class LLMClient:
    def __init__(self, cfg: LlmConfig):
        self.cfg = cfg
        self.total_usage = Usage()
        self.calls = 0
        self.cost_cny = 0.0
        self._client = httpx.Client(timeout=httpx.Timeout(cfg.timeout_s, connect=20.0))

    def close(self) -> None:
        self._client.close()

    def budget_exceeded(self) -> bool:
        return self.cost_cny >= self.cfg.budget_cny

    def _price(self, usage: Usage) -> float:
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        fresh = usage.prompt_tokens - cached
        return (
            fresh / 1e6 * self.cfg.price_input_per_mtok
            + cached / 1e6 * self.cfg.price_cached_input_per_mtok
            + usage.completion_tokens / 1e6 * self.cfg.price_output_per_mtok
        )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.cfg.extra_body:
            for k, v in copy.deepcopy(self.cfg.extra_body).items():
                payload[k] = v

        url = f"{self.cfg.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        last_error = ""
        data: dict | None = None
        t0 = time.time()
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    break
                last_error = f"HTTP {resp.status_code}: {resp.text[:800]}"
                error_type = ""
                try:
                    body = resp.json()
                    if isinstance(body, dict) and isinstance(body.get("error"), dict):
                        error_type = str(body["error"].get("type") or "")
                except ValueError:
                    pass
                # A model-output protocol error will reproduce on retry with the same prompt.
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504) or (
                    error_type == "invalid_model_output"
                ):
                    raise LLMError(last_error)
            if attempt < self.cfg.max_retries:
                time.sleep(min(2.0 ** attempt, 8.0))
        if data is None:
            raise LLMError(f"LLM request failed after retries: {last_error}")

        choice = data["choices"][0]
        msg = choice.get("message") or {}
        u = data.get("usage") or {}
        details = u.get("prompt_tokens_details") or {}
        usage = Usage(
            prompt_tokens=int(u.get("prompt_tokens", 0) or 0),
            completion_tokens=int(u.get("completion_tokens", 0) or 0),
            cached_tokens=int(details.get("cached_tokens", 0) or 0),
            total_tokens=int(u.get("total_tokens", 0) or 0),
        )
        cost = self._price(usage)
        self.calls += 1
        self.total_usage.add(usage)
        self.cost_cny += cost
        return LLMResponse(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or "",
            tool_calls=normalize_tool_calls(msg),
            usage=usage,
            model=str(data.get("model", self.cfg.model)),
            latency_s=round(time.time() - t0, 3),
            finish_reason=str(choice.get("finish_reason", "")),
            cost_cny=cost,
            raw=data,
        )


# --------------------------------------------------------------------------- Anthropic-compatible
def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """Convert internal OpenAI-style messages into Anthropic (system, messages)."""
    system_parts: list[str] = []
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            text = _text_of(content)
            if text:
                system_parts.append(text)
            continue
        if role == "user":
            block = {"type": "text", "text": _text_of(content)}
            if out and out[-1]["role"] == "user":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            blocks: list[dict] = []
            text = _text_of(content)
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(parsed, dict):
                        parsed = {"value": parsed}
                except json.JSONDecodeError:
                    parsed = {"_invalid_json_arguments": raw_args}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"toolu_{len(blocks)}",
                        "name": fn.get("name", ""),
                        "input": parsed,
                    }
                )
            if not blocks:
                blocks.append({"type": "text", "text": "(no content)"})
            if out and out[-1]["role"] == "assistant":
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": "assistant", "content": blocks})
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id") or "",
                "content": _text_of(content),
            }
            if (
                out
                and out[-1]["role"] == "user"
                and all(b.get("type") == "tool_result" for b in out[-1]["content"])
            ):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        out.append({"role": "user", "content": [{"type": "text", "text": _text_of(content)}]})
    return "\n\n".join(system_parts), out


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    converted = []
    for t in tools:
        fn = t.get("function") or {}
        converted.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return converted


def parse_anthropic_response(data: dict) -> tuple[str, str, list[dict], Usage, str]:
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[dict] = []
    for block in data.get("content") or []:
        btype = block.get("type")
        if btype == "text":
            texts.append(block.get("text", ""))
        elif btype in ("thinking", "reasoning"):
            reasonings.append(block.get("thinking") or block.get("text") or "")
        elif btype == "tool_use":
            tool_calls.append(
                {
                    "id": block.get("id") or f"toolu_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                }
            )
    u = data.get("usage") or {}
    fresh_input = int(u.get("input_tokens", 0) or 0)
    output = int(u.get("output_tokens", 0) or 0)
    cache_read = int(u.get("cache_read_input_tokens", 0) or 0)
    cache_create = int(u.get("cache_creation_input_tokens", 0) or 0)
    prompt_total = fresh_input + cache_read + cache_create
    usage = Usage(
        prompt_tokens=prompt_total,
        completion_tokens=output,
        cached_tokens=cache_read,
        total_tokens=prompt_total + output,
    )
    return "".join(texts), "".join(reasonings), tool_calls, usage, str(data.get("stop_reason") or "")


class AnthropicLLMClient:
    """Minimal Anthropic Messages API client (used for DeepSeek's anthropic-compatible endpoint)."""

    def __init__(self, cfg: LlmConfig):
        self.cfg = cfg
        self.total_usage = Usage()
        self.calls = 0
        self.cost_cny = 0.0
        self._client = httpx.Client(timeout=httpx.Timeout(cfg.timeout_s, connect=20.0))

    def close(self) -> None:
        self._client.close()

    def budget_exceeded(self) -> bool:
        return self.cost_cny >= self.cfg.budget_cny

    def _price(self, usage: Usage) -> float:
        cached = min(usage.cached_tokens, usage.prompt_tokens)
        fresh = usage.prompt_tokens - cached
        return (
            fresh / 1e6 * self.cfg.price_input_per_mtok
            + cached / 1e6 * self.cfg.price_cached_input_per_mtok
            + usage.completion_tokens / 1e6 * self.cfg.price_output_per_mtok
        )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        system, anth_messages = to_anthropic_messages(messages)
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "messages": anth_messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = to_anthropic_tools(tools)

        url = f"{self.cfg.base_url.rstrip('/')}/v1/messages"
        headers = {
            "x-api-key": self.cfg.api_key,
            "Authorization": f"Bearer {self.cfg.api_key}",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        last_error = ""
        data: dict | None = None
        t0 = time.time()
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    break
                last_error = f"HTTP {resp.status_code}: {resp.text[:800]}"
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    raise LLMError(last_error)
            if attempt < self.cfg.max_retries:
                time.sleep(min(2.0 ** attempt, 8.0))
        if data is None:
            raise LLMError(f"LLM request failed after retries: {last_error}")

        content, reasoning, tool_calls, usage, stop_reason = parse_anthropic_response(data)
        cost = self._price(usage)
        self.calls += 1
        self.total_usage.add(usage)
        self.cost_cny += cost
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            usage=usage,
            model=str(data.get("model", self.cfg.model)),
            latency_s=round(time.time() - t0, 3),
            finish_reason=stop_reason,
            cost_cny=cost,
            raw=data,
        )


# --------------------------------------------------------------------------- local InfiniLM server
def _url_host_port(url: str) -> tuple[str, int]:
    parts = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return host, port


def build_local_server_cmd(cfg: LlmConfig) -> list[str]:
    """Build the `infinilm.server.inference_server` command for a local LLM config."""
    local = cfg.local or {}
    python = str(local.get("python") or sys.executable)
    module = str(local.get("server_module") or "infinilm.server.inference_server")
    model_path = str(local.get("model_path") or cfg.model)
    host, port = _url_host_port(cfg.base_url)
    host = str(local.get("host") or host)
    port = int(local.get("port") or port)
    cmd = [python, "-m", module, "--model", model_path, "--host", host, "--port", str(port)]
    if local.get("device"):
        cmd += ["--device", str(local["device"])]
    if local.get("tp") is not None:
        cmd += ["--tp", str(local["tp"])]
    if local.get("dtype"):
        cmd += ["--dtype", str(local["dtype"])]
    parser = local.get("tool_call_parser", "qwen3_coder")
    cmd += ["--tool-call-parser", str(parser)]
    if local.get("max_batch_size") is not None:
        cmd += ["--max-batch-size", str(local["max_batch_size"])]
    if local.get("max_cache_len") is not None:
        cmd += ["--max-cache-len", str(local["max_cache_len"])]
    if local.get("max_new_tokens") is not None:
        cmd += ["--max-new-tokens", str(local["max_new_tokens"])]
    if local.get("num_blocks") is not None:
        cmd += ["--num-blocks", str(local["num_blocks"])]
    if local.get("block_size") is not None:
        cmd += ["--block-size", str(local["block_size"])]
    if local.get("chunked_prefill_size") is not None:
        cmd += ["--chunked-prefill-size", str(local["chunked_prefill_size"])]
    if local.get("kv_cache_dtype"):
        cmd += ["--kv-cache-dtype", str(local["kv_cache_dtype"])]
    if local.get("attn_backend"):
        cmd += ["--attn", str(local["attn_backend"])]
    if local.get("weight_load_mode"):
        cmd += ["--weight-load-mode", str(local["weight_load_mode"])]
    if local.get("enable_paged_attn"):
        cmd.append("--enable-paged-attn")
    if local.get("enable_graph"):
        cmd.append("--enable-graph")
    if local.get("pre_transpose"):
        cmd.append("--pre-transpose")
    if local.get("enable_mixed_batching"):
        cmd.append("--enable-mixed-batching")
    disable_prefix = local.get("disable_prefix_caching")
    if disable_prefix is None and local.get("enable_prefix_caching") is False:
        disable_prefix = True
    if disable_prefix:
        cmd.append("--disable-prefix-caching")
    extra = local.get("extra_args") or []
    if isinstance(extra, str):
        extra = extra.split()
    cmd += [str(a) for a in extra]
    return cmd


class LocalInfiniLMClient(LLMClient):
    """Agent LLM client backed by the cloned InfiniLM inference server.

    On first use it checks `{base_url}/health`; if no server is listening it
    launches `python -m infinilm.server.inference_server` with the model and
    platform environment from the local config, waits for `/health`, then
    speaks OpenAI Chat Completions + tool calls to it. The launched server is
    stopped in `close()`; an already-running external server is left untouched.
    """

    def __init__(self, cfg: LlmConfig):
        super().__init__(cfg)
        self._proc: subprocess.Popen | None = None
        self._log_path: Path | None = None
        self._log_handle = None
        self._closed = False
        self.server_started = False
        atexit.register(self.close)
        if cfg.local.get("auto_start", True):
            self.ensure_server()

    def _health_url(self) -> str:
        local = self.cfg.local or {}
        if local.get("health_url"):
            return str(local["health_url"])
        base = self.cfg.base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/health"

    def _server_alive(self, timeout: float = 2.0) -> bool:
        try:
            return self._client.get(self._health_url(), timeout=timeout).status_code == 200
        except httpx.HTTPError:
            return False

    def _log_tail(self, max_chars: int = 2000) -> str:
        if not self._log_path or not self._log_path.is_file():
            return ""
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    def ensure_server(self) -> None:
        local = self.cfg.local or {}
        if self._server_alive():
            print(
                f"[local-llm] using already-running InfiniLM server at {self.cfg.base_url}",
                flush=True,
            )
            return
        if not local.get("auto_start", True):
            raise LLMError(
                f"Local InfiniLM server is not reachable at {self.cfg.base_url} (auto_start disabled)"
            )
        cmd = build_local_server_cmd(self.cfg)
        log_file = local.get("log_file")
        self._log_path = (
            Path(str(log_file))
            if log_file
            else Path(tempfile.gettempdir()) / "infinilm_llm_server.log"
        )
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in (local.get("env") or {}).items()})
        cwd = local.get("cwd") or None
        self._log_handle = open(self._log_path, "a", encoding="utf-8")
        self._log_handle.write(
            f"\n=== [local-llm] starting {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(cmd)}\n"
        )
        self._log_handle.flush()
        print(
            f"[local-llm] starting InfiniLM server: model={local.get('model_path') or self.cfg.model} "
            f"device={local.get('device')} tp={local.get('tp')} log={self._log_path}",
            flush=True,
        )
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                cwd=cwd,
                start_new_session=True,
            )
        except OSError as exc:
            self._close_log()
            raise LLMError(f"failed to launch InfiniLM server: {exc}") from exc

        timeout_s = float(local.get("startup_timeout_s", 1800))
        t0 = time.time()
        last_note = t0
        while time.time() - t0 < timeout_s:
            if self._server_alive():
                print(
                    f"[local-llm] InfiniLM server healthy after {time.time() - t0:.1f}s at {self.cfg.base_url}",
                    flush=True,
                )
                self.server_started = True
                return
            code = self._proc.poll()
            if code is not None:
                tail = self._log_tail()
                self._terminate_server()
                raise LLMError(f"InfiniLM server exited early (code {code}); log tail:\n{tail}")
            now = time.time()
            if now - last_note >= 15:
                print(f"[local-llm] waiting for InfiniLM server... {now - t0:.0f}s", flush=True)
                last_note = now
            time.sleep(1.0)
        tail = self._log_tail()
        self._terminate_server()
        raise LLMError(
            f"InfiniLM server did not become healthy within {timeout_s:.0f}s; log tail:\n{tail}"
        )

    def _close_log(self) -> None:
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    def _terminate_server(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        self._close_log()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._terminate_server()
        super().close()

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        try:
            return super().chat(
                messages, tools=tools, max_tokens=max_tokens, temperature=temperature
            )
        except LLMError as exc:
            if self._proc is not None and self._proc.poll() is not None:
                raise LLMError(
                    f"{exc}\n[local-llm] server exited (code {self._proc.poll()}); log tail:\n{self._log_tail()}"
                ) from exc
            raise


def create_llm_client(cfg: LlmConfig):
    provider = (cfg.provider or "").lower()
    if is_local_llm_provider(provider):
        return LocalInfiniLMClient(cfg)
    if provider in ("anthropic", "deepseek-anthropic", "anthropic-compatible"):
        return AnthropicLLMClient(cfg)
    return LLMClient(cfg)
