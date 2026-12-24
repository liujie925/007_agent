"""OpenAI-compatible Chat Completions client (external API gateway)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import LlmConfig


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

        url = f"{self.cfg.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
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
                if resp.status_code not in (408, 409, 429, 500, 502, 503, 504):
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


def create_llm_client(cfg: LlmConfig):
    provider = (cfg.provider or "").lower()
    if provider in ("anthropic", "deepseek-anthropic", "anthropic-compatible"):
        return AnthropicLLMClient(cfg)
    return LLMClient(cfg)
