"""Tool registry: JSON-schema validated tools exposed to the LLM via function calling."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import jsonschema


@dataclass
class ToolResult:
    ok: bool
    summary: str
    data: dict | None = None
    artifacts: list[str] = field(default_factory=list)

    def to_model_text(self, max_chars: int = 3500) -> str:
        payload = {"ok": self.ok, "summary": self.summary}
        if self.data is not None:
            payload["data"] = self.data
        if self.artifacts:
            payload["artifacts"] = self.artifacts
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            # Keep JSON valid by putting the truncated summary back as plain text.
            payload = {
                "ok": self.ok,
                "summary": self.summary[: max(500, max_chars - 600)] + "... [truncated, see artifacts]",
                "artifacts": self.artifacts,
            }
            text = json.dumps(payload, ensure_ascii=False, default=str)
        return text

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "artifacts": self.artifacts,
        }


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., ToolResult]
    side_effect: str = "read"  # read | write | exec | gpu


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def register_tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        side_effect: str,
        func: Callable[..., ToolResult],
    ) -> None:
        self.register(Tool(name, description, parameters, func, side_effect))

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        side_effect: str = "read",
    ) -> Callable:
        def decorator(func: Callable[..., ToolResult]) -> Callable:
            self.register(Tool(name, description, parameters, func, side_effect))
            return func

        return decorator

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict]:
        """OpenAI Chat Completions `tools` array."""
        out = []
        for t in self._tools.values():
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
            )
        return out

    def execute(self, name: str, arguments: str | dict | None) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"Unknown tool: {name}. Available: {', '.join(self._tools)}")
        if arguments is None or arguments == "":
            args: Any = {}
        elif isinstance(arguments, str):
            try:
                args = json.loads(arguments)
            except json.JSONDecodeError as exc:
                return ToolResult(False, f"Invalid JSON arguments for {name}: {exc}")
        else:
            args = arguments
        if not isinstance(args, dict):
            return ToolResult(False, f"Arguments for {name} must be a JSON object")
        try:
            jsonschema.validate(instance=args, schema=tool.parameters)
        except jsonschema.ValidationError as exc:
            return ToolResult(False, f"Invalid arguments for {name}: {exc.message}")
        try:
            result = tool.func(**args)
        except Exception as exc:  # noqa: BLE001 - tool errors are reported back to the LLM
            return ToolResult(False, f"{type(exc).__name__}: {exc}")
        if not isinstance(result, ToolResult):
            return ToolResult(False, f"Tool {name} returned unexpected type {type(result).__name__}")
        return result
