"""Registry for tools that wrap Playwright operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Type

from pydantic import BaseModel

from ..browser.observe import Observation
from ..browser.session import BrowserSession


@dataclass
class ToolContext:
    session: BrowserSession
    observation: Observation


@dataclass
class ToolResult:
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class ToolEntry:
    name: str
    schema: Type[BaseModel]
    executor: Callable[[BaseModel, ToolContext], ToolResult]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolEntry] = {}

    def register(
        self, name: str, schema: Type[BaseModel]
    ) -> Callable[[Callable[[BaseModel, ToolContext], ToolResult]], Callable]:
        def decorator(func: Callable[[BaseModel, ToolContext], ToolResult]) -> Callable:
            key = name.lower()
            self._tools[key] = ToolEntry(name=name, schema=schema, executor=func)
            return func

        return decorator

    def execute(self, action: BaseModel, context: ToolContext) -> ToolResult:
        key = type(action).__name__.lower()
        entry = self._tools.get(key)
        if not entry:
            return ToolResult(False, f"Tool {type(action).__name__} is not registered")
        try:
            return entry.executor(action, context)
        except Exception as exc:
            return ToolResult(False, f"Tool {entry.name} failed: {exc}")

    def tool_names(self) -> list[str]:
        return [entry.name for entry in self._tools.values()]


registry = ToolRegistry()
