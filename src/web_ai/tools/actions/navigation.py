"""Navigation-related tool executors."""

from __future__ import annotations

from typing import Any, Dict

from ..registry import ToolContext, ToolResult, registry
from ..schemas import Done, Goto


@registry.register("Goto", Goto)
def execute_goto(action: Goto, context: ToolContext) -> ToolResult:
    context.session.goto(action.url, timeout=30000)
    context.session.wait_for_idle(timeout_ms=15000)
    return ToolResult(True, f"Navigated to {action.url}", {"url": action.url})


@registry.register("Done", Done)
def execute_done(action: Done, context: ToolContext) -> ToolResult:
    return ToolResult(True, f"Task completed: {action.result}", {"result": action.result})
