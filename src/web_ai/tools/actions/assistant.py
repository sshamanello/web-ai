"""User-assistance tool executor."""

from __future__ import annotations

from ..registry import ToolContext, ToolResult, registry
from ..schemas import AskUser


@registry.register("AskUser", AskUser)
def execute_ask_user(action: AskUser, context: ToolContext) -> ToolResult:
    return ToolResult(True, f"Asked user: {action.question}", {"question": action.question})
