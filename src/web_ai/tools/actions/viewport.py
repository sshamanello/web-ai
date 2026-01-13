"""Viewport control tools like scrolling and waiting."""

from __future__ import annotations

from ..registry import ToolContext, ToolResult, registry
from ..schemas import Scroll, WaitForIdle


@registry.register("Scroll", Scroll)
def execute_scroll(action: Scroll, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for scrolling")
    try:
        page.mouse.wheel(0, action.delta_y)
        context.session.wait_for_idle()
        return ToolResult(True, f"Scrolled by {action.delta_y}")
    except Exception as exc:
        return ToolResult(False, f"Scroll failed: {exc}")


@registry.register("WaitForIdle", WaitForIdle)
def execute_wait_for_idle(action: WaitForIdle, context: ToolContext) -> ToolResult:
    try:
        timeout = action.timeout_ms or 5000
        context.session.wait_for_idle(timeout_ms=timeout)
        return ToolResult(True, "Waited for idle")
    except Exception as exc:
        return ToolResult(False, f"WaitForIdle failed: {exc}")
