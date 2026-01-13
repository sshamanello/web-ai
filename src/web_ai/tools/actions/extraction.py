"""Content extraction utility tools."""

from __future__ import annotations

from typing import Dict

from ..registry import ToolContext, ToolResult, registry
from ..schemas import ExtractVisibleText, GetPageInfo


@registry.register("ExtractVisibleText", ExtractVisibleText)
def execute_extract_visible_text(action: ExtractVisibleText, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for extraction")
    try:
        text = page.inner_text("body")
        if action.limit_chars:
            text = text[: action.limit_chars]
        return ToolResult(True, "Extracted visible text", {"text": text})
    except Exception as exc:
        return ToolResult(False, f"ExtractVisibleText failed: {exc}")


@registry.register("GetPageInfo", GetPageInfo)
def execute_get_page_info(action: GetPageInfo, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for info")
    try:
        info: Dict[str, str] = {"url": page.url, "title": page.title() or ""}
        return ToolResult(True, "Page info captured", {"info": info})
    except Exception as exc:
        return ToolResult(False, f"GetPageInfo failed: {exc}")
