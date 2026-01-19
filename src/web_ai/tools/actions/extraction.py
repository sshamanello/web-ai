"""Content extraction utility tools."""

from __future__ import annotations

from typing import Dict, List

from ..registry import ToolContext, ToolResult, registry
from ..schemas import ExtractVisibleText, GetPageInfo


@registry.register("ExtractVisibleText", ExtractVisibleText)
def execute_extract_visible_text(action: ExtractVisibleText, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for extraction")
    try:
        text = page.inner_text("body")
        # Default to larger limit if not specified
        limit = action.limit_chars if action.limit_chars is not None else 10000
        text = text[:limit]
        links: List[Dict[str, str]] = []
        try:
            links = page.evaluate(
                """
                () => {
                    const anchors = Array.from(document.querySelectorAll('a[href]'));
                    const seen = new Set();
                    const results = [];
                    const getLabel = (node) => {
                        if (!node) return '';
                        const direct = (node.innerText || node.textContent || '').trim();
                        if (direct) return direct;
                        const attrs = [
                            node.getAttribute('aria-label'),
                            node.getAttribute('title'),
                            node.getAttribute('data-title'),
                            node.getAttribute('data-name'),
                        ];
                        for (const attr of attrs) {
                            if (attr) return attr.trim();
                        }
                        const img = node.querySelector && node.querySelector('img');
                        if (img) {
                            const alt = img.getAttribute('alt');
                            if (alt) return alt.trim();
                        }
                        return '';
                    };
                    for (const a of anchors) {
                        const href = a.getAttribute('href');
                        if (!href || seen.has(href)) continue;
                        const text = getLabel(a);
                        results.push({ text: text.slice(0, 120), href });
                        seen.add(href);
                        if (results.length >= 100) break;
                    }
                    return results;
                }
                """
            )
        except Exception:
            links = []
        return ToolResult(True, "Extracted visible text", {"text": text, "links": links})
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
