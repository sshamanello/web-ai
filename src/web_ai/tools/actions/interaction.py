"""Interaction-based tools that work with page elements."""

from __future__ import annotations

from typing import Optional, Sequence

from playwright.sync_api import Error
import re

from ..registry import ToolContext, ToolResult, registry
from ..schemas import Click, Press, Type


def _locate_element(context: ToolContext, index: int):
    return context.observation.element_by_index(index)


def _find_best_text_target(context: ToolContext) -> Optional[int]:
    candidates = []
    for elem in context.observation.elements:
        role = (elem.role or "").lower()
        if role not in ("textbox", "input", "combobox"):
            continue
        if not elem.enabled or not elem.visible:
            continue
        score = 0
        if elem.in_viewport:
            score += 2
        if role == "textbox":
            score += 2
        name = (elem.name or "").lower()
        if any(token in name for token in ("search", "поиск", "найти", "query")):
            score += 3
        candidates.append((score, elem.index))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _selector_looks_like_role(selector: str, roles: Sequence[str]) -> bool:
    cleaned = selector.strip().lower()
    return cleaned in roles or cleaned.startswith("role=")


def _click_element(element, page) -> None:
    try:
        if element.handle:
            element.handle.scroll_into_view_if_needed()
            element.handle.click()
        else:
            _click_by_bbox(element, page)
    except Error:
        if element.handle:
            bbox = element.bbox
            if bbox:
                element.handle.page.mouse.click(
                    bbox.x + bbox.width / 2, bbox.y + bbox.height / 2
                )
            else:
                element.handle.click(force=True)
        else:
            _click_by_bbox(element, page)


def _click_by_bbox(element, page) -> None:
    bbox = element.bbox
    if not bbox:
        return
    page.mouse.click(bbox.x + bbox.width / 2, bbox.y + bbox.height / 2)


@registry.register("Click", Click)
def execute_click(action: Click, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for clicking")
    if action.selector and re.fullmatch(r"\[\d+\]", action.selector.strip()):
        try:
            index = int(action.selector.strip()[1:-1])
            action = Click(index=index)
        except Exception:
            pass
    if action.selector:
        try:
            locator = page.locator(action.selector)
            locator.scroll_into_view_if_needed()
            locator.click()
            context.session.wait_for_idle()
            return ToolResult(True, f"Clicked via selector {action.selector}")
        except Exception as exc:
            return ToolResult(False, f"Selector click failed: {exc}")
    if action.index is None:
        return ToolResult(False, "Click action requires an element index")
    element = _locate_element(context, action.index)
    if element is None:
        return ToolResult(False, f"Element {action.index} not found")
    try:
        if element.handle:
            _click_element(element, page)
        elif element.bbox:
            page.mouse.click(
                element.bbox.x + element.bbox.width / 2,
                element.bbox.y + element.bbox.height / 2,
            )
        else:
            return ToolResult(False, f"Element {action.index} has no handle or bbox")
        context.session.wait_for_idle()
        return ToolResult(True, f"Clicked element {action.index}")
    except Exception as exc:
        return ToolResult(False, f"Click failed: {exc}")


@registry.register("Type", Type)
def execute_type(action: Type, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available for typing")
    if action.selector and re.fullmatch(r"\[\d+\]", action.selector.strip()):
        try:
            index = int(action.selector.strip()[1:-1])
            action = Type(index=index, text=action.text)
        except Exception:
            pass
    if action.selector and not _selector_looks_like_role(action.selector, ("textbox", "input", "combobox")):
        try:
            locator = page.locator(action.selector)
            locator.scroll_into_view_if_needed()
            locator.fill(action.text)
            return ToolResult(True, f"Typed via selector {action.selector}")
        except Exception as exc:  # noqa: BLE001; ensure we capture Playwright exceptions
            return ToolResult(False, f"Selector typing failed: {exc}")
    if action.index is None:
        inferred = _find_best_text_target(context)
        if inferred is not None:
            action = Type(index=inferred, text=action.text)
        else:
            return ToolResult(False, "Type action missing target element")
    element = _locate_element(context, action.index)
    if element is None:
        return ToolResult(False, f"Element {action.index} not found")
    try:
        if element.handle:
            element.handle.scroll_into_view_if_needed()
            element.handle.click()
            element.handle.fill(action.text)
        elif element.bbox:
            page.mouse.click(
                element.bbox.x + element.bbox.width / 2,
                element.bbox.y + element.bbox.height / 2,
            )
            page.keyboard.press("Control+A")
            page.keyboard.type(action.text)
        else:
            return ToolResult(False, f"Element {action.index} has no handle or bbox")
        if _looks_like_search_field(element.name):
            page.keyboard.press("Enter")
            context.session.wait_for_idle()
        if _looks_sensitive(element.name):
            return ToolResult(True, f"Typed into element {action.index} (sensitive)")
        return ToolResult(True, f"Typed into element {action.index}")
    except Exception as exc:
        return ToolResult(False, f"Type failed: {exc}")


@registry.register("Press", Press)
def execute_press(action: Press, context: ToolContext) -> ToolResult:
    page = context.session.page
    if page is None:
        return ToolResult(False, "No page available to press keys")
    try:
        page.keyboard.press(action.key)
        context.session.wait_for_idle()
        return ToolResult(True, f"Pressed key {action.key}")
    except Exception as exc:
        return ToolResult(False, f"Press failed: {exc}")


def _looks_sensitive(name: Optional[str]) -> bool:
    if not name:
        return False
    lowered = name.lower()
    tokens = ("password", "пароль", "cvv", "card", "otp", "код", "sms", "2fa")
    return any(token in lowered for token in tokens)


def _looks_like_search_field(name: Optional[str]) -> bool:
    if not name:
        return False
    lowered = name.lower()
    tokens = ("search", "поиск", "найти", "query")
    return any(token in lowered for token in tokens)
