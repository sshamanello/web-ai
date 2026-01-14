"""Interaction-based tools that work with page elements."""

from __future__ import annotations

from typing import Optional

from playwright.sync_api import Error
import re

from ..registry import ToolContext, ToolResult, registry
from ..schemas import Click, Press, Type


def _locate_element(context: ToolContext, index: int):
    return context.observation.element_by_index(index)


def _click_element(element) -> None:
    try:
        element.handle.scroll_into_view_if_needed()
        element.handle.click()
    except Error:
        bbox = element.bbox
        if bbox:
            element.handle.page.mouse.click(
                bbox.x + bbox.width / 2, bbox.y + bbox.height / 2
            )
        else:
            element.handle.click(force=True)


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
        _click_element(element)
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
    if action.selector:
        try:
            locator = page.locator(action.selector)
            locator.scroll_into_view_if_needed()
            locator.fill(action.text)
            return ToolResult(True, f"Typed via selector {action.selector}")
        except Exception as exc:  # noqa: BLE001; ensure we capture Playwright exceptions
            return ToolResult(False, f"Selector typing failed: {exc}")
    element = _locate_element(context, action.index)
    if element is None:
        return ToolResult(False, f"Element {action.index} not found")
    try:
        element.handle.scroll_into_view_if_needed()
        element.handle.click()
        element.handle.fill(action.text)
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
