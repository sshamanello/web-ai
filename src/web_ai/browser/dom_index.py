"""Create a structured index of interactive elements for observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from playwright.sync_api import ElementHandle, Page


@dataclass
class Bbox:
    x: float
    y: float
    width: float
    height: float


@dataclass
class ObservationElement:
    index: int
    handle: ElementHandle
    role: str
    name: str
    tag: str
    state: Dict[str, Any]
    bbox: Optional[Bbox]
    scope_hint: Optional[str]
    visible: bool
    enabled: bool

    def signature(self) -> str:
        return f"{self.role}|{self.name}|{self.tag}"


def _scope_hint(handle: ElementHandle) -> Optional[str]:
    try:
        return handle.evaluate(
            """
            (element) => {
                const container = element.closest('header, form, dialog, nav, section');
                if (!container) return null;
                const label =
                    container.getAttribute('aria-label') ||
                    container.getAttribute('role') ||
                    container.id ||
                    container.className ||
                    container.tagName.toLowerCase();
                return label;
            }
            """
        )
    except Exception:
        return None


def _get_text(handle: ElementHandle) -> str:
    for attr in ("aria-label", "placeholder", "title", "value"):
        value = handle.get_attribute(attr)
        if value:
            return value.strip()
    try:
        text = handle.inner_text()
        if text:
            return text.strip()
    except Exception:
        pass
    return ""


def _get_state(handle: ElementHandle) -> Dict[str, Any]:
    state: Dict[str, Any] = {}
    try:
        disabled = handle.get_attribute("disabled")
        state["disabled"] = bool(disabled)
        checked = handle.get_attribute("aria-checked") or handle.get_attribute("checked")
        if checked is not None:
            state["checked"] = checked
        expanded = handle.get_attribute("aria-expanded")
        if expanded is not None:
            state["expanded"] = expanded
    except Exception:
        pass
    return state


def build_element_index(page: Page, max_elements: int = 200) -> List[ObservationElement]:
    """Collect interactive DOM snippets for observation."""
    selectors = (
        "a, button, summary, input, textarea, select, [role], [contenteditable='true']"
    )
    handles = page.query_selector_all(selectors)
    result: List[ObservationElement] = []
    seen_signatures: set[str] = set()
    for idx, handle in enumerate(handles):
        if len(result) >= max_elements:
            break
        try:
            tag = handle.evaluate("el => el.tagName.toLowerCase()")
            role = handle.get_attribute("role") or tag or "element"
            name = _get_text(handle) or role
            state = _get_state(handle)
            visible = handle.is_visible()
            enabled = not bool(handle.get_attribute("disabled"))
            bbox = None
            try:
                box = handle.bounding_box()
                if box:
                    bbox = Bbox(
                        x=box["x"], y=box["y"], width=box["width"], height=box["height"]
                    )
            except Exception:
                bbox = None
            scope = _scope_hint(handle)
            element = ObservationElement(
                index=len(result),
                handle=handle,
                role=role,
                name=name,
                tag=tag,
                state=state,
                bbox=bbox,
                scope_hint=scope,
                visible=visible,
                enabled=enabled,
            )
            signature = element.signature()
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            result.append(element)
        except Exception:
            continue
    return result
