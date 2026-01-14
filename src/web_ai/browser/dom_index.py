"""Create a structured index of interactive elements for observation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from playwright.sync_api import ElementHandle, Page

from ..utils.logging import log_warn


@dataclass
class Bbox:
    x: float
    y: float
    width: float
    height: float


@dataclass
class ObservationElement:
    index: int
    handle: Optional[ElementHandle]
    role: str
    name: str
    tag: str
    state: Dict[str, Any]
    bbox: Optional[Bbox]
    scope_hint: Optional[str]
    visible: bool
    enabled: bool
    clickable: bool
    in_viewport: bool
    backend_node_id: Optional[int] = None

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


def _infer_role(tag: str, role_attr: Optional[str], type_attr: Optional[str]) -> str:
    if role_attr:
        return role_attr
    if tag == "input":
        t = (type_attr or "").lower()
        if t in ("checkbox",):
            return "checkbox"
        if t in ("radio",):
            return "radio"
        if t in ("submit", "button", "reset"):
            return "button"
        if t in ("search", "email", "url", "tel", "password", "text"):
            return "textbox"
        return "input"
    if tag == "textarea":
        return "textbox"
    if tag == "select":
        return "combobox"
    if tag == "a":
        return "link"
    if tag in ("button", "summary"):
        return "button"
    return tag or "element"


def _is_clickable(handle: ElementHandle, tag: str, role: str) -> bool:
    if tag in ("a", "button", "summary"):
        return True
    if role in ("button", "link", "menuitem", "checkbox", "radio"):
        return True
    try:
        return bool(
            handle.evaluate(
                """
                (el) => {
                    if (el.onclick) return true;
                    const style = window.getComputedStyle(el);
                    return style.cursor === 'pointer';
                }
                """
            )
        )
    except Exception:
        return False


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


def build_element_index(
    page: Page,
    max_elements: int = 200,
    use_cdp_snapshot: bool = True,
) -> List[ObservationElement]:
    """Collect interactive DOM snippets for observation."""
    min_cdp_elements = 8
    if use_cdp_snapshot:
        try:
            elements = build_element_index_cdp(page, max_elements=max_elements)
            if len(elements) >= min_cdp_elements:
                return elements
            if elements:
                log_warn(
                    "CDP snapshot produced too few elements; falling back to DOM query."
                )
        except Exception:
            log_warn("CDP snapshot failed; falling back to DOM query.")
            pass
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
            role_attr = handle.get_attribute("role")
            type_attr = handle.get_attribute("type")
            role = _infer_role(tag, role_attr, type_attr)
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
            clickable = _is_clickable(handle, tag, role)
            in_viewport = False
            try:
                viewport = page.viewport_size
                if bbox and viewport:
                    in_viewport = (
                        bbox.x + bbox.width > 0
                        and bbox.y + bbox.height > 0
                        and bbox.x < viewport["width"]
                        and bbox.y < viewport["height"]
                    )
            except Exception:
                in_viewport = False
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
                clickable=clickable,
                in_viewport=in_viewport,
            )
            signature = element.signature()
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            result.append(element)
        except Exception:
            continue
    return result


def build_element_index_cdp(page: Page, max_elements: int = 200) -> List[ObservationElement]:
    """Use CDP DOMSnapshot as the primary source for interactive elements."""
    cdp = page.context.new_cdp_session(page)
    try:
        snapshot = cdp.send(
            "DOMSnapshot.captureSnapshot",
            {
                "computedStyles": ["display", "visibility", "cursor"],
                "includeDOMRects": True,
                "includePaintOrder": False,
            },
        )
    except Exception:
        cdp.detach()
        return []
    strings = snapshot.get("strings", [])
    documents = snapshot.get("documents", [])
    interactive_tags = {"a", "button", "input", "textarea", "select", "summary"}
    result: List[ObservationElement] = []
    seen_signatures: set[str] = set()
    viewport = page.viewport_size or {"width": 0, "height": 0}

    for doc in documents:
        nodes = doc.get("nodes", {})
        layout = doc.get("layout", {})
        node_names = nodes.get("nodeName", [])
        node_values = nodes.get("nodeValue", [])
        backend_ids = nodes.get("backendNodeId", [])
        attrs = nodes.get("attributes", [])
        is_clickable = nodes.get("isClickable", {}) or {}
        clickable_indices = set(is_clickable.get("index", []) or [])
        layout_node_index = layout.get("nodeIndex", [])
        layout_bounds = layout.get("bounds", [])
        layout_map: Dict[int, int] = {}
        for i, node_index in enumerate(layout_node_index):
            if node_index not in layout_map:
                layout_map[node_index] = i
        for node_idx, name_index in enumerate(node_names):
            if len(result) >= max_elements:
                break
            if node_idx not in layout_map:
                continue
            layout_idx = layout_map[node_idx]
            try:
                bounds = layout_bounds[layout_idx]
                if len(bounds) < 4:
                    continue
                bbox = Bbox(x=bounds[0], y=bounds[1], width=bounds[2], height=bounds[3])
                if bbox.width <= 1 or bbox.height <= 1:
                    continue
            except Exception:
                continue
            tag = strings[name_index].lower() if name_index < len(strings) else "element"
            raw_attrs = attrs[node_idx] if node_idx < len(attrs) else []
            attr_map = _attrs_to_map(raw_attrs, strings)
            role_attr = attr_map.get("role")
            type_attr = attr_map.get("type")
            role = _infer_role(tag, role_attr, type_attr)
            clickable = node_idx in clickable_indices or tag in interactive_tags
            if not clickable and role not in ("button", "link", "textbox", "combobox", "checkbox", "radio"):
                continue
            name = (
                attr_map.get("aria-label")
                or attr_map.get("placeholder")
                or attr_map.get("title")
                or attr_map.get("alt")
                or attr_map.get("value")
                or tag
            )
            state = {}
            if "disabled" in attr_map:
                state["disabled"] = True
            if "aria-checked" in attr_map:
                state["checked"] = attr_map.get("aria-checked")
            if "checked" in attr_map:
                state["checked"] = attr_map.get("checked")
            if "aria-expanded" in attr_map:
                state["expanded"] = attr_map.get("aria-expanded")
            visible = True
            enabled = "disabled" not in attr_map
            in_viewport = (
                bbox.x + bbox.width > 0
                and bbox.y + bbox.height > 0
                and bbox.x < viewport["width"]
                and bbox.y < viewport["height"]
            )
            backend_id = backend_ids[node_idx] if node_idx < len(backend_ids) else None
            element = ObservationElement(
                index=len(result),
                handle=None,
                role=role,
                name=name,
                tag=tag,
                state=state,
                bbox=bbox,
                scope_hint=None,
                visible=visible,
                enabled=enabled,
                clickable=clickable,
                in_viewport=in_viewport,
                backend_node_id=backend_id,
            )
            signature = element.signature()
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            result.append(element)
    cdp.detach()
    return result


def _attrs_to_map(raw_attrs: List[int], strings: List[str]) -> Dict[str, str]:
    attr_map: Dict[str, str] = {}
    for i in range(0, len(raw_attrs), 2):
        try:
            key = strings[raw_attrs[i]]
        except Exception:
            continue
        value = ""
        if i + 1 < len(raw_attrs):
            try:
                value = strings[raw_attrs[i + 1]]
            except Exception:
                value = ""
        attr_map[key.lower()] = value
    return attr_map
