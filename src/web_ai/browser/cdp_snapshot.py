"""CDP DOM snapshot helpers for compact metadata."""

from __future__ import annotations

from typing import Any, Dict, Optional

from playwright.sync_api import Page


def capture_snapshot_meta(page: Page) -> Optional[Dict[str, Any]]:
    """Capture minimal DOMSnapshot statistics via CDP."""
    try:
        cdp = page.context.new_cdp_session(page)
    except Exception:
        return None
    try:
        snapshot = cdp.send(
            "DOMSnapshot.captureSnapshot",
            {
                "computedStyles": ["display", "visibility", "cursor"],
                "includeDOMRects": False,
                "includePaintOrder": False,
            },
        )
        strings = snapshot.get("strings", [])
        documents = snapshot.get("documents", [])
        total_nodes = 0
        clickable_nodes = 0
        text_nodes = 0
        for doc in documents:
            nodes = doc.get("nodes", {})
            node_names = nodes.get("nodeName", [])
            node_values = nodes.get("nodeValue", [])
            total_nodes += len(node_names)
            is_clickable = nodes.get("isClickable", {}) or {}
            clickable_indices = set(is_clickable.get("index", []) or [])
            clickable_nodes += len(clickable_indices)
            for idx, value_index in enumerate(node_values):
                if idx in clickable_indices:
                    continue
                try:
                    value = strings[value_index]
                except Exception:
                    value = ""
                if value and value.strip():
                    text_nodes += 1
        return {
            "cdp_total_nodes": total_nodes,
            "cdp_clickable_nodes": clickable_nodes,
            "cdp_text_nodes": text_nodes,
        }
    except Exception:
        return None
    finally:
        try:
            cdp.detach()
        except Exception:
            pass
