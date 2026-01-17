"""Produce compact observations of the current page for the agent."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from playwright.sync_api import Page

from .cdp_snapshot import capture_snapshot_meta
from .dom_index import ObservationElement, build_element_index
from ..config.settings import CAPTURE_SNAPSHOT_META, SCREENSHOT_DIR
from ..utils.logging import log_warn


@dataclass
class Observation:
    url: str
    title: str
    elements: List[ObservationElement]
    screenshot_path: Optional[Path] = None
    snapshot_meta: Optional[Dict[str, Any]] = None
    timestamp: float = field(default_factory=time.time)

    def element_by_index(self, index: int) -> Optional[ObservationElement]:
        return next((el for el in self.elements if el.index == index), None)


def observe(page: Page, take_screenshot: bool = False) -> Observation:
    """Capture the current page metadata and interactive elements."""
    url = page.url
    try:
        title = page.title() or ""
    except Exception:
        try:
            title = page.evaluate("() => document.title") or ""
        except Exception:
            title = ""
    use_cdp_snapshot = getattr(page, "web_ai_use_cdp_snapshot", True)
    try:
        elements = build_element_index(page, use_cdp_snapshot=use_cdp_snapshot)
    except Exception:
        elements = []
    snapshot_meta = capture_snapshot_meta(page) if CAPTURE_SNAPSHOT_META else None
    screenshot_path: Optional[Path] = None
    if take_screenshot:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"screenshot-{int(time.time())}.png"
        screenshot_path = SCREENSHOT_DIR / filename
        try:
            page.screenshot(path=str(screenshot_path), full_page=False, timeout=15000)
        except Exception as exc:
            log_warn(f"Observation screenshot failed (full_page=False): {exc}")
            try:
                page.screenshot(path=str(screenshot_path), full_page=True, timeout=30000)
            except Exception as exc2:
                log_warn(f"Observation screenshot failed (fallback full_page=True): {exc2}")
                screenshot_path = None
    return Observation(
        url=url,
        title=title,
        elements=elements,
        screenshot_path=screenshot_path,
        snapshot_meta=snapshot_meta,
    )
