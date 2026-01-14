"""Produce compact observations of the current page for the agent."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from playwright.sync_api import Page

from .dom_index import ObservationElement, build_element_index
from ..config.settings import SCREENSHOT_DIR


@dataclass
class Observation:
    url: str
    title: str
    elements: List[ObservationElement]
    screenshot_path: Optional[Path] = None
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
    try:
        elements = build_element_index(page)
    except Exception:
        elements = []
    screenshot_path: Optional[Path] = None
    if take_screenshot:
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"screenshot-{int(time.time())}.png"
        screenshot_path = SCREENSHOT_DIR / filename
        try:
            page.screenshot(path=str(screenshot_path), full_page=True)
        except Exception:
            screenshot_path = None
    return Observation(url=url, title=title, elements=elements, screenshot_path=screenshot_path)
