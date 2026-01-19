"""Global settings for the Web AI agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ObservationLimits:
    max_elements_full: int = 120
    max_elements_diff: int = 60
    max_chars_total: int = 12000
    preferred_roles: tuple[str, ...] = (
        "textbox",
        "combobox",
        "button",
        "link",
        "menuitem",
        "checkbox",
    )


TRACE_DIR = Path("artifacts/traces")
SCREENSHOT_DIR = Path("artifacts/screenshots")
DOWNLOADS_DIR = Path("artifacts/downloads")
PROFILE_CACHE_DIR = Path("artifacts/profiles")
MAX_AGENT_STEPS = 10
MEMORY_LIMIT = 10
ACTION_HISTORY_LIMIT = 5
CAPTURE_SNAPSHOT_META = False
