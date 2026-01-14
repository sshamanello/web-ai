"""Browser watchdogs inspired by browser-use."""

from __future__ import annotations

from dataclasses import dataclass

from .events import BrowserEvent, EventBus
from ..utils.logging import log_info, log_warn


@dataclass
class BaseWatchdog:
    session: object

    def register(self, bus: EventBus) -> None:
        raise NotImplementedError


class AboutBlankWatchdog(BaseWatchdog):
    def __init__(self, session) -> None:
        super().__init__(session)
        self._count = 0

    def register(self, bus: EventBus) -> None:
        bus.subscribe("navigation_complete", self._on_navigation)

    def _on_navigation(self, event: BrowserEvent) -> None:
        url = event.payload.get("url") or ""
        if url == "about:blank":
            self._count += 1
            log_warn("Watchdog: about:blank detected.")
        else:
            self._count = 0


class PopupWatchdog(BaseWatchdog):
    def register(self, bus: EventBus) -> None:
        bus.subscribe("popup", self._on_popup)

    def _on_popup(self, event: BrowserEvent) -> None:
        url = event.payload.get("url") or ""
        log_info(f"Watchdog: popup opened {url}")


class DownloadWatchdog(BaseWatchdog):
    def register(self, bus: EventBus) -> None:
        bus.subscribe("download", self._on_download)

    def _on_download(self, event: BrowserEvent) -> None:
        path = event.payload.get("path") or ""
        log_info(f"Watchdog: download saved {path}")


class CrashWatchdog(BaseWatchdog):
    def register(self, bus: EventBus) -> None:
        bus.subscribe("page_crash", self._on_crash)

    def _on_crash(self, _event: BrowserEvent) -> None:
        log_warn("Watchdog: page crashed, consider restarting session.")


class PermissionsWatchdog(BaseWatchdog):
    def register(self, bus: EventBus) -> None:
        bus.subscribe("frame_navigated", self._on_frame)

    def _on_frame(self, event: BrowserEvent) -> None:
        url = event.payload.get("url") or ""
        if url and not url.startswith("about:"):
            log_info(f"Watchdog: permissions auto-grant attempted for {url}")
