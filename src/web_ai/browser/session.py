"""Playwright session management for headed browser control."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Playwright,
    TimeoutError,
    sync_playwright,
)

from ..browser.events import EventBus
from ..config.settings import DOWNLOADS_DIR, PROFILE_CACHE_DIR, TRACE_DIR
from ..utils.logging import log_info, log_warn


class BrowserSession:
    """Manages a Playwright browser, context, and a default page."""

    def __init__(
        self,
        headless: bool = False,
        trace_enabled: bool = False,
        profile_name: Optional[str] = None,
        cache_dir: Path = PROFILE_CACHE_DIR,
        browser_args: Optional[List[str]] = None,
        proxy: Optional[Dict[str, str]] = None,
        keep_alive: bool = False,
        browser_channel: Optional[str] = None,
        allowed_domains: Optional[List[str]] = None,
        blocked_domains: Optional[List[str]] = None,
        auto_accept_dialogs: bool = True,
        use_cdp_snapshot: bool = True,
        use_own_browser: bool = False,
        browser_path: Optional[str] = None,
        user_data_dir: Optional[str] = None,
        cdp_url: Optional[str] = None,
        wss_url: Optional[str] = None,
    ) -> None:
        self.headless = headless
        self.trace_enabled = trace_enabled
        self.trace_dir = TRACE_DIR
        self.profile_name = profile_name
        self.cache_dir = cache_dir
        self.browser_args = browser_args
        self.proxy = proxy
        self.keep_alive = keep_alive
        self.browser_channel = browser_channel
        self.allowed_domains = [d for d in (allowed_domains or []) if d]
        self.blocked_domains = [d for d in (blocked_domains or []) if d]
        self.auto_accept_dialogs = auto_accept_dialogs
        self.use_cdp_snapshot = use_cdp_snapshot
        self.use_own_browser = use_own_browser
        self.browser_path = browser_path
        self.user_data_dir = user_data_dir
        self.cdp_url = cdp_url
        self.wss_url = wss_url
        self.playwright: Optional[Playwright] = None
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.trace_path: Optional[Path] = None
        self.storage_state_path: Optional[Path] = None
        self._crashed: bool = False
        self.event_bus = EventBus()

    def __enter__(self) -> "BrowserSession":
        self.launch()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def launch(self) -> None:
        """Launch the browser and prepare the default page."""
        self.playwright = sync_playwright().start()
        launch_kwargs: Dict[str, Any] = {}
        if self.browser_args:
            launch_kwargs["args"] = self.browser_args
        if self.proxy:
            launch_kwargs["proxy"] = self.proxy
        channel = (self.browser_channel or "").strip().lower()
        if channel in ("msedge", "edge", "chrome"):
            launch_kwargs["channel"] = "msedge" if channel == "edge" else channel
        storage_kwargs: dict[str, str] = {}
        if self.profile_name:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.storage_state_path = self.cache_dir / f"{self.profile_name}.json"
            if self.storage_state_path.exists():
                storage_kwargs["storage_state"] = str(self.storage_state_path)
        if self.cdp_url:
            self.browser = self.playwright.chromium.connect_over_cdp(self.cdp_url)
            self.context = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
        elif self.wss_url:
            self.browser = self.playwright.chromium.connect(self.wss_url)
            self.context = self.browser.contexts[0] if self.browser.contexts else self.browser.new_context()
        elif self.use_own_browser and self.user_data_dir:
            launch_kwargs["headless"] = self.headless
            if self.browser_path:
                launch_kwargs["executable_path"] = self.browser_path
            self.context = self.playwright.chromium.launch_persistent_context(
                user_data_dir=self.user_data_dir,
                accept_downloads=True,
                **launch_kwargs,
            )
        elif self.use_own_browser and not self.user_data_dir:
            log_warn("use_own_browser is enabled but user_data_dir is empty; falling back to regular launch.")
            if self.browser_path:
                launch_kwargs["executable_path"] = self.browser_path
            self.browser = self.playwright.chromium.launch(headless=self.headless, **launch_kwargs)
            self.context = self.browser.new_context(accept_downloads=True, **storage_kwargs)
        else:
            if self.browser_path:
                launch_kwargs["executable_path"] = self.browser_path
            self.browser = self.playwright.chromium.launch(headless=self.headless, **launch_kwargs)
            self.context = self.browser.new_context(accept_downloads=True, **storage_kwargs)
        self.context.on("page", self._handle_new_page)
        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
        self._attach_page_watchdogs(self.page)
        try:
            setattr(self.page, "web_ai_use_cdp_snapshot", self.use_cdp_snapshot)
        except Exception:
            pass
        if self.auto_accept_dialogs:
            self.page.on("dialog", self._handle_dialog)
        if self.trace_enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            self.trace_path = self.trace_dir / f"trace-{timestamp}.zip"
            self.context.tracing.start(screenshots=True, snapshots=True)
        self._register_watchdogs()

    def close(self, force: bool = False) -> None:
        """Stop tracing, persist storage_state, and close resources.

        If keep_alive is enabled, close() becomes a no-op unless force=True.
        """
        if self.context and self.trace_enabled and self.trace_path:
            try:
                self.context.tracing.stop(path=str(self.trace_path))
            except Exception as exc:
                log_warn(f"Tracing stop failed: {exc}")
        if self.context and self.profile_name and self.storage_state_path:
            try:
                self.context.storage_state(path=str(self.storage_state_path))
            except Exception:
                pass
        if self.keep_alive and not force:
            return
        if self.context:
            self.context.close()
        if self.browser:
            self.browser.close()
        if self.playwright:
            self.playwright.stop()

    def goto(self, url: str, timeout: Optional[int] = None, wait_until: str = "domcontentloaded") -> None:
        """Navigate the current page to a URL."""
        if not self.page:
            raise RuntimeError("Browser page is not initialized")
        kwargs = {}
        if timeout:
            kwargs["timeout"] = timeout
        kwargs["wait_until"] = wait_until
        self.page.goto(url, **kwargs)
        try:
            self.event_bus.emit("navigation_complete", url=self.page.url)
        except Exception:
            pass

    def new_tab(self, url: Optional[str] = None) -> Page:
        """Open a new tab and optionally navigate."""
        if not self.context:
            raise RuntimeError("Browser context is not initialized")
        new_page = self.context.new_page()
        if url:
            new_page.goto(url)
        self.page = new_page
        return new_page

    def wait_for_idle(self, timeout_ms: int = 5000) -> None:
        """Wait for network idle to reduce race conditions."""
        if not self.page:
            raise RuntimeError("Browser page is not initialized")
        try:
            self.page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except TimeoutError:
            # Some pages keep long-lived connections; treat this as "soft idle".
            try:
                self.page.wait_for_load_state("domcontentloaded", timeout=timeout_ms)
            except Exception:
                return

    def is_url_allowed(self, url: str) -> bool:
        if not url:
            return False
        if url.startswith("about:"):
            return True
        from urllib.parse import urlparse

        try:
            parsed = urlparse(url)
        except Exception:
            return False
        host = parsed.hostname or ""
        if not host:
            return False
        if self._matches_list(host, self.blocked_domains):
            return False
        if self.allowed_domains:
            return self._matches_list(host, self.allowed_domains)
        return True

    def _matches_list(self, host: str, entries: List[str]) -> bool:
        for entry in entries:
            entry = entry.strip().lower()
            if not entry:
                continue
            if entry.startswith("*.") and host.endswith(entry[1:]):
                return True
            if host == entry or host.endswith("." + entry):
                return True
        return False

    def _handle_dialog(self, dialog) -> None:
        dialog_type = dialog.type
        if dialog_type in ("alert", "confirm", "beforeunload"):
            dialog.accept()
        else:
            dialog.dismiss()

    def _register_watchdogs(self) -> None:
        from .watchdogs import (
            AboutBlankWatchdog,
            CrashWatchdog,
            DownloadWatchdog,
            PermissionsWatchdog,
            PopupWatchdog,
        )

        AboutBlankWatchdog(self).register(self.event_bus)
        PopupWatchdog(self).register(self.event_bus)
        DownloadWatchdog(self).register(self.event_bus)
        CrashWatchdog(self).register(self.event_bus)
        PermissionsWatchdog(self).register(self.event_bus)

    def _handle_new_page(self, page: Page) -> None:
        self._attach_page_watchdogs(page)
        self.page = page
        try:
            setattr(page, "web_ai_use_cdp_snapshot", self.use_cdp_snapshot)
        except Exception:
            pass
        try:
            self.event_bus.emit("page_created", url=page.url)
        except Exception:
            pass
        try:
            log_info(f"New tab opened: {page.url}")
        except Exception:
            log_info("New tab opened")

    def _attach_page_watchdogs(self, page: Page) -> None:
        page.on("download", self._handle_download)
        page.on("crash", self._handle_crash)
        page.on("close", self._handle_close)
        page.on("popup", self._handle_popup)
        page.on("framenavigated", self._handle_frame_navigated)

    def _handle_download(self, download) -> None:
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
        suggested = download.suggested_filename
        target = DOWNLOADS_DIR / f"{int(time.time())}-{suggested}"
        try:
            download.save_as(str(target))
            log_info(f"Downloaded file saved to {target}")
            self.event_bus.emit("download", path=str(target), filename=suggested)
        except Exception as exc:
            log_warn(f"Download save failed: {exc}")

    def _handle_crash(self, _page) -> None:
        self._crashed = True
        log_warn("Page crashed; consider restarting the session.")
        try:
            self.event_bus.emit("page_crash")
        except Exception:
            pass

    def _handle_close(self, _page) -> None:
        log_warn("Page closed.")
        try:
            self.event_bus.emit("page_closed")
        except Exception:
            pass

    def _handle_popup(self, page: Page) -> None:
        self._attach_page_watchdogs(page)
        self.page = page
        try:
            setattr(page, "web_ai_use_cdp_snapshot", self.use_cdp_snapshot)
        except Exception:
            pass
        try:
            self.event_bus.emit("popup", url=page.url)
        except Exception:
            pass
        try:
            log_info(f"Popup opened: {page.url}")
        except Exception:
            log_info("Popup opened")

    def _handle_frame_navigated(self, frame) -> None:
        try:
            url = frame.url
        except Exception:
            url = ""
        if url:
            self._auto_grant_permissions(url)
            try:
                self.event_bus.emit("frame_navigated", url=url)
            except Exception:
                pass

    def _auto_grant_permissions(self, url: str) -> None:
        if not self.context:
            return
        if url.startswith("about:"):
            return
        from urllib.parse import urlparse

        try:
            origin = f"{urlparse(url).scheme}://{urlparse(url).hostname}"
        except Exception:
            return
        if not origin or origin.endswith("None"):
            return
        try:
            self.context.grant_permissions(
                ["geolocation", "notifications", "clipboard-read", "clipboard-write"],
                origin=origin,
            )
            log_info(f"Granted permissions for {origin}")
            self.event_bus.emit("permission_grant", origin=origin)
        except Exception:
            pass
