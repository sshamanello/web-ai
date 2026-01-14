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

from ..config.settings import PROFILE_CACHE_DIR, TRACE_DIR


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
    ) -> None:
        self.headless = headless
        self.trace_enabled = trace_enabled
        self.trace_dir = TRACE_DIR
        self.profile_name = profile_name
        self.cache_dir = cache_dir
        self.browser_args = browser_args
        self.proxy = proxy
        self.keep_alive = keep_alive
        self.playwright: Optional[Playwright] = None
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self.trace_path: Optional[Path] = None
        self.storage_state_path: Optional[Path] = None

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
        self.browser = self.playwright.chromium.launch(headless=self.headless, **launch_kwargs)
        storage_kwargs: dict[str, str] = {}
        if self.profile_name:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.storage_state_path = self.cache_dir / f"{self.profile_name}.json"
            if self.storage_state_path.exists():
                storage_kwargs["storage_state"] = str(self.storage_state_path)
        self.context = self.browser.new_context(**storage_kwargs)
        self.page = self.context.new_page()
        if self.trace_enabled:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            self.trace_path = self.trace_dir / f"trace-{timestamp}.zip"
            self.context.tracing.start(screenshots=True, snapshots=True)

    def close(self, force: bool = False) -> None:
        """Stop tracing, persist storage_state, and close resources.

        If keep_alive is enabled, close() becomes a no-op unless force=True.
        """
        if self.context and self.trace_enabled and self.trace_path:
            self.context.tracing.stop(path=str(self.trace_path))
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
