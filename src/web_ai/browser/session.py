"""Playwright session management for headed browser control."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright

from ..config.settings import PROFILE_CACHE_DIR, TRACE_DIR


class BrowserSession:
    """Manages a Playwright browser, context, and a default page."""

    def __init__(
        self,
        headless: bool = False,
        trace_enabled: bool = False,
        profile_name: Optional[str] = None,
        cache_dir: Path = PROFILE_CACHE_DIR,
    ) -> None:
        self.headless = headless
        self.trace_enabled = trace_enabled
        self.trace_dir = TRACE_DIR
        self.profile_name = profile_name
        self.cache_dir = cache_dir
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
        self.browser = self.playwright.chromium.launch(headless=self.headless)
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

    def close(self) -> None:
        """Stop tracing, close context, and stop Playwright."""
        if self.context and self.trace_enabled and self.trace_path:
            self.context.tracing.stop(path=str(self.trace_path))
        if self.context and self.profile_name and self.storage_state_path:
            try:
                self.context.storage_state(path=str(self.storage_state_path))
            except Exception:
                pass
        if self.context:
            self.context.close()
        if self.browser:
            self.browser.close()
        if self.playwright:
            self.playwright.stop()

    def goto(self, url: str, timeout: Optional[int] = None) -> None:
        """Navigate the current page to a URL."""
        if not self.page:
            raise RuntimeError("Browser page is not initialized")
        kwargs = {}
        if timeout:
            kwargs["timeout"] = timeout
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
        self.page.wait_for_load_state("networkidle", timeout=timeout_ms)
