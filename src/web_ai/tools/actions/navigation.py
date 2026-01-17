"""Navigation-related tool executors."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from playwright.sync_api import TimeoutError

from ..registry import ToolContext, ToolResult, registry
from ..schemas import Done, Goto
from ...utils.logging import log_info, log_warn
from urllib.parse import urlparse


@registry.register("Goto", Goto)
def execute_goto(action: Goto, context: ToolContext) -> ToolResult:
    page = context.session.page
    target = action.url
    nav_timeout_ms = 90000
    idle_timeout_ms = 30000
    started = time.monotonic()
    if not context.session.is_url_allowed(target):
        return ToolResult(
            False,
            f"Navigation blocked by policy: {target}",
            {"url": target, "reason": "blocked_domain"},
            error="blocked_domain",
        )
    try:
        log_info(f"Goto: navigating to {target} (timeout={nav_timeout_ms}ms, wait_until=domcontentloaded)")
        context.session.goto(target, timeout=nav_timeout_ms, wait_until="domcontentloaded")
        context.session.wait_for_idle(timeout_ms=idle_timeout_ms)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        current_url = page.url if page else target
        current_host = urlparse(current_url).hostname or ""
        target_host = urlparse(target).hostname or ""
        if target_host.endswith("yandex.ru") and current_host.endswith("dzen.ru"):
            fallback_url = "https://ya.ru/"
            if context.session.is_url_allowed(fallback_url):
                log_warn("Goto: redirected to dzen.ru; retrying with ya.ru")
                context.session.goto(fallback_url, timeout=nav_timeout_ms, wait_until="domcontentloaded")
                context.session.wait_for_idle(timeout_ms=idle_timeout_ms)
                current_url = page.url if page else fallback_url
                elapsed_ms = int((time.monotonic() - started) * 1000)
        if not context.session.is_url_allowed(current_url):
            try:
                context.session.goto("about:blank", timeout=5000, wait_until="commit")
            except Exception:
                pass
            return ToolResult(
                False,
                f"Navigation blocked by policy after redirect: {current_url}",
                {"url": current_url, "reason": "blocked_domain"},
                error="blocked_domain",
            )
        return ToolResult(
            True,
            f"Navigated to {current_url} ({elapsed_ms}ms)",
            {"url": current_url, "elapsed_ms": elapsed_ms},
        )
    except TimeoutError:
        current_url: Optional[str] = page.url if page else None
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if current_url and current_url != "about:blank":
            # Many sites keep long-lived connections; treat timeouts as non-fatal if navigation progressed.
            log_warn(
                f"Goto: timed out waiting for DOMContentLoaded, but URL is now {current_url}; continuing"
            )
            context.session.wait_for_idle(timeout_ms=idle_timeout_ms)
            return ToolResult(
                True,
                f"Navigated to {current_url} (timeout waiting for DOMContentLoaded; continuing) ({elapsed_ms}ms)",
                {"url": current_url, "elapsed_ms": elapsed_ms, "warning": "domcontentloaded_timeout"},
            )
        try:
            log_warn(f"Goto: retrying navigation to {target} (timeout={nav_timeout_ms}ms, wait_until=commit)")
            context.session.goto(target, timeout=nav_timeout_ms, wait_until="commit")
            context.session.wait_for_idle(timeout_ms=idle_timeout_ms)
            elapsed_ms = int((time.monotonic() - started) * 1000)
            current_url = page.url if page else target
            return ToolResult(
                True,
                f"Navigated to {current_url} after retry ({elapsed_ms}ms)",
                {"url": current_url, "elapsed_ms": elapsed_ms, "retry": True},
            )
        except TimeoutError as exc:
            return ToolResult(False, f"Goto timed out: {exc}", {"url": action.url}, error=str(exc))


@registry.register("Done", Done)
def execute_done(action: Done, context: ToolContext) -> ToolResult:
    return ToolResult(True, f"Task completed: {action.result}", {"result": action.result})
