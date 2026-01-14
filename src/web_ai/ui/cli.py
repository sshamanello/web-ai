"""Command-line interface for running the Web AI agent."""

from __future__ import annotations

import os
import webbrowser
import time
from pathlib import Path
from typing import Dict, Optional

from ..agent.agent import WebAIAgent
from ..browser.session import BrowserSession
from ..llm.client import AnthropicClient, LLMClient, OpenAIClient
from ..ui.server import start_ui_server
from ..utils.logging import log_error, log_info, log_warn, set_log_sink


def main() -> None:
    print("Web AI autonomous agent - enter a task and watch the agent act.")
    server, state = start_ui_server()
    webbrowser.open(f"{server.url}/app.html")
    set_log_sink(state.append_log)
    log_info("Open the web UI to set configuration and submit tasks.")
    session: Optional[BrowserSession] = None
    session_sig: Optional[tuple] = None
    llm_client: Optional[OpenAIClient] = None
    llm_sig: Optional[tuple] = None
    try:
        while True:
            config = dict(state.config or {})
            _ensure_api_keys(config)
            provider = str(config.get("llm_provider") or "openai").lower()
            if provider == "anthropic" and not os.getenv("ANTHROPIC_API_KEY"):
                time.sleep(0.2)
                continue
            if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
                time.sleep(0.2)
                continue
            try:
                llm_client, llm_sig = _ensure_llm_client(llm_client, llm_sig, config)
                session, session_sig = _ensure_session(session, session_sig, config)
                _attach_permission_watchdog(session, state)
            except Exception as exc:  # noqa: BLE001
                log_error(f"Failed to initialize runtime: {exc}")
                time.sleep(0.5)
                continue

            task = state.wait_for_task(timeout=1.0)
            if task is None:
                continue
            state.set_busy(task)
            try:
                agent = WebAIAgent(
                    session,
                    llm_client,
                    step_screenshots=bool(config.get("step_screenshots", True)),
                    judge_history=bool(config.get("judge_history", False)),
                )
                history = agent.run(
                    task,
                    cancel_check=state.should_cancel,
                    pause_handler=state.request_pause,
                    resume_wait=state.wait_for_resume,
                    step_callback=state.append_step,
                    assistant_request_handler=state.set_assistant_request,
                    assistant_response_wait=state.wait_for_assistant_response,
                )
                log_info("Task finished; you can enter another goal.")
                _print_history_summary(history)
                screenshot_url = _take_screenshot(session)
                state.set_result(
                    {
                        "task": task,
                        "result": history.final_result() or "No final output",
                        "history": history.urls(),
                        "screenshot_url": screenshot_url,
                        "judge_verdict": history.judge_verdict,
                        "judge_reason": history.judge_reason,
                        "judge_failure_reason": history.judge_failure_reason,
                        "judge_impossible": history.judge_impossible,
                        "judge_reached_captcha": history.judge_reached_captcha,
                    }
                )
            except Exception as exc:  # noqa: BLE001; keep runner alive for next tasks
                log_error(f"Task crashed: {exc}")
                screenshot_url = _take_screenshot(session)
                state.set_result(
                    {
                        "task": task,
                        "result": f"ERROR: {exc}",
                        "history": [],
                        "screenshot_url": screenshot_url,
                    }
                )
            finally:
                state.set_busy(None)
    except KeyboardInterrupt:
        print("Interrupt received; shutting down.")
    finally:
        print("Closing browser session.")
        set_log_sink(None)
        if session:
            session.close()
        server.shutdown()
        server.server_close()


def _normalize_proxy(value: Optional[str]) -> Optional[Dict[str, str]]:
    if not value:
        return None
    return {"server": value}


def _print_history_summary(history) -> None:
    urls = history.urls()
    if urls:
        log_info(f"Last visited URLs: {', '.join(urls[-3:])}")
    if history.has_errors():
        log_info("Some steps reported issues; check the logs for details.")


def _take_screenshot(session: Optional[BrowserSession]) -> Optional[str]:
    if not session:
        return None
    page = session.page
    if page is None:
        return None
    out_dir = Path("artifacts/screenshots")
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"task-{int(time.time())}.png"
    path = out_dir / filename
    try:
        page.screenshot(path=str(path), full_page=True)
        return f"/artifacts/screenshots/{filename}"
    except Exception as exc:
        log_warn(f"Final screenshot failed (full_page=True): {exc}")
        try:
            page.screenshot(path=str(path), full_page=False)
            return f"/artifacts/screenshots/{filename}"
        except Exception as exc2:
            log_warn(f"Final screenshot failed (fallback): {exc2}")
            return None


def _ensure_api_keys(config: Dict[str, object]) -> None:
    openai_key = str(config.get("openai_key") or "").strip()
    llm_api_key = str(config.get("llm_api_key") or "").strip()
    llm_provider = str(config.get("llm_provider") or "openai").lower()
    if llm_provider == "openai":
        if llm_api_key and not os.getenv("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = llm_api_key
        if openai_key and not os.getenv("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = openai_key
    if llm_provider == "anthropic":
        if llm_api_key and not os.getenv("ANTHROPIC_API_KEY"):
            os.environ["ANTHROPIC_API_KEY"] = llm_api_key


def _ensure_llm_client(
    existing: Optional[LLMClient],
    existing_sig: Optional[tuple],
    config: Dict[str, object],
) -> tuple[LLMClient, tuple]:
    provider = str(config.get("llm_provider") or "openai").lower()
    model = str(config.get("llm_model") or os.getenv("LLM_MODEL") or "")
    if not model:
        model = "claude-3-5-sonnet-20241022" if provider == "anthropic" else "gpt-4o-mini"
    base_url = str(config.get("llm_base_url") or os.getenv("LLM_BASE_URL") or "").strip() or None
    api_key = str(config.get("llm_api_key") or "").strip() or None
    temperature_raw = config.get("openai_temperature")
    try:
        temperature = float(temperature_raw) if temperature_raw is not None else 0.2
    except Exception:
        temperature = 0.2
    sig = (provider, api_key or "", model, temperature, base_url)
    if existing and existing_sig == sig:
        return existing, sig
    if provider == "anthropic":
        client = AnthropicClient(model=model, temperature=temperature, api_key=api_key, base_url=base_url)
    else:
        client = OpenAIClient(model=model, temperature=temperature, api_key=api_key, base_url=base_url)
    log_info(f"LLM ready: provider={provider}, model={model}")
    return client, sig


def _ensure_session(
    existing: Optional[BrowserSession],
    existing_sig: Optional[tuple],
    config: Dict[str, object],
) -> tuple[BrowserSession, tuple]:
    use_cache = bool(config.get("use_cache"))
    profile_name = str(config.get("profile_name") or "default") if use_cache else None
    headless = bool(config.get("headless", False))
    keep_alive = bool(config.get("keep_alive", False))
    proxy = _normalize_proxy(str(config.get("proxy") or "").strip() or None)
    browser_channel = str(config.get("browser_channel") or "").strip().lower() or None
    allowed_domains = _split_domains(config.get("allowed_domains"))
    blocked_domains = _split_domains(config.get("blocked_domains"))
    auto_accept_dialogs = bool(config.get("auto_accept_dialogs", True))
    use_cdp_snapshot = bool(config.get("use_cdp_snapshot", True))
    use_own_browser = bool(config.get("use_own_browser", False))
    browser_path = str(config.get("browser_path") or "").strip() or None
    user_data_dir = str(config.get("user_data_dir") or "").strip() or None
    cdp_url = str(config.get("cdp_url") or "").strip() or None
    wss_url = str(config.get("wss_url") or "").strip() or None
    sig = (
        profile_name,
        headless,
        keep_alive,
        proxy["server"] if proxy else None,
        browser_channel,
        tuple(allowed_domains),
        tuple(blocked_domains),
        auto_accept_dialogs,
        use_cdp_snapshot,
        use_own_browser,
        browser_path,
        user_data_dir,
        cdp_url,
        wss_url,
    )
    if existing and existing_sig == sig:
        return existing, sig
    if existing:
        try:
            existing.close(force=True)
        except Exception:
            pass
    session = BrowserSession(
        headless=headless,
        trace_enabled=True,
        profile_name=profile_name,
        proxy=proxy,
        keep_alive=keep_alive,
        browser_channel=browser_channel,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
        auto_accept_dialogs=auto_accept_dialogs,
        use_cdp_snapshot=use_cdp_snapshot,
        use_own_browser=use_own_browser,
        browser_path=browser_path,
        user_data_dir=user_data_dir,
        cdp_url=cdp_url,
        wss_url=wss_url,
    )
    session.launch()
    log_info(
        "Browser session ready: "
        f"headless={headless}, cache={'on' if profile_name else 'off'}, keep_alive={keep_alive}, "
        f"browser={browser_channel or 'chromium'}, own_browser={use_own_browser}"
    )
    return session, sig


def _split_domains(value: object) -> list[str]:
    if not value:
        return []
    raw = str(value)
    parts = [part.strip().lower() for part in raw.replace(";", ",").split(",")]
    return [part for part in parts if part]


def _attach_permission_watchdog(session: BrowserSession, state) -> None:
    if getattr(session, "_permission_watchdog_attached", False):
        return
    def _on_permission(event):
        origin = event.payload.get("origin") or ""
        if origin:
            state.set_permission_notice(origin)
            log_info(f"Permission watchdog: granted for {origin}")
    session.event_bus.subscribe("permission_grant", _on_permission)
    setattr(session, "_permission_watchdog_attached", True)


if __name__ == "__main__":
    main()
