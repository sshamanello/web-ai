"""Command-line interface for running the Web AI agent."""

from __future__ import annotations

import os
import webbrowser
import time
from pathlib import Path
from typing import Dict, Optional

from ..agent.agent import WebAIAgent
from ..browser.session import BrowserSession
from ..llm.client import OpenAIClient
from ..ui.server import start_ui_server
from ..utils.logging import log_error, log_info, set_log_sink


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
            _ensure_openai_key(config)
            if not os.getenv("OPENAI_API_KEY"):
                time.sleep(0.2)
                continue
            try:
                llm_client, llm_sig = _ensure_llm_client(llm_client, llm_sig, config)
                session, session_sig = _ensure_session(session, session_sig, config)
            except Exception as exc:  # noqa: BLE001
                log_error(f"Failed to initialize runtime: {exc}")
                time.sleep(0.5)
                continue

            task = state.wait_for_task(timeout=1.0)
            if task is None:
                continue
            state.set_busy(task)
            try:
                agent = WebAIAgent(session, llm_client)
                history = agent.run(task, cancel_check=state.should_cancel)
                log_info("Task finished; you can enter another goal.")
                _print_history_summary(history)
                screenshot_url = _take_screenshot(session)
                state.set_result(
                    {
                        "task": task,
                        "result": history.final_result() or "No final output",
                        "history": history.urls(),
                        "screenshot_url": screenshot_url,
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
    except Exception:
        return None


def _ensure_openai_key(config: Dict[str, object]) -> None:
    openai_key = str(config.get("openai_key") or "").strip()
    if openai_key and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = openai_key


def _ensure_llm_client(
    existing: Optional[OpenAIClient],
    existing_sig: Optional[tuple],
    config: Dict[str, object],
) -> tuple[OpenAIClient, tuple]:
    model = str(config.get("openai_model") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini")
    temperature_raw = config.get("openai_temperature")
    try:
        temperature = float(temperature_raw) if temperature_raw is not None else 0.2
    except Exception:
        temperature = 0.2
    sig = (os.getenv("OPENAI_API_KEY") or "", model, temperature)
    if existing and existing_sig == sig:
        return existing, sig
    client = OpenAIClient(model=model, temperature=temperature)
    log_info(f"LLM ready: model={model}")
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
    sig = (profile_name, headless, keep_alive, proxy["server"] if proxy else None)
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
    )
    session.launch()
    log_info(
        "Browser session ready: "
        f"headless={headless}, cache={'on' if profile_name else 'off'}, keep_alive={keep_alive}"
    )
    return session, sig


if __name__ == "__main__":
    main()
