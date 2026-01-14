"""Command-line interface for running the Web AI agent."""

from __future__ import annotations

from ..agent.agent import WebAIAgent
from ..browser.session import BrowserSession
from ..llm.client import OpenAIClient
from ..utils.logging import log_info


def main() -> None:
    print("Web AI autonomous agent - enter a task and watch the agent act.")
    profile_name = _select_profile()
    session = BrowserSession(
        headless=False, trace_enabled=True, profile_name=profile_name
    )
    session.launch()
    llm_client = OpenAIClient()
    try:
        while True:
            task = input("Task description (Enter to exit): ").strip()
            if not task:
                print("Exiting CLI.")
                break
            agent = WebAIAgent(session, llm_client)
            agent.run(task)
            log_info("Task completed; you can enter another goal.")
    finally:
        print("Closing browser session.")
        session.close()


def _select_profile() -> str | None:
    choice = input("Use cached browser profile? (y/n, default n): ").strip().lower()
    if choice.startswith("y"):
        profile = input("Profile name (default 'default'): ").strip()
        return profile or "default"
    return None


if __name__ == "__main__":
    main()
