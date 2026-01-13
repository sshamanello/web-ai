"""Command-line interface for running the Web AI agent."""

from __future__ import annotations

from ..agent.agent import WebAIAgent
from ..browser.session import BrowserSession
from ..llm.client import MockLLMClient


def main() -> None:
    print("Web AI autonomous agent - enter a task and watch the agent act.")
    task = input("Task description: ").strip()
    if not task:
        print("No task provided, exiting.")
        return
    with BrowserSession(headless=False, trace_enabled=True) as session:
        agent = WebAIAgent(session, MockLLMClient())
        agent.run(task)


if __name__ == "__main__":
    main()
