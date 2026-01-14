"""Simple logging helpers for concise CLI output."""

from __future__ import annotations


def log_step(step: int, goal: str) -> None:
    print(f"[STEP {step}] GOAL={goal}")


def log_action(action_desc: str, result: str) -> None:
    print(f"[ACTION] {action_desc} -> {result}")


def log_decision(goal: str, actions: list[str], memory_updates: list[str]) -> None:
    action_list = ", ".join(actions) if actions else "none"
    memory = ", ".join(memory_updates) if memory_updates else "no new memory"
    print(f"[DECISION] goal='{goal}' actions=[{action_list}] memory=[{memory}]")


def log_info(message: str) -> None:
    print(f"[INFO] {message}")
