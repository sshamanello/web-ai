"""Simple logging helpers for concise CLI output."""

from __future__ import annotations


def log_step(step: int, goal: str) -> None:
    print(f"[STEP {step}] GOAL={goal}")


def log_action(action_desc: str, result: str) -> None:
    print(f"[ACTION] {action_desc} -> {result}")


def log_info(message: str) -> None:
    print(f"[INFO] {message}")
