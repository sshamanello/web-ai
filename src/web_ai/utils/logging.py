"""Simple logging helpers for concise CLI output."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Optional

_log_sink: Optional[Callable[[str], None]] = None


def set_log_sink(sink: Optional[Callable[[str], None]]) -> None:
    global _log_sink
    _log_sink = sink


def _emit(line: str) -> None:
    print(line, flush=True)
    if _log_sink:
        try:
            _log_sink(line)
        except Exception:
            pass


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_step(step: int, goal: str) -> None:
    _emit(f"[STEP {step}] GOAL={goal}")


def log_action(action_desc: str, result: str) -> None:
    _emit(f"[ACTION] {action_desc} -> {result}")


def log_decision(goal: str, actions: list[str], memory_updates: list[str]) -> None:
    action_list = ", ".join(actions) if actions else "none"
    memory = ", ".join(memory_updates) if memory_updates else "no new memory"
    _emit(f"[DECISION] goal='{goal}' actions=[{action_list}] memory=[{memory}]")


def log_info(message: str) -> None:
    _emit(f"[INFO] {_ts()} {message}")


def log_warn(message: str) -> None:
    _emit(f"[WARN] {_ts()} {message}")


def log_error(message: str) -> None:
    _emit(f"[ERROR] {_ts()} {message}")
