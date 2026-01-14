"""Lightweight event bus for browser session watchers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from collections import defaultdict
from typing import Any, Callable, Dict, List


@dataclass
class BrowserEvent:
    name: str
    payload: Dict[str, Any]
    timestamp: float


class EventBus:
    def __init__(self) -> None:
        self._subscribers: Dict[str, List[Callable[[BrowserEvent], None]]] = defaultdict(list)

    def subscribe(self, name: str, handler: Callable[[BrowserEvent], None]) -> None:
        self._subscribers[name].append(handler)

    def emit(self, name: str, **payload: Any) -> None:
        event = BrowserEvent(name=name, payload=payload, timestamp=time.time())
        for handler in list(self._subscribers.get(name, [])):
            try:
                handler(event)
            except Exception:
                continue
