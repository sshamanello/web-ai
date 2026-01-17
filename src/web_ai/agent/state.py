"""Maintain agent state, history, and observation diffs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..browser.observe import Observation, ObservationElement
from ..config.settings import ACTION_HISTORY_LIMIT, MEMORY_LIMIT


@dataclass
class ObservationDiff:
    added: List[ObservationElement] = field(default_factory=list)
    removed: List[ObservationElement] = field(default_factory=list)
    changed: List[ObservationElement] = field(default_factory=list)


@dataclass
class AgentState:
    task: str
    step_count: int = 0
    memory_lines: List[str] = field(default_factory=list)
    last_goal: Optional[str] = None
    last_plan: Optional[List[str]] = None
    last_observation: Optional[Observation] = None
    last_elements_snapshot: dict[str, ObservationElement] = field(default_factory=dict)
    action_history: List[Tuple[str, str]] = field(default_factory=list)
    last_diff: Optional[ObservationDiff] = None
    about_blank_steps: int = 0
    captcha_detected: bool = False
    last_extracted_summary: Optional[str] = None
    last_extracted_links: List[dict] = field(default_factory=list)
    last_structured_result: Optional[str] = None
    subgoals: List[str] = field(default_factory=list)
    current_subgoal_index: int = 0
    last_click_index: Optional[int] = None
    repeat_clicks: int = 0

    def add_memory_line(self, line: str) -> None:
        self.memory_lines.append(line)
        if len(self.memory_lines) > MEMORY_LIMIT:
            self.memory_lines = self.memory_lines[-MEMORY_LIMIT:]

    def record_action(self, description: str, result: str) -> None:
        self.action_history.append((description, result))
        if len(self.action_history) > ACTION_HISTORY_LIMIT:
            self.action_history = self.action_history[-ACTION_HISTORY_LIMIT :]
        if description == "Click":
            import re

            match = re.search(r"Clicked element (\d+)", result)
            if match:
                index = int(match.group(1))
                if self.last_click_index == index:
                    self.repeat_clicks += 1
                else:
                    self.last_click_index = index
                    self.repeat_clicks = 1

    def update_observation(
        self, observation: Observation, diff: Optional[ObservationDiff] = None
    ) -> None:
        self.last_observation = observation
        self.last_elements_snapshot = {
            elem.signature(): elem for elem in observation.elements
        }
        self.last_diff = diff

    def compute_diff(self, observation: Observation) -> ObservationDiff:
        prev = self.last_elements_snapshot
        current = {elem.signature(): elem for elem in observation.elements}
        added = [elem for sig, elem in current.items() if sig not in prev]
        removed = [prev[sig] for sig in prev if sig not in current]
        changed = [
            elem
            for sig, elem in current.items()
            if sig in prev and elem.state != prev[sig].state
        ]
        diff = ObservationDiff(added=added, removed=removed, changed=changed)
        self.last_diff = diff
        return diff
