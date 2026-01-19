"""Build LLM context with concise history, observation summary, and diffing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

from ..browser.observe import Observation, ObservationElement
from ..config.settings import ObservationLimits
from .state import AgentState, ObservationDiff


@dataclass
class AgentContextBuilder:
    limits: ObservationLimits

    def build_context(
        self,
        state: AgentState,
        current_goal: str,
        observation: Observation,
        diff: Optional[ObservationDiff],
        step: int,
    ) -> str:
        sections: List[str] = []
        sections.append(f"TASK: {state.task}")
        sections.append(f"CURRENT GOAL: {current_goal}")
        sections.append(f"STEP: {step}")
        sections.append(f"URL: {observation.url}")
        if observation.title:
            sections.append(f"TITLE: {observation.title}")

        # Add element count with more context
        interactive = sum(1 for e in observation.elements if e.clickable and e.visible)
        sections.append(f"ELEMENTS: {len(observation.elements)} total ({interactive} interactive/visible)")

        if observation.snapshot_meta:
            meta = observation.snapshot_meta
            sections.append(
                "CDP SNAPSHOT: "
                f"nodes={meta.get('cdp_total_nodes')}, "
                f"clickable={meta.get('cdp_clickable_nodes')}, "
                f"text_nodes={meta.get('cdp_text_nodes')}"
            )

        if state.last_plan:
            sections.append("PLAN (next steps):\n- " + "\n- ".join(state.last_plan))

        if state.subgoals:
            current = state.subgoals[state.current_subgoal_index] if state.current_subgoal_index < len(state.subgoals) else None
            remaining = state.subgoals[state.current_subgoal_index + 1 :] if state.current_subgoal_index + 1 < len(state.subgoals) else []
            if current:
                sections.append(f"CURRENT SUBGOAL: {current}")
            if remaining:
                sections.append("REMAINING SUBGOALS:\n- " + "\n- ".join(remaining))

        if state.action_history:
            history_lines = [
                f"- {desc}: {result}" for desc, result in state.action_history
            ]
            sections.append("RECENT ACTIONS:\n" + "\n".join(history_lines))

        if state.memory_lines:
            sections.append("WORKING MEMORY:\n" + "\n".join(state.memory_lines[-10:]))

        observation_text = self._render_observation(
            observation, diff, step, current_goal
        )
        sections.append(f"OBSERVATION:\n{observation_text}")
        return "\n\n".join(sections)

    def _render_observation(
        self,
        observation: Observation,
        diff: Optional[ObservationDiff],
        step: int,
        goal: str,
    ) -> str:
        if diff and step > 0:
            candidates = self._diff_lines(diff, goal)
            max_items = self.limits.max_elements_diff
        else:
            candidates = self._element_lines(observation.elements, goal)
            max_items = self.limits.max_elements_full
        if len(candidates) > max_items:
            candidates = candidates[:max_items]
        output = "\n".join(candidates)
        if len(output) > self.limits.max_chars_total:
            output = output[: self.limits.max_chars_total]
        return output or "no interactive elements captured"

    def _element_lines(
        self, elements: Iterable[ObservationElement], goal: str
    ) -> List[str]:
        scored = sorted(
            elements,
            key=lambda elem: self._score(elem, goal),
            reverse=True,
        )
        return [self._element_summary(elem) for elem in scored]

    def _diff_lines(self, diff: ObservationDiff, goal: str) -> List[str]:
        lines: List[str] = []
        for elem in diff.added:
            lines.append(f"+ {self._element_summary(elem)}")
        for elem in diff.removed:
            lines.append(f"- {self._element_summary(elem)}")
        for elem in diff.changed:
            lines.append(f"~ {self._element_summary(elem)}")
        return lines or ["no meaningful diff"]

    def _score(self, element: ObservationElement, goal: str) -> int:
        priority = 0
        if element.visible:
            priority += 5
        if element.enabled:
            priority += 2
        if element.role in self.limits.preferred_roles:
            priority += 3
        lower_name = element.name.lower()
        for token in goal.lower().split():
            if token and token in lower_name:
                priority += 4
        return priority

    def _element_summary(self, element: ObservationElement) -> str:
        """Create a concise but informative summary of an element."""
        state_parts = [
            f"{key}={value}" for key, value in element.state.items() if value is not None
        ]
        state_text = f" [{', '.join(state_parts)}]" if state_parts else ""

        # Prioritize name over role/tag for better identification
        name = element.name or element.role or element.tag
        # Truncate very long names
        if len(name) > 80:
            name = name[:77] + "..."

        scope = f" scope={element.scope_hint}" if element.scope_hint else ""

        # Build flags string (only show meaningful flags)
        flags = []
        if not element.visible:
            flags.append("hidden")
        if not element.enabled:
            flags.append("disabled")
        if element.clickable and element.visible:
            flags.append("clickable")
        if element.in_viewport and element.visible:
            flags.append("in_view")

        flags_text = f" ({','.join(flags)})" if flags else ""

        return f"[{element.index}] {element.role} '{name}'{state_text}{flags_text}{scope}"
