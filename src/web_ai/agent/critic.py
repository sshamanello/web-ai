"""Judge/Critic pattern to detect stagnation and redirect strategy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..browser.observe import Observation
from .state import AgentState, ObservationDiff
from ..llm.client import JudgeDecision, LLMClient


@dataclass
class CriticFeedback:
    judge_decision: Optional[JudgeDecision] = None
    ask_user: bool = False


class AgentCritic:
    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client
        self.stuck_count = 0

    def review(
        self,
        state: AgentState,
        current_observation: Observation,
        diff: ObservationDiff,
        context: str,
    ) -> CriticFeedback:
        prev_url = state.last_observation.url if state.last_observation else None
        url_repeat = prev_url == current_observation.url
        repeating_action = (
            len(state.action_history) >= 2
            and state.action_history[-1][0] == state.action_history[-2][0]
        )
        tiny_diff = sum(
            len(getattr(diff, attr)) for attr in ("added", "removed", "changed")
        ) <= 2
        if url_repeat and tiny_diff and repeating_action:
            self.stuck_count += 1
        else:
            self.stuck_count = 0
        if self.stuck_count >= 2:
            judge = self.llm_client.judge_step(context)
            return CriticFeedback(
                judge_decision=judge, ask_user=not judge.is_progress
            )
        return CriticFeedback()
