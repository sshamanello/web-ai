"""History tracking for agent steps, actions, and outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ActionEntry:
    name: str
    result: str
    success: bool
    details: Optional[Dict[str, Any]] = None


@dataclass
class StepEntry:
    goal: str
    url: str
    actions: List[ActionEntry]
    step_index: int
    error: Optional[str] = None
    screenshot_path: Optional[str] = None


@dataclass
class AgentHistory:
    steps: List[StepEntry] = field(default_factory=list)
    done: bool = False
    done_result: Optional[str] = None
    judge_verdict: Optional[bool] = None
    judge_reason: Optional[str] = None
    judge_failure_reason: Optional[str] = None
    judge_impossible: Optional[bool] = None
    judge_reached_captcha: Optional[bool] = None

    def add_step(
        self,
        goal: str,
        url: str,
        step_index: int,
        actions: List[ActionEntry],
        error: Optional[str] = None,
        screenshot_path: Optional[str] = None,
    ) -> None:
        self.steps.append(
            StepEntry(
                goal=goal,
                url=url,
                actions=actions,
                step_index=step_index,
                error=error,
                screenshot_path=screenshot_path,
            )
        )

    def urls(self) -> List[str]:
        return [step.url for step in self.steps]

    def action_names(self) -> List[str]:
        return [entry.name for step in self.steps for entry in step.actions]

    def has_errors(self) -> bool:
        return any(step.error or not all(action.success for action in step.actions) for step in self.steps)

    def last_action(self) -> Optional[ActionEntry]:
        if not self.steps:
            return None
        last_actions = self.steps[-1].actions
        return last_actions[-1] if last_actions else None

    def final_result(self) -> Optional[str]:
        if self.done_result:
            return self.done_result
        if not self.steps:
            return None
        return self.steps[-1].actions[-1].result if self.steps[-1].actions else None

    def mark_done(self, result: str) -> None:
        self.done = True
        self.done_result = result

    def set_judge_result(
        self,
        verdict: bool,
        reason: str,
        failure_reason: Optional[str] = None,
        impossible: Optional[bool] = None,
        reached_captcha: Optional[bool] = None,
    ) -> None:
        self.judge_verdict = verdict
        self.judge_reason = reason
        self.judge_failure_reason = failure_reason
        self.judge_impossible = impossible
        self.judge_reached_captcha = reached_captcha

    def screenshots(self) -> List[str]:
        return [step.screenshot_path for step in self.steps if step.screenshot_path]
