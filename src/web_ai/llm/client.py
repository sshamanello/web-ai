"""Stub LLM client for decision making and judge role."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from pydantic import BaseModel

from ..tools.schemas import Done, ExtractVisibleText, Goto, GetPageInfo


@dataclass
class LLMDecision:
    next_goal: str
    actions: List[BaseModel]
    memory_updates: List[str] = field(default_factory=list)


@dataclass
class JudgeDecision:
    is_progress: bool
    suggestion_goal: Optional[str] = None
    suggestion_actions: List[BaseModel] = field(default_factory=list)
    summary: Optional[str] = None


class LLMClient:
    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        raise NotImplementedError

    def judge_step(self, context: str) -> JudgeDecision:
        raise NotImplementedError


class MockLLMClient(LLMClient):
    """Simple rule-based client to allow local testing without API keys."""

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        if "about:blank" in context:
            return LLMDecision(
                next_goal="Open a landing page",
                actions=[Goto(url="https://example.com")],
                memory_updates=["Planning to visit example.com"],
            )
        return LLMDecision(
            next_goal="Capture visible text",
            actions=[
                ExtractVisibleText(limit_chars=2000),
                Done(result="Grabbed visible text for review"),
            ],
            memory_updates=["Extracted text for the task"],
        )

    def judge_step(self, context: str) -> JudgeDecision:
        return JudgeDecision(
            is_progress=True,
            suggestion_goal="Refocus on the primary task",
            suggestion_actions=[GetPageInfo()],
            summary="No additional judge guidance in mock mode",
        )
