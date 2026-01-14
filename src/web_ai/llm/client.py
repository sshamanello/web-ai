"""LLM adapter for planning and judging decisions using OpenAI."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

from openai import OpenAI
from pydantic import BaseModel

from ..tools.schemas import (
    Click,
    Done,
    ExtractVisibleText,
    Goto,
    GetPageInfo,
    Press,
    Scroll,
    Type as TypeAction,
    WaitForIdle,
)


ACTION_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "Goto": Goto,
    "Click": Click,
    "Type": TypeAction,
    "Press": Press,
    "Scroll": Scroll,
    "WaitForIdle": WaitForIdle,
    "ExtractVisibleText": ExtractVisibleText,
    "GetPageInfo": GetPageInfo,
    "Done": Done,
}


@dataclass
class LLMDecision:
    next_goal: Optional[str]
    actions: List[BaseModel]
    memory_updates: List[str] = field(default_factory=list)


@dataclass
class JudgeDecision:
    is_progress: bool
    suggestion_goal: Optional[str] = None
    suggestion_actions: List[BaseModel] = field(default_factory=list)
    summary: Optional[str] = None


class LLMClient:
    """Abstract base for decision-making LLMs."""

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        raise NotImplementedError

    def judge_step(self, context: str) -> JudgeDecision:
        raise NotImplementedError


class OpenAIClient(LLMClient):
    """Uses the OpenAI Python client (>=1.0) for structured planning."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.4) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; cannot call OpenAI")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        planner_prompt = (
            "You are a structured agent planner. Respond only with JSON that contains:\n"
            "{\n"
            "  \"next_goal\": \"string\",\n"
            "  \"memory_updates\": [\"optional strings\"],\n"
            "  \"actions\": [{\"type\": \"ActionName\", \"params\": {}}]\n"
            "}\n"
            f"Available actions: {', '.join(tools)}\n"
            "Goal: follow the task and pick the most efficient action sequence based on the current observation diff."
        )
        content = "CONTEXT:\n" f"{context}\n\n" + planner_prompt
        response = self._chat(
            [
                {"role": "system", "content": "You are a deterministic browser automation planner."},
                {"role": "user", "content": content},
            ]
        )
        payload = self._extract_json(response)
        return LLMDecision(
            next_goal=payload.get("next_goal"),
            memory_updates=payload.get("memory_updates", []),
            actions=self._build_actions(payload.get("actions", [])),
        )

    def judge_step(self, context: str) -> JudgeDecision:
        critic_template = (
            "CONTEXT:\n"
            f"{context}\n\n"
            "Return JSON matching: {\"is_progress\": true, \"suggestion_goal\": null, \"suggestion_actions\": [], \"summary\": \"optional\"}"
        )
        response = self._chat(
            [
                {"role": "system", "content": "You are a critic evaluating progress."},
                {"role": "user", "content": critic_template},
            ]
        )
        payload = self._extract_json(response)
        return JudgeDecision(
            is_progress=bool(payload.get("is_progress", True)),
            suggestion_goal=payload.get("suggestion_goal"),
            suggestion_actions=self._build_actions(payload.get("suggestion_actions", [])),
            summary=payload.get("summary"),
        )

    def _chat(self, messages: List[Dict[str, str]]) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content

    def _extract_json(self, text: str) -> Dict[str, Any]:
        cleaned = self._strip_formatting(text)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("LLM response does not contain JSON")
        snippet = cleaned[start : end + 1]
        return json.loads(snippet)

    def _build_actions(self, entries: List[Dict[str, Any]]) -> List[BaseModel]:
        actions: List[BaseModel] = []
        for entry in entries:
            action_type = entry.get("type")
            params = entry.get("params") or {}
            schema = ACTION_SCHEMAS.get(action_type)
            if not schema:
                continue
            actions.append(schema(**params))
        return actions

    @staticmethod
    def _strip_formatting(text: str) -> str:
        no_backticks = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
        trimmed = no_backticks.strip().strip("'\"")
        return trimmed
