"""LLM adapter for planning and judging decisions using OpenAI."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

from openai import OpenAI
from pydantic import BaseModel

from ..tools.schemas import (
    AskUser,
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
from ..utils.logging import log_warn


ACTION_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "AskUser": AskUser,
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


def _strip_formatting(text: str) -> str:
    no_backticks = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    return no_backticks.strip().strip("'\"")


def _extract_json(text: str) -> Dict[str, Any]:
    cleaned = _strip_formatting(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("LLM response does not contain JSON")
    snippet = cleaned[start : end + 1]
    return json.loads(snippet)


@dataclass
class LLMDecision:
    next_goal: Optional[str]
    actions: List[BaseModel]
    memory_updates: List[str] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)
    subgoals: List[str] = field(default_factory=list)


@dataclass
class JudgeDecision:
    is_progress: bool
    is_done: bool = False
    done_result: Optional[str] = None
    suggestion_goal: Optional[str] = None
    suggestion_actions: List[BaseModel] = field(default_factory=list)
    summary: Optional[str] = None


class LLMClient:
    """Abstract base for decision-making LLMs."""

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        raise NotImplementedError

    def judge_step(self, context: str) -> JudgeDecision:
        raise NotImplementedError

    def extract_structured(self, text: str, task: str) -> Dict[str, Any]:
        raise NotImplementedError

    def summarize_text(self, text: str, task: str) -> str:
        raise NotImplementedError

    def judge_trajectory(
        self,
        task: str,
        final_result: str,
        steps: List[str],
        screenshot_paths: List[str],
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def detect_captcha(self, context: str) -> bool:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    """Uses Anthropic Messages API for planning and judging."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        try:
            from anthropic import Anthropic
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("anthropic package is not installed") from exc
        api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set; cannot call Anthropic")
        self.client = Anthropic(api_key=api_key, base_url=base_url) if base_url else Anthropic(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        planner_prompt = (
            "You are a structured agent planner. Respond only with JSON that contains:\n"
            "{\n"
            "  \"next_goal\": \"string\",\n"
            "  \"plan\": [\"short step 1\", \"short step 2\"],\n"
            "  \"subgoals\": [\"optional subgoal 1\", \"optional subgoal 2\"],\n"
            "  \"memory_updates\": [\"optional strings\"],\n"
            "  \"actions\": [{\"type\": \"ActionName\", \"params\": {}}]\n"
            "}\n"
            f"Available actions: {', '.join(tools)}\n"
            "Rules:\n"
            "- Output RAW JSON only (no markdown/code fences).\n"
            "- Use only the available actions and their schema fields.\n"
            "- Prefer element index from observation; use selector only if index is not available.\n"
            "- Keep actions per step <= 3.\n"
            "- If URL is about:blank or there are no interactive elements, do NOT use ExtractVisibleText.\n"
            "- In that case, choose a sensible Goto that is relevant to the task.\n"
            "- Never use example.com or other placeholder domains.\n"
            "- If typing in a search field, follow with Press Enter or click the search button.\n"
            "- Do not repeat identical Type actions on the same element if the URL did not change; try a submit action.\n"
            "- For Scroll, always provide delta_y.\n"
            "- If subgoals are not provided yet, propose 3-5 short subgoals.\n"
            "- If the task is already completed, output a single Done action with a short result.\n"
            "Goal: follow the task and pick the most efficient action sequence based on the current observation diff."
        )
        content = "CONTEXT:\n" f"{context}\n\n" + planner_prompt
        payload = self._messages_json(content)
        return LLMDecision(
            next_goal=payload.get("next_goal"),
            memory_updates=payload.get("memory_updates", []),
            actions=self._build_actions(payload.get("actions", [])),
            plan=payload.get("plan", []) or [],
            subgoals=payload.get("subgoals", []) or [],
        )

    def judge_step(self, context: str) -> JudgeDecision:
        critic_template = (
            "CONTEXT:\n"
            f"{context}\n\n"
            "Return RAW JSON matching:\n"
            "{\n"
            "  \"is_progress\": true,\n"
            "  \"is_done\": false,\n"
            "  \"done_result\": null,\n"
            "  \"suggestion_goal\": null,\n"
            "  \"suggestion_actions\": [],\n"
            "  \"summary\": \"optional\"\n"
            "}\n"
            "Rules:\n"
            "- Output RAW JSON only.\n"
        )
        payload = self._messages_json(critic_template)
        if not isinstance(payload, dict):
            payload = {}
        return JudgeDecision(
            is_progress=bool(payload.get("is_progress", True)),
            is_done=bool(payload.get("is_done", False)),
            done_result=payload.get("done_result"),
            suggestion_goal=payload.get("suggestion_goal"),
            suggestion_actions=self._build_actions(payload.get("suggestion_actions", [])),
            summary=payload.get("summary"),
        )

    def summarize_text(self, text: str, task: str) -> str:
        content = f"TASK:\n{task}\n\nTEXT:\n{text}\n\nReturn 1-3 sentences."
        response = self.client.messages.create(
            model=self.model,
            temperature=0.2,
            max_tokens=256,
            messages=[{"role": "user", "content": content}],
        )
        return (response.content[0].text or "").strip()

    def extract_structured(self, text: str, task: str) -> Dict[str, Any]:
        content = (
            "Return JSON with keys: summary (string), items (list), key_facts (list of strings).\n"
            "Items should be objects with best-effort fields such as name/title, price, rating, link, date, notes.\n"
            "Use only information present in the text.\n\n"
            f"TASK:\n{task}\n\nTEXT:\n{text}"
        )
        response = self.client.messages.create(
            model=self.model,
            temperature=0.2,
            max_tokens=512,
            messages=[{"role": "user", "content": content}],
        )
        payload = _extract_json(response.content[0].text or "{}")
        if not isinstance(payload, dict):
            return {"summary": "", "items": [], "key_facts": [], "_raw": str(payload)}
        return payload

    def judge_trajectory(
        self,
        task: str,
        final_result: str,
        steps: List[str],
        screenshot_paths: List[str],
    ) -> Dict[str, Any]:
        content = (
            "Return JSON with fields: verdict, reason, failure_reason, impossible_task, reached_captcha.\n"
            f"TASK:\n{task}\n\nRESULT:\n{final_result}\n\nSTEPS:\n" + "\n".join(steps)
        )
        response = self.client.messages.create(
            model=self.model,
            temperature=0.0,
            max_tokens=512,
            messages=[{"role": "user", "content": content}],
        )
        payload = _extract_json(response.content[0].text or "{}")
        if not isinstance(payload, dict):
            return {"verdict": False, "reason": "Invalid judge payload", "_raw": str(payload)}
        return payload

    def detect_captcha(self, context: str) -> bool:
        content = (
            "Return JSON with fields: is_captcha (true/false), reason (short).\n"
            f"CONTEXT:\n{context}"
        )
        response = self.client.messages.create(
            model=self.model,
            temperature=0.0,
            max_tokens=256,
            messages=[{"role": "user", "content": content}],
        )
        payload = _extract_json(response.content[0].text or "{}")
        if not isinstance(payload, dict):
            return False
        return bool(payload.get("is_captcha", False))

    def _messages_json(self, content: str) -> Dict[str, Any]:
        response = self.client.messages.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=1024,
            messages=[{"role": "user", "content": content}],
        )
        payload = _extract_json(response.content[0].text or "{}")
        if not isinstance(payload, dict):
            payload = {"_raw": str(payload)}
        return payload


class OpenAIClient(LLMClient):
    """Uses the OpenAI Python client (>=1.0) for structured planning."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.2,
        timeout_s: float = 60.0,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; cannot call OpenAI")
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s

    def decide_next_actions(self, context: str, tools: List[str]) -> LLMDecision:
        planner_prompt = (
            "You are a structured agent planner. Respond only with JSON that contains:\n"
            "{\n"
            "  \"next_goal\": \"string\",\n"
            "  \"plan\": [\"short step 1\", \"short step 2\"],\n"
            "  \"subgoals\": [\"optional subgoal 1\", \"optional subgoal 2\"],\n"
            "  \"memory_updates\": [\"optional strings\"],\n"
            "  \"actions\": [{\"type\": \"ActionName\", \"params\": {}}]\n"
            "}\n"
            f"Available actions: {', '.join(tools)}\n"
            "Rules:\n"
            "- Output RAW JSON only (no markdown/code fences).\n"
            "- Use only the available actions and their schema fields.\n"
            "- Prefer element index from observation; use selector only if index is not available.\n"
            "- Keep actions per step <= 3.\n"
            "- If any action would be destructive or unsafe, propose it explicitly and expect manual confirmation.\n"
            "- If URL is about:blank or there are no interactive elements, do NOT use ExtractVisibleText.\n"
            "- In that case, choose a sensible Goto that is relevant to the task.\n"
            "- Never use example.com or other placeholder domains.\n"
            "- If typing in a search field, follow with Press Enter or click the search button.\n"
            "- Do not repeat identical Type actions on the same element if the URL did not change; try a submit action.\n"
            "- For Scroll, always provide delta_y.\n"
            "- If subgoals are not provided yet, propose 3-5 short subgoals.\n"
            "- If the task is already completed, output a single Done action with a short result.\n"
            "Goal: follow the task and pick the most efficient action sequence based on the current observation diff."
        )
        content = "CONTEXT:\n" f"{context}\n\n" + planner_prompt
        payload = self._chat_json(
            [
                {"role": "system", "content": "You are a deterministic browser automation planner."},
                {"role": "user", "content": content},
            ]
        )
        return LLMDecision(
            next_goal=payload.get("next_goal"),
            memory_updates=payload.get("memory_updates", []),
            actions=self._build_actions(payload.get("actions", [])),
            plan=payload.get("plan", []) or [],
            subgoals=payload.get("subgoals", []) or [],
        )

    def judge_step(self, context: str) -> JudgeDecision:
        critic_template = (
            "CONTEXT:\n"
            f"{context}\n\n"
            "Return RAW JSON matching:\n"
            "{\n"
            "  \"is_progress\": true,\n"
            "  \"is_done\": false,\n"
            "  \"done_result\": null,\n"
            "  \"suggestion_goal\": null,\n"
            "  \"suggestion_actions\": [],\n"
            "  \"summary\": \"optional\"\n"
            "}\n"
            "Rules:\n"
            "- Output RAW JSON only.\n"
            "- Mark is_done=true ONLY if the task is fully satisfied in the current page state.\n"
            "- If is_done=true, provide done_result (1-2 sentences) and leave suggestion_actions empty.\n"
        )
        payload = self._chat_json(
            [
                {"role": "system", "content": "You are a critic evaluating progress."},
                {"role": "user", "content": critic_template},
            ]
        )
        if not isinstance(payload, dict):
            payload = {}
        return JudgeDecision(
            is_progress=bool(payload.get("is_progress", True)),
            is_done=bool(payload.get("is_done", False)),
            done_result=payload.get("done_result"),
            suggestion_goal=payload.get("suggestion_goal"),
            suggestion_actions=self._build_actions(payload.get("suggestion_actions", [])),
            summary=payload.get("summary"),
        )

    def _chat_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        started = time.monotonic()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                response_format={"type": "json_object"},
                timeout=self.timeout_s,
            )
            content = response.choices[0].message.content or "{}"
            cleaned = _strip_formatting(content)
            payload = json.loads(cleaned)
        except Exception:
            # Fallback for models/accounts that don't support JSON mode.
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                timeout=self.timeout_s,
            )
            content = response.choices[0].message.content or ""
            payload = _extract_json(content)
        elapsed_ms = int((time.monotonic() - started) * 1000)
        if not isinstance(payload, dict):
            payload = {"_raw": str(payload)}
        payload["_meta"] = {"elapsed_ms": elapsed_ms}
        return payload

    def summarize_text(self, text: str, task: str) -> str:
        prompt = (
            "Summarize the provided text for the user task. "
            "Return 1-3 short sentences, no markdown."
        )
        content = f"TASK:\n{task}\n\nTEXT:\n{text}"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a concise summarizer."},
                {"role": "user", "content": f"{prompt}\n\n{content}"},
            ],
            temperature=0.2,
            timeout=self.timeout_s,
        )
        return (response.choices[0].message.content or "").strip()

    def extract_structured(self, text: str, task: str) -> Dict[str, Any]:
        prompt = (
            "Return JSON with keys: summary (string), items (list), key_facts (list of strings).\n"
            "Items should be objects with best-effort fields such as name/title, price, rating, link, date, notes.\n"
            "Use only information present in the text.\n"
        )
        content = f"TASK:\n{task}\n\nTEXT:\n{text}"
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You extract structured data from text."},
                {"role": "user", "content": f"{prompt}\n\n{content}"},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
            timeout=self.timeout_s,
        )
        payload = json.loads(_strip_formatting(response.choices[0].message.content or "{}"))
        if not isinstance(payload, dict):
            return {"summary": "", "items": [], "key_facts": [], "_raw": str(payload)}
        return payload

    def judge_trajectory(
        self,
        task: str,
        final_result: str,
        steps: List[str],
        screenshot_paths: List[str],
    ) -> Dict[str, Any]:
        prompt = (
            "You are judging whether the agent completed the task.\n"
            "Return JSON with fields:\n"
            "{\n"
            "  \"verdict\": true/false,\n"
            "  \"reason\": \"short explanation\",\n"
            "  \"failure_reason\": \"short failure reason if verdict=false\",\n"
            "  \"impossible_task\": true/false,\n"
            "  \"reached_captcha\": true/false\n"
            "}\n"
            "Be strict: if login/captcha blocked the task, verdict=false and reached_captcha=true."
        )
        parts: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": f"TASK:\n{task}\n\nRESULT:\n{final_result}\n\nSTEPS:\n" + "\n".join(steps),
            }
        ]
        for path in screenshot_paths[-3:]:
            encoded = self._encode_image(path)
            if not encoded:
                continue
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a strict evaluator."},
                {"role": "user", "content": parts},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=self.timeout_s,
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(_strip_formatting(content))
        if not isinstance(payload, dict):
            return {"verdict": False, "reason": "Invalid judge payload", "_raw": str(payload)}
        return payload

    def detect_captcha(self, context: str) -> bool:
        prompt = "Return JSON with fields: is_captcha (true/false), reason (short)."
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You detect captcha pages from context."},
                {"role": "user", "content": f"{prompt}\n\nCONTEXT:\n{context}"},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            timeout=self.timeout_s,
        )
        payload = json.loads(_strip_formatting(response.choices[0].message.content or "{}"))
        if not isinstance(payload, dict):
            return False
        return bool(payload.get("is_captcha", False))

    def _build_actions(self, entries: List[Dict[str, Any]]) -> List[BaseModel]:
        actions: List[BaseModel] = []
        if not isinstance(entries, list):
            return actions
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            action_type = entry.get("type")
            params = entry.get("params") or {}
            schema = ACTION_SCHEMAS.get(action_type)
            if not schema:
                continue
            try:
                actions.append(schema(**params))
            except Exception as exc:  # noqa: BLE001
                log_warn(f"Skipping invalid action {action_type}: {exc}")
        return actions

    @staticmethod
    def _encode_image(path: str) -> Optional[str]:
        try:
            with open(path, "rb") as handle:
                return base64.b64encode(handle.read()).decode("utf-8")
        except Exception:
            return None
