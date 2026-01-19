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
from ..utils.logging import log_warn, log_info, log_error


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

# Fuzzy mapping for common LLM mistakes
ACTION_ALIASES: Dict[str, str] = {
    "action": "Click",
    "extract": "ExtractVisibleText",
    "goto": "Goto",
    "navigate": "Goto",
    "type": "Type",
    "input": "Type",
    "enter": "Press",
    "click": "Click",
    "scroll": "Scroll",
    "done": "Done",
    "finish": "Done",
    "search": "Type",
    # Common hallucinated action types - map to ExtractVisibleText
    "extractproductlinks": "ExtractVisibleText",
    "extractlinks": "ExtractVisibleText",
    "getlinks": "ExtractVisibleText",
    "sortbyrating": "ExtractVisibleText",
    "sortproducts": "ExtractVisibleText",
    "filterbyrating": "Click",
    "selectproducts": "Click",
    "analyzeproducts": "ExtractVisibleText",
    "collectlinks": "ExtractVisibleText",
    "scrapeproducts": "ExtractVisibleText",
}


def _strip_formatting(text: str) -> str:
    no_backticks = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    return no_backticks.strip().strip("'\"")


def _extract_json(text: str) -> Dict[str, Any]:
    """Extract JSON from LLM response with improved error handling and logging."""
    cleaned = _strip_formatting(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        log_error(f"Failed to find JSON in response: {text[:500]}...")
        raise ValueError("LLM response does not contain JSON")
    snippet = cleaned[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError as e:
        log_error(f"JSON decode error: {e}. Snippet: {snippet[:500]}...")
        raise ValueError(f"Invalid JSON: {e}") from e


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
            "You are an intelligent browser automation agent. Analyze the page state and decide next actions.\n\n"
            "Respond ONLY with valid JSON (no markdown, no code blocks):\n"
            "{\n"
            "  \"next_goal\": \"brief description of immediate objective\",\n"
            "  \"plan\": [\"step 1\", \"step 2\"],\n"
            "  \"subgoals\": [\"optional milestone 1\", \"optional milestone 2\"],\n"
            "  \"memory_updates\": [\"important facts to remember\"],\n"
            "  \"actions\": [\n"
            "    {\"type\": \"ActionName\", \"params\": {\"param1\": \"value1\"}}\n"
            "  ]\n"
            "}\n\n"
            f"Available actions (ONLY these - NEVER invent new types):\n"
            f"{', '.join(tools)}\n\n"
            "Action schemas (EXACT format required):\n"
            "- Goto: {\"type\": \"Goto\", \"params\": {\"url\": \"https://example.com\"}}\n"
            "- Click: {\"type\": \"Click\", \"params\": {\"index\": 123}} or {\"selector\": \"css-selector\"}\n"
            "- Type: {\"type\": \"Type\", \"params\": {\"index\": 123, \"text\": \"text to type\"}}\n"
            "- Press: {\"type\": \"Press\", \"params\": {\"key\": \"Enter\"}}\n"
            "- Scroll: {\"type\": \"Scroll\", \"params\": {\"delta_y\": 600}}\n"
            "- ExtractVisibleText: {\"type\": \"ExtractVisibleText\", \"params\": {}} or {\"limit_chars\": 2000}\n"
            "- WaitForIdle: {\"type\": \"WaitForIdle\", \"params\": {}}\n"
            "- Done: {\"type\": \"Done\", \"params\": {\"result\": \"ACTUAL ANSWER to user's question\"}}\n\n"
            "CRITICAL RULES:\n"
            "1. Output ONLY raw JSON - no ```json``` markers, no markdown formatting\n"
            "2. NEVER invent action types like 'ExtractLinks', 'SortByRating', 'SelectProducts' - these DON'T EXIST\n"
            "3. Use ONLY the available actions listed above\n"
            "4. ExtractVisibleText gets page content - use ONCE per page, then Done with actual answer\n"
            "5. Use element INDEX from observation (prefer over selector)\n"
            "6. Maximum 3 actions per response\n"
            "7. If page is about:blank, use Goto to navigate\n"
            "8. After typing in search: Press Enter or Click search button\n"
            "9. CRITICAL: Done result must be the ACTUAL ANSWER, not a repeat of the task\n"
            "   - BAD: \"Find 5 products\" (this is the task, not the answer)\n"
            "   - GOOD: \"Here are the top 5 products: 1. Product A ($100) - https://link...\"\n"
            "10. Don't repeat ExtractVisibleText if URL didn't change - you already have the data\n\n"
            "How to complete tasks like 'find top 5 products':\n"
            "- Navigate to site (Goto)\n"
            "- Search for product (Type + Press Enter)\n"
            "- ExtractVisibleText ONCE to get product data\n"
            "- Done with ACTUAL formatted list: \"Top 5 Macbook M1 offers:\\n1. Product name - price - link\\n2. ...\"\n\n"
            "IMPORTANT: When using Done, provide the ACTUAL ANSWER based on extracted data, not the task description."
        )
        content = "CONTEXT:\n" f"{context}\n\n" + planner_prompt
        payload = self._chat_json(
            [
                {"role": "system", "content": "You are a browser automation agent. Use ONLY the provided action types. NEVER invent new ones. When using Done, always provide the actual answer, not the task."},
                {"role": "user", "content": content},
            ]
        )

        # Log the raw LLM response for debugging
        log_info(f"LLM response - next_goal: {payload.get('next_goal')}")
        log_info(f"LLM response - plan: {payload.get('plan', [])}")
        log_info(f"LLM response - subgoals: {payload.get('subgoals', [])}")
        log_info(f"LLM response - actions count: {len(payload.get('actions', []))}")

        return LLMDecision(
            next_goal=payload.get("next_goal"),
            memory_updates=payload.get("memory_updates", []),
            actions=self._build_actions(payload.get("actions", [])),
            plan=payload.get("plan", []) or [],
            subgoals=payload.get("subgoals", []) or [],
        )

    def judge_step(self, context: str) -> JudgeDecision:
        critic_template = (
            "Evaluate the agent's progress and determine if the task is complete.\n\n"
            "CONTEXT:\n"
            f"{context}\n\n"
            "Return ONLY raw JSON (no markdown):\n"
            "{\n"
            "  \"is_progress\": true/false,\n"
            "  \"is_done\": true/false,\n"
            "  \"done_result\": \"summary if task is complete, else null\",\n"
            "  \"suggestion_goal\": \"alternative goal if stuck, else null\",\n"
            "  \"suggestion_actions\": [{\"type\": \"Action\", \"params\": {}}],\n"
            "  \"summary\": \"brief observation\"\n"
            "}\n\n"
            "Rules:\n"
            "- is_done=true ONLY if task is FULLY satisfied and user would be satisfied with the result\n"
            "- is_progress=false if agent is repeating same actions or stuck in a loop\n"
            "- If is_done=true, provide done_result (1-2 sentences) and empty suggestion_actions\n"
            "- If stuck, provide suggestion_goal and optionally suggestion_actions to recover\n"
        )
        payload = self._chat_json(
            [
                {"role": "system", "content": "You are an objective progress evaluator. Respond only with JSON."},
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
        """Build action objects from LLM response with improved validation."""
        actions: List[BaseModel] = []
        if not isinstance(entries, list):
            log_error(f"Actions is not a list: {type(entries)} = {entries}")
            return actions

        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                log_warn(f"Action {idx} is not a dict: {type(entry)} = {entry}")
                continue

            action_type = entry.get("type")
            params = entry.get("params") or {}

            if not action_type:
                log_warn(f"Action {idx} missing 'type' field: {entry}")
                continue

            # Try exact match first
            schema = ACTION_SCHEMAS.get(action_type)

            # Try fuzzy match if exact failed
            if not schema:
                normalized = action_type.strip().lower()
                if normalized in ACTION_ALIASES:
                    action_type = ACTION_ALIASES[normalized]
                    schema = ACTION_SCHEMAS.get(action_type)
                    log_info(f"Action {idx}: Mapped '{entry.get('type')}' -> '{action_type}'")

            if not schema:
                log_warn(f"Action {idx}: Unknown type '{action_type}'. Available: {list(ACTION_SCHEMAS.keys())}")
                continue

            try:
                action_obj = schema(**params)
                actions.append(action_obj)
                log_info(f"Parsed action {idx}: {action_type} with params: {params}")
            except Exception as exc:
                log_error(f"Action {idx} ({action_type}) validation failed: {exc}. Params: {params}")
                # Continue with other actions instead of failing completely

        if not actions and entries:
            log_error(f"Failed to parse ANY actions from {len(entries)} entries")
        elif actions:
            log_info(f"Successfully parsed {len(actions)}/{len(entries)} actions")

        return actions

    @staticmethod
    def _encode_image(path: str) -> Optional[str]:
        try:
            with open(path, "rb") as handle:
                return base64.b64encode(handle.read()).decode("utf-8")
        except Exception:
            return None
