"""Specialized sub-agents for focused tasks (extraction, summarization, etc.)."""

from __future__ import annotations

from dataclasses import dataclass

from ..llm.client import LLMClient


@dataclass
class SubAgentResult:
    success: bool
    message: str
    data: dict | None = None


class ExtractionSubAgent:
    """Summarize extracted visible text into a short, task-focused answer."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    def summarize(self, text: str, task: str) -> SubAgentResult:
        if not text.strip():
            return SubAgentResult(False, "No text to summarize")
        summary = self.llm_client.summarize_text(text=text, task=task)
        return SubAgentResult(True, "Summary ready", {"summary": summary})
