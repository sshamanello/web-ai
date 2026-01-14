"""Tool action schemas for validation."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class Goto(BaseModel):
    url: str = Field(..., description="URL to navigate to")


class Click(BaseModel):
    index: Optional[int] = Field(None, description="Observation element index to click")
    selector: Optional[str] = Field(None, description="Fallback selector if index is unavailable")

    @model_validator(mode="after")
    def require_index_or_selector(cls, values):
        if values.index is None and not values.selector:
            raise ValueError("Click action needs either index or selector")
        return values


class Type(BaseModel):
    index: Optional[int] = Field(None, description="Observation element index to type into")
    selector: Optional[str] = Field(None, description="Fallback selector when index is unavailable")
    text: str = Field(..., description="Text to insert")

    @model_validator(mode="after")
    def require_index_or_selector(cls, values):
        # Allow missing target; executor will attempt a best-effort resolution.
        return values


class Press(BaseModel):
    key: str = Field(..., description="Keyboard key to press")


class Scroll(BaseModel):
    delta_y: int = Field(..., description="Vertical scroll delta")


class WaitForIdle(BaseModel):
    timeout_ms: Optional[int] = Field(5000, description="Timeout to wait for idle")


class ExtractVisibleText(BaseModel):
    limit_chars: Optional[int] = Field(2000, description="Maximum characters to extract")


class GetPageInfo(BaseModel):
    pass


class AskUser(BaseModel):
    question: str = Field(..., description="Question for the user")


class Done(BaseModel):
    result: str = Field(..., description="Final summary of the task")
