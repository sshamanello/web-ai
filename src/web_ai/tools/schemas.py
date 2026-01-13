"""Tool action schemas for validation."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class Goto(BaseModel):
    url: str = Field(..., description="URL to navigate to")


class Click(BaseModel):
    index: int = Field(..., description="Observation element index to click")


class Type(BaseModel):
    index: int = Field(..., description="Observation element index to type into")
    text: str = Field(..., description="Text to insert")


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


class Done(BaseModel):
    result: str = Field(..., description="Final summary of the task")

