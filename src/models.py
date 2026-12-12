"""Pydantic schemas for function definitions, prompts, and outputs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FunctionDef(BaseModel):
    """Schema for one callable function definition."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]
    returns: dict[str, Any] = Field(default_factory=dict)


class PromptDef(BaseModel):
    """Schema for one natural-language prompt."""

    model_config = ConfigDict(extra="forbid")

    prompt: str


class FunctionCall(BaseModel):
    """Schema for one generated function call result."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, Any]
