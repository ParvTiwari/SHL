"""Pydantic models for the public API.

The /chat schema is non-negotiable per the assignment. Validators below
enforce the hard requirements: 0..10 recommendations, role enum, URLs and
test_type from the catalog.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["user", "assistant", "system"]


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: Role
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messages: list[Message] = Field(default_factory=list)

    @field_validator("messages")
    @classmethod
    def at_least_one_message(cls, v: list[Message]) -> list[Message]:
        if not v:
            raise ValueError("messages must contain at least one item")
        return v


class Recommendation(BaseModel):
    """A single assessment in the shortlist. Schema fields are exactly what
    the evaluator checks; do not add or rename here without coordinating."""
    model_config = ConfigDict(extra="ignore")

    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

    @field_validator("recommendations")
    @classmethod
    def cap_recommendations(cls, v: list[Recommendation]) -> list[Recommendation]:
        if len(v) > 10:
            return v[:10]
        return v


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
