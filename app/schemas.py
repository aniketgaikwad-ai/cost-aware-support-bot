"""API request/response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class Source(BaseModel):
    source: str
    heading: str = ""
    snippet: str
    score: float


class CostInfo(BaseModel):
    route: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    usage_source: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    route: str  # cache | small | large | handoff
    model: str
    route_reason: str
    complexity: float
    confidence: float
    sources: list[Source] = []
    cost: CostInfo
    handoff_id: str | None = None


class ResolveRequest(BaseModel):
    resolution_note: str = ""
