"""
API request and response models — Pydantic v2 schemas.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TaskRequest(BaseModel):
    task: str = Field(..., min_length=3, max_length=10_000, description="The task to execute")
    agents: List[str] = Field(
        default=["planner", "researcher", "coder", "analyst"],
        description="Agents to use. Planner is always added automatically.",
    )
    config: Dict[str, Any] = Field(default_factory=dict)


class ConfigRequest(BaseModel):
    provider: str = Field(..., description="LLM provider: anthropic | openai | ollama")
    model: str = Field(..., description="Model name (e.g. claude-3-5-sonnet-20241022)")
    api_key: Optional[str] = Field(None, description="API key (stored in env, not persisted to disk)")
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)


class DocumentRequest(BaseModel):
    content: str = Field(..., min_length=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    doc_id: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class AgentResponse(BaseModel):
    name: str
    role: str
    provider: str
    model: str
    status: str
    memory_turns: int


class SessionSummary(BaseModel):
    id: str
    task: str
    created_at_iso: str


class HealthResponse(BaseModel):
    status: str
    version: str
    platform: str
    memory: Dict[str, Any]
