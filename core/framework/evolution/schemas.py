"""Pydantic models for GEA evolution campaigns."""

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field


class TaskResult(BaseModel):
    """Result of evaluating a single test case against a candidate."""

    task_id: str
    passed: bool
    error_message: str | None = None
    tokens_used: int = 0
    latency_ms: int = 0
    execution_path: list[str] = Field(default_factory=list)

    model_config = {"extra": "allow"}


class CandidateRecord(BaseModel):
    """A single candidate agent snapshot within an evolution campaign."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    iteration: int
    parent_ids: list[str] = Field(default_factory=list)
    config_hash: str
    graph_spec_json: str  # Serialized GraphSpec JSON
    performance_score: float = 0.0
    performance_vector: list[int] = Field(default_factory=list)  # Binary 0/1
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    metadata: dict = Field(default_factory=dict)

    model_config = {"extra": "allow"}


class CampaignConfig(BaseModel):
    """Configuration for an evolution campaign run."""

    name: str
    agent_path: str
    task_suite_path: str
    max_iterations: int = 50
    budget_limit_tokens: int | None = None
    selection_k: int = 2
    novelty_k: int = 5
    triage_model: str = "claude-haiku-4-5-20251001"
    evaluation_model: str = "claude-sonnet-4-6"
    reflection_model: str = "claude-sonnet-4-6"
    convergence_window: int = 5

    model_config = {"extra": "allow"}


class CampaignState(BaseModel):
    """Mutable state tracking an in-progress evolution campaign."""

    campaign_name: str
    current_iteration: int = 0
    total_tokens_spent: int = 0
    best_score: float = 0.0
    score_history: list[float] = Field(default_factory=list)
    converged: bool = False
    started_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    model_config = {"extra": "allow"}
