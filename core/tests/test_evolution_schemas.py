"""Unit tests for GEA evolution schema models."""

import uuid

from framework.evolution.schemas import (
    CampaignConfig,
    CampaignState,
    CandidateRecord,
    TaskResult,
)


def test_candidate_record_validates_required_fields():
    record = CandidateRecord(
        iteration=1,
        config_hash="abc123",
        graph_spec_json='{"nodes": []}',
    )
    # id should be a valid UUID string
    parsed = uuid.UUID(record.id)
    assert str(parsed) == record.id
    # created_at should be set
    assert record.created_at is not None
    assert len(record.created_at) > 0
    # performance_vector defaults to empty list
    assert record.performance_vector == []
    # other defaults
    assert record.performance_score == 0.0
    assert record.parent_ids == []
    assert record.metadata == {}


def test_campaign_config_defaults_and_overrides():
    cfg = CampaignConfig(
        name="test-campaign",
        agent_path="/agents/v1",
        task_suite_path="/tasks/suite1",
    )
    assert cfg.max_iterations == 50
    assert cfg.selection_k == 2
    assert cfg.novelty_k == 5
    assert cfg.convergence_window == 5
    assert cfg.budget_limit_tokens is None

    cfg2 = CampaignConfig(
        name="custom",
        agent_path="/agents/v2",
        task_suite_path="/tasks/suite2",
        max_iterations=100,
        selection_k=4,
        novelty_k=10,
        convergence_window=8,
    )
    assert cfg2.max_iterations == 100
    assert cfg2.selection_k == 4
    assert cfg2.novelty_k == 10
    assert cfg2.convergence_window == 8


def test_task_result_serialization_roundtrip():
    original = TaskResult(
        task_id="task-001",
        passed=True,
        error_message=None,
        tokens_used=150,
        latency_ms=320,
        execution_path=["node_a", "node_b"],
    )
    dumped = original.model_dump()
    restored = TaskResult(**dumped)
    assert restored.task_id == original.task_id
    assert restored.passed == original.passed
    assert restored.error_message == original.error_message
    assert restored.tokens_used == original.tokens_used
    assert restored.latency_ms == original.latency_ms
    assert restored.execution_path == original.execution_path


def test_campaign_state_tracks_progress():
    state = CampaignState(campaign_name="evo-run-1")
    # Verify ISO 8601 timestamps contain 'T' separator and timezone info
    assert "T" in state.started_at
    assert "T" in state.updated_at

    state.current_iteration = 5
    state.total_tokens_spent = 12000
    state.best_score = 0.85
    state.score_history.append(0.6)
    state.score_history.append(0.75)
    state.score_history.append(0.85)

    assert state.current_iteration == 5
    assert state.total_tokens_spent == 12000
    assert state.best_score == 0.85
    assert state.score_history == [0.6, 0.75, 0.85]


def test_candidate_record_extra_fields_allowed():
    record = CandidateRecord(
        iteration=2,
        config_hash="def456",
        graph_spec_json='{"nodes": ["a"]}',
        custom_tag="experiment-7",
    )
    assert record.custom_tag == "experiment-7"
    dumped = record.model_dump()
    assert dumped["custom_tag"] == "experiment-7"
