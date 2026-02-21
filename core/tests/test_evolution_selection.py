"""Tests for framework.evolution.selection."""

from __future__ import annotations

import pytest

from framework.evolution.selection import combined_score, knn_novelty, select_parents
from framework.evolution.vectors import cosine_distance


def test_knn_novelty_basic():
    candidate = [1, 0, 1, 0, 1]
    archive = [
        [1, 1, 0, 0, 1],
        [0, 0, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1],
    ]

    dists = sorted(cosine_distance(candidate, v) for v in archive)
    expected_k3 = sum(dists[:3]) / 3

    result = knn_novelty(candidate, archive, k=3)
    assert result == pytest.approx(expected_k3)

    # Fewer than k vectors → uses all available
    result_all = knn_novelty(candidate, archive, k=10)
    assert result_all == pytest.approx(sum(dists) / 4)

    # Empty archive → 0.0
    assert knn_novelty(candidate, [], k=3) == 0.0


def test_combined_score_calculation():
    assert combined_score(0.8, 0.64) == pytest.approx(0.64)
    assert combined_score(0.0, 0.5) == 0.0
    assert combined_score(0.5, 0.0) == 0.0
    assert combined_score(-0.1, 0.5) == 0.0
    assert combined_score(0.5, -0.1) == 0.0
    assert combined_score(1.0, 1.0) == pytest.approx(1.0)


def test_select_parents_top_k():
    candidates = [
        {"id": f"c{i}", "performance_score": s, "performance_vector": v}
        for i, (s, v) in enumerate([
            (0.9, [1, 0, 0, 0, 0]),
            (0.8, [0, 1, 0, 0, 0]),
            (0.7, [0, 0, 1, 0, 0]),
            (0.6, [0, 0, 0, 1, 0]),
            (0.5, [0, 0, 0, 0, 1]),
            (0.4, [1, 1, 0, 0, 0]),
            (0.3, [0, 0, 1, 1, 0]),
            (0.2, [1, 0, 1, 0, 0]),
            (0.1, [0, 1, 0, 1, 0]),
            (0.05, [1, 1, 1, 0, 0]),
        ])
    ]

    result = select_parents(candidates, k=2)
    assert len(result) == 2
    for r in result:
        assert "_combined_score" in r
        assert "_novelty" in r

    # Top 2 should match the first 2 from a full ranking
    all_results = select_parents(candidates, k=10)
    assert result[0]["id"] == all_results[0]["id"]
    assert result[1]["id"] == all_results[1]["id"]

    # Scores should be descending
    assert result[0]["_combined_score"] >= result[1]["_combined_score"]


def test_select_parents_identical_scores_tiebreak():
    candidates = [
        {"id": "a", "performance_score": 0.7, "performance_vector": [1, 1, 0, 0, 0]},
        {"id": "b", "performance_score": 0.7, "performance_vector": [0, 0, 1, 1, 0]},
        {"id": "c", "performance_score": 0.7, "performance_vector": [1, 0, 0, 0, 1]},
    ]

    result = select_parents(candidates, k=2)
    assert len(result) == 2

    # With identical performance, higher novelty → higher combined score → ranked first.
    # b is fully orthogonal to both a and c, giving it the highest novelty.
    assert result[0]["_novelty"] >= result[1]["_novelty"]
    assert result[0]["_combined_score"] >= result[1]["_combined_score"]
    assert result[0]["id"] == "b"


def test_select_parents_fewer_than_k():
    candidates = [
        {"id": "solo", "performance_score": 0.9, "performance_vector": [1, 0, 1]},
    ]

    result = select_parents(candidates, k=3)
    assert len(result) == 1
    assert result[0]["id"] == "solo"
    assert "_combined_score" in result[0]
    assert "_novelty" in result[0]
    # Single candidate has no others → novelty 0.0 → combined 0.0
    assert result[0]["_novelty"] == 0.0
    assert result[0]["_combined_score"] == 0.0


def test_novelty_bonus_breaks_performance_ties():
    candidates = [
        {"id": "novel", "performance_score": 0.7, "performance_vector": [0, 0, 1, 0, 1]},
        {"id": "common", "performance_score": 0.7, "performance_vector": [1, 1, 0, 0, 0]},
        {"id": "filler1", "performance_score": 0.3, "performance_vector": [1, 1, 0, 0, 0]},
        {"id": "filler2", "performance_score": 0.3, "performance_vector": [1, 1, 0, 0, 1]},
    ]

    result = select_parents(candidates, k=2)

    # "novel" is orthogonal to all fillers → higher novelty than "common"
    # which shares its exact vector with filler1
    novel_entry = next(r for r in result if r["id"] == "novel")
    common_entry = next(r for r in result if r["id"] == "common")

    assert novel_entry["_novelty"] > common_entry["_novelty"]
    assert novel_entry["_combined_score"] > common_entry["_combined_score"]
    assert result[0]["id"] == "novel"
    assert result[1]["id"] == "common"
