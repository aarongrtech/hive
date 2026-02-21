"""Tests for framework.evolution.vectors."""

from __future__ import annotations

import pytest

from framework.evolution.vectors import (
    batch_distance_matrix,
    binary_vector_from_results,
    cosine_distance,
)


def test_cosine_distance_identical_vectors():
    assert cosine_distance([1, 1, 0, 1], [1, 1, 0, 1]) == pytest.approx(0.0)


def test_cosine_distance_orthogonal_vectors():
    assert cosine_distance([1, 0, 0], [0, 1, 0]) == pytest.approx(1.0)


def test_cosine_distance_partially_overlapping():
    # No overlap at all → 1.0
    assert cosine_distance([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(1.0)

    # Partial overlap → between 0 and 1
    d = cosine_distance([1, 1, 0], [1, 0, 1])
    assert 0.0 < d < 1.0


def test_cosine_distance_zero_vector():
    assert cosine_distance([0, 0, 0], [1, 1, 1]) == pytest.approx(1.0)
    assert cosine_distance([0, 0, 0], [0, 0, 0]) == pytest.approx(1.0)


def test_batch_distance_matrix_symmetric_zero_diagonal():
    vectors = [
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 1],
    ]
    matrix = batch_distance_matrix(vectors)

    n = len(vectors)
    for i in range(n):
        assert matrix[i][i] == pytest.approx(0.0)
        for j in range(n):
            assert matrix[i][j] == pytest.approx(matrix[j][i])

    # Empty input
    assert batch_distance_matrix([]) == []


def test_binary_vector_from_results():
    assert binary_vector_from_results([True, False, True, True, False]) == [1, 0, 1, 1, 0]
    assert binary_vector_from_results([]) == []
