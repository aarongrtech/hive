"""Vector operations for GEA evolution — pure stdlib, no numpy."""

from __future__ import annotations

import math


def cosine_distance(a: list[int], b: list[int]) -> float:
    """Cosine distance between two binary vectors. Returns 0.0–1.0."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    sq_a = sum(x * x for x in a)
    sq_b = sum(x * x for x in b)

    if sq_a == 0 or sq_b == 0:
        return 1.0

    similarity = dot / math.sqrt(sq_a * sq_b)
    return max(0.0, 1.0 - similarity)


def batch_distance_matrix(vectors: list[list[int]]) -> list[list[float]]:
    """Pairwise cosine distance matrix (NxN, symmetric, 0-diagonal)."""
    n = len(vectors)
    if n == 0:
        return []

    matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = cosine_distance(vectors[i], vectors[j])
            matrix[i][j] = d
            matrix[j][i] = d
    return matrix


def binary_vector_from_results(results: list[bool]) -> list[int]:
    """Convert boolean results to a binary vector."""
    return [int(r) for r in results]
