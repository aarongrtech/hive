"""Parent selection for GEA evolution — KNN novelty + performance scoring."""

from __future__ import annotations

import math

from framework.evolution.vectors import cosine_distance


def knn_novelty(
    candidate_vector: list[int],
    archive_vectors: list[list[int]],
    k: int = 5,
) -> float:
    """Average cosine distance to the K nearest neighbours in the archive."""
    if not archive_vectors:
        return 0.0

    distances = sorted(cosine_distance(candidate_vector, v) for v in archive_vectors)
    k = min(k, len(distances))
    return sum(distances[:k]) / k


def combined_score(performance: float, novelty: float) -> float:
    """Blend performance with novelty: performance * sqrt(novelty)."""
    if performance <= 0 or novelty <= 0:
        return 0.0
    return performance * math.sqrt(novelty)


def select_parents(
    candidates: list[dict],
    k: int = 2,
    novelty_k: int = 5,
) -> list[dict]:
    """Select top-K parents ranked by combined performance + novelty."""
    scored: list[tuple[float, float, dict]] = []

    for i, cand in enumerate(candidates):
        others = [c["performance_vector"] for j, c in enumerate(candidates) if j != i]
        novelty = knn_novelty(cand["performance_vector"], others, k=novelty_k)
        score = combined_score(cand["performance_score"], novelty)
        enriched = {**cand, "_combined_score": score, "_novelty": novelty}
        scored.append((score, novelty, enriched))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [t[2] for t in scored[:k]]
