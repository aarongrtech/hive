"""GEA Evolution Engine — Group-Evolving Agents for Hive."""

from framework.evolution.archive import EvolutionArchive
from framework.evolution.schemas import (
    CampaignConfig,
    CampaignState,
    CandidateRecord,
    TaskResult,
)
from framework.evolution.selection import combined_score, knn_novelty, select_parents
from framework.evolution.vectors import (
    batch_distance_matrix,
    binary_vector_from_results,
    cosine_distance,
)

__all__ = [
    "EvolutionArchive",
    "CampaignConfig",
    "CampaignState",
    "CandidateRecord",
    "TaskResult",
    "combined_score",
    "knn_novelty",
    "select_parents",
    "batch_distance_matrix",
    "binary_vector_from_results",
    "cosine_distance",
]
