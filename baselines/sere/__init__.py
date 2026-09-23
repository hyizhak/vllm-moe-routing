"""SERE: Similarity-based Expert Re-routing (Wu, Cheng et al., ICLR 2026).

Import-light: only torch-level building blocks live here because vLLM model
code imports them. Calibration (HF) lives in :mod:`baselines.sere.calibrate`.
"""

from baselines.sere.rerouting import (
    INVALID_EXPERT_ID,
    active_expert_mask,
    count_active_experts,
    merge_duplicate_slots,
    reroute_experts,
)
from baselines.sere.similarity import (
    SIMILARITY_METHODS,
    SimilarityAccumulator,
    cka_linear_similarity,
    cosine_similarity_matrix,
    frobenius_similarity_matrix,
    load_similarity,
    save_similarity,
)

__all__ = [
    "INVALID_EXPERT_ID",
    "SIMILARITY_METHODS",
    "SimilarityAccumulator",
    "active_expert_mask",
    "cka_linear_similarity",
    "cosine_similarity_matrix",
    "count_active_experts",
    "frobenius_similarity_matrix",
    "load_similarity",
    "merge_duplicate_slots",
    "reroute_experts",
    "save_similarity",
]
