# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Canonical torch reference for the LASER routing kernel.

This is the single source of truth the kernel is tested against; the
benchmark harness imports it too, so the two can never drift. Keep it free of
pytest imports.
"""

import torch
import torch.nn.functional as F


def laser_routing_reference(
    gating_output: torch.Tensor,
    loads: torch.Tensor,
    locality_costs: torch.Tensor,
    select_noise: torch.Tensor,
    subsample_noise: torch.Tensor,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    epsilon_high: float,
    t_fix: float,
    load_scale_factor: float,
    locality_penalty_scale: float,
    is_random_mode: bool,
    t_fix_use_topk_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = F.softmax(gating_output.float(), dim=-1)

    base_weights, base_indices = torch.topk(probs, top_k, dim=-1)
    topk_mass = base_weights.sum(dim=-1)
    needs_laser = topk_mass < epsilon_high

    if t_fix_use_topk_ref:
        threshold = base_weights[:, top_k - 1 : top_k] * t_fix
    else:
        threshold = base_weights[:, :1] * t_fix
    mask_t = probs >= threshold
    mask_t.scatter_(1, base_indices, True)

    candidate_scores = select_noise.float() if is_random_mode else probs
    candidate_scores = candidate_scores.masked_fill(~mask_t, -float("inf"))
    candidate_values, candidate_indices = torch.topk(
        candidate_scores, k=max_candidates, dim=-1
    )

    subsample_scores = torch.gather(
        subsample_noise.float(), 1, candidate_indices
    )
    subsample_scores = subsample_scores.masked_fill(
        candidate_values == -float("inf"), -float("inf")
    )
    _, subset_local_indices = torch.topk(
        subsample_scores, k=m_choices, dim=-1
    )
    subset_indices = torch.gather(candidate_indices, 1, subset_local_indices)

    subset_mask = torch.zeros_like(mask_t)
    subset_mask.scatter_(1, subset_indices, True)
    subset_mask &= mask_t

    sort_keys = (
        loads.float().unsqueeze(0) * load_scale_factor
        + locality_costs.float().unsqueeze(0) * locality_penalty_scale
        - probs
    )
    sort_keys = sort_keys.masked_fill(~subset_mask, float("inf"))
    _, laser_ids = torch.topk(sort_keys, top_k, dim=-1, largest=False)
    laser_weights = torch.gather(probs, 1, laser_ids)

    final_ids = torch.where(needs_laser.unsqueeze(1), laser_ids, base_indices)
    final_weights = torch.where(
        needs_laser.unsqueeze(1), laser_weights, base_weights
    )

    counts = torch.zeros(
        gating_output.size(1), device=gating_output.device, dtype=torch.float32
    )
    flat_indices = final_ids.reshape(-1).to(torch.int64)
    ones = torch.ones_like(flat_indices, dtype=torch.float32)
    counts.scatter_add_(0, flat_indices, ones)

    return final_weights.to(torch.float32), final_ids.to(torch.int32), counts
