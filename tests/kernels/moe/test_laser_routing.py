# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CUDA LASER routing kernel.

Run `pytest tests/kernels/moe/test_laser_routing.py`.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.platforms import current_platform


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = F.softmax(gating_output.float(), dim=-1)

    base_weights, base_indices = torch.topk(probs, top_k, dim=-1)
    topk_mass = base_weights.sum(dim=-1)
    needs_laser = topk_mass < epsilon_high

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


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("num_tokens", [17])
@pytest.mark.parametrize("num_experts", [16, 160])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_random_mode", [False, True])
def test_laser_routing_matches_reference(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    dtype: torch.dtype,
    is_random_mode: bool,
):
    current_platform.seed_everything(0)

    device = "cuda"
    max_candidates = min(num_experts, top_k + 3)
    m_choices = min(max_candidates, top_k + 1)
    epsilon_high = 0.72
    t_fix = 0.15
    load_scale_factor = 1.25

    gating_output = torch.randn(
        (num_tokens, num_experts), device=device, dtype=dtype
    )
    loads = torch.rand((num_experts,), device=device, dtype=torch.float32)
    locality_costs = torch.randint(
        0, 2, (num_experts,), device=device, dtype=torch.int32
    ).to(dtype=torch.float32)
    select_noise = torch.rand_like(gating_output)
    subsample_noise = torch.rand_like(gating_output)
    locality_penalty_scale = 0.2

    ref_weights, ref_ids, ref_counts = laser_routing_reference(
        gating_output=gating_output,
        loads=loads,
        locality_costs=locality_costs,
        select_noise=select_noise,
        subsample_noise=subsample_noise,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=epsilon_high,
        t_fix=t_fix,
        load_scale_factor=load_scale_factor,
        locality_penalty_scale=locality_penalty_scale,
        is_random_mode=is_random_mode,
    )

    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
    counts = torch.zeros((num_experts,), device=device, dtype=torch.float32)

    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=counts,
        gating_output=gating_output.contiguous(),
        loads=loads.contiguous(),
        locality_costs=locality_costs.contiguous(),
        select_noise=select_noise.contiguous(),
        subsample_noise=subsample_noise.contiguous(),
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=epsilon_high,
        t_fix=t_fix,
        load_scale_factor=load_scale_factor,
        locality_penalty_scale=locality_penalty_scale,
        is_random_mode=is_random_mode,
    )

    weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(topk_weights, ref_weights, atol=weight_atol, rtol=0)
    torch.testing.assert_close(topk_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(counts, ref_counts, atol=0, rtol=0)
