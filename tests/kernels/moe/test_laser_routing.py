# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the CUDA LASER routing kernel.

Run `pytest tests/kernels/moe/test_laser_routing.py`.
"""

import math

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


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("num_tokens", [17])
@pytest.mark.parametrize("num_experts", [16, 160])
@pytest.mark.parametrize("top_k", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_random_mode", [False, True])
# max_cost_tier=2 exercises hierarchical (non-binary) comm-cost tiers.
@pytest.mark.parametrize("max_cost_tier", [1, 2])
# t_fix anchor: s(1) (legacy) vs s(k).
@pytest.mark.parametrize("t_fix_use_topk_ref", [False, True])
def test_laser_routing_matches_reference(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    dtype: torch.dtype,
    is_random_mode: bool,
    max_cost_tier: int,
    t_fix_use_topk_ref: bool,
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
        0, max_cost_tier + 1, (num_experts,), device=device, dtype=torch.int32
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
        t_fix_use_topk_ref=t_fix_use_topk_ref,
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
        t_fix_use_topk_ref=t_fix_use_topk_ref,
    )

    weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(topk_weights, ref_weights, atol=weight_atol, rtol=0)
    torch.testing.assert_close(topk_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(counts, ref_counts, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("num_experts", [64, 96])
@pytest.mark.parametrize("epsilon_high", [1.0, 0.6])
@pytest.mark.parametrize("load_scale_factor", [0.0, 1.25])
def test_laser_routing_hierarchical_token_tiers(
    num_experts: int,
    epsilon_high: float,
    load_scale_factor: float,
):
    """Hierarchical token-locality tiers in the CUDA op.

    (a) rank_node_ids=None must match the all-one-node + (0,1,1) tiers
    call bitwise (legacy binary compatibility), and (b) with all tokens
    owned by rank 0 and a 2-node topology, token mode must equal the
    per-expert-costs mode fed the host-computed tier vector."""
    current_platform.seed_everything(0)
    device = "cuda"
    num_tokens, top_k, ep_size = 33, 6, 4
    per_rank = num_experts // ep_size

    gating_output = torch.randn(num_tokens, num_experts, device=device)
    select_noise = torch.rand_like(gating_output)
    subsample_noise = torch.rand_like(gating_output)
    loads = torch.rand(num_experts, device=device)
    dummy_costs = torch.zeros(num_experts, device=device)
    expert_ranks = (
        torch.arange(num_experts, device=device, dtype=torch.int32) // per_rank
    )
    token_ranks = torch.zeros(num_tokens, device=device, dtype=torch.int32)

    def run(locality_costs, use_token, rank_node_ids, tiers):
        weights = torch.empty(
            (num_tokens, top_k), device=device, dtype=torch.float32
        )
        ids = torch.empty(
            (num_tokens, top_k), device=device, dtype=torch.int32
        )
        counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
        ops.laser_routing(
            topk_weights=weights,
            topk_ids=ids,
            counts=counts,
            gating_output=gating_output,
            loads=loads,
            locality_costs=locality_costs,
            select_noise=select_noise,
            subsample_noise=subsample_noise,
            top_k=top_k,
            max_candidates=12,
            m_choices=8,
            epsilon_high=epsilon_high,
            t_fix=0.3,
            load_scale_factor=load_scale_factor,
            locality_penalty_scale=8.0,
            is_random_mode=False,
            expert_locality_ranks=expert_ranks,
            token_owner_ranks=token_ranks,
            use_token_locality=use_token,
            rank_node_ids=rank_node_ids,
            token_tier_local=tiers[0],
            token_tier_intra=tiers[1],
            token_tier_inter=tiers[2],
        )
        return weights, ids, counts

    # (a) legacy binary == all-one-node with (0, 1, 1)
    legacy = run(dummy_costs, True, None, (0.0, 1.0, 1.0))
    one_node = torch.zeros(ep_size, device=device, dtype=torch.int32)
    binary_tiers = run(dummy_costs, True, one_node, (0.0, 1.0, 1.0))
    for a, b in zip(legacy, binary_tiers):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    # (b) 2-node hierarchy == per-expert costs computed on the host
    node_ids = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.int32)
    hier = run(dummy_costs, True, node_ids, (0.0, 1.0, 2.0))
    expected_costs = torch.where(
        expert_ranks == 0,
        torch.zeros((), device=device),
        torch.where(
            node_ids[expert_ranks.long()] == 0,
            torch.ones((), device=device),
            torch.full((), 2.0, device=device),
        ),
    ).float()
    per_expert = run(expected_costs, False, None, (0.0, 1.0, 1.0))
    for a, b in zip(hier, per_expert):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def _laser_rank_loads(
    topk_ids: torch.Tensor,
    rank_of_expert: torch.Tensor,
    num_ranks: int,
) -> torch.Tensor:
    ranks = rank_of_expert[topk_ids.reshape(-1).long()]
    return torch.bincount(ranks.long(), minlength=num_ranks)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capacity_factor", [1.0, 1.25, 2.0])
def test_laser_post_balance_caps_heavy_ranks(dtype, capacity_factor):
    """Post-balancing sheds a too-heavy rank's excess (lowest-count-priority)
    into less-loaded ranks within each token's candidate pool, reducing
    imbalance while preserving distinct top-k experts. Placement reads loads
    once and is approximate, so only the hot rank is guaranteed <= cap."""
    current_platform.seed_everything(0)
    device = "cuda"
    num_tokens = 64
    num_experts = 16
    num_ranks = 4
    experts_per_rank = num_experts // num_ranks
    top_k = 2

    # Contiguous placement: experts [0..3]->rank0, [4..7]->rank1, ...
    rank_of_expert = (
        torch.arange(num_experts, device=device, dtype=torch.int32)
        // experts_per_rank
    )

    # Logits that force plain top-2 = {0, 1} (both on rank 0) for every token,
    # with per-token noise so the shed-lowest-prob selection is well defined.
    gating = torch.randn(num_tokens, num_experts, device=device, dtype=dtype)
    gating[:, 0] += 20.0
    gating[:, 1] += 18.0
    gating = gating.contiguous()

    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)

    def route(post_balance: bool):
        topk_weights = torch.empty(
            (num_tokens, top_k), device=device, dtype=torch.float32
        )
        topk_ids = torch.empty(
            (num_tokens, top_k), device=device, dtype=torch.int32
        )
        counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
        ops.laser_routing(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            counts=counts,
            gating_output=gating,
            loads=zeros_e,
            locality_costs=zeros_e,
            select_noise=gating,
            subsample_noise=gating,
            top_k=top_k,
            max_candidates=num_experts,
            m_choices=num_experts,
            epsilon_high=1.0,
            t_fix=0.0,
            load_scale_factor=0.0,  # -> comm-only fast path
            locality_penalty_scale=0.0,
            is_random_mode=False,
            post_balance=post_balance,
            post_balance_capacity_factor=capacity_factor,
            post_balance_num_ranks=num_ranks,
            post_balance_expert_ranks=rank_of_expert,
        )
        return topk_weights, topk_ids

    _, baseline_ids = route(post_balance=False)
    balanced_weights, balanced_ids = route(post_balance=True)

    # Baseline: rank 0 is massively overloaded (every token routes to {0, 1}).
    baseline_loads = _laser_rank_loads(baseline_ids, rank_of_expert, num_ranks)
    assert baseline_loads[0].item() == num_tokens * top_k

    total = num_tokens * top_k
    cap = math.ceil(capacity_factor * total / num_ranks)
    balanced_loads = _laser_rank_loads(balanced_ids, rank_of_expert, num_ranks)

    # The hot rank sheds its excess down to capacity: it only ever loses slots
    # (its high initial load means it is never chosen as a least-loaded
    # destination), and with the full candidate pool every mover can place.
    assert int(balanced_loads[0].item()) <= cap
    assert int(balanced_loads[0].item()) < int(baseline_loads[0].item())
    # Overall imbalance drops. (This method reads loads once and does not
    # update them during placement, so destinations are only approximately
    # balanced and may exceed cap — hence no global max <= cap assertion.)
    assert int(balanced_loads.max().item()) < int(baseline_loads.max().item())
    # Nothing lost; every token still has top_k DISTINCT experts; weights sane.
    assert int(balanced_loads.sum().item()) == total
    assert balanced_ids.min().item() >= 0
    assert balanced_ids.max().item() < num_experts
    for row in balanced_ids.tolist():
        assert len(set(row)) == top_k
    assert torch.isfinite(balanced_weights).all()
    assert (balanced_weights >= 0).all()
    # NOTE: which specific tokens move is not deterministic (mover selection
    # rides an atomic per-rank arrival counter), so no run-to-run id equality
    # is asserted; the shed COUNT (hot rank -> cap) is what is stable.
