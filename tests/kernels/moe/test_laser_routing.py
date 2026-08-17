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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "num_experts,top_k,max_candidates,m_choices,t_fix",
    [
        (64, 6, 17, 16, 0.0),
        (64, 6, 32, 22, 0.3),
        (64, 6, 32, 26, 0.0),
        (64, 6, 32, 30, 0.3),
        (128, 8, 32, 26, 0.0),
        (128, 8, 32, 30, 0.0),
    ],
)
def test_laser_comm_only_wide32_warp_matches_reference(
    dtype,
    num_experts,
    top_k,
    max_candidates,
    m_choices,
    t_fix,
):
    """The serving-hot 17<=C<=32 warp path matches LASER semantics."""
    device = "cuda"
    num_tokens = 19

    # Strictly separated logits avoid dtype-dependent top-k tie ordering while
    # row rotations exercise different expert owners within each warp group.
    base = -0.05 * torch.arange(
        num_experts, device=device, dtype=torch.float32
    )
    gating_output = torch.stack(
        [base.roll(shifts=row) for row in range(num_tokens)]
    ).to(dtype)
    row = torch.arange(num_tokens, device=device, dtype=torch.int64)[:, None]
    col = torch.arange(num_experts, device=device, dtype=torch.int64)[None, :]
    subsample_noise = (
        ((37 * col + 17 * row) % num_experts).float() / num_experts
    ).to(dtype)
    loads = torch.zeros(num_experts, device=device, dtype=torch.float32)
    locality_costs = (
        torch.arange(num_experts, device=device, dtype=torch.float32) % 4
    )
    empty_i = torch.empty(0, device=device, dtype=torch.int32)
    locality_penalty_scale = 0.01

    ref_weights, ref_ids, _ = laser_routing_reference(
        gating_output=gating_output,
        loads=loads,
        locality_costs=locality_costs,
        select_noise=gating_output,
        subsample_noise=subsample_noise,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=1.0,
        t_fix=t_fix,
        load_scale_factor=0.0,
        locality_penalty_scale=locality_penalty_scale,
        is_random_mode=False,
    )

    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.int32
    )
    counts = torch.zeros(num_experts, device=device, dtype=torch.float32)

    def route(subsample):
        ops.laser_routing(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            counts=counts,
            gating_output=gating_output.contiguous(),
            loads=loads,
            locality_costs=locality_costs,
            expert_locality_ranks=empty_i,
            token_owner_ranks=empty_i,
            select_noise=gating_output.contiguous(),
            subsample_noise=subsample.contiguous(),
            top_k=top_k,
            max_candidates=max_candidates,
            m_choices=m_choices,
            epsilon_high=1.0,
            t_fix=t_fix,
            load_scale_factor=0.0,
            locality_penalty_scale=locality_penalty_scale,
            is_random_mode=False,
        )

    route(subsample_noise)
    weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(topk_weights, ref_weights, atol=weight_atol, rtol=0)
    torch.testing.assert_close(topk_ids, ref_ids, atol=0, rtol=0)
    # COMM_ONLY deliberately avoids the load-accounting atomics.
    assert torch.count_nonzero(counts).item() == 0

    # Production uses an int64 device counter for generated C->M noise. Its
    # exact subset is stochastic, but the counter and routing invariants hold.
    counter = torch.zeros(1, device=device, dtype=torch.int64)
    route(counter)
    assert int(counter.item()) == num_tokens
    assert topk_ids.min().item() >= 0
    assert topk_ids.max().item() < num_experts
    assert torch.isfinite(topk_weights).all()
    for ids in topk_ids.tolist():
        assert len(set(ids)) == top_k

    if (
        dtype == torch.float32
        and num_experts == 64
        and max_candidates == 32
        and m_choices == 26
        and t_fix == 0.0
    ):
        # Identical rows isolate the generated C->M noise in the new wide
        # warp path. The old row-affine XOR cancellation produced one subset
        # (and therefore one expert tuple) for the entire launch.
        gating_output.copy_(base.expand(num_tokens, -1))
        counter.zero_()
        route(counter)
        assert int(counter.item()) == num_tokens
        assert len({tuple(ids) for ids in topk_ids.tolist()}) > 1

        graph = torch.cuda.CUDAGraph()
        counter.zero_()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            route(counter)
        graph.replay()
        first_replay_ids = topk_ids.clone()
        first_replay_counter = int(counter.item())
        graph.replay()
        second_replay_ids = topk_ids.clone()
        second_replay_counter = int(counter.item())
        assert second_replay_counter - first_replay_counter == num_tokens
        assert not torch.equal(first_replay_ids, second_replay_ids)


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
@pytest.mark.parametrize("num_experts", [8, 10])
def test_laser_minimizes_incremental_remote_rank_fanout(num_experts):
    """After the first expert, reuse an open remote rank when possible."""
    device = "cuda"
    top_k = 4
    expert_ranks = (
        torch.arange(num_experts, device=device, dtype=torch.int32) // 2
    )
    locality_costs = (expert_ranks != 0).to(dtype=torch.float32)
    logits = torch.full(
        (1, num_experts), -20.0, device=device, dtype=torch.float32
    )
    # Experts 0/1 are local. Without fan-out minimization the two best remote
    # experts are 2 (rank 1) and 4 (rank 2). Once expert 2 opens rank 1, the
    # incremental cost should make expert 3 beat expert 4 for slot four.
    logits[0, :6] = torch.tensor(
        [8.0, 7.0, 6.0, 0.0, 5.5, -1.0], device=device
    )

    def run(minimize_fanout):
        weights = torch.empty((1, top_k), device=device, dtype=torch.float32)
        ids = torch.empty((1, top_k), device=device, dtype=torch.int32)
        zeros = torch.zeros(num_experts, device=device, dtype=torch.float32)
        ops.laser_routing(
            topk_weights=weights,
            topk_ids=ids,
            counts=zeros,
            gating_output=logits,
            loads=zeros,
            locality_costs=locality_costs,
            select_noise=logits,
            subsample_noise=logits,
            top_k=top_k,
            max_candidates=num_experts,
            m_choices=num_experts,
            epsilon_high=1.0,
            t_fix=0.0,
            load_scale_factor=0.0,
            locality_penalty_scale=10.0,
            is_random_mode=False,
            expert_locality_ranks=expert_ranks,
            minimize_fanout=minimize_fanout,
            fanout_source_rank=0,
            fanout_num_ranks=(num_experts + 1) // 2,
        )
        return ids

    torch.testing.assert_close(
        run(False), torch.tensor([[0, 1, 2, 4]], device=device, dtype=torch.int32)
    )
    torch.testing.assert_close(
        run(True), torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    )


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capacity_factor", [1.0, 1.25, 2.0])
def test_laser_post_balance_caps_heavy_ranks(dtype, capacity_factor):
    """Post-balancing sheds a too-heavy rank's weakest slots into less-loaded
    ranks within each token's candidate pool, while preserving distinct top-k
    experts. With a full candidate pool, live destination reservations make
    every rank respect the cap; constrained pools may still leave a source
    above cap when no eligible destination remains."""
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
        rank_load_workspace = (
            torch.empty(num_ranks + 1, device=device, dtype=torch.int32)
            if post_balance
            else None
        )
        pool_ids_workspace = (
            torch.empty(
                num_tokens * num_experts,
                device=device,
                dtype=torch.int32,
            )
            if post_balance
            else None
        )
        pool_prob_workspace = (
            torch.empty(
                num_tokens * num_experts,
                device=device,
                dtype=torch.float32,
            )
            if post_balance
            else None
        )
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
            post_balance_rank_load_workspace=rank_load_workspace,
            post_balance_pool_ids_workspace=pool_ids_workspace,
            post_balance_pool_prob_workspace=pool_prob_workspace,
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
    # The full candidate pool makes the target feasible. Live atomic
    # reservations prevent every destination from crossing the cap.
    assert int(balanced_loads.max().item()) <= cap
    # Overall imbalance drops.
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


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
def test_laser_post_balance_constrained_pool_never_overfills_destinations():
    """An EP8 pool that exposes too few ranks cannot satisfy the global cap.

    The overloaded source may remain above cap, but ranks that receive moved
    assignments must never cross it. This exercises failed destination claims
    and their rollback under heavy contention.
    """
    device = "cuda"
    num_tokens = 256
    num_experts = num_ranks = 8
    top_k = 2
    capacity_factor = 1.1
    rank_of_expert = torch.arange(
        num_experts, device=device, dtype=torch.int32
    )

    gating = torch.full(
        (num_tokens, num_experts), -20.0, device=device, dtype=torch.float32
    )
    # Plain top-k puts every slot on ranks 0/1. The post-balance C=6/M=5
    # pool is deterministically subsampled by gating score to ranks 0..4, so
    # ranks 5..7 are unreachable and full balance is infeasible.
    for expert in range(num_experts):
        gating[:, expert] = 10.0 - expert

    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.int32
    )
    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)
    rank_load_workspace = torch.empty(
        num_ranks + 1, device=device, dtype=torch.int32
    )
    pool_ids_workspace = torch.empty(
        num_tokens * 5, device=device, dtype=torch.int32
    )
    pool_prob_workspace = torch.empty(
        num_tokens * 5, device=device, dtype=torch.float32
    )
    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=zeros_e,
        gating_output=gating,
        loads=zeros_e,
        locality_costs=zeros_e,
        select_noise=gating,
        subsample_noise=gating,
        top_k=top_k,
        max_candidates=top_k,
        m_choices=top_k,
        epsilon_high=1.0,
        t_fix=0.0,
        load_scale_factor=0.0,
        locality_penalty_scale=0.0,
        is_random_mode=False,
        post_balance=True,
        post_balance_capacity_factor=capacity_factor,
        post_balance_num_ranks=num_ranks,
        post_balance_expert_ranks=rank_of_expert,
        post_balance_max_candidates=6,
        post_balance_m_choices=5,
        post_balance_rank_load_workspace=rank_load_workspace,
        post_balance_pool_ids_workspace=pool_ids_workspace,
        post_balance_pool_prob_workspace=pool_prob_workspace,
    )

    loads = _laser_rank_loads(topk_ids, rank_of_expert, num_ranks)
    cap = math.ceil(capacity_factor * num_tokens * top_k / num_ranks)
    assert int(loads[2:].max().item()) <= cap
    assert int(loads[:2].max().item()) > cap
    assert int(loads.sum().item()) == num_tokens * top_k


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize(
    (
        "num_experts,num_ranks,top_k,max_candidates,m_choices,"
        "generated_noise"
    ),
    [
        (64, 4, 6, 17, 16, False),
        (64, 4, 6, 32, 22, False),
        (64, 4, 6, 32, 26, False),
        (64, 4, 6, 32, 30, False),
        (128, 8, 8, 33, 32, False),
        (128, 8, 8, 64, 52, True),
        (128, 8, 8, 64, 56, False),
        (128, 8, 8, 64, 60, False),
    ],
)
def test_laser_post_balance_supports_wide_candidate_pools(
    num_experts,
    num_ranks,
    top_k,
    max_candidates,
    m_choices,
    generated_noise,
):
    """C=32/64 reconstructs the exact C->M pool and safely rebalances.

    The first top-k experts all map to rank 0, while the remaining experts are
    striped across the other ranks. Slowly descending logits keep all C
    candidates above t_fix=0.3. Explicit-noise cases produce exactly experts
    [0, M); one C=64 case exercises production's generated device-counter
    noise and validates its set invariants.
    """
    device = "cuda"
    num_tokens = 128
    capacity_factor = 1.25

    rank_of_expert = torch.empty(
        num_experts, device=device, dtype=torch.int32
    )
    rank_of_expert[:top_k] = 0
    rank_of_expert[top_k:] = (
        torch.arange(num_experts - top_k, device=device, dtype=torch.int32)
        % (num_ranks - 1)
    ) + 1

    row = -0.005 * torch.arange(
        num_experts, device=device, dtype=torch.float32
    )
    gating = row.expand(num_tokens, -1).contiguous()
    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)
    empty_i = torch.empty(0, device=device, dtype=torch.int32)
    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.int32
    )
    rank_load_workspace = torch.empty(
        num_ranks + 1, device=device, dtype=torch.int32
    )
    pool_ids_workspace = torch.empty(
        num_tokens * m_choices, device=device, dtype=torch.int32
    )
    pool_prob_workspace = torch.empty(
        num_tokens * m_choices, device=device, dtype=torch.float32
    )
    subsample_noise = (
        torch.zeros(1, device=device, dtype=torch.int64)
        if generated_noise
        else gating
    )

    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=zeros_e,
        gating_output=gating,
        loads=zeros_e,
        locality_costs=zeros_e,
        expert_locality_ranks=empty_i,
        token_owner_ranks=empty_i,
        select_noise=gating,
        subsample_noise=subsample_noise,
        top_k=top_k,
        # epsilon_high=0 makes the first stage an exact plain-top-k reference.
        max_candidates=top_k,
        m_choices=top_k,
        epsilon_high=0.0,
        t_fix=0.3,
        load_scale_factor=0.0,
        locality_penalty_scale=0.0,
        is_random_mode=False,
        post_balance=True,
        post_balance_capacity_factor=capacity_factor,
        post_balance_num_ranks=num_ranks,
        post_balance_expert_ranks=rank_of_expert,
        post_balance_max_candidates=max_candidates,
        post_balance_m_choices=m_choices,
        post_balance_rank_load_workspace=rank_load_workspace,
        post_balance_pool_ids_workspace=pool_ids_workspace,
        post_balance_pool_prob_workspace=pool_prob_workspace,
    )

    pools = pool_ids_workspace.view(num_tokens, m_choices)
    if generated_noise:
        # The plain-top-k assignment launch and PB derive each reserve one
        # graph-safe RNG counter slot per row.
        assert int(subsample_noise.item()) == 2 * num_tokens
        assert pools.min().item() >= 0
        assert pools.max().item() < max_candidates
        pool_rows = pools.tolist()
        for pool in pool_rows:
            assert len(set(pool)) == m_choices
        # Identical logits isolate the generated RNG: the patched row
        # diffusion must not repeat one eviction pattern across the launch.
        assert len({tuple(pool) for pool in pool_rows}) > 1
    else:
        expected_pool = torch.arange(
            m_choices, device=device, dtype=torch.int32
        ).expand(num_tokens, -1)
        torch.testing.assert_close(pools, expected_pool)
    assert torch.isfinite(pool_prob_workspace).all()
    assert (pool_prob_workspace >= 0).all()

    loads = _laser_rank_loads(topk_ids, rank_of_expert, num_ranks)
    total = num_tokens * top_k
    cap = math.ceil(capacity_factor * total / num_ranks)
    assert int(loads.sum().item()) == total
    assert int(loads[0].item()) <= cap
    assert int(loads.max().item()) <= cap
    assert torch.isfinite(topk_weights).all()
    assert (topk_weights >= 0).all()
    for ids in topk_ids.tolist():
        assert len(set(ids)) == top_k


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
def test_laser_post_balance_wide_pool_uses_compact_prefix():
    """Wide derive stops at the t_fix boundary and emits one sentinel."""
    device = "cuda"
    num_tokens = 64
    num_experts = 128
    num_ranks = 8
    top_k = 8
    max_candidates = 64
    m_choices = 52
    qualified = 12

    rank_of_expert = torch.empty(
        num_experts, device=device, dtype=torch.int32
    )
    rank_of_expert[:top_k] = 0
    rank_of_expert[top_k:] = (
        torch.arange(num_experts - top_k, device=device, dtype=torch.int32)
        % (num_ranks - 1)
    ) + 1

    # The first `qualified` experts are close to top-1. The remaining logits
    # fall well below t_fix=0.3, so extraction can stop after the first miss.
    row = torch.full(
        (num_experts,), -10.0, device=device, dtype=torch.float32
    )
    row[:qualified] = -0.005 * torch.arange(
        qualified, device=device, dtype=torch.float32
    )
    gating = row.expand(num_tokens, -1).contiguous()
    zeros_e = torch.zeros(num_experts, device=device, dtype=torch.float32)
    empty_i = torch.empty(0, device=device, dtype=torch.int32)
    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.int32
    )
    rank_load_workspace = torch.empty(
        num_ranks + 1, device=device, dtype=torch.int32
    )
    # A recognizable tail proves derive only needs to write the compact
    # prefix and sentinel; placement must not inspect the stale suffix.
    stale_id = num_experts + 123
    pool_ids_workspace = torch.full(
        (num_tokens * m_choices,),
        stale_id,
        device=device,
        dtype=torch.int32,
    )
    pool_prob_workspace = torch.full(
        (num_tokens * m_choices,),
        float("nan"),
        device=device,
        dtype=torch.float32,
    )

    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=zeros_e,
        gating_output=gating,
        loads=zeros_e,
        locality_costs=zeros_e,
        expert_locality_ranks=empty_i,
        token_owner_ranks=empty_i,
        select_noise=gating,
        subsample_noise=gating,
        top_k=top_k,
        max_candidates=top_k,
        m_choices=top_k,
        epsilon_high=0.0,
        t_fix=0.3,
        load_scale_factor=0.0,
        locality_penalty_scale=0.0,
        is_random_mode=False,
        post_balance=True,
        post_balance_capacity_factor=1.25,
        post_balance_num_ranks=num_ranks,
        post_balance_expert_ranks=rank_of_expert,
        post_balance_max_candidates=max_candidates,
        post_balance_m_choices=m_choices,
        post_balance_rank_load_workspace=rank_load_workspace,
        post_balance_pool_ids_workspace=pool_ids_workspace,
        post_balance_pool_prob_workspace=pool_prob_workspace,
    )

    pools = pool_ids_workspace.view(num_tokens, m_choices)
    expected = torch.arange(
        qualified, device=device, dtype=torch.int32
    ).expand(num_tokens, -1)
    torch.testing.assert_close(pools[:, :qualified], expected)
    assert torch.equal(
        pools[:, qualified],
        torch.full(
            (num_tokens,), -1, device=device, dtype=torch.int32
        ),
    )
    assert torch.equal(
        pools[:, qualified + 1 :],
        torch.full(
            (num_tokens, m_choices - qualified - 1),
            stale_id,
            device=device,
            dtype=torch.int32,
        ),
    )
    assert topk_ids.min().item() >= 0
    assert topk_ids.max().item() < num_experts
    assert torch.isfinite(topk_weights).all()


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
@pytest.mark.parametrize("freeze_top_slots", [0, 1, 3])
@pytest.mark.parametrize("locality_stratified_pool", [False, True])
@pytest.mark.parametrize("num_experts", [64, 128])
def test_laser_pool_rules_keep_slots_and_pool_contract(
    freeze_top_slots: int,
    locality_stratified_pool: bool,
    num_experts: int,
):
    """freeze_top_slots pins the leading slots; neither rule may duplicate.

    The frozen slots must equal native top-k exactly, every token must still
    receive top_k distinct experts, and the weights must match the gating
    probabilities of the experts actually chosen.
    """
    current_platform.seed_everything(0)
    device = "cuda"
    num_tokens, top_k = 512, 6
    num_ranks, gpus_per_node = 32, 4
    max_candidates, m_choices = 32, 22

    gating_output = torch.randn(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    probs = F.softmax(gating_output, dim=-1)
    native = torch.topk(probs, top_k, dim=-1).indices.to(torch.int32)

    expert_ranks = (
        torch.arange(num_experts, device=device) * num_ranks // num_experts
    ).to(torch.int32)
    rank_nodes = (
        torch.arange(num_ranks, device=device) // gpus_per_node
    ).to(torch.int32)
    owners = (
        torch.arange(num_tokens, device=device, dtype=torch.int32) % num_ranks
    )

    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
    counts = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    unused = torch.zeros((num_experts,), device=device, dtype=torch.float32)

    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=counts,
        gating_output=gating_output,
        loads=unused,
        locality_costs=unused,
        select_noise=gating_output,
        subsample_noise=torch.empty(
            (num_tokens, 0), device=device, dtype=torch.float32
        ),
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=1.0,
        t_fix=0.05,
        load_scale_factor=0.0,
        locality_penalty_scale=8.0,
        is_random_mode=False,
        expert_locality_ranks=expert_ranks,
        token_owner_ranks=owners,
        use_token_locality=True,
        scoring_func=0,
        rank_node_ids=rank_nodes,
        token_tier_local=0.0,
        token_tier_intra=1.0,
        token_tier_inter=2.0,
        minimize_fanout=True,
        fanout_source_rank=0,
        fanout_num_ranks=num_ranks,
        freeze_top_slots=freeze_top_slots,
        locality_stratified_pool=locality_stratified_pool,
    )

    if freeze_top_slots:
        torch.testing.assert_close(
            topk_ids[:, :freeze_top_slots],
            native[:, :freeze_top_slots],
            atol=0,
            rtol=0,
        )
    for row in topk_ids.tolist():
        assert len(set(row)) == top_k

    expected = torch.gather(probs, 1, topk_ids.to(torch.int64))
    torch.testing.assert_close(topk_weights, expected, atol=5e-4, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)
def test_laser_stratified_pool_increases_node_local_routing():
    """Stratifying the C-to-M cut must not make locality worse."""
    current_platform.seed_everything(0)
    device = "cuda"
    num_tokens, num_experts, top_k = 1024, 64, 6
    num_ranks, gpus_per_node = 32, 4

    gating_output = torch.randn(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    expert_ranks = (
        torch.arange(num_experts, device=device) * num_ranks // num_experts
    ).to(torch.int32)
    rank_nodes = (
        torch.arange(num_ranks, device=device) // gpus_per_node
    ).to(torch.int32)
    owners = (
        torch.arange(num_tokens, device=device, dtype=torch.int32) % num_ranks
    )

    def inter_node(stratified: bool) -> float:
        weights = torch.empty(
            (num_tokens, top_k), device=device, dtype=torch.float32
        )
        ids = torch.empty((num_tokens, top_k), device=device, dtype=torch.int32)
        counts = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        unused = torch.zeros((num_experts,), device=device, dtype=torch.float32)
        ops.laser_routing(
            topk_weights=weights,
            topk_ids=ids,
            counts=counts,
            gating_output=gating_output,
            loads=unused,
            locality_costs=unused,
            select_noise=gating_output,
            subsample_noise=torch.empty(
                (num_tokens, 0), device=device, dtype=torch.float32
            ),
            top_k=top_k,
            max_candidates=32,
            m_choices=22,
            epsilon_high=1.0,
            t_fix=0.05,
            load_scale_factor=0.0,
            locality_penalty_scale=8.0,
            is_random_mode=False,
            expert_locality_ranks=expert_ranks,
            token_owner_ranks=owners,
            use_token_locality=True,
            scoring_func=0,
            rank_node_ids=rank_nodes,
            token_tier_local=0.0,
            token_tier_intra=1.0,
            token_tier_inter=2.0,
            minimize_fanout=True,
            fanout_source_rank=0,
            fanout_num_ranks=num_ranks,
            locality_stratified_pool=stratified,
        )
        dest_node = rank_nodes[expert_ranks[ids.to(torch.int64)].to(torch.int64)]
        return (dest_node != rank_nodes[owners.to(torch.int64)].unsqueeze(1)).float().mean().item()

    assert inter_node(True) < inter_node(False)
