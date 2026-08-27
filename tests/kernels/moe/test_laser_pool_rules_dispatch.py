# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the pool-rule dispatch widening and the new op flags.

Covers the changes that let C<=16 pool-rule configs (mixtral C=6, llama4 C=8,
deepseek-v2-lite C=12) run on the warp kernels' comm-only epsilon=1 fast
branch instead of the 10-21x generic one-block-per-token kernel, plus the
renormalize / deterministic_pool_cut / post_balance_accuracy_first op flags.
Assertions are semantic contracts (frozen prefix, distinctness, weight-prob
pairing, capacity), not path introspection: they must hold no matter which
kernel the launcher picks, so a dispatch regression that changes routing
behavior fails loudly here while a pure performance regression is left to
bench_pool_rules.py.
"""

import math

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="This test requires a CUDA platform with an available GPU.",
)


def _route(
    gating_output: torch.Tensor,
    *,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    t_fix: float,
    freeze_top_slots: int = 0,
    stratified_pool: bool = False,
    deterministic_pool_cut: bool = False,
    renormalize: bool = False,
    expert_ranks: torch.Tensor | None = None,
    rank_nodes: torch.Tensor | None = None,
    owners: torch.Tensor | None = None,
    subsample_noise: torch.Tensor | None = None,
    post_balance_kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = gating_output.device
    num_tokens, num_experts = gating_output.shape
    topk_weights = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.float32
    )
    topk_ids = torch.empty(
        (num_tokens, top_k), device=device, dtype=torch.int32
    )
    counts = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    unused = torch.zeros((num_experts,), device=device, dtype=torch.float32)
    if expert_ranks is None:
        expert_ranks = torch.zeros(
            (num_experts,), device=device, dtype=torch.int32
        )
    if subsample_noise is None:
        subsample_noise = torch.empty(
            (num_tokens, 0), device=device, dtype=gating_output.dtype
        )
    kwargs = dict(post_balance_kwargs or {})
    use_token_locality = owners is not None
    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=counts,
        gating_output=gating_output,
        loads=unused,
        locality_costs=unused,
        select_noise=gating_output,
        subsample_noise=subsample_noise,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=1.0,
        t_fix=t_fix,
        load_scale_factor=0.0,
        locality_penalty_scale=8.0,
        is_random_mode=False,
        expert_locality_ranks=expert_ranks,
        token_owner_ranks=(
            owners
            if owners is not None
            else torch.zeros(
                (num_tokens,), device=device, dtype=torch.int32
            )
        ),
        use_token_locality=use_token_locality,
        scoring_func=0,
        rank_node_ids=rank_nodes,
        token_tier_local=0.0,
        token_tier_intra=1.0,
        token_tier_inter=2.0 if rank_nodes is not None else 1.0,
        minimize_fanout=use_token_locality,
        fanout_source_rank=0,
        fanout_num_ranks=(
            int(rank_nodes.numel()) if rank_nodes is not None else 1
        ),
        freeze_top_slots=freeze_top_slots,
        locality_stratified_pool=stratified_pool,
        renormalize=renormalize,
        deterministic_pool_cut=deterministic_pool_cut,
        **kwargs,
    )
    return topk_weights, topk_ids


def _pool_rule_contract(
    gating_output: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    freeze_top_slots: int,
) -> None:
    probs = F.softmax(gating_output.float(), dim=-1)
    native = torch.topk(probs, top_k, dim=-1).indices.to(torch.int32)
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


@requires_cuda
# The three C<=16 shapes that used to fall to the generic kernel whenever a
# pool rule was on: mixtral-, llama4-scout-, and deepseek-v2-lite-shaped.
@pytest.mark.parametrize(
    "num_experts,top_k,max_candidates,m_choices",
    [(8, 2, 6, 5), (16, 4, 8, 6), (64, 6, 12, 8)],
)
@pytest.mark.parametrize("freeze_top_slots", [0, 1])
@pytest.mark.parametrize("stratified_pool", [False, True])
def test_pool_rules_small_c_contract(
    num_experts: int,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    freeze_top_slots: int,
    stratified_pool: bool,
):
    """Pool rules at C<=16 keep the frozen prefix, distinctness, and
    weight-prob pairing on whichever kernel the launcher picks (these
    configs dispatch to the warp fast branch since the widening)."""
    current_platform.seed_everything(0)
    device = "cuda"
    num_tokens = 512
    num_ranks, gpus_per_node = 4, 2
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
    topk_weights, topk_ids = _route(
        gating_output,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        t_fix=0.3,
        freeze_top_slots=freeze_top_slots,
        stratified_pool=stratified_pool,
        expert_ranks=expert_ranks,
        rank_nodes=rank_nodes,
        owners=owners,
    )
    _pool_rule_contract(
        gating_output, topk_weights, topk_ids, top_k, freeze_top_slots
    )


@requires_cuda
@pytest.mark.parametrize(
    "num_experts,max_candidates,m_choices", [(64, 32, 22), (64, 12, 8)]
)
def test_deterministic_pool_cut_is_bit_reproducible(
    num_experts: int, max_candidates: int, m_choices: int
):
    """With deterministic_pool_cut the C-to-M cut uses a positional key, so
    two calls over the same logits agree bit-for-bit even though generated
    subsample noise draws a fresh seed per launch. t_fix=0 forces the widest
    pool so the cut actually runs (qualified > m_choices on most rows)."""
    current_platform.seed_everything(1)
    device = "cuda"
    num_tokens, top_k = 512, 6
    num_ranks, gpus_per_node = 8, 2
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

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        return _route(
            gating_output,
            top_k=top_k,
            max_candidates=max_candidates,
            m_choices=m_choices,
            t_fix=0.0,
            freeze_top_slots=4,
            stratified_pool=True,
            deterministic_pool_cut=True,
            expert_ranks=expert_ranks,
            rank_nodes=rank_nodes,
            owners=owners,
        )

    w1, i1 = run()
    w2, i2 = run()
    assert torch.equal(i1, i2)
    assert torch.equal(w1, w2)
    _pool_rule_contract(gating_output, w1, i1, top_k, freeze_top_slots=4)


@requires_cuda
def test_renormalize_flag_matches_python_renorm():
    """The fused in-op renormalization must match the sum/div pair it
    replaces. Dense explicit subsample noise makes the run deterministic so
    the two calls route identically."""
    current_platform.seed_everything(2)
    device = "cuda"
    num_tokens, num_experts, top_k = 256, 64, 6
    gating_output = torch.randn(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    noise = torch.rand(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    base_w, base_i = _route(
        gating_output,
        top_k=top_k,
        max_candidates=12,
        m_choices=8,
        t_fix=0.3,
        subsample_noise=noise,
    )
    manual = base_w / base_w.sum(dim=-1, keepdim=True)
    fused_w, fused_i = _route(
        gating_output,
        top_k=top_k,
        max_candidates=12,
        m_choices=8,
        t_fix=0.3,
        subsample_noise=noise,
        renormalize=True,
    )
    assert torch.equal(base_i, fused_i)
    torch.testing.assert_close(fused_w, manual, atol=1e-6, rtol=1e-6)


@requires_cuda
@pytest.mark.parametrize("accuracy_first", [False, True])
def test_post_balance_accuracy_first_keeps_capacity_contract(
    accuracy_first: bool,
):
    """Both placement policies must satisfy the capacity contract: the hot
    rank sheds to cap, nothing is lost, and rows stay distinct/in-range.
    accuracy_first only reorders which under-cap destination wins."""
    current_platform.seed_everything(3)
    device = "cuda"
    num_tokens, num_experts, top_k = 512, 16, 2
    num_ranks = 4
    capacity_factor = 1.25
    rank_of_expert = torch.empty(
        (num_experts,), device=device, dtype=torch.int32
    )
    rank_of_expert[:top_k] = 0
    rank_of_expert[top_k:] = (
        torch.arange(num_experts - top_k, device=device, dtype=torch.int32)
        % (num_ranks - 1)
    ) + 1
    # Slowly descending logits keep the full pool above t_fix while pinning
    # the baseline top-k (and so the whole initial load) onto rank 0.
    row = -0.005 * torch.arange(
        num_experts, device=device, dtype=torch.float32
    )
    gating_output = row.expand(num_tokens, -1).contiguous()

    pb_kwargs = dict(
        post_balance=True,
        post_balance_capacity_factor=capacity_factor,
        post_balance_num_ranks=num_ranks,
        post_balance_expert_ranks=rank_of_expert,
        post_balance_max_candidates=12,
        post_balance_m_choices=10,
        post_balance_accuracy_first=accuracy_first,
    )
    weights, ids = _route(
        gating_output,
        top_k=top_k,
        max_candidates=top_k,
        m_choices=top_k,
        t_fix=0.3,
        post_balance_kwargs=pb_kwargs,
    )
    total = num_tokens * top_k
    loads = torch.bincount(
        rank_of_expert[ids.reshape(-1).long()].long(), minlength=num_ranks
    )
    cap = math.ceil(capacity_factor * total / num_ranks)
    assert int(loads.sum()) == total
    assert int(loads[0]) <= cap
    assert ids.min() >= 0 and ids.max() < num_experts
    for row_ids in ids.tolist():
        assert len(set(row_ids)) == top_k
    assert torch.isfinite(weights).all() and (weights >= 0).all()


@requires_cuda
def test_tight_pool_matches_native_topk_when_locality_is_flat():
    """t_fix=0.9 collapses the qualified pool to ~top_k (the threshold-known
    extraction shortcut's regime); with a flat locality cost the selection
    must then be exactly native top-k."""
    current_platform.seed_everything(4)
    device = "cuda"
    num_tokens, num_experts, top_k = 512, 64, 6
    gating_output = torch.randn(
        (num_tokens, num_experts), device=device, dtype=torch.float32
    )
    weights, ids = _route(
        gating_output,
        top_k=top_k,
        max_candidates=32,
        m_choices=22,
        t_fix=0.9,
    )
    probs = F.softmax(gating_output.float(), dim=-1)
    native_w, native_i = torch.topk(probs, top_k, dim=-1)
    assert torch.equal(
        torch.sort(ids.to(torch.int64), dim=-1).values,
        torch.sort(native_i, dim=-1).values,
    )
    torch.testing.assert_close(
        weights.sum(dim=-1), native_w.sum(dim=-1), atol=5e-4, rtol=0
    )
