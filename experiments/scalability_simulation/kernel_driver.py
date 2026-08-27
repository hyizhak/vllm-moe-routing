#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drive the production LASER routing op offline at an arbitrary EP-rank count.

The op takes the topology purely as data — expert->EP-rank map, per-token owner
rank, rank->node map — so a 32-rank routing decision is exactly reproducible on
one GPU. Only the physical all-to-all is absent.
"""

from __future__ import annotations

import numpy as np
import torch

from vllm import _custom_ops as ops

# The tier-separation constant is the vllm source of truth; kernel_replay_core
# keeps a numpy copy so it stays importable without a built vllm. This driver
# always has vllm, so import the real value and fail loudly if either copy
# ever drifts from it — a silent mismatch would desynchronize every simulated
# routing decision from serving.
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    LASER_COMM_TIER_SEPARATION as TIER_SEPARATION,
)

import kernel_replay_core as _core_for_tier_check  # noqa: E402

assert float(_core_for_tier_check.TIER_SEPARATION) == float(
    TIER_SEPARATION
), (
    "kernel_replay_core.TIER_SEPARATION "
    f"({float(_core_for_tier_check.TIER_SEPARATION)}) no longer matches "
    f"vllm's LASER_COMM_TIER_SEPARATION ({float(TIER_SEPARATION)}); update "
    "the numpy copy"
)

# The op's scoring_func encoding (csrc/moe/laser_routing_kernels.cu).
SCORING_FUNCS = {"softmax": 0, "sigmoid": 1}


def trace_scoring_func(record: dict) -> str:
    """Scoring func of a captured launch, refusing shapes the op cannot mirror.

    The op has no grouped-top-k support: its internal baseline (the t_fix
    anchor and the freeze source) is a plain top-k over the raw logits, so a
    genuinely grouped capture would silently compare against a different
    baseline than serving routes with. Fail loudly instead.
    """
    groups = int(record.get("num_expert_group") or 1)
    if record.get("use_grouped_topk") and groups > 1:
        raise ValueError(
            f"{record.get('layer_name', '?')}: num_expert_group={groups}; the "
            "routing op has no grouped-top-k baseline, so this capture cannot "
            "be replayed faithfully"
        )
    func = str(record.get("scoring_func", "softmax"))
    if func not in SCORING_FUNCS:
        raise ValueError(f"Unsupported scoring function {func!r} in trace")
    return func


def run_laser_routing(
    gating: torch.Tensor,
    subsample_noise: torch.Tensor,
    *,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    t_fix: float,
    expert_ranks: torch.Tensor,
    token_owner_ranks: torch.Tensor,
    num_ranks: int,
    rank_nodes: torch.Tensor | None = None,
    tiers: tuple[float, float, float] = (0.0, 1.0, 1.0),
    minimize_fanout: bool = True,
    epsilon_high: float = 1.0,
    t_fix_use_topk_ref: bool = False,
    post_balance: bool = False,
    pb_max_candidates: int = 0,
    pb_m_choices: int = 0,
    capacity_factor: float = 1.0,
    freeze_top_slots: int = 0,
    locality_stratified_pool: bool = False,
    use_token_locality: bool = True,
    locality_costs: torch.Tensor | None = None,
    scoring_func: str = "softmax",
    sync: bool = True,
) -> np.ndarray | torch.Tensor:
    """``use_token_locality=False`` is the DeepEP-style static-cost path.

    There every token on a rank is owned by that rank, so the op reads this
    rank's view of each expert out of ``locality_costs`` (0 local / 1 intra /
    2 inter) instead of per-token owner ranks.

    ``scoring_func`` must be the trace's own (see ``trace_scoring_func``);
    routing a sigmoid capture through softmax silently changes the pool.
    ``sync=False`` queues the op and returns the device int32 id tensor
    without synchronizing, so a caller can batch many launches and pay one
    sync; the default returns a NumPy array after a full synchronize.
    """
    if scoring_func not in SCORING_FUNCS:
        raise ValueError(f"Unsupported scoring function {scoring_func!r}")
    rows, experts = gating.shape
    device = gating.device
    topk_weights = torch.empty((rows, top_k), device=device, dtype=torch.float32)
    topk_ids = torch.empty((rows, top_k), device=device, dtype=torch.int32)
    counts = torch.zeros((experts,), device=device, dtype=torch.float32)
    # Loads are unread on this path, but the op still validates their shape.
    unused = torch.zeros((experts,), device=device, dtype=torch.float32)
    costs = unused if locality_costs is None else locality_costs.to(
        device=device, dtype=torch.float32
    )

    ops.laser_routing(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        counts=counts,
        gating_output=gating.contiguous(),
        loads=unused,
        locality_costs=costs,
        select_noise=gating,
        subsample_noise=subsample_noise,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=epsilon_high,
        t_fix=t_fix,
        load_scale_factor=0.0,
        locality_penalty_scale=TIER_SEPARATION,
        is_random_mode=False,
        expert_locality_ranks=expert_ranks,
        token_owner_ranks=token_owner_ranks,
        use_token_locality=use_token_locality,
        scoring_func=SCORING_FUNCS[scoring_func],
        rank_node_ids=rank_nodes,
        token_tier_local=tiers[0],
        token_tier_intra=tiers[1],
        token_tier_inter=tiers[2],
        t_fix_use_topk_ref=t_fix_use_topk_ref,
        post_balance=post_balance,
        post_balance_capacity_factor=capacity_factor,
        post_balance_num_ranks=num_ranks if post_balance else 0,
        post_balance_expert_ranks=expert_ranks if post_balance else None,
        post_balance_max_candidates=pb_max_candidates,
        post_balance_m_choices=pb_m_choices,
        minimize_fanout=minimize_fanout,
        fanout_source_rank=0,
        fanout_num_ranks=num_ranks,
        freeze_top_slots=freeze_top_slots,
        locality_stratified_pool=locality_stratified_pool,
    )
    if not sync:
        return topk_ids
    torch.cuda.synchronize()
    return topk_ids.cpu().numpy().astype(np.int32)
