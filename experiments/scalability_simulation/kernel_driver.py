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

# vllm.model_executor.layers.fused_moe.config.LASER_COMM_TIER_SEPARATION
TIER_SEPARATION = 8.0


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
) -> np.ndarray:
    """``use_token_locality=False`` is the DeepEP-style static-cost path.

    There every token on a rank is owned by that rank, so the op reads this
    rank's view of each expert out of ``locality_costs`` (0 local / 1 intra /
    2 inter) instead of per-token owner ranks.
    """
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
        scoring_func=0,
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
    torch.cuda.synchronize()
    return topk_ids.cpu().numpy().astype(np.int32)
