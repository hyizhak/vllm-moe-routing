# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Expert parallelism load balancer (EPLB) for vLLM.

This module implements the core rearrangement algorithm.

The rearrangement algorithm is adapted from
[DeepSeek EPLB](https://github.com/deepseek-ai/eplb).

Please find at [#12](https://github.com/deepseek-ai/EPLB/issues/12) an example
on how the EPLB algorithm works.
"""

import numpy as np
import torch


def balanced_packing(
    weight: torch.Tensor, num_packs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack n weighted objects to m packs, such that each bin contains exactly
    n/m objects and the weights of all packs are as balanced as possible.

    Parameters:
        weight: [X, n], the weight of each item
        num_packs: number of packs

    Returns:
        pack_index: [X, n], the pack index of each item
        rank_in_pack: [X, n], the rank of the item in the pack
    """
    num_layers, num_groups = weight.shape
    assert num_groups % num_packs == 0
    groups_per_pack = num_groups // num_packs

    device = weight.device

    if groups_per_pack == 1:
        pack_index = torch.arange(
            weight.size(-1), dtype=torch.int64, device=device
        ).expand(weight.shape)
        rank_in_pack = torch.zeros_like(weight, dtype=torch.int64, device=device)
        return pack_index, rank_in_pack

    weight_np = weight.cpu().numpy()

    # Sort and get indices in decending order
    indices_np = np.argsort(-weight_np, axis=-1)

    pack_index_np = np.full((num_layers, num_groups), -1, dtype=np.int64)
    rank_in_pack_np = np.full((num_layers, num_groups), -1, dtype=np.int64)

    # Run the packing algorithm
    for i in range(num_layers):
        pack_weights = [0.0] * num_packs
        pack_items = [0] * num_packs

        for group in indices_np[i]:
            # Find a pack with capacity that has the lowest weight
            pack = min(
                (j for j in range(num_packs) if pack_items[j] < groups_per_pack),
                key=pack_weights.__getitem__,
            )

            assert pack_items[pack] < groups_per_pack
            pack_index_np[i, group] = pack
            rank_in_pack_np[i, group] = pack_items[pack]
            pack_weights[pack] += weight_np[i, group]
            pack_items[pack] += 1

    pack_index = torch.from_numpy(pack_index_np).to(device)
    rank_in_pack = torch.from_numpy(rank_in_pack_np).to(device)

    return pack_index, rank_in_pack


def replicate_experts(
    weight: torch.Tensor, num_phy: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Replicate `num_log` experts to `num_phy` replicas, such that the maximum
    load of all replicas is minimized.

    Parameters:
        weight: [X, num_log]
        num_phy: total number of experts after replication

    Returns:
        phy2log: [X, num_phy], logical expert id of each physical expert
        rank: [X, num_phy], the replica rank
        logcnt: [X, num_log], number of replicas for each logical expert
    """
    n, num_log = weight.shape
    num_redundant = num_phy - num_log
    assert num_redundant >= 0
    device = weight.device
    phy2log = torch.arange(num_phy, dtype=torch.int64, device=device).repeat(n, 1)
    rank = torch.zeros(n, num_phy, dtype=torch.int64, device=device)
    logcnt = torch.ones(n, num_log, dtype=torch.int64, device=device)
    arangen = torch.arange(n, dtype=torch.int64, device=device)
    for i in range(num_log, num_phy):
        redundant_indices = (weight / logcnt).max(dim=-1).indices
        phy2log[:, i] = redundant_indices
        rank[:, i] = logcnt[arangen, redundant_indices]
        logcnt[arangen, redundant_indices] += 1
    return phy2log, rank, logcnt


def rebalance_experts_hierarchical(
    weight: torch.Tensor,
    num_physical_experts: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Parameters:
        weight: [num_moe_layers, num_logical_experts]
        num_physical_experts: number of physical experts after replication
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network
            (e.g., NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`

    Returns:
        physical_to_logical_map (torch.Tensor):
            [num_moe_layers, num_physical_experts]
        logical_to_physical_map (torch.Tensor):
            [num_moe_layers, num_logical_experts, X]
        logical_count (torch.Tensor):
            [num_moe_layers, num_logical_experts]
    """
    num_layers, num_logical_experts = weight.shape
    assert num_logical_experts % num_groups == 0
    group_size = num_logical_experts // num_groups
    assert num_groups % num_nodes == 0
    groups_per_node = num_groups // num_nodes
    assert num_gpus % num_nodes == 0
    assert num_physical_experts % num_gpus == 0
    phy_experts_per_gpu = num_physical_experts // num_gpus

    def inverse(perm: torch.Tensor) -> torch.Tensor:
        inv = torch.empty_like(perm)
        inv.scatter_(
            1,
            perm,
            torch.arange(perm.size(1), dtype=torch.int64, device=perm.device).expand(
                perm.shape
            ),
        )
        return inv

    # Step 1: pack groups to nodes
    tokens_per_group = weight.unflatten(-1, (num_groups, group_size)).sum(-1)
    group_pack_index, group_rank_in_pack = balanced_packing(tokens_per_group, num_nodes)
    log2mlog = (
        (
            (group_pack_index * groups_per_node + group_rank_in_pack) * group_size
        ).unsqueeze(-1)
        + torch.arange(group_size, dtype=torch.int64, device=group_pack_index.device)
    ).flatten(-2)
    mlog2log = inverse(log2mlog)

    # Step 2: construct redundant experts within nodes
    # [num_layers * num_nodes, num_logical_experts // num_nodes]
    tokens_per_mlog = weight.gather(-1, mlog2log).view(
        -1, num_logical_experts // num_nodes
    )
    phy2mlog, phyrank, mlogcnt = replicate_experts(
        tokens_per_mlog, num_physical_experts // num_nodes
    )

    # Step 3: pack physical_experts to GPUs
    # [num_layers * num_nodes, num_physical_experts // num_nodes]
    tokens_per_phy = (tokens_per_mlog / mlogcnt).gather(-1, phy2mlog)
    pack_index, rank_in_pack = balanced_packing(tokens_per_phy, num_gpus // num_nodes)
    phy2pphy = pack_index * phy_experts_per_gpu + rank_in_pack
    pphy2phy = inverse(phy2pphy)

    pphy2mlog = phy2mlog.gather(
        -1, pphy2phy
    )  # [num_layers * num_nodes, num_log_per_nodes]
    pphy2mlog = (
        pphy2mlog.view(num_layers, num_nodes, -1)
        + torch.arange(
            0,
            num_logical_experts,
            num_logical_experts // num_nodes,
            device=group_pack_index.device,
        ).view(1, -1, 1)
    ).flatten(-2)
    pphy2log = mlog2log.gather(-1, pphy2mlog)
    pphyrank = phyrank.gather(-1, pphy2phy).view(num_layers, -1)
    logcnt = mlogcnt.view(num_layers, -1).gather(-1, log2mlog)
    return pphy2log, pphyrank, logcnt


def _greedy_slot_pick(
    weight_row: torch.Tensor,
    logcnt_row: torch.Tensor,
    exclude: torch.Tensor,
) -> int:
    """Pick the expert with the highest per-replica load, skipping `exclude`d
    experts; falls back to the unmasked argmax when everything is excluded."""
    per_replica = weight_row / logcnt_row
    masked = per_replica.masked_fill(exclude, -1.0)
    expert = int(masked.argmax())
    if masked[expert] < 0:
        expert = int(per_replica.argmax())
    return expert


def rebalance_experts_rank_pinned(
    weight: torch.Tensor,
    demand: torch.Tensor,
    num_physical_experts: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    pins_per_rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Rank-pinned placement: each EP rank holds replica(s) of the hottest
    expert(s) *non-local to that specific rank*, so the head of every rank's
    remote traffic becomes local by placement.

    Phase 1 runs the balanced policy with `num_gpus * pins_per_rank` physical
    slots reserved, which defines every expert's *home* placement. With the
    full redundancy pinned (the default: `pins_per_rank` resolves to
    `num_redundant // num_gpus`), phase 1 holds no redundancy at all -- it is
    a pure balanced single-copy placement, and every replica in the system is
    a demand pin; only the indivisible remainder (`num_redundant % num_gpus`
    slots, zero when the expert count divides the GPU count) stays with the
    greedy policy. Phase 2 fills each rank's reserved slots with the experts
    maximizing `demand[rank, e] * cost(rank, e)`, where `cost` is the comm
    tier of reaching `e`'s nearest phase-1 replica (0 local / 1 intra-node /
    2 inter-node — LASER's default ordinals; with one node this collapses to
    binary, i.e. a plain demand argmax over non-local experts).

    Non-locality is judged against the phase-1 homes, NOT the final pinned
    placement: judging against the pinned map would make a successful pin
    delete itself at the next rearrangement (the expert becomes "local", the
    runner-up gets the slot, and the placement oscillates). Homes move only
    when load moves, so pins are stable under stable demand.

    A rank with no recorded non-local demand (cold start, or everything
    already local) spends its slot the way the balanced policy would: on the
    globally hottest per-replica expert not already on that rank.

    Parameters:
        weight: [num_layers, num_logical_experts], global load statistics
        demand: [num_layers, num_gpus, num_logical_experts], send-side
            per-rank load statistics (tokens each rank routed to each
            logical expert)
        num_physical_experts: total physical slots after replication
        num_groups / num_nodes / num_gpus: as in `rebalance_experts`
        pins_per_rank: reserved slots per rank; caller must ensure
            `num_physical_experts - num_gpus * pins_per_rank >= num_logical`

    Returns:
        phy2log, phyrank, logcnt — same contract as
        `rebalance_experts_hierarchical`.
    """
    num_layers, num_log = weight.shape
    pins = int(pins_per_rank)
    assert pins > 0
    phase1_replicas = num_physical_experts - num_gpus * pins
    assert phase1_replicas >= num_log, (
        f"rank_pinned needs at least {num_gpus * pins} redundant experts, "
        f"got {num_physical_experts - num_log}"
    )
    assert demand.shape == (num_layers, num_gpus, num_log), (
        f"demand shape {tuple(demand.shape)} != "
        f"{(num_layers, num_gpus, num_log)}"
    )
    device = weight.device
    demand = demand.to(device=device, dtype=torch.float32)

    if num_groups % num_nodes == 0:
        phy2log1, phyrank1, logcnt1 = rebalance_experts_hierarchical(
            weight, phase1_replicas, num_groups, num_nodes, num_gpus
        )
    else:
        phy2log1, phyrank1, logcnt1 = rebalance_experts_hierarchical(
            weight, phase1_replicas, 1, 1, num_gpus
        )

    slots1_per_gpu = phase1_replicas // num_gpus
    phy_per_gpu = num_physical_experts // num_gpus
    gpus_per_node = num_gpus // num_nodes
    # Home rank of each phase-1 slot; phase-1 slots are packed contiguously
    # per GPU, and the final map keeps each GPU's phase-1 slots at the front
    # of its (larger) contiguous block, pins at the tail.
    slot_rank1 = (
        torch.arange(phase1_replicas, dtype=torch.int64, device=device)
        // slots1_per_gpu
    )
    rank_node = (
        torch.arange(num_gpus, dtype=torch.int64, device=device)
        // gpus_per_node
    )

    phy2log = torch.empty(
        num_layers, num_physical_experts, dtype=torch.int64, device=device
    )
    phyrank = torch.empty_like(phy2log)
    logcnt = torch.empty(num_layers, num_log, dtype=torch.int64, device=device)

    for i in range(num_layers):
        has_replica = torch.zeros(
            num_log, num_gpus, dtype=torch.bool, device=device
        )
        has_replica[phy2log1[i], slot_rank1] = True
        node_has = torch.zeros(
            num_log, num_nodes, dtype=torch.bool, device=device
        )
        node_has[phy2log1[i], rank_node[slot_rank1]] = True
        local = has_replica.t()  # [num_gpus, num_log]
        on_my_node = node_has.t()[rank_node]  # [num_gpus, num_log]
        cost = torch.where(
            local,
            torch.zeros((), device=device),
            torch.where(
                on_my_node,
                torch.ones((), device=device),
                torch.full((), 2.0, device=device),
            ),
        )
        score = demand[i] * cost
        cnt = logcnt1[i].clone()
        for g in range(num_gpus):
            dst = g * phy_per_gpu
            src = g * slots1_per_gpu
            phy2log[i, dst : dst + slots1_per_gpu] = phy2log1[
                i, src : src + slots1_per_gpu
            ]
            phyrank[i, dst : dst + slots1_per_gpu] = phyrank1[
                i, src : src + slots1_per_gpu
            ]
            taken = has_replica[:, g].clone()
            for j in range(pins):
                candidates = score[g].masked_fill(taken, 0.0)
                expert = int(candidates.argmax())
                if candidates[expert] <= 0.0:
                    expert = _greedy_slot_pick(weight[i], cnt, taken)
                slot = dst + slots1_per_gpu + j
                phy2log[i, slot] = expert
                phyrank[i, slot] = cnt[expert]
                cnt[expert] += 1
                taken[expert] = True
        logcnt[i] = cnt
    return phy2log, phyrank, logcnt


def predicted_rank_loads(
    log2phy: torch.Tensor,
    logcnt: torch.Tensor,
    demand: torch.Tensor,
    num_gpus: int,
    num_physical_experts: int,
) -> torch.Tensor:
    """
    Exact per-rank token load a placement implies for one MoE layer.

    Dispatch is deterministic given a placement: a token for logical expert
    `e` from rank `r` goes to the replica on `r` when one exists, else to
    replica `r % count(e)` in `log2phy` row order — mirroring
    `eplb_map_to_physical_and_record`. So the load of any candidate placement
    is computable from the demand matrix, not merely modeled.

    Parameters:
        log2phy: [num_logical, X], -1-padded replica slots in phyrank order
        logcnt: [num_logical], replica counts
        demand: [num_gpus, num_logical], send-side per-rank load
        num_gpus / num_physical_experts: slot -> rank geometry

    Returns:
        loads: [num_gpus] float32, tokens each rank would process
    """
    device = log2phy.device
    num_log = log2phy.shape[0]
    per_gpu = num_physical_experts // num_gpus
    log2phy = log2phy.to(dtype=torch.int64)
    valid = log2phy >= 0
    slot_rank = torch.div(
        log2phy.clamp(min=0), per_gpu, rounding_mode="floor"
    )
    replica_on = torch.zeros(
        num_log, num_gpus, dtype=torch.int64, device=device
    )
    replica_on.scatter_add_(1, slot_rank, valid.to(torch.int64))
    local = (replica_on > 0).t()  # [num_gpus, num_log]
    ranks = torch.arange(num_gpus, dtype=torch.int64, device=device)
    ridx = ranks.unsqueeze(1) % logcnt.clamp(min=1).unsqueeze(0)
    sel_slot = torch.gather(log2phy, 1, ridx.t().contiguous()).t()
    sel_rank = torch.div(
        sel_slot.clamp(min=0), per_gpu, rounding_mode="floor"
    )
    owner = torch.where(local, ranks.unsqueeze(1).expand_as(local), sel_rank)
    loads = torch.zeros(num_gpus, dtype=torch.float32, device=device)
    loads.scatter_add_(
        0,
        owner.reshape(-1),
        demand.to(device=device, dtype=torch.float32).reshape(-1),
    )
    return loads


def rebalance_experts(
    weight: torch.Tensor,
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    *,
    demand: torch.Tensor | None = None,
    pins_per_rank: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Entry point for expert-parallelism load balancer.

    Parameters:
        weight: [layers, num_logical_experts], the load statistics for all
            logical experts
        num_replicas: number of physical experts, must be a multiple of
            `num_gpus`
        num_groups: number of expert groups
        num_nodes: number of server nodes, where the intra-node network
            (e.g, NVLink) is faster
        num_gpus: number of GPUs, must be a multiple of `num_nodes`
        demand: optional [layers, num_gpus, num_logical_experts] send-side
            per-rank load statistics; enables the rank-pinned placement
            policy (see `rebalance_experts_rank_pinned`)
        pins_per_rank: physical slots per rank reserved for rank pinning.
            -1 (the intended default) pins ALL redundancy -- rank pinning
            fully replaces the greedy replication and phase 1 places single
            copies only; an explicit positive value caps the pins and leaves
            the remaining redundancy to the greedy policy; 0 disables
            pinning. Always clamped to the available redundancy.

    Returns:
        physical_to_logical_map:
            [layers, num_replicas], the expert index of each replica
        logical_to_physical_map:
            [layers, num_logical_experts, X], the replica indices for each
            expert
        expert_count:
            [layers, num_logical_experts], number of physical
            replicas for each logical expert
    """
    num_layers, num_logical_experts = weight.shape
    weight = weight.float()
    pins = 0
    if demand is not None and pins_per_rank != 0:
        budget = (num_replicas - num_logical_experts) // num_gpus
        pins = budget if pins_per_rank < 0 else min(int(pins_per_rank), budget)
    if pins > 0:
        # rank-pinned placement policy (locality-aware replication)
        phy2log, phyrank, logcnt = rebalance_experts_rank_pinned(
            weight, demand, num_replicas, num_groups, num_nodes, num_gpus, pins
        )
    elif num_groups % num_nodes == 0:
        # use hierarchical load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, num_groups, num_nodes, num_gpus
        )
    else:
        # use global load-balance policy
        phy2log, phyrank, logcnt = rebalance_experts_hierarchical(
            weight, num_replicas, 1, 1, num_gpus
        )
    num_redundant_experts = num_replicas - num_logical_experts
    maxlogcnt = num_redundant_experts + 1
    log2phy: torch.Tensor = torch.full(
        (num_layers, num_logical_experts, maxlogcnt),
        -1,
        dtype=torch.int64,
        device=logcnt.device,
    )
    log2phy.view(num_layers, -1).scatter_(
        -1,
        phy2log * maxlogcnt + phyrank,
        torch.arange(num_replicas, dtype=torch.int64, device=log2phy.device).expand(
            num_layers, -1
        ),
    )
    return phy2log, log2phy, logcnt


__all__ = [
    "rebalance_experts",
    "rebalance_experts_rank_pinned",
    "predicted_rank_loads",
]
