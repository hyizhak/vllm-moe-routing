#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel-faithful offline replay primitives for arbitrary EP-rank counts.

The routing decision only depends on the router logits, the expert->EP-rank
map, and each token's owner rank, so a rank count far larger than the physical
GPU count can be replayed exactly. These helpers mirror
``csrc/moe/laser_routing_kernels.cu`` term for term:

* candidate pool: ``probs >= t_fix * s(1)`` with the baseline top-k always
  kept, then the top ``C`` by probability, then ``M`` of those by subsample
  noise (ties broken toward the earlier candidate rank, as in the kernel);
* comm-tail pool rules: ``freeze_top_slots`` / ``locality_stratified_pool``
  turn the C-to-M cut key into noise plus the kernel's class bonus
  (``laser_warp_pool_bonus``) and pin the leading slots to native routing;
* comm/locality assignment: greedy ``prob - scale * cost`` with
  ``cost = tier(expert_rank, token_owner_rank)`` and, under
  ``minimize_fanout``, one extra ``scale`` unit for opening a not-yet-used
  remote *rank* (the kernel marks ranks, not nodes, even with node tiers);
* assignment ties broken toward the smaller expert id.

Everything is vectorised over rows so full launches replay at 32 ranks.
"""

from __future__ import annotations

import numpy as np

# vllm.model_executor.layers.fused_moe.config.LASER_COMM_TIER_SEPARATION
TIER_SEPARATION = np.float32(8.0)
# tier_local, tier_intra, tier_inter (LaserConfig.comm_cost_tiers)
FLAT_TIERS = (0.0, 1.0, 1.0)
HIER_TIERS = (0.0, 1.0, 2.0)


def stable_topk(values: np.ndarray, k: int) -> np.ndarray:
    """Top-k by value, ties broken toward the smaller column index."""
    return np.argsort(-values, axis=1, kind="stable")[:, :k]


def probabilities(logits: np.ndarray, scoring_func: str) -> np.ndarray:
    values = logits.astype(np.float32, copy=False)
    if scoring_func == "softmax":
        shifted = values - values.max(axis=1, keepdims=True)
        numerator = np.exp(shifted).astype(np.float32, copy=False)
        return (numerator / numerator.sum(axis=1, keepdims=True)).astype(np.float32)
    if scoring_func == "sigmoid":
        return (1.0 / (1.0 + np.exp(-values))).astype(np.float32)
    raise ValueError(f"Unsupported scoring function {scoring_func!r}")


def pool_class_bonus(
    ordered: np.ndarray,
    top_k: int,
    freeze_top_slots: int,
    stratified_pool: bool,
    expert_ranks: np.ndarray | None,
    sources: np.ndarray | None,
    rank_nodes: np.ndarray | None,
    locality_costs: np.ndarray | None,
) -> np.ndarray:
    """``laser_warp_pool_bonus`` over the extracted candidate matrix.

    Candidate position IS the baseline-membership test: extraction is
    probability-descending with the baseline always kept, so positions below
    ``top_k`` are exactly the native top-k. Frozen positions score 8, baseline
    positions 3 (stratified only), then the locality class of the candidate's
    owner: 2 on the token's own rank, 1 on its node, 0 otherwise. On the
    static-cost path the class comes from ``locality_costs`` instead
    (<= 0 -> own rank, <= 1 -> own node), as in the kernel.
    """
    rows, width = ordered.shape
    position = np.arange(width)[None, :]
    bonus = np.zeros((rows, width), dtype=np.float32)
    if stratified_pool:
        if sources is not None:
            if expert_ranks is None:
                raise ValueError("per-token locality bonus needs expert_ranks")
            dest = expert_ranks[ordered]
            local = dest == sources[:, None]
            bonus = np.where(local, np.float32(2.0), bonus)
            if rank_nodes is not None:
                intra = (~local) & (
                    rank_nodes[dest] == rank_nodes[sources][:, None]
                )
                bonus = np.where(intra, np.float32(1.0), bonus)
        elif locality_costs is not None:
            cost = np.asarray(locality_costs, dtype=np.float32)[ordered]
            bonus = np.where(
                cost <= 0.0,
                np.float32(2.0),
                np.where(cost <= 1.0, np.float32(1.0), bonus),
            )
        else:
            raise ValueError(
                "stratified_pool needs sources+expert_ranks or locality_costs"
            )
        bonus = np.where(position < top_k, np.float32(3.0), bonus)
    if freeze_top_slots:
        bonus = np.where(position < freeze_top_slots, np.float32(8.0), bonus)
    return bonus


def candidate_subset(
    probs: np.ndarray,
    noise: np.ndarray,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    t_fix: float,
    *,
    freeze_top_slots: int = 0,
    stratified_pool: bool = False,
    expert_ranks: np.ndarray | None = None,
    sources: np.ndarray | None = None,
    rank_nodes: np.ndarray | None = None,
    locality_costs: np.ndarray | None = None,
) -> np.ndarray:
    """[rows, m_choices] expert ids (-1 padded), mirroring the CUDA pool build.

    ``noise`` is the dense per-(row, expert) subsample stream, which is what the
    kernel indexes when ``subsample_noise`` has ``num_experts`` columns.

    ``freeze_top_slots`` / ``stratified_pool`` add the kernel's class bonus
    (see ``pool_class_bonus``) onto the C-to-M cut key, so frozen candidates
    always survive the cut and, under stratification, the token's own node is
    preferred. Noise lies in [0, 1), so the integer class offsets order the
    classes strictly and noise only breaks ties inside a class. Equal keys
    resolve toward the earlier candidate *position* (higher probability rank),
    as in the kernel; an earlier revision of this mirror broke such ties toward
    the smaller expert id, which continuous fp32 noise never reaches.
    """
    rows, experts = probs.shape
    baseline = stable_topk(probs, top_k)
    threshold = probs.max(axis=1, keepdims=True) * np.float32(t_fix)
    mask = probs >= threshold
    np.put_along_axis(mask, baseline, True, axis=1)

    scores = np.where(mask, probs, -np.inf)
    ordered = stable_topk(scores, max_candidates)
    valid = np.take_along_axis(mask, ordered, axis=1)

    # M of the C candidates by subsample noise (plus the pool-rule class bonus
    # when a rule is on); invalid slots never win.
    cand_key = np.take_along_axis(noise, ordered, axis=1).astype(np.float32)
    if freeze_top_slots or stratified_pool:
        cand_key = cand_key + pool_class_bonus(
            ordered,
            top_k,
            freeze_top_slots,
            stratified_pool,
            expert_ranks,
            sources,
            rank_nodes,
            locality_costs,
        )
    cand_key = np.where(valid, cand_key, -np.inf)
    keep = min(m_choices, max_candidates)
    # Stable sort on the negated key: ties keep the earlier candidate rank.
    order = np.argsort(-cand_key, axis=1, kind="stable")[:, :keep]
    chosen = np.take_along_axis(ordered, order, axis=1)
    chosen_valid = np.take_along_axis(valid, order, axis=1)
    subset = np.where(chosen_valid, chosen, -1).astype(np.int32)
    if keep < m_choices:
        subset = np.concatenate(
            [subset, np.full((rows, m_choices - keep), -1, np.int32)], axis=1
        )
    return subset


def tier_costs(
    subset: np.ndarray,
    expert_ranks: np.ndarray,
    sources: np.ndarray,
    rank_nodes: np.ndarray | None,
    tiers: tuple[float, float, float],
) -> np.ndarray:
    """Per-(row, candidate) locality cost, matching laser_token_locality_cost."""
    safe = np.where(subset >= 0, subset, 0)
    dest = expert_ranks[safe]
    local = dest == sources[:, None]
    if rank_nodes is None:
        intra = np.zeros_like(local)
    else:
        intra = (~local) & (rank_nodes[dest] == rank_nodes[sources][:, None])
    cost = np.full(subset.shape, np.float32(tiers[2]), dtype=np.float32)
    cost[intra] = np.float32(tiers[1])
    cost[local] = np.float32(tiers[0])
    return cost


def comm_ids(
    probs: np.ndarray,
    subset: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    top_k: int,
    *,
    rank_nodes: np.ndarray | None = None,
    tiers: tuple[float, float, float] = FLAT_TIERS,
    minimize_fanout: bool = True,
    native_ids: np.ndarray | None = None,
    epsilon_high: float = 1.0,
    freeze_top_slots: int = 0,
    baseline_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorised replay of the kernel's greedy comm-cost slot selection.

    ``freeze_top_slots`` pins the leading slots to the baseline top-k in
    baseline order (the kernel's ``kFreezeStep`` bias / forced generic-path
    slots): the frozen experts are emitted first, retired from the pool, and
    their ranks are marked opened for the fan-out charge before the free
    slots run. ``baseline_ids`` overrides the plain top-k baseline (the kernel
    always freezes against its own top-k over the raw probabilities).
    """
    rows, m_choices = subset.shape
    safe = np.where(subset >= 0, subset, 0)
    cand_prob = np.where(subset >= 0, np.take_along_axis(probs, safe, axis=1), 0.0)
    cand_prob = cand_prob.astype(np.float32)
    cand_rank = expert_ranks[safe]
    cost = tier_costs(subset, expert_ranks, sources, rank_nodes, tiers)
    base_val = (cand_prob - cost * TIER_SEPARATION).astype(np.float32)

    alive = subset >= 0
    opened = np.zeros((rows, num_ranks), dtype=bool)
    is_remote = cand_rank != sources[:, None]
    row_index = np.arange(rows)
    output = np.empty((rows, top_k), dtype=np.int32)

    freeze = int(freeze_top_slots)
    if freeze:
        baseline = (
            baseline_ids
            if baseline_ids is not None
            else stable_topk(probs, top_k)
        ).astype(np.int32)
        frozen = baseline[:, :freeze]
        output[:, :freeze] = frozen
        for column in range(freeze):
            alive &= subset != frozen[:, column : column + 1]
        opened[row_index[:, None], expert_ranks[frozen]] = True

    for slot in range(freeze, top_k):
        val = base_val
        if minimize_fanout and slot > 0:
            opens = is_remote & ~np.take_along_axis(opened, cand_rank, axis=1)
            val = (base_val - opens * TIER_SEPARATION).astype(np.float32)
        val = np.where(alive, val, -np.inf)
        best = val.max(axis=1, keepdims=True)
        tie = val == best
        # Equal keys resolve to the smaller expert id, as in the kernel.
        tie_ids = np.where(tie, subset, np.iinfo(np.int32).max)
        best_id = tie_ids.min(axis=1)
        position = np.argmax(subset == best_id[:, None], axis=1)
        output[:, slot] = best_id
        alive[row_index, position] = False
        opened[row_index, expert_ranks[best_id]] = True

    if native_ids is not None:
        native_mass = np.take_along_axis(probs, native_ids, axis=1).sum(axis=1)
        output = np.where((native_mass < epsilon_high)[:, None], output, native_ids)
    return output.astype(np.int32)


def post_balance_capacity(num_assignments: int, num_ranks: int, factor: float) -> int:
    """laser_post_balance_cap() in Python."""
    mean_ceil = -(-num_assignments // num_ranks)
    if factor >= num_ranks:
        cap = num_assignments
    else:
        cap = int(np.ceil(factor * num_assignments / num_ranks))
    return int(min(max(cap, mean_ceil, 1), num_assignments))


def post_balance(
    initial_ids: np.ndarray,
    probs: np.ndarray,
    subset: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    capacity_factor: float,
) -> tuple[np.ndarray, int]:
    """Deterministic row-order stand-in for the kernel's atomic PB stage.

    The kernel intentionally leaves *which* equally eligible token wins a
    reservation nondeterministic, so this reproduces the contract (no rank ends
    above cap, moves stay inside the token's pool, weakest slot moves first),
    not the exact permutation.
    """
    output = initial_ids.copy()
    top_k = output.shape[1]
    loads = np.bincount(
        expert_ranks[output].reshape(-1), minlength=num_ranks
    ).astype(np.int64)
    cap = post_balance_capacity(output.size, num_ranks, capacity_factor)
    moved = 0
    for row in range(output.shape[0]):
        slots = sorted(
            range(top_k),
            key=lambda slot: (float(probs[row, output[row, slot]]), -slot),
        )
        for slot in slots:
            current = int(output[row, slot])
            source_rank = int(expert_ranks[current])
            if loads[source_rank] <= cap:
                continue
            selected = set(map(int, output[row]))
            eligible = [
                int(candidate)
                for candidate in subset[row]
                if candidate >= 0
                and int(candidate) not in selected
                and int(expert_ranks[candidate]) != source_rank
                and loads[expert_ranks[candidate]] < cap
            ]
            if not eligible:
                continue
            replacement = min(
                eligible,
                key=lambda expert: (
                    int(loads[expert_ranks[expert]]),
                    -float(probs[row, expert]),
                    expert,
                ),
            )
            loads[source_rank] -= 1
            loads[int(expert_ranks[replacement])] += 1
            output[row, slot] = replacement
            moved += 1
    return output, moved


def linear_expert_ranks(num_experts: int, num_ranks: int) -> np.ndarray:
    """One linear owner per expert; ranks beyond the expert count stay empty."""
    return np.floor(
        np.arange(num_experts, dtype=np.float64) * num_ranks / num_experts
    ).astype(np.int32)


def virtual_source_ranks(
    rows: int, num_ranks: int, seed: int, mode: str = "roundrobin"
) -> np.ndarray:
    """Token -> owner rank.

    ``roundrobin`` interleaves tokens over ranks (what every published number
    assumes; it hands each rank an unbiased sample of the launch).
    ``contiguous`` hands each rank a block of consecutive tokens instead,
    preserving the within-rank correlation a real scheduler produces -- the
    correlation rank-local post-balancing actually feeds on.
    """
    if mode == "roundrobin":
        return ((np.arange(rows, dtype=np.int64) + seed) % num_ranks).astype(
            np.int32
        )
    if mode == "contiguous":
        blocks = np.arange(rows, dtype=np.int64) * num_ranks // max(rows, 1)
        return ((blocks + seed) % num_ranks).astype(np.int32)
    raise ValueError(f"Unknown source mode {mode!r}")


def rank_node_ids(num_ranks: int, gpus_per_node: int) -> np.ndarray:
    return (np.arange(num_ranks, dtype=np.int64) // gpus_per_node).astype(np.int32)


def unique_per_row(values: np.ndarray) -> np.ndarray:
    """Distinct-value count per row, without a Python loop."""
    ordered = np.sort(values, axis=1)
    return 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)


def routing_metrics(
    ids: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    rank_nodes: np.ndarray | None,
) -> dict[str, float]:
    dest = expert_ranks[ids]
    load = np.bincount(dest.reshape(-1), minlength=num_ranks)
    mean = ids.size / num_ranks
    metrics = {
        "rank_imbalance": float(load.max() / mean),
        "max_violation": float((load.max() - mean) / mean),
        "remote_fraction": float(np.mean(dest != sources[:, None])),
        "rank_fanout": float(np.mean(unique_per_row(dest))),
    }
    if rank_nodes is not None:
        dest_node = rank_nodes[dest]
        source_node = rank_nodes[sources][:, None]
        metrics["inter_node_fraction"] = float(np.mean(dest_node != source_node))
        metrics["node_fanout"] = float(np.mean(unique_per_row(dest_node)))
    return metrics
