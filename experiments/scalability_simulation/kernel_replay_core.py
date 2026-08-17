#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Kernel-faithful offline replay primitives for arbitrary EP-rank counts.

The routing decision only depends on the router logits, the expert->EP-rank
map, and each token's owner rank, so a rank count far larger than the physical
GPU count can be replayed exactly. These helpers mirror
``csrc/moe/laser_routing_kernels.cu`` term for term:

* candidate pool: ``probs >= t_fix * s(1)`` with the baseline top-k always
  kept, then the top ``C`` by probability, then ``M`` of those by subsample
  noise (ties broken toward the smaller expert id, as in the kernel);
* comm/locality assignment: greedy ``prob - scale * cost`` with
  ``cost = tier(expert_rank, token_owner_rank)`` and, under
  ``minimize_fanout``, one extra ``scale`` unit for opening a not-yet-used
  remote *rank* (the kernel marks ranks, not nodes, even with node tiers);
* ties broken toward the smaller expert id.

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


def candidate_subset(
    probs: np.ndarray,
    noise: np.ndarray,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    t_fix: float,
) -> np.ndarray:
    """[rows, m_choices] expert ids (-1 padded), mirroring the CUDA pool build.

    ``noise`` is the dense per-(row, expert) subsample stream, which is what the
    kernel indexes when ``subsample_noise`` has ``num_experts`` columns.
    """
    rows, experts = probs.shape
    baseline = stable_topk(probs, top_k)
    threshold = probs.max(axis=1, keepdims=True) * np.float32(t_fix)
    mask = probs >= threshold
    np.put_along_axis(mask, baseline, True, axis=1)

    scores = np.where(mask, probs, -np.inf)
    ordered = stable_topk(scores, max_candidates)
    valid = np.take_along_axis(mask, ordered, axis=1)

    # M of the C candidates by subsample noise; the kernel breaks equal noise
    # toward the smaller expert id, and invalid slots never win.
    cand_noise = np.take_along_axis(noise, ordered, axis=1)
    cand_noise = np.where(valid, cand_noise, -np.inf)
    keep = min(m_choices, max_candidates)
    # lexsort keys are applied last-first: primary -noise, secondary expert id.
    order = np.lexsort((ordered, -cand_noise), axis=1)[:, :keep]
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
) -> np.ndarray:
    """Vectorised replay of the kernel's greedy comm-cost slot selection."""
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

    for slot in range(top_k):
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


def virtual_source_ranks(rows: int, num_ranks: int, seed: int) -> np.ndarray:
    return ((np.arange(rows, dtype=np.int64) + seed) % num_ranks).astype(np.int32)


def rank_node_ids(num_ranks: int, gpus_per_node: int) -> np.ndarray:
    return (np.arange(num_ranks, dtype=np.int64) // gpus_per_node).astype(np.int32)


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
        "rank_fanout": float(
            np.mean([len(set(map(int, row))) for row in dest])
        ),
    }
    if rank_nodes is not None:
        dest_node = rank_nodes[dest]
        source_node = rank_nodes[sources][:, None]
        metrics["inter_node_fraction"] = float(np.mean(dest_node != source_node))
        metrics["node_fanout"] = float(
            np.mean([len(set(map(int, row))) for row in dest_node])
        )
    return metrics
