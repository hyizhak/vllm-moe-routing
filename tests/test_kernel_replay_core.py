# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the kernel-faithful offline routing replay primitives.

These pin the invariants that `validate_kernel_vs_replay.py` checks against the
real CUDA op, so a regression shows up without a GPU.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "scalability_simulation"
    / "kernel_replay_core.py"
)
SPEC = importlib.util.spec_from_file_location("kernel_replay_core", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
core = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = core
SPEC.loader.exec_module(core)


def test_candidate_subset_always_keeps_the_baseline_top_k():
    rng = np.random.default_rng(0)
    probs = core.probabilities(rng.normal(size=(64, 32)).astype(np.float32), "softmax")
    noise = rng.random((64, 32), dtype=np.float32)
    subset = core.candidate_subset(probs, noise, 4, 12, 6, t_fix=0.9)
    baseline = core.stable_topk(probs, 4)
    for row in range(probs.shape[0]):
        assert set(map(int, baseline[row])) <= set(map(int, subset[row]))


def test_candidate_subset_respects_the_threshold_when_the_pool_is_wide():
    probs = np.array([[0.5, 0.4, 0.02, 0.08]], dtype=np.float32)
    noise = np.array([[0.1, 0.2, 0.9, 0.8]], dtype=np.float32)
    # t_fix=0.5 admits only experts scoring >= 0.25, plus the single top-k slot.
    subset = core.candidate_subset(probs, noise, 1, 4, 4, t_fix=0.5)
    assert set(map(int, subset[0])) - {-1} == {0, 1}


def test_comm_cost_prefers_the_local_rank_over_a_stronger_remote_expert():
    probs = np.array([[0.9, 0.1]], dtype=np.float32)
    subset = np.array([[0, 1]], dtype=np.int32)
    expert_ranks = np.array([1, 0], dtype=np.int32)
    ids = core.comm_ids(
        probs, subset, np.array([0], np.int32), expert_ranks, 2, 1,
        minimize_fanout=False,
    )
    # Tier separation dominates the score, so the local expert 1 wins.
    assert int(ids[0, 0]) == 1


def test_node_tiers_prefer_an_intra_node_rank_over_a_cross_node_rank():
    probs = np.array([[0.5, 0.5]], dtype=np.float32)
    subset = np.array([[0, 1]], dtype=np.int32)
    # Expert 0 lives on node 1, expert 1 on the token's own node 0.
    expert_ranks = np.array([4, 1], dtype=np.int32)
    nodes = core.rank_node_ids(8, 4)
    flat = core.comm_ids(
        probs, subset, np.array([0], np.int32), expert_ranks, 8, 1,
        tiers=core.FLAT_TIERS, minimize_fanout=False,
    )
    hier = core.comm_ids(
        probs, subset, np.array([0], np.int32), expert_ranks, 8, 1,
        rank_nodes=nodes, tiers=core.HIER_TIERS, minimize_fanout=False,
    )
    # Both are remote, so the flat cost cannot separate them and the smaller
    # expert id wins the tie; only the node tier picks the same-node rank.
    assert int(flat[0, 0]) == 0
    assert int(hier[0, 0]) == 1


def test_fanout_penalty_marks_ranks_not_nodes():
    # Slot 0 opens rank 4. Rank 5 shares that node but is still a new peer, so
    # the already-opened rank 4 keeps slot 1 despite a lower score.
    probs = np.array([[0.6, 0.5, 0.4]], dtype=np.float32)
    subset = np.array([[0, 1, 2]], dtype=np.int32)
    expert_ranks = np.array([4, 5, 4], dtype=np.int32)
    nodes = core.rank_node_ids(8, 4)
    ids = core.comm_ids(
        probs, subset, np.array([0], np.int32), expert_ranks, 8, 2,
        rank_nodes=nodes, tiers=core.HIER_TIERS, minimize_fanout=True,
    )
    assert [int(x) for x in ids[0]] == [0, 2]


@pytest.mark.parametrize(
    "assignments,ranks,factor,expected",
    [
        (48, 32, 1.1, 2),  # ceil(1.65) floored up to ceil(48/32)
        (100, 4, 1.1, 28),
        (100, 4, 4.0, 100),  # factor >= num_ranks means no cap
        (100, 4, 0.5, 25),  # a factor below one fails safe to the mean
    ],
)
def test_post_balance_capacity_matches_the_kernel_formula(
    assignments, ranks, factor, expected
):
    assert core.post_balance_capacity(assignments, ranks, factor) == expected


def test_post_balance_never_pushes_a_destination_past_capacity():
    rng = np.random.default_rng(7)
    experts, ranks, top_k = 16, 4, 2
    probs = core.probabilities(rng.normal(size=(64, experts)).astype(np.float32), "softmax")
    # Skew every token onto the first rank's experts.
    probs[:, :4] += 1.0
    probs /= probs.sum(axis=1, keepdims=True)
    noise = rng.random((64, experts), dtype=np.float32)
    expert_ranks = core.linear_expert_ranks(experts, ranks)
    native = core.stable_topk(probs, top_k).astype(np.int32)
    subset = core.candidate_subset(probs, noise, top_k, 8, 6, t_fix=0.0)

    balanced, moved = core.post_balance(native, probs, subset, expert_ranks, ranks, 1.1)
    cap = core.post_balance_capacity(balanced.size, ranks, 1.1)
    before = np.bincount(expert_ranks[native].reshape(-1), minlength=ranks)
    after = np.bincount(expert_ranks[balanced].reshape(-1), minlength=ranks)

    assert moved > 0
    assert np.all(after <= np.maximum(before, cap))
    assert after.sum() == before.sum()
    # Moves stay inside each token's own candidate pool.
    for row in range(balanced.shape[0]):
        pool = set(map(int, subset[row])) | set(map(int, native[row]))
        assert set(map(int, balanced[row])) <= pool


def test_metrics_report_a_balanced_single_node_layout_as_ideal():
    ids = np.array([[0, 1], [2, 3]], dtype=np.int32)
    expert_ranks = np.array([0, 1, 0, 1], dtype=np.int32)
    sources = np.array([0, 1], dtype=np.int32)
    metrics = core.routing_metrics(ids, sources, expert_ranks, 2, None)
    assert metrics["rank_imbalance"] == pytest.approx(1.0)
    assert metrics["max_violation"] == pytest.approx(0.0)
    assert metrics["remote_fraction"] == pytest.approx(0.5)
    assert metrics["rank_fanout"] == pytest.approx(2.0)
