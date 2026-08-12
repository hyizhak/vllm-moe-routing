# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "scalability_simulation"
    / "simulate_from_scores.py"
)
SPEC = importlib.util.spec_from_file_location("simulate_from_scores", SCRIPT)
assert SPEC and SPEC.loader
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)


def _scalar_generated_noise(seed: int, sequence: int, row: int, candidate: int):
    mask = (1 << 64) - 1
    golden = 0x9E3779B97F4A7C15
    mix1 = 0xBF58476D1CE4E5B9
    mix2 = 0x94D049BB133111EB
    launch_base = (seed + sequence * golden) & mask
    row_seed = (launch_base + row + golden) & mask
    x = row_seed
    x ^= ((row + golden) * 0xFF51AFD7ED558CCD) & mask
    x ^= ((candidate + mix1) * mix2) & mask
    x ^= x >> 30
    x = (x * mix1) & mask
    x ^= x >> 27
    x = (x * mix2) & mask
    x ^= x >> 31
    return ((x & 0xFFFFFFFF) >> 8) * 2.0**-24


def test_score_replay_uses_live_model_candidate_defaults():
    assert sim.MODEL_SPECS["deepseek"].max_candidates == 32
    assert sim.MODEL_SPECS["qwen"].max_candidates == 32
    assert sim.MODEL_M_VALUES["deepseek"] == (22, 26, 30)
    assert sim.MODEL_M_VALUES["qwen"] == (22, 26, 30)


def test_generated_noise_matches_kernel_hash():
    actual = sim.laser_generated_subsample_noise(4, 7, seed=123, sequence=9)
    expected = np.asarray(
        [
            [_scalar_generated_noise(123, 9, row, candidate) for candidate in range(7)]
            for row in range(4)
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(actual, expected)
    assert len({tuple(row) for row in actual}) == len(actual)


def test_seeded_candidate_subset_is_reproducible():
    spec = sim.ModelSpec("toy", 8, 2, 6, 4)
    logits = np.arange(24, dtype=np.float32).reshape(3, 8)
    probs = sim.probabilities(logits, "softmax")
    first = sim.laser_candidate_subset(probs, spec, t_fix=0.0, seed=123, sequence=7)
    second = sim.laser_candidate_subset(probs, spec, t_fix=0.0, seed=123, sequence=7)
    different = sim.laser_candidate_subset(probs, spec, t_fix=0.0, seed=124, sequence=7)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)


def test_routing_and_post_balance_use_distinct_rng_ranges():
    spec = sim.ModelSpec("toy", 8, 2, 6, 4)
    logits = np.arange(24, dtype=np.float32).reshape(3, 8)
    probs = sim.probabilities(logits, "softmax")
    routing = sim.laser_candidate_subset(probs, spec, t_fix=0.0, seed=123, sequence=14)
    post_balance = sim.laser_candidate_subset(
        probs, spec, t_fix=0.0, seed=123, sequence=15
    )
    assert not np.array_equal(routing, post_balance)


def test_comm_routing_prefers_local_then_reuses_open_remote_rank():
    probs = np.asarray([[0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
    subset = np.asarray([[0, 1, 2, 3]], dtype=np.int32)
    sources = np.asarray([1], dtype=np.int32)
    expert_ranks = np.asarray([0, 0, 1, 2], dtype=np.int32)
    ids = sim.laser_comm_ids(probs, subset, sources, expert_ranks, top_k=3)
    # Local expert 2 wins first. Expert 0 opens rank 0, then expert 1 reuses it
    # instead of opening rank 2 through lower-score expert 3.
    np.testing.assert_array_equal(ids, [[2, 0, 1]])


def test_epsilon_high_preserves_confident_native_topk():
    probs = np.asarray([[0.7, 0.2, 0.08, 0.02]], dtype=np.float32)
    subset = np.asarray([[0, 1, 2, 3]], dtype=np.int32)
    sources = np.asarray([1], dtype=np.int32)
    expert_ranks = np.asarray([0, 0, 1, 1], dtype=np.int32)
    native = np.asarray([[0, 1]], dtype=np.int32)
    ids = sim.laser_comm_ids(
        probs,
        subset,
        sources,
        expert_ranks,
        top_k=2,
        native_ids=native,
        epsilon_high=0.8,
    )
    np.testing.assert_array_equal(ids, native)


def test_post_balance_is_capacity_bounded_and_mass_preserving():
    initial = np.asarray([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=np.int32)
    probs = np.tile(np.asarray([[0.4, 0.3, 0.2, 0.1]], dtype=np.float32), (4, 1))
    subset = np.tile(np.asarray([[0, 1, 2, 3]], dtype=np.int32), (4, 1))
    sources = np.zeros(4, dtype=np.int32)
    expert_ranks = np.arange(4, dtype=np.int32)
    balanced, moved = sim.post_balance_ids(
        initial, probs, subset, sources, expert_ranks, 4, 1.0
    )
    loads = np.bincount(expert_ranks[balanced].reshape(-1), minlength=4)
    assert moved == 4
    assert loads.tolist() == [2, 2, 2, 2]
    assert balanced.shape == initial.shape


def test_linear_assignment_leaves_empty_ranks_above_expert_count():
    owners = sim.linear_expert_ranks(8, 16)
    assert owners.tolist() == list(range(0, 16, 2))
    assert len(np.unique(owners)) == 8
