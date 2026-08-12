# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "scalability_simulation"
    / "simulate_scalability.py"
)
SPEC = importlib.util.spec_from_file_location("simulate_scalability", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
sim = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sim
SPEC.loader.exec_module(sim)


def _record(il=2.0, split=(60.0, 40.0)):
    return {
        "il": il,
        "layer": 3,
        "step": 11,
        "gpu_node_rank": 0,
        "gpu_node_assignment_counts": list(split),
        "laser_total_assignments": sum(split),
    }


def test_maximum_entropy_reconstruction_preserves_logged_constraints():
    spec = sim.MODEL_SPECS["deepseek"]
    probabilities, reconstructed_il = sim.maximum_entropy_expert_distribution(
        _record(il=3.2, split=(60.0, 40.0)), spec
    )
    assert sum(probabilities) == pytest.approx(1.0)
    assert sum(probabilities[:32]) == pytest.approx(0.6)
    assert sum(probabilities[32:]) == pytest.approx(0.4)
    assert reconstructed_il == pytest.approx(3.2)


@pytest.mark.parametrize("experts,gpus", [(8, 2), (8, 8), (8, 16), (64, 32)])
def test_expert_placement_has_equal_replication(experts, gpus):
    owners = sim.expert_owners(experts, gpus)
    expected_replicas = max(gpus // experts, 1)
    assert len(owners) == experts
    assert all(len(ranks) == expected_replicas for ranks in owners)
    flattened = [rank for ranks in owners for rank in ranks]
    expected_slots = gpus if gpus > experts else experts
    assert len(flattened) == expected_slots


def test_post_balance_enforces_capacity_and_conserves_each_source():
    conditional = [
        [0.9, 0.1, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.7, 0.3, 0.0, 0.0],
        [0.6, 0.4, 0.0, 0.0],
    ]
    balanced, moved = sim.apply_post_balance(conditional, 1.1)
    assert moved > 0.0
    assert all(sum(row) == pytest.approx(1.0) for row in balanced)
    metrics = sim.flow_metrics(balanced, top_k=2)
    assert metrics["rank_imbalance"] <= 1.1 + 1e-9


def test_comm_cost_reduces_remote_traffic_and_fanout():
    base = [[0.25] * 4 for _ in range(4)]
    comm = sim.apply_comm_cost(base, 0.4)
    base_metrics = sim.flow_metrics(base, top_k=6)
    comm_metrics = sim.flow_metrics(comm, top_k=6)
    assert comm_metrics["remote_fraction"] < base_metrics["remote_fraction"]
    assert comm_metrics["token_fanout"] < base_metrics["token_fanout"]


def test_post_balance_is_noop_below_capacity():
    conditional = [[0.5, 0.5], [0.5, 0.5]]
    balanced, moved = sim.apply_post_balance(conditional, 1.1)
    assert moved == pytest.approx(0.0)
    for actual, expected in zip(balanced, conditional):
        assert actual == pytest.approx(expected)


def test_candidate_limited_post_balance_is_conservative():
    conditional = [[0.9, 0.1], [0.1, 0.9]]
    full, full_moved = sim.apply_post_balance(conditional, 1.1)
    limited, limited_moved = sim.apply_post_balance(conditional, 1.1, candidate_width=1)
    assert limited_moved < full_moved
    base_imbalance = sim.flow_metrics(conditional, top_k=2)["rank_imbalance"]
    limited_imbalance = sim.flow_metrics(limited, top_k=2)["rank_imbalance"]
    full_imbalance = sim.flow_metrics(full, top_k=2)["rank_imbalance"]
    assert full_imbalance < limited_imbalance < base_imbalance
