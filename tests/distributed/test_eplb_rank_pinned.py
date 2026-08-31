# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-pinned EPLB placement: each EP rank holds replica(s) of the hottest
expert(s) non-local to that specific rank, judged against the phase-1 home
placement, so the head of every rank's remote traffic becomes local by
placement instead of routing. Design:
experiments/writeup/eplb_pinning/eplb_pinning_design.md
"""

import types

import torch

from vllm.distributed.eplb.rebalance_algo import (
    predicted_rank_loads,
    rebalance_experts,
    rebalance_experts_hierarchical,
)


def _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log):
    """The invariants every placement must satisfy for dispatch to work:
    counts consistent, log2phy rows front-packed in replica-rank order."""
    num_layers = phy2log.shape[0]
    assert phy2log.shape == (num_layers, num_replicas)
    assert torch.all(phy2log >= 0) and torch.all(phy2log < num_log)
    assert torch.all(logcnt >= 1)
    assert torch.all(logcnt.sum(dim=-1) == num_replicas)
    for i in range(num_layers):
        counts = torch.bincount(phy2log[i], minlength=num_log)
        assert torch.equal(counts, logcnt[i])
        seen = set()
        for e in range(num_log):
            cnt = int(logcnt[i, e])
            row = log2phy[i, e]
            assert torch.all(row[:cnt] >= 0), (i, e)
            assert torch.all(row[cnt:] == -1), (i, e)
            for s in row[:cnt].tolist():
                assert int(phy2log[i, s]) == e
                assert s not in seen
                seen.add(s)
        assert len(seen) == num_replicas


def _phase1_replica_mask(weight, phase1_replicas, num_groups, num_nodes, num_gpus):
    """Reproduce phase 1 exactly and return has_replica [layers, E, R] plus
    the phase-1 phy2log (the home placement pins are judged against)."""
    if num_groups % num_nodes == 0:
        phy2log1, _, _ = rebalance_experts_hierarchical(
            weight.float(), phase1_replicas, num_groups, num_nodes, num_gpus
        )
    else:
        phy2log1, _, _ = rebalance_experts_hierarchical(
            weight.float(), phase1_replicas, 1, 1, num_gpus
        )
    slots_per_gpu = phase1_replicas // num_gpus
    slot_rank = torch.arange(phase1_replicas) // slots_per_gpu
    num_layers, num_log = weight.shape
    has = torch.zeros(num_layers, num_log, num_gpus, dtype=torch.bool)
    for i in range(num_layers):
        has[i, phy2log1[i], slot_rank] = True
    return has, phy2log1


def _pinned_slots(g, phy_per_gpu, slots1_per_gpu, pins):
    base = g * phy_per_gpu + slots1_per_gpu
    return list(range(base, base + pins))


def test_every_rank_pins_its_hottest_non_local_expert():
    num_layers, num_log, num_gpus = 2, 8, 4
    num_replicas, pins = 12, 1
    phase1 = num_replicas - num_gpus * pins
    weight = torch.tensor(
        [
            [90, 132, 40, 61, 104, 165, 39, 4],
            [20, 107, 104, 64, 19, 197, 187, 157],
        ]
    )
    has, _ = _phase1_replica_mask(weight, phase1, num_log, 1, num_gpus)

    # Give each rank one dominant non-local expert, per layer.
    demand = torch.ones(num_layers, num_gpus, num_log)
    targets = torch.zeros(num_layers, num_gpus, dtype=torch.int64)
    for i in range(num_layers):
        for g in range(num_gpus):
            non_local = torch.nonzero(~has[i, :, g]).flatten()
            assert len(non_local) > 0
            target = int(non_local[(g + i) % len(non_local)])
            targets[i, g] = target
            demand[i, g, target] = 1000.0 + g

    phy2log, log2phy, logcnt = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=pins,
    )
    _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log)

    phy_per_gpu = num_replicas // num_gpus
    slots1_per_gpu = phase1 // num_gpus
    for i in range(num_layers):
        for g in range(num_gpus):
            (slot,) = _pinned_slots(g, phy_per_gpu, slots1_per_gpu, pins)
            assert int(phy2log[i, slot]) == int(targets[i, g]), (
                f"layer {i} rank {g}: pinned {int(phy2log[i, slot])}, "
                f"hottest non-local is {int(targets[i, g])}"
            )


def test_pin_skips_experts_already_local():
    """The hottest expert overall may already be home on the rank; the pin
    must go to the hottest NON-local one (judged against phase-1 homes)."""
    num_log, num_gpus = 8, 4
    num_replicas, pins = 12, 1
    phase1 = num_replicas - num_gpus * pins
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    has, _ = _phase1_replica_mask(weight, phase1, num_log, 1, num_gpus)

    demand = torch.ones(1, num_gpus, num_log)
    expected = torch.zeros(num_gpus, dtype=torch.int64)
    for g in range(num_gpus):
        local = torch.nonzero(has[0, :, g]).flatten()
        non_local = torch.nonzero(~has[0, :, g]).flatten()
        # Overwhelming demand on a LOCAL expert, moderate on a non-local one.
        demand[0, g, int(local[0])] = 10_000.0
        expected[g] = int(non_local[0])
        demand[0, g, int(non_local[0])] = 50.0

    phy2log, log2phy, logcnt = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=pins,
    )
    _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log)
    phy_per_gpu = num_replicas // num_gpus
    slots1_per_gpu = phase1 // num_gpus
    for g in range(num_gpus):
        (slot,) = _pinned_slots(g, phy_per_gpu, slots1_per_gpu, pins)
        assert int(phy2log[0, slot]) == int(expected[g])


def test_tier_weighting_prefers_inter_node_demand():
    """On a multi-node deployment the pin maximizes demand x tier cost, so an
    inter-node expert wins over an intra-node one with somewhat higher raw
    demand; on one node the cost collapses to binary and raw demand decides."""
    num_log, num_gpus, num_nodes = 8, 4, 2
    num_replicas, pins = 12, 1
    phase1 = num_replicas - num_gpus * pins
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    gpus_per_node = num_gpus // num_nodes

    for nodes in (2, 1):
        has, _ = _phase1_replica_mask(weight, phase1, num_log, nodes, num_gpus)
        rank0_node_ranks = list(range(gpus_per_node)) if nodes == 2 else []
        intra, inter = None, None
        for e in range(num_log):
            if has[0, e, 0]:
                continue
            on_my_node = any(has[0, e, r] for r in rank0_node_ranks)
            if nodes == 2 and on_my_node and intra is None:
                intra = e
            elif (nodes == 1 or not on_my_node) and inter is None:
                inter = e
            if intra is not None and inter is not None:
                break
        if nodes == 2:
            assert intra is not None and inter is not None
            demand = torch.zeros(1, num_gpus, num_log)
            demand[0, 0, intra] = 100.0  # weighted 100 * 1
            demand[0, 0, inter] = 60.0  # weighted 60 * 2 = 120 -> wins
            expected = inter
        else:
            # Single node: two non-local experts, raw demand decides.
            others = torch.nonzero(~has[0, :, 0]).flatten()
            assert len(others) >= 2
            a, b = int(others[0]), int(others[1])
            demand = torch.zeros(1, num_gpus, num_log)
            demand[0, 0, a] = 100.0
            demand[0, 0, b] = 60.0
            expected = a

        phy2log, log2phy, logcnt = rebalance_experts(
            weight, num_replicas, num_log, nodes, num_gpus,
            demand=demand, pins_per_rank=pins,
        )
        _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log)
        phy_per_gpu = num_replicas // num_gpus
        slots1_per_gpu = phase1 // num_gpus
        (slot,) = _pinned_slots(0, phy_per_gpu, slots1_per_gpu, pins)
        assert int(phy2log[0, slot]) == expected, f"nodes={nodes}"


def test_greedy_fallback_when_no_demand():
    """Cold start (all-zero demand, e.g. the profile rearrange): reserved
    slots are spent like the balanced policy would, on experts not already
    on the rank, and the result still satisfies the dispatch contract."""
    num_log, num_gpus = 8, 4
    num_replicas, pins = 12, 1
    phase1 = num_replicas - num_gpus * pins
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    has, _ = _phase1_replica_mask(weight, phase1, num_log, 1, num_gpus)
    demand = torch.zeros(1, num_gpus, num_log)

    phy2log, log2phy, logcnt = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=pins,
    )
    _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log)
    phy_per_gpu = num_replicas // num_gpus
    slots1_per_gpu = phase1 // num_gpus
    for g in range(num_gpus):
        (slot,) = _pinned_slots(g, phy_per_gpu, slots1_per_gpu, pins)
        assert not bool(has[0, int(phy2log[0, slot]), g]), (
            "greedy fallback pinned an expert already local to the rank"
        )


def test_clamp_falls_back_to_balanced():
    """Without enough redundancy for one pin per rank, the placement must be
    exactly the balanced policy's."""
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    num_log, num_gpus, num_replicas = 8, 4, 8  # zero redundancy
    demand = torch.rand(1, num_gpus, num_log)

    pinned = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=-1,
    )
    vanilla = rebalance_experts(weight, num_replicas, num_log, 1, num_gpus)
    for a, b in zip(pinned, vanilla):
        assert torch.equal(a, b)


def test_all_redundancy_pinned_by_default():
    """pins_per_rank=-1 (the default) pins EVERY redundant slot -- rank
    pinning fully replaces the greedy replication, so phase 1 degenerates to
    a balanced single-copy placement and per-rank pins are the top-m
    non-local demand."""
    num_log, num_gpus = 8, 4
    num_replicas, pins = 16, 2  # redundancy = 8 = num_gpus * 2 -> all pinned
    phase1 = num_replicas - num_gpus * pins  # == num_log, no greedy slack
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    has, _ = _phase1_replica_mask(weight, phase1, num_log, 1, num_gpus)

    demand = torch.zeros(1, num_gpus, num_log)
    non_local0 = torch.nonzero(~has[0, :, 0]).flatten()
    first, second = int(non_local0[0]), int(non_local0[1])
    demand[0, 0, first] = 500.0
    demand[0, 0, second] = 300.0

    phy2log, log2phy, logcnt = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=-1,
    )
    _check_contract(phy2log, log2phy, logcnt, num_replicas, num_log)
    phy_per_gpu = num_replicas // num_gpus
    slots1_per_gpu = phase1 // num_gpus
    s0, s1 = _pinned_slots(0, phy_per_gpu, slots1_per_gpu, pins)
    assert int(phy2log[0, s0]) == first
    assert int(phy2log[0, s1]) == second
    # Phase 1 holds exactly one copy of each expert: no greedy replicas
    # anywhere in the system.
    phase1_slots = [
        g * phy_per_gpu + j for g in range(num_gpus) for j in range(slots1_per_gpu)
    ]
    counts = torch.bincount(phy2log[0, phase1_slots], minlength=num_log)
    assert torch.all(counts == 1)
    # An explicit cap equal to the full budget is the same placement.
    explicit = rebalance_experts(
        weight, num_replicas, num_log, 1, num_gpus,
        demand=demand, pins_per_rank=pins,
    )
    for a, b in zip((phy2log, log2phy, logcnt), explicit):
        assert torch.equal(a, b)


def test_determinism():
    weight = torch.tensor([[90, 132, 40, 61, 104, 165, 39, 4]])
    demand = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8)
    a = rebalance_experts(weight, 12, 8, 1, 4, demand=demand, pins_per_rank=1)
    b = rebalance_experts(weight, 12, 8, 1, 4, demand=demand, pins_per_rank=1)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_predicted_rank_loads_matches_dispatch_rule():
    """Hand-checked example of the exact load predictor: local replica
    preferred, else replica `rank % count` in log2phy row order."""
    # 2 logical experts, 4 physical slots, 2 GPUs (slots 0,1 -> rank 0).
    log2phy = torch.tensor([[0, -1, -1], [1, 2, 3]])
    logcnt = torch.tensor([1, 3])
    demand = torch.tensor([[10.0, 5.0], [7.0, 3.0]])
    loads = predicted_rank_loads(log2phy, logcnt, demand, 2, 4)
    # e0 only on rank 0: rank 1's 7 tokens fall back to replica 1 % 1 = 0
    # (slot 0, rank 0). e1 is local to both ranks.
    assert torch.equal(loads, torch.tensor([22.0, 3.0]))


def test_predicted_rank_loads_modulo_spreads_non_local():
    """A replicated expert with no local copy is spread across its replicas
    by owner rank, exactly like the dispatch fallback."""
    # 1 logical expert, replicas on ranks 0 and 1 of 4 GPUs (1 slot each).
    log2phy = torch.tensor([[0, 1, -1, -1]])
    logcnt = torch.tensor([2])
    demand = torch.tensor([[4.0], [6.0], [8.0], [10.0]])
    loads = predicted_rank_loads(log2phy, logcnt, demand, 4, 4)
    # Ranks 0,1 are local. Rank 2 -> 2 % 2 = replica 0 (rank 0);
    # rank 3 -> 3 % 2 = replica 1 (rank 1).
    assert torch.equal(loads, torch.tensor([12.0, 16.0, 0.0, 0.0]))


def test_placement_policy_auto_resolution():
    """placement_policy defaults to auto and resolves to rank_pinned exactly
    when some MoE layer runs LASER comm-aware routing."""
    from tests.kernels.moe.test_laser_locality import _DummyLaserRouter
    from vllm.config.parallel import EPLBConfig
    from vllm.distributed.eplb.eplb_state import _model_requests_laser_comm

    assert EPLBConfig().placement_policy == "auto"
    assert EPLBConfig().pins_per_rank == -1  # all redundancy pinned

    def _router(**overrides):
        return _DummyLaserRouter(
            num_experts=8,
            expert_map=None,
            enable_locality=overrides.pop("enable_locality", False),
            use_all2all_kernels=True,
            parallel_size=2,
            laser_config_overrides=overrides,
        )

    class _Model(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

    # comm-only, comm-tail, and explicit locality arms request comm routing.
    # enable_locality is left unset (None) as production comm configs do --
    # the dummy would otherwise force an explicit False, which wins over
    # comm_cost_only's implication by design.
    assert _model_requests_laser_comm(
        _Model(_router(comm_cost_only=True, enable_locality=None))
    )
    # comm-tail: constructing a real comm-tail LaserConfig requires the
    # loaded CUDA routing op, so drive that branch through a config stub --
    # _laser_locality_requested returns True on comm_tail_only before
    # reading anything else.
    tail_router = _router()
    tail_router.laser_config = types.SimpleNamespace(comm_tail_only=True)
    assert _model_requests_laser_comm(_Model(tail_router))
    assert _model_requests_laser_comm(_Model(_router(enable_locality=True)))
    # Non-comm arms and LASER-less models do not.
    assert not _model_requests_laser_comm(_Model(_router()))
    assert not _model_requests_laser_comm(_Model(_router(enable_locality=None)))
    assert not _model_requests_laser_comm(
        _Model(_router(post_balance_only=True))
    )
    assert not _model_requests_laser_comm(_Model(torch.nn.Linear(4, 4)))
    assert not _model_requests_laser_comm(object())
