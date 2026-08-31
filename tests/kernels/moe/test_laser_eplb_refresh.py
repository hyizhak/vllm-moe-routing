# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LASER locality state must follow EPLB rearrangements.

EPLB updates ``logical_to_physical_map`` in place. LASER derives its
per-expert locality costs from that map and caches them in device buffers the
routing kernel reads by pointer, so the cache has to be rebuilt on every
rearrange. The layer's own staleness check lives at the top of
``laser_routing``, which is CUDA-graph captured and therefore does not
re-execute at replay -- these tests pin the contract that makes the
out-of-graph refresh in ``EplbState.rearrange`` correct.
"""

import torch

from tests.kernels.moe.test_laser_locality import _DummyLaserRouter
from vllm.model_executor.layers.fused_moe.layer import (
    _LASER_GRAPH_POINTER_BUFFERS,
)

# 6 logical experts in 8 physical slots over EP=4 -> 2 slots per rank.
NUM_LOGICAL = 6
NUM_PHYSICAL = 8
EP_SIZE = 4

# Slots 0,1 belong to rank 0; 2,3 to rank 1; and so on.
_INITIAL_L2P = [[0, -1], [1, -1], [2, -1], [3, -1], [4, -1], [5, -1]]
# A rearrange that moves logical 1 off rank 0 and replicates logical 5 onto it.
_REARRANGED_L2P = [[0, -1], [2, -1], [3, -1], [4, -1], [5, 7], [1, 6]]


def _build_router(ep_rank: int) -> _DummyLaserRouter:
    # Static contiguous placement, exactly what determine_expert_map builds:
    # slot p lives on rank p // num_local.
    num_local = NUM_PHYSICAL // EP_SIZE
    expert_map = torch.full((NUM_PHYSICAL,), -1, dtype=torch.int32)
    start = ep_rank * num_local
    expert_map[start : start + num_local] = torch.arange(
        num_local, dtype=torch.int32
    )

    router = _DummyLaserRouter(
        num_experts=NUM_PHYSICAL,
        expert_map=expert_map,
        enable_locality=True,
        use_all2all_kernels=True,
        dp_rank=ep_rank,
        parallel_size=EP_SIZE,
        laser_config_overrides={"comm_cost_only": True},
    )
    router.enable_eplb = True
    router.register_buffer(
        "logical_to_physical_map",
        torch.tensor(_INITIAL_L2P, dtype=torch.int32),
        persistent=False,
    )
    router._laser_maybe_refresh_for_eplb()
    return router


def _local_logical_experts(router: _DummyLaserRouter) -> set[int]:
    """Logical experts this rank sees as local (cost 0) in the cost vector."""
    costs = router.laser_locality_costs[:NUM_LOGICAL]
    return {int(e) for e in torch.nonzero(costs == 0.0).flatten()}


def test_refresh_tracks_rearrangement():
    router = _build_router(ep_rank=0)
    assert _local_logical_experts(router) == {0, 1}

    # An in-place rearrange, exactly as EplbState.rearrange performs it.
    router.logical_to_physical_map.copy_(
        torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
    )

    # Without the refresh the cached costs are stale. This is the failure the
    # CUDA graph produced in production: the map moved, LASER did not notice.
    assert _local_logical_experts(router) == {0, 1}

    router._laser_maybe_refresh_for_eplb()
    assert _local_logical_experts(router) == {0, 5}


def test_refresh_is_idempotent_when_map_is_unchanged():
    router = _build_router(ep_rank=0)
    costs = router.laser_locality_costs.clone()
    version = router.logical_to_physical_map._version

    router._laser_maybe_refresh_for_eplb()

    assert router.logical_to_physical_map._version == version
    torch.testing.assert_close(router.laser_locality_costs, costs)


def test_refresh_preserves_graph_pointer_buffers():
    """A post-capture refresh must not swap any tensor a captured graph holds."""
    router = _build_router(ep_rank=0)
    before = {
        name: buf.data_ptr()
        for name in _LASER_GRAPH_POINTER_BUFFERS
        if (buf := getattr(router, name, None)) is not None
    }
    assert before, "expected at least one graph-visible LASER buffer"

    router.logical_to_physical_map.copy_(
        torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
    )
    router._laser_maybe_refresh_for_eplb()

    for name, ptr in before.items():
        assert getattr(router, name).data_ptr() == ptr, name


def test_replica_makes_expert_local_on_both_owning_ranks():
    """The point of the fix: a replicated expert is local to every rank
    holding a copy, which is what lets EPLB replication and LASER locality
    compound."""
    seen = []
    for ep_rank in (0, 3):
        router = _build_router(ep_rank)
        router.logical_to_physical_map.copy_(
            torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
        )
        router._laser_maybe_refresh_for_eplb()
        seen.append(_local_logical_experts(router))

    # Logical 5 occupies slot 1 (rank 0) and slot 6 (rank 3).
    assert 5 in seen[0]
    assert 5 in seen[1]


def test_eplb_rearrange_hook_reaches_nested_laser_layers():
    from vllm.distributed.eplb.eplb_state import (
        _refresh_laser_locality_after_rearrange,
    )

    class _Model(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layers = torch.nn.ModuleList([layer])

    router = _build_router(ep_rank=0)
    model = _Model(router)

    router.logical_to_physical_map.copy_(
        torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
    )
    _refresh_laser_locality_after_rearrange(model)

    assert _local_logical_experts(router) == {0, 5}


def test_locality_ranks_follow_eplb_dispatch_owner():
    """laser_expert_locality_ranks must hold the dispatch-matched owner under
    EPLB -- the local replica's rank when one exists, else the rank of the
    ep_rank % count replica -- not the static owner formula. The static fill
    was the documented EPLB-blind gap (live for AgRs / minimize_fanout), and
    rank-pinned placement would widen it: a pinned expert must read as local
    to the pinning rank here, exactly as it does in the cost vector."""
    router = _build_router(ep_rank=0)
    # Initial linear map: dispatch owner coincides with the static formula.
    assert torch.equal(
        router.laser_expert_locality_ranks,
        torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32),
    )

    router.logical_to_physical_map.copy_(
        torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
    )
    router._laser_maybe_refresh_for_eplb()
    # rank 0 after the rearrange: logical 5 has a LOCAL replica (slot 1) so
    # it must read rank 0 (static formula says 2); logical 1 moved to slot 2
    # (rank 1, static says 0); logical 3 moved to slot 4 (rank 2, static
    # says 1). Entries 6..7 are beyond the logical count and keep the
    # static formula.
    assert torch.equal(
        router.laser_expert_locality_ranks,
        torch.tensor([0, 1, 1, 2, 2, 0, 3, 3], dtype=torch.int32),
    )


def test_locality_ranks_are_rank_specific_under_eplb():
    """The dispatch owner depends on the observing rank: each rank must see
    its own local replicas as local."""
    router = _build_router(ep_rank=3)
    router.logical_to_physical_map.copy_(
        torch.tensor(_REARRANGED_L2P, dtype=torch.int32)
    )
    router._laser_maybe_refresh_for_eplb()
    # rank 3 holds slots 6 and 7: logical 5 (slot 6) and logical 4 (slot 7)
    # are local; non-local experts resolve via 3 % count.
    assert torch.equal(
        router.laser_expert_locality_ranks,
        torch.tensor([0, 1, 1, 2, 3, 3, 3, 3], dtype=torch.int32),
    )
