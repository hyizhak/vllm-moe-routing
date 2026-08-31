# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end test of the rank-pinned EPLB rearrange wiring, 2 ranks (gloo).

Covers what the pure-algorithm tests in test_eplb_rank_pinned.py cannot: the
per-rank demand rows are cloned from the (never-synced) load window BEFORE the
in-place all-reduce, all-gathered in rank order, handed to the placement
policy, and the LASER locality refresh hook fires on the updated map -- so a
pinned expert reads as local (cost 0, dispatch owner = this rank) on the rank
that pinned it.

Under the replica-only policy the homes are static linear shares -- rank 0
owns {e0, e1} (slots 0, 1), rank 1 owns {e2, e3} (slots 3, 4) -- and never
move; only each rank's spare slot is re-decided:

  rank 0 demand [100, 10, 10, 90]  -> hottest non-local e3 -> pinned slot 2
  rank 1 demand [10, 80, 101, 10]  -> hottest non-local e1 -> pinned slot 5

Expected physical_to_logical_map per layer: [0, 1, 3, 2, 3, 1].
A demand-row swap between ranks would pin e2 on rank 0 instead of e3 (101 vs
90), so the gather ordering is load-bearing for this expectation.
"""

import types

import pytest
import torch
import torch.distributed

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.eplb_state import EplbModelState, EplbState
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_ep_group,
)

from .eplb_utils import distributed_run, set_env_vars_and_device

WORLD = 2
LAYERS = 2
NUM_LOGICAL = 4
NUM_PHYSICAL = 6
NUM_LOCAL = NUM_PHYSICAL // WORLD
WINDOW = 2

# Initial linear-ish placement: redundant slots at the tail, as
# build_initial_global_physical_to_logical_map lays them out.
INITIAL_PHY2LOG = [0, 1, 2, 3, 0, 1]
INITIAL_L2P = [[0, 4, -1], [1, 5, -1], [2, -1, -1], [3, -1, -1]]
INITIAL_CNT = [2, 2, 1, 1]

# Send-side physical-slot loads per rank (splitting e0/e1 demand across their
# replicas also exercises the physical->logical collapse).
RANK_SLOT_LOADS = {
    0: {0: 60, 4: 40, 1: 10, 2: 10, 3: 90},
    1: {0: 5, 4: 5, 1: 30, 5: 50, 2: 101, 3: 10},
}
EXPECTED_PHY2LOG = [0, 1, 3, 2, 3, 1]
EXPECTED_CNT = [1, 2, 1, 2]
EXPECTED_LOCAL_LOGICAL = {0: {0, 1, 3}, 1: {1, 2, 3}}
EXPECTED_LOCALITY_RANKS = {
    0: [0, 0, 1, 0, 1, 1],
    1: [0, 1, 1, 1, 1, 1],
}


class _StubMoEModel(torch.nn.Module):
    """Just enough of MixtureOfExperts for EplbState.rearrange, as an
    nn.Module so the LASER refresh hook's module walk finds the router."""

    def __init__(self, router, device):
        super().__init__()
        self.router = router
        self.num_moe_layers = LAYERS
        self.num_logical_experts = NUM_LOGICAL
        self.num_physical_experts = NUM_PHYSICAL
        self.num_expert_groups = 1
        self.expert_weights = [
            [torch.randn(NUM_LOCAL, 8, device=device)] for _ in range(LAYERS)
        ]


def _local_logical(router) -> set[int]:
    costs = router.laser_locality_costs[:NUM_LOGICAL]
    return {int(e) for e in torch.nonzero(costs == 0.0).flatten()}


def _worker(env, world_size) -> None:
    set_env_vars_and_device(env)
    ensure_model_parallel_initialized(
        tensor_model_parallel_size=world_size, pipeline_model_parallel_size=1
    )
    from tests.kernels.moe.test_laser_locality import _DummyLaserRouter

    # Keep the state (and every collective) on CPU/gloo: the wiring under
    # test is device-agnostic, and shared boxes may not have two free GPUs.
    ep = get_ep_group()
    ep.device_group = ep.cpu_group
    # The physical weight shuffle P2Ps over the default (NCCL-only) world
    # group and is covered on real GPUs by test_eplb_execute; this test
    # targets the demand-gather -> policy -> map-update -> LASER-refresh
    # wiring around it.
    import vllm.distributed.eplb.eplb_state as eplb_state_module

    eplb_state_module.rearrange_expert_weights_inplace = (
        lambda *args, **kwargs: None
    )

    ep_rank = torch.distributed.get_rank()
    device = torch.device("cpu")

    expert_map = torch.full((NUM_PHYSICAL,), -1, dtype=torch.int32)
    start = ep_rank * NUM_LOCAL
    expert_map[start : start + NUM_LOCAL] = torch.arange(
        NUM_LOCAL, dtype=torch.int32
    )
    router = _DummyLaserRouter(
        num_experts=NUM_PHYSICAL,
        expert_map=expert_map,
        enable_locality=True,
        use_all2all_kernels=True,
        dp_rank=ep_rank,
        parallel_size=WORLD,
        laser_config_overrides={"comm_cost_only": True},
    )
    router.enable_eplb = True

    # placement_policy and pins_per_rank are left at their defaults ("auto",
    # -1): the router below is a comm-only LASER arm, so the rearrange must
    # resolve to rank_pinned and pin the full redundancy (1 slot/rank here)
    # on its own -- this test also covers the default-on behavior.
    parallel_stub = types.SimpleNamespace(
        eplb_config=EPLBConfig(
            window_size=WINDOW,
            step_interval=100,
            num_redundant_experts=NUM_PHYSICAL - NUM_LOGICAL,
        )
    )
    state = EplbState(parallel_stub, device)
    state.expert_load_window_size = WINDOW

    phy2log = (
        torch.tensor(INITIAL_PHY2LOG, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(LAYERS, -1)
        .contiguous()
    )
    l2p = (
        torch.tensor(INITIAL_L2P, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(LAYERS, -1, -1)
        .contiguous()
    )
    cnt = (
        torch.tensor(INITIAL_CNT, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(LAYERS, -1)
        .contiguous()
    )
    window = torch.zeros(
        WINDOW, LAYERS, NUM_PHYSICAL, dtype=torch.int32, device=device
    )
    for slot, tokens in RANK_SLOT_LOADS[ep_rank].items():
        window[0, :, slot] = tokens
    load_pass = torch.zeros(
        LAYERS, NUM_PHYSICAL, dtype=torch.int32, device=device
    )

    model = _StubMoEModel(router, device)
    state.model_states = {
        "stub": EplbModelState(phy2log, l2p, cnt, load_pass, window, "stub", model)
    }

    # LASER reads the live map through this buffer (a view of the state's
    # tensor, exactly like set_eplb_state hands layers a view).
    router.register_buffer("logical_to_physical_map", l2p[0], persistent=False)
    router._laser_maybe_refresh_for_eplb()
    assert _local_logical(router) == (
        {0, 1, 2} if ep_rank == 0 else {0, 1, 3}
    ), "unexpected initial locality"

    state.rearrange()

    model_state = state.model_states["stub"]
    for layer in range(LAYERS):
        got = model_state.physical_to_logical_map[layer].tolist()
        assert got == EXPECTED_PHY2LOG, f"layer {layer}: {got}"
        assert model_state.logical_replica_count[layer].tolist() == EXPECTED_CNT
    # Pinned replicas land in each rank's spare tail slot with the next
    # replica ordinal, so log2phy rows stay front-packed (home first).
    assert model_state.logical_to_physical_map[0, 1].tolist() == [1, 5, -1]
    assert model_state.logical_to_physical_map[0, 3].tolist() == [4, 2, -1]

    # The rearrange must have refreshed LASER through the hook: the pinned
    # expert reads cost 0 and dispatch-owner == this rank, with no explicit
    # refresh call here.
    assert _local_logical(router) == EXPECTED_LOCAL_LOGICAL[ep_rank]
    assert (
        router.laser_expert_locality_ranks.tolist()
        == EXPECTED_LOCALITY_RANKS[ep_rank]
    )

    torch.distributed.barrier()


def test_rank_pinned_rearrange_two_ranks():
    if torch.cuda.device_count() < 1:
        # set_env_vars_and_device and the rearrange timing both touch CUDA,
        # but the state itself runs on CPU/gloo (one GPU is enough).
        pytest.skip("Needs CUDA available")
    distributed_run(_worker, WORLD)
