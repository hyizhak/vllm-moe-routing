# SPDX-License-Identifier: Apache-2.0
"""E0 conformance tests for the LASER applicability gates.

Pins the code-enforced eligibility rules catalogued in
experiments/writeup/applicability/applicability_report.md §2 (rule R1) that
are not already covered by the sibling LASER test files: post-balance's
union-batch and EP-size disables, pool-rule fatality without the CUDA fast
path, freeze-depth edge cases, the minimize_fanout rank ceiling, and locality
inertness off the all-to-all path. A change that silently flips one of these
states re-enables a documented failure mode (vacuous pb measurements, silent
algorithm swaps), so every assertion here is a load-bearing contract, not an
implementation detail.
"""

import pytest
import torch

from vllm import envs
from vllm.model_executor.layers.fused_moe.config import (
    LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS,
)

from .test_laser_locality import _DummyLaserRouter


def _pb_router(all2all_backend: str) -> _DummyLaserRouter:
    return _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend=all2all_backend,
        laser_config_overrides={"post_balance_only": True},
    )


def test_pb_active_on_rank_local_backend() -> None:
    router = _pb_router("deepep_high_throughput")
    assert router._laser_post_balance is True


@pytest.mark.parametrize("backend", ["allgather_reducescatter", "naive"])
def test_pb_disabled_on_union_batch_backends(backend: str) -> None:
    """Union-batch DP+EP backends route the same gathered batch on every
    rank; pb's nondeterministic mover selection would corrupt the combine, so
    the plan rebuild must force it off. The historical lm-eval pb results
    were vacuous precisely because this gate fired silently."""
    router = _pb_router(backend)
    assert router._laser_post_balance is False
    assert router._laser_post_balance_capable is False


def test_pb_disabled_on_pcp_union_batch() -> None:
    router = _pb_router("deepep_high_throughput")
    assert router._laser_post_balance is True
    router.pcp_size = 2
    router._laser_rebuild_routing_plan()
    assert router._laser_post_balance is False


def test_pb_noop_without_real_ep() -> None:
    """post_balance_only is documented as a no-op unless ep_size > 1."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=None,
        enable_locality=None,
        use_all2all_kernels=False,  # ep_size collapses to 1
        laser_config_overrides={"post_balance_only": True},
    )
    assert router.ep_size == 1
    assert router._laser_post_balance is False


def _pb_router_with_factor(factor: float, **kwargs) -> _DummyLaserRouter:
    return _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
        laser_config_overrides={
            "post_balance_only": True,
            "post_balance_capacity_factor": factor,
        },
        **kwargs,
    )


def test_pb_capacity_floored_at_two_ranks() -> None:
    """At two ranks the destination's room equals the source's excess
    identically, so a capacity at the mean makes every lost claim rescan a
    pool whose only other rank is full -- an O(m^2) retry that places
    nothing. The plan rebuild must lift the factor off that boundary."""
    router = _pb_router_with_factor(1.0)
    assert router._laser_post_balance is True
    assert router._laser_post_balance_num_ranks == 2
    assert (
        router._laser_post_balance_factor
        == LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
    )


def test_pb_capacity_above_floor_is_untouched() -> None:
    router = _pb_router_with_factor(1.25)
    assert router._laser_post_balance_factor == pytest.approx(1.25)


def test_pb_capacity_floor_skipped_under_virtual_ranks(monkeypatch) -> None:
    """VLLM_LASER_PB_VIRTUAL_RANKS gives placement real alternative
    destinations on a 2-GPU box, so the tight capacity the ep8sim cells are
    defined on must survive."""
    monkeypatch.setattr(envs, "VLLM_LASER_PB_VIRTUAL_RANKS", 8, raising=False)
    router = _pb_router_with_factor(1.0)
    assert router._laser_post_balance_num_ranks == 8
    assert router._laser_post_balance_factor == pytest.approx(1.0)


def test_pb_tuner_capacity_write_respects_two_rank_floor() -> None:
    """A tuner arm writing a tight capacity would reintroduce exactly the
    degeneracy the plan rebuild clamped away."""
    router = _pb_router_with_factor(1.25)
    router._laser_set_post_balance_capacity(1.0)
    assert (
        router._laser_post_balance_factor
        == LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
    )
    router._laser_set_post_balance_capacity(float("inf"))
    assert router._laser_post_balance_factor == float("inf")


def test_pool_rules_fatal_without_cuda_op() -> None:
    """freeze/stratified live only in the CUDA op; the torch fallback would
    silently measure a different algorithm (the documented 0.485-vs-0.333
    remote-fraction failure), so a missing op must fail at plan rebuild."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
    )
    router.laser_config.comm_tail_only = True
    router.laser_config.t_fix = 0.05
    assert router.cuda_kernel is None
    with pytest.raises(ValueError, match="CUDA"):
        router._laser_rebuild_routing_plan()


def test_pool_rules_fatal_with_moe_tp() -> None:
    """The single-launch fast path requires tp_size == 1; pool rules must
    refuse to run rather than fall back with TP sharding."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
    )
    router.laser_config.comm_tail_only = True
    router.laser_config.t_fix = 0.05
    router.cuda_kernel = object()  # op "present"; TP is the failing gate
    router.tp_size = 2
    with pytest.raises(ValueError):
        router._laser_rebuild_routing_plan()


def test_freeze_resolution_edge_cases() -> None:
    """comm-tail freeze depth: a fraction of top_k, never all of top_k, and
    zero for top_k == 1 routers (llama4) where comm-tail degenerates."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
    )
    router.laser_config.comm_tail_only = True
    router.laser_config.t_fix = 0.05
    router.cuda_kernel = object()
    router._laser_rebuild_routing_plan()
    assert router._laser_resolved_freeze_slots(1) == 0
    assert router._laser_resolved_freeze_slots(2) == 1

    # An explicit depth always clamps to top_k - 1 so one slot stays movable.
    router.laser_config.freeze_top_slots = 5
    router._laser_rebuild_routing_plan()
    assert router._laser_resolved_freeze_slots(2) == 1


def test_minimize_fanout_rank_ceiling() -> None:
    """minimize_fanout's incremental charge tracks at most 128 locality
    ranks; a larger EP world must be rejected loudly at plan rebuild."""
    expert_map = torch.full((258,), -1, dtype=torch.int32)
    expert_map[:2] = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="128"):
        _DummyLaserRouter(
            num_experts=258,
            expert_map=expert_map,  # locality active, so the charge applies
            enable_locality=None,
            use_all2all_kernels=True,
            all2all_backend="deepep_high_throughput",
            parallel_size=129,
            laser_config_overrides={"comm_cost_only": True},
        )


def test_locality_inert_without_all2all_kernels() -> None:
    """Locality requested but no DP+EP all-to-all path: the cost vector must
    stay zero and the enabled flag off (TP-only deployments get an inert
    comm variant, warned not crashed)."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=False,
        laser_config_overrides={"comm_cost_only": True},
    )
    assert router.laser_locality_enabled is False
    torch.testing.assert_close(
        router.laser_locality_costs, torch.zeros(8), atol=0, rtol=0
    )
