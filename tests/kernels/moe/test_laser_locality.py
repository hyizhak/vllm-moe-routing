# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router-level tests for locality-aware LASER scoring."""

from unittest.mock import patch

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.config import LaserConfig, LaserMode
from vllm.model_executor.layers.fused_moe.layer import LaserRoutingMixin


class _ParallelConfig:

    def __init__(
        self,
        use_all2all_kernels: bool,
        all2all_backend: str | None,
    ):
        self._use_all2all_kernels = use_all2all_kernels
        self.all2all_backend = all2all_backend

    @property
    def use_all2all_kernels(self) -> bool:
        return self._use_all2all_kernels


class _MoEConfig:

    def __init__(
        self,
        use_all2all_kernels: bool,
        all2all_backend: str | None,
    ):
        self.moe_parallel_config = _ParallelConfig(
            use_all2all_kernels,
            all2all_backend,
        )


class _DummyDPGroup:

    def __init__(self, rank_in_group: int):
        self.rank_in_group = rank_in_group

    def broadcast(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        return tensor


class _DummyLaserRouter(LaserRoutingMixin, torch.nn.Module):

    def __init__(
        self,
        *,
        num_experts: int,
        expert_map: torch.Tensor | None,
        enable_locality: bool,
        use_all2all_kernels: bool,
        epsilon_high: float = 1.1,
        locality_bias: float = 1.0,
        load_scale_factor: float = 1.0,
        log_metrics: bool = False,
        dp_rank: int = 0,
        parallel_size: int = 2,
        all2all_backend: str | None = None,
        laser_config_overrides: dict | None = None,
    ):
        torch.nn.Module.__init__(self)
        self.global_num_experts = num_experts
        self.tp_size = 1
        self.dp_size = parallel_size if use_all2all_kernels else 1
        self.dp_rank = dp_rank
        self.pcp_size = 1
        self.ep_size = self.dp_size if use_all2all_kernels else 1
        self.ep_rank = dp_rank if use_all2all_kernels else 0
        self.is_sequence_parallel = False
        self.expert_placement_strategy = "linear"
        self.moe_config = _MoEConfig(
            use_all2all_kernels,
            (all2all_backend or "allgather_reducescatter")
            if use_all2all_kernels
            else None,
        )
        laser_config_kwargs = dict(
            epsilon_high=epsilon_high,
            t_fix=0.0,
            max_candidates=num_experts,
            m_choices=num_experts,
            chunk_size=1024,
            mode=LaserMode.TOP,
            log_metrics=log_metrics,
            load_scale_factor=load_scale_factor,
            enable_locality=enable_locality,
            locality_bias=locality_bias,
        )
        laser_config_kwargs.update(laser_config_overrides or {})
        self.laser_config = LaserConfig(**laser_config_kwargs)
        if expert_map is None:
            self.expert_map = None
        else:
            self.register_buffer("expert_map", expert_map.to(dtype=torch.int32))
        self.cuda_kernel = None
        self.triton_kernel = None
        self.register_buffer("laser_I_L", torch.tensor(1.0))
        self.register_buffer("laser_MV", torch.tensor(0.0))
        self.register_buffer(
            "working_loads",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_locality_costs",
            torch.zeros(num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_expert_locality_ranks",
            torch.zeros(num_experts, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "laser_remote_assignments",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_total_assignments",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_remote_fraction",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_gpu_node_assignment_counts",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_gpu_node_assignment_fractions",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_pre_balance_gpu_node_assignment_counts",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_pre_balance_gpu_node_assignment_fractions",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_post_balance_redirected_assignments",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_num_prefill_tokens",
            torch.tensor(-1, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "laser_num_decode_tokens",
            torch.tensor(-1, dtype=torch.int64),
            persistent=False,
        )
        self.laser_locality_enabled = False
        self._laser_subsample_noise_cache = None
        self._laser_select_noise_cache = None
        self._laser_chunk_counts_cache = None
        self._laser_normalized_loads_cache = None
        self._laser_topk_weights_cache = None
        self._laser_topk_ids_cache = None
        self._laser_token_owner_ranks_cache = None
        self._laser_token_owner_ranks_signature = None
        self._laser_topk_ids_dtype_cache = self._laser_topk_ids_dtype()
        self._laser_retained_scratch_caches = []
        self._refresh_laser_locality_state()


def _route(
    router: _DummyLaserRouter,
    logits: torch.Tensor,
    *,
    topk: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    with patch(
        "vllm.model_executor.layers.fused_moe.layer.get_tensor_model_parallel_rank",
        return_value=0,
    ), patch(
        "vllm.model_executor.layers.fused_moe.layer.get_dp_group",
        return_value=_DummyDPGroup(getattr(router, "dp_rank", 0)),
    ):
        return router.laser_routing(
            hidden_states=torch.empty(logits.size(0), 1),
            gating_output=logits,
            topk=topk,
            renormalize=False,
        )


def test_locality_disabled_matches_existing_scoring() -> None:
    expert_map = torch.tensor([0, 1, -1, -1])
    logits = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.4, 0.3]])
    base_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=expert_map,
        enable_locality=False,
        use_all2all_kernels=True,
    )
    zero_cost_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=None,
        enable_locality=True,
        use_all2all_kernels=True,
    )

    base_weights, base_ids = _route(base_router, logits)
    zero_cost_weights, zero_cost_ids = _route(zero_cost_router, logits)

    torch.testing.assert_close(base_ids, zero_cost_ids, atol=0, rtol=0)
    torch.testing.assert_close(base_weights, zero_cost_weights, atol=0, rtol=0)


def test_locality_prefers_local_experts_for_flat_uncertain_routing() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )

    _, topk_ids = _route(router, torch.zeros(3, 4))

    assert router.laser_locality_enabled
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )
    assert torch.all(topk_ids < 2)


def test_token_locality_prefers_the_token_owner_rank() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    token_owner_ranks = torch.tensor([0, 1], dtype=torch.int32)

    with patch.object(
        router,
        "_laser_token_owner_ranks",
        return_value=(token_owner_ranks, True),
    ):
        _, topk_ids = _route(router, torch.zeros(2, 4))

    assert topk_ids[0].item() < 2
    assert topk_ids[1].item() >= 2


def test_sharp_topk_ignores_locality() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
        epsilon_high=0.5,
    )

    _, topk_ids = _route(router, torch.tensor([[0.0, 0.0, 0.0, 6.0]]))

    assert topk_ids.item() == 3


def test_remote_expert_wins_when_probability_advantage_exceeds_locality() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
        locality_bias=0.05,
        load_scale_factor=1.0,
    )

    _, topk_ids = _route(router, torch.tensor([[0.0, 0.0, 0.0, 1.2]]))

    assert topk_ids.item() == 3


def test_first_stage_reuses_remote_rank_to_minimize_fanout() -> None:
    logits = torch.tensor([[8.0, 7.0, 6.0, 0.0, 5.5, -1.0, -20.0, -20.0]])

    def route(minimize_fanout: bool) -> torch.Tensor:
        router = _DummyLaserRouter(
            num_experts=8,
            expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
            enable_locality=True,
            use_all2all_kernels=True,
            epsilon_high=1.0,
            locality_bias=10.0,
            load_scale_factor=1.0,
            parallel_size=4,
            all2all_backend="deepep_low_latency",
            laser_config_overrides={"minimize_fanout": minimize_fanout},
        )
        return _route(router, logits, topk=4)[1]

    torch.testing.assert_close(route(False), torch.tensor([[0, 1, 2, 4]]))
    torch.testing.assert_close(route(True), torch.tensor([[0, 1, 2, 3]]))


def test_locality_disabled_outside_all2all_ep() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=False,
    )

    assert not router.laser_locality_enabled
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.zeros(4),
    )


def test_remote_metrics_are_per_rank_without_collectives() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=False,
        use_all2all_kernels=True,
        log_metrics=True,
    )

    _route(router, torch.tensor([[0.0, 0.0, 0.0, 3.0]]))

    assert router.laser_remote_assignments.item() == 1.0
    assert router.laser_total_assignments.item() == 1.0
    assert router.laser_remote_fraction.item() == 1.0


def test_token_owner_remote_metrics_are_partitioned_by_owner_rank() -> None:
    token_owner_ranks = torch.tensor([0, 1], dtype=torch.int32)
    logits = torch.tensor([[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]])
    rank0_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
        epsilon_high=0.0,
        log_metrics=True,
        dp_rank=0,
    )
    rank1_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([-1, -1, 0, 1]),
        enable_locality=True,
        use_all2all_kernels=True,
        epsilon_high=0.0,
        log_metrics=True,
        dp_rank=1,
    )

    with patch.object(
        rank0_router,
        "_laser_token_owner_ranks",
        return_value=(token_owner_ranks, True),
    ):
        _route(rank0_router, logits)
    with patch.object(
        rank1_router,
        "_laser_token_owner_ranks",
        return_value=(token_owner_ranks, True),
    ):
        _route(rank1_router, logits)

    assert rank0_router.laser_remote_assignments.item() == 0.0
    assert rank0_router.laser_total_assignments.item() == 1.0
    assert rank0_router.laser_remote_fraction.item() == 0.0
    assert rank1_router.laser_remote_assignments.item() == 1.0
    assert rank1_router.laser_total_assignments.item() == 1.0
    assert rank1_router.laser_remote_fraction.item() == 1.0
    torch.testing.assert_close(
        rank0_router.laser_gpu_node_assignment_counts,
        torch.tensor([1.0, 0.0]),
    )
    torch.testing.assert_close(
        rank1_router.laser_gpu_node_assignment_counts,
        torch.tensor([1.0, 0.0]),
    )
    assert (
        rank0_router.laser_remote_assignments.item()
        + rank1_router.laser_remote_assignments.item()
        == 1.0
    )


def test_remote_metrics_are_skipped_when_logging_is_disabled() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=False,
        use_all2all_kernels=True,
        log_metrics=False,
    )

    _route(router, torch.tensor([[0.0, 0.0, 0.0, 3.0]]))

    assert router.laser_remote_assignments.item() == 0.0
    assert router.laser_total_assignments.item() == 0.0
    assert router.laser_remote_fraction.item() == 0.0


# ---------------------------------------------------------------------------
# Hierarchical comm-cost tiers
# ---------------------------------------------------------------------------


def test_binary_costs_remain_default_without_tiers() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )

    assert router._laser_comm_tiers is None
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )


def test_tiered_costs_from_synthetic_topology() -> None:
    """2 nodes x 2 ranks, 8 experts, rank 0's view: [local, local,
    intra, intra, inter, inter, inter, inter]."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_cost_tiers = {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }
    router.ep_size = 4
    router.ep_rank = 0
    router._laser_rank_node_ids_cache = [0, 0, 1, 1]
    router._refresh_laser_locality_state()

    assert router._laser_comm_tiers is not None
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
    )


def test_single_node_tiers_match_binary_costs() -> None:
    """On one node, {local: 0, intra_node: 1} must equal the binary
    local/remote costs (the 2xA100 testbed case)."""
    binary_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    tiered_router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    tiered_router.laser_config.comm_cost_tiers = {
        "local": 0.0,
        "intra_node": 1.0,
    }
    tiered_router._laser_rank_node_ids_cache = [0, 0]
    tiered_router._refresh_laser_locality_state()

    torch.testing.assert_close(
        tiered_router.laser_locality_costs,
        binary_router.laser_locality_costs,
    )

    logits = torch.zeros(3, 4)
    binary_weights, binary_ids = _route(binary_router, logits)
    tiered_weights, tiered_ids = _route(tiered_router, logits)
    torch.testing.assert_close(binary_ids, tiered_ids, atol=0, rtol=0)
    torch.testing.assert_close(binary_weights, tiered_weights, atol=0, rtol=0)


def test_comm_cost_profile_file_roundtrip(tmp_path) -> None:
    import json

    from vllm.model_executor.layers.fused_moe.config import (
        load_comm_cost_profile,
        normalize_comm_cost_tiers,
    )

    profile_path = tmp_path / "comm_cost.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0},
                "metadata": {"measured_us_per_mb": {"intra_node": 12.3}},
            }
        )
    )
    tiers = load_comm_cost_profile(str(profile_path))
    assert tiers == {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0}

    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_cost_profile = str(profile_path)
    router._refresh_laser_locality_state()
    assert router._laser_comm_tiers == tiers

    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps({"schema_version": 2, "tiers": {}}))
    try:
        load_comm_cost_profile(str(bad_path))
        raise AssertionError("expected schema rejection")
    except ValueError:
        pass

    try:
        normalize_comm_cost_tiers(
            {"local": 2.0, "intra_node": 1.0}, "test"
        )
        raise AssertionError("expected ordering rejection")
    except ValueError:
        pass

    try:
        normalize_comm_cost_tiers({"local": 0.0, "bogus": 1.0}, "test")
        raise AssertionError("expected unknown-tier rejection")
    except ValueError:
        pass


def test_laser_config_accepts_comm_cost_fields() -> None:
    merged_kwargs = {
        "epsilon_high": 0.6,
        "t_fix": 0.3,
        "comm_cost_only": True,
        "comm_cost_profile": "/some/path.json",
    }
    config = LaserConfig(**merged_kwargs)
    assert config.comm_cost_profile == "/some/path.json"
    assert config.comm_cost_tiers is None


def test_hierarchical_token_tiers_in_torch_fallback() -> None:
    """Token-locality routing with a 2-node topology must prefer
    same-rank, then same-node, then remote-node experts (torch path)."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_cost_tiers = {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }
    # 4 EP ranks (2 experts each) across 2 nodes; dp_size stays 2, so the
    # DP-collapsed node map has one entry per DP group.
    router.ep_size = 4
    router.ep_rank = 0
    router._laser_rank_node_ids_cache = [0, 0, 1, 1]
    router._refresh_laser_locality_state()

    assert router._laser_token_rank_node_ids is not None
    assert router._laser_token_tiers == (0.0, 1.0, 2.0)
    # dp groups of 2 EP ranks each -> node of group 0 = 0, group 1 = 1
    assert router._laser_token_rank_node_ids.tolist() == [0, 1]

    # Flat logits, all tokens owned by dp rank 0: with expert ranks
    # dp-collapsed to [0,0,0,0,1,1,1,1], experts 0-3 are same-"rank",
    # so the top-1 pick must stay in 0-3 for rank-0 tokens.
    _, topk_ids = _route(router, torch.zeros(3, 8))
    assert torch.all(topk_ids < 4)


def test_t_fix_reference_flag_flows_to_plan() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    assert router._laser_t_fix_use_topk is False

    router.laser_config.t_fix_reference = "topk"
    router._refresh_laser_locality_state()
    assert router._laser_t_fix_use_topk is True

    router.laser_config.t_fix_reference = "bogus"
    try:
        router._refresh_laser_locality_state()
        raise AssertionError("expected ValueError for bad t_fix_reference")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# EP-rank load granularity
# ---------------------------------------------------------------------------


def test_load_granularity_flag_flows_to_plan() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=False,
        use_all2all_kernels=True,
    )
    # Default is ep_rank and ep_size is 2 here.
    assert router._laser_load_use_ep_rank is True
    # Expert -> owner EP rank map (linear placement, 2 experts per rank).
    assert router.laser_expert_ep_ranks.tolist() == [0, 0, 1, 1]

    router.laser_config.load_granularity = "expert"
    router._refresh_laser_locality_state()
    assert router._laser_load_use_ep_rank is False

    router.laser_config.load_granularity = "bogus"
    try:
        router._refresh_laser_locality_state()
        raise AssertionError("expected ValueError for bad load_granularity")
    except ValueError:
        pass


def test_load_granularity_is_inert_without_ep() -> None:
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=None,
        enable_locality=False,
        use_all2all_kernels=False,
    )
    assert router.laser_config.load_granularity == "ep_rank"
    assert router._laser_load_use_ep_rank is False


def test_ep_rank_load_balances_ranks_not_experts() -> None:
    """With chunked loads, per-expert granularity happily stacks a rank:
    after token 0 goes to expert 0 (rank 0), expert 1 (also rank 0) still
    has zero load and wins token 1 on score. EP-rank granularity charges
    expert 1 with rank 0's total and moves token 1 to rank 1's expert 2,
    which trails expert 1 only slightly in score."""
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0, -4.0],
            [0.0, 1.0, 0.9, -4.0],
        ]
    )

    def build(load_granularity: str) -> _DummyLaserRouter:
        router = _DummyLaserRouter(
            num_experts=4,
            expert_map=torch.tensor([0, 1, -1, -1]),
            enable_locality=False,
            use_all2all_kernels=True,
            load_scale_factor=1e6,
        )
        router.laser_config.load_granularity = load_granularity
        router.laser_config.chunk_size = 1
        router._refresh_laser_locality_state()
        return router

    _, expert_ids = _route(build("expert"), logits)
    assert expert_ids[0].item() == 0
    assert expert_ids[1].item() == 1

    _, rank_ids = _route(build("ep_rank"), logits)
    assert rank_ids[0].item() == 0
    assert rank_ids[1].item() == 2


# ---------------------------------------------------------------------------
# Continuous comm costs (integrated batch-preserving utility)
# ---------------------------------------------------------------------------


def _make_continuous(
    router: _DummyLaserRouter,
    **config_overrides,
) -> _DummyLaserRouter:
    router.laser_config.comm_cost_continuous = True
    for name, value in config_overrides.items():
        setattr(router.laser_config, name, value)
    router._laser_rank_node_ids_cache = [0, 0]
    router._refresh_laser_locality_state()
    return router


def test_continuous_tiers_accept_fractional_gaps() -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        normalize_comm_cost_tiers,
    )

    tiers = {"local": 0.0, "intra_node": 0.25, "inter_node": 1.0}
    assert normalize_comm_cost_tiers(tiers, "test", continuous=True) == tiers
    try:
        normalize_comm_cost_tiers(tiers, "test")
        raise AssertionError("expected ordinal gap rejection")
    except ValueError:
        pass
    try:
        normalize_comm_cost_tiers(
            {"local": -0.5, "intra_node": 1.0}, "test", continuous=True
        )
        raise AssertionError("expected negative-tier rejection")
    except ValueError:
        pass


def test_quantized_cost_dominates_and_score_breaks_bucket_ties() -> None:
    """Continuous mode never trades score against system cost: the
    integrated cost is quantized to buckets that dominate the sort key
    lexicographically. With one local expert (bucket 0) and three remote
    experts at cost 0.25 (bucket 4 at the default 1/16 quantum), top-2
    must take the local expert first — even though remote expert 2 has
    ~2.7x its gating score — and then pick among the equal-cost remotes
    by score."""
    router = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=torch.tensor([0, -1, -1, -1]),
            enable_locality=True,
            use_all2all_kernels=True,
            laser_config_overrides={"minimize_fanout": False},
        ),
        comm_cost_tiers={"local": 0.0, "intra_node": 0.25},
    )
    torch.testing.assert_close(
        router.laser_comm_base_costs,
        torch.tensor([0.0, 0.25, 0.25, 0.25]),
    )
    # Static buckets: round(0.25 / 0.0625) = 4.
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 4.0, 4.0, 4.0]),
    )

    _, topk_ids = _route(
        router, torch.tensor([[0.0, 0.0, 1.0, 0.5]]), topk=2
    )
    assert sorted(topk_ids.view(-1).tolist()) == [0, 2]


def test_continuous_default_is_node_aware_without_profile() -> None:
    """No profile, no tiers, continuous mode: node membership is detected
    automatically, so a multi-node EP group gets default magnitudes
    local 0 / intra 0.5 / inter 1.0; a single node keeps the exact
    binary local/remote cost."""
    multi_node = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    multi_node.laser_config.comm_cost_continuous = True
    multi_node.ep_size = 4
    multi_node.ep_rank = 0
    multi_node._laser_rank_node_ids_cache = [0, 0, 1, 1]
    multi_node._refresh_laser_locality_state()
    torch.testing.assert_close(
        multi_node.laser_comm_base_costs,
        torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]),
    )
    # Buckets at the default 1/16 quantum: intra 8, inter 16.
    torch.testing.assert_close(
        multi_node.laser_locality_costs,
        torch.tensor([0.0, 0.0, 8.0, 8.0, 16.0, 16.0, 16.0, 16.0]),
    )

    single_node = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=torch.tensor([0, 1, -1, -1]),
            enable_locality=True,
            use_all2all_kernels=True,
        ),
    )
    torch.testing.assert_close(
        single_node.laser_comm_base_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )


def test_load_ema_shifts_subsequent_batches() -> None:
    """The frozen cross-step load EMA is batch-preserving: batch 1 routes
    purely by score (EMA is zero) and both tokens hit expert 0; the EMA
    update then charges rank 0, so batch 2 — with identical logits —
    moves to the best-scoring expert on rank 1. No locality, single
    chunk: only the EMA term differentiates the batches."""
    router = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=None,
            enable_locality=False,
            use_all2all_kernels=True,
        ),
        load_ema_weight=1.0,
        load_decay=0.5,
    )
    assert router._laser_ema_enabled is True
    logits = torch.tensor([[3.0, 0.0, 0.0, -2.0], [3.0, 0.0, 0.0, -2.0]])

    _, first_ids = _route(router, logits)
    assert first_ids.view(-1).tolist() == [0, 0]
    # counts [2,0,0,0], alpha = (1-0.5)*E/(M*k) = 1.0
    torch.testing.assert_close(
        router.laser_load_ema,
        torch.tensor([2.0, 0.0, 0.0, 0.0]),
    )

    _, second_ids = _route(router, logits)
    # Rank-0 experts carry EMA congestion 1.0 -> bucket 16 (dominant);
    # expert 2 beats expert 3 on score within the zero-cost bucket.
    assert second_ids.view(-1).tolist() == [2, 2]
    torch.testing.assert_close(
        router.laser_load_ema,
        torch.tensor([1.0, 0.0, 2.0, 0.0]),
    )


def test_pure_ema_load_mode_without_comm_term() -> None:
    """comm_cost_only + explicit enable_locality: false + load_ema_weight
    is the intended "EMA load only, no chunking" configuration:
    continuous mode is implied by the weight (comm_cost_continuous left
    unset), the comm term is dropped despite comm_cost_only, and load
    balancing happens purely through the cross-step EMA."""
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=False,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_cost_only = True
    router.laser_config.load_ema_weight = 1.0
    router.laser_config.load_decay = 0.5
    router._refresh_laser_locality_state()

    assert router._laser_comm_cost_continuous is True  # implied
    assert router._laser_ema_enabled is True
    assert not router.laser_locality_enabled
    torch.testing.assert_close(
        router.laser_comm_base_costs, torch.zeros(4)
    )

    logits = torch.tensor([[3.0, 0.0, 0.0, -2.0], [3.0, 0.0, 0.0, -2.0]])
    _, first_ids = _route(router, logits)
    assert first_ids.view(-1).tolist() == [0, 0]
    _, second_ids = _route(router, logits)
    assert second_ids.view(-1).tolist() == [2, 2]


def test_load_ema_only_flag() -> None:
    """load_ema_only is the one-flag spelling of pure EMA load balancing:
    it implies single-launch routing (comm_cost_only), continuous mode,
    no comm term, and a default weight of 1.0 — and rejects contradictory
    comm settings."""
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=None,  # unset: the flag decides everything
        use_all2all_kernels=True,
    )
    router.laser_config.load_ema_only = True
    router.laser_config.load_decay = 0.5
    router._refresh_laser_locality_state()

    assert router._laser_comm_cost_only is True  # no chunking
    assert router._laser_comm_cost_continuous is True
    assert router._laser_ema_enabled is True
    assert router._laser_ema_weight == 1.0  # defaulted
    assert router.laser_ema_weight.item() == 1.0
    assert not router.laser_locality_enabled
    torch.testing.assert_close(
        router.laser_comm_base_costs, torch.zeros(4)
    )

    logits = torch.tensor([[3.0, 0.0, 0.0, -2.0], [3.0, 0.0, 0.0, -2.0]])
    _, first_ids = _route(router, logits)
    assert first_ids.view(-1).tolist() == [0, 0]
    _, second_ids = _route(router, logits)
    assert second_ids.view(-1).tolist() == [2, 2]

    router.laser_config.enable_locality = True
    try:
        router._refresh_laser_locality_state()
        raise AssertionError("expected enable_locality conflict rejection")
    except ValueError:
        pass


def test_runtime_ema_weight_change_applies_without_refresh() -> None:
    """_laser_set_ema_weight writes the device-side lambda buffer that
    cost assembly reads per step (the online tuner's mechanism): routing
    behavior must follow the buffer immediately, with no config rebuild
    or locality refresh in between."""
    router = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=None,
            enable_locality=False,
            use_all2all_kernels=True,
        ),
        load_ema_weight=1.0,
        load_decay=0.5,
    )
    logits = torch.tensor([[3.0, 0.0, 0.0, -2.0], [3.0, 0.0, 0.0, -2.0]])

    _, first_ids = _route(router, logits)
    assert first_ids.view(-1).tolist() == [0, 0]  # EMA still zero

    # lambda -> 0: expert 0's accumulated EMA must stop mattering.
    router._laser_set_ema_weight(0.0)
    _, second_ids = _route(router, logits)
    assert second_ids.view(-1).tolist() == [0, 0]

    # lambda -> 4: the (now larger) EMA on rank 0 dominates again.
    router._laser_set_ema_weight(4.0)
    _, third_ids = _route(router, logits)
    assert third_ids.view(-1).tolist() == [2, 2]


def test_pair_matrix_replaces_tier_costs(tmp_path) -> None:
    import json

    from vllm.model_executor.layers.fused_moe.config import (
        load_comm_cost_pair_matrix,
    )

    profile_path = tmp_path / "pairwise_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0},
                "metadata": {
                    "world_size": 2,
                    "pairwise_us_per_mb": {
                        "0->1": {"1": 50.0, "64": 40.0},
                        "1->0": {"64": 40.0},
                    },
                    "measured_us_per_mb": {"intra_node": 40.0},
                },
            }
        )
    )
    matrix = load_comm_cost_pair_matrix(str(profile_path))
    # Round trip 80 us/MB both ways, normalized to 1.0; diagonal 0.
    assert matrix == ((0.0, 1.0), (1.0, 0.0))

    router = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=torch.tensor([0, 1, -1, -1]),
            enable_locality=True,
            use_all2all_kernels=True,
        ),
        comm_cost_profile=str(profile_path),
    )
    torch.testing.assert_close(
        router.laser_comm_base_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 16.0, 16.0]),
    )

    incomplete_path = tmp_path / "incomplete_pairs.json"
    incomplete_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0},
                "metadata": {
                    "world_size": 2,
                    "pairwise_us_per_mb": {"0->1": {"64": 40.0}},
                },
            }
        )
    )
    try:
        load_comm_cost_pair_matrix(str(incomplete_path))
        raise AssertionError("expected missing-pair rejection")
    except ValueError:
        pass


def test_pair_matrix_size_mismatch_falls_back_to_tiers(tmp_path) -> None:
    """A matrix profiled at a different world size cannot be indexed by
    the serving EP ranks; the fill must fall back to the measured tier
    magnitudes (local 0, intra 10/40, inter 40/40)."""
    import json

    pairwise = {
        f"{s}->{d}": {"64": 40.0}
        for s in range(4)
        for d in range(4)
        if s != d
    }
    profile_path = tmp_path / "mismatched_world.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0},
                "metadata": {
                    "world_size": 4,
                    "pairwise_us_per_mb": pairwise,
                    "measured_us_per_mb": {
                        "intra_node": 10.0,
                        "inter_node": 40.0,
                    },
                },
            }
        )
    )
    router = _make_continuous(
        _DummyLaserRouter(
            num_experts=4,
            expert_map=torch.tensor([0, 1, -1, -1]),
            enable_locality=True,
            use_all2all_kernels=True,
        ),
        comm_cost_profile=str(profile_path),
    )
    # ep_size is 2 but the matrix is 4x4 -> tier fallback: continuous
    # tiers {local: 0, intra: 0.25, inter: 1.0} on a single node.
    torch.testing.assert_close(
        router.laser_comm_base_costs,
        torch.tensor([0.0, 0.0, 0.25, 0.25]),
    )


def test_continuous_profile_derives_relative_costs(tmp_path) -> None:
    import json

    from vllm.model_executor.layers.fused_moe.config import (
        load_comm_cost_profile,
    )

    profile_path = tmp_path / "continuous_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0},
                "metadata": {
                    "measured_us_per_mb": {
                        "local": 2.0,
                        "intra_node": 10.0,
                        "inter_node": 40.0,
                    }
                },
            }
        )
    )
    tiers = load_comm_cost_profile(str(profile_path), True)
    assert tiers == {"local": 0.0, "intra_node": 0.25, "inter_node": 1.0}
    # Ordinal loading of the same profile still returns the ordinal tiers.
    assert load_comm_cost_profile(str(profile_path)) == {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }

    bare_path = tmp_path / "no_metadata.json"
    bare_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tiers": {"local": 0.0, "intra_node": 1.0},
            }
        )
    )
    try:
        load_comm_cost_profile(str(bare_path), True)
        raise AssertionError("expected missing-metadata rejection")
    except ValueError:
        pass


def test_post_balance_only_flag() -> None:
    """post_balance_only is the one-flag spelling of "plain top-k, then
    balance": it implies single-launch routing (comm_cost_only) and
    post_balance, forces the candidate pool down to top_k (max_candidates ==
    m_choices == 1, clamped up to top_k per call), and drops any comm/EMA
    term that would reshape the assignment."""
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,  # unset: the flag decides everything
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
        laser_config_overrides={"post_balance_only": True},
    )
    assert router._laser_comm_cost_only is True  # single launch
    assert router._laser_post_balance is True
    assert router._laser_post_balance_only is True
    assert router._laser_minimize_fanout is False
    assert router._laser_post_balance_num_ranks == router.ep_size
    assert router._laser_max_candidates == 1  # -> plain top_k pool
    assert router._laser_m_choices == 1
    assert not router.laser_locality_enabled  # no comm term
    assert router._laser_comm_cost_continuous is False  # no EMA reordering
    assert router._laser_ema_enabled is False
    assert router.laser_expert_ep_ranks_i32.dtype == torch.int32
    torch.testing.assert_close(router.laser_comm_base_costs, torch.zeros(8))


def test_fanout_defaults_cover_comm_comm_only_and_post_balance() -> None:
    base = dict(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
    )
    legacy_comm = _DummyLaserRouter(enable_locality=True, **base)
    comm_only = _DummyLaserRouter(
        enable_locality=None,
        laser_config_overrides={"comm_cost_only": True},
        **base,
    )
    post_balance = _DummyLaserRouter(
        enable_locality=None,
        laser_config_overrides={
            "comm_cost_only": True,
            "post_balance": True,
        },
        **base,
    )

    assert legacy_comm._laser_minimize_fanout is True
    assert comm_only._laser_minimize_fanout is True
    assert post_balance._laser_minimize_fanout is True


def test_post_balance_only_can_not_enable_fanout() -> None:
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
        laser_config_overrides={
            "post_balance_only": True,
            "minimize_fanout": True,
        },
    )

    assert router._laser_post_balance_only is True
    assert router._laser_minimize_fanout is False
    assert router._laser_max_candidates == 1
    assert router._laser_m_choices == 1


def test_post_balance_logging_uses_redirected_cuda_result() -> None:
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
        all2all_backend="deepep_high_throughput",
        log_metrics=True,
        laser_config_overrides={"post_balance_only": True},
    )
    post_balance_flags: list[bool] = []

    def fake_cuda_op(*args):
        out_weights, out_ids, gating = args[0], args[1], args[3]
        post_balance_flags.append(bool(args[25]))
        assert args[35].numel() == router.ep_size + 1
        assert args[36].numel() >= gating.size(0) * router.global_num_experts
        assert args[37].numel() >= gating.size(0) * router.global_num_experts
        values, ids = torch.topk(gating, out_ids.size(1), dim=-1)
        out_weights.copy_(torch.softmax(gating, dim=-1).gather(1, ids))
        out_ids.copy_(ids.to(dtype=out_ids.dtype))
        out_ids[out_ids.size(0) // 2 :, 0] = 4
        out_weights[out_weights.size(0) // 2 :, 0] = values[:, 0].mean()

    router._laser_cuda_op = fake_cuda_op
    logits = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 4)
    _route(router, logits)

    assert post_balance_flags == [True]
    torch.testing.assert_close(
        router.laser_pre_balance_gpu_node_assignment_counts,
        torch.tensor([4.0, 0.0]),
    )
    torch.testing.assert_close(
        router.laser_gpu_node_assignment_counts,
        torch.tensor([2.0, 2.0]),
    )
    assert router.laser_post_balance_redirected_assignments.item() == 2.0


def test_post_balance_only_rejects_conflicts() -> None:
    """post_balance_only must reject settings that would reshape the
    assignment away from plain top-k."""
    base = dict(
        num_experts=8,
        expert_map=torch.tensor([0, 1, 2, 3, -1, -1, -1, -1]),
        use_all2all_kernels=True,
    )
    for overrides in (
        {"post_balance_only": True, "load_ema_weight": 1.0},
        {"post_balance_only": True, "comm_cost_continuous": True},
        {"post_balance_only": True, "load_ema_only": True},
        {
            "post_balance_only": True,
            "comm_cost_tiers": {"local": 0.0, "inter_node": 1.0},
        },
    ):
        try:
            _DummyLaserRouter(
                enable_locality=None,
                laser_config_overrides=overrides,
                **base,
            )
            raise AssertionError(f"expected rejection for {overrides}")
        except ValueError:
            pass

    # An explicit enable_locality: true also conflicts (it asks for a comm
    # term this mode does not have).
    try:
        _DummyLaserRouter(
            enable_locality=True,
            laser_config_overrides={"post_balance_only": True},
            **base,
        )
        raise AssertionError("expected enable_locality conflict rejection")
    except ValueError:
        pass


def test_comm_tail_only_expands_to_the_full_variant() -> None:
    """comm_tail_only stands for the whole LASER comm-tail variant.

    It must imply the comm-only launch, locality, and the stratified pool, and
    resolve the frozen depth as a FRACTION of top_k -- a fixed count guards
    4 of DeepSeek's 6 slots but only 4 of Qwen's 8.
    """
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_tail_only = True
    router.laser_config.t_fix = 0.05
    router.ep_size = 4
    router.ep_rank = 0
    # The plan guard now fails loudly when pool rules are configured without
    # a loaded CUDA op (the fallback would silently drop them). This test
    # exercises config expansion only, so satisfy the guard with the real op.
    router.cuda_kernel = ops.laser_routing
    router._laser_rebuild_routing_plan()

    assert router._laser_comm_cost_only is True
    assert router._laser_stratified_pool is True
    assert router._laser_locality_requested() is True
    # 0.75 * top_k, and never all of top_k.
    assert router._laser_resolved_freeze_slots(6) == 4
    assert router._laser_resolved_freeze_slots(8) == 6
    assert router._laser_resolved_freeze_slots(2) == 1

    # An explicit depth wins over the fraction.
    router.laser_config.freeze_top_slots = 3
    router._laser_rebuild_routing_plan()
    assert router._laser_resolved_freeze_slots(8) == 3


def test_comm_tail_only_rejects_conflicting_modes() -> None:
    for field, value in (
        ("post_balance_only", True),
        ("load_ema_only", True),
        ("enable_locality", False),
    ):
        kwargs = {"comm_tail_only": True, field: value}
        with pytest.raises(ValueError, match="comm_tail_only"):
            LaserConfig(**kwargs)


def test_multi_node_defaults_to_hierarchical_tiers() -> None:
    """Comm-aware routing goes node-aware by default on multiple nodes.

    Crossing a node boundary is the expensive hop; charging it the same as any
    remote rank leaves most of the available reduction unclaimed.
    """
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    assert router.laser_config.comm_cost_tiers is None
    router.ep_size = 4
    router.ep_rank = 0
    router._laser_rank_node_ids_cache = [0, 0, 1, 1]
    router._laser_rebuild_routing_plan()
    router._refresh_laser_locality_state()

    assert router._laser_comm_tiers == {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
    )


def test_single_node_silently_keeps_binary_costs() -> None:
    """One node must stay on the exact old path, not a degenerate tier table.

    With a single node `inter_node` can never apply, so tiers would collapse to
    the binary cost anyway; returning None keeps the penalty-scale branch and
    the node-id lookup untouched.
    """
    router = _DummyLaserRouter(
        num_experts=4,
        expert_map=torch.tensor([0, 1, -1, -1]),
        enable_locality=True,
        use_all2all_kernels=True,
    )
    router.ep_size = 2
    router.ep_rank = 0
    router._laser_rank_node_ids_cache = [0, 0]
    router._laser_rebuild_routing_plan()
    router._refresh_laser_locality_state()

    assert router._laser_comm_tiers is None
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
    )


def test_comm_tail_only_is_node_aware_by_default() -> None:
    router = _DummyLaserRouter(
        num_experts=8,
        expert_map=torch.tensor([0, 1, -1, -1, -1, -1, -1, -1]),
        enable_locality=None,
        use_all2all_kernels=True,
    )
    router.laser_config.comm_tail_only = True
    router.laser_config.t_fix = 0.05
    router.ep_size = 4
    router.ep_rank = 0
    router._laser_rank_node_ids_cache = [0, 0, 1, 1]
    # See test_comm_tail_only_expands_to_the_full_variant: the plan guard
    # requires a loaded CUDA op whenever pool rules are on.
    router.cuda_kernel = ops.laser_routing
    router._laser_rebuild_routing_plan()
    router._refresh_laser_locality_state()

    assert router._laser_comm_tiers == {
        "local": 0.0,
        "intra_node": 1.0,
        "inter_node": 2.0,
    }
    # comm-tail implies locality even with enable_locality unset.
    torch.testing.assert_close(
        router.laser_locality_costs,
        torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
    )
