# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router-level tests for locality-aware LASER scoring."""

from unittest.mock import patch

import torch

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
    ):
        torch.nn.Module.__init__(self)
        self.global_num_experts = num_experts
        self.tp_size = 1
        self.dp_size = 2 if use_all2all_kernels else 1
        self.dp_rank = dp_rank
        self.pcp_size = 1
        self.ep_size = self.dp_size if use_all2all_kernels else 1
        self.ep_rank = dp_rank if use_all2all_kernels else 0
        self.is_sequence_parallel = False
        self.expert_placement_strategy = "linear"
        self.moe_config = _MoEConfig(
            use_all2all_kernels,
            "allgather_reducescatter" if use_all2all_kernels else None,
        )
        self.laser_config = LaserConfig(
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
