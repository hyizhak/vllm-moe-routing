# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from enum import Enum
from functools import partial
import os
from typing import Any, Literal, cast, get_args, overload

import torch
import torch.nn.functional as F
from torch.nn.parameter import UninitializedParameter

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.parallel import ExpertPlacementStrategy
from vllm.distributed import (
    get_dp_group,
    get_ep_group,
    get_pcp_group,
    get_tp_group,
    get_tensor_model_parallel_world_size,
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    RoutingMethodType,
    LaserConfig,
    LaserMode,
    LASER_COMM_TIER_SEPARATION,
    LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS,
    load_comm_cost_pair_matrix,
    load_comm_cost_profile,
    normalize_comm_cost_tiers,
)
from vllm.model_executor.layers.fused_moe.fused_moe import zero_experts_compute_triton
from vllm.model_executor.layers.fused_moe.laser_score_capture import (
    maybe_capture_router_logits,
)
from vllm.model_executor.layers.fused_moe.laser_stats_logger import (
    maybe_init_laser_stats_logger,
)
from vllm.model_executor.layers.fused_moe.laser_tuner import (
    get_laser_tuner,
    maybe_init_laser_tuner,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEPermuteExpertsUnpermute,
    FusedMoEPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.phase_annotator import (
    get_moe_nsys_annotator,
)

# Shared no-op context for the profiling-disabled hot path (stateless, safe to
# reuse across call sites).
_MOE_NULL_CTX = nullcontext()
from vllm.model_executor.layers.fused_moe.rocm_aiter_fused_moe import (
    init_aiter_topK_meta_data,
)
from vllm.model_executor.layers.fused_moe.routing_simulator import RoutingSimulator
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    is_flashinfer_supporting_global_sf,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import (
    aux_stream,
    current_stream,
    direct_register_custom_op,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if current_platform.is_cuda_alike():
    from .fused_moe import eplb_map_to_physical_and_record, fused_experts
else:
    fused_experts = None  # type: ignore
    FusedMoEPermuteExpertsUnpermute = object  # type: ignore
    FusedMoEPrepareAndFinalize = object  # type: ignore

    def _eplb_map_to_physical_and_record(
        topk_ids: torch.Tensor,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        expert_map: torch.Tensor | None = None,
        ep_rank: int | None = None,
    ) -> torch.Tensor:
        # CPU fallback: no EPLB so just return as is
        return topk_ids

    eplb_map_to_physical_and_record = _eplb_map_to_physical_and_record
from vllm.model_executor.layers.fused_moe.fused_moe import grouped_topk
from vllm.model_executor.layers.fused_moe.rocm_aiter_fused_moe import (  # noqa: E501
    rocm_aiter_grouped_topk,
)

if current_platform.is_tpu():
    from .moe_pallas import fused_moe as fused_moe_pallas
else:
    fused_moe_pallas = None  # type: ignore

from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
    FusedMoEModularMethod,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)

logger = init_logger(__name__)


# LASER routing state that the CUDA kernel reads through raw pointers baked
# into captured CUDA graphs. A refresh may rewrite their CONTENTS in place at
# any time (that is how EPLB rearrangement and the online tuner reach a
# captured graph), but the tensor objects themselves must outlive capture.
_LASER_GRAPH_POINTER_BUFFERS = (
    "laser_locality_costs",
    "laser_locality_costs_base",
    "laser_expert_locality_ranks",
    "laser_expert_ep_ranks",
    "laser_expert_ep_ranks_i32",
    "laser_comm_base_costs",
    "laser_comm_base_costs_base",
    "laser_load_ema",
    "laser_ema_weight",
    "laser_ema_decay",
    "laser_post_balance_capacity",
)


def _laser_pb_virtual_ranks() -> int:
    """Virtual EP-rank count for the post-balance stage (0/1 = off).

    Set VLLM_LASER_PB_VIRTUAL_RANKS=8 to make post-balancing reason about an
    8-rank expert partition while the engine physically runs whatever ep_size
    it has. Only the post-balance capacity rule and its expert->rank map are
    affected; dispatch, locality costs and remote-fraction are untouched.

    Exists because post_balance sheds load from ranks above
    capacity_factor * mean_rank_load, and at EP=2 rank load is nearly balanced
    (measured 1.03-1.15 vs a 1.1 factor) since each rank aggregates 32-64
    experts. The rule therefore almost never fires and pb-only measures as a
    no-op. Splitting the same recorded routing across more ranks reproduces the
    load skew of a larger deployment on a 2-GPU box.
    """
    try:
        return int(envs.VLLM_LASER_PB_VIRTUAL_RANKS)
    except ValueError:
        return 0


class FusedMoeWeightScaleSupported(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"


def determine_expert_map(
    ep_size: int,
    ep_rank: int,
    global_num_experts: int,
    expert_placement_strategy: ExpertPlacementStrategy = "linear",
    num_fused_shared_experts: int = 0,
    return_expert_mask: bool = False,
) -> tuple[int, torch.Tensor | None, torch.Tensor | None]:
    """
    Calculates how many experts should be assigned to each rank for EP and
    creates a mapping from global to local expert index. Experts are
    distributed evenly across ranks. Any remaining are assigned to the
    last rank.

    Args:
        ep_size: The size of the expert parallel group
        ep_rank: The rank of the current process in the expert parallel
            group
        global_num_experts: The total number of experts in the model.
        expert_placement_strategy: The expert placement strategy.

    Returns:
        tuple[int, Optional[torch.Tensor]]: A tuple containing:
            - local_num_experts (int): The number of experts assigned
                to the current rank.
            - expert_map (Optional[torch.Tensor]): A tensor of shape
                (global_num_experts,) mapping from global to local index.
                Contains -1 for experts not assigned to the current rank.
                Returns None if ep_size is 1.
            - expert_mask (Optional[torch.Tensor]): A tensor of shape
                (global_num_experts + num_fused_shared_experts + 1,)
                containing 1 for experts assigned to the current rank
                and 0 for sentinel.
                Returns None if ep_size is 1.
                Used only when AITER MOE is enabled.
    """
    assert ep_size > 0
    if ep_size == 1:
        return (global_num_experts, None, None)

    # Distribute experts as evenly as possible to each rank.
    base_experts = global_num_experts // ep_size
    remainder = global_num_experts % ep_size
    local_num_experts = base_experts + 1 if ep_rank < remainder else base_experts

    # Create a tensor of size num_experts filled with -1
    expert_map = torch.full((global_num_experts,), -1, dtype=torch.int32)
    # Create an expert map for the local experts
    if expert_placement_strategy == "linear":
        start_idx = ep_rank * base_experts + min(ep_rank, remainder)
        expert_map[start_idx : start_idx + local_num_experts] = torch.arange(
            0, local_num_experts, dtype=torch.int32
        )
    elif expert_placement_strategy == "round_robin":
        local_log_experts = torch.arange(
            ep_rank, global_num_experts, ep_size, dtype=torch.int32
        )

        expert_map[local_log_experts] = torch.arange(
            0, local_num_experts, dtype=torch.int32
        )
    else:
        raise ValueError(
            "Unsupported expert placement strategy "
            f"'{expert_placement_strategy}', expected one of "
            f"{get_args(ExpertPlacementStrategy)}"
        )

    expert_mask = None
    if return_expert_mask:
        expert_mask = torch.ones(
            (global_num_experts + num_fused_shared_experts + 1,), dtype=torch.int32
        )
        expert_mask[-1] = 0
        expert_mask[:global_num_experts] = expert_map > -1
        expert_map = torch.cat(
            (
                expert_map,
                torch.tensor(
                    [local_num_experts + i for i in range(num_fused_shared_experts)],
                    dtype=torch.int32,
                ),
            ),
            dim=0,
        )

    return (local_num_experts, expert_map, expert_mask)


def determine_expert_placement_strategy(
    expert_placement_strategy: ExpertPlacementStrategy,
    moe_parallel_config: FusedMoEParallelConfig,
    num_expert_group: int | None,
    num_redundant_experts: int,
    enable_eplb: bool,
) -> ExpertPlacementStrategy:
    if expert_placement_strategy == "round_robin":
        round_robin_supported = (
            (num_expert_group is not None and num_expert_group > 1)
            and num_redundant_experts == 0
            and not enable_eplb
        )

        if not round_robin_supported:
            logger.warning(
                "Round-robin expert placement is only supported for "
                "models with multiple expert groups and no redundant "
                "experts. Falling back to linear expert placement."
            )
            return "linear"
        if (
            moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.use_deepep_ll_kernels
        ):
            logger.warning(
                "Round-robin expert placement currently only supports "
                "the DeepEP low-latency backend, but '%s' was configured. "
                "Falling back to linear expert placement.",
                moe_parallel_config.all2all_backend,
            )
            return "linear"

    return expert_placement_strategy


def get_compressed_expert_map(expert_map: torch.Tensor) -> str:
    """
    Compresses the expert map by removing any -1 entries.

    Args:
        expert_map (torch.Tensor): A tensor of shape (global_num_experts,)
            mapping from global to local index. Contains -1 for experts not
            assigned to the current rank.

    Returns:
        str: A string mapping from local to global index.
            Using str to support hashing for logging once only.
    """
    global_indices = torch.where(expert_map != -1)[0]
    local_indices = expert_map[global_indices]
    return ", ".join(
        f"{local_index.item()}->{global_index.item()}"
        for local_index, global_index in zip(local_indices, global_indices)
    )


def maybe_roundup_hidden_size(
    hidden_size: int,
    act_dtype: torch.dtype,
    quant_config: QuantizationConfig | None,
    moe_parallel_config: FusedMoEParallelConfig,
    is_lora_enabled: bool,
) -> int:
    """
    Given layer hidden size and MoE configurations, round up hidden_size
    if necessary.

    Args:
        hidden_size: Layer hidden-size
        act_dtype: Data type of the layer activations.
        quant_config: Fused MoE quantization configuration.
        moe_parallel_config: Fused MoE parallelization strategy configuration.
        is_lora_enabled: True if the engine is enabled with LoRA. This
            is used in the case of mxfp4 quantization in selecting the
            MxFP4Backend.

    Return:
        Rounded up hidden_size if rounding up is required based on the configs.
        Original hidden size otherwise.
    """
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        maybe_roundup_layer_hidden_size,
    )

    hidden_size = maybe_roundup_layer_hidden_size(
        hidden_size, act_dtype, moe_parallel_config
    )

    # we are padding globally so EP buffer allocation works
    if quant_config and quant_config.get_name() == "mxfp4":
        from vllm.model_executor.layers.quantization.mxfp4 import (
            Mxfp4Backend,
            get_mxfp4_backend,
        )

        current_mxfp4_backend = get_mxfp4_backend(is_lora_enabled)
        if (
            current_mxfp4_backend == Mxfp4Backend.SM90_FI_MXFP4_BF16
            or current_mxfp4_backend == Mxfp4Backend.SM100_FI_MXFP4_MXFP8_CUTLASS
        ):
            hidden_size = round_up(hidden_size, 128)
        elif (
            current_platform.is_rocm()
            or current_mxfp4_backend == Mxfp4Backend.SM100_FI_MXFP4_MXFP8_TRTLLM
            or current_mxfp4_backend == Mxfp4Backend.SM100_FI_MXFP4_BF16
        ):
            hidden_size = round_up(hidden_size, 256)

    return hidden_size


@CustomOp.register("fused_moe")
class FusedMoE(CustomOp):
    """FusedMoE layer for MoE models.

    This layer contains both MergedColumnParallel weights (gate_up_proj /
    w13) and RowParallelLinear weights (down_proj/ w2).

    Note: Mixtral uses w1, w2, and w3 for gate, up, and down_proj. We
    copy that naming convention here and handle any remapping in the
    load_weights function in each model implementation.

    Args:
        num_experts: Number of experts in the model
        top_k: Number of experts selected for each token
        hidden_size: Input hidden state size of the transformer
        intermediate_size: Intermediate size of the experts
        params_dtype: Data type for the parameters.
        reduce_results: Whether to all_reduce on the output of the layer
        renormalize: Whether to renormalize the logits in the fused_moe kernel
        quant_config: Quantization configure.
        enable_eplb: Whether to enable expert parallelism load balancer.
    """

    def __init__(
        self,
        num_experts: int,  # Global number of experts
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype: torch.dtype | None = None,
        reduce_results: bool = False,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        quant_config: QuantizationConfig | None = None,
        tp_size: int | None = None,
        ep_size: int | None = None,
        dp_size: int | None = None,
        pcp_size: int | None = None,
        prefix: str = "",
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
        is_act_and_mul: bool = True,
        enable_eplb: bool = False,
        num_redundant_experts: int = 0,
        has_bias: bool = False,
        is_sequence_parallel=False,
        zero_expert_num: int | None = 0,
        zero_expert_type: str | None = None,
        expert_mapping: list[tuple[str, str, int, str]] | None = None,
        n_shared_experts: int | None = None,
        routing_method_type: int | None = None,
    ):
        super().__init__()

        # LASER routing can update graph-captured routing state (working
        # loads, load EMA), and graph replay must preserve ordering against
        # the aux stream — that is why LASER historically disabled the
        # shared-experts stream outright. A pure comm-only arm mutates no
        # cross-step routing state, so when CUDA graphs are also explicitly
        # off (DeepEP HT + DP>1 forces mode NONE) the disable only costs
        # shared/routed overlap; keep it only where the original race can
        # exist. Any doubt (unknown mode, load/EMA arms) keeps the disable.
        disable_shared_experts_stream_for_layer = getattr(
            self, "disable_shared_experts_stream", False
        )
        uses_laser_routing = getattr(self, "uses_laser_routing", False)
        laser_needs_main_stream = uses_laser_routing
        laser_cfg = getattr(self, "laser_config", None)
        if uses_laser_routing and laser_cfg is not None:
            try:
                cudagraph_mode = getattr(
                    get_current_vllm_config().compilation_config,
                    "cudagraph_mode",
                    None,
                )
                graphs_off = (
                    cudagraph_mode is not None
                    and getattr(
                        cudagraph_mode, "name", str(cudagraph_mode)
                    ) == "NONE"
                )
            except Exception:
                graphs_off = False
            comm_only_static = bool(
                getattr(laser_cfg, "comm_cost_only", False)
                or getattr(laser_cfg, "comm_tail_only", False)
                or getattr(laser_cfg, "post_balance_only", False)
            )
            mutates_cross_step_state = (
                not comm_only_static
                or float(getattr(laser_cfg, "load_ema_weight", 0.0) or 0.0)
                > 0.0
                or bool(getattr(laser_cfg, "load_ema_only", False))
            )
            laser_needs_main_stream = (
                mutates_cross_step_state or not graphs_off
            )
        disable_shared_experts_stream = (
            envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
            or disable_shared_experts_stream_for_layer
            or laser_needs_main_stream
        )
        if disable_shared_experts_stream:
            if uses_laser_routing:
                logger.info_once(
                    "Disabling MoE shared_experts cuda stream for LASER routing"
                )
            elif disable_shared_experts_stream_for_layer:
                logger.info_once(
                    "Disabling MoE shared_experts cuda stream for this layer"
                )
            else:
                logger.info_once("Disabling MoE shared_experts cuda stream")
            self.shared_experts_stream = None
        else:
            # TODO(rob): enable shared expert overlap with non-cuda-alike.
            # aux_stream() returns None on non-cuda-alike platforms.
            self.shared_experts_stream = aux_stream()
            if self.shared_experts_stream is not None:
                logger.info_once("Enabled separate cuda stream for MoE shared_experts")

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype

        vllm_config = get_current_vllm_config()
        self.vllm_config = vllm_config

        # FIXME (varun): We should have a better way of inferring the activation
        # datatype. This works for now as the tensor datatype entering the MoE
        # operation is typically unquantized (i.e. float16/bfloat16).
        if vllm_config.model_config is not None:
            moe_in_dtype = vllm_config.model_config.dtype
        else:
            # TODO (bnell): This is a hack to get test_mixtral_moe to work
            # since model_config is not set in the pytest test.
            moe_in_dtype = params_dtype

        tp_size_ = (
            tp_size if tp_size is not None else get_tensor_model_parallel_world_size()
        )
        dp_size_ = dp_size if dp_size is not None else get_dp_group().world_size
        pcp_size_ = pcp_size if pcp_size is not None else get_pcp_group().world_size

        self.is_sequence_parallel = is_sequence_parallel
        self.sp_size = tp_size_ if is_sequence_parallel else 1

        self.moe_parallel_config: FusedMoEParallelConfig = FusedMoEParallelConfig.make(
            tp_size_=tp_size_,
            pcp_size_=pcp_size_,
            dp_size_=dp_size_,
            vllm_parallel_config=vllm_config.parallel_config,
        )

        self.global_num_experts = num_experts + num_redundant_experts
        self.logical_num_experts = num_experts
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = zero_expert_type

        # Expert mapping used in self.load_weights
        self.expert_mapping = expert_mapping

        # Round up hidden size if needed.
        hidden_size = maybe_roundup_hidden_size(
            hidden_size,
            moe_in_dtype,
            quant_config,
            self.moe_parallel_config,
            is_lora_enabled=self.vllm_config.lora_config is not None,
        )

        # For smuggling this layer into the fused moe custom op
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError("Duplicate layer name: {}".format(prefix))
        compilation_config.static_forward_context[prefix] = self
        self.layer_name = prefix

        self.enable_eplb = enable_eplb
        self.expert_load_view: torch.Tensor | None = None
        self.logical_to_physical_map: torch.Tensor | None = None
        self.logical_replica_count: torch.Tensor | None = None
        self.expert_placement_strategy: ExpertPlacementStrategy = (
            vllm_config.parallel_config.expert_placement_strategy
        )

        # ROCm aiter shared experts fusion
        self.rocm_aiter_fmoe_enabled = rocm_aiter_ops.is_fused_moe_enabled()
        self.aiter_fmoe_shared_expert_enabled = (
            rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
        )

        self.num_fused_shared_experts = (
            n_shared_experts
            if n_shared_experts is not None and self.aiter_fmoe_shared_expert_enabled
            else 0
        )
        if (
            not self.aiter_fmoe_shared_expert_enabled
            and self.num_fused_shared_experts != 0
        ):
            raise ValueError(
                "n_shared_experts is only supported on ROCm aiter when "
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is enabled"
            )

        # Determine expert maps
        if self.use_ep:
            if self.enable_eplb:
                assert self.global_num_experts % self.ep_size == 0, (
                    "EPLB currently only supports even distribution of "
                    "experts across ranks."
                )
            else:
                assert num_redundant_experts == 0, (
                    "Redundant experts are only supported with EPLB."
                )

            self.expert_placement_strategy = determine_expert_placement_strategy(
                expert_placement_strategy=self.expert_placement_strategy,
                moe_parallel_config=self.moe_parallel_config,
                num_expert_group=num_expert_group,
                num_redundant_experts=num_redundant_experts,
                enable_eplb=self.enable_eplb,
            )

            self.expert_map: torch.Tensor | None
            local_num_experts, expert_map, expert_mask = determine_expert_map(
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                global_num_experts=self.global_num_experts,
                expert_placement_strategy=self.expert_placement_strategy,
                num_fused_shared_experts=self.num_fused_shared_experts,
                return_expert_mask=self.rocm_aiter_fmoe_enabled,
            )
            self.local_num_experts = local_num_experts
            self.register_buffer("expert_map", expert_map)
            self.register_buffer("expert_mask", expert_mask)
            self._maybe_init_expert_routing_tables()
            logger.info_once(
                "[EP Rank %s/%s] Expert parallelism is enabled. Expert "
                "placement strategy: %s. Local/global"
                " number of experts: %s/%s. Experts local to global index map:"
                " %s.",
                self.ep_rank,
                self.ep_size,
                self.expert_placement_strategy,
                self.local_num_experts,
                self.global_num_experts,
                get_compressed_expert_map(self.expert_map),
            )
        else:
            self.local_num_experts, self.expert_map, self.expert_mask = (
                self.global_num_experts,
                None,
                None,
            )

        self.top_k = top_k

        self._init_aiter_shared_experts_topK_buffer(
            vllm_config=vllm_config, dp_size=dp_size_
        )

        assert intermediate_size % self.tp_size == 0
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size // self.tp_size
        self.reduce_results = reduce_results
        self.renormalize = renormalize
        self.use_grouped_topk = use_grouped_topk
        if self.use_grouped_topk:
            assert num_expert_group is not None and topk_group is not None
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.custom_routing_function = custom_routing_function
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.e_score_correction_bias = e_score_correction_bias
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.activation = activation

        if self.scoring_func != "softmax" and not self.use_grouped_topk:
            raise ValueError(
                "Only softmax scoring function is supported for non-grouped topk."
            )

        # ToDo: Better logic to determine the routing method type
        if routing_method_type is not None:
            self.routing_method_type = routing_method_type
        else:
            if scoring_func == "sigmoid":
                if self.use_grouped_topk:
                    self.routing_method_type = RoutingMethodType.DeepSeekV3
                elif self.top_k == 1:
                    self.routing_method_type = RoutingMethodType.Llama4
            elif self.scoring_func == "softmax":
                self.routing_method_type = (
                    RoutingMethodType.Renormalize
                    if not self.renormalize
                    else RoutingMethodType.RenormalizeNaive
                )
            else:
                self.routing_method_type = RoutingMethodType.TopK

        self.moe_config: FusedMoEConfig = FusedMoEConfig(
            num_experts=self.global_num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden_size,
            num_local_experts=self.local_num_experts,
            moe_parallel_config=self.moe_parallel_config,
            in_dtype=moe_in_dtype,
            max_num_tokens=envs.VLLM_MOE_DP_CHUNK_SIZE,
            has_bias=has_bias,
            is_act_and_mul=is_act_and_mul,
            is_lora_enabled=vllm_config.lora_config is not None,
        )
        self.moe_config_use_flashinfer_cutlass_kernels = (
            self.moe_config.use_flashinfer_cutlass_kernels
        )

        self.quant_config = quant_config

        def _get_quant_method() -> FusedMoEMethodBase:
            """
            Helper method to ensure self.quant_method is never None and
            of the proper type.
            """
            quant_method = None
            if self.quant_config is not None:
                quant_method = self.quant_config.get_quant_method(self, prefix)
            if quant_method is None:
                quant_method = UnquantizedFusedMoEMethod(self.moe_config)
            assert isinstance(quant_method, FusedMoEMethodBase)
            return quant_method

        # Note: get_quant_method will look at the layer's local_num_experts
        # for heuristic purposes, so it must be initialized first.
        self.quant_method: FusedMoEMethodBase = _get_quant_method()

        if not self.moe_config.is_act_and_mul:
            # Avoid circular import
            from vllm.model_executor.layers.quantization.modelopt import (
                ModelOptFp8MoEMethod,
            )

            if not isinstance(
                self.quant_method, (UnquantizedFusedMoEMethod, ModelOptFp8MoEMethod)
            ):
                raise NotImplementedError(
                    "is_act_and_mul=False is supported only for unquantized "
                    "and ModelOpt FP8 moe for now"
                )
            if not current_platform.is_cuda():
                raise NotImplementedError(
                    "is_act_and_mul=False is supported only for CUDA for now"
                )

        if self.enable_eplb and not self.quant_method.supports_eplb:
            # TODO: Add support for additional quantization methods.
            # The implementation for other quantization methods does not
            # contain essential differences, but the current quant API
            # design causes duplicated work when extending to new
            # quantization methods, so I'm leaving it for now.
            # If you plan to add support for more quantization methods,
            # please refer to the implementation in `Fp8MoEMethod`.
            raise NotImplementedError(
                f"EPLB is not supported {self.quant_method.__class__.__name__}. "
                "EPLB is only supported for FP8 quantization for now."
            )

        moe_quant_params = {
            "num_experts": self.local_num_experts,
            "hidden_size": hidden_size,
            "intermediate_size_per_partition": self.intermediate_size_per_partition,
            "params_dtype": params_dtype,
            "weight_loader": self.weight_loader,
            "global_num_experts": self.global_num_experts,
        }
        # need full intermediate size pre-sharding for WNA16 act order
        if self.quant_method.__class__.__name__ in (
            "GPTQMarlinMoEMethod",
            "CompressedTensorsWNA16MarlinMoEMethod",
            "CompressedTensorsWNA16MoEMethod",
        ):
            moe_quant_params["intermediate_size_full"] = intermediate_size

        self.quant_method.create_weights(layer=self, **moe_quant_params)

        # Chunked all2all staging tensor
        self.batched_hidden_states: torch.Tensor | None = None
        self.batched_router_logits: torch.Tensor | None = None

    # Note: maybe_init_modular_kernel should only be called by
    # prepare_communication_buffer_for_model.
    # This is called after all weight loading and post-processing, so it
    # should be safe to swap out the quant_method.
    def maybe_init_modular_kernel(self) -> None:
        self.ensure_moe_quant_config_init()
        # routing_tables only needed for round-robin expert placement with
        # DeepEP all2all backend.
        routing_tables = self._maybe_init_expert_routing_tables()
        prepare_finalize = self.quant_method.maybe_make_prepare_finalize(
            routing_tables=routing_tables
        )
        if prepare_finalize is not None:
            logger.debug(
                "%s for %s(%s)", prepare_finalize.__class__.__name__, self, id(self)
            )
            self.quant_method = FusedMoEModularMethod.make(
                self, self.quant_method, prepare_finalize, self.shared_experts
            )

    @property
    def shared_experts(self) -> torch.nn.Module | None:
        return None

    @property
    def gate(self) -> torch.nn.Module | None:
        return None

    @property
    def tp_size(self):
        return self.moe_parallel_config.tp_size

    @property
    def dp_size(self):
        return self.moe_parallel_config.dp_size

    @property
    def pcp_size(self):
        return self.moe_parallel_config.pcp_size

    @property
    def ep_size(self):
        return self.moe_parallel_config.ep_size

    @property
    def tp_rank(self):
        return self.moe_parallel_config.tp_rank

    @property
    def dp_rank(self):
        return self.moe_parallel_config.dp_rank

    @property
    def pcp_rank(self):
        return self.moe_parallel_config.pcp_rank

    @property
    def ep_rank(self):
        return self.moe_parallel_config.ep_rank

    @property
    def use_ep(self):
        return self.moe_parallel_config.use_ep

    @property
    def use_pplx_kernels(self):
        return self.moe_parallel_config.use_pplx_kernels

    @property
    def use_deepep_ht_kernels(self):
        return self.moe_parallel_config.use_deepep_ht_kernels

    @property
    def use_deepep_ll_kernels(self):
        return self.moe_parallel_config.use_deepep_ll_kernels

    @property
    def use_flashinfer_cutlass_kernels(self):
        return (
            self.moe_quant_config is not None
            and self.moe_quant_config.quant_dtype == "nvfp4"
            and self.moe_config_use_flashinfer_cutlass_kernels
        )

    @property
    def use_marlin_kernels(self):
        return getattr(self.quant_method, "use_marlin", False)

    @property
    def use_dp_chunking(self) -> bool:
        return (
            self.moe_parallel_config.use_pplx_kernels
            or self.moe_parallel_config.use_deepep_ll_kernels
            or (self.dp_size > 1 and self.use_flashinfer_cutlass_kernels)
        )

    @property
    def is_internal_router(self) -> bool:
        # By default, router/gate is called before FusedMoE forward pass
        return False

    def _maybe_init_expert_routing_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        # Currently routing_tables only needed for round-robin expert placement
        # with DeepEP-ll all2all backend.
        if (
            self.expert_placement_strategy != "round_robin"
            or not self.use_deepep_ll_kernels
        ):
            return None

        if hasattr(self, "expert_global_to_physical"):
            return cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                (
                    self.expert_global_to_physical,
                    self.expert_physical_to_global,
                    self.expert_local_to_global,
                ),
            )

        if self.expert_map is None:
            return None

        routing_tables = self.ensure_round_robin_expert_routing_tables(
            global_num_experts=self.global_num_experts,
            ep_size=self.ep_size,
            ep_rank=self.ep_rank,
            local_num_experts=self.local_num_experts,
            device=self.expert_map.device,
        )

        global_to_physical, physical_to_global, local_global = routing_tables
        self.register_buffer("expert_global_to_physical", global_to_physical)
        self.register_buffer("expert_physical_to_global", physical_to_global)
        self.register_buffer("expert_local_to_global", local_global)

        return routing_tables

    @staticmethod
    def ensure_round_robin_expert_routing_tables(
        global_num_experts: int,
        ep_size: int,
        ep_rank: int,
        local_num_experts: int,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device_kwargs = {"device": device} if device is not None else {}
        global_indices = torch.arange(
            global_num_experts, dtype=torch.long, **device_kwargs
        )
        owner = torch.remainder(global_indices, ep_size)
        local_index = torch.div(global_indices, ep_size, rounding_mode="floor")
        base = global_num_experts // ep_size
        remainder = global_num_experts % ep_size
        physical_offset = owner * base
        if remainder > 0:
            remainder_tensor = torch.tensor(
                remainder, dtype=torch.long, **device_kwargs
            )
            physical_offset = physical_offset + torch.minimum(owner, remainder_tensor)

        global_to_physical = physical_offset + local_index
        physical_to_global = torch.empty_like(global_to_physical)
        physical_to_global[global_to_physical] = global_indices

        local_global = torch.arange(
            ep_rank,
            global_num_experts,
            ep_size,
            dtype=torch.long,
            **device_kwargs,
        )
        if local_global.numel() != local_num_experts:
            local_global = local_global[:local_num_experts]

        return (global_to_physical, physical_to_global, local_global)

    def update_expert_map(self):
        # ep_size and ep_rank should already be updated
        assert self.expert_map is not None
        with self.expert_map.device:
            local_num_experts, expert_map, expert_mask = determine_expert_map(
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                global_num_experts=self.global_num_experts,
                expert_placement_strategy=self.expert_placement_strategy,
                num_fused_shared_experts=self.num_fused_shared_experts,
                return_expert_mask=self.rocm_aiter_fmoe_enabled,
            )
            self.local_num_experts = local_num_experts
            self.register_buffer("expert_map", expert_map)
            self.register_buffer("expert_mask", expert_mask)
            self._maybe_init_expert_routing_tables()
            if self.aiter_fmoe_shared_expert_enabled:
                self._init_aiter_shared_experts_topK_buffer(
                    vllm_config=get_current_vllm_config(),
                    dp_size=get_dp_group().world_size,
                )

    def _maybe_setup_shared_experts_stream(
        self,
        hidden_states: torch.Tensor,
        has_separate_shared_experts: bool,
        use_chunked_impl: bool,
    ) -> tuple[bool, torch.Tensor | None]:
        use_shared_experts_stream = (
            has_separate_shared_experts
            and not use_chunked_impl
            and self.shared_experts_stream is not None
            and (
                hidden_states.shape[0]
                <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            )
        )

        hidden_states_clone: torch.Tensor | None = None
        if use_shared_experts_stream:
            assert self.shared_experts_stream is not None

            # Clone BEFORE switching streams to avoid race condition
            # where routed_expert kernel may mutate hidden_states.
            hidden_states_clone = hidden_states.clone()

            # Record that the clone will be used by shared_experts_stream
            # to avoid gc issue from deallocation of hidden_states_clone
            # For more details: https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html # noqa: E501
            # NOTE: We dont need shared_output.record_stream(current_stream())
            # because we synch the streams before using shared_output.
            hidden_states_clone.record_stream(self.shared_experts_stream)

            # Mark sync start point for the separate shared experts
            # stream here since we want to run in parallel with the
            # router/gate (next op below)
            assert self.shared_experts_stream is not None
            self.shared_experts_stream.wait_stream(current_stream())

        return use_shared_experts_stream, hidden_states_clone

    def _load_per_tensor_weight_scale(
        self,
        shard_id: str,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ):
        param_data = param.data
        # for per tensor weight quantization
        if shard_id in ("w1", "w3"):
            # We have to keep the weight scales of w1 and w3 because
            # we need to re-quantize w1/w3 weights after weight loading.
            idx = 0 if shard_id == "w1" else 1
            param_data[expert_id][idx] = loaded_weight
        # If we are in the row parallel case (down_proj)
        elif shard_id == "w2":
            param_data[expert_id] = loaded_weight

    def _load_combined_w13_weight_scale(
        self,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        param: torch.Tensor,
        tp_rank: int,
    ):
        """
        Load w13 weight scales assuming that w1 weight scales and w3 weight
        scales are stored in the same loaded_weight tensor.
        """
        shard_size = param.shape[shard_dim]
        loaded_weight = loaded_weight.narrow(
            shard_dim, shard_size * tp_rank, shard_size
        )
        param.copy_(loaded_weight)

    def _load_model_weight_or_group_weight_scale(
        self,
        shard_dim: int,
        expert_data: torch.Tensor,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full_w2: bool = False,
    ):
        """
        Load grouped weight scales for group quantization or model weights
            :param shard_dim: dimension to shard
            :param expert_data: parameter for a particular expert
            :param shard_id: either w1, w2, or w3
            :param loaded_weight: checkpoint weight to load into the param
            :param tp_rank: tensor parallel rank
            :param load_full_w2: whether or not the w2 loaded should be sharded.
        """
        if shard_id == "w2":
            # In the case where we have actorder/g_idx, we do not partition the
            # w2 scales, as indicated by `load_full` argument, for all tp cases
            self._load_w2(
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
                load_full=load_full_w2,
            )
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )

    def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
    ):
        # for per channel weight quantization
        if shard_id == "w2":
            expert_data.copy_(loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        if self.moe_config.is_act_and_mul:
            shard_size = expert_data.shape[shard_dim] // 2
        else:
            shard_size = expert_data.shape[shard_dim]
        if not load_full:
            loaded_weight = loaded_weight.narrow(
                shard_dim, shard_size * tp_rank, shard_size
            )
        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        if shard_id == "w1":
            expert_data = expert_data.narrow(shard_dim, 0, shard_size)
        # w3, up_proj: Load into second logical weight of w13.
        else:
            assert shard_id == "w3"
            expert_data = expert_data.narrow(shard_dim, shard_size, shard_size)
        expert_data.copy_(loaded_weight)

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Narrow parameter and load.
        shard_size = expert_data.shape[shard_dim]
        if not load_full:
            loaded_weight = loaded_weight.narrow(
                shard_dim, shard_size * tp_rank, shard_size
            )
        # w2, down_proj: Load into only logical weight of w2.
        expert_data.copy_(loaded_weight)

    def _load_single_value(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int
    ):
        param_data = param.data

        # Input scales can be loaded directly and should be equal.
        param_data[expert_id] = loaded_weight

    def _load_g_idx(
        self,
        shard_id: str,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
    ):
        if shard_id == "w2":
            self._load_w2(
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )
        else:
            assert shard_id in ("w1", "w3")
            expert_data.copy_(loaded_weight)

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        if self.expert_map is None:
            return expert_id
        return self.expert_map[expert_id].item()

    def _init_aiter_shared_experts_topK_buffer(
        self, vllm_config: VllmConfig, dp_size: int
    ):
        if self.num_fused_shared_experts > 0:
            init_aiter_topK_meta_data(
                n_routed_experts=self.global_num_experts,
                n_shared_experts=self.num_fused_shared_experts,
                top_k=self.top_k,
                tp_rank=self.ep_rank if self.use_ep else self.tp_rank,
                tp_size=self.ep_size if self.use_ep else self.tp_size,
                shared_experts_score=1.0,
                max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens
                * dp_size,
                is_EP=self.use_ep,
            )
        self.local_num_experts += self.num_fused_shared_experts

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[False],
    ) -> None: ...

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[True],
    ) -> bool: ...

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        if self.quant_config and self.quant_config.get_name() == "mxfp4":
            # (FIXME) for gpt-oss all experts are combined
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                param.data[:, :dim1].copy_(loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                param.data[:, :dim1, :dim2].copy_(loaded_weight)
            return True if return_success else None

        quant_method_name = self.quant_method.__class__.__name__
        global_expert_id = expert_id
        expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)

        allow_flashinfer = getattr(self.quant_method, "allow_flashinfer", False)
        moe_backend = getattr(self.quant_method, "flashinfer_moe_backend", None)

        use_global_sf = (
            allow_flashinfer
            and is_flashinfer_supporting_global_sf(moe_backend)
            and "input_scale" in weight_name
            and quant_method_name == "ModelOptNvFp4FusedMoE"
        )

        if expert_id == -1 and not use_global_sf:
            # Failed to load this param since it's not local to this rank
            return False if return_success else None
        # Hereafter, `expert_id` is local physical id

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO (mgoin): check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        if self.quant_method.__class__.__name__ in (
            "CompressedTensorsWNA16MarlinMoEMethod",
            "CompressedTensorsWNA16MoEMethod",
        ):
            loaded_weight = loaded_weight.t().contiguous()

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but got {shard_id}.")

        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size_per_partition is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}

        is_gguf_weight = getattr(param, "is_gguf_weight", False)
        is_gguf_weight_type = getattr(param, "is_gguf_weight_type", False)
        if is_gguf_weight_type:
            param.weight_type = loaded_weight.item()
            param.data.copy_(loaded_weight)
            return True if return_success else None

        # Case for BitsAndBytes
        use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)
        if use_bitsandbytes_4bit:
            shard_dim = 0

            expert_data = param.data[expert_id]
            if shard_id == "w2":
                expert_data.copy_(loaded_weight)
            elif shard_id in ("w1", "w3"):
                # BNB inflight quantization has already sharded the weights
                full_load = True
                self._load_w13(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.tp_rank,
                    load_full=full_load,
                )
            return True if return_success else None

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size_per_partition is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        # Materialize GGUF UninitializedParameter
        if is_gguf_weight and isinstance(param, UninitializedParameter):
            final_shape = list(loaded_weight.shape)
            if shard_id in ["w1", "w3"]:
                final_shape[1] *= 2
            final_shape[shard_dim] = final_shape[shard_dim] // self.tp_size
            param.materialize(final_shape, dtype=loaded_weight.dtype)

        expert_data = param.data if full_load else param.data[expert_id]

        # Case input scale: input_scale loading is only supported for fp8
        if "input_scale" in weight_name:
            # this is needed for compressed-tensors only
            loaded_weight = loaded_weight.to(param.data.device)

            if (
                "compressed" in quant_method_name.lower()
                and param.data[expert_id] != 1
                and (param.data[expert_id] - loaded_weight).abs() > 1e-5
            ):
                raise ValueError(
                    "input_scales of w1 and w3 of a layer "
                    f"must be equal. But got {param.data[expert_id]} "
                    f"vs. {loaded_weight}"
                )

            self._load_single_value(
                param=param,
                loaded_weight=loaded_weight,
                expert_id=global_expert_id if use_global_sf else expert_id,
            )
            return True if return_success else None

        # Case g_idx
        if "g_idx" in weight_name:
            self._load_g_idx(
                shard_dim=0,
                shard_id=shard_id,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=self.tp_rank,
            )
            return True if return_success else None

        # TODO @dsikka: ModelOpt should follow the proper MoE loading pattern
        if "ModelOpt" in quant_method_name:
            # Determine per-tensor weight scale patterns based on variant
            # Use the dedicated method instead of brittle string matching
            uses_weight_scale_2 = self.quant_method.uses_weight_scale_2_pattern()

            # Call _load_per_tensor_weight_scale() to load per-tensor (scalar)
            # weights scales.
            # Input scales are always per-tensor.
            # Weight scales: FP4 uses "weight_scale_2" and FP8 uses
            # "weight_scale" for per-tensor scales.
            is_per_tensor = (
                "weight_scale_2" in weight_name
                if uses_weight_scale_2
                else "weight_scale" in weight_name
            ) or "input_scale" in weight_name
            if is_per_tensor:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
                return True if return_success else None

            # If the weight is w13_weight_scale and w13_weight_scales are
            # combined into single loaded_weight, call
            # _load_combined_w13_weight_scale() to load it.
            # This is checked by comparing the hidden_out dims of the
            # loaded_weight and the param.
            if "w13_weight_scale" in weight_name:
                loaded_weight_hidden_out = loaded_weight.shape[-2]
                param_hidden_out = param.data.shape[-2] * self.tp_size
                if loaded_weight_hidden_out == param_hidden_out:
                    self._load_combined_w13_weight_scale(
                        shard_dim=shard_dim,
                        loaded_weight=loaded_weight,
                        param=param,
                        tp_rank=self.tp_rank,
                    )
                    return True if return_success else None

            # For other weights, call _load_model_weight_or_group_weight_scale()
            # to load it.
            if "weight" in weight_name:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.tp_rank,
                )
            return True if return_success else None

        # Case weight scales, zero_points and offset, weight/input global scales
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # load the weight scales and zp based on the quantization scheme
            # supported weight scales/zp can be found in
            # FusedMoeWeightScaleSupported
            # TODO @dsikka: once hardened, refactor to use vLLM Parameters
            # specific to each case
            quant_method = getattr(param, "quant_method", None)
            if quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
                self._load_per_channel_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.tp_rank,
                )
            elif quant_method in [
                FusedMoeWeightScaleSupported.GROUP.value,
                FusedMoeWeightScaleSupported.BLOCK.value,
            ]:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.tp_rank,
                    load_full_w2=getattr(param, "load_full_w2", False),
                )
            elif quant_method == FusedMoeWeightScaleSupported.TENSOR.value:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            else:
                WEIGHT_SCALE_SUPPORTED = [e.value for e in FusedMoeWeightScaleSupported]
                raise ValueError(
                    f"quant method must be one of {WEIGHT_SCALE_SUPPORTED}"
                )
            return True if return_success else None

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return True if return_success else None

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=self.tp_rank,
            )
            return True if return_success else None

        return False if return_success else None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        if (expert_mapping := self.expert_mapping) is None:
            raise ValueError(
                "`self.expert_mapping` must be provided to "
                "load weights using `self.load_weights`."
            )
        for expert_name, loaded_weight in weights:
            qual_name = f"{self.layer_name}.{expert_name}"
            for param_name, weight_name, expert_id, shard_id in expert_mapping:
                if weight_name not in qual_name:
                    continue
                weight_name = qual_name.replace(weight_name, param_name)
                param_name = weight_name.removeprefix(f"{self.layer_name}.")
                param = getattr(self, param_name)
                success = self.weight_loader(
                    param=param,
                    loaded_weight=loaded_weight,
                    weight_name=weight_name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                    return_success=True,
                )
                if success:
                    logger.debug(
                        "Loaded %s for expert %d into %s",
                        param_name,
                        expert_id,
                        self.layer_name,
                    )
                    yield param_name

    def get_expert_weights(self) -> Iterable[torch.Tensor]:
        def _maybe_make_contiguous(
            name: str, p: torch.nn.Parameter
        ) -> torch.nn.Parameter:
            """
            In some cases, the last 2 dimensions (the non-expert dimensions)
            of the weight scale tensor are transposed. This function
            transforms the tensor (view update) so the tensor is contiguous().
            Example: A non-contiguous scale tensor,
              `x` of shape (E, 32, 16) and stride (512, 1, 32) is transformed to
              `x_` of shape (E, 16, 32) and stride (512, 32, 1).
              Note that we specifically use torch.transpose() so `x_` refers
              to the same underlying memory. The tensors `x` and `x_`, pointing
              to the same underlying memory make this transformation safe in the
              context of EPLB. i.e. It is the same memory and just the view
              is different.
            Note: This function handles the "weight_scale" tensors specifically.
            This could however be generalized to handle similar tensors.
            """
            if p.ndim != 3:
                return p
            if p.is_contiguous():
                # Already contiguous. do nothing.
                return p
            # p is non-contiguous. We only handle the case where the last 2
            # dimensions of the scales tensor is transposed. We can handle
            # other cases when they become relevant.
            is_transposed_12 = p.stride(1) == 1 and p.stride(2) != 1
            if "weight_scale" not in name or not is_transposed_12:
                # do nothing.
                return p

            # Do not update the layer paramater as the layer's MoE operations would
            # expect the parameter's tensor to the same shape / stride. Instead,
            # make a new torch.nn.Parameter that is used just in the context of
            # EPLB.
            return torch.nn.Parameter(
                torch.transpose(p.data, 1, 2), requires_grad=False
            )

        weights = list(self.named_parameters())
        weights = [(name, _maybe_make_contiguous(name, p)) for name, p in weights]

        assert all(
            weight.is_contiguous()
            for name, weight in weights
            if not name.startswith("_shared_experts.")
        )

        # Filter out the non-expert weights.
        # `e_score_correction_bias` is a bias for each logical expert,
        # with shape (num_logical_experts,), not an expert weight.
        NON_EXPERT_WEIGHTS = {
            "e_score_correction_bias",
        }

        return [
            weight.view(self.local_num_experts, -1)
            for name, weight in weights
            if name not in NON_EXPERT_WEIGHTS
            and weight.shape != torch.Size([])
            and not name.startswith("_shared_experts.")
            # exclude parameters from non-expert submodules (e.g. gate/shared)
            and not name.startswith("_gate.")
        ]

    def set_eplb_state(
        self,
        moe_layer_idx: int,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        """
        Register the EPLB state in this layer.

        This is used later in forward pass, where we get the expert mapping
        and record the load metrics in `expert_load_view`.
        """
        self.expert_load_view = expert_load_view[moe_layer_idx]
        self.logical_to_physical_map = logical_to_physical_map[moe_layer_idx]
        self.logical_replica_count = logical_replica_count[moe_layer_idx]

    def ensure_moe_quant_config_init(self):
        if self.quant_method.moe_quant_config is None:
            # Note: the moe_quant_config can't be constructed until after
            # weight loading post processing.
            self.quant_method.moe_quant_config = (
                self.quant_method.get_fused_moe_quant_config(self)
            )

    @property
    def moe_quant_config(self) -> FusedMoEQuantConfig | None:
        self.ensure_moe_quant_config_init()
        return self.quant_method.moe_quant_config

    def ensure_dp_chunking_init(self):
        if not self.use_dp_chunking or self.batched_hidden_states is not None:
            return

        states_shape: tuple[int, ...]
        logits_shape: tuple[int, ...]

        moe = self.moe_config

        if self.vllm_config.parallel_config.enable_dbo:
            states_shape = (2, moe.max_num_tokens, self.hidden_size)
            logits_shape = (2, moe.max_num_tokens, self.logical_num_experts)
        else:
            states_shape = (moe.max_num_tokens, self.hidden_size)
            logits_shape = (moe.max_num_tokens, self.logical_num_experts)

        self.batched_hidden_states = torch.zeros(
            states_shape, dtype=moe.in_dtype, device=torch.cuda.current_device()
        )

        self.batched_router_logits = torch.zeros(
            logits_shape, dtype=moe.in_dtype, device=torch.cuda.current_device()
        )

    @staticmethod
    def select_experts(
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        use_grouped_topk: bool,
        renormalize: bool,
        topk_group: int | None = None,
        num_expert_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        e_score_correction_bias: torch.Tensor | None = None,
        indices_type: torch.dtype | None = None,
        enable_eplb: bool = False,
        expert_map: torch.Tensor | None = None,
        expert_load_view: torch.Tensor | None = None,
        logical_to_physical_map: torch.Tensor | None = None,
        logical_replica_count: torch.Tensor | None = None,
        ep_rank: int | None = None,
        global_num_experts: int | None = None,
        zero_expert_num: int | None = None,
        zero_expert_type: str | None = None,
        num_fused_shared_experts: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Route the input hidden states to the top-k experts based on the
        router logits.

        Returns:
                (topk_weights, topk_ids, zero_expert_result)
                (tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
                The weights, expert ids, and zero expert computation result.

            **Compatibility**: When EPLB is not enabled, the returned ids are
            equivalent to global logical ids, so should be compatible with
            plain MoE implementations without redundant experts.
        """
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            fused_topk,
            fused_topk_bias,
        )

        # Check if we should use a routing simulation strategy
        routing_strategy = envs.VLLM_MOE_ROUTING_SIMULATION_STRATEGY
        if routing_strategy != "":
            topk_weights, topk_ids = RoutingSimulator.simulate_routing(
                hidden_states=hidden_states,
                router_logits=router_logits,
                strategy_name=routing_strategy,
                top_k=top_k,
                indices_type=indices_type,
            )

        # DeepSeekv2 uses grouped_top_k
        elif use_grouped_topk:
            assert topk_group is not None
            assert num_expert_group is not None
            if rocm_aiter_ops.is_fused_moe_enabled():
                if not rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
                    assert num_fused_shared_experts == 0
                grouped_topk_impl = partial(
                    rocm_aiter_grouped_topk,
                    num_fused_shared_experts=num_fused_shared_experts,
                )
            else:
                grouped_topk_impl = grouped_topk

            topk_weights, topk_ids = grouped_topk_impl(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                scoring_func=scoring_func,
                routed_scaling_factor=routed_scaling_factor,
                e_score_correction_bias=e_score_correction_bias,
            )
        elif e_score_correction_bias is not None:
            topk_weights, topk_ids = fused_topk_bias(
                hidden_states=hidden_states,
                gating_output=router_logits,
                e_score_correction_bias=e_score_correction_bias.data,
                topk=top_k,
                renormalize=renormalize,
            )
            if routed_scaling_factor != 1.0:
                topk_weights *= routed_scaling_factor
        elif custom_routing_function is None:
            topk_weights, topk_ids, token_expert_indices = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
                indices_type=indices_type,
            )
        else:
            topk_weights, topk_ids = custom_routing_function(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
            )

        if enable_eplb:
            assert expert_load_view is not None
            assert logical_to_physical_map is not None
            assert logical_replica_count is not None

            topk_ids = eplb_map_to_physical_and_record(
                topk_ids=topk_ids,
                expert_load_view=expert_load_view,
                logical_to_physical_map=logical_to_physical_map,
                logical_replica_count=logical_replica_count,
                # Local-copy dispatch: send each assignment to the replica on
                # this rank when one exists, so LASER's locality routing and
                # EPLB replication compound. expert_map marks local slots.
                expert_map=expert_map,
                # Constant owner rank -> owner-based non-local replica pick that
                # LASER post-balancing can attribute exactly (see the dispatch).
                ep_rank=ep_rank,
            )

        if (indices_type is not None) and topk_ids.dtype != indices_type:
            topk_ids = topk_ids.to(dtype=indices_type)

        assert topk_ids.dtype == indices_type or indices_type is None

        # Compute zero expert result if needed
        if (
            zero_expert_num is not None
            and zero_expert_num > 0
            and zero_expert_type is not None
            and global_num_experts is not None
        ):
            zero_expert_result = zero_experts_compute_triton(
                expert_indices=topk_ids,
                expert_scales=topk_weights,
                num_experts=global_num_experts,
                zero_expert_type=zero_expert_type,
                hidden_states=hidden_states,
            )
        else:
            zero_expert_result = None
        return topk_weights, topk_ids, zero_expert_result

    def must_reduce_shared_expert_outputs(self) -> bool:
        """
        The shared_experts are typically computed using the RowParallelLinear
        layer. The result of this function is typically used as
        the reduce_results argument to the module.
        When just tensor-parallel is used, it is not required to reduce
        the shared_experts results immediately. Instead we reduce at the
        once at the end of the MoE op. (Refer to DeepSeekV2MoE module)
        With EP and all2all kernels - this is no longer viable as all
        GPU ranks in DP, produce the complete set of hidden_states.
        Therefore it is required that we reduce the shared_experts output
        early.
        """
        assert self.quant_method is not None
        return (
            isinstance(self.quant_method, FusedMoEModularMethod)
            and self.quant_method.fused_experts.output_is_reduced()
        )

    def maybe_all_reduce_tensor_model_parallel(self, final_hidden_states: torch.Tensor):
        """
        Some combine kernels reduce across GPU ranks by default.
        """
        if self.must_reduce_shared_expert_outputs():
            return final_hidden_states
        else:
            return tensor_model_parallel_all_reduce(final_hidden_states)

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        og_hidden_states = hidden_states.shape[-1]
        if self.hidden_size != og_hidden_states:
            hidden_states = F.pad(
                hidden_states,
                (0, self.hidden_size - og_hidden_states),
                mode="constant",
                value=0.0,
            )

        def reduce_output(states: torch.Tensor) -> torch.Tensor:
            if (
                not self.is_sequence_parallel
                and not self.use_dp_chunking
                and self.reduce_results
                and (self.tp_size > 1 or self.ep_size > 1)
            ):
                states = self.maybe_all_reduce_tensor_model_parallel(states)
            return states

        if self.shared_experts is None:
            if current_platform.is_tpu():
                # TODO: Once the OOM issue for the TPU backend is resolved, we
                # will switch to using the moe_forward custom op.
                fused_output = self.forward_impl(hidden_states, router_logits)
                assert not isinstance(fused_output, tuple)
            else:
                fused_output = torch.ops.vllm.moe_forward(
                    hidden_states, router_logits, self.layer_name
                )
            if self.zero_expert_num is not None and self.zero_expert_num > 0:
                assert isinstance(fused_output, tuple)
                fused_output, zero_expert_result = fused_output
                return (reduce_output(fused_output) + zero_expert_result)[
                    ..., :og_hidden_states
                ]
            else:
                return reduce_output(fused_output)[..., :og_hidden_states]
        else:
            if current_platform.is_tpu():
                # TODO: Once the OOM issue for the TPU backend is resolved, we
                # will switch to using the moe_forward custom op.
                shared_output, fused_output = self.forward_impl(
                    hidden_states, router_logits
                )
            else:
                shared_output, fused_output = torch.ops.vllm.moe_forward_shared(
                    hidden_states, router_logits, self.layer_name
                )
            return (
                reduce_output(shared_output)[..., :og_hidden_states],
                reduce_output(fused_output)[..., :og_hidden_states],
            )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.forward_native(hidden_states, router_logits)

    def forward_impl_chunked(
        self,
        full_hidden_states: torch.Tensor,
        full_router_logits: torch.Tensor,
        has_separate_shared_experts: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert self.batched_hidden_states is not None
        assert self.batched_router_logits is not None
        assert self.batched_hidden_states.dtype == full_hidden_states.dtype
        assert self.batched_router_logits.dtype == full_router_logits.dtype
        # Check size compatibility.
        assert self.batched_hidden_states.size(-1) == full_hidden_states.size(-1)
        assert self.batched_router_logits.size(-1) == full_router_logits.size(-1)

        full_fused_final_hidden_states = torch.empty_like(full_hidden_states)
        if self.shared_experts is not None:
            full_shared_final_hidden_states = torch.empty_like(full_hidden_states)

        def process_chunk(chunk_start, chunk_end, skip_result_store=False):
            chunk_size = chunk_end - chunk_start
            hidden_states = full_hidden_states[chunk_start:chunk_end, :]
            router_logits = full_router_logits[chunk_start:chunk_end, :]

            assert self.batched_hidden_states is not None
            assert self.batched_router_logits is not None
            # This is only true when DBO has been enabled in the config.
            # Both tensors will have an outer dimension for the ubatch id
            if self.batched_hidden_states.dim() == 3:
                assert self.batched_router_logits.dim() == 3
                batch_buffer_idx = dbo_current_ubatch_id()
                batched_hidden_states = self.batched_hidden_states[batch_buffer_idx, :]
                batched_router_logits = self.batched_router_logits[batch_buffer_idx, :]
            else:
                batched_hidden_states = self.batched_hidden_states
                batched_router_logits = self.batched_router_logits

            assert (
                batched_hidden_states.size(0)  # type: ignore
                >= chunk_size
            )
            assert (
                batched_router_logits.size(0)  # type: ignore
                >= chunk_size
            )
            staged_hidden_states = batched_hidden_states[:chunk_size, :]  # type: ignore
            staged_router_logits = batched_router_logits[:chunk_size, :]  # type: ignore
            staged_hidden_states.copy_(hidden_states, non_blocking=True)
            staged_router_logits.copy_(router_logits, non_blocking=True)

            # Matrix multiply.
            final_hidden_states = self.quant_method.apply(
                layer=self,
                x=staged_hidden_states,
                router_logits=staged_router_logits,
                top_k=self.top_k,
                renormalize=self.renormalize,
                use_grouped_topk=self.use_grouped_topk,
                global_num_experts=self.global_num_experts,
                expert_map=self.expert_map
                if not self.rocm_aiter_fmoe_enabled
                else self.expert_mask,
                topk_group=self.topk_group,
                num_expert_group=self.num_expert_group,
                custom_routing_function=self.custom_routing_function,
                scoring_func=self.scoring_func,
                routed_scaling_factor=self.routed_scaling_factor,
                e_score_correction_bias=self.e_score_correction_bias,
                activation=self.activation,
                enable_eplb=self.enable_eplb,
                expert_load_view=self.expert_load_view,
                logical_to_physical_map=self.logical_to_physical_map,
                logical_replica_count=self.logical_replica_count,
            )

            if has_separate_shared_experts:
                assert not isinstance(final_hidden_states, tuple)
                assert self.shared_experts is not None

                shared_output = self.shared_experts(staged_hidden_states)

                final_hidden_states = (
                    shared_output,
                    final_hidden_states,
                )

            if self.zero_expert_num is not None and self.zero_expert_num > 0:
                assert isinstance(final_hidden_states, tuple)
                assert self.shared_experts is None
                final_hidden_states, zero_expert_result = final_hidden_states
                if zero_expert_result is not None:
                    final_hidden_states += zero_expert_result

            if not skip_result_store:
                if self.shared_experts is None:
                    full_fused_final_hidden_states[chunk_start:chunk_end, :].copy_(
                        final_hidden_states, non_blocking=True
                    )
                else:
                    full_shared_final_hidden_states[chunk_start:chunk_end, :].copy_(
                        final_hidden_states[0], non_blocking=True
                    )
                    full_fused_final_hidden_states[chunk_start:chunk_end, :].copy_(
                        final_hidden_states[1], non_blocking=True
                    )

        ctx = get_forward_context()
        # flashinfer_cutlass_kernels can handle: optional DP + TP/EP
        max_tokens_across_dispatchers = ctx.dp_metadata.max_tokens_across_dp_cpu
        moe_dp_chunk_size_per_rank = self.moe_config.max_num_tokens

        # If the input to the MoE is sequence parallel then divide by sp_size
        # to find the maximum number of tokens for any individual dispatcher.
        if self.is_sequence_parallel:
            max_tokens_across_dispatchers = cdiv(
                max_tokens_across_dispatchers, self.sp_size
            )

        num_tokens = full_hidden_states.size(0)
        for chunk_idx, chunk_start_ in enumerate(
            range(0, max_tokens_across_dispatchers, moe_dp_chunk_size_per_rank)
        ):
            chunk_start = chunk_start_
            chunk_end = min(
                chunk_start + moe_dp_chunk_size_per_rank, max_tokens_across_dispatchers
            )
            # clamp start and end
            chunk_start = min(chunk_start, num_tokens - 1)
            chunk_end = min(chunk_end, num_tokens)
            with ctx.dp_metadata.chunked_sizes(
                self.sp_size, moe_dp_chunk_size_per_rank, chunk_idx
            ):
                process_chunk(
                    chunk_start, chunk_end, skip_result_store=chunk_start_ >= num_tokens
                )

        if self.shared_experts is None:
            return full_fused_final_hidden_states
        else:
            return (full_shared_final_hidden_states, full_fused_final_hidden_states)

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        assert self.quant_method is not None

        self.ensure_moe_quant_config_init()
        self.ensure_dp_chunking_init()

        has_separate_shared_experts = (
            not isinstance(self.quant_method, FusedMoEModularMethod)
            and self.shared_experts is not None
        )

        use_chunked_impl = self.use_dp_chunking

        use_shared_experts_stream, hidden_states_clone = (
            self._maybe_setup_shared_experts_stream(
                hidden_states, has_separate_shared_experts, use_chunked_impl
            )
        )

        # If router/gate provided, then apply it here.
        # (Note: This code runs only when "overlapped mode" is on to allow
        #        parallel execution of shared experts with the FusedMoE via
        #        separate cuda stream)
        if self.gate is not None:
            router_logits, _ = self.gate(hidden_states)

        # Research-only, environment-gated score capture.  This sits before
        # routing so a vanilla model run records the authoritative logits used
        # by native Top-k/grouped-Top-k without changing the selected experts.
        maybe_capture_router_logits(
            layer_name=self.layer_name,
            router_logits=router_logits,
            top_k=self.top_k,
            scoring_func=self.scoring_func,
            use_grouped_topk=self.use_grouped_topk,
            topk_group=getattr(self, "topk_group", None),
            num_expert_group=getattr(self, "num_expert_group", None),
            routed_scaling_factor=getattr(
                self, "routed_scaling_factor", 1.0
            ),
            renormalize=self.renormalize,
            e_score_correction_bias=getattr(
                self, "e_score_correction_bias", None
            ),
        )

        if use_chunked_impl:
            return self.forward_impl_chunked(
                hidden_states, router_logits, has_separate_shared_experts
            )

        do_naive_dispatch_combine: bool = self.dp_size > 1 and not isinstance(
            self.quant_method, FusedMoEModularMethod
        )

        ctx = get_forward_context()
        sp_ctx = (
            ctx.dp_metadata.sp_local_sizes(self.sp_size)
            if ctx.dp_metadata
            else nullcontext()
        )

        # Nsight annotations for the naive (non-modular, e.g. AgRs) dispatch/
        # combine path; the modular-kernel path annotates its own phases.
        # Here "compute" includes routing (quant_method.apply does both).
        annotator = (
            get_moe_nsys_annotator() if do_naive_dispatch_combine else None
        )

        with sp_ctx:
            if do_naive_dispatch_combine:
                with (
                    annotator.phase(
                        "dispatch", self.layer_name
                    )
                    if annotator is not None
                    else _MOE_NULL_CTX
                ):
                    hidden_states_combined, router_logits = (
                        get_ep_group().dispatch(
                            hidden_states,
                            router_logits,
                            self.is_sequence_parallel,
                        )
                    )
            # Run shared experts before matrix multiply.
            # because matrix multiply maybe modify the hidden_states.
            if has_separate_shared_experts and not use_shared_experts_stream:
                assert self.shared_experts is not None
                shared_output = self.shared_experts(hidden_states)

            # NOTE: Similar with DP, PCP also needs dispatch and combine. For
            # simplicity, AgRsAll2All was added separately for PCP here. Maybe
            # we should modify All2AllManager abstract to better support PCP.
            if self.pcp_size > 1:
                hidden_states = get_pcp_group().all_gather(
                    hidden_states,
                    dim=0,
                )
                router_logits = get_pcp_group().all_gather(
                    router_logits,
                    dim=0,
                )

            # Matrix multiply.
            with (
                annotator.phase("compute", self.layer_name)
                if annotator is not None
                else _MOE_NULL_CTX
            ):
                final_hidden_states = self.quant_method.apply(
                    layer=self,
                    x=hidden_states_combined
                    if do_naive_dispatch_combine
                    else hidden_states,
                    router_logits=router_logits,
                    top_k=self.top_k,
                    renormalize=self.renormalize,
                    use_grouped_topk=self.use_grouped_topk,
                    global_num_experts=self.global_num_experts,
                    expert_map=self.expert_map
                    if not self.rocm_aiter_fmoe_enabled
                    else self.expert_mask,
                    topk_group=self.topk_group,
                    num_expert_group=self.num_expert_group,
                    custom_routing_function=self.custom_routing_function,
                    scoring_func=self.scoring_func,
                    routed_scaling_factor=self.routed_scaling_factor,
                    e_score_correction_bias=self.e_score_correction_bias,
                    activation=self.activation,
                    apply_router_weight_on_input=self.apply_router_weight_on_input,
                    enable_eplb=self.enable_eplb,
                    expert_load_view=self.expert_load_view,
                    logical_to_physical_map=self.logical_to_physical_map,
                    logical_replica_count=self.logical_replica_count,
                )

            if has_separate_shared_experts:
                assert self.shared_experts is not None

                if use_shared_experts_stream:
                    # Run shared experts in parallel on a separate stream
                    # NOTE: We start the separate stream here and mark the
                    # sync end point immediately after it is done. This is
                    # important to avoid excessive stream allocations by the cuda
                    # graph replay later.
                    with torch.cuda.stream(self.shared_experts_stream):
                        # Note that hidden_states clone() is necessary here to avoid
                        # conflict with the main stream
                        shared_output = self.shared_experts(hidden_states_clone)
                    current_stream().wait_stream(self.shared_experts_stream)

                final_hidden_states = (
                    shared_output,
                    final_hidden_states,
                )
            elif self.zero_expert_num is not None and self.zero_expert_num > 0:
                assert isinstance(final_hidden_states, tuple)
                final_hidden_states, zero_expert_result = final_hidden_states

            def combine_output(states: torch.Tensor) -> torch.Tensor:
                if do_naive_dispatch_combine:
                    with (
                        annotator.phase(
                            "combine", self.layer_name
                        )
                        if annotator is not None
                        else _MOE_NULL_CTX
                    ):
                        states = get_ep_group().combine(
                            states, self.is_sequence_parallel
                        )

                if self.pcp_size > 1:
                    states = get_pcp_group().reduce_scatter(
                        states,
                        dim=0,
                    )

                return states

            if self.shared_experts is not None:
                return (
                    final_hidden_states[0],
                    combine_output(final_hidden_states[1]),
                )
            elif self.zero_expert_num is not None and self.zero_expert_num > 0:
                assert isinstance(final_hidden_states, torch.Tensor)
                return (combine_output(final_hidden_states), zero_expert_result)
            else:
                return combine_output(final_hidden_states)

    @classmethod
    def make_expert_params_mapping(
        cls,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str,
        num_experts: int,
        num_redundant_experts: int = 0,
    ) -> list[tuple[str, str, int, str]]:
        num_physical_experts = num_experts + num_redundant_experts

        # In the returned mapping:
        # - `expert_id` is the physical expert id
        # - `weight_name` contains the weight name of the logical expert
        # So that we should map the expert id to logical in `weight_name`
        physical_to_logical_map = (
            EplbState.build_initial_global_physical_to_logical_map(
                num_experts, num_redundant_experts
            )
        )

        return [
            # (param_name, weight_name, expert_id, shard_id)
            (
                "experts.w13_"
                if weight_name in [ckpt_gate_proj_name, ckpt_up_proj_name]
                else "experts.w2_",
                f"experts.{physical_to_logical_map[expert_id]}.{weight_name}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_physical_experts)
            for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
        ]

    def extra_repr(self) -> str:
        s = (
            f"global_num_experts={self.global_num_experts}, "
            f"local_num_experts={self.local_num_experts}, "
            f"top_k={self.top_k}, "
            f"intermediate_size_per_partition={self.intermediate_size_per_partition}, "  # noqa: E501
            f"tp_size={self.tp_size},\n"
            f"ep_size={self.ep_size}, "
            f"reduce_results={self.reduce_results}, "
            f"renormalize={self.renormalize}, "
            f"use_grouped_topk={self.use_grouped_topk}"
        )

        if self.use_grouped_topk:
            s += f", num_expert_group={self.num_expert_group}, topk_group={self.topk_group}"  # noqa: E501

        s += f", scoring_func='{self.scoring_func}', activation='{self.activation}'"  # noqa: E501

        return s


class LaserRoutingMixin:
    """
    A Mixin class that encapsulates the LASER routing logic and state management.
    Inherit from this class to add LASER capabilities to any FusedMoE-based layer.
    """

    # laser_routing() runs on every MoE layer forward, so all config-, env-,
    # and topology-derived values it needs are precomputed into plain
    # attributes by _laser_rebuild_routing_plan(). Class-level defaults keep
    # attribute resolution valid for hosts built outside __init__ (tests,
    # profiling harnesses) until the plan is built.
    laser_scoring_func_id = 0
    _laser_cuda_op = None
    _laser_comm_cost_only = False
    _laser_is_random_mode = False
    _laser_log_metrics = False
    _laser_log_routing_stats = False
    _laser_epsilon_high = 0.7
    _laser_t_fix = 0.0
    _laser_chunk_size = 0
    _laser_max_candidates = 4
    _laser_m_choices = 3
    _laser_penalty_numerator = 0.0
    _laser_dynamic_load_scale = 0.0
    _laser_load_use_ep_rank = False
    _laser_post_balance = False
    _laser_post_balance_only = False
    _laser_post_balance_factor = 1.1
    _laser_post_balance_num_ranks = 1
    _laser_freeze_top_slots = 0
    _laser_freeze_auto = False
    _laser_stratified_pool = False
    _laser_deterministic_pool_cut = False
    _laser_pb_accuracy_first = False
    _laser_post_balance_max_candidates = 0
    _laser_post_balance_m_choices = 0
    _laser_post_balance_capable = False
    _laser_post_balance_tuned = False
    _laser_expert_ep_ranks_i32_ref = None
    _laser_post_balance_capacity_ref = None
    _laser_comm_cost_continuous = False
    _laser_minimize_fanout = False
    _laser_cost_quantum = 0.0625
    _laser_ema_weight = 0.0
    _laser_ema_decay = 0.9
    _laser_config_ema_decay = 0.9
    _laser_ema_decay_tuned = False
    _laser_ema_decay_buf_ref = None
    _laser_locality_scale = 1.0
    _laser_locality_scale_tuned = False
    _laser_ema_enabled = False
    _laser_expert_ep_ranks_ref = None
    _laser_comm_base_costs_ref = None
    _laser_load_ema_ref = None
    _laser_ema_weight_buf_ref = None
    _laser_rank_loads_cache = None
    _laser_cost_vector_cache = None
    _laser_ema_counts_cache = None
    _laser_ema_rank_cache = None
    _laser_ema_flat_ids_cache = None
    _laser_ema_ones_cache = None
    _laser_debug_sync = False
    _laser_debug_validate = False
    _laser_torch_subsample_noise = False
    _laser_needs_cross_rank_load_sync = False
    _laser_min_scratch_rows = 0
    _laser_token_locality_possible = False
    _laser_fast_path_static_ok = False
    _laser_locality_costs_ref = None
    _laser_expert_locality_ranks_ref = None
    _laser_seed_counter_ref = None
    _laser_working_loads_ref = None
    _laser_renorm_sums_cache = None
    # (M, topk, device) -> (topk_weights, topk_ids) scratch-view pair.
    _laser_out_pair_sig = None
    _laser_out_pair = None
    # Layer-static per-call routing parameters, memoized on (topk, E); the
    # routing-plan rebuild invalidates the key.
    _laser_call_plan_key = None
    _laser_call_plan = None
    # (scratch_rows, pb_m_param, device) -> post-balance workspace triple.
    _laser_pb_ws_sig = None
    _laser_pb_ws = None
    # CUDA graphs capture raw tensor addresses; that is the only reason
    # superseded scratch buffers are retained. False (set from the
    # compilation config) skips retention, which otherwise leaks a tensor on
    # every batch-shape change when graphs are off (DeepEP HT + DP>1).
    _laser_graphs_possible = True
    # False only while working_loads is known to be all zeros.
    _laser_working_loads_dirty = True
    _laser_post_balance_rank_load_cache = None
    _laser_post_balance_pool_ids_cache = None
    _laser_post_balance_pool_prob_cache = None
    _laser_stats_fanout_cache = None
    _laser_stats_ones_cache = None
    # Class-shared token owner-rank buffer (AGRS per-token locality): all
    # layers of a step share the same DP chunk sizes, so one buffer + one
    # fill serves every layer. Retention mirrors the scratch getters.
    _laser_token_owner_ranks_buf = None
    _laser_token_owner_ranks_signature = None
    _laser_retained_owner_ranks_bufs = []
    _laser_stats_ids64_cache = None
    _laser_stats_owner_cache = None
    # (data_ptr, numel) of the last fully-filled ones scratch, per cache.
    _laser_stats_ones_filled = (0, 0)
    _laser_ema_ones_filled = (0, 0)
    # Physical expert -> EP-rank lookup table for the stats fanout.
    _laser_stats_owner_table = None
    # Per-step (attn_metadata, num_rows) -> active rows, shared by every
    # layer: the metadata walk is identical across layers within a step.
    _laser_active_rows_memo = (None, -1, -1)
    # Hierarchical comm-cost state; None means binary local/remote costs.
    _laser_comm_tiers = None
    _laser_rank_node_ids_cache = None
    # Token-locality tier state passed to the CUDA op: node ids indexed by
    # DP-collapsed rank (None => legacy binary cost) + (local, intra, inter).
    _laser_token_rank_node_ids = None
    _laser_token_tiers = (0.0, 1.0, 1.0)
    # t_fix anchor: False => t_fix * s(1) (legacy), True => t_fix * s(k).
    _laser_t_fix_use_topk = False

    def _setup_laser_routing(self, laser_config: LaserConfig | None, kwargs: dict):
        """
        Step 1: Configure routing function.
        Call this BEFORE super().__init__ to inject the routing logic.
        """
        self.laser_config = laser_config if laser_config else LaserConfig()
        self.uses_laser_routing = True
        self.laser_scoring_func = kwargs.get("scoring_func", "softmax")
        if self.laser_scoring_func not in ("softmax", "sigmoid"):
            raise ValueError(
                "LASER only supports softmax and sigmoid scoring functions, "
                f"got {self.laser_scoring_func}."
            )
        self.laser_scoring_func_id = (
            1 if self.laser_scoring_func == "sigmoid" else 0
        )
        # Inject the bound method 'self.laser_routing' into kwargs
        kwargs["custom_routing_function"] = self.laser_routing

        if kwargs.get("use_grouped_topk", False):
            logger.info_once(f"[{self.__class__.__name__}] Overriding use_grouped_topk=False to enable LASER.")
        kwargs["use_grouped_topk"] = False

        if kwargs.get("e_score_correction_bias") is not None:
            logger.info_once(f"[{self.__class__.__name__}] Removing e_score_correction_bias to enable LASER.")
        kwargs["e_score_correction_bias"] = None

        # Keep parent FusedMoE construction valid after disabling grouped top-k.
        # LASER uses self.laser_scoring_func_id inside its custom router.
        kwargs["scoring_func"] = "softmax"

    def _init_laser_state(self):
        """
        Step 2: Initialize buffers and load kernels.
        Call this AFTER super().__init__ because it relies on self.global_num_experts
        and requires the nn.Module to be initialized to register buffers.
        """
        # 0. Create the online tuner (once per process) BEFORE the first
        # routing-plan rebuild so _laser_ema_enabled can account for it.
        maybe_init_laser_tuner()

        # 1. Load CUDA kernel
        self.cuda_kernel = None
        if current_platform.is_cuda_alike():
            try:
                from vllm import _custom_ops as ops

                if hasattr(torch.ops, "_moe_C") and hasattr(torch.ops._moe_C,
                                                             "laser_routing"):
                    self.cuda_kernel = ops.laser_routing
                    logger.info_once(
                        f"[{self.__class__.__name__}] CUDA LASER kernel loaded successfully."
                    )
            except Exception as e:
                self.cuda_kernel = None
                logger.warning(
                    f"[{self.__class__.__name__}] CUDA LASER kernel failed: {e}"
                )

        # 2. Load Triton Kernel (fallback)
        self.triton_kernel = None
        try:
            from vllm.model_executor.layers.fused_moe.fused_moe import _laser_routing_kernel
            self.triton_kernel = _laser_routing_kernel
            logger.info_once(f"[{self.__class__.__name__}] Triton kernel loaded successfully.")
        except Exception as e:
            self.triton_kernel = None
            logger.warning(f"[{self.__class__.__name__}] Triton kernel failed: {e}")

        # 3. Register Buffers
        # Note: self.global_num_experts comes from FusedMoE parent
        self.register_buffer("laser_I_L", torch.tensor(1.0))
        self.register_buffer("laser_MV", torch.tensor(0.0))

        # Runtime routing state must track the module device during model
        # placement; keep it out of checkpoints.
        self.register_buffer(
            "working_loads",
            torch.zeros(self.global_num_experts, dtype=torch.float32),
            persistent=False,
        )

        self.register_buffer(
            "laser_locality_costs",
            torch.zeros(self.global_num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_expert_locality_ranks",
            torch.zeros(self.global_num_experts, dtype=torch.int32),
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
        self.register_buffer(
            "laser_subsample_seed_counter",
            torch.zeros(1, dtype=torch.int64),
            persistent=False,
        )

        # Cumulative float64 routing-stat counters (see
        # LaserConfig.log_routing_stats). Monotonic so chunked/multi-forward
        # steps accumulate; the stats logger snapshots them between engine
        # steps and reports interval deltas. float64 keeps counts exact far
        # past the f32 16.7M integer ceiling.
        self.register_buffer(
            "laser_stats_expert_counts",
            torch.zeros(self.global_num_experts, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "laser_stats_fanout_sum",
            torch.zeros((), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "laser_stats_token_count",
            torch.zeros((), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "laser_stats_call_count",
            torch.zeros((), dtype=torch.float64),
            persistent=False,
        )

        self.laser_locality_enabled = False
        self._refresh_laser_locality_state()

        tuner = get_laser_tuner()
        if tuner is not None:
            tuner.register_layer(self)

        # The stats logger samples eligible layers between engine steps; it
        # checks _laser_log_routing_stats at sample time because the routing
        # plan (which parses the flag) may be rebuilt after this point.
        stats_logger = maybe_init_laser_stats_logger()
        if stats_logger is not None:
            stats_logger.register_layer(self)

        self._laser_subsample_noise_cache: torch.Tensor | None = None
        self._laser_select_noise_cache: torch.Tensor | None = None
        # Cached empty tensor marking "generate the select noise in-kernel".
        self._laser_empty_select_noise_ref: torch.Tensor | None = None
        self._laser_chunk_counts_cache: torch.Tensor | None = None
        self._laser_normalized_loads_cache: torch.Tensor | None = None
        self._laser_rank_loads_cache: torch.Tensor | None = None
        self._laser_topk_weights_cache: torch.Tensor | None = None
        self._laser_topk_ids_cache: torch.Tensor | None = None
        self._laser_post_balance_rank_load_cache: torch.Tensor | None = None
        self._laser_post_balance_pool_ids_cache: torch.Tensor | None = None
        self._laser_post_balance_pool_prob_cache: torch.Tensor | None = None
        # Token owner-rank buffer + signature are class-shared (all layers
        # see the same DP chunk sizes per step); see the class attributes.
        self._laser_renorm_sums_cache: torch.Tensor | None = None
        self._laser_topk_ids_dtype_cache = self._laser_topk_ids_dtype()
        self._laser_retained_scratch_caches: list[torch.Tensor] = []

    def _laser_use_all2all_kernels(self) -> bool:
        moe_config = getattr(self, "moe_config", None)
        parallel_config = getattr(moe_config, "moe_parallel_config", None)
        return bool(getattr(parallel_config, "use_all2all_kernels", False))

    def _laser_ema_load_only(self) -> bool:
        return bool(getattr(self.laser_config, "load_ema_only", False))

    def _laser_resolved_ema_weight(self) -> float:
        """load_ema_weight, defaulting to 1.0 under load_ema_only (a
        pure-EMA mode with weight 0 would balance nothing)."""
        weight = float(getattr(self.laser_config, "load_ema_weight", 0.0))
        if weight == 0.0 and self._laser_ema_load_only():
            return 1.0
        return weight

    def _laser_continuous_enabled(self) -> bool:
        """Continuous integrated-cost mode: explicit flag, load_ema_only,
        or implied by a positive load_ema_weight (the EMA term only
        exists in the continuous cost, so asking for it is opting in)."""
        cfg = self.laser_config
        if self._laser_ema_load_only():
            return True
        if bool(getattr(cfg, "comm_cost_continuous", False)):
            return True
        if float(getattr(cfg, "load_ema_weight", 0.0)) > 0.0:
            logger.info_once(
                "[%s] load_ema_weight > 0 implies comm_cost_continuous; "
                "enabling the continuous integrated system cost.",
                self.__class__.__name__,
            )
            return True
        return False

    def _laser_locality_requested(self) -> bool:
        """load_ema_only and post_balance_only have no comm term. Otherwise
        None (default) resolves to comm_cost_only (its legacy implication);
        an explicit true/false always wins, so enable_locality: false under
        comm_cost_only yields a pure-EMA cost with no comm term."""
        cfg = self.laser_config
        if self._laser_ema_load_only():
            return False
        if bool(getattr(cfg, "post_balance_only", False)):
            return False
        if bool(getattr(cfg, "comm_tail_only", False)):
            # comm-tail IS comm-aware routing; the config rejects an explicit
            # enable_locality: false alongside it.
            return True
        explicit = getattr(cfg, "enable_locality", None)
        if explicit is None:
            return bool(getattr(cfg, "comm_cost_only", False))
        return bool(explicit)

    def _laser_resolve_comm_tiers(self):
        """Cost tiers from the config (inline > profile file > node-aware
        default), or None for the original binary local/remote cost. With
        comm_cost_continuous the values are continuous relative magnitudes
        (profile-measured) instead of lexicographic ordinals.

        Comm-aware routing defaults to hierarchical tiers on a multi-node
        deployment: crossing a node boundary is the expensive hop, and treating
        it the same as any remote rank leaves most of the available reduction on
        the table. On a single node the default falls back to binary
        local/remote, which is not an approximation -- with one node
        `inter_node` can never apply, so {local: 0, intra_node: 1} IS the binary
        cost. Returning None there keeps single-node deployments on exactly the
        old path, including its penalty-scale branch, and skips the node-id
        lookup entirely.

        Set comm_cost_tiers explicitly (e.g. intra_node == inter_node) to force
        flat costs on a multi-node deployment.
        """
        cfg = self.laser_config
        continuous = self._laser_continuous_enabled()
        tiers = getattr(cfg, "comm_cost_tiers", None)
        if tiers is not None:
            return normalize_comm_cost_tiers(
                tiers, "laser_configs", continuous=continuous
            )
        profile_path = getattr(cfg, "comm_cost_profile", None)
        if profile_path:
            return load_comm_cost_profile(profile_path, continuous)
        if continuous:
            # Continuous mode already derives its own node-aware magnitudes.
            return None
        if not self._laser_locality_requested():
            return None
        node_ids = self._laser_lookup_rank_node_ids()
        if node_ids is None or len(set(node_ids)) <= 1:
            return None
        return normalize_comm_cost_tiers(
            {"local": 0.0, "intra_node": 1.0, "inter_node": 2.0},
            "multi-node default",
            continuous=False,
        )

    def _laser_lookup_rank_node_ids(self) -> list[int]:
        """EP rank -> node id, computed once via gloo collectives (mirrors
        parallel_state._node_count). All EP ranks reach this from
        _refresh_laser_locality_state symmetrically. Falls back to a single
        node when the distributed group is unavailable (unit tests)."""
        if self._laser_rank_node_ids_cache is not None:
            return self._laser_rank_node_ids_cache
        ep_size = int(getattr(self, "ep_size", 1))
        node_ids = [0] * ep_size
        if ep_size > 1:
            try:
                from vllm.distributed.parallel_state import in_the_same_node_as

                cpu_group = get_ep_group().cpu_group
                assignment = [-1] * ep_size
                next_node = 0
                for current_rank in range(ep_size):
                    if assignment[current_rank] != -1:
                        continue
                    same_node_flags = in_the_same_node_as(
                        cpu_group, source_rank=current_rank
                    )
                    for rank, is_same in enumerate(same_node_flags):
                        if is_same and assignment[rank] == -1:
                            assignment[rank] = next_node
                    next_node += 1
                node_ids = assignment
            except Exception:
                logger.warning_once(
                    "[%s] Could not determine node topology for LASER comm "
                    "tiers; assuming all EP ranks share one node.",
                    self.__class__.__name__,
                )
        self._laser_rank_node_ids_cache = node_ids
        return node_ids

    def _laser_expert_replica_rank_mask(
        self, device: torch.device
    ) -> torch.Tensor | None:
        """`[num_logical, ep_size]` bool: does logical expert ``e`` have an EPLB
        physical replica on EP rank ``r``. Returns ``None`` when EPLB is
        inactive, so callers fall back to the static linear/round-robin
        placement.

        Physical slots are statically partitioned to ranks in contiguous blocks
        (slot ``p`` -> rank ``p // num_local_physical``); EPLB rearranges which
        logical expert's weights occupy each slot, recorded in
        ``logical_to_physical_map``. A replicated hot expert therefore becomes
        local to several ranks -- the multi-owner nature every LASER variant
        must read instead of the single-owner linear formula."""
        if not getattr(self, "enable_eplb", False):
            return None
        l2p = getattr(self, "logical_to_physical_map", None)
        if l2p is None:
            return None
        ep_size = max(int(getattr(self, "ep_size", 1)), 1)
        if ep_size <= 1:
            return None
        num_local = max(int(self.global_num_experts) // ep_size, 1)
        l2p = l2p.to(device=device, dtype=torch.long)
        valid = l2p >= 0
        slot_rank = torch.div(
            l2p.clamp(min=0), num_local, rounding_mode="floor"
        ).clamp(max=ep_size - 1)
        num_logical = l2p.shape[0]
        mask = torch.zeros(
            (num_logical, ep_size), dtype=torch.bool, device=device
        )
        for r in range(ep_size):
            mask[:, r] = ((slot_rank == r) & valid).any(dim=1)
        return mask

    def _laser_maybe_refresh_for_eplb(self) -> None:
        """Recompute LASER's locality state when the live EPLB placement has
        changed since the last refresh, so ONLINE (non-frozen) EPLB composes
        with LASER without a freeze. A normal online rearrange updates
        logical_to_physical_map in place and never calls update_expert_map (that
        only fires on EEP resize), so the cached costs would otherwise go stale.
        The check is O(1) -- tensor identity + in-place version counter -- and
        the (heavier) recompute runs only on an actual change."""
        if not getattr(self, "enable_eplb", False):
            return
        l2p = getattr(self, "logical_to_physical_map", None)
        if l2p is None:
            return
        sig = (id(l2p), int(l2p._version))
        if sig != getattr(self, "_laser_eplb_map_sig", None):
            self._laser_eplb_map_sig = sig
            # A refresh driven from EplbState.rearrange() lands AFTER the
            # decode CUDA graphs were captured, and those graphs hold raw
            # pointers into the buffers below. Every lazy register_buffer in
            # _refresh_laser_locality_state is hasattr-guarded and fires at
            # layer init, so a post-capture refresh must only hit the
            # in-place copy_/fill_/zero_ branches. Verify that rather than
            # trust it: swapping a tensor object here would leave the graphs
            # reading freed memory, which fails silently as wrong routing.
            before = {
                name: buf.data_ptr()
                for name in _LASER_GRAPH_POINTER_BUFFERS
                if (buf := getattr(self, name, None)) is not None
            }
            self._refresh_laser_locality_state()
            for name, ptr in before.items():
                buf = getattr(self, name, None)
                if buf is None or buf.data_ptr() != ptr:
                    raise RuntimeError(
                        f"LASER buffer {name!r} was reallocated by an EPLB "
                        "locality refresh; CUDA graphs captured before this "
                        "point still point at the old storage. It must be "
                        "updated in place."
                    )
            # The memoized per-call plan and pb workspace signature may embed
            # placement-derived state; re-derive them after a rearrange.
            self._laser_call_plan_key = None
            self._laser_pb_ws_sig = None

    def _laser_apply_comm_tiers(
        self,
        local_experts: torch.Tensor,
        tiers: dict[str, float],
        out: torch.Tensor | None = None,
    ) -> None:
        """Fill `out` (default laser_locality_costs) with tier values per
        expert: local rank -> tiers['local'], same node ->
        tiers['intra_node'], other node -> tiers['inter_node']. Under EPLB each
        expert's cost is the MIN tier over its physical replicas (a hot expert
        replicated onto this rank/node is local/intra)."""
        costs = self.laser_locality_costs if out is None else out
        node_ids = self._laser_lookup_rank_node_ids()
        my_node = node_ids[int(getattr(self, "ep_rank", 0))]
        intra = tiers.get("intra_node", 1.0)
        inter = tiers.get("inter_node", intra)
        local = tiers.get("local", 0.0)

        replica_mask = self._laser_expert_replica_rank_mask(costs.device)
        if replica_mask is not None:
            n = replica_mask.shape[0]
            node_tensor = torch.tensor(
                node_ids, device=costs.device, dtype=torch.long
            )
            same_node = node_tensor == my_node  # [ep_size]
            has_local = replica_mask[:, int(getattr(self, "ep_rank", 0))]
            has_intra = (replica_mask & same_node.unsqueeze(0)).any(dim=1)
            costs.fill_(inter)
            costs[:n].masked_fill_(has_intra, intra)
            costs[:n].masked_fill_(has_local, local)
            return

        expert_ids = torch.arange(
            self.global_num_experts, device=costs.device, dtype=torch.long
        )
        owner_ranks = self._laser_expert_owner_ranks(expert_ids)
        owner_nodes = torch.tensor(
            node_ids, device=costs.device, dtype=torch.long
        )[owner_ranks]
        costs.fill_(inter)
        costs.masked_fill_(owner_nodes == my_node, intra)
        costs.masked_fill_(local_experts, local)

    def _laser_resolved_freeze_slots(self, top_k: int) -> int:
        """Frozen slot count, resolving comm-tail's 0.75 fraction of top_k."""
        if not self._laser_freeze_auto:
            return min(self._laser_freeze_top_slots, max(top_k - 1, 0))
        return min(max(int(round(0.75 * top_k)), 1), max(top_k - 1, 0))

    def _laser_refresh_call_plan(self, topk: int, num_experts: int) -> None:
        """Memoize the layer-static per-call routing parameters.

        Everything here depends only on (topk, num_experts), the config, and
        the expert map — all fixed between routing-plan rebuilds — yet used to
        be re-derived by every routing call of every layer, which runs eagerly
        per step under DeepEP HT. The one M-dependent quantity (the legacy
        dynamic-load penalty scale) stays in the caller; the None sentinel in
        the penalty slot selects it. _laser_rebuild_routing_plan clears the
        key, so expert-map and config changes re-derive the plan.

        Penalty-scale rationale (kept from the inline derivation): with
        continuous integrated cost the per-expert values are quantized
        buckets, and with hierarchical tiers or the binary comm cost the tier
        gap is >= 1 versus a score range <= 1 — in all three cases the fixed
        LASER_COMM_TIER_SEPARATION keeps the additive sort key exactly
        lexicographic while preserving full fp32 score resolution for
        within-tier tie-breaking. The legacy huge dynamic scale (bias * 1e6 /
        expected load) quantizes fp32 scores inside the key and defeats score
        tie-breaking, so it survives only for the legacy load-penalty mode.
        """
        c_param = max(topk, min(self._laser_max_candidates, num_experts))
        m_param = max(topk, min(self._laser_m_choices, c_param))
        pb_c_param = max(
            topk, min(self._laser_post_balance_max_candidates, num_experts)
        )
        pb_m_param = max(
            topk, min(self._laser_post_balance_m_choices, pb_c_param)
        )
        use_all = self._laser_comm_cost_only and m_param >= c_param
        pb_needs_subsample = (
            self._laser_post_balance and pb_m_param < pb_c_param
        )
        if (
            self._laser_comm_cost_continuous
            or self._laser_comm_tiers is not None
            or self._laser_dynamic_load_scale == 0.0
        ):
            penalty_scale_static = LASER_COMM_TIER_SEPARATION
        else:
            penalty_scale_static = None
        minimize_fanout = self._laser_minimize_fanout and topk > 1
        fanout_source_rank = self._laser_current_expert_locality_rank()
        virtual_ranks = self._laser_comm_virtual_ranks
        if virtual_ranks > 1:
            # Unused under token locality (the op reads each token's owner),
            # but the physical rank id may sit outside the virtual domain the
            # op range-checks against, and fanout_num_ranks must describe the
            # same rank domain the locality map now uses.
            fanout_source_rank = 0
            fanout_num_ranks = virtual_ranks
        elif self.dp_size > 1 and self.ep_size % self.dp_size == 0:
            fanout_num_ranks = int(self.dp_size)
        else:
            fanout_num_ranks = int(self.ep_size)
        self._laser_call_plan = (
            c_param,
            m_param,
            pb_c_param,
            pb_m_param,
            use_all,
            pb_needs_subsample,
            penalty_scale_static,
            minimize_fanout,
            fanout_source_rank,
            fanout_num_ranks,
            self._laser_resolved_freeze_slots(topk),
        )
        self._laser_call_plan_key = (topk, num_experts)

    def _laser_pb_op_refs(self, device):
        """Resolve the post-balance expert-rank map and (when tuner-driven)
        the device capacity scalar, shared by the fast and chunked op calls.
        None values disable the corresponding op behavior."""
        pb_expert_ranks = None
        if self._laser_post_balance:
            pb_expert_ranks = self._laser_expert_ep_ranks_i32_ref
            if (
                pb_expert_ranks is None
                or pb_expert_ranks.device != device
            ):
                pb_expert_ranks = self._laser_runtime_buffer(
                    "laser_expert_ep_ranks_i32",
                    device,
                )
                self._laser_expert_ep_ranks_i32_ref = pb_expert_ranks
        pb_capacity = None
        if self._laser_post_balance_tuned:
            pb_capacity = self._laser_post_balance_capacity_ref
            if pb_capacity is None or pb_capacity.device != device:
                pb_capacity = self._laser_runtime_buffer(
                    "laser_post_balance_capacity",
                    device,
                )
                self._laser_post_balance_capacity_ref = pb_capacity
        return pb_expert_ranks, pb_capacity

    @property
    def _laser_comm_virtual_ranks(self) -> int:
        """Virtual EP-rank count for the comm cost, or 0 when disabled.

        Read straight off the config rather than cached on the plan: the
        locality buffers are refreshed before the routing plan is built.
        """
        cfg = getattr(self, "laser_config", None)
        ranks = int(getattr(cfg, "comm_virtual_ranks", 0) or 0)
        return ranks if ranks > 1 else 0

    @property
    def _laser_comm_virtual_gpus_per_node(self) -> int:
        cfg = getattr(self, "laser_config", None)
        return max(int(getattr(cfg, "comm_virtual_gpus_per_node", 1) or 1), 1)

    def _laser_virtual_token_owner_ranks(
        self, num_rows: int, device: torch.device
    ) -> torch.Tensor:
        """Round-robin token -> virtual EP rank, matching the offline replay.

        The physical DP ranks are a handful of the virtual ranks, so reusing
        them would let one virtual node's experts serve the whole batch and
        would bias locality and accuracy together.
        """
        return (
            torch.arange(num_rows, device=device, dtype=torch.int32)
            % self._laser_comm_virtual_ranks
        )

    def _refresh_laser_locality_state(self):
        if not hasattr(self, "laser_locality_costs"):
            return

        self.laser_locality_costs.zero_()
        self.laser_locality_enabled = False

        # Expert -> owning EP rank, for rank-granularity load aggregation
        # (int64: scatter_add_/gather index). Unlike
        # laser_expert_locality_ranks this is never DP-collapsed — the
        # compute straggler is the physical EP rank. Registered lazily so
        # pre-existing LaserRoutingMixin hosts (tests) need no new setup.
        ep_owner_ranks = self._laser_expert_owner_ranks(
            torch.arange(
                self.global_num_experts,
                device=self.laser_locality_costs.device,
                dtype=torch.long,
            )
        )
        pb_replica_mask = self._laser_expert_replica_rank_mask(
            ep_owner_ranks.device
        )
        l2p = getattr(self, "logical_to_physical_map", None)
        if pb_replica_mask is not None and l2p is not None:
            # EPLB: attribute each logical expert's load to the replica rank its
            # tokens actually reach. Every token in a pb launch is owned by this
            # rank; its dispatch goes to the LOCAL replica when one exists, else
            # to the OWNER-RANK-based replica (ep_rank % count) that
            # eplb_map_to_physical_and_record picks. Indexing logical_to_physical_map
            # the SAME way makes this per-expert owner map match dispatch EXACTLY
            # at any EP size. The old lowest-index (argmax) fallback mis-attributed
            # a replicated expert's non-local load at EP>2 -- dispatch sprays it
            # across replicas, so pb saw a phantom imbalance and shed against
            # reality (validated: it made actual rank imbalance WORSE at EP>=4).
            # Feeding the matched owner to the in-kernel rank-load count
            # (laserPostBalanceCount) keeps pb correct with no kernel change.
            device = ep_owner_ranks.device
            ep_size = max(int(getattr(self, "ep_size", 1)), 1)
            num_local = max(int(self.global_num_experts) // ep_size, 1)
            my_rank = int(getattr(self, "ep_rank", 0))
            l2p_dev = l2p.to(device=device, dtype=torch.long)
            n = l2p_dev.shape[0]
            # Valid replica slots are packed at the front of each row (phyrank
            # order), so ep_rank % count indexes a valid slot -- the same slot
            # dispatch's replica_indices selects for the non-local case.
            count = (l2p_dev >= 0).sum(dim=1).clamp(min=1)
            owner_idx = torch.remainder(
                torch.full_like(count, my_rank), count
            )
            chosen_slot = l2p_dev.gather(
                1, owner_idx.unsqueeze(1)
            ).squeeze(1).clamp(min=0)
            chosen_rank = torch.div(
                chosen_slot, num_local, rounding_mode="floor"
            ).clamp(max=ep_size - 1)
            has_local = pb_replica_mask[:, my_rank]
            resolved = torch.where(
                has_local,
                torch.full_like(chosen_rank, my_rank),
                chosen_rank,
            ).to(dtype=ep_owner_ranks.dtype)
            ep_owner_ranks = ep_owner_ranks.clone()
            ep_owner_ranks[:n] = resolved

        if hasattr(self, "laser_expert_locality_ranks"):
            # Token-locality consumers (AgRs dispatch, minimize_fanout) must
            # see the rank a token's assignment would actually REACH. Under
            # EPLB that is the dispatch-matched owner computed above (the
            # local replica when one exists, else the ep_rank % count
            # replica); filling from the static owner formula here was the
            # EPLB-blind gap left open when the rearrange-driven refresh
            # landed, and rank-pinned placement would widen it.
            expert_ids = torch.arange(
                self.global_num_experts,
                device=ep_owner_ranks.device,
                dtype=torch.long,
            )
            expert_locality_ranks = ep_owner_ranks
            if self.dp_size > 1 and self.ep_size % self.dp_size == 0:
                ranks_per_dp = max(int(self.ep_size) // int(self.dp_size), 1)
                expert_locality_ranks = torch.div(
                    expert_locality_ranks,
                    ranks_per_dp,
                    rounding_mode="floor",
                ).clamp(max=int(self.dp_size) - 1)
            virtual_ranks = self._laser_comm_virtual_ranks
            if virtual_ranks > 1:
                # Same linear placement the offline replay uses:
                # expert e -> floor(e * V / E). Replaces the DP-collapsed
                # physical map above, which this mode is deliberately
                # standing in for.
                n_experts = int(self.global_num_experts)
                expert_locality_ranks = torch.div(
                    expert_ids * virtual_ranks, n_experts, rounding_mode="floor"
                ).clamp(max=virtual_ranks - 1)
            self.laser_expert_locality_ranks.copy_(
                expert_locality_ranks.to(dtype=torch.int32),
            )

        # VLLM_LASER_PB_VIRTUAL_RANKS: pretend the experts are spread over N
        # ranks for the POST-BALANCE stage only. Physical dispatch, locality
        # costs and RF are untouched -- this re-partitions the expert->rank map
        # the capacity rule reads, so an EP=8 rank-load distribution can be
        # driven on a 2-GPU box. At EP=2 measured rank imbalance is 1.03-1.15,
        # mostly under the 1.1 capacity factor, so post-balance almost never
        # fires; more ranks means fewer experts per rank, less averaging, and a
        # genuinely loaded rank for the water-fill to shed from.
        virtual = _laser_pb_virtual_ranks()
        if virtual > 1:
            n = int(self.global_num_experts)
            per_rank = max(n // virtual, 1)
            ep_owner_ranks = torch.clamp(
                torch.div(ep_owner_ranks.new_tensor(range(n)), per_rank,
                          rounding_mode="floor"),
                max=virtual - 1,
            ).to(dtype=torch.long)
        if hasattr(self, "laser_expert_ep_ranks"):
            self.laser_expert_ep_ranks.copy_(ep_owner_ranks)
        else:
            self.register_buffer(
                "laser_expert_ep_ranks",
                ep_owner_ranks,
                persistent=False,
            )
        self._laser_expert_ep_ranks_ref = None
        # int32 sibling of laser_expert_ep_ranks: the post-balance CUDA op
        # reads owner ranks as int32 [num_experts] (the int64 buffer above is
        # kept for scatter_add_/gather index math).
        ep_owner_ranks_i32 = ep_owner_ranks.to(dtype=torch.int32)
        if hasattr(self, "laser_expert_ep_ranks_i32"):
            self.laser_expert_ep_ranks_i32.copy_(ep_owner_ranks_i32)
        else:
            self.register_buffer(
                "laser_expert_ep_ranks_i32",
                ep_owner_ranks_i32,
                persistent=False,
            )
        self._laser_expert_ep_ranks_i32_ref = None

        # Continuous-mode state (lazily registered like the buffer above).
        # laser_comm_base_costs holds the raw (unquantized) comm costs;
        # laser_load_ema is the cross-step popularity EMA and deliberately
        # survives refreshes: expert identity is stable across expert-map
        # updates, only ownership moves.
        if hasattr(self, "laser_comm_base_costs"):
            self.laser_comm_base_costs.zero_()
        else:
            self.register_buffer(
                "laser_comm_base_costs",
                torch.zeros(
                    self.global_num_experts,
                    dtype=torch.float32,
                    device=self.laser_locality_costs.device,
                ),
                persistent=False,
            )
        self._laser_comm_base_costs_ref = None
        if not hasattr(self, "laser_load_ema"):
            self.register_buffer(
                "laser_load_ema",
                torch.zeros(
                    self.global_num_experts,
                    dtype=torch.float32,
                    device=self.laser_locality_costs.device,
                ),
                persistent=False,
            )
        self._laser_load_ema_ref = None
        # The EMA weight lives in device memory so captured CUDA graphs
        # read the LIVE value at replay — this is what lets the online
        # tuner retarget lambda between steps without re-capturing.
        # Refresh resets it to the config value; an active tuner rewrites
        # it at every epoch boundary anyway.
        ema_weight_value = self._laser_resolved_ema_weight()
        if hasattr(self, "laser_ema_weight"):
            self.laser_ema_weight.fill_(ema_weight_value)
        else:
            self.register_buffer(
                "laser_ema_weight",
                torch.full(
                    (1,),
                    ema_weight_value,
                    dtype=torch.float32,
                    device=self.laser_locality_costs.device,
                ),
                persistent=False,
            )
        self._laser_ema_weight_buf_ref = None
        # Post-balance capacity factor in device memory, mirroring
        # laser_ema_weight: captured CUDA graphs read the LIVE value at replay,
        # so the online tuner can retarget it between steps without recapturing.
        # Seeded with the config factor; when the tuner will drive it,
        # _laser_rebuild_routing_plan resets it to +inf (post-balance off) so an
        # un-applied/deactivated tuner is a no-op rather than a surprise rebalance.
        pb_capacity_value = float(
            getattr(self.laser_config, "post_balance_capacity_factor", 1.1)
        )
        if hasattr(self, "laser_post_balance_capacity"):
            self.laser_post_balance_capacity.fill_(pb_capacity_value)
        else:
            self.register_buffer(
                "laser_post_balance_capacity",
                torch.full(
                    (1,),
                    pb_capacity_value,
                    dtype=torch.float32,
                    device=self.laser_locality_costs.device,
                ),
                persistent=False,
            )
        self._laser_post_balance_capacity_ref = None
        # EMA decay in device memory (mirrors laser_ema_weight) so the
        # tuner's load_decay arms retarget it without re-capture; only read
        # by the EMA update when decay is actually tuned (see
        # _laser_update_load_ema).
        decay_value = float(getattr(self.laser_config, "load_decay", 0.9))
        if hasattr(self, "laser_ema_decay"):
            self.laser_ema_decay.fill_(decay_value)
        else:
            self.register_buffer(
                "laser_ema_decay",
                torch.full(
                    (1,),
                    decay_value,
                    dtype=torch.float32,
                    device=self.laser_locality_costs.device,
                ),
                persistent=False,
            )
        self._laser_ema_decay_buf_ref = None

        enable_locality = self._laser_locality_requested()
        use_all2all_kernels = self._laser_use_all2all_kernels()
        if enable_locality and not use_all2all_kernels:
            logger.warning_once(
                "[%s] LASER locality is enabled but inactive because the "
                "current MoE parallel mode does not use DP+EP all-to-all "
                "kernels. Routing remains rank-consistent.",
                self.__class__.__name__,
            )

        expert_map = getattr(self, "expert_map", None)
        self._laser_comm_tiers = None
        continuous = self._laser_continuous_enabled()
        if enable_locality and use_all2all_kernels and expert_map is not None:
            expert_map = expert_map[:self.global_num_experts].to(
                device=self.laser_locality_costs.device,
            )
            local_experts = expert_map != -1
            replica_mask = self._laser_expert_replica_rank_mask(
                local_experts.device
            )
            if replica_mask is not None:
                # EPLB: expert_map above is the static physical-contiguous map,
                # blind to EPLB's logical->physical rearrangement. A logical
                # expert is local iff any of its physical replicas sits on this
                # rank; override so the binary/continuous fills below (and every
                # LASER variant) read the live multi-owner placement.
                local_experts = torch.zeros_like(local_experts)
                n = replica_mask.shape[0]
                local_experts[:n] = replica_mask[
                    :, int(getattr(self, "ep_rank", 0))
                ]
            if continuous:
                # Raw continuous costs; _laser_comm_tiers stays None so the
                # ordinal token-tier machinery remains inert.
                self._laser_fill_continuous_comm_base(local_experts)
            else:
                tiers = self._laser_resolve_comm_tiers()
                if tiers is None:
                    self.laser_locality_costs.fill_(1.0)
                    self.laser_locality_costs.masked_fill_(local_experts, 0.0)
                else:
                    self._laser_apply_comm_tiers(local_experts, tiers)
                    self._laser_comm_tiers = tiers
            self.laser_locality_enabled = True

        if continuous:
            # Static cost buckets: round(raw / quantum). This is what the
            # kernels consume when the EMA term is off; with the EMA on,
            # laser_routing assembles the full integrated cost per step.
            quantum = float(getattr(self.laser_config, "cost_quantum", 0.0625))
            if quantum > 0.0:
                self.laser_locality_costs.copy_(self.laser_comm_base_costs)
                self.laser_locality_costs.div_(quantum).round_()

        # Loud guard: a comm arm whose locality cost vector is inert routes
        # score-only -- freeze_top_slots/locality_stratified_pool then
        # concentrate the freed slots on globally popular experts instead of
        # local ones. This is the silent state behind serving remote
        # fractions reading ~0.485 against the op's 0.333 on identical
        # configs. Never fatal: warn and keep serving.
        if enable_locality and use_all2all_kernels:
            if not self.laser_locality_enabled:
                logger.warning(
                    "[%s] LASER locality requested but the cost vector was "
                    "not filled at refresh (expert_map missing); comm-aware "
                    "routing is INERT for this layer.",
                    self.__class__.__name__,
                )
            elif not continuous and not bool(
                torch.any(self.laser_locality_costs != 0.0).item()
            ):
                logger.warning(
                    "[%s] LASER locality_costs all zero after refresh; "
                    "comm-aware routing is INERT for this layer.",
                    self.__class__.__name__,
                )
        if envs.VLLM_LASER_DEBUG_LOCALITY:
            logger.info(
                "[laser-locality] %s enable=%s all2all=%s expert_map=%s "
                "enabled=%s cost_sum=%.3f tiers=%s",
                getattr(self, "layer_name", self.__class__.__name__),
                enable_locality,
                use_all2all_kernels,
                expert_map is not None,
                self.laser_locality_enabled,
                float(self.laser_locality_costs.sum().item()),
                self._laser_comm_tiers,
            )

        # Baselines for the tuner's locality_scale arms: pristine copies of
        # the freshly refreshed cost buffers. Reapply the current scale so
        # a mid-run refresh (e.g. an expert-map update) keeps the active
        # arm's rescaling instead of silently reverting it.
        self._laser_snapshot_locality_bases()
        if self._laser_locality_scale != 1.0:
            self._laser_apply_locality_scale()

        self._laser_rebuild_routing_plan()

    def _laser_fill_continuous_comm_base(
        self,
        local_experts: torch.Tensor,
    ) -> None:
        """Raw continuous comm costs into laser_comm_base_costs.

        Preference order: measured pairwise p2p matrix from the profile
        (this rank's row of the normalized round-trip matrix, capturing
        real link asymmetries) > continuous tier values (inline tiers, or
        derived from the profile's measured tier magnitudes) > node-aware
        default tiers (local 0 / intra 0.5 / inter 1.0, using the
        automatically detected rank->node map) when EP spans multiple
        nodes > binary local/remote on a single node (where binary is
        exact)."""
        cfg = self.laser_config
        comm_base = self.laser_comm_base_costs
        inline_tiers = getattr(cfg, "comm_cost_tiers", None)
        profile_path = getattr(cfg, "comm_cost_profile", None)

        if inline_tiers is None and profile_path:
            matrix = load_comm_cost_pair_matrix(profile_path)
            if matrix is not None:
                ep_size = max(int(self.ep_size), 1)
                if len(matrix) == ep_size:
                    row = torch.tensor(
                        matrix[int(getattr(self, "ep_rank", 0))],
                        dtype=torch.float32,
                        device=comm_base.device,
                    )
                    # Diagonal is 0, so local experts cost 0 by construction.
                    torch.gather(
                        row,
                        0,
                        self.laser_expert_ep_ranks,
                        out=comm_base,
                    )
                    return
                logger.warning_once(
                    "[%s] comm-cost profile pairwise matrix was measured at "
                    "world size %d but ep_size is %d; falling back to tier "
                    "magnitudes.",
                    self.__class__.__name__,
                    len(matrix),
                    max(int(self.ep_size), 1),
                )

        tiers = self._laser_resolve_comm_tiers()
        if tiers is None:
            # Node membership is detected automatically (gloo collectives);
            # only the cost magnitudes need measurement. Across nodes, an
            # unmeasured 0/0.5/1.0 hierarchy beats pretending every remote
            # link costs the same; on a single node binary IS exact.
            node_ids = self._laser_lookup_rank_node_ids()
            if len(set(node_ids)) > 1:
                tiers = {
                    "local": 0.0,
                    "intra_node": 0.5,
                    "inter_node": 1.0,
                }
                logger.info_once(
                    "[%s] comm_cost_continuous with no profile or tiers on "
                    "a multi-node EP group: using detected node topology "
                    "with default magnitudes local=0/intra=0.5/inter=1.0. "
                    "Run profile_comm_cost.py for measured costs.",
                    self.__class__.__name__,
                )
        if tiers is None:
            comm_base.fill_(1.0)
            comm_base.masked_fill_(local_experts, 0.0)
        else:
            self._laser_apply_comm_tiers(local_experts, tiers, out=comm_base)

    def _laser_rebuild_routing_plan(self):
        """Precompute the per-call invariants read by laser_routing().

        The routing entrypoint runs on every MoE layer forward, so config,
        environment, and parallel-topology lookups are folded into plain
        instance attributes here. Called from _refresh_laser_locality_state
        so expert-map updates recompute the locality-dependent flags.
        """
        cfg = self.laser_config
        ema_load_only = self._laser_ema_load_only()
        if ema_load_only:
            if getattr(cfg, "enable_locality", None) is True:
                raise ValueError(
                    "load_ema_only routes with no comm term; remove "
                    "enable_locality: true (or drop load_ema_only)"
                )
            if (
                getattr(cfg, "comm_cost_tiers", None) is not None
                or getattr(cfg, "comm_cost_profile", None)
            ):
                raise ValueError(
                    "load_ema_only routes with no comm term; "
                    "comm_cost_tiers/comm_cost_profile have no effect — "
                    "remove them (or drop load_ema_only)"
                )
        # post_balance_only == "plain top-k assignment, then balance within
        # the configured LASER candidate pool": a self-contained mode whose
        # first-stage assignment must stay plain top-k, so it is incompatible
        # with comm/load terms that reshape that assignment.
        post_balance_only = bool(getattr(cfg, "post_balance_only", False))
        self._laser_post_balance_only = post_balance_only
        if post_balance_only:
            if ema_load_only:
                raise ValueError(
                    "post_balance_only and load_ema_only are mutually "
                    "exclusive routing modes; pick one"
                )
            if getattr(cfg, "enable_locality", None) is True:
                raise ValueError(
                    "post_balance_only assigns plain top-k with no comm term; "
                    "remove enable_locality: true (or drop post_balance_only)"
                )
            if (
                getattr(cfg, "comm_cost_tiers", None) is not None
                or getattr(cfg, "comm_cost_profile", None)
            ):
                raise ValueError(
                    "post_balance_only assigns plain top-k with no comm term; "
                    "comm_cost_tiers/comm_cost_profile have no effect — "
                    "remove them (or drop post_balance_only)"
                )
            if (
                bool(getattr(cfg, "comm_cost_continuous", False))
                or float(getattr(cfg, "load_ema_weight", 0.0)) > 0.0
            ):
                raise ValueError(
                    "post_balance_only assigns plain top-k with no load-EMA "
                    "term; remove comm_cost_continuous/load_ema_weight (or "
                    "drop post_balance_only)"
                )
        # load_ema_only / post_balance_only imply single-launch
        # batch-preserving routing. comm_tail_only is a comm-aware mode, so it
        # implies the comm-only launch too.
        comm_cost_only = (
            bool(getattr(cfg, "comm_cost_only", False))
            or ema_load_only
            or post_balance_only
            or bool(getattr(cfg, "comm_tail_only", False))
        )
        self._laser_comm_cost_only = comm_cost_only
        self._laser_is_random_mode = cfg.mode == LaserMode.RANDOM
        self._laser_log_metrics = bool(cfg.log_metrics)
        # Unlike log_metrics this does NOT enter _laser_fast_path_static_ok:
        # the stats are derived from the final topk_ids on whichever path
        # ran, so monitoring never changes the code path being measured.
        self._laser_log_routing_stats = bool(
            getattr(cfg, "log_routing_stats", False)
        )
        self._laser_epsilon_high = float(cfg.epsilon_high)
        self._laser_t_fix = float(cfg.t_fix)
        t_fix_reference = getattr(cfg, "t_fix_reference", "top1")
        if t_fix_reference not in ("top1", "topk"):
            raise ValueError(
                f"t_fix_reference must be 'top1' or 'topk', "
                f"got {t_fix_reference!r}"
            )
        self._laser_t_fix_use_topk = t_fix_reference == "topk"
        self._laser_chunk_size = int(getattr(cfg, "chunk_size", 0))
        configured_max_candidates = int(cfg.max_candidates)
        self._laser_max_candidates = configured_max_candidates
        configured_m_choices = int(cfg.m_choices)
        self._laser_m_choices = configured_m_choices
        self._laser_post_balance_max_candidates = configured_max_candidates
        self._laser_post_balance_m_choices = configured_max_candidates
        if post_balance_only:
            # Force a plain top-k assignment, while preserving the configured
            # LASER candidate width for the post-balance move pool. The CUDA op
            # takes these as separate parameters.
            self._laser_max_candidates = 1
            self._laser_m_choices = 1
            self._laser_post_balance_m_choices = configured_m_choices
        load_granularity = getattr(cfg, "load_granularity", "ep_rank")
        if load_granularity not in ("expert", "ep_rank"):
            raise ValueError(
                f"load_granularity must be 'expert' or 'ep_rank', "
                f"got {load_granularity!r}"
            )
        self._laser_load_use_ep_rank = (
            load_granularity == "ep_rank"
            and int(getattr(self, "ep_size", 1)) > 1
        )
        # Post-balancing: hard rank rebalance after assignment (see
        # LaserConfig.post_balance). Only meaningful with real EP (ep_size >
        # 1), and only wired into the single-launch comm-only CUDA fast path
        # below — a chunked call sees a token subset and cannot compute
        # global per-rank load. Rank granularity is the physical EP rank.
        ep_size = int(getattr(self, "ep_size", 1))
        post_balance_factor = float(
            getattr(cfg, "post_balance_capacity_factor", 1.1)
        )
        if post_balance_factor < 1.0:
            raise ValueError(
                "post_balance_capacity_factor must be >= 1.0, got "
                f"{post_balance_factor}"
            )
        self._laser_post_balance = (
            (bool(getattr(cfg, "post_balance", False)) or post_balance_only)
            and ep_size > 1
        )
        self._laser_post_balance_factor = post_balance_factor
        # Virtual-rank override (see _laser_pb_virtual_ranks): the capacity
        # rule divides by this rank count, so it must match the expert->rank
        # map built in _refresh_laser_locality_state.
        _pb_virtual = _laser_pb_virtual_ranks()
        self._laser_post_balance_num_ranks = (
            _pb_virtual if _pb_virtual > 1 else ep_size
        )
        if _pb_virtual > 1 and self._laser_post_balance:
            logger.warning_once(
                "[%s] post-balance is simulating %d virtual EP ranks "
                "(physical ep_size=%d); dispatch and RF are unaffected.",
                self.__class__.__name__, _pb_virtual, ep_size,
            )
        # Two-rank floor: keyed on the rank domain the placement kernel
        # actually sees, so an ep_size=2 box running virtual ranks keeps its
        # configured factor (it has real alternative destinations) while a
        # genuine two-rank deployment is held off the degenerate boundary.
        if (
            self._laser_post_balance
            and self._laser_post_balance_num_ranks == 2
            and post_balance_factor < LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
        ):
            logger.warning_once(
                "[%s] post_balance_capacity_factor %.3f raised to %.3f: at "
                "two EP ranks the destination's room equals the source's "
                "excess identically, so placement degenerates into an "
                "O(m_choices^2) retry that moves nothing. Pass >= %.3f to "
                "silence this, or use more EP ranks for a tight capacity.",
                self.__class__.__name__, post_balance_factor,
                LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS,
                LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS,
            )
            post_balance_factor = LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
            self._laser_post_balance_factor = post_balance_factor
        # post_balance_only forces comm_cost_only, so this warns only when a
        # bare post_balance is set on a non-comm-only (chunked) config.
        if bool(getattr(cfg, "post_balance", False)) and not comm_cost_only:
            logger.warning_once(
                "[%s] post_balance is set but comm_cost_only is not; "
                "post-balancing only runs on the single-launch comm-only "
                "CUDA fast path and will be inactive here.",
                self.__class__.__name__,
            )
        self._laser_comm_cost_continuous = self._laser_continuous_enabled()
        # Fan-out is an incremental communication cost in first-stage routing.
        # It is intentionally inactive in post_balance_only, whose contract is
        # plain top-k before the independent balancing stage.
        self._laser_minimize_fanout = (
            bool(getattr(cfg, "minimize_fanout", True))
            and bool(self.laser_locality_enabled)
            and not post_balance_only
            and ep_size > 1
        )
        cost_quantum = float(getattr(cfg, "cost_quantum", 0.0625))
        if cost_quantum <= 0.0:
            raise ValueError(f"cost_quantum must be > 0, got {cost_quantum}")
        self._laser_cost_quantum = cost_quantum
        if float(getattr(cfg, "load_ema_weight", 0.0)) < 0.0:
            raise ValueError(
                "load_ema_weight must be >= 0, got "
                f"{getattr(cfg, 'load_ema_weight', 0.0)}"
            )
        ema_weight = self._laser_resolved_ema_weight()
        self._laser_ema_weight = ema_weight
        ema_decay = float(getattr(cfg, "load_decay", 0.9))
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(
                f"load_decay must be in [0, 1), got {ema_decay}"
            )
        self._laser_ema_decay = ema_decay
        # Pristine config decay: what tuner decay arms without an explicit
        # override run, and what deactivation restores.
        self._laser_config_ema_decay = ema_decay
        decay_buf = getattr(self, "laser_ema_decay", None)
        if decay_buf is not None:
            decay_buf.fill_(ema_decay)
        # An active tuner with a positive-lambda arm may raise lambda from
        # 0 at any epoch, so the assembly + EMA-update ops must be part of
        # the (captured) step whenever such an arm could tune this layer —
        # not only when the static config weight is positive. Lambda-0-only
        # arm sets (e.g. pb-off vs pb-on arbitration) never read the EMA
        # term, so they skip this per-step work entirely.
        tuner = get_laser_tuner()
        tuner_tunes_lambda = (
            tuner is not None and tuner.is_active and tuner.tunes_lambda
        )
        # ema_weight > 0 implies continuous mode (see
        # _laser_continuous_enabled), so the EMA term is never silently
        # ignored.
        self._laser_ema_enabled = self._laser_comm_cost_continuous and (
            ema_weight > 0.0 or tuner_tunes_lambda
        )
        # Lexicographic-safety invariant (ordinal mode only): locality
        # costs are small ordinal tiers (e.g. 0/1/2), never raw measured
        # latencies. The sort key score - locality_penalty_scale*cost with
        # the huge scale makes the cost tier strictly dominate the gating
        # score, which only breaks ties within a tier; sub-integer tier
        # gaps or huge tier values would collapse against float32
        # resolution. comm_cost_continuous keeps the same lexicographic
        # structure but generates the tiers automatically: the integrated
        # batch-preserving cost (comm + load-EMA) is quantized to
        # cost_quantum buckets, so cost still strictly dominates and the
        # score still only breaks ties. (The kernel-side two-key compare
        # that removes the load-term numeric blending entirely is a
        # planned follow-up.)
        load_scale_factor = float(cfg.load_scale_factor)
        self._laser_penalty_numerator = (
            float(getattr(cfg, "locality_bias", 1.0)) * load_scale_factor
        )
        self._laser_dynamic_load_scale = (
            0.0 if comm_cost_only else load_scale_factor
        )

        self._laser_debug_sync = envs.VLLM_LASER_DEBUG_SYNC
        self._laser_debug_validate = (
            envs.VLLM_LASER_VALIDATE_IDS
        )
        self._laser_torch_subsample_noise = (
            envs.VLLM_LASER_USE_TORCH_SUBSAMPLE_NOISE
        )
        # Random mode's select noise is generated inside the CUDA op (an empty
        # select_noise tensor selects it), which removes the per-layer
        # [num_tokens, num_experts] uniform_() fill and its TP/DP broadcast.
        # Setting this forces the dense tensor back, which also keeps random
        # mode off the single-launch fast path (that path has no broadcast).
        self._laser_torch_select_noise = (
            envs.VLLM_LASER_USE_TORCH_SELECT_NOISE
        )

        self._laser_needs_cross_rank_load_sync = (
            bool(getattr(self, "is_sequence_parallel", False))
            or self.dp_size > 1
            or getattr(self, "pcp_size", 1) > 1
        )

        compilation_config = getattr(
            getattr(self, "vllm_config", None),
            "compilation_config",
            None,
        )
        max_capture_size = getattr(
            compilation_config,
            "max_cudagraph_capture_size",
            None,
        )
        self._laser_min_scratch_rows = (
            int(max_capture_size) if max_capture_size is not None else 0
        )
        # Retain superseded scratch only when CUDA graphs can exist. Only an
        # explicit NONE mode disables retention; when the mode is unknown the
        # conservative (retaining) default stands.
        cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
        self._laser_graphs_possible = not (
            cudagraph_mode is not None
            and getattr(cudagraph_mode, "name", str(cudagraph_mode)) == "NONE"
        )

        moe_config = getattr(self, "moe_config", None)
        parallel_config = getattr(moe_config, "moe_parallel_config", None)
        all2all_backend = getattr(parallel_config, "all2all_backend", None)
        self._laser_token_locality_possible = (
            bool(self.laser_locality_enabled)
            and all2all_backend == "allgather_reducescatter"
            and self.dp_size > 1
            and self.ep_size % self.dp_size == 0
            # Token locality routes through the 3-scalar tier params, which
            # cannot carry the continuous per-expert cost vector; the
            # continuous mode uses static per-expert costs instead.
            and not self._laser_comm_cost_continuous
        )
        fanout_rank_count = (
            int(self.dp_size)
            if self._laser_token_locality_possible
            else ep_size
        )
        if self._laser_minimize_fanout and fanout_rank_count > 128:
            raise ValueError(
                "minimize_fanout supports at most 128 locality ranks, got "
                f"{fanout_rank_count}"
            )
        if (
            self._laser_comm_cost_continuous
            and bool(self.laser_locality_enabled)
            and all2all_backend == "allgather_reducescatter"
            and self.dp_size > 1
        ):
            logger.warning_once(
                "[%s] comm_cost_continuous disables token-level locality "
                "(AgRs DP+EP); continuous costs are applied per expert "
                "from this rank's view.",
                self.__class__.__name__,
            )

        # Token-locality hierarchical state: node ids per DP-collapsed rank
        # (a DP group's node is taken from its first EP rank) plus the tier
        # values, consumed by the CUDA op and the torch fallback.
        self._laser_token_rank_node_ids = None
        self._laser_token_tiers = (0.0, 1.0, 1.0)
        if (
            self._laser_comm_tiers is not None
            and self._laser_token_locality_possible
        ):
            tiers = self._laser_comm_tiers
            intra = tiers.get("intra_node", 1.0)
            inter = tiers.get("inter_node", intra)
            self._laser_token_tiers = (tiers.get("local", 0.0), intra, inter)
            virtual_ranks = self._laser_comm_virtual_ranks
            if virtual_ranks > 1:
                # The virtual partition is already in locality-rank
                # coordinates, so it is not DP-collapsed a second time.
                gpus_per_node = self._laser_comm_virtual_gpus_per_node
                dp_node_ids = [r // gpus_per_node for r in range(virtual_ranks)]
            else:
                node_ids = self._laser_lookup_rank_node_ids()
                ranks_per_dp = max(int(self.ep_size) // int(self.dp_size), 1)
                dp_node_ids = [
                    node_ids[d * ranks_per_dp] for d in range(int(self.dp_size))
                ]
            self._laser_token_rank_node_ids = torch.tensor(
                dp_node_ids,
                dtype=torch.int32,
                device=self.laser_locality_costs.device,
            )
            if getattr(self, "cuda_kernel", None) is None:
                logger.warning_once(
                    "[%s] Hierarchical comm-cost tiers with token locality "
                    "need the CUDA LASER kernel; the Triton fallback "
                    "degrades tiers to binary local/remote.",
                    self.__class__.__name__,
                )

        if self._laser_comm_tiers is not None:
            max_tier = max(self._laser_comm_tiers.values())
            if max_tier > 16.0:
                logger.warning_once(
                    "[%s] comm-cost tier value %.1f is large; combined with "
                    "load_scale_factor it may exhaust float32 score "
                    "resolution. Keep tiers small and ordinal (0/1/2).",
                    self.__class__.__name__,
                    max_tier,
                )

        # LASER comm-tail: comm-aware routing that only reroutes the tail of
        # top-k. One flag stands for the whole variant, as post_balance_only
        # does for LASER load.
        comm_tail_only = bool(getattr(cfg, "comm_tail_only", False))
        self._laser_comm_tail_only = comm_tail_only
        self._laser_freeze_top_slots = max(
            int(getattr(cfg, "freeze_top_slots", 0) or 0), 0
        )
        self._laser_stratified_pool = bool(
            getattr(cfg, "locality_stratified_pool", False)
        )
        self._laser_deterministic_pool_cut = bool(
            getattr(cfg, "deterministic_pool_cut", False)
        )
        self._laser_pb_accuracy_first = bool(
            getattr(cfg, "post_balance_accuracy_first", False)
        )
        # An unset freeze depth resolves per call, because the 0.75 fraction
        # needs top_k. A fixed count cannot serve both models: 4 guards 4 of
        # DeepSeek's 6 slots but only 4 of Qwen's 8, and the Qwen arm lost
        # accuracy accordingly.
        self._laser_freeze_auto = comm_tail_only and not self._laser_freeze_top_slots
        if comm_tail_only:
            self._laser_stratified_pool = True
            if self._laser_t_fix > 0.15:
                logger.warning_once(
                    "[%s] comm_tail_only with t_fix=%.3f: above ~0.15 the "
                    "candidate pool is too narrow for locality to choose from "
                    "and the inter-node reduction collapses toward top-k. "
                    "0.02-0.05 is the useful range.",
                    self.__class__.__name__,
                    self._laser_t_fix,
                )
        self._laser_fast_path_static_ok = (
            comm_cost_only
            # Random mode rides the fast path only with generated select
            # noise: the fast path does no collective, so a dense per-rank
            # noise tensor could not be kept identical across ranks.
            and not (
                self._laser_is_random_mode and self._laser_torch_select_noise
            )
            and not self._laser_log_metrics
            and not self._laser_debug_sync
            and not self._laser_debug_validate
            and self.tp_size == 1
        )

        if (
            self._laser_comm_virtual_ranks > 1
            and not self._laser_token_locality_possible
        ):
            # Without per-token locality the op scores against one rank's
            # costs, so a virtual partition would silently measure nothing.
            raise ValueError(
                "comm_virtual_ranks requires per-token locality (comm-only "
                "LASER on an all2all EP backend)"
            )
        if (
            self._laser_freeze_top_slots
            or self._laser_freeze_auto
            or self._laser_stratified_pool
        ) and not (
            self._laser_fast_path_static_ok
            and getattr(self, "cuda_kernel", None) is not None
        ):
            # Both rules live in the CUDA op. The torch route would drop them
            # silently and report numbers for a different algorithm — which
            # also means an op that never loaded must fail here, not at the
            # first routed batch.
            raise ValueError(
                "freeze_top_slots/locality_stratified_pool require the "
                "comm-only CUDA routing path (comm_cost_only, tp_size 1, no "
                "log_metrics/debug flags) and a loaded _moe_C.laser_routing op"
            )

        # Bind the overload directly: skips OverloadPacket dispatch per call.
        self._laser_cuda_op = (
            torch.ops._moe_C.laser_routing.default
            if getattr(self, "cuda_kernel", None) is not None
            else None
        )

        # Post-balance placement selects movers via an atomic per-rank counter,
        # so which tokens move is not identical across ranks. On a union-batch
        # DP+EP backend (allgather_reducescatter / naive: every rank routes the
        # same gathered batch and the results must match) that divergence would
        # corrupt the combine, so post-balance is disabled there — matching the
        # online tuner's union-batch deactivation. Rank-local backends (DeepEP)
        # route their own tokens, so per-rank differences are fine.
        union_batch_backend = (
            all2all_backend in ("allgather_reducescatter", "naive")
            and self.dp_size > 1
        )
        # PCP also all-gathers router rows before routing and reduce-scatters
        # afterward. Nondeterministic post-balance redirects would therefore
        # make the replicas disagree just like the DP union-batch backends.
        pcp_union_batch = int(getattr(self, "pcp_size", 1)) > 1
        union_batch = union_batch_backend or pcp_union_batch
        if union_batch and self._laser_post_balance:
            logger.warning_once(
                "[%s] post-balancing disabled on %s union routing: its mover "
                "selection is not rank-identical and would corrupt the "
                "union-batch combine.",
                self.__class__.__name__,
                all2all_backend if union_batch_backend else "PCP",
            )
        if union_batch:
            self._laser_post_balance = False
        # EPLB maps logical expert ids to physical replicas after the custom
        # router returns. Post-balance now reads the live logical->physical
        # placement: laser_expert_ep_ranks is filled from
        # logical_to_physical_map (_refresh_laser_locality_state), attributing
        # each logical expert's load to the replica rank its tokens reach, so
        # the rank-load the capacity rule sees is multi-owner-correct. Kept
        # enabled under EPLB. (Consistency assumes locality-aware replica
        # selection in eplb_map_to_physical_and_record.)
        # Post-balance tunability. Post-balance only runs on the single-launch
        # comm-only CUDA fast path, and only with real EP.
        self._laser_post_balance_capable = (
            self._laser_fast_path_static_ok
            and self._laser_cuda_op is not None
            and int(getattr(self, "ep_size", 1)) > 1
            and not union_batch
        )
        # When the online tuner has post-balance arms and this layer can run
        # them, keep post-balance ALWAYS launched (a captured CUDA graph's
        # structure is fixed, so an arm cannot add the kernels later) and let
        # arms drive the device capacity buffer — "off" arms just push the
        # capacity past the batch size. Seed the buffer at +inf so an
        # un-applied or deactivated tuner is a no-op rather than a surprise
        # rebalance.
        pb_tuner = get_laser_tuner()
        self._laser_post_balance_tuned = (
            pb_tuner is not None
            and pb_tuner.is_active
            and pb_tuner.tunes_post_balance
            and self._laser_post_balance_capable
        )
        if self._laser_post_balance_tuned:
            self._laser_post_balance = True
            self._laser_post_balance_factor = float("inf")
            if hasattr(self, "laser_post_balance_capacity"):
                self.laser_post_balance_capacity.fill_(float("inf"))
            self._laser_post_balance_capacity_ref = None
        # locality_scale arms rewrite the cost buffers from their snapshots;
        # meaningful whenever the comm term is active (genuinely reweighting
        # under comm_cost_continuous; only scale-0-vs-positive in ordinal
        # tier mode — see _laser_set_locality_scale).
        self._laser_locality_scale_tuned = (
            pb_tuner is not None
            and pb_tuner.is_active
            and getattr(pb_tuner, "tunes_locality_scale", False)
            and bool(self.laser_locality_enabled)
        )
        # load_decay arms take the buffer-driven EMA-update path; inert
        # unless the EMA term is in the captured step at all.
        self._laser_ema_decay_tuned = (
            pb_tuner is not None
            and pb_tuner.is_active
            and getattr(pb_tuner, "tunes_ema_decay", False)
            and self._laser_ema_enabled
        )
        # Everything the memoized per-call plan reads was (re)derived above.
        self._laser_call_plan_key = None
        self._laser_pb_ws_sig = None

    def _laser_use_token_locality(self) -> bool:
        return self._laser_token_locality_possible

    def _laser_current_token_locality_rank(self) -> int:
        dp_size = max(int(getattr(self, "dp_size", 1)), 1)
        if dp_size == 1:
            return 0

        ep_size = max(int(getattr(self, "ep_size", 1)), 1)
        if ep_size % dp_size == 0:
            ranks_per_dp = max(ep_size // dp_size, 1)
            ep_rank = int(getattr(self, "ep_rank", 0))
            return min(ep_rank // ranks_per_dp, dp_size - 1)

        return int(getattr(self, "dp_rank", 0))

    def _laser_current_expert_locality_rank(self) -> int:
        """Current rank in laser_expert_locality_ranks' coordinate system."""
        ep_size = max(int(getattr(self, "ep_size", 1)), 1)
        dp_size = max(int(getattr(self, "dp_size", 1)), 1)
        ep_rank = int(getattr(self, "ep_rank", 0))
        if dp_size > 1 and ep_size % dp_size == 0:
            ranks_per_dp = max(ep_size // dp_size, 1)
            return min(ep_rank // ranks_per_dp, dp_size - 1)
        return min(ep_rank, ep_size - 1)

    def _laser_token_owner_ranks(
        self,
        num_rows: int,
        device: torch.device,
        use_token_locality: bool | None = None,
    ) -> tuple[torch.Tensor, bool]:
        if use_token_locality is None:
            use_token_locality = self._laser_token_locality_possible

        sizes = None
        if use_token_locality:
            try:
                dp_metadata = get_forward_context().dp_metadata
                sizes = (
                    dp_metadata.get_chunk_sizes_across_dp_rank()
                    if dp_metadata is not None
                    else None
                )
            except AssertionError:
                sizes = None

            # Every layer of a step sees the same DP chunk sizes, so the
            # filled buffer and its signature are shared at class level: one
            # fill per (num_rows, sizes) change serves all layers, instead of
            # one refill per layer. A hit returns the previously filled view
            # directly; the backing scratch can only be reallocated by a
            # request with a different (num_rows, device), which also
            # overwrites the signature, so a matching signature implies the
            # view and its contents are live.
            signature = type(self)._laser_token_owner_ranks_signature
            if (
                sizes is not None
                and signature is not None
                and signature[0] == num_rows
                and signature[1] == device
                and signature[2] == sizes
            ):
                return signature[3], True

        cls = type(self)
        scratch_rows = self._laser_scratch_rows(num_rows, device)
        buf = cls._laser_token_owner_ranks_buf
        if (
            buf is None
            or buf.device != device
            or buf.numel() < scratch_rows
        ):
            if (
                device.type == "cuda"
                and torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError(
                    "LASER token-owner-rank scratch allocation would occur "
                    f"during CUDA graph capture: requested {scratch_rows} "
                    "rows"
                )
            if buf is not None and buf.is_cuda and self._laser_graphs_possible:
                cls._laser_retained_owner_ranks_bufs.append(buf)
            alloc = scratch_rows
            if buf is not None and buf.device == device:
                alloc = max(scratch_rows, buf.numel() * 2)
            buf = torch.empty((alloc,), dtype=torch.int32, device=device)
            cls._laser_token_owner_ranks_buf = buf
        token_owner_ranks = (
            buf if buf.numel() == num_rows else buf.narrow(0, 0, num_rows)
        )

        if not use_token_locality:
            return token_owner_ranks, False

        if sizes is None or len(sizes) != self.dp_size or sum(sizes) != num_rows:
            return token_owner_ranks, False

        start = 0
        for owner_rank, size in enumerate(sizes):
            if size > 0:
                token_owner_ranks.narrow(0, start, size).fill_(owner_rank)
            start += size

        # Copy sizes: the forward context may reuse or clear the list.
        cls._laser_token_owner_ranks_signature = (
            num_rows,
            device,
            list(sizes),
            token_owner_ranks,
        )
        return token_owner_ranks, True

    def update_expert_map(self):
        super().update_expert_map()
        self._refresh_laser_locality_state()

    def _laser_dynamic_load_scale_factor(self) -> float:
        return self._laser_dynamic_load_scale

    def _laser_normalized_loads_fraction(
        self,
        working_loads: torch.Tensor,
        normalized_loads: torch.Tensor,
        expected_load_per_expert: float,
    ) -> torch.Tensor:
        """Per-expert normalized load pressure for the sort key.

        "expert" granularity: count_e / expected_per_expert. "ep_rank"
        granularity: each expert is charged its owner rank's summed count
        normalized by the expected per-rank load — the compute straggler
        that sets step time is the slowest EP rank, not the hottest
        expert. All ops are fixed-shape writes into cached scratch, so
        both paths are CUDA-graph-capture safe once warmed up.
        """
        if not self._laser_load_use_ep_rank:
            return torch.div(
                working_loads,
                expected_load_per_expert,
                out=normalized_loads,
            )

        device = working_loads.device
        expert_ep_ranks = self._laser_get_expert_ep_ranks(device)
        rank_loads = self._get_laser_scratch(
            "_laser_rank_loads_cache",
            (max(int(self.ep_size), 1),),
            dtype=torch.float32,
            device=device,
        )
        rank_loads.zero_()
        rank_loads.scatter_add_(0, expert_ep_ranks, working_loads)
        torch.gather(rank_loads, 0, expert_ep_ranks, out=normalized_loads)
        experts_per_rank = self.global_num_experts / max(int(self.ep_size), 1)
        normalized_loads.div_(expected_load_per_expert * experts_per_rank)
        return normalized_loads

    def _laser_get_expert_ep_ranks(self, device: torch.device) -> torch.Tensor:
        expert_ep_ranks = self._laser_expert_ep_ranks_ref
        if expert_ep_ranks is None or expert_ep_ranks.device != device:
            expert_ep_ranks = self._laser_runtime_buffer(
                "laser_expert_ep_ranks",
                device,
            )
            self._laser_expert_ep_ranks_ref = expert_ep_ranks
        return expert_ep_ranks

    def _laser_assemble_cost_vector(self, device: torch.device) -> torch.Tensor:
        """Integrated batch-preserving cost buckets for this step:

            round((comm_base + load_ema_weight * ema_term) / cost_quantum)

        ema_term is the frozen cross-step popularity EMA, aggregated to
        EP-rank totals under load_granularity="ep_rank". Fixed-shape ops
        on cached buffers only, so the assembly is CUDA-graph safe and
        replays read the live EMA."""
        num_experts = self.global_num_experts
        comm_base = self._laser_comm_base_costs_ref
        if comm_base is None or comm_base.device != device:
            comm_base = self._laser_runtime_buffer(
                "laser_comm_base_costs",
                device,
            )
            self._laser_comm_base_costs_ref = comm_base
        ema = self._laser_load_ema_ref
        if ema is None or ema.device != device:
            ema = self._laser_runtime_buffer("laser_load_ema", device)
            self._laser_load_ema_ref = ema
        # Device-resident lambda: multiplied as a tensor (not a baked
        # Python float) so graph replays pick up tuner updates.
        ema_weight = self._laser_ema_weight_buf_ref
        if ema_weight is None or ema_weight.device != device:
            ema_weight = self._laser_runtime_buffer(
                "laser_ema_weight",
                device,
            )
            self._laser_ema_weight_buf_ref = ema_weight

        cost_vector = self._get_laser_scratch(
            "_laser_cost_vector_cache",
            (num_experts,),
            dtype=torch.float32,
            device=device,
        )
        if self._laser_load_use_ep_rank:
            expert_ep_ranks = self._laser_get_expert_ep_ranks(device)
            rank_ema = self._get_laser_scratch(
                "_laser_ema_rank_cache",
                (max(int(self.ep_size), 1),),
                dtype=torch.float32,
                device=device,
            )
            rank_ema.zero_()
            rank_ema.scatter_add_(0, expert_ep_ranks, ema)
            torch.gather(rank_ema, 0, expert_ep_ranks, out=cost_vector)
            experts_per_rank = (
                num_experts / max(int(self.ep_size), 1)
            )
            cost_vector.mul_(ema_weight)
            cost_vector.mul_(1.0 / experts_per_rank)
        else:
            torch.mul(ema, ema_weight, out=cost_vector)
        cost_vector.add_(comm_base)
        cost_vector.div_(self._laser_cost_quantum).round_()
        return cost_vector

    def _laser_set_ema_weight(self, value: float) -> None:
        """Runtime lambda update (used by the online tuner). Writes the
        device buffer that assembled cost vectors — including ones inside
        captured CUDA graphs — read at execution time. Must be called
        outside graph capture/replay, e.g. between engine steps."""
        value = float(value)
        if value < 0.0:
            raise ValueError(f"load_ema_weight must be >= 0, got {value}")
        self._laser_ema_weight = value
        buffer = getattr(self, "laser_ema_weight", None)
        if buffer is not None:
            buffer.fill_(value)

    def _laser_set_post_balance_capacity(self, value: float) -> None:
        """Runtime post-balance capacity-factor update (used by the online
        tuner's strategy arms). Writes the device buffer that the post-balance
        plan reads at execution time, including inside captured CUDA graphs.
        Must be called outside graph capture/replay. +inf disables
        post-balancing for the arm (cap is clamped past the batch size)."""
        value = float(value)
        if value < 0.0:
            raise ValueError(
                f"post_balance capacity must be >= 0, got {value}"
            )
        # The two-rank floor applies to tuner arms too: an arm that writes a
        # tight capacity at two ranks would reintroduce the degenerate
        # placement the plan rebuild just clamped away. +inf (pb off for the
        # arm) is unaffected, being far above the floor.
        if (
            self._laser_post_balance
            and int(getattr(self, "_laser_post_balance_num_ranks", 0)) == 2
            and value < LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
        ):
            logger.warning_once(
                "[%s] tuner post_balance capacity %.3f raised to the "
                "two-rank floor %.3f.",
                self.__class__.__name__, value,
                LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS,
            )
            value = LASER_PB_MIN_CAPACITY_FACTOR_TWO_RANKS
        self._laser_post_balance_factor = value
        buffer = getattr(self, "laser_post_balance_capacity", None)
        if buffer is not None:
            buffer.fill_(value)

    def _laser_set_locality_scale(self, value: float) -> None:
        """Runtime comm-term scale update (tuner locality_scale arms):
        rewrites the live cost buffers from their pristine baselines, so
        captured CUDA graphs read the rescaled costs at replay. Must be
        called outside graph capture/replay. Under comm_cost_continuous
        the raw comm base is rescaled BEFORE quantization, genuinely
        reweighting comm vs load; in ordinal tier mode any positive scale
        is order-preserving (cost lexicographically dominates score), so
        only 0.0 (comm term off) behaves differently from 1.0."""
        value = float(value)
        if value < 0.0:
            raise ValueError(f"locality_scale must be >= 0, got {value}")
        self._laser_locality_scale = value
        self._laser_apply_locality_scale()

    def _laser_apply_locality_scale(self) -> None:
        """Rebuild the live cost buffers = baseline x current scale. No-op
        until _laser_snapshot_locality_bases has run (refresh time)."""
        scale = float(self._laser_locality_scale)
        comm = getattr(self, "laser_comm_base_costs", None)
        comm_base = getattr(self, "laser_comm_base_costs_base", None)
        if comm is not None and comm_base is not None:
            comm.copy_(comm_base)
            if scale != 1.0:
                comm.mul_(scale)
        costs = getattr(self, "laser_locality_costs", None)
        costs_base = getattr(self, "laser_locality_costs_base", None)
        if costs is None or costs_base is None:
            return
        if (
            self._laser_comm_cost_continuous
            and comm is not None
            and comm_base is not None
            and self._laser_cost_quantum > 0.0
        ):
            # Mirror _refresh_laser_locality_state's static-bucket
            # derivation from the (rescaled) raw base.
            costs.copy_(comm)
            costs.div_(self._laser_cost_quantum).round_()
        else:
            costs.copy_(costs_base)
            if scale != 1.0:
                costs.mul_(scale)

    def _laser_snapshot_locality_bases(self) -> None:
        """Pristine copies of the cost buffers, the baselines that
        locality_scale arms rescale from. Registered (non-persistent) so
        they follow module device moves."""
        for live_name, base_name in (
            ("laser_locality_costs", "laser_locality_costs_base"),
            ("laser_comm_base_costs", "laser_comm_base_costs_base"),
        ):
            live = getattr(self, live_name, None)
            if live is None:
                continue
            base = getattr(self, base_name, None)
            if base is not None and base.shape == live.shape:
                base.copy_(live)
            else:
                self.register_buffer(
                    base_name,
                    live.detach().clone(),
                    persistent=False,
                )

    def _laser_set_ema_decay(self, value: float) -> None:
        """Runtime load-EMA decay update (tuner load_decay arms). Writes
        the device buffer the buffer-driven EMA update — including inside
        captured CUDA graphs — reads at execution time. Must be called
        outside graph capture/replay."""
        value = float(value)
        if not 0.0 <= value < 1.0:
            raise ValueError(f"load_decay must be in [0, 1), got {value}")
        self._laser_ema_decay = value
        buffer = getattr(self, "laser_ema_decay", None)
        if buffer is not None:
            buffer.fill_(value)

    def _laser_update_load_ema(
        self,
        topk_ids: torch.Tensor,
        num_rows: int,
        topk: int,
        device: torch.device,
    ) -> None:
        """Fold this call's finalized assignments into the cross-step
        popularity EMA (relative popularity: 1.0 = perfectly balanced
        expert). Runs after routing, so the EMA stays frozen while a
        batch routes — the metric remains batch-preserving."""
        ema = self._laser_load_ema_ref
        if ema is None or ema.device != device:
            ema = self._laser_runtime_buffer("laser_load_ema", device)
            self._laser_load_ema_ref = ema
        num_experts = self.global_num_experts
        counts = self._get_laser_scratch(
            "_laser_ema_counts_cache",
            (num_experts,),
            dtype=torch.float32,
            device=device,
        )
        counts.zero_()
        num_assignments = num_rows * topk
        scratch_len = self._laser_scratch_rows(num_rows, device) * topk
        flat_ids = self._get_laser_scratch(
            "_laser_ema_flat_ids_cache",
            (scratch_len,),
            dtype=torch.int64,
            device=device,
        ).narrow(0, 0, num_assignments)
        flat_ids.copy_(topk_ids.reshape(-1))
        ones_full = self._get_laser_scratch(
            "_laser_ema_ones_cache",
            (scratch_len,),
            dtype=torch.float32,
            device=device,
        )
        ones_key = (ones_full.data_ptr(), ones_full.numel())
        if self._laser_ema_ones_filled != ones_key:
            ones_full.fill_(1.0)
            self._laser_ema_ones_filled = ones_key
        ones = ones_full.narrow(0, 0, num_assignments)
        counts.scatter_add_(0, flat_ids, ones)
        if self._laser_ema_decay_tuned:
            # Buffer-driven decay (tuner load_decay arms): captured graphs
            # read the live value at replay, exactly like laser_ema_weight.
            # ema = d*ema + ((1-d) * E / assignments) * counts, with d from
            # the device buffer.
            decay_buf = self._laser_ema_decay_buf_ref
            if decay_buf is None or decay_buf.device != device:
                decay_buf = self._laser_runtime_buffer(
                    "laser_ema_decay",
                    device,
                )
                self._laser_ema_decay_buf_ref = decay_buf
            ema.mul_(decay_buf)
            ema.addcmul_(
                counts,
                1.0 - decay_buf,
                value=num_experts / max(num_assignments, 1),
            )
        else:
            decay = self._laser_ema_decay
            alpha = (1.0 - decay) * num_experts / max(num_assignments, 1)
            ema.mul_(decay).add_(counts, alpha=alpha)

    def _laser_update_routing_stats(
        self,
        topk_ids: torch.Tensor,
        M: int,
        topk: int,
        device: torch.device,
    ) -> None:
        """Accumulate routing statistics from the FINAL topk_ids into the
        cumulative laser_stats_* float64 counters.

        Pure tensor ops with no host sync: CUDA-graph-safe, and it runs on
        every routing path (including the single-launch comm-only fast
        path, which the log_metrics block cannot observe without disabling
        it). The counters are monotonic so DP-chunked calls and multiple
        forwards per step accumulate; the laser stats logger snapshots them
        between engine steps and reports interval deltas.

        Rows counted are `_laser_active_rows(M)`: exact in eager mode, but
        baked at capture time inside CUDA graphs (== padded M there), so
        replayed padding rows are included. The stats logger records true
        scheduled-token counts alongside for reference.
        """
        rows = self._laser_active_rows(M)
        if rows <= 0:
            return
        num_assignments = rows * topk
        scratch_len = self._laser_scratch_rows(rows, device) * topk
        # Final ids are valid expert ids on every production path; the
        # in-place clamp on a persistent scratch is a cheap guard so a
        # sentinel could never corrupt the scatter, without the two fresh
        # per-call allocations the .to() + clamp pair used to make.
        safe_ids = self._get_laser_scratch(
            "_laser_stats_ids64_cache",
            (scratch_len,),
            dtype=torch.int64,
            device=device,
        ).narrow(0, 0, num_assignments)
        safe_ids.copy_(topk_ids[:rows].reshape(-1))
        safe_ids.clamp_(0, self.global_num_experts - 1)
        ones_full = self._get_laser_scratch(
            "_laser_stats_ones_cache",
            (scratch_len,),
            dtype=torch.float64,
            device=device,
        )
        # An all-ones scratch never changes; refill only when the underlying
        # buffer was (re)allocated instead of on every call.
        ones_key = (ones_full.data_ptr(), ones_full.numel())
        if self._laser_stats_ones_filled != ones_key:
            ones_full.fill_(1.0)
            self._laser_stats_ones_filled = ones_key
        ones = ones_full.narrow(0, 0, num_assignments)
        counts = self._laser_runtime_buffer("laser_stats_expert_counts", device)
        counts.scatter_add_(0, safe_ids, ones)

        # Token fan-out: distinct EP owner ranks per token. With ep_size == 1
        # every token trivially covers the single rank (fanout == 1). The
        # physical expert->rank map is static, so gather from a precomputed
        # table instead of re-deriving it arithmetically per call.
        num_ranks = max(int(self.ep_size), 1)
        owner_table = self._laser_stats_owner_table
        if (
            owner_table is None
            or owner_table.device != device
            or owner_table.numel() != self.global_num_experts
        ):
            owner_table = self._laser_expert_owner_ranks(
                torch.arange(
                    self.global_num_experts, device=device, dtype=torch.int64
                )
            )
            self._laser_stats_owner_table = owner_table
        owner_ranks = torch.index_select(
            owner_table,
            0,
            safe_ids,
            out=self._get_laser_scratch(
                "_laser_stats_owner_cache",
                (scratch_len,),
                dtype=torch.int64,
                device=device,
            ).narrow(0, 0, num_assignments),
        )
        fan = self._get_laser_scratch(
            "_laser_stats_fanout_cache",
            (self._laser_scratch_rows(rows, device), num_ranks),
            dtype=torch.float64,
            device=device,
        ).narrow(0, 0, rows)
        fan.zero_()
        fan.scatter_add_(
            1,
            owner_ranks.view(rows, topk),
            ones.view(rows, topk),
        )
        covered = (fan > 0).sum(dim=1, dtype=torch.float64)
        self._laser_runtime_buffer("laser_stats_fanout_sum", device).add_(
            covered.sum()
        )
        self._laser_runtime_buffer("laser_stats_token_count", device).add_(
            float(rows)
        )
        self._laser_runtime_buffer("laser_stats_call_count", device).add_(1.0)

    def _laser_topk_ids_dtype(self) -> torch.dtype:
        quant_method = getattr(self, "quant_method", None)
        indices_dtype = getattr(quant_method, "topk_indices_dtype", None)
        if callable(indices_dtype):
            indices_dtype = indices_dtype()
        if indices_dtype in (torch.int32, torch.int64):
            return indices_dtype
        return torch.int32

    def _laser_expert_owner_ranks(
        self,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        ep_size = max(int(self.ep_size), 1)
        if ep_size == 1:
            return torch.zeros_like(expert_ids, dtype=torch.long)

        expert_ids = expert_ids.to(dtype=torch.long)
        if self.expert_placement_strategy == "round_robin":
            return torch.remainder(expert_ids, ep_size)

        base = self.global_num_experts // ep_size
        remainder = self.global_num_experts % ep_size
        if remainder == 0:
            return torch.div(expert_ids, max(base, 1), rounding_mode="floor").clamp(
                max=ep_size - 1,
            )

        larger_block = base + 1
        split = larger_block * remainder
        in_larger_blocks = expert_ids < split
        owner_in_larger_blocks = torch.div(
            expert_ids,
            larger_block,
            rounding_mode="floor",
        )
        if base == 0:
            owner_in_smaller_blocks = torch.full_like(
                expert_ids,
                fill_value=remainder - 1,
            )
        else:
            owner_in_smaller_blocks = remainder + torch.div(
                expert_ids - split,
                base,
                rounding_mode="floor",
            )
        return torch.where(
            in_larger_blocks,
            owner_in_larger_blocks,
            owner_in_smaller_blocks,
        ).clamp(max=ep_size - 1)

    def _get_laser_scratch(
        self,
        cache_name: str,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        cache = getattr(self, cache_name)
        needs_alloc = (
            cache is None
            or cache.device != device
            or cache.dtype != dtype
            or len(cache.shape) != len(shape)
            or any(c < s for c, s in zip(cache.shape, shape))
        )
        if needs_alloc:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "LASER scratch allocation would occur during CUDA graph "
                    f"capture for {cache_name}: requested shape={shape}, "
                    f"existing shape={None if cache is None else tuple(cache.shape)}"
                )
            if (
                cache is not None
                and cache.is_cuda
                and self._laser_graphs_possible
            ):
                # CUDA graphs capture raw tensor addresses. Older graph entries
                # may still replay kernels that read/write this scratch tensor
                # after a larger request has grown the live cache.
                self._laser_retained_scratch_caches.append(cache)

            alloc_shape = tuple(
                (
                    max(size, cache.size(dim) * 2)
                    if cache is not None
                    and cache.dim() == len(shape)
                    and cache.size(dim) < size
                    else size
                )
                for dim, size in enumerate(shape)
            )
            cache = torch.empty(alloc_shape, dtype=dtype, device=device)
            setattr(self, cache_name, cache)

        if cache.shape == shape:
            return cache

        view = cache
        for dim, size in enumerate(shape):
            view = view.narrow(dim, 0, size)
        return view

    def _get_laser_exact_scratch(
        self,
        cache_name: str,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        cache = getattr(self, cache_name)
        needs_alloc = (
            cache is None
            or cache.device != device
            or cache.dtype != dtype
            or cache.shape != shape
            or not cache.is_contiguous()
        )
        if not needs_alloc:
            return cache

        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return torch.empty(shape, dtype=dtype, device=device)
        if cache is not None and cache.is_cuda and self._laser_graphs_possible:
            self._laser_retained_scratch_caches.append(cache)
        cache = torch.empty(shape, dtype=dtype, device=device)
        setattr(self, cache_name, cache)
        return cache

    def _laser_scratch_rows(self, requested_rows: int, device: torch.device) -> int:
        if device.type != "cuda":
            return requested_rows
        min_rows = self._laser_min_scratch_rows
        return requested_rows if requested_rows >= min_rows else min_rows

    def _laser_runtime_buffer(
        self,
        buffer_name: str,
        device: torch.device,
    ) -> torch.Tensor:
        buffer = getattr(self, buffer_name)
        needs_update = buffer.device != device or not buffer.is_contiguous()
        if not needs_update:
            return buffer

        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "LASER runtime buffer would be moved or made contiguous during "
                f"CUDA graph capture: {buffer_name}, current device="
                f"{buffer.device}, target device={device}, shape="
                f"{tuple(buffer.shape)}"
            )
        if buffer.is_cuda and self._laser_graphs_possible:
            self._laser_retained_scratch_caches.append(buffer)
        buffer = buffer.to(device=device).contiguous()
        setattr(self, buffer_name, buffer)
        return buffer

    @staticmethod
    def _laser_active_rows_from_metadata(
        attn_metadata,
        num_rows: int,
    ) -> int:
        def iter_metadata(metadata):
            if isinstance(metadata, dict):
                for value in metadata.values():
                    yield from iter_metadata(value)
            elif isinstance(metadata, list):
                for value in metadata:
                    yield from iter_metadata(value)
            else:
                yield metadata

        for metadata in iter_metadata(attn_metadata):
            num_actual_tokens = getattr(metadata, "num_actual_tokens", None)
            if num_actual_tokens is None:
                continue
            if isinstance(num_actual_tokens, torch.Tensor):
                num_actual_tokens = int(num_actual_tokens.item())
            else:
                num_actual_tokens = int(num_actual_tokens)
            return min(max(num_actual_tokens, 0), num_rows)

        return num_rows

    def _laser_active_rows(self, num_rows: int) -> int:
        try:
            attn_metadata = get_forward_context().attn_metadata
        except AssertionError:
            return num_rows
        # One recursive metadata walk per step, not one per layer: all layers
        # of a step see the same attn_metadata object, so memoize on its
        # identity at class level (the next step's metadata replaces it).
        cls = type(self)
        memo_meta, memo_in, memo_out = cls._laser_active_rows_memo
        if memo_meta is attn_metadata and memo_in == num_rows:
            return memo_out
        rows = self._laser_active_rows_from_metadata(attn_metadata, num_rows)
        cls._laser_active_rows_memo = (attn_metadata, num_rows, rows)
        return rows

    def _laser_phase_token_counts(self, num_rows: int) -> tuple[int, int]:
        """Return (decode, prefill) rows represented by this router call."""
        try:
            attn_metadata = get_forward_context().attn_metadata
        except AssertionError:
            return 0, num_rows

        def iter_metadata(metadata: Any):
            if isinstance(metadata, dict):
                for value in metadata.values():
                    yield from iter_metadata(value)
            elif isinstance(metadata, list):
                for value in metadata:
                    yield from iter_metadata(value)
            else:
                yield metadata

        for metadata in iter_metadata(attn_metadata):
            num_decode = getattr(metadata, "num_decode_tokens", None)
            num_prefill = getattr(metadata, "num_prefill_tokens", None)
            if num_decode is None or num_prefill is None:
                continue
            if isinstance(num_decode, torch.Tensor):
                num_decode = int(num_decode.item())
            if isinstance(num_prefill, torch.Tensor):
                num_prefill = int(num_prefill.item())
            num_decode = max(int(num_decode), 0)
            num_prefill = max(int(num_prefill), 0)
            if num_decode + num_prefill <= num_rows:
                return num_decode, num_prefill

        for metadata in iter_metadata(attn_metadata):
            query_start_loc = getattr(metadata, "query_start_loc", None)
            num_actual = getattr(metadata, "num_actual_tokens", None)
            if query_start_loc is None or num_actual is None:
                continue
            if isinstance(num_actual, torch.Tensor):
                num_actual = int(num_actual.item())
            else:
                num_actual = int(num_actual)
            query_lens = query_start_loc[1:] - query_start_loc[:-1]
            num_decode = int((query_lens == 1).sum().item())
            num_actual = min(max(num_actual, 0), num_rows)
            num_decode = min(num_decode, num_actual)
            return num_decode, num_actual - num_decode
        return 0, num_rows

    def _laser_validation_rows(self, num_rows: int) -> tuple[int, bool]:
        try:
            ctx = get_forward_context()
        except AssertionError:
            return num_rows, True

        # In DP mode, router rows have passed through dispatch/allgather and
        # CUDA graph padding. The forward context does not expose an exact row
        # activity mask for that combined layout, so prefix validation can flag
        # padding rows as bad routing outputs.
        if ctx.dp_metadata is not None:
            return num_rows, False

        return self._laser_active_rows_from_metadata(ctx.attn_metadata, num_rows), True

    def laser_routing(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        The shared LASER routing algorithm implementation.
        
        This method replaces the standard Top-K routing. It balances expert usage by considering historical load counts when the probability distribution is not sufficiently sharp.
        """        
        # gating_output corresponds to router_logits [batch_size, num_experts]
        M, E = gating_output.shape
        device = gating_output.device
        # Online EPLB rearranges logical_to_physical_map in place without going
        # through update_expert_map, so LASER's cached locality costs would go
        # stale after a rearrange. Cheap identity/version check -> recompute the
        # locality state only when the map actually changed (no-op when frozen).
        self._laser_maybe_refresh_for_eplb()
        scoring_func_id = self.laser_scoring_func_id
        comm_cost_only = self._laser_comm_cost_only
        is_random_mode = self._laser_is_random_mode
        log_metrics = self._laser_log_metrics
        epsilon_high = self._laser_epsilon_high
        t_fix = self._laser_t_fix

        if log_metrics:
            # Reset per-call candidate stats so we don't log stale data.
            self.laser_candidate_counts = None
            self.laser_pair_counts = None
            self.laser_candidate_tokens = None
            self.laser_candidate_pool_size_sum = None
            self.laser_candidate_pool_kind = None

        if self._laser_call_plan_key != (topk, E):
            self._laser_refresh_call_plan(topk, E)
        (
            c_param,
            m_param,
            pb_c_param,
            pb_m_param,
            use_all_laser_candidates,
            post_balance_needs_subsample,
            penalty_scale_static,
            minimize_fanout,
            fanout_source_rank,
            fanout_num_ranks,
            resolved_freeze_slots,
        ) = self._laser_call_plan
        if comm_cost_only:
            routing_chunk_size = M if M > 0 else 1
        else:
            chunk_size = self._laser_chunk_size
            routing_chunk_size = (
                chunk_size if chunk_size > 0 else (M if M > 0 else 1)
            )

        # =========================================================
        # 1. Common Setup
        # =========================================================

        # The CUDA/Triton kernels fully populate these buffers; keep exact
        # shape caches to avoid allocator work without adding view ops. The
        # pair signature collapses the per-tensor validation to one compare.
        pair_sig = (M, topk, device)
        if self._laser_out_pair_sig == pair_sig:
            topk_weights, topk_ids = self._laser_out_pair
        else:
            # Growable scratch + narrow instead of exact-shape reallocation:
            # a narrow along dim 0 of a contiguous buffer stays contiguous,
            # so the op's checks hold, allocation happens only on growth (and
            # is clamped to the max capture size on CUDA), and superseded
            # buffers no longer accumulate per batch-shape change.
            out_rows = self._laser_scratch_rows(M, device)
            topk_weights = self._get_laser_scratch(
                "_laser_topk_weights_cache",
                (out_rows, topk),
                dtype=torch.float32,
                device=device,
            ).narrow(0, 0, M)
            topk_ids = self._get_laser_scratch(
                "_laser_topk_ids_cache",
                (out_rows, topk),
                dtype=self._laser_topk_ids_dtype_cache,
                device=device,
            ).narrow(0, 0, M)
            self._laser_out_pair = (topk_weights, topk_ids)
            self._laser_out_pair_sig = pair_sig

        # Registered-buffer reads go through nn.Module.__getattr__, which is
        # slow; cache plain references. A tensor's device/contiguity never
        # change in place, so a matching device means the reference is the
        # validated buffer. Module device moves are caught by the device check.
        locality_costs = self._laser_locality_costs_ref
        if locality_costs is None or locality_costs.device != device:
            locality_costs = self._laser_runtime_buffer(
                "laser_locality_costs",
                device,
            )
            self._laser_locality_costs_ref = locality_costs
        expert_locality_ranks = self._laser_expert_locality_ranks_ref
        if (
            expert_locality_ranks is None
            or expert_locality_ranks.device != device
        ):
            expert_locality_ranks = self._laser_runtime_buffer(
                "laser_expert_locality_ranks",
                device,
            )
            self._laser_expert_locality_ranks_ref = expert_locality_ranks

        if self._laser_ema_enabled:
            # Integrated batch-preserving cost (comm + frozen load EMA),
            # assembled once per call; every routing path below consumes
            # it through the locality-costs pointer.
            locality_costs = self._laser_assemble_cost_vector(device)

        if comm_cost_only:
            # COMM_ONLY CUDA/Triton specializations do not read loads or write
            # counts. Reuse an existing runtime buffer as a validated dummy
            # pointer and avoid touching working_loads in the hot path.
            working_loads = None
            loads_for_kernel = locality_costs
            chunk_counts = locality_costs
        else:
            working_loads = self._laser_working_loads_ref
            if working_loads is None or working_loads.device != device:
                working_loads = self._laser_runtime_buffer(
                    "working_loads",
                    device,
                )
                self._laser_working_loads_ref = working_loads
            loads_for_kernel = working_loads
            normalized_loads = self._get_laser_scratch(
                "_laser_normalized_loads_cache",
                (self.global_num_experts,),
                dtype=torch.float32,
                device=device,
            )
            # Not zeroed here: every consumer path zeroes it before use.
            chunk_counts = self._get_laser_scratch(
                "_laser_chunk_counts_cache",
                (self.global_num_experts,),
                dtype=torch.float32,
                device=device,
            )

        # EPLB: gating_output and topk are over the E LOGICAL experts, but the
        # per-expert buffers above are sized to the PHYSICAL count
        # (global_num_experts = logical + redundant). LASER routes logical; the
        # logical->physical expansion happens afterwards in
        # eplb_map_to_physical_and_record. Use the logical [:E] views so the
        # kernel and the generic sort stay E-consistent with gating_output.
        # No-op without EPLB, where E == global_num_experts.
        if E < self.global_num_experts:
            locality_costs = locality_costs[:E]
            expert_locality_ranks = expert_locality_ranks[:E]
            loads_for_kernel = loads_for_kernel[:E]
            chunk_counts = chunk_counts[:E]
            if working_loads is not None:
                working_loads = working_loads[:E]
            if not comm_cost_only:
                normalized_loads = normalized_loads[:E]

        # M-dependent; also consumed by the chunked path's load
        # normalization. Denominator is the LOGICAL E (differs from
        # global_num_experts under EPLB). The penalty-scale branches (see the
        # call-plan method's docstring) collapse to a memoized static value
        # except for the legacy dynamic-load mode.
        expected_load_per_expert = (M * topk) / E
        locality_penalty_scale = (
            penalty_scale_static
            if penalty_scale_static is not None
            else self._laser_penalty_numerator
            / max(expected_load_per_expert, 1.0)
        )
        token_locality_possible = self._laser_token_locality_possible
        pb_rank_load_workspace = None
        pb_pool_ids_workspace = None
        pb_pool_prob_workspace = None
        if self._laser_post_balance and self._laser_cuda_op is not None:
            pb_scratch_rows = self._laser_scratch_rows(M, device)
            pb_sig = (pb_scratch_rows, pb_m_param, device)
            if self._laser_pb_ws_sig == pb_sig:
                (
                    pb_rank_load_workspace,
                    pb_pool_ids_workspace,
                    pb_pool_prob_workspace,
                ) = self._laser_pb_ws
            else:
                pb_rank_load_workspace = self._get_laser_scratch(
                    "_laser_post_balance_rank_load_cache",
                    (self._laser_post_balance_num_ranks + 1,),
                    dtype=torch.int32,
                    device=device,
                )
                pb_pool_elements = pb_scratch_rows * pb_m_param
                pb_pool_ids_workspace = self._get_laser_scratch(
                    "_laser_post_balance_pool_ids_cache",
                    (pb_pool_elements,),
                    dtype=torch.int32,
                    device=device,
                )
                pb_pool_prob_workspace = self._get_laser_scratch(
                    "_laser_post_balance_pool_prob_cache",
                    (pb_pool_elements,),
                    dtype=torch.float32,
                    device=device,
                )
                self._laser_pb_ws = (
                    pb_rank_load_workspace,
                    pb_pool_ids_workspace,
                    pb_pool_prob_workspace,
                )
                self._laser_pb_ws_sig = pb_sig
        use_comm_only_cuda_fast_path = (
            self._laser_fast_path_static_ok
            and self._laser_cuda_op is not None
            and not (
                token_locality_possible
                and not use_all_laser_candidates
                and self._laser_torch_subsample_noise
            )
        )
        if use_comm_only_cuda_fast_path:
            try:
                fast_token_owner_ranks = expert_locality_ranks
                fast_use_token_locality = False
                if token_locality_possible:
                    (
                        fast_token_owner_ranks,
                        fast_use_token_locality,
                    ) = self._laser_token_owner_ranks(
                        M,
                        device,
                        use_token_locality=True,
                    )
                    if self._laser_comm_virtual_ranks > 1:
                        fast_token_owner_ranks = (
                            self._laser_virtual_token_owner_ranks(M, device)
                        )
                        fast_use_token_locality = True

                # contiguous() returns the same tensor when already contiguous.
                gating_output_c = gating_output.contiguous()
                # When post-balancing uses a different C/M pool than the
                # top-k assignment, use the generated device-counter path. A
                # compact noise tensor has only one row stride, so it cannot
                # safely serve two different candidate widths in one op call.
                force_generated_subsample = (
                    post_balance_needs_subsample
                    and (pb_c_param != c_param or pb_m_param != m_param)
                ) or is_random_mode
                # Random mode derives its generated select noise from the same
                # per-row seed as the subsample stream, so it needs the device
                # counter even when no subsample is taken: the counter advances
                # per launch and therefore survives CUDA graph replay, while a
                # host seed would be captured and replay identical noise.
                if (
                    use_all_laser_candidates
                    and not post_balance_needs_subsample
                    and not force_generated_subsample
                ):
                    subsample_noise_c = gating_output_c
                elif (
                    self._laser_torch_subsample_noise
                    and not force_generated_subsample
                ):
                    subsample_noise_c = self._get_laser_scratch(
                        "_laser_subsample_noise_cache",
                        (self._laser_scratch_rows(M, device), c_param),
                        dtype=gating_output.dtype,
                        device=device,
                    ).narrow(0, 0, M)
                    subsample_noise_c.uniform_(0, 1)
                else:
                    subsample_noise_c = self._laser_seed_counter_ref
                    if (
                        subsample_noise_c is None
                        or subsample_noise_c.device != device
                    ):
                        subsample_noise_c = self._laser_runtime_buffer(
                            "laser_subsample_seed_counter",
                            device,
                        )
                        self._laser_seed_counter_ref = subsample_noise_c

                # Post-balancing reads owner EP ranks as int32 [num_experts];
                # None disables the stage inside the op. The capacity scalar
                # is handed over only while the tuner drives it. Under EPLB
                # the buffer is physical-sized while the op checks the
                # LOGICAL count; the refresh resolved each logical expert to
                # the replica rank its tokens reach, so the [:E] view is the
                # multi-owner-correct map.
                pb_expert_ranks, pb_capacity = self._laser_pb_op_refs(device)
                if (
                    pb_expert_ranks is not None
                    and E < self.global_num_experts
                ):
                    pb_expert_ranks = pb_expert_ranks[:E]

                # An empty select_noise tells the op to generate the random
                # select noise per (row, expert) from the seed stream; the
                # non-random fast path never reads this argument, so it keeps
                # passing gating_output to avoid a second tensor.
                fast_select_noise = gating_output_c
                if is_random_mode:
                    fast_select_noise = self._laser_empty_select_noise_ref
                    if (
                        fast_select_noise is None
                        or fast_select_noise.device != device
                        or fast_select_noise.dtype != gating_output.dtype
                    ):
                        fast_select_noise = torch.empty(
                            0, device=device, dtype=gating_output.dtype
                        )
                        self._laser_empty_select_noise_ref = fast_select_noise

                # Positional call into the raw op (see torch_bindings.cpp);
                # bypasses the kwargs wrapper on the per-layer hot path.
                self._laser_cuda_op(
                    topk_weights,
                    topk_ids,
                    chunk_counts,
                    gating_output_c,
                    loads_for_kernel,
                    locality_costs,
                    expert_locality_ranks,
                    fast_token_owner_ranks,
                    fast_select_noise,
                    subsample_noise_c,
                    topk,
                    c_param,
                    m_param,
                    epsilon_high,
                    t_fix,
                    0.0,
                    locality_penalty_scale,
                    is_random_mode,
                    fast_use_token_locality,
                    scoring_func_id,
                    self._laser_token_rank_node_ids,
                    *self._laser_token_tiers,
                    self._laser_t_fix_use_topk,
                    self._laser_post_balance,
                    self._laser_post_balance_factor,
                    self._laser_post_balance_num_ranks,
                    pb_expert_ranks,
                    pb_capacity,
                    pb_c_param,
                    pb_m_param,
                    minimize_fanout,
                    fanout_source_rank,
                    fanout_num_ranks,
                    pb_rank_load_workspace,
                    pb_pool_ids_workspace,
                    pb_pool_prob_workspace,
                    resolved_freeze_slots,
                    self._laser_stratified_pool,
                    # Renormalization is fused into the op (one epilogue
                    # kernel after post-balancing) instead of the two eager
                    # sum/div launches this path used to issue per layer.
                    renormalize,
                    self._laser_deterministic_pool_cut,
                    self._laser_pb_accuracy_first,
                )
                if self._laser_ema_enabled:
                    self._laser_update_load_ema(topk_ids, M, topk, device)
                if self._laser_log_routing_stats:
                    self._laser_update_routing_stats(topk_ids, M, topk, device)
                return topk_weights, topk_ids
            except Exception as e:
                if (
                    envs.VLLM_LASER_DISABLE_FALLBACK
                    or self._laser_post_balance
                    # The fallback paths implement neither freeze_top_slots
                    # nor the stratified pool; continuing would silently
                    # measure a different algorithm (the documented
                    # 0.485-vs-0.333 remote-fraction failure), so pool-rule
                    # configs are fatal here regardless of the env toggle.
                    or self._laser_freeze_top_slots
                    or self._laser_freeze_auto
                    or self._laser_stratified_pool
                ):
                    raise
                logger.warning(
                    f"[{self.__class__.__name__}] CUDA LASER fast path failed, "
                    f"using generic path. Error: {e}"
                )
                self.cuda_kernel = None
                self._laser_cuda_op = None

        laser_debug_sync = self._laser_debug_sync
        laser_debug_validate = self._laser_debug_validate
        use_token_locality = token_locality_possible
        if use_token_locality:
            token_owner_ranks, use_token_locality = self._laser_token_owner_ranks(
                M,
                device,
                use_token_locality=True,
            )
        else:
            token_owner_ranks = expert_locality_ranks
        if self._laser_comm_virtual_ranks > 1:
            token_owner_ranks = self._laser_virtual_token_owner_ranks(M, device)
            use_token_locality = True
        dynamic_load_scale_factor = self._laser_dynamic_load_scale
        # Router logits are replicated across TP ranks in the common Mixtral
        # path (no SP/DP/PCP sharding), so the per-chunk expert counts are
        # already identical and do not need a TP all-reduce.
        needs_cross_rank_load_sync = self._laser_needs_cross_rank_load_sync

        # Noise Generation & TP Sync
        # token_impact = 1.0 / max(M, 1)
        # load_step = token_impact * self.laser_config.load_scale_factor
        # noise_std = self.laser_config.noise_multiplier * load_step

        active_rows = M
        validate_laser_rows = True
        if laser_debug_validate:
            active_rows, validate_laser_rows = self._laser_validation_rows(M)
        laser_debug_is_capturing = (
            (laser_debug_sync or laser_debug_validate)
            and device.type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        )
        can_sync_laser_debug = (
            laser_debug_sync
            and device.type == "cuda"
            and not laser_debug_is_capturing
        )
        can_validate_laser_debug = (
            laser_debug_validate and not laser_debug_is_capturing
        )
        scratch_rows = self._laser_scratch_rows(M, device)

        subsample_noise = (
            gating_output
            if use_all_laser_candidates
            else self._get_laser_scratch(
                "_laser_subsample_noise_cache",
                (scratch_rows, E),
                dtype=gating_output.dtype,
                device=device,
            ).narrow(0, 0, M)
        )
        select_noise = (
            self._get_laser_scratch(
                "_laser_select_noise_cache",
                (scratch_rows, E),
                dtype=gating_output.dtype,
                device=device,
            ).narrow(0, 0, M)
            if is_random_mode
            else gating_output
        )

        needs_laser_noise_dp_sync = use_token_locality and self.dp_size > 1
        dp_group = get_dp_group() if needs_laser_noise_dp_sync else None
        if dp_group is None and self.tp_size == 1:
            # Every rank is TP rank 0 of its own group; skip the lookup.
            is_noise_source_rank = True
        else:
            is_noise_source_rank = (
                get_tensor_model_parallel_rank() == 0
                and (dp_group is None or dp_group.rank_in_group == 0)
            )

        if is_noise_source_rank:
            # noise_sort = torch.randn_like(gating_output) * noise_std
            if not use_all_laser_candidates:
                subsample_noise.uniform_(0, 1)
            if is_random_mode:
                select_noise.uniform_(0, 1)
        else:
            # waiting for broadcast
            # noise_sort = torch.zeros_like(gating_output)
            if not use_all_laser_candidates:
                subsample_noise.zero_()
            if is_random_mode:
                select_noise.zero_()

        # TP Sync
        if self.tp_size > 1:
            if not use_all_laser_candidates:
                get_tp_group().broadcast(subsample_noise, src=0)
            # noise_sort = tensor_model_parallel_all_reduce(noise_sort)
            if is_random_mode:
                get_tp_group().broadcast(select_noise, src=0)

        # In AgRs DP+EP, every rank routes the same all-gathered token rows.
        # Keep the stochastic LASER candidate subset identical before the
        # per-rank expert-local compute and reduce-scatter.
        if dp_group is not None:
            if not use_all_laser_candidates:
                dp_group.broadcast(subsample_noise, src=0)
            if is_random_mode:
                dp_group.broadcast(select_noise, src=0)

        # =========================================================
        # 2. Routing (Try CUDA -> Triton -> Python fallback)
        # =========================================================
        use_fallback = True

        if self._laser_cuda_op is not None:
            try:
                pb_expert_ranks, pb_capacity = self._laser_pb_op_refs(device)
                if (
                    pb_expert_ranks is not None
                    and E < self.global_num_experts
                ):
                    pb_expert_ranks = pb_expert_ranks[:E]

                if not comm_cost_only:
                    # Single-chunk calls never write working_loads, so it
                    # stays all-zeros and the reset can be skipped. Graph
                    # capture must record the reset: buffer state at replay
                    # time is unknown.
                    if self._laser_working_loads_dirty or (
                        device.type == "cuda"
                        and torch.cuda.is_current_stream_capturing()
                    ):
                        working_loads.zero_()
                    multi_chunk = routing_chunk_size < M
                    if multi_chunk != self._laser_working_loads_dirty:
                        self._laser_working_loads_dirty = multi_chunk
                can_update_loads_in_cuda = (
                    not comm_cost_only
                    and self.tp_size == 1
                    and not log_metrics
                )

                # contiguous() returns the same tensor when already contiguous.
                gating_output_c = gating_output.contiguous()
                if is_random_mode:
                    select_noise_c = select_noise.contiguous()
                else:
                    select_noise_c = gating_output_c
                subsample_noise_c = (
                    gating_output_c
                    if use_all_laser_candidates
                    else subsample_noise.contiguous()
                )

                cuda_op = self._laser_cuda_op
                for start_idx in range(0, M, routing_chunk_size):
                    end_idx = min(start_idx + routing_chunk_size, M)
                    update_loads_in_cuda = (
                        can_update_loads_in_cuda and end_idx < M
                    )

                    # Final-chunk counts are never read back; skip the reset.
                    if (
                        not comm_cost_only
                        and not update_loads_in_cuda
                        and end_idx < M
                    ):
                        chunk_counts.zero_()

                    if start_idx == 0 and end_idx == M:
                        # Single chunk covers the whole batch; skip view ops.
                        s_logits = gating_output_c
                        s_sel_noise = select_noise_c
                        s_sub_noise = subsample_noise_c
                        s_token_owner_ranks = token_owner_ranks
                        s_out_weights = topk_weights
                        s_out_ids = topk_ids
                    else:
                        s_logits = gating_output_c[start_idx:end_idx]
                        s_sel_noise = select_noise_c[start_idx:end_idx]
                        s_sub_noise = subsample_noise_c[start_idx:end_idx]
                        s_token_owner_ranks = (
                            token_owner_ranks[start_idx:end_idx]
                            if use_token_locality
                            else token_owner_ranks
                        )
                        s_out_weights = topk_weights[start_idx:end_idx]
                        s_out_ids = topk_ids[start_idx:end_idx]

                    # Chunk 0 loads are all-zeros; normalizing them is a
                    # no-op, so the zeroed working_loads can be passed
                    # directly — but only while the kernel is not also
                    # accumulating counts into working_loads (loads must
                    # not alias counts).
                    working_loads_fraction = (
                        loads_for_kernel
                        if comm_cost_only
                        or (start_idx == 0 and not update_loads_in_cuda)
                        else self._laser_normalized_loads_fraction(
                            working_loads,
                            normalized_loads,
                            expected_load_per_expert,
                        )
                    )
                    # Positional call into the raw op (see torch_bindings.cpp).
                    cuda_op(
                        s_out_weights,
                        s_out_ids,
                        (
                            working_loads
                            if update_loads_in_cuda
                            else chunk_counts
                        ),
                        s_logits,
                        working_loads_fraction,
                        locality_costs,
                        expert_locality_ranks,
                        s_token_owner_ranks,
                        s_sel_noise,
                        s_sub_noise,
                        topk,
                        c_param,
                        m_param,
                        epsilon_high,
                        t_fix,
                        dynamic_load_scale_factor,
                        locality_penalty_scale,
                        is_random_mode,
                        use_token_locality,
                        scoring_func_id,
                        self._laser_token_rank_node_ids,
                        *self._laser_token_tiers,
                        self._laser_t_fix_use_topk,
                        self._laser_post_balance
                        and start_idx == 0
                        and end_idx == M,
                        self._laser_post_balance_factor,
                        self._laser_post_balance_num_ranks,
                        pb_expert_ranks,
                        pb_capacity,
                        pb_c_param,
                        pb_m_param,
                        minimize_fanout,
                        fanout_source_rank,
                        fanout_num_ranks,
                        pb_rank_load_workspace,
                        pb_pool_ids_workspace,
                        pb_pool_prob_workspace,
                        # Pool rules never reach the chunked path (the plan
                        # guard forbids them off the fast path); renorm stays
                        # in Python here because it must run once over the
                        # whole batch, after the chunk loop.
                        0,
                        False,
                        False,
                        self._laser_deterministic_pool_cut,
                        self._laser_pb_accuracy_first,
                    )
                    if can_sync_laser_debug:
                        torch.cuda.synchronize(gating_output.device)
                    if (
                        can_validate_laser_debug
                        and validate_laser_rows
                    ):
                        valid_end_idx = min(end_idx, active_rows)
                        valid_rows = max(valid_end_idx - start_idx, 0)
                        valid_out_ids = s_out_ids[:valid_rows]
                        valid_out_weights = s_out_weights[:valid_rows]
                        invalid_ids = (
                            (valid_out_ids < 0) | (valid_out_ids >= E)
                        )
                        if bool(invalid_ids.any().item()):
                            bad_pos = invalid_ids.nonzero()[0]
                            bad_row = int(bad_pos[0].item()) + start_idx
                            bad_k = int(bad_pos[1].item())
                            bad_id = int(
                                valid_out_ids[bad_pos[0], bad_pos[1]].item()
                            )
                            raise RuntimeError(
                                "CUDA LASER produced invalid expert id "
                                f"{bad_id} at row={bad_row}, k={bad_k}, "
                                f"M={M}, E={E}, topk={topk}"
                            )
                        if not bool(torch.isfinite(valid_out_weights).all().item()):
                            raise RuntimeError(
                                "CUDA LASER produced non-finite top-k weights "
                                f"for rows [{start_idx}, {end_idx})"
                            )

                    if end_idx < M and not update_loads_in_cuda:
                        if self.tp_size > 1 and needs_cross_rank_load_sync:
                            chunk_counts.copy_(
                                tensor_model_parallel_all_reduce(chunk_counts)
                            )

                        working_loads.add_(chunk_counts)

                use_fallback = False

            except Exception as e:
                if (
                    envs.VLLM_LASER_DISABLE_FALLBACK
                    or self._laser_post_balance
                    # The fallback paths implement neither freeze_top_slots
                    # nor the stratified pool; continuing would silently
                    # measure a different algorithm (the documented
                    # 0.485-vs-0.333 remote-fraction failure), so pool-rule
                    # configs are fatal here regardless of the env toggle.
                    or self._laser_freeze_top_slots
                    or self._laser_freeze_auto
                    or self._laser_stratified_pool
                ):
                    raise
                logger.warning(
                    f"[{self.__class__.__name__}] CUDA LASER kernel failed, "
                    f"using fallback. Error: {e}"
                )
                self.cuda_kernel = None
                self._laser_cuda_op = None
                use_fallback = True

        if use_fallback and self._laser_post_balance:
            raise RuntimeError(
                "post-balance requires the CUDA LASER op; falling back would "
                "silently skip redirection"
            )

        if (
            use_fallback
            and self.triton_kernel is not None
            and not minimize_fanout
            and not use_all_laser_candidates
            and topk_ids.dtype == torch.int32
            # The Triton kernel implements neither hierarchical per-token
            # tiers (its token-locality cost is binary owner/remote) nor the
            # deterministic pool cut; running it for those configs would
            # silently change the routing rule, so fall through to the torch
            # path, which shares the cost vector with the CUDA op.
            and not (
                use_token_locality
                and self._laser_token_rank_node_ids is not None
            )
            and not self._laser_deterministic_pool_cut
        ):
            try:
                if not comm_cost_only:
                    working_loads.zero_()
                    self._laser_working_loads_dirty = True
                BLOCK_SIZE = max(1 << (E - 1).bit_length(), 128)

                for start_idx in range(0, M, routing_chunk_size):
                    end_idx = min(start_idx + routing_chunk_size, M)
                    current_batch = end_idx - start_idx
                    grid = (current_batch, )

                    if not comm_cost_only:
                        chunk_counts.zero_()

                    s_logits = gating_output[start_idx:end_idx]
                    s_sel_noise = select_noise[start_idx:end_idx]
                    s_sub_noise = subsample_noise[start_idx:end_idx]
                    s_token_owner_ranks = (
                        token_owner_ranks[start_idx:end_idx]
                        if use_token_locality
                        else token_owner_ranks
                    )

                    s_out_weights = topk_weights[start_idx:end_idx]
                    s_out_ids = topk_ids[start_idx:end_idx]

                    working_loads_fraction = (
                        loads_for_kernel
                        if comm_cost_only
                        else self._laser_normalized_loads_fraction(
                            working_loads,
                            normalized_loads,
                            expected_load_per_expert,
                        )
                    )
                    self.triton_kernel[grid](
                        logits_ptr=s_logits,
                        loads_ptr=working_loads_fraction,
                        locality_costs_ptr=locality_costs,
                        expert_locality_ranks_ptr=expert_locality_ranks,
                        token_owner_ranks_ptr=s_token_owner_ranks,
                        select_noise_ptr=s_sel_noise,
                        subsample_noise_ptr=s_sub_noise,
                        out_weights_ptr=s_out_weights,
                        out_indices_ptr=s_out_ids,
                        counts_ptr=chunk_counts,
                        # Strides
                        stride_logits_m=s_logits.stride(0), stride_logits_e=s_logits.stride(1),
                        stride_sel_noise_m=s_sel_noise.stride(0), stride_sel_noise_e=s_sel_noise.stride(1),
                        stride_sub_noise_m=s_sub_noise.stride(0), stride_sub_noise_e=s_sub_noise.stride(1),
                        stride_out_m=s_out_weights.stride(0), stride_out_k=s_out_weights.stride(1),
                        # Constants
                        n_experts=E,
                        top_k=topk,
                        max_candidates=c_param,
                        m_choices=m_param,
                        epsilon_high=epsilon_high,
                        epsilon_high_is_one=(epsilon_high == 1.0),
                        t_fix=t_fix,
                        t_fix_use_topk_ref=int(self._laser_t_fix_use_topk),
                        load_scale_factor=dynamic_load_scale_factor,
                        locality_penalty_scale=locality_penalty_scale,
                        comm_cost_only=comm_cost_only,
                        use_token_locality=int(use_token_locality),
                        is_random_mode=int(is_random_mode),
                        scoring_func=scoring_func_id,
                        BLOCK_SIZE=BLOCK_SIZE,
                    )

                    if end_idx < M:
                        # TP Sync
                        if self.tp_size > 1 and needs_cross_rank_load_sync:
                            chunk_counts.copy_(
                                tensor_model_parallel_all_reduce(chunk_counts)
                            )

                        # Update Working Loads
                        working_loads.add_(chunk_counts)

                use_fallback = False
                
            except Exception as e:
                if (
                    envs.VLLM_LASER_DISABLE_FALLBACK
                    or self._laser_post_balance
                    # The fallback paths implement neither freeze_top_slots
                    # nor the stratified pool; continuing would silently
                    # measure a different algorithm (the documented
                    # 0.485-vs-0.333 remote-fraction failure), so pool-rule
                    # configs are fatal here regardless of the env toggle.
                    or self._laser_freeze_top_slots
                    or self._laser_freeze_auto
                    or self._laser_stratified_pool
                ):
                    raise
                logger.warning(f"[{self.__class__.__name__}] Triton kernel failed, using Python fallback. Error: {e}")
                use_fallback = True
        
        if use_fallback:
            gating_output = gating_output.float()

            if scoring_func_id == 1:
                probs = torch.sigmoid(gating_output)
            else:
                probs = F.softmax(gating_output, dim=-1)

            if not comm_cost_only:
                working_loads.zero_()
                self._laser_working_loads_dirty = True

            # Initialize lists to collect results from chunks
            all_weights_list = []
            all_ids_list = []
            log_candidates = log_metrics
            use_topk_pool = epsilon_high <= 0.0
            if log_candidates:
                candidate_counts = torch.zeros(
                    self.global_num_experts,
                    device=gating_output.device,
                    dtype=torch.float32,
                )
                pair_counts = torch.zeros(
                    self.global_num_experts,
                    self.global_num_experts,
                    device=gating_output.device,
                    dtype=torch.float32,
                )
                candidate_pool_size_sum = torch.tensor(
                    0.0,
                    device=gating_output.device,
                    dtype=torch.float32,
                )

            for start_idx in range(0, M, routing_chunk_size):
                end_idx = min(start_idx + routing_chunk_size, M)

                # 1. Slice Inputs for this chunk
                chunk_probs = probs[start_idx:end_idx]
                chunk_sel_noise = select_noise[start_idx:end_idx] if is_random_mode else None # Optimize slice
                chunk_sub_noise = (
                    None
                    if use_all_laser_candidates
                    else subsample_noise[start_idx:end_idx]
                )
                # chunk_noise_sort = noise_sort[start_idx:end_idx]
                
                # --- Step A: Baseline (Top-K on Raw Probs) ---
                chunk_base_weights, chunk_base_indices = torch.topk(chunk_probs, topk, dim=-1)
                chunk_topk_mass = chunk_base_weights.sum(dim=-1)
                chunk_needs_laser = chunk_topk_mass < epsilon_high

                # --- Step B: Filter Candidates ---
                if self._laser_t_fix_use_topk:
                    threshold = chunk_base_weights[:, topk - 1 : topk] * t_fix
                else:
                    threshold = chunk_base_weights[:, 0:1] * t_fix
                mask_T = chunk_probs >= threshold
                mask_T.scatter_(1, chunk_base_indices, True)
                
                # Select Noise logic
                if is_random_mode:
                    c_scores = chunk_sel_noise
                else:
                    c_scores = chunk_probs
                
                c_scores = c_scores.masked_fill(~mask_T, -float('inf'))
                
                c_values, chunk_cand_indices = torch.topk(c_scores, k=c_param, dim=-1)

                if log_candidates:
                    if use_topk_pool:
                        cand_indices = chunk_base_indices
                        valid_mask = torch.ones_like(cand_indices, dtype=torch.bool)
                    else:
                        cand_indices = chunk_cand_indices
                        valid_mask = c_values != -float("inf")

                    if valid_mask.numel() > 0:
                        if valid_mask.all():
                            flat_indices = cand_indices.view(-1)
                            ones = torch.ones_like(flat_indices, dtype=torch.float32)
                            candidate_counts.scatter_add_(0, flat_indices, ones)
                            candidate_pool_size_sum += float(flat_indices.numel())
                        else:
                            flat_indices = cand_indices[valid_mask]
                            if flat_indices.numel() > 0:
                                ones = torch.ones_like(flat_indices, dtype=torch.float32)
                                candidate_counts.scatter_add_(0, flat_indices, ones)
                            candidate_pool_size_sum += valid_mask.sum().to(dtype=torch.float32)

                        indicator = torch.zeros(
                            cand_indices.size(0),
                            self.global_num_experts,
                            device=cand_indices.device,
                            dtype=torch.float32,
                        )
                        if valid_mask.all():
                            indicator.scatter_(1, cand_indices, 1.0)
                        else:
                            indicator.scatter_add_(1, cand_indices, valid_mask.to(dtype=torch.float32))
                            indicator = indicator.clamp(max=1.0)
                        pair_counts.add_(indicator.transpose(0, 1) @ indicator)

                # Power of m selections. When m covers the whole candidate
                # pool, random subsampling is a no-op.
                if use_all_laser_candidates:
                    final_subset_indices = chunk_cand_indices
                else:
                    rand_scores_local = torch.gather(
                        chunk_sub_noise, 1, chunk_cand_indices
                    )
                    invalid_mask = c_values == -float('inf')
                    rand_scores_local = rand_scores_local.masked_fill(
                        invalid_mask, -float('inf')
                    )
                    _, local_indices = torch.topk(rand_scores_local, k=m_param, dim=-1)
                    final_subset_indices = torch.gather(
                        chunk_cand_indices, 1, local_indices
                    )

                is_candidate = torch.zeros_like(mask_T)
                is_candidate.scatter_(1, final_subset_indices, True)
                is_candidate = is_candidate & mask_T
                
                # --- Step C: Scoring with DYNAMIC LOAD ---
                if use_token_locality:
                    chunk_token_owner_ranks = token_owner_ranks[start_idx:end_idx]
                    same_rank = (
                        expert_locality_ranks.unsqueeze(0)
                        == chunk_token_owner_ranks.unsqueeze(1)
                    )
                    if self._laser_token_rank_node_ids is not None:
                        # Hierarchical tiers (mirrors the CUDA op).
                        node_ids = self._laser_token_rank_node_ids
                        tier_local, tier_intra, tier_inter = (
                            self._laser_token_tiers
                        )
                        same_node = (
                            node_ids[expert_locality_ranks.long()]
                            .unsqueeze(0)
                            == node_ids[chunk_token_owner_ranks.long()]
                            .unsqueeze(1)
                        )
                        token_costs = torch.full(
                            same_rank.shape,
                            tier_inter,
                            dtype=torch.float32,
                            device=same_rank.device,
                        )
                        token_costs.masked_fill_(same_node, tier_intra)
                        token_costs.masked_fill_(same_rank, tier_local)
                    else:
                        token_costs = (~same_rank).to(dtype=torch.float32)
                    locality_term = token_costs * locality_penalty_scale
                else:
                    locality_term = locality_costs.unsqueeze(0) * locality_penalty_scale
                
                # sort_keys = current_loads_term - chunk_probs + chunk_noise_sort
                if comm_cost_only:
                    sort_keys = locality_term - chunk_probs
                else:
                    working_loads_fraction = (
                        self._laser_normalized_loads_fraction(
                            working_loads,
                            normalized_loads,
                            expected_load_per_expert,
                        )
                    )
                    current_loads_term = (
                        working_loads_fraction.unsqueeze(0)
                        * dynamic_load_scale_factor
                    )
                    sort_keys = current_loads_term + locality_term - chunk_probs
                
                # Mask non-candidates
                sort_keys = sort_keys.masked_fill(~is_candidate, float('inf'))
                
                # Select final experts. Fan-out mode is incremental: after the
                # first expert, opening a new remote rank costs one additional
                # locality unit, while local and already-open ranks cost zero.
                if minimize_fanout:
                    if use_token_locality:
                        chunk_source_ranks = chunk_token_owner_ranks
                    else:
                        chunk_source_ranks = torch.full(
                            (end_idx - start_idx,),
                            fanout_source_rank,
                            device=sort_keys.device,
                            dtype=expert_locality_ranks.dtype,
                        )
                    selected_id_columns = []
                    for slot in range(topk):
                        step_sort_keys = sort_keys
                        if slot > 0:
                            selected_ids = torch.stack(
                                selected_id_columns, dim=1
                            )
                            selected_ranks = expert_locality_ranks[
                                selected_ids
                            ]
                            reuses_rank = (
                                expert_locality_ranks.view(1, -1, 1)
                                == selected_ranks.unsqueeze(1)
                            ).any(dim=2)
                            is_local = (
                                expert_locality_ranks.unsqueeze(0)
                                == chunk_source_ranks.unsqueeze(1)
                            )
                            opens_remote_peer = ~is_local & ~reuses_rank
                            step_sort_keys = sort_keys + (
                                opens_remote_peer.to(dtype=sort_keys.dtype)
                                * locality_penalty_scale
                            )
                        selected_id = step_sort_keys.argmin(dim=1)
                        selected_id_columns.append(selected_id)
                        sort_keys.scatter_(
                            1,
                            selected_id.unsqueeze(1),
                            float("inf"),
                        )
                    chunk_topk_ids = torch.stack(
                        selected_id_columns, dim=1
                    )
                else:
                    _, chunk_topk_ids = torch.topk(
                        sort_keys, topk, dim=-1, largest=False
                    )
                chunk_topk_weights = torch.gather(chunk_probs, 1, chunk_topk_ids)
                
                # Merge Results (Fallback to baseline if LASER not needed)
                mask_exp = chunk_needs_laser.unsqueeze(1).expand(-1, topk)
                chunk_final_ids = torch.where(mask_exp, chunk_topk_ids, chunk_base_indices).long()
                chunk_final_weights = torch.where(mask_exp, chunk_topk_weights, chunk_base_weights)
                
                # Collect results
                all_weights_list.append(chunk_final_weights)
                all_ids_list.append(chunk_final_ids)

                # --- Intra-Batch Load Update ---
                # Only perform this if we have more chunks coming
                if end_idx < M and not comm_cost_only:
                    # We must simulate the load update so the next chunk sees it.
                    # This logic mirrors the global update logic at the end of the function.
                    with torch.no_grad():
                        flat_indices = chunk_final_ids.view(-1)
                        chunk_counts.zero_()
                        ones = torch.ones_like(flat_indices, dtype=torch.float32)
                        chunk_counts.scatter_add_(0, flat_indices, ones)

                        if self.tp_size > 1:
                            if needs_cross_rank_load_sync:
                                chunk_counts.copy_(
                                    tensor_model_parallel_all_reduce(chunk_counts)
                                )

                        working_loads.add_(chunk_counts)

            # Concatenate all chunks to form the full batch result
            topk_weights = torch.cat(all_weights_list, dim=0)
            topk_ids = torch.cat(all_ids_list, dim=0)

            if log_candidates:
                candidate_tokens = torch.tensor(
                    float(M),
                    device=gating_output.device,
                    dtype=torch.float32,
                )
                if self.tp_size > 1:
                    candidate_counts = tensor_model_parallel_all_reduce(candidate_counts)
                    pair_counts = tensor_model_parallel_all_reduce(pair_counts)
                    candidate_tokens = tensor_model_parallel_all_reduce(candidate_tokens)
                    candidate_pool_size_sum = tensor_model_parallel_all_reduce(candidate_pool_size_sum)

                self.laser_candidate_counts = candidate_counts
                self.laser_pair_counts = pair_counts
                self.laser_candidate_tokens = candidate_tokens
                self.laser_candidate_pool_size_sum = candidate_pool_size_sum
                self.laser_candidate_pool_kind = "topk" if use_topk_pool else "laser"
        
        # =========================================================
        # 4. Common Final
        # =========================================================

        # Renormalize (the CUDA fast path fuses this into the op; this covers
        # the chunked and fallback paths). Growable scratch + narrow avoids
        # the per-batch-shape reallocation of the exact-shape cache.
        if renormalize:
            row_sums = self._get_laser_scratch(
                "_laser_renorm_sums_cache",
                (self._laser_scratch_rows(M, topk_weights.device), 1),
                dtype=torch.float32,
                device=topk_weights.device,
            ).narrow(0, 0, M)
            torch.sum(topk_weights, dim=-1, keepdim=True, out=row_sums)
            topk_weights.div_(row_sums)

        can_validate_final_laser = (
            can_validate_laser_debug
            and validate_laser_rows
        )
        if can_validate_final_laser:
            valid_topk_ids = topk_ids[:active_rows]
            valid_topk_weights = topk_weights[:active_rows]
            invalid_ids = (valid_topk_ids < 0) | (valid_topk_ids >= E)
            if bool(invalid_ids.any().item()):
                bad_pos = invalid_ids.nonzero()[0]
                bad_row = int(bad_pos[0].item())
                bad_k = int(bad_pos[1].item())
                bad_id = int(valid_topk_ids[bad_row, bad_k].item())
                raise RuntimeError(
                    "LASER routing finalized invalid expert id "
                    f"{bad_id} at row={bad_row}, k={bad_k}, "
                    f"M={M}, E={E}, topk={topk}, "
                    f"active_rows={active_rows}, "
                    f"ids={valid_topk_ids[bad_row].tolist()}, "
                    f"weights={valid_topk_weights[bad_row].tolist()}"
                )

            finite_weights = torch.isfinite(valid_topk_weights)
            if not bool(finite_weights.all().item()):
                bad_pos = (~finite_weights).nonzero()[0]
                bad_row = int(bad_pos[0].item())
                bad_k = int(bad_pos[1].item())
                bad_weight = float(valid_topk_weights[bad_row, bad_k].item())
                raise RuntimeError(
                    "LASER routing finalized non-finite top-k weight "
                    f"{bad_weight} at row={bad_row}, k={bad_k}, "
                    f"M={M}, E={E}, topk={topk}, "
                    f"active_rows={active_rows}, "
                    f"ids={valid_topk_ids[bad_row].tolist()}, "
                    f"weights={valid_topk_weights[bad_row].tolist()}"
                )

            negative_weights = valid_topk_weights < 0
            if bool(negative_weights.any().item()):
                bad_pos = negative_weights.nonzero()[0]
                bad_row = int(bad_pos[0].item())
                bad_k = int(bad_pos[1].item())
                bad_weight = float(valid_topk_weights[bad_row, bad_k].item())
                raise RuntimeError(
                    "LASER routing finalized negative top-k weight "
                    f"{bad_weight} at row={bad_row}, k={bad_k}, "
                    f"M={M}, E={E}, topk={topk}, "
                    f"active_rows={active_rows}, "
                    f"ids={valid_topk_ids[bad_row].tolist()}, "
                    f"weights={valid_topk_weights[bad_row].tolist()}"
                )

            row_mass = valid_topk_weights.sum(dim=-1)
            invalid_mass = (~torch.isfinite(row_mass)) | (row_mass <= 0)
            if bool(invalid_mass.any().item()):
                bad_row = int(invalid_mass.nonzero()[0, 0].item())
                bad_mass = float(row_mass[bad_row].item())
                raise RuntimeError(
                    "LASER routing finalized invalid top-k weight mass "
                    f"{bad_mass} at row={bad_row}, M={M}, E={E}, "
                    f"topk={topk}, active_rows={active_rows}, "
                    f"ids={valid_topk_ids[bad_row].tolist()}, "
                    f"weights={valid_topk_weights[bad_row].tolist()}"
                )

            if topk > 1:
                sorted_ids = (
                    valid_topk_ids.to(dtype=torch.int64).sort(dim=-1).values
                )
                duplicate_ids = sorted_ids[:, 1:] == sorted_ids[:, :-1]
                if bool(duplicate_ids.any().item()):
                    bad_pos = duplicate_ids.nonzero()[0]
                    bad_row = int(bad_pos[0].item())
                    raise RuntimeError(
                        "LASER routing finalized duplicate expert ids "
                        f"at row={bad_row}, M={M}, E={E}, topk={topk}, "
                        f"active_rows={active_rows}, "
                        f"ids={valid_topk_ids[bad_row].tolist()}, "
                        f"weights={valid_topk_weights[bad_row].tolist()}"
                    )

        # Logging
        if log_metrics:
            with torch.no_grad():
                legacy_padded_logging = (
                    envs.VLLM_LASER_LEGACY_PADDED_LOGGING
                )
                if legacy_padded_logging:
                    logged_rows = M
                    num_decode_tokens = 0
                    num_prefill_tokens = M
                else:
                    num_decode_tokens, num_prefill_tokens = (
                        self._laser_phase_token_counts(M)
                    )
                    logged_rows = num_decode_tokens + num_prefill_tokens
                    if logged_rows <= 0 or logged_rows > M:
                        logged_rows = M
                        num_decode_tokens = 0
                        num_prefill_tokens = M
                self.laser_num_decode_tokens.fill_(num_decode_tokens)
                self.laser_num_prefill_tokens.fill_(num_prefill_tokens)

                logged_topk_ids = topk_ids[:logged_rows]
                flat_indices = logged_topk_ids.reshape(-1).to(dtype=torch.int64)
                total_assignments = torch.tensor(
                    float(flat_indices.numel()),
                    device=flat_indices.device,
                    dtype=torch.float32,
                )
                remote_assignments = torch.zeros(
                    (),
                    device=flat_indices.device,
                    dtype=torch.float32,
                )
                valid_indices = (
                    (flat_indices >= 0)
                    & (flat_indices < self.global_num_experts)
                )
                safe_indices = flat_indices.clamp(
                    min=0,
                    max=self.global_num_experts - 1,
                )
                counted_assignment_indices = valid_indices
                expert_map = getattr(self, "expert_map", None)
                if self._laser_use_all2all_kernels() and expert_map is not None:
                    if use_token_locality:
                        flat_token_owner_ranks = token_owner_ranks[:logged_rows].to(
                            device=flat_indices.device,
                        ).view(-1, 1).expand(
                            -1,
                            logged_topk_ids.size(1),
                        ).reshape(-1)
                        selected_locality_ranks = expert_locality_ranks.gather(
                            0,
                            safe_indices,
                        ).to(dtype=flat_token_owner_ranks.dtype)
                        current_owner_rank = self._laser_current_token_locality_rank()
                        owned_assignments = valid_indices & (
                            flat_token_owner_ranks == current_owner_rank
                        )
                        remote_assignments = (
                            (selected_locality_ranks != flat_token_owner_ranks)
                            & owned_assignments
                        ).to(dtype=torch.float32).sum()
                        total_assignments = owned_assignments.to(
                            dtype=torch.float32,
                        ).sum()
                        counted_assignment_indices = owned_assignments
                    else:
                        remote_experts = expert_map[:self.global_num_experts].to(
                            device=flat_indices.device,
                        ) == -1
                        selected_remote = remote_experts.gather(0, safe_indices)
                        remote_assignments = (
                            selected_remote & valid_indices
                        ).to(dtype=torch.float32).sum()

                self.laser_remote_assignments.copy_(remote_assignments)
                self.laser_total_assignments.copy_(total_assignments)
                self.laser_remote_fraction.copy_(
                    remote_assignments / total_assignments.clamp_min(1.0)
                )

                gpu_node_counts = torch.zeros(
                    max(int(self.ep_size), 1),
                    device=flat_indices.device,
                    dtype=torch.float32,
                )
                if counted_assignment_indices.any():
                    owner_ranks = self._laser_expert_owner_ranks(
                        flat_indices[counted_assignment_indices],
                    )
                    owner_ones = torch.ones_like(
                        owner_ranks,
                        dtype=torch.float32,
                    )
                    gpu_node_counts.scatter_add_(0, owner_ranks, owner_ones)

                self.laser_gpu_node_assignment_counts.copy_(
                    gpu_node_counts.to(
                        device=self.laser_gpu_node_assignment_counts.device,
                    )
                )
                self.laser_gpu_node_assignment_fractions.copy_(
                    (
                        gpu_node_counts / total_assignments.clamp_min(1.0)
                    ).to(
                        device=self.laser_gpu_node_assignment_fractions.device,
                    )
                )

                if self._laser_post_balance_only and self._laser_post_balance:
                    pre_balance_ids = torch.topk(
                        gating_output[:logged_rows],
                        topk,
                        dim=-1,
                    ).indices
                else:
                    pre_balance_ids = logged_topk_ids
                flat_pre_balance_ids = pre_balance_ids.reshape(-1).to(
                    dtype=torch.int64
                )
                pre_owner_ranks = self._laser_expert_owner_ranks(
                    flat_pre_balance_ids
                )
                pre_gpu_node_counts = torch.zeros_like(gpu_node_counts)
                pre_gpu_node_counts.scatter_add_(
                    0,
                    pre_owner_ranks,
                    torch.ones_like(pre_owner_ranks, dtype=torch.float32),
                )
                pre_total = pre_gpu_node_counts.sum().clamp_min(1.0)
                self.laser_pre_balance_gpu_node_assignment_counts.copy_(
                    pre_gpu_node_counts.to(
                        device=(
                            self.laser_pre_balance_gpu_node_assignment_counts.device
                        )
                    )
                )
                self.laser_pre_balance_gpu_node_assignment_fractions.copy_(
                    (pre_gpu_node_counts / pre_total).to(
                        device=(
                            self.laser_pre_balance_gpu_node_assignment_fractions.device
                        )
                    )
                )
                redirected = (
                    pre_balance_ids.to(dtype=logged_topk_ids.dtype)
                    != logged_topk_ids
                ).to(dtype=torch.float32).sum()
                self.laser_post_balance_redirected_assignments.copy_(redirected)

                # Count occurrences of each expert in this batch
                counts = torch.zeros(
                    self.global_num_experts, 
                    device=flat_indices.device, 
                    dtype=torch.float32
                )
                ones = torch.ones_like(flat_indices, dtype=torch.float32)
                counts.scatter_add_(0, flat_indices, ones)

                if self.tp_size > 1:
                    counts = tensor_model_parallel_all_reduce(counts)

                total = counts.sum().clamp_min(1.0)
                # We must use pure Tensor operations to avoid CPU-GPU synchronization.
                
                n_experts = counts.numel()
                
                mean_per_expert = total / n_experts
                max_per_expert = counts.max().float()
                
                # Calculate metrics
                new_I_L = max_per_expert / mean_per_expert
                new_MV = (max_per_expert - mean_per_expert) / mean_per_expert
                
                self.laser_I_L.copy_(new_I_L)
                self.laser_MV.copy_(new_MV)

        if self._laser_ema_enabled:
            self._laser_update_load_ema(topk_ids, M, topk, device)

        if self._laser_log_routing_stats:
            self._laser_update_routing_stats(topk_ids, M, topk, device)

        return topk_weights, topk_ids


class LaserMoE(LaserRoutingMixin, FusedMoE):
    """
    A subclass of FusedMoE that uses the LASER (Load- and Score-based Expert Routing) algorithm.
    
    This class inherits all the heavy lifting (weight loading, parallel distribution, quantization, and fused kernel execution) from vLLM's native FusedMoE, only injecting the custom state-aware routing logic.
    """

    def __init__(
        self, 
        laser_config: LaserConfig = None,
        *args, 
        **kwargs
    ):
        """
        Initialize the LaserMoE layer.
        
        Args:
            laser_config: Configuration object for LASER hyperparameters. 
                          If None, defaults are used.
            *args, **kwargs: Arguments passed to the standard FusedMoE.
        """
        # 1. Setup Config & Inject Routing Function (Before Init)
        self._setup_laser_routing(laser_config, kwargs)
        
        # 2. Initialize Base FusedMoE
        super().__init__(*args, **kwargs)
        
        # 3. Initialize Laser Buffers & Kernel (After Init)
        self._init_laser_state()


def moe_forward(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    assert self.shared_experts is None
    return self.forward_impl(hidden_states, router_logits)


def moe_forward_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="moe_forward",
    op_func=moe_forward,
    mutates_args=["hidden_states"],
    fake_impl=moe_forward_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)


def moe_forward_shared(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    assert self.shared_experts is not None
    return self.forward_impl(hidden_states, router_logits)


def moe_forward_shared_fake(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    shared_out = torch.empty_like(hidden_states)
    fused_out = torch.empty_like(hidden_states)
    return shared_out, fused_out


direct_register_custom_op(
    op_name="moe_forward_shared",
    op_func=moe_forward_shared,
    mutates_args=["hidden_states"],
    fake_impl=moe_forward_shared_fake,
    tags=(torch.Tag.needs_fixed_stride_order,),
)

# Mark the FusedMoE weight_loader as supporting MoE-specific parameters
# to avoid expensive runtime reflection in model loading code
FusedMoE.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
