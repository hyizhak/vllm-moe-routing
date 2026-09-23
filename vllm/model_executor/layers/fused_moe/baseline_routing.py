# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resolve the research-baseline router (Ada-K, SERE, Capacity-Aware) for a layer.

Both baselines plug into ``FusedMoE`` as ``custom_routing_function``; this
helper reads ``additional_config`` once per layer, enforces mutual exclusion
(with each other, with LASER and with EPLB) and returns the routing function
together with the slot count the layer must be built with.
"""

from collections.abc import Callable

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.fused_moe.ada_k import AdaKRouter, parse_ada_k_config
from vllm.model_executor.layers.fused_moe.capacity_aware import (
    CapacityAwareRouter,
    parse_capacity_aware_config,
)
from vllm.model_executor.layers.fused_moe.sere import SERERouter, parse_sere_config


def resolve_baseline_routing(
    *,
    prefix: str,
    num_experts: int,
    hidden_size: int,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
    laser_active: bool = False,
    enable_eplb: bool = False,
    additional_config: dict | None = None,
) -> tuple[Callable | None, int]:
    """Returns ``(custom_routing_function or None, top_k slots)``."""
    if additional_config is None:
        additional_config = get_current_vllm_config().additional_config
    ada_k_config = parse_ada_k_config(additional_config)
    sere_config = parse_sere_config(additional_config)
    cap_config = parse_capacity_aware_config(additional_config)
    active = [c for c in (ada_k_config, sere_config, cap_config) if c is not None]
    if not active:
        return None, top_k
    if len(active) > 1:
        raise ValueError(
            "Ada-K, SERE and capacity-aware routing are mutually exclusive"
        )
    if laser_active:
        raise ValueError(
            "LASER and baseline routing (Ada-K/SERE/capacity-aware) are exclusive"
        )
    if enable_eplb:
        raise NotImplementedError(
            "baseline routing (Ada-K/SERE/capacity-aware) needs EPLB off"
        )
    if cap_config is not None:
        router = CapacityAwareRouter.for_layer(
            cap_config,
            prefix=prefix,
            num_experts=num_experts,
            default_top_k=top_k,
            renormalize=renormalize,
        )
        return router, router.slots
    if ada_k_config is not None:
        router = AdaKRouter.for_layer(
            ada_k_config,
            prefix=prefix,
            num_experts=num_experts,
            hidden_size=hidden_size,
            default_top_k=top_k,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
        )
        return router, router.max_k
    router = SERERouter.for_layer(
        sere_config, prefix=prefix, num_experts=num_experts, default_top_k=top_k
    )
    return router, top_k


__all__ = ["resolve_baseline_routing"]
