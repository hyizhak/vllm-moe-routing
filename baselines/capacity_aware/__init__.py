"""Capacity-Aware Inference (He, Cai, Huang, Li; ICLR 2026): Token Drop and
Expanded Drop for MoE inference. Import-light; the vLLM router lives in
:mod:`baselines.capacity_aware.vllm_integration`."""

from baselines.capacity_aware.routing import (
    INVALID_EXPERT_ID,
    DevicePlacement,
    Segment,
    capacity_aware_route,
    expert_capacity,
    expert_loads,
    local_expert_table,
)

__all__ = [
    "INVALID_EXPERT_ID",
    "DevicePlacement",
    "Segment",
    "capacity_aware_route",
    "expert_capacity",
    "expert_loads",
    "local_expert_table",
]
