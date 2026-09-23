"""HuggingFace-side pieces of the Ada-K baseline: model adapters, the patched
MoE block that runs Ada-K routing and records rollouts, and helpers."""

from baselines.ada_k.hf.adapters import MoESpec, find_moe_blocks
from baselines.ada_k.hf.patch import (
    AdaKController,
    AdaKMoEBlock,
    RolloutCollector,
    patch_model,
)

__all__ = [
    "AdaKController",
    "AdaKMoEBlock",
    "MoESpec",
    "RolloutCollector",
    "find_moe_blocks",
    "patch_model",
]
