"""Ada-K Routing (Yue et al., ICLR 2025) -- learnable per-token expert counts.

Keep this module import-light: it is imported inside vLLM model code, so only
torch-level building blocks are exposed here. The HuggingFace training stack
lives under :mod:`baselines.ada_k.hf`, :mod:`baselines.ada_k.train` and
:mod:`baselines.ada_k.data`.
"""

from baselines.ada_k.allocator import AdaKAllocator
from baselines.ada_k.checkpoint import (
    ALLOCATOR_CONFIG_FILE,
    ALLOCATOR_WEIGHTS_FILE,
    load_allocators,
    save_allocators,
)
from baselines.ada_k.losses import (
    activation_regularization,
    layer_advantages,
    ppo_clipped_loss,
    warm_start_loss,
)
from baselines.ada_k.routing import (
    expected_expert_count,
    mask_sorted_topk,
    mean_expert_count_for_thresholds,
    select_top_p_threshold,
    top_p_expert_count,
    variable_topk,
)

__all__ = [
    "ALLOCATOR_CONFIG_FILE",
    "ALLOCATOR_WEIGHTS_FILE",
    "AdaKAllocator",
    "activation_regularization",
    "expected_expert_count",
    "layer_advantages",
    "load_allocators",
    "mask_sorted_topk",
    "mean_expert_count_for_thresholds",
    "ppo_clipped_loss",
    "save_allocators",
    "select_top_p_threshold",
    "top_p_expert_count",
    "variable_topk",
    "warm_start_loss",
]
