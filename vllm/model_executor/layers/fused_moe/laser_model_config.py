# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared parsing of ``additional_config["laser_configs"]`` for MoE models.

Every LASER-wired model (mixtral, qwen3_moe, deepseek_v2, llama4) accepts the
same ``laser_configs`` shape: dict-valued keys are named stages ("early",
"middle", "final"), scalar-valued keys are shared parameters merged into every
stage. Layers are mapped onto stages by fixed depth bands. This module is the
single home for both rules so the four models cannot drift.
"""

from vllm.model_executor.layers.fused_moe.config import LaserConfig

# Depth bands assigning decoder layers to LASER stages: layers in
# [0, L // 6) are "early", [L // 6, 3L // 5) are "middle", the rest "final".
_EARLY_NUMERATOR, _EARLY_DENOMINATOR = 1, 6
_MIDDLE_NUMERATOR, _MIDDLE_DENOMINATOR = 3, 5


def parse_laser_configs(
    additional_config: dict,
) -> dict[str, LaserConfig] | None:
    """Parse ``additional_config["laser_configs"]`` into named stages.

    Returns None when the key is absent (LASER disabled). Raises ValueError
    on a non-dict value and TypeError when a stage's merged kwargs do not
    form a valid LaserConfig. Exactly three stages (early/middle/final) are
    required.
    """
    if "laser_configs" not in additional_config:
        return None

    raw = additional_config["laser_configs"]
    if not isinstance(raw, dict):
        raise ValueError("laser_configs must be a dict of name → config_dict")

    specific_configs = {}
    shared_params = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            specific_configs[key] = value
        else:
            shared_params[key] = value

    laser_configs = {}
    for name, cfg_dict in specific_configs.items():
        merged_kwargs = shared_params.copy()
        merged_kwargs.update(cfg_dict)
        try:
            laser_configs[name] = LaserConfig(**merged_kwargs)
        except TypeError as e:
            raise TypeError(f"Error initializing LaserConfig for '{name}': {e}")

    assert len(laser_configs) == 3, (
        "Expected 3 LASER configs for early, middle, and final layers."
    )
    return laser_configs


def resolve_layer_stage(layer_idx: int, num_hidden_layers: int) -> str:
    """Map a decoder layer index to its LASER stage name."""
    if layer_idx < _EARLY_NUMERATOR * num_hidden_layers // _EARLY_DENOMINATOR:
        return "early"
    if layer_idx < _MIDDLE_NUMERATOR * num_hidden_layers // _MIDDLE_DENOMINATOR:
        return "middle"
    return "final"


def laser_config_for_layer(
    laser_configs: dict[str, LaserConfig] | None,
    prefix: str,
    num_hidden_layers: int,
) -> LaserConfig | None:
    """Resolve the LaserConfig for a layer prefix (".../layers.<idx>").

    Returns None when LASER is disabled or the prefix carries no layer index
    (matching the per-model behavior this replaces).
    """
    if laser_configs is None:
        return None
    try:
        layer_idx = int(prefix.split(".")[-1])
    except ValueError:
        return None
    return laser_configs[resolve_layer_stage(layer_idx, num_hidden_layers)]
