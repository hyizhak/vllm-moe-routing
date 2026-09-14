"""On-disk format for trained allocators, shared by the HF trainer and vLLM.

A checkpoint directory holds

* ``allocators.safetensors`` -- one fp32 tensor per MoE layer named
  ``layers.<decoder_layer_idx>.weight`` with shape ``[num_experts, hidden]``;
* ``allocator_config.json`` -- model identity, shapes, the routing convention
  the allocators were trained under, and the training recipe.

Decoder-layer indices are the HuggingFace ``model.layers.<i>`` indices, which
vLLM's ``prefix`` strings reuse, so the two sides agree without a mapping.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import Any

import torch
from safetensors.torch import load_file, save_file

ALLOCATOR_WEIGHTS_FILE = "allocators.safetensors"
ALLOCATOR_CONFIG_FILE = "allocator_config.json"
_KEY_TEMPLATE = "layers.{idx}.weight"


def allocator_key(layer_idx: int) -> str:
    return _KEY_TEMPLATE.format(idx=layer_idx)


def save_allocators(
    out_dir: str | os.PathLike,
    weights: Mapping[int, torch.Tensor],
    config: Mapping[str, Any],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tensors = {
        allocator_key(idx): w.detach().to("cpu", torch.float32).contiguous()
        for idx, w in sorted(weights.items())
    }
    save_file(tensors, os.path.join(out_dir, ALLOCATOR_WEIGHTS_FILE))
    payload = dict(config)
    payload.setdefault("format", "ada_k_allocators_v1")
    payload["moe_layer_indices"] = sorted(int(i) for i in weights)
    with open(os.path.join(out_dir, ALLOCATOR_CONFIG_FILE), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_allocator_config(path: str | os.PathLike) -> dict[str, Any]:
    with open(_resolve(path, ALLOCATOR_CONFIG_FILE), encoding="utf-8") as f:
        return json.load(f)


def load_allocators(
    path: str | os.PathLike, device: torch.device | str = "cpu"
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Returns ``({layer_idx: weight}, config)``."""
    tensors = load_file(_resolve(path, ALLOCATOR_WEIGHTS_FILE), device=str(device))
    weights: dict[int, torch.Tensor] = {}
    for key, value in tensors.items():
        parts = key.split(".")
        if len(parts) != 3 or parts[0] != "layers" or parts[2] != "weight":
            raise ValueError(f"unexpected tensor name {key!r} in {path}")
        weights[int(parts[1])] = value
    return weights, load_allocator_config(path)


def _resolve(path: str | os.PathLike, filename: str) -> str:
    path = os.fspath(path)
    if os.path.isdir(path):
        return os.path.join(path, filename)
    # Allow pointing at either file directly.
    return os.path.join(os.path.dirname(path), filename)
