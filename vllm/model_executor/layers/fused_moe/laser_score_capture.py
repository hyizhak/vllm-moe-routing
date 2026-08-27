# SPDX-License-Identifier: Apache-2.0
"""Opt-in router-logit capture for deterministic offline LASER replay.

The capture is deliberately inert unless ``VLLM_ROUTER_SCORE_CAPTURE_DIR`` is
set and, when configured, ``VLLM_ROUTER_SCORE_CAPTURE_TRIGGER`` exists.  Logits
are appended as little-endian float32 values to one binary file per process;
the companion JSONL index records shape, offset, layer, and native-routing
metadata for each MoE launch.

This path is intended for short, eager-mode research runs.  Copying every
router tensor to the CPU synchronizes CUDA and is not suitable for serving
benchmarks.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import torch

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {}
_UNSET = object()


def _capture_enabled() -> tuple[Path, str] | None:
    # The capture dir is fixed for the process lifetime, so resolve the env
    # var once and memoize inside _STATE (tests reset by clearing _STATE).
    # This keeps the disabled path — every MoE layer of every step calls this
    # — to one dict lookup instead of two environment reads.
    raw_dir = _STATE.get("dir_memo", _UNSET)
    if raw_dir is _UNSET:
        raw_dir = os.environ.get("VLLM_ROUTER_SCORE_CAPTURE_DIR") or None
        _STATE["dir_memo"] = raw_dir
    if not raw_dir:
        return None
    trigger = os.environ.get("VLLM_ROUTER_SCORE_CAPTURE_TRIGGER")
    if trigger and not Path(trigger).exists():
        return None
    rank = (
        os.environ.get("VLLM_DP_RANK")
        or os.environ.get("RANK")
        or os.environ.get("LOCAL_RANK")
        or "0"
    )
    return Path(raw_dir), f"rank{rank}-pid{os.getpid()}"


def _open_streams(directory: Path, stem: str) -> tuple[Any, Any]:
    key = str(directory.resolve()), stem
    if _STATE.get("key") == key:
        return _STATE["binary"], _STATE["index"]

    directory.mkdir(parents=True, exist_ok=True)
    binary = (directory / f"{stem}.f32").open("ab", buffering=0)
    index = (directory / f"{stem}.jsonl").open("a", encoding="utf-8", buffering=1)
    _STATE.update(
        {
            "key": key,
            "binary": binary,
            "index": index,
            "sequence": 0,
        }
    )
    return binary, index


def maybe_capture_router_logits(
    *,
    layer_name: str,
    router_logits: torch.Tensor,
    top_k: int,
    scoring_func: str,
    use_grouped_topk: bool,
    topk_group: int | None,
    num_expert_group: int | None,
    routed_scaling_factor: float,
    renormalize: bool,
    e_score_correction_bias: torch.Tensor | None,
) -> None:
    """Append one MoE launch when score capture is enabled."""
    capture = _capture_enabled()
    if capture is None or router_logits.ndim != 2 or router_logits.numel() == 0:
        return

    directory, stem = capture
    logits = router_logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
    payload = logits.numpy().tobytes(order="C")
    correction_bias = None
    if e_score_correction_bias is not None:
        correction_bias = (
            e_score_correction_bias.detach()
            .to(device="cpu", dtype=torch.float32)
            .flatten()
            .tolist()
        )

    with _LOCK:
        binary, index = _open_streams(directory, stem)
        offset = binary.tell()
        binary.write(payload)
        sequence = int(_STATE["sequence"])
        _STATE["sequence"] = sequence + 1
        record = {
            "sequence": sequence,
            "layer_name": layer_name,
            "rows": int(logits.shape[0]),
            "experts": int(logits.shape[1]),
            "byte_offset": offset,
            "byte_length": len(payload),
            "dtype": "float32",
            "top_k": int(top_k),
            "scoring_func": scoring_func,
            "use_grouped_topk": bool(use_grouped_topk),
            "topk_group": topk_group,
            "num_expert_group": num_expert_group,
            "routed_scaling_factor": float(routed_scaling_factor),
            "renormalize": bool(renormalize),
            "e_score_correction_bias": correction_bias,
        }
        index.write(json.dumps(record, separators=(",", ":")) + "\n")
