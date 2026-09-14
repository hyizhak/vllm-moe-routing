"""Opt-in in-engine self-check of a fused routing backend against eager.

Set ``BASELINES_ROUTING_CHECK=1`` and the routers recompute every call with the
eager reference and compare; the first mismatch per layer is dumped as a
``.pt`` file under ``BASELINES_ROUTING_CHECK_DIR`` (default
``baselines_routing_check/``) with the exact inputs, so it can be replayed
offline. Skipped while a CUDA graph is being captured (the comparison syncs).
Debug aid only -- roughly doubles the routing cost.
"""

from __future__ import annotations

import atexit
import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

_COUNTS: dict[tuple[str, int], list[int]] = {}


def _summary() -> None:
    if not _COUNTS:
        return
    calls = sum(c for c, _ in _COUNTS.values())
    bad = sum(b for _, b in _COUNTS.values())
    logger.warning(
        "routing self-check summary: %d layers, %d calls, %d mismatching calls",
        len(_COUNTS),
        calls,
        bad,
    )


atexit.register(_summary)


def enabled() -> bool:
    return os.environ.get("BASELINES_ROUTING_CHECK", "").strip() == "1"


def capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def compare_and_dump(
    name: str,
    layer: int,
    fused: tuple[torch.Tensor, torch.Tensor],
    reference: tuple[torch.Tensor, torch.Tensor],
    inputs: dict[str, Any],
) -> bool:
    """Return True when ``fused`` equals ``reference`` bit for bit; otherwise log
    and dump the inputs (first mismatch of this (name, layer) only)."""
    w, ids = fused
    rw, rids = reference
    same = torch.equal(ids, rids) and torch.equal(w, rw)
    if not _COUNTS:
        logger.warning("routing self-check active (BASELINES_ROUTING_CHECK=1)")
    calls, bad = _COUNTS.setdefault((name, layer), [0, 0])
    calls += 1
    if not same:
        bad += 1
    _COUNTS[(name, layer)] = [calls, bad]
    if same:
        return True
    if bad == 1:
        out_dir = os.environ.get(
            "BASELINES_ROUTING_CHECK_DIR", "baselines_routing_check"
        )
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"{name}_layer{layer}_call{calls}.pt")
        payload = {
            k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        payload.update(
            fused_weights=w.detach().cpu(),
            fused_ids=ids.detach().cpu(),
            ref_weights=rw.detach().cpu(),
            ref_ids=rids.detach().cpu(),
        )
        torch.save(payload, path)
        rows = int((ids != rids).any(dim=1).sum()) if ids.shape == rids.shape else -1
        logger.warning(
            "%s layer %d: fused backend differs from eager (%d rows of %d); dumped %s",
            name,
            layer,
            rows,
            ids.shape[0],
            path,
        )
    return False
