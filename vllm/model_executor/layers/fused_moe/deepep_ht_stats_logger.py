# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync per-(rank, layer, forward) token/byte sidecar for DeepEP HT.

Set ``VLLM_DEEPEP_HT_STATS_DIR`` to a directory to append one JSONL row per
MoE dispatch to ``rank{DP}-pid{PID}.jsonl``. Unlike the router score capture
(laser_score_capture.py), this logger adds **no** GPU synchronisation:

- The HT ``buffer.dispatch`` python call already blocks the CPU to size the
  receive tensors (it returns ``num_recv_tokens_per_expert_list`` as a real
  ``list[int]``), so every value logged is host-resident by the time the
  call returns.
- The per-destination-rank send counts (``num_tokens_per_rank``) live on the
  GPU; they are staged with a ``non_blocking`` copy into a pinned buffer
  enqueued on the current stream right after ``get_dispatch_layout``
  (``async_finish=False`` makes the current stream wait on the layout
  kernel, so the copy reads finished data). By the time ``dispatch`` has
  blocked the CPU the copy is long complete; an event query guards the read
  so even a pathological scheduler cannot force a sync — the field is
  dropped for that row instead.

Row schema (all host values):
    seq            per-(rank, layer) dispatch ordinal (1-based)
    layer          layer name (e.g. "model.layers.3.mlp.experts") or null
    dummy          true when this forward is a DP dummy run (no attention
                   metadata) — excluded from step alignment by the analyzer
    dp_rank, ep_rank, ep_size, pid
    send_rows      local tokens entering dispatch on this rank
    hidden         padded hidden size at dispatch
    token_bytes    payload bytes per token row (hidden * itemsize + scales)
    topk           experts per token
    send_to_rank   [num_ranks] tokens this rank sends to each EP rank
                   (deduplicated per destination), or null if unavailable
    recv_rows      token rows received by this rank (= sum(per_expert))
    recv_bytes     recv_rows * token_bytes
    per_expert     received token count per local expert
"""

from __future__ import annotations

import json
import os
import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

STATS_DIR_ENV = "VLLM_DEEPEP_HT_STATS_DIR"

_LOCK = threading.Lock()


class DeepEPHTStatsLogger:
    def __init__(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        rank = (
            os.environ.get("VLLM_DP_RANK")
            or os.environ.get("RANK")
            or os.environ.get("LOCAL_RANK")
            or "0"
        )
        self._pid = os.getpid()
        self._dp_rank = int(rank)
        path = os.path.join(directory, f"rank{rank}-pid{self._pid}.jsonl")
        self._handle = open(path, "a", encoding="utf-8", buffering=1)
        self._active = True
        logger.info("DeepEP HT stats sidecar: %s", path)

    def log(self, record: dict) -> None:
        if not self._active:
            return
        record["dp_rank"] = self._dp_rank
        record["pid"] = self._pid
        try:
            with _LOCK:
                self._handle.write(
                    json.dumps(record, separators=(",", ":")) + "\n"
                )
        except Exception:
            self._active = False
            logger.warning(
                "DeepEP HT stats sidecar failed; disabling.", exc_info=True
            )


_logger_instance: DeepEPHTStatsLogger | None = None
_logger_failed = False


def get_deepep_ht_stats_logger() -> DeepEPHTStatsLogger | None:
    """Process-wide sidecar logger; ``None`` on the normal serving path."""
    global _logger_instance, _logger_failed
    if _logger_instance is not None or _logger_failed:
        return _logger_instance
    directory = os.environ.get(STATS_DIR_ENV)
    if not directory:
        _logger_failed = True
        return None
    try:
        _logger_instance = DeepEPHTStatsLogger(directory)
    except Exception:
        _logger_failed = True
        logger.exception(
            "Failed to open DeepEP HT stats sidecar in %s; disabled.", directory
        )
    return _logger_instance


def is_dummy_forward() -> bool:
    """True inside a DP dummy run (profile/dummy batches carry no attention
    metadata). Best-effort: any failure reports non-dummy."""
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context().attn_metadata is None
    except Exception:
        return False


class SendCountStager:
    """Stages ``num_tokens_per_rank`` (GPU int32 [num_ranks]) into pinned
    memory without ever blocking the host. ``stage`` enqueues the copy on the
    current stream; ``read`` returns the counts only if the copy provably
    completed (event query), else None."""

    def __init__(self) -> None:
        self._pinned: torch.Tensor | None = None
        self._event: torch.cuda.Event | None = None

    def stage(self, num_tokens_per_rank: torch.Tensor) -> None:
        n = num_tokens_per_rank.shape[0]
        if self._pinned is None or self._pinned.shape[0] != n:
            self._pinned = torch.empty(
                n, dtype=num_tokens_per_rank.dtype, pin_memory=True
            )
            self._event = torch.cuda.Event()
        self._pinned.copy_(num_tokens_per_rank, non_blocking=True)
        assert self._event is not None
        self._event.record()

    def read(self) -> list[int] | None:
        if self._pinned is None or self._event is None:
            return None
        if not self._event.query():
            return None  # never synchronise on the critical path
        return [int(v) for v in self._pinned.tolist()]
