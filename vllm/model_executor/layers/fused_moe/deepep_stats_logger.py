# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-sync per-(rank, layer, forward) token/byte sidecar for DeepEP.

Set ``VLLM_DEEPEP_STATS_DIR`` (or the legacy ``VLLM_DEEPEP_HT_STATS_DIR``)
to a directory to append one JSONL row per MoE dispatch to
``rank{DP}-pid{PID}.jsonl``. Both the high-throughput and the low-latency
prepare/finalize paths emit the same row schema; the HT-specific notes
below describe how HT keeps the logging sync-free, the LL path instead
defers all GPU-resident reads through :class:`StagedVectorRing`. Unlike the
router score capture (laser_score_capture.py), this logger adds **no** GPU
synchronisation:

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

# Legacy name kept for existing harnesses; the generic name is preferred
# now that the low-latency path emits the same sidecar.
STATS_DIR_ENV = "VLLM_DEEPEP_HT_STATS_DIR"
STATS_DIR_ENV_GENERIC = "VLLM_DEEPEP_STATS_DIR"

_LOCK = threading.Lock()


class DeepEPStatsLogger:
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
        logger.info("DeepEP stats sidecar: %s", path)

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
                "DeepEP stats sidecar failed; disabling.", exc_info=True
            )


_logger_instance: DeepEPStatsLogger | None = None
_logger_failed = False


def get_deepep_stats_logger() -> DeepEPStatsLogger | None:
    """Process-wide sidecar logger; ``None`` on the normal serving path."""
    global _logger_instance, _logger_failed
    if _logger_instance is not None or _logger_failed:
        return _logger_instance
    directory = os.environ.get(STATS_DIR_ENV_GENERIC) or os.environ.get(
        STATS_DIR_ENV
    )
    if not directory:
        _logger_failed = True
        return None
    try:
        _logger_instance = DeepEPStatsLogger(directory)
    except Exception:
        _logger_failed = True
        logger.exception(
            "Failed to open DeepEP stats sidecar in %s; disabled.", directory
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
    """Stages a small GPU int32 vector (``num_tokens_per_rank`` or the
    send-side ``num_tokens_per_expert``) into pinned memory without ever
    blocking the host. ``stage`` enqueues the copy on the current stream;
    ``read`` returns the values only if the copy provably completed (event
    query), else None."""

    def __init__(self) -> None:
        self._pinned: torch.Tensor | None = None
        self._event: torch.cuda.Event | None = None

    def stage(self, values: torch.Tensor) -> None:
        n = values.shape[0]
        if self._pinned is None or self._pinned.shape[0] != n:
            self._pinned = torch.empty(
                n, dtype=values.dtype, pin_memory=True
            )
            self._event = torch.cuda.Event()
        self._pinned.copy_(values, non_blocking=True)
        assert self._event is not None
        self._event.record()

    def read(self) -> list[int] | None:
        if self._pinned is None or self._event is None:
            return None
        if not self._event.query():
            return None  # never synchronise on the critical path
        return [int(v) for v in self._pinned.tolist()]


class StagedVectorRing:
    """Reusable pinned staging slots for small GPU int vectors.

    The HT path can use :class:`SendCountStager` because ``buffer.dispatch``
    blocks the host, so a copy staged before it is provably complete when
    read within the same call. The low-latency path never blocks the host:
    a value staged at layer L is typically read one step later, by which
    time the single-buffer stager would have been overwritten.

    Despite the historical class name, live slots are never reclaimed.
    Pools grow in geometric pinned-memory blocks when the GPU backlog
    exceeds the initial capacity. Once a handle's event completes, the
    values are cached on the handle and its slot is recycled. This keeps
    reads sync-free on the measurement path without losing vectors when the
    CPU queues more work than the GPU has completed. ``handle.read()``
    returns ``None`` only while its copy is still in flight;
    ``handle.read(wait=True)`` blocks only for teardown paths (atexit flush).
    """

    class Handle:
        __slots__ = ("_ring", "_index", "_stamp", "_values")

        def __init__(
            self, ring: "StagedVectorRing", index: int, stamp: int
        ) -> None:
            self._ring = ring
            self._index = index
            self._stamp = stamp
            self._values: list[int] | None = None

        def read(self, wait: bool = False) -> list[int] | None:
            if self._values is not None:
                return self._values
            values = self._ring._read(self._index, self._stamp, wait)
            if values is not None:
                self._ring._release(self._index, self._stamp)
                self._values = values
            return values

    def __init__(self, capacity: int) -> None:
        assert capacity > 0
        self._initial_capacity = capacity
        self._blocks: list[torch.Tensor] = []
        self._slots: list[tuple] = []
        self._free: dict[tuple[tuple[int, ...], torch.dtype], list[int]] = {}
        self._next_capacity: dict[
            tuple[tuple[int, ...], torch.dtype], int
        ] = {}
        self._stamp = 0

    def stage(self, values: torch.Tensor) -> "StagedVectorRing.Handle":
        key = (tuple(values.shape), values.dtype)
        free = self._free.setdefault(key, [])
        if not free:
            self._grow(values, key)
        index = free.pop()
        self._stamp += 1

        slot = self._slots[index]
        pinned, event, _ = slot
        if event is None:
            event = torch.cuda.Event()
        pinned.copy_(values, non_blocking=True)
        event.record()
        self._slots[index] = (pinned, event, self._stamp)
        return StagedVectorRing.Handle(self, index, self._stamp)

    def _grow(
        self,
        values: torch.Tensor,
        key: tuple[tuple[int, ...], torch.dtype],
    ) -> None:
        capacity = self._next_capacity.get(key, self._initial_capacity)
        block = torch.empty(
            (capacity, *values.shape),
            dtype=values.dtype,
            pin_memory=True,
        )
        self._blocks.append(block)
        indices = []
        for offset in range(capacity):
            indices.append(len(self._slots))
            self._slots.append((block[offset], None, None))
        # Reverse so pop() claims slots in ascending order.
        self._free[key].extend(reversed(indices))
        self._next_capacity[key] = capacity * 2

    def _read(self, index: int, stamp: int, wait: bool) -> list[int] | None:
        slot = self._slots[index]
        if slot[2] != stamp:
            raise RuntimeError("staged vector handle no longer owns its slot")
        pinned, event, _ = slot
        assert event is not None
        if wait:
            event.synchronize()
        elif not event.query():
            return None
        return [int(v) for v in pinned.tolist()]

    def _release(self, index: int, stamp: int) -> None:
        pinned, event, slot_stamp = self._slots[index]
        if slot_stamp != stamp:
            raise RuntimeError("staged vector slot released by a stale handle")
        self._slots[index] = (pinned, event, None)
        key = (tuple(pinned.shape), pinned.dtype)
        self._free[key].append(index)
