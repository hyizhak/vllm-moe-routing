# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-event timing of MoE forward phases (dispatch/compute/combine).

Enabled with VLLM_MOE_PHASE_TIMING=1; rows are written per rank to
``{VLLM_MOE_PHASE_TIMING_FILE}.rank{R}.jsonl`` (default file stem
``moe_phase_timing``). Timing is designed for dedicated measurement runs:

- Events are recorded on the current stream around each phase and drained
  lazily (no elapsed_time/synchronize inside the step): completed pairs are
  harvested at the next ``begin_step()``/``drain()`` call.
- Nothing is recorded while a CUDA graph is capturing, and replayed decode
  graphs never run this Python code, so full MoE-phase coverage requires
  ``-O.cudagraph_mode=NONE``. Step totals (the ``total`` phase, bracketing
  the whole model forward) remain valid with graphs on because the events
  surround the graph launch.
- The shared-experts side stream is not measured; phases are timed on the
  stream that issues them.

Row schema: {"kind": "moe_phase"|"model_forward", "layer": str|None,
"phase": "dispatch"|"compute"|"combine"|"total", "ms": float,
"num_tokens": int, "seq": int}
"""

import atexit
import json
import os
from collections import deque
from contextlib import contextmanager

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MOE_PHASE_TIMING_ENABLED = os.environ.get("VLLM_MOE_PHASE_TIMING") == "1"
_TIMING_FILE_STEM = os.environ.get(
    "VLLM_MOE_PHASE_TIMING_FILE", "moe_phase_timing"
)

_ROW_FLUSH_BATCH = 200


class MoEPhaseTimer:
    """Ring of reusable CUDA event pairs with lazy draining."""

    def __init__(self, log_path: str, max_in_flight: int = 8192):
        self._log_path = log_path
        log_dir = os.path.dirname(log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        self._fh = open(log_path, "w", encoding="utf-8")
        self._free: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._in_flight: deque = deque()
        self._max_in_flight = max_in_flight
        self._rows: list[str] = []
        self._seq = 0
        self._skipped = 0
        self._closed = False
        # True only between begin_step() and the exit of the "total"
        # bracket. Dummy/idle-DP batches call the model directly without
        # begin_step; their MoE-phase rows must not be recorded, or they
        # would pollute the previous real step's seq.
        self._in_step = False
        atexit.register(self.close)

    def _acquire_pair(self):
        if self._free:
            return self._free.pop()
        if len(self._in_flight) < self._max_in_flight:
            return (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
        # Ring exhausted: try harvesting completed pairs without a sync.
        self.drain()
        if self._free:
            return self._free.pop()
        if self._skipped == 0:
            logger.warning(
                "MoE phase timer ring exhausted; some phase timings will "
                "be dropped (undersampled, not skewed)."
            )
        self._skipped += 1
        return None

    def begin_step(self) -> int:
        """Advance the step counter (one model forward) and harvest
        completed events. Returns the new seq."""
        self.drain()
        self._seq += 1
        self._in_step = True
        return self._seq

    @contextmanager
    def time(self, phase: str, layer: str | None, num_tokens: int):
        """Bracket a phase with CUDA events. No-op during graph capture
        and, for MoE phases, outside a begin_step()-opened real step."""
        is_total = phase == "total"
        record = not (
            self._closed
            or (not is_total and not self._in_step)
            or torch.cuda.is_current_stream_capturing()
        )
        pair = self._acquire_pair() if record else None
        if pair is not None:
            pair[0].record()
        try:
            yield
        finally:
            if pair is not None:
                pair[1].record()
                self._in_flight.append(
                    (pair[0], pair[1], phase, layer, num_tokens, self._seq)
                )
            if is_total:
                self._in_step = False

    def drain(self, blocking: bool = False):
        """Harvest completed event pairs from the head of the ring."""
        while self._in_flight:
            start_evt, end_evt, phase, layer, num_tokens, seq = (
                self._in_flight[0]
            )
            if blocking:
                end_evt.synchronize()
            elif not end_evt.query():
                break
            self._in_flight.popleft()
            self._rows.append(
                json.dumps(
                    {
                        "kind": (
                            "model_forward" if phase == "total" else "moe_phase"
                        ),
                        "layer": layer,
                        "phase": phase,
                        "ms": start_evt.elapsed_time(end_evt),
                        "num_tokens": num_tokens,
                        "seq": seq,
                    }
                )
            )
            self._free.append((start_evt, end_evt))
        if len(self._rows) >= _ROW_FLUSH_BATCH or (blocking and self._rows):
            self._fh.write("\n".join(self._rows) + "\n")
            self._fh.flush()
            self._rows.clear()

    def close(self):
        if self._closed:
            return
        try:
            self.drain(blocking=True)
            if self._skipped:
                logger.warning(
                    "MoE phase timer dropped %d phase timings "
                    "(ring exhausted).",
                    self._skipped,
                )
            self._fh.close()
        finally:
            self._closed = True


_timer: MoEPhaseTimer | None = None


def get_moe_phase_timer() -> MoEPhaseTimer | None:
    """Process-wide timer singleton; None when timing is disabled."""
    global _timer
    if not MOE_PHASE_TIMING_ENABLED:
        return None
    if _timer is None:
        if torch.distributed.is_initialized():
            tag = f"rank{torch.distributed.get_rank()}"
        else:
            tag = f"pid{os.getpid()}"
        path = f"{_TIMING_FILE_STEM}.{tag}.jsonl"
        _timer = MoEPhaseTimer(path)
        logger.info("MoE phase timing enabled; writing %s", path)
    return _timer
