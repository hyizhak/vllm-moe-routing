# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step, per-DP-rank record of real vs DP-padded token counts.

Set ``VLLM_LASER_STEP_TOKENS_DIR`` to a directory and every DP rank appends
one JSONL row per model-forward step to ``steptok-rank{DP}-pid{PID}.jsonl``.

This is the one quantity the serving campaign never recorded.  Under CUDA
graphs ``gpu_model_runner`` sets ``allow_dp_padding=True`` and
``dp_utils.coordinate_batch_across_dp`` pads every DP rank up to the maximum
token count across ranks; ``forward_impl_chunked`` then runs the MoE over all
of those rows, padded ones included.  The padding factor is therefore a
per-step multiplier on MoE work that no client-side metric can see, and it is
exactly the term that separates a graph-mode step from an eager one.

Unlike the DeepEP sidecar (``deepep_stats_logger.py``) this logger sits at the
model-runner level, outside any captured region, so it keeps reporting under
CUDA graph capture and replay.

Row schema (all host values, one row per forward):
    step        0-based forward ordinal on this rank
    unpadded    tokens the scheduler actually gave this rank
    padded      tokens this rank executes after DP padding
    dp_min/max/sum  the same padded count across all DP ranks
    reqs        requests in the batch
    pf_reqs     requests contributing >1 token (i.e. prefill/chunked prefill)
    pf_tokens   tokens belonging to those requests
    uniform     scheduler's uniform_decode flag
    pad_on      whether DP padding was enabled for this step
"""

from __future__ import annotations

import atexit
import json
import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

STEP_TOKENS_DIR_ENV = "VLLM_LASER_STEP_TOKENS_DIR"

_FLUSH_EVERY = 512


class StepTokenLogger:
    """Buffered JSONL writer for per-step token accounting."""

    def __init__(self, directory: str, dp_rank: int) -> None:
        os.makedirs(directory, exist_ok=True)
        self._pid = os.getpid()
        self._dp_rank = dp_rank
        self._path = os.path.join(
            directory, f"steptok-rank{dp_rank}-pid{self._pid}.jsonl"
        )
        self._handle = open(self._path, "a", encoding="utf-8")
        self._rows: list[str] = []
        self._step = 0
        self._active = True
        atexit.register(self.close)
        logger.info("Step token logger: %s", self._path)

    def record(
        self,
        *,
        num_tokens_unpadded: int,
        num_tokens_across_dp: Any,
        dp_rank: int,
        num_scheduled_tokens: Any,
        num_reqs: int,
        uniform_decode: bool,
        dp_padding_allowed: bool,
    ) -> None:
        if not self._active:
            return
        try:
            if num_tokens_across_dp is None:
                across = [int(num_tokens_unpadded)]
            else:
                across = [int(x) for x in num_tokens_across_dp.tolist()]
            padded = across[dp_rank] if dp_rank < len(across) else across[0]

            # Requests contributing more than one token are prefills (or
            # chunked prefills); decodes contribute exactly one.
            pf_reqs = 0
            pf_tokens = 0
            for i in range(num_reqs):
                n = int(num_scheduled_tokens[i])
                if n > 1:
                    pf_reqs += 1
                    pf_tokens += n

            row = {
                "step": self._step,
                "unpadded": int(num_tokens_unpadded),
                "padded": int(padded),
                "dp_min": min(across),
                "dp_max": max(across),
                "dp_sum": sum(across),
                "reqs": int(num_reqs),
                "pf_reqs": pf_reqs,
                "pf_tokens": pf_tokens,
                "uniform": bool(uniform_decode),
                "pad_on": bool(dp_padding_allowed),
            }
            self._step += 1
            self._rows.append(json.dumps(row, separators=(",", ":")))
            if len(self._rows) >= _FLUSH_EVERY:
                self.flush()
        except Exception:  # never take the engine down for telemetry
            logger.exception("Step token logger disabled after an error")
            self._active = False

    def flush(self) -> None:
        if not self._rows:
            return
        try:
            self._handle.write("\n".join(self._rows) + "\n")
            self._handle.flush()
        except Exception:
            logger.exception("Step token logger flush failed")
            self._active = False
        finally:
            self._rows.clear()

    def close(self) -> None:
        if not self._active and not self._rows:
            return
        self.flush()
        try:
            self._handle.close()
        except Exception:
            pass
        self._active = False


def maybe_create_step_token_logger(dp_rank: int) -> StepTokenLogger | None:
    """Return a logger if ``VLLM_LASER_STEP_TOKENS_DIR`` is set, else None."""
    directory = os.environ.get(STEP_TOKENS_DIR_ENV)
    if not directory:
        return None
    try:
        return StepTokenLogger(directory, dp_rank)
    except Exception:
        logger.exception("Could not start the step token logger")
        return None
