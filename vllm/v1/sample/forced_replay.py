# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forced-token replay for workload-controlled A/B profiling.

Set ``VLLM_FORCED_TOKENS_PATH`` to a JSON file recording, per request id,
the token ids emitted by a reference run. After sampling, the sampled token
id of each request is overridden in place with the recorded token for that
(request, generated position). The forward pass, router, and all expert
communication still run on real hidden states — only the *emitted* token is
forced — so two runs that differ only in expert routing see identical
input ids, batch composition, and sequence lengths at every step.

Recording file schema (one file per engine/DP-rank process):

    {
      "version": 1,
      "requests": {"0": [token, token, ...], "1": [...], ...},
      ...anything else is ignored...
    }

Design constraints honoured here:
- No host synchronisation on the critical path: the per-step index build is
  pure numpy over CPU-resident batch state, uploads are ``non_blocking``
  from pinned staging buffers, and the override is a GPU-side gather +
  ``torch.where`` + in-place ``copy_``. The pre-existing D2H sync in
  ``_to_list``/bookkeeping is unchanged and happens after the override.
- In-place mutation of ``SamplerOutput.sampled_token_ids`` preserves object
  identity for the async-scheduling path, which stores the same tensor as
  ``input_batch.prev_sampled_token_ids``.
- Spec decode is unsupported: rows with more than one sampled token are left
  untouched (counted in stats).
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FORCED_TOKENS_PATH_ENV = "VLLM_FORCED_TOKENS_PATH"


class ForcedTokenReplay:
    def __init__(self, path: str) -> None:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        requests: dict[str, list[int]] = payload["requests"]
        self._path = path
        flat: list[int] = []
        self.base_offset: dict[str, int] = {}
        self.length: dict[str, int] = {}
        for request_id, tokens in requests.items():
            self.base_offset[request_id] = len(flat)
            self.length[request_id] = len(tokens)
            flat.extend(int(token) for token in tokens)
        self._flat_cpu = np.asarray(flat, dtype=np.int32)
        # GPU/pinned state built lazily on first use (CUDA context ready).
        self._flat_gpu: torch.Tensor | None = None
        self._index_pinned: torch.Tensor | None = None
        self._mask_pinned: torch.Tensor | None = None
        self._announced = False
        self.stats = {
            "steps": 0,
            "rows_forced": 0,
            "rows_unknown_request": 0,
            "rows_past_end": 0,
            "rows_prefill_or_negative": 0,
            "steps_multi_token_skipped": 0,
        }

    def _ensure_device_state(self, device: torch.device, max_rows: int) -> None:
        if self._flat_gpu is None:
            self._flat_gpu = torch.from_numpy(self._flat_cpu).to(device)
        if self._index_pinned is None or self._index_pinned.shape[0] < max_rows:
            self._index_pinned = torch.empty(
                max_rows, dtype=torch.int64, pin_memory=True
            )
            self._mask_pinned = torch.empty(
                max_rows, dtype=torch.bool, pin_memory=True
            )

    @torch.inference_mode()
    def override(self, input_batch, sampled_token_ids: torch.Tensor) -> None:
        """Overwrite sampled ids in place with the recorded tokens.

        ``sampled_token_ids`` is the ``[num_reqs, 1]`` int32 GPU tensor from
        ``SamplerOutput``; row i corresponds to ``input_batch.req_ids[i]``.
        """
        if sampled_token_ids.ndim != 2 or sampled_token_ids.shape[-1] != 1:
            self.stats["steps_multi_token_skipped"] += 1
            return
        num_reqs = sampled_token_ids.shape[0]
        if num_reqs == 0:
            return
        req_ids = input_batch.req_ids
        # 0-based index of the token being emitted within the generated
        # (post-prompt) sequence; pure CPU numpy, valid before bookkeeping
        # advances the counters.
        gen_index = (
            input_batch.num_tokens_no_spec[:num_reqs]
            - input_batch.num_prompt_tokens[:num_reqs]
        )

        self._ensure_device_state(
            sampled_token_ids.device, input_batch.token_ids_cpu.shape[0]
        )
        assert self._index_pinned is not None and self._mask_pinned is not None
        index_np = self._index_pinned.numpy()
        mask_np = self._mask_pinned.numpy()
        stats = self.stats
        stats["steps"] += 1
        for row in range(num_reqs):
            request_id = req_ids[row]
            base = self.base_offset.get(request_id)
            if base is None:
                index_np[row] = 0
                mask_np[row] = False
                stats["rows_unknown_request"] += 1
                continue
            position = int(gen_index[row])
            if position < 0:
                index_np[row] = 0
                mask_np[row] = False
                stats["rows_prefill_or_negative"] += 1
            elif position >= self.length[request_id]:
                index_np[row] = 0
                mask_np[row] = False
                stats["rows_past_end"] += 1
            else:
                index_np[row] = base + position
                mask_np[row] = True
                stats["rows_forced"] += 1

        device = sampled_token_ids.device
        index_gpu = self._index_pinned[:num_reqs].to(device, non_blocking=True)
        mask_gpu = self._mask_pinned[:num_reqs].to(device, non_blocking=True)
        assert self._flat_gpu is not None
        forced = self._flat_gpu[index_gpu]
        column = sampled_token_ids[:, 0]
        column.copy_(torch.where(mask_gpu, forced, column))

        if not self._announced:
            self._announced = True
            logger.info(
                "Forced-token replay active (%s): %d requests, %d tokens.",
                self._path,
                len(self.base_offset),
                int(self._flat_cpu.shape[0]),
            )


_replay: ForcedTokenReplay | None = None
_replay_failed = False


def get_forced_token_replay() -> ForcedTokenReplay | None:
    """Process-wide replay hook; ``None`` on the normal serving path."""
    global _replay, _replay_failed
    if _replay is not None or _replay_failed:
        return _replay
    path = os.environ.get(FORCED_TOKENS_PATH_ENV)
    if not path:
        _replay_failed = True
        return None
    try:
        _replay = ForcedTokenReplay(path)
    except Exception:
        _replay_failed = True
        logger.exception(
            "Failed to load forced-token replay file %s; replay disabled.", path
        )
    return _replay
