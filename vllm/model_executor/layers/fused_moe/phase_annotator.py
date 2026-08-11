# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Low-overhead NVTX annotations for Nsight Systems MoE breakdowns.

Set ``VLLM_MOE_NSYS_PROFILE=1`` before importing vLLM to annotate model
forwards and the dispatch/compute/combine portions of each MoE layer.  This
module deliberately does not create CUDA events, synchronize streams, or
write per-step files.  Nsight Systems projects the NVTX ranges onto the GPU
operations launched inside them.

During CUDA graph construction the same ranges label node-creation calls;
the analyzer maps those node IDs to node-level replay activity. NVTX itself
does not add CUDA work to the captured graph.

The companion analyzer relies on the stable marker formats below.  Keep the
step marker small because it is formatted once per model forward; phase names
are cached because they repeat for every layer and step.
"""

import os

import torch

NSYS_STEP_PREFIX = "vllm_moe_step|tokens="
NSYS_PHASE_PREFIX = "vllm_moe_phase|"

MOE_NSYS_PROFILE_ENABLED = os.environ.get("VLLM_MOE_NSYS_PROFILE") == "1"


class _NvtxRange:
    """Reusable context manager that avoids generator allocation per phase."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __enter__(self) -> None:
        torch.cuda.nvtx.range_push(self.name)

    def __exit__(self, *_) -> None:
        torch.cuda.nvtx.range_pop()


class MoENsysAnnotator:
    """Emit only the NVTX ranges needed by the time-breakdown analyzer."""

    def __init__(self) -> None:
        self._phase_ranges: dict[tuple[str, str | None], _NvtxRange] = {}

    def step(self, num_tokens: int) -> _NvtxRange:
        return _NvtxRange(f"{NSYS_STEP_PREFIX}{num_tokens}")

    def phase(self, phase: str, layer: str | None) -> _NvtxRange:
        key = (phase, layer)
        nvtx_range = self._phase_ranges.get(key)
        if nvtx_range is None:
            nvtx_range = _NvtxRange(f"{NSYS_PHASE_PREFIX}{phase}|{layer or '?'}")
            self._phase_ranges[key] = nvtx_range
        return nvtx_range


_annotator: MoENsysAnnotator | None = None


def get_moe_nsys_annotator() -> MoENsysAnnotator | None:
    """Return the process-wide annotator, or ``None`` on the normal path."""
    global _annotator
    if not MOE_NSYS_PROFILE_ENABLED:
        return None
    if _annotator is None:
        _annotator = MoENsysAnnotator()
    return _annotator
