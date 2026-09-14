"""Optional ``torch.compile`` fusion for routing functions.

The routers are tens of small elementwise/scatter kernels per layer; in eager
mode their launch overhead (~15 us each) rivals the expert GEMMs they steer.
Wrapping the post-top-k logic with ``torch.compile(dynamic=True)`` fuses the
chains into a handful of Inductor kernels. Default mode only (no
"reduce-overhead"), so the generated kernels compose with vLLM's own CUDA-graph
capture. Compilation happens lazily on the first call (vLLM's warm-up runs
absorb it); any failure permanently falls back to the eager function with one
warning. ``BASELINES_ROUTING_BACKEND=eager`` disables compilation globally;
``triton`` selects the hand-written kernels in ``baselines/<name>/kernels.py``
(the routers dispatch to them themselves, ``maybe_compile`` then returns ``fn``).
See ``baselines/README.md`` ("Routing backends") for measured overheads.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import torch

logger = logging.getLogger(__name__)

BACKENDS = ("eager", "compile", "triton")


def default_backend() -> str:
    env = os.environ.get("BASELINES_ROUTING_BACKEND", "").strip().lower()
    return env if env in BACKENDS else "compile"


def _raise_recompile_limit(minimum: int = 64) -> None:
    """Several router configurations (models, modes, EP sizes) share one
    function; Dynamo's default limit of 8 variants would silently drop later
    ones back to eager."""
    cfg = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        try:
            if getattr(cfg, name) < minimum:
                setattr(cfg, name, minimum)
        except AttributeError:
            continue


class CompiledFunction:
    """Calls a ``torch.compile``d version of ``fn`` with eager fallback."""

    def __init__(self, fn: Callable, *, name: str, dynamic: bool = True) -> None:
        self.fn = fn
        self.name = name
        self.dynamic = dynamic
        self._compiled: Callable | None = None
        self._failed = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._failed:
            return self.fn(*args, **kwargs)
        if self._compiled is None:
            try:
                _raise_recompile_limit()
                self._compiled = torch.compile(
                    self.fn, dynamic=self.dynamic, fullgraph=False
                )
            except Exception as exc:  # pragma: no cover
                logger.warning(
                    "torch.compile unavailable for %s (%s); using eager", self.name, exc
                )
                self._failed = True
                return self.fn(*args, **kwargs)
        try:
            return self._compiled(*args, **kwargs)
        except Exception as exc:
            logger.warning(
                "torch.compile failed for %s (%s); falling back to eager",
                self.name,
                exc,
            )
            self._failed = True
            return self.fn(*args, **kwargs)


def maybe_compile(fn: Callable, *, name: str, backend: str) -> Callable:
    if backend == "compile":
        return CompiledFunction(fn, name=name)
    return fn
