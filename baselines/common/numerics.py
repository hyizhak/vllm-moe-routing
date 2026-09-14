"""Order-fixed reductions shared by the eager routers and their fused backends.

Routing weights are renormalised over the kept slots. ``Tensor.sum`` (eager),
Inductor's generated reduction and Triton's ``tl.sum`` each use a different
summation tree, so the same kept probabilities come out differing in the last
fp32 ulp -- enough for bf16 inference to drift into different greedy
generations after a few dozen layers, which makes backends impossible to
validate against each other inside the engine. All backends therefore add the
kept slots *sequentially in packed-slot order*, ``((p0 + p1) + p2) + ...``,
which every backend reproduces bit-exactly: eager as a chain of elementwise
adds (one tiny kernel per slot, reference path only), Inductor by fusing that
chain without reassociating it, Triton with a static loop.
"""

from __future__ import annotations

import torch


def sequential_sum(x: torch.Tensor) -> torch.Tensor:
    """Sum ``x`` over its last dimension strictly left to right.

    Returns a ``[..., 1]`` tensor so it broadcasts as a denominator.
    """
    acc = x[..., 0:1]
    for j in range(1, x.shape[-1]):
        acc = acc + x[..., j : j + 1]
    return acc
