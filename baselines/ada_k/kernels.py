"""Triton kernel for Ada-K's post-top-k step (argmax decision + slot masking).

One matmul (allocator logits) plus one program per token: argmax over the N
count classes, ``k* = clamp(argmax + 1)``, renormalise the first ``k*`` of the
``max_k`` descending top-k probabilities and mask the rest.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.nn import functional as F


@triton.jit
def _decide_and_mask(
    logits_ptr,
    top_p_ptr,
    top_i_ptr,
    out_w_ptr,
    out_ids_ptr,
    kstar_ptr,
    num_tokens,
    num_classes,
    min_k,
    max_k,
    scale,
    RENORM: tl.constexpr,
    MAXK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_tokens:
        offs = tl.arange(0, BLOCK_N)
        logits = tl.load(
            logits_ptr + row * num_classes + offs,
            mask=offs < num_classes,
            other=float("-inf"),
        )
        action = tl.argmax(logits, axis=0)  # first maximal class, like torch.argmax
        kstar = tl.minimum(tl.maximum(action + 1, min_k), max_k)
        tl.store(kstar_ptr + row, kstar.to(tl.int64))
        base = row * MAXK
        denom = 0.0
        if RENORM:
            for j in tl.static_range(MAXK):
                p = tl.load(top_p_ptr + base + j)
                denom += tl.where(j < kstar, p, 0.0)
        for j in tl.static_range(MAXK):
            p = tl.load(top_p_ptr + base + j)
            e = tl.load(top_i_ptr + base + j)
            keep = j < kstar
            if RENORM:  # noqa: SIM108 (constexpr branch)
                w = tl.math.div_rn(p, denom)  # IEEE RN: bit-exact vs torch
            else:
                w = p * scale
            tl.store(out_w_ptr + base + j, tl.where(keep, w, 0.0))
            tl.store(out_ids_ptr + base + j, tl.where(keep, e, -1))


def ada_k_post_topk_triton(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    top_p: torch.Tensor,
    top_i: torch.Tensor,
    min_k: int,
    max_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
):
    """Same contract as :func:`baselines.ada_k.vllm_integration.ada_k_post_topk`."""
    logits = F.linear(hidden_states.to(torch.float32), weight).contiguous()
    t, n = logits.shape
    top_p = top_p.contiguous().to(torch.float32)
    top_i = top_i.contiguous()
    if top_i.dtype != torch.int32:
        top_i = top_i.to(torch.int32)
    out_w = torch.empty_like(top_p)
    out_ids = torch.empty_like(top_i)
    kstar = torch.empty(t, dtype=torch.int64, device=logits.device)
    if t > 0:
        _decide_and_mask[(t,)](
            logits,
            top_p,
            top_i,
            out_w,
            out_ids,
            kstar,
            t,
            n,
            int(min_k),
            int(max_k),
            float(routed_scaling_factor),
            RENORM=bool(renormalize),
            MAXK=top_p.shape[1],
            BLOCK_N=triton.next_power_of_2(n),
        )
    return out_w, out_ids, None, kstar  # divided in-kernel (div_rn)
