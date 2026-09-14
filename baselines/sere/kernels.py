"""Triton kernels for SERE's post-top-k step (Algorithm 2 + duplicate merge).

Three small launches replace ~60 eager kernels:

1. ``_mark_primary``: union of every token's top-S ids -> ``primary[E]``.
2. ``_expert_target``: one program per expert ``u``: most similar primary
   expert (strict ``>`` scan from index 0, i.e. lowest index wins ties) and the
   Algorithm-2 keep rule -> ``target[u]``.
3. ``_apply``: one program per token: ``new = target[id]``, optional duplicate
   merge into the first occurrence, statistics (re-routed slots via atomics,
   active-expert masks via plain stores).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mark_primary(
    ids_ptr,
    primary_ptr,
    num_tokens,
    K: tl.constexpr,
    S: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    for s in tl.static_range(S):
        e = tl.load(ids_ptr + rows * K + s, mask=row_mask, other=-1)
        valid = row_mask & (e >= 0)
        tl.store(primary_ptr + e, tl.full([BLOCK_T], 1, tl.int32), mask=valid)


@triton.jit
def _expert_target(
    sim_ptr, primary_ptr, target_ptr, num_experts, threshold, BLOCK_E: tl.constexpr
):
    u = tl.program_id(0)
    best_sim = float("-inf")
    best_v = 0
    for start in range(0, num_experts, BLOCK_E):
        v = start + tl.arange(0, BLOCK_E)
        m = v < num_experts
        sim = tl.load(sim_ptr + u * num_experts + v, mask=m, other=float("-inf"))
        prim = tl.load(primary_ptr + v, mask=m, other=0)
        cand = tl.where(prim != 0, sim, float("-inf"))
        blk_max = tl.max(cand, axis=0)
        blk_arg = tl.argmax(cand, axis=0)  # lowest index among ties
        take = blk_max > best_sim
        best_v = tl.where(take, start + blk_arg, best_v)
        best_sim = tl.where(take, blk_max, best_sim)
    is_primary = tl.load(primary_ptr + u) != 0
    keep = is_primary | ((threshold > 0.0) & (best_sim < threshold))
    tl.store(target_ptr + u, tl.where(keep, u, best_v).to(tl.int32))


@triton.jit
def _apply(
    ids_ptr,
    w_ptr,
    target_ptr,
    out_ids_ptr,
    out_w_ptr,
    before_ptr,
    after_ptr,
    rerouted_ptr,
    num_tokens,
    K: tl.constexpr,
    MERGE: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_tokens:
        base = row * K
        rerouted = 0
        # pass 1: map ids, mark statistics
        for j in tl.static_range(K):
            e = tl.load(ids_ptr + base + j)
            w = tl.load(w_ptr + base + j)
            if e >= 0:
                t = tl.load(target_ptr + e)
                tl.store(before_ptr + e, 1)
                tl.store(after_ptr + t, 1)
                rerouted += (t != e).to(tl.int32)
            else:
                t = e
            tl.store(out_ids_ptr + base + j, t)
            tl.store(out_w_ptr + base + j, w)
        tl.atomic_add(rerouted_ptr, rerouted)
        if MERGE:
            # pass 2: fold duplicates into their first occurrence
            for j in tl.static_range(K):
                e_j = tl.load(out_ids_ptr + base + j)
                if e_j >= 0:
                    w_j = tl.load(out_w_ptr + base + j)
                    for jj in tl.static_range(K):
                        if jj < j:
                            e_jj = tl.load(out_ids_ptr + base + jj)
                            if e_jj == e_j:
                                w_jj = tl.load(out_w_ptr + base + jj)
                                tl.store(out_w_ptr + base + jj, w_jj + w_j)
                                tl.store(out_ids_ptr + base + j, -1)
                                tl.store(out_w_ptr + base + j, 0.0)
                                w_j = 0.0
                                e_j = -1


def sere_post_topk_triton(
    ids: torch.Tensor,
    weights: torch.Tensor,
    similarity: torch.Tensor,
    select_top_k: int,
    threshold: float,
    merge_duplicates: bool,
    num_experts: int,
):
    """Same contract as :func:`baselines.sere.vllm_integration.sere_post_topk`."""
    t, k = ids.shape
    ids = ids.contiguous()
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    weights = weights.contiguous().to(torch.float32)
    sim = similarity.contiguous()
    scratch = torch.zeros(
        3 * (num_experts + 1) + 1, dtype=torch.int32, device=ids.device
    )
    primary = scratch[: num_experts + 1]
    before = scratch[num_experts + 1 : 2 * (num_experts + 1)]
    after = scratch[2 * (num_experts + 1) : 3 * (num_experts + 1)]
    rerouted = scratch[3 * (num_experts + 1) :]
    target = torch.empty(num_experts, dtype=torch.int32, device=ids.device)
    out_ids = torch.empty_like(ids)
    out_w = torch.empty_like(weights)
    if t > 0:
        block_t = 128
        _mark_primary[(triton.cdiv(t, block_t),)](
            ids, primary, t, K=k, S=select_top_k, BLOCK_T=block_t
        )
        _expert_target[(num_experts,)](
            sim,
            primary,
            target,
            num_experts,
            float(threshold),
            BLOCK_E=min(128, triton.next_power_of_2(num_experts)),
        )
        _apply[(t,)](
            ids,
            weights,
            target,
            out_ids,
            out_w,
            before,
            after,
            rerouted,
            t,
            K=k,
            MERGE=bool(merge_duplicates),
        )
    return (
        out_w,
        out_ids,
        rerouted[0],
        before[:num_experts].sum(),
        after[:num_experts].sum(),
    )
