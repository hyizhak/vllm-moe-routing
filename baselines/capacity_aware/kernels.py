"""Triton-backed Capacity-Aware routing (Token Drop / Expanded Drop).

Hybrid: the per-expert top-``C`` selection stays a single ``torch.topk`` per
device segment (``E`` columns at once), everything around it is two Triton
programs per token:

1. ``_build_key``: dense ranking key ``[T, E]`` = score for the token's
   proposals (its top-k, plus its device's experts under Expanded Drop),
   ``-inf`` elsewhere.
2. ``_finalize``: from the keep mask, apply the argmax fallback, renormalise the
   kept weights and pack the ``k (+ m)`` output slots.

Supported here: strategy ``score``, both modes, both scopes, no
``max_experts_per_token`` trim (the router falls back to eager/compile for the
other strategies or the trim).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from baselines.capacity_aware.routing import (
    DevicePlacement,
    Segment,
    expert_capacity,
)


@triton.jit
def _build_key(
    probs_ptr,
    top_i_ptr,
    key_ptr,
    token_rank_ptr,
    expert_rank_ptr,
    num_tokens,
    num_experts,
    K: tl.constexpr,
    EXPANDED: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    if row < num_tokens:
        offs = tl.arange(0, BLOCK_E)
        m = offs < num_experts
        p = tl.load(probs_ptr + row * num_experts + offs, mask=m, other=0.0)
        cand = tl.zeros([BLOCK_E], dtype=tl.int1)
        for j in tl.static_range(K):
            e = tl.load(top_i_ptr + row * K + j)
            cand = cand | (offs == e)
        if EXPANDED:
            my_rank = tl.load(token_rank_ptr + row)
            er = tl.load(expert_rank_ptr + offs, mask=m, other=-1)
            cand = cand | (er == my_rank)
        key = tl.where(cand & m, p, float("-inf"))
        tl.store(key_ptr + row * num_experts + offs, key, mask=m)


@triton.jit
def _finalize(
    probs_ptr,
    key_ptr,
    keep_ptr,
    top_i_ptr,
    local_ptr,
    token_rank_ptr,
    out_w_ptr,
    out_ids_ptr,
    num_tokens,
    num_experts,
    K: tl.constexpr,
    M: tl.constexpr,
    RENORM: tl.constexpr,
    FALLBACK: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Pack the kept proposals into ``K + M`` slots and renormalise.

    The denominator is accumulated slot by slot in packed order (top-k slots,
    then local experts), the same left-to-right chain the eager reference and
    the compiled backend use, so all three produce bit-identical weights."""
    row = tl.program_id(0)
    if row < num_tokens:
        rowbase = row * num_experts
        S: tl.constexpr = K + M
        base = row * S
        no_kept = False
        if FALLBACK:
            offs = tl.arange(0, BLOCK_E)
            m = offs < num_experts
            keepv = tl.load(keep_ptr + rowbase + offs, mask=m, other=0) != 0
            keyv = tl.load(key_ptr + rowbase + offs, mask=m, other=float("-inf"))
            no_kept = tl.sum((keepv & (keyv > float("-inf"))).to(tl.int32), axis=0) == 0
        my_rank = 0
        if M > 0:
            my_rank = tl.load(token_rank_ptr + row)
        # pass 1: sequential denominator over the packed slots
        denom = 0.0
        for j in tl.static_range(K):
            e = tl.load(top_i_ptr + row * K + j)
            kept = (tl.load(keep_ptr + rowbase + e) != 0) & (
                tl.load(key_ptr + rowbase + e) > float("-inf")
            )
            if FALLBACK:  # noqa: SIM102 (static Triton branches)
                if j == 0:
                    kept = kept | no_kept
            denom += tl.where(kept, tl.load(probs_ptr + rowbase + e), 0.0)
        if M > 0:
            for j in tl.static_range(M):
                e = tl.load(local_ptr + my_rank * M + j)
                valid = e >= 0
                es = tl.where(valid, e, 0)
                dup = 0
                for t in tl.static_range(K):
                    dup = dup | (tl.load(top_i_ptr + row * K + t) == e)
                kept = (
                    valid
                    & (dup == 0)
                    & (tl.load(keep_ptr + rowbase + es) != 0)
                    & (tl.load(key_ptr + rowbase + es) > float("-inf"))
                )
                denom += tl.where(kept, tl.load(probs_ptr + rowbase + es), 0.0)
        d = tl.maximum(denom, 1e-20)
        # pass 2: weights and ids
        for j in tl.static_range(K):
            e = tl.load(top_i_ptr + row * K + j)
            kept = (tl.load(keep_ptr + rowbase + e) != 0) & (
                tl.load(key_ptr + rowbase + e) > float("-inf")
            )
            if FALLBACK:  # noqa: SIM102 (static Triton branches)
                if j == 0:
                    kept = kept | no_kept
            p = tl.load(probs_ptr + rowbase + e)
            if RENORM:  # noqa: SIM108 (constexpr branch)
                w = tl.math.div_rn(p, d)  # IEEE RN: bit-exact vs torch
            else:
                w = p
            tl.store(out_w_ptr + base + j, tl.where(kept, w, 0.0))
            tl.store(out_ids_ptr + base + j, tl.where(kept, e, -1))
        if M > 0:
            for j in tl.static_range(M):
                e = tl.load(local_ptr + my_rank * M + j)
                valid = e >= 0
                es = tl.where(valid, e, 0)
                dup = 0
                for t in tl.static_range(K):
                    dup = dup | (tl.load(top_i_ptr + row * K + t) == e)
                kept = (
                    valid
                    & (dup == 0)
                    & (tl.load(keep_ptr + rowbase + es) != 0)
                    & (tl.load(key_ptr + rowbase + es) > float("-inf"))
                )
                p = tl.load(probs_ptr + rowbase + es)
                if RENORM:  # noqa: SIM108 (constexpr branch)
                    w = tl.math.div_rn(p, d)  # IEEE RN: bit-exact vs torch
                else:
                    w = p
                tl.store(out_w_ptr + base + K + j, tl.where(kept, w, 0.0))
                tl.store(out_ids_ptr + base + K + j, tl.where(kept, e, -1))


_TOKEN_RANK_CACHE: dict[tuple, torch.Tensor] = {}
_PLACEMENT_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _token_ranks(t: int, segments, device) -> torch.Tensor:
    """Per-token device rank, cached per (t, segments, device). Shapes are
    static per captured batch size, so the cached buffer is CUDA-graph safe
    and the per-call segment fills disappear."""
    key = (t, tuple((s.start, s.end, s.rank) for s in segments), str(device))
    tr = _TOKEN_RANK_CACHE.get(key)
    if tr is None:
        tr = torch.zeros(t, dtype=torch.int32, device=device)
        for seg in segments:
            tr[seg.start : seg.end] = seg.rank
        if torch.cuda.is_current_stream_capturing():
            # kernels issued during capture only run at replay: the buffer has
            # no valid content yet, so it must not be shared through the cache
            return tr
        if len(_TOKEN_RANK_CACHE) > 4096:
            _TOKEN_RANK_CACHE.clear()
        _TOKEN_RANK_CACHE[key] = tr
    return tr


def _placement_i32(placement) -> tuple[torch.Tensor, torch.Tensor]:
    """int32 copies of the placement tables, converted once per placement."""
    key = (
        id(placement),
        placement.expert_rank.data_ptr(),
        placement.local_table.data_ptr(),
    )
    hit = _PLACEMENT_CACHE.get(key)
    if hit is None:
        hit = (
            placement.expert_rank.to(torch.int32).contiguous(),
            placement.local_table.to(torch.int32).contiguous(),
        )
        if len(_PLACEMENT_CACHE) > 256:
            _PLACEMENT_CACHE.clear()
        _PLACEMENT_CACHE[key] = hit
    return hit


def capacity_aware_route_triton(
    probs: torch.Tensor,
    top_k: int,
    gamma: float | None,
    *,
    segments: list[Segment],
    placement: DevicePlacement,
    mode: str,
    scope: str,
    renormalize: bool,
    keep_empty_fallback: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton/torch hybrid with the same contract as ``capacity_aware_route``
    (strategy 'score', no per-token trim)."""
    t, e = probs.shape
    device = probs.device
    probs = probs.contiguous().to(torch.float32)
    top_i = torch.topk(probs, k=top_k, dim=-1).indices.to(torch.int32).contiguous()
    expanded = mode == "expanded_drop"
    m = placement.local_table.shape[1] if expanded else 0
    token_rank = _token_ranks(t, segments, device)
    expert_rank_i32, local_table_i32 = _placement_i32(placement)
    block_e = triton.next_power_of_2(e)
    out_w = torch.empty(t, top_k + m, dtype=torch.float32, device=device)
    out_ids = torch.empty(t, top_k + m, dtype=torch.int32, device=device)
    if t == 0:
        return out_w, out_ids
    key = torch.empty(t, e, dtype=torch.float32, device=device)
    _build_key[(t,)](
        probs,
        top_i,
        key,
        token_rank,
        expert_rank_i32,
        t,
        e,
        K=top_k,
        EXPANDED=expanded,
        BLOCK_E=block_e,
    )
    if gamma is None:
        keep = torch.ones(t, e, dtype=torch.int8, device=device)
    else:
        keep = torch.zeros(t, e, dtype=torch.int8, device=device)
        for seg in segments:
            n = seg.end - seg.start
            if n <= 0:
                continue
            key_seg = key[seg.start : seg.end]
            keep_seg = keep[seg.start : seg.end]
            if scope == "expert":
                cap = expert_capacity(gamma, top_k, n, e)
                if cap >= n:
                    keep_seg.fill_(
                        1
                    )  # -inf (non-proposal) entries are rejected in _finalize
                else:
                    idx = torch.topk(key_seg, k=cap, dim=0).indices
                    keep_seg.scatter_(0, idx, 1)
            else:
                cap = expert_capacity(gamma, top_k, n, placement.num_devices)
                for cols in placement.device_columns:
                    if cols.numel() == 0:
                        continue
                    sub = key_seg.index_select(1, cols)
                    flat = sub.reshape(-1)
                    if cap >= flat.numel():
                        keep_seg[:, cols] = 1
                    else:
                        idx = torch.topk(flat, k=cap).indices
                        chosen = torch.zeros_like(flat, dtype=torch.int8).scatter_(
                            0, idx, 1
                        )
                        keep_seg[:, cols] = chosen.view_as(sub)
    _finalize[(t,)](
        probs,
        key,
        keep,
        top_i,
        local_table_i32,
        token_rank,
        out_w,
        out_ids,
        t,
        e,
        K=top_k,
        M=m,
        RENORM=bool(renormalize),
        FALLBACK=bool(keep_empty_fallback),
        BLOCK_E=block_e,
    )
    return out_w, out_ids
