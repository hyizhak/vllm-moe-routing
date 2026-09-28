"""Capacity-Aware Token Drop and Expanded Drop (paper section 4, App. E).

Definitions (per *device batch*: the paper enforces capacity on the tokens of
each local device before all-to-all, so no communication is added):

* expert capacity ``C = ceil(gamma * k * t / E)`` for ``t`` tokens in the
  segment, ``E`` experts, top-``k`` routing (the official code's rounding);
  device scope (§5.2 "Device-Level"): ``C_dev = ceil(gamma * k * t / D)`` on
  the summed load of a device's experts.
* **Token Drop** (Alg. 1): every token proposes its top-``k`` experts; an
  expert over capacity keeps only its ``C`` highest-scoring proposals
  (Eq. 8-10; exactly ``C``, ties broken arbitrarily as in the released code).
* **Expanded Drop** (Alg. 2): each token additionally proposes the ``m``
  experts hosted on its own device; capacity is then enforced on the union.
  Survivors are all kept, so a token may end with more than ``k`` experts
  (the paper's choice, App. D); ``max_experts_per_token=k`` reproduces the
  released code, which trims back to the best ``k``.
* Scoring strategies (§4): ``score`` (softmax gating probability, default),
  ``order`` / ``reverse_order`` (position in the batch), ``random``.
* A token whose every proposal was dropped keeps its argmax expert (the
  released code's fallback); routing weights of the kept experts are
  renormalised when the model renormalises top-k weights.

All shapes are static (loops only over host-side segment / device counts), so
the function is CUDA-graph capturable.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from baselines.common.numerics import sequential_sum

INVALID_EXPERT_ID = -1
MODES = ("token_drop", "expanded_drop")
SCOPES = ("expert", "device")
STRATEGIES = ("score", "order", "reverse_order", "random")


@dataclass(frozen=True)
class Segment:
    """A contiguous run of tokens ``[start, end)`` owned by device ``rank``."""

    start: int
    end: int
    rank: int


def expert_capacity(gamma: float, top_k: int, tokens: int, groups: int) -> int:
    """``max(1, ceil(gamma * k * tokens / groups))`` (official rounding)."""
    return max(1, int(math.ceil(float(gamma) * top_k * tokens / max(groups, 1))))


@dataclass
class DevicePlacement:
    """Static expert placement, precomputed so routing never syncs the host."""

    expert_rank: torch.Tensor  # [E] device index per expert
    num_devices: int
    local_table: torch.Tensor  # [D, m] expert ids per device, -1 padded
    device_columns: list[torch.Tensor]  # expert ids per device (unpadded)

    @classmethod
    def from_expert_rank(
        cls, expert_rank: torch.Tensor, num_devices: int | None = None
    ):
        expert_rank = expert_rank.long()
        if num_devices is None:
            num_devices = (
                int(expert_rank.max().item()) + 1 if expert_rank.numel() else 1
            )
        table = local_expert_table(expert_rank, num_devices)
        cols = [
            (expert_rank == d).nonzero(as_tuple=True)[0] for d in range(num_devices)
        ]
        return cls(expert_rank, num_devices, table, cols)

    def to(self, device) -> DevicePlacement:
        return DevicePlacement(
            self.expert_rank.to(device),
            self.num_devices,
            self.local_table.to(device),
            [c.to(device) for c in self.device_columns],
        )


def local_expert_table(expert_rank: torch.Tensor, num_devices: int) -> torch.Tensor:
    """``[num_devices, m]`` expert ids hosted per device (``-1`` padded)."""
    counts = torch.bincount(expert_rank, minlength=num_devices)
    m = int(counts.max().item()) if counts.numel() else 0
    table = torch.full(
        (num_devices, m), INVALID_EXPERT_ID, dtype=torch.long, device=expert_rank.device
    )
    for d in range(num_devices):
        ids = (expert_rank == d).nonzero(as_tuple=True)[0]
        table[d, : ids.numel()] = ids
    return table


def expert_loads(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Per-expert assignment counts of ``ids`` (``-1`` slots ignored).

    One-hot accumulation instead of ``bincount`` so it is CUDA-graph safe."""
    flat = ids.reshape(-1).long()
    flat = torch.where(flat >= 0, flat, torch.full_like(flat, num_experts))
    counts = torch.nn.functional.one_hot(flat, num_experts + 1).sum(dim=0)
    return counts[:num_experts]


def _ranking_key(probs, cand, strategy, generator):
    t, e = probs.shape
    if strategy == "score":
        key = probs
    elif strategy == "order":  # earlier tokens win (Switch-Transformer order)
        key = (
            -torch.arange(t, device=probs.device, dtype=probs.dtype)
            .unsqueeze(1)
            .expand(t, e)
        )
    elif strategy == "reverse_order":
        key = (
            torch.arange(t, device=probs.device, dtype=probs.dtype)
            .unsqueeze(1)
            .expand(t, e)
        )
    elif strategy == "random":
        key = torch.rand(
            t, e, device=probs.device, dtype=probs.dtype, generator=generator
        )
    else:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    return key.masked_fill(~cand, float("-inf"))


def _keep_top_per_column(
    key: torch.Tensor, cand: torch.Tensor, cap: int
) -> torch.Tensor:
    """Keep each column's ``cap`` highest-keyed candidates (exactly ``cap`` when
    a column has more; ties broken arbitrarily, as in the released code)."""
    t = key.shape[0]
    if cap >= t:
        return cand
    idx = torch.topk(key, k=cap, dim=0).indices
    chosen = torch.zeros_like(cand).scatter_(0, idx, True)
    return cand & chosen


def _keep_top_per_device(
    key: torch.Tensor, cand: torch.Tensor, device_columns, cap: int
) -> torch.Tensor:
    """Device scope: keep the ``cap`` highest-keyed candidates among all
    (token, expert) pairs whose expert lives on the device."""
    keep = torch.zeros_like(cand)
    for cols in device_columns:
        if cols.numel() == 0:
            continue
        sub_key = key.index_select(1, cols)
        sub_cand = cand.index_select(1, cols)
        flat = sub_key.reshape(-1)
        if cap < flat.numel():
            idx = torch.topk(flat, k=cap).indices
            chosen = torch.zeros_like(flat, dtype=torch.bool).scatter_(0, idx, True)
            sub_cand = sub_cand & chosen.view_as(sub_cand)
        keep[:, cols] = sub_cand
    return keep


def capacity_aware_route_parts(
    probs: torch.Tensor,
    top_k: int,
    gamma: float | None,
    *,
    segments: Sequence[Segment] | None = None,
    expert_rank: torch.Tensor | None = None,
    placement: DevicePlacement | None = None,
    mode: str = "token_drop",
    scope: str = "expert",
    strategy: str = "score",
    renormalize: bool = True,
    keep_empty_fallback: bool = True,
    max_experts_per_token: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capacity-aware routing of one batch.

    Args:
        probs: ``[T, E]`` softmax routing probabilities (fp32).
        top_k: the model's ``k``.
        gamma: capacity factor; ``None`` disables capacity (plain top-k).
        segments: token runs per owning device (default: one segment, rank 0).
        expert_rank: ``[E]`` device index of every expert (default: all 0).
        placement: precomputed :class:`DevicePlacement` (use it inside CUDA
            graphs; building one from ``expert_rank`` syncs the host).
        mode: ``token_drop`` or ``expanded_drop``.
        scope: ``expert`` (per-expert capacity) or ``device`` (summed load of
            a device's experts, §5.2).
        strategy: scoring rule used to rank a column's proposals.
        renormalize: renormalise kept weights per token (model convention).
        keep_empty_fallback: keep the argmax expert of tokens that lost every
            proposal.
        max_experts_per_token: ``None`` keeps every surviving proposal (paper);
            ``k`` trims to the best ``k`` (released code).

    Returns:
        ``(weights, ids)`` with ``S`` slots per token: ``S = k`` for token
        drop, ``S = k + m`` for expanded drop (``m`` = most experts on any
        device). Unused slots hold weight 0 and id ``-1``. Slot order is the
        token's top-k in descending probability followed by its device's
        experts in id order (duplicates of a top-k expert are masked).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    t, e = probs.shape
    device = probs.device
    probs = probs.to(torch.float32)
    if placement is None:
        if expert_rank is None:
            expert_rank = torch.zeros(e, dtype=torch.long, device=device)
        placement = DevicePlacement.from_expert_rank(expert_rank.to(device))
    elif placement.expert_rank.device != device:
        placement = placement.to(device)
    expert_rank = placement.expert_rank
    num_devices = placement.num_devices
    if segments is None:
        segments = [Segment(0, t, 0)]

    top_p, top_i = torch.topk(probs, k=top_k, dim=-1)
    cand = torch.zeros(t, e, dtype=torch.bool, device=device).scatter_(1, top_i, True)

    table = None
    token_rank = None
    if mode == "expanded_drop":
        table = placement.local_table
        token_rank = torch.zeros(t, dtype=torch.long, device=device)
        for seg in segments:
            token_rank[seg.start : seg.end] = seg.rank
        cand = cand | (expert_rank.unsqueeze(0) == token_rank.unsqueeze(1))

    if gamma is None or math.isinf(gamma):
        keep = cand
    else:
        key = _ranking_key(probs, cand, strategy, generator)
        keep = torch.zeros_like(cand)
        for seg in segments:
            n = seg.end - seg.start
            if n <= 0:
                continue
            key_seg = key[seg.start : seg.end]
            cand_seg = cand[seg.start : seg.end]
            if scope == "expert":
                cap = expert_capacity(gamma, top_k, n, e)
                keep_seg = _keep_top_per_column(key_seg, cand_seg, cap)
            else:
                cap = expert_capacity(gamma, top_k, n, num_devices)
                keep_seg = _keep_top_per_device(
                    key_seg, cand_seg, placement.device_columns, cap
                )
            keep[seg.start : seg.end] = keep_seg

    if keep_empty_fallback:
        empty = ~keep.any(dim=1)
        keep = keep | (
            torch.nn.functional.one_hot(top_i[:, 0], e).bool() & empty.unsqueeze(1)
        )

    if max_experts_per_token is not None and max_experts_per_token < e:
        kept_scores = probs.masked_fill(~keep, float("-inf"))
        best = torch.topk(kept_scores, k=max_experts_per_token, dim=-1)
        trimmed = torch.zeros_like(keep).scatter_(
            1, best.indices, torch.isfinite(best.values)
        )
        keep = keep & trimmed

    # ---- pack into slots ---------------------------------------------------
    # Kept weights are renormalised over the packed slots (top-k slots in rank
    # order, then the local experts in table order) with a fixed left-to-right
    # sum so the eager, compiled and Triton backends give identical weights.
    kept_top = keep.gather(1, top_i)
    ids_top = torch.where(kept_top, top_i, torch.full_like(top_i, INVALID_EXPERT_ID))
    p_top = torch.where(kept_top, probs.gather(1, top_i), torch.zeros_like(top_p))
    if mode == "token_drop":
        denom = sequential_sum(p_top).clamp_min(1e-20) if renormalize else None
        return p_top, denom, ids_top.to(torch.int32)

    local_ids = table[token_rank]  # [T, m], -1 padded
    valid_local = local_ids >= 0
    safe_local = local_ids.clamp(min=0)
    kept_local = keep.gather(1, safe_local) & valid_local
    dup = (local_ids.unsqueeze(2) == top_i.unsqueeze(1)).any(dim=2)
    kept_local = kept_local & ~dup
    ids_local = torch.where(
        kept_local, local_ids, torch.full_like(local_ids, INVALID_EXPERT_ID)
    )
    p_local = torch.where(
        kept_local,
        probs.gather(1, safe_local),
        torch.zeros_like(safe_local, dtype=probs.dtype),
    )
    packed = torch.cat([p_top, p_local], dim=1)
    ids_packed = torch.cat([ids_top, ids_local], dim=1)

    # The released code caps a token at max_experts_per_token experts. The trim
    # above already guarantees that, but it only MASKS the surplus slots, so the
    # tensor stays k + m wide. Narrow it here: a dispatch backend sizes its
    # buffers by the slot count, and DeepEP's low-latency kernel hard-asserts
    # num_topk <= 11 (internode_ll.cu), which k + m exceeds for any realistic
    # EP width. Valid slots keep their left-to-right order (top-k first, then
    # local experts), so the renormalisation sum is bit-identical -- the slots
    # dropped here all carry weight 0.
    if max_experts_per_token is not None and max_experts_per_token < packed.shape[1]:
        valid = (ids_packed != INVALID_EXPERT_ID).to(torch.int8)
        order = torch.argsort(valid, dim=1, descending=True, stable=True)
        packed = packed.gather(1, order)[:, :max_experts_per_token]
        ids_packed = ids_packed.gather(1, order)[:, :max_experts_per_token]

    denom = sequential_sum(packed).clamp_min(1e-20) if renormalize else None
    return packed, denom, ids_packed.to(torch.int32)


def capacity_aware_route(
    probs: torch.Tensor, top_k: int, gamma: float | None, **kwargs
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capacity-aware routing: ``(weights, ids)`` packed into ``k`` (Token Drop)
    or ``k + m`` (Expanded Drop) slots, masked slots ``id -1`` / weight 0.

    Thin wrapper over :func:`capacity_aware_route_parts` that performs the
    renormalising division. The division is kept outside the compiled region
    on purpose: Inductor's fused division is not correctly rounded, and the
    eager, compiled and Triton backends must produce bit-identical weights.
    """
    numer, denom, ids = capacity_aware_route_parts(probs, top_k, gamma, **kwargs)
    return (numer / denom if denom is not None else numer), ids
