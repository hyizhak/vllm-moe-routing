"""Functional core of Ada-K routing (Yue et al., ICLR 2025).

Everything here is plain torch on 2-D tensors so it can be shared verbatim by
the HuggingFace training stack and the vLLM serving router.

Equation map (paper section 3):

* Eq. (1)-(3): a token's routing probabilities ``P(x)`` are the softmax of the
  router logits; the top ``k`` are kept and (optionally) renormalised. Ada-K
  keeps this unchanged and only makes ``k`` a per-token quantity ``k*`` --
  :func:`variable_topk`.
* Eq. (12): ``n_i(p)`` is the size of the smallest prefix of the descending
  router probabilities whose mass reaches ``p`` -- :func:`top_p_expert_count`.
* Eq. (13): ``p*`` is the threshold whose mean count is closest to the default
  ``k`` -- :func:`select_top_p_threshold`.
* Eq. (10): the expected expert count under an allocator distribution --
  :func:`expected_expert_count`.
"""

from __future__ import annotations

import torch

from baselines.common.numerics import sequential_sum

INVALID_EXPERT_ID = -1


def expert_count_from_action(
    action: torch.Tensor, min_k: int, max_k: int
) -> torch.Tensor:
    """Map allocator class index ``n-1`` to the expert count ``n``.

    The allocator has one output per possible count ``1..N`` (class ``j`` means
    "activate ``j + 1`` experts"). ``min_k``/``max_k`` clamp the decision to
    what the execution backend can honour; with the paper defaults
    (``min_k=1``, ``max_k=N``) they are no-ops.
    """
    return (action + 1).clamp_(min=min_k, max=max_k)


def variable_topk(
    probs: torch.Tensor,
    k_star: torch.Tensor,
    k_max: int,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token top-``k*`` routing padded to ``k_max`` slots.

    Args:
        probs: ``[num_tokens, num_experts]`` routing probabilities (fp32).
        k_star: ``[num_tokens]`` integer expert counts, ``1 <= k* <= k_max``.
        k_max: number of slots to emit; slots ``>= k*`` are masked.
        renormalize: divide the kept probabilities by their sum (Eq. (2)).
            Models such as DeepSeek-MoE-16B keep raw probabilities
            (``norm_topk_prob=False``); pass the model's own setting.
        routed_scaling_factor: multiplier applied when *not* renormalising
            (DeepSeek convention); ignored when ``renormalize`` is set.

    Returns:
        ``(weights, ids)``: ``weights`` is ``[num_tokens, k_max]`` fp32 with
        zeros in masked slots; ``ids`` is ``[num_tokens, k_max]`` int32 with
        :data:`INVALID_EXPERT_ID` (-1) in masked slots. The kept slots are the
        token's ``k*`` highest-probability experts in descending order, which
        is exactly what fixed top-k would return for ``k = k*``.
    """
    if probs.dim() != 2:
        raise ValueError(f"probs must be 2-D, got shape {tuple(probs.shape)}")
    num_experts = probs.shape[-1]
    if not 1 <= k_max <= num_experts:
        raise ValueError(f"k_max={k_max} must lie in [1, {num_experts}]")
    top_p, top_i = torch.topk(probs, k=k_max, dim=-1)
    return mask_sorted_topk(top_p, top_i, k_star, renormalize, routed_scaling_factor)


def mask_sorted_topk_parts(
    top_p: torch.Tensor,
    top_i: torch.Tensor,
    k_star: torch.Tensor,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """:func:`mask_sorted_topk` without the final division: returns the masked
    numerators, the ids and the per-token denominator (``None`` when not
    renormalising). The division is left to the caller so that it runs as an
    exact eager op even when the rest is ``torch.compile``d -- Inductor's fused
    division is not correctly rounded, and the fused backends must stay
    bit-identical to the eager reference."""
    k_max = top_p.shape[-1]
    slots = torch.arange(k_max, device=top_p.device)
    keep = slots.unsqueeze(0) < k_star.to(top_p.device).unsqueeze(1)
    ids = torch.where(
        keep,
        top_i.to(torch.int32),
        torch.full_like(top_i, INVALID_EXPERT_ID, dtype=torch.int32),
    )
    numer = torch.where(keep, top_p, torch.zeros_like(top_p))
    if renormalize:
        # fixed left-to-right sum: bit-identical across eager/compile/Triton
        return numer, ids, sequential_sum(numer)
    if routed_scaling_factor != 1.0:
        numer = numer * routed_scaling_factor
    return numer, ids, None


def mask_sorted_topk(
    top_p: torch.Tensor,
    top_i: torch.Tensor,
    k_star: torch.Tensor,
    renormalize: bool,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Second half of :func:`variable_topk` for callers that already hold the
    ``k_max`` highest probabilities per token in descending order (e.g. from
    vLLM's fused ``topk_softmax`` kernel): keep the first ``k*`` slots,
    renormalise over them, and mask the rest."""
    numer, ids, denom = mask_sorted_topk_parts(
        top_p, top_i, k_star, renormalize, routed_scaling_factor
    )
    return (numer / denom if denom is not None else numer), ids


def top_p_expert_count(probs: torch.Tensor, p: float | torch.Tensor) -> torch.Tensor:
    """Eq. (12): nucleus size of each token's router distribution.

    ``n_i(p) = argmin_k { sum_{j<=k} P_desc[i, j] >= p }``.

    Args:
        probs: ``[num_tokens, num_experts]`` routing probabilities.
        p: a scalar threshold, or a 1-D tensor of thresholds.

    Returns:
        ``[num_tokens]`` (scalar ``p``) or ``[num_tokens, len(p)]`` int64
        counts in ``[1, num_experts]``.
    """
    sorted_probs = probs.float().sort(dim=-1, descending=True).values
    cumulative = sorted_probs.cumsum(dim=-1)
    num_experts = probs.shape[-1]
    if isinstance(p, torch.Tensor) and p.dim() == 1:
        below = cumulative.unsqueeze(-2) < p.to(cumulative).view(1, -1, 1)
        counts = below.sum(dim=-1) + 1
    else:
        counts = (cumulative < float(p)).sum(dim=-1) + 1
    # Floating-point cumsums can end slightly below p when p ~ 1.
    return counts.clamp_(max=num_experts)


def mean_expert_count_for_thresholds(
    probs: torch.Tensor, thresholds: torch.Tensor
) -> torch.Tensor:
    """Mean of Eq. (12) over a token set for every threshold (inner term of
    Eq. (13)). Returns ``[len(thresholds)]`` fp64."""
    counts = top_p_expert_count(probs, thresholds)
    return counts.double().mean(dim=0)


def select_top_p_threshold(
    mean_counts: torch.Tensor, thresholds: torch.Tensor, default_top_k: int
) -> tuple[float, int]:
    """Eq. (13): ``p* = argmin_p | mean_i n_i(p) - k |``.

    Returns ``(p_star, index)``. Ties resolve to the smallest threshold.
    """
    gap = (mean_counts.double() - float(default_top_k)).abs()
    index = int(torch.argmin(gap).item())
    return float(thresholds[index].item()), index


def expected_expert_count(alloc_logits: torch.Tensor) -> torch.Tensor:
    """Eq. (10) per token: ``sum_n n * P_theta(n)`` with ``n = 1..N``.

    Differentiable in the allocator logits, which is why the paper can use it
    directly as the activation regulariser ("As Loss").
    """
    probs = torch.softmax(alloc_logits.float(), dim=-1)
    counts = torch.arange(
        1,
        alloc_logits.shape[-1] + 1,
        device=alloc_logits.device,
        dtype=probs.dtype,
    )
    return (probs * counts).sum(dim=-1)
