"""Batch-level expert re-routing (SERE section 3.2.2, Algorithm 2).

Given a batch's top-K routing (expert ids in descending weight order) and a
pre-computed layer similarity matrix ``S``:

* Step 1 (Eq. 2): the *primary* set is the union over tokens of each token's
  top-``S`` experts. Primary experts are always retained.
* Step 2 (Eq. 3-4): every other active (*secondary*) expert ``u`` looks up its
  most similar primary expert ``v* = argmax_{v primary} S[u, v]``. If that
  similarity clears the threshold ``rho`` the tokens assigned to ``u`` are
  re-routed to ``v*``; otherwise ``u`` is *critical* and kept. Router weights
  are never modified.
* Step 3 (Eq. 5): the active set becomes the primary experts plus the
  critical secondary ones.

Algorithm 2 (the CUDA kernel) phrases the threshold test as "keep the original
expert if ``rho > 0`` and ``s_best < rho``", so ``rho = 0`` always re-routes;
this module follows the kernel. Everything is plain, shape-static torch so it
is CUDA-graph capturable inside vLLM.
"""

from __future__ import annotations

import torch

INVALID_EXPERT_ID = -1


def primary_expert_mask(
    topk_ids: torch.Tensor, select_top_k: int, num_experts: int
) -> torch.Tensor:
    """Eq. (2): boolean ``[num_experts]`` mask of the batch's primary experts."""
    if not 1 <= select_top_k <= topk_ids.shape[1]:
        raise ValueError(
            f"select_top_k={select_top_k} must lie in [1, K={topk_ids.shape[1]}]"
        )
    mask = torch.zeros(num_experts + 1, dtype=torch.bool, device=topk_ids.device)
    ids = topk_ids[:, :select_top_k].reshape(-1).long()
    ids = torch.where(ids >= 0, ids, torch.full_like(ids, num_experts))
    mask.index_fill_(0, ids, True)
    return mask[:num_experts]


def active_expert_mask(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Boolean ``[num_experts]`` mask of experts referenced by any slot
    (``-1`` slots ignored). Shape-static, CUDA-graph safe."""
    mask = torch.zeros(num_experts + 1, dtype=torch.bool, device=topk_ids.device)
    ids = topk_ids.reshape(-1).long()
    ids = torch.where(ids >= 0, ids, torch.full_like(ids, num_experts))
    mask.index_fill_(0, ids, True)
    return mask[:num_experts]


def count_active_experts(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Number of distinct experts the batch activates (0-d int64 tensor)."""
    return active_expert_mask(topk_ids, num_experts).sum()


def reroute_experts(
    topk_ids: torch.Tensor,
    similarity: torch.Tensor,
    select_top_k: int,
    threshold: float,
) -> torch.Tensor:
    """Algorithm 2: re-routed expert ids, same shape/dtype as ``topk_ids``.

    Args:
        topk_ids: ``[num_tokens, K]`` expert ids in descending routing-weight
            order (what top-k returns). ``-1`` slots pass through untouched.
        similarity: ``[num_experts, num_experts]`` layer similarity matrix.
        select_top_k: ``S`` in Eq. (2), the per-token count of primary experts.
        threshold: ``rho`` in Eq. (3)-(4).
    """
    num_experts = similarity.shape[0]
    primary = primary_expert_mask(topk_ids, select_top_k, num_experts)
    sim = similarity.to(torch.float32)
    # Most similar primary expert for every expert (Eq. 3). Ties resolve to
    # the lowest index, like the kernel's strict ">" scan.
    masked = sim.masked_fill(~primary.unsqueeze(0), float("-inf"))
    best_sim, best_primary = masked.max(dim=1)
    keep = primary | ((threshold > 0) & (best_sim < threshold))
    target = torch.where(
        keep, torch.arange(num_experts, device=topk_ids.device), best_primary
    )
    safe_ids = topk_ids.clamp(min=0).long()
    new_ids = target[safe_ids].to(topk_ids.dtype)
    return torch.where(topk_ids >= 0, new_ids, topk_ids)


def merge_duplicate_slots(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold repeated experts within a token into the first occurrence.

    Re-routing can send two of a token's slots to the same expert. Executing
    that expert twice and summing is identical to executing it once with the
    summed weight (the MoE output is linear in the routing weight), so the
    later duplicates become masked slots (``id = -1``, weight 0). This is an
    execution optimisation; Algorithm 2 leaves the duplicates in place.
    """
    num_tokens, k = topk_ids.shape
    ids = topk_ids.long()
    same = ids.unsqueeze(2) == ids.unsqueeze(1)  # [T, K, K]: same[t, i, j]
    valid = (ids >= 0).unsqueeze(2) & (ids >= 0).unsqueeze(1)
    same = same & valid
    # first occurrence index of each slot's expert (argmax of the first True)
    first = same.to(torch.int8).argmax(dim=2)  # [T, K]
    slot = torch.arange(k, device=ids.device).unsqueeze(0).expand(num_tokens, k)
    is_first = first == slot
    merged = torch.zeros_like(topk_weights).scatter_add_(1, first, topk_weights)
    new_weights = torch.where(is_first, merged, torch.zeros_like(topk_weights))
    new_ids = torch.where(
        is_first, topk_ids, torch.full_like(topk_ids, INVALID_EXPERT_ID)
    )
    return new_ids, new_weights
