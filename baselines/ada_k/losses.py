"""Training objectives of Ada-K (paper section 3.3, Eq. (6)-(11))."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from baselines.ada_k.routing import expected_expert_count


def layer_advantages(
    reward: torch.Tensor,
    baseline_reward: torch.Tensor,
    num_moe_layers: int,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Eq. (9): ``A_l = gamma^(L-l) [R(c_L, s_L) - R(c*_L, s*_L)]``.

    Only the last layer is rewarded (Eq. (6)), so every layer's advantage is
    the same per-token log-likelihood gap discounted by its distance to the
    output. ``*`` is the default Top-K forward pass on the same tokens.

    Args:
        reward: ``[num_tokens]`` per-token ``log P(x_i | x_<i)`` under the
            sampled allocator actions.
        baseline_reward: same quantity under default Top-K routing.
        num_moe_layers: ``L`` (allocator-equipped layers).
        gamma: discount factor in ``(0, 1]``; the paper leaves the value
            unspecified, ``1.0`` treats all layers alike.

    Returns:
        ``[L, num_tokens]`` advantages, layer ``l = 1..L`` in row ``l - 1``.
    """
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must lie in (0, 1], got {gamma}")
    delta = (reward - baseline_reward).float()
    exponents = torch.arange(
        num_moe_layers - 1, -1, -1, device=delta.device, dtype=delta.dtype
    )
    discount = torch.full_like(exponents, gamma).pow(exponents)
    return discount.unsqueeze(1) * delta.unsqueeze(0)


def ppo_clipped_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    """Eq. (7)-(8): ``-E[min(r A, clip(r, 1-eps, 1+eps) A)]``.

    ``r = pi_theta(c|s) / pi_theta_old(c|s)`` is formed from log-probabilities.
    Only ``logp_new`` carries gradients; the paper notes actions, rewards,
    advantages and old probabilities are all constants.
    """
    ratio = torch.exp(logp_new - logp_old.detach())
    adv = advantages.detach()
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.minimum(unclipped, clipped).mean()


def activation_regularization(alloc_logits: torch.Tensor) -> torch.Tensor:
    """Eq. (10): mean over layers and tokens of the expected expert count.

    Args:
        alloc_logits: ``[L, num_tokens, N]`` (or ``[num_tokens, N]`` for a
            single layer) allocator logits with gradients.
    """
    return expected_expert_count(alloc_logits).mean()


def ada_k_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    alloc_logits: torch.Tensor,
    *,
    reg_coef: float = 3e-3,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq. (11): ``L = L_RL + lambda * L_reg``. Returns ``(total, rl, reg)``."""
    rl = ppo_clipped_loss(logp_new, logp_old, advantages, clip_eps)
    reg = activation_regularization(alloc_logits)
    return rl + reg_coef * reg, rl, reg


def warm_start_loss(
    alloc_logits: torch.Tensor, target_counts: torch.Tensor
) -> torch.Tensor:
    """P-Warm / K-Warm: cross-entropy towards pseudo-label counts ``n``
    (class index ``n - 1``)."""
    return F.cross_entropy(alloc_logits.float(), (target_counts - 1).long())
