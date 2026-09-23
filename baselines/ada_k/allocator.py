"""The Ada-K allocator module (paper section 3.2, Eq. (4)-(5)).

One allocator per MoE layer: a bias-free linear map from the MoE input
``x_i`` (the same vector the router sees) to ``N`` logits, one per possible
expert count ``1..N``. The trainable parameter count this implies matches the
paper's Table 2 exactly (e.g. Mixtral-8x7B: 32 layers x 4096 x 8 = 1.05M).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from baselines.ada_k.routing import expert_count_from_action

DECISION_MODES = ("sample", "argmax", "fixed", "topk")


class AdaKAllocator(nn.Module):
    """``P_alloc(x) = softmax(W_alloc x)`` over expert counts ``1..N``."""

    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        # fp32 master weight; inputs are cast up so bf16 backbones and the
        # tiny allocator matmul share one numerically stable code path.
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Same default as nn.Linear / the routers it sits next to.
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Allocator logits ``[num_tokens, N]`` in fp32."""
        return F.linear(hidden_states.to(self.weight.dtype), self.weight)

    def log_prob(self, logits: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """``log pi_theta(action | s)`` for class indices ``action``."""
        return (
            torch.log_softmax(logits, dim=-1)
            .gather(-1, action.unsqueeze(-1))
            .squeeze(-1)
        )

    @torch.no_grad()
    def decide(
        self,
        logits: torch.Tensor,
        mode: str,
        *,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
        fixed_k: int | None = None,
    ) -> torch.Tensor:
        """Pick a class index (``k* - 1``) per token.

        ``sample`` draws from ``P_alloc`` (Eq. (5), used during training);
        ``argmax`` is the deterministic policy used at inference; ``fixed``
        returns ``fixed_k - 1`` everywhere (parity/debug arm).
        """
        if mode == "sample":
            scaled = logits if temperature == 1.0 else logits / temperature
            probs = torch.softmax(scaled.float(), dim=-1)
            return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        if mode == "argmax":
            return logits.argmax(dim=-1)
        if mode == "fixed":
            if fixed_k is None:
                raise ValueError("decision mode 'fixed' needs fixed_k")
            return torch.full(
                logits.shape[:-1],
                fixed_k - 1,
                dtype=torch.long,
                device=logits.device,
            )
        raise ValueError(f"unknown decision mode {mode!r}; use {DECISION_MODES}")

    def expert_counts(
        self, action: torch.Tensor, min_k: int = 1, max_k: int | None = None
    ) -> torch.Tensor:
        return expert_count_from_action(
            action, min_k, self.num_experts if max_k is None else max_k
        )
