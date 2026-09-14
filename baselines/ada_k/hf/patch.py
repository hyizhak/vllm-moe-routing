"""Run Ada-K routing inside a HuggingFace MoE model and record rollouts.

:class:`AdaKMoEBlock` replaces each MoE block's forward with Eq. (1)-(5):
router probabilities as before, an allocator decision ``k*`` per token, then
top-``k*`` expert execution with the model's own weight convention. A single
:class:`AdaKController` shared by all blocks selects the decision mode
(``topk`` baseline, ``sample`` for PPO rollouts, ``argmax`` at inference,
``fixed`` for parity checks) and, when a :class:`RolloutCollector` is
attached, records per layer the allocator inputs (states), actions, old log
probabilities and Eq. (12) pseudo-label counts for the positions selected by
``controller.token_mask``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch import nn

from baselines.ada_k.allocator import AdaKAllocator
from baselines.ada_k.hf.adapters import MoESpec, find_moe_blocks
from baselines.ada_k.routing import top_p_expert_count, variable_topk


class RolloutCollector:
    """Accumulates per-layer records for one forward pass."""

    def __init__(
        self,
        *,
        record_states: bool = False,
        record_actions: bool = False,
        top_p_grid: torch.Tensor | None = None,
        pseudo_label_p: float | None = None,
        device: torch.device | str = "cpu",
        state_dtype: torch.dtype | None = None,
    ) -> None:
        self.record_states = record_states
        self.record_actions = record_actions
        self.top_p_grid = top_p_grid
        self.pseudo_label_p = pseudo_label_p
        self.device = torch.device(device)
        self.state_dtype = state_dtype
        self.records: dict[int, dict[str, torch.Tensor]] = defaultdict(dict)

    def add(self, layer_idx: int, **tensors: torch.Tensor) -> None:
        store = self.records[layer_idx]
        for key, value in tensors.items():
            if key in store:
                raise RuntimeError(
                    f"layer {layer_idx} recorded {key!r} twice in one pass"
                )
            store[key] = value.detach().to(self.device, non_blocking=True)

    def layer_indices(self) -> list[int]:
        return sorted(self.records)

    def stacked(self, key: str) -> torch.Tensor:
        """``[L, ...]`` stack of one record across layers in layer order."""
        return torch.stack([self.records[i][key] for i in self.layer_indices()])


@dataclass
class AdaKController:
    mode: str = "topk"
    fixed_k: int | None = None
    min_k: int = 1
    max_k: int | None = None
    temperature: float = 1.0
    seed: int | None = None
    token_mask: torch.Tensor | None = None
    collector: RolloutCollector | None = None
    _generators: dict[torch.device, torch.Generator] = field(
        default_factory=dict, repr=False
    )

    def generator_for(self, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed + 1009 * (device.index or 0))
            self._generators[device] = gen
        return gen


class AdaKMoEBlock(nn.Module):
    """Drop-in replacement for a HuggingFace MoE block."""

    def __init__(
        self, spec: MoESpec, allocator: AdaKAllocator, controller: AdaKController
    ) -> None:
        super().__init__()
        self.spec = spec
        self.allocator = allocator
        self.controller = controller
        # Keep the frozen experts reachable as sub-modules so .to()/device_map
        # bookkeeping and parameter counts keep working.
        self.experts = nn.ModuleList(list(spec.experts))

    @property
    def k_max(self) -> int:
        max_k = self.controller.max_k
        return (
            self.spec.num_experts
            if max_k is None
            else min(max_k, self.spec.num_experts)
        )

    def forward(self, hidden_states: torch.Tensor):
        spec, ctrl = self.spec, self.controller
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, spec.hidden_size)
        router_logits = spec.gate(x)
        probs = torch.softmax(router_logits.float(), dim=-1)
        probs_for_topk = spec.group_mask(probs) if spec.group_mask else probs

        alloc_logits = action = None
        if ctrl.mode == "topk":
            k_star = torch.full(
                (x.shape[0],), spec.top_k, dtype=torch.long, device=x.device
            )
        else:
            with torch.no_grad():
                alloc_logits = self.allocator(x)
                action = self.allocator.decide(
                    alloc_logits,
                    ctrl.mode,
                    temperature=ctrl.temperature,
                    generator=ctrl.generator_for(x.device),
                    fixed_k=ctrl.fixed_k,
                )
                k_star = self.allocator.expert_counts(action, ctrl.min_k, self.k_max)

        weights, ids = variable_topk(
            probs_for_topk,
            k_star,
            self.k_max,
            renormalize=spec.renormalize,
            routed_scaling_factor=spec.routed_scaling_factor,
        )
        out = self._run_experts(x, weights.to(x.dtype), ids)
        if spec.shared is not None:
            out = out + spec.shared(x).to(out.dtype)

        if ctrl.collector is not None:
            self._record(x, probs_for_topk, alloc_logits, action, k_star)

        out = out.reshape(orig_shape)
        if spec.returns_router_logits:
            return out, router_logits
        return out

    def _run_experts(
        self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        """Sum of ``w_j * e_j(x)`` over the kept slots, grouped per expert."""
        num_tokens, k_max = ids.shape
        valid = ids >= 0
        flat_experts = ids[valid].long()
        flat_tokens = (
            torch.arange(num_tokens, device=x.device)
            .unsqueeze(1)
            .expand(num_tokens, k_max)[valid]
        )
        flat_weights = weights[valid]
        order = torch.argsort(flat_experts, stable=True)
        flat_experts = flat_experts[order]
        flat_tokens = flat_tokens[order]
        flat_weights = flat_weights[order]
        counts = torch.bincount(flat_experts, minlength=self.spec.num_experts).tolist()

        out = torch.zeros_like(x)
        start = 0
        for expert_idx, count in enumerate(counts):
            if count == 0:
                continue
            tokens = flat_tokens[start : start + count]
            expert_out = self.experts[expert_idx](x[tokens])
            expert_out = expert_out * flat_weights[start : start + count, None]
            out.index_add_(0, tokens, expert_out.to(out.dtype))
            start += count
        return out

    def _record(self, x, probs, alloc_logits, action, k_star) -> None:
        ctrl = self.controller
        collector = ctrl.collector
        assert collector is not None
        mask = ctrl.token_mask
        if mask is not None:
            mask = mask.to(x.device)
            if mask.shape[0] != x.shape[0]:
                raise ValueError(
                    f"token_mask has {mask.shape[0]} entries for {x.shape[0]} tokens"
                )
        sel = slice(None) if mask is None else mask
        rec: dict[str, torch.Tensor] = {"k_star": k_star[sel]}
        if collector.record_states:
            states = x[sel]
            if collector.state_dtype is not None:
                states = states.to(collector.state_dtype)
            rec["states"] = states
        if collector.record_actions and action is not None:
            rec["actions"] = action[sel]
            rec["logp_old"] = self.allocator.log_prob(alloc_logits, action)[sel]
        if collector.top_p_grid is not None:
            rec["top_p_counts"] = top_p_expert_count(probs, collector.top_p_grid)[sel]
        if collector.pseudo_label_p is not None:
            rec["pseudo_labels"] = top_p_expert_count(probs, collector.pseudo_label_p)[
                sel
            ]
        collector.add(self.spec.layer_idx, **rec)


def _set_submodule(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, attr = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, new)


def patch_model(
    model: nn.Module,
    controller: AdaKController,
    weights: dict[int, torch.Tensor] | None = None,
) -> dict[int, AdaKMoEBlock]:
    """Replace every MoE block with an :class:`AdaKMoEBlock`.

    Allocators are created fresh (fp32, on the block's device) unless
    ``weights`` provides ``{layer_idx: [num_experts, hidden]}`` tensors.
    Returns ``{layer_idx: block}``.
    """
    blocks: dict[int, AdaKMoEBlock] = {}
    for name, _module, spec in find_moe_blocks(model):
        allocator = AdaKAllocator(spec.hidden_size, spec.num_experts)
        if weights is not None:
            if spec.layer_idx not in weights:
                raise KeyError(f"no allocator weight for layer {spec.layer_idx}")
            with torch.no_grad():
                allocator.weight.copy_(weights[spec.layer_idx])
        allocator.to(spec.device)
        block = AdaKMoEBlock(spec, allocator, controller)
        _set_submodule(model, name, block)
        blocks[spec.layer_idx] = block
    return blocks


def allocator_parameters(blocks: dict[int, AdaKMoEBlock]) -> list[nn.Parameter]:
    return [blocks[i].allocator.weight for i in sorted(blocks)]


def allocator_weights(blocks: dict[int, AdaKMoEBlock]) -> dict[int, torch.Tensor]:
    return {i: blocks[i].allocator.weight.detach().clone() for i in blocks}
