"""Describe a HuggingFace MoE block in the terms Ada-K needs.

Ada-K is "fully pluggable": it only needs the router (to get ``P(x)``), the
expert list, the default ``k``, the model's weight-normalisation convention
and any shared experts (kept as-is, paper section 4.1). :class:`MoESpec`
captures exactly that, and :func:`find_moe_blocks` builds one per MoE layer
for the supported families:

* Mixtral (``MixtralSparseMoeBlock``) -- always renormalises.
* Qwen3-MoE / Qwen2-MoE / OLMoE -- ``norm_topk_prob`` decides; Qwen2-MoE adds
  a sigmoid-gated shared expert.
* DeepSeek-MoE (remote code ``DeepseekMoE`` with ``MoEGate``) -- fp32 gate,
  ``norm_topk_prob``/``routed_scaling_factor`` conventions, shared experts,
  and ``group_limited_greedy`` masking for DeepSeek-V2 style gates.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


@dataclass
class MoESpec:
    name: str
    layer_idx: int
    num_experts: int
    top_k: int
    hidden_size: int
    renormalize: bool
    routed_scaling_factor: float
    returns_router_logits: bool
    gate: Callable[[torch.Tensor], torch.Tensor]
    experts: Sequence[nn.Module]
    shared: Callable[[torch.Tensor], torch.Tensor] | None
    group_mask: Callable[[torch.Tensor], torch.Tensor] | None
    device: torch.device


def layer_index_from_name(name: str) -> int:
    match = _LAYER_RE.search(name)
    if match is None:
        raise ValueError(f"cannot find a decoder layer index in module name {name!r}")
    return int(match.group(1))


def _linear_gate(gate: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda x: gate(x)


def _spec_softmax_family(
    name: str, block: nn.Module, renormalize: bool, shared: Callable | None
) -> MoESpec:
    gate = block.gate
    return MoESpec(
        name=name,
        layer_idx=layer_index_from_name(name),
        num_experts=int(block.num_experts),
        top_k=int(block.top_k),
        hidden_size=int(gate.in_features),
        renormalize=renormalize,
        routed_scaling_factor=1.0,
        returns_router_logits=True,
        gate=_linear_gate(gate),
        experts=list(block.experts),
        shared=shared,
        group_mask=None,
        device=gate.weight.device,
    )


def _spec_mixtral(name: str, block: nn.Module) -> MoESpec:
    return _spec_softmax_family(name, block, renormalize=True, shared=None)


def _spec_norm_flag(name: str, block: nn.Module) -> MoESpec:
    return _spec_softmax_family(
        name, block, renormalize=bool(block.norm_topk_prob), shared=None
    )


def _spec_qwen2_moe(name: str, block: nn.Module) -> MoESpec:
    shared_expert = block.shared_expert
    shared_gate = block.shared_expert_gate

    def shared(x: torch.Tensor) -> torch.Tensor:
        return F.sigmoid(shared_gate(x)) * shared_expert(x)

    return _spec_softmax_family(
        name, block, renormalize=bool(block.norm_topk_prob), shared=shared
    )


def _spec_deepseek(name: str, block: nn.Module) -> MoESpec:
    gate = block.gate
    scoring = getattr(gate, "scoring_func", "softmax")
    if scoring != "softmax":
        raise NotImplementedError(
            f"{name}: Ada-K needs a softmax router, got scoring_func={scoring!r}"
        )
    topk_method = getattr(gate, "topk_method", "greedy")
    if topk_method not in ("greedy", "group_limited_greedy"):
        raise NotImplementedError(
            f"{name}: unsupported DeepSeek topk_method={topk_method!r}"
        )
    weight = gate.weight
    num_experts = int(gate.n_routed_experts)
    top_k = int(gate.top_k)

    def gate_fn(x: torch.Tensor) -> torch.Tensor:
        # MoEGate computes the router in fp32.
        return F.linear(x.float(), weight.float())

    group_mask = None
    if topk_method == "group_limited_greedy":
        n_group, topk_group = int(gate.n_group), int(gate.topk_group)

        def group_mask(probs: torch.Tensor) -> torch.Tensor:
            group_scores = probs.view(probs.shape[0], n_group, -1).max(dim=-1).values
            group_idx = torch.topk(group_scores, k=topk_group, dim=-1).indices
            mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
            mask = (
                mask.unsqueeze(-1)
                .expand(probs.shape[0], n_group, num_experts // n_group)
                .reshape(probs.shape[0], -1)
            )
            return probs.masked_fill(mask == 0, 0.0)

    shared_module = getattr(block, "shared_experts", None)
    shared = (lambda x, m=shared_module: m(x)) if shared_module is not None else None
    # MoEGate: normalise only when top_k > 1 and norm_topk_prob, else scale.
    norm = bool(getattr(gate, "norm_topk_prob", False)) and top_k > 1
    return MoESpec(
        name=name,
        layer_idx=layer_index_from_name(name),
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=int(weight.shape[1]),
        renormalize=norm,
        routed_scaling_factor=float(getattr(gate, "routed_scaling_factor", 1.0)),
        returns_router_logits=False,
        gate=gate_fn,
        experts=list(block.experts),
        shared=shared,
        group_mask=group_mask,
        device=weight.device,
    )


_ADAPTERS: dict[str, Callable[[str, nn.Module], MoESpec]] = {
    "MixtralSparseMoeBlock": _spec_mixtral,
    "Qwen3MoeSparseMoeBlock": _spec_norm_flag,
    "OlmoeSparseMoeBlock": _spec_norm_flag,
    "Qwen2MoeSparseMoeBlock": _spec_qwen2_moe,
    "DeepseekMoE": _spec_deepseek,
}


def supported_block_types() -> tuple[str, ...]:
    return tuple(_ADAPTERS)


def find_moe_blocks(model: nn.Module) -> list[tuple[str, nn.Module, MoESpec]]:
    """Locate every MoE block in ``model`` and describe it.

    Returns ``(module_name, module, spec)`` triples sorted by layer index.
    """
    found: list[tuple[str, nn.Module, MoESpec]] = []
    for name, module in model.named_modules():
        adapter = _ADAPTERS.get(type(module).__name__)
        if adapter is None:
            continue
        found.append((name, module, adapter(name, module)))
    if not found:
        raise ValueError(
            "no supported MoE block found; supported types: "
            f"{', '.join(supported_block_types())}"
        )
    found.sort(key=lambda item: item[2].layer_idx)
    return found
