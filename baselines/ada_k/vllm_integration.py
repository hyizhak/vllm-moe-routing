"""Serve Ada-K-routed MoE models with vLLM.

The vLLM ``FusedMoE`` layer accepts a ``custom_routing_function`` that is
handed the MoE input and the router logits and returns ``(weights, ids)``.
:class:`AdaKRouter` implements Eq. (4)-(5) plus per-token top-``k*`` inside
that hook: it owns a trained allocator weight, decides ``k*`` per token, and
emits ``max_k`` slots per token with the unused ones masked
(``id = -1, weight = 0``). Enable it through ``additional_config``::

    vllm serve <model> --additional-config '{"ada_k": {
        "allocator_path": "baselines/ada_k/runs/<run>/ppo",
        "decision": "argmax", "max_k": 16}}'

Masked slots are honoured natively by DeepEP dispatch (``-1`` means "no
selection") and, for the Triton ``fused_experts`` path, by routing them into a
zero-filled virtual expert (see ``moe_align_block_size``), which the router
switches on at construction time. Other expert backends (CUTLASS, DeepGEMM,
FlashInfer) have not been validated with masked slots.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch.nn import functional as F

from baselines.ada_k.checkpoint import load_allocators
from baselines.ada_k.routing import (
    expert_count_from_action,
    mask_sorted_topk,
    mask_sorted_topk_parts,
)
from baselines.common import selfcheck
from baselines.common.compile import BACKENDS, default_backend, maybe_compile

try:  # vLLM is the host here, but keep the module importable without it.
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

ADDITIONAL_CONFIG_KEY = "ada_k"
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


@dataclass
class AdaKConfig:
    allocator_path: str
    decision: str = "argmax"  # argmax | sample | fixed
    fixed_k: int | None = None
    temperature: float = 1.0
    min_k: int = 1
    max_k: int | None = None  # None -> num_experts (paper decision space)
    renormalize: bool | None = None  # None -> the model's own convention
    seed: int | None = None  # seeds torch's default RNG once (sampled decisions)
    log_interval: int = (
        0  # routing calls between Act/Rate log lines (0 = off; also disables stats)
    )
    backend: str = (
        ""  # eager | compile | triton ("" = BASELINES_ROUTING_BACKEND or compile)
    )

    def __post_init__(self) -> None:
        if not self.backend:
            self.backend = default_backend()
        if self.backend not in BACKENDS:
            raise ValueError(f"ada_k.backend must be one of {BACKENDS}")
        if self.decision not in ("argmax", "sample", "fixed"):
            raise ValueError(
                f"ada_k.decision must be argmax|sample|fixed, got {self.decision!r}"
            )
        if self.decision == "fixed" and (self.fixed_k is None or self.fixed_k < 1):
            raise ValueError("ada_k.decision='fixed' requires fixed_k >= 1")
        if self.min_k < 1:
            raise ValueError("ada_k.min_k must be >= 1")
        if self.max_k is not None and self.max_k < self.min_k:
            raise ValueError("ada_k.max_k must be >= min_k")
        if not os.path.exists(os.path.expanduser(self.allocator_path)):
            raise FileNotFoundError(
                f"ada_k.allocator_path not found: {self.allocator_path}"
            )


def parse_ada_k_config(additional_config: dict | None) -> AdaKConfig | None:
    """Read ``additional_config["ada_k"]``; ``None`` when Ada-K is disabled."""
    if not additional_config or ADDITIONAL_CONFIG_KEY not in additional_config:
        return None
    raw = additional_config[ADDITIONAL_CONFIG_KEY]
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("additional_config['ada_k'] must be a dict")
    try:
        return AdaKConfig(**raw)
    except TypeError as exc:
        raise TypeError(f"invalid ada_k config: {exc}") from exc


def layer_index_from_prefix(prefix: str) -> int:
    match = _LAYER_RE.search(prefix)
    if match is None:
        raise ValueError(f"cannot find a layer index in prefix {prefix!r}")
    return int(match.group(1))


_ALLOCATOR_CACHE: dict[str, tuple[dict[int, torch.Tensor], dict[str, Any]]] = {}


def _cached_allocators(path: str) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    path = os.path.abspath(os.path.expanduser(path))
    if path not in _ALLOCATOR_CACHE:
        _ALLOCATOR_CACHE[path] = load_allocators(path, device="cpu")
    return _ALLOCATOR_CACHE[path]


class AdaKStats:
    """Process-wide Act/Rate accumulators updated in-graph by every router."""

    def __init__(self) -> None:
        self.layers: list[int] = []
        self.default_top_k: int | None = None
        self._sum: torch.Tensor | None = None
        self._count: torch.Tensor | None = None
        self.calls = 0

    def register(self, layer_idx: int, default_top_k: int, max_k: int = 0) -> int:
        self.layers.append(layer_idx)
        self.default_top_k = default_top_k
        self.max_k = max(getattr(self, "max_k", 0), max_k)
        self._sum = self._count = self._hist = None
        return len(self.layers) - 1

    def record(self, slot: int, k_star: torch.Tensor) -> None:
        if self._sum is None or self._sum.device != k_star.device:
            n = len(self.layers)
            self._sum = torch.zeros(n, dtype=torch.float64, device=k_star.device)
            self._count = torch.zeros(n, dtype=torch.float64, device=k_star.device)
            self._hist = torch.zeros(
                n, max(self.max_k, 1), dtype=torch.float64, device=k_star.device
            )
        self._sum[slot] += k_star.sum()
        self._count[slot] += k_star.numel()
        # One-hot accumulation keeps this CUDA-graph safe (no bincount).
        bins = (k_star - 1).clamp(0, self._hist.shape[1] - 1)
        self._hist[slot] += (
            F.one_hot(bins, self._hist.shape[1]).sum(dim=0).to(self._hist.dtype)
        )

    def snapshot(self) -> dict[str, Any]:
        if self._sum is None:
            return {}
        s, c = self._sum.cpu(), self._count.cpu()
        per_layer = (s / c.clamp_min(1)).tolist()
        act = float(s.sum() / c.sum().clamp_min(1))
        hist = self._hist.sum(dim=0).cpu()
        hist = (hist / hist.sum().clamp_min(1)).tolist()
        return {
            "act": act,
            "rate": 1.0 - act / self.default_top_k if self.default_top_k else None,
            "act_per_layer": dict(zip(self.layers, per_layer)),
            "tokens_per_layer": float(c.max()),
            "k_star_histogram": {str(i + 1): v for i, v in enumerate(hist) if v > 0},
        }

    def reset(self) -> None:
        self._sum = self._count = self._hist = None
        self.calls = 0


_STATS = AdaKStats()


def get_ada_k_stats() -> AdaKStats:
    return _STATS


def _is_dummy_forward() -> bool:
    """True inside vLLM profile/dummy batches, which carry no attention
    metadata; those tokens must not pollute the Act/Rate statistics."""
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context().attn_metadata is None
    except Exception:
        return False


def _fused_topk_values(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    k_max: int,
    renormalize: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``k_max`` softmax probabilities in descending order.

    Uses vLLM's ``topk_softmax`` kernel (via ``fused_topk``) so that a
    fixed-``k`` Ada-K arm is bit-identical to vanilla routing; falls back to
    torch when the kernel is unavailable (CPU, tests)."""
    if gating_output.is_cuda:
        try:
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

            top_p, top_i, _ = fused_topk(
                hidden_states, gating_output, topk=k_max, renormalize=renormalize
            )
            return top_p, top_i
        except Exception:  # pragma: no cover - kernel unavailable
            pass
    probs = torch.softmax(gating_output.to(torch.float32), dim=-1)
    top_p, top_i = torch.topk(probs, k=k_max, dim=-1)
    if renormalize:
        top_p = top_p / top_p.sum(dim=-1, keepdim=True)
    return top_p, top_i


def ada_k_post_topk(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    top_p: torch.Tensor,
    top_i: torch.Tensor,
    min_k: int,
    max_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
):
    """Argmax decision plus slot masking (the deterministic inference path)."""
    logits = F.linear(hidden_states.to(torch.float32), weight)
    k_star = expert_count_from_action(logits.argmax(dim=-1), min_k, max_k)
    numer, ids, denom = mask_sorted_topk_parts(
        top_p, top_i, k_star, renormalize, routed_scaling_factor
    )
    # the division stays outside the compiled region (exact rounding)
    return numer, ids, denom, k_star


class AdaKRouter:
    """``custom_routing_function`` for one MoE layer."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        layer_idx: int,
        default_top_k: int,
        renormalize: bool,
        config: AdaKConfig,
        routed_scaling_factor: float = 1.0,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.default_top_k = default_top_k
        self.num_experts, self.hidden_size = weight.shape
        self.renormalize = (
            renormalize if config.renormalize is None else config.renormalize
        )
        self.routed_scaling_factor = routed_scaling_factor
        self.min_k = config.min_k
        self.max_k = (
            self.num_experts
            if config.max_k is None
            else min(config.max_k, self.num_experts)
        )
        if self.min_k > self.max_k:
            raise ValueError(f"min_k={self.min_k} > max_k={self.max_k}")
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.weight = (
            weight.detach().to(device=device, dtype=torch.float32).contiguous()
        )
        if config.seed is not None and not getattr(AdaKRouter, "_seeded", False):
            torch.manual_seed(config.seed)
            AdaKRouter._seeded = True
        self._stats_slot = _STATS.register(layer_idx, default_top_k, self.max_k)
        self._calls = 0
        # A fixed count that fills every slot is plain top-k: route it through
        # vLLM's own kernel so the parity arm is bit-identical to vanilla.
        self._parity_arm = config.decision == "fixed" and config.fixed_k == self.max_k
        if config.backend == "triton":
            from baselines.ada_k.kernels import ada_k_post_topk_triton

            self._post_topk = ada_k_post_topk_triton
        else:
            self._post_topk = maybe_compile(
                ada_k_post_topk, name="ada_k_post_topk", backend=config.backend
            )

    # -- construction helpers ---------------------------------------------- #
    @classmethod
    def for_layer(
        cls,
        config: AdaKConfig,
        *,
        prefix: str,
        num_experts: int,
        hidden_size: int,
        default_top_k: int,
        renormalize: bool,
        routed_scaling_factor: float = 1.0,
        device: torch.device | str | None = None,
    ) -> AdaKRouter:
        layer_idx = layer_index_from_prefix(prefix)
        weights, meta = _cached_allocators(config.allocator_path)
        if layer_idx not in weights:
            raise KeyError(
                f"{config.allocator_path} has no allocator for layer {layer_idx} "
                f"(available: {sorted(weights)})"
            )
        weight = weights[layer_idx]
        if tuple(weight.shape) != (num_experts, hidden_size):
            raise ValueError(
                f"allocator for layer {layer_idx} has shape {tuple(weight.shape)}, "
                f"model expects ({num_experts}, {hidden_size})"
            )
        if meta.get("default_top_k") not in (None, default_top_k):
            logger.warning(
                "Ada-K allocators were trained for top_k=%s but the model uses "
                "top_k=%d",
                meta.get("default_top_k"),
                default_top_k,
            )
        trained_norm = meta.get("renormalize")
        if (
            trained_norm is not None
            and config.renormalize is None
            and bool(trained_norm) != renormalize
        ):
            logger.warning(
                "Ada-K allocators were trained with renormalize=%s, model uses %s",
                trained_norm,
                renormalize,
            )
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            set_invalid_topk_slot_handling,
        )

        set_invalid_topk_slot_handling(True)
        router = cls(
            weight,
            layer_idx=layer_idx,
            default_top_k=default_top_k,
            renormalize=renormalize,
            config=config,
            routed_scaling_factor=routed_scaling_factor,
            device=device,
        )
        if layer_idx == min(weights):
            logger.info(
                "Ada-K routing enabled: decision=%s, slots(max_k)=%d, min_k=%d, "
                "renormalize=%s, allocators=%s",
                config.decision,
                router.max_k,
                router.min_k,
                router.renormalize,
                config.allocator_path,
            )
            if router.max_k > 4 * default_top_k:
                logger.warning(
                    "Ada-K max_k=%d is large relative to top_k=%d; fused-MoE work "
                    "buffers scale with max_k. Pick max_k from the k* histogram in "
                    "evaluate.py if memory is tight.",
                    router.max_k,
                    default_top_k,
                )
        return router

    # -- routing ------------------------------------------------------------ #
    def decide(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Per-token ``k*`` (Eq. (4)-(5)) as an int64 ``[num_tokens]`` tensor."""
        cfg = self.config
        if cfg.decision == "fixed":
            return torch.full(
                (hidden_states.shape[0],),
                cfg.fixed_k,
                dtype=torch.long,
                device=hidden_states.device,
            ).clamp_(self.min_k, self.max_k)
        if self.weight.device != hidden_states.device:
            self.weight = self.weight.to(hidden_states.device)
        logits = F.linear(hidden_states.to(torch.float32), self.weight)
        if cfg.decision == "argmax":
            action = logits.argmax(dim=-1)
        else:
            # Gumbel-max sampling on the default RNG: identical in distribution to
            # multinomial over softmax(logits / T) but CUDA-graph capturable (a
            # per-router torch.Generator is rejected during capture).
            scaled = logits if cfg.temperature == 1.0 else logits / cfg.temperature
            uniform = torch.rand_like(scaled).clamp_(1e-20, 1.0)
            action = (scaled - torch.log(-torch.log(uniform))).argmax(dim=-1)
        return expert_count_from_action(action, self.min_k, self.max_k)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        if topk != self.max_k:
            raise ValueError(
                f"FusedMoE top_k={topk} must equal the Ada-K slot budget "
                f"max_k={self.max_k}"
            )
        k_star = (
            None
            if (cfg.decision == "argmax" and not self._parity_arm)
            else self.decide(hidden_states)
        )
        if self._parity_arm:
            weights, ids = _fused_topk_values(
                hidden_states, gating_output, self.max_k, renormalize=self.renormalize
            )
            if not self.renormalize and self.routed_scaling_factor != 1.0:
                weights = weights * self.routed_scaling_factor
            ids = ids.to(torch.int32)
        elif cfg.decision == "argmax" and self.weight.device == hidden_states.device:
            top_p, top_i = _fused_topk_values(hidden_states, gating_output, self.max_k)
            weights, ids, denom, k_star = self._post_topk(
                hidden_states,
                self.weight,
                top_p,
                top_i,
                self.min_k,
                self.max_k,
                self.renormalize,
                self.routed_scaling_factor,
            )
            if denom is not None:
                weights = weights / denom
            if selfcheck.enabled() and not selfcheck.capturing():
                ref_k = self.decide(hidden_states)
                ref = mask_sorted_topk(
                    top_p, top_i, ref_k, self.renormalize, self.routed_scaling_factor
                )
                selfcheck.compare_and_dump(
                    "ada_k",
                    self.layer_idx,
                    (weights, ids),
                    ref,
                    dict(
                        hidden_states=hidden_states,
                        gating_output=gating_output,
                        top_p=top_p,
                        top_i=top_i,
                        weight=self.weight,
                        k_star=k_star,
                        ref_k_star=ref_k,
                        min_k=self.min_k,
                        max_k=self.max_k,
                        renormalize=self.renormalize,
                    ),
                )
        else:
            top_p, top_i = _fused_topk_values(hidden_states, gating_output, self.max_k)
            weights, ids = mask_sorted_topk(
                top_p, top_i, k_star, self.renormalize, self.routed_scaling_factor
            )
        if cfg.log_interval > 0 and not _is_dummy_forward():
            _STATS.record(self._stats_slot, k_star)
            self._maybe_log()
        return weights, ids

    def _maybe_log(self) -> None:
        interval = self.config.log_interval
        if interval <= 0 or self._stats_slot != len(_STATS.layers) - 1:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return  # snapshot() syncs to host: never inside a CUDA-graph capture
        self._calls += 1
        if self._calls % interval == 0:
            snap = _STATS.snapshot()
            logger.info(
                "Ada-K stats after %d calls: Act=%.3f Rate=%.1f%% (top_k=%d) "
                "k*_hist=%s act_per_layer=%s",
                self._calls,
                snap["act"],
                100.0 * snap["rate"],
                self.default_top_k,
                json.dumps(
                    {k: round(v, 4) for k, v in snap["k_star_histogram"].items()}
                ),
                json.dumps([round(v, 3) for v in snap["act_per_layer"].values()]),
            )

    def describe(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "hidden_size": self.hidden_size,
            "default_top_k": self.default_top_k,
            "max_k": self.max_k,
            "min_k": self.min_k,
            "renormalize": self.renormalize,
            **asdict(self.config),
        }
