"""Serve SERE-re-routed MoE models with vLLM.

Like the official plugin, SERE sits behind ``FusedMoE``'s
``custom_routing_function``: standard top-K (vLLM's own ``fused_topk``,
including the model's weight normalisation) followed by Algorithm 2 on the
expert ids of the whole batch on this device. Enable it through
``additional_config``::

    vllm serve <model> --additional-config '{"sere": {
        "similarity_path": "baselines/sere/runs/<run>",
        "select_top_k": 1, "threshold": 0.3}}'

Router weights are never changed. With ``merge_duplicates`` (default on) a
token whose slots collapse onto one expert executes that expert once with the
summed weight instead of twice; the masked slot uses the same ``-1`` handling
as the Ada-K baseline. Set it to false to keep Algorithm 2's duplicate slots.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import torch

from baselines.common.compile import BACKENDS, default_backend, maybe_compile
from baselines.sere.rerouting import (
    count_active_experts,
    merge_duplicate_slots,
    reroute_experts,
)
from baselines.sere.similarity import load_similarity

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

ADDITIONAL_CONFIG_KEY = "sere"
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


@dataclass
class SEREConfig:
    similarity_path: str
    select_top_k: int = 1  # S in Eq. (2); S == K is the identity (parity arm)
    threshold: float = 0.0  # rho in Eq. (3)-(4)
    merge_duplicates: bool = True
    log_interval: int = 0
    backend: str = (
        ""  # eager | compile | triton ("" = BASELINES_ROUTING_BACKEND or compile)
    )

    def __post_init__(self) -> None:
        if not self.backend:
            self.backend = default_backend()
        if self.backend not in BACKENDS:
            raise ValueError(f"sere.backend must be one of {BACKENDS}")
        if self.select_top_k < 1:
            raise ValueError("sere.select_top_k must be >= 1")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("sere.threshold must lie in [0, 1]")
        if not os.path.exists(os.path.expanduser(self.similarity_path)):
            raise FileNotFoundError(
                f"sere.similarity_path not found: {self.similarity_path}"
            )


def parse_sere_config(additional_config: dict | None) -> SEREConfig | None:
    if not additional_config or ADDITIONAL_CONFIG_KEY not in additional_config:
        return None
    raw = additional_config[ADDITIONAL_CONFIG_KEY]
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("additional_config['sere'] must be a dict")
    try:
        return SEREConfig(**raw)
    except TypeError as exc:
        raise TypeError(f"invalid sere config: {exc}") from exc


def layer_index_from_prefix(prefix: str) -> int:
    match = _LAYER_RE.search(prefix)
    if match is None:
        raise ValueError(f"cannot find a layer index in prefix {prefix!r}")
    return int(match.group(1))


_SIM_CACHE: dict[str, tuple[dict[int, torch.Tensor], dict[str, Any]]] = {}


def _cached_similarity(path: str):
    path = os.path.abspath(os.path.expanduser(path))
    if path not in _SIM_CACHE:
        _SIM_CACHE[path] = load_similarity(path, device="cpu")
    return _SIM_CACHE[path]


def _is_dummy_forward() -> bool:
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context().attn_metadata is None
    except Exception:
        return False


class SEREStats:
    """Process-wide accumulators: active experts per layer before/after
    re-routing and re-routed slot counts, updated in-graph."""

    def __init__(self) -> None:
        self.layers: list[int] = []
        self._sum: torch.Tensor | None = None
        self.calls = 0

    def register(self, layer_idx: int) -> int:
        self.layers.append(layer_idx)
        self._sum = None
        return len(self.layers) - 1

    def record(self, slot, active_before, active_after, rerouted_slots, num_slots: int):
        """Tensor arguments are 0-d device tensors; ``num_slots`` is a Python
        int. Only in-place adds, so the update is CUDA-graph capturable (no
        host-to-device copies)."""
        if self._sum is None or self._sum.device != active_before.device:
            self._sum = torch.zeros(
                len(self.layers), 5, dtype=torch.float64, device=active_before.device
            )
        row = self._sum[slot]
        row[0] += active_before
        row[1] += active_after
        row[2] += rerouted_slots
        row[3] += float(num_slots)
        row[4] += 1  # calls

    def snapshot(self) -> dict[str, Any]:
        if self._sum is None:
            return {}
        s = self._sum.cpu()
        seen = s[:, 4] > 0
        if not bool(seen.any()):
            return {}
        s = s[seen]
        layers = [layer for layer, keep in zip(self.layers, seen.tolist()) if keep]
        calls = s[:, 4]
        before, after = (s[:, 0] / calls), (s[:, 1] / calls)
        return {
            "avg_active_experts_before": float(before.mean()),
            "avg_active_experts_after": float(after.mean()),
            "rerouted_slot_fraction": float(s[:, 2].sum() / s[:, 3].sum().clamp_min(1)),
            "per_layer_active_after": dict(zip(layers, after.tolist())),
            "calls": float(calls.max()),
        }

    def reset(self) -> None:
        self._sum = None
        self.calls = 0


_STATS = SEREStats()


def get_sere_stats() -> SEREStats:
    return _STATS


def sere_post_topk(
    ids: torch.Tensor,
    weights: torch.Tensor,
    similarity: torch.Tensor,
    select_top_k: int,
    threshold: float,
    merge_duplicates: bool,
    num_experts: int,
):
    """Everything after top-k: re-route, optional merge, statistics tensors."""
    new_ids = reroute_experts(ids, similarity, select_top_k, threshold)
    rerouted = (new_ids != ids).sum()
    if merge_duplicates:
        new_ids, weights = merge_duplicate_slots(new_ids, weights)
    active_before = count_active_experts(ids, num_experts)
    active_after = count_active_experts(new_ids, num_experts)
    return weights, new_ids, rerouted, active_before, active_after


class SERERouter:
    """``custom_routing_function`` for one MoE layer."""

    def __init__(
        self,
        similarity: torch.Tensor,
        *,
        layer_idx: int,
        default_top_k: int,
        config: SEREConfig,
        device: torch.device | str | None = None,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.default_top_k = default_top_k
        self.num_experts = similarity.shape[0]
        if similarity.shape != (self.num_experts, self.num_experts):
            raise ValueError(
                f"similarity matrix must be square, got {tuple(similarity.shape)}"
            )
        if config.select_top_k > default_top_k:
            raise ValueError(
                f"sere.select_top_k={config.select_top_k} exceeds the model's "
                f"top_k={default_top_k}"
            )
        if device is None:
            device = (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        self.similarity = (
            similarity.detach().to(device=device, dtype=torch.float32).contiguous()
        )
        self._stats_slot = _STATS.register(layer_idx)
        self._calls = 0
        if config.backend == "triton":
            from baselines.sere.kernels import sere_post_topk_triton

            self._post_topk = sere_post_topk_triton
        else:
            self._post_topk = maybe_compile(
                sere_post_topk, name="sere_post_topk", backend=config.backend
            )

    @classmethod
    def for_layer(
        cls,
        config: SEREConfig,
        *,
        prefix: str,
        num_experts: int,
        default_top_k: int,
        device: torch.device | str | None = None,
    ) -> SERERouter:
        layer_idx = layer_index_from_prefix(prefix)
        matrices, meta = _cached_similarity(config.similarity_path)
        if layer_idx not in matrices:
            raise KeyError(
                f"{config.similarity_path} has no similarity matrix for layer "
                f"{layer_idx} "
                f"(available: {sorted(matrices)})"
            )
        sim = matrices[layer_idx]
        if sim.shape[0] != num_experts:
            raise ValueError(
                f"layer {layer_idx}: similarity has {sim.shape[0]} experts, "
                f"model has {num_experts}"
            )
        if config.merge_duplicates:
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                set_invalid_topk_slot_handling,
            )

            set_invalid_topk_slot_handling(True)
        router = cls(
            sim,
            layer_idx=layer_idx,
            default_top_k=default_top_k,
            config=config,
            device=device,
        )
        if layer_idx == min(matrices):
            logger.info(
                "SERE routing enabled: select_top_k=%d threshold=%.2f "
                "merge_duplicates=%s "
                "similarity=%s (%s, %s)",
                config.select_top_k,
                config.threshold,
                config.merge_duplicates,
                config.similarity_path,
                meta.get("method"),
                meta.get("dataset"),
            )
        return router

    def _topk(self, hidden_states, gating_output, topk, renormalize):
        if gating_output.is_cuda:
            try:
                from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

                weights, ids, _ = fused_topk(
                    hidden_states, gating_output, topk=topk, renormalize=renormalize
                )
                return weights, ids
            except Exception:  # pragma: no cover
                pass
        probs = torch.softmax(gating_output.to(torch.float32), dim=-1)
        weights, ids = torch.topk(probs, k=topk, dim=-1)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, ids.to(torch.int32)

    def __call__(self, hidden_states, gating_output, topk, renormalize):
        weights, ids = self._topk(hidden_states, gating_output, topk, renormalize)
        if self.similarity.device != ids.device:
            self.similarity = self.similarity.to(ids.device)
        weights, new_ids, rerouted, active_before, active_after = self._post_topk(
            ids,
            weights,
            self.similarity,
            self.config.select_top_k,
            self.config.threshold,
            self.config.merge_duplicates,
            self.num_experts,
        )
        if self.config.log_interval > 0 and not _is_dummy_forward():
            _STATS.record(
                self._stats_slot, active_before, active_after, rerouted, ids.numel()
            )
            self._maybe_log()
        return weights, new_ids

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
                "SERE stats after %d calls: active experts/layer %.2f -> %.2f, "
                "rerouted slots %.1f%%",
                self._calls,
                snap["avg_active_experts_before"],
                snap["avg_active_experts_after"],
                100 * snap["rerouted_slot_fraction"],
            )

    def describe(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "default_top_k": self.default_top_k,
            **asdict(self.config),
        }
