"""Serve Capacity-Aware Token Drop / Expanded Drop with vLLM.

The router plugs into ``FusedMoE`` as ``custom_routing_function``. It computes
the softmax routing probabilities, splits the batch into per-device token
segments (the DP-gathered batch of the naive all-to-all path is a
concatenation in DP-rank order; the DeepEP and chunked paths route local
tokens), and applies :func:`capacity_aware_route` with capacity enforced per
segment, exactly as the paper applies it to each local device before the
all-to-all. Expanded Drop proposes the experts hosted on the token's own EP
rank (``m = E / ep_size``), so the layer is built with ``k + m`` slots and
unused slots are masked (``id -1``). Enable through ``additional_config``::

    vllm serve <model> --additional-config '{"capacity_aware": {
        "capacity_factor": 1.5, "mode": "expanded_drop"}}'
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import torch

from baselines.capacity_aware.routing import (
    MODES,
    SCOPES,
    STRATEGIES,
    DevicePlacement,
    Segment,
    capacity_aware_route,
    capacity_aware_route_parts,
    expert_loads,
)
from baselines.common import selfcheck
from baselines.common.compile import BACKENDS, default_backend, maybe_compile

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

ADDITIONAL_CONFIG_KEY = "capacity_aware"


@dataclass
class CapacityAwareConfig:
    capacity_factor: float | None = 1.5  # gamma; null = no capacity (parity arm)
    mode: str = "token_drop"  # token_drop | expanded_drop
    scope: str = "expert"  # expert | device
    strategy: str = "score"  # score | order | reverse_order | random
    renormalize: bool | None = None  # None -> the model's own convention
    keep_empty_fallback: bool = True
    max_experts_per_token: int | None = None  # None = paper; k = released code
    seed: int | None = None
    log_interval: int = 0
    backend: str = (
        ""  # eager | compile | triton ("" = BASELINES_ROUTING_BACKEND or compile)
    )

    def __post_init__(self) -> None:
        if not self.backend:
            self.backend = default_backend()
        if self.backend not in BACKENDS:
            raise ValueError(f"capacity_aware.backend must be one of {BACKENDS}")
        if self.mode not in MODES:
            raise ValueError(f"capacity_aware.mode must be one of {MODES}")
        if self.scope not in SCOPES:
            raise ValueError(f"capacity_aware.scope must be one of {SCOPES}")
        if self.strategy not in STRATEGIES:
            raise ValueError(f"capacity_aware.strategy must be one of {STRATEGIES}")
        if self.capacity_factor is not None and self.capacity_factor <= 0:
            raise ValueError("capacity_aware.capacity_factor must be > 0 or null")


def parse_capacity_aware_config(
    additional_config: dict | None,
) -> CapacityAwareConfig | None:
    if not additional_config or ADDITIONAL_CONFIG_KEY not in additional_config:
        return None
    raw = additional_config[ADDITIONAL_CONFIG_KEY]
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("additional_config['capacity_aware'] must be a dict")
    try:
        return CapacityAwareConfig(**raw)
    except TypeError as exc:
        raise TypeError(f"invalid capacity_aware config: {exc}") from exc


def _is_dummy_forward() -> bool:
    try:
        from vllm.forward_context import get_forward_context

        return get_forward_context().attn_metadata is None
    except Exception:
        return False


class CapacityAwareStats:
    """Per-layer accumulators (in-graph adds): max normalised expert load
    before/after, dropped top-k slots, expanded slots kept, tokens."""

    def __init__(self) -> None:
        self.layers: list[int] = []
        self._sum: torch.Tensor | None = None

    def register(self, layer_idx: int) -> int:
        self.layers.append(layer_idx)
        self._sum = None
        return len(self.layers) - 1

    def record(
        self, slot, max_before, max_after, dropped, expanded, tokens: int, top_k: int
    ):
        if self._sum is None or self._sum.device != max_before.device:
            self._sum = torch.zeros(
                len(self.layers), 6, dtype=torch.float64, device=max_before.device
            )
        row = self._sum[slot]
        row[0] += max_before
        row[1] += max_after
        row[2] += dropped
        row[3] += expanded
        row[4] += float(tokens * top_k)
        row[5] += 1

    def snapshot(self) -> dict[str, Any]:
        if self._sum is None:
            return {}
        s = self._sum.cpu()
        seen = s[:, 5] > 0
        if not bool(seen.any()):
            return {}
        s = s[seen]
        calls = s[:, 5]
        slots = s[:, 4].clamp_min(1)
        return {
            "max_norm_load_before": float((s[:, 0] / calls).mean()),
            "max_norm_load_after": float((s[:, 1] / calls).mean()),
            "dropped_topk_slot_fraction": float(
                s[:, 2].sum() / s[:, 4].sum().clamp_min(1)
            ),
            "expanded_slots_per_topk_slot": float(
                s[:, 3].sum() / s[:, 4].sum().clamp_min(1)
            ),
            "calls": float(calls.max()),
            "_per_layer_slots": slots.tolist(),
        }

    def reset(self) -> None:
        self._sum = None


_STATS = CapacityAwareStats()


def get_capacity_aware_stats() -> CapacityAwareStats:
    return _STATS


def capacity_route_flat(
    probs: torch.Tensor,
    top_k: int,
    gamma: float | None,
    seg_starts: tuple,
    seg_ends: tuple,
    seg_ranks: tuple,
    expert_rank: torch.Tensor,
    num_devices: int,
    local_table: torch.Tensor,
    device_columns: tuple,
    mode: str,
    scope: str,
    strategy: str,
    renormalize: bool,
    keep_empty_fallback: bool,
    max_experts_per_token: int | None,
):
    """``capacity_aware_route_parts`` with flat arguments (ints and tensors
    only), the form ``torch.compile`` handles with dynamic shapes and no object
    guards. Returns ``(numerators, denominator | None, ids)``; the caller
    divides eagerly so the weights are bit-identical across backends."""
    segments = [
        Segment(int(a), int(b), int(r))
        for a, b, r in zip(seg_starts, seg_ends, seg_ranks)
    ]
    placement = DevicePlacement(
        expert_rank, num_devices, local_table, list(device_columns)
    )
    return capacity_aware_route_parts(
        probs,
        top_k,
        gamma,
        segments=segments,
        placement=placement,
        mode=mode,
        scope=scope,
        strategy=strategy,
        renormalize=renormalize,
        keep_empty_fallback=keep_empty_fallback,
        max_experts_per_token=max_experts_per_token,
    )


class CapacityAwareRouter:
    """``custom_routing_function`` for one MoE layer."""

    def __init__(
        self,
        config: CapacityAwareConfig,
        *,
        layer_idx: int,
        num_experts: int,
        default_top_k: int,
        renormalize: bool,
        ep_size: int,
        ep_rank: int,
        dp_size: int,
        dp_rank: int,
    ) -> None:
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.top_k = default_top_k
        self.renormalize = (
            renormalize if config.renormalize is None else config.renormalize
        )
        self.ep_size = max(ep_size, 1)
        self.ep_rank = ep_rank
        self.dp_size = max(dp_size, 1)
        self.dp_rank = dp_rank
        # vLLM's linear placement: expert e lives on rank floor(e * ep_size / E).
        self.expert_rank = (torch.arange(num_experts) * self.ep_size) // num_experts
        self.placement = DevicePlacement.from_expert_rank(
            self.expert_rank, self.ep_size
        )
        self.local_experts = int(
            torch.bincount(self.expert_rank, minlength=self.ep_size).max()
        )
        self.slots = default_top_k + (
            self.local_experts if config.mode == "expanded_drop" else 0
        )
        # Released-code cap: the router emits at most max_experts_per_token
        # experts per token, so the layer is built that narrow. Keeps the slot
        # count under DeepEP low-latency's num_topk <= 11 assertion.
        if (
            config.max_experts_per_token is not None
            and config.max_experts_per_token < self.slots
        ):
            self.slots = config.max_experts_per_token
        self._generator: torch.Generator | None = None
        self._segment_cache: dict[tuple, list[Segment]] = {}
        self._stats_slot = _STATS.register(layer_idx)
        self._calls = 0
        self._route_triton = None
        backend = config.backend
        if backend == "triton":
            if config.strategy == "score" and config.max_experts_per_token is None:
                from baselines.capacity_aware.kernels import capacity_aware_route_triton

                self._route_triton = capacity_aware_route_triton
            else:
                logger.warning(
                    "capacity_aware: triton backend supports strategy='score' without "
                    "max_experts_per_token; using the compile backend instead"
                )
                backend = "compile"
        self._route = maybe_compile(
            capacity_route_flat, name="capacity_route", backend=backend
        )

    @classmethod
    def for_layer(
        cls,
        config: CapacityAwareConfig,
        *,
        prefix: str,
        num_experts: int,
        default_top_k: int,
        renormalize: bool,
    ) -> CapacityAwareRouter:
        from baselines.sere.vllm_integration import layer_index_from_prefix

        layer_idx = layer_index_from_prefix(prefix)
        ep_size, ep_rank, dp_size, dp_rank = 1, 0, 1, 0
        try:
            from vllm.distributed import get_dp_group, get_ep_group

            ep_size, ep_rank = get_ep_group().world_size, get_ep_group().rank_in_group
            dp_size, dp_rank = get_dp_group().world_size, get_dp_group().rank_in_group
        except Exception:  # not in a distributed context (unit tests)
            pass
        if config.mode == "expanded_drop":
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                set_invalid_topk_slot_handling,
            )

            set_invalid_topk_slot_handling(True)
        elif config.capacity_factor is not None:
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                set_invalid_topk_slot_handling,
            )

            set_invalid_topk_slot_handling(True)  # dropped slots are masked
        router = cls(
            config,
            layer_idx=layer_idx,
            num_experts=num_experts,
            default_top_k=default_top_k,
            renormalize=renormalize,
            ep_size=ep_size,
            ep_rank=ep_rank,
            dp_size=dp_size,
            dp_rank=dp_rank,
        )
        if layer_idx == 0 or not _STATS.layers[:-1]:
            logger.info(
                "Capacity-aware routing enabled: mode=%s gamma=%s scope=%s strategy=%s "
                "slots=%d (k=%d, local experts=%d, ep_size=%d) renormalize=%s",
                config.mode,
                config.capacity_factor,
                config.scope,
                config.strategy,
                router.slots,
                default_top_k,
                router.local_experts,
                router.ep_size,
                router.renormalize,
            )
        return router

    # -- device segments ---------------------------------------------------------
    def _segments(self, num_tokens: int) -> list[Segment]:
        """Per-device token runs of the batch the router sees."""
        if self.dp_size == 1:
            return [Segment(0, num_tokens, self.ep_rank)]
        try:
            from vllm.forward_context import get_forward_context

            dp = get_forward_context().dp_metadata
        except Exception:
            dp = None
        if dp is None:
            return [Segment(0, num_tokens, self.ep_rank)]
        counts = tuple(int(c) for c in dp.num_tokens_across_dp_cpu.tolist())
        key = (num_tokens, counts)
        cached = self._segment_cache.get(key)
        if cached is not None:
            return cached
        if sum(counts) == num_tokens and len(counts) == self.dp_size:
            # naive all-to-all: gathered batch in DP-rank order
            segs, start = [], 0
            for rank, c in enumerate(counts):
                segs.append(Segment(start, start + c, rank))
                start += c
        else:
            # local tokens (DeepEP / chunked paths, possibly padded)
            segs = [Segment(0, num_tokens, self.dp_rank)]
        self._segment_cache[key] = segs
        return segs

    # -- routing --------------------------------------------------------------------
    def __call__(self, hidden_states, gating_output, topk, renormalize):
        if topk != self.slots:
            raise ValueError(
                f"FusedMoE top_k={topk} must equal the router's slot count {self.slots}"
            )
        cfg = self.config
        if (
            cfg.capacity_factor is None
            and cfg.mode == "token_drop"
            and gating_output.is_cuda
        ):
            # Parity arm: plain top-k through vLLM's own kernel (bit-exact vanilla).
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

            weights, ids, _ = fused_topk(
                hidden_states, gating_output, topk=topk, renormalize=self.renormalize
            )
            return weights, ids
        probs = torch.softmax(gating_output.to(torch.float32), dim=-1)
        if self.placement.expert_rank.device != probs.device:
            self.placement = self.placement.to(probs.device)
            self.expert_rank = self.placement.expert_rank
        cfg = self.config
        if (
            cfg.strategy == "random"
            and self._generator is None
            and cfg.seed is not None
        ):
            self._generator = torch.Generator(device=probs.device)
            self._generator.manual_seed(cfg.seed + self.layer_idx)
        segments = self._segments(probs.shape[0])
        fused_path = self._route_triton is not None or cfg.backend == "compile"
        if self._route_triton is not None and cfg.strategy == "score":
            weights, ids = self._route_triton(
                probs,
                self.top_k,
                cfg.capacity_factor,
                segments=segments,
                placement=self.placement,
                mode=cfg.mode,
                scope=cfg.scope,
                renormalize=self.renormalize,
                keep_empty_fallback=cfg.keep_empty_fallback,
            )
        elif cfg.strategy == "random":
            weights, ids = capacity_aware_route(
                probs,
                self.top_k,
                cfg.capacity_factor,
                segments=segments,
                placement=self.placement,
                mode=cfg.mode,
                scope=cfg.scope,
                strategy="random",
                renormalize=self.renormalize,
                keep_empty_fallback=cfg.keep_empty_fallback,
                max_experts_per_token=cfg.max_experts_per_token,
                generator=self._generator,
            )
        else:
            weights, denom, ids = self._route(
                probs,
                self.top_k,
                cfg.capacity_factor,
                tuple(sg.start for sg in segments),
                tuple(sg.end for sg in segments),
                tuple(sg.rank for sg in segments),
                self.placement.expert_rank,
                self.placement.num_devices,
                self.placement.local_table,
                tuple(self.placement.device_columns),
                cfg.mode,
                cfg.scope,
                cfg.strategy,
                self.renormalize,
                cfg.keep_empty_fallback,
                cfg.max_experts_per_token,
            )
            if denom is not None:
                weights = weights / denom
        if fused_path and selfcheck.enabled() and not selfcheck.capturing():
            ref = capacity_aware_route(
                probs,
                self.top_k,
                cfg.capacity_factor,
                segments=segments,
                placement=self.placement,
                mode=cfg.mode,
                scope=cfg.scope,
                strategy=cfg.strategy,
                renormalize=self.renormalize,
                keep_empty_fallback=cfg.keep_empty_fallback,
                max_experts_per_token=cfg.max_experts_per_token,
            )
            selfcheck.compare_and_dump(
                "capacity_aware",
                self.layer_idx,
                (weights, ids),
                ref,
                dict(
                    probs=probs,
                    gating_output=gating_output,
                    segments=[(sg.start, sg.end, sg.rank) for sg in segments],
                    expert_rank=self.placement.expert_rank,
                    local_table=self.placement.local_table,
                    num_devices=self.placement.num_devices,
                    config=cfg.__dict__,
                    top_k=self.top_k,
                    renormalize=self.renormalize,
                ),
            )
        if cfg.log_interval > 0 and not _is_dummy_forward():
            self._record(probs, ids)
        return weights, ids

    def _record(self, probs, ids) -> None:
        t = probs.shape[0]
        top_i = torch.topk(probs, self.top_k, dim=-1).indices
        before = expert_loads(top_i, self.num_experts).double()
        after = expert_loads(ids, self.num_experts).double()
        mean = float(t * self.top_k) / self.num_experts
        dropped = (ids[:, : self.top_k] < 0).sum()
        expanded = (
            (ids[:, self.top_k :] >= 0).sum()
            if ids.shape[1] > self.top_k
            else torch.zeros((), device=ids.device)
        )
        _STATS.record(
            self._stats_slot,
            before.max() / mean,
            after.max() / mean,
            dropped,
            expanded,
            t,
            self.top_k,
        )
        self._maybe_log()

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
                "Capacity-aware stats after %d calls: "
                "max normalised load %.2f -> %.2f, "
                "dropped %.1f%% of top-k slots, expanded %.3f slots per top-k slot",
                self._calls,
                snap["max_norm_load_before"],
                snap["max_norm_load_after"],
                100 * snap["dropped_topk_slot_fraction"],
                snap["expanded_slots_per_topk_slot"],
            )

    def describe(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "slots": self.slots,
            "ep_size": self.ep_size,
            **asdict(self.config),
        }
