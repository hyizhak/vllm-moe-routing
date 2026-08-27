# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Timestamped sampler for the LASER routing-stat counters.

LASER layers with ``log_routing_stats`` enabled accumulate cumulative
float64 device counters (``laser_stats_expert_counts``,
``laser_stats_fanout_sum``, ``laser_stats_token_count``,
``laser_stats_call_count``) from the FINAL routed topk_ids on every
routing call — pure tensor ops that stay on the single-launch fast path
and inside CUDA graphs (see LaserConfig.log_routing_stats).

This module is the host side: one sampler per worker process, driven by
``GPUModelRunner.execute_model`` between engine steps (outside any CUDA
graph, right next to the LASER tuner's ``on_step``). Every
``interval_steps`` non-idle steps it snapshots all registered layers'
counters with a single device→host copy, diffs against the previous
snapshot, derives the interval metrics (per-expert load imbalance,
per-EP-rank assignment counts and imbalance, remote-assignment fraction,
mean per-token EP-rank fan-out), and appends one JSON record with a wall
clock timestamp — so the series can be time-aligned with the tuner's
epoch log, the API server's /metrics samples, and the benchmark client.

Enabled via ``additional_config["laser_stats_log"]``, either a path
string or ``{"path": ..., "interval_steps": N}``. When distributed, the
file gets a ``.rank<N>`` suffix per worker (same convention as the
tuner log). Failures deactivate the sampler; they never take down
serving.

Caveats (inherent to counter-based sampling, documented not hidden):
- Inside captured CUDA graphs the per-call row count is baked at capture
  (the padded batch), so replayed padding rows are counted. Records
  carry the true scheduled-token count alongside for reference.
- On DP ranks executing dummy batches for collective sync, the dummy
  tokens route for real and land in the next non-idle interval's deltas.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
import weakref
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.laser_tuner import get_laser_tuner

logger = init_logger(__name__)


@dataclass
class LaserStatsLogConfig:
    """Parsed from additional_config["laser_stats_log"]."""

    path: str
    # Sample every N non-idle engine steps. 1 = per-step resolution;
    # larger intervals cost one small D2H copy per sample either way.
    interval_steps: int = 10

    @classmethod
    def from_raw(cls, raw) -> "LaserStatsLogConfig":
        if isinstance(raw, str):
            raw = {"path": raw}
        if not isinstance(raw, dict):
            raise ValueError(
                "laser_stats_log must be a path string or a dict, "
                f"got {type(raw).__name__}"
            )
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"Unknown laser_stats_log keys {sorted(unknown)}; "
                f"valid: {sorted(known)}"
            )
        if not raw.get("path"):
            raise ValueError("laser_stats_log.path must be a non-empty path")
        config = cls(**raw)
        config.interval_steps = int(config.interval_steps)
        if config.interval_steps < 1:
            raise ValueError("laser_stats_log.interval_steps must be >= 1")
        return config


class _LayerSlot:
    """Registration record for one layer: weakref plus lazily computed
    static metadata (expert count, EP topology, expert→rank owner map)."""

    __slots__ = ("ref", "num_experts", "ep_size", "ep_rank", "owner_ranks")

    def __init__(self, layer) -> None:
        self.ref = weakref.ref(layer)
        self.num_experts: int | None = None
        self.ep_size = 1
        self.ep_rank = 0
        self.owner_ranks: torch.Tensor | None = None

    def resolve(self, layer) -> bool:
        """Fill static metadata once the routing plan has run. Returns
        False until the layer is stats-eligible."""
        if not getattr(layer, "_laser_log_routing_stats", False):
            return False
        if self.num_experts is not None:
            return True
        num_experts = int(getattr(layer, "global_num_experts", 0) or 0)
        if num_experts <= 0:
            return False
        self.num_experts = num_experts
        self.ep_size = max(int(getattr(layer, "ep_size", 1) or 1), 1)
        self.ep_rank = int(getattr(layer, "ep_rank", 0) or 0)
        # _laser_expert_owner_ranks is pure tensor arithmetic, so it works
        # on a CPU arange; computed once and cached for host-side rank
        # aggregation of the expert-count deltas.
        self.owner_ranks = layer._laser_expert_owner_ranks(
            torch.arange(num_experts, dtype=torch.int64)
        ).to(dtype=torch.int64)
        return True


class LaserStatsLogger:
    """One instance per worker process (see maybe_init_laser_stats_logger)."""

    def __init__(self, config: LaserStatsLogConfig, clock=time.time):
        self.config = config
        self._clock = clock
        self._active = True
        self._slots: list[_LayerSlot] = []
        self._registered_ids: set[int] = set()
        self._step = 0
        self._tokens_since = 0
        self._last_reqs = 0
        self._prev_flat: torch.Tensor | None = None
        self._prev_slot_count = -1
        self._prev_time: float | None = None
        self._log_path: str | None = None
        self._log_file = None
        # Async D2H staging (CUDA counters only): the snapshot copies into a
        # pinned buffer without blocking, and is emitted one interval later
        # once its event has long completed — the blocking unpinned copy used
        # to stall the CPU run-ahead between engine steps.
        self._pinned: torch.Tensor | None = None
        self._pending: tuple | None = None

    @property
    def is_active(self) -> bool:
        return self._active

    # ------------------------------------------------------------------
    # Registration (called from _init_laser_state)
    # ------------------------------------------------------------------

    def register_layer(self, layer) -> None:
        if not self._active:
            return
        if id(layer) in self._registered_ids:
            return
        self._registered_ids.add(id(layer))
        self._slots.append(_LayerSlot(layer))

    # ------------------------------------------------------------------
    # Per-step hook (called by the model runner, outside CUDA graphs)
    # ------------------------------------------------------------------

    def on_step(
        self,
        num_scheduled_tokens: int,
        num_reqs: int | None = None,
    ) -> None:
        if not self._active:
            return
        if int(num_scheduled_tokens) <= 0:
            # Idle/zero-token step (KV-transfer wait, DP padding): same
            # skip semantics as the tuner. Any dummy-batch routing done
            # for collective sync stays in the counters and lands in the
            # next non-idle interval's deltas.
            return
        self._step += 1
        self._tokens_since += int(num_scheduled_tokens)
        self._last_reqs = int(num_reqs) if num_reqs else 0
        if self._step % self.config.interval_steps != 0:
            return
        try:
            self._sample()
        except Exception:
            self._active = False
            logger.warning(
                "LASER stats logger deactivated after a sampling failure.",
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _eligible_slots(self) -> list[tuple[_LayerSlot, object]]:
        eligible = []
        for slot in self._slots:
            layer = slot.ref()
            if layer is None:
                continue
            if slot.resolve(layer):
                eligible.append((slot, layer))
        return eligible

    def _sample(self) -> None:
        now = self._clock()
        eligible = self._eligible_slots()
        if not eligible:
            return
        pieces = []
        for slot, layer in eligible:
            counts = layer.laser_stats_expert_counts
            pieces.append(counts.reshape(-1))
            pieces.append(layer.laser_stats_fanout_sum.reshape(1))
            pieces.append(layer.laser_stats_token_count.reshape(1))
            pieces.append(layer.laser_stats_call_count.reshape(1))
        # One flat device tensor for the whole snapshot.
        flat_dev = torch.cat(pieces)
        if flat_dev.dtype != torch.float64:
            flat_dev = flat_dev.to(dtype=torch.float64)
        tokens = self._tokens_since
        self._tokens_since = 0
        if not flat_dev.is_cuda:
            # CPU counters (tests): keep the synchronous, lag-free path.
            self._ingest_snapshot(
                flat_dev, now, tokens, eligible, self._step, self._last_reqs
            )
            return
        # Emit the previous interval's snapshot (its copy finished intervals
        # ago), then stage this one with a non-blocking pinned copy. The
        # one-interval emission lag is harmless for a time-series log and
        # removes the full-stream host sync from between engine steps.
        self._drain_pending()
        if self._pinned is None or self._pinned.numel() != flat_dev.numel():
            self._pinned = torch.empty(
                flat_dev.numel(), dtype=torch.float64, pin_memory=True
            )
        self._pinned.copy_(flat_dev, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self._pending = (
            event,
            now,
            tokens,
            eligible,
            self._step,
            self._last_reqs,
        )

    def _drain_pending(self) -> None:
        pending = self._pending
        if pending is None:
            return
        self._pending = None
        event, now, tokens, eligible, step, last_reqs = pending
        event.synchronize()
        self._ingest_snapshot(
            self._pinned, now, tokens, eligible, step, last_reqs
        )

    def _ingest_snapshot(
        self,
        flat: torch.Tensor,
        now: float,
        tokens: int,
        eligible: list,
        step: int,
        last_reqs: int,
    ) -> None:
        # The pinned staging buffer is reused by the next sample; keep a
        # stable copy (a few KB of host memcpy).
        flat = flat.clone()
        prev = self._prev_flat
        self._prev_flat = flat
        prev_time = self._prev_time
        self._prev_time = now
        if (
            prev is None
            or prev.numel() != flat.numel()
            or self._prev_slot_count != len(eligible)
        ):
            # First sample (or the layer set changed): establish the
            # baseline, emit nothing.
            self._prev_slot_count = len(eligible)
            return

        delta = flat - prev
        record = self._build_record(
            now, prev_time, tokens, eligible, delta, step=step,
            last_reqs=last_reqs,
        )
        self._write(record)

    def _build_record(
        self,
        now: float,
        prev_time: float | None,
        tokens: int,
        eligible: list[tuple[_LayerSlot, object]],
        delta: torch.Tensor,
        step: int | None = None,
        last_reqs: int | None = None,
    ) -> dict:
        first_slot = eligible[0][0]
        num_experts = first_slot.num_experts or 0
        ep_size = first_slot.ep_size
        ep_rank = first_slot.ep_rank

        agg_counts = torch.zeros(num_experts, dtype=torch.float64)
        fanout_sum = 0.0
        token_count = 0.0
        call_count = 0.0
        layer_imbalances = []
        offset = 0
        for slot, _layer in eligible:
            n = slot.num_experts or 0
            layer_counts = delta[offset : offset + n]
            offset += n
            layer_fanout = float(delta[offset])
            layer_tokens = float(delta[offset + 1])
            layer_calls = float(delta[offset + 2])
            offset += 3
            fanout_sum += layer_fanout
            token_count += layer_tokens
            call_count += layer_calls
            total = float(layer_counts.sum())
            if n == num_experts:
                agg_counts += layer_counts
            if total > 0.0 and n > 0:
                layer_imbalances.append(
                    float(layer_counts.max()) * n / total
                )

        agg_total = float(agg_counts.sum())
        rank_counts = torch.zeros(ep_size, dtype=torch.float64)
        if first_slot.owner_ranks is not None and agg_total > 0.0:
            rank_counts.scatter_add_(0, first_slot.owner_ranks, agg_counts)

        def _imbalance(vec: torch.Tensor) -> float | None:
            total = float(vec.sum())
            if total <= 0.0 or vec.numel() == 0:
                return None
            return float(vec.max()) * vec.numel() / total

        remote_frac = None
        if agg_total > 0.0 and 0 <= ep_rank < ep_size:
            remote_frac = 1.0 - float(rank_counts[ep_rank]) / agg_total

        tuner = get_laser_tuner()
        arm = None
        arm_label = None
        if tuner is not None and tuner.is_active:
            arm = tuner._applied_arm
            if arm is not None:
                arm_label = tuner._arm_label(arm)

        record = {
            # Wall clock for cross-source alignment; monotonic-ish interval
            # seconds included directly.
            "t": now,
            "interval_s": (now - prev_time) if prev_time is not None else None,
            "step": step if step is not None else self._step,
            "steps": self.config.interval_steps,
            "sched_tokens": tokens,
            "last_reqs": (
                last_reqs if last_reqs is not None else self._last_reqs
            ),
            "arm": arm,
            "arm_label": arm_label,
            "ep_size": ep_size,
            "ep_rank": ep_rank,
            "num_layers": len(eligible),
            # Interval deltas, aggregated across layers.
            "routed_tokens": token_count,
            "routing_calls": call_count,
            "assignments": agg_total,
            "token_fanout_mean": (
                fanout_sum / token_count if token_count > 0.0 else None
            ),
            "remote_frac": remote_frac,
            # max/mean load ratios (1.0 = perfectly balanced).
            "expert_imbalance": _imbalance(agg_counts),
            "rank_imbalance": _imbalance(rank_counts),
            "layer_expert_imbalance_mean": (
                sum(layer_imbalances) / len(layer_imbalances)
                if layer_imbalances
                else None
            ),
            "layer_expert_imbalance_max": (
                max(layer_imbalances) if layer_imbalances else None
            ),
            "rank_counts": [round(v, 3) for v in rank_counts.tolist()],
            "expert_counts": [round(v, 3) for v in agg_counts.tolist()],
        }
        return record

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _resolve_path(self) -> str:
        if self._log_path is not None:
            return self._log_path
        self._log_path = self.config.path
        try:
            import torch.distributed as dist

            if dist.is_initialized() and dist.get_world_size() > 1:
                self._log_path = f"{self.config.path}.rank{dist.get_rank()}"
        except Exception:
            pass
        return self._log_path

    def _write(self, record: dict) -> None:
        if self._log_file is None:
            path = self._resolve_path()
            # A missing parent directory would raise here, and the caller
            # deactivates the logger for the rest of the run on any sampling
            # failure -- a whole verification run lost to a mkdir.
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._log_file = open(path, "a", encoding="utf-8")
        self._log_file.write(json.dumps(record) + "\n")
        self._log_file.flush()

    def close(self) -> None:
        try:
            self._drain_pending()
        except Exception:
            pass
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None


# ----------------------------------------------------------------------
# Per-process singleton (same pattern as the LASER tuner)
# ----------------------------------------------------------------------

_LOGGER: LaserStatsLogger | None = None
_LOGGER_INITIALIZED = False


def maybe_init_laser_stats_logger() -> LaserStatsLogger | None:
    """Create the stats logger once per worker process from the current
    vLLM config's additional_config["laser_stats_log"]. Called by LASER
    layers at init (the vLLM config context is active during model
    construction). Returns the existing instance on subsequent calls."""
    global _LOGGER, _LOGGER_INITIALIZED
    if _LOGGER_INITIALIZED:
        return _LOGGER
    _LOGGER_INITIALIZED = True
    raw = None
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        additional = getattr(vllm_config, "additional_config", None) or {}
        raw = additional.get("laser_stats_log")
    except Exception:
        raw = None
    if raw is None:
        return None
    config = LaserStatsLogConfig.from_raw(raw)
    _LOGGER = LaserStatsLogger(config)
    logger.info(
        "LASER stats logger enabled: path=%s interval_steps=%d",
        config.path,
        config.interval_steps,
    )
    return _LOGGER


def get_laser_stats_logger() -> LaserStatsLogger | None:
    return _LOGGER


def reset_laser_stats_logger_for_testing() -> None:
    global _LOGGER, _LOGGER_INITIALIZED
    if _LOGGER is not None:
        _LOGGER.close()
    _LOGGER = None
    _LOGGER_INITIALIZED = False
