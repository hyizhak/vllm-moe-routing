# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online tuner for LASER's batch-preserving cost weight (lambda).

The tuner runs BETWEEN engine steps, in host code outside any CUDA
graph: `GPUModelRunner.execute_model` calls `on_step()` once per step.
Arms are `load_ema_weight` values written into every LASER layer's
device-side `laser_ema_weight` buffer — captured graphs read that buffer
at replay, so arm switches take effect on the very next step without
re-capturing anything.

Reward is the negated per-token step time (host wall clock between
consecutive `on_step` calls), bucketed into decode/prefill contexts and
filtered for idle-gap outliers. Samples are token-weighted so an arm's
posterior mean is the throughput-correct aggregate rather than an
equal-weight mean-of-ratios, and the first steps after an arm switch are
discarded (burn-in) because the frozen load EMA still reflects the
previous arm. The policy is round-robin over the arms first (forced
exploration), then discounted Gaussian Thompson sampling — the discount
keeps the posterior tracking non-stationary workloads.

Scope/correctness notes:
- Arms only touch `load_ema_weight`, which reorders candidates within
  the accuracy-preserving stage-1 pool; the gating score is never traded
  (see LaserConfig.comm_cost_continuous). No accuracy guardrail needed.
- With TP > 1, replicated routing must stay rank-consistent, so epoch
  decisions are broadcast from the first TP rank over the TP cpu group
  (all TP workers execute the same steps in lockstep).
- With allgather_reducescatter DP+EP, all EP ranks route the SAME union
  batch and must agree exactly; DP ranks step independently, so the
  tuner cannot keep them consistent and deactivates itself. DeepEP-style
  paths route rank-locally pre-dispatch, where per-rank lambda is safe.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import statistics
import time
import weakref
from collections import deque
from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)

_CTX_DECODE = 0
_CTX_PREFILL = 1
_CTX_NAMES = {_CTX_DECODE: "decode", _CTX_PREFILL: "prefill"}

# Optimistic score for arms with no samples in a context yet: forces the
# weighted Thompson draw to pick them (exploration) without arithmetic on
# actual infinities.
_UNSEEN_SCORE = float("inf")

# A context whose discounted weight has decayed below this share of the
# total stops steering the arm decision (see _choose): it prevents a long-
# abandoned context from pinning the choice forever.
_CTX_WEIGHT_FLOOR = 0.05

# Minimum samples in a context's reference window before the idle-gap
# outlier filter engages. Kept small so the window (and its median) builds
# quickly; the always-append policy in _record_reward keeps it tracking.
_OUTLIER_MIN_SAMPLES = 8

# Non-modular DP+EP backends that route a gathered UNION batch, so every
# rank's top-k must be identical. Per-rank lambda tuning would make ranks
# route the same tokens differently and corrupt the combine, so the tuner
# deactivates for these (DeepEP / pplx route rank-locally pre-dispatch and
# are safe).
_UNION_BATCH_BACKENDS = frozenset({"allgather_reducescatter", "naive"})


@dataclass
class LaserTunerConfig:
    """Parsed from additional_config["laser_tuner"]. Presence of the
    block enables the tuner unless "enabled": false is set."""

    enabled: bool = True
    # load_ema_weight values to tune over. Keep 0.0 (comm-only baseline)
    # in the set so the tuner can always fall back to it.
    arms: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
    # Steps per epoch: the arm is held fixed for this many engine steps.
    interval_steps: int = 64
    # Steps to leave the config's own load_ema_weight untouched before
    # tuning starts (server/cache warmup; no rewards recorded).
    warmup_steps: int = 128
    # Forced-exploration passes over all arms before Thompson sampling.
    round_robin_rounds: int = 2
    # Per-epoch posterior discount (non-stationarity tracking).
    discount: float = 0.98
    # Steps with <= this many scheduled tokens count as decode context.
    # Only used as a fallback when the per-step request count is unknown;
    # otherwise decode_query_len_threshold (per-request) classifies.
    decode_token_threshold: int = 256
    # Steps whose scheduled tokens PER REQUEST are <= this count as decode.
    # Robust to concurrency and speculative draft tokens, unlike a raw
    # total-token threshold (a busy decode batch or spec decode can push
    # total tokens past decode_token_threshold and misfile as prefill).
    decode_query_len_threshold: int = 8
    # Reward samples during the first burn_in_steps after an arm SWITCH are
    # discarded: the frozen load EMA and the dispatch pattern were shaped
    # by the previous arm and take a few steps to reflect the new lambda,
    # so those steps would misattribute the transition to the new arm.
    burn_in_steps: int = 8
    # Skip reward samples > factor x running median (idle gaps, GC, ...).
    outlier_factor: float = 5.0
    # Broadcast epoch decisions from the first TP rank (required for
    # rank-consistent routing under TP > 1; harmless at TP == 1).
    sync_tp: bool = True
    seed: int = 0
    # Optional jsonl of epoch decisions/posteriors (".rank<N>" appended
    # when distributed).
    log_file: str | None = None

    @classmethod
    def from_dict(cls, raw: dict) -> "LaserTunerConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"Unknown laser_tuner keys {sorted(unknown)}; "
                f"valid: {sorted(known)}"
            )
        kwargs = dict(raw)
        if "arms" in kwargs:
            arms = tuple(float(a) for a in kwargs["arms"])
            if not arms:
                raise ValueError("laser_tuner.arms must be non-empty")
            if any(a < 0.0 for a in arms):
                raise ValueError(f"laser_tuner.arms must be >= 0, got {arms}")
            if len(set(arms)) != len(arms):
                raise ValueError(f"laser_tuner.arms must be unique, got {arms}")
            kwargs["arms"] = arms
        config = cls(**kwargs)
        if config.interval_steps < 1:
            raise ValueError("laser_tuner.interval_steps must be >= 1")
        if config.warmup_steps < 0:
            raise ValueError("laser_tuner.warmup_steps must be >= 0")
        if config.round_robin_rounds < 1:
            raise ValueError("laser_tuner.round_robin_rounds must be >= 1")
        if not 0.0 < config.discount <= 1.0:
            raise ValueError("laser_tuner.discount must be in (0, 1]")
        if config.decode_token_threshold < 0:
            raise ValueError("laser_tuner.decode_token_threshold must be >= 0")
        if config.decode_query_len_threshold < 1:
            raise ValueError(
                "laser_tuner.decode_query_len_threshold must be >= 1"
            )
        if config.burn_in_steps < 0:
            raise ValueError("laser_tuner.burn_in_steps must be >= 0")
        if config.outlier_factor <= 1.0:
            raise ValueError("laser_tuner.outlier_factor must be > 1")
        return config


class _ArmPosterior:
    """Discounted, reliability-weighted Welford estimate of one
    (context, arm) reward.

    Each sample is weighted by its token count, so `mean` is the
    throughput-correct aggregate (sum(time) / sum(tokens)) rather than an
    equal-weight mean-of-ratios that lets a 1-token step count the same as
    a 256-token step. `count` stays the discounted number of STEPS and
    drives the exploration std-err; `wsum` is the discounted token weight
    and normalizes the mean/variance — decoupling the two keeps Thompson
    exploration scaled to observation count, not token volume.

    `seen` records whether the arm was ever observed and is independent of
    `count`: the geometric discount can push `count` below 1.0, but a
    measured arm must NOT flip back to the optimistic "unseen" state, or
    the policy degenerates into perpetual forced exploration."""

    __slots__ = ("count", "wsum", "mean", "m2", "seen")

    def __init__(self) -> None:
        self.count = 0.0
        self.wsum = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.seen = False

    def update(self, value: float, weight: float = 1.0) -> None:
        if weight <= 0.0:
            return
        self.seen = True
        self.count += 1.0
        self.wsum += weight
        delta = value - self.mean
        self.mean += (weight / self.wsum) * delta
        self.m2 += weight * delta * (value - self.mean)

    def discount(self, gamma: float) -> None:
        self.count *= gamma
        self.wsum *= gamma
        self.m2 *= gamma

    def sample(self, rng: random.Random) -> float:
        # Only a never-observed arm is optimistically "unseen". A measured
        # arm whose discounted count has decayed stays finite; its widening
        # std-err (count shrinks) drives re-exploration instead.
        if not self.seen:
            return _UNSEEN_SCORE
        if self.count <= 0.0 or self.wsum <= 0.0:
            return self.mean
        variance = self.m2 / self.wsum
        std_err = math.sqrt(variance / self.count) if variance > 0.0 else 0.0
        return rng.gauss(self.mean, std_err) if std_err > 0.0 else self.mean


class LaserTuner:
    """One instance per worker process (see maybe_init_laser_tuner)."""

    def __init__(self, config: LaserTunerConfig, clock=time.perf_counter):
        self.config = config
        self._clock = clock
        self._active = bool(config.enabled)
        self._layers: list[weakref.ReferenceType] = []
        self._rng = random.Random(config.seed)
        self._posteriors: dict[tuple[int, int], _ArmPosterior] = {}
        self._ctx_weight = {_CTX_DECODE: 0.0, _CTX_PREFILL: 0.0}
        self._recent_per_token = {
            _CTX_DECODE: deque(maxlen=256),
            _CTX_PREFILL: deque(maxlen=256),
        }
        self._round_robin = list(range(len(config.arms))) * int(
            config.round_robin_rounds
        )
        self._step = 0
        self._epoch = 0
        self._last_time: float | None = None
        self._prev_tokens = 0
        self._prev_reqs = 0
        # Post-switch reward samples to discard (burn-in); set by _apply
        # whenever the applied arm actually changes.
        self._burn_in_remaining = 0
        # None until the first epoch boundary applies an arm; before
        # that the layers run the config's own load_ema_weight and no
        # rewards are recorded.
        self._applied_arm: int | None = None
        self._log_path: str | None = None

    # ------------------------------------------------------------------
    # Registration / lifecycle
    # ------------------------------------------------------------------

    @property
    def is_active(self) -> bool:
        return self._active

    def register_layer(self, layer) -> None:
        """Called by each LASER layer at init. Layers without the
        continuous integrated cost are skipped (lambda is inert there).
        A union-batch DP+EP backend (allgather_reducescatter or naive)
        deactivates the tuner: those ranks must route the gathered union
        batch identically, and DP ranks cannot be kept in sync."""
        if not self._active:
            return
        if not getattr(layer, "_laser_comm_cost_continuous", False):
            return
        try:
            parallel = getattr(
                getattr(layer, "moe_config", None),
                "moe_parallel_config",
                None,
            )
            backend = getattr(parallel, "all2all_backend", None)
            if (
                backend in _UNION_BATCH_BACKENDS
                and int(getattr(layer, "dp_size", 1)) > 1
            ):
                self._deactivate(
                    f"{backend} DP+EP routes a gathered union batch whose "
                    "top-k must be identical on every rank; per-rank lambda "
                    "tuning would corrupt the combine"
                )
                return
        except Exception:
            pass
        self._layers.append(weakref.ref(layer))

    def _deactivate(self, reason: str) -> None:
        if self._active:
            logger.warning("LASER tuner deactivated: %s.", reason)
        self._active = False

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
            # Idle/zero-token step (KV-transfer wait, empty batch, DP
            # padding): do not advance the step/epoch machinery or measure
            # across the gap. Dropping _last_time makes the next real step
            # skip the reward whose interval would span this idle time,
            # instead of burning warmup and forced-exploration epochs here.
            self._last_time = None
            return
        now = self._clock()
        self._record_reward(now)
        self._last_time = now
        self._prev_tokens = int(num_scheduled_tokens)
        self._prev_reqs = int(num_reqs) if num_reqs else 0
        self._step += 1
        warmup = self.config.warmup_steps
        if self._step >= warmup and (
            (self._step - warmup) % self.config.interval_steps == 0
        ):
            self._epoch_boundary()

    def _record_reward(self, now: float) -> None:
        if (
            self._applied_arm is None
            or self._last_time is None
            or self._prev_tokens <= 0
        ):
            return
        if self._burn_in_remaining > 0:
            # Post-switch transient: the frozen load EMA / dispatch pattern
            # still reflect the previous arm, so this step is not
            # representative of the new arm's steady state. Discard it.
            self._burn_in_remaining -= 1
            return
        tokens = self._prev_tokens
        per_token = (now - self._last_time) / tokens
        ctx = self._classify_context(tokens, self._prev_reqs)
        recent = self._recent_per_token[ctx]
        # Decide outlier status against the PRE-append median, then ALWAYS
        # append: the reference window must track genuine regime shifts, or
        # a persistent > outlier_factor jump would reject every subsequent
        # sample forever and freeze the reward stream for this context.
        is_outlier = (
            len(recent) >= _OUTLIER_MIN_SAMPLES
            and per_token > self.config.outlier_factor * statistics.median(recent)
        )
        recent.append(per_token)
        if is_outlier:
            return
        # Weight by token count so the posterior mean is throughput-correct
        # (see _ArmPosterior); reward is negated per-token time.
        self._posterior(ctx, self._applied_arm).update(-per_token, float(tokens))
        self._ctx_weight[ctx] += 1.0

    def _classify_context(self, tokens: int, reqs: int) -> int:
        # Prefer tokens-per-request (robust to concurrency and speculative
        # draft tokens); fall back to the raw total-token threshold when
        # the request count is unavailable.
        if reqs > 0:
            is_decode = (tokens / reqs) <= self.config.decode_query_len_threshold
        else:
            is_decode = tokens <= self.config.decode_token_threshold
        return _CTX_DECODE if is_decode else _CTX_PREFILL

    def _posterior(self, ctx: int, arm_idx: int) -> _ArmPosterior:
        key = (ctx, arm_idx)
        posterior = self._posteriors.get(key)
        if posterior is None:
            posterior = _ArmPosterior()
            self._posteriors[key] = posterior
        return posterior

    # ------------------------------------------------------------------
    # Epoch boundary: discount, choose, sync, apply
    # ------------------------------------------------------------------

    def _epoch_boundary(self) -> None:
        if self._applied_arm is None and not self._layers:
            self._deactivate("no continuous-mode LASER layers registered")
            return
        gamma = self.config.discount
        for posterior in self._posteriors.values():
            posterior.discount(gamma)
        for ctx in self._ctx_weight:
            self._ctx_weight[ctx] *= gamma

        arm_idx = self._choose()
        arm_idx = self._sync_decision(arm_idx)
        self._apply(arm_idx)
        self._epoch += 1
        self._log_epoch()

    def _choose(self) -> int:
        if self._round_robin:
            return self._round_robin.pop(0)
        total_weight = sum(self._ctx_weight.values())
        if total_weight <= 0.0:
            return self._applied_arm if self._applied_arm is not None else 0
        # Only contexts with a meaningful recent share steer the decision.
        # _ctx_weight is only incremented and geometrically decayed (never
        # zeroed), so without this floor a long-abandoned context keeps a
        # positive weight forever; its decayed "unseen" posteriors would
        # then hijack the choice into perpetual forced exploration.
        active = {
            ctx: w
            for ctx, w in self._ctx_weight.items()
            if w > _CTX_WEIGHT_FLOOR * total_weight
        }
        active_total = sum(active.values())
        if active_total <= 0.0:
            return self._applied_arm if self._applied_arm is not None else 0
        # Optimistic but FINITE reward for an arm never observed in an
        # active context: the best mean seen anywhere, or 0.0 (the
        # unreachable zero-latency bound) if nothing is seen yet. Weighted
        # by the context's share below, so an unseen arm is explored when
        # the context matters — not force-selected by a marginal one, and
        # not turned into an inf that dominates every other arm.
        optimistic = max(
            (p.mean for p in self._posteriors.values() if p.seen),
            default=0.0,
        )
        best_idx = 0
        best_score = -float("inf")
        for arm_idx in range(len(self.config.arms)):
            score = 0.0
            for ctx, weight in active.items():
                draw = self._posterior(ctx, arm_idx).sample(self._rng)
                if math.isinf(draw):
                    draw = optimistic
                score += (weight / active_total) * draw
            if score > best_score:
                best_score = score
                best_idx = arm_idx
        return best_idx

    def _sync_decision(self, arm_idx: int) -> int:
        """Broadcast the epoch decision from the first TP rank so
        TP-replicated routing stays bitwise rank-consistent. All TP
        workers execute the same engine steps in lockstep, so every rank
        reaches this collective at the same step index."""
        if not self.config.sync_tp:
            return arm_idx
        try:
            import torch
            import torch.distributed as dist

            if not dist.is_initialized():
                return arm_idx
            from vllm.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            if tp_group.world_size <= 1:
                return arm_idx
            decision = torch.tensor([arm_idx], dtype=torch.int64)
            dist.broadcast(
                decision,
                src=tp_group.ranks[0],
                group=tp_group.cpu_group,
            )
            return int(decision.item())
        except Exception as exc:
            # A rank-local fallback would diverge lambda across TP ranks and
            # break bitwise-identical replicated routing (silent wrong
            # outputs). Deactivate instead and hold the last synced arm;
            # index 0 (if none applied yet) is deterministic across ranks,
            # so every rank stays consistent even though this broadcast did
            # not complete.
            self._deactivate(
                f"TP arm-decision broadcast failed ({exc}); deactivating to "
                "avoid rank-divergent routing under TP-replicated MoE"
            )
            return self._applied_arm if self._applied_arm is not None else 0

    def _apply(self, arm_idx: int) -> None:
        value = self.config.arms[arm_idx]
        alive = []
        for ref in self._layers:
            layer = ref()
            if layer is None:
                continue
            layer._laser_set_ema_weight(value)
            alive.append(ref)
        self._layers = alive
        if not alive:
            self._deactivate("all registered LASER layers were released")
            return
        if arm_idx != self._applied_arm:
            # Discard the transient steps after a real switch (see
            # _record_reward). Capped below the epoch length so a short
            # interval still records at least one reward.
            self._burn_in_remaining = min(
                self.config.burn_in_steps,
                max(self.config.interval_steps - 1, 0),
            )
        self._applied_arm = arm_idx

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_epoch(self) -> None:
        if not self.config.log_file:
            return
        if self._log_path is None:
            self._log_path = self.config.log_file
            try:
                import torch.distributed as dist

                if dist.is_initialized() and dist.get_world_size() > 1:
                    self._log_path = (
                        f"{self.config.log_file}.rank{dist.get_rank()}"
                    )
            except Exception:
                pass
        record = {
            "step": self._step,
            "epoch": self._epoch,
            "arm": self._applied_arm,
            "lambda": (
                self.config.arms[self._applied_arm]
                if self._applied_arm is not None
                else None
            ),
            "ctx_weight": {
                _CTX_NAMES[ctx]: weight
                for ctx, weight in self._ctx_weight.items()
            },
            "posteriors": {
                f"{_CTX_NAMES[ctx]}/{self.config.arms[arm]}": {
                    "count": round(p.count, 3),
                    "mean_neg_s_per_token": p.mean,
                }
                for (ctx, arm), p in sorted(self._posteriors.items())
            },
        }
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.warning_once(
                "LASER tuner could not write log file %s: %s",
                self._log_path,
                exc,
            )


# ----------------------------------------------------------------------
# Per-process singleton
# ----------------------------------------------------------------------

_TUNER: LaserTuner | None = None
_TUNER_INITIALIZED = False


def maybe_init_laser_tuner() -> LaserTuner | None:
    """Create the tuner once per worker process from the current vLLM
    config's additional_config["laser_tuner"]. Called by LASER layers at
    init (the vLLM config context is active during model construction).
    Returns the existing instance on subsequent calls."""
    global _TUNER, _TUNER_INITIALIZED
    if _TUNER_INITIALIZED:
        return _TUNER
    _TUNER_INITIALIZED = True
    raw = None
    try:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        additional = getattr(vllm_config, "additional_config", None) or {}
        raw = additional.get("laser_tuner")
    except Exception:
        raw = None
    if not isinstance(raw, dict):
        return None
    config = LaserTunerConfig.from_dict(raw)
    if not config.enabled:
        return None
    _TUNER = LaserTuner(config)
    logger.info(
        "LASER online tuner enabled: arms=%s interval=%d warmup=%d",
        config.arms,
        config.interval_steps,
        config.warmup_steps,
    )
    return _TUNER


def get_laser_tuner() -> LaserTuner | None:
    return _TUNER


def reset_laser_tuner_for_testing() -> None:
    global _TUNER, _TUNER_INITIALIZED
    _TUNER = None
    _TUNER_INITIALIZED = False
