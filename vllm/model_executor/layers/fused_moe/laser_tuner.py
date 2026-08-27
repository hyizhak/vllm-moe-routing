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
consecutive `on_step` calls) divided by a running median of per-token
times from the same (context, batch-size-bucket) regime, so each sample
is a dimensionless relative slowdown (-1.0 = par with the regime's
recent typical step). Normalizing removes the concurrency confound: raw
per-token time varies close to an order of magnitude with batch size
and load drifts on the same timescale as the posterior memory, so an
arm measured mostly in low-concurrency windows would otherwise look
artificially bad, and the batch-size spread would inflate posterior
variance. Rewards are bucketed into decode/prefill contexts, and
idle-gap outliers are filtered against the same per-regime median.
Samples are token-weighted so an arm's posterior mean is the
throughput-correct aggregate rather than an equal-weight
mean-of-ratios, and the first steps after an arm switch are discarded
(burn-in) because the frozen load EMA still reflects the previous arm.
The policy is round-robin over the arms first (forced exploration),
then discounted Gaussian Thompson sampling — the discount keeps the
posterior tracking non-stationary workloads.

Scope/correctness notes:
- Arms only touch `load_ema_weight`, which reorders candidates within
  the accuracy-preserving stage-1 pool; the gating score is never traded
  (see LaserConfig.comm_cost_continuous). No accuracy guardrail needed.
- With TP > 1, replicated routing must stay rank-consistent, so epoch
  decisions are broadcast from the first TP rank over the TP cpu group
  (all TP workers execute the same steps in lockstep). Disabling
  sync_tp at TP > 1 would silently diverge top-k across ranks, so the
  tuner deactivates instead of honoring it.
- With allgather_reducescatter DP+EP, all EP ranks route the SAME union
  batch and must agree exactly; DP ranks step independently, so the
  tuner cannot keep them consistent and deactivates itself. DeepEP-style
  paths route rank-locally pre-dispatch, where per-rank lambda is safe
  for correctness — but rewards are still coupled through the MoE
  all-to-all (a step is as fast as the slowest rank), so each rank's
  posterior partially reflects the arms other ranks chose, and per-rank
  tuning converges to a joint compromise rather than each rank's own
  optimum. Epoch counters drift across DP ranks (idle steps do not
  advance them), so decisions cannot be aligned with a step-count
  collective; identical seeds at least keep the forced-exploration
  phase loosely in phase.
- Safety checks fail CLOSED: if registration cannot verify the backend
  topology, the tuner deactivates rather than tuning blind. Runtime
  deactivation restores every registered layer to its config-derived
  baseline (config lambda; post-balance capacity +inf where the tuner
  was driving it), so no arm stays frozen in the device buffers.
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

# Minimum samples in a (context, batch-size-bucket) window before its
# median is a usable baseline: rewards for that regime are only recorded
# once the reference exists. Kept small so the window builds quickly; the
# always-append policy in _record_reward keeps it tracking afterwards,
# and windows also fill during warmup so steady regimes are ready before
# the first arm is applied.
_BASELINE_MIN_SAMPLES = 8

# Per-(context, bucket) reference window length. Long enough for a stable
# median, short enough that a persistent regime shift flips it within a
# couple of epochs.
_BASELINE_WINDOW = 128

# Non-modular DP+EP backends that route a gathered UNION batch, so every
# rank's top-k must be identical. Per-rank lambda tuning would make ranks
# route the same tokens differently and corrupt the combine, so the tuner
# deactivates for these (DeepEP / pplx route rank-locally pre-dispatch and
# are safe).
_UNION_BATCH_BACKENDS = frozenset({"allgather_reducescatter", "naive"})


@dataclass(frozen=True)
class _StrategyArm:
    """One tunable arm. `ema_lambda` feeds each layer's laser_ema_weight;
    `post_balance_capacity` feeds laser_post_balance_capacity. A None capacity
    means "leave post-balancing untouched" (legacy lambda-only arm); +inf means
    post-balancing is enabled-but-off for this arm; a finite value >= 1 is a
    live capacity factor.

    `locality_scale` multiplies the comm-cost buffers (laser_comm_base_costs /
    laser_locality_costs) relative to their config baseline: 1.0 = untouched,
    0.0 = comm term off. Only meaningful under comm_cost_continuous, where the
    comm term is summed with the load term before quantization — in ordinal
    tier mode any positive scale is order-preserving and behaves like 1.0.

    `load_decay` overrides the cross-step load-EMA decay for the arm (device
    buffer, like lambda); None leaves the config decay untouched. Only bites
    when some arm also sets a positive lambda (otherwise the EMA is never
    read)."""

    ema_lambda: float
    post_balance_capacity: float | None
    locality_scale: float = 1.0
    load_decay: float | None = None


@dataclass
class LaserTunerConfig:
    """Parsed from additional_config["laser_tuner"]. Presence of the
    block enables the tuner unless "enabled": false is set."""

    enabled: bool = True
    # load_ema_weight values to tune over. Keep 0.0 (comm-only baseline)
    # in the set so the tuner can always fall back to it.
    arms: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
    # Strategy arms: when set, OVERRIDES `arms` and tunes over combinations
    # of (ema_lambda, post_balance_factor, locality_scale, load_decay)
    # rather than lambda alone, so the bandit can pick among comm-only /
    # EMA / post-balance / comm-weighting strategies per context. Each
    # entry is a dict with optional keys:
    #   ema_lambda          float >= 0, default 0
    #   post_balance_factor float >= 1, omitted = post-balancing OFF
    #   locality_scale      float >= 0, default 1.0 (comm term multiplier;
    #                       meaningful under comm_cost_continuous)
    #   load_decay          float in [0, 1), omitted = config decay
    # Stored normalized as (lambda, factor_or_None, scale, decay_or_None)
    # tuples.
    strategy_arms: (
        tuple[tuple[float, float | None, float, float | None], ...] | None
    ) = None
    # Steps per epoch: the arm is held fixed for this many engine steps.
    interval_steps: int = 64
    # Steps to leave the config's own load_ema_weight untouched before
    # tuning starts (server/cache warmup; baseline windows build but no
    # rewards are recorded).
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
    # Skip reward samples > factor x the regime's running median (idle
    # gaps, GC pauses, ...).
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
        if kwargs.get("strategy_arms") is not None:
            if "arms" in kwargs:
                raise ValueError(
                    "laser_tuner.arms and laser_tuner.strategy_arms are "
                    "mutually exclusive: strategy_arms already fixes each "
                    "arm's ema_lambda, so a separate arms list would be "
                    "silently ignored"
                )
            arm_keys = {
                "ema_lambda",
                "post_balance_factor",
                "locality_scale",
                "load_decay",
            }
            parsed: list[tuple[float, float | None, float, float | None]] = []
            for entry in kwargs["strategy_arms"]:
                if not isinstance(entry, dict):
                    raise ValueError(
                        "laser_tuner.strategy_arms entries must be dicts "
                        f"with keys {sorted(arm_keys)}, got {entry!r}"
                    )
                unknown_keys = set(entry) - arm_keys
                if unknown_keys:
                    raise ValueError(
                        "laser_tuner.strategy_arms entry has unknown keys "
                        f"{sorted(unknown_keys)}; valid: {sorted(arm_keys)}"
                    )
                lam = float(entry.get("ema_lambda", 0.0))
                if lam < 0.0:
                    raise ValueError(
                        f"strategy_arms ema_lambda must be >= 0, got {lam}"
                    )
                factor = entry.get("post_balance_factor", None)
                if factor is not None:
                    factor = float(factor)
                    if factor < 1.0:
                        raise ValueError(
                            "strategy_arms post_balance_factor must be >= 1.0, "
                            f"got {factor}"
                        )
                scale = float(entry.get("locality_scale", 1.0))
                if scale < 0.0:
                    raise ValueError(
                        f"strategy_arms locality_scale must be >= 0, got "
                        f"{scale}"
                    )
                decay = entry.get("load_decay", None)
                if decay is not None:
                    decay = float(decay)
                    if not 0.0 <= decay < 1.0:
                        raise ValueError(
                            "strategy_arms load_decay must be in [0, 1), "
                            f"got {decay}"
                        )
                parsed.append((lam, factor, scale, decay))
            if not parsed:
                raise ValueError("laser_tuner.strategy_arms must be non-empty")
            if len(set(parsed)) != len(parsed):
                raise ValueError(
                    f"laser_tuner.strategy_arms must be unique, got {parsed}"
                )
            if any(decay is not None for (_, _, _, decay) in parsed) and all(
                lam <= 0.0 for (lam, _, _, _) in parsed
            ):
                raise ValueError(
                    "laser_tuner.strategy_arms sets load_decay but no arm "
                    "sets a positive ema_lambda: the EMA term is never read, "
                    "so the decay dimension is statically dead and would "
                    "only split the bandit's statistics"
                )
            kwargs["strategy_arms"] = tuple(parsed)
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

    __slots__ = ("count", "wsum", "w2sum", "mean", "m2", "seen")

    def __init__(self) -> None:
        self.count = 0.0
        self.wsum = 0.0
        self.w2sum = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.seen = False

    def update(self, value: float, weight: float = 1.0) -> None:
        if weight <= 0.0:
            return
        self.seen = True
        self.count += 1.0
        self.wsum += weight
        self.w2sum += weight * weight
        delta = value - self.mean
        self.mean += (weight / self.wsum) * delta
        self.m2 += weight * delta * (value - self.mean)

    def discount(self, gamma: float) -> None:
        self.count *= gamma
        self.wsum *= gamma
        self.w2sum *= gamma * gamma
        self.m2 *= gamma

    def std_err(self) -> float:
        if self.count <= 0.0 or self.wsum <= 0.0:
            return 0.0
        variance = self.m2 / self.wsum
        if variance <= 0.0:
            return 0.0
        # Token weights are skewed, so the raw step count overstates the
        # information the samples carry; the Kish effective sample size
        # (wsum^2 / w2sum) caps it. The discounted step count still drives
        # re-exploration (it decays; the Kish ratio does not), so take the
        # smaller of the two.
        n_eff = self.count
        if self.w2sum > 0.0:
            n_eff = min(n_eff, (self.wsum * self.wsum) / self.w2sum)
        return math.sqrt(variance / n_eff) if n_eff > 0.0 else 0.0

    def sample(self, rng: random.Random) -> float:
        # Only a never-observed arm is optimistically "unseen". A measured
        # arm whose discounted count has decayed stays finite; its widening
        # std-err (count shrinks) drives re-exploration instead.
        if not self.seen:
            return _UNSEEN_SCORE
        if self.count <= 0.0 or self.wsum <= 0.0:
            return self.mean
        std_err = self.std_err()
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
        # Per-(context, batch-size-bucket) windows of recent per-token
        # times. Their medians are the normalization baseline and the
        # outlier reference for that regime (see _record_reward).
        self._baseline_windows: dict[tuple[int, int], deque] = {}
        # Normalize legacy lambda arms and strategy arms into one arm list.
        if config.strategy_arms is not None:
            self._arms = [
                _StrategyArm(
                    ema_lambda=lam,
                    post_balance_capacity=(
                        factor if factor is not None else float("inf")
                    ),
                    locality_scale=scale,
                    load_decay=decay,
                )
                for (lam, factor, scale, decay) in config.strategy_arms
            ]
        else:
            self._arms = [
                _StrategyArm(ema_lambda=float(a), post_balance_capacity=None)
                for a in config.arms
            ]
        self._num_arms = len(self._arms)
        # True iff some arm turns post-balancing ON at a finite capacity; the
        # layer only always-launches (and hands over the device capacity
        # buffer) when this holds.
        self._tunes_post_balance = any(
            a.post_balance_capacity is not None
            and math.isfinite(a.post_balance_capacity)
            for a in self._arms
        )
        # True iff some arm sets a positive lambda; lambda-0-only arm sets
        # (e.g. pb-off vs pb-on arbitration) never read the EMA term, so
        # layers can skip the per-step EMA update + cost assembly.
        self._tunes_lambda = any(a.ema_lambda > 0.0 for a in self._arms)
        # True iff some arm rescales the comm-cost term / overrides the EMA
        # decay; layers only rebase cost buffers or take the buffer-driven
        # decay path when the corresponding dimension is actually tuned.
        self._tunes_locality_scale = any(
            a.locality_scale != 1.0 for a in self._arms
        )
        self._tunes_ema_decay = any(
            a.load_decay is not None for a in self._arms
        )
        self._round_robin = list(range(self._num_arms)) * int(
            config.round_robin_rounds
        )
        # Runtime arm canonicalization (first epoch boundary, once layer
        # capabilities are known): behaviorally identical arms are merged so
        # forced exploration and the posteriors do not split their samples.
        self._arm_alias = list(range(self._num_arms))
        self._canonical_arm_ids = list(range(self._num_arms))
        self._arms_canonicalized = False
        # Per-context stateless-arm application: when every arm shares its
        # stateful dimensions (ema_lambda, load_decay shape cross-step EMA
        # state), the stateless ones (post-balance capacity, locality scale)
        # can follow a per-context incumbent, re-applied on context flips.
        # The per-(context, arm) posteriors already exist; this uses them
        # instead of collapsing both contexts into one compromise arm.
        # Disabled under TP-replicated routing: the flip decision is
        # rank-local and only the global epoch decision is TP-broadcast.
        stateful_dims = {(a.ema_lambda, a.load_decay) for a in self._arms}
        self._per_ctx_capable = (
            len(stateful_dims) == 1 and self._num_arms > 1
        )
        self._tp_replicated = False
        self._ctx_incumbent: dict[int, int] = {}
        # Arm whose STATELESS dims are live on the layers right now; equals
        # _applied_arm except between per-context flips. Rewards attribute
        # to the arm live during the measured step.
        self._live_arm: int | None = None
        self._step = 0
        self._epoch = 0
        self._last_time: float | None = None
        self._prev_tokens = 0
        self._prev_reqs = 0
        # Padded batch size of the upcoming step (0 = unknown): CUDA-graph
        # padding means two batches in the same power-of-two bucket cost the
        # same GPU time, so normalizing by the padded size removes that
        # artificial within-bucket spread from the reward.
        self._prev_padded = 0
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

    @property
    def tunes_post_balance(self) -> bool:
        """Whether any arm turns post-balancing on at a finite capacity."""
        return self._tunes_post_balance

    @property
    def tunes_lambda(self) -> bool:
        """Whether any arm sets a positive load-EMA lambda. When False the
        arms never read the EMA term, so layers need not keep the per-step
        EMA update + integrated cost assembly in the captured step."""
        return self._tunes_lambda

    @property
    def tunes_locality_scale(self) -> bool:
        """Whether any arm rescales the comm-cost term (locality_scale !=
        1.0). Layers snapshot their cost-buffer baselines only when this
        holds."""
        return self._tunes_locality_scale

    @property
    def tunes_ema_decay(self) -> bool:
        """Whether any arm overrides the load-EMA decay. Layers switch the
        EMA update to the buffer-driven decay path only when this holds."""
        return self._tunes_ema_decay

    def register_layer(self, layer) -> None:
        """Called by each LASER layer at init. A layer is tunable if its cost
        is continuous (so lambda arms bite) OR the tuner tunes post-balancing
        and the layer can run it (`_laser_post_balance_capable`); otherwise the
        arms are inert there and it is skipped.

        Safety checks fail CLOSED: a union-batch DP+EP backend
        (allgather_reducescatter or naive), PCP, sync_tp disabled under
        TP > 1, or a failure to introspect the topology at all each
        deactivate the tuner — rank-divergent arms silently corrupt
        replicated/union routing, which is strictly worse than not tuning."""
        if not self._active:
            return
        continuous = bool(getattr(layer, "_laser_comm_cost_continuous", False))
        pb_capable = bool(getattr(layer, "_laser_post_balance_capable", False))
        locality_on = bool(getattr(layer, "laser_locality_enabled", False))
        if not (
            continuous
            or (self._tunes_post_balance and pb_capable)
            or (self._tunes_locality_scale and locality_on)
        ):
            return
        try:
            parallel = getattr(
                getattr(layer, "moe_config", None),
                "moe_parallel_config",
                None,
            )
            backend = getattr(parallel, "all2all_backend", None)
            tp_size = int(getattr(parallel, "tp_size", 1) or 1)
            dp_size = int(getattr(layer, "dp_size", 1) or 1)
            pcp_union_batch = int(getattr(layer, "pcp_size", 1) or 1) > 1
        except Exception as exc:
            self._deactivate(
                "could not verify routing-safety preconditions while "
                f"registering {type(layer).__name__} ({exc!r})"
            )
            return
        if pcp_union_batch or (
            backend in _UNION_BATCH_BACKENDS and dp_size > 1
        ):
            self._deactivate(
                f"{('PCP' if pcp_union_batch else backend)} union routing "
                "uses a gathered batch whose "
                "top-k must be identical on every rank; per-rank lambda "
                "tuning would corrupt the combine"
            )
            return
        if tp_size > 1:
            self._tp_replicated = True
        if tp_size > 1 and not self.config.sync_tp:
            self._deactivate(
                f"sync_tp is disabled but tp_size={tp_size}: TP-replicated "
                "routing needs rank-consistent arms, and per-rank tuning "
                "would silently diverge top-k across TP ranks"
            )
            return
        if dp_size > 1:
            # Rank-local routing keeps per-rank arms CORRECT here, but step
            # time is coupled through the MoE all-to-all, so each rank's
            # rewards partially reflect the other ranks' arms (see module
            # docstring).
            logger.info_once(
                "LASER tuner: tuning per-rank under DP+EP; rewards are "
                "coupled across ranks through the MoE all-to-all, so ranks "
                "converge to a joint compromise rather than per-rank optima."
            )
        self._layers.append(weakref.ref(layer))

    def _deactivate(self, reason: str) -> None:
        if not self._active:
            return
        self._active = False
        logger.warning("LASER tuner deactivated: %s.", reason)
        self._restore_layer_baselines()

    def _restore_layer_baselines(self) -> None:
        """Return every registered layer to its config-derived state so a
        deactivated tuner leaves no arm frozen in the device buffers:
        lambda back to the config's resolved load_ema_weight, and the
        post-balance capacity back to +inf on layers where the tuner was
        driving it (their pb stage is always-launched inside captured
        graphs and cannot be removed, but +inf makes it redirect nothing).
        Best effort: deactivation runs from failure paths and must not
        raise."""
        for ref in self._layers:
            layer = ref()
            if layer is None:
                continue
            try:
                resolve = getattr(layer, "_laser_resolved_ema_weight", None)
                if resolve is not None:
                    layer._laser_set_ema_weight(float(resolve()))
                if getattr(layer, "_laser_post_balance_tuned", False):
                    layer._laser_set_post_balance_capacity(float("inf"))
                if getattr(layer, "_laser_locality_scale_tuned", False):
                    layer._laser_set_locality_scale(1.0)
                if getattr(layer, "_laser_ema_decay_tuned", False):
                    layer._laser_set_ema_decay(
                        float(
                            getattr(layer, "_laser_config_ema_decay", 0.9)
                        )
                    )
            except Exception:
                logger.warning(
                    "LASER tuner: failed to restore a layer's baseline "
                    "during deactivation.",
                    exc_info=True,
                )
        self._layers = []

    # ------------------------------------------------------------------
    # Per-step hook (called by the model runner, outside CUDA graphs)
    # ------------------------------------------------------------------

    def on_step(
        self,
        num_scheduled_tokens: int,
        num_reqs: int | None = None,
        padded_tokens: int | None = None,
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
        self._prev_padded = int(padded_tokens) if padded_tokens else 0
        self._step += 1
        warmup = self.config.warmup_steps
        if self._step >= warmup and (
            (self._step - warmup) % self.config.interval_steps == 0
        ):
            self._epoch_boundary()
        # Per-context stateless dims: the upcoming step's context is known
        # here (this call precedes the forward), so re-target the device
        # buffers to the context's incumbent when it differs from what is
        # live. Stateless dims carry no cross-step state, so flips need no
        # burn-in; each fill_ is one tiny device write per layer, issued
        # only when the incumbent actually changes.
        if (
            self._per_ctx_capable
            and not self._tp_replicated
            and self._applied_arm is not None
            and not self._round_robin
            and self._ctx_incumbent
        ):
            ctx = self._classify_context(
                int(num_scheduled_tokens), self._prev_reqs
            )
            incumbent = self._ctx_incumbent.get(ctx)
            if incumbent is not None and incumbent != self._live_arm:
                self._apply_stateless(incumbent)

    def _record_reward(self, now: float) -> None:
        if self._last_time is None or self._prev_tokens <= 0:
            return
        tokens = self._prev_tokens
        # CUDA-graph padding makes every batch in a capture bucket cost the
        # same GPU time; dividing by the padded size (when the runner passed
        # it) removes that artificial within-bucket spread, and the exact
        # padded size doubles as the regime key. The posterior weight stays
        # the REAL token count so the mean remains throughput-correct.
        # Without a padded size, the legacy power-of-two bucketing applies.
        if self._prev_padded > 0:
            per_token = (now - self._last_time) / self._prev_padded
            ctx = self._classify_context(tokens, self._prev_reqs)
            key = (ctx, "pad", self._prev_padded)
        else:
            per_token = (now - self._last_time) / tokens
            ctx = self._classify_context(tokens, self._prev_reqs)
            key = (ctx, tokens.bit_length())
        window = self._baseline_windows.get(key)
        if window is None:
            window = deque(maxlen=_BASELINE_WINDOW)
            self._baseline_windows[key] = window
        # Baseline (and outlier reference) is the PRE-append median, then
        # ALWAYS append: the window must track genuine regime shifts, or a
        # persistent > outlier_factor jump would reject every subsequent
        # sample forever and freeze the reward stream for this regime.
        baseline = (
            statistics.median(window)
            if len(window) >= _BASELINE_MIN_SAMPLES
            else None
        )
        window.append(per_token)
        if self._applied_arm is None:
            # Warmup: build baselines only; the config's own strategy is
            # running and there is no arm to attribute the sample to.
            return
        if self._burn_in_remaining > 0:
            # Post-switch transient: the frozen load EMA / dispatch pattern
            # still reflect the previous arm, so this step is not
            # representative of the new arm's steady state. Discard it.
            self._burn_in_remaining -= 1
            return
        if baseline is None or baseline <= 0.0:
            # This (context, size) regime has no reliable reference yet.
            return
        if per_token > self.config.outlier_factor * baseline:
            # Idle gap / GC pause, not the arm's steady state.
            return
        # Reward is the negated per-token time RELATIVE to the regime's
        # baseline (-1.0 = par), so samples taken at different batch sizes
        # are comparable and load drift cannot masquerade as arm quality.
        # Weight by token count so the posterior mean is the
        # throughput-correct aggregate (see _ArmPosterior). Attribution goes
        # to the arm whose stateless dims were LIVE during the measured step
        # (== _applied_arm except between per-context flips).
        reward_arm = (
            self._live_arm if self._live_arm is not None else self._applied_arm
        )
        self._posterior(ctx, reward_arm).update(
            -per_token / baseline, float(tokens)
        )
        # Context share is weighted by the measured interval seconds — the
        # context's actual share of wall time. Step-counting under-weighted
        # prefill (few steps, far more work per step) toward the floor;
        # token-counting over-weighted it (a single prefill burst's tokens
        # out-mass hours of decode trickle and keep a stale context steering
        # long after it stopped occurring). Time is the objective being
        # optimized, so time is the share.
        self._ctx_weight[ctx] += max(now - self._last_time, 0.0)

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
        if not self._arms_canonicalized:
            self._canonicalize_arms()
        gamma = self.config.discount
        for posterior in self._posteriors.values():
            posterior.discount(gamma)
        for ctx in self._ctx_weight:
            self._ctx_weight[ctx] *= gamma

        arm_idx = self._choose()
        arm_idx = self._sync_decision(arm_idx)
        self._apply(arm_idx)
        # Refresh the per-context incumbents once forced exploration is
        # done: an independent Thompson draw per context from the same
        # posteriors the global choice uses. Contexts with no samples keep
        # no incumbent and follow the global arm.
        if (
            self._per_ctx_capable
            and not self._tp_replicated
            and not self._round_robin
        ):
            self._ctx_incumbent = {
                ctx: self._choose_for_ctx(ctx)
                for ctx, weight in self._ctx_weight.items()
                if weight > 0.0
            }
        self._epoch += 1
        self._log_epoch()

    def _canonicalize_arms(self) -> None:
        """Merge behaviorally identical arms once layer capabilities are
        known. Three config shapes create distinct-looking arms that run
        identically: a load_decay on a zero-lambda arm (the EMA is never
        read), positive locality scales when no registered layer is
        continuous (ordinal tiers treat any positive scale as 1.0), and any
        lambda when no layer is continuous. Duplicates split the bandit's
        samples and double forced exploration, so alias them."""
        self._arms_canonicalized = True
        layers = [ref() for ref in self._layers]
        layers = [layer for layer in layers if layer is not None]
        if not layers:
            return
        any_continuous = any(
            bool(getattr(layer, "_laser_comm_cost_continuous", False))
            for layer in layers
        )
        effective = []
        for arm in self._arms:
            lam = arm.ema_lambda if any_continuous else 0.0
            decay = arm.load_decay if (any_continuous and lam > 0.0) else None
            scale = arm.locality_scale
            if not any_continuous and scale > 0.0:
                scale = 1.0
            effective.append(
                (lam, arm.post_balance_capacity, scale, decay)
            )
        canonical: dict[tuple, int] = {}
        alias = []
        merged = []
        for idx, key in enumerate(effective):
            if key in canonical:
                alias.append(canonical[key])
                merged.append((idx, canonical[key]))
            else:
                canonical[key] = idx
                alias.append(idx)
        self._arm_alias = alias
        self._canonical_arm_ids = sorted(canonical.values())
        if merged:
            self._round_robin = [
                idx for idx in self._round_robin if alias[idx] == idx
            ]
            logger.warning(
                "LASER tuner: %d arm(s) are behaviorally identical to an "
                "earlier arm under the registered layers' capabilities and "
                "were merged: %s",
                len(merged),
                ", ".join(
                    f"{self._arm_label(dup)} -> {self._arm_label(keep)}"
                    for dup, keep in merged
                ),
            )

    def _choose_for_ctx(self, ctx: int) -> int:
        optimistic = max(
            (
                p.mean
                for (c, _), p in self._posteriors.items()
                if c == ctx and p.seen
            ),
            default=0.0,
        )
        best_idx = self._applied_arm if self._applied_arm is not None else 0
        best_score = -float("inf")
        for arm_idx in self._canonical_arm_ids:
            draw = self._posterior(ctx, arm_idx).sample(self._rng)
            if math.isinf(draw):
                draw = optimistic
            if draw > best_score:
                best_score = draw
                best_idx = arm_idx
        return best_idx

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
        # Optimistic but FINITE reward for an arm never observed in a given
        # context: the best mean seen IN THAT CONTEXT, or 0.0 (unreachable —
        # normalized rewards are strictly negative) if that context has no
        # samples yet. Per-context because contexts can settle at different
        # relative-slowdown levels — a global max would let an unseen arm in
        # one context inherit the other's less-negative optimum and be
        # explored out of turn. Weighted by the context's share below, so an
        # unseen arm is explored when the context matters — not
        # force-selected by a marginal one, and not turned into an inf that
        # dominates every other arm.
        optimistic = {
            ctx: max(
                (
                    p.mean
                    for (c, _), p in self._posteriors.items()
                    if c == ctx and p.seen
                ),
                default=0.0,
            )
            for ctx in active
        }
        best_idx = self._canonical_arm_ids[0] if self._canonical_arm_ids else 0
        best_score = -float("inf")
        for arm_idx in self._canonical_arm_ids:
            score = 0.0
            for ctx, weight in active.items():
                draw = self._posterior(ctx, arm_idx).sample(self._rng)
                if math.isinf(draw):
                    draw = optimistic[ctx]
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
        arm = self._arms[arm_idx]
        # At convergence Thompson mostly re-picks the incumbent; skip the
        # per-layer buffer writes then (they are 1-4 setter calls times
        # every registered layer, right before the forward). A per-context
        # flip may have retargeted the stateless dims since the last epoch,
        # so "unchanged" also requires the live arm to match. The weakref
        # liveness sweep and the all-released deactivation below still run.
        unchanged = (
            arm_idx == self._applied_arm and arm_idx == self._live_arm
        )
        alive = []
        for ref in self._layers:
            layer = ref()
            if layer is None:
                continue
            if not unchanged:
                layer._laser_set_ema_weight(arm.ema_lambda)
                if arm.post_balance_capacity is not None:
                    layer._laser_set_post_balance_capacity(
                        arm.post_balance_capacity
                    )
                if self._tunes_locality_scale and getattr(
                    layer, "_laser_locality_scale_tuned", False
                ):
                    layer._laser_set_locality_scale(arm.locality_scale)
                if self._tunes_ema_decay and getattr(
                    layer, "_laser_ema_decay_tuned", False
                ):
                    # Arms without an explicit decay run the config decay,
                    # so a decay override never leaks across arms.
                    layer._laser_set_ema_decay(
                        arm.load_decay
                        if arm.load_decay is not None
                        else float(
                            getattr(layer, "_laser_config_ema_decay", 0.9)
                        )
                    )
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
        self._live_arm = arm_idx

    def _apply_stateless(self, arm_idx: int) -> None:
        """Re-target only the stateless arm dimensions (post-balance
        capacity, locality scale) for a per-context flip. The stateful dims
        are identical across arms whenever this runs (see
        _per_ctx_capable), so lambda/decay buffers are left untouched."""
        arm = self._arms[arm_idx]
        for ref in self._layers:
            layer = ref()
            if layer is None:
                continue
            if arm.post_balance_capacity is not None:
                layer._laser_set_post_balance_capacity(
                    arm.post_balance_capacity
                )
            if self._tunes_locality_scale and getattr(
                layer, "_laser_locality_scale_tuned", False
            ):
                layer._laser_set_locality_scale(arm.locality_scale)
        self._live_arm = arm_idx

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _arm_label(self, arm_idx: int) -> str:
        arm = self._arms[arm_idx]
        label = f"l{arm.ema_lambda:g}"
        if arm.post_balance_capacity is not None:
            if math.isfinite(arm.post_balance_capacity):
                label += f"/pb{arm.post_balance_capacity:g}"
            else:
                label += "/pb_off"
        if arm.locality_scale != 1.0:
            label += f"/ls{arm.locality_scale:g}"
        if arm.load_decay is not None:
            label += f"/d{arm.load_decay:g}"
        return label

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
            # Wall clock so epoch decisions can be time-aligned with the
            # stats logger, /metrics samples, and the benchmark client.
            "t": time.time(),
            "step": self._step,
            "epoch": self._epoch,
            "arm": self._applied_arm,
            "strategy": (
                self._arm_label(self._applied_arm)
                if self._applied_arm is not None
                else None
            ),
            "ctx_weight": {
                _CTX_NAMES[ctx]: weight
                for ctx, weight in self._ctx_weight.items()
            },
            "ctx_incumbent": {
                _CTX_NAMES[ctx]: self._arm_label(arm)
                for ctx, arm in sorted(self._ctx_incumbent.items())
            },
            "posteriors": {
                f"{_CTX_NAMES[ctx]}/{self._arm_label(arm)}": {
                    "count": round(p.count, 3),
                    "wsum": round(p.wsum, 1),
                    # Negated per-token time relative to the regime
                    # baseline; -1.0 = par (see _record_reward).
                    "mean_reward": p.mean,
                    "std_err": p.std_err(),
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
        config.strategy_arms if config.strategy_arms is not None
        else config.arms,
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
