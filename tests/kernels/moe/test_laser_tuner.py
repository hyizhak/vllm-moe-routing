# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policy-level tests for the LASER online tuner (no GPU, no engine)."""

import math
import random
from unittest import mock

import torch

from vllm.model_executor.layers.fused_moe.laser_tuner import (
    LaserTuner,
    LaserTunerConfig,
    _ArmPosterior,
)


class _FakeClock:

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


class _FakeLaserLayer:
    _laser_comm_cost_continuous = True
    dp_size = 1
    moe_config = None

    def __init__(self) -> None:
        self.applied: list[float] = []
        self.laser_ema_weight = torch.zeros(1, dtype=torch.float32)

    def _laser_set_ema_weight(self, value: float) -> None:
        self.applied.append(float(value))
        self.laser_ema_weight.fill_(value)


class _FakePBLayer(_FakeLaserLayer):
    """Layer that also accepts a post-balance capacity (strategy-arm target)."""

    _laser_post_balance_capable = True

    def __init__(self, continuous: bool = True) -> None:
        super().__init__()
        self._laser_comm_cost_continuous = continuous
        self.capacities: list[float] = []
        self.laser_post_balance_capacity = torch.zeros(1, dtype=torch.float32)

    def _laser_set_post_balance_capacity(self, value: float) -> None:
        self.capacities.append(float(value))
        self.laser_post_balance_capacity.fill_(value)


def _make_tuner(**overrides) -> tuple[LaserTuner, _FakeLaserLayer, _FakeClock]:
    config = LaserTunerConfig.from_dict(
        {
            "arms": [0.0, 1.0],
            "interval_steps": 8,
            "warmup_steps": 0,
            "round_robin_rounds": 1,
            "sync_tp": False,
            "seed": 0,
            # Off by default so behaviour-focused tests are not perturbed by
            # post-switch sample dropping; the burn-in tests set it back.
            "burn_in_steps": 0,
            **overrides,
        }
    )
    clock = _FakeClock()
    tuner = LaserTuner(config, clock=clock)
    layer = _FakeLaserLayer()
    tuner.register_layer(layer)
    return tuner, layer, clock


def _run_steps(tuner, layer, clock, n, tokens, step_time_for_lambda) -> None:
    """Each on_step opens an interval whose duration reflects the lambda
    the layer holds while that step executes."""
    for _ in range(n):
        tuner.on_step(tokens)
        clock.advance(step_time_for_lambda(layer.laser_ema_weight.item()))


def test_warmup_leaves_config_lambda_untouched() -> None:
    tuner, layer, clock = _make_tuner(warmup_steps=32)
    _run_steps(tuner, layer, clock, 31, 64, lambda lam: 0.05)
    assert layer.applied == []
    _run_steps(tuner, layer, clock, 2, 64, lambda lam: 0.05)
    assert len(layer.applied) == 1  # first epoch boundary at step 32


def test_round_robin_covers_all_arms_before_thompson() -> None:
    tuner, layer, clock = _make_tuner(
        arms=[0.0, 0.5, 1.0], round_robin_rounds=2
    )
    _run_steps(tuner, layer, clock, 6 * 8 + 1, 64, lambda lam: 0.05)
    assert layer.applied[:6] == [0.0, 0.5, 1.0, 0.0, 0.5, 1.0]


def test_converges_to_faster_arm() -> None:
    tuner, layer, clock = _make_tuner()

    # lambda 1.0 halves the per-token step time.
    def step_time(lam: float) -> float:
        return 64 * (0.5e-3 if lam == 1.0 else 1.0e-3)

    _run_steps(tuner, layer, clock, 12 * 8, 64, step_time)
    assert layer.laser_ema_weight.item() == 1.0
    # Re-picking the incumbent no longer rewrites the device buffers (the
    # redundant per-epoch setter calls are skipped), so convergence shows as
    # the LAST applied value with no later flip away from it, not as one
    # applied entry per epoch.
    assert layer.applied[-1] == 1.0
    assert tuner._applied_arm is not None
    assert tuner._arms[tuner._applied_arm].ema_lambda == 1.0


def test_converges_to_baseline_when_lambda_hurts() -> None:
    tuner, layer, clock = _make_tuner()

    def step_time(lam: float) -> float:
        return 64 * (2.0e-3 if lam == 1.0 else 1.0e-3)

    _run_steps(tuner, layer, clock, 12 * 8, 64, step_time)
    assert layer.laser_ema_weight.item() == 0.0


def test_outlier_intervals_are_not_recorded() -> None:
    tuner, layer, clock = _make_tuner()
    _run_steps(tuner, layer, clock, 3 * 8, 64, lambda lam: 0.05)
    counts_before = {
        key: p.count for key, p in tuner._posteriors.items()
    }
    # One giant gap (idle engine, GC pause, ...): 100x the median.
    tuner.on_step(64)
    clock.advance(5.0)
    tuner.on_step(64)
    counts_after = {key: p.count for key, p in tuner._posteriors.items()}
    # Exactly one regular sample (the first on_step closed a normal
    # interval); the 5.0 s outlier interval must be dropped.
    total_delta = sum(counts_after.values()) - sum(counts_before.values())
    assert total_delta <= 1.0 + 1e-6


def test_contexts_are_tracked_separately() -> None:
    tuner, layer, clock = _make_tuner(decode_token_threshold=256)
    for _ in range(2 * 8):
        tuner.on_step(64)  # decode-sized
        clock.advance(0.01)
        tuner.on_step(4096)  # prefill-sized
        clock.advance(0.2)
    contexts = {ctx for (ctx, _arm) in tuner._posteriors}
    assert contexts == {0, 1}


def test_zero_token_steps_produce_no_reward() -> None:
    tuner, layer, clock = _make_tuner()
    _run_steps(tuner, layer, clock, 9, 0, lambda lam: 0.05)
    assert sum(p.count for p in tuner._posteriors.values()) == 0.0


def test_agrs_dp_registration_deactivates_tuner() -> None:
    class _Parallel:
        all2all_backend = "allgather_reducescatter"

    class _MoEConfig:
        moe_parallel_config = _Parallel()

    class _AgRsLayer(_FakeLaserLayer):
        dp_size = 2
        moe_config = _MoEConfig()

    config = LaserTunerConfig.from_dict({"interval_steps": 8})
    tuner = LaserTuner(config, clock=_FakeClock())
    tuner.register_layer(_AgRsLayer())
    assert not tuner.is_active


def test_config_rejects_unknown_keys_and_bad_arms() -> None:
    try:
        LaserTunerConfig.from_dict({"intervall_steps": 8})
        raise AssertionError("expected unknown-key rejection")
    except ValueError:
        pass
    try:
        LaserTunerConfig.from_dict({"arms": [-1.0, 0.0]})
        raise AssertionError("expected negative-arm rejection")
    except ValueError:
        pass
    try:
        LaserTunerConfig.from_dict({"arms": []})
        raise AssertionError("expected empty-arm rejection")
    except ValueError:
        pass
    try:
        LaserTunerConfig.from_dict({"arms": [0.5, 0.5, 1.0]})
        raise AssertionError("expected duplicate-arm rejection")
    except ValueError:
        pass
    try:
        LaserTunerConfig.from_dict({"decode_query_len_threshold": 0})
        raise AssertionError("expected decode_query_len_threshold rejection")
    except ValueError:
        pass
    try:
        LaserTunerConfig.from_dict({"burn_in_steps": -1})
        raise AssertionError("expected negative burn_in_steps rejection")
    except ValueError:
        pass


def test_naive_dp_registration_deactivates_tuner() -> None:
    # The 'naive' backend is also a non-modular DP+EP union-batch path, so
    # per-rank lambda would corrupt the combine (see allgather_reducescatter).
    class _Parallel:
        all2all_backend = "naive"

    class _MoEConfig:
        moe_parallel_config = _Parallel()

    class _NaiveLayer(_FakeLaserLayer):
        dp_size = 2
        moe_config = _MoEConfig()

    config = LaserTunerConfig.from_dict({"interval_steps": 8})
    tuner = LaserTuner(config, clock=_FakeClock())
    tuner.register_layer(_NaiveLayer())
    assert not tuner.is_active


def test_token_weighting_makes_mean_throughput_correct() -> None:
    # A 1-token step at 10 s/token and a 100-token step at 1 s/token: the
    # throughput-correct mean is total_time / total_tokens, NOT the
    # equal-weight average of the two ratios (-5.5).
    posterior = _ArmPosterior()
    posterior.update(-10.0, weight=1.0)
    posterior.update(-1.0, weight=100.0)
    expected = -(10.0 * 1 + 1.0 * 100) / (1 + 100)
    assert abs(posterior.mean - expected) < 1e-9
    assert abs((-5.5) - posterior.mean) > 1.0  # far from equal-weight mean


def test_decayed_posterior_stays_seen() -> None:
    # A measured arm must not flip back to the optimistic "unseen" state
    # just because its discounted count decayed below 1.0.
    posterior = _ArmPosterior()
    posterior.update(-1.0, weight=64.0)
    for _ in range(50):
        posterior.discount(0.5)
    assert posterior.count < 1.0
    assert posterior.seen
    assert not math.isinf(posterior.sample(random.Random(0)))


def test_decayed_context_does_not_pin_arm() -> None:
    # A prefill burst seeds the prefill context, then a long decode-only
    # run follows. The decayed prefill posteriors must NOT hijack the
    # decision (old behaviour: they read as "unseen" -> inf -> pinned the
    # lowest-index arm forever). The tuner should still converge to the
    # decode-optimal arm.
    tuner, layer, clock = _make_tuner(arms=[0.0, 1.0], discount=0.9)
    _run_steps(tuner, layer, clock, 2 * 8, 4096, lambda lam: 0.2)  # prefill

    def decode_time(lam: float) -> float:
        return 64 * (0.5e-3 if lam == 1.0 else 1.0e-3)

    _run_steps(tuner, layer, clock, 30 * 8, 64, decode_time)  # decode-only
    assert layer.laser_ema_weight.item() == 1.0
    # applied logs only CHANGES now (unchanged incumbents skip the buffer
    # rewrite), so a pinned/thrashing arm shows as a long alternating tail
    # while healthy convergence is: last change lands on the decode-optimal
    # arm, and the stale prefill context has decayed below the floor.
    assert layer.applied[-1] == 1.0
    assert tuner._arms[tuner._applied_arm].ema_lambda == 1.0
    total_ctx_weight = sum(tuner._ctx_weight.values())
    assert tuner._ctx_weight[1] < 0.05 * total_ctx_weight  # prefill dropped


def test_outlier_filter_recovers_after_regime_shift() -> None:
    # A persistent slowdown must not freeze the reward stream: the median
    # window tracks it (always-append) and recording resumes.
    tuner, layer, clock = _make_tuner()
    _run_steps(tuner, layer, clock, 4 * 8, 64, lambda lam: 64 * 1e-3)
    fast_count = sum(p.count for p in tuner._posteriors.values())
    # 10x persistent slowdown (batch/regime shift), well above outlier_factor.
    _run_steps(tuner, layer, clock, 8 * 8, 64, lambda lam: 64 * 10e-3)
    slow_count = sum(p.count for p in tuner._posteriors.values())
    assert slow_count > fast_count + 8


def test_burn_in_drops_post_switch_samples() -> None:
    # Every round-robin epoch switches the arm, so burn-in fires each epoch
    # and fewer samples are recorded than with burn-in off.
    steps = 6 * 8
    t0, l0, c0 = _make_tuner(
        arms=[0.0, 1.0], round_robin_rounds=3, burn_in_steps=0
    )
    _run_steps(t0, l0, c0, steps, 64, lambda lam: 0.01)
    n0 = sum(p.count for p in t0._posteriors.values())
    t3, l3, c3 = _make_tuner(
        arms=[0.0, 1.0], round_robin_rounds=3, burn_in_steps=3
    )
    _run_steps(t3, l3, c3, steps, 64, lambda lam: 0.01)
    n3 = sum(p.count for p in t3._posteriors.values())
    assert n3 < n0


def test_per_request_context_classification() -> None:
    # Total tokens can exceed decode_token_threshold on a busy decode batch
    # (or with speculative draft tokens); classification by tokens-per-req
    # keeps it in the decode context. Baseline windows are keyed by the
    # classified context, so they expose the classification immediately
    # (posteriors only appear once a window has enough samples).
    tuner, layer, clock = _make_tuner(
        arms=[1.0],
        round_robin_rounds=1,
        interval_steps=1,
        decode_query_len_threshold=8,
        decode_token_threshold=256,
    )
    for _ in range(4):  # 3 tokens/req -> decode, though 300 > 256
        tuner.on_step(300, num_reqs=100)
        clock.advance(0.01)
    assert {ctx for (ctx, _bucket) in tuner._baseline_windows} == {0}
    for _ in range(4):  # 30 tokens/req -> prefill
        tuner.on_step(300, num_reqs=10)
        clock.advance(0.01)
    assert {ctx for (ctx, _bucket) in tuner._baseline_windows} == {0, 1}


def test_zero_token_steps_do_not_advance_epoch() -> None:
    tuner, layer, clock = _make_tuner(warmup_steps=0, interval_steps=4)
    _run_steps(tuner, layer, clock, 20, 0, lambda lam: 0.05)
    assert layer.applied == []  # no epoch boundary reached on empty steps
    assert tuner._step == 0


def test_tp_sync_failure_deactivates_tuner() -> None:
    tuner, layer, clock = _make_tuner(sync_tp=True)
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch(
            "vllm.distributed.parallel_state.get_tp_group",
            side_effect=RuntimeError("boom"),
        ),
    ):
        result = tuner._sync_decision(1)
    # Deactivate rather than diverge lambda across TP ranks; fall back to a
    # deterministic arm (index 0, since none was applied yet).
    assert not tuner.is_active
    assert result == 0


def test_strategy_arms_parse_and_validate() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},
                {"ema_lambda": 1.0},
                {"ema_lambda": 0.0, "post_balance_factor": 1.25},
                {"ema_lambda": 0.0, "locality_scale": 0.0},
                {"ema_lambda": 1.0, "load_decay": 0.5},
            ]
        }
    )
    # Normalized to (ema_lambda, factor_or_None, scale, decay_or_None).
    assert cfg.strategy_arms == (
        (0.0, None, 1.0, None),
        (1.0, None, 1.0, None),
        (0.0, 1.25, 1.0, None),
        (0.0, None, 0.0, None),
        (1.0, None, 1.0, 0.5),
    )

    for bad in (
        [{"post_balance_factor": 0.5}],              # factor < 1.0
        [{"ema_lambda": -1.0}],                      # lambda < 0
        [{"locality_scale": -0.5}],                  # scale < 0
        [{"load_decay": 1.0}],                       # decay not in [0, 1)
        [{"load_decay": -0.1}],                      # decay < 0
        [{"unknown": 1}],                            # unknown key
        [],                                          # empty
        [{"ema_lambda": 0.0}, {"ema_lambda": 0.0}],  # duplicate
        ["not-a-dict"],                              # wrong type
    ):
        try:
            LaserTunerConfig.from_dict({"strategy_arms": bad})
            raise AssertionError(f"expected rejection for {bad}")
        except ValueError:
            pass


def test_strategy_arms_apply_sets_ema_and_capacity() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},  # comm-only: post-balance OFF (+inf)
                {"ema_lambda": 0.0, "post_balance_factor": 1.25},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())
    assert tuner.tunes_post_balance
    layer = _FakePBLayer(continuous=True)
    tuner.register_layer(layer)

    tuner._apply(0)
    assert layer.applied[-1] == 0.0
    assert math.isinf(layer.capacities[-1])  # OFF arm -> +inf capacity

    tuner._apply(1)
    assert layer.applied[-1] == 0.0
    assert layer.capacities[-1] == 1.25


class _FakeRichLayer(_FakePBLayer):
    """Layer that also accepts locality-scale and EMA-decay arm targets."""

    _laser_locality_scale_tuned = True
    _laser_ema_decay_tuned = True
    _laser_config_ema_decay = 0.9
    laser_locality_enabled = True

    def __init__(self, continuous: bool = True) -> None:
        super().__init__(continuous=continuous)
        self.scales: list[float] = []
        self.decays: list[float] = []

    def _laser_set_locality_scale(self, value: float) -> None:
        self.scales.append(float(value))

    def _laser_set_ema_decay(self, value: float) -> None:
        self.decays.append(float(value))


def test_rich_arms_apply_scale_and_decay() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 1.0},                          # config decay
                {"ema_lambda": 1.0, "load_decay": 0.5},
                {"ema_lambda": 0.0, "locality_scale": 0.0},
                {"ema_lambda": 0.0, "locality_scale": 2.0,
                 "post_balance_factor": 1.25},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())
    assert tuner.tunes_locality_scale and tuner.tunes_ema_decay
    layer = _FakeRichLayer()
    tuner.register_layer(layer)

    tuner._apply(0)
    # Arm without an explicit decay runs the layer's config decay, so a
    # previous arm's override can never leak.
    assert layer.decays[-1] == 0.9
    assert layer.scales[-1] == 1.0

    tuner._apply(1)
    assert layer.decays[-1] == 0.5

    tuner._apply(2)
    assert layer.scales[-1] == 0.0
    assert layer.decays[-1] == 0.9

    tuner._apply(3)
    assert layer.scales[-1] == 2.0
    assert layer.capacities[-1] == 1.25

    labels = [tuner._arm_label(i) for i in range(4)]
    assert labels == [
        "l1/pb_off",
        "l1/pb_off/d0.5",
        "l0/pb_off/ls0",
        "l0/pb1.25/ls2",
    ]


def test_rich_arm_deactivation_restores_scale_and_decay() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0, "locality_scale": 2.0},
                {"ema_lambda": 1.0, "load_decay": 0.5},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())
    layer = _FakeRichLayer()
    tuner.register_layer(layer)
    tuner._apply(1)
    tuner._deactivate("test")
    assert layer.scales[-1] == 1.0
    assert layer.decays[-1] == 0.9  # config decay


def test_scale_only_arms_register_locality_layer_without_continuous() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},
                {"ema_lambda": 0.0, "locality_scale": 0.0},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())
    assert not tuner.tunes_post_balance
    layer = _FakeRichLayer(continuous=False)
    tuner.register_layer(layer)
    assert tuner._layers  # locality-enabled layer registered via scale arms


def test_legacy_arms_do_not_touch_post_balance() -> None:
    tuner, layer, _clock = _make_tuner()  # legacy lambda arms [0.0, 1.0]
    assert not tuner.tunes_post_balance
    # Legacy layer has no _laser_set_post_balance_capacity; _apply must not
    # call it (post_balance_capacity is None for legacy arms).
    tuner._apply(1)
    assert layer.applied[-1] == 1.0
    assert not hasattr(layer, "capacities")


def test_registration_introspection_failure_fails_closed() -> None:
    # The union-batch/TP checks exist to prevent rank-divergent routing; if
    # they cannot run, the tuner must deactivate, not tune blind.
    class _ExplodingLayer(_FakeLaserLayer):
        @property
        def moe_config(self):
            raise RuntimeError("boom")

    config = LaserTunerConfig.from_dict({"interval_steps": 8})
    tuner = LaserTuner(config, clock=_FakeClock())
    tuner.register_layer(_ExplodingLayer())
    assert not tuner.is_active


def test_sync_tp_disabled_under_tp_deactivates() -> None:
    # Per-rank arms under TP-replicated routing silently diverge top-k, so
    # sync_tp: false at tp_size > 1 must deactivate rather than be honored.
    class _Parallel:
        all2all_backend = "deepep_high_throughput"
        tp_size = 2

    class _MoEConfig:
        moe_parallel_config = _Parallel()

    class _TPLayer(_FakeLaserLayer):
        moe_config = _MoEConfig()

    off = LaserTuner(
        LaserTunerConfig.from_dict({"sync_tp": False}), clock=_FakeClock()
    )
    off.register_layer(_TPLayer())
    assert not off.is_active

    # The same topology with the broadcast enabled registers fine.
    on = LaserTuner(
        LaserTunerConfig.from_dict({"sync_tp": True}), clock=_FakeClock()
    )
    on.register_layer(_TPLayer())
    assert on.is_active
    assert len(on._layers) == 1


def test_deactivation_restores_config_lambda() -> None:
    # A runtime deactivation (e.g. TP broadcast failure) must not leave the
    # last-applied arm frozen in the device buffers.
    class _RestorableLayer(_FakeLaserLayer):
        def _laser_resolved_ema_weight(self) -> float:
            return 0.25

    config = LaserTunerConfig.from_dict({"arms": [0.0, 1.0], "sync_tp": False})
    tuner = LaserTuner(config, clock=_FakeClock())
    layer = _RestorableLayer()
    tuner.register_layer(layer)
    tuner._apply(1)
    assert layer.laser_ema_weight.item() == 1.0
    tuner._deactivate("test")
    assert layer.laser_ema_weight.item() == 0.25


def test_deactivation_restores_post_balance_off() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},
                {"ema_lambda": 0.0, "post_balance_factor": 1.25},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())
    layer = _FakePBLayer(continuous=True)
    layer._laser_post_balance_tuned = True  # layer-side always-launch mode
    tuner.register_layer(layer)
    tuner._apply(1)
    assert layer.capacities[-1] == 1.25
    tuner._deactivate("test")
    # The pb stage stays inside the captured graph; +inf makes it a no-op.
    assert math.isinf(layer.capacities[-1])


def test_arms_and_strategy_arms_are_mutually_exclusive() -> None:
    try:
        LaserTunerConfig.from_dict(
            {
                "arms": [0.0, 1.0],
                "strategy_arms": [{"ema_lambda": 0.0}],
            }
        )
        raise AssertionError("expected arms/strategy_arms rejection")
    except ValueError:
        pass


def test_tunes_lambda_reflects_arm_set() -> None:
    lam_tuner, _layer, _clock = _make_tuner(arms=[0.0, 1.0])
    assert lam_tuner.tunes_lambda
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},
                {"ema_lambda": 0.0, "post_balance_factor": 1.25},
            ]
        }
    )
    pb_only = LaserTuner(cfg, clock=_FakeClock())
    # Lambda-0-only arms never read the EMA term, so layers may skip the
    # per-step EMA update + cost assembly (_laser_ema_enabled gate).
    assert not pb_only.tunes_lambda
    assert pb_only.tunes_post_balance


def test_rewards_are_normalized_per_size_bucket() -> None:
    # Two decode regimes whose raw per-token times differ 10x, each steady:
    # normalized rewards must sit at ~-1.0 for BOTH, so the posterior is not
    # skewed by WHICH batch size an arm happened to be measured under.
    tuner, layer, clock = _make_tuner(arms=[0.0], round_robin_rounds=1)
    for _ in range(40):
        tuner.on_step(16)  # small decode batch: 10x the per-token time
        clock.advance(16 * 10e-6)
        tuner.on_step(256)  # large decode batch
        clock.advance(256 * 1e-6)
    assert (0, (16).bit_length()) in tuner._baseline_windows
    assert (0, (256).bit_length()) in tuner._baseline_windows
    recorded = [p for p in tuner._posteriors.values() if p.seen]
    assert recorded
    for posterior in recorded:
        assert abs(posterior.mean + 1.0) < 0.05


def test_warmup_builds_baselines_before_first_arm() -> None:
    # Baseline windows fill during warmup (the config's own strategy is
    # running), so tuning starts with references already in place.
    tuner, layer, clock = _make_tuner(warmup_steps=16)
    _run_steps(tuner, layer, clock, 15, 64, lambda lam: 0.05)
    assert layer.applied == []  # still inside warmup: nothing applied
    window = tuner._baseline_windows[(0, (64).bit_length())]
    assert len(window) >= 8


def test_post_balance_capable_layer_registers_without_continuous() -> None:
    cfg = LaserTunerConfig.from_dict(
        {
            "strategy_arms": [
                {"ema_lambda": 0.0},
                {"ema_lambda": 0.0, "post_balance_factor": 1.5},
            ],
            "sync_tp": False,
        }
    )
    tuner = LaserTuner(cfg, clock=_FakeClock())

    # Non-continuous but post-balance-capable: registers (post-balance arms
    # still bite on this layer).
    tuner.register_layer(_FakePBLayer(continuous=False))
    assert len(tuner._layers) == 1

    # Non-continuous and NOT post-balance-capable: inert, skipped.
    class _Inert(_FakeLaserLayer):
        _laser_comm_cost_continuous = False
        _laser_post_balance_capable = False

    tuner.register_layer(_Inert())
    assert len(tuner._layers) == 1
