# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Policy-level tests for the LASER online tuner (no GPU, no engine)."""

import torch

from vllm.model_executor.layers.fused_moe.laser_tuner import (
    LaserTuner,
    LaserTunerConfig,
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


def _make_tuner(**overrides) -> tuple[LaserTuner, _FakeLaserLayer, _FakeClock]:
    config = LaserTunerConfig.from_dict(
        {
            "arms": [0.0, 1.0],
            "interval_steps": 8,
            "warmup_steps": 0,
            "round_robin_rounds": 1,
            "sync_tp": False,
            "seed": 0,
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
    assert layer.applied[-5:] == [1.0] * 5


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
