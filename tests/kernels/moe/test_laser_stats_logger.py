# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the LASER routing-stat counters and the timestamped stats
logger (CPU only: the counter update and the sampler are pure tensor /
host code)."""

import json
import math

import pytest
import torch

from vllm.model_executor.layers.fused_moe.laser_stats_logger import (
    LaserStatsLogConfig,
    LaserStatsLogger,
)
from vllm.model_executor.layers.fused_moe.layer import LaserRoutingMixin


class _StatsHost(LaserRoutingMixin):
    """Bare routing-stats host: the mixin's class-level defaults keep
    attribute resolution valid without FusedMoE.__init__."""

    def __init__(
        self,
        num_experts: int = 8,
        ep_size: int = 4,
        ep_rank: int = 1,
        placement: str = "linear",
        device: str = "cpu",
    ) -> None:
        self.global_num_experts = num_experts
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.expert_placement_strategy = placement
        self._laser_log_routing_stats = True
        self._laser_retained_scratch_caches: list = []
        self.laser_stats_expert_counts = torch.zeros(
            num_experts, dtype=torch.float64, device=device
        )
        self.laser_stats_fanout_sum = torch.zeros(
            (), dtype=torch.float64, device=device
        )
        self.laser_stats_token_count = torch.zeros(
            (), dtype=torch.float64, device=device
        )
        self.laser_stats_call_count = torch.zeros(
            (), dtype=torch.float64, device=device
        )


def _update(host: _StatsHost, topk_ids: torch.Tensor) -> None:
    M, topk = topk_ids.shape
    host._laser_update_routing_stats(topk_ids, M, topk, topk_ids.device)


def test_stats_counters_match_manual_computation():
    host = _StatsHost(num_experts=8, ep_size=4, ep_rank=1)
    # 4 tokens, topk=2; linear placement: experts 2i, 2i+1 -> rank i.
    topk_ids = torch.tensor(
        [
            [0, 1],  # ranks {0, 0}   fanout 1
            [2, 5],  # ranks {1, 2}   fanout 2
            [6, 7],  # ranks {3, 3}   fanout 1
            [0, 6],  # ranks {0, 3}   fanout 2
        ],
        dtype=torch.int32,
    )
    _update(host, topk_ids)

    expected_counts = torch.zeros(8, dtype=torch.float64)
    for e in topk_ids.reshape(-1).tolist():
        expected_counts[e] += 1.0
    assert torch.equal(host.laser_stats_expert_counts, expected_counts)
    assert float(host.laser_stats_fanout_sum) == pytest.approx(6.0)
    assert float(host.laser_stats_token_count) == pytest.approx(4.0)
    assert float(host.laser_stats_call_count) == pytest.approx(1.0)

    # Counters are cumulative: a second identical call doubles everything.
    _update(host, topk_ids)
    assert torch.equal(host.laser_stats_expert_counts, 2 * expected_counts)
    assert float(host.laser_stats_fanout_sum) == pytest.approx(12.0)
    assert float(host.laser_stats_token_count) == pytest.approx(8.0)
    assert float(host.laser_stats_call_count) == pytest.approx(2.0)


def test_stats_round_robin_placement_and_single_rank():
    host = _StatsHost(num_experts=8, ep_size=4, placement="round_robin")
    # round_robin: expert e -> rank e % 4.
    topk_ids = torch.tensor([[0, 4], [1, 2]], dtype=torch.int64)
    _update(host, topk_ids)
    # token 0: experts {0,4} -> rank {0,0} fanout 1
    # token 1: experts {1,2} -> ranks {1,2} fanout 2
    assert float(host.laser_stats_fanout_sum) == pytest.approx(3.0)

    solo = _StatsHost(num_experts=4, ep_size=1, ep_rank=0)
    _update(solo, torch.tensor([[0, 1], [2, 3]], dtype=torch.int32))
    # ep_size == 1: every token trivially covers the single rank.
    assert float(solo.laser_stats_fanout_sum) == pytest.approx(2.0)
    assert float(solo.laser_stats_token_count) == pytest.approx(2.0)


def test_stats_update_never_mutates_topk_ids():
    host = _StatsHost(num_experts=8, ep_size=4)
    topk_ids = torch.tensor([[7, 3], [1, 6]], dtype=torch.int64)
    before = topk_ids.clone()
    _update(host, topk_ids)
    assert torch.equal(topk_ids, before)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> None:
        self.now += dt


def _read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_logger_emits_interval_deltas(tmp_path):
    log_path = tmp_path / "stats.jsonl"
    config = LaserStatsLogConfig.from_raw({"path": str(log_path), "interval_steps": 2})
    clock = _FakeClock()
    stats_logger = LaserStatsLogger(config, clock=clock)

    host = _StatsHost(num_experts=8, ep_size=4, ep_rank=1)
    stats_logger.register_layer(host)
    # Re-registration must not duplicate the layer.
    stats_logger.register_layer(host)

    topk_ids = torch.tensor([[0, 1], [2, 5], [6, 7], [0, 6]], dtype=torch.int32)

    # Steps 1-2: first sample establishes the baseline (no record).
    _update(host, topk_ids)
    stats_logger.on_step(4, num_reqs=4)
    clock.advance(0.1)
    _update(host, topk_ids)
    stats_logger.on_step(4, num_reqs=4)
    assert not log_path.exists() or not _read_jsonl(log_path)

    # Steps 3-4 route twice more -> the second sample reports the delta.
    clock.advance(0.1)
    _update(host, topk_ids)
    stats_logger.on_step(4, num_reqs=4)
    clock.advance(0.1)
    _update(host, topk_ids)
    stats_logger.on_step(4, num_reqs=4)

    records = _read_jsonl(log_path)
    assert len(records) == 1
    rec = records[0]
    assert rec["t"] == pytest.approx(clock.now)
    assert rec["routed_tokens"] == pytest.approx(8.0)
    assert rec["assignments"] == pytest.approx(16.0)
    assert rec["sched_tokens"] == 8
    assert rec["token_fanout_mean"] == pytest.approx(6.0 / 4.0)
    # Expert deltas over 2 calls: 2x[2,1,1,0,0,1,2,1]; linear placement
    # pairs experts (2i, 2i+1) on rank i -> rank counts [6, 2, 2, 6];
    # total 16 -> remote seen from rank 1 = 14/16.
    assert rec["rank_counts"] == pytest.approx([6.0, 2.0, 2.0, 6.0])
    assert rec["remote_frac"] == pytest.approx(14.0 / 16.0)
    assert rec["rank_imbalance"] == pytest.approx(6.0 * 4 / 16.0)
    assert rec["expert_imbalance"] == pytest.approx(4.0 * 8 / 16.0)
    assert rec["ep_size"] == 4 and rec["ep_rank"] == 1
    assert rec["interval_s"] == pytest.approx(0.2)
    assert math.isfinite(rec["layer_expert_imbalance_mean"])

    stats_logger.close()


def test_logger_skips_idle_steps_and_ineligible_layers(tmp_path):
    log_path = tmp_path / "stats.jsonl"
    stats_logger = LaserStatsLogger(
        LaserStatsLogConfig.from_raw({"path": str(log_path), "interval_steps": 1}),
        clock=_FakeClock(),
    )
    host = _StatsHost()
    host._laser_log_routing_stats = False  # plan disabled stats
    stats_logger.register_layer(host)

    stats_logger.on_step(0)  # idle: ignored entirely
    stats_logger.on_step(4, num_reqs=4)
    stats_logger.on_step(4, num_reqs=4)
    # No eligible layer -> no baseline, no records, logger stays active.
    assert stats_logger.is_active
    assert not log_path.exists()

    # Flipping the flag on makes the layer eligible without re-registering.
    host._laser_log_routing_stats = True
    _update(host, torch.tensor([[0, 1]], dtype=torch.int32))
    stats_logger.on_step(1, num_reqs=1)  # baseline
    _update(host, torch.tensor([[0, 1]], dtype=torch.int32))
    stats_logger.on_step(1, num_reqs=1)  # first record
    records = _read_jsonl(log_path)
    assert len(records) == 1
    assert records[0]["routed_tokens"] == pytest.approx(1.0)
    stats_logger.close()
