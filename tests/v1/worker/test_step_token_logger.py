# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the per-step real-vs-DP-padded token logger."""

import json
import os

import numpy as np
import pytest
import torch

from vllm.v1.worker.step_token_logger import (
    STEP_TOKENS_DIR_ENV,
    StepTokenLogger,
    maybe_create_step_token_logger,
)


def test_disabled_without_env(monkeypatch):
    monkeypatch.delenv(STEP_TOKENS_DIR_ENV, raising=False)
    assert maybe_create_step_token_logger(0) is None


def test_enabled_with_env(tmp_path, monkeypatch):
    monkeypatch.setenv(STEP_TOKENS_DIR_ENV, str(tmp_path))
    log = maybe_create_step_token_logger(3)
    assert log is not None
    log.close()
    written = list(tmp_path.glob("steptok-rank3-pid*.jsonl"))
    assert len(written) == 1


def _rows(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_records_padding_factor(tmp_path):
    """A step where rank 0 has 40 real tokens and some other rank has 512."""
    log = StepTokenLogger(str(tmp_path), dp_rank=0)
    across = torch.tensor([512] * 8, dtype=torch.int32)  # padded: all == max
    sched = np.ones(40, dtype=np.int32)  # 40 decodes, one token each
    log.record(
        num_tokens_unpadded=40,
        num_tokens_across_dp=across,
        dp_rank=0,
        num_scheduled_tokens=sched,
        num_reqs=40,
        uniform_decode=True,
        dp_padding_allowed=True,
    )
    log.close()
    (row,) = _rows(next(tmp_path.glob("*.jsonl")))
    assert row["unpadded"] == 40
    assert row["padded"] == 512
    assert row["dp_max"] == 512 and row["dp_min"] == 512
    assert row["dp_sum"] == 512 * 8
    assert row["pf_reqs"] == 0 and row["pf_tokens"] == 0
    assert row["pad_on"] is True
    # the quantity the experiment is after
    assert row["padded"] / row["unpadded"] == pytest.approx(12.8)


def test_eager_step_has_no_padding(tmp_path):
    """With padding off, coordinate_batch_across_dp reports the true counts."""
    log = StepTokenLogger(str(tmp_path), dp_rank=2)
    across = torch.tensor([40, 55, 47, 512, 39, 44, 51, 43], dtype=torch.int32)
    sched = np.ones(47, dtype=np.int32)
    log.record(
        num_tokens_unpadded=47,
        num_tokens_across_dp=across,
        dp_rank=2,
        num_scheduled_tokens=sched,
        num_reqs=47,
        uniform_decode=True,
        dp_padding_allowed=False,
    )
    log.close()
    (row,) = _rows(next(tmp_path.glob("*.jsonl")))
    assert row["padded"] == 47 == row["unpadded"]
    assert row["dp_max"] == 512  # a peer is prefilling, but we do not pay for it
    assert row["pad_on"] is False


def test_splits_prefill_from_decode(tmp_path):
    log = StepTokenLogger(str(tmp_path), dp_rank=0)
    sched = np.array([1] * 30 + [201], dtype=np.int32)  # 30 decodes + 1 prefill
    log.record(
        num_tokens_unpadded=231,
        num_tokens_across_dp=torch.tensor([231], dtype=torch.int32),
        dp_rank=0,
        num_scheduled_tokens=sched,
        num_reqs=31,
        uniform_decode=False,
        dp_padding_allowed=True,
    )
    log.close()
    (row,) = _rows(next(tmp_path.glob("*.jsonl")))
    assert row["reqs"] == 31
    assert row["pf_reqs"] == 1
    assert row["pf_tokens"] == 201
    assert row["uniform"] is False


def test_none_across_dp_is_tolerated(tmp_path):
    log = StepTokenLogger(str(tmp_path), dp_rank=0)
    log.record(
        num_tokens_unpadded=12,
        num_tokens_across_dp=None,
        dp_rank=0,
        num_scheduled_tokens=np.ones(12, dtype=np.int32),
        num_reqs=12,
        uniform_decode=True,
        dp_padding_allowed=False,
    )
    log.close()
    (row,) = _rows(next(tmp_path.glob("*.jsonl")))
    assert row["padded"] == 12 and row["dp_max"] == 12


def test_buffers_and_flushes_many_steps(tmp_path):
    log = StepTokenLogger(str(tmp_path), dp_rank=0)
    across = torch.tensor([64] * 8, dtype=torch.int32)
    sched = np.ones(64, dtype=np.int32)
    for _ in range(1300):
        log.record(
            num_tokens_unpadded=64,
            num_tokens_across_dp=across,
            dp_rank=0,
            num_scheduled_tokens=sched,
            num_reqs=64,
            uniform_decode=True,
            dp_padding_allowed=True,
        )
    log.close()
    rows = _rows(next(tmp_path.glob("*.jsonl")))
    assert len(rows) == 1300
    assert [r["step"] for r in rows] == list(range(1300))


def test_telemetry_error_never_raises(tmp_path):
    """A bad argument disables the logger instead of killing the engine."""
    log = StepTokenLogger(str(tmp_path), dp_rank=0)
    log.record(
        num_tokens_unpadded=4,
        num_tokens_across_dp=object(),  # no .tolist()
        dp_rank=0,
        num_scheduled_tokens=np.ones(4, dtype=np.int32),
        num_reqs=4,
        uniform_decode=True,
        dp_padding_allowed=True,
    )
    assert log._active is False
    log.close()
