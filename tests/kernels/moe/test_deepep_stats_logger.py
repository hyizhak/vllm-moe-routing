# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the asynchronous DeepEP sidecar staging helpers."""

from __future__ import annotations

from vllm.model_executor.layers.fused_moe import deepep_stats_logger as stats


class _FakeVector:
    def __init__(self, values, dtype="int32") -> None:
        self._values = list(values)
        self.shape = (len(self._values),)
        self.dtype = dtype

    def copy_(self, other, non_blocking=False):
        assert non_blocking
        self._values = list(other._values)
        return self

    def tolist(self):
        return list(self._values)


class _FakeBlock:
    def __init__(self, shape, dtype) -> None:
        rows, width = shape
        self._rows = [_FakeVector([0] * width, dtype) for _ in range(rows)]

    def __getitem__(self, index):
        return self._rows[index]


class _FakeEvent:
    def __init__(self) -> None:
        self.ready = False
        self.synchronize_calls = 0

    def record(self) -> None:
        self.ready = False

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synchronize_calls += 1
        self.ready = True


def test_staged_vector_backlog_grows_without_reclaiming_live_slots(monkeypatch):
    events = []

    def fake_empty(shape, *, dtype, pin_memory):
        assert pin_memory
        return _FakeBlock(shape, dtype)

    def fake_event():
        event = _FakeEvent()
        events.append(event)
        return event

    monkeypatch.setattr(stats.torch, "empty", fake_empty)
    monkeypatch.setattr(stats.torch.cuda, "Event", fake_event)

    ring = stats.StagedVectorRing(2)
    handles = [ring.stage(_FakeVector([value])) for value in range(40)]

    # Simulate the CPU getting far ahead of the GPU. The old fixed ring
    # reclaimed handles after two entries (16 in production); the growing
    # pool must retain every value without synchronizing.
    assert all(handle.read() is None for handle in handles)
    assert all(event.synchronize_calls == 0 for event in events)

    for event in events:
        event.ready = True
    assert [handle.read() for handle in handles] == [
        [value] for value in range(40)
    ]

    # Completed slots are recycled, and old handles keep their cached values
    # even after the underlying pinned slot is reused.
    allocated = len(ring._slots)
    recycled = ring.stage(_FakeVector([999]))
    for event in events:
        event.ready = True
    assert recycled.read() == [999]
    assert len(ring._slots) == allocated
    assert handles[0].read() == [0]


def test_staged_vector_wait_is_reserved_for_teardown(monkeypatch):
    events = []

    monkeypatch.setattr(
        stats.torch,
        "empty",
        lambda shape, *, dtype, pin_memory: _FakeBlock(shape, dtype),
    )

    def fake_event():
        event = _FakeEvent()
        events.append(event)
        return event

    monkeypatch.setattr(stats.torch.cuda, "Event", fake_event)

    handle = stats.StagedVectorRing(1).stage(_FakeVector([4, 5]))
    assert handle.read(wait=True) == [4, 5]
    assert events[0].synchronize_calls == 1
