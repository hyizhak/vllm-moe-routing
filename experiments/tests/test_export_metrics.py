from __future__ import annotations

import pytest

from experiments.export_metrics import apply_trim, average_directions


def _records() -> list[dict]:
    """Three steps x two layers, so trimming must drop whole steps."""
    return [
        {"step": step, "layer": layer, "il": float(step), "rf": 0.5}
        for step in (1, 2, 3)
        for layer in (0, 1)
    ]


def test_apply_trim_drops_whole_steps_from_each_end() -> None:
    kept = apply_trim(_records(), trim_head=1, trim_tail=1)

    # Only the middle step survives, and it keeps both of its layers: the
    # trim is by step position, never by row.
    assert {r["step"] for r in kept} == {2}
    assert len(kept) == 2


def test_apply_trim_is_a_noop_without_trims() -> None:
    records = _records()

    assert apply_trim(records, 0, 0) is records


def test_apply_trim_rejects_trimming_everything() -> None:
    with pytest.raises(ValueError, match="removes all"):
        apply_trim(_records(), trim_head=2, trim_tail=2)


def _row(**overrides) -> dict:
    row = {
        "root": "profiling",
        "model": "deepseek",
        "dataset": "gsm8k",
        "batch": 256,
        "m": 16,
        "tag": "",
        "variant": "comm-only",
        "phase": "decode",
        "direction": "fwd",
        "n_steps": 254,
        "n_layers": 28,
        "rf_kind": "assignment",
        "il_p50": 2.0,
        "rf_pooled": 0.2,
    }
    row.update(overrides)
    return row


def test_average_directions_means_the_metric_columns() -> None:
    fwd = [_row()]
    rev = [_row(direction="rev", il_p50=4.0, rf_pooled=0.4)]

    (averaged,) = average_directions([fwd, rev])

    assert averaged["direction"] == "avg"
    assert averaged["il_p50"] == pytest.approx(3.0)
    assert averaged["rf_pooled"] == pytest.approx(0.3)
    # Identity and coverage columns are carried through, not averaged.
    assert averaged["n_steps"] == 254
    assert averaged["rf_kind"] == "assignment"


def test_average_directions_rejects_mismatched_rf_kind() -> None:
    fwd = [_row()]
    rev = [_row(direction="rev", rf_kind="copy")]

    # Assignment-level and copy-level RF are different definitions; averaging
    # them would describe neither leg.
    with pytest.raises(ValueError, match="rf_kind differs"):
        average_directions([fwd, rev])


def test_average_directions_rejects_mismatched_coverage() -> None:
    fwd = [_row()]
    rev = [_row(direction="rev", n_steps=267)]

    with pytest.raises(ValueError, match="n_steps differs"):
        average_directions([fwd, rev])


def test_average_directions_skips_rows_missing_from_one_leg() -> None:
    fwd = [_row(), _row(m=10)]
    rev = [_row(direction="rev")]

    averaged = average_directions([fwd, rev])

    assert [row["m"] for row in averaged] == [16]
