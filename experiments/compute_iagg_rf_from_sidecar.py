#!/usr/bin/env python3
"""I_agg and remote-fraction (RF) from the DeepEP HT profiling sidecars.

Replaces the balancing-log logging for these metrics: the sidecar
(VLLM_DEEPEP_HT_STATS_DIR) is emitted by every profiled run with ZERO added
GPU synchronisation, whereas the balancing-log path costs .item() syncs on
the measurement path.

Definitions match the existing pipeline exactly:

- il (I_L) per (layer, step)  = max / mean over the GLOBAL per-expert
  assignment counts (vllm fused_moe layer.py laser_I_L). The sidecar's
  per-rank ``per_expert`` receive counts, concatenated across EP ranks for
  the same (layer, forward), ARE those global counts (each assignment lands
  on exactly one local expert of one rank).
- I_agg = per-step mean of il over layers; p50/p95 over decode steps
  (plot_balance_score.py aggregation).
- RF per (layer, step) = remote_assignments / total_assignments
  (plot_comm_score.py). Exact when the sidecar carries the send-side
  ``send_per_expert`` vector (runs after 2026-08-11); otherwise the
  copy-level RF (deduplicated token-copies crossing ranks, the
  wire-volume-relevant variant) is reported and labelled as such.
  The assignment/copy-weighted RF across all retained layers and steps is
  reported alongside the historical per-step RF quantiles.
  MV = (max - mean) / mean per-expert is reported alongside.

Usage:
  python compute_iagg_rf_from_sidecar.py full-results/profiling/*-m* \
      [--trim-head 4 --trim-tail 2] [--csv out.csv]

Each config dir contributes rows for baseline (replay_base sidecar) and
LASER (replay_laser), forward direction by default (--direction rev for the
reversed replays, or --direction avg for the arithmetic mean of both fixed
token-stream directions).
"""

from __future__ import annotations

import argparse
import csv as csv_module
import glob
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    pos = q * (len(sorted_values) - 1)
    lower = int(pos)
    frac = pos - lower
    if lower + 1 >= len(sorted_values):
        return sorted_values[-1]
    return sorted_values[lower] * (1 - frac) + sorted_values[lower + 1] * frac


def load_rows(sidecar_dir: Path):
    """Yield sidecar rows from plain or gzipped JSONL files."""
    for path in sorted(glob.glob(str(sidecar_dir / "*.jsonl*"))):
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


def analyze_sidecar(
    sidecar_dir: Path,
    batch: int,
    *,
    trim_head: int = 0,
    trim_tail: int = 0,
) -> dict | None:
    """Per-run I_agg / MV / RF with the pipeline's aggregation."""
    # (ep_rank, seq) -> {layer -> row}; decode-only filter by send_rows.
    lo, hi = int(batch * 0.9), int(batch * 1.1) + 2
    per_layer_step = defaultdict(dict)  # (seq, layer) -> {rank: row}
    for row in load_rows(sidecar_dir):
        if row.get("dummy") or not (lo <= row["send_rows"] <= hi):
            continue
        # Degraded LL rows can carry per_expert: null; treat the rank as
        # missing so the completeness check drops the group.
        if not row.get("per_expert"):
            continue
        key = (row["seq"], row["layer"])
        per_layer_step[key][row["ep_rank"]] = row

    step_il = defaultdict(list)  # seq -> [il per layer]
    step_mv = defaultdict(list)
    step_rf = defaultdict(list)  # seq -> [rf per layer]
    step_rf_counts = defaultdict(lambda: [0, 0])  # seq -> [remote, total]
    rf_kind = None
    for (seq, _layer), by_rank in per_layer_step.items():
        ranks = sorted(by_rank)
        # Need every EP rank for global counts. EP size comes from the
        # send_to_rank vector length (one slot per rank) so an EP>2 run
        # with a missing rank file is dropped, not silently mis-scored.
        expected = next(
            (len(r["send_to_rank"]) for r in by_rank.values() if r.get("send_to_rank")),
            max(max(by_rank) + 1, 2),
        )
        if len(ranks) < expected:
            continue
        counts: list[int] = []
        for rank in ranks:
            counts.extend(by_rank[rank]["per_expert"])
        total = sum(counts)
        if total == 0:
            continue
        mean = total / len(counts)
        step_il[seq].append(max(counts) / mean)
        step_mv[seq].append((max(counts) - mean) / mean)

        # RF: assignment-level when send_per_expert present, else copy-level.
        remote = denom = 0
        has_assignment = all(by_rank[rank].get("send_per_expert") for rank in ranks)
        if has_assignment:
            rf_kind = rf_kind or "assignment"
            experts_per_rank = len(by_rank[ranks[0]]["per_expert"])
            for rank in ranks:
                spe = by_rank[rank]["send_per_expert"]
                own = range(rank * experts_per_rank, (rank + 1) * experts_per_rank)
                own_set = set(own)
                denom += sum(spe)
                remote += sum(v for e, v in enumerate(spe) if e not in own_set)
        else:
            rf_kind = rf_kind or "copy"
            for rank in ranks:
                send_to = by_rank[rank].get("send_to_rank")
                if not send_to:
                    continue
                denom += sum(send_to)
                remote += sum(send_to) - send_to[rank]
        if denom:
            step_rf[seq].append(remote / denom)
            step_rf_counts[seq][0] += remote
            step_rf_counts[seq][1] += denom

    if not step_il:
        return None
    all_steps = sorted(step_il)
    stop = len(all_steps) - trim_tail if trim_tail else len(all_steps)
    kept_steps = all_steps[trim_head:stop]
    if not kept_steps:
        raise ValueError(
            f"Trimming head={trim_head}, tail={trim_tail} removes all "
            f"{len(all_steps)} usable steps from {sidecar_dir}"
        )
    iagg_series = sorted(
        sum(step_il[step]) / len(step_il[step]) for step in kept_steps
    )
    mv_series = sorted(
        sum(step_mv[step]) / len(step_mv[step]) for step in kept_steps
    )
    rf_series = sorted(
        sum(step_rf[step]) / len(step_rf[step])
        for step in kept_steps
        if step_rf[step]
    )
    rf_remote = sum(step_rf_counts[step][0] for step in kept_steps)
    rf_total = sum(step_rf_counts[step][1] for step in kept_steps)
    return {
        "steps": len(iagg_series),
        "untrimmed_steps": len(all_steps),
        "iagg_p50": quantile(iagg_series, 0.50),
        "iagg_p95": quantile(iagg_series, 0.95),
        "mv_p50": quantile(mv_series, 0.50),
        "rf_kind": rf_kind or "n/a",
        "rf_weighted": rf_remote / rf_total if rf_total else float("nan"),
        "rf_p50": quantile(rf_series, 0.50),
        "rf_p95": quantile(rf_series, 0.95),
    }


def batch_of(config_dir: Path) -> int:
    name = config_dir.name
    match = re.search(r"bs(\d+)", name)
    if match:
        return int(match.group(1))
    if "small" in name:
        return 32
    if "humaneval" in name and "large" in name:
        return 256
    return 512


def average_direction_results(results: list[dict]) -> dict:
    """Average scalar summaries after requiring matching coverage/kinds."""
    for field in ("steps", "untrimmed_steps", "rf_kind"):
        values = {result[field] for result in results}
        if len(values) != 1:
            raise ValueError(
                f"Cannot average directions with different {field}: {values}"
            )
    averaged = {
        field: results[0][field] for field in ("steps", "untrimmed_steps", "rf_kind")
    }
    for field in (
        "iagg_p50",
        "iagg_p95",
        "mv_p50",
        "rf_weighted",
        "rf_p50",
        "rf_p95",
    ):
        averaged[field] = sum(float(result[field]) for result in results) / len(
            results
        )
    return averaged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_dirs", nargs="+")
    parser.add_argument(
        "--direction", choices=("fwd", "rev", "avg"), default="fwd"
    )
    parser.add_argument("--trim-head", type=int, default=0)
    parser.add_argument("--trim-tail", type=int, default=0)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    if args.trim_head < 0 or args.trim_tail < 0:
        parser.error("--trim-head and --trim-tail must be non-negative")

    suffixes = {
        "fwd": ("",),
        "rev": ("_r",),
        "avg": ("", "_r"),
    }[args.direction]
    rows = []
    header = (
        f"{'config':<44}{'run':<9}{'n':>5}{'Iagg p50':>10}"
        f"{'Iagg p95':>10}{'MV p50':>8}{'RF wtd':>9}{'RF p50':>8}"
        f"{'RF p95':>8}{'RF kind':>12}"
    )
    print(header)
    for spec in args.config_dirs:
        config_dir = Path(spec).resolve()
        for run, stage_base in (
            ("baseline", "replay_base"),
            ("laser", "replay_laser"),
        ):
            direction_results = []
            for suffix in suffixes:
                sidecar = config_dir / f"{stage_base}{suffix}" / "ht_sidecar"
                if not sidecar.is_dir():
                    direction_results = []
                    break
                result = analyze_sidecar(
                    sidecar,
                    batch_of(config_dir),
                    trim_head=args.trim_head,
                    trim_tail=args.trim_tail,
                )
                if result is None:
                    direction_results = []
                    break
                direction_results.append(result)
            if not direction_results:
                print(f"{config_dir.name:<44}{run:<9}  (no usable rows)")
                continue
            result = (
                average_direction_results(direction_results)
                if len(direction_results) > 1
                else direction_results[0]
            )
            print(
                f"{config_dir.name:<44}{run:<9}{result['steps']:>5}"
                f"{result['iagg_p50']:>10.3f}{result['iagg_p95']:>10.3f}"
                f"{result['mv_p50']:>8.3f}{result['rf_weighted']:>9.3f}"
                f"{result['rf_p50']:>8.3f}{result['rf_p95']:>8.3f}"
                f"{result['rf_kind']:>12}"
            )
            rows.append(
                {
                    "config": config_dir.name,
                    "run": run,
                    "direction": args.direction,
                    **result,
                }
            )
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv_module.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
