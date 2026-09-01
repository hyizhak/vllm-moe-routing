#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Assemble comm_tail_report.md's data into this directory.

The report keeps its own copies of the summaries behind its tables and figures,
so it can be read, re-plotted or handed on without the `results/` trees it was
produced from (which are gitignored). Everything here is a copy or a filter of
a committed script's output -- nothing is computed for the first time.

  pool_stats.csv         Table 2, Figure 1   scalability_simulation/pool_stats_all_layers.py
  topology_scaling.csv   Table 4, Figures 2-3 scalability_simulation/compare_comm_tail.py
  node_size_scaling.csv  Table 3             scalability_simulation/sweep_hier_locality_scaling.py
  routing_cost.csv       Table 6             kernel_optimization/bench_{shipped_arms,pool_rules}.py

Two more are written by the tools that own them, not by this script:

  accuracy_arms.csv      Table 5   lm-eval/pool_rule_verdict.py --csv <here>/accuracy_arms.csv
  ab_decode_medians.csv  Table 7   kernel_optimization/report_controlled_ab.py ... --csv <here>/ab_decode_medians.csv

Usage:
  .venv/bin/python experiments/writeup/comm_tail/collect_report_data.py
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SIM = REPO / "experiments" / "scalability_simulation" / "results"
# The routing-cost benchmarks live under kernel_optimization and write their
# results there, not next to the simulations. Reading them from the simulation
# tree silently served a stale copy: after the 164-prompt recapture the benches
# wrote fresh CSVs here while the copy under SIM stayed a month old.
COST = REPO / "experiments" / "kernel_optimization" / "results" / "pool_rule_overhead"

# Copied verbatim: (source, destination name)
COPIES = (
    (SIM / "pool_stats_all_layers" / "pool_stats.csv", "pool_stats.csv"),
    (SIM / "comm_tail_vs_comm" / "comm_tail_vs_comm.csv", "topology_scaling.csv"),
    (SIM / "hier_locality_scaling" / "hier_scaling.csv", "node_size_scaling.csv"),
)

# Table 6 quotes the 4096-token measurements. The overhead sweep carries several
# batch sizes and diagnostic arms, so filter to the arms the report names and
# carry the pool rule with each row, since the same label at M=22 and M=32 is a
# different configuration.
COST_ARMS = {
    "control t_fix=0.30": "comm-only (served)",
    "freeze4 + strat, t_fix=0.05": "comm-tail",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE)
    return parser.parse_args()


def routing_cost_rows() -> list[dict]:
    """Table 6: top-k and the comm arms at 4096 tokens, by m_choices."""
    rows: list[dict] = []

    shipped = COST / "shipped_arms_safe_final.csv"
    if shipped.exists():
        for r in csv.DictReader(shipped.open()):
            if r["arm"] == "topk" and int(r["tokens"]) == 4096:
                rows.append({
                    "model": r["model"], "arm": "top-k, no LASER",
                    "m_choices": "", "t_fix": "", "freeze_top_slots": "",
                    "stratified": "", "tokens": r["tokens"],
                    "microseconds": round(float(r["microseconds"]), 1),
                })

    path = COST / "pool_rule_overhead.csv"
    if path.exists():
        for r in csv.DictReader(path.open()):
            if int(r["tokens"]) != 4096 or r["arm"] not in COST_ARMS:
                continue
            rows.append({
                "model": r["model"], "arm": COST_ARMS[r["arm"]],
                "m_choices": r["m_choices"], "t_fix": r["t_fix"],
                "freeze_top_slots": r["freeze_top_slots"],
                "stratified": r["stratified"], "tokens": r["tokens"],
                "microseconds": round(float(r["microseconds"]), 1),
            })
    return sorted(rows, key=lambda r: (r["model"], r["arm"], str(r["m_choices"])))


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    missing = []

    for src, name in COPIES:
        if not src.exists():
            missing.append(f"{name}: {src}")
            continue
        shutil.copyfile(src, args.out_dir / name)
        print(f"copied {name}")

    rows = routing_cost_rows()
    if rows:
        with (args.out_dir / "routing_cost.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote routing_cost.csv ({len(rows)} rows)")
    else:
        missing.append("routing_cost.csv: no 4096-token rows found")

    for name, how in (
        ("accuracy_arms.csv",
         "lm-eval/pool_rule_verdict.py --csv experiments/writeup/comm_tail/accuracy_arms.csv"),
        ("ab_decode_medians.csv",
         "experiments/kernel_optimization/report_controlled_ab.py "
         "experiments/full-results/ab-commtail-ll --csv "
         "experiments/writeup/comm_tail/ab_decode_medians.csv"),
    ):
        if not (args.out_dir / name).exists():
            missing.append(f"{name}: run {how}")

    if missing:
        print("\nmissing:", file=sys.stderr)
        for item in missing:
            print(f"  {item}", file=sys.stderr)
        raise SystemExit(1)
    print("\nreport data complete")


if __name__ == "__main__":
    main()
