#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate rank imbalance I_agg versus EP degree: top-k against LASER load.

One square, caption-free figure per model (grouped bars, TopK vs LASER-Load
at each EP degree), reading results/applicability_ranks_2to16_serving/
samples.csv, written by

  sweep_applicability.py --axis ranks --ranks 2 4 8 16 --arms topk pb-only \
      --rows 512 --launch-set decode-steps --physical-sources 2 \
      --sources contiguous --trace-dir score_traces/humaneval-bs256

which reproduces the profiling-ll-pb-ep8sim serving cells at every virtual
rank count. The traces replay the ep8sim workload itself: the sha256-verified
prompt shards of both DP ranks (score_traces/ep8sim_prompts.json, 512
humaneval prompts), greedy, ignore_eos, 256 new tokens — so each layer
carries ~251 synchronized 512-row decode steps. Every step is routed
individually as two contiguous 256-token physical launches (DP2) whose
post-balance capacity is charged against the virtual rank count, with
t_fix = 0.3, epsilon_high = 1, C = 32, m_choices = 22, capacity factor 1.0 —
the recorded config of those runs. Assignments come from the production
`laser_routing` op (the ground truth for pb-only; see
results/kernel_validation/REPORT.md). I_agg is `rank_imbalance` = max rank
load / mean rank load per step and layer — the serving `il_rank8`
construction folded at the swept rank count — aggregated exactly as the
serving plots are: per-step mean over layers, then the p50 over steps
(`rank_imbalance_p50`; the token-weighted mean is also in the CSV).

Run:
  .venv/bin/python experiments/scalability_simulation/plot_iagg_vs_ranks.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.utils.plot_style import MEDIUM_RCPARAMS, set_plot_style  # noqa: E402

CSV = HERE / "results" / "applicability_ranks_2to16_serving" / "samples.csv"
OUT = HERE / "results" / "applicability_ranks_2to16_serving"

# House hues (Okabe-Ito, matching the applicability figure set): light gray
# for the top-k baseline fill, load-family green for LASER load.
C_TOPK = "#BBBBBB"
C_LOAD = "#009E73"
C_RULE = "#4A4A4A"

# Mixtral stops at 8 ranks: with 8 routed experts, wider EP leaves ranks
# without an expert to own.
MODEL_RANKS = {
    "deepseek": (2, 4, 8, 16),
    "qwen": (2, 4, 8, 16),
    "mixtral": (2, 4, 8),
}


def load_series() -> dict[tuple[str, str], dict[int, float]]:
    if not CSV.exists():
        raise SystemExit(
            f"missing {CSV}\nrun: .venv/bin/python "
            "experiments/scalability_simulation/sweep_applicability.py "
            "--axis rows --ranks 2 4 8 16 --tokens-per-rank 128 "
            f"--launch-set decode --out-dir {CSV.parent}"
        )
    series: dict[tuple[str, str], dict[int, float]] = {}
    with CSV.open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["placement"] != "linear":
                continue
            if r["arm"] == "topk" or (
                r["arm"] == "pb-only" and r["capacity_factor"] == "1.0"
            ):
                series.setdefault((r["model"], r["arm"]), {})[int(r["ranks"])] = (
                    float(r.get("rank_imbalance_p50") or r["rank_imbalance"])
                )
    return series


def main() -> None:
    set_plot_style(plt, rc_params={
        **MEDIUM_RCPARAMS,
        "savefig.dpi": 300,
        "legend.fontsize": 13,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "axes.labelsize": 15,
    })
    series = load_series()
    for model, ranks in MODEL_RANKS.items():
        if (model, "topk") not in series:
            continue
        topk = [series[(model, "topk")][r] for r in ranks]
        pb = [series[(model, "pb-only")][r] for r in ranks]
        fig, ax = plt.subplots(figsize=(5.4, 5.4), layout="constrained")
        xs = range(len(ranks))
        width = 0.36
        bars_topk = ax.bar([x - width / 2 - 0.02 for x in xs], topk, width,
                           color=C_TOPK, label="TopK")
        bars_pb = ax.bar([x + width / 2 + 0.02 for x in xs], pb, width,
                         color=C_LOAD, label="LASER-Load")
        for bars in (bars_topk, bars_pb):
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=10.5,
                         color=C_RULE)
        ax.axhline(1.0, color=C_RULE, linestyle=":", linewidth=1.2)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([str(r) for r in ranks])
        ax.set_xlabel("EP ranks")
        ax.set_ylabel("$I_\\mathrm{agg}$ (max / mean rank load)")
        ax.set_ylim(0.5, 2.0)
        ax.legend(loc="upper left", frameon=False)
        OUT.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"iagg_vs_ep_ranks_{model}.{ext}",
                        bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {OUT}/iagg_vs_ep_ranks_{model}.pdf + .png")


if __name__ == "__main__":
    main()
