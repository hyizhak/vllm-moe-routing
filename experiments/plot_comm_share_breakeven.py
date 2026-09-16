#!/usr/bin/env python3
"""E3 figure: step-time reduction vs baseline exposed-comm share.

One panel. Points are load-sufficient (>= 128 seqs/rank), drift-gated comm
cells from writeup/applicability/proxy_table.csv; marker shape encodes the
hardware/backend regime. Deltas are plotted as positive reductions. The
shaded band marks the unlocalized break-even interval: the lowest measured
winning share (0.162) down to the report-cited ~0.08 regression point
(comm_tail_report.md §6.2), which contributes the single sub-0.15 datum and
is drawn as an open marker at its midpoint magnitude.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.plot_style import (
    LARGE_RCPARAMS,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    PLOT_FIGSIZE,
    set_plot_style,
)

HERE = Path(__file__).resolve().parent
TABLE = HERE / "writeup" / "applicability" / "proxy_table.csv"
OUTDIR = HERE / "writeup" / "applicability" / "figures"

REGIME_MARKERS = {
    "blackwell-2gpu": ("o", "Blackwell 2-GPU DeepEP-HT"),
    "h200-2x4-dp8": ("s", "H200 2x4 DeepEP-LL dp8"),
}
# comm_tail_report.md §6.2: 2-rank H200 under CUDA graphs, comm share ~8% of
# a ~55 ms step; both accuracy-preserving comm arms pay +2.5..+5.8% step.
CITED_LOSS_POINT = (0.08, -(2.5 + 5.8) / 2)

MIN_LOAD = 128


def main() -> None:
    set_plot_style(plt, rc_params=LARGE_RCPARAMS)
    fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

    pts_by_regime: dict[str, list[tuple[float, float]]] = {}
    with TABLE.open() as fh:
        for row in csv.DictReader(fh):
            if row["family"] != "comm" or row["gates_ok"] != "True":
                continue
            try:
                load = int(row["load_level"])
                share = float(row["comm_share_base"])
                pct = float(row["d_wall_pct"])
            except (TypeError, ValueError):
                continue
            if load < MIN_LOAD:
                continue
            pts_by_regime.setdefault(row["hardware"], []).append((share, -pct))

    for regime, (marker, label) in REGIME_MARKERS.items():
        pts = pts_by_regime.get(regime, [])
        if not pts:
            continue
        ax.scatter(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker=marker,
            s=90,
            label=label,
            edgecolors=MARKER_EDGECOLOR,
            linewidths=MARKER_EDGEWIDTH,
            zorder=3,
        )

    ax.scatter(
        [CITED_LOSS_POINT[0]],
        [CITED_LOSS_POINT[1]],
        marker="D",
        s=90,
        facecolors="none",
        edgecolors=MARKER_EDGECOLOR,
        linewidths=MARKER_EDGEWIDTH,
        label="H200 CUDA-graphs (report-cited)",
        zorder=3,
    )

    ax.axhline(0.0, linewidth=1.0, color="0.4", zorder=1)
    ax.axvspan(0.08, 0.162, alpha=0.15, color="0.3", zorder=0)
    ax.set_xlabel("Baseline exposed-comm share")
    ax.set_ylabel("Step-time reduction (%)")
    ax.set_xlim(0.0, 0.8)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUTDIR / f"e3_comm_share_breakeven.{ext}", dpi=200)
    print(f"wrote {OUTDIR}/e3_comm_share_breakeven.[pdf,png]")

    handles, labels = ax.get_legend_handles_labels()
    legend_fig = plt.figure(figsize=(13.3, 1.0))
    legend_fig.legend(handles, labels, loc="center", ncol=len(labels), frameon=False)
    legend_fig.savefig(OUTDIR / "e3_comm_share_breakeven_legend.pdf")
    print(f"wrote {OUTDIR}/e3_comm_share_breakeven_legend.pdf")


if __name__ == "__main__":
    main()
