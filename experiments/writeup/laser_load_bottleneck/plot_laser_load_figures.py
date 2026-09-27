#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Figures for the LASER-Load bottleneck breakdown, beside this script.

House paper-figure style: one SQUARE 6x6 panel per file (PLOT_FIGSIZE) with the
legend written to its OWN pdf, as plot_throughput.py does. Times New Roman,
Okabe-Ito, PDF+PNG at 300 dpi, no top/right spines.

  fig1a-d_ledger_*      §2 -- exact per-step ledger: fixed tax vs batch-scaling win
  fig2a_split_volume_skew       §3 -- the comm delta split by volume and skew
  fig2b_split_dispatch_combine  §3 -- the same delta split by dispatch and combine
  fig2_split_legend             one legend serving BOTH 2a and 2b
  fig3a-d_dists_*       §4 -- per-step distributions: certain cost, uncertain gain
  fig4a-b_batch_curve_* §5 -- step time vs batch, with the serving operating points
  *_legend              the shared legend for each family

Stems carry the report's figure number, so renumbering a caption means renaming
the file and its reference in the report.

Everything is read from the CSVs beside this script; nothing is recomputed from
the profiling trees.  Refresh them with collect_bottleneck_data.py.

Run:
  .venv/bin/python experiments/writeup/laser_load_bottleneck/plot_laser_load_figures.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from experiments.utils.plot_style import (  # noqa: E402
    BASELINE_COLOR, LASER_LOAD_COLOR, LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING, LEGEND_HANDLELENGTH, LEGEND_HANDLETEXTPAD,
    MEDIUM_RCPARAMS, PLOT_FIGSIZE, create_legend_canvas, legend_layout,
    row_major_legend_items, save_legend_pdf, set_plot_style,
)

OUT = HERE / "figures"

# Okabe-Ito, as used across the existing figures.  Cost and saving are the two
# directions of the ledger, so they get one opposed pair and keep it in every
# panel.
C_COST = "#D55E00"    # vermillion -- terms pb adds
C_SAVE = "#0072B2"    # blue       -- terms pb removes
C_MINOR = "#BBBBBB"
C_RULE = "#4A4A4A"

DS_LABEL = {"gsm8k": "GSM8K", "humaneval": "HumanEval"}
ARM_LABEL = {"pb": "LASER-Load", "comm": "LASER-comm"}
CELLS = [("gsm8k", 256), ("gsm8k", 512), ("humaneval", 256), ("humaneval", 512)]
PANEL = {("gsm8k", 256): "a", ("gsm8k", 512): "b",
         ("humaneval", 256): "c", ("humaneval", 512): "d"}

# The forward capture is the reference direction everywhere, and the serving
# ladder picks it independently: the forward GSM8K replay curve predicts that
# ladder's TPOT to 1.5% mean error where the reversed one is off by 22%.  The
# single cell where the directions disagree is bpr256/GSM8K, and collect's
# base_step_wall shows the drift is in the BASELINE capture (70.75 forward vs
# 77.48 reversed) while pb's own step reproduces to 0.05 ms.
REF_DIRECTION = "forward"


def read_csv(name: str) -> list[dict]:
    path = HERE / name
    if not path.exists():
        raise SystemExit(
            f"missing {path}\nrun: .venv/bin/python "
            "experiments/writeup/laser_load_bottleneck/collect_bottleneck_data.py"
        )
    with path.open() as handle:
        return list(csv.DictReader(handle))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def style() -> None:
    # MEDIUM_RCPARAMS rather than THROUGHPUT_RCPARAMS: these panels carry
    # CATEGORICAL tick labels ("LASER-Load bpr512 HumanEval"), not the short
    # numeric ticks the throughput line plots use, so the larger step does not
    # fit a 6-inch square.  Tick size is stepped down once more per figure where
    # the strings are longest; every such override is commented at its use.
    set_plot_style(plt, sns=sns, rc_params={
        **MEDIUM_RCPARAMS,
        "savefig.dpi": 300,
        "axes.titlesize": 17,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "axes.labelsize": 18,
    })


def panel():
    """A square house-sized panel."""
    return plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{stem}.pdf + .png")


def save_legend(entries: list[tuple], stem: str) -> None:
    """Write a family's legend to its own canvas, house helpers throughout."""
    OUT.mkdir(parents=True, exist_ok=True)
    figsize, ncol, font_size = legend_layout(len(entries))
    fig, ax = create_legend_canvas(plt, font_size=font_size, figsize=figsize)
    handles = [h for h, _ in entries]
    labels = [lbl for _, lbl in entries]
    if ncol < len(entries):
        # A wrapped legend fills columns; reorder so it reads across rows.
        handles = row_major_legend_items(handles, ncol)
        labels = row_major_legend_items(labels, ncol)
    ax.legend(handles, labels, loc="center", ncol=ncol, frameon=False,
              columnspacing=LEGEND_COLUMNSPACING, handlelength=LEGEND_HANDLELENGTH,
              handletextpad=LEGEND_HANDLETEXTPAD, borderaxespad=LEGEND_BORDERAXESPAD)
    sns.despine(fig)
    save_legend_pdf(plt, OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
    print(f"wrote figures/{stem}.pdf + .png  (legend, {len(entries)} entries)")


# ----------------------------------------------------------------- figure 1

# compute, non-MoE and idle each land under 0.3 ms in every cell and are
# collapsed into one "other" bar.  Keeping them apart cost three axis ticks and
# three invisible bars; the ledger still closes because they are summed.
LEDGER_TERMS = [("d_other_moe_excl", "routing"), ("d_comm_only", "comm")]
LEDGER_OTHER = ("d_compute_active", "d_non_moe_excl", "d_gpu_idle")


def fig_step_ledger(ledger: list[dict]) -> None:
    """Waterfall from the vanilla step to the pb step, one square per cell.

    The accounting is exact -- run_profiling reports residual 0.0, and all 16
    rows close to <0.01 ms -- so the bars land on the measured pb step with
    nothing left over.  That is why this is drawn as a waterfall rather than a
    grouped bar: every millisecond of the net change is attributed.
    """
    rows = {(r["dataset"], int(r["bpr"])): r for r in ledger
            if r["arm"] == "pb" and r["direction"] == REF_DIRECTION}

    for ds, bpr in CELLS:
        r = rows[(ds, bpr)]
        base = num(r["base_step_wall_ms"])
        terms = [(lbl, num(r[key])) for key, lbl in LEDGER_TERMS]
        terms.append(("other", sum(num(r[k]) for k in LEDGER_OTHER)))
        final = base + sum(v for _, v in terms)

        fig, ax = panel()
        labels = ["vanilla"] + [t[0] for t in terms] + ["LASER-\nLoad"]
        ax.bar(0, base, color=BASELINE_COLOR, width=0.62, zorder=3)
        running = base
        for i, (lbl, val) in enumerate(terms, start=1):
            colour = C_MINOR if abs(val) < 0.3 else (C_COST if val > 0 else C_SAVE)
            ax.bar(i, val, bottom=running, color=colour, width=0.62, zorder=3)
            ax.plot([i - 0.31, i + 0.69], [running + val] * 2,
                    color=C_RULE, lw=0.8, ls=":", zorder=2)
            if abs(val) >= 0.3:
                ax.annotate(f"{val:+.2f}", (i, running + val),
                            xytext=(0, 8 if val > 0 else -20),
                            textcoords="offset points", ha="center",
                            fontsize=14, color=colour, weight="bold")
            running += val
        ax.bar(len(terms) + 1, final, color=LASER_LOAD_COLOR, width=0.62, zorder=3)
        ax.plot([-0.31, 0.31], [base] * 2, color=C_RULE, lw=0.8, ls=":", zorder=2)
        for x, v in ((0, base), (len(terms) + 1, final)):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=14, weight="bold")

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylim(0, max(base, final) * 1.24)
        ax.set_ylabel("decode step (ms)")
        pct = 100 * (final - base) / base
        ax.set_title(f"{DS_LABEL[ds]}, bpr{bpr} -- {num(r['base_tokens']):.0f} tok/rank\n"
                     f"net {final - base:+.2f} ms = {pct:+.1f}%", linespacing=1.35)
        ax.grid(axis="x", visible=False)
        save(fig, f"fig1{PANEL[(ds, bpr)]}_ledger_{ds}_bpr{bpr}")

    save_legend([
        (Patch(facecolor=BASELINE_COLOR), "vanilla step"),
        (Patch(facecolor=C_COST), "pb adds"),
        (Patch(facecolor=C_SAVE), "pb removes"),
        (Patch(facecolor=LASER_LOAD_COLOR), "LASER-Load step"),
    ], "fig1_ledger_legend")


# ----------------------------------------------------------------- figure 2

SPLIT_ORDER = [("pb", 256, "gsm8k"), ("pb", 256, "humaneval"),
               ("pb", 512, "gsm8k"), ("pb", 512, "humaneval"),
               ("comm", 256, "gsm8k"), ("comm", 256, "humaneval"),
               ("comm", 512, "gsm8k"), ("comm", 512, "humaneval")]
SPLIT_PANELS = [
    ("a", "volume vs skew", ("vol_pred_ms", "volume (bytes)"),
     ("skew_resid_ms", "skew (wait)"), "split_volume_skew", True),
    ("b", "dispatch vs combine", ("d_dispatch_ms", "dispatch"),
     ("d_combine_ms", "combine"), "split_dispatch_combine", False),
]


def fig_comm_split(split: list[dict]) -> None:
    """The comm delta, split two ways, one square per split.

    Both splits are exact partitions of the same measured d_comm -- verified to
    3 decimals across all 16 rows -- so the two panels are the same bar cut
    along different seams.  Drawn diverging from zero because comm-only's skew
    term has the opposite sign to its volume term: it buys bytes by giving
    balance back, and a stack that only grew one way would hide that.
    """
    by_key = {(r["arm"], int(r["bpr"]), r["dataset"]): r for r in split
              if r["direction"] == REF_DIRECTION}
    present = [k for k in SPLIT_ORDER if k in by_key]
    labels = [f"{ARM_LABEL[a]}\nbpr{b} {DS_LABEL[d]}" for a, b, d in present]
    y = list(range(len(present)))[::-1]

    for tag, title, (ka, la), (kb, lb), stem, wire in SPLIT_PANELS:
        fig, ax = panel()
        for yi, key in zip(y, present):
            r = by_key[key]
            a, b = num(r[ka]), num(r[kb])
            ax.barh(yi, a, color=C_SAVE, height=0.56, zorder=3,
                    edgecolor="white", linewidth=0.8)
            ax.barh(yi, b, left=a if (a < 0) == (b < 0) else 0, color=C_COST,
                    height=0.56, zorder=3, edgecolor="white", linewidth=0.8)
            # Label each stack with its own sum.  Both splits partition the same
            # measured d_comm, so summing in place keeps the agreement between
            # the panels a property of the data, not of the label.
            ax.annotate(f"{a + b:+.2f}", (min(a, a + b, 0), yi), xytext=(-7, 0),
                        textcoords="offset points", ha="right", va="center",
                        fontsize=13, color=C_RULE, weight="bold")
        ax.axvline(0, color=C_RULE, lw=1.0, zorder=4)
        ax.set_yticks(y)
        # Eight two-line categorical labels on a 6-inch square: one step below
        # the figure default, which is itself a step below MEDIUM_RCPARAMS.
        ax.set_yticklabels(labels, fontsize=12)
        ax.set_xlabel("$\\Delta$ comm time per step (ms)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo * 1.28, max(hi, 2.0) * (3.2 if wire else 1.0))
        if wire:
            # pb moves almost no bytes -- the other half of the mechanism story.
            for yi, key in zip(y, present):
                ax.annotate(f"{num(by_key[key]['d_wire_MB']):+.1f} MB", (0.995, yi),
                            xycoords=("axes fraction", "data"), ha="right",
                            va="center", fontsize=12, color=C_RULE, style="italic")
            ax.annotate("$\\Delta$ wire", (0.995, len(present) - 0.5),
                        xycoords=("axes fraction", "data"), ha="right",
                        va="center", fontsize=12, color=C_RULE, weight="bold")
        save(fig, f"fig2{tag}_{stem}")

    # ONE legend for both panels.  They share the colour pair -- blue is always
    # the first term of the panel's title and orange the second -- so a 4-entry
    # legend would show the same swatch twice.  Instead each swatch names what
    # it means in each panel, tagged with the panel letter.
    labelled = {tag: (la, lb) for tag, _, (_, la), (_, lb), _, _ in SPLIT_PANELS}
    save_legend([
        (Patch(facecolor=C_SAVE),
         f"(a) {labelled['a'][0]}  \u00b7  (b) {labelled['b'][0]}"),
        (Patch(facecolor=C_COST),
         f"(a) {labelled['a'][1]}  \u00b7  (b) {labelled['b'][1]}"),
    ], "fig2_split_legend")


# ----------------------------------------------------------------- figure 3

DIST_ROWS = [
    ("other_moe_active", "routing tax", C_COST),
    ("comm_active", "comm win", C_SAVE),
    ("wall", "net step", C_RULE),
]


def fig_step_dists(dists: list[dict]) -> None:
    """Per-step spread of the three ledger terms that matter, one square per cell.

    Figure 1 is a mean over ~2000 decode steps.  This is the same data
    unaveraged: the tax lands on every step with almost no spread, while the win
    is a distribution with a tail in which pb loses.  A near-deterministic cost
    netted against a high-variance gain is why the small-batch cells read as
    noise.
    """
    by_key = {(r["dataset"], int(r["bpr"]), r["metric"]): r for r in dists
              if r["arm"] == "pb" and r["direction"] == REF_DIRECTION}

    for ds, bpr in CELLS:
        fig, ax = panel()
        for i, (metric, label, colour) in enumerate(DIST_ROWS):
            r = by_key[(ds, bpr, metric)]
            p50, p90, p99 = num(r["p50"]), num(r["p90"]), num(r["p99"])
            mean, fneg = num(r["mean"]), num(r["frac_negative"])
            yi = len(DIST_ROWS) - 1 - i
            ax.plot([p50, p99], [yi] * 2, color=colour, lw=2.6, zorder=3,
                    alpha=0.45, solid_capstyle="round")
            ax.plot([p50, p90], [yi] * 2, color=colour, lw=8.0, zorder=4,
                    solid_capstyle="butt")
            ax.plot([mean], [yi], marker="D", color=colour, ms=9,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=7)
            share = (100 * (1 - fneg)) if metric == "other_moe_active" else 100 * fneg
            verb = "pay it" if metric == "other_moe_active" else "improve"
            ax.annotate(f"{share:.0f}% {verb}", (max(p99, mean), yi),
                        xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=13, color=colour)
            # The tax row has no visible spread -- that IS the finding -- so its
            # percentiles are written out rather than left as an invisible bar.
            if metric == "other_moe_active":
                ax.annotate(f"p50 {p50:.2f}  p90 {p90:.2f}", (p50, yi),
                            xytext=(0, -22), textcoords="offset points",
                            ha="center", fontsize=12, color=colour)
        ax.axvline(0, color=C_RULE, lw=1.0, zorder=2)
        ax.set_yticks(range(len(DIST_ROWS)))
        ax.set_yticklabels([d[1] for d in DIST_ROWS][::-1])
        ax.set_ylim(-0.85, len(DIST_ROWS) - 0.2)
        ax.set_xlim(-26, 36)
        ax.set_xlabel("$\\Delta$ per decode step (ms)")
        ax.set_title(f"{DS_LABEL[ds]}, bpr{bpr}")
        ax.grid(axis="y", visible=False)
        save(fig, f"fig3{PANEL[(ds, bpr)]}_dists_{ds}_bpr{bpr}")

    save_legend([
        (Line2D([0], [0], color=C_RULE, lw=8.0), "p50-p90"),
        (Line2D([0], [0], color=C_RULE, lw=2.6, alpha=0.45), "p90-p99"),
        (Line2D([0], [0], marker="D", color="none", markerfacecolor=C_RULE,
                markeredgecolor="white", markersize=9), "mean"),
    ], "fig3_dists_legend")


# ----------------------------------------------------------------- figure 4

def _line(p0, p1):
    slope = (p1[1] - p0[1]) / (p1[0] - p0[0])
    return lambda x: p0[1] + slope * (x - p0[0])


def fig_batch_curve(curve: list[dict], serving: list[dict]) -> None:
    """Step time vs per-rank batch, with the serving operating points on top.

    The two replay batches give each arm a step-time-vs-batch line.  The serving
    ladder's own operating points -- in-flight plateau / 8 DP ranks against
    measured TPOT -- are then dropped on unfitted.  Where they land on the
    lines, the serving win reads off directly: the VERTICAL gap between the
    lines is the kernel effect at a fixed batch, and the HORIZONTAL shift
    between the operating points is the queueing feedback pb earns by holding a
    smaller queue.

    THE FIT IS A GSM8K RESULT.  Against rungs with B<=320 the GSM8K line tracks
    the ladder to 1.5% mean error; HumanEval is off by ~21% in BOTH capture
    directions, so its panel illustrates the construction rather than evidencing
    it, and its printed split should not be quoted as measured.

    Serving here is n2x4 only -- the topology the replay was captured on.  The
    shaded span marks the two replay batches; outside it both lines are
    extrapolation, drawn dashed.
    """
    anchors = {(r["dataset"], int(r["bpr"])): r for r in curve
               if r["direction"] == REF_DIRECTION}

    for tag, ds in (("a", "gsm8k"), ("b", "humaneval")):
        a256, a512 = anchors[(ds, 256)], anchors[(ds, 512)]
        x0, x1 = num(a256["tokens_per_rank"]), num(a512["tokens_per_rank"])
        van = _line((x0, num(a256["vanilla_step_ms"])), (x1, num(a512["vanilla_step_ms"])))
        pb = _line((x0, num(a256["pb_step_ms"])), (x1, num(a512["pb_step_ms"])))

        pts = {arm: sorted(((num(r["tokens_per_rank"]), num(r["mean_tpot_ms"]))
                            for r in serving
                            if r["topo"] == "n2x4" and r["dataset"] == ds
                            and r["arm"] == arm and num(r["tokens_per_rank"])),
                           key=lambda t: t[0])
               for arm in ("vanilla", "pb")}
        xmax = max(p[0] for p in pts["vanilla"] + pts["pb"]) * 1.06

        fig, ax = panel()
        ax.axvspan(x0, x1, color=C_MINOR, alpha=0.30, zorder=0, lw=0)
        for fn, colour in ((van, BASELINE_COLOR), (pb, LASER_LOAD_COLOR)):
            ax.plot([x0, x1], [fn(x0), fn(x1)], color=colour, lw=2.4, zorder=3)
            for seg in ([0, x0], [x1, xmax]):
                ax.plot(seg, [fn(seg[0]), fn(seg[1])], color=colour, lw=1.9,
                        ls=(0, (5, 3)), zorder=3)
        for arm, colour, mk in (("vanilla", BASELINE_COLOR, "o"),
                                ("pb", LASER_LOAD_COLOR, "s")):
            ax.plot([p[0] for p in pts[arm]], [p[1] for p in pts[arm]],
                    ls="none", marker=mk, ms=9, markerfacecolor="none",
                    markeredgecolor=colour, markeredgewidth=1.9, zorder=5)

        # Decompose the second-highest rung: the top one saturates past where
        # the linear fit holds, and both arms visibly leave the lines there.
        v_use, p_use = sorted(pts["vanilla"])[-2], sorted(pts["pb"])[-2]
        bx, by = v_use[0], van(v_use[0])
        ax.annotate("", xy=(bx, pb(bx)), xytext=(bx, by),
                    arrowprops=dict(arrowstyle="->", color=C_COST, lw=2.4))
        ax.annotate("", xy=(p_use[0], pb(p_use[0])), xytext=(bx, pb(bx)),
                    arrowprops=dict(arrowstyle="->", color=C_SAVE, lw=2.4))
        k = 100 * (pb(bx) - by) / by
        q = 100 * (pb(p_use[0]) - pb(bx)) / by
        ax.annotate(f"kernel {k:+.1f}%", (bx, (by + pb(bx)) / 2), xytext=(13, 0),
                    textcoords="offset points", fontsize=13, color=C_COST,
                    weight="bold", va="center", ha="left")
        ax.annotate(f"queueing {q:+.1f}%", ((bx + p_use[0]) / 2, (pb(bx) + pb(p_use[0])) / 2),
                    xytext=(0, -46), textcoords="offset points", fontsize=13,
                    color=C_SAVE, weight="bold", ha="center", va="top")

        ax.set_xlim(0, xmax)
        ax.set_ylim(0, max(pts["vanilla"][-1][1], pts["pb"][-1][1]) * 1.12)
        ax.set_xlabel("decode tokens per rank")
        ax.set_ylabel("step time / TPOT (ms)")
        ax.set_title(f"{DS_LABEL[ds]}, n2x4")
        save(fig, f"fig4{tag}_batch_curve_{ds}")

    save_legend([
        (Line2D([0], [0], color=BASELINE_COLOR, lw=2.4), "vanilla, replay"),
        (Line2D([0], [0], color=LASER_LOAD_COLOR, lw=2.4), "LASER-Load, replay"),
        (Line2D([0], [0], color=C_RULE, lw=1.9, ls=(0, (5, 3))), "extrapolated"),
        (Line2D([0], [0], ls="none", marker="o", markerfacecolor="none",
                markeredgecolor=BASELINE_COLOR, markeredgewidth=1.9, ms=9),
         "vanilla, serving"),
        (Line2D([0], [0], ls="none", marker="s", markerfacecolor="none",
                markeredgecolor=LASER_LOAD_COLOR, markeredgewidth=1.9, ms=9),
         "LASER-Load, serving"),
    ], "fig4_batch_curve_legend")


def main() -> None:
    style()
    fig_step_ledger(read_csv("step_ledger.csv"))
    fig_comm_split(read_csv("comm_split.csv"))
    fig_step_dists(read_csv("step_dists.csv"))
    fig_batch_curve(read_csv("batch_curve.csv"), read_csv("serving_ladder.csv"))


if __name__ == "__main__":
    main()
