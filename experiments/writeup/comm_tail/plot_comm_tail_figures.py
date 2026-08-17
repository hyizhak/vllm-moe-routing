#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Figures for comm_tail_report.md, beside this script.

Follows the house plot style (Times New Roman, Okabe-Ito palette, PDF+PNG at
300 dpi, no top/right spines) used by plot_paper_breakdown.py.

  fig1_pool_ceiling      §3.1 — cut versus same-node candidates in the pool
  fig2_scaling_cut       §4   — inter-node cut vs node count, both arms
  fig3_remote_traffic    §4   — total off-rank fraction vs nodes, deepseek
  fig4a_frontier_deepseek §5  — worst-task drop vs cut, and the 0.03 bar
  fig4b_frontier_qwen     §5  — same, qwen
  fig5_routing_cost      §6.1 — routing-op cost by arm

Stems carry the report's figure number, so renumbering a caption means renaming
the file and its reference in the report.

Run:
  .venv/bin/python experiments/writeup/comm_tail/plot_comm_tail_figures.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from experiments.utils.plot_style import MEDIUM_RCPARAMS, set_plot_style  # noqa: E402

OUT = HERE / "figures"

# Okabe-Ito, as used across the existing figures.
C_TOPK = "#BBBBBB"
C_COMM = "#E69F00"
C_TAIL = "#0072B2"
C_ACCEPT = "#009E73"
C_REJECT = "#D55E00"
C_RULE = "#4A4A4A"

MODEL_LABEL = {"deepseek": "deepseek-moe-16b", "qwen": "Qwen3-30B-A3B"}
TOP_K = {"deepseek": 6, "qwen": 8}

# All series come from the CSVs beside this script, written by
# collect_report_data.py (see the report's §8). Nothing is duplicated here.
TOPK_INTER = {"deepseek": 0.876, "qwen": 0.873}
COST_ORDER = (("top-k, no LASER", ""), ("comm-only (served)", "22"),
              ("comm-tail", "22"), ("comm-tail", "32"))
COST_LABEL = {("top-k, no LASER", ""): "top-k",
              ("comm-only (served)", "22"): "comm",
              ("comm-tail", "22"): "comm-tail\nM=22",
              ("comm-tail", "32"): "comm-tail\nM=32"}


def read_csv(name: str) -> list[dict]:
    path = HERE / name
    if not path.exists():
        raise SystemExit(
            f"missing {path}\nrun: .venv/bin/python "
            "experiments/writeup/comm_tail/collect_report_data.py"
        )
    with path.open() as handle:
        return list(csv.DictReader(handle))


def load_pool_stats() -> dict[str, list[tuple]]:
    """(t_fix, qualified, pool after C, same-node in M, cut %) per model."""
    out: dict[str, list[tuple]] = {}
    for r in read_csv("pool_stats.csv"):
        out.setdefault(r["model"], []).append((
            float(r["t_fix"]), float(r["qualified"]), float(r["pool"]),
            float(r["same_node_in_m"]), float(r["cut_pct"]),
        ))
    return out


def load_frontier() -> dict[str, list[tuple]]:
    """(label, cut %, worst-task drop, accepted) per model, M=22 arms only.

    M=32 arms move m_choices rather than freeze depth or t_fix, so they are not
    on the same axis as the rest of the frontier and are left out.
    """
    out: dict[str, list[tuple]] = {}
    for r in read_csv("accuracy_arms.csv"):
        arm = r["arm"]
        if arm.endswith("-m32"):
            continue
        if arm == "control-tfix0p3":
            label = "t_fix 0.3"
        else:
            frz, tfix, *_ = arm.split("-")
            label = f"{frz} · {float(tfix.replace('tfix', '').replace('p', '.')):.2f}"
        out.setdefault(r["model"], []).append((
            label, float(r["inter_node_cut_pct"]), float(r["worst_task_drop"]),
            r["verdict"] != "REJECT",
        ))
    return out


def load_cost() -> dict[str, dict[tuple, float]]:
    out: dict[str, dict[tuple, float]] = {}
    for r in read_csv("routing_cost.csv"):
        out.setdefault(r["model"], {})[(r["arm"], r["m_choices"])] = (
            float(r["microseconds"]))
    return out


# Hand-placed so the frontier labels do not overlap each other or the bar.
LABEL_OFFSET = {
    ("deepseek", "frz3 · 0.15"): (-66, -3),
    ("deepseek", "frz4 · 0.05"): (10, 2),
    ("deepseek", "frz3 · 0.10"): (7, 7),
    ("deepseek", "frz4 · 0.02"): (10, -13),
    ("deepseek", "frz4 · 0.10"): (9, -15),
    ("qwen", "frz6 · 0.10"): (-26, 11),
    ("qwen", "frz6 · 0.05"): (-32, -18),
    ("qwen", "frz6 · 0.02"): (10, -13),
    ("qwen", "frz4 · 0.15"): (-58, -6),
    ("qwen", "frz5 · 0.05"): (11, 2),
}
BAR_COLOR = [C_TOPK, C_COMM, C_TAIL, C_TAIL]
BAR_HATCH = ["", "", "", "//"]


def style() -> None:
    set_plot_style(plt, rc_params={
        **MEDIUM_RCPARAMS,
        "savefig.dpi": 300,
        "axes.titlesize": 20,
        "legend.fontsize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
        "axes.labelsize": 17,
    })


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT.relative_to(HERE)}/{stem}.pdf + .png")


def load_topology() -> dict:
    return {(r["model"], int(r["nodes"]), r["arm"]): r
            for r in read_csv("topology_scaling.csv")}


def fig_inter_node_cut(topo: dict) -> None:
    """Inter-node traffic cut versus node count, both models, both arms."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    nodes = [1, 2, 4, 8]

    # Label the lines directly: a four-entry legend inside these axes lands on
    # the data whichever corner it is placed in.
    # Offsets follow the vertical order of the line ends, or the two comm
    # labels (5.8% and 4.1% at 8 nodes) land on top of each other.
    ends = {("deepseek", "comm-tail"): (6, 6), ("qwen", "comm-tail"): (6, -4),
            ("deepseek", "comm"): (6, 9), ("qwen", "comm"): (6, -12)}
    for model, marker, dash in (("deepseek", "o", "-"), ("qwen", "s", "--")):
        for arm, colour in (("comm", C_COMM), ("comm-tail", C_TAIL)):
            xs, ys = [], []
            for n in nodes[1:]:  # 1 node has no inter-node traffic
                base = float(topo[(model, n, "topk")]["inter_node"])
                cur = float(topo[(model, n, arm)]["inter_node"])
                xs.append(n)
                ys.append((base - cur) / base * 100)
            ax.plot(xs, ys, marker=marker, color=colour, linewidth=2.2,
                    markersize=8, markeredgecolor="white", linestyle=dash)
            ax.annotate(f"{'comm-tail' if arm == 'comm-tail' else 'comm'}"
                        f" · {'ds' if model == 'deepseek' else 'qwen'}",
                        (xs[-1], ys[-1]), color=colour, fontsize=12.5,
                        textcoords="offset points", xytext=ends[(model, arm)],
                        ha="left", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes[1:])
    ax.set_xticklabels([str(n) for n in nodes[1:]])
    ax.set_xlim(1.8, 17)
    ax.set_xlabel("Nodes (4 GPUs each)")
    ax.set_ylabel("Inter-node traffic cut (%)")
    ax.set_ylim(0, 38)
    save(fig, "fig2_scaling_cut")


def fig_remote_traffic(topo: dict) -> None:
    """Total off-rank assignment fraction by node count, deepseek."""
    fig, ax = plt.subplots(figsize=(6.6, 4.6), layout="constrained")
    nodes = [1, 2, 4, 8]
    width = 0.26
    for i, (arm, colour, label) in enumerate(
            (("topk", C_TOPK, "top-k"), ("comm", C_COMM, "LASER comm"),
             ("comm-tail", C_TAIL, "LASER comm-tail"))):
        xs = [j + (i - 1) * width for j in range(len(nodes))]
        ys = [float(topo[("deepseek", n, arm)]["remote"]) for n in nodes]
        ax.bar(xs, ys, width, color=colour, edgecolor="white", label=label)
    ax.set_xticks(range(len(nodes)))
    ax.set_xticklabels([f"{n}" for n in nodes])
    ax.set_xlabel("Nodes (4 GPUs each)")
    ax.set_ylabel("Remote assignment fraction, deepseek")
    # Headroom for a single legend row: the bars run the full height of the
    # axes, so any in-plot legend sits on top of data.
    ax.set_ylim(0, 1.17)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper center", ncol=3, fontsize=12.5, frameon=False,
              columnspacing=1.1, handlelength=1.4, handletextpad=0.5)
    save(fig, "fig3_remote_traffic")


def fig_pool_ceiling(sweep: dict) -> None:
    """The pool is the ceiling: cut versus same-node candidates available.

    x is the number of same-node candidates that survive the C-to-M cut, i.e.
    what the selector can actually choose from. Over all layers this saturates
    near 2.7 on both models -- well short of top_k -- because max_candidates=32
    caps the pool long before t_fix stops binding.
    """
    fig, ax = plt.subplots(figsize=(7.6, 5.0), layout="constrained")
    for model, colour, marker in (("deepseek", C_TAIL, "o"),
                                  ("qwen", C_COMM, "s")):
        rows = sweep[model]
        xs = [r[3] for r in rows]
        ys = [r[4] for r in rows]
        ax.plot(xs, ys, marker=marker, color=colour, linewidth=2.2,
                markersize=8, markeredgecolor="white",
                label=f"{MODEL_LABEL[model]} (top-{TOP_K[model]})")
        ends = [(" t_fix 0.3 (served)", 0, (8, -4))]
        if model == "qwen":
            # deepseek's endpoint carries the saturation callout instead.
            ends.append((" t_fix 0", len(rows) - 1, (6, 2)))
        for label, idx, off in ends:
            ax.annotate(label, (xs[idx], ys[idx]),
                        textcoords="offset points", xytext=off,
                        fontsize=12, color=colour)
        # Where the pool would have to reach for locality to fill every slot.
        ax.axvline(TOP_K[model], color=colour, linestyle=":", linewidth=1.4,
                   alpha=0.65)
        ax.annotate(f"top-{TOP_K[model]} slots needed", (TOP_K[model], 1.2),
                    rotation=90, fontsize=11, color=colour,
                    textcoords="offset points", xytext=(4, 0), va="bottom")
    ax.annotate("pool saturates here:\nmax_candidates = 32 caps it",
                (2.74, 38.0), textcoords="offset points", xytext=(14, -18),
                fontsize=11.5, color=C_RULE,
                arrowprops=dict(arrowstyle="->", color=C_RULE, linewidth=1.2))
    ax.set_xlim(0, 9)
    ax.set_ylim(0, 44)
    ax.set_xlabel("Same-node candidates the selector can pick from")
    ax.set_ylabel("Inter-node traffic cut (%)")
    ax.legend(loc="upper left", fontsize=13)
    save(fig, "fig1_pool_ceiling")


def fig_frontier(frontier: dict, model: str, stem: str) -> None:
    """Accuracy/traffic frontier against the acceptance bar, one model.

    Panels are separate files: the model is named in the report caption, so
    nothing sits above the axes.
    """
    fig, ax = plt.subplots(figsize=(6.6, 4.8), layout="constrained")
    for label, cut, drop, ok in frontier[model]:
        ax.scatter(cut, drop * 100,
                   s=132 if ok else 118,
                   color=C_ACCEPT if ok else C_REJECT,
                   marker="o" if ok else "X",
                   edgecolor="white", zorder=3)
        ax.annotate(label, (cut, drop * 100), fontsize=11,
                    textcoords="offset points",
                    xytext=LABEL_OFFSET.get((model, label), (8, 5)),
                    color=C_RULE)
    ax.axhline(3.0, color=C_RULE, linestyle=(0, (4, 2)), linewidth=1.5)
    ax.annotate("acceptance bar (0.03 absolute)", (1.5, 3.2),
                fontsize=12, color=C_RULE)
    ax.set_xlabel("Inter-node traffic cut at 8 nodes (%)")
    ax.set_ylabel("Worst-task drop (pp)")
    ax.set_xlim(0, 42)
    ax.set_ylim(0, 7.0)
    # Both panels stand alone now, so both carry the marker key.
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_ACCEPT,
               markeredgecolor="white", markersize=11, label="accepted"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor=C_REJECT,
               markeredgecolor="white", markersize=11, label="rejected"),
    ], loc="upper left", fontsize=13)
    save(fig, stem)


def fig_cost(cost: dict) -> None:
    """Routing-op cost by arm."""
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    labels = [COST_LABEL[key] for key in COST_ORDER]
    width = 0.38
    for i, model in enumerate(("deepseek", "qwen")):
        xs = [j + (i - 0.5) * width for j in range(len(labels))]
        ys = [cost[model][key] for key in COST_ORDER]
        bars = ax.bar(xs, ys, width,
                      color=[BAR_COLOR[k] for k in range(len(labels))],
                      hatch=[BAR_HATCH[k] for k in range(len(labels))],
                      edgecolor="white",
                      alpha=1.0 if model == "deepseek" else 0.62)
        for bar, value in zip(bars, ys):
            ax.annotate(f"{value:.0f}", (bar.get_x() + bar.get_width() / 2, value),
                        ha="center", va="bottom", fontsize=11.5, color=C_RULE,
                        textcoords="offset points", xytext=(0, 2))
    served = cost["deepseek"][("comm-only (served)", "22")]
    ax.axhline(served, color=C_COMM, linestyle=(0, (4, 2)), linewidth=1.5)
    ax.annotate("served comm baseline (58 µs)", (0.28, served + 5.6),
                fontsize=12, color=C_COMM, ha="left")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Routing op (µs / 4096 tokens)")
    ax.set_ylim(0, 84)
    ax.legend(handles=[
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_RULE,
               markeredgecolor="white", markersize=12, label="deepseek (solid)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_RULE,
               alpha=0.62, markeredgecolor="white", markersize=12,
               label="qwen (faded)"),
    ], loc="upper left", fontsize=13)
    save(fig, "fig5_routing_cost")


def main() -> None:
    style()
    topo = load_topology()
    fig_pool_ceiling(load_pool_stats())
    fig_inter_node_cut(topo)
    fig_remote_traffic(topo)
    frontier = load_frontier()
    fig_frontier(frontier, "deepseek", "fig4a_frontier_deepseek")
    fig_frontier(frontier, "qwen", "fig4b_frontier_qwen")
    fig_cost(load_cost())


if __name__ == "__main__":
    main()
