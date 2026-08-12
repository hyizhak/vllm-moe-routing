"""Mechanism figure for the controlled router A/B profiling runs.

Reuses the paper-style horizontal stacked bars of plot_time_breakdown.py,
but with the interval-correct EXCLUSIVE wall partition from the controlled
analysis (analyze_time_breakdown.py --paired): per decode step,

    comm_only + comm_compute_overlap + compute_only
    + other_moe_excl (routing/glue) + non_moe_excl + gpu_idle  =  step wall

so segments never double count and the two LASER mechanisms are visible in
one figure: the GPU-idle segment collapsing at small batch (host-side
routing implementation) and the comm-only segment shrinking at large batch
(wire-volume reduction).

Each --run-dir is one controlled experiment (a run_profiling.py m-dir or a
run_controlled_ab.py run dir); it contributes two bars, baseline (A) and
LASER (B), from analysis/summary.json. Bars are annotated with the
unhidden-comm share of the step.

Example:
    python plot_profiling_breakdown.py \
        --run-dir \
        "deepseek bs32=full-results/profiling/deepseek-gsm8k-small-m22" \
        --run-dir \
        "deepseek bs512=full-results/profiling/deepseek-gsm8k-large-m22" \
        --name mechanism_deepseek_gsm8k
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt
import seaborn as sns
from utils.plot_style import (
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    MEDIUM_RCPARAMS,
    create_legend_canvas,
    save_legend_pdf,
    set_plot_style,
)

PLOT_DIR = "plots"

# Exclusive wall partition, stacked left to right. Comm family in blues
# (hidden comm hatched), expert compute warm, routing/glue green, non-MoE
# neutral, idle deliberately "empty" (white with gray hatch).
SEGMENT_SPECS = [
    {
        "key": "comm_only",
        "label": "Comm (exposed)",
        "color": "#0072B2",
        "hatch": None,
        "text": "white",
    },
    {
        "key": "comm_compute_overlap",
        "label": "Comm (hidden by compute)",
        "color": "#56B4E9",
        "hatch": "//",
        "text": "black",
    },
    {
        "key": "compute_only",
        "label": "Expert compute",
        "color": "#E69F00",
        "hatch": None,
        "text": "black",
    },
    {
        "key": "other_moe_excl",
        "label": "Routing + MoE glue",
        "color": "#009E73",
        "hatch": None,
        "text": "black",
    },
    {
        "key": "non_moe_excl",
        "label": "Non-MoE",
        "color": "#999999",
        "hatch": None,
        "text": "black",
    },
    {
        "key": "gpu_idle",
        "label": "GPU idle",
        "color": "#FFFFFF",
        "hatch": "xx",
        "text": "black",
    },
]


def decode_partition(summary: dict, run_label: str) -> dict | None:
    """Pooled per-step exclusive partition for one run ('A' or 'B')."""
    totals: dict[str, float] = {spec["key"]: 0.0 for spec in SEGMENT_SPECS}
    wall = 0.0
    steps = 0
    for tag, classes in summary["ranks"].items():
        if not tag.startswith(run_label + "/"):
            continue
        decode = classes.get("decode")
        if not decode:
            continue
        steps += decode["steps"]
        wall += decode["step_wall_ms"]
        totals["comm_only"] += decode["comm_only_ms"]
        totals["comm_compute_overlap"] += decode["comm_compute_overlap_ms"]
        totals["compute_only"] += decode["compute_only_ms"]
        idle = decode["gpu_idle_ms"]
        totals["gpu_idle"] += idle
        if "other_moe_excl_ms" in decode:
            totals["other_moe_excl"] += decode["other_moe_excl_ms"]
            totals["non_moe_excl"] += decode["non_moe_excl_ms"]
        else:
            # Older summaries: fold routing/glue and non-MoE into one
            # remainder so the partition still sums to the wall.
            remainder = decode["step_wall_ms"] - (
                decode["comm_only_ms"]
                + decode["comm_compute_overlap_ms"]
                + decode["compute_only_ms"]
                + idle
            )
            totals["other_moe_excl"] += max(remainder, 0.0)
    if steps == 0:
        return None
    per_step = {key: value / steps for key, value in totals.items()}
    per_step["_wall"] = wall / steps
    per_step["_steps"] = steps
    return per_step


def load_run_dir(run_dir: str) -> list[tuple[str, dict]]:
    with open(
        os.path.join(run_dir, "analysis", "summary.json"), encoding="utf-8"
    ) as handle:
        summary = json.load(handle)
    bars = []
    for run_label, name in (("A", "Baseline"), ("B", "LASER")):
        partition = decode_partition(summary, run_label)
        if partition is not None:
            bars.append((name, partition))
    return bars


def plot(
    groups: list[tuple[str, list[tuple[str, dict]]]], outdir: str, name: str
) -> None:
    bars = [
        (f"{group_label}\n{bar_name}", partition)
        for group_label, group_bars in groups
        for bar_name, partition in group_bars
    ]
    if not bars:
        raise SystemExit("No decode summaries found in the given run dirs.")

    set_plot_style(plt, sns=sns, rc_params=MEDIUM_RCPARAMS)
    height = max(1.05 * len(bars) + 1.0, 2.6)
    fig, ax = plt.subplots(1, 1, figsize=(8.5, height), layout="tight")

    y_positions = range(len(bars) - 1, -1, -1)
    max_total = max(p["_wall"] for _, p in bars)
    for y, (bar_label, partition) in zip(y_positions, bars):
        left = 0.0
        for spec in SEGMENT_SPECS:
            width = partition[spec["key"]]
            ax.barh(
                y,
                width,
                left=left,
                height=0.62,
                color=spec["color"],
                hatch=spec["hatch"],
                edgecolor="white",
                linewidth=1.0,
            )
            if width > 0.085 * max_total:
                ax.text(
                    left + width / 2,
                    y,
                    f"{width:.1f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=spec["text"],
                )
            left += width
        comm_share = partition["comm_only"] / partition["_wall"]
        ax.text(
            left + 0.015 * max_total,
            y,
            f"{partition['_wall']:.1f} ms; comm {comm_share:.0%}",
            ha="left",
            va="center",
            fontsize=12,
            color="dimgray",
        )

    ax.set_yticks(list(y_positions))
    ax.set_yticklabels([label for label, _ in bars])
    ax.set_xlabel("Mean decode step time (ms), exclusive partition")
    ax.set_xlim(0, max_total * 1.30)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)

    os.makedirs(outdir, exist_ok=True)
    pdf_path = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}")

    legend_fig, legend_ax = create_legend_canvas(plt)
    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=spec["color"],
            hatch=spec["hatch"],
            edgecolor="white",
            linewidth=1.0,
        )
        for spec in SEGMENT_SPECS
    ]
    legend_ax.legend(
        handles,
        [spec["label"] for spec in SEGMENT_SPECS],
        loc="center",
        ncol=3,
        columnspacing=LEGEND_COLUMNSPACING,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
    )
    legend_path = os.path.join(outdir, f"{name}_legend.pdf")
    save_legend_pdf(plt, legend_path)
    plt.close(legend_fig)
    print(f"Saved legend: {legend_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        required=True,
        metavar="[LABEL=]DIR",
        help="Controlled run dir containing analysis/summary.json "
        "(repeatable; each contributes a Baseline and a LASER bar).",
    )
    parser.add_argument("--outdir", default=PLOT_DIR)
    parser.add_argument("--name", default="profiling_mechanism")
    args = parser.parse_args()

    groups = []
    for item in args.run_dir:
        label, sep, run_dir = item.partition("=")
        if not sep:
            label, run_dir = os.path.basename(item.rstrip("/")), item
        groups.append((label, load_run_dir(run_dir)))
    plot(groups, args.outdir, args.name)


if __name__ == "__main__":
    main()
