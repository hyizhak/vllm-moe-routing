#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render PDF-only measured routing-overhead figures for three MoE models."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_COMPONENTS = (
    THIS_DIR / "results" / "humaneval" / "overhead" / "overhead_components.csv"
)
DEFAULT_OUT = THIS_DIR / "results" / "humaneval_score_replay" / "figures"
MODEL_ORDER = ("mixtral", "deepseek", "qwen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/vllm_overhead_mpl_cache")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(THIS_DIR.parents[1]))
from experiments.utils.plot_style import (  # noqa: E402
    BASELINE_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LARGE_RCPARAMS,
    LASER_COMM_COLOR,
    LASER_LOAD_COLOR,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    LOADONLY_COLOR,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    PLOT_FIGSIZE,
    create_legend_canvas,
    save_legend_pdf,
    set_plot_style,
)

METHODS = (
    ("topk", "Top-k", BASELINE_COLOR, "o"),
    ("laser_comm", "LASER-Comm", LASER_COMM_COLOR, "^"),
    ("laser_load", "LASER-Load", LOADONLY_COLOR, "D"),
    ("laser_combined", "LASER-Combined", LASER_LOAD_COLOR, "s"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def configure_style() -> None:
    set_plot_style(plt, rc_params=LARGE_RCPARAMS)
    plt.rcParams.update(
        {
            "lines.linewidth": IAGG_LINEWIDTH,
            "lines.markersize": IAGG_MARKERSIZE,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.02,
        }
    )


def read_components(path: Path) -> dict[str, list[dict[str, float]]]:
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            baseline = float(row["baseline_fused_topk_us"])
            grouped[row["model"]].append(
                {
                    "tokens": float(row["tokens"]),
                    "topk": 0.0,
                    "laser_comm": float(row["comm_cost_route_us"]) - baseline,
                    "laser_load": float(row["pb_total_us"]),
                    "laser_combined": float(row["ours_total_us"]) - baseline,
                }
            )
    for values in grouped.values():
        values.sort(key=lambda item: item["tokens"])
    return grouped


def style_axis(axis: Any) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xticks((64, 128, 256, 512), ("64", "128", "256", "512"))
    axis.set_xlabel("Local tokens")
    axis.set_ylabel("Overhead (μs / layer)")
    axis.axhline(0.0, color="#777777", linestyle=":", linewidth=1)
    axis.grid(True, axis="y", alpha=0.25)
    axis.grid(False, axis="x")


def plot_methods(axis: Any, values: list[dict[str, float]]) -> None:
    x = [row["tokens"] for row in values]
    for method, _label, color, marker in METHODS:
        axis.plot(
            x,
            [row[method] for row in values],
            color=color,
            marker=marker,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
        )


def method_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=label,
        )
        for _method, label, color, marker in METHODS
    ]


def plot_model(
    model: str,
    values: list[dict[str, float]],
    out_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=PLOT_FIGSIZE, layout="tight")
    plot_methods(axis, values)
    style_axis(axis)
    fig.savefig(
        out_dir / f"{model}_routing_overhead.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)


def plot_overview(
    grouped: dict[str, list[dict[str, float]]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 6.0), sharey=True)
    for axis, model in zip(axes, MODEL_ORDER):
        plot_methods(axis, grouped[model])
        style_axis(axis)
        if axis is not axes[0]:
            axis.set_ylabel("")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(
        out_dir / "routing_overhead_overview.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)


def plot_legend(out_dir: Path) -> None:
    fig, axis = create_legend_canvas(plt)
    axis.legend(
        handles=method_handles(),
        loc="center",
        ncol=4,
        frameon=False,
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
    )
    save_legend_pdf(plt, out_dir / "routing_overhead_legend.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    configure_style()
    grouped = read_components(args.components)
    missing = [model for model in MODEL_ORDER if model not in grouped]
    if missing:
        raise ValueError(f"Missing overhead rows for: {', '.join(missing)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for model in MODEL_ORDER:
        plot_model(model, grouped[model], args.out_dir)
    plot_overview(grouped, args.out_dir)
    plot_legend(args.out_dir)
    print(f"Wrote PDF-only overhead figures to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
