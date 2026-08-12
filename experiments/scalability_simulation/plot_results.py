#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render publication-ready figures from the scalability result CSVs."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = THIS_DIR / "results" / "humaneval"

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vllm_scalability_mpl_cache")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(THIS_DIR.parents[1]))
from experiments.utils.plot_style import (  # noqa: E402
    BASELINE_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LASER_COMM_COLOR,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    set_plot_style,
)

MODEL_ORDER = ("mixtral", "deepseek", "qwen")
MODEL_LABELS = {
    "mixtral": "Mixtral 8×7B",
    "deepseek": "DeepSeek-MoE 16B",
    "qwen": "Qwen3-30B-A3B",
}
MODEL_COLORS = {
    "mixtral": "#1F77B4",
    "deepseek": "#FF7F0E",
    "qwen": "#2CA02C",
}
TOPK_COLOR = BASELINE_COLOR
OURS_COLOR = LASER_COMM_COLOR
GPU_COUNTS = (2, 4, 8, 16, 32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def configure_style() -> None:
    set_plot_style(
        plt,
        rc_params={
            "font.size": 13,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        },
    )
    plt.rcParams.update(
        {
            "lines.linewidth": IAGG_LINEWIDTH,
            "lines.markersize": IAGG_MARKERSIZE,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.02,
        }
    )


def style_axis(axis, *, xlabel: bool = True) -> None:
    axis.set_xscale("log", base=2)
    axis.set_xlim(1.75, 36.5)
    axis.set_xticks(GPU_COUNTS)
    axis.set_xticklabels([str(value) for value in GPU_COUNTS])
    if xlabel:
        axis.set_xlabel("Expert-parallel GPUs")
    axis.grid(True)
    axis.set_axisbelow(True)


def save_figure(fig, out_dir: Path, stem: str, dpi: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(
        out_dir / f"{stem}.png",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def indexed_summary(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        typed: dict[str, Any] = dict(row)
        typed["gpus"] = int(row["gpus"])
        for key, value in row.items():
            if key not in {"model", "method", "gpus", "samples"}:
                typed[key] = float(value)
        grouped[(row["model"], row["method"])].append(typed)
    for values in grouped.values():
        values.sort(key=lambda item: item["gpus"])
    return grouped


def plot_scalability(results: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(results / "scalability_summary.csv")
    grouped = indexed_summary(rows)
    metrics = (
        ("rank_imbalance", "Dispatch imbalance\n(max / mean)"),
        ("remote_fraction", "Remote assignment\nfraction"),
        ("token_fanout", "Destination ranks\nper token"),
    )
    methods = (
        ("topk", "Top-k", TOPK_COLOR, "o"),
        ("comm_cost_post_balance", "Comm-cost + post-balance", OURS_COLOR, "s"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13.3, 9.0), sharex=True)

    for row_index, model in enumerate(MODEL_ORDER):
        for col_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index, col_index]
            for method, _label, color, marker in methods:
                selected = grouped[(model, method)]
                x = [item["gpus"] for item in selected]
                middle = [item[f"{metric}_p50"] for item in selected]
                low = [item[f"{metric}_p05"] for item in selected]
                high = [item[f"{metric}_p95"] for item in selected]
                axis.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
                axis.plot(
                    x,
                    middle,
                    color=color,
                    marker=marker,
                    linewidth=IAGG_LINEWIDTH,
                    markersize=IAGG_MARKERSIZE,
                    markeredgecolor=MARKER_EDGECOLOR,
                    markeredgewidth=MARKER_EDGEWIDTH,
                )
            style_axis(axis, xlabel=row_index == len(MODEL_ORDER) - 1)
            if row_index == 0:
                axis.set_title(ylabel.replace("\n", " "), fontweight="semibold")
            if col_index == 0:
                axis.text(
                    -0.31,
                    0.5,
                    MODEL_LABELS[model],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=16,
                    fontweight="bold",
                )
            if metric == "rank_imbalance":
                axis.axhline(1.0, color="#AAAAAA", linestyle=":", linewidth=1.0)
            if model == "mixtral" and row_index == 0:
                axis.axvspan(8.01, 36.5, color="#BDBDBD", alpha=0.10, zorder=0)
                if col_index == 2:
                    axis.text(
                        15.5,
                        0.97,
                        "replicated experts",
                        transform=axis.get_xaxis_transform(),
                        color="#666666",
                        fontsize=11,
                        ha="center",
                        va="top",
                    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=label,
        )
        for _method, label, color, marker in methods
    ]
    legend_handles.append(
        Patch(facecolor="#9E9E9E", alpha=0.18, label="HumanEval launch p05–p95")
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.55, 1.015),
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
    )
    fig.suptitle(
        "Trace-calibrated MoE routing scalability",
        x=0.55,
        y=1.055,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.55,
        -0.015,
        "2 GPUs are trace-calibrated; 4–32 GPUs are projections. "
        "Mixtral uses replicated experts beyond 8 GPUs.",
        ha="center",
        va="top",
        fontsize=12,
        color="#555555",
    )
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.96), h_pad=1.0, w_pad=1.0)
    save_figure(fig, out_dir, "scalability_overview", dpi)


def plot_mitigation(results: Path, out_dir: Path, dpi: int) -> None:
    rows = read_csv(results / "mitigation_summary.csv")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        typed: dict[str, Any] = {"gpus": int(row["gpus"])}
        typed.update(
            {
                key: float(value)
                for key, value in row.items()
                if key not in {"model", "gpus"}
            }
        )
        grouped[row["model"]].append(typed)
    for values in grouped.values():
        values.sort(key=lambda item: item["gpus"])

    metrics = (
        (
            "imbalance_excess_mitigation_pct",
            "Excess imbalance improvement\nvs. Top-k (%)",
        ),
        ("remote_reduction_pct", "Remote-traffic improvement\nvs. Top-k (%)"),
        ("fanout_reduction_pct", "Token fan-out improvement\nvs. Top-k (%)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.4))
    for axis, (metric, title) in zip(axes, metrics):
        for model in MODEL_ORDER:
            selected = grouped[model]
            x = [item["gpus"] for item in selected]
            middle = [item[f"{metric}_p50"] for item in selected]
            low = [item[f"{metric}_p05"] for item in selected]
            high = [item[f"{metric}_p95"] for item in selected]
            color = MODEL_COLORS[model]
            axis.fill_between(x, low, high, color=color, alpha=0.10, linewidth=0)
            axis.plot(
                x,
                middle,
                color=color,
                marker="o",
                linewidth=IAGG_LINEWIDTH,
                markersize=IAGG_MARKERSIZE,
                markeredgecolor=MARKER_EDGECOLOR,
                markeredgewidth=MARKER_EDGEWIDTH,
                label=MODEL_LABELS[model],
            )
        style_axis(axis)
        axis.axhline(0.0, color="#555555", linestyle="--", linewidth=1.0)
        axis.set_title(title, fontweight="semibold")
        if metric == "imbalance_excess_mitigation_pct":
            axis.set_ylim(-235, 115)
        elif metric == "remote_reduction_pct":
            axis.set_ylim(-13, 13)
        else:
            axis.set_ylim(-3.2, 1.8)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model],
            marker="o",
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=MODEL_LABELS[model],
        )
        for model in MODEL_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
    )
    fig.suptitle(
        "What the combined method mitigates—and what it trades away",
        y=1.13,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.035,
        "Signed change relative to Top-k: positive = improvement; negative = "
        "regression. Bands are HumanEval launch p05–p95, not confidence "
        "intervals; extreme imbalance tails occur when Top-k is already near 1.0.",
        ha="center",
        fontsize=11,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94), w_pad=1.0)
    save_figure(fig, out_dir, "mitigation_tradeoffs", dpi)


def plot_overhead(results: Path, out_dir: Path, dpi: int) -> None:
    components = read_csv(results / "overhead" / "overhead_components.csv")
    scale = read_csv(results / "overhead" / "overhead_scale.csv")
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in components:
        by_model[row["model"]].append(
            {
                "tokens": int(row["tokens"]),
                "baseline_us": float(row["baseline_fused_topk_us"]),
                "ours_us": float(row["ours_total_us"]),
                "incremental_us": float(row["incremental_us_per_moe_layer"]),
            }
        )
    for values in by_model.values():
        values.sort(key=lambda item: item["tokens"])

    scale_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scale:
        scale_by_model[row["model"]].append(
            {
                "gpus": int(row["gpus"]),
                "critical_ms": float(row["incremental_critical_path_ms"]),
                "gpu_ms": float(row["incremental_cluster_gpu_ms"]),
                "shape": int(row["measured_token_shape"]),
            }
        )
    for values in scale_by_model.values():
        values.sort(key=lambda item: item["gpus"])

    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.5))

    axis = axes[0]
    for model in MODEL_ORDER:
        values = by_model[model]
        axis.plot(
            [item["tokens"] for item in values],
            [item["incremental_us"] for item in values],
            color=MODEL_COLORS[model],
            marker="o",
            linewidth=IAGG_LINEWIDTH,
            markersize=IAGG_MARKERSIZE,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
            label=MODEL_LABELS[model],
        )
    axis.set_xscale("log", base=2)
    axis.set_xticks((64, 128, 256, 512))
    axis.set_xticklabels(("64", "128", "256", "512"))
    axis.set_xlabel("Local tokens per routing launch")
    axis.set_ylabel("Incremental latency (μs / MoE layer)")
    axis.set_title("Measured active-path overhead", fontweight="semibold")
    axis.grid(True)
    axis.set_axisbelow(True)

    axis = axes[1]
    bar_x = list(range(len(MODEL_ORDER)))
    critical = [scale_by_model[model][0]["critical_ms"] for model in MODEL_ORDER]
    bars = axis.bar(
        bar_x,
        critical,
        color=[MODEL_COLORS[model] for model in MODEL_ORDER],
        width=0.62,
    )
    axis.set_xticks(bar_x)
    axis.set_xticklabels(["Mixtral", "DeepSeek", "Qwen"])
    axis.set_ylabel("Incremental routing critical path (ms)")
    axis.set_title("One full forward at trace median", fontweight="semibold")
    axis.grid(True, axis="y")
    axis.set_axisbelow(True)
    for bar, value, model in zip(bars, critical, MODEL_ORDER):
        shape = scale_by_model[model][0]["shape"]
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.06,
            f"{value:.2f} ms\n({shape} tok)",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    axis.set_ylim(0, max(critical) * 1.28)

    axis = axes[2]
    for model in MODEL_ORDER:
        values = scale_by_model[model]
        axis.plot(
            [item["gpus"] for item in values],
            [item["gpu_ms"] for item in values],
            color=MODEL_COLORS[model],
            marker="o",
            linewidth=IAGG_LINEWIDTH,
            markersize=IAGG_MARKERSIZE,
            markeredgecolor=MARKER_EDGECOLOR,
            markeredgewidth=MARKER_EDGEWIDTH,
        )
    style_axis(axis)
    axis.set_yscale("log", base=2)
    axis.set_ylabel("Incremental cluster GPU-time (GPU-ms)")
    axis.set_title("Launch-scale accounting", fontweight="semibold")

    fig.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
    )
    fig.suptitle(
        "Routing-kernel overhead and launch scaling",
        y=1.13,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.04,
        "CUDA-event medians on one idle RTX PRO 6000 Blackwell. "
        "Post-balance forces the active/skewed path; cluster scaling is accounting, "
        "not a 32-GPU timing run.",
        ha="center",
        fontsize=11,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.94), w_pad=1.2)
    save_figure(fig, out_dir, "routing_overhead", dpi)


def main() -> None:
    args = parse_args()
    configure_style()
    out_dir = args.out_dir or args.results / "figures"
    plot_scalability(args.results, out_dir, args.dpi)
    plot_mitigation(args.results, out_dir, args.dpi)
    plot_overhead(args.results, out_dir, args.dpi)
    print(f"Wrote 3 PDF/PNG figure pairs to {out_dir}")


if __name__ == "__main__":
    main()
