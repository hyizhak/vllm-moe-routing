#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render per-model LASER figures from the router-score replay."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = THIS_DIR / "results" / "humaneval_score_replay"
MODEL_ORDER = ("mixtral", "deepseek", "qwen")
MODEL_GPU_COUNTS = {
    "mixtral": (2, 4, 8),
    "deepseek": (2, 4, 8, 16, 32),
    "qwen": (2, 4, 8, 16, 32),
}

os.environ.setdefault("MPLCONFIGDIR", "/tmp/vllm_score_replay_mpl_cache")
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
    ("topk_post_balance", "LASER-Load", LOADONLY_COLOR, "D"),
    (
        "laser_comm_post_balance",
        "LASER-Combined",
        LASER_LOAD_COLOR,
        "s",
    ),
)
DELTA_METHODS = METHODS[1:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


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


def style_axis(axis: Any, model: str) -> None:
    gpu_counts = MODEL_GPU_COUNTS[model]
    axis.set_xscale("log", base=2)
    axis.set_xlim(1.75, 9.0 if model == "mixtral" else 36.5)
    axis.set_xticks(gpu_counts, [str(value) for value in gpu_counts])
    axis.set_xlabel("Number of GPUs")
    axis.grid(True, axis="y", alpha=0.25)
    axis.grid(False, axis="x")


def save_figure(fig: Any, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{stem}.pdf",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    plt.close(fig)


def index_rows(
    rows: list[dict[str, str]],
) -> dict[tuple[str, int, str], list[dict[str, Any]]]:
    grouped: dict[
        tuple[str, int, str],
        list[dict[str, Any]],
    ] = defaultdict(list)
    for row in rows:
        m_choices = int(row.get("m_choices", 0))
        typed: dict[str, Any] = {
            "gpus": int(row["gpus"]),
            "max_candidates": int(row.get("max_candidates", 0)),
            "m_choices": m_choices,
        }
        typed.update(
            {
                key: float(value)
                for key, value in row.items()
                if key
                not in {
                    "model",
                    "max_candidates",
                    "m_choices",
                    "gpus",
                    "method",
                }
            }
        )
        grouped[(row["model"], m_choices, row["method"])].append(typed)
    for values in grouped.values():
        values.sort(key=lambda item: item["gpus"])
    return grouped


def model_rows(
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]],
    model: str,
    method: str,
) -> list[dict[str, Any]]:
    allowed = set(MODEL_GPU_COUNTS[model])
    m_choices = max(
        m_value
        for grouped_model, m_value, grouped_method in grouped
        if grouped_model == model and grouped_method == method
    )
    return [
        row for row in grouped[(model, m_choices, method)] if row["gpus"] in allowed
    ]


def absolute_metric_value(row: dict[str, Any], metric: str, statistic: str) -> float:
    value = float(row[f"{metric}_{statistic}"])
    if metric == "global_imbalance":
        return value - 1.0
    return value


def method_handles(
    methods: tuple[tuple[str, str, str, str], ...],
) -> list[Line2D]:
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
        for _method, label, color, marker in methods
    ]


def plot_model_metrics(
    model: str,
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    metrics = (
        ("global_imbalance", "max_violation", "Max violation"),
        ("remote_fraction", "remote_fraction", "Remote fraction"),
        ("token_fanout", "token_fanout", "Rank fan-out"),
    )
    for metric, stem, ylabel in metrics:
        fig, axis = plt.subplots(figsize=PLOT_FIGSIZE, layout="tight")
        for method, _label, color, marker in METHODS:
            selected = model_rows(grouped, model, method)
            x = [item["gpus"] for item in selected]
            mean = [
                absolute_metric_value(item, metric, "token_weighted_mean")
                for item in selected
            ]
            low = [absolute_metric_value(item, metric, "p05") for item in selected]
            high = [absolute_metric_value(item, metric, "p95") for item in selected]
            axis.fill_between(x, low, high, color=color, alpha=0.075, linewidth=0)
            axis.plot(
                x,
                mean,
                color=color,
                marker=marker,
                markeredgecolor=MARKER_EDGECOLOR,
                markeredgewidth=MARKER_EDGEWIDTH,
            )
        style_axis(axis, model)
        axis.set_ylabel(ylabel)
        if metric == "global_imbalance":
            axis.axhline(0.0, color="#777777", linestyle=":", linewidth=1)
        save_figure(fig, out_dir, f"{model}_score_replay_{stem}")


def plot_model_overview(
    model: str,
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    metrics = (
        ("global_imbalance", "Max violation"),
        ("remote_fraction", "Remote fraction"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.0))
    for axis, (metric, title) in zip(axes, metrics):
        for method, _label, color, marker in METHODS:
            selected = model_rows(grouped, model, method)
            x = [item["gpus"] for item in selected]
            mean = [
                absolute_metric_value(item, metric, "token_weighted_mean")
                for item in selected
            ]
            low = [absolute_metric_value(item, metric, "p05") for item in selected]
            high = [absolute_metric_value(item, metric, "p95") for item in selected]
            axis.fill_between(x, low, high, color=color, alpha=0.075, linewidth=0)
            axis.plot(
                x,
                mean,
                color=color,
                marker=marker,
                markeredgecolor=MARKER_EDGECOLOR,
                markeredgewidth=MARKER_EDGEWIDTH,
            )
        style_axis(axis, model)
        axis.set_ylabel(title)
        if metric == "global_imbalance":
            axis.axhline(0.0, color="#777777", linestyle=":", linewidth=1)
    fig.tight_layout(w_pad=1.3)
    save_figure(fig, out_dir, f"{model}_score_replay_overview")


def plot_model_delta_metrics(
    model: str,
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    metrics = (
        (
            "global_imbalance_topk_minus_method",
            "max_violation",
            r"$\Delta$ MV",
        ),
        (
            "remote_fraction_topk_minus_method",
            "remote_fraction",
            r"$\Delta$ Remote fraction",
        ),
        ("token_fanout_topk_minus_method", "token_fanout", "Δ rank fan-out"),
    )
    for metric, stem, ylabel in metrics:
        fig, axis = plt.subplots(figsize=PLOT_FIGSIZE, layout="tight")
        for method, _label, color, marker in DELTA_METHODS:
            selected = model_rows(grouped, model, method)
            axis.plot(
                [item["gpus"] for item in selected],
                [item[metric] for item in selected],
                color=color,
                marker=marker,
                markeredgecolor=MARKER_EDGECOLOR,
                markeredgewidth=MARKER_EDGEWIDTH,
            )
        axis.axhline(0.0, color="#555555", linestyle="--", linewidth=1)
        style_axis(axis, model)
        axis.set_ylabel(ylabel)
        save_figure(fig, out_dir, f"{model}_score_replay_{stem}_delta")


def plot_model_delta_overview(
    model: str,
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]],
    out_dir: Path,
) -> None:
    metrics = (
        ("global_imbalance_topk_minus_method", r"$\Delta$ MV"),
        ("remote_fraction_topk_minus_method", r"$\Delta$ Remote fraction"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.0))
    for axis, (metric, title) in zip(axes, metrics):
        for method, _label, color, marker in DELTA_METHODS:
            selected = model_rows(grouped, model, method)
            axis.plot(
                [item["gpus"] for item in selected],
                [item[metric] for item in selected],
                color=color,
                marker=marker,
                markeredgecolor=MARKER_EDGECOLOR,
                markeredgewidth=MARKER_EDGEWIDTH,
            )
        axis.axhline(0.0, color="#555555", linestyle="--", linewidth=1)
        style_axis(axis, model)
        axis.set_ylabel(title)
    fig.tight_layout(w_pad=1.3)
    save_figure(fig, out_dir, f"{model}_score_replay_delta_overview")


def plot_legend(out_dir: Path) -> None:
    fig, axis = create_legend_canvas(plt)
    handles: list[Any] = method_handles(METHODS)
    handles.append(Patch(facecolor="#777777", alpha=0.12, label="Launch p05–p95"))
    axis.legend(
        handles=handles,
        loc="center",
        ncol=5,
        frameon=False,
        columnspacing=LEGEND_COLUMNSPACING,
        handlelength=LEGEND_HANDLELENGTH,
        handletextpad=LEGEND_HANDLETEXTPAD,
    )
    save_legend_pdf(plt, out_dir / "score_replay_legend.pdf")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.results / "figures"
    configure_style()
    summary = index_rows(read_csv(args.results / "summary.csv"))
    comparisons = index_rows(read_csv(args.results / "comparisons.csv"))
    for model in MODEL_ORDER:
        plot_model_metrics(model, summary, out_dir)
        plot_model_overview(model, summary, out_dir)
        plot_model_delta_metrics(model, comparisons, out_dir)
        plot_model_delta_overview(model, comparisons, out_dir)
    plot_legend(out_dir)
    print(f"Wrote PDF-only score-replay figures to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
