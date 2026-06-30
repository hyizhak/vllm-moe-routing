#!/usr/bin/env python3
"""Plot selected load-only LASER deltas from benchmark JSON outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import seaborn as sns

from utils.plot_style import (
    BASE_RCPARAMS,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    set_plot_style,
)


DEFAULT_RESULT_ROOT = Path("experiments/new-results/load-only-selected-final-20260618")
DEFAULT_FIGURE_DIR = DEFAULT_RESULT_ROOT / "figures"

SPECS = {
    "mixtral": {
        "label": "Mixtral",
        "vanilla_baseline": "mixtral-dpep2-deepep-ht-load-c256-paper-results",
        "eps0_baseline": (
            "mixtral-laser-6-3-dpep2-deepep-ht-load-c256-paper-eps0-topk-results"
        ),
        "laser": "mixtral-laser-6-3-dpep2-deepep-ht-load-c256-paper-results",
        "arrival_rates": [2, 4, 6, 8, 10],
    },
    "deepseek": {
        "label": "DeepSeek",
        "vanilla_baseline": "deepseek-dpep2-deepep-ht-load-c1024-paper-results",
        "eps0_baseline": (
            "deepseek-laser-12-8-dpep2-deepep-ht-load-c1024-paper-eps0-topk-results"
        ),
        "laser": "deepseek-laser-12-8-dpep2-deepep-ht-load-c1024-paper-results",
        "arrival_rates": [2, 4, 8, 12, 16, 20, 24],
    },
    "qwen": {
        "label": "Qwen",
        "vanilla_baseline": "qwen-dpep2-deepep-ht-load-c256-paper-results",
        "eps0_baseline": (
            "qwen-laser-16-9-dpep2-deepep-ht-load-c256-paper-eps0-topk-results"
        ),
        "laser": "qwen-laser-16-9-dpep2-deepep-ht-load-c256-paper-results",
        "arrival_rates": [2, 4, 6, 8, 10],
    },
}

BASELINES = {
    "vanilla": {
        "spec_key": "vanilla_baseline",
        "filename": "load_only_delta_summary",
    },
    "eps0": {
        "spec_key": "eps0_baseline",
        "filename": "load_only_eps0_baseline_delta_summary",
    },
}

METRICS = {
    "request_throughput": "request_throughput",
    "output_throughput": "output_throughput",
    "total_token_throughput": "total_token_throughput",
    "ttft": "mean_ttft_ms",
    "tpot": "mean_tpot_ms",
    "e2e": "mean_e2el_ms",
    "p99_e2e": "p99_e2el_ms",
}


def pct_change(laser: float, baseline: float) -> float:
    return 100.0 * (laser - baseline) / baseline


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def result_path(result_root: Path, run_dir: str, arrival_rate: int) -> Path:
    return (
        result_root
        / run_dir
        / f"bench_io0x256_mc512_np512_ar{arrival_rate}.0_openai_gsm8k.json"
    )


def collect_rows(result_root: Path, baseline: str) -> list[dict[str, Any]]:
    baseline_spec = BASELINES[baseline]
    rows: list[dict[str, Any]] = []
    for model, spec in SPECS.items():
        for arrival_rate in spec["arrival_rates"]:
            baseline_record = load_json(
                result_path(
                    result_root,
                    spec[baseline_spec["spec_key"]],
                    arrival_rate,
                )
            )
            laser = load_json(result_path(result_root, spec["laser"], arrival_rate))
            row: dict[str, Any] = {
                "model": model,
                "model_label": spec["label"],
                "baseline": baseline,
                "arrival_rate": arrival_rate,
            }
            for short_name, key in METRICS.items():
                row[f"baseline_{short_name}"] = baseline_record[key]
                row[f"laser_{short_name}"] = laser[key]
                row[f"{short_name}_delta_pct"] = pct_change(
                    laser[key],
                    baseline_record[key],
                )
            rows.append(row)
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_rows(rows: list[dict[str, Any]], path: Path) -> None:
    rc_params = dict(BASE_RCPARAMS)
    rc_params.update({
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "axes.labelsize": 20,
        "legend.fontsize": 16,
    })
    set_plot_style(plt, sns=sns, rc_params=rc_params)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="tight")
    colors = {
        "mixtral": "#1f77b4",
        "deepseek": "#d62728",
        "qwen": "#2ca02c",
    }
    markers = {
        "mixtral": "o",
        "deepseek": "s",
        "qwen": "^",
    }
    panels = [
        ("total_token_throughput_delta_pct", "Total token throughput change (%)"),
        ("tpot_delta_pct", "Mean TPOT change (%)"),
    ]

    for ax, (metric, ylabel) in zip(axes, panels):
        ax.axhline(0, color="0.25", linewidth=1.0, linestyle="--", zorder=0)
        for model, spec in SPECS.items():
            model_rows = [row for row in rows if row["model"] == model]
            ax.plot(
                [row["arrival_rate"] for row in model_rows],
                [row[metric] for row in model_rows],
                label=spec["label"],
                color=colors[model],
                marker=markers[model],
                markersize=IAGG_MARKERSIZE,
                linewidth=IAGG_LINEWIDTH,
                markeredgewidth=MARKER_EDGEWIDTH,
                markeredgecolor=MARKER_EDGECOLOR,
            )
        ax.set_xlabel("Request rate (req/s)")
        ax.set_ylabel(ylabel)

    axes[0].legend(loc="best")
    sns.despine(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument(
        "--baseline",
        choices=[*BASELINES, "all"],
        default="vanilla",
        help="Baseline to compare against. Use eps0 for matched LASER-load TOPK.",
    )
    args = parser.parse_args()

    baselines = (
        BASELINES
        if args.baseline == "all"
        else {args.baseline: BASELINES[args.baseline]}
    )
    for baseline in baselines:
        rows = collect_rows(args.result_root, baseline)
        stem = BASELINES[baseline]["filename"]
        csv_path = args.outdir / f"{stem}.csv"
        pdf_path = args.outdir / f"{stem}.pdf"
        write_csv(rows, csv_path)
        plot_rows(rows, pdf_path)
        print(f"Saved: {csv_path}")
        print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
