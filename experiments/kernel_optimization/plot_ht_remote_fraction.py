#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Plot DeepEP high-throughput latency vs routed remote fraction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from experiments.utils.plot_style import MEDIUM_RCPARAMS, set_plot_style
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from experiments.utils.plot_style import MEDIUM_RCPARAMS, set_plot_style


REPO_ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = REPO_ROOT / "experiments/kernel_optimization/notes"
DEFAULT_FULL_DIR = NOTES_DIR / "ht_remote_fraction_fine_stable"
DEFAULT_DISPATCH_DIR = NOTES_DIR / "ht_remote_fraction_fine_stable_dispatch_only"
DEFAULT_OUTDIR = NOTES_DIR / "plots"


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("cannot compute percentile of an empty list")
    ordered = sorted(values)
    idx = (len(ordered) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - idx) + ordered[hi] * (idx - lo)


def critical_path_samples(rank_results: list[dict[str, Any]]) -> list[float]:
    """Return per-sample latency as the max across ranks."""
    rank_samples = [
        rank_result["dispatch_combine"]["samples_ms"]
        for rank_result in rank_results
        if rank_result is not None
    ]
    if not rank_samples:
        return []
    sample_count = min(len(samples) for samples in rank_samples)
    return [
        max(samples[index] for samples in rank_samples)
        for index in range(sample_count)
    ]


def load_profile_dir(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config: dict[str, Any] | None = None
    grouped: dict[float, dict[str, Any]] = {}

    for json_path in sorted(path.glob("seed_*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if config is None:
            config = data["config"]

        for key, rank_results in data["results"].items():
            requested = float(key)
            actual_values = [
                float(rank_result["actual_remote_fraction"])
                for rank_result in rank_results
                if rank_result is not None
            ]
            samples = critical_path_samples(rank_results)
            if not samples:
                continue

            bucket = grouped.setdefault(
                requested,
                {
                    "requested_remote_fraction": requested,
                    "actual_remote_fraction": [],
                    "samples_ms": [],
                    "seed_median_ms": [],
                },
            )
            bucket["actual_remote_fraction"].extend(actual_values)
            bucket["samples_ms"].extend(samples)
            bucket["seed_median_ms"].append(statistics.median(samples))

    if config is None:
        raise FileNotFoundError(f"no seed_*.json files found in {path}")

    rows = []
    for requested in sorted(grouped):
        bucket = grouped[requested]
        samples = bucket["samples_ms"]
        rows.append(
            {
                "requested_remote_fraction": requested,
                "actual_remote_fraction": statistics.mean(
                    bucket["actual_remote_fraction"]
                ),
                "median_ms": statistics.median(samples),
                "mean_ms": statistics.mean(samples),
                "p10_ms": percentile(samples, 0.10),
                "p90_ms": percentile(samples, 0.90),
                "min_ms": min(samples),
                "max_ms": max(samples),
                "sample_count": len(samples),
                "seed_median_ms": bucket["seed_median_ms"],
            }
        )

    return config, rows


def write_csv(path: Path, series: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "metric",
        "requested_remote_fraction",
        "actual_remote_fraction",
        "median_ms",
        "mean_ms",
        "p10_ms",
        "p90_ms",
        "min_ms",
        "max_ms",
        "sample_count",
        "seed_median_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for metric, rows in series.items():
            for row in rows:
                out = dict(row)
                out["metric"] = metric
                out["seed_median_ms"] = ";".join(
                    f"{value:.6f}" for value in row["seed_median_ms"]
                )
                writer.writerow(out)


def format_percent(value: float) -> str:
    return f"{100.0 * value:.0f}%"


def plot_latency(
    outdir: Path,
    full_rows: list[dict[str, Any]],
    dispatch_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    set_plot_style(
        plt,
        rc_params={
            **MEDIUM_RCPARAMS,
            "axes.labelsize": 22,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 14,
        },
    )

    outdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharex=True)
    plot_specs = [
        (
            axes[0],
            "Dispatch + Combine",
            full_rows,
            "#2C7FB8",
            (0.44, 1.30),
        ),
        (
            axes[1],
            "Dispatch Only",
            dispatch_rows,
            "#D95F02",
            (0.16, 0.64),
        ),
    ]

    for ax, title, rows, color, ylim in plot_specs:
        x = [row["actual_remote_fraction"] for row in rows]
        y = [row["median_ms"] for row in rows]
        lo = [row["p10_ms"] for row in rows]
        hi = [row["p90_ms"] for row in rows]

        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(
            x,
            y,
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=5,
            label="median; band = p10-p90",
        )
        for point_x, row in zip(x, rows):
            seed_values = row["seed_median_ms"]
            if len(seed_values) == 1:
                offsets = [0.0]
            else:
                start = -0.003
                step = 0.006 / (len(seed_values) - 1)
                offsets = [start + step * i for i in range(len(seed_values))]
            ax.scatter(
                [point_x + offset for offset in offsets],
                seed_values,
                color=color,
                edgecolor="white",
                linewidth=0.4,
                s=18,
                alpha=0.72,
                zorder=3,
                label="per-seed median" if point_x == x[0] else None,
            )

        ax.set_title(title, fontsize=18)
        ax.set_xlabel("Remote assignment fraction")
        ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_xticks(x)
        ax.set_xticklabels([format_percent(value) for value in x], rotation=30)
        ax.legend(loc="upper right")

    axes[0].set_ylabel("Latency (ms per call)")
    top_k = config.get("top_k")
    hidden = config.get("hidden_size")
    tokens = config.get("num_tokens")
    fig.suptitle(
        f"DeepEP HT remote-fraction profile "
        f"({tokens} tokens, hidden {hidden}, top-k {top_k}, DP/EP 2)",
        fontsize=18,
        y=1.02,
    )
    fig.tight_layout()

    for suffix in ("pdf", "svg", "png"):
        fig.savefig(outdir / f"deepep_ht_remote_fraction_latency.{suffix}",
                    bbox_inches="tight")
    plt.close(fig)


def plot_remote_token_saturation(
    outdir: Path,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    top_k = int(config["top_k"])
    x = [row["actual_remote_fraction"] for row in rows]
    remote_token_fraction = [1.0 - (1.0 - value) ** top_k for value in x]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.plot(
        x,
        remote_token_fraction,
        color="#4D4D4D",
        linewidth=2.0,
        marker="s",
        markersize=5,
    )
    ax.set_xlabel("Remote assignment fraction")
    ax.set_ylabel("Remote-token fraction")
    ax.set_xticks(x)
    ax.set_xticklabels([format_percent(value) for value in x], rotation=30)
    ax.set_ylim(0.82, 1.01)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title(f"Top-k={top_k} saturates remote token payload", fontsize=17)
    fig.tight_layout()
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(outdir / f"deepep_ht_remote_token_saturation.{suffix}",
                    bbox_inches="tight")
    plt.close(fig)


def print_summary(series: dict[str, list[dict[str, Any]]]) -> None:
    for metric, rows in series.items():
        first = rows[0]
        last = rows[-1]
        median_delta = last["median_ms"] - first["median_ms"]
        mean_delta = last["mean_ms"] - first["mean_ms"]
        print(f"\n{metric}")
        print(
            "remote fraction range: "
            f"{first['actual_remote_fraction']:.3f} -> "
            f"{last['actual_remote_fraction']:.3f}"
        )
        print(
            "median latency: "
            f"{first['median_ms']:.4f} ms -> {last['median_ms']:.4f} ms "
            f"({median_delta:+.4f} ms, "
            f"{(last['median_ms'] / first['median_ms'] - 1.0) * 100.0:+.1f}%)"
        )
        print(
            "mean latency: "
            f"{first['mean_ms']:.4f} ms -> {last['mean_ms']:.4f} ms "
            f"({mean_delta:+.4f} ms, "
            f"{(last['mean_ms'] / first['mean_ms'] - 1.0) * 100.0:+.1f}%)"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-dir", type=Path, default=DEFAULT_FULL_DIR)
    parser.add_argument("--dispatch-dir", type=Path, default=DEFAULT_DISPATCH_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_config, full_rows = load_profile_dir(args.full_dir)
    dispatch_config, dispatch_rows = load_profile_dir(args.dispatch_dir)
    if full_config["top_k"] != dispatch_config["top_k"]:
        raise ValueError("full and dispatch-only profiles use different top-k")

    series = {
        "dispatch_combine": full_rows,
        "dispatch_only": dispatch_rows,
    }
    write_csv(args.outdir / "deepep_ht_remote_fraction_latency_summary.csv", series)
    plot_latency(args.outdir, full_rows, dispatch_rows, full_config)
    plot_remote_token_saturation(args.outdir, full_rows, full_config)
    print_summary(series)
    print(f"\nWrote figures and CSV under {args.outdir}")


if __name__ == "__main__":
    main()
