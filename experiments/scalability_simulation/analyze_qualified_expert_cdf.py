#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compute qualified-expert CDFs from captured MoE router scores."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_TRACE_ROOT = THIS_DIR / "score_traces"
DEFAULT_OUTPUT_DIR = THIS_DIR / "results" / "qualified_expert_cdf"
TASKS = ("gsm8k", "humaneval")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    experts: int
    top_k: int
    coverage_points: tuple[int, ...]


MODEL_SPECS = {
    "deepseek": ModelSpec(
        "deepseek",
        experts=64,
        top_k=6,
        coverage_points=(6, 8, 9, 12, 16, 24, 32, 48, 55, 64),
    ),
    "qwen": ModelSpec(
        "qwen",
        experts=128,
        top_k=8,
        coverage_points=(8, 10, 12, 14, 16, 24, 32, 48, 64, 96, 99, 128),
    ),
}
QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-root", type=Path, default=DEFAULT_TRACE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--t-fix", type=float, default=0.3)
    return parser.parse_args()


class ScoreTrace:
    def __init__(self, model_dir: Path, expected_experts: int):
        indexes = sorted(model_dir.glob("rank*-pid*.jsonl"))
        if len(indexes) != 1:
            raise ValueError(
                f"Expected one JSONL index in {model_dir}, found {indexes}"
            )
        self.index_path = indexes[0]
        self.binary_path = self.index_path.with_suffix(".f32")
        self.records = [
            json.loads(line)
            for line in self.index_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        if not self.records:
            raise ValueError(f"Empty score index: {self.index_path}")
        if any(int(record["experts"]) != expected_experts for record in self.records):
            raise ValueError(f"Expert-count mismatch in {self.index_path}")
        indexed_bytes = sum(int(record["byte_length"]) for record in self.records)
        actual_bytes = self.binary_path.stat().st_size
        if indexed_bytes != actual_bytes:
            raise ValueError(
                f"Index/binary mismatch: {indexed_bytes} != {actual_bytes}"
            )
        self.values = np.memmap(self.binary_path, dtype=np.float32, mode="r")

    def launches(self) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
        for record in self.records:
            rows = int(record["rows"])
            experts = int(record["experts"])
            start = int(record["byte_offset"]) // np.dtype(np.float32).itemsize
            count = rows * experts
            values = np.asarray(self.values[start : start + count])
            yield record, values.reshape(rows, experts)


def qualified_histogram(
    trace: ScoreTrace,
    spec: ModelSpec,
    t_fix: float,
) -> np.ndarray:
    """Count threshold-qualified experts per token-layer routing decision."""
    # For softmax scores, p_i >= t_fix * p_max is exactly equivalent to
    # logit_i >= logit_max + log(t_fix); the normalization term cancels.
    log_threshold = math.log(t_fix)
    histogram = np.zeros(spec.experts + 1, dtype=np.int64)
    for record, logits in trace.launches():
        if record["scoring_func"] != "softmax":
            raise ValueError(f"Unsupported scoring function: {record['scoring_func']}")
        if not np.isfinite(logits).all():
            raise ValueError(f"Non-finite router score in {trace.binary_path}")
        maxima = logits.max(axis=1, keepdims=True)
        counts = (logits >= maxima + log_threshold).sum(axis=1)
        # Production always includes native top-k even when an expert falls
        # below the t_fix threshold.
        counts = np.maximum(counts, spec.top_k)
        histogram += np.bincount(counts, minlength=spec.experts + 1).astype(np.int64)
    return histogram


def distribution_summary(
    model: str,
    scope: str,
    launches: int,
    histogram: np.ndarray,
) -> dict[str, Any]:
    total = int(histogram.sum())
    values = np.arange(len(histogram))
    cdf = np.cumsum(histogram) / total
    nonzero = np.flatnonzero(histogram)
    row: dict[str, Any] = {
        "model": model,
        "scope": scope,
        "launches": launches,
        "token_layer_decisions": total,
        "mean": float(np.dot(values, histogram) / total),
        "min": int(nonzero[0]),
        "max": int(nonzero[-1]),
    }
    for quantile in QUANTILES:
        label = f"p{quantile * 100:g}".replace(".", "_")
        row[label] = int(np.searchsorted(cdf, quantile))
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float) -> str:
    percentage = 100.0 * value
    if 0.0 < percentage < 0.0001:
        return "<0.0001%"
    return f"{percentage:.4f}%"


def write_report(
    path: Path,
    t_fix: float,
    summaries: list[dict[str, Any]],
    coverage: list[dict[str, Any]],
) -> None:
    summary_by_key = {(row["model"], row["scope"]): row for row in summaries}
    coverage_by_key = {(row["model"], row["scope"], row["C"]): row for row in coverage}
    lines = [
        "# Qualified-expert CDF",
        "",
        f"`t_fix={t_fix:g}`, top-1 threshold reference, native top-k forced.",
        "",
        "The empirical unit is one token at one MoE layer. `CDF(C)` is the "
        "fraction of routing decisions with at most C qualified experts; "
        "`tail` is the fraction for which C truncates the qualified pool.",
        "",
        "## Quantiles",
        "",
        "| Model | Trace | Decisions | Mean | P50 | P75 | P90 | P95 | P99 | "
        "P99.9 | Max |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODEL_SPECS:
        for scope in (*TASKS, "combined"):
            row = summary_by_key[(model, scope)]
            lines.append(
                f"| {model} | {scope} | "
                f"{row['token_layer_decisions']:,} | {row['mean']:.3f} | "
                f"{row['p50']} | {row['p75']} | {row['p90']} | "
                f"{row['p95']} | {row['p99']} | {row['p99_9']} | "
                f"{row['max']} |"
            )
    lines.extend(
        [
            "",
            "## C coverage",
            "",
        ]
    )
    for model, spec in MODEL_SPECS.items():
        lines.extend(
            [
                f"### {model}",
                "",
                "| C | GSM8K CDF | GSM8K tail | HumanEval CDF | "
                "HumanEval tail | Combined CDF | Combined tail |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for candidate_count in spec.coverage_points:
            task_rows = [
                coverage_by_key[(model, scope, candidate_count)]
                for scope in (*TASKS, "combined")
            ]
            lines.append(
                f"| {candidate_count} | "
                f"{pct(task_rows[0]['cdf'])} | "
                f"{pct(task_rows[0]['tail_fraction'])} | "
                f"{pct(task_rows[1]['cdf'])} | "
                f"{pct(task_rows[1]['tail_fraction'])} | "
                f"{pct(task_rows[2]['cdf'])} | "
                f"{pct(task_rows[2]['tail_fraction'])} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "- The combined distribution is token-layer weighted and is "
            "therefore dominated by the larger GSM8K captures. Use the "
            "task-specific rows to assess workload sensitivity.",
            "- These are vanilla router-score captures. They quantify score-"
            "qualified reallocation room, not how many assignments LASER "
            "actually moves or the resulting communication time.",
            "- No ARC-Challenge router-score capture exists under the trace "
            "root, so ARC is not represented.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_cdfs(
    path_prefix: Path,
    histograms: dict[tuple[str, str], np.ndarray],
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    colors = {"gsm8k": "#3b82f6", "humaneval": "#ef4444", "combined": "#111827"}
    for axis, (model, spec) in zip(axes, MODEL_SPECS.items()):
        for scope in (*TASKS, "combined"):
            histogram = histograms[(model, scope)]
            cdf = np.cumsum(histogram) / histogram.sum()
            axis.step(
                np.arange(len(histogram)),
                cdf,
                where="post",
                label=scope,
                color=colors[scope],
                linewidth=2.0 if scope == "combined" else 1.5,
            )
        for level in (0.9, 0.95, 0.99):
            axis.axhline(level, color="#d1d5db", linewidth=0.7, zorder=0)
        axis.set_title(model)
        axis.set_xlim(spec.top_k, spec.experts)
        axis.set_ylim(0.5, 1.001)
        axis.set_xlabel("Qualified experts")
        axis.grid(axis="x", color="#e5e7eb", linewidth=0.6)
    axes[0].set_ylabel("Empirical CDF")
    axes[1].legend(frameon=False, loc="lower right")
    figure.tight_layout()
    figure.savefig(path_prefix.with_suffix(".png"), dpi=180)
    figure.savefig(path_prefix.with_suffix(".pdf"))
    plt.close(figure)


def main() -> int:
    args = parse_args()
    if not 0.0 < args.t_fix <= 1.0:
        raise ValueError("--t-fix must be in (0, 1]")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    histograms: dict[tuple[str, str], np.ndarray] = {}
    launches: dict[tuple[str, str], int] = {}
    summaries: list[dict[str, Any]] = []
    for model, spec in MODEL_SPECS.items():
        combined = np.zeros(spec.experts + 1, dtype=np.int64)
        combined_launches = 0
        for task in TASKS:
            trace = ScoreTrace(
                args.trace_root / task / model,
                expected_experts=spec.experts,
            )
            histogram = qualified_histogram(trace, spec, args.t_fix)
            histograms[(model, task)] = histogram
            launches[(model, task)] = len(trace.records)
            combined += histogram
            combined_launches += len(trace.records)
            summaries.append(
                distribution_summary(model, task, len(trace.records), histogram)
            )
        histograms[(model, "combined")] = combined
        launches[(model, "combined")] = combined_launches
        summaries.append(
            distribution_summary(model, "combined", combined_launches, combined)
        )

    cdf_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for (model, scope), histogram in histograms.items():
        total = int(histogram.sum())
        cumulative = np.cumsum(histogram)
        for count in range(len(histogram)):
            cdf_rows.append(
                {
                    "model": model,
                    "scope": scope,
                    "qualified_experts": count,
                    "count": int(histogram[count]),
                    "cumulative_count": int(cumulative[count]),
                    "cdf": float(cumulative[count] / total),
                    "tail_fraction": float(1.0 - cumulative[count] / total),
                }
            )
        for candidate_count in MODEL_SPECS[model].coverage_points:
            cdf = float(cumulative[candidate_count] / total)
            coverage_rows.append(
                {
                    "model": model,
                    "scope": scope,
                    "C": candidate_count,
                    "cdf": cdf,
                    "tail_fraction": 1.0 - cdf,
                    "tail_decisions": int(total - cumulative[candidate_count]),
                }
            )

    write_csv(output_dir / "summary.csv", summaries)
    write_csv(output_dir / "cdf.csv", cdf_rows)
    write_csv(output_dir / "coverage.csv", coverage_rows)
    write_report(
        output_dir / "REPORT.md",
        args.t_fix,
        summaries,
        coverage_rows,
    )
    plot_cdfs(output_dir / "qualified_expert_cdf", histograms)
    print(f"Saved qualified-expert CDF artifacts to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
