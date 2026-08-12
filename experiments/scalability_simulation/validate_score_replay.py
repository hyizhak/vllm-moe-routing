#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate router-score replay artifacts and metric invariants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS = THIS_DIR / "results" / "humaneval_score_replay"
BOUNDED_METRICS = (
    "remote_fraction",
    "score_mass_ratio",
    "topk_assignment_retention",
    "moved_fraction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_hashes(metadata: dict[str, object]) -> None:
    for trace in metadata["score_traces"]:  # type: ignore[index]
        for kind in ("index", "binary"):
            path = Path(trace[f"{kind}_path"])
            require(path.exists(), f"Missing trace: {path}")
            require(
                sha256(path) == trace[f"{kind}_sha256"],
                f"SHA-256 mismatch: {path}",
            )


def validate_samples(
    samples: list[dict[str, str]], metadata: dict[str, object]
) -> None:
    models = {trace["model"] for trace in metadata["score_traces"]}
    settings = {
        (
            setting["model"],
            int(setting["max_candidates"]),
            int(setting["m_choices"]),
        )
        for setting in metadata["model_settings"]
    }
    gpu_counts = {int(value) for value in metadata["gpu_counts"]}
    methods = set(metadata["methods"])
    launches = {
        trace["model"]: int(trace["launches"]) for trace in metadata["score_traces"]
    }
    expected = (
        sum(launches[model] for model, _max_candidates, _m_choices in settings)
        * len(gpu_counts)
        * len(methods)
    )
    require(len(samples) == expected, f"Expected {expected} samples")
    require({row["model"] for row in samples} == models, "Model mismatch")
    require(
        {
            (
                row["model"],
                int(row["max_candidates"]),
                int(row["m_choices"]),
            )
            for row in samples
        }
        == settings,
        "C/M setting mismatch",
    )
    require(
        {int(row["gpus"]) for row in samples} == gpu_counts,
        "GPU-count mismatch",
    )
    require({row["method"] for row in samples} == methods, "Method mismatch")

    for line, row in enumerate(samples, start=2):
        global_imbalance = float(row["global_imbalance"])
        dispatch_imbalance = float(row["dispatch_imbalance"])
        fanout = float(row["token_fanout"])
        top_k = int(row["top_k"])
        require(global_imbalance >= 1.0 - 1e-9, f"Global I at line {line}")
        require(dispatch_imbalance >= 1.0 - 1e-9, f"Dispatch I at line {line}")
        require(1.0 <= fanout <= top_k, f"Fan-out at line {line}")
        for metric in BOUNDED_METRICS:
            value = float(row[metric])
            require(-1e-9 <= value <= 1.0 + 1e-6, f"{metric} at line {line}")
        if row["method"] == "topk":
            require(float(row["score_mass_ratio"]) == 1.0, "Top-k score ratio")
            require(
                float(row["topk_assignment_retention"]) == 1.0,
                "Top-k retention",
            )
            require(float(row["moved_fraction"]) == 0.0, "Top-k moved")


def validate_tables(
    summary: list[dict[str, str]],
    comparisons: list[dict[str, str]],
    metadata: dict[str, object],
) -> None:
    setting_count = len(metadata["model_settings"])
    gpu_count = len(metadata["gpu_counts"])
    method_count = len(metadata["methods"])
    require(
        len(summary) == setting_count * gpu_count * method_count,
        "Unexpected summary row count",
    )
    require(
        len(comparisons) == setting_count * gpu_count * (method_count - 1),
        "Unexpected comparison row count",
    )
    for row in comparisons:
        require(float(row["score_mass_loss_pct"]) >= -1e-4, "Negative score loss")


def main() -> None:
    args = parse_args()
    metadata = json.loads((args.results / "metadata.json").read_text())
    samples = read_csv(args.results / "launch_samples.csv")
    summary = read_csv(args.results / "summary.csv")
    comparisons = read_csv(args.results / "comparisons.csv")
    validate_hashes(metadata)
    validate_samples(samples, metadata)
    validate_tables(summary, comparisons, metadata)
    print(
        f"Validated {len(samples):,} samples, {len(summary)} summary rows, "
        f"and {len(comparisons)} signed comparisons."
    )


if __name__ == "__main__":
    main()
