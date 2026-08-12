#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the Llama-4 MATH-500/ShareGPT t_fix sweep artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from simulate_llama4_tfix_sweep import (
    DEFAULT_DATASETS,
    DEFAULT_OUT_DIR,
    DEFAULT_THRESHOLDS,
)
from simulate_scenario_matrix import DEPLOYMENT_TOPOLOGIES, REPO_ROOT

METHODS = {"topk", "comm_cost", "comm_cost_post_balance"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_source(path: str) -> Path:
    source = Path(path)
    return source if source.is_absolute() else REPO_ROOT / source


def main() -> None:
    results = parse_args().results
    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    calibrations = json.loads(
        (results / "calibration.json").read_text(encoding="utf-8")
    )
    gains = read_csv(results / "tfix_gains.csv")
    methods = read_csv(results / "tfix_method_summary.csv")
    inventory = read_csv(results / "trace_inventory.csv")

    thresholds = DEFAULT_THRESHOLDS
    datasets = DEFAULT_DATASETS
    gpu_counts = list(DEPLOYMENT_TOPOLOGIES)
    scenarios = {(dataset, t_fix) for dataset in datasets for t_fix in thresholds}

    require(metadata["model"] == "llama4", "Wrong model")
    require(metadata["datasets"] == datasets, "Wrong dataset matrix")
    require(metadata["thresholds"] == thresholds, "Wrong threshold matrix")
    require(metadata["gpu_counts"] == gpu_counts, "Wrong topology matrix")
    require(metadata["epsilon_high"] == 1.0, "Wrong epsilon_high")
    require(metadata["t_fix_reference"] == "top1", "Wrong threshold reference")
    require(metadata["max_candidates"] == 8, "Wrong candidate count")
    require(metadata["m_choices"] == 4, "Wrong M")
    require(metadata["capture_num_prompts"] == 32, "Wrong prompt count")
    require(metadata["capture_max_tokens"] == 64, "Wrong output-token cap")

    calibration_keys = {(row["dataset"], float(row["t_fix"])) for row in calibrations}
    require(calibration_keys == scenarios, "Calibration matrix is incomplete")
    require(len(calibrations) == len(scenarios), "Duplicate calibrations")
    for row in calibrations:
        require(row["clean_baseline_records"] > 0, f"Empty baseline: {row}")
        require(row["clean_comm_records"] > 0, f"Empty LASER trace: {row}")
        for key in (
            "measured_topk_remote_fraction_2gpu",
            "measured_comm_remote_fraction_2gpu",
        ):
            value = float(row[key])
            require(0.0 <= value <= 1.0, f"Invalid remote fraction: {row}")

    expected_gain_keys = {
        (dataset, t_fix, gpu) for dataset, t_fix in scenarios for gpu in gpu_counts
    }
    gain_index = {
        (row["dataset"], float(row["t_fix"]), int(row["gpus"])): row for row in gains
    }
    require(set(gain_index) == expected_gain_keys, "Gain matrix is incomplete")
    require(len(gains) == len(expected_gain_keys), "Duplicate gain rows")
    for key, row in gain_index.items():
        gpu = key[2]
        topology = DEPLOYMENT_TOPOLOGIES[gpu]
        require(row["topology"] == topology["topology"], f"Bad topology: {row}")
        require(
            int(row["num_nodes"]) == topology["num_nodes"],
            f"Bad node count: {row}",
        )
        for label in ("p05", "p50", "p95"):
            pb = float(row[f"post_balance_excess_mitigation_pct_{label}"])
            comm = float(row[f"comm_remote_reduction_pct_{label}"])
            inter = float(row[f"comm_inter_node_reduction_pct_{label}"])
            require(math.isfinite(pb), f"Non-finite PB gain: {row}")
            require(math.isfinite(comm), f"Non-finite comm gain: {row}")
            require(math.isfinite(inter), f"Non-finite inter-node gain: {row}")
            require(-1e-8 <= pb <= 100.0 + 1e-8, f"Invalid PB gain: {row}")
            require(
                -1e-8 <= comm <= 100.0 + 1e-8,
                f"Invalid comm gain: {row}",
            )
            require(
                -1e-8 <= inter <= 100.0 + 1e-8,
                f"Invalid inter-node gain: {row}",
            )
            if topology["num_nodes"] == 1:
                require(abs(inter) <= 1e-8, f"Single-node inter traffic: {row}")
            elif float(row[f"topk_inter_node_fraction_{label}"]) > 1e-9:
                require(
                    abs(comm - inter) <= 1e-8,
                    f"Topology-inconsistent communication redirect: {row}",
                )

    expected_method_keys = {
        (dataset, t_fix, gpu, method)
        for dataset, t_fix in scenarios
        for gpu in gpu_counts
        for method in METHODS
    }
    method_index = {
        (
            row["dataset"],
            float(row["t_fix"]),
            int(row["gpus"]),
            row["method"],
        ): row
        for row in methods
    }
    require(
        set(method_index) == expected_method_keys,
        "Method matrix is incomplete",
    )
    require(len(methods) == len(expected_method_keys), "Duplicate method rows")
    for dataset, t_fix in scenarios:
        for gpu in gpu_counts:
            comm = method_index[(dataset, t_fix, gpu, "comm_cost")]
            post = method_index[(dataset, t_fix, gpu, "comm_cost_post_balance")]
            for method in METHODS:
                row = method_index[(dataset, t_fix, gpu, method)]
                for label in ("p05", "p50", "p95"):
                    imbalance = float(row[f"rank_imbalance_{label}"])
                    remote = float(row[f"remote_fraction_{label}"])
                    inter = float(row[f"inter_node_fraction_{label}"])
                    require(imbalance >= 1.0 - 1e-9, f"Bad imbalance: {row}")
                    require(0.0 <= remote <= 1.0, f"Bad remote fraction: {row}")
                    require(0.0 <= inter <= remote + 1e-9, f"Bad inter traffic: {row}")
                    require(
                        float(post[f"rank_imbalance_{label}"])
                        <= float(comm[f"rank_imbalance_{label}"]) + 1e-9,
                        f"Post-balance increased imbalance: {row}",
                    )

    require(len(inventory) == len(scenarios) * 2, "Wrong inventory count")
    require(
        {row["role"] for row in inventory} == {"topk", "comm_cost"},
        "Wrong inventory roles",
    )
    for source in metadata["source_traces"]:
        path = resolve_source(source["path"])
        require(path.is_file(), f"Missing source trace: {path}")
        require(path.stat().st_size == source["bytes"], f"Size drift: {path}")
        require(sha256(path) == source["sha256"], f"Hash drift: {path}")
        require(source["raw_records"] > 0, f"Empty source trace: {path}")
        require(source["clean_records"] > 0, f"No clean records: {path}")

    report = (results / "REPORT.md").read_text(encoding="utf-8")
    for heading in (
        "Measured 2-GPU trace calibration",
        "Direct comparison: t_fix 0.3 versus 0.4",
        "Full topology sweep",
        "Routing-only optima",
        "Interpretation limits",
    ):
        require(heading in report, f"Missing report section: {heading}")

    print(
        "PASS: 24 Llama-4 threshold/dataset traces, 120 gain rows, 360 "
        "method rows, topology invariants, and source hashes validated"
    )


if __name__ == "__main__":
    main()
