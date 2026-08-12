#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the multi-model, multi-dataset routing simulation artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from simulate_scenario_matrix import (
    DEPLOYMENT_TOPOLOGIES,
    MODEL_MATRIX,
    REPO_ROOT,
)

DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "scenario_matrix"
CORE_DATASETS = {"gsm8k", "arc_easy", "arc_challenge", "mmlu", "humaneval"}
EXPANDED_DATASETS = {"math500", "sharegpt"}
GPUS = set(DEPLOYMENT_TOPOLOGIES)
METHODS = {"topk", "comm_cost", "comm_cost_post_balance"}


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


def resolve_source(path: str) -> Path:
    source = Path(path)
    return source if source.is_absolute() else REPO_ROOT / source


def main() -> None:
    results = parse_args().results
    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    calibrations = json.loads(
        (results / "calibration.json").read_text(encoding="utf-8")
    )
    methods = read_csv(results / "method_summary.csv")
    gains = read_csv(results / "scenario_gains.csv")
    inventory = read_csv(results / "trace_inventory.csv")

    scenario_count = int(metadata["scenario_count"])
    require(scenario_count == len(calibrations), "Calibration count mismatch")
    require(set(metadata["gpu_counts"]) == GPUS, "GPU matrix is incomplete")
    expected_topologies = [
        {"gpus": gpu, **DEPLOYMENT_TOPOLOGIES[gpu]} for gpu in DEPLOYMENT_TOPOLOGIES
    ]
    require(
        metadata["deployment_topologies"] == expected_topologies,
        "Deployment topology metadata is incomplete",
    )
    require(
        {"mixtral", "deepseek", "qwen", "llama4"}.issubset(metadata["models"]),
        "Expanded model coverage must include Llama 4 plus the three core models",
    )
    require(
        (CORE_DATASETS | EXPANDED_DATASETS).issubset(metadata["datasets"]),
        "Dataset coverage must include the five core and two expanded workloads",
    )

    scenario_keys = {
        (
            row["model"],
            row["dataset"],
            int(row["max_candidates"]),
            int(row["m_choices"]),
        )
        for row in calibrations
    }
    require(len(scenario_keys) == scenario_count, "Duplicate calibration scenario")
    for model in ("mixtral", "deepseek", "qwen"):
        config = MODEL_MATRIX[model]
        expected = {
            (model, dataset, config["max_candidates"], m_choices)
            for dataset in CORE_DATASETS
            for m_choices in config["m_values"]
        }
        require(
            expected.issubset(scenario_keys),
            f"Core model/dataset/M matrix is incomplete for {model}",
        )
    for dataset in EXPANDED_DATASETS:
        require(
            ("llama4", dataset, 8, 4) in scenario_keys,
            f"Missing expanded Llama 4/{dataset} trace scenario",
        )

    require(
        len(gains) == scenario_count * len(GPUS),
        "Expected one gain row per scenario/GPU",
    )
    gain_keys = {
        (
            row["model"],
            row["dataset"],
            int(row["max_candidates"]),
            int(row["m_choices"]),
            int(row["gpus"]),
        )
        for row in gains
    }
    require(
        gain_keys == {(*scenario, gpu) for scenario in scenario_keys for gpu in GPUS},
        "Gain matrix keys are incomplete",
    )
    for row in gains:
        pb_gain = float(row["post_balance_excess_mitigation_pct_p50"])
        comm_gain = float(row["comm_remote_reduction_pct_p50"])
        inter_node_gain = float(row["comm_inter_node_reduction_pct_p50"])
        require(math.isfinite(pb_gain), f"Non-finite PB gain: {row}")
        require(math.isfinite(comm_gain), f"Non-finite comm gain: {row}")
        require(
            math.isfinite(inter_node_gain),
            f"Non-finite inter-node gain: {row}",
        )
        require(-1e-8 <= pb_gain <= 100.0 + 1e-8, f"Invalid PB gain: {row}")
        require(-1e-8 <= comm_gain <= 100.0 + 1e-8, f"Invalid comm gain: {row}")
        require(
            -1e-8 <= inter_node_gain <= 100.0 + 1e-8,
            f"Invalid inter-node gain: {row}",
        )
        topology = DEPLOYMENT_TOPOLOGIES[int(row["gpus"])]
        require(row["topology"] == topology["topology"], f"Bad topology: {row}")
        require(
            int(row["num_nodes"]) == topology["num_nodes"],
            f"Bad node count: {row}",
        )
        require(
            int(row["gpus_per_node"]) == topology["gpus_per_node"],
            f"Bad GPUs-per-node count: {row}",
        )
        require(
            row["deployment_scope"] == topology["deployment_scope"],
            f"Bad deployment scope: {row}",
        )
        if topology["num_nodes"] == 1:
            require(
                abs(inter_node_gain) <= 1e-8,
                f"Single-node case has inter-node gain: {row}",
            )
        else:
            for label in ("p05", "p50", "p95"):
                topk_inter_node = float(row[f"topk_inter_node_fraction_{label}"])
                if topk_inter_node > 1e-9:
                    require(
                        abs(
                            float(row[f"comm_remote_reduction_pct_{label}"])
                            - float(row[f"comm_inter_node_reduction_pct_{label}"])
                        )
                        <= 1e-8,
                        f"Communication redirect is not topology-consistent: {row}",
                    )

    require(
        len(methods) == scenario_count * len(GPUS) * len(METHODS),
        "Expected three method summaries per scenario/GPU",
    )
    method_index = {
        (
            row["model"],
            row["dataset"],
            int(row["max_candidates"]),
            int(row["m_choices"]),
            int(row["gpus"]),
            row["method"],
        ): row
        for row in methods
    }
    expected_methods = {
        (*scenario, gpu, method)
        for scenario in scenario_keys
        for gpu in GPUS
        for method in METHODS
    }
    require(set(method_index) == expected_methods, "Method matrix keys are incomplete")
    for scenario in scenario_keys:
        top_k = MODEL_MATRIX[scenario[0]]["top_k"]
        for gpu in GPUS:
            comm = method_index[(*scenario, gpu, "comm_cost")]
            post = method_index[(*scenario, gpu, "comm_cost_post_balance")]
            for method in METHODS:
                row = method_index[(*scenario, gpu, method)]
                for label in ("p05", "p50", "p95"):
                    imbalance = float(row[f"rank_imbalance_{label}"])
                    remote = float(row[f"remote_fraction_{label}"])
                    intra_node = float(row[f"intra_node_remote_fraction_{label}"])
                    inter_node = float(row[f"inter_node_fraction_{label}"])
                    fanout = float(row[f"token_fanout_{label}"])
                    require(imbalance >= 1.0 - 1e-9, f"Invalid imbalance: {row}")
                    require(0.0 <= remote <= 1.0, f"Invalid remote fraction: {row}")
                    require(
                        0.0 <= intra_node <= remote + 1e-9,
                        f"Invalid intra-node fraction: {row}",
                    )
                    require(
                        0.0 <= inter_node <= remote + 1e-9,
                        f"Invalid inter-node fraction: {row}",
                    )
                    if DEPLOYMENT_TOPOLOGIES[gpu]["num_nodes"] == 1:
                        require(
                            inter_node <= 1e-9,
                            f"Single-node topology has inter-node traffic: {row}",
                        )
                    require(
                        1.0 - 1e-9 <= fanout <= top_k + 1e-9,
                        f"Invalid token fan-out: {row}",
                    )
                    require(
                        float(post[f"rank_imbalance_{label}"])
                        <= float(comm[f"rank_imbalance_{label}"]) + 1e-9,
                        f"Post-balance increased imbalance: {post}",
                    )
            if (
                scenario[0] == "mixtral"
                and gpu > MODEL_MATRIX["mixtral"]["num_experts"]
            ):
                for label in ("p05", "p50", "p95"):
                    require(
                        float(
                            method_index[(*scenario, gpu, "topk")][
                                f"inter_node_fraction_{label}"
                            ]
                        )
                        <= 1e-9,
                        "Node-local Mixtral replicas should avoid cross-node "
                        "Top-k traffic",
                    )

    require(len(inventory) == scenario_count * 2, "Trace inventory count mismatch")
    require(
        {row["role"] for row in inventory} == {"topk", "comm_cost"},
        "Trace inventory roles are incomplete",
    )
    for source in metadata["source_traces"]:
        path = resolve_source(source["path"])
        require(path.is_file(), f"Missing source trace: {path}")
        require(path.stat().st_size == source["bytes"], f"Size drift: {path}")
        require(sha256(path) == source["sha256"], f"Hash drift: {path}")
        require(source["raw_records"] > 0, f"Empty source trace: {path}")
        require(source["clean_records"] > 0, f"No clean trace records: {path}")

    report = (results / "REPORT.md").read_text(encoding="utf-8")
    require(
        "Scenario / post-balancing gain / communication gain" in report,
        "Report is missing the requested gain table",
    )
    require(
        "Where the gains are most pronounced" in report,
        "Report is missing strongest-scenario analysis",
    )
    require(
        "8 GPUs/node × 2 nodes" in report and "8 GPUs/node × 4 nodes" in report,
        "Report is missing multi-node topology labels",
    )
    require("PB cross-node Δ" in report, "Report is missing PB locality cost")
    print(
        "PASS: expanded model/dataset coverage, full scenario matrix, source "
        "hashes, routing invariants, and gain report validated"
    )


if __name__ == "__main__":
    main()
