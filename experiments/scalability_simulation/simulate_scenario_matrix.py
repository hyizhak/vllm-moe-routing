#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the trace-calibrated routing projection across model/dataset scenarios.

This extends ``simulate_scalability.py`` without changing its committed
HumanEval contract.  Every available Top-k + LASER-Comm trace pair is replayed
on 2/4/8-GPU single-node deployments and 8-GPU-per-node deployments with two
and four nodes.  The output separates the incremental post-balance gain from
the communication gain so that the two mechanisms are not conflated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from simulate_scalability import (
    ModelSpec,
    clean_trace_records,
    file_sha256,
    quantile,
    read_jsonl,
    simulate_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIRS = [
    REPO_ROOT / "experiments" / "balancing_log",
    Path(__file__).resolve().parent / "expanded_traces",
]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "scenario_matrix"
MULTI_NODE_GPUS_PER_NODE = 8
DEPLOYMENT_TOPOLOGIES: dict[int, dict[str, Any]] = {
    2: {
        "topology": "2 GPUs (1 node)",
        "num_nodes": 1,
        "gpus_per_node": 2,
        "deployment_scope": "single_node",
    },
    4: {
        "topology": "4 GPUs (1 node)",
        "num_nodes": 1,
        "gpus_per_node": 4,
        "deployment_scope": "single_node",
    },
    8: {
        "topology": "8 GPUs (1 node)",
        "num_nodes": 1,
        "gpus_per_node": 8,
        "deployment_scope": "single_node",
    },
    16: {
        "topology": "8 GPUs/node × 2 nodes",
        "num_nodes": 2,
        "gpus_per_node": 8,
        "deployment_scope": "multi_node",
    },
    32: {
        "topology": "8 GPUs/node × 4 nodes",
        "num_nodes": 4,
        "gpus_per_node": 8,
        "deployment_scope": "multi_node",
    },
}
DEFAULT_DATASETS = [
    "gsm8k",
    "arc_easy",
    "arc_challenge",
    "mmlu",
    "humaneval",
    "math500",
    "sharegpt",
]

# Llama 4 supplies an intermediate 16-expert, top-1 architecture.  The other
# values match the production trace configurations used by the existing study.
MODEL_MATRIX: dict[str, dict[str, Any]] = {
    "mixtral": {
        "num_experts": 8,
        "top_k": 2,
        "max_candidates": 6,
        "m_values": [3, 4, 5],
        "moe_layers": 32,
    },
    "deepseek": {
        "num_experts": 64,
        "top_k": 6,
        "max_candidates": 12,
        "m_values": [7, 8, 9],
        "moe_layers": 27,
    },
    "qwen": {
        "num_experts": 128,
        "top_k": 8,
        "max_candidates": 16,
        "m_values": [9, 10, 11, 12, 13, 14],
        "moe_layers": 48,
    },
    "llama4": {
        "num_experts": 16,
        "top_k": 1,
        "max_candidates": 8,
        "m_values": [2, 3, 4],
        "moe_layers": 48,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dirs",
        nargs="+",
        type=Path,
        default=DEFAULT_LOG_DIRS,
        help="Directories searched in order for routing traces.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_MATRIX),
        default=list(MODEL_MATRIX),
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument(
        "--gpu-counts",
        nargs="+",
        type=int,
        default=list(DEPLOYMENT_TOPOLOGIES),
        help=(
            "Topology sizes to replay: 2/4/8 are single-node; 16 and 32 are "
            "8 GPUs/node across two and four nodes."
        ),
    )
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--trace-fraction", type=float, default=0.6)
    parser.add_argument(
        "--max-records-per-scenario",
        type=int,
        default=256,
        help="Deterministic stratified records per model/dataset/M; 0 uses all.",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Fail instead of skipping a requested scenario with missing traces.",
    )
    return parser.parse_args()


def find_trace(log_dirs: Iterable[Path], filename: str) -> Path | None:
    for directory in log_dirs:
        candidate = directory / filename
        if candidate.is_file():
            return candidate.resolve()
    return None


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["model"],
                row["dataset"],
                row["max_candidates"],
                row["m_choices"],
                row["gpus"],
                row["method"],
            )
        ].append(row)

    metrics = (
        "rank_imbalance",
        "remote_fraction",
        "intra_node_remote_fraction",
        "inter_node_fraction",
        "token_fanout",
        "post_balance_moved_fraction",
        "tokens_per_launch",
    )
    output = []
    for key, group in sorted(grouped.items()):
        model, dataset, max_candidates, m_choices, gpus, method = key
        record: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "max_candidates": max_candidates,
            "m_choices": m_choices,
            "gpus": gpus,
            **DEPLOYMENT_TOPOLOGIES[gpus],
            "method": method,
            "samples": len(group),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            for label, q in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95)):
                record[f"{metric}_{label}"] = quantile(values, q)
        output.append(record)
    return output


def excess_mitigation(before: float, after: float) -> float:
    if before <= 1.0 + 1e-12:
        return 0.0
    return (before - after) / (before - 1.0) * 100.0


def relative_reduction(before: float, after: float) -> float:
    if abs(before) <= 1e-12:
        return 0.0
    return (before - after) / before * 100.0


def summarize_gains(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed = {
        (
            row["model"],
            row["dataset"],
            row["max_candidates"],
            row["m_choices"],
            row["gpus"],
            row["trace_index"],
            row["method"],
        ): row
        for row in rows
    }
    trace_keys = sorted({key[:-1] for key in keyed})
    grouped: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for trace_key in trace_keys:
        topk = keyed[(*trace_key, "topk")]
        comm = keyed[(*trace_key, "comm_cost")]
        post = keyed[(*trace_key, "comm_cost_post_balance")]
        scenario_key = trace_key[:5]
        values = grouped[scenario_key]
        topk_i = float(topk["rank_imbalance"])
        comm_i = float(comm["rank_imbalance"])
        post_i = float(post["rank_imbalance"])
        topk_remote = float(topk["remote_fraction"])
        comm_remote = float(comm["remote_fraction"])
        post_remote = float(post["remote_fraction"])
        topk_inter_node = float(topk["inter_node_fraction"])
        comm_inter_node = float(comm["inter_node_fraction"])
        post_inter_node = float(post["inter_node_fraction"])

        values["topk_rank_imbalance"].append(topk_i)
        values["comm_rank_imbalance"].append(comm_i)
        values["post_balance_rank_imbalance"].append(post_i)
        values["topk_remote_fraction"].append(topk_remote)
        values["comm_remote_fraction"].append(comm_remote)
        values["post_balance_remote_fraction"].append(post_remote)
        values["topk_inter_node_fraction"].append(topk_inter_node)
        values["comm_inter_node_fraction"].append(comm_inter_node)
        values["post_balance_inter_node_fraction"].append(post_inter_node)
        values["post_balance_excess_mitigation_pct"].append(
            excess_mitigation(comm_i, post_i)
        )
        values["combined_excess_mitigation_pct"].append(
            excess_mitigation(topk_i, post_i)
        )
        values["post_balance_rank_imbalance_delta"].append(comm_i - post_i)
        values["comm_remote_reduction_pct"].append(
            relative_reduction(topk_remote, comm_remote)
        )
        values["comm_remote_reduction_points"].append(
            100.0 * (topk_remote - comm_remote)
        )
        values["combined_remote_reduction_pct"].append(
            relative_reduction(topk_remote, post_remote)
        )
        values["combined_remote_reduction_points"].append(
            100.0 * (topk_remote - post_remote)
        )
        values["post_balance_remote_cost_points"].append(
            100.0 * (post_remote - comm_remote)
        )
        values["comm_inter_node_reduction_pct"].append(
            relative_reduction(topk_inter_node, comm_inter_node)
        )
        values["comm_inter_node_reduction_points"].append(
            100.0 * (topk_inter_node - comm_inter_node)
        )
        values["combined_inter_node_reduction_pct"].append(
            relative_reduction(topk_inter_node, post_inter_node)
        )
        values["combined_inter_node_reduction_points"].append(
            100.0 * (topk_inter_node - post_inter_node)
        )
        values["post_balance_inter_node_cost_points"].append(
            100.0 * (post_inter_node - comm_inter_node)
        )

    output = []
    for key, metrics in sorted(grouped.items()):
        model, dataset, max_candidates, m_choices, gpus = key
        record: dict[str, Any] = {
            "model": model,
            "dataset": dataset,
            "max_candidates": max_candidates,
            "m_choices": m_choices,
            "gpus": gpus,
            **DEPLOYMENT_TOPOLOGIES[gpus],
            "samples": len(next(iter(metrics.values()))),
        }
        for metric, samples in metrics.items():
            for label, q in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95)):
                record[f"{metric}_{label}"] = quantile(samples, q)
        output.append(record)
    return output


def measured_comm_gain(calibration: dict[str, Any]) -> float:
    topk = float(calibration["measured_topk_remote_fraction_2gpu"])
    comm = float(calibration["measured_comm_remote_fraction_2gpu"])
    return relative_reduction(topk, comm)


def report_selected_scenarios(
    calibrations: list[dict[str, Any]],
) -> dict[tuple[str, str], int]:
    selected: dict[tuple[str, str], int] = {}
    for calibration in calibrations:
        key = (calibration["model"], calibration["dataset"])
        selected[key] = max(selected.get(key, 0), int(calibration["m_choices"]))
    return selected


def write_report(
    path: Path,
    gains: list[dict[str, Any]],
    calibrations: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    gpu_counts: list[int],
    capacity_factor: float,
) -> None:
    selected = report_selected_scenarios(calibrations)
    gain_index = {
        (row["model"], row["dataset"], row["m_choices"], row["gpus"]): row
        for row in gains
    }
    calibration_index = {
        (row["model"], row["dataset"], row["m_choices"]): row for row in calibrations
    }
    models = sorted({row["model"] for row in calibrations})
    datasets = sorted({row["dataset"] for row in calibrations})
    scenario_count = len(calibrations)

    lines = [
        "# Multi-model, multi-dataset LASER routing simulation",
        "",
        f"This report covers **{scenario_count} trace configurations** across "
        f"**{len(models)} MoE models** and **{len(datasets)} datasets**. "
        "The 2-GPU communication calibration is measured from recorded routing "
        "traces; the other topologies and every post-balance value are "
        "deterministic trace-calibrated projections.",
        "",
        "The deployment matrix is topology-aware: 2, 4, and 8 GPUs are "
        "single-node cases; the larger cases use 8 GPUs per node across two "
        "and four nodes. `Inter-node gain` is therefore shown only for the "
        "multi-node cases. `PB cross-node Δ` is post-balance minus "
        "communication-only cross-node traffic in percentage points, so a "
        "positive value is a locality cost.",
        "",
        "`PB gain` is the percentage of LASER-Comm's excess rank imbalance "
        "`(I - 1)` removed by post-balancing. `Comm gain` is the relative "
        "reduction in remote assignments from Top-k to LASER-Comm. Positive is "
        "better for both. The post-balance capacity factor is "
        f"{capacity_factor:.2f}.",
        "",
        "## Scenario / post-balancing gain / communication gain",
        "",
        "The table uses the widest captured candidate setting for each "
        "model/dataset pair; every captured width is retained in "
        "`scenario_gains.csv`.",
        "",
        "| Scenario (C/M) | Topology | PB gain | Comm gain | Inter-node gain | "
        "Combined balance gain | PB cross-node Δ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    display_gpus = [gpu for gpu in DEPLOYMENT_TOPOLOGIES if gpu in gpu_counts]
    for (model, dataset), m_choices in sorted(selected.items()):
        calibration = calibration_index[(model, dataset, m_choices)]
        max_candidates = calibration["max_candidates"]
        for gpus in display_gpus:
            row = gain_index[(model, dataset, m_choices, gpus)]
            if int(row["num_nodes"]) == 1:
                inter_node_gain = "—"
                post_balance_inter_node_delta = "—"
            else:
                inter_node_gain = f"{row['comm_inter_node_reduction_pct_p50']:.1f}%"
                post_balance_inter_node_delta = (
                    f"{row['post_balance_inter_node_cost_points_p50']:+.1f} pp"
                )
            lines.append(
                f"| {model}/{dataset} ({max_candidates}/{m_choices}) | "
                f"{row['topology']} | "
                f"{row['post_balance_excess_mitigation_pct_p50']:.1f}% | "
                f"{row['comm_remote_reduction_pct_p50']:.1f}% | "
                f"{inter_node_gain} | "
                f"{row['combined_excess_mitigation_pct_p50']:.1f}% | "
                f"{post_balance_inter_node_delta} |"
            )

    # Rankings exclude replicated-expert points (G > E), since those are a
    # materially different deployment topology.
    pure_ep = [
        row
        for row in gains
        if int(row["gpus"]) <= MODEL_MATRIX[row["model"]]["num_experts"]
    ]

    def unique_model_datasets(
        ranked: Iterable[dict[str, Any]], limit: int = 5
    ) -> list[dict[str, Any]]:
        output = []
        seen = set()
        for row in ranked:
            key = (row["model"], row["dataset"])
            if key in seen:
                continue
            seen.add(key)
            output.append(row)
            if len(output) == limit:
                break
        return output

    strongest_pb = unique_model_datasets(
        sorted(
            (row for row in pure_ep if int(row["gpus"]) >= 8),
            key=lambda row: float(row["post_balance_excess_mitigation_pct_p50"]),
            reverse=True,
        )
    )
    strongest_comm = unique_model_datasets(
        sorted(calibrations, key=measured_comm_gain, reverse=True)
    )
    strongest_inter_node = unique_model_datasets(
        sorted(
            (row for row in pure_ep if row["deployment_scope"] == "multi_node"),
            key=lambda row: float(row["comm_inter_node_reduction_pct_p50"]),
            reverse=True,
        )
    )
    joint = []
    for row in pure_ep:
        if int(row["gpus"]) != 8:
            continue
        pb = max(float(row["post_balance_excess_mitigation_pct_p50"]), 0.0)
        comm = max(float(row["comm_remote_reduction_pct_p50"]), 0.0)
        joint.append((math.sqrt(pb * comm), row))
    strongest_joint = unique_model_datasets(
        row for _, row in sorted(joint, key=lambda item: item[0], reverse=True)
    )

    lines.extend(
        [
            "",
            "## Where the gains are most pronounced",
            "",
            "### Post-balancing (pure expert ownership only)",
            "",
        ]
    )
    for row in strongest_pb:
        lines.append(
            f"- {row['model']}/{row['dataset']} C/M "
            f"{row['max_candidates']}/{row['m_choices']} at {row['gpus']} GPUs: "
            f"{row['post_balance_excess_mitigation_pct_p50']:.1f}% of the "
            "communication stage's excess rank imbalance removed."
        )

    lines.extend(["", "### Communication (measured 2-GPU traces)", ""])
    for calibration in strongest_comm:
        lines.append(
            f"- {calibration['model']}/{calibration['dataset']} C/M "
            f"{calibration['max_candidates']}/{calibration['m_choices']}: "
            f"{measured_comm_gain(calibration):.1f}% fewer remote assignments "
            f"({calibration['measured_topk_remote_fraction_2gpu']:.3f} → "
            f"{calibration['measured_comm_remote_fraction_2gpu']:.3f})."
        )

    lines.extend(["", "### Cross-node communication (multi-node)", ""])
    for row in strongest_inter_node:
        lines.append(
            f"- {row['model']}/{row['dataset']} C/M "
            f"{row['max_candidates']}/{row['m_choices']} on "
            f"{row['topology']}: "
            f"{row['comm_inter_node_reduction_pct_p50']:.1f}% less "
            "cross-node assignment traffic in the communication stage; "
            f"post-balance cross-node Δ is "
            f"{row['post_balance_inter_node_cost_points_p50']:+.1f} pp, "
            f"leaving a combined "
            f"{row['combined_inter_node_reduction_pct_p50']:.1f}% reduction."
        )

    lines.extend(["", "### Strong on both mechanisms at 8 GPUs (one node)", ""])
    for row in strongest_joint:
        lines.append(
            f"- {row['model']}/{row['dataset']} C/M "
            f"{row['max_candidates']}/{row['m_choices']}: PB "
            f"{row['post_balance_excess_mitigation_pct_p50']:.1f}%, comm "
            f"{row['comm_remote_reduction_pct_p50']:.1f}%."
        )

    lines.extend(
        [
            "",
            "## Recorded trace calibration",
            "",
            "| Model | Dataset | C/M | Clean Top-k records | Clean comm records | "
            "Top-k remote | Comm remote | Measured comm gain |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for (model, dataset), m_choices in sorted(selected.items()):
        row = calibration_index[(model, dataset, m_choices)]
        lines.append(
            f"| {model} | {dataset} | {row['max_candidates']}/{m_choices} | "
            f"{row['clean_baseline_records']} | {row['clean_comm_records']} | "
            f"{row['measured_topk_remote_fraction_2gpu']:.3f} | "
            f"{row['measured_comm_remote_fraction_2gpu']:.3f} | "
            f"{measured_comm_gain(row):.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- The recorded traces are real 2-GPU inference routing logs. The "
            "post-balance stage and all other topology points are offline "
            "projections, not end-to-end serving measurements.",
            "- Multi-node projections group contiguous expert-parallel ranks into "
            "8-GPU nodes. Inter-node metrics count assignment traffic crossing a "
            "node boundary; they do not assume a particular fabric bandwidth or "
            "latency ratio.",
            "- Replicated experts are spread across nodes and routing prefers a "
            "node-local replica. The post-balance transport is capacity-driven, "
            "not topology-aware, so its cross-node delta exposes the balance/locality "
            "tradeoff instead of hiding it.",
            "- Each scenario uses the same Top-k trace for every candidate width. "
            "The communication redirect rate is fitted from that scenario's matched "
            "LASER-Comm trace.",
            "- GPU counts above a model's expert count use even expert replication; "
            "they are reported but excluded from the strongest-gain ranking.",
            "- The old routing logs retain the maximum expert load and two-rank mass, "
            "not every expert count. Per-expert mass is therefore the conservative "
            "maximum-entropy reconstruction documented in the HumanEval study.",
            "- A fixed-width candidate pool loses local-candidate coverage as GPU "
            "count grows. Communication gains should therefore be expected to taper "
            "with scale, while post-balancing gains can strengthen.",
        ]
    )
    if skipped:
        lines.extend(
            [
                "",
                "## Requested scenarios without a complete trace pair",
                "",
            ]
        )
        for item in skipped:
            lines.append(
                f"- {item['model']}/{item['dataset']} C/M "
                f"{item['max_candidates']}/{item['m_choices']}: "
                f"{item['reason']}"
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.capacity_factor < 1.0:
        raise ValueError("--capacity-factor must be >= 1.0")
    if not 0.0 < args.trace_fraction <= 1.0:
        raise ValueError("--trace-fraction must be in (0, 1]")
    requested_gpu_counts = set(args.gpu_counts)
    unsupported = requested_gpu_counts - set(DEPLOYMENT_TOPOLOGIES)
    if unsupported:
        raise ValueError(
            "Unsupported topology GPU counts: "
            f"{sorted(unsupported)}; choose from {list(DEPLOYMENT_TOPOLOGIES)}"
        )
    gpu_counts = [gpu for gpu in DEPLOYMENT_TOPOLOGIES if gpu in requested_gpu_counts]

    log_dirs = [path.resolve() for path in args.log_dirs]
    raw_counts: dict[Path, int] = {}
    clean_cache: dict[Path, list[dict[str, Any]]] = {}
    hash_cache: dict[Path, str] = {}

    def load_clean(path: Path, *, retain: bool) -> list[dict[str, Any]]:
        if path in clean_cache:
            return clean_cache[path]
        raw = read_jsonl(path)
        raw_counts[path] = len(raw)
        clean = clean_trace_records(
            raw,
            warmup_steps=args.warmup_steps,
            trace_fraction=args.trace_fraction,
        )
        if retain:
            clean_cache[path] = clean
        return clean

    all_rows: list[dict[str, Any]] = []
    calibrations: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for model in args.models:
        config = MODEL_MATRIX[model]
        for dataset in args.datasets:
            baseline_name = f"{model}-{dataset}-topk_moe_chunked_log.jsonl"
            baseline_path = find_trace(log_dirs, baseline_name)
            for m_choices in config["m_values"]:
                comm_name = (
                    f"{model}-{dataset}-laser-comm-only-"
                    f"{config['max_candidates']}-{m_choices}_moe_chunked_log.jsonl"
                )
                comm_path = find_trace(log_dirs, comm_name)
                missing = []
                if baseline_path is None:
                    missing.append(baseline_name)
                if comm_path is None:
                    missing.append(comm_name)
                if missing:
                    skipped.append(
                        {
                            "model": model,
                            "dataset": dataset,
                            "max_candidates": config["max_candidates"],
                            "m_choices": m_choices,
                            "reason": "missing " + ", ".join(missing),
                        }
                    )
                    continue

                # Baselines are reused by every M for a model/dataset; each
                # communication trace is consumed once and can be released.
                baseline = load_clean(baseline_path, retain=True)
                comm = load_clean(comm_path, retain=False)
                spec = ModelSpec(
                    name=model,
                    num_experts=config["num_experts"],
                    top_k=config["top_k"],
                    max_candidates=config["max_candidates"],
                    m_choices=m_choices,
                    moe_layers=config["moe_layers"],
                    baseline_log=baseline_name,
                    comm_log=comm_name,
                )
                rows, calibration = simulate_model(
                    spec,
                    baseline,
                    comm,
                    gpu_counts,
                    args.capacity_factor,
                    args.max_records_per_scenario,
                    gpus_per_node=MULTI_NODE_GPUS_PER_NODE,
                )
                for row in rows:
                    row["dataset"] = dataset
                    row["max_candidates"] = config["max_candidates"]
                    row["m_choices"] = m_choices
                all_rows.extend(rows)
                calibration["dataset"] = dataset
                calibration["max_candidates"] = config["max_candidates"]
                calibration["m_choices"] = m_choices
                calibrations.append(calibration)

                scenario = f"{model}/{dataset}/c{config['max_candidates']}/m{m_choices}"
                for role, source_path, records in (
                    ("topk", baseline_path, baseline),
                    ("comm_cost", comm_path, comm),
                ):
                    if source_path not in hash_cache:
                        hash_cache[source_path] = file_sha256(source_path)
                    inventory.append(
                        {
                            "scenario": scenario,
                            "model": model,
                            "dataset": dataset,
                            "max_candidates": config["max_candidates"],
                            "m_choices": m_choices,
                            "role": role,
                            "path": display_path(source_path),
                            "sha256": hash_cache[source_path],
                            "bytes": source_path.stat().st_size,
                            "raw_records": raw_counts[source_path],
                            "clean_records": len(records),
                        }
                    )

    if args.require_complete and skipped:
        details = "\n".join(item["reason"] for item in skipped[:10])
        raise FileNotFoundError(f"Incomplete requested matrix:\n{details}")
    if not all_rows:
        raise ValueError("No complete Top-k/LASER-Comm trace pairs were found")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    method_summary = summarize_methods(all_rows)
    gains = summarize_gains(all_rows)
    write_csv(args.out_dir / "method_summary.csv", method_summary)
    write_csv(args.out_dir / "scenario_gains.csv", gains)
    write_csv(args.out_dir / "trace_inventory.csv", inventory)
    (args.out_dir / "calibration.json").write_text(
        json.dumps(calibrations, indent=2) + "\n", encoding="utf-8"
    )
    unique_sources = {}
    for row in inventory:
        unique_sources[row["path"]] = {
            key: row[key]
            for key in ("path", "sha256", "bytes", "raw_records", "clean_records")
        }
    metadata = {
        "kind": "multi_dataset_trace_calibrated_projection",
        "models": sorted({row["model"] for row in calibrations}),
        "datasets": sorted({row["dataset"] for row in calibrations}),
        "scenario_count": len(calibrations),
        "gpu_counts": gpu_counts,
        "deployment_topologies": [
            {"gpus": gpu, **DEPLOYMENT_TOPOLOGIES[gpu]} for gpu in gpu_counts
        ],
        "capacity_factor": args.capacity_factor,
        "warmup_steps": args.warmup_steps,
        "trace_fraction": args.trace_fraction,
        "max_records_per_scenario": args.max_records_per_scenario,
        "source_traces": sorted(unique_sources.values(), key=lambda row: row["path"]),
        "skipped_scenarios": skipped,
        "assumptions": {
            "expert_distribution": "maximum_entropy_given_IL_and_2rank_mass",
            "comm_scale": "2gpu_fit_scaled_by_M_pool_local_availability",
            "post_balance": "per_source_candidate_limited_capacity_transport",
            "node_placement": "contiguous_EP_ranks_in_8_gpu_nodes",
            "inter_node_metric": "assignment_fraction_crossing_node_boundary",
            "placement_at_or_below_E": "linear_unique_owner",
            "placement_above_E": (
                "replicas_spread_across_nodes_with_node_local_affinity"
            ),
        },
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_report(
        args.out_dir / "REPORT.md",
        gains,
        calibrations,
        skipped,
        gpu_counts,
        args.capacity_factor,
    )
    print(
        f"Wrote {len(calibrations)} scenarios, {len(gains)} gain rows, and "
        f"{len(method_summary)} method summaries to {args.out_dir}"
    )
    if skipped:
        print(f"Skipped {len(skipped)} incomplete requested scenarios")


if __name__ == "__main__":
    main()
