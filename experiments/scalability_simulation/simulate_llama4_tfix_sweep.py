#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the Llama-4 MATH-500/ShareGPT t_fix trace sweep."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from simulate_scalability import (
    ModelSpec,
    clean_trace_records,
    file_sha256,
    read_jsonl,
    simulate_model,
)
from simulate_scenario_matrix import (
    DEPLOYMENT_TOPOLOGIES,
    MULTI_NODE_GPUS_PER_NODE,
    REPO_ROOT,
    measured_comm_gain,
    summarize_gains,
    summarize_methods,
    write_csv,
)

DEFAULT_THRESHOLDS = [
    0.0,
    0.1,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.7,
]
DEFAULT_DATASETS = ["math500", "sharegpt"]
DEFAULT_TRACE_DIR = Path(__file__).resolve().parent / "tfix_traces"
DEFAULT_BASELINE_DIR = Path(__file__).resolve().parent / "expanded_traces"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "llama4_tfix_sweep"

LLAMA4_SPEC = {
    "num_experts": 16,
    "top_k": 1,
    "max_candidates": 8,
    "m_choices": 4,
    "moe_layers": 48,
}


def threshold_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument(
        "--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS
    )
    parser.add_argument(
        "--gpu-counts",
        nargs="+",
        type=int,
        default=list(DEPLOYMENT_TOPOLOGIES),
    )
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--trace-fraction", type=float, default=0.6)
    parser.add_argument("--max-records-per-scenario", type=int, default=256)
    parser.add_argument("--capture-num-prompts", type=int, default=32)
    parser.add_argument("--capture-max-tokens", type=int, default=64)
    return parser.parse_args()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def add_t_fix(row: dict[str, Any], t_fix: float) -> dict[str, Any]:
    return {
        "model": row["model"],
        "dataset": row["dataset"],
        "t_fix": t_fix,
        **{key: value for key, value in row.items() if key not in {"model", "dataset"}},
    }


def scenario_label(dataset: str, t_fix: float) -> str:
    return f"llama4/{dataset}/c8/m4/tfix-{threshold_tag(t_fix)}"


def write_report(
    path: Path,
    gains: list[dict[str, Any]],
    calibrations: list[dict[str, Any]],
    thresholds: list[float],
    gpu_counts: list[int],
    capacity_factor: float,
    capture_num_prompts: int,
    capture_max_tokens: int,
) -> None:
    gain_index = {
        (row["dataset"], float(row["t_fix"]), int(row["gpus"])): row for row in gains
    }
    calibration_index = {
        (row["dataset"], float(row["t_fix"])): row for row in calibrations
    }
    datasets = sorted({row["dataset"] for row in calibrations})
    display_gpus = [gpu for gpu in (2, 8, 16, 32) if gpu in gpu_counts]

    lines = [
        "# Llama-4 t_fix sweep on MATH-500 and ShareGPT",
        "",
        f"This report compares **{len(thresholds)} t_fix values** on "
        f"**{len(datasets)} datasets** at C/M 8/4. Communication behavior at "
        "2 GPUs is measured from matched inference traces. Post-balancing and "
        "larger topologies are deterministic trace-calibrated projections.",
        "",
        "All runs use `epsilon_high=1.0`, `t_fix_reference=top1`, "
        f"{capture_num_prompts} prompts, at most {capture_max_tokens} generated "
        "tokens, and the same 2-GPU expert-parallel configuration. The "
        "deployment topology is 2/4/8 GPUs on one node, then 8 GPUs per node "
        "across 2 and 4 nodes.",
        "",
        "`PB gain` is the percentage of communication-stage excess rank "
        "imbalance `(I - 1)` removed by post-balancing. `Comm gain` is the "
        "Top-k-to-LASER relative reduction in remote assignments. `PB "
        "cross-node Δ` is positive when post-balancing adds cross-node traffic.",
        "",
        "## Measured 2-GPU trace calibration",
        "",
        "| Dataset | t_fix | Clean Top-k | Clean LASER | Top-k remote | "
        "LASER remote | Comm gain | Top-k I | LASER I |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        for t_fix in thresholds:
            row = calibration_index[(dataset, t_fix)]
            lines.append(
                f"| {dataset} | {t_fix:g} | "
                f"{row['clean_baseline_records']} | "
                f"{row['clean_comm_records']} | "
                f"{row['measured_topk_remote_fraction_2gpu']:.3f} | "
                f"{row['measured_comm_remote_fraction_2gpu']:.3f} | "
                f"{measured_comm_gain(row):.1f}% | "
                f"{row['measured_topk_rank_imbalance_p50_2gpu']:.3f} | "
                f"{row['measured_comm_rank_imbalance_p50_2gpu']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## Direct comparison: t_fix 0.3 versus 0.4",
            "",
            "| Dataset | Topology | PB 0.3 | PB 0.4 | Comm 0.3 | Comm 0.4 | "
            "Inter-node 0.3 | Inter-node 0.4 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if 0.3 in thresholds and 0.4 in thresholds:
        for dataset in datasets:
            for gpu in display_gpus:
                low = gain_index[(dataset, 0.3, gpu)]
                high = gain_index[(dataset, 0.4, gpu)]
                if int(low["num_nodes"]) == 1:
                    low_inter = "—"
                    high_inter = "—"
                else:
                    low_inter = f"{low['comm_inter_node_reduction_pct_p50']:.1f}%"
                    high_inter = f"{high['comm_inter_node_reduction_pct_p50']:.1f}%"
                lines.append(
                    f"| {dataset} | {low['topology']} | "
                    f"{low['post_balance_excess_mitigation_pct_p50']:.1f}% | "
                    f"{high['post_balance_excess_mitigation_pct_p50']:.1f}% | "
                    f"{low['comm_remote_reduction_pct_p50']:.1f}% | "
                    f"{high['comm_remote_reduction_pct_p50']:.1f}% | "
                    f"{low_inter} | {high_inter} |"
                )
    else:
        lines.append("| _The requested sweep does not include both values._ |")

    lines.extend(
        [
            "",
            "## Full topology sweep",
            "",
            "| Dataset | t_fix | Topology | PB gain | Comm gain | Inter-node gain | "
            "Combined balance gain | PB cross-node Δ |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for dataset in datasets:
        for t_fix in thresholds:
            for gpu in display_gpus:
                row = gain_index[(dataset, t_fix, gpu)]
                if int(row["num_nodes"]) == 1:
                    inter = "—"
                    pb_cross_node = "—"
                else:
                    inter = f"{row['comm_inter_node_reduction_pct_p50']:.1f}%"
                    pb_cross_node = (
                        f"{row['post_balance_inter_node_cost_points_p50']:+.1f} pp"
                    )
                lines.append(
                    f"| {dataset} | {t_fix:g} | {row['topology']} | "
                    f"{row['post_balance_excess_mitigation_pct_p50']:.1f}% | "
                    f"{row['comm_remote_reduction_pct_p50']:.1f}% | "
                    f"{inter} | "
                    f"{row['combined_excess_mitigation_pct_p50']:.1f}% | "
                    f"{pb_cross_node} |"
                )

    lines.extend(
        [
            "",
            "## Routing-only optima",
            "",
            "These optima cover routing and balance metrics only. This capture "
            "does not score answer correctness or conversation quality, so a lower "
            "threshold with better locality is not automatically the best quality "
            "setting.",
            "",
        ]
    )
    for dataset in datasets:
        dataset_calibrations = [
            row for row in calibrations if row["dataset"] == dataset
        ]
        best_measured = max(dataset_calibrations, key=measured_comm_gain)
        eight_gpu_rows = [
            gain_index[(dataset, t_fix, 8)] for t_fix in thresholds if 8 in gpu_counts
        ]
        if eight_gpu_rows:
            best_joint = max(
                eight_gpu_rows,
                key=lambda row: math.sqrt(
                    max(
                        float(row["post_balance_excess_mitigation_pct_p50"]),
                        0.0,
                    )
                    * max(float(row["comm_remote_reduction_pct_p50"]), 0.0)
                ),
            )
            joint_text = (
                f" At 8 GPUs, the best geometric PB/communication trade-off "
                f"is t_fix={float(best_joint['t_fix']):g}: PB "
                f"{best_joint['post_balance_excess_mitigation_pct_p50']:.1f}% "
                f"and comm {best_joint['comm_remote_reduction_pct_p50']:.1f}%."
            )
        else:
            joint_text = ""
        lines.append(
            f"- {dataset}: the largest measured 2-GPU communication reduction "
            f"is at t_fix={float(best_measured['t_fix']):g} "
            f"({measured_comm_gain(best_measured):.1f}%).{joint_text}"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- Only the 2-GPU routing traces are measured. Larger topologies and "
            "all post-balance results are offline projections.",
            "- Every threshold is a separate inference run because routing changes "
            "the hidden-state trajectory. Top-k is the shared control trace.",
            "- The output-token cap makes this a routing study, not a full MATH-500 "
            "accuracy evaluation or a ShareGPT preference evaluation.",
            "- Post-balancing is modeled as capacity-driven and topology-unaware; "
            "the cross-node delta exposes the resulting locality trade-off.",
            "- The aggregate traces do not retain the number of candidates that "
            "survive each threshold. Post-balance replay therefore uses configured "
            "M=4 at every t_fix and does not separately model high-threshold "
            "candidate starvation.",
            "- Percent mitigation can be sensitive when the denominator's excess "
            "imbalance is close to zero; the method CSV retains absolute metrics.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    thresholds = list(dict.fromkeys(args.thresholds))
    if any(not 0.0 <= value <= 1.0 for value in thresholds):
        raise ValueError("Thresholds must be in [0, 1]")
    if args.capacity_factor < 1.0:
        raise ValueError("--capacity-factor must be >= 1")
    if not 0.0 < args.trace_fraction <= 1.0:
        raise ValueError("--trace-fraction must be in (0, 1]")
    if args.capture_num_prompts <= 0 or args.capture_max_tokens <= 0:
        raise ValueError("Capture prompt/token limits must be positive")
    requested_gpu_counts = set(args.gpu_counts)
    unsupported = requested_gpu_counts - set(DEPLOYMENT_TOPOLOGIES)
    if unsupported:
        raise ValueError(f"Unsupported topology GPU counts: {sorted(unsupported)}")
    gpu_counts = [gpu for gpu in DEPLOYMENT_TOPOLOGIES if gpu in requested_gpu_counts]

    baseline_dir = args.baseline_dir.resolve()
    trace_dir = args.trace_dir.resolve()
    raw_cache: dict[Path, list[dict[str, Any]]] = {}
    clean_cache: dict[Path, list[dict[str, Any]]] = {}
    hash_cache: dict[Path, str] = {}

    def load_clean(path: Path) -> list[dict[str, Any]]:
        if path not in raw_cache:
            raw_cache[path] = read_jsonl(path)
        if path not in clean_cache:
            clean_cache[path] = clean_trace_records(
                raw_cache[path],
                warmup_steps=args.warmup_steps,
                trace_fraction=args.trace_fraction,
            )
        return clean_cache[path]

    method_rows: list[dict[str, Any]] = []
    gain_rows: list[dict[str, Any]] = []
    calibrations: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []

    for dataset in args.datasets:
        baseline_name = f"llama4-{dataset}-topk_moe_chunked_log.jsonl"
        baseline_path = baseline_dir / baseline_name
        if not baseline_path.is_file():
            raise FileNotFoundError(baseline_path)
        baseline = load_clean(baseline_path)

        for t_fix in thresholds:
            comm_name = (
                f"llama4-{dataset}-laser-comm-only-8-4-"
                f"tfix-{threshold_tag(t_fix)}_moe_chunked_log.jsonl"
            )
            comm_path = trace_dir / comm_name
            if not comm_path.is_file():
                raise FileNotFoundError(comm_path)
            comm = load_clean(comm_path)
            spec = ModelSpec(
                name="llama4",
                num_experts=LLAMA4_SPEC["num_experts"],
                top_k=LLAMA4_SPEC["top_k"],
                max_candidates=LLAMA4_SPEC["max_candidates"],
                m_choices=LLAMA4_SPEC["m_choices"],
                moe_layers=LLAMA4_SPEC["moe_layers"],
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
                row["max_candidates"] = LLAMA4_SPEC["max_candidates"]
                row["m_choices"] = LLAMA4_SPEC["m_choices"]

            methods = [add_t_fix(row, t_fix) for row in summarize_methods(rows)]
            gains = [add_t_fix(row, t_fix) for row in summarize_gains(rows)]
            method_rows.extend(methods)
            gain_rows.extend(gains)

            calibration.update(
                {
                    "dataset": dataset,
                    "t_fix": t_fix,
                    "t_fix_reference": "top1",
                    "epsilon_high": 1.0,
                }
            )
            calibrations.append(calibration)

            for role, source_path, records in (
                ("topk", baseline_path, baseline),
                ("comm_cost", comm_path, comm),
            ):
                if source_path not in hash_cache:
                    hash_cache[source_path] = file_sha256(source_path)
                inventory.append(
                    {
                        "scenario": scenario_label(dataset, t_fix),
                        "model": "llama4",
                        "dataset": dataset,
                        "t_fix": t_fix,
                        "role": role,
                        "path": display_path(source_path),
                        "sha256": hash_cache[source_path],
                        "bytes": source_path.stat().st_size,
                        "raw_records": len(raw_cache[source_path]),
                        "clean_records": len(records),
                    }
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "tfix_method_summary.csv", method_rows)
    write_csv(args.out_dir / "tfix_gains.csv", gain_rows)
    write_csv(args.out_dir / "trace_inventory.csv", inventory)
    (args.out_dir / "calibration.json").write_text(
        json.dumps(calibrations, indent=2) + "\n", encoding="utf-8"
    )
    unique_sources = {
        row["path"]: {
            key: row[key]
            for key in ("path", "sha256", "bytes", "raw_records", "clean_records")
        }
        for row in inventory
    }
    metadata = {
        "kind": "llama4_tfix_trace_calibrated_projection",
        "model": "llama4",
        "datasets": args.datasets,
        "thresholds": thresholds,
        "epsilon_high": 1.0,
        "t_fix_reference": "top1",
        "max_candidates": LLAMA4_SPEC["max_candidates"],
        "m_choices": LLAMA4_SPEC["m_choices"],
        "gpu_counts": gpu_counts,
        "deployment_topologies": [
            {"gpus": gpu, **DEPLOYMENT_TOPOLOGIES[gpu]} for gpu in gpu_counts
        ],
        "capacity_factor": args.capacity_factor,
        "warmup_steps": args.warmup_steps,
        "trace_fraction": args.trace_fraction,
        "max_records_per_scenario": args.max_records_per_scenario,
        "capture_num_prompts": args.capture_num_prompts,
        "capture_max_tokens": args.capture_max_tokens,
        "source_traces": sorted(unique_sources.values(), key=lambda row: row["path"]),
        "assumptions": {
            "expert_distribution": "maximum_entropy_given_IL_and_2rank_mass",
            "comm_scale": "2gpu_fit_scaled_by_M_pool_local_availability",
            "post_balance": "per_source_candidate_limited_capacity_transport",
            "node_placement": "contiguous_EP_ranks_in_8_gpu_nodes",
            "inter_node_metric": "assignment_fraction_crossing_node_boundary",
        },
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_report(
        args.out_dir / "REPORT.md",
        gain_rows,
        calibrations,
        thresholds,
        gpu_counts,
        args.capacity_factor,
        args.capture_num_prompts,
        args.capture_max_tokens,
    )
    print(
        f"Wrote {len(calibrations)} threshold/dataset calibrations, "
        f"{len(gain_rows)} gain rows, and {len(method_rows)} method rows to "
        f"{args.out_dir}"
    )


if __name__ == "__main__":
    main()
