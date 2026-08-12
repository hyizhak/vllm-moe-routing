#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace-calibrated MoE routing scalability simulation.

The committed HumanEval logs contain per-launch expert imbalance and the
assignment split across two EP ranks.  This program uses those observations to
construct the maximum-entropy per-expert distribution consistent with each
launch, projects the distribution onto larger EP placements, and compares:

* ``topk``: score-only routing;
* ``comm_cost``: calibrated locality-aware routing; and
* ``comm_cost_post_balance``: locality-aware routing followed by the hard
  per-rank capacity cap used by LASER post-balancing.

The 2-GPU locality redirect rate is fitted independently for each model from
the measured top-k and comm-only HumanEval traffic.  At larger GPU counts it is
scaled by the probability that the model's M-wide candidate pool contains a
local expert.  The post-balance stage is a candidate-limited transportation
model: only traffic above the configured rank capacity is eligible, the moved
fraction is limited by the probability that the M-wide pool contains an
underloaded rank, and successful moves are placed in proportion to headroom.

This is an extrapolation, not a claim that 32 physical GPUs were measured.
The output metadata records source hashes and every modeling assumption.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_DIR = REPO_ROOT / "experiments" / "balancing_log"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "humaneval"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_experts: int
    top_k: int
    max_candidates: int
    m_choices: int
    moe_layers: int
    baseline_log: str
    comm_log: str


MODEL_SPECS = {
    "mixtral": ModelSpec(
        name="mixtral",
        num_experts=8,
        top_k=2,
        max_candidates=6,
        m_choices=5,
        moe_layers=32,
        baseline_log="mixtral-humaneval-topk_moe_chunked_log.jsonl",
        comm_log=("mixtral-humaneval-laser-comm-only-6-5_moe_chunked_log.jsonl"),
    ),
    "deepseek": ModelSpec(
        name="deepseek",
        num_experts=64,
        top_k=6,
        max_candidates=12,
        m_choices=9,
        moe_layers=27,
        baseline_log="deepseek-humaneval-topk_moe_chunked_log.jsonl",
        comm_log=("deepseek-humaneval-laser-comm-only-12-9_moe_chunked_log.jsonl"),
    ),
    "qwen": ModelSpec(
        name="qwen",
        num_experts=128,
        top_k=8,
        max_candidates=16,
        m_choices=12,
        moe_layers=48,
        baseline_log="qwen-humaneval-topk_moe_chunked_log.jsonl",
        comm_log=("qwen-humaneval-laser-comm-only-16-12_moe_chunked_log.jsonl"),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_SPECS),
        default=list(MODEL_SPECS),
    )
    parser.add_argument("--gpu-counts", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument(
        "--trace-fraction",
        type=float,
        default=0.6,
        help="Match the paper plotting window and exclude the draining tail.",
    )
    parser.add_argument(
        "--max-records-per-model",
        type=int,
        default=768,
        help="Deterministic stratified sample; 0 consumes every clean record.",
    )
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_number}") from exc
            if isinstance(record, dict):
                records.append(record)
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def infer_steps(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Infer a launch step independently for each logger EP rank."""
    last_layer: dict[int, int] = {}
    steps: dict[int, int] = defaultdict(int)
    output = []
    for original in records:
        record = dict(original)
        rank = int(record.get("gpu_node_rank", 0))
        layer = int(record.get("layer", -1))
        if rank in last_layer and layer <= last_layer[rank]:
            steps[rank] += 1
        last_layer[rank] = layer
        record["step"] = steps[rank]
        output.append(record)
    return output


def clean_trace_records(
    records: list[dict[str, Any]],
    *,
    warmup_steps: int,
    trace_fraction: float,
) -> list[dict[str, Any]]:
    records = infer_steps(records)
    max_step_by_rank: dict[int, int] = defaultdict(int)
    for record in records:
        rank = int(record.get("gpu_node_rank", 0))
        max_step_by_rank[rank] = max(max_step_by_rank[rank], record["step"])

    clean = []
    for record in records:
        rank = int(record.get("gpu_node_rank", 0))
        cutoff = int(max_step_by_rank[rank] * trace_fraction)
        counts = record.get("gpu_node_assignment_counts")
        total = float(record.get("laser_total_assignments", 0.0))
        if (
            record["step"] > warmup_steps
            and record["step"] <= cutoff
            and isinstance(counts, list)
            and len(counts) == 2
            and total > 0.0
            and math.isfinite(float(record.get("il", 0.0)))
        ):
            clean.append(record)
    if not clean:
        raise ValueError("Trace filtering removed every record")
    return clean


def stratified_sample(
    records: list[dict[str, Any]], maximum: int
) -> list[dict[str, Any]]:
    if maximum <= 0 or len(records) <= maximum:
        return records
    # Sort by input size first so uniform index sampling preserves the launch
    # size distribution, then use exact evenly-spaced indices (no RNG state).
    ordered = sorted(
        records,
        key=lambda r: (
            float(r.get("laser_total_assignments", 0.0)),
            int(r.get("layer", -1)),
            int(r.get("gpu_node_rank", 0)),
            int(r.get("step", 0)),
        ),
    )
    return [
        ordered[round(i * (len(ordered) - 1) / (maximum - 1))] for i in range(maximum)
    ]


def weighted_remote_fraction(records: Iterable[dict[str, Any]]) -> float:
    remote = 0.0
    total = 0.0
    for record in records:
        record_total = float(record.get("laser_total_assignments", 0.0))
        record_remote = record.get("laser_remote_assignments")
        if record_remote is None:
            fraction = float(record.get("laser_remote_fraction", 0.0))
            record_remote = fraction * record_total
        remote += float(record_remote)
        total += record_total
    return remote / total if total else 0.0


def record_rank_imbalance(record: dict[str, Any]) -> float:
    counts = [float(value) for value in record["gpu_node_assignment_counts"]]
    total = sum(counts)
    return max(counts) * len(counts) / total if total else 1.0


def quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return float("nan")
    position = (len(ordered) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    if lo == hi:
        return ordered[lo]
    weight = position - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def maximum_entropy_expert_distribution(
    record: dict[str, Any], spec: ModelSpec
) -> tuple[list[float], float]:
    """Fit per-expert mass to observed half split and max/mean imbalance.

    One expert carries the observed maximum mass and all unconstrained experts
    within each measured half share the remaining mass.  This is the least
    skewed (maximum-entropy) reconstruction supported by the old logs, which
    did not retain every expert count.
    """
    experts = spec.num_experts
    half = experts // 2
    counts = [max(float(value), 0.0) for value in record["gpu_node_assignment_counts"]]
    count_total = sum(counts)
    first_mass = counts[0] / count_total if count_total else 0.5
    masses = [first_mass, 1.0 - first_mass]
    hot_half = 0 if masses[0] >= masses[1] else 1
    target_hot = max(float(record["il"]) / experts, 1.0 / experts)
    # Sampling noise can make IL and the logged half mass microscopically
    # inconsistent.  Clamp to the feasible interval and report reconstructed
    # IL so this approximation remains auditable.
    minimum_hot = max(masses[0] / half, masses[1] / half)
    hot_probability = min(masses[hot_half], max(target_hot, minimum_hot))
    hot_start = hot_half * half
    hot_offset = (
        int(record.get("layer", 0)) * 131
        + int(record.get("step", 0)) * 17
        + int(record.get("gpu_node_rank", 0)) * 7
    ) % half
    hot_expert = hot_start + hot_offset

    probabilities = [0.0] * experts
    for group in (0, 1):
        begin = group * half
        end = begin + half
        if group == hot_half:
            remainder = max(masses[group] - hot_probability, 0.0)
            share = remainder / max(half - 1, 1)
            for expert in range(begin, end):
                probabilities[expert] = (
                    hot_probability if expert == hot_expert else share
                )
        else:
            share = masses[group] / half
            for expert in range(begin, end):
                probabilities[expert] = share

    norm = sum(probabilities)
    probabilities = [value / norm for value in probabilities]
    reconstructed_il = max(probabilities) * experts
    return probabilities, reconstructed_il


def expert_owners(
    num_experts: int,
    num_gpus: int,
    spread_replicas: bool = False,
) -> list[list[int]]:
    if num_gpus <= num_experts:
        if num_experts % num_gpus:
            raise ValueError(
                f"{num_experts} experts cannot be evenly placed on {num_gpus} GPUs"
            )
        experts_per_gpu = num_experts // num_gpus
        return [[expert // experts_per_gpu] for expert in range(num_experts)]
    if num_gpus % num_experts:
        raise ValueError(
            f"{num_gpus} GPUs cannot evenly replicate {num_experts} experts"
        )
    replicas = num_gpus // num_experts
    if spread_replicas:
        return [
            [expert + replica * num_experts for replica in range(replicas)]
            for expert in range(num_experts)
        ]
    return [
        list(range(expert * replicas, (expert + 1) * replicas))
        for expert in range(num_experts)
    ]


def baseline_conditional_flows(
    probabilities: list[float],
    num_gpus: int,
    gpus_per_node: int | None = None,
) -> list[list[float]]:
    """P(destination rank | source rank), with local replica affinity."""
    owners = expert_owners(
        len(probabilities),
        num_gpus,
        spread_replicas=gpus_per_node is not None,
    )
    flows = [[0.0] * num_gpus for _ in range(num_gpus)]
    for source in range(num_gpus):
        for probability, replicas in zip(probabilities, owners):
            preferred = replicas
            if gpus_per_node is not None:
                source_node = source // gpus_per_node
                node_local = [
                    rank for rank in replicas if rank // gpus_per_node == source_node
                ]
                if node_local:
                    preferred = node_local
            elif source in replicas:
                preferred = [source]
            share = probability / len(preferred)
            for destination in preferred:
                flows[source][destination] += share
    return flows


def local_candidate_probability(spec: ModelSpec, num_gpus: int) -> float:
    # At <=E ranks each source owns E/G experts; with replication each source
    # owns exactly one of E expert identities.
    local_expert_fraction = (
        1.0 / num_gpus if num_gpus <= spec.num_experts else 1.0 / spec.num_experts
    )
    return 1.0 - (1.0 - local_expert_fraction) ** spec.m_choices


def apply_comm_cost(
    conditional: list[list[float]], redirect_fraction: float
) -> list[list[float]]:
    """Redirect a calibrated fraction of remote assignments to source-local."""
    num_gpus = len(conditional)
    output = [[0.0] * num_gpus for _ in range(num_gpus)]
    for source, row in enumerate(conditional):
        for destination, value in enumerate(row):
            if destination == source:
                output[source][destination] += value
            else:
                moved = value * redirect_fraction
                output[source][destination] += value - moved
                output[source][source] += moved
    return output


def as_joint_flow(conditional: list[list[float]]) -> list[list[float]]:
    num_gpus = len(conditional)
    return [[value / num_gpus for value in row] for row in conditional]


def apply_post_balance(
    conditional: list[list[float]],
    capacity_factor: float,
    candidate_width: int | None = None,
) -> tuple[list[list[float]], float]:
    """Apply the production capacity contract to every source-rank launch.

    The CUDA post-balance kernel sees one source rank's routed token batch and
    caps its destination-rank counts.  Applying a cap only after aggregating
    all source ranks would incorrectly cancel the locality-induced skew.
    """
    num_gpus = len(conditional)
    capacity = capacity_factor / num_gpus
    output: list[list[float]] = []
    total_moved = 0.0
    for original in conditional:
        row = list(original)
        excesses = [max(value - capacity, 0.0) for value in row]
        removed = sum(excesses)
        if removed <= 1e-15:
            output.append(row)
            continue
        underloaded_ranks = sum(value < capacity - 1e-15 for value in row)
        if candidate_width is None:
            candidate_success = 1.0
        else:
            underloaded_fraction = underloaded_ranks / num_gpus
            candidate_success = 1.0 - (1.0 - underloaded_fraction) ** candidate_width
        movable = removed * candidate_success
        for rank, excess in enumerate(excesses):
            row[rank] -= excess * candidate_success
        headroom = [max(capacity - value, 0.0) for value in row]
        available = sum(headroom)
        if available + 1e-12 < movable:
            raise RuntimeError("Post-balance capacity has insufficient headroom")
        for rank, room in enumerate(headroom):
            row[rank] += movable * room / available
        # Normalize only floating-point residue; the transportation itself is
        # mass preserving.
        norm = sum(row)
        output.append([value / norm for value in row])
        total_moved += movable / num_gpus
    return output, total_moved


def flow_metrics(
    conditional: list[list[float]],
    top_k: int,
    gpus_per_node: int | None = None,
) -> dict[str, float]:
    num_gpus = len(conditional)
    if gpus_per_node is None:
        gpus_per_node = num_gpus
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be positive")
    joint = as_joint_flow(conditional)
    remote = 1.0 - sum(joint[rank][rank] for rank in range(num_gpus))
    inter_node = sum(
        joint[source][destination]
        for source in range(num_gpus)
        for destination in range(num_gpus)
        if source // gpus_per_node != destination // gpus_per_node
    )
    fanout = 0.0
    rank_imbalance = 0.0
    for row in conditional:
        rank_imbalance += max(row) * num_gpus
        # Assignment-independence approximation.  This is exact for iid
        # assignments and close for top-k without replacement when E >> k.
        fanout += sum(1.0 - (1.0 - max(min(p, 1.0), 0.0)) ** top_k for p in row)
    fanout /= num_gpus
    rank_imbalance /= num_gpus
    return {
        "rank_imbalance": rank_imbalance,
        "remote_fraction": remote,
        "intra_node_remote_fraction": max(remote - inter_node, 0.0),
        "inter_node_fraction": inter_node,
        "token_fanout": fanout,
    }


def simulate_model(
    spec: ModelSpec,
    baseline_records: list[dict[str, Any]],
    comm_records: list[dict[str, Any]],
    gpu_counts: list[int],
    capacity_factor: float,
    max_records: int,
    gpus_per_node: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    measured_topk_remote = weighted_remote_fraction(baseline_records)
    measured_comm_remote = weighted_remote_fraction(comm_records)
    redirect_at_two = max(
        0.0,
        min(1.0, 1.0 - measured_comm_remote / max(measured_topk_remote, 1e-12)),
    )
    candidate_at_two = local_candidate_probability(spec, 2)
    sampled = stratified_sample(baseline_records, max_records)
    rows: list[dict[str, Any]] = []
    reconstructed_ils = []

    for trace_index, record in enumerate(sampled):
        expert_probabilities, reconstructed_il = maximum_entropy_expert_distribution(
            record, spec
        )
        reconstructed_ils.append(reconstructed_il)
        tokens = float(record["laser_total_assignments"]) / spec.top_k
        for num_gpus in gpu_counts:
            base = baseline_conditional_flows(
                expert_probabilities,
                num_gpus,
                gpus_per_node=gpus_per_node,
            )
            availability = local_candidate_probability(spec, num_gpus)
            redirect = min(
                1.0,
                redirect_at_two * availability / max(candidate_at_two, 1e-12),
            )
            comm = apply_comm_cost(base, redirect)
            post, moved = apply_post_balance(
                comm, capacity_factor, candidate_width=spec.m_choices
            )

            for method, conditional, redirected in (
                ("topk", base, 0.0),
                ("comm_cost", comm, redirect),
                ("comm_cost_post_balance", post, moved),
            ):
                metric = flow_metrics(
                    conditional,
                    spec.top_k,
                    gpus_per_node=gpus_per_node,
                )
                rows.append(
                    {
                        "model": spec.name,
                        "gpus": num_gpus,
                        "method": method,
                        "trace_index": trace_index,
                        "step": int(record["step"]),
                        "layer": int(record["layer"]),
                        "logger_rank": int(record.get("gpu_node_rank", 0)),
                        "tokens_per_launch": tokens,
                        "observed_expert_imbalance": float(record["il"]),
                        "reconstructed_expert_imbalance": reconstructed_il,
                        "local_candidate_probability": availability,
                        "comm_redirect_fraction": redirect if method != "topk" else 0.0,
                        "post_balance_moved_fraction": (
                            moved if method == "comm_cost_post_balance" else 0.0
                        ),
                        **metric,
                    }
                )

    calibration = {
        "model": spec.name,
        "dataset": "humaneval",
        "num_experts": spec.num_experts,
        "top_k": spec.top_k,
        "max_candidates": spec.max_candidates,
        "m_choices": spec.m_choices,
        "moe_layers": spec.moe_layers,
        "clean_baseline_records": len(baseline_records),
        "clean_comm_records": len(comm_records),
        "simulated_trace_records": len(sampled),
        "measured_topk_remote_fraction_2gpu": measured_topk_remote,
        "measured_comm_remote_fraction_2gpu": measured_comm_remote,
        "fitted_remote_redirect_fraction_2gpu": redirect_at_two,
        "local_candidate_probability_2gpu": candidate_at_two,
        "measured_topk_rank_imbalance_p50_2gpu": quantile(
            (record_rank_imbalance(r) for r in baseline_records), 0.5
        ),
        "measured_comm_rank_imbalance_p50_2gpu": quantile(
            (record_rank_imbalance(r) for r in comm_records), 0.5
        ),
        "projected_comm_rank_imbalance_p50_2gpu": quantile(
            (
                float(row["rank_imbalance"])
                for row in rows
                if row["gpus"] == 2 and row["method"] == "comm_cost"
            ),
            0.5,
        ),
        "tokens_per_launch": {
            "p05": quantile(
                (float(r["laser_total_assignments"]) / spec.top_k for r in sampled),
                0.05,
            ),
            "p50": quantile(
                (float(r["laser_total_assignments"]) / spec.top_k for r in sampled),
                0.50,
            ),
            "p95": quantile(
                (float(r["laser_total_assignments"]) / spec.top_k for r in sampled),
                0.95,
            ),
            "max": max(
                float(r["laser_total_assignments"]) / spec.top_k for r in sampled
            ),
        },
        "observed_expert_imbalance_p50": quantile(
            (float(r["il"]) for r in sampled), 0.5
        ),
        "reconstructed_expert_imbalance_p50": quantile(reconstructed_ils, 0.5),
    }
    return rows, calibration


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["gpus"], row["method"])].append(row)

    summary = []
    metrics = (
        "rank_imbalance",
        "remote_fraction",
        "token_fanout",
        "post_balance_moved_fraction",
        "tokens_per_launch",
    )
    for (model, gpus, method), group in sorted(grouped.items()):
        record: dict[str, Any] = {
            "model": model,
            "gpus": gpus,
            "method": method,
            "samples": len(group),
        }
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            for label, q in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95)):
                record[f"{metric}_{label}"] = quantile(values, q)
        summary.append(record)
    return summary


def mitigation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keyed = {
        (row["model"], row["gpus"], row["trace_index"], row["method"]): row
        for row in rows
    }
    values: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    traces = sorted({(r["model"], r["gpus"], r["trace_index"]) for r in rows})
    for model, gpus, trace_index in traces:
        topk = keyed[(model, gpus, trace_index, "topk")]
        method = keyed[(model, gpus, trace_index, "comm_cost_post_balance")]
        base_imbalance = float(topk["rank_imbalance"])
        method_imbalance = float(method["rank_imbalance"])
        if base_imbalance > 1.0 + 1e-12:
            imbalance_mitigation = (
                (base_imbalance - method_imbalance) / (base_imbalance - 1.0) * 100.0
            )
        else:
            imbalance_mitigation = 0.0
        remote = float(topk["remote_fraction"])
        fanout = float(topk["token_fanout"])
        values[(model, gpus)]["imbalance_excess_mitigation_pct"].append(
            imbalance_mitigation
        )
        values[(model, gpus)]["remote_reduction_pct"].append(
            (remote - float(method["remote_fraction"])) / max(remote, 1e-12) * 100
        )
        values[(model, gpus)]["fanout_reduction_pct"].append(
            (fanout - float(method["token_fanout"])) / max(fanout, 1e-12) * 100
        )

    output = []
    for (model, gpus), metrics in sorted(values.items()):
        record: dict[str, Any] = {"model": model, "gpus": gpus}
        for metric, samples in metrics.items():
            for label, q in (("p05", 0.05), ("p50", 0.5), ("p95", 0.95)):
                record[f"{metric}_{label}"] = quantile(samples, q)
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    summary: list[dict[str, Any]],
    mitigation: list[dict[str, Any]],
    calibrations: list[dict[str, Any]],
    capacity_factor: float,
) -> None:
    index = {(r["model"], r["gpus"], r["method"]): r for r in summary}
    mit_index = {(r["model"], r["gpus"]): r for r in mitigation}
    lines = [
        "# HumanEval routing scalability simulation",
        "",
        "These are trace-calibrated projections, not measurements on 4–32 GPUs. "
        "The intervals are p05–p95 variation across measured HumanEval launches; "
        "they are not statistical confidence intervals.",
        "",
        "Matched CUDA overhead measurements: "
        "[overhead/OVERHEAD.md](overhead/OVERHEAD.md).",
        "",
        "## Central projection",
        "",
        "`I` is destination-GPU max/mean load within a source-rank dispatch, "
        "averaged over source ranks (1.0 is ideal and matches the logging/"
        "post-balance scope). `Remote` is the assignment-level remote fraction. "
        "`Fan-out` is the expected number of destination GPUs touched by one token.",
        "",
        "| Model | GPUs | Top-k I | Ours I | Top-k remote | Ours remote | "
        "Top-k fan-out | Ours fan-out | Excess-I mitigated (negative=worse) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for calibration in calibrations:
        model = calibration["model"]
        gpu_counts = sorted({r["gpus"] for r in summary if r["model"] == model})
        for gpus in gpu_counts:
            base = index[(model, gpus, "topk")]
            ours = index[(model, gpus, "comm_cost_post_balance")]
            mit = mit_index[(model, gpus)]
            lines.append(
                f"| {model} | {gpus} | {base['rank_imbalance_p50']:.3f} | "
                f"{ours['rank_imbalance_p50']:.3f} | "
                f"{base['remote_fraction_p50']:.3f} | "
                f"{ours['remote_fraction_p50']:.3f} | "
                f"{base['token_fanout_p50']:.3f} | "
                f"{ours['token_fanout_p50']:.3f} | "
                f"{mit['imbalance_excess_mitigation_pct_p50']:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## Key findings",
            "",
        ]
    )
    for calibration in calibrations:
        model = calibration["model"]
        low_base = index[(model, 2, "topk")]
        low_ours = index[(model, 2, "comm_cost_post_balance")]
        high_base = index[(model, 32, "topk")]
        high_ours = index[(model, 32, "comm_cost_post_balance")]
        high_mit = mit_index[(model, 32)]
        low_remote_points = 100.0 * (
            low_base["remote_fraction_p50"] - low_ours["remote_fraction_p50"]
        )
        high_remote_points = 100.0 * (
            high_base["remote_fraction_p50"] - high_ours["remote_fraction_p50"]
        )
        high_fanout_delta = (
            high_ours["token_fanout_p50"] - high_base["token_fanout_p50"]
        )
        lines.append(
            f"- **{model.capitalize()}:** at 32 GPUs, post-balance removes "
            f"{high_mit['imbalance_excess_mitigation_pct_p50']:.1f}% of "
            f"top-k's excess rank imbalance. The baseline-minus-ours remote "
            f"delta is {low_remote_points:+.1f} percentage points at 2 GPUs "
            f"and {high_remote_points:+.1f} points at 32 GPUs (positive is "
            f"better); 32-GPU fan-out "
            f"changes by {high_fanout_delta:+.3f} ranks/token."
        )
    lines.extend(
        [
            "",
            "The balance result strengthens with scale, but the communication result "
            "does not: a fixed-width candidate pool is progressively less likely to "
            "contain a source-local expert, and the hard cap can spend locality to "
            "repair overload. The data therefore supports a strong balance claim, "
            "not a blanket claim that every communication metric improves at 32 GPUs.",
            "",
        ]
    )

    lines.extend(
        [
            "## Calibration evidence",
            "",
            "| Model | Clean top-k launches | HumanEval tokens/launch p05/p50/p95 | "
            "Measured top-k remote (2 GPU) | Measured comm-cost remote (2 GPU) | "
            "Measured/projected comm I | Fitted remote redirects |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for calibration in calibrations:
        tokens = calibration["tokens_per_launch"]
        lines.append(
            f"| {calibration['model']} | {calibration['clean_baseline_records']} | "
            f"{tokens['p05']:.0f}/{tokens['p50']:.0f}/{tokens['p95']:.0f} | "
            f"{calibration['measured_topk_remote_fraction_2gpu']:.3f} | "
            f"{calibration['measured_comm_remote_fraction_2gpu']:.3f} | "
            f"{calibration['measured_comm_rank_imbalance_p50_2gpu']:.3f}/"
            f"{calibration['projected_comm_rank_imbalance_p50_2gpu']:.3f} | "
            f"{calibration['fitted_remote_redirect_fraction_2gpu']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## Fairness and interpretation",
            "",
            f"- Both methods see the same reconstructed expert distribution and "
            f"the same HumanEval launch. Post-balancing uses a {capacity_factor:.2f}× "
            "per-rank capacity and considers only assignments above that cap.",
            "- The old logs retain the maximum expert load and the two-rank split, "
            "not all expert counts. We therefore use the maximum-entropy distribution "
            "consistent with both observations. This is a conservative skew model.",
            "- Larger-scale comm-cost efficacy is reduced by candidate availability: "
            "the fitted 2-GPU redirect rate is multiplied by the ratio of the M-wide "
            "pool's local-candidate probability at the target scale versus 2 GPUs.",
            "- Post-balance is also candidate-limited: excess traffic moves only with "
            "the modeled probability that an M-wide pool contains an underloaded "
            "rank. Unsuccessful excess stays on its original rank, matching the "
            "production kernel's best-effort contract.",
            "- Mixtral has only 8 experts. At 16/32 GPUs this simulation evenly "
            "replicates each expert 2×/4× and gives the score-only baseline local-"
            "replica affinity. Those points are replicated-EP projections, not pure "
            "one-expert-owner EP configurations.",
            "- Fan-out uses the standard conditional-assignment independence "
            "approximation. It is most accurate for DeepSeek/Qwen (E much larger than "
            "top-k) and mildly conservative for Mixtral's E=8, top-k=2 case.",
            "- This simulation covers routing traffic and balance, not end-to-end "
            "throughput. Kernel overhead is reported separately from measured CUDA "
            "microbenchmarks.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def make_plots(out_dir: Path, summary: list[dict[str, Any]]) -> None:
    import os
    import sys

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/vllm_scalability_mpl_cache")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(REPO_ROOT))
    from experiments.utils.plot_style import (
        BASELINE_COLOR,
        IAGG_LINEWIDTH,
        IAGG_MARKERSIZE,
        LASER_COMM_COLOR,
        MARKER_EDGECOLOR,
        MARKER_EDGEWIDTH,
        set_plot_style,
    )

    set_plot_style(
        plt,
        rc_params={
            "font.size": 13,
            "axes.titlesize": 17,
            "axes.labelsize": 16,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
        },
    )
    methods = {
        "topk": ("Top-k", BASELINE_COLOR, "o"),
        "comm_cost_post_balance": (
            "Comm-cost + post-balance",
            LASER_COMM_COLOR,
            "s",
        ),
    }
    metrics = (
        ("rank_imbalance", "GPU load imbalance (max / mean)"),
        ("remote_fraction", "Remote assignment fraction"),
        ("token_fanout", "Token destination fan-out"),
    )
    for model in MODEL_SPECS:
        model_rows = [row for row in summary if row["model"] == model]
        if not model_rows:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.2))
        for axis, (metric, ylabel) in zip(axes, metrics):
            for method, (label, color, marker) in methods.items():
                selected = sorted(
                    (row for row in model_rows if row["method"] == method),
                    key=lambda row: row["gpus"],
                )
                x = [row["gpus"] for row in selected]
                center = [row[f"{metric}_p50"] for row in selected]
                low = [row[f"{metric}_p05"] for row in selected]
                high = [row[f"{metric}_p95"] for row in selected]
                axis.plot(
                    x,
                    center,
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=IAGG_LINEWIDTH,
                    markersize=IAGG_MARKERSIZE,
                    markeredgecolor=MARKER_EDGECOLOR,
                    markeredgewidth=MARKER_EDGEWIDTH,
                )
                axis.fill_between(x, low, high, color=color, alpha=0.13)
            axis.set_xscale("log", base=2)
            axis.set_xticks([2, 4, 8, 16, 32])
            axis.set_xticklabels(["2", "4", "8", "16", "32"])
            axis.set_xlabel("GPUs")
            axis.set_ylabel(ylabel)
            axis.grid(True, alpha=0.25)
        axes[0].legend(frameon=False)
        fig.suptitle(
            f"{model.capitalize()} — HumanEval trace-calibrated projection",
            fontsize=20,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(
            out_dir / f"{model}_scalability.png",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        fig.savefig(
            out_dir / f"{model}_scalability.pdf",
            bbox_inches="tight",
            pad_inches=0.02,
        )
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if not (args.capacity_factor >= 1.0):
        raise ValueError("--capacity-factor must be >= 1.0")
    if not (0.0 < args.trace_fraction <= 1.0):
        raise ValueError("--trace-fraction must be in (0, 1]")
    if any(gpu < 2 or gpu & (gpu - 1) for gpu in args.gpu_counts):
        raise ValueError("GPU counts must be powers of two >= 2")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    calibrations = []
    sources = []
    for model in args.models:
        spec = MODEL_SPECS[model]
        baseline_path = args.log_dir / spec.baseline_log
        comm_path = args.log_dir / spec.comm_log
        baseline = clean_trace_records(
            read_jsonl(baseline_path),
            warmup_steps=args.warmup_steps,
            trace_fraction=args.trace_fraction,
        )
        comm = clean_trace_records(
            read_jsonl(comm_path),
            warmup_steps=args.warmup_steps,
            trace_fraction=args.trace_fraction,
        )
        rows, calibration = simulate_model(
            spec,
            baseline,
            comm,
            sorted(set(args.gpu_counts)),
            args.capacity_factor,
            args.max_records_per_model,
        )
        all_rows.extend(rows)
        calibrations.append(calibration)
        for role, source_path in (("topk", baseline_path), ("comm_cost", comm_path)):
            sources.append(
                {
                    "model": model,
                    "role": role,
                    "path": str(source_path.relative_to(REPO_ROOT)),
                    "sha256": file_sha256(source_path),
                    "bytes": source_path.stat().st_size,
                }
            )

    summary = summarize_rows(all_rows)
    mitigation = mitigation_rows(all_rows)
    write_csv(args.out_dir / "trace_samples.csv", all_rows)
    write_csv(args.out_dir / "scalability_summary.csv", summary)
    write_csv(args.out_dir / "mitigation_summary.csv", mitigation)
    (args.out_dir / "calibration.json").write_text(
        json.dumps(calibrations, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "kind": "trace_calibrated_projection",
        "dataset": "HumanEval",
        "gpu_counts": sorted(set(args.gpu_counts)),
        "capacity_factor": args.capacity_factor,
        "warmup_steps": args.warmup_steps,
        "trace_fraction": args.trace_fraction,
        "max_records_per_model": args.max_records_per_model,
        "source_logs": sources,
        "assumptions": {
            "expert_distribution": "maximum_entropy_given_IL_and_2rank_mass",
            "placement_at_or_below_E": "linear_unique_owner",
            "placement_above_E": "even_replication_with_local_replica_affinity",
            "comm_scale": "2gpu_fit_scaled_by_M_pool_local_availability",
            "post_balance": "per_source_candidate_limited_capacity_transport",
            "token_fanout": "conditional_iid_assignment_approximation",
            "uncertainty_band": "p05_p95_across_humaneval_launch_records",
        },
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown(
        args.out_dir / "REPORT.md",
        summary,
        mitigation,
        calibrations,
        args.capacity_factor,
    )
    if not args.no_plots:
        make_plots(args.out_dir, summary)
    print(f"Wrote {len(all_rows):,} trace projections to {args.out_dir}")


if __name__ == "__main__":
    main()
