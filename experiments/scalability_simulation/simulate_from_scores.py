#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministically replay Top-k and LASER from captured router logits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.utils.laser_common import MODEL_ROUTING_CONFIGS  # noqa: E402

# The simulator's default capture. `humaneval-bs256` is the serving-matched one:
# the profiling-ll-pb-ep8sim workload exactly -- 512 prompts (both DP ranks'
# sha256-verified shards), greedy, ignore_eos, 256 new tokens, prefix caching
# off, ~251 synchronized 512-row decode launches per layer. It replaced
# `humaneval` (164 prompts, 64 new tokens, one wide prefill launch per layer) as
# the default because every routing statistic the sweeps report is a property of
# the row population, and the served population is the one the serving-side
# figures are measured against. score_traces/README.md documents both and
# carries the regenerate command; the captures themselves are untracked.
SERVING_TRACES = THIS_DIR / "score_traces" / "humaneval-bs256"
PREFILL_TRACES = THIS_DIR / "score_traces" / "humaneval"
DEFAULT_TRACES = SERVING_TRACES


def resolve_trace_dir(path: Path) -> Path:
    """Fail with the regenerate command rather than a bare FileNotFoundError.

    The capture payloads are GBs and untracked, so a fresh clone has the scripts
    but not the traces. Point people at README.md instead of a stack trace.
    """
    if any(path.glob("*/rank*-pid*.jsonl")):
        return path
    raise SystemExit(
        f"No capture at {path}.\n"
        "The score traces are local-only (GBs of float32, untracked). "
        "Regenerate with the command for this directory in\n"
        f"  {THIS_DIR / 'score_traces' / 'README.md'}\n"
        "or point --trace-dir at a capture you already have."
    )
DEFAULT_RESULTS = THIS_DIR / "results" / "humaneval_score_replay"
GPU_COUNTS = (2, 4, 8, 16, 32)
METHODS = (
    "topk",
    "laser_comm",
    "laser_comm_post_balance",
    "topk_post_balance",
)
METHOD_LABELS = {
    "topk": "Top-k",
    "laser_comm": "LASER comm",
    "laser_comm_post_balance": "LASER combined",
    "topk_post_balance": "LASER load",
}
METRICS = (
    "global_imbalance",
    "dispatch_imbalance",
    "remote_fraction",
    "token_fanout",
    "score_mass_ratio",
    "topk_assignment_retention",
    "moved_fraction",
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    experts: int
    top_k: int
    max_candidates: int
    m_choices: int


MODEL_SHAPES = {
    "mixtral": (8, 2),
    "deepseek": (64, 6),
    "qwen": (128, 8),
}
MODEL_M_VALUES = {
    model: tuple(
        int(value) for value in MODEL_ROUTING_CONFIGS[model]["candidate_m_values"]
    )
    for model in MODEL_SHAPES
}
MODEL_SPECS = {
    model: ModelSpec(
        model,
        experts,
        top_k,
        int(MODEL_ROUTING_CONFIGS[model]["laser_common_params"]["max_candidates"]),
        max(MODEL_M_VALUES[model]),
    )
    for model, (experts, top_k) in MODEL_SHAPES.items()
}

UINT64_MASK = (1 << 64) - 1
UINT32_MASK = np.uint64((1 << 32) - 1)
GOLDEN64 = np.uint64(0x9E3779B97F4A7C15)
MIX64_1 = np.uint64(0xBF58476D1CE4E5B9)
MIX64_2 = np.uint64(0x94D049BB133111EB)
ROW_MIX64 = np.uint64(0xFF51AFD7ED558CCD)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--gpu-counts", type=int, nargs="+", default=list(GPU_COUNTS))
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument(
        "--max-launches-per-model",
        type=int,
        default=0,
        help="Zero replays every captured launch.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ScoreTrace:
    def __init__(self, model_dir: Path):
        index_paths = sorted(model_dir.glob("rank*-pid*.jsonl"))
        if len(index_paths) != 1:
            raise ValueError(
                f"Expected one score index in {model_dir}, got {index_paths}"
            )
        self.index_path = index_paths[0]
        self.binary_path = self.index_path.with_suffix(".f32")
        if not self.binary_path.exists():
            raise FileNotFoundError(self.binary_path)
        self.records = [
            json.loads(line)
            for line in self.index_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        self.values = np.memmap(self.binary_path, dtype=np.float32, mode="r")
        indexed_bytes = sum(int(record["byte_length"]) for record in self.records)
        if indexed_bytes != self.binary_path.stat().st_size:
            raise ValueError(
                f"Index/binary size mismatch in {model_dir}: "
                f"{indexed_bytes} != {self.binary_path.stat().st_size}"
            )

    def launches(self, maximum: int = 0) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
        records = self.records if maximum <= 0 else self.records[:maximum]
        for record in records:
            start = int(record["byte_offset"]) // np.dtype(np.float32).itemsize
            count = int(record["rows"]) * int(record["experts"])
            logits = np.asarray(self.values[start : start + count]).reshape(
                int(record["rows"]), int(record["experts"])
            )
            yield record, logits


def probabilities(logits: np.ndarray, scoring_func: str) -> np.ndarray:
    values = logits.astype(np.float32, copy=False)
    if scoring_func == "softmax":
        shifted = values - values.max(axis=1, keepdims=True)
        numerator = np.exp(shifted).astype(np.float32, copy=False)
        return numerator / numerator.sum(axis=1, keepdims=True)
    if scoring_func == "sigmoid":
        return 1.0 / (1.0 + np.exp(-values))
    raise ValueError(f"Unsupported scoring function {scoring_func!r}")


def stable_topk(values: np.ndarray, top_k: int) -> np.ndarray:
    return np.argsort(-values, axis=1, kind="stable")[:, :top_k]


def laser_generated_subsample_noise(
    num_rows: int,
    max_candidates: int,
    *,
    seed: int,
    sequence: int,
) -> np.ndarray:
    """Reproduce the production generated C-to-M hash on logical row order.

    Production obtains each row seed from an atomic device counter. Offline
    replay deterministically derives the launch's counter base from
    ``seed``/``sequence`` and then uses the same row/candidate diffusion and
    SplitMix64 finalizer as the CUDA kernel.
    """
    rows = np.arange(num_rows, dtype=np.uint64)
    candidates = np.arange(max_candidates, dtype=np.uint64)
    seed64 = np.uint64(seed & UINT64_MASK)
    sequence64 = np.uint64(sequence & UINT64_MASK)
    launch_offset = np.multiply(sequence64, GOLDEN64, dtype=np.uint64)
    launch_base = np.add(seed64, launch_offset, dtype=np.uint64)
    row_seed = np.add(launch_base, rows, dtype=np.uint64)
    row_seed = np.add(row_seed, GOLDEN64, dtype=np.uint64)
    row_term = np.multiply(
        np.add(rows, GOLDEN64, dtype=np.uint64),
        ROW_MIX64,
        dtype=np.uint64,
    )
    candidate_term = np.multiply(
        np.add(candidates, MIX64_1, dtype=np.uint64),
        MIX64_2,
        dtype=np.uint64,
    )
    mixed = row_seed[:, None] ^ row_term[:, None] ^ candidate_term[None, :]
    mixed ^= mixed >> np.uint64(30)
    mixed = np.multiply(mixed, MIX64_1, dtype=np.uint64)
    mixed ^= mixed >> np.uint64(27)
    mixed = np.multiply(mixed, MIX64_2, dtype=np.uint64)
    mixed ^= mixed >> np.uint64(31)
    bits = ((mixed & UINT32_MASK) >> np.uint64(8)).astype(np.uint32)
    return bits.astype(np.float32) * np.float32(2.0**-24)


def native_topk_ids(
    probs: np.ndarray, record: dict[str, Any], top_k: int
) -> np.ndarray:
    num_groups = int(record.get("num_expert_group") or 1)
    top_groups = int(record.get("topk_group") or 1)
    if not record.get("use_grouped_topk") or num_groups <= 1:
        return stable_topk(probs, top_k)

    rows, experts = probs.shape
    if experts % num_groups:
        raise ValueError(f"{experts} experts do not divide {num_groups} groups")
    bias = record.get("e_score_correction_bias")
    choice = probs if bias is None else probs + np.asarray(bias, dtype=np.float32)
    grouped = choice.reshape(rows, num_groups, experts // num_groups)
    if bias is None:
        group_scores = grouped.max(axis=2)
    else:
        group_scores = np.sort(grouped, axis=2)[:, :, -2:].sum(axis=2)
    selected_groups = stable_topk(group_scores, top_groups)
    mask = np.zeros((rows, num_groups), dtype=bool)
    np.put_along_axis(mask, selected_groups, True, axis=1)
    expert_mask = np.repeat(mask, experts // num_groups, axis=1)
    return stable_topk(np.where(expert_mask, choice, -np.inf), top_k)


def laser_candidate_subset(
    probs: np.ndarray,
    spec: ModelSpec,
    *,
    t_fix: float,
    seed: int,
    sequence: int,
) -> np.ndarray:
    """Reproduce score-thresholded C candidates and seeded C-to-M choice."""
    ordered = stable_topk(probs, spec.max_candidates)
    candidate_probs = np.take_along_axis(probs, ordered, axis=1)
    threshold = candidate_probs[:, :1] * t_fix
    positions = np.arange(spec.max_candidates)[None, :]
    valid = (positions < spec.top_k) | (candidate_probs >= threshold)

    noise = laser_generated_subsample_noise(
        probs.shape[0],
        spec.max_candidates,
        seed=seed,
        sequence=sequence,
    )
    noise = np.where(valid, noise, -np.inf)
    subset = np.full((probs.shape[0], spec.m_choices), -1, dtype=np.int32)
    for row in range(probs.shape[0]):
        count = int(valid[row].sum())
        if count <= spec.m_choices:
            chosen_positions = np.flatnonzero(valid[row])
        else:
            chosen_positions = np.argsort(-noise[row], kind="stable")[: spec.m_choices]
        chosen_ids = ordered[row, chosen_positions]
        subset[row, : len(chosen_ids)] = chosen_ids
    return subset


def linear_expert_ranks(num_experts: int, num_ranks: int) -> np.ndarray:
    """Map each expert once, linearly; G>E therefore leaves empty ranks."""
    return np.floor(
        np.arange(num_experts, dtype=np.float64) * num_ranks / num_experts
    ).astype(np.int32)


def virtual_source_ranks(rows: int, num_ranks: int, seed: int) -> np.ndarray:
    offset = seed % num_ranks
    return (np.arange(rows, dtype=np.int32) + offset) % num_ranks


def laser_comm_ids(
    probs: np.ndarray,
    subset: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    top_k: int,
    native_ids: np.ndarray | None = None,
    epsilon_high: float = 1.0,
) -> np.ndarray:
    """Communication-only LASER with incremental remote-peer fan-out cost."""
    output = np.empty((probs.shape[0], top_k), dtype=np.int32)
    for row in range(probs.shape[0]):
        candidates = subset[row][subset[row] >= 0].tolist()
        opened: set[int] = set()
        source = int(sources[row])
        for slot in range(top_k):
            best = min(
                candidates,
                key=lambda expert: (
                    int(expert_ranks[expert] != source)
                    + int(
                        slot > 0
                        and expert_ranks[expert] != source
                        and int(expert_ranks[expert]) not in opened
                    ),
                    -float(probs[row, expert]),
                    expert,
                ),
            )
            output[row, slot] = best
            opened.add(int(expert_ranks[best]))
            candidates.remove(best)
    if native_ids is not None:
        native_mass = np.take_along_axis(probs, native_ids, axis=1).sum(axis=1)
        use_laser = native_mass < epsilon_high
        output = np.where(use_laser[:, None], output, native_ids)
    return output


def post_balance_ids(
    initial_ids: np.ndarray,
    probs: np.ndarray,
    subset: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    capacity_factor: float,
) -> tuple[np.ndarray, int]:
    """Deterministic row-order replay of the production best-effort contract."""
    output = initial_ids.copy()
    moved = 0
    top_k = output.shape[1]
    for token_source in range(num_ranks):
        token_rows = np.flatnonzero(sources == token_source)
        if not len(token_rows):
            continue
        destination_ranks = expert_ranks[output[token_rows]].reshape(-1)
        loads = np.bincount(destination_ranks, minlength=num_ranks).astype(np.int64)
        capacity = math.ceil(capacity_factor * len(token_rows) * top_k / num_ranks)
        for row in token_rows:
            # Kernel tie-break: equal weights consider the larger slot first.
            slots = sorted(
                range(top_k),
                key=lambda slot: (float(probs[row, output[row, slot]]), -slot),
            )
            for slot in slots:
                current = int(output[row, slot])
                overloaded_rank = int(expert_ranks[current])
                if loads[overloaded_rank] <= capacity:
                    continue
                selected = set(map(int, output[row]))
                eligible = []
                for candidate in subset[row]:
                    candidate = int(candidate)
                    if candidate < 0 or candidate in selected:
                        continue
                    destination = int(expert_ranks[candidate])
                    if destination == overloaded_rank or loads[destination] >= capacity:
                        continue
                    eligible.append(candidate)
                if not eligible:
                    continue
                replacement = min(
                    eligible,
                    key=lambda expert: (
                        int(loads[expert_ranks[expert]]),
                        -float(probs[row, expert]),
                        expert,
                    ),
                )
                destination = int(expert_ranks[replacement])
                loads[overloaded_rank] -= 1
                loads[destination] += 1
                output[row, slot] = replacement
                moved += 1
    return output, moved


def routing_metrics(
    ids: np.ndarray,
    probs: np.ndarray,
    native_ids: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    moved: int,
) -> dict[str, float]:
    destination_ranks = expert_ranks[ids]
    rank_load = np.bincount(destination_ranks.reshape(-1), minlength=num_ranks)
    mean_load = ids.size / num_ranks
    global_imbalance = float(rank_load.max() / mean_load)

    dispatch_values = []
    for source in range(num_ranks):
        mask = sources == source
        if not mask.any():
            continue
        source_load = np.bincount(
            destination_ranks[mask].reshape(-1), minlength=num_ranks
        )
        dispatch_values.append(
            float(source_load.max() / (int(mask.sum()) * ids.shape[1] / num_ranks))
        )
    dispatch_imbalance = float(np.mean(dispatch_values))
    remote = float(np.mean(destination_ranks != sources[:, None]))
    fanout = float(np.mean([len(set(map(int, row))) for row in destination_ranks]))
    native_mass = np.take_along_axis(probs, native_ids, axis=1).sum(axis=1)
    selected_mass = np.take_along_axis(probs, ids, axis=1).sum(axis=1)
    score_mass_ratio = float(np.mean(selected_mass / native_mass))
    retention = float(
        np.mean(
            [
                len(set(map(int, current)) & set(map(int, baseline))) / ids.shape[1]
                for current, baseline in zip(ids, native_ids)
            ]
        )
    )
    return {
        "global_imbalance": global_imbalance,
        "dispatch_imbalance": dispatch_imbalance,
        "remote_fraction": remote,
        "token_fanout": fanout,
        "score_mass_ratio": score_mass_ratio,
        "topk_assignment_retention": retention,
        "moved_fraction": moved / ids.size,
        "active_destination_ranks": int(np.count_nonzero(rank_load)),
    }


def quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[
        tuple[str, int, int, int, str],
        list[dict[str, Any]],
    ] = defaultdict(list)
    for row in samples:
        grouped[
            (
                row["model"],
                row["max_candidates"],
                row["m_choices"],
                row["gpus"],
                row["method"],
            )
        ].append(row)
    output = []
    for (
        model,
        max_candidates,
        m_choices,
        gpus,
        method,
    ), rows in sorted(grouped.items()):
        record: dict[str, Any] = {
            "model": model,
            "max_candidates": max_candidates,
            "m_choices": m_choices,
            "gpus": gpus,
            "method": method,
            "launches": len(rows),
            "token_layer_rows": sum(int(row["tokens"]) for row in rows),
        }
        weights = np.asarray([row["tokens"] for row in rows], dtype=np.float64)
        for metric in METRICS:
            values = [float(row[metric]) for row in rows]
            record[f"{metric}_p05"] = quantile(values, 0.05)
            record[f"{metric}_p50"] = quantile(values, 0.50)
            record[f"{metric}_p95"] = quantile(values, 0.95)
            record[f"{metric}_token_weighted_mean"] = float(
                np.average(values, weights=weights)
            )
        output.append(record)
    return output


def comparison_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (
            row["model"],
            row["max_candidates"],
            row["m_choices"],
            row["gpus"],
            row["method"],
        ): row
        for row in summary
    }
    gpu_counts = sorted({int(row["gpus"]) for row in summary})
    settings = sorted(
        {
            (
                str(row["model"]),
                int(row["max_candidates"]),
                int(row["m_choices"]),
            )
            for row in summary
        }
    )
    output = []
    for model, max_candidates, m_choices in settings:
        for gpus in gpu_counts:
            baseline = index[(model, max_candidates, m_choices, gpus, "topk")]
            for method in METHODS[1:]:
                current = index[(model, max_candidates, m_choices, gpus, method)]
                record: dict[str, Any] = {
                    "model": model,
                    "max_candidates": max_candidates,
                    "m_choices": m_choices,
                    "gpus": gpus,
                    "method": method,
                }
                for metric in (
                    "global_imbalance",
                    "dispatch_imbalance",
                    "remote_fraction",
                    "token_fanout",
                ):
                    base_value = float(baseline[f"{metric}_token_weighted_mean"])
                    method_value = float(current[f"{metric}_token_weighted_mean"])
                    record[f"{metric}_topk_minus_method"] = base_value - method_value
                record["score_mass_loss_pct"] = 100.0 * (
                    1.0 - float(current["score_mass_ratio_token_weighted_mean"])
                )
                output.append(record)
    return output


def replay_model(
    spec: ModelSpec,
    trace: ScoreTrace,
    gpu_counts: list[int],
    *,
    seed: int,
    epsilon_high: float,
    t_fix: float,
    capacity_factor: float,
    max_launches: int,
) -> list[dict[str, Any]]:
    samples = []
    num_layers = len({record["layer_name"] for record in trace.records})
    for record, logits in trace.launches(max_launches):
        if int(record["experts"]) != spec.experts:
            raise ValueError(f"Trace/model expert mismatch for {spec.name}")
        probs = probabilities(logits, str(record["scoring_func"]))
        native = native_topk_ids(probs, record, spec.top_k).astype(np.int32)
        sequence = int(record["sequence"])
        routing_subset = laser_candidate_subset(
            probs,
            spec,
            t_fix=t_fix,
            seed=seed,
            sequence=2 * sequence,
        )
        post_balance_subset = laser_candidate_subset(
            probs,
            spec,
            t_fix=t_fix,
            seed=seed,
            sequence=2 * sequence + 1,
        )
        for gpus in gpu_counts:
            expert_ranks = linear_expert_ranks(spec.experts, gpus)
            sources = virtual_source_ranks(
                probs.shape[0], gpus, seed + int(record["sequence"])
            )
            comm = laser_comm_ids(
                probs,
                routing_subset,
                sources,
                expert_ranks,
                spec.top_k,
                native,
                epsilon_high,
            )
            comm_pb, comm_moves = post_balance_ids(
                comm,
                probs,
                post_balance_subset,
                sources,
                expert_ranks,
                gpus,
                capacity_factor,
            )
            topk_pb, topk_moves = post_balance_ids(
                native,
                probs,
                post_balance_subset,
                sources,
                expert_ranks,
                gpus,
                capacity_factor,
            )
            method_values = (
                ("topk", native, 0),
                ("laser_comm", comm, 0),
                ("laser_comm_post_balance", comm_pb, comm_moves),
                ("topk_post_balance", topk_pb, topk_moves),
            )
            for method, ids, moved in method_values:
                samples.append(
                    {
                        "model": spec.name,
                        "gpus": gpus,
                        "method": method,
                        "sequence": sequence,
                        "layer_name": record["layer_name"],
                        "phase": ("prefill" if sequence < num_layers else "decode"),
                        "tokens": probs.shape[0],
                        "experts": spec.experts,
                        "top_k": spec.top_k,
                        "max_candidates": spec.max_candidates,
                        "m_choices": spec.m_choices,
                        "empty_expert_ranks": (gpus - len(np.unique(expert_ranks))),
                        **routing_metrics(
                            ids,
                            probs,
                            native,
                            sources,
                            expert_ranks,
                            gpus,
                            moved,
                        ),
                    }
                )
    return samples


def write_report(
    path: Path,
    summary: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    index = {
        (
            row["model"],
            row["max_candidates"],
            row["m_choices"],
            row["gpus"],
            row["method"],
        ): row
        for row in summary
    }
    comparison_index = {
        (
            row["model"],
            row["max_candidates"],
            row["m_choices"],
            row["gpus"],
            row["method"],
        ): row
        for row in comparisons
    }
    lines = [
        "# Router-score LASER scalability replay",
        "",
        "This study replays deterministic routing from router logits captured "
        "during vanilla HumanEval inference. Experts have one linear owner; "
        "when GPUs exceed experts, the additional ranks are empty rather than "
        "receiving fabricated replicas.",
        "",
        "## Captured evidence",
        "",
        "| Model | Checkpoint | Prompts | Layers | Launches | "
        "Token-layer rows | Router scores |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for trace in metadata["score_traces"]:
        manifest = trace["manifest"]
        lines.append(
            f"| {trace['model']} | `{manifest['model_path']}` | "
            f"{manifest['num_prompts']} | {trace['layers']} | "
            f"{trace['launches']:,} | {trace['token_layer_rows']:,} | "
            f"{trace['router_score_values']:,} |"
        )
    lines.extend(
        [
            "",
            "## Token-weighted results",
            "",
            "Every delta is `Top-k - method`: positive means the method is lower "
            "(better), while negative means it is higher (worse). These signed "
            "differences can be negative even though every underlying metric is "
            "non-negative. Score loss is relative selected probability mass loss "
            "versus native Top-k.",
            "",
            "`LASER load` is PB-only routing applied to native Top-k; "
            "`LASER combined` applies communication-aware LASER followed by PB.",
            "",
            "| Model | C | M | GPUs | Method | Global I | Dispatch I | Remote | "
            "Fan-out | Δglobal I | Δremote | Δfan-out | Score loss |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    gpu_counts = sorted({int(row["gpus"]) for row in summary})
    settings = sorted(
        {
            (
                str(row["model"]),
                int(row["max_candidates"]),
                int(row["m_choices"]),
            )
            for row in summary
        }
    )
    for model, max_candidates, m_choices in settings:
        for gpus in gpu_counts:
            for method in METHODS:
                key = (model, max_candidates, m_choices, gpus, method)
                row = index[key]
                if method == "topk":
                    dg = dr = df = score_loss = 0.0
                else:
                    comp = comparison_index[key]
                    dg = comp["global_imbalance_topk_minus_method"]
                    dr = comp["remote_fraction_topk_minus_method"]
                    df = comp["token_fanout_topk_minus_method"]
                    score_loss = comp["score_mass_loss_pct"]
                    dg = 0.0 if abs(dg) < 5e-4 else dg
                    dr = 0.0 if abs(dr) < 5e-4 else dr
                    df = 0.0 if abs(df) < 5e-4 else df
                lines.append(
                    f"| {model} | {max_candidates} | {m_choices} | {gpus} | "
                    f"{METHOD_LABELS[method]} | "
                    f"{row['global_imbalance_token_weighted_mean']:.3f} | "
                    f"{row['dispatch_imbalance_token_weighted_mean']:.3f} | "
                    f"{row['remote_fraction_token_weighted_mean']:.3f} | "
                    f"{row['token_fanout_token_weighted_mean']:.3f} | "
                    f"{dg:+.3f} | {dr:+.3f} | {df:+.3f} | "
                    f"{score_loss:.2f}% |"
                )
    lines.extend(
        [
            "",
            "## Replay contract and limitations",
            "",
            f"- C-to-M selection seed: `{metadata['seed']}`; `epsilon_high="
            f"{metadata['epsilon_high']}` and `t_fix="
            f"{metadata['t_fix']}` anchored at the strongest Top-k score.",
            "- Generated C-to-M noise uses the CUDA kernel's row/candidate "
            "diffusion and SplitMix64 finalizer. Routing and post-balance use "
            "separate deterministic logical counter ranges, as in the production "
            "fast path. CUDA CTA atomic reservation order is intentionally not "
            "modeled.",
            f"- Post-balance capacity factor: `{metadata['capacity_factor']}`; "
            "token/slot processing order is deterministic rather than CUDA-atomic.",
            "- Captured logits come from vanilla model trajectories. Offline LASER "
            "does not feed changed expert outputs back into later-layer hidden states.",
            "- Virtual source ranks receive captured rows round-robin. This removes "
            "unknown request-to-rank scheduling as a confounder.",
            "- Native DeepSeek grouped routing metadata is retained. In this "
            "checkpoint the capture reports a single expert group, making it "
            "equivalent to ordinary Top-k.",
            "- These are routing replays, not multi-GPU latency measurements.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.capacity_factor < 1.0:
        raise ValueError("--capacity-factor must be >= 1")
    if not 0.0 <= args.epsilon_high <= 1.0:
        raise ValueError("--epsilon-high must be in [0, 1]")
    if not 0.0 <= args.t_fix <= 1.0:
        raise ValueError("--t-fix must be in [0, 1]")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_samples = []
    trace_metadata = []
    model_settings = []
    for model, base_spec in MODEL_SPECS.items():
        trace = ScoreTrace(args.trace_dir / model)
        replayed_records = (
            trace.records
            if args.max_launches_per_model <= 0
            else trace.records[: args.max_launches_per_model]
        )
        for m_choices in MODEL_M_VALUES[model]:
            spec = replace(base_spec, m_choices=m_choices)
            model_settings.append(
                {
                    "model": model,
                    "max_candidates": spec.max_candidates,
                    "m_choices": spec.m_choices,
                }
            )
            all_samples.extend(
                replay_model(
                    spec,
                    trace,
                    args.gpu_counts,
                    seed=args.seed,
                    epsilon_high=args.epsilon_high,
                    t_fix=args.t_fix,
                    capacity_factor=args.capacity_factor,
                    max_launches=args.max_launches_per_model,
                )
            )
        manifest_path = args.trace_dir / model / "manifest.json"
        trace_metadata.append(
            {
                "model": model,
                "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
                "index_path": str(trace.index_path),
                "index_sha256": file_sha256(trace.index_path),
                "binary_path": str(trace.binary_path),
                "binary_sha256": file_sha256(trace.binary_path),
                "launches": len(replayed_records),
                "captured_launches": len(trace.records),
                "layers": len({record["layer_name"] for record in trace.records}),
                "token_layer_rows": sum(
                    int(record["rows"]) for record in replayed_records
                ),
                "router_score_values": trace.binary_path.stat().st_size // 4,
            }
        )

    summary = summarize(all_samples)
    comparisons = comparison_rows(summary)
    metadata = {
        "kind": "deterministic_router_score_replay",
        "seed": args.seed,
        "epsilon_high": args.epsilon_high,
        "t_fix": args.t_fix,
        "capacity_factor": args.capacity_factor,
        "gpu_counts": args.gpu_counts,
        "expert_placement": "single_linear_owner; empty ranks when G>E",
        "virtual_source_assignment": "round_robin_with_seeded_launch_offset",
        "subsample_rng": (
            "production_row_candidate_diffusion_splitmix64_with_"
            "separate_deterministic_route_and_post_balance_counters"
        ),
        "model_settings": model_settings,
        "methods": list(METHODS),
        "score_traces": trace_metadata,
    }
    write_csv(args.out_dir / "launch_samples.csv", all_samples)
    write_csv(args.out_dir / "summary.csv", summary)
    write_csv(args.out_dir / "comparisons.csv", comparisons)
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_report(args.out_dir / "REPORT.md", summary, comparisons, metadata)
    print(
        f"Replayed {len(all_samples):,} model/GPU/method launches into {args.out_dir}"
    )


if __name__ == "__main__":
    main()
