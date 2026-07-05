#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile MoE latency vs tokens routed to one expert.

The benchmark synthesizes the routing assignment directly. For every sweep
point, the total number of token rows stays fixed, while a requested number of
rows include expert 0 in their top-k assignment. Remaining assignments are
round-robin balanced across the other experts.

This isolates the execution-time effect of making one expert hotter
without requiring prompts, router logits, or a full model load.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_BIN = REPO_ROOT / ".venv" / "bin"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

from vllm.model_executor.layers.fused_moe.fused_moe import (  # noqa: E402
    fused_experts,
)

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "mixtral": {
        "label": "Mixtral-8x7B",
        "model_id": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
        "num_experts": 8,
        "top_k": 2,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "tp_size": 2,
    },
    "qwen": {
        "label": "Qwen3-30B-A3B",
        "model_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "num_experts": 128,
        "top_k": 8,
        "hidden_size": 2048,
        "intermediate_size": 768,
        "tp_size": 2,
    },
    "deepseek": {
        "label": "DeepSeek-MoE-16B",
        "model_id": "deepseek-ai/deepseek-moe-16b-chat",
        "num_experts": 64,
        "top_k": 6,
        "hidden_size": 2048,
        "intermediate_size": 1408,
        "tp_size": 2,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=(*MODEL_PRESETS.keys(), "custom"),
        default="mixtral",
        help="Model shape preset. Use custom with explicit shape arguments.",
    )
    parser.add_argument("--num-experts", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--total-tokens", type=int, default=1024)
    parser.add_argument(
        "--hot-counts",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Numbers of token rows that include expert 0. Defaults to a "
            "sweep from 0 to total-tokens."
        ),
    )
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--intermediate-size", type=int, default=None)
    parser.add_argument(
        "--tp-size",
        type=int,
        default=None,
        help=(
            "Tensor-parallel shard count used to size each local expert shard. "
            "Defaults to the selected model preset."
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--metric",
        choices=("whole-exec", "slowest-expert"),
        default="whole-exec",
        help=(
            "whole-exec times one full fused_experts call. slowest-expert "
            "times isolated single-expert MLPs for the synthetic per-expert "
            "assignment counts and reports the maximum latency."
        ),
    )
    parser.add_argument(
        "--x-axis",
        choices=("hot-tokens", "max-violation"),
        default="hot-tokens",
        help=(
            "Plot x-axis. max-violation is "
            "(max_expert_assignments - mean_assignments) / mean_assignments."
        ),
    )
    parser.add_argument(
        "--filter-outliers",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Filter timing samples with a median absolute deviation rule before "
            "computing reported latency statistics."
        ),
    )
    parser.add_argument(
        "--outlier-z",
        type=float,
        default=3.5,
        help="Modified z-score cutoff for MAD outlier filtering.",
    )
    parser.add_argument(
        "--inplace",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use fused_experts(inplace=...). Default matches benchmark_moe.py.",
    )
    parser.add_argument(
        "--activation",
        default="silu",
        choices=("silu", "gelu", "swigluoai"),
    )
    parser.add_argument(
        "--weight-scale",
        type=float,
        default=0.02,
        help="Normal init scale for synthetic expert weights.",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def resolve_model_args(args: argparse.Namespace) -> None:
    preset = MODEL_PRESETS.get(args.model, {})
    for name in (
        "num_experts",
        "top_k",
        "hidden_size",
        "intermediate_size",
        "tp_size",
    ):
        if getattr(args, name) is None and name in preset:
            setattr(args, name, preset[name])

    missing = [
        name
        for name in (
            "num_experts",
            "top_k",
            "hidden_size",
            "intermediate_size",
            "tp_size",
        )
        if getattr(args, name) is None
    ]
    if missing:
        raise ValueError(
            "--model custom requires explicit values for: "
            + ", ".join(f"--{name.replace('_', '-')}" for name in missing)
        )

    if args.out_prefix is None:
        args.out_prefix = (
            REPO_ROOT
            / "experiments"
            / "kernel_optimization"
            / "notes"
            / f"{args.model}_expert_token_latency"
        )


def git_output(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def default_hot_counts(total_tokens: int) -> list[int]:
    candidates = [
        0,
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        384,
        512,
        640,
        768,
        896,
        total_tokens,
    ]
    return sorted({count for count in candidates if 0 <= count <= total_tokens})


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def filter_samples_mad(samples: list[float], threshold: float) -> list[float]:
    if len(samples) < 4:
        return samples
    median = statistics.median(samples)
    deviations = [abs(value - median) for value in samples]
    mad = statistics.median(deviations)
    if mad == 0:
        return samples
    return [
        value
        for value in samples
        if abs(0.6745 * (value - median) / mad) <= threshold
    ]


def summarize_ms(
    samples: list[float],
    *,
    filter_outliers: bool,
    outlier_z: float,
) -> dict[str, Any]:
    filtered = (
        filter_samples_mad(samples, outlier_z)
        if filter_outliers
        else samples
    )
    if not filtered:
        filtered = samples
    return {
        "samples_ms": samples,
        "filtered_samples_ms": filtered,
        "num_samples": len(samples),
        "num_filtered_samples": len(filtered),
        "num_outliers": len(samples) - len(filtered),
        "avg_ms": statistics.mean(filtered),
        "min_ms": min(filtered),
        "p50_ms": percentile(filtered, 0.5),
        "p90_ms": percentile(filtered, 0.9),
        "max_ms": max(filtered),
        "stdev_ms": statistics.pstdev(filtered) if len(filtered) > 1 else 0.0,
        "raw_avg_ms": statistics.mean(samples),
        "raw_min_ms": min(samples),
        "raw_p50_ms": percentile(samples, 0.5),
        "raw_p90_ms": percentile(samples, 0.9),
        "raw_max_ms": max(samples),
        "raw_stdev_ms": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
    }


def validate_args(args: argparse.Namespace, hot_counts: list[int]) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MoE expert profiling.")
    if args.num_experts < 2:
        raise ValueError("--num-experts must be at least 2.")
    if args.top_k < 1 or args.top_k > args.num_experts:
        raise ValueError("--top-k must be in [1, num_experts].")
    if args.top_k > args.num_experts - 1 and min(hot_counts) < args.total_tokens:
        raise ValueError(
            "A non-hot token needs top-k distinct nonzero experts. Use top-k <= "
            "num_experts - 1 or make every token hot."
        )
    if args.total_tokens < 1:
        raise ValueError("--total-tokens must be positive.")
    if args.intermediate_size % args.tp_size != 0:
        raise ValueError("--intermediate-size must be divisible by --tp-size.")
    bad_counts = [
        count for count in hot_counts if count < 0 or count > args.total_tokens
    ]
    if bad_counts:
        raise ValueError(
            "--hot-counts must be within [0, total-tokens], got "
            f"{bad_counts}."
        )


def make_topk_ids(
    *,
    total_tokens: int,
    hot_count: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
) -> torch.Tensor:
    """Create deterministic top-k ids with exactly hot_count rows using expert 0."""
    non_hot_experts = list(range(1, num_experts))
    rows: list[list[int]] = []
    for token_idx in range(total_tokens):
        offset = token_idx * top_k
        if token_idx < hot_count:
            row = [0]
            for j in range(top_k - 1):
                row.append(non_hot_experts[(offset + j) % len(non_hot_experts)])
        else:
            row = [
                non_hot_experts[(offset + j) % len(non_hot_experts)]
                for j in range(top_k)
            ]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int32, device=device)


def make_topk_weights(
    *, total_tokens: int, top_k: int, device: torch.device
) -> torch.Tensor:
    weights = torch.full(
        (total_tokens, top_k),
        1.0 / float(top_k),
        dtype=torch.float32,
        device=device,
    )
    return weights


def make_inputs(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    shard_intermediate = 2 * args.intermediate_size // args.tp_size
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    hidden_states = torch.randn(
        (args.total_tokens, args.hidden_size),
        generator=gen,
        dtype=dtype,
        device=device,
    )
    hidden_states.mul_(args.weight_scale)

    w1 = torch.randn(
        (args.num_experts, shard_intermediate, args.hidden_size),
        generator=gen,
        dtype=dtype,
        device=device,
    )
    w1.mul_(args.weight_scale)

    w2 = torch.randn(
        (args.num_experts, args.hidden_size, shard_intermediate // 2),
        generator=gen,
        dtype=dtype,
        device=device,
    )
    w2.mul_(args.weight_scale)

    return {
        "dtype": dtype,
        "shard_intermediate_size": shard_intermediate,
        "hidden_states": hidden_states.contiguous(),
        "w1": w1.contiguous(),
        "w2": w2.contiguous(),
    }


def measure_case(
    *,
    args: argparse.Namespace,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> dict[str, Any]:
    def run_once() -> torch.Tensor:
        return fused_experts(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            inplace=args.inplace,
            activation=args.activation,
        )

    # JIT compile and warm up this exact synthetic assignment shape.
    run_once()
    torch.cuda.synchronize()
    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(args.samples):
        start.record()
        for _ in range(args.iters):
            run_once()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iters)

    return summarize_ms(
        samples,
        filter_outliers=args.filter_outliers,
        outlier_z=args.outlier_z,
    )


def run_single_expert_mlp(
    hidden_states: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    activation: str,
) -> torch.Tensor:
    gate_up = hidden_states.matmul(w1_e.t())
    gate, up = gate_up.chunk(2, dim=-1)
    if activation == "silu":
        intermediate = F.silu(gate) * up
    elif activation == "gelu":
        intermediate = F.gelu(gate) * up
    else:
        raise ValueError(
            "--metric slowest-expert currently supports silu and gelu only."
        )
    return intermediate.matmul(w2_e.t())


def measure_single_expert_count(
    *,
    args: argparse.Namespace,
    hidden_states: torch.Tensor,
    w1_e: torch.Tensor,
    w2_e: torch.Tensor,
    count: int,
) -> dict[str, Any]:
    if count == 0:
        zero_samples = [0.0 for _ in range(args.samples)]
        return summarize_ms(
            zero_samples,
            filter_outliers=False,
            outlier_z=args.outlier_z,
        )

    x = hidden_states[:count].contiguous()

    def run_once() -> torch.Tensor:
        return run_single_expert_mlp(x, w1_e, w2_e, args.activation)

    run_once()
    torch.cuda.synchronize()
    for _ in range(args.warmup):
        run_once()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(args.samples):
        start.record()
        for _ in range(args.iters):
            run_once()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / args.iters)

    return summarize_ms(
        samples,
        filter_outliers=args.filter_outliers,
        outlier_z=args.outlier_z,
    )


def measure_slowest_expert_case(
    *,
    args: argparse.Namespace,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    expert_counts: torch.Tensor,
) -> dict[str, Any]:
    count_to_expert: dict[int, int] = {}
    for expert_id, count in enumerate(expert_counts.tolist()):
        count_to_expert.setdefault(int(count), expert_id)

    count_results: dict[int, dict[str, Any]] = {}
    for count, expert_id in sorted(count_to_expert.items()):
        count_results[count] = measure_single_expert_count(
            args=args,
            hidden_states=hidden_states,
            w1_e=w1[expert_id],
            w2_e=w2[expert_id],
            count=count,
        )

    slowest_count = max(
        count_results,
        key=lambda count: count_results[count]["avg_ms"],
    )
    slowest_result = dict(count_results[slowest_count])
    slowest_result["slowest_expert_tokens"] = slowest_count
    slowest_result["unique_expert_token_counts"] = sorted(count_results)
    slowest_result["per_count_avg_ms"] = {
        str(count): result["avg_ms"]
        for count, result in sorted(count_results.items())
    }
    slowest_result["per_count_raw_avg_ms"] = {
        str(count): result["raw_avg_ms"]
        for count, result in sorted(count_results.items())
    }
    slowest_result["per_count_num_outliers"] = {
        str(count): result["num_outliers"]
        for count, result in sorted(count_results.items())
    }
    return slowest_result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "hot_expert_tokens",
        "hot_expert_fraction",
        "expert0_assignments",
        "max_expert_assignments",
        "max_load_violation",
        "slowest_expert_tokens",
        "avg_ms",
        "raw_avg_ms",
        "min_ms",
        "p50_ms",
        "p90_ms",
        "max_ms",
        "stdev_ms",
        "num_samples",
        "num_filtered_samples",
        "num_outliers",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fieldnames})


def max_load_violation(row: dict[str, Any]) -> float:
    if "max_load_violation" in row:
        return float(row["max_load_violation"])
    expert_counts = row.get("expert_counts", [])
    if not expert_counts:
        return 0.0
    mean_assignments = sum(expert_counts) / len(expert_counts)
    if mean_assignments == 0:
        return 0.0
    return (float(row["max_expert_assignments"]) - mean_assignments) / mean_assignments


def plot_x_values(rows: list[dict[str, Any]], x_axis: str) -> list[float]:
    if x_axis == "max-violation":
        return [max_load_violation(row) for row in rows]
    return [float(row["hot_expert_tokens"]) for row in rows]


def plot_x_label(x_axis: str) -> str:
    if x_axis == "max-violation":
        return "Max load violation (max - mean) / mean"
    return "Token rows routed to expert 0"


def maybe_write_matplotlib_plot(
    path: Path,
    rows: list[dict[str, Any]],
    title: str,
    x_axis: str,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    baseline_ms = rows[0]["avg_ms"]
    x = plot_x_values(rows, x_axis)
    avg = [
        (row["avg_ms"] - baseline_ms) / baseline_ms * 100.0
        for row in rows
    ]
    low = [
        (row["min_ms"] - baseline_ms) / baseline_ms * 100.0
        for row in rows
    ]
    high = [
        (row["max_ms"] - baseline_ms) / baseline_ms * 100.0
        for row in rows
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(x, avg, marker="o", linewidth=2.0, color="#1f77b4")
    ax.fill_between(x, low, high, color="#1f77b4", alpha=0.16, linewidth=0)
    y_min = min([0.0, *avg])
    y_max = max([0.0, *avg])
    y_span = y_max - y_min
    y_pad = max(y_span * 0.12, 0.25)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_xlabel(plot_x_label(x_axis))
    ax.set_ylabel("Latency delta vs 0 hot tokens (%)")
    ax.set_title(title)
    ax.grid(True, color="#d9d9d9", linewidth=0.8, alpha=0.8)
    ax.margins(x=0.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def write_svg_fallback(
    path: Path,
    rows: list[dict[str, Any]],
    title: str,
    x_axis: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 760, 460
    left, right, top, bottom = 78, 24, 40, 74
    plot_w = width - left - right
    plot_h = height - top - bottom
    baseline_ms = rows[0]["avg_ms"]
    xs = plot_x_values(rows, x_axis)
    ys = [
        (float(row["avg_ms"]) - baseline_ms) / baseline_ms * 100.0
        for row in rows
    ]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min([0.0, *ys]), max([0.0, *ys])
    if math.isclose(y_min, y_max):
        y_min -= 0.25
        y_max += 0.25
    else:
        y_pad = max((y_max - y_min) * 0.12, 0.25)
        y_min -= y_pad
        y_max += y_pad

    def px(x: float) -> float:
        if math.isclose(x_min, x_max):
            return left + plot_w / 2
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def py(y: float) -> float:
        return top + (y_max - y) / (y_max - y_min) * plot_h

    points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(xs, ys))
    circles = "\n".join(
        f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4" fill="#1f77b4" />'
        for x, y in zip(xs, ys)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <text x="{width / 2:.1f}" y="24" text-anchor="middle" font-family="sans-serif" font-size="17">{title}</text>
  <line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>
  <line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>
  <polyline points="{points}" fill="none" stroke="#1f77b4" stroke-width="2.4"/>
  {circles}
  <text x="{left + plot_w / 2:.1f}" y="{height - 22}" text-anchor="middle" font-family="sans-serif" font-size="13">{plot_x_label(x_axis)}</text>
  <text x="18" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(-90 18 {top + plot_h / 2:.1f})">Latency delta vs 0 hot tokens (%)</text>
  <text x="{left}" y="{height - 46}" text-anchor="middle" font-family="sans-serif" font-size="11">{x_min:.0f}</text>
  <text x="{left + plot_w}" y="{height - 46}" text-anchor="middle" font-family="sans-serif" font-size="11">{x_max:.0f}</text>
  <text x="{left - 8}" y="{py(y_min):.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_min:.2f}%</text>
  <text x="{left - 8}" y="{py(y_max):.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_max:.2f}%</text>
</svg>
"""
    path.write_text(svg)


def write_plot(
    path: Path,
    rows: list[dict[str, Any]],
    title: str,
    x_axis: str,
) -> None:
    if not maybe_write_matplotlib_plot(path, rows, title, x_axis):
        write_svg_fallback(path, rows, title, x_axis)


def write_markdown(path: Path, data: dict[str, Any]) -> None:
    rows = data["rows"]
    model_label = data["config"]["model_label"]
    fastest = min(rows, key=lambda row: row["avg_ms"])
    slowest = max(rows, key=lambda row: row["avg_ms"])
    first = rows[0]
    last = rows[-1]
    delta_pct = (
        (last["avg_ms"] - first["avg_ms"]) / first["avg_ms"] * 100.0
        if first["avg_ms"]
        else 0.0
    )

    lines = [
        f"# {model_label} Expert Token-Count Latency Profile",
        "",
        f"- Date: {data['created_at']}",
        f"- Device: {data['device']['name']}",
        f"- Dtype: `{data['config']['dtype']}`",
        f"- Model preset: `{data['config']['model']}` "
        f"(`{data['config']['model_id']}`).",
        f"- MoE shape: hidden size `{data['config']['hidden_size']}`, "
        f"intermediate size `{data['config']['intermediate_size']}`, "
        f"experts `{data['config']['num_experts']}`, "
        f"TP size `{data['config']['tp_size']}`, local shard intermediate "
        f"`{data['config']['shard_intermediate_size']}`.",
        f"- Synthetic routing: `{data['config']['total_tokens']}` token rows, "
        f"`top_k={data['config']['top_k']}`, expert 0 hot-count sweep; "
        "remaining assignments are round-robin balanced over experts 1..E-1.",
        f"- Metric: `{data['config']['metric']}`.",
        f"- Timing: CUDA events, `{data['config']['warmup']}` warmup calls, "
        f"`{data['config']['samples']}` samples x "
        f"`{data['config']['iters']}` iterations.",
        f"- Outlier filtering: `filter_outliers={data['config']['filter_outliers']}`, "
        f"`outlier_z={data['config']['outlier_z']}`. Reported latency stats "
        "and figure deltas use the filtered samples; raw samples are retained "
        "in the JSON.",
        f"- Figure: `{data['artifacts']['plot']}`",
        f"- Figure x-axis: `{data['config']['x_axis']}`.",
        "- Figure y-axis: average latency delta percentage versus the first "
        "sweep point (`0` hot tokens).",
        f"- Raw data: `{data['artifacts']['json']}` and "
        f"`{data['artifacts']['csv']}`",
        "",
        "## Result",
        "",
        f"- First point: `{first['hot_expert_tokens']}` hot tokens, "
        f"`{first['avg_ms']:.6f} ms` average.",
        f"- Last point: `{last['hot_expert_tokens']}` hot tokens, "
        f"`{last['avg_ms']:.6f} ms` average "
        f"({delta_pct:+.2f}% versus first point).",
        f"- Fastest point: `{fastest['hot_expert_tokens']}` hot tokens, "
        f"`{fastest['avg_ms']:.6f} ms` average.",
        f"- Slowest point: `{slowest['hot_expert_tokens']}` hot tokens, "
        f"`{slowest['avg_ms']:.6f} ms` average.",
        "",
        "## Data",
        "",
        "| hot expert tokens | max violation | expert 0 assignments | max expert assignments | slowest expert tokens | filtered avg ms | raw avg ms | outliers | p50 ms | p90 ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['hot_expert_tokens']} | {row['max_load_violation']:.6f} | "
            f"{row['expert0_assignments']} | "
            f"{row['max_expert_assignments']} | "
            f"{row.get('slowest_expert_tokens', row['max_expert_assignments'])} | "
            f"{row['avg_ms']:.6f} | "
            f"{row['raw_avg_ms']:.6f} | {row['num_outliers']} | "
            f"{row['p50_ms']:.6f} | {row['p90_ms']:.6f} |"
        )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    resolve_model_args(args)
    hot_counts = (
        sorted(set(args.hot_counts))
        if args.hot_counts is not None
        else default_hot_counts(args.total_tokens)
    )
    validate_args(args, hot_counts)

    torch.cuda.set_device(args.device)
    device = torch.device(f"cuda:{args.device}")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    inputs = make_inputs(args, device)
    topk_weights = make_topk_weights(
        total_tokens=args.total_tokens,
        top_k=args.top_k,
        device=device,
    )

    rows: list[dict[str, Any]] = []
    for hot_count in hot_counts:
        topk_ids = make_topk_ids(
            total_tokens=args.total_tokens,
            hot_count=hot_count,
            num_experts=args.num_experts,
            top_k=args.top_k,
            device=device,
        )
        expert_counts = torch.bincount(
            topk_ids.flatten().to(torch.int64),
            minlength=args.num_experts,
        ).cpu()
        total_assignments = int(expert_counts.sum().item())
        mean_assignments = total_assignments / args.num_experts
        max_expert_assignments = int(expert_counts.max().item())
        load_violation = (
            (max_expert_assignments - mean_assignments) / mean_assignments
            if mean_assignments
            else 0.0
        )
        if args.metric == "whole-exec":
            stats = measure_case(
                args=args,
                hidden_states=inputs["hidden_states"],
                w1=inputs["w1"],
                w2=inputs["w2"],
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
        else:
            stats = measure_slowest_expert_case(
                args=args,
                hidden_states=inputs["hidden_states"],
                w1=inputs["w1"],
                w2=inputs["w2"],
                expert_counts=expert_counts,
            )
        row = {
            "hot_expert_tokens": hot_count,
            "hot_expert_fraction": hot_count / args.total_tokens,
            "expert0_assignments": int(expert_counts[0].item()),
            "max_expert_assignments": max_expert_assignments,
            "max_load_violation": load_violation,
            "slowest_expert_tokens": max_expert_assignments,
            "expert_counts": [int(v) for v in expert_counts.tolist()],
            "metric": args.metric,
            **stats,
        }
        rows.append(row)
        print(
            f"hot={hot_count:5d} "
            f"max_violation={row['max_load_violation']:.6f} "
            f"expert0={row['expert0_assignments']:5d} "
            f"max={row['max_expert_assignments']:5d} "
            f"slowest_tokens={row.get('slowest_expert_tokens', row['max_expert_assignments']):5d} "
            f"avg_ms={row['avg_ms']:.6f} "
            f"raw_avg_ms={row['raw_avg_ms']:.6f} "
            f"outliers={row['num_outliers']}"
        )

    out_prefix = (
        args.out_prefix
        if args.out_prefix.is_absolute()
        else REPO_ROOT / args.out_prefix
    )
    json_path = out_prefix.with_suffix(".json")
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")
    plot_path = (
        REPO_ROOT
        / "experiments"
        / "kernel_optimization"
        / "notes"
        / "plots"
        / f"{out_prefix.name}.svg"
    )

    props = torch.cuda.get_device_properties(device)
    command = " ".join(sys.argv)
    data: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "git": {
            "commit": git_output(["rev-parse", "HEAD"]),
            "status_short": git_output(["status", "--short"]),
        },
        "device": {
            "index": args.device,
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_bytes": props.total_memory,
        },
        "config": {
            "model": args.model,
            "model_label": MODEL_PRESETS.get(args.model, {}).get(
                "label",
                "Custom MoE",
            ),
            "model_id": MODEL_PRESETS.get(args.model, {}).get("model_id", "custom"),
            "num_experts": args.num_experts,
            "top_k": args.top_k,
            "total_tokens": args.total_tokens,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "tp_size": args.tp_size,
            "shard_intermediate_size": inputs["shard_intermediate_size"],
            "dtype": args.dtype,
            "inplace": args.inplace,
            "activation": args.activation,
            "warmup": args.warmup,
            "iters": args.iters,
            "samples": args.samples,
            "metric": args.metric,
            "x_axis": args.x_axis,
            "filter_outliers": args.filter_outliers,
            "outlier_z": args.outlier_z,
            "seed": args.seed,
        },
        "artifacts": {
            "json": str(json_path.relative_to(REPO_ROOT)),
            "csv": str(csv_path.relative_to(REPO_ROOT)),
            "markdown": str(md_path.relative_to(REPO_ROOT)),
            "plot": str(plot_path.relative_to(REPO_ROOT)),
        },
        "rows": rows,
    }

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(data, indent=2) + "\n")
    write_csv(csv_path, rows)
    write_plot(
        plot_path,
        rows,
        f"{data['config']['model_label']} latency vs hot-expert token count",
        args.x_axis,
    )
    write_markdown(md_path, data)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
