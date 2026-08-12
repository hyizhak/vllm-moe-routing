#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run and summarize matched routing-overhead microbenchmarks.

The benchmark uses CUDA events on one otherwise-idle GPU.  For each model and
token shape it measures the public fused-top-k baseline, the serving-style
comm-cost routing call, and the three post-balance kernels.  The component sum
is then expanded into per-forward launch counts and GPU-time accounting at
2/4/8/16/32 GPUs.  GPU-count expansion is arithmetic (all ranks launch the same
local work concurrently), not a claim of a physical 32-GPU timing run.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.utils.laser_common import MODEL_ROUTING_CONFIGS  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = THIS_DIR / "results" / "humaneval" / "overhead"
DEFAULT_CALIBRATION = THIS_DIR / "results" / "humaneval" / "calibration.json"


@dataclass(frozen=True)
class ModelShape:
    experts: int
    top_k: int
    max_candidates: int
    m_choices: int
    moe_layers: int


MODEL_SHAPES = {
    "mixtral": (8, 2, 32),
    "deepseek": (64, 6, 27),
    "qwen": (128, 8, 48),
}
MODELS = {
    model: ModelShape(
        experts,
        top_k,
        int(MODEL_ROUTING_CONFIGS[model]["laser_common_params"]["max_candidates"]),
        max(int(value) for value in MODEL_ROUTING_CONFIGS[model]["candidate_m_values"]),
        moe_layers,
    )
    for model, (experts, top_k, moe_layers) in MODEL_SHAPES.items()
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument(
        "--num-tokens", nargs="+", type=int, default=[64, 128, 256, 512]
    )
    parser.add_argument("--gpu-counts", nargs="+", type=int, default=[2, 4, 8, 16, 32])
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--route-iters", type=int, default=500)
    parser.add_argument("--pb-iters", type=int, default=300)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--skip-routing", action="store_true")
    parser.add_argument("--skip-post-balance", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Do not invoke CUDA; rebuild tables from existing raw JSON.",
    )
    return parser.parse_args()


def run_logged(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode:
        tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-30:])
        raise RuntimeError(
            f"Command failed with exit {result.returncode}: {' '.join(command)}\n{tail}"
        )


def device_inventory() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"unavailable: {exc}"


def run_matrix(args: argparse.Namespace) -> None:
    python = REPO_ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        raise FileNotFoundError(f"Expected repository environment at {python}")
    raw_dir = args.out_dir / "raw"
    log_dir = args.out_dir / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.device)

    for model in args.models:
        shape = MODELS[model]
        for tokens in sorted(set(args.num_tokens)):
            route_json = raw_dir / f"{model}_{tokens}_routing.json"
            route_log = log_dir / f"{model}_{tokens}_routing.log"
            route_command = [
                str(python),
                "experiments/kernel_optimization/profile_routing_overheads.py",
                "--num-tokens",
                str(tokens),
                "--num-experts",
                str(shape.experts),
                "--top-k",
                str(shape.top_k),
                "--max-candidates",
                str(shape.max_candidates),
                "--m-choices",
                str(shape.m_choices),
                "--t-fix",
                "0.3",
                "--locality-penalty-scale",
                "0.25",
                "--locality-remote-fraction",
                "0.5",
                "--dtype",
                "bfloat16",
                "--device",
                "0",
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.route_iters),
                "--samples",
                str(args.samples),
                "--laser-backends",
                "installed",
                "--out",
                str(route_json),
            ]
            if not args.skip_routing:
                run_logged(route_command, route_log, env)

            pb_json = raw_dir / f"{model}_{tokens}_post_balance.json"
            pb_log = log_dir / f"{model}_{tokens}_post_balance.log"
            pb_command = [
                str(python),
                "experiments/kernel_optimization/bench_post_balance.py",
                "--bench",
                "--model",
                model,
                "--num-tokens",
                str(tokens),
                "--dtype",
                "bfloat16",
                "--capacity-factor",
                str(args.capacity_factor),
                "--t-fix",
                "0.3",
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.pb_iters),
                "--seed",
                "0",
                "--json",
                str(pb_json),
            ]
            # Run the golden correctness suite at the largest measured shape
            # for each model; all smaller points execute the same kernels.
            if tokens == max(args.num_tokens):
                pb_command.insert(2, "--check")
            if not args.skip_post_balance:
                run_logged(pb_command, pb_log, env)


def load_calibration(path: Path) -> dict[str, dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    return {record["model"]: record for record in records}


def ceiling_shape(target: float, shapes: list[int]) -> int:
    return next((shape for shape in sorted(shapes) if shape >= target), max(shapes))


def summarize_measurements(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    raw_dir = args.out_dir / "raw"
    components = []
    for model in args.models:
        shape = MODELS[model]
        for tokens in sorted(set(args.num_tokens)):
            route_path = raw_dir / f"{model}_{tokens}_routing.json"
            pb_path = raw_dir / f"{model}_{tokens}_post_balance.json"
            route = json.loads(route_path.read_text(encoding="utf-8"))
            pb = json.loads(pb_path.read_text(encoding="utf-8"))
            if tokens == max(args.num_tokens) and not pb.get("check_ok", False):
                raise ValueError(f"Post-balance correctness did not pass in {pb_path}")
            laser = route["results"]["laser"]["installed"][str(shape.m_choices)]
            # Median-of-batches / median-of-iterations is robust to unrelated
            # GPU clock or host scheduling spikes; raw samples remain in JSON.
            baseline_ms = float(route["results"]["torch_fused_topk"]["p50_ms"])
            comm_ms = float(laser["alloc_steady_uniform_plus_kernel"]["p50_ms"])
            derive_ms = float(pb["bench"]["derive_pools"]["p50_ms"])
            count_ms = float(pb["bench"]["count_and_mark"]["p50_ms"])
            place_ms = float(pb["bench"]["place"]["p50_ms"])
            post_ms = float(pb["bench"]["active_stage_net"]["p50_ms"])
            component_sum_ms = derive_ms + count_ms + place_ms
            ours_ms = comm_ms + post_ms
            components.append(
                {
                    "model": model,
                    "tokens": tokens,
                    "experts": shape.experts,
                    "top_k": shape.top_k,
                    "max_candidates": shape.max_candidates,
                    "m_choices": shape.m_choices,
                    "baseline_fused_topk_us": baseline_ms * 1000.0,
                    "comm_cost_route_us": comm_ms * 1000.0,
                    "pb_derive_us": derive_ms * 1000.0,
                    "pb_count_us": count_ms * 1000.0,
                    "pb_place_us": place_ms * 1000.0,
                    "pb_component_sum_us": component_sum_ms * 1000.0,
                    "pb_total_us": post_ms * 1000.0,
                    "ours_total_us": ours_ms * 1000.0,
                    "incremental_us_per_moe_layer": (ours_ms - baseline_ms) * 1000.0,
                    "baseline_launches_per_moe_layer": 1,
                    "ours_launches_per_moe_layer": 6,
                    "route_json": str(route_path.relative_to(REPO_ROOT)),
                    "post_balance_json": str(pb_path.relative_to(REPO_ROOT)),
                }
            )

    calibration = load_calibration(args.calibration)
    component_index = {(r["model"], r["tokens"]): r for r in components}
    scale = []
    shapes = sorted(set(args.num_tokens))
    for model in args.models:
        model_calibration = calibration[model]
        target = float(model_calibration["tokens_per_launch"]["p50"])
        tokens = ceiling_shape(target, shapes)
        measured = component_index[(model, tokens)]
        layers = MODELS[model].moe_layers
        baseline_forward_ms = measured["baseline_fused_topk_us"] * layers / 1000.0
        ours_forward_ms = measured["ours_total_us"] * layers / 1000.0
        incremental_forward_ms = ours_forward_ms - baseline_forward_ms
        for gpus in sorted(set(args.gpu_counts)):
            scale.append(
                {
                    "model": model,
                    "gpus": gpus,
                    "humaneval_tokens_p50": target,
                    "measured_token_shape": tokens,
                    "moe_layers_per_forward": layers,
                    "baseline_launches_cluster": layers * gpus,
                    "ours_launches_cluster": 6 * layers * gpus,
                    "baseline_routing_critical_path_ms": baseline_forward_ms,
                    "ours_routing_critical_path_ms": ours_forward_ms,
                    "incremental_critical_path_ms": incremental_forward_ms,
                    "incremental_cluster_gpu_ms": incremental_forward_ms * gpus,
                }
            )
    return components, scale


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    components: list[dict[str, Any]],
    scale: list[dict[str, Any]],
    inventory: str,
    capacity_factor: float,
) -> None:
    lines = [
        "# Routing-kernel overhead measurement",
        "",
        "All latencies below are CUDA-event measurements on one idle GPU. `Ours "
        "total` combines the serving-style comm-cost routing call with a "
        "restore-subtracted timing of the complete active post-balance stage "
        "(rank reset/count, pool derivation, and placement with real movers). The "
        "largest shape for each model also passes the harness's Python-golden "
        "correctness checks.",
        "",
        f"Capacity factor: `{capacity_factor}`. Dtype: `bfloat16`.",
        "",
        "```text",
        inventory,
        "```",
        "",
        "Production-op invariant evidence: "
        "[`e2e_correctness.json`](e2e_correctness.json).",
        "",
        "## Measured local-token matrix",
        "",
        "| Model | Tokens | C/M | Top-k route | Comm route | Post-balance | "
        "Ours total | "
        "Increment / MoE layer |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in components:
        lines.append(
            f"| {row['model']} | {row['tokens']} | "
            f"{row['max_candidates']}/{row['m_choices']} | "
            f"{row['baseline_fused_topk_us']:.2f} us | "
            f"{row['comm_cost_route_us']:.2f} us | "
            f"{row['pb_total_us']:.2f} us | {row['ours_total_us']:.2f} us | "
            f"{row['incremental_us_per_moe_layer']:.2f} us |"
        )

    lines.extend(
        [
            "",
            "## Launch-scale accounting at the HumanEval median shape",
            "",
            "The critical-path column does not multiply latency by GPU count because "
            "GPU ranks launch concurrently. Cluster GPU-time and launch count do "
            "scale with GPU count. These columns are accounting based on the measured "
            "single-GPU kernel latency, not physical 4–32 GPU measurements.",
            "",
            "| Model | GPUs | HumanEval p50 / measured tokens | MoE layers | "
            "Baseline / ours launches | Incremental critical path | "
            "Incremental cluster GPU-time |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in scale:
        lines.append(
            f"| {row['model']} | {row['gpus']} | "
            f"{row['humaneval_tokens_p50']:.0f}/{row['measured_token_shape']} | "
            f"{row['moe_layers_per_forward']} | "
            f"{row['baseline_launches_cluster']}/{row['ours_launches_cluster']} | "
            f"{row['incremental_critical_path_ms']:.3f} ms | "
            f"{row['incremental_cluster_gpu_ms']:.3f} GPU-ms |"
        )

    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "- This isolates routing. It must not be presented as end-to-end request "
            "latency or throughput overhead; MoE GEMMs, all-to-all, attention, and "
            "scheduler overlap are outside the timing region.",
            "- CUDA-event timing excludes Python wall time but includes device work "
            "from output allocation/fill in the serving-style routing call. Scratch "
            "buffers in the post-balance harness are preallocated, as in steady-state "
            "serving.",
            "- Ours uses six device operations per MoE layer: random subsample fill, "
            "comm-cost routing, rank-load reset, rank counting, candidate-pool "
            "derivation, and placement. Top-k uses one fused routing launch.",
            "- Post-balance timings force a skewed assignment so derive/place take "
            "their active paths. Already-balanced launches return early after the "
            "rank count and are cheaper; the reported post-balance value is therefore "
            "a conservative active-stage overhead.",
            "- The full active-stage timing restores the same skewed first-stage "
            "assignment before every iteration, then subtracts a separately measured "
            "restore-only time. This keeps placement mover atomics in the timing "
            "without charging for harness-only copies.",
            "- The 64/128/256/512 shapes bracket the measured HumanEval p05–p95 local "
            "launch sizes. The scale table chooses the first measured shape at or "
            "above each trace median and therefore errs slightly upward.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    inventory = device_inventory()
    if not args.summarize_only:
        run_matrix(args)
    components, scale = summarize_measurements(args)
    write_csv(args.out_dir / "overhead_components.csv", components)
    write_csv(args.out_dir / "overhead_scale.csv", scale)
    metadata = {
        "measured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device_inventory": inventory,
        "models": args.models,
        "model_settings": [
            {
                "model": model,
                "experts": MODELS[model].experts,
                "top_k": MODELS[model].top_k,
                "max_candidates": MODELS[model].max_candidates,
                "m_choices": MODELS[model].m_choices,
            }
            for model in args.models
        ],
        "num_tokens": sorted(set(args.num_tokens)),
        "gpu_counts": sorted(set(args.gpu_counts)),
        "capacity_factor": args.capacity_factor,
        "warmup": args.warmup,
        "route_iters": args.route_iters,
        "pb_iters": args.pb_iters,
        "route_samples_requested": args.samples,
        "sample_count_authority": "each raw routing JSON config",
        "timing": "CUDA events",
        "scale_accounting": "single_gpu_measurement_times_concurrent_rank_count",
    }
    (args.out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_report(
        args.out_dir / "OVERHEAD.md",
        components,
        scale,
        inventory,
        args.capacity_factor,
    )
    print(f"Wrote overhead matrix to {args.out_dir}")


if __name__ == "__main__":
    main()
