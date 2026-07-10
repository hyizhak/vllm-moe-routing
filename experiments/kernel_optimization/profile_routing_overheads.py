#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile routing overheads for Top-k vs LASER serving shapes.

This script intentionally measures small pieces of the routing path:

* vLLM fused topk_softmax baseline
* LASER CUDA routing kernel with precomputed noise
* subsample_noise.uniform_ for the full [tokens, experts] tensor
* steady deterministic comm-only LASER call-site approximation:
  optional subsample_noise.uniform_ + laser_routing

Run outside the sandbox when CUDA devices are required.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile, record_function

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_BIN = REPO_ROOT / ".venv" / "bin"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

from experiments.kernel_optimization.run import (  # noqa: E402
    build_jit_extension,
    make_binding_source,
    module_name_for,
)
from vllm import _custom_ops as ops  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--m-choices", type=int, nargs="+", default=[7, 8, 9])
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--locality-penalty-scale", type=float, default=0.25)
    parser.add_argument("--locality-remote-fraction", type=float, default=0.5)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"),
                        default="bfloat16")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--laser-backends", default="jit,installed")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "kernel_optimization"
        / "notes" / "routing_overhead_profile.json",
    )
    return parser.parse_args()


def git_output(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), *args],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
    return values[idx]


def summarize(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "samples_ms": samples,
        "avg_ms": sum(samples) / len(samples),
        "min_ms": ordered[0],
        "p50_ms": percentile(ordered, 0.5),
        "p90_ms": percentile(ordered, 0.9),
        "max_ms": ordered[-1],
    }


def measure_cuda(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    samples: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    sample_ms: list[float] = []
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        sample_ms.append(start.elapsed_time(end) / iters)
    return summarize(sample_ms)


def get_laser_backend_ops(backends: list[str], args: argparse.Namespace):
    backend_ops: dict[str, Callable[..., None]] = {}
    if "installed" in backends:
        importlib.import_module("vllm._moe_C")
        backend_ops["installed"] = torch.ops._moe_C.laser_routing

    if "jit" in backends:
        binding_source = make_binding_source()
        module_name = module_name_for(binding_source, args.force_rebuild)
        module, compile_s, build_dir = build_jit_extension(
            module_name=module_name,
            binding_source=binding_source,
            verbose=args.verbose_build,
        )
        del module
        backend_ops["jit"] = getattr(torch.ops, module_name).laser_routing
        backend_ops["_jit_info"] = {  # type: ignore[assignment]
            "module_name": module_name,
            "build_dir": str(build_dir),
            "compile_s": compile_s,
        }
    return backend_ops


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for routing overhead profiling.")

    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    m_values = sorted(set(args.m_choices))
    max_m = max(m_values)
    if args.top_k < 1 or args.top_k > args.num_experts:
        raise ValueError("--top-k must be in [1, num_experts].")
    max_candidates = min(
        max(args.max_candidates, args.top_k),
        args.num_experts,
    )
    if max_m > max_candidates:
        raise ValueError("--m-choices cannot exceed --max-candidates.")

    device = torch.device(f"cuda:{args.device}")
    gating_output = torch.randn(
        (args.num_tokens, args.num_experts),
        device=device,
        dtype=dtype,
    ).contiguous()
    hidden_states = torch.empty((args.num_tokens, 1), device=device, dtype=dtype)

    baseline_weights = torch.empty(
        (args.num_tokens, args.top_k),
        device=device,
        dtype=torch.float32,
    )
    baseline_ids = torch.empty(
        (args.num_tokens, args.top_k),
        device=device,
        dtype=torch.int32,
    )
    token_expert_indices = torch.empty_like(baseline_ids)

    laser_weights = torch.empty_like(baseline_weights)
    laser_ids = torch.empty_like(baseline_ids)
    counts = torch.empty((args.num_experts,), device=device, dtype=torch.float32)
    loads = torch.empty_like(counts)
    loads.zero_()
    locality_costs = torch.zeros_like(counts)
    num_remote = int(args.num_experts * args.locality_remote_fraction)
    if num_remote > 0:
        locality_costs[-num_remote:] = 1.0
    select_noise = gating_output
    subsample_noise = torch.empty_like(gating_output)
    subsample_noise.uniform_(0, 1)
    expert_locality_ranks = torch.empty((0,), device=device, dtype=torch.int32)
    token_owner_ranks = torch.empty((0,), device=device, dtype=torch.int32)

    def run_topk_softmax() -> None:
        ops.topk_softmax(
            baseline_weights,
            baseline_ids,
            token_expert_indices,
            gating_output,
            False,
        )

    def run_torch_fused_topk() -> None:
        # Includes Python allocation overhead from the public fused_topk helper.
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk

        fused_topk(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=args.top_k,
            renormalize=False,
            indices_type=torch.int32,
        )

    def run_noise_fill() -> None:
        subsample_noise.uniform_(0, 1)

    requested_backends = [
        name.strip()
        for name in args.laser_backends.split(",")
        if name.strip()
    ]
    unknown = sorted(set(requested_backends) - {"jit", "installed"})
    if unknown:
        raise ValueError(f"Unknown LASER backends: {', '.join(unknown)}")
    backend_ops = get_laser_backend_ops(requested_backends, args)
    jit_info = backend_ops.pop("_jit_info", None)

    def make_laser_kernel(op: Callable[..., None], m_choices: int):
        def run() -> None:
            op(
                laser_weights,
                laser_ids,
                counts,
                gating_output,
                loads,
                locality_costs,
                expert_locality_ranks,
                token_owner_ranks,
                select_noise,
                subsample_noise,
                args.top_k,
                max_candidates,
                m_choices,
                args.epsilon_high,
                args.t_fix,
                0.0,
                args.locality_penalty_scale,
                False,
                False,
                0,
            )

        return run

    def make_laser_steady(op: Callable[..., None], m_choices: int):
        run_kernel = make_laser_kernel(op, m_choices)
        needs_subsample_noise = m_choices < max_candidates

        def run() -> None:
            if needs_subsample_noise:
                subsample_noise.uniform_(0, 1)
            run_kernel()

        return run

    def make_laser_alloc_steady(op: Callable[..., None], m_choices: int):
        needs_subsample_noise = m_choices < max_candidates

        def run() -> None:
            local_weights = torch.empty(
                (args.num_tokens, args.top_k),
                device=device,
                dtype=torch.float32,
            )
            local_ids = torch.empty(
                (args.num_tokens, args.top_k),
                device=device,
                dtype=torch.int32,
            )
            if needs_subsample_noise:
                subsample_noise.uniform_(0, 1)
            op(
                local_weights,
                local_ids,
                counts,
                gating_output,
                loads,
                locality_costs,
                expert_locality_ranks,
                token_owner_ranks,
                select_noise,
                subsample_noise,
                args.top_k,
                max_candidates,
                m_choices,
                args.epsilon_high,
                args.t_fix,
                0.0,
                args.locality_penalty_scale,
                False,
                False,
                0,
            )

        return run

    results: dict[str, Any] = {
        "topk_softmax": measure_cuda(
            run_topk_softmax,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "torch_fused_topk": measure_cuda(
            run_torch_fused_topk,
            warmup=max(args.warmup // 10, 1),
            iters=max(args.iters // 10, 1),
            samples=args.samples,
        ),
        "subsample_noise_uniform": measure_cuda(
            run_noise_fill,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "laser": {},
    }

    for backend, op in backend_ops.items():
        backend_result: dict[str, Any] = {}
        for m_choices in m_values:
            kernel_result = measure_cuda(
                make_laser_kernel(op, m_choices),
                warmup=args.warmup,
                iters=args.iters,
                samples=args.samples,
            )
            steady_result = measure_cuda(
                make_laser_steady(op, m_choices),
                warmup=args.warmup,
                iters=args.iters,
                samples=args.samples,
            )
            alloc_steady_result = measure_cuda(
                make_laser_alloc_steady(op, m_choices),
                warmup=max(args.warmup // 10, 1),
                iters=max(args.iters // 10, 1),
                samples=args.samples,
            )
            needs_subsample_noise = m_choices < max_candidates
            backend_result[str(m_choices)] = {
                "kernel": kernel_result,
                "steady_uniform_plus_kernel": steady_result,
                "alloc_steady_uniform_plus_kernel": alloc_steady_result,
                "subsample_noise_used": needs_subsample_noise,
                "steady_minus_topk_softmax_ms": (
                    steady_result["avg_ms"] - results["topk_softmax"]["avg_ms"]
                ),
                "alloc_steady_minus_torch_fused_topk_ms": (
                    alloc_steady_result["avg_ms"]
                    - results["torch_fused_topk"]["avg_ms"]
                ),
                "noise_share_of_steady": (
                    results["subsample_noise_uniform"]["avg_ms"]
                    / steady_result["avg_ms"]
                    if needs_subsample_noise and steady_result["avg_ms"] > 0
                    else 0.0
                ),
            }
        results["laser"][backend] = backend_result

    trace_path = None
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = args.trace_dir / "routing_overheads_trace.json"
        trace_backend = requested_backends[0]
        trace_op = backend_ops[trace_backend]
        trace_laser = make_laser_steady(trace_op, m_values[0])
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with record_function("topk_softmax"):
                run_topk_softmax()
            with record_function("subsample_noise_uniform"):
                run_noise_fill()
            with record_function(f"laser_{trace_backend}_steady_m{m_values[0]}"):
                trace_laser()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(trace_path))

    output = {
        "config": {
            "num_tokens": args.num_tokens,
            "num_experts": args.num_experts,
            "top_k": args.top_k,
            "max_candidates": max_candidates,
            "m_choices": m_values,
            "epsilon_high": args.epsilon_high,
            "t_fix": args.t_fix,
            "locality_penalty_scale": args.locality_penalty_scale,
            "locality_remote_fraction": args.locality_remote_fraction,
            "dtype": args.dtype,
            "device": torch.cuda.get_device_name(args.device),
            "seed": args.seed,
            "warmup": args.warmup,
            "iters": args.iters,
            "samples": args.samples,
            "laser_backends": requested_backends,
        },
        "git": {
            "head": git_output(["rev-parse", "HEAD"]),
            "status_short": git_output(["status", "--short"]),
            "diff_shortstat": git_output(["diff", "--shortstat"]),
        },
        "jit": jit_info,
        "trace_path": str(trace_path) if trace_path is not None else None,
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
