#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT-compile and benchmark the LASER routing kernel in one pass.

Examples:
  ./.venv/bin/python experiments/kernel_optimization/run.py
  ./.venv/bin/python experiments/kernel_optimization/run.py \
      --num-tokens 4096 --num-experts 128 --top-k 8 --dtype bfloat16 \
      --backends jit,installed,torch --profile-backend jit
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Callable

import torch
from torch.utils.cpp_extension import load

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
VENV_BIN = REPO_ROOT / ".venv" / "bin"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

from vllm.platforms import current_platform  # noqa: E402

PATHS = {
    "laser_kernel": REPO_ROOT / "csrc" / "moe" / "laser_routing_kernels.cu",
    "moe_ops_header": REPO_ROOT / "csrc" / "moe" / "moe_ops.h",
    "registration_header": REPO_ROOT / "csrc" / "core" / "registration.h",
    "cuda_compat_header": REPO_ROOT / "csrc" / "cuda_compat.h",
    "cub_helpers_header": REPO_ROOT / "csrc" / "cub_helpers.h",
    "benchmark_script": REPO_ROOT / "benchmarks" / "kernels"
    / "benchmark_laser_routing.py",
    "fused_moe_python": REPO_ROOT / "vllm" / "model_executor" / "layers"
    / "fused_moe" / "fused_moe.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--m-choices", type=int, default=12)
    parser.add_argument("--epsilon-high", type=float, default=0.7)
    parser.add_argument("--t-fix", type=float, default=0.15)
    parser.add_argument("--load-scale-factor", type=float, default=1.0)
    parser.add_argument("--locality-penalty-scale", type=float, default=0.0)
    parser.add_argument("--locality-remote-fraction", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"],
                        default="bfloat16")
    parser.add_argument("--random-mode", action="store_true")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backends", type=str, default="jit,installed,torch")
    parser.add_argument("--profile-backend",
                        choices=["jit", "installed", "triton", "torch"],
                        default=None)
    parser.add_argument("--profile-dir", type=str, default=None)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--print-paths", action="store_true")
    return parser.parse_args()


def load_benchmark_module() -> ModuleType:
    module_path = PATHS["benchmark_script"]
    spec = importlib.util.spec_from_file_location(
        "laser_routing_benchmark_helpers", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load benchmark helpers from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_binding_source() -> str:
    registration_header = PATHS["registration_header"].as_posix()
    moe_ops_header = PATHS["moe_ops_header"].as_posix()
    return f"""
#include "{registration_header}"
#include "{moe_ops_header}"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {{
  m.def(
      "laser_routing(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "counts, Tensor gating_output, Tensor loads, Tensor locality_costs, "
      "Tensor select_noise, Tensor subsample_noise, int top_k, int "
      "max_candidates, int m_choices, float epsilon_high, float t_fix, "
      "float load_scale_factor, float locality_penalty_scale, bool "
      "is_random_mode) -> ()");
  m.impl("laser_routing", torch::kCUDA, &laser_routing);
}}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
"""


def compute_module_name(binding_source: str, force_rebuild: bool) -> str:
    fingerprint = hashlib.sha256()
    for path in (
        PATHS["laser_kernel"],
        PATHS["moe_ops_header"],
        PATHS["registration_header"],
        PATHS["cuda_compat_header"],
        PATHS["cub_helpers_header"],
        PATHS["benchmark_script"],
    ):
        fingerprint.update(path.read_bytes())
    fingerprint.update(binding_source.encode("utf-8"))
    fingerprint.update(torch.__version__.encode("utf-8"))
    cuda_version = torch.version.cuda or "cpu"
    fingerprint.update(cuda_version.encode("utf-8"))
    if force_rebuild:
        fingerprint.update(str(time.time_ns()).encode("utf-8"))
    return f"laser_routing_jit_{fingerprint.hexdigest()[:12]}"


def build_jit_module(
    module_name: str,
    binding_source: str,
    verbose: bool,
) -> tuple[ModuleType, float, Path]:
    cache_root = EXPERIMENT_ROOT / ".cache"
    generated_root = cache_root / "generated"
    build_root = cache_root / "torch_extensions" / module_name
    generated_root.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)

    binding_path = generated_root / f"{module_name}_bindings.cpp"
    binding_path.write_text(binding_source)

    start = time.perf_counter()
    module = load(
        name=module_name,
        sources=[
            str(binding_path),
            str(PATHS["laser_kernel"]),
        ],
        extra_include_paths=[
            str(REPO_ROOT / "csrc"),
            str(REPO_ROOT / "csrc" / "moe"),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=verbose,
        build_directory=str(build_root),
        is_python_module=True,
    )
    compile_s = time.perf_counter() - start
    return module, compile_s, build_root


def benchmark_backend(
    backend_name: str,
    runner: Callable[[], None],
    helper_module: ModuleType,
    profile_backend: str | None,
    profile_dir: str | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    counts: torch.Tensor,
    ref_weights: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_counts: torch.Tensor,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    num_tokens: int,
    top_k: int,
) -> dict[str, float | bool]:
    runner()
    torch.cuda.synchronize()

    weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
    results: dict[str, float | bool] = {
        "ids_match": torch.equal(topk_ids, ref_ids),
        "counts_match": torch.equal(counts, ref_counts),
        "weights_match": torch.allclose(
            topk_weights, ref_weights, atol=weight_atol, rtol=0
        ),
    }

    helper_module.maybe_profile(  # type: ignore[attr-defined]
        backend_name=backend_name,
        fn=runner,
        profile_backend=profile_backend,
        profile_dir=profile_dir,
    )
    latency = helper_module.benchmark(runner, warmup=warmup, iters=iters)  # type: ignore[attr-defined]
    latency["routes_per_s"] = float(num_tokens * top_k) / (latency["avg_ms"] / 1000.0)
    results.update(latency)
    return results


def main() -> None:
    args = parse_args()

    if args.print_paths:
        print(json.dumps({k: str(v) for k, v in PATHS.items()}, indent=2))
        return

    if not current_platform.is_cuda() or not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to run this experiment.")

    helper_module = load_benchmark_module()
    binding_source = make_binding_source()
    module_name = compute_module_name(binding_source, args.force_rebuild)
    jit_module, compile_s, build_dir = build_jit_module(
        module_name=module_name,
        binding_source=binding_source,
        verbose=args.verbose_build,
    )
    jit_op = getattr(torch.ops, module_name).laser_routing

    requested_backends = [
        backend.strip() for backend in args.backends.split(",") if backend.strip()
    ]
    supported_backends = {"jit", "installed", "triton", "torch"}
    unknown_backends = sorted(set(requested_backends) - supported_backends)
    if unknown_backends:
        raise ValueError(f"Unknown backends: {', '.join(unknown_backends)}")

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

    if args.profile_backend and args.profile_dir is None:
        args.profile_dir = str(EXPERIMENT_ROOT / ".cache" / "profiles")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    num_tokens = args.num_tokens
    num_experts = args.num_experts
    top_k = args.top_k
    max_candidates = min(max(args.max_candidates, top_k), num_experts)
    m_choices = min(max(args.m_choices, top_k), max_candidates)

    gating_output = torch.randn(
        (num_tokens, num_experts), device="cuda", dtype=dtype
    )
    loads = torch.rand((num_experts,), device="cuda", dtype=torch.float32)
    locality_costs = torch.zeros((num_experts,), device="cuda", dtype=torch.float32)
    remote_fraction = min(max(args.locality_remote_fraction, 0.0), 1.0)
    num_remote = int(num_experts * remote_fraction)
    if num_remote > 0:
        locality_costs[-num_remote:] = 1.0
    select_noise = torch.rand_like(gating_output)
    subsample_noise = torch.rand_like(gating_output)
    expert_locality_ranks = torch.empty((0,), device="cuda", dtype=torch.int32)
    token_owner_ranks = torch.empty((0,), device="cuda", dtype=torch.int32)

    ref_weights, ref_ids, ref_counts = helper_module.laser_routing_reference(  # type: ignore[attr-defined]
        gating_output=gating_output,
        loads=loads,
        locality_costs=locality_costs,
        select_noise=select_noise,
        subsample_noise=subsample_noise,
        top_k=top_k,
        max_candidates=max_candidates,
        m_choices=m_choices,
        epsilon_high=args.epsilon_high,
        t_fix=args.t_fix,
        load_scale_factor=args.load_scale_factor,
        locality_penalty_scale=args.locality_penalty_scale,
        is_random_mode=args.random_mode,
    )

    topk_weights = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.float32)
    topk_ids = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.int32)
    counts = torch.empty((num_experts,), device="cuda", dtype=torch.float32)

    def run_jit() -> None:
        counts.zero_()
        jit_op(
            topk_weights,
            topk_ids,
            counts,
            gating_output.contiguous(),
            loads.contiguous(),
            locality_costs.contiguous(),
            select_noise.contiguous(),
            subsample_noise.contiguous(),
            top_k,
            max_candidates,
            m_choices,
            args.epsilon_high,
            args.t_fix,
            args.load_scale_factor,
            args.locality_penalty_scale,
            args.random_mode,
        )

    runners: dict[str, Callable[[], None]] = {"jit": run_jit}

    if "installed" in requested_backends:
        importlib.import_module("vllm._moe_C")

        installed_op = torch.ops._moe_C.laser_routing

        def run_installed() -> None:
            counts.zero_()
            installed_op(
                topk_weights,
                topk_ids,
                counts,
                gating_output.contiguous(),
                loads.contiguous(),
                locality_costs.contiguous(),
                expert_locality_ranks,
                token_owner_ranks,
                select_noise.contiguous(),
                subsample_noise.contiguous(),
                top_k,
                max_candidates,
                m_choices,
                args.epsilon_high,
                args.t_fix,
                args.load_scale_factor,
                args.locality_penalty_scale,
                args.random_mode,
                False,
            )

        runners["installed"] = run_installed

    if "triton" in requested_backends:
        triton_kernel = helper_module._laser_routing_kernel  # type: ignore[attr-defined]
        block_size = max(1 << (num_experts - 1).bit_length(), 128)

        def run_triton() -> None:
            counts.zero_()
            triton_kernel[(num_tokens,)](
                logits_ptr=gating_output,
                loads_ptr=loads,
                locality_costs_ptr=locality_costs,
                expert_locality_ranks_ptr=expert_locality_ranks,
                token_owner_ranks_ptr=token_owner_ranks,
                select_noise_ptr=select_noise,
                subsample_noise_ptr=subsample_noise,
                out_weights_ptr=topk_weights,
                out_indices_ptr=topk_ids,
                counts_ptr=counts,
                stride_logits_m=gating_output.stride(0),
                stride_logits_e=gating_output.stride(1),
                stride_sel_noise_m=select_noise.stride(0),
                stride_sel_noise_e=select_noise.stride(1),
                stride_sub_noise_m=subsample_noise.stride(0),
                stride_sub_noise_e=subsample_noise.stride(1),
                stride_out_m=topk_weights.stride(0),
                stride_out_k=topk_weights.stride(1),
                n_experts=num_experts,
                top_k=top_k,
                max_candidates=max_candidates,
                m_choices=m_choices,
                epsilon_high=args.epsilon_high,
                t_fix=args.t_fix,
                load_scale_factor=args.load_scale_factor,
                locality_penalty_scale=args.locality_penalty_scale,
                comm_cost_only=args.load_scale_factor == 0.0,
                use_token_locality=0,
                is_random_mode=int(args.random_mode),
                BLOCK_SIZE=block_size,
            )

        runners["triton"] = run_triton

    if "torch" in requested_backends:

        def run_torch() -> None:
            weights, ids, local_counts = helper_module.laser_routing_reference(  # type: ignore[attr-defined]
                gating_output=gating_output,
                loads=loads,
                locality_costs=locality_costs,
                select_noise=select_noise,
                subsample_noise=subsample_noise,
                top_k=top_k,
                max_candidates=max_candidates,
                m_choices=m_choices,
                epsilon_high=args.epsilon_high,
                t_fix=args.t_fix,
                load_scale_factor=args.load_scale_factor,
                locality_penalty_scale=args.locality_penalty_scale,
                is_random_mode=args.random_mode,
            )
            topk_weights.copy_(weights)
            topk_ids.copy_(ids)
            counts.copy_(local_counts)

        runners["torch"] = run_torch

    results = {}
    for backend in requested_backends:
        results[backend] = benchmark_backend(
            backend_name=backend,
            runner=runners[backend],
            helper_module=helper_module,
            profile_backend=args.profile_backend,
            profile_dir=args.profile_dir,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            counts=counts,
            ref_weights=ref_weights,
            ref_ids=ref_ids,
            ref_counts=ref_counts,
            dtype=dtype,
            warmup=args.warmup,
            iters=args.iters,
            num_tokens=num_tokens,
            top_k=top_k,
        )

    output = {
        "config": {
            "num_tokens": num_tokens,
            "num_experts": num_experts,
            "top_k": top_k,
            "max_candidates": max_candidates,
            "m_choices": m_choices,
            "dtype": args.dtype,
            "random_mode": args.random_mode,
            "locality_penalty_scale": args.locality_penalty_scale,
            "locality_remote_fraction": remote_fraction,
            "cuda_device": torch.cuda.get_device_name(0),
            "profile_dir": args.profile_dir,
            "paths": {k: str(v) for k, v in PATHS.items()},
        },
        "jit": {
            "module_name": module_name,
            "module_file": getattr(jit_module, "__file__", None),
            "build_dir": str(build_dir),
            "compile_s": compile_s,
        },
        "results": results,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
