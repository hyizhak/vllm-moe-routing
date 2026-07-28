#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, check, and benchmark the LASER routing CUDA kernel.

This runner JIT-builds the local `csrc/moe/laser_routing_kernels.cu` file so
kernel optimization rounds can be evaluated without reinstalling vLLM.

Examples:
  ./.venv/bin/python experiments/kernel_optimization/run.py
  ./.venv/bin/python experiments/kernel_optimization/run.py --random-mode
  ./.venv/bin/python experiments/kernel_optimization/run.py \
      --warmup 100 --iters 1000 --backends jit,installed
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Callable

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile
from torch.utils.cpp_extension import load

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = Path(__file__).resolve().parent
VENV_BIN = REPO_ROOT / ".venv" / "bin"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

if VENV_BIN.exists():
    os.environ["PATH"] = f"{VENV_BIN}:{os.environ.get('PATH', '')}"

KERNEL_PATH = REPO_ROOT / "csrc" / "moe" / "laser_routing_kernels.cu"
MOE_OPS_HEADER = REPO_ROOT / "csrc" / "moe" / "moe_ops.h"
REGISTRATION_HEADER = REPO_ROOT / "csrc" / "core" / "registration.h"
CUDA_COMPAT_HEADER = REPO_ROOT / "csrc" / "cuda_compat.h"
CUB_HELPERS_HEADER = REPO_ROOT / "csrc" / "cub_helpers.h"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--num-experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=16)
    parser.add_argument("--m-choices", type=int, default=12)
    parser.add_argument("--epsilon-high", type=float, default=0.7)
    parser.add_argument("--t-fix", type=float, default=0.15)
    parser.add_argument(
        "--t-fix-reference",
        choices=("top1", "topk"),
        default="top1",
        help="Anchor for the candidate threshold: t_fix * s(1) (legacy) "
        "or t_fix * s(k).",
    )
    parser.add_argument("--load-scale-factor", type=float, default=1.0)
    parser.add_argument("--locality-penalty-scale", type=float, default=0.0)
    parser.add_argument("--locality-remote-fraction", type=float, default=0.0)
    parser.add_argument("--use-token-locality", action="store_true")
    parser.add_argument("--num-ranks", type=int, default=2)
    parser.add_argument(
        "--scoring-func",
        choices=("softmax", "sigmoid"),
        default="softmax",
        help="Router score transform used by LASER routing.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--index-dtype", choices=("int32", "int64"), default="int32")
    parser.add_argument("--random-mode", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument(
        "--backends",
        default="jit",
        help="Comma-separated backends: jit,installed,torch.",
    )
    parser.add_argument(
        "--profile-backend",
        choices=("jit", "installed", "torch"),
        default=None,
    )
    parser.add_argument("--profile-dir", default=None)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--print-paths", action="store_true")
    return parser.parse_args()


def make_binding_source() -> str:
    return f"""
#include "{REGISTRATION_HEADER.as_posix()}"
#include "{MOE_OPS_HEADER.as_posix()}"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {{
  m.def(
      "laser_routing(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
      "counts, Tensor gating_output, Tensor loads, Tensor locality_costs, "
      "Tensor expert_locality_ranks, Tensor token_owner_ranks, Tensor "
      "select_noise, Tensor subsample_noise, int top_k, int max_candidates, "
      "int m_choices, float epsilon_high, float t_fix, float "
      "load_scale_factor, float locality_penalty_scale, bool is_random_mode, "
      "bool use_token_locality, int scoring_func, "
      "Tensor? rank_node_ids=None, float token_tier_local=0., "
      "float token_tier_intra=1., float token_tier_inter=1., "
      "bool t_fix_use_topk_ref=False, bool post_balance=False, "
      "float post_balance_capacity_factor=1.1, "
      "int post_balance_num_ranks=0, "
      "Tensor? post_balance_expert_ranks=None, "
      "Tensor? post_balance_capacity=None, "
      "int post_balance_max_candidates=0, "
      "int post_balance_m_choices=0, "
      "bool minimize_fanout=False, int fanout_source_rank=0, "
      "int fanout_num_ranks=0, "
      "Tensor? post_balance_rank_load_workspace=None, "
      "Tensor? post_balance_pool_ids_workspace=None, "
      "Tensor? post_balance_pool_prob_workspace=None) -> ()");
  m.impl("laser_routing", torch::kCUDA, &laser_routing);
}}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
"""


def module_name_for(binding_source: str, force_rebuild: bool) -> str:
    digest = hashlib.sha256()
    for path in (
        KERNEL_PATH,
        MOE_OPS_HEADER,
        REGISTRATION_HEADER,
        CUDA_COMPAT_HEADER,
        CUB_HELPERS_HEADER,
    ):
        digest.update(path.read_bytes())
    digest.update(binding_source.encode("utf-8"))
    digest.update(torch.__version__.encode("utf-8"))
    digest.update((torch.version.cuda or "cpu").encode("utf-8"))
    if force_rebuild:
        digest.update(str(time.time_ns()).encode("utf-8"))
    return f"laser_routing_eval_{digest.hexdigest()[:12]}"


def build_jit_extension(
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
    if not binding_path.exists() or binding_path.read_text(
        encoding="utf-8"
    ) != binding_source:
        binding_path.write_text(binding_source, encoding="utf-8")

    start = time.perf_counter()
    module = load(
        name=module_name,
        sources=[str(binding_path), str(KERNEL_PATH)],
        extra_include_paths=[str(REPO_ROOT / "csrc"), str(REPO_ROOT / "csrc" / "moe")],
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
    return module, time.perf_counter() - start, build_root


def laser_reference(
    gating_output: torch.Tensor,
    loads: torch.Tensor,
    locality_costs: torch.Tensor,
    expert_locality_ranks: torch.Tensor,
    token_owner_ranks: torch.Tensor,
    select_noise: torch.Tensor,
    subsample_noise: torch.Tensor,
    top_k: int,
    max_candidates: int,
    m_choices: int,
    epsilon_high: float,
    t_fix: float,
    load_scale_factor: float,
    locality_penalty_scale: float,
    is_random_mode: bool,
    use_token_locality: bool,
    scoring_func: str,
    t_fix_use_topk_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if scoring_func == "sigmoid":
        probs = torch.sigmoid(gating_output.float())
    else:
        probs = F.softmax(gating_output.float(), dim=-1)

    base_weights, base_indices = torch.topk(probs, top_k, dim=-1)
    needs_laser = base_weights.sum(dim=-1) < epsilon_high

    if t_fix_use_topk_ref:
        threshold = base_weights[:, top_k - 1 : top_k] * t_fix
    else:
        threshold = base_weights[:, :1] * t_fix
    mask_t = probs >= threshold
    mask_t.scatter_(1, base_indices, True)

    candidate_scores = select_noise.float() if is_random_mode else probs
    candidate_scores = candidate_scores.masked_fill(~mask_t, -float("inf"))
    candidate_values, candidate_indices = torch.topk(
        candidate_scores, k=max_candidates, dim=-1
    )

    subsample_scores = torch.gather(subsample_noise.float(), 1, candidate_indices)
    subsample_scores = subsample_scores.masked_fill(
        candidate_values == -float("inf"), -float("inf")
    )
    _, subset_local_indices = torch.topk(subsample_scores, k=m_choices, dim=-1)
    subset_indices = torch.gather(candidate_indices, 1, subset_local_indices)

    subset_mask = torch.zeros_like(mask_t)
    subset_mask.scatter_(1, subset_indices, True)
    subset_mask &= mask_t

    if use_token_locality:
        locality = (
            expert_locality_ranks.view(1, -1) != token_owner_ranks.view(-1, 1)
        ).float()
    else:
        locality = locality_costs.float().view(1, -1)

    sort_keys = (
        loads.float().view(1, -1) * load_scale_factor
        + locality * locality_penalty_scale
        - probs
    )
    sort_keys = sort_keys.masked_fill(~subset_mask, float("inf"))
    _, laser_ids = torch.topk(sort_keys, top_k, dim=-1, largest=False)
    laser_weights = torch.gather(probs, 1, laser_ids)

    final_ids = torch.where(needs_laser.unsqueeze(1), laser_ids, base_indices)
    final_weights = torch.where(needs_laser.unsqueeze(1), laser_weights, base_weights)

    counts = torch.zeros(
        gating_output.size(1), device=gating_output.device, dtype=torch.float32
    )
    counts.scatter_add_(
        0,
        final_ids.reshape(-1).to(torch.int64),
        torch.ones(final_ids.numel(), device=gating_output.device, dtype=torch.float32),
    )

    return final_weights.float(), final_ids.to(torch.int64), counts


def benchmark(fn: Callable[[], None], warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if iters <= 0:
        return {"avg_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0}

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    latencies: list[float] = []

    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        latencies.append(start.elapsed_time(end))

    latencies.sort()
    return {
        "avg_ms": sum(latencies) / len(latencies),
        "p50_ms": latencies[len(latencies) // 2],
        "p90_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.9))],
    }


def maybe_profile(
    backend: str,
    fn: Callable[[], None],
    profile_backend: str | None,
    profile_dir: str | None,
) -> str | None:
    if backend != profile_backend or profile_dir is None:
        return None

    out_dir = Path(profile_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"laser_routing_{backend}.json"
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    return str(trace_path)


def check_results(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    counts: torch.Tensor,
    ref_weights: torch.Tensor,
    ref_indices: torch.Tensor,
    ref_counts: torch.Tensor,
    dtype: torch.dtype,
    compare_counts: bool,
) -> dict[str, bool]:
    weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
    result = {
        "weights_match": torch.allclose(
            topk_weights, ref_weights, atol=weight_atol, rtol=0
        ),
        "ids_match": torch.equal(topk_indices.to(torch.int64), ref_indices),
        "counts_match": True,
    }
    if compare_counts:
        result["counts_match"] = torch.equal(counts, ref_counts)
    return result


def main() -> None:
    args = parse_args()

    if args.print_paths:
        print(
            json.dumps(
                {
                    "repo_root": str(REPO_ROOT),
                    "kernel": str(KERNEL_PATH),
                    "moe_ops_header": str(MOE_OPS_HEADER),
                    "registration_header": str(REGISTRATION_HEADER),
                },
                indent=2,
            )
        )
        return

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to evaluate LASER routing.")

    requested_backends = [
        name.strip() for name in args.backends.split(",") if name.strip()
    ]
    allowed_backends = {"jit", "installed", "torch"}
    unknown_backends = sorted(set(requested_backends) - allowed_backends)
    if unknown_backends:
        raise ValueError(f"Unknown backend(s): {', '.join(unknown_backends)}")
    if not requested_backends:
        raise ValueError("At least one backend must be requested.")

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    index_dtype = {"int32": torch.int32, "int64": torch.int64}[args.index_dtype]

    num_tokens = args.num_tokens
    num_experts = args.num_experts
    top_k = args.top_k
    max_candidates = min(max(args.max_candidates, top_k), num_experts)
    m_choices = min(max(args.m_choices, top_k), max_candidates)

    if top_k < 1 or top_k > num_experts:
        raise ValueError("top_k must be in [1, num_experts].")
    if args.num_ranks < 1:
        raise ValueError("num_ranks must be at least 1.")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    gating_output = torch.randn((num_tokens, num_experts), device="cuda", dtype=dtype)
    loads = torch.rand((num_experts,), device="cuda", dtype=torch.float32)
    locality_costs = torch.zeros((num_experts,), device="cuda", dtype=torch.float32)
    remote_fraction = min(max(args.locality_remote_fraction, 0.0), 1.0)
    num_remote = int(num_experts * remote_fraction)
    if num_remote > 0:
        locality_costs[-num_remote:] = 1.0

    if args.use_token_locality:
        expert_locality_ranks = (
            torch.arange(num_experts, device="cuda", dtype=torch.int32) % args.num_ranks
        ).contiguous()
        token_owner_ranks = torch.randint(
            0, args.num_ranks, (num_tokens,), device="cuda", dtype=torch.int32
        )
    else:
        expert_locality_ranks = torch.empty((0,), device="cuda", dtype=torch.int32)
        token_owner_ranks = torch.empty((0,), device="cuda", dtype=torch.int32)

    select_noise = torch.rand_like(gating_output)
    subsample_noise = torch.rand_like(gating_output)

    ref_weights, ref_indices, ref_counts = laser_reference(
        gating_output=gating_output,
        loads=loads,
        locality_costs=locality_costs,
        expert_locality_ranks=expert_locality_ranks,
        token_owner_ranks=token_owner_ranks,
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
        use_token_locality=args.use_token_locality,
        scoring_func=args.scoring_func,
        t_fix_use_topk_ref=args.t_fix_reference == "topk",
    )

    topk_weights = torch.empty((num_tokens, top_k), device="cuda", dtype=torch.float32)
    topk_indices = torch.empty((num_tokens, top_k), device="cuda", dtype=index_dtype)
    counts = torch.empty((num_experts,), device="cuda", dtype=torch.float32)

    def run_kernel(op: Callable[..., None]) -> None:
        counts.zero_()
        op(
            topk_weights,
            topk_indices,
            counts,
            gating_output,
            loads,
            locality_costs,
            expert_locality_ranks,
            token_owner_ranks,
            select_noise,
            subsample_noise,
            top_k,
            max_candidates,
            m_choices,
            args.epsilon_high,
            args.t_fix,
            args.load_scale_factor,
            args.locality_penalty_scale,
            args.random_mode,
            args.use_token_locality,
            1 if args.scoring_func == "sigmoid" else 0,
            t_fix_use_topk_ref=args.t_fix_reference == "topk",
        )

    runners: dict[str, Callable[[], None]] = {}
    module_name: str | None = None
    jit_module: ModuleType | None = None
    compile_s = 0.0
    build_dir: Path | None = None
    if "jit" in requested_backends:
        binding_source = make_binding_source()
        module_name = module_name_for(binding_source, args.force_rebuild)
        jit_module, compile_s, build_dir = build_jit_extension(
            module_name=module_name,
            binding_source=binding_source,
            verbose=args.verbose_build,
        )
        jit_op = getattr(torch.ops, module_name).laser_routing

        def run_jit() -> None:
            run_kernel(jit_op)

        runners["jit"] = run_jit

    if "installed" in requested_backends:
        importlib.import_module("vllm._moe_C")
        installed_op = torch.ops._moe_C.laser_routing

        def run_installed() -> None:
            run_kernel(installed_op)

        runners["installed"] = run_installed

    if "torch" in requested_backends:

        def run_torch() -> None:
            weights, indices, local_counts = laser_reference(
                gating_output=gating_output,
                loads=loads,
                locality_costs=locality_costs,
                expert_locality_ranks=expert_locality_ranks,
                token_owner_ranks=token_owner_ranks,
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
                use_token_locality=args.use_token_locality,
                scoring_func=args.scoring_func,
                t_fix_use_topk_ref=args.t_fix_reference == "topk",
            )
            topk_weights.copy_(weights)
            topk_indices.copy_(indices.to(dtype=index_dtype))
            counts.copy_(local_counts)

        runners["torch"] = run_torch

    if args.profile_backend and args.profile_dir is None:
        args.profile_dir = str(EXPERIMENT_ROOT / ".cache" / "profiles")

    compare_counts = args.load_scale_factor != 0.0
    results: dict[str, dict[str, float | bool | str | None]] = {}
    for backend in requested_backends:
        runner = runners[backend]
        runner()
        torch.cuda.synchronize()

        backend_result: dict[str, float | bool | str | None] = check_results(
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            counts=counts,
            ref_weights=ref_weights,
            ref_indices=ref_indices,
            ref_counts=ref_counts,
            dtype=dtype,
            compare_counts=compare_counts,
        )
        trace_path = maybe_profile(
            backend=backend,
            fn=runner,
            profile_backend=args.profile_backend,
            profile_dir=args.profile_dir,
        )
        if trace_path is not None:
            backend_result["profile_trace"] = trace_path

        if not args.check_only:
            latency = benchmark(runner, warmup=args.warmup, iters=args.iters)
            latency["routes_per_s"] = (
                float(num_tokens * top_k) / (latency["avg_ms"] / 1000.0)
                if latency["avg_ms"] > 0
                else 0.0
            )
            backend_result.update(latency)

        results[backend] = backend_result

    output = {
        "config": {
            "num_tokens": num_tokens,
            "num_experts": num_experts,
            "top_k": top_k,
            "max_candidates": max_candidates,
            "m_choices": m_choices,
            "scoring_func": args.scoring_func,
            "dtype": args.dtype,
            "index_dtype": args.index_dtype,
            "random_mode": args.random_mode,
            "epsilon_high": args.epsilon_high,
            "t_fix": args.t_fix,
            "load_scale_factor": args.load_scale_factor,
            "locality_penalty_scale": args.locality_penalty_scale,
            "locality_remote_fraction": remote_fraction,
            "use_token_locality": args.use_token_locality,
            "num_ranks": args.num_ranks if args.use_token_locality else None,
            "cuda_device": torch.cuda.get_device_name(0),
            "compare_counts": compare_counts,
        },
        "jit_build": {
            "module_name": module_name,
            "module_file": (
                getattr(jit_module, "__file__", None)
                if jit_module is not None
                else None
            ),
            "build_dir": str(build_dir) if build_dir is not None else None,
            "compile_s": compile_s,
        },
        "results": results,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
