# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the LASER routing CUDA kernel against Triton and a torch reference.

Examples:
  ./.venv/bin/python benchmarks/kernels/benchmark_laser_routing.py
  ./.venv/bin/python benchmarks/kernels/benchmark_laser_routing.py \
      --num-tokens 4096 --num-experts 128 --top-k 8 --dtype bfloat16 \
      --backends cuda,triton --profile-backend cuda --profile-dir /tmp/laser_trace
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.fused_moe import _laser_routing_kernel
from vllm.platforms import current_platform


def laser_routing_reference(
    gating_output: torch.Tensor,
    loads: torch.Tensor,
    locality_costs: torch.Tensor,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = F.softmax(gating_output.float(), dim=-1)

    base_weights, base_indices = torch.topk(probs, top_k, dim=-1)
    topk_mass = base_weights.sum(dim=-1)
    needs_laser = topk_mass < epsilon_high

    threshold = base_weights[:, top_k - 1 : top_k] * t_fix
    mask_t = probs >= threshold
    mask_t.scatter_(1, base_indices, True)

    candidate_scores = select_noise.float() if is_random_mode else probs
    candidate_scores = candidate_scores.masked_fill(~mask_t, -float("inf"))
    candidate_values, candidate_indices = torch.topk(
        candidate_scores, k=max_candidates, dim=-1
    )

    subsample_scores = torch.gather(
        subsample_noise.float(), 1, candidate_indices
    )
    subsample_scores = subsample_scores.masked_fill(
        candidate_values == -float("inf"), -float("inf")
    )
    _, subset_local_indices = torch.topk(
        subsample_scores, k=m_choices, dim=-1
    )
    subset_indices = torch.gather(candidate_indices, 1, subset_local_indices)

    subset_mask = torch.zeros_like(mask_t)
    subset_mask.scatter_(1, subset_indices, True)
    subset_mask &= mask_t

    sort_keys = (
        loads.float().unsqueeze(0) * load_scale_factor
        + locality_costs.float().unsqueeze(0) * locality_penalty_scale
        - probs
    )
    sort_keys = sort_keys.masked_fill(~subset_mask, float("inf"))
    _, laser_ids = torch.topk(sort_keys, top_k, dim=-1, largest=False)
    laser_weights = torch.gather(probs, 1, laser_ids)

    final_ids = torch.where(needs_laser.unsqueeze(1), laser_ids, base_indices)
    final_weights = torch.where(
        needs_laser.unsqueeze(1), laser_weights, base_weights
    )

    counts = torch.zeros(
        gating_output.size(1), device=gating_output.device, dtype=torch.float32
    )
    flat_indices = final_ids.reshape(-1).to(torch.int64)
    ones = torch.ones_like(flat_indices, dtype=torch.float32)
    counts.scatter_add_(0, flat_indices, ones)

    return final_weights.to(torch.float32), final_ids.to(torch.int32), counts


def benchmark(
    fn: Callable[[], None],
    warmup: int,
    iters: int,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    latencies_ms: list[float] = []

    for _ in range(iters):
        start.record()
        fn()
        end.record()
        end.synchronize()
        latencies_ms.append(start.elapsed_time(end))

    latencies_ms.sort()
    return {
        "avg_ms": sum(latencies_ms) / len(latencies_ms),
        "p50_ms": latencies_ms[len(latencies_ms) // 2],
        "p90_ms": latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.9))],
    }


def maybe_profile(
    backend_name: str,
    fn: Callable[[], None],
    profile_backend: str | None,
    profile_dir: str | None,
) -> None:
    if profile_backend != backend_name or profile_dir is None:
        return

    out_dir = Path(profile_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"laser_{backend_name}.json"

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()

    prof.export_chrome_trace(str(trace_path))
    print(f"saved profiler trace to {trace_path}")


def main() -> None:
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
    parser.add_argument("--backends", type=str, default="cuda,triton,torch")
    parser.add_argument("--profile-backend", choices=["cuda", "triton", "torch"],
                        default=None)
    parser.add_argument("--profile-dir", type=str, default=None)
    args = parser.parse_args()

    if not current_platform.is_cuda() or not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required to benchmark LASER routing.")

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]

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

    ref_weights, ref_ids, ref_counts = laser_routing_reference(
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

    def run_cuda() -> None:
        counts.zero_()
        ops.laser_routing(
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            counts=counts,
            gating_output=gating_output.contiguous(),
            loads=loads.contiguous(),
            locality_costs=locality_costs.contiguous(),
            select_noise=select_noise.contiguous(),
            subsample_noise=subsample_noise.contiguous(),
            top_k=top_k,
            max_candidates=max_candidates,
            m_choices=m_choices,
            epsilon_high=args.epsilon_high,
            t_fix=args.t_fix,
            load_scale_factor=args.load_scale_factor,
            locality_penalty_scale=args.locality_penalty_scale,
            is_random_mode=args.random_mode,
        )

    block_size = max(1 << (num_experts - 1).bit_length(), 128)

    def run_triton() -> None:
        counts.zero_()
        _laser_routing_kernel[(num_tokens,)](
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

    def run_torch() -> None:
        weights, ids, local_counts = laser_routing_reference(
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

    runners = {
        "cuda": run_cuda,
        "triton": run_triton,
        "torch": run_torch,
    }

    requested_backends = [name.strip() for name in args.backends.split(",") if name.strip()]
    for backend in requested_backends:
        if backend not in runners:
            raise ValueError(f"Unknown backend '{backend}'")

    results: dict[str, dict[str, float | bool]] = {}
    for backend in requested_backends:
        fn = runners[backend]
        fn()
        torch.cuda.synchronize()

        weight_atol = 5e-4 if dtype == torch.float32 else 3e-3
        ids_match = torch.equal(topk_ids, ref_ids)
        counts_match = torch.equal(counts, ref_counts)
        weights_match = torch.allclose(
            topk_weights, ref_weights, atol=weight_atol, rtol=0
        )

        maybe_profile(backend, fn, args.profile_backend, args.profile_dir)

        latency = benchmark(fn, warmup=args.warmup, iters=args.iters)
        latency["routes_per_s"] = (
            float(num_tokens * top_k) / (latency["avg_ms"] / 1000.0)
        )
        results[backend] = {
            **latency,
            "ids_match": ids_match,
            "counts_match": counts_match,
            "weights_match": weights_match,
        }

    summary = {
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
            "profile_dir": os.path.abspath(args.profile_dir) if args.profile_dir else None,
        },
        "results": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
