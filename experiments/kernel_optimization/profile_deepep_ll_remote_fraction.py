#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile DeepEP dispatch/combine vs remote assignment fraction.

Run with torchrun, for example:

  torchrun --standalone --nproc-per-node=2 \
    experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py \
    --backend ll --num-tokens 128 --hidden-size 2048 --num-experts 64 --top-k 6

The benchmark constructs deterministic top-k ids with a requested fraction of
assignments targeting experts owned by another EP rank. It times DeepEP LL
dispatch+combine directly, without model compute or vLLM scheduling.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Any

import deep_ep
import torch
import torch.distributed as dist


DEEPEP_HT_SM90_DISPATCH_DYNAMIC_SMEM_BYTES = 196_608


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("ll", "ht"), default="ll")
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--max-tokens-per-rank", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument(
        "--remote-fractions",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--nvl-buffer-mb", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stable-route-seed",
        action="store_true",
        help=(
            "Use the same base random route layout across remote fractions. "
            "This makes fraction sweeps less sensitive to unrelated layout noise."
        ),
    )
    parser.add_argument("--out", type=str, default="")
    parser.add_argument(
        "--blocking-recv",
        action="store_true",
        help="Use DeepEP's blocking receive path instead of returned recv hooks.",
    )
    parser.add_argument(
        "--measure-parts",
        action="store_true",
        help=(
            "For the low-latency backend, also time dispatch without combine. "
            "The reported combine estimate is dispatch+combine minus dispatch-only."
        ),
    )
    parser.add_argument(
        "--use-fp8-dispatch",
        action="store_true",
        help=(
            "Use DeepEP low-latency FP8 dispatch and dequantize before combine. "
            "This models reducing dispatch communication for BF16 expert compute."
        ),
    )
    parser.add_argument(
        "--ht-default-config",
        action="store_true",
        help="Use DeepEP HT dispatch/combine default configs instead of rank configs.",
    )
    parser.add_argument(
        "--dispatch-only",
        action="store_true",
        help="Time only dispatch. For HT this skips combine; for LL this is equivalent to the dispatch-only part measurement.",
    )
    return parser.parse_args()


def check_deepep_ht_runtime_support() -> None:
    if not deep_ep.Buffer.is_sm90_compiled():
        return

    get_smem_size = getattr(
        deep_ep.Buffer, "get_intranode_dispatch_tma_smem_size", None
    )
    required_dynamic_smem = (
        int(get_smem_size())
        if get_smem_size is not None
        else DEEPEP_HT_SM90_DISPATCH_DYNAMIC_SMEM_BYTES
    )
    if required_dynamic_smem < 0:
        required_dynamic_smem = DEEPEP_HT_SM90_DISPATCH_DYNAMIC_SMEM_BYTES

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    max_dynamic_smem = getattr(
        props,
        "shared_memory_per_block_optin",
        getattr(props, "shared_memory_per_block", 0),
    )
    if max_dynamic_smem >= required_dynamic_smem:
        return

    capability = torch.cuda.get_device_capability(torch.cuda.current_device())
    raise RuntimeError(
        "DeepEP HT is not runnable on this device/build: "
        f"device={props.name!r}, compute_capability={capability[0]}.{capability[1]}, "
        f"max_dynamic_shared_memory_per_block={max_dynamic_smem} bytes, "
        f"required={required_dynamic_smem} bytes. "
        "The installed DeepEP package uses SM90 high-throughput kernels; "
        "use --backend ll on this machine or rebuild DeepEP for a compatible "
        "HT target."
    )


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    idx = min(len(values) - 1, max(0, int(round((len(values) - 1) * q))))
    return values[idx]


def summarize(samples: list[float]) -> dict[str, Any]:
    return {
        "samples_ms": samples,
        "avg_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "p50_ms": percentile(samples, 0.5),
        "p90_ms": percentile(samples, 0.9),
        "max_ms": max(samples),
    }


def dequant_fp8_dispatch(
    expert_x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    x_fp8, x_scales = expert_x
    assert x_fp8.is_contiguous()
    x_scales = x_scales.contiguous()
    num_experts = x_fp8.size(0)
    x_fp32 = x_fp8.to(torch.float32).view(num_experts, -1, 128)
    x_scales = x_scales.view(num_experts, -1, 1)
    return (x_fp32 * x_scales).view(x_fp8.size()).to(torch.bfloat16)


def make_topk_ids(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    world_size: int,
    rank: int,
    remote_fraction: float,
    device: torch.device,
    seed: int,
    stable_route_seed: bool = False,
) -> torch.Tensor:
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    local_ids = torch.arange(
        local_start,
        local_start + local_experts,
        dtype=torch.int64,
        device=device,
    )
    remote_ids = torch.cat(
        [
            torch.arange(0, local_start, dtype=torch.int64, device=device),
            torch.arange(
                local_start + local_experts,
                num_experts,
                dtype=torch.int64,
                device=device,
            ),
        ]
    )
    if remote_ids.numel() == 0:
        remote_ids = local_ids

    total = num_tokens * top_k
    num_remote = int(round(total * remote_fraction))
    num_remote = min(max(num_remote, 0), total)
    if top_k > local_ids.numel() or top_k > remote_ids.numel():
        raise ValueError(
            "top_k must be <= the number of local and remote experts "
            "to construct unique per-token synthetic routes."
        )

    gen = torch.Generator(device=device)
    route_seed = seed + 1009 * rank
    if not stable_route_seed:
        route_seed += int(remote_fraction * 10000)
    gen.manual_seed(route_seed)

    remote_mask = torch.zeros(total, dtype=torch.bool, device=device)
    if num_remote > 0:
        remote_mask[:num_remote] = True
    remote_mask = remote_mask[
        torch.randperm(total, generator=gen, device=device)
    ].view(num_tokens, top_k)

    rows = []
    for token_idx in range(num_tokens):
        token_remote = int(remote_mask[token_idx].sum().item())
        token_local = top_k - token_remote
        choices = []
        if token_local > 0:
            local_perm = torch.randperm(
                local_ids.numel(), generator=gen, device=device
            )
            choices.append(local_ids[local_perm[:token_local]])
        if token_remote > 0:
            remote_perm = torch.randperm(
                remote_ids.numel(), generator=gen, device=device
            )
            choices.append(remote_ids[remote_perm[:token_remote]])
        row = torch.cat(choices)
        row = row[torch.randperm(top_k, generator=gen, device=device)]
        rows.append(row)

    return torch.stack(rows).contiguous()


def timed_sample(
    fn,
    *,
    iters: int,
) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return (time.perf_counter() - start) * 1000.0 / iters


def main() -> None:
    args = parse_args()
    if args.num_tokens >= args.max_tokens_per_rank:
        raise ValueError("--num-tokens must be < --max-tokens-per-rank for DeepEP LL")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError("Run this script with torchrun and at least 2 ranks.")
    if args.num_experts % world_size != 0:
        raise ValueError("--num-experts must be divisible by world size.")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")
    cpu_group = dist.new_group(backend="gloo")

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    local_experts = args.num_experts // world_size
    num_nvl_bytes = args.nvl_buffer_mb * 1024 * 1024
    if args.backend == "ll":
        num_rdma_bytes = deep_ep.Buffer.get_low_latency_rdma_size_hint(
            num_max_dispatch_tokens_per_rank=args.max_tokens_per_rank,
            hidden=args.hidden_size,
            num_ranks=world_size,
            num_experts=args.num_experts,
        )
        min_qp_depth = (args.max_tokens_per_rank + 1) * 2
        current_qp_depth = int(os.environ.get("NVSHMEM_QP_DEPTH", "1024"))
        if current_qp_depth < min_qp_depth:
            os.environ["NVSHMEM_QP_DEPTH"] = str(min_qp_depth)
        buffer = deep_ep.Buffer(
            group=cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=local_experts,
            allow_nvlink_for_low_latency_mode=True,
        )
        buffer.clean_low_latency_buffer(
            args.max_tokens_per_rank,
            args.hidden_size,
            args.num_experts,
        )
    else:
        check_deepep_ht_runtime_support()
        num_rdma_bytes = 0
        buffer = deep_ep.Buffer(
            group=cpu_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            num_qps_per_rank=1,
        )

    x = torch.randn(
        (args.num_tokens, args.hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.full(
        (args.num_tokens, args.top_k),
        1.0 / args.top_k,
        device=device,
        dtype=torch.float32,
    )
    out = torch.empty_like(x)

    results: dict[str, Any] = {}
    for remote_fraction in args.remote_fractions:
        topk_ids = make_topk_ids(
            num_tokens=args.num_tokens,
            top_k=args.top_k,
            num_experts=args.num_experts,
            world_size=world_size,
            rank=rank,
            remote_fraction=remote_fraction,
            device=device,
            seed=args.seed,
            stable_route_seed=args.stable_route_seed,
        )
        remote_count = int(
            (
                (topk_ids < rank * local_experts)
                | (topk_ids >= (rank + 1) * local_experts)
            )
            .sum()
            .item()
        )
        dispatch_wait_stats = torch.zeros(
            (world_size,), device=device, dtype=torch.int64
        )
        combine_wait_stats = torch.zeros_like(dispatch_wait_stats)

        def run_ll_once() -> None:
            expert_x, _, handle, _, recv_hook = buffer.low_latency_dispatch(
                x,
                topk_ids,
                args.max_tokens_per_rank,
                args.num_experts,
                dispatch_wait_recv_cost_stats=dispatch_wait_stats,
                use_fp8=args.use_fp8_dispatch,
                async_finish=False,
                return_recv_hook=not args.blocking_recv,
            )
            if recv_hook is not None:
                recv_hook()
            if args.use_fp8_dispatch:
                expert_x = dequant_fp8_dispatch(expert_x)
            _, _, combine_hook = buffer.low_latency_combine(
                expert_x,
                topk_ids,
                weights,
                handle,
                async_finish=False,
                return_recv_hook=not args.blocking_recv,
                out=out,
                combine_wait_recv_cost_stats=combine_wait_stats,
            )
            if combine_hook is not None:
                combine_hook()

        def run_ll_dispatch_only_once() -> None:
            expert_x, _, _, _, recv_hook = buffer.low_latency_dispatch(
                x,
                topk_ids,
                args.max_tokens_per_rank,
                args.num_experts,
                dispatch_wait_recv_cost_stats=dispatch_wait_stats,
                use_fp8=args.use_fp8_dispatch,
                async_finish=False,
                return_recv_hook=not args.blocking_recv,
            )
            if recv_hook is not None:
                recv_hook()
            if args.use_fp8_dispatch:
                dequant_fp8_dispatch(expert_x)

        def run_ht_once() -> None:
            (
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                is_token_in_rank,
                _,
            ) = buffer.get_dispatch_layout(
                topk_idx=topk_ids,
                num_experts=args.num_experts,
                async_finish=False,
            )
            expert_x, _, expert_topk_weights, _, handle, event = buffer.dispatch(
                x=x,
                num_tokens_per_rank=num_tokens_per_rank,
                num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                is_token_in_rank=is_token_in_rank,
                num_tokens_per_expert=num_tokens_per_expert,
                topk_idx=topk_ids,
                topk_weights=weights,
                expert_alignment=1,
                config=(
                    None
                    if args.ht_default_config
                    else deep_ep.Buffer.get_dispatch_config(world_size)
                ),
                async_finish=False,
            )
            if event.event is not None:
                event.current_stream_wait()
            if args.dispatch_only:
                return
            combined_x, _, event = buffer.combine(
                x=expert_x,
                handle=handle,
                topk_weights=expert_topk_weights,
                config=(
                    None
                    if args.ht_default_config
                    else deep_ep.Buffer.get_combine_config(world_size)
                ),
                async_finish=False,
            )
            if event.event is not None:
                event.current_stream_wait()
            out.copy_(combined_x, non_blocking=True)

        if args.dispatch_only and args.backend == "ll":
            run_once = run_ll_dispatch_only_once
        else:
            run_once = run_ll_once if args.backend == "ll" else run_ht_once

        for _ in range(args.warmup):
            run_once()
        torch.cuda.synchronize()

        samples = [
            timed_sample(run_once, iters=args.iters)
            for _ in range(args.samples)
        ]
        dispatch_only_samples = None
        combine_estimate_samples = None
        if args.measure_parts and args.backend == "ll":
            for _ in range(args.warmup):
                run_ll_dispatch_only_once()
            torch.cuda.synchronize()
            dispatch_only_samples = [
                timed_sample(run_ll_dispatch_only_once, iters=args.iters)
                for _ in range(args.samples)
            ]
            combine_estimate_samples = [
                total - dispatch
                for total, dispatch in zip(samples, dispatch_only_samples)
            ]

        rank_result = {
            "requested_remote_fraction": remote_fraction,
            "actual_remote_fraction": remote_count / (args.num_tokens * args.top_k),
            "dispatch_combine": summarize(samples),
            "dispatch_wait_recv_cost_stats": dispatch_wait_stats.cpu().tolist(),
            "combine_wait_recv_cost_stats": combine_wait_stats.cpu().tolist(),
        }
        if dispatch_only_samples is not None:
            rank_result["dispatch_only"] = summarize(dispatch_only_samples)
            assert combine_estimate_samples is not None
            rank_result["combine_estimate"] = summarize(combine_estimate_samples)
        gathered: list[dict[str, Any] | None] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_result)
        if rank == 0:
            results[str(remote_fraction)] = gathered

    if rank == 0:
        output = {
            "config": {
                "num_tokens": args.num_tokens,
                "max_tokens_per_rank": args.max_tokens_per_rank,
                "hidden_size": args.hidden_size,
                "num_experts": args.num_experts,
                "local_experts": local_experts,
                "top_k": args.top_k,
                "backend": args.backend,
                "world_size": world_size,
                "warmup": args.warmup,
                "iters": args.iters,
                "samples": args.samples,
                "nvl_buffer_mb": args.nvl_buffer_mb,
                "rdma_bytes": num_rdma_bytes,
                "blocking_recv": args.blocking_recv,
                "measure_parts": args.measure_parts,
                "dispatch_only": args.dispatch_only,
                "use_fp8_dispatch": args.use_fp8_dispatch,
                "ht_default_config": args.ht_default_config,
                "stable_route_seed": args.stable_route_seed,
            },
            "results": results,
        }
        print(json.dumps(output, indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
