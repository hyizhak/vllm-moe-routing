#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile FlashInfer alltoallv communication vs routed remote fraction."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from typing import Any

import torch
import torch.distributed as dist
from flashinfer.comm.mnnvl import CommBackend, MnnvlConfig


class TorchObjectCommunicator(CommBackend):
    def __init__(self, group: dist.ProcessGroup) -> None:
        self.group = group

    def Get_rank(self) -> int:
        return self.group.rank()

    def Get_size(self) -> int:
        return self.group.size()

    def allgather(self, data: int) -> list[int]:
        gathered: list[int | None] = [None] * self.Get_size()
        dist.all_gather_object(gathered, data, group=self.group)
        return [int(item) for item in gathered]

    def Split(self, color: int, key: int) -> "TorchObjectCommunicator":
        return self


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-tokens-per-rank", type=int, default=512)
    parser.add_argument(
        "--remote-fractions",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


def summarize(samples: list[float]) -> dict[str, Any]:
    return {
        "samples_ms": samples,
        "avg_ms": statistics.mean(samples),
        "min_ms": min(samples),
        "p50_ms": percentile(samples, 0.5),
        "p90_ms": percentile(samples, 0.9),
        "max_ms": max(samples),
    }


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
) -> torch.Tensor:
    local_experts = num_experts // world_size
    local_start = rank * local_experts
    local_ids = torch.arange(
        local_start,
        local_start + local_experts,
        dtype=torch.int32,
        device=device,
    )
    remote_ids = torch.cat(
        [
            torch.arange(0, local_start, dtype=torch.int32, device=device),
            torch.arange(
                local_start + local_experts,
                num_experts,
                dtype=torch.int32,
                device=device,
            ),
        ]
    )
    if remote_ids.numel() == 0:
        remote_ids = local_ids

    total = num_tokens * top_k
    num_remote = min(max(int(round(total * remote_fraction)), 0), total)
    num_local = total - num_remote

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1009 * rank + int(remote_fraction * 10000))
    local_choices = local_ids[
        torch.randint(local_ids.numel(), (num_local,), generator=gen, device=device)
    ]
    remote_choices = remote_ids[
        torch.randint(remote_ids.numel(), (num_remote,), generator=gen, device=device)
    ]
    flat = torch.cat([local_choices, remote_choices])
    perm = torch.randperm(total, generator=gen, device=device)
    return flat[perm].view(num_tokens, top_k).contiguous()


def timed_sample(fn, *, iters: int) -> float:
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
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError("Run with torchrun and at least 2 ranks.")
    if args.num_experts % world_size != 0:
        raise ValueError("--num-experts must be divisible by world size.")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")

    from flashinfer.comm.trtllm_alltoall import MnnvlMoe
    from flashinfer.comm.mapping import Mapping

    mapping = Mapping(
        world_size,
        rank,
        torch.cuda.device_count(),
        tp_size=world_size,
    )
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    config = MnnvlConfig(
        comm_backend=TorchObjectCommunicator(cpu_group),
        fabric_page_size=1 << 29,
        allocation_granularity=0,
    )
    workspace = MnnvlMoe.get_moe_workspaces(mapping, config)
    prepare_workspace = MnnvlMoe.get_moe_prepare_workspace(mapping, config)

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    x = torch.randn(
        (args.num_tokens * args.top_k, args.hidden_size),
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.ones(
        (args.num_tokens, args.top_k),
        device=device,
        dtype=torch.float32,
    )
    local_experts = args.num_experts // world_size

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
        )
        remote_count = int(
            (
                (topk_ids < rank * local_experts)
                | (topk_ids >= (rank + 1) * local_experts)
            )
            .sum()
            .item()
        )

        def run_once() -> None:
            alltoall_info, _, _, _ = (
                MnnvlMoe.mnnvl_moe_alltoallv_prepare_without_allgather(
                    topk_ids,
                    weights,
                    None,
                    prepare_workspace,
                    args.max_tokens_per_rank,
                    rank,
                    world_size,
                    args.num_experts,
                    args.num_experts,
                    args.top_k,
                )
            )
            dispatched = MnnvlMoe.mnnvl_moe_alltoallv(
                x,
                alltoall_info,
                workspace,
                rank,
                world_size,
            )
            MnnvlMoe.mnnvl_moe_alltoallv_combine(
                dispatched,
                alltoall_info,
                workspace,
                rank,
                world_size,
                args.top_k,
                args.num_tokens,
            )

        for _ in range(args.warmup):
            run_once()
        torch.cuda.synchronize()
        samples = [timed_sample(run_once, iters=args.iters)
                   for _ in range(args.samples)]

        rank_result = {
            "requested_remote_fraction": remote_fraction,
            "actual_remote_fraction": remote_count / (args.num_tokens * args.top_k),
            "prepare_dispatch_combine": summarize(samples),
        }
        gathered_results: list[dict[str, Any] | None] = [
            None for _ in range(world_size)
        ]
        dist.all_gather_object(gathered_results, rank_result)
        if rank == 0:
            results[str(remote_fraction)] = gathered_results

    if rank == 0:
        output = {
            "config": {
                "backend": "flashinfer_all2allv",
                "num_tokens": args.num_tokens,
                "hidden_size": args.hidden_size,
                "num_experts": args.num_experts,
                "local_experts": local_experts,
                "top_k": args.top_k,
                "world_size": world_size,
                "max_tokens_per_rank": args.max_tokens_per_rank,
                "warmup": args.warmup,
                "iters": args.iters,
                "samples": args.samples,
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
