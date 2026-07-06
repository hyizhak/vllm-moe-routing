#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile the system's communication cost hierarchy for LASER routing.

Measures (a) pairwise GPU-to-GPU transfer cost per rank pair (micro), and
(b) DeepEP HT dispatch+combine time vs remote assignment fraction (macro:
the comm time saved per unit of relocalization). Emits a comm-cost profile
JSON whose ordinal `tiers` initialize LaserConfig.comm_cost_profile; all
measured magnitudes live in `metadata` (the routing tiers must stay small
ordinals — see the lexicographic-safety invariant in layer.py).

Run with torchrun, e.g. on the 2xA100 box:

  torchrun --standalone --nproc-per-node=2 \
    experiments/kernel_optimization/profile_comm_cost.py \
    --output comm_cost_profile.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
import statistics
import time
from typing import Any

import torch
import torch.distributed as dist

# deep_ep (and the sibling profiler that imports it) are only needed for
# the optional HT remote-fraction sweep; the p2p tier measurement runs on
# plain NCCL. Imported lazily in measure_ht_remote_fraction_sweep.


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


def timed_sample(fn, *, iters: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return (time.perf_counter() - start) * 1000.0 / iters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--sizes-mb", type=float, nargs="+", default=[1, 8, 64])
    parser.add_argument("--p2p-iters", type=int, default=50)
    parser.add_argument("--p2p-warmup", type=int, default=10)
    # HT remote-fraction sweep (macro measurement); mirrors the
    # profile_deepep_ll_remote_fraction.py defaults.
    parser.add_argument("--skip-ht-sweep", action="store_true")
    parser.add_argument("--num-tokens", type=int, default=128)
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
    return parser.parse_args()


def assign_nodes(cpu_group) -> list[int]:
    """rank -> node id via hostname allgather over the gloo group."""
    world_size = dist.get_world_size()
    hostnames: list[str | None] = [None] * world_size
    dist.all_gather_object(hostnames, socket.gethostname(), group=cpu_group)
    node_ids: list[int] = []
    seen: dict[str, int] = {}
    for host in hostnames:
        node_ids.append(seen.setdefault(host, len(seen)))
    return node_ids


def measure_local_copy_us_per_mb(size_mb: float, iters: int, device) -> float:
    numel = max(1, int(size_mb * 1024 * 1024) // 2)
    src = torch.randn(numel, dtype=torch.bfloat16, device=device)
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e6 / iters / size_mb


def measure_pairwise_p2p(
    *,
    rank: int,
    world_size: int,
    sizes_mb: list[float],
    iters: int,
    warmup: int,
    device,
) -> dict[str, dict[str, float]]:
    """us/MB for each ordered rank pair (largest size, bandwidth regime).

    All ranks participate in every measurement's barriers; only src/dst
    move data. Keys are "src->dst"."""
    pair_costs: dict[str, dict[str, float]] = {}
    for src in range(world_size):
        for dst in range(world_size):
            if src == dst:
                continue
            per_size: dict[str, float] = {}
            for size_mb in sizes_mb:
                numel = max(1, int(size_mb * 1024 * 1024) // 2)
                buf = torch.randn(numel, dtype=torch.bfloat16, device=device)

                def transfer_once() -> None:
                    if rank == src:
                        dist.send(buf, dst)
                    elif rank == dst:
                        dist.recv(buf, src)

                for _ in range(warmup):
                    transfer_once()
                # timed_sample barriers + synchronizes on all ranks, so
                # non-participants just pace the measurement.
                elapsed_ms = timed_sample(transfer_once, iters=iters)
                per_size[str(size_mb)] = elapsed_ms * 1000.0 / size_mb
            pair_costs[f"{src}->{dst}"] = per_size
    return pair_costs


def derive_tiers(
    pair_costs: dict[str, dict[str, float]],
    node_ids: list[int],
    local_us_per_mb: float,
    largest_size_key: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Ordinal tiers + measured metadata, clustered by node relation."""
    intra_vals: list[float] = []
    inter_vals: list[float] = []
    for pair, per_size in pair_costs.items():
        src, dst = (int(r) for r in pair.split("->"))
        value = per_size[largest_size_key]
        if node_ids[src] == node_ids[dst]:
            intra_vals.append(value)
        else:
            inter_vals.append(value)

    tiers: dict[str, float] = {"local": 0.0}
    measured: dict[str, float | None] = {
        "local": local_us_per_mb,
        "intra_node": None,
        "inter_node": None,
    }
    if intra_vals:
        tiers["intra_node"] = 1.0
        measured["intra_node"] = statistics.median(intra_vals)
    if inter_vals:
        tiers["inter_node"] = 2.0 if intra_vals else 1.0
        measured["inter_node"] = statistics.median(inter_vals)
    ratio = None
    if measured["intra_node"] and measured["inter_node"]:
        ratio = measured["inter_node"] / measured["intra_node"]
    return tiers, {"measured_us_per_mb": measured,
                   "tier_ratio_inter_over_intra": ratio}


def measure_ht_remote_fraction_sweep(
    args: argparse.Namespace,
    *,
    cpu_group,
    rank: int,
    world_size: int,
    device,
) -> list[dict[str, Any]]:
    """DeepEP HT dispatch+combine ms vs remote fraction (all ranks)."""
    import deep_ep
    from profile_deepep_ll_remote_fraction import (
        check_deepep_ht_runtime_support,
        make_topk_ids,
    )

    check_deepep_ht_runtime_support()
    buffer = deep_ep.Buffer(
        group=cpu_group,
        num_nvl_bytes=args.nvl_buffer_mb * 1024 * 1024,
        num_rdma_bytes=0,
        low_latency_mode=False,
        num_qps_per_rank=1,
    )
    x = torch.randn(
        (args.num_tokens, args.hidden_size), device=device, dtype=torch.bfloat16
    )
    weights = torch.full(
        (args.num_tokens, args.top_k),
        1.0 / args.top_k,
        device=device,
        dtype=torch.float32,
    )
    out = torch.empty_like(x)
    local_experts = args.num_experts // world_size

    sweep = []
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
            stable_route_seed=True,
        )
        remote_count = int(
            (
                (topk_ids < rank * local_experts)
                | (topk_ids >= (rank + 1) * local_experts)
            )
            .sum()
            .item()
        )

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
                config=deep_ep.Buffer.get_dispatch_config(world_size),
                async_finish=False,
            )
            if event.event is not None:
                event.current_stream_wait()
            combined_x, _, event = buffer.combine(
                x=expert_x,
                handle=handle,
                topk_weights=expert_topk_weights,
                config=deep_ep.Buffer.get_combine_config(world_size),
                async_finish=False,
            )
            if event.event is not None:
                event.current_stream_wait()
            out.copy_(combined_x, non_blocking=True)

        for _ in range(args.warmup):
            run_ht_once()
        torch.cuda.synchronize()
        samples = [
            timed_sample(run_ht_once, iters=args.iters)
            for _ in range(args.samples)
        ]
        sweep.append(
            {
                "remote_fraction": remote_fraction,
                "actual_remote_fraction": remote_count
                / (args.num_tokens * args.top_k),
                "dispatch_combine": summarize(samples),
            }
        )
    return sweep


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise RuntimeError("Run with torchrun and at least 2 ranks.")

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")
    cpu_group = dist.new_group(backend="gloo")

    node_ids = assign_nodes(cpu_group)
    if rank == 0:
        print(f"node assignment: {node_ids}")

    largest = str(max(args.sizes_mb))
    local_us = measure_local_copy_us_per_mb(
        max(args.sizes_mb), args.p2p_iters, device
    )
    pair_costs = measure_pairwise_p2p(
        rank=rank,
        world_size=world_size,
        sizes_mb=args.sizes_mb,
        iters=args.p2p_iters,
        warmup=args.p2p_warmup,
        device=device,
    )

    ht_sweep: list[dict[str, Any]] | None = None
    if not args.skip_ht_sweep:
        if args.num_experts % world_size != 0:
            raise ValueError("--num-experts must be divisible by world size.")
        try:
            ht_sweep = measure_ht_remote_fraction_sweep(
                args,
                cpu_group=cpu_group,
                rank=rank,
                world_size=world_size,
                device=device,
            )
        except ImportError as exc:
            if rank == 0:
                print(
                    f"Skipping HT remote-fraction sweep ({exc}); "
                    "tiers come from the p2p measurement alone."
                )

    if rank == 0:
        tiers, tier_meta = derive_tiers(pair_costs, node_ids, local_us, largest)
        profile = {
            "schema_version": 1,
            "tiers": tiers,
            "metadata": {
                "timestamp": datetime.datetime.now().isoformat(),
                "world_size": world_size,
                "nodes": node_ids,
                "device_names": [
                    torch.cuda.get_device_name(local_rank)
                ],
                "backend": "deepep_high_throughput",
                "pairwise_us_per_mb": pair_costs,
                **tier_meta,
                "ht_remote_fraction_sweep": ht_sweep,
                "sweep_config": {
                    "num_tokens": args.num_tokens,
                    "hidden_size": args.hidden_size,
                    "num_experts": args.num_experts,
                    "top_k": args.top_k,
                },
            },
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2)
        print(f"tiers: {tiers}")
        print(f"measured us/MB: {tier_meta['measured_us_per_mb']}")
        print(f"wrote {args.output}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
