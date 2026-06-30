#!/usr/bin/env python3
"""Direct PPLX all-to-all smoke for chosen MoE shapes."""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--dp-size", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--port", type=int, default=29551)
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--no-bound-m", action="store_true")
    parser.add_argument("--skip-combine", action="store_true")
    parser.add_argument("--verify-output", action="store_true")
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument(
        "--interleave-gemm",
        action="store_true",
        help="Run a small GPU matmul between split combine send and recv.",
    )
    parser.add_argument("--new-handle-each-iter", action="store_true")
    parser.add_argument("--start-method", choices=("spawn", "fork"), default="spawn")
    return parser.parse_args()


def make_rank_data(args: argparse.Namespace, num_dp: int):
    rng = torch.Generator().manual_seed(1234)
    num_tokens = args.num_tokens or args.max_tokens
    data = []
    for _ in range(num_dp):
        indices = torch.empty(num_tokens, args.topk, dtype=torch.int32)
        for i in range(num_tokens):
            indices[i] = torch.randperm(args.num_experts, generator=rng)[: args.topk]
        weights = torch.rand(num_tokens, args.topk, dtype=torch.float32, generator=rng)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        x = torch.randn(num_tokens, args.hidden_dim, dtype=torch.bfloat16, generator=rng)
        data.append((indices, weights, x))
    return data


def expected_counts(args: argparse.Namespace, all_rank_data):
    counts = [0] * args.num_experts
    for indices, _, _ in all_rank_data:
        for expert_id in indices.reshape(-1).tolist():
            counts[int(expert_id)] += 1
    return counts


def worker(rank: int, args: argparse.Namespace) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        backend="cpu:gloo,cuda:nccl",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=rank,
        world_size=args.world_size,
        device_id=device,
    )
    world_group = dist.group.WORLD
    assert world_group is not None
    torch._C._distributed_c10d._register_process_group("default", world_group)
    dist.all_reduce(torch.tensor([rank], device=device))

    from pplx_kernels.all_to_all import AllToAll

    def make_all_to_all() -> AllToAll:
        return AllToAll.intranode(
            max_num_tokens=args.max_tokens,
            num_experts=args.num_experts,
            experts_per_token=args.topk,
            rank=rank,
            world_size=args.world_size,
            dp_size=args.dp_size,
            hidden_dim=args.hidden_dim,
            hidden_dim_bytes=args.hidden_dim * torch.bfloat16.itemsize,
            hidden_dim_scale_bytes=0,
        )

    ata = None if args.new_handle_each_iter else make_all_to_all()

    try:
        num_dp = args.world_size // args.dp_size
        dp_rank = rank // args.dp_size
        all_rank_data = make_rank_data(args, num_dp)
        indices_cpu, weights_cpu, x_cpu = all_rank_data[dp_rank]
        counts = expected_counts(args, all_rank_data)

        num_tokens = args.num_tokens or args.max_tokens
        num_local_experts = args.num_experts // args.world_size
        expert_num_tokens = torch.empty(
            num_local_experts, dtype=torch.int32, device=device
        )
        expert_x = torch.empty(
            (
                num_local_experts,
                args.max_tokens * num_dp,
                args.hidden_dim,
            ),
            dtype=torch.bfloat16,
            device=device,
        )
        bound_m = (
            None
            if args.no_bound_m
            else torch.tensor([num_tokens], dtype=torch.uint32, device=device)
        )
        dp_x = x_cpu.to(device)
        indices = indices_cpu.to(device).to(torch.uint32)
        weights = weights_cpu.to(device)

        dispatch_s = 0.0
        combine_s = 0.0
        for iter_idx in range(args.iters):
            iter_ata = make_all_to_all() if args.new_handle_each_iter else ata
            assert iter_ata is not None
            print(
                f"rank={rank} iter={iter_idx} dispatch_start split={args.split} "
                f"tokens={num_tokens} E={args.num_experts} K={args.topk} "
                f"H={args.hidden_dim}",
                flush=True,
            )
            torch.cuda.synchronize()
            start = time.perf_counter()
            if args.split:
                iter_ata.dispatch(
                    expert_num_tokens,
                    expert_x,
                    None,
                    dp_x,
                    None,
                    indices,
                    bound_m,
                    True,
                    False,
                )
                iter_ata.dispatch(
                    expert_num_tokens,
                    expert_x,
                    None,
                    dp_x,
                    None,
                    indices,
                    bound_m,
                    False,
                    True,
                )
            else:
                iter_ata.dispatch(
                    expert_num_tokens,
                    expert_x,
                    None,
                    dp_x,
                    None,
                    indices,
                    bound_m,
                )
            torch.cuda.synchronize()
            dispatch_s = time.perf_counter() - start

            expected_local = counts[
                rank * num_local_experts : (rank + 1) * num_local_experts
            ]
            torch.testing.assert_close(
                expert_num_tokens.cpu(),
                torch.tensor(expected_local, dtype=torch.int32),
                rtol=0,
                atol=0,
            )

            print(
                f"rank={rank} iter={iter_idx} dispatch_ok seconds={dispatch_s:.6f} "
                f"counts0_3={expert_num_tokens[:4].cpu().tolist()}",
                flush=True,
            )
            if args.skip_combine:
                continue

            expert_y = expert_x * 1.25
            y = torch.full(
                (args.max_tokens, args.hidden_dim),
                torch.nan,
                dtype=torch.bfloat16,
                device=device,
            )
            print(f"rank={rank} iter={iter_idx} combine_start split={args.split}", flush=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            if args.split:
                iter_ata.combine(y, indices, weights, expert_y, bound_m, True, False)
                if args.interleave_gemm:
                    lhs = torch.randn(num_tokens, args.hidden_dim, device=device)
                    rhs = torch.randn(args.hidden_dim, 256, device=device)
                    torch.mm(lhs, rhs)
                iter_ata.combine(y, indices, weights, expert_y, bound_m, False, True)
            else:
                iter_ata.combine(y, indices, weights, expert_y, bound_m)
            torch.cuda.synchronize()
            combine_s = time.perf_counter() - start

            if args.verify_output:
                ref_y = torch.zeros(num_tokens, args.hidden_dim, dtype=torch.bfloat16)
                for token_idx in range(num_tokens):
                    for expert_k in range(args.topk):
                        ref_y[token_idx] += (
                            x_cpu[token_idx]
                            * 1.25
                            * float(weights_cpu[token_idx, expert_k])
                        )
                torch.testing.assert_close(
                    y[:num_tokens].cpu(),
                    ref_y,
                    rtol=1e-2,
                    atol=1e-2,
                )

            print(
                f"rank={rank} iter={iter_idx} combine_ok seconds={combine_s:.6f} "
                f"y0={float(y[0, 0].float().cpu()):.6f}",
                flush=True,
            )
            if args.new_handle_each_iter:
                iter_ata.destroy()

        if args.skip_combine:
            print(
                f"rank={rank} ok iters={args.iters} last_dispatch_s={dispatch_s:.6f}",
                flush=True,
            )
        else:
            print(
                f"rank={rank} ok iters={args.iters} last_dispatch_s={dispatch_s:.6f} "
                f"last_combine_s={combine_s:.6f}",
                flush=True,
            )
    finally:
        if ata is not None:
            ata.destroy()
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    assert args.world_size % args.dp_size == 0
    assert args.num_experts % args.world_size == 0
    assert (args.num_tokens or args.max_tokens) <= args.max_tokens
    mp.start_processes(
        worker,
        args=(args,),
        nprocs=args.world_size,
        start_method=args.start_method,
        join=True,
    )


if __name__ == "__main__":
    main()
