#!/usr/bin/env python3
"""Probe PPLX prepare/finalize with either synthetic or Triton expert output."""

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
    parser.add_argument("--num-tokens", type=int, default=16)
    parser.add_argument(
        "--rank-num-tokens",
        default=None,
        help="Optional comma-separated per-rank token counts, e.g. 32,0.",
    )
    parser.add_argument("--source-tokens", type=int, default=None)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--intermediate-dim", type=int, default=1408)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--port", type=int, default=29631)
    parser.add_argument("--start-method", choices=("spawn", "fork"), default="spawn")
    parser.add_argument(
        "--expert-mode", choices=("copy", "triton", "modular"), default="triton"
    )
    parser.add_argument("--barrier-each-iter", action="store_true")
    parser.add_argument("--barrier-before-combine", action="store_true")
    parser.add_argument("--with-shared-experts", action="store_true")
    return parser.parse_args()


def rank_num_tokens(args: argparse.Namespace, rank: int) -> int:
    if args.rank_num_tokens is None:
        return args.num_tokens
    values = [int(item) for item in args.rank_num_tokens.split(",")]
    if len(values) != args.world_size:
        raise ValueError(
            "--rank-num-tokens must provide one token count per rank: "
            f"got {len(values)} values for world_size={args.world_size}"
        )
    return values[rank]


def max_rank_num_tokens(args: argparse.Namespace) -> int:
    if args.rank_num_tokens is None:
        return args.num_tokens
    return max(int(item) for item in args.rank_num_tokens.split(","))


class SharedMLP(torch.nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.w1 = torch.nn.Parameter(
            torch.randn(
                2 * intermediate_dim,
                hidden_dim,
                device=device,
                dtype=torch.bfloat16,
            )
            / 100,
            requires_grad=False,
        )
        self.w2 = torch.nn.Parameter(
            torch.randn(
                hidden_dim,
                intermediate_dim,
                device=device,
                dtype=torch.bfloat16,
            )
            / 100,
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = torch.nn.functional.linear(x, self.w1)
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, self.w2)


def make_rank_data(args: argparse.Namespace, num_dp: int):
    rng = torch.Generator().manual_seed(1234)
    num_tokens = args.source_tokens or max_rank_num_tokens(args)
    data = []
    for _ in range(num_dp):
        indices = torch.empty(num_tokens, args.topk, dtype=torch.int64)
        for i in range(num_tokens):
            indices[i] = torch.randperm(args.num_experts, generator=rng)[: args.topk]
        weights = torch.rand(
            num_tokens, args.topk, dtype=torch.float32, generator=rng
        )
        weights = weights / weights.sum(dim=-1, keepdim=True)
        x = torch.randn(
            num_tokens,
            args.hidden_dim,
            dtype=torch.bfloat16,
            generator=rng,
        )
        data.append((indices, weights, x))
    return data


def make_bound_m(num_tokens: int, device: torch.device) -> torch.Tensor:
    return torch.tensor([num_tokens], dtype=torch.uint32, device=device)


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
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.fused_batched_moe import (
        BatchedTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
        FusedMoEModularKernel,
    )
    from vllm.model_executor.layers.fused_moe.pplx_prepare_finalize import (
        PplxPrepareAndFinalize,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceDelegate,
    )

    num_dp = args.world_size // args.dp_size
    num_local_experts = args.num_experts // args.world_size
    dp_rank = rank // args.dp_size
    local_num_tokens = rank_num_tokens(args, rank)
    all_rank_data = make_rank_data(args, num_dp)
    indices_cpu, weights_cpu, x_cpu = all_rank_data[dp_rank]

    ata = AllToAll.intranode(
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
    prepare_finalize = PplxPrepareAndFinalize(
        ata,
        max_num_tokens=args.max_tokens,
        num_local_experts=num_local_experts,
        num_dispatchers=num_dp,
    )

    quant_config = FusedMoEQuantConfig.make(None)
    experts = BatchedTritonExperts(
        max_num_tokens=args.max_tokens,
        num_dispatchers=num_dp,
        quant_config=quant_config,
    )
    shared_experts = (
        SharedMLP(args.hidden_dim, args.intermediate_dim * 2, device)
        if args.with_shared_experts
        else None
    )
    modular_kernel = FusedMoEModularKernel(prepare_finalize, experts, shared_experts)
    w1 = (
        torch.randn(
            num_local_experts,
            2 * args.intermediate_dim,
            args.hidden_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        / 100
    )
    w2 = (
        torch.randn(
            num_local_experts,
            args.hidden_dim,
            args.intermediate_dim,
            device=device,
            dtype=torch.bfloat16,
        )
        / 100
    )
    moe_config = get_default_config(
        args.num_tokens,
        args.num_experts,
        args.intermediate_dim,
        args.hidden_dim,
        args.topk,
        torch.bfloat16,
        False,
    )

    bound_m = make_bound_m(local_num_tokens, device)
    assert indices_cpu.size(0) >= local_num_tokens

    try:
        with (
            set_current_vllm_config(VllmConfig()),
            override_config(moe_config),
            torch.inference_mode(),
        ):
            for iter_idx in range(args.iters):
                if local_num_tokens == 0:
                    start_idx = 0
                    end_idx = 0
                else:
                    start_idx = (
                        (iter_idx * local_num_tokens)
                        % (indices_cpu.size(0) - local_num_tokens + 1)
                    )
                    end_idx = start_idx + local_num_tokens
                indices_i64 = indices_cpu[start_idx:end_idx].to(device)
                indices_u32 = indices_i64.to(torch.uint32)
                weights = weights_cpu[start_idx:end_idx].to(device)
                dp_x = x_cpu[start_idx:end_idx].to(device)
                if args.expert_mode == "modular":
                    print(
                        f"rank={rank} iter={iter_idx} modular_start "
                        f"tokens={local_num_tokens} source={start_idx}:{end_idx}",
                        flush=True,
                    )
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    modular_kernel(
                        dp_x,
                        w1,
                        w2,
                        weights,
                        indices_u32,
                        global_num_experts=args.num_experts,
                    )
                    torch.cuda.synchronize()
                    print(
                        f"rank={rank} iter={iter_idx} modular_ok "
                        f"seconds={time.perf_counter() - start:.6f}",
                        flush=True,
                    )
                    if args.barrier_each_iter:
                        dist.barrier()
                    continue

                print(
                    f"rank={rank} iter={iter_idx} prepare_start "
                    f"mode={args.expert_mode} tokens={local_num_tokens}",
                    flush=True,
                )
                torch.cuda.synchronize()
                start = time.perf_counter()
                a1q, a1q_scale, expert_tokens_meta, _, _ = prepare_finalize.prepare(
                    dp_x,
                    weights,
                    indices_u32,
                    args.num_experts,
                    None,
                    False,
                    quant_config,
                )
                torch.cuda.synchronize()
                print(
                    f"rank={rank} iter={iter_idx} prepare_ok "
                    f"seconds={time.perf_counter() - start:.6f} "
                    f"counts0_3={expert_tokens_meta.expert_num_tokens[:4].cpu().tolist()}",
                    flush=True,
                )

                assert a1q_scale is None
                assert isinstance(expert_tokens_meta, ExpertTokensMetadata)
                if args.expert_mode == "copy":
                    expert_y = a1q * 1.25
                else:
                    expert_y = torch.empty_like(a1q)
                    experts.apply(
                        output=expert_y,
                        hidden_states=a1q,
                        w1=w1,
                        w2=w2,
                        topk_weights=weights,
                        topk_ids=indices_i64,
                        activation="silu",
                        global_num_experts=args.num_experts,
                        expert_map=None,
                        a1q_scale=None,
                        a2_scale=None,
                        workspace13=torch.empty(
                            (
                                num_local_experts,
                                args.max_tokens * num_dp,
                                max(args.hidden_dim, 2 * args.intermediate_dim),
                            ),
                            dtype=torch.bfloat16,
                            device=device,
                        ),
                        workspace2=torch.empty(
                            (
                                num_local_experts,
                                args.max_tokens * num_dp,
                                args.intermediate_dim,
                            ),
                            dtype=torch.bfloat16,
                            device=device,
                        ),
                        expert_tokens_meta=expert_tokens_meta,
                        apply_router_weight_on_input=False,
                    )

                out = torch.full(
                    (local_num_tokens, args.hidden_dim),
                    torch.nan,
                    dtype=torch.bfloat16,
                    device=device,
                )
                print(f"rank={rank} iter={iter_idx} combine_start", flush=True)
                torch.cuda.synchronize()
                if args.barrier_before_combine:
                    dist.barrier()
                start = time.perf_counter()
                if os.environ.get("VLLM_PPLX_TORCH_COMBINE") == "1":
                    prepare_finalize.finalize(
                        out,
                        expert_y,
                        weights,
                        indices_u32,
                        False,
                        TopKWeightAndReduceDelegate(),
                    )
                else:
                    ata.combine(out, indices_u32, weights, expert_y, bound_m)
                torch.cuda.synchronize()
                print(
                    f"rank={rank} iter={iter_idx} combine_ok "
                    f"seconds={time.perf_counter() - start:.6f}",
                    flush=True,
                )
                if args.barrier_each_iter:
                    dist.barrier()
    finally:
        ata.destroy()
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    assert args.world_size % args.dp_size == 0
    assert args.num_experts % args.world_size == 0
    mp.start_processes(
        worker,
        args=(args,),
        nprocs=args.world_size,
        start_method=args.start_method,
        join=True,
    )


if __name__ == "__main__":
    main()
