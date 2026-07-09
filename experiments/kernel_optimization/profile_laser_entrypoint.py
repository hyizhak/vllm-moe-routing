#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile the Python LASER routing entrypoint against vLLM fused_topk.

The raw CUDA-kernel profiler measures device work only. This script measures
both CUDA-event time and synchronized wall time for the public call sites, so
Python allocation and wrapper overhead are visible.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import nullcontext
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

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fused_moe import layer as layer_mod  # noqa: E402
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    LaserConfig,
    LaserMode,
)
from vllm.model_executor.layers.fused_moe.fused_moe import fused_topk  # noqa: E402
from vllm.model_executor.layers.fused_moe.layer import LaserRoutingMixin  # noqa: E402
from vllm.forward_context import (  # noqa: E402
    DPMetadata,
    ForwardContext,
    override_forward_context,
)


class _ParallelConfig:

    def __init__(self, use_all2all_kernels: bool, all2all_backend: str | None):
        self._use_all2all_kernels = use_all2all_kernels
        self.all2all_backend = all2all_backend

    @property
    def use_all2all_kernels(self) -> bool:
        return self._use_all2all_kernels


class _MoEConfig:

    def __init__(self, use_all2all_kernels: bool, all2all_backend: str | None):
        self.moe_parallel_config = _ParallelConfig(
            use_all2all_kernels,
            all2all_backend,
        )


class _DummyQuantMethod:

    def __init__(self, topk_indices_dtype: torch.dtype | None):
        self._topk_indices_dtype = topk_indices_dtype

    @property
    def topk_indices_dtype(self) -> torch.dtype | None:
        return self._topk_indices_dtype


class _DummyLaserRouter(LaserRoutingMixin, torch.nn.Module):

    def __init__(self, args: argparse.Namespace):
        torch.nn.Module.__init__(self)
        self.global_num_experts = args.num_experts
        self.tp_size = 1
        self.dp_size = args.dp_size
        self.dp_rank = args.dp_rank
        self.pcp_size = 1
        self.ep_size = args.ep_size
        self.ep_rank = args.ep_rank
        self.is_sequence_parallel = False
        self.expert_placement_strategy = args.expert_placement_strategy
        self.moe_config = _MoEConfig(True, args.all2all_backend)
        topk_indices_dtype = {
            "none": None,
            "int32": torch.int32,
            "int64": torch.int64,
        }[args.quant_topk_indices_dtype]
        self.quant_method = _DummyQuantMethod(topk_indices_dtype)
        self.laser_config = LaserConfig(
            epsilon_high=args.epsilon_high,
            t_fix=args.t_fix,
            max_candidates=args.max_candidates,
            m_choices=args.m_choices,
            chunk_size=args.chunk_size,
            mode=LaserMode.TOP,
            load_scale_factor=args.load_scale_factor,
            enable_locality=args.enable_locality,
            locality_bias=args.locality_bias,
            comm_cost_only=args.comm_cost_only,
        )
        self.laser_scoring_func_id = 0
        self.cuda_kernel = ops.laser_routing
        self.triton_kernel = None

        if args.expert_map == "linear":
            experts_per_rank = args.num_experts // args.ep_size
            begin = args.ep_rank * experts_per_rank
            end = begin + experts_per_rank
            expert_map = torch.full((args.num_experts,), -1, dtype=torch.int32)
            expert_map[begin:end] = torch.arange(end - begin, dtype=torch.int32)
            self.register_buffer("expert_map", expert_map)
        else:
            self.expert_map = None

        self.register_buffer("laser_I_L", torch.tensor(1.0))
        self.register_buffer("laser_MV", torch.tensor(0.0))
        self.register_buffer(
            "working_loads",
            torch.zeros(args.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_locality_costs",
            torch.zeros(args.num_experts, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_expert_locality_ranks",
            torch.zeros(args.num_experts, dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "laser_remote_assignments",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_total_assignments",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_remote_fraction",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_gpu_node_assignment_counts",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_gpu_node_assignment_fractions",
            torch.zeros(max(int(self.ep_size), 1), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "laser_subsample_seed_counter",
            torch.zeros(1, dtype=torch.int64),
            persistent=False,
        )
        self.laser_locality_enabled = False
        self._laser_subsample_noise_cache = None
        self._laser_select_noise_cache = None
        self._laser_chunk_counts_cache = None
        self._laser_normalized_loads_cache = None
        self._laser_topk_weights_cache = None
        self._laser_topk_ids_cache = None
        self._laser_token_owner_ranks_cache = None
        self._laser_token_owner_ranks_signature = None
        self._laser_topk_ids_dtype_cache = self._laser_topk_ids_dtype()
        self._laser_retained_scratch_caches = []
        self._refresh_laser_locality_state()


class _DummyDPGroup:

    rank_in_group = 0

    def broadcast(self, tensor: torch.Tensor, src: int) -> torch.Tensor:
        return tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=4096)
    parser.add_argument("--hidden-size", type=int, default=1)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-candidates", type=int, default=12)
    parser.add_argument("--m-choices", type=int, default=12)
    parser.add_argument("--epsilon-high", type=float, default=1.0)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--load-scale-factor", type=float, default=0.0)
    parser.add_argument("--locality-bias", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=0)
    parser.add_argument("--comm-cost-only", action="store_true", default=True)
    parser.add_argument("--no-comm-cost-only", dest="comm_cost_only",
                        action="store_false")
    parser.add_argument("--renormalize", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--enable-locality", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--dp-size", type=int, default=2)
    parser.add_argument("--dp-rank", type=int, default=0)
    parser.add_argument("--ep-size", type=int, default=2)
    parser.add_argument("--ep-rank", type=int, default=0)
    parser.add_argument("--all2all-backend", default="deepep_low_latency")
    parser.add_argument("--expert-placement-strategy", default="linear")
    parser.add_argument("--expert-map", choices=("linear", "none"),
                        default="linear")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"),
                        default="bfloat16")
    parser.add_argument(
        "--quant-topk-indices-dtype",
        choices=("none", "int32", "int64"),
        default="none",
        help="Simulate quant_method.topk_indices_dtype for LASER allocation.",
    )
    parser.add_argument(
        "--select-indices-dtype",
        choices=("none", "int32", "int64"),
        default="none",
        help="Simulate select_experts final indices_type cast.",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--profile-summary", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "experiments" / "kernel_optimization"
        / "notes" / "laser_entrypoint_profile.json",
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
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return ordered[idx]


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


def make_profile_forward_context(args: argparse.Namespace):
    if args.all2all_backend != "allgather_reducescatter" or args.dp_size <= 1:
        return nullcontext()

    base = args.num_tokens // args.dp_size
    remainder = args.num_tokens % args.dp_size
    sizes = [
        base + (1 if rank < remainder else 0)
        for rank in range(args.dp_size)
    ]
    metadata = DPMetadata(
        max_tokens_across_dp_cpu=torch.tensor(max(sizes)),
        num_tokens_across_dp_cpu=torch.tensor(sizes),
    )
    metadata.local_sizes = sizes
    return override_forward_context(
        ForwardContext(
            no_compile_layers={},
            attn_metadata={},
            virtual_engine=0,
            dp_metadata=metadata,
        )
    )


def measure(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    samples: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    cuda_samples: list[float] = []
    wall_samples: list[float] = []
    for _ in range(samples):
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        cuda_start.record()
        for _ in range(iters):
            fn()
        cuda_end.record()
        cuda_end.synchronize()
        wall_end = time.perf_counter()
        cuda_samples.append(cuda_start.elapsed_time(cuda_end) / iters)
        wall_samples.append((wall_end - wall_start) * 1000.0 / iters)

    return {
        "cuda_ms": summarize(cuda_samples),
        "wall_ms": summarize(wall_samples),
        "wall_minus_cuda_avg_ms": (
            sum(wall_samples) / len(wall_samples)
            - sum(cuda_samples) / len(cuda_samples)
        ),
    }


def measure_graph_replay(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    samples: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_outputs = fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    cuda_samples: list[float] = []
    wall_samples: list[float] = []
    for _ in range(samples):
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        end.synchronize()
        wall_end = time.perf_counter()
        cuda_samples.append(start.elapsed_time(end) / iters)
        wall_samples.append((wall_end - wall_start) * 1000.0 / iters)

    # Keep graph outputs alive until after replay measurements finish.
    del static_outputs
    return {
        "cuda_ms": summarize(cuda_samples),
        "wall_ms": summarize(wall_samples),
        "wall_minus_cuda_avg_ms": (
            sum(wall_samples) / len(wall_samples)
            - sum(cuda_samples) / len(cuda_samples)
        ),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for entrypoint profiling.")

    torch.cuda.set_device(args.device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    layer_mod.get_tensor_model_parallel_rank = lambda: 0
    layer_mod.get_dp_group = lambda: _DummyDPGroup()

    dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.dtype]
    select_indices_dtype = {
        "none": None,
        "int32": torch.int32,
        "int64": torch.int64,
    }[args.select_indices_dtype]
    fused_indices_dtype = select_indices_dtype or torch.int32
    device = torch.device(f"cuda:{args.device}")
    hidden_states = torch.empty(
        (args.num_tokens, args.hidden_size),
        device=device,
        dtype=dtype,
    )
    gating_output = torch.randn(
        (args.num_tokens, args.num_experts),
        device=device,
        dtype=dtype,
    ).contiguous()

    router = _DummyLaserRouter(args).to(device=device)
    with make_profile_forward_context(args):
        direct_token_owner_ranks, direct_use_token_locality = (
            router._laser_token_owner_ranks(args.num_tokens, device)
        )
    if not direct_use_token_locality:
        direct_token_owner_ranks = router.laser_expert_locality_ranks

    direct_weights = torch.empty(
        (args.num_tokens, args.top_k),
        device=device,
        dtype=torch.float32,
    )
    direct_ids = torch.empty(
        (args.num_tokens, args.top_k),
        device=device,
        dtype=torch.int32,
    )

    def maybe_renormalize(weights: torch.Tensor) -> None:
        if args.renormalize:
            weights.div_(weights.sum(dim=-1, keepdim=True))

    def run_fused_topk() -> tuple[torch.Tensor, torch.Tensor]:
        return fused_topk(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=args.top_k,
            renormalize=args.renormalize,
            indices_type=fused_indices_dtype,
        )

    def run_laser_entrypoint() -> tuple[torch.Tensor, torch.Tensor]:
        return router.laser_routing(
            hidden_states=hidden_states,
            gating_output=gating_output,
            topk=args.top_k,
            renormalize=args.renormalize,
        )

    def run_laser_select_experts_path() -> tuple[torch.Tensor, torch.Tensor]:
        topk_weights, topk_ids = run_laser_entrypoint()
        if select_indices_dtype is not None and topk_ids.dtype != select_indices_dtype:
            topk_ids = topk_ids.to(dtype=select_indices_dtype)
        return topk_weights, topk_ids

    def run_direct_laser_op() -> tuple[torch.Tensor, torch.Tensor]:
        torch.ops._moe_C.laser_routing(
            direct_weights,
            direct_ids,
            router.laser_locality_costs,
            gating_output,
            router.laser_locality_costs,
            router.laser_locality_costs,
            router.laser_expert_locality_ranks,
            router.laser_expert_locality_ranks,
            gating_output,
            gating_output,
            args.top_k,
            args.max_candidates,
            args.m_choices,
            args.epsilon_high,
            args.t_fix,
            0.0 if args.comm_cost_only else args.load_scale_factor,
            (
                args.locality_bias
                * args.load_scale_factor
                / max((args.num_tokens * args.top_k) / args.num_experts, 1.0)
            ),
            False,
            False,
            0,
        )
        maybe_renormalize(direct_weights)
        return direct_weights, direct_ids

    def run_direct_laser_op_token_locality() -> tuple[torch.Tensor, torch.Tensor]:
        torch.ops._moe_C.laser_routing(
            direct_weights,
            direct_ids,
            router.laser_locality_costs,
            gating_output,
            router.laser_locality_costs,
            router.laser_locality_costs,
            router.laser_expert_locality_ranks,
            direct_token_owner_ranks,
            gating_output,
            gating_output,
            args.top_k,
            args.max_candidates,
            args.m_choices,
            args.epsilon_high,
            args.t_fix,
            0.0 if args.comm_cost_only else args.load_scale_factor,
            (
                args.locality_bias
                * args.load_scale_factor
                / max((args.num_tokens * args.top_k) / args.num_experts, 1.0)
            ),
            False,
            bool(direct_use_token_locality),
            0,
        )
        maybe_renormalize(direct_weights)
        return direct_weights, direct_ids

    def run_direct_laser_wrapper() -> tuple[torch.Tensor, torch.Tensor]:
        ops.laser_routing(
            topk_weights=direct_weights,
            topk_ids=direct_ids,
            counts=router.laser_locality_costs,
            gating_output=gating_output,
            loads=router.laser_locality_costs,
            locality_costs=router.laser_locality_costs,
            expert_locality_ranks=router.laser_expert_locality_ranks,
            token_owner_ranks=router.laser_expert_locality_ranks,
            select_noise=gating_output,
            subsample_noise=gating_output,
            top_k=args.top_k,
            max_candidates=args.max_candidates,
            m_choices=args.m_choices,
            epsilon_high=args.epsilon_high,
            t_fix=args.t_fix,
            load_scale_factor=0.0 if args.comm_cost_only else args.load_scale_factor,
            locality_penalty_scale=(
                args.locality_bias
                * args.load_scale_factor
                / max((args.num_tokens * args.top_k) / args.num_experts, 1.0)
            ),
            is_random_mode=False,
            use_token_locality=False,
            scoring_func=0,
        )
        maybe_renormalize(direct_weights)
        return direct_weights, direct_ids

    def run_direct_laser_wrapper_token_locality(
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ops.laser_routing(
            topk_weights=direct_weights,
            topk_ids=direct_ids,
            counts=router.laser_locality_costs,
            gating_output=gating_output,
            loads=router.laser_locality_costs,
            locality_costs=router.laser_locality_costs,
            expert_locality_ranks=router.laser_expert_locality_ranks,
            token_owner_ranks=direct_token_owner_ranks,
            select_noise=gating_output,
            subsample_noise=gating_output,
            top_k=args.top_k,
            max_candidates=args.max_candidates,
            m_choices=args.m_choices,
            epsilon_high=args.epsilon_high,
            t_fix=args.t_fix,
            load_scale_factor=0.0 if args.comm_cost_only else args.load_scale_factor,
            locality_penalty_scale=(
                args.locality_bias
                * args.load_scale_factor
                / max((args.num_tokens * args.top_k) / args.num_experts, 1.0)
            ),
            is_random_mode=False,
            use_token_locality=bool(direct_use_token_locality),
            scoring_func=0,
        )
        maybe_renormalize(direct_weights)
        return direct_weights, direct_ids

    def run_direct_laser_wrapper_alloc() -> tuple[torch.Tensor, torch.Tensor]:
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
        ops.laser_routing(
            topk_weights=local_weights,
            topk_ids=local_ids,
            counts=router.laser_locality_costs,
            gating_output=gating_output,
            loads=router.laser_locality_costs,
            locality_costs=router.laser_locality_costs,
            expert_locality_ranks=router.laser_expert_locality_ranks,
            token_owner_ranks=router.laser_expert_locality_ranks,
            select_noise=gating_output,
            subsample_noise=gating_output,
            top_k=args.top_k,
            max_candidates=args.max_candidates,
            m_choices=args.m_choices,
            epsilon_high=args.epsilon_high,
            t_fix=args.t_fix,
            load_scale_factor=0.0 if args.comm_cost_only else args.load_scale_factor,
            locality_penalty_scale=(
                args.locality_bias
                * args.load_scale_factor
                / max((args.num_tokens * args.top_k) / args.num_experts, 1.0)
            ),
            is_random_mode=False,
            use_token_locality=False,
            scoring_func=0,
        )
        maybe_renormalize(local_weights)
        return local_weights, local_ids

    def run_runtime_buffers() -> None:
        router.laser_locality_costs = router._laser_runtime_buffer(
            "laser_locality_costs",
            device,
        )
        router.laser_expert_locality_ranks = router._laser_runtime_buffer(
            "laser_expert_locality_ranks",
            device,
        )

    # Allocate caches and verify valid outputs before timing.
    _, fused_ids, _ = run_fused_topk()
    with make_profile_forward_context(args):
        _, laser_ids = run_laser_entrypoint()
        _, laser_select_ids = run_laser_select_experts_path()
    _, direct_ids_result = run_direct_laser_op()
    _, direct_token_ids_result = run_direct_laser_op_token_locality()
    _, direct_wrapper_ids = run_direct_laser_wrapper()
    _, direct_wrapper_token_ids = run_direct_laser_wrapper_token_locality()
    _, direct_alloc_ids = run_direct_laser_wrapper_alloc()
    torch.cuda.synchronize()
    if bool(((laser_ids < 0) | (laser_ids >= args.num_experts)).any().item()):
        raise RuntimeError("LASER entrypoint produced invalid expert ids.")
    if bool(
        ((laser_select_ids < 0)
         | (laser_select_ids >= args.num_experts)).any().item()
    ):
        raise RuntimeError("LASER select_experts path produced invalid expert ids.")
    if (
        select_indices_dtype is not None
        and laser_select_ids.dtype != select_indices_dtype
    ):
        raise RuntimeError(
            "LASER select_experts path returned "
            f"{laser_select_ids.dtype}, expected {select_indices_dtype}."
        )
    if bool(
        ((direct_ids_result < 0)
         | (direct_ids_result >= args.num_experts)).any().item()
    ):
        raise RuntimeError("Direct LASER op produced invalid expert ids.")
    if bool(
        ((direct_token_ids_result < 0)
         | (direct_token_ids_result >= args.num_experts)).any().item()
    ):
        raise RuntimeError(
            "Direct token-locality LASER op produced invalid expert ids."
        )
    if bool(
        ((direct_wrapper_ids < 0)
         | (direct_wrapper_ids >= args.num_experts)).any().item()
    ):
        raise RuntimeError("Direct LASER wrapper produced invalid expert ids.")
    if bool(
        ((direct_wrapper_token_ids < 0)
         | (direct_wrapper_token_ids >= args.num_experts)).any().item()
    ):
        raise RuntimeError(
            "Direct token-locality LASER wrapper produced invalid expert ids."
        )
    if bool(
        ((direct_alloc_ids < 0)
         | (direct_alloc_ids >= args.num_experts)).any().item()
    ):
        raise RuntimeError(
            "Allocation-inclusive direct LASER wrapper produced invalid expert ids."
        )
    del fused_ids, laser_ids, laser_select_ids, direct_ids_result
    del direct_wrapper_ids, direct_alloc_ids
    del direct_token_ids_result, direct_wrapper_token_ids

    results = {
        "fused_topk_entrypoint": measure(
            run_fused_topk,
            warmup=max(args.warmup // 10, 1),
            iters=max(args.iters // 10, 1),
            samples=args.samples,
        ),
        "direct_laser_op": measure(
            run_direct_laser_op,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "direct_laser_op_token_locality": measure(
            run_direct_laser_op_token_locality,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "direct_laser_wrapper": measure(
            run_direct_laser_wrapper,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "direct_laser_wrapper_token_locality": measure(
            run_direct_laser_wrapper_token_locality,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
        "direct_laser_wrapper_alloc": measure(
            run_direct_laser_wrapper_alloc,
            warmup=max(args.warmup // 10, 1),
            iters=max(args.iters // 10, 1),
            samples=args.samples,
        ),
        "runtime_buffers_only": measure(
            run_runtime_buffers,
            warmup=args.warmup,
            iters=args.iters,
            samples=args.samples,
        ),
    }
    with make_profile_forward_context(args):
        results["laser_entrypoint"] = measure(
            run_laser_entrypoint,
            warmup=max(args.warmup // 10, 1),
            iters=max(args.iters // 10, 1),
            samples=args.samples,
        )
        results["laser_select_experts_path"] = measure(
            run_laser_select_experts_path,
            warmup=max(args.warmup // 10, 1),
            iters=max(args.iters // 10, 1),
            samples=args.samples,
        )
    results["fused_topk_graph_replay"] = measure_graph_replay(
        run_fused_topk,
        warmup=max(args.warmup // 10, 1),
        iters=args.iters,
        samples=args.samples,
    )
    with make_profile_forward_context(args):
        results["laser_entrypoint_graph_replay"] = measure_graph_replay(
            run_laser_entrypoint,
            warmup=max(args.warmup // 10, 1),
            iters=args.iters,
            samples=args.samples,
        )
        results["laser_select_experts_path_graph_replay"] = measure_graph_replay(
            run_laser_select_experts_path,
            warmup=max(args.warmup // 10, 1),
            iters=args.iters,
            samples=args.samples,
        )
    laser_wall = results["laser_entrypoint"]["wall_ms"]["avg_ms"]
    laser_select_wall = results["laser_select_experts_path"]["wall_ms"]["avg_ms"]
    fused_wall = results["fused_topk_entrypoint"]["wall_ms"]["avg_ms"]
    laser_cuda = results["laser_entrypoint"]["cuda_ms"]["avg_ms"]
    laser_select_cuda = results["laser_select_experts_path"]["cuda_ms"]["avg_ms"]
    fused_cuda = results["fused_topk_entrypoint"]["cuda_ms"]["avg_ms"]
    results["comparisons"] = {
        "laser_minus_fused_wall_ms": laser_wall - fused_wall,
        "laser_over_fused_wall": laser_wall / fused_wall if fused_wall else 0.0,
        "laser_minus_fused_cuda_ms": laser_cuda - fused_cuda,
        "laser_over_fused_cuda": laser_cuda / fused_cuda if fused_cuda else 0.0,
        "laser_select_minus_fused_wall_ms": laser_select_wall - fused_wall,
        "laser_select_over_fused_wall": (
            laser_select_wall / fused_wall if fused_wall else 0.0
        ),
        "laser_select_minus_fused_cuda_ms": laser_select_cuda - fused_cuda,
        "laser_select_over_fused_cuda": (
            laser_select_cuda / fused_cuda if fused_cuda else 0.0
        ),
    }

    profiler_summary = None
    profiler_events = None
    if args.profile_summary:
        with make_profile_forward_context(args):
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            ) as prof:
                with record_function("fused_topk_entrypoint"):
                    run_fused_topk()
                with record_function("laser_entrypoint"):
                    run_laser_entrypoint()
                with record_function("laser_select_experts_path"):
                    run_laser_select_experts_path()
                torch.cuda.synchronize()
        profiler_summary = prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=20,
        )
        profiler_events = []
        for event in prof.key_averages():
            profiler_events.append({
                "key": event.key,
                "cpu_time_total_us": float(getattr(event, "cpu_time_total", 0.0)),
                "cuda_time_total_us": float(
                    getattr(event, "cuda_time_total", 0.0)
                ),
                "device_time_total_us": float(
                    getattr(event, "device_time_total", 0.0)
                ),
                "count": int(getattr(event, "count", 0)),
            })
        profiler_events.sort(
            key=lambda item: (
                item["cuda_time_total_us"],
                item["device_time_total_us"],
                item["cpu_time_total_us"],
            ),
            reverse=True,
        )

    output = {
        "config": {
            "num_tokens": args.num_tokens,
            "hidden_size": args.hidden_size,
            "num_experts": args.num_experts,
            "top_k": args.top_k,
            "max_candidates": args.max_candidates,
            "m_choices": args.m_choices,
            "epsilon_high": args.epsilon_high,
            "t_fix": args.t_fix,
            "load_scale_factor": args.load_scale_factor,
            "locality_bias": args.locality_bias,
            "chunk_size": args.chunk_size,
            "enable_locality": args.enable_locality,
            "comm_cost_only": args.comm_cost_only,
            "renormalize": args.renormalize,
            "dp_size": args.dp_size,
            "ep_size": args.ep_size,
            "all2all_backend": args.all2all_backend,
            "quant_topk_indices_dtype": args.quant_topk_indices_dtype,
            "select_indices_dtype": args.select_indices_dtype,
            "synthetic_forward_context": (
                args.all2all_backend == "allgather_reducescatter"
                and args.dp_size > 1
            ),
            "dtype": args.dtype,
            "device": torch.cuda.get_device_name(args.device),
            "seed": args.seed,
            "warmup": args.warmup,
            "iters": args.iters,
            "samples": args.samples,
        },
        "git": {
            "head": git_output(["rev-parse", "HEAD"]),
            "status_short": git_output(["status", "--short"]),
            "diff_shortstat": git_output(["diff", "--shortstat"]),
        },
        "results": results,
        "profiler_summary": profiler_summary,
        "profiler_events": profiler_events,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
