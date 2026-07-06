#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile DeepEP dispatch/combine vs routing (remote fraction / token fanout).

Run with torchrun, for example:

  torchrun --standalone --nproc-per-node=2 \
    experiments/kernel_optimization/profile_deepep_ll_remote_fraction.py \
    --backend ht --num-tokens 128 --hidden-size 2048 --num-experts 64 --top-k 6

The benchmark constructs deterministic top-k ids with a requested routing
profile and times DeepEP dispatch+combine directly, without model compute or
vLLM scheduling.

Harness revision 2026-07-05 (fixes to the original methodology):

- Interleaved sampling: routing tensors for ALL fractions are built up front,
  then samples run outermost over a per-sample shuffled fraction order
  (identical on every rank), so clock/thermal drift averages into every
  fraction instead of biasing by sweep position. ``--no-interleave`` restores
  the legacy fraction-major order.
- Vectorized route construction: no per-token Python loop, no ``.item()``
  host syncs, no multi-hundred-ms GPU idle gap between fractions. Same
  distributional semantics as before (exact global remote-assignment count,
  unique experts per row); NOT bitwise-compatible with legacy seeds.
- Time-based warmup top-up (``--warmup-ms``) after the iteration warmup. The
  top-up iteration count is agreed across ranks via all-reduce(MAX) because
  DeepEP dispatch/combine are matched calls: mismatched per-rank iteration
  counts deadlock.
- The trailing ``dist.barrier()`` is outside the timed window; CUDA-event GPU
  time is reported next to host wall time.
- Per-sample SM clock and throttle reasons are recorded when pynvml is
  available, making DVFS mode flips visible in the output. min/p50 are the
  headline statistics; the mean of bimodal samples is not trustworthy.
- Realized routing metrics per fraction: assignment-level remote fraction,
  fraction of tokens with >=1 remote assignment, mean distinct-rank fanout,
  and remote (token,rank) pair count. On DeepEP-HT, bytes follow deduped
  (token,rank) pairs -- NOT assignments -- so plot HT latency against the
  pair metrics. ``--sweep-variable token`` controls the fraction of tokens
  with >=1 remote assignment directly (the HT byte model); the default
  ``assignment`` keeps legacy semantics.
- All-local/all-remote canary: when the sweep covers ~0.0 and ~1.0, the
  output flags the run as artifact-dominated if all-remote is not measurably
  slower than all-local.
- LL wait-recv cycle counters are snapshotted per timed sample with their
  iteration counts (dispatch-only phases use a separate tensor), and are
  emitted only for the LL backend. They are mainly meaningful with
  ``--blocking-recv``: in hook mode the recv kernel typically finds data
  already present and records ~0 cycles.
- HT: ``get_dispatch_layout`` is hoisted out of the timed loop by default
  (it depends only on the per-fraction ``topk_ids``); pass ``--time-layout``
  for production-shaped timing that includes it. The dead output-copy was
  removed from the timed region.
- The ``--num-tokens < --max-tokens-per-rank`` guard applies to LL only.
- Best-effort NVLink detection: DeepEP's own PCIe guard is name-based and
  does not trigger on workstation SKUs; running LL over PCIe P2P is
  unsupported by the vendor and this harness marks the output accordingly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import time
from typing import Any, Callable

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
        help=(
            "Sweep points. Interpreted per --sweep-variable: assignment-level "
            "remote fraction (legacy) or fraction of tokens with >=1 remote "
            "assignment."
        ),
    )
    parser.add_argument(
        "--sweep-variable",
        choices=("assignment", "token"),
        default="assignment",
        help=(
            "assignment: legacy per-(token,slot) remote fraction. "
            "token: fraction of tokens with >=1 remote assignment, the "
            "quantity DeepEP-HT bytes actually follow."
        ),
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument(
        "--warmup-ms",
        type=float,
        default=400.0,
        help=(
            "Minimum continuous busy time before the first timed sample, on "
            "top of --warmup iterations. Counteracts DVFS clock drop during "
            "setup. The iteration count is agreed across ranks."
        ),
    )
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--no-interleave",
        action="store_true",
        help="Legacy fraction-major sample order instead of interleaved.",
    )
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
        help=(
            "Use DeepEP's blocking receive path instead of returned recv "
            "hooks. Required for meaningful LL wait-recv cycle stats."
        ),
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
        help=(
            "No-op kept for CLI compatibility: config=None makes DeepEP fall "
            "back to get_dispatch_config/get_combine_config(group_size), "
            "which is exactly what the flag-off branch passes explicitly."
        ),
    )
    parser.add_argument(
        "--time-layout",
        action="store_true",
        help=(
            "HT: include get_dispatch_layout in the timed region "
            "(production-shaped). Default hoists it: layout depends only on "
            "the per-fraction topk_ids."
        ),
    )
    parser.add_argument(
        "--dispatch-only",
        action="store_true",
        help=(
            "Time only dispatch. For HT this skips combine; for LL this is "
            "equivalent to the dispatch-only part measurement."
        ),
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


class NvmlMonitor:
    """Best-effort per-sample SM clock / throttle-reason reader."""

    def __init__(self, local_rank: int) -> None:
        self._nvml = None
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            # Resolve by the UUID of the CUDA device actually in use: NVML
            # enumerates in PCI-bus order while CUDA may not, so index-based
            # mapping can monitor the wrong GPU on mixed hosts.
            try:
                uuid = str(torch.cuda.get_device_properties(local_rank).uuid)
                if not uuid.startswith("GPU-"):
                    uuid = f"GPU-{uuid}"
                self._handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
            except Exception:
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
        except Exception:
            self._nvml = None
            self._handle = None

    def nvlink_active_links(self) -> int | None:
        if self._handle is None:
            return None
        active = 0
        for link in range(18):
            try:
                if self._nvml.nvmlDeviceGetNvLinkState(self._handle, link):
                    active += 1
            except Exception:
                break
        return active

    def clock_state(self) -> dict[str, Any]:
        if self._handle is None:
            return {}
        state: dict[str, Any] = {}
        try:
            state["sm_clock_mhz"] = int(
                self._nvml.nvmlDeviceGetClockInfo(
                    self._handle, self._nvml.NVML_CLOCK_SM
                )
            )
        except Exception:
            pass
        try:
            state["throttle_reasons"] = hex(
                int(
                    self._nvml.nvmlDeviceGetCurrentClocksThrottleReasons(
                        self._handle
                    )
                )
            )
        except Exception:
            pass
        return state


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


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


def _row_permutations(
    num_rows: int, n: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    keys = torch.rand((num_rows, n), generator=generator, device=device)
    return keys.argsort(dim=1)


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
    sweep_variable: str = "assignment",
) -> torch.Tensor:
    """Construct unique-per-row synthetic routes, fully on-device.

    ``assignment`` mode places exactly round(T*k*f) remote assignments
    (legacy semantics). ``token`` mode makes exactly round(T*f) tokens carry
    >=1 remote assignment (remote count ~ Binomial(k, 0.5) clamped to >=1)
    and leaves the rest fully local.
    """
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

    if sweep_variable == "assignment":
        total = num_tokens * top_k
        num_remote = min(max(int(round(total * remote_fraction)), 0), total)
        remote_mask = torch.zeros(total, dtype=torch.bool, device=device)
        remote_mask[:num_remote] = True
        remote_mask = remote_mask[
            torch.randperm(total, generator=gen, device=device)
        ].view(num_tokens, top_k)
        token_remote = remote_mask.sum(dim=1)
    else:
        num_mixed = min(
            max(int(round(num_tokens * remote_fraction)), 0), num_tokens
        )
        mixed = torch.zeros(num_tokens, dtype=torch.bool, device=device)
        mixed[:num_mixed] = True
        mixed = mixed[torch.randperm(num_tokens, generator=gen, device=device)]
        draws = (
            torch.rand((num_tokens, top_k), generator=gen, device=device) < 0.5
        ).sum(dim=1)
        token_remote = torch.where(
            mixed, draws.clamp(min=1), torch.zeros_like(draws)
        )
    token_local = (top_k - token_remote).to(torch.int64)

    local_choice = local_ids[
        _row_permutations(num_tokens, local_ids.numel(), gen, device)[:, :top_k]
    ]
    remote_choice = remote_ids[
        _row_permutations(num_tokens, remote_ids.numel(), gen, device)[:, :top_k]
    ]
    slots = (
        torch.arange(top_k, dtype=torch.int64, device=device)
        .unsqueeze(0)
        .expand(num_tokens, top_k)
    )
    token_local_col = token_local.unsqueeze(1)
    use_local = slots < token_local_col
    remote_slot = (slots - token_local_col).clamp(min=0)
    rows = torch.where(use_local, local_choice, remote_choice.gather(1, remote_slot))
    shuffle = _row_permutations(num_tokens, top_k, gen, device)
    return rows.gather(1, shuffle).contiguous()


def routing_metrics(
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    world_size: int,
    rank: int,
) -> dict[str, float]:
    """Realized routing statistics. On DeepEP-HT, bytes follow the deduped
    (token,rank) pair metrics, not the assignment fraction."""
    local_experts = num_experts // world_size
    owners = topk_ids // local_experts
    remote = owners != rank
    num_tokens = topk_ids.size(0)
    rank_hit = torch.zeros(
        (num_tokens, world_size), dtype=torch.bool, device=topk_ids.device
    )
    rank_hit.scatter_(1, owners, torch.ones_like(owners, dtype=torch.bool))
    remote_cols = torch.arange(world_size, device=topk_ids.device) != rank
    remote_pairs = int((rank_hit & remote_cols.unsqueeze(0)).sum().item())
    return {
        "assignment_remote_fraction": remote.float().mean().item(),
        "token_any_remote_fraction": remote.any(dim=1).float().mean().item(),
        "mean_rank_fanout": rank_hit.sum(dim=1).float().mean().item(),
        "remote_token_rank_pairs": remote_pairs,
    }


def timed_sample(
    fn: Callable[[], None],
    *,
    iters: int,
    ev_start: torch.cuda.Event,
    ev_end: torch.cuda.Event,
) -> tuple[float, float]:
    """Return (host wall ms/iter, CUDA-event ms/iter). The trailing barrier
    is outside the timed window."""
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - start) * 1000.0 / iters
    gpu_ms = ev_start.elapsed_time(ev_end) / iters
    dist.barrier()
    return wall_ms, gpu_ms


class FractionState:
    """Precomputed per-fraction routing tensors, runners, and stat buffers."""

    def __init__(
        self,
        args: argparse.Namespace,
        buffer: "deep_ep.Buffer",
        x: torch.Tensor,
        weights: torch.Tensor,
        remote_fraction: float,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> None:
        self.remote_fraction = remote_fraction
        self.topk_ids = make_topk_ids(
            num_tokens=args.num_tokens,
            top_k=args.top_k,
            num_experts=args.num_experts,
            world_size=world_size,
            rank=rank,
            remote_fraction=remote_fraction,
            device=device,
            seed=args.seed,
            stable_route_seed=args.stable_route_seed,
            sweep_variable=args.sweep_variable,
        )
        self.metrics = routing_metrics(
            self.topk_ids,
            num_experts=args.num_experts,
            world_size=world_size,
            rank=rank,
        )
        self.is_ll = args.backend == "ll"
        self.dispatch_wait = torch.zeros(
            (world_size,), device=device, dtype=torch.int64
        )
        self.combine_wait = torch.zeros_like(self.dispatch_wait)
        self.dispatch_only_wait = torch.zeros_like(self.dispatch_wait)
        self.ht_layout = None

        if self.is_ll:
            topk_ids = self.topk_ids

            def run_ll_once() -> None:
                expert_x, _, handle, _, recv_hook = buffer.low_latency_dispatch(
                    x,
                    topk_ids,
                    args.max_tokens_per_rank,
                    args.num_experts,
                    dispatch_wait_recv_cost_stats=self.dispatch_wait,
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
                    combine_wait_recv_cost_stats=self.combine_wait,
                )
                if combine_hook is not None:
                    combine_hook()

            def run_ll_dispatch_only_once() -> None:
                expert_x, _, _, _, recv_hook = buffer.low_latency_dispatch(
                    x,
                    topk_ids,
                    args.max_tokens_per_rank,
                    args.num_experts,
                    dispatch_wait_recv_cost_stats=self.dispatch_only_wait,
                    use_fp8=args.use_fp8_dispatch,
                    async_finish=False,
                    return_recv_hook=not args.blocking_recv,
                )
                if recv_hook is not None:
                    recv_hook()
                if args.use_fp8_dispatch:
                    dequant_fp8_dispatch(expert_x)

            if args.dispatch_only:
                self.run_once = run_ll_dispatch_only_once
            else:
                self.run_once = run_ll_once
            self.run_dispatch_only = run_ll_dispatch_only_once
        else:
            topk_ids = self.topk_ids
            if not args.time_layout:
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
                self.ht_layout = (
                    num_tokens_per_rank,
                    num_tokens_per_rdma_rank,
                    num_tokens_per_expert,
                    is_token_in_rank,
                )

            def run_ht_once() -> None:
                if self.ht_layout is not None:
                    (
                        num_tokens_per_rank,
                        num_tokens_per_rdma_rank,
                        num_tokens_per_expert,
                        is_token_in_rank,
                    ) = self.ht_layout
                else:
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
                _, _, event = buffer.combine(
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

            self.run_once = run_ht_once
            self.run_dispatch_only = None

    def snapshot_waits(self) -> dict[str, list[int]]:
        return {
            "dispatch": self.dispatch_wait.tolist(),
            "combine": self.combine_wait.tolist(),
            "dispatch_only": self.dispatch_only_wait.tolist(),
        }


def build_schedule(
    num_fractions: int,
    samples: int,
    seed: int,
    interleave: bool,
    measure_parts: bool,
) -> list[tuple[int, int, str]]:
    """Execution order as (fraction_index, sample_index, kind) tuples.

    Deterministic from (seed, samples) only -- identical on every rank, which
    is required: DeepEP calls are matched across ranks and a divergent order
    deadlocks.
    """
    kinds = ["full"] + (["dispatch_only"] if measure_parts else [])
    schedule: list[tuple[int, int, str]] = []
    if interleave:
        for sample_idx in range(samples):
            rng = random.Random(seed * 100003 + sample_idx)
            frac_order = list(range(num_fractions))
            rng.shuffle(frac_order)
            # Keep a fraction's kinds adjacent so combine_estimate pairs
            # (full, dispatch_only) samples that ran back-to-back under the
            # same clock state; randomize within-pair order.
            for frac_idx in frac_order:
                pair = list(kinds)
                rng.shuffle(pair)
                schedule.extend(
                    (frac_idx, sample_idx, kind) for kind in pair
                )
    else:
        for frac_idx in range(num_fractions):
            for kind in kinds:
                schedule.extend(
                    (frac_idx, sample_idx, kind) for sample_idx in range(samples)
                )
    return schedule


def main() -> None:
    args = parse_args()
    if args.backend == "ll" and args.num_tokens >= args.max_tokens_per_rank:
        raise ValueError("--num-tokens must be < --max-tokens-per-rank for DeepEP LL")
    if args.measure_parts and args.backend != "ll":
        # Legacy CLI accepted this combination and ignored the flag.
        args.measure_parts = False
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                "WARNING: --measure-parts is LL-only; ignoring for --backend ht",
                flush=True,
            )
    if args.measure_parts and args.dispatch_only:
        raise ValueError(
            "--measure-parts is incompatible with --dispatch-only: the 'full' "
            "phase would also be dispatch-only, so dispatch_combine would be "
            "mislabeled and combine_estimate pure noise"
        )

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

    monitor = NvmlMonitor(local_rank)
    nvlink_links = monitor.nvlink_active_links()
    if args.backend == "ll" and nvlink_links == 0 and rank == 0:
        print(
            "WARNING: no active NVLink detected. DeepEP low-latency over "
            "PCIe P2P is an unsupported transport (DeepEP's own PCIe guard "
            "is device-name-based and does not trigger on workstation SKUs). "
            "Treat these numbers as environment diagnostics, not backend "
            "characterization.",
            flush=True,
        )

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
        # Gather the per-rank support verdict BEFORE the collective Buffer
        # constructor: a rank-local raise here would otherwise leave the
        # surviving ranks hung in the Buffer handshake.
        support_error: str | None = None
        try:
            check_deepep_ht_runtime_support()
        except RuntimeError as exc:
            support_error = str(exc)
        verdicts: list[str | None] = [None for _ in range(world_size)]
        dist.all_gather_object(verdicts, support_error, group=cpu_group)
        failures = sorted({v for v in verdicts if v is not None})
        if failures:
            raise RuntimeError("; ".join(failures))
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

    # Build all per-fraction state up front (no GPU idle gaps mid-sweep).
    states = [
        FractionState(
            args, buffer, x, weights, remote_fraction, rank, world_size, device
        )
        for remote_fraction in args.remote_fractions
    ]

    # Iteration warmup: every runner that the schedule will use, identical
    # counts on every rank.
    for state in states:
        for _ in range(args.warmup):
            state.run_once()
        if args.measure_parts and state.run_dispatch_only is not None:
            for _ in range(args.warmup):
                state.run_dispatch_only()
    torch.cuda.synchronize()
    dist.barrier()

    # Time-based warmup top-up. The count MUST match across ranks (DeepEP
    # calls are matched), so measure locally then all-reduce the maximum.
    if args.warmup_ms > 0:
        probe_iters = max(args.warmup, 1)
        probe_start = time.perf_counter()
        for _ in range(probe_iters):
            states[0].run_once()
        torch.cuda.synchronize()
        per_iter_s = (time.perf_counter() - probe_start) / probe_iters
        want = int(args.warmup_ms / 1000.0 / max(per_iter_s, 1e-9)) + 1
        want_t = torch.tensor([want], dtype=torch.int64, device=device)
        dist.all_reduce(want_t, op=dist.ReduceOp.MAX)
        topup = int(want_t.item())
        for i in range(topup):
            states[i % len(states)].run_once()
        torch.cuda.synchronize()
        dist.barrier()

    warmup_wait_baseline = [state.snapshot_waits() for state in states]

    schedule = build_schedule(
        len(states),
        args.samples,
        args.seed,
        interleave=not args.no_interleave,
        measure_parts=args.measure_parts and args.backend == "ll",
    )

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    wall: dict[tuple[int, str], list[float | None]] = {}
    gpu: dict[tuple[int, str], list[float | None]] = {}
    clocks: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(states))}
    wait_deltas: dict[int, list[dict[str, Any]]] = {
        i: [] for i in range(len(states))
    }
    for frac_idx in range(len(states)):
        for kind in ("full", "dispatch_only"):
            wall[(frac_idx, kind)] = [None] * args.samples
            gpu[(frac_idx, kind)] = [None] * args.samples

    for frac_idx, sample_idx, kind in schedule:
        state = states[frac_idx]
        fn = state.run_once if kind == "full" else state.run_dispatch_only
        before = state.snapshot_waits() if state.is_ll else None
        wall_ms, gpu_ms = timed_sample(
            fn, iters=args.iters, ev_start=ev_start, ev_end=ev_end
        )
        wall[(frac_idx, kind)][sample_idx] = wall_ms
        gpu[(frac_idx, kind)][sample_idx] = gpu_ms
        if state.is_ll:
            after = state.snapshot_waits()
            # Under --dispatch-only the schedule kind stays "full" but the
            # runner feeds the dispatch_only counter; tag the row accordingly.
            row_kind = (
                "dispatch_only"
                if (args.dispatch_only and kind == "full")
                else kind
            )
            wait_deltas[frac_idx].append(
                {
                    "sample": sample_idx,
                    "kind": row_kind,
                    "iters": args.iters,
                    "dispatch_cycles_delta": [
                        a - b
                        for a, b in zip(after["dispatch"], before["dispatch"])
                    ],
                    "combine_cycles_delta": [
                        a - b for a, b in zip(after["combine"], before["combine"])
                    ],
                    "dispatch_only_cycles_delta": [
                        a - b
                        for a, b in zip(
                            after["dispatch_only"], before["dispatch_only"]
                        )
                    ],
                }
            )
        if kind == "full":
            clocks[frac_idx].append(
                {"sample": sample_idx, **monitor.clock_state()}
            )

    results: dict[str, Any] = {}
    for frac_idx, state in enumerate(states):
        full_wall = [v for v in wall[(frac_idx, "full")] if v is not None]
        full_gpu = [v for v in gpu[(frac_idx, "full")] if v is not None]
        rank_result: dict[str, Any] = {
            "requested_fraction": state.remote_fraction,
            # Legacy field name kept for existing consumers/sibling harnesses.
            "requested_remote_fraction": state.remote_fraction,
            "sweep_variable": args.sweep_variable,
            # Legacy field name; always the assignment-level fraction.
            "actual_remote_fraction": state.metrics[
                "assignment_remote_fraction"
            ],
            "routing_metrics": state.metrics,
            "dispatch_combine": summarize(full_wall),
            "dispatch_combine_gpu": summarize(full_gpu),
            "clock_samples": clocks[frac_idx],
        }
        d_wall = [v for v in wall[(frac_idx, "dispatch_only")] if v is not None]
        if d_wall:
            d_gpu = [v for v in gpu[(frac_idx, "dispatch_only")] if v is not None]
            rank_result["dispatch_only"] = summarize(d_wall)
            rank_result["dispatch_only_gpu"] = summarize(d_gpu)
            paired = [
                (t, d)
                for t, d in zip(
                    wall[(frac_idx, "full")], wall[(frac_idx, "dispatch_only")]
                )
                if t is not None and d is not None
            ]
            if paired:
                estimate = summarize([t - d for t, d in paired])
                # Robust variants: per-pair differences pick up any residual
                # clock skew between pair members; order-statistic
                # differences do not.
                estimate["min_based_ms"] = min(full_wall) - min(d_wall)
                estimate["p50_based_ms"] = percentile(
                    full_wall, 0.5
                ) - percentile(d_wall, 0.5)
                rank_result["combine_estimate"] = estimate
        if state.is_ll:
            rank_result["wait_recv_cycles"] = {
                "per_sample_deltas": wait_deltas[frac_idx],
                "warmup_baseline": warmup_wait_baseline[frac_idx],
                "note": (
                    "clock64() cycles summed over one waiter per "
                    "(local_expert, src_rank); divide by "
                    f"(iters * {local_experts}) for per-wait averages and "
                    "convert with the recorded sm_clock_mhz. Meaningful "
                    "mainly with --blocking-recv."
                ),
            }
        gathered: list[dict[str, Any] | None] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, rank_result)
        if rank == 0:
            key = str(state.remote_fraction)
            if key in results:
                # Duplicate sweep values are kept, not silently overwritten.
                key = f"{key}#{frac_idx}"
            results[key] = gathered

    if rank == 0:
        # Canary on REALIZED routing metrics (requested != realized in token
        # mode) using CUDA-event minima (host wall picks up launch jitter).
        # The backend-relevant metric: HT bytes follow deduped (token,rank)
        # pairs; LL bytes follow assignments.
        canary: dict[str, Any] = {}
        metric_key = (
            "token_any_remote_fraction"
            if args.backend == "ht"
            else "assignment_remote_fraction"
        )
        realized = [state.metrics[metric_key] for state in states]
        low_idx = min(range(len(states)), key=lambda i: realized[i])
        high_idx = max(range(len(states)), key=lambda i: realized[i])
        if realized[low_idx] <= 0.01 and realized[high_idx] >= 0.99:
            low_min = min(v for v in gpu[(low_idx, "full")] if v is not None)
            high_min = min(v for v in gpu[(high_idx, "full")] if v is not None)
            canary = {
                "metric": metric_key,
                "realized_low": realized[low_idx],
                "realized_high": realized[high_idx],
                "all_local_min_ms": low_min,
                "all_remote_min_ms": high_min,
                "artifact_dominated": bool(high_min < 1.10 * low_min),
            }
            if canary["artifact_dominated"]:
                print(
                    "WARNING: all-remote is not measurably slower than "
                    "all-local (GPU min {:.4f} vs {:.4f} ms). Fixed overheads "
                    "or an unsupported transport dominate; fraction "
                    "sensitivity from this run is not interpretable.".format(
                        high_min, low_min
                    ),
                    flush=True,
                )
        elif len(states) > 1:
            canary = {
                "skipped": (
                    f"sweep does not span {metric_key} from ~0 to ~1 "
                    f"(realized range {realized[low_idx]:.3f}.."
                    f"{realized[high_idx]:.3f}); no all-local/all-remote "
                    "contrast available"
                )
            }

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
                "warmup_ms": args.warmup_ms,
                "iters": args.iters,
                "samples": args.samples,
                "interleaved": not args.no_interleave,
                "sweep_variable": args.sweep_variable,
                "nvl_buffer_mb": args.nvl_buffer_mb,
                "rdma_bytes": num_rdma_bytes,
                "blocking_recv": args.blocking_recv,
                "measure_parts": args.measure_parts,
                "dispatch_only": args.dispatch_only,
                "use_fp8_dispatch": args.use_fp8_dispatch,
                "ht_default_config": args.ht_default_config,
                "time_layout": args.time_layout,
                "stable_route_seed": args.stable_route_seed,
                "seed": args.seed,
                "device_name": torch.cuda.get_device_name(device),
                "nvlink_active_links": nvlink_links,
            },
            "canary": canary,
            "results": results,
        }
        print(json.dumps(output, indent=2))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
