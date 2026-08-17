#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-kernel breakdown of pb-only routing, so optimization targets the hot stage.

pb-only launches four kernels: the plain top-k assignment, then the
post-balance count / pool-derivation / placement stages. It measures 2.6-4.8x
comm-only overall, but that number alone does not say which stage to attack.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# The kernel-faithful replay primitives, the op driver and the captured router
# logits live with the simulation study; only the timing lives here.
SIM_DIR = REPO / "experiments" / "scalability_simulation"
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument(
        "--trace-dir", type=Path, default=SIM_DIR / "score_traces" / "humaneval"
    )
    return parser.parse_args()


def short(name: str) -> str:
    for key in (
        "laserPostBalanceDerivePoolsWide",
        "laserPostBalanceDerivePools",
        "laserPostBalancePlace",
        "laserPostBalanceCount",
        "laserRoutingSoftmax",
        "laserRoutingGeneric",
    ):
        if key in name:
            return key
    return name.split("(")[0][:44]


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")

    for model in args.models:
        spec = MODEL_SPECS[model]
        experts, top_k = spec.experts, spec.top_k
        c_param = max(top_k, min(spec.max_candidates, experts))
        m_param = max(top_k, min(args.m_choices, c_param))
        ranks = args.ranks
        expert_ranks = torch.from_numpy(
            core.linear_expert_ranks(experts, ranks)
        ).to(device)

        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }
        gatings = []
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            values = np.ascontiguousarray(logits, dtype=np.float32)
            values = values[np.arange(args.tokens) % values.shape[0]]
            gatings.append(
                torch.from_numpy(np.ascontiguousarray(values))
                .to(device)
                .to(torch.bfloat16)
            )

        tokens = args.tokens
        weights = torch.empty((tokens, top_k), device=device, dtype=torch.float32)
        ids = torch.empty((tokens, top_k), device=device, dtype=torch.int32)
        counts = torch.zeros((experts,), device=device, dtype=torch.float32)
        unused = torch.zeros((experts,), device=device, dtype=torch.float32)
        noise = torch.empty((tokens, 0), device=device, dtype=torch.bfloat16)

        def run() -> None:
            for gating in gatings:
                ops.laser_routing(
                    topk_weights=weights,
                    topk_ids=ids,
                    counts=counts,
                    gating_output=gating,
                    loads=unused,
                    locality_costs=unused,
                    select_noise=gating,
                    subsample_noise=noise,
                    top_k=top_k,
                    max_candidates=top_k,
                    m_choices=top_k,
                    epsilon_high=1.0,
                    t_fix=args.t_fix,
                    load_scale_factor=0.0,
                    locality_penalty_scale=8.0,
                    is_random_mode=False,
                    expert_locality_ranks=expert_ranks,
                    token_owner_ranks=expert_ranks,
                    use_token_locality=False,
                    scoring_func=0,
                    minimize_fanout=False,
                    fanout_source_rank=0,
                    fanout_num_ranks=ranks,
                    post_balance=True,
                    post_balance_capacity_factor=args.capacity_factor,
                    post_balance_num_ranks=ranks,
                    post_balance_expert_ranks=expert_ranks,
                    post_balance_max_candidates=c_param,
                    post_balance_m_choices=m_param,
                )

        for _ in range(10):
            run()
        torch.cuda.synchronize()

        # The first profiling session in a process can come back with no device
        # events at all (CUPTI initialises lazily), which previously showed up
        # as a table of zeros. Burn one session before measuring.
        with profile(activities=[ProfilerActivity.CUDA]):
            run()
            torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(args.iters):
                run()
            torch.cuda.synchronize()

        # Attribute names for device self-time have moved around across torch
        # releases, and reading a missing one yields 0 for every kernel -- a
        # profile of all zeros rather than an error. Try each and fail loudly.
        def device_us(event) -> float:
            for attr in (
                "self_device_time_total",
                "self_cuda_time_total",
                "device_time_total",
                "cuda_time_total",
            ):
                value = getattr(event, attr, 0) or 0
                if value:
                    return float(value)
            return 0.0

        totals: dict[str, float] = defaultdict(float)
        calls: dict[str, int] = defaultdict(int)
        for event in prof.key_averages():
            micros = device_us(event)
            if micros <= 0:
                continue
            key = short(event.key)
            totals[key] += micros
            calls[key] += event.count
        if not totals:
            raise SystemExit(
                "profiler returned no device timings; none of the known "
                "self-time attributes were populated"
            )
        launches = args.iters * len(gatings)
        grand = sum(totals.values())
        print(f"\n=== {model} pb-only, {tokens} tokens, {ranks} ranks, "
              f"C={c_param}/M={m_param} ===")
        print(f"{'kernel':36}{'us/launch':12}{'share':8}")
        print("-" * 56)
        for key, value in sorted(totals.items(), key=lambda kv: -kv[1]):
            print(f"{key:36}{value / launches:<12.2f}"
                  f"{value / grand * 100:<8.1f}")
        print(f"{'TOTAL':36}{grand / launches:<12.2f}{100.0:<8.1f}")


if __name__ == "__main__":
    main()
