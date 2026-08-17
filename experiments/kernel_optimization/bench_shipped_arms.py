#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Routing-op cost of the SHIPPED arms: plain comm-only and pb-only.

The pool-rule benchmark only times comm-only variants, so it cannot say whether
the optimizations motivated by freezing also help the two configurations that
ship today. This times them directly:

  topk        plain top-k, no LASER stage
  comm-only   locality routing, t_fix 0.3, no freeze, no stratification
  pb-only     plain top-k assignment (C = M = top_k) plus the post-balance
              stage over the configured C/M pool, run once per EP rank

Gating replays captured router logits averaged over several layers: how many
experts clear t_fix decides how much work the kernel does, and a random gating
distribution misstates it badly.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# The kernel-faithful replay primitives, the op driver and the captured router
# logits live with the simulation study; only the timing lives here.
SIM_DIR = REPO / "experiments" / "scalability_simulation"
sys.path.insert(0, str(SIM_DIR))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from kernel_driver import TIER_SEPARATION  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace  # noqa: E402
from vllm import _custom_ops as ops  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument(
        "--trace-dir", type=Path, default=SIM_DIR / "score_traces" / "humaneval"
    )
    parser.add_argument("--tag", default="current")
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "pool_rule_overhead"
    )
    return parser.parse_args()


def time_op(call, warmup: int, iters: int, samples: int) -> float:
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    medians = []
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(samples):
        start.record()
        for _ in range(iters):
            call()
        end.record()
        torch.cuda.synchronize()
        medians.append(start.elapsed_time(end) * 1000.0 / iters)
    return float(np.median(medians))


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    ranks, gpn = args.ranks, args.gpus_per_node
    rows_out: list[dict] = []

    print(f"\n=== shipped-arm routing cost [{args.tag}], {ranks} ranks, "
          f"M={args.m_choices}, t_fix={args.t_fix} ===\n")
    header = f"{'model':9}{'tokens':8}{'arm':14}{'us/call':10}{'vs comm-only':13}"
    print(header)
    print("-" * len(header))

    for model in args.models:
        spec = MODEL_SPECS[model]
        experts, top_k = spec.experts, spec.top_k
        expert_ranks = torch.from_numpy(
            core.linear_expert_ranks(experts, ranks)
        ).to(device)
        rank_nodes = torch.from_numpy(core.rank_node_ids(ranks, gpn)).to(device)
        c_param = max(top_k, min(spec.max_candidates, experts))
        m_param = max(top_k, min(args.m_choices, c_param))

        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }
        launches = [
            np.ascontiguousarray(logits, dtype=np.float32)
            for index, (record, logits) in enumerate(trace.launches())
            if index in wanted
        ]

        for tokens in args.batch_sizes:
            gatings = [
                torch.from_numpy(
                    np.ascontiguousarray(launch[np.arange(tokens) % launch.shape[0]])
                ).to(device).to(torch.bfloat16)
                for launch in launches
            ]
            weights = torch.empty((tokens, top_k), device=device, dtype=torch.float32)
            ids = torch.empty((tokens, top_k), device=device, dtype=torch.int32)
            counts = torch.zeros((experts,), device=device, dtype=torch.float32)
            unused = torch.zeros((experts,), device=device, dtype=torch.float32)
            noise = torch.empty((tokens, 0), device=device, dtype=torch.bfloat16)
            owners = torch.arange(
                tokens, device=device, dtype=torch.int32
            ) % ranks

            # (label, assignment C, assignment M, t_fix, locality, post_balance)
            arms = [
                ("topk", top_k, top_k, 1.0, False, False),
                ("comm-only", c_param, m_param, args.t_fix, True, False),
                ("pb-only", top_k, top_k, args.t_fix, False, True),
            ]
            comm_us = None
            for label, c_arg, m_arg, t_fix, locality, post_balance in arms:
                def call(
                    c_arg=c_arg, m_arg=m_arg, t_fix=t_fix,
                    locality=locality, post_balance=post_balance,
                ) -> None:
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
                            max_candidates=c_arg,
                            m_choices=m_arg,
                            epsilon_high=1.0,
                            t_fix=t_fix,
                            load_scale_factor=0.0,
                            locality_penalty_scale=TIER_SEPARATION,
                            is_random_mode=False,
                            expert_locality_ranks=expert_ranks,
                            token_owner_ranks=owners,
                            use_token_locality=locality,
                            scoring_func=0,
                            rank_node_ids=rank_nodes if locality else None,
                            token_tier_local=0.0,
                            token_tier_intra=1.0,
                            token_tier_inter=2.0,
                            minimize_fanout=locality,
                            fanout_source_rank=0,
                            fanout_num_ranks=ranks,
                            post_balance=post_balance,
                            post_balance_capacity_factor=args.capacity_factor,
                            post_balance_num_ranks=ranks if post_balance else 0,
                            post_balance_expert_ranks=(
                                expert_ranks if post_balance else None
                            ),
                            post_balance_max_candidates=(
                                c_param if post_balance else 0
                            ),
                            post_balance_m_choices=m_param if post_balance else 0,
                        )

                micros = time_op(
                    call, args.warmup, args.iters, args.samples
                ) / len(gatings)
                if label == "comm-only":
                    comm_us = micros
                rows_out.append(
                    {
                        "tag": args.tag,
                        "model": model,
                        "tokens": tokens,
                        "arm": label,
                        "microseconds": micros,
                    }
                )
                ratio = f"{micros / comm_us:.2f}" if comm_us else "-"
                print(f"{model:9}{tokens:<8}{label:14}{micros:<10.2f}{ratio:<13}")
            print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"shipped_arms_{args.tag}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
