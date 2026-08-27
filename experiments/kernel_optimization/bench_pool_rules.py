#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Routing-kernel cost of the candidate-pool rules, by CUDA event timing.

A pool rule that cuts inter-node traffic is only worth shipping if the router
itself stays cheap. `freeze_top_slots` and `locality_stratified_pool` are
implemented in the warp kernels' comm-only epsilon=1 fast branch (any C up to
32) and in the generic one-block-per-token kernel; only configurations the
fast branch cannot take (random mode, epsilon<1, load-scaled, top_k ==
num_experts) fall to the generic route. This measures what the rules cost at
serving batch sizes on whichever path the launcher picks.

Timing covers the routing op alone -- no expert compute, no dispatch -- so the
ratios here are an upper bound on the end-to-end impact.

Gating comes from CAPTURED ROUTER LOGITS, not torch.randn. How much work the
kernel does depends on how many experts clear the t_fix threshold, and a random
gating distribution is far flatter than a real one -- it inflates the candidate
count, which silently changes which code path runs and made repeat runs of the
same configuration disagree by 15%.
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

# (label, t_fix, freeze_top_slots, stratified)
ARMS = [
    ("control t_fix=0.30", 0.30, 0, False),
    # Diagnostic: t_fix 0.9 leaves ~top_k qualified candidates, so no row can
    # exceed m_choices and the C-to-M subsample never runs. If M=22 matches
    # M=32 here, the M<C penalty is subsample WORK on wide-pool layers rather
    # than register pressure from the block merely being present.
    ("diag t_fix=0.90 (no subsample)", 0.90, 0, False),
    ("t_fix=0.05", 0.05, 0, False),
    ("strat only, t_fix=0.05", 0.05, 0, True),
    ("freeze4, t_fix=0.05", 0.05, 4, False),
    ("freeze4 + strat, t_fix=0.05", 0.05, 4, True),
    ("freeze3 + strat, t_fix=0.05", 0.05, 3, True),
]
BATCH_SIZES = (256, 1024, 2048, 4096)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--m-choices", type=int, nargs="+", default=[22])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(BATCH_SIZES))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--trace-dir", type=Path, default=SIM_DIR / "score_traces" / "humaneval"
    )
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "pool_rule_overhead"
    )
    return parser.parse_args()


def time_op(call, warmup: int, iters: int, samples: int) -> float:
    """Median over `samples` of the mean per-iteration microseconds."""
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

    print(
        f"\n=== routing-op cost, {ranks // gpn} nodes x {gpn} GPUs = {ranks} ranks, "
        f"M={args.m_choices} (bf16, CUDA events) ===\n"
    )
    header = f"{'model':9}{'M':4}{'tokens':8}{'arm':30}{'us/call':10}{'vs control':11}"
    print(header)
    print("-" * len(header))

    for model in args.models:
        spec = MODEL_SPECS[model]
        experts, top_k = spec.experts, spec.top_k
        # Real prefill launches from several layers, tiled to the requested
        # batch size. One launch is not enough: how many experts clear t_fix
        # varies a lot by layer, and that decides how much work the kernel
        # does, so a single layer can be off by double digits.
        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }
        real_launches = [
            np.ascontiguousarray(logits, dtype=np.float32)
            for index, (record, logits) in enumerate(trace.launches())
            if index in wanted
        ]
        if not real_launches:
            raise SystemExit(f"no logits found for {model}")
        expert_ranks = torch.from_numpy(
            core.linear_expert_ranks(experts, ranks)
        ).to(device)
        rank_nodes = torch.from_numpy(core.rank_node_ids(ranks, gpn)).to(device)
        c_param = max(top_k, min(spec.max_candidates, experts))

        for m_choices_arg in args.m_choices:
          m_param = max(top_k, min(m_choices_arg, c_param))
          for tokens in args.batch_sizes:
              gatings = []
              for launch in real_launches:
                  pick = np.arange(tokens) % launch.shape[0]
                  gatings.append(
                      torch.from_numpy(np.ascontiguousarray(launch[pick]))
                      .to(device)
                      .to(torch.bfloat16)
                  )
              owners = (
                  torch.arange(tokens, device=device, dtype=torch.int32) % ranks
              )
              topk_weights = torch.empty(
                  (tokens, top_k), device=device, dtype=torch.float32
              )
              topk_ids = torch.empty((tokens, top_k), device=device, dtype=torch.int32)
              counts = torch.zeros((experts,), device=device, dtype=torch.float32)
              unused = torch.zeros((experts,), device=device, dtype=torch.float32)
              # Empty subsample noise selects the production generated stream.
              noise = torch.empty((tokens, 0), device=device, dtype=torch.bfloat16)

              control_us = None
              for label, t_fix, freeze, stratified in ARMS:
                  def call(
                      t_fix=t_fix, freeze=freeze, stratified=stratified
                  ) -> None:
                      for gating in gatings:
                          ops.laser_routing(
                              topk_weights=topk_weights,
                              topk_ids=topk_ids,
                              counts=counts,
                              gating_output=gating,
                              loads=unused,
                              locality_costs=unused,
                              select_noise=gating,
                              subsample_noise=noise,
                              top_k=top_k,
                              max_candidates=c_param,
                              m_choices=m_param,
                              epsilon_high=1.0,
                              t_fix=t_fix,
                              load_scale_factor=0.0,
                              locality_penalty_scale=TIER_SEPARATION,
                              is_random_mode=False,
                              expert_locality_ranks=expert_ranks,
                              token_owner_ranks=owners,
                              use_token_locality=True,
                              scoring_func=0,
                              rank_node_ids=rank_nodes,
                              token_tier_local=0.0,
                              token_tier_intra=1.0,
                              token_tier_inter=2.0,
                              minimize_fanout=True,
                              fanout_source_rank=0,
                              fanout_num_ranks=ranks,
                              freeze_top_slots=freeze,
                              locality_stratified_pool=stratified,
                          )

                  micros = time_op(
                      call, args.warmup, args.iters, args.samples
                  ) / len(gatings)
                  if control_us is None:
                      control_us = micros
                  ratio = micros / control_us
                  rows_out.append(
                      {
                          "model": model,
                          "m_choices": m_param,
                          "tokens": tokens,
                          "arm": label,
                          "t_fix": t_fix,
                          "freeze_top_slots": freeze,
                          "stratified": stratified,
                          "microseconds": micros,
                          "ratio_vs_control": ratio,
                      }
                  )
                  print(
                      f"{model:9}{m_param:<4}{tokens:<8}{label:30}{micros:<10.2f}{ratio:<11.2f}"
                  )
              print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "pool_rule_overhead.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
