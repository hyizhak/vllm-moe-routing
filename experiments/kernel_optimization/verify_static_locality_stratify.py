#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""comm-tail on a backend without per-token locality (DeepEP and friends).

`_laser_token_locality_possible` needs `all2all_backend ==
"allgather_reducescatter"` with `dp_size > 1`. Everywhere else -- both DeepEP
backends included -- the op runs the static-cost path: every token on a rank is
owned by that rank, and locality comes from `locality_costs`, this rank's view
of each expert (0 local / 1 intra-node / 2 inter-node).

The pool cut used to ignore that vector, so `locality_stratified_pool` was a
no-op there while `freeze_top_slots` still pinned the strongest slots. That is
strictly worse than not freezing: fewer slots free to move, and no locality in
what the free ones could move to. Serving on deepep_high_throughput measured
comm-tail 0.485 remote against comm-only 0.456 and a 0.500 top-k baseline --
comm-tail *losing*.

This drives the production op both ways and prints the remote and inter-node
fractions, so the static-cost arms can be read against the per-token reference.
comm-tail must beat comm-only on both paths.

Usage:
  .venv/bin/python experiments/kernel_optimization/verify_static_locality_stratify.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIM = REPO / "experiments" / "scalability_simulation"
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from kernel_driver import run_laser_routing  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace, native_topk_ids  # noqa: E402

# (label, ranks, gpus_per_node) -- the served box, then the 8-node projection.
TOPOLOGIES = (("2 ranks / 1 node", 2, 2), ("32 ranks / 8 nodes", 32, 4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--comm-t-fix", type=float, default=0.3)
    parser.add_argument("--tail-t-fix", type=float, default=0.02)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--trace-dir", type=Path, default=SIM / "score_traces" / "humaneval"
    )
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")

    for model in args.models:
        spec = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        wanted = {
            max(v, key=lambda i: int(trace.records[i]["rows"]))
            for v in list(by_layer.values())[: args.layers]
        }
        launches = []
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            values = np.ascontiguousarray(logits, dtype=np.float32)
            pick = np.linspace(0, values.shape[0] - 1, args.rows).astype(int)
            launches.append((index, record, np.ascontiguousarray(values[pick])))

        top_k = int(launches[0][1]["top_k"])
        freeze = min(max(int(round(0.75 * top_k)), 1), top_k - 1)
        print(f"\n=== {model}: top-{top_k}, comm-tail freezes {freeze} ===\n")
        header = (f"{'topology':20}{'locality':12}{'arm':11}"
                  f"{'remote':10}{'inter-node':12}{'vs top-k':10}"
                  f"{'tokens off-rank':17}")
        print(header)
        print("-" * len(header))

        for label, ranks, gpn in TOPOLOGIES:
            for token_locality in (True, False):
                base_remote = None
                for arm, t_fix, frz in (
                        ("topk", None, 0),
                        ("comm", args.comm_t_fix, 0),
                        # Unfrozen at the comm-tail threshold: fails accuracy,
                        # but it is the arm a mislabeled A/B once measured, and
                        # it bounds what traffic reduction alone can buy.
                        ("comm-wide", args.tail_t_fix, 0),
                        ("comm-tail", args.tail_t_fix, freeze)):
                    acc = np.zeros(4)
                    for index, record, values in launches:
                        experts = int(record["experts"])
                        probs = core.probabilities(
                            values, str(record["scoring_func"]))
                        native = native_topk_ids(
                            probs, record, top_k).astype(np.int32)
                        n = probs.shape[0]
                        rng = np.random.default_rng(args.seed + index)
                        noise = rng.random((n, experts), dtype=np.float32)
                        expert_ranks = core.linear_expert_ranks(experts, ranks)
                        rank_nodes = core.rank_node_ids(ranks, gpn)
                        if token_locality:
                            sources = core.virtual_source_ranks(
                                n, ranks, args.seed + index)
                            costs = None
                        else:
                            # DeepEP: this rank owns every token it routes.
                            sources = np.zeros(n, dtype=np.int32)
                            owner_node = rank_nodes[0]
                            expert_nodes = rank_nodes[expert_ranks]
                            costs = np.where(
                                expert_ranks == 0, 0.0,
                                np.where(expert_nodes == owner_node, 1.0, 2.0),
                            ).astype(np.float32)

                        if t_fix is None:
                            ids = native
                        else:
                            c_param = max(
                                top_k, min(spec.max_candidates, experts))
                            m_param = max(top_k, min(args.m_choices, c_param))
                            ids = run_laser_routing(
                                torch.from_numpy(values).to(device),
                                torch.from_numpy(noise).to(device),
                                top_k=top_k,
                                max_candidates=c_param,
                                m_choices=m_param,
                                t_fix=t_fix,
                                expert_ranks=torch.from_numpy(
                                    expert_ranks).to(device),
                                token_owner_ranks=torch.from_numpy(
                                    sources).to(device),
                                num_ranks=ranks,
                                rank_nodes=torch.from_numpy(
                                    rank_nodes).to(device),
                                tiers=core.HIER_TIERS,
                                minimize_fanout=True,
                                freeze_top_slots=frz,
                                locality_stratified_pool=bool(frz),
                                use_token_locality=token_locality,
                                locality_costs=(
                                    None if costs is None
                                    else torch.from_numpy(costs)
                                ),
                            )
                        dest = expert_ranks[ids]
                        off_rank = dest != sources[:, None]
                        acc[0] += float(np.mean(off_rank)) * n
                        acc[1] += float(np.mean(
                            rank_nodes[dest] != rank_nodes[sources][:, None]
                        )) * n
                        # A token is dispatched to a peer once, however many of
                        # its experts live there, so this is the token-level
                        # view of the same traffic.
                        acc[2] += float(np.mean(off_rank.any(axis=1))) * n
                        acc[3] += n
                    a = acc / acc[3]
                    if base_remote is None:
                        base_remote = a[0]
                    delta = (
                        "—" if arm == "topk"
                        else f"{(a[0] - base_remote) / base_remote * 100:+.1f}%"
                    )
                    print(f"{label:20}"
                          f"{'per-token' if token_locality else 'static':12}"
                          f"{arm:11}{a[0]:<10.4f}{a[1]:<12.4f}{delta:<10}"
                          f"{a[2]:<17.4f}")
            print()


if __name__ == "__main__":
    main()
