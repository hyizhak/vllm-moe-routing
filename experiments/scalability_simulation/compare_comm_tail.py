#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LASER comm-tail versus LASER comm, on the metrics that drive serving gain.

Both arms use the node-tiered comm cost, which is now the default on multi-node,
so the only differences are the frozen tail and the wider stratified pool. All
assignments come from the production CUDA op.

Reported per topology (4 GPUs per node):
  inter-node   share of (token, expert) assignments crossing a node boundary
  node fan-out distinct nodes a token dispatches to (all-to-all peer breadth)
  remote       share landing off the token's own rank
  mass         selected router probability mass relative to native top-k
  retention    share of native top-k experts kept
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import kernel_replay_core as core  # noqa: E402
from kernel_driver import run_laser_routing  # noqa: E402
from simulate_from_scores import MODEL_SPECS, ScoreTrace, native_topk_ids  # noqa: E402

TOPOLOGIES = [(1, 4), (2, 8), (4, 16), (8, 32)]  # (nodes, ranks) at 4 GPUs/node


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
        "--trace-dir", type=Path, default=HERE / "score_traces" / "humaneval"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "comm_tail_vs_comm"
    )
    return parser.parse_args()


def unique_per_row(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values, axis=1)
    return 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    rows_out: list[dict] = []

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

        for nodes, ranks in TOPOLOGIES:
            arms = [("topk", None, 0), ("comm", args.comm_t_fix, 0),
                    ("comm-tail", args.tail_t_fix, freeze)]
            for arm, t_fix, freeze_slots in arms:
                acc = np.zeros(6)
                for index, record, values in launches:
                    experts = int(record["experts"])
                    probs = core.probabilities(values, str(record["scoring_func"]))
                    native = native_topk_ids(probs, record, top_k).astype(np.int32)
                    n = probs.shape[0]
                    rng = np.random.default_rng(args.seed + index)
                    noise = rng.random((n, experts), dtype=np.float32)
                    expert_ranks = core.linear_expert_ranks(experts, ranks)
                    sources = core.virtual_source_ranks(n, ranks, args.seed + index)
                    rank_nodes = core.rank_node_ids(ranks, ranks // nodes)
                    if t_fix is None:
                        ids = native
                    else:
                        c_param = max(top_k, min(spec.max_candidates, experts))
                        m_param = max(top_k, min(args.m_choices, c_param))
                        ids = run_laser_routing(
                            torch.from_numpy(values).to(device),
                            torch.from_numpy(noise).to(device),
                            top_k=top_k,
                            max_candidates=c_param,
                            m_choices=m_param,
                            t_fix=t_fix,
                            expert_ranks=torch.from_numpy(expert_ranks).to(device),
                            token_owner_ranks=torch.from_numpy(sources).to(device),
                            num_ranks=ranks,
                            # Node tiers: the multi-node default for both arms.
                            rank_nodes=torch.from_numpy(rank_nodes).to(device),
                            tiers=core.HIER_TIERS,
                            minimize_fanout=True,
                            freeze_top_slots=freeze_slots,
                            locality_stratified_pool=bool(freeze_slots),
                        )
                    dest = expert_ranks[ids]
                    dest_node = rank_nodes[dest]
                    source_node = rank_nodes[sources][:, None]
                    acc[0] += float(np.mean(dest_node != source_node)) * n
                    acc[1] += float(np.mean(unique_per_row(dest_node))) * n
                    acc[2] += float(np.mean(dest != sources[:, None])) * n
                    acc[3] += float(
                        np.mean(
                            np.take_along_axis(probs, ids, 1).sum(1)
                            / np.take_along_axis(probs, native, 1).sum(1)
                        )
                    ) * n
                    acc[4] += float(
                        np.mean(
                            (ids[:, :, None] == native[:, None, :]).any(2).sum(1)
                            / top_k
                        )
                    ) * n
                    acc[5] += n
                a = acc / acc[5]
                rows_out.append(
                    {
                        "model": model,
                        "nodes": nodes,
                        "ranks": ranks,
                        "arm": arm,
                        "inter_node": a[0],
                        "node_fanout": a[1],
                        "remote": a[2],
                        "mass": a[3],
                        "retention": a[4],
                    }
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "comm_tail_vs_comm.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    index = {(r["model"], r["nodes"], r["arm"]): r for r in rows_out}
    print(f"\n=== LASER comm-tail vs LASER comm, node-tiered cost, "
          f"M={args.m_choices} (comm t_fix={args.comm_t_fix}, "
          f"tail t_fix={args.tail_t_fix}) ===\n")
    header = (f"{'model':9}{'nodes':7}{'arm':11}{'inter-node':12}{'cut vs topk':13}"
              f"{'node fanout':13}{'remote':9}{'mass':9}{'retain':8}")
    print(header)
    print("-" * len(header))
    for model in args.models:
        for nodes, _ in TOPOLOGIES:
            base = index[(model, nodes, "topk")]
            for arm in ("topk", "comm", "comm-tail"):
                r = index[(model, nodes, arm)]
                cut = (
                    "-" if arm == "topk" or base["inter_node"] <= 0
                    else f"{(base['inter_node'] - r['inter_node']) / base['inter_node'] * 100:.1f}%"
                )
                print(f"{model:9}{nodes:<7}{arm:11}{r['inter_node']:<12.3f}{cut:<13}"
                      f"{r['node_fanout']:<13.2f}{r['remote']:<9.3f}"
                      f"{r['mass'] * 100:<9.2f}{r['retention'] * 100:<8.2f}")
            print()


if __name__ == "__main__":
    main()
