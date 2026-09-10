#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Candidate-pool statistics behind report §3.1, over every MoE layer.

Table 2 and Figure 1 of `experiments/writeup/comm_tail/comm_tail_report.md` describe what
`t_fix` leaves the locality selector to work with. This computes those numbers
from the captured router logits for *all* layers (deepseek 27, qwen 48) rather
than a leading subsample, at each `t_fix` on the sweep.

Three quantities per (model, t_fix), all averaged per token:

  qualified    experts clearing `probs >= t_fix * max(probs)`, plus the native
               top-k, which the kernel always admits. This is the score gate on
               its own, and it can exceed `max_candidates`.
  pool         what the selector actually sees: the qualified set truncated to
               the top `max_candidates` by score. `min(qualified, C)` per token.
  same-node    pool entries owned by a rank on the token's own node.
  in-M         same-node entries that survive the C-to-M subsample. This is the
               number that has to reach `top_k` for locality routing to have
               anything to choose from, and it is what bounds the cut.

Then two inter-node fractions at those settings, to show whether the selector
or the pool is the binding constraint:

  achieved     the production CUDA op, comm-only with node-tiered cost
  oracle       best possible from each token's own pool, ignoring score: with L
               same-node pool entries, a token cannot do better than
               max(0, top_k - L) inter-node assignments

Usage:
  .venv/bin/python experiments/scalability_simulation/pool_stats_all_layers.py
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
from kernel_driver import run_laser_routing, trace_scoring_func  # noqa: E402
from simulate_from_scores import (  # noqa: E402
    DEFAULT_TRACES,
    MODEL_SPECS,
    ScoreTrace,
    native_topk_ids,
)

# Uniform 0.05 ladder from the served setting down to no gate at all. The
# earlier grid skipped 0.25, so Figure 1's x-spacing mixed a 0.10 step with
# 0.05 steps.
T_FIX_SWEEP = (0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.00)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument(
        "--layers", type=int, default=0, help="0 = every layer in the trace"
    )
    parser.add_argument("--max-rows", type=int, default=1024)
    parser.add_argument("--phase", choices=("prefill", "decode", "all"),
                        default="prefill",
                        help="prefill = each layer's widest launch (the "
                             "published selection); decode = strided decode "
                             "steps (rows <= 1024), the serving population.")
    parser.add_argument("--decode-per-layer", type=int, default=51)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "pool_stats_all_layers"
    )
    return parser.parse_args()


def select_launches(trace: ScoreTrace, layers: int, max_rows: int,
                    phase: str = "prefill",
                    decode_per_layer: int = 51) -> list[tuple]:
    """One launch set per layer: the widest (prefill), or strided decode steps."""
    by_layer: dict[str, list[int]] = {}
    for index, record in enumerate(trace.records):
        by_layer.setdefault(str(record["layer_name"]), []).append(index)
    names = list(by_layer)
    if layers:
        names = names[:layers]
    wanted: set[int] = set()
    for name in names:
        indices = by_layer[name]
        widest = max(indices, key=lambda i: int(trace.records[i]["rows"]))
        if phase == "prefill":
            wanted.add(widest)
        elif phase == "all":
            wanted.update(indices)
        else:
            decode = [i for i in indices
                      if i != widest and int(trace.records[i]["rows"]) <= 1024]
            step = max(len(decode) // decode_per_layer, 1)
            wanted.update(decode[::step][:decode_per_layer])
    out = []
    for index, (record, logits) in enumerate(trace.launches()):
        if index not in wanted:
            continue
        values = np.ascontiguousarray(logits, dtype=np.float32)
        if values.shape[0] > max_rows:
            pick = np.linspace(0, values.shape[0] - 1, max_rows).astype(int)
            values = np.ascontiguousarray(values[pick])
        out.append((index, record, values))
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    ranks, gpn = args.ranks, args.gpus_per_node
    nodes = ranks // gpn
    rows_out: list[dict] = []

    print(
        f"\n=== pool statistics, {nodes} nodes x {gpn} GPUs = {ranks} ranks, "
        f"M={args.m_choices}, all layers ===\n"
    )
    header = (
        f"{'model':9}{'layers':8}{'t_fix':7}{'qualified':11}{'pool':7}"
        f"{'same-node':11}{'in-M':7}{'slots':7}{'achieved':10}{'oracle':9}"
        f"{'cut%':7}"
    )
    print(header)
    print("-" * len(header))

    for model in args.models:
        spec = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        launches = select_launches(trace, args.layers, args.max_rows,
                                    args.phase, args.decode_per_layer)
        top_k = int(launches[0][1]["top_k"])

        # Everything except the score gate itself is t_fix-invariant --
        # probabilities, the native baseline, the noise draw, the virtual
        # topology and the device uploads -- so build it once per launch
        # rather than once per (t_fix, launch).
        contexts: list[dict] = []
        for index, record, values in launches:
            experts = int(record["experts"])
            scoring = trace_scoring_func(record)
            probs = core.probabilities(values, scoring)
            native = native_topk_ids(probs, record, top_k).astype(np.int32)
            n = probs.shape[0]
            rng = np.random.default_rng(args.seed + index)
            noise = rng.random((n, experts), dtype=np.float32)
            expert_ranks = core.linear_expert_ranks(experts, ranks)
            sources = core.virtual_source_ranks(n, ranks, args.seed + index)
            rank_nodes = core.rank_node_ids(ranks, gpn)
            contexts.append(
                {
                    "scoring": scoring,
                    "probs": probs,
                    "native": native,
                    "n": n,
                    "c_param": max(top_k, min(spec.max_candidates, experts)),
                    "m_param": max(
                        top_k,
                        min(
                            args.m_choices,
                            max(top_k, min(spec.max_candidates, experts)),
                        ),
                    ),
                    "noise": noise,
                    "expert_ranks": expert_ranks,
                    "rank_nodes": rank_nodes,
                    "source_node": rank_nodes[sources],
                    "values_t": torch.from_numpy(values).to(device),
                    "noise_t": torch.from_numpy(noise).to(device),
                    "expert_ranks_t": torch.from_numpy(expert_ranks).to(device),
                    "sources_t": torch.from_numpy(sources).to(device),
                    "rank_nodes_t": torch.from_numpy(rank_nodes).to(device),
                }
            )

        for t_fix in T_FIX_SWEEP:
            acc = np.zeros(7)
            for ctx in contexts:
                probs = ctx["probs"]
                native = ctx["native"]
                n = ctx["n"]
                c_param = ctx["c_param"]
                m_param = ctx["m_param"]
                expert_ranks = ctx["expert_ranks"]
                rank_nodes = ctx["rank_nodes"]
                source_node = ctx["source_node"]

                # Score gate, exactly as the kernel applies it.
                threshold = probs.max(axis=1, keepdims=True) * np.float32(t_fix)
                mask = probs >= threshold
                np.put_along_axis(mask, native, True, axis=1)
                qualified = mask.sum(axis=1)

                # What survives the top-C extraction: the pool the selector sees.
                ordered = core.stable_topk(np.where(mask, probs, -np.inf), c_param)
                valid = np.take_along_axis(mask, ordered, axis=1)
                pool = valid.sum(axis=1)
                same_node = (
                    valid & (rank_nodes[expert_ranks[ordered]] == source_node[:, None])
                ).sum(axis=1)

                ids = run_laser_routing(
                    ctx["values_t"],
                    ctx["noise_t"],
                    top_k=top_k,
                    max_candidates=c_param,
                    m_choices=m_param,
                    t_fix=t_fix,
                    expert_ranks=ctx["expert_ranks_t"],
                    token_owner_ranks=ctx["sources_t"],
                    num_ranks=ranks,
                    rank_nodes=ctx["rank_nodes_t"],
                    tiers=core.HIER_TIERS,
                    minimize_fanout=True,
                    scoring_func=ctx["scoring"],
                )
                achieved = np.mean(
                    rank_nodes[expert_ranks[ids]] != source_node[:, None]
                )
                # The op picks top_k of the M subsample, so the reachable bound
                # is set by the same-node entries that survive that cut.
                subset = core.candidate_subset(
                    probs, ctx["noise"], top_k, c_param, m_param, t_fix
                )
                subset_local = (
                    (subset >= 0)
                    & (rank_nodes[expert_ranks[np.maximum(subset, 0)]]
                       == source_node[:, None])
                ).sum(axis=1)
                oracle = np.mean(np.maximum(0, top_k - subset_local)) / top_k

                acc += np.array([
                    qualified.mean() * n, pool.mean() * n, same_node.mean() * n,
                    subset_local.mean() * n,
                    float(achieved) * n, float(oracle) * n, n,
                ])

            a = acc / acc[6]
            rows_out.append({
                "model": model,
                "layers": len(launches),
                "t_fix": t_fix,
                "qualified": a[0],
                "pool": a[1],
                "same_node": a[2],
                "same_node_in_m": a[3],
                "top_k": top_k,
                "achieved_inter": a[4],
                "oracle_inter": a[5],
            })

        # top-k baseline for the cut column, from the same cached contexts.
        base_acc = np.zeros(2)
        for ctx in contexts:
            base_acc[0] += float(np.mean(
                ctx["rank_nodes"][ctx["expert_ranks"][ctx["native"]]]
                != ctx["source_node"][:, None]
            )) * ctx["n"]
            base_acc[1] += ctx["n"]
        topk_inter = base_acc[0] / base_acc[1]

        for row in rows_out:
            if row["model"] != model:
                continue
            row["topk_inter"] = topk_inter
            row["cut_pct"] = (topk_inter - row["achieved_inter"]) / topk_inter * 100
            print(
                f"{row['model']:9}{row['layers']:<8}{row['t_fix']:<7.2f}"
                f"{row['qualified']:<11.1f}{row['pool']:<7.1f}"
                f"{row['same_node']:<11.2f}{row['same_node_in_m']:<7.2f}"
                f"{row['top_k']:<7}"
                f"{row['achieved_inter']:<10.3f}{row['oracle_inter']:<9.3f}"
                f"{row['cut_pct']:<7.1f}"
            )
        print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "pool_stats.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
