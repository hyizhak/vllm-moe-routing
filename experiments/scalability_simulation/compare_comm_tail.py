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
from kernel_driver import run_laser_routing, trace_scoring_func  # noqa: E402
from simulate_from_scores import (  # noqa: E402
    DEFAULT_TRACES,
    MODEL_SPECS,
    ScoreTrace,
    native_topk_ids,
)
from simulate_topology_matrix import classify_phases  # noqa: E402

TOPOLOGIES = [(1, 4), (2, 8), (4, 16), (8, 32)]  # (nodes, ranks) at 4 GPUs/node

# Extra-seed replicates step the noise stream by a constant larger than any
# launch index, so no replicate ever reuses another launch's stream. Seed 0
# is exactly the published stream.
SEED_STRIDE = 100003


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--comm-t-fix", type=float, default=0.3)
    parser.add_argument("--tail-t-fix", type=float, default=0.02)
    parser.add_argument(
        "--layers",
        type=int,
        default=0,
        help="MoE layers to average over (0 = every layer, which is what the "
        "published CSVs use; the first-8 subset is biased by up to 2.4pp).",
    )
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument(
        "--phase",
        choices=("prefill", "decode", "both", "all"),
        default="prefill",
        help="Which launches to replay. prefill (default) is each layer's "
        "widest launch, as published; decode adds decode-classified steps; "
        "all replays every captured launch un-subsampled -- the served "
        "stream, row-weighted (pair with --rows 16384).",
    )
    parser.add_argument(
        "--decode-per-layer",
        type=int,
        default=2,
        help="Decode launches sampled per layer when --phase includes decode.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="Replicates of the C-to-M subsample noise. >1 appends a seed "
        "column and one row-set per seed; owner ranks stay fixed so the "
        "arms remain paired across replicates.",
    )
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "comm_tail_vs_comm"
    )
    return parser.parse_args()


def select_launches(
    trace: ScoreTrace, layers: int, phase: str, decode_per_layer: int
) -> list[tuple[int, str]]:
    """(launch index, phase) pairs to replay.

    prefill keeps each layer's widest launch (the published selection);
    decode samples decode-classified launches per layer, using the
    structure-based classifier shared with simulate_topology_matrix.
    """
    phases = classify_phases(trace)
    if phase == "all":
        # One bucket: the whole served stream, row-weighted by each launch's
        # true width (pair with --rows 16384 so nothing is subsampled).
        return [(i, "all") for i in range(len(trace.records))]
    by_layer: dict[str, list[int]] = {}
    for index, record in enumerate(trace.records):
        by_layer.setdefault(str(record["layer_name"]), []).append(index)
    names = list(by_layer)
    if layers:
        names = names[:layers]
    chosen: list[tuple[int, str]] = []
    for name in names:
        indices = by_layer[name]
        widest = max(indices, key=lambda i: int(trace.records[i]["rows"]))
        if phase in ("prefill", "both"):
            chosen.append((widest, "prefill"))
        if phase in ("decode", "both"):
            decode = [
                i for i in indices if i != widest and phases[i] == "decode"
            ]
            if decode and decode_per_layer > 0:
                step = max(len(decode) // decode_per_layer, 1)
                chosen.extend(
                    (i, "decode") for i in decode[::step][:decode_per_layer]
                )
    return sorted(chosen)


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    rows_out: list[dict] = []
    phases_in_use = (
        ("prefill", "decode") if args.phase == "both" else (args.phase,)
    )
    seeds_in_use = [args.seed + s * SEED_STRIDE for s in range(args.seeds)]

    for model in args.models:
        spec = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        wanted = select_launches(
            trace, args.layers, args.phase, args.decode_per_layer
        )
        phase_of = dict(wanted)
        # Everything the sweep loops reuse is computed once per launch:
        # logits (resampled), probabilities, the native baseline, and the
        # device-resident gating upload.
        launches: list[dict] = []
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in phase_of:
                continue
            scoring = trace_scoring_func(record)
            values = np.ascontiguousarray(logits, dtype=np.float32)
            if values.shape[0] > args.rows:
                pick = np.linspace(0, values.shape[0] - 1, args.rows).astype(int)
                values = np.ascontiguousarray(values[pick])
            top_k = int(record["top_k"])
            probs = core.probabilities(values, scoring)
            launches.append(
                {
                    "index": index,
                    "layer": str(record["layer_name"]),
                    "phase": phase_of[index],
                    "scoring": scoring,
                    "experts": int(record["experts"]),
                    "top_k": top_k,
                    "n": values.shape[0],
                    "values": values,
                    "probs": probs,
                    "native": native_topk_ids(probs, record, top_k).astype(
                        np.int32
                    ),
                }
            )

        if not launches:
            print(f"  {model}: no launches selected for --phase {args.phase}")
            continue

        top_k = launches[0]["top_k"]
        experts = launches[0]["experts"]
        scoring = launches[0]["scoring"]
        c_param = max(top_k, min(spec.max_candidates, experts))
        m_param = max(top_k, min(args.m_choices, c_param))
        freeze = min(max(int(round(0.75 * top_k)), 1), top_k - 1)
        arms = [("topk", None, 0), ("comm", args.comm_t_fix, 0),
                ("comm-tail", args.tail_t_fix, freeze)]

        for phase in phases_in_use:
            group = [b for b in launches if b["phase"] == phase]
            if not group:
                continue
            layer_count = len({b["layer"] for b in group})
            # Layers share (top_k, experts, scoring), and the op routes each
            # row independently, so a whole (topology, arm) sweep point is
            # ONE op call over the concatenated launches instead of one
            # synchronized call per layer.
            offsets = np.cumsum([0] + [b["n"] for b in group])
            big_values_t = torch.from_numpy(
                np.concatenate([b["values"] for b in group], axis=0)
            ).to(device)

            for seed in seeds_in_use:
                big_noise_t = torch.from_numpy(
                    np.concatenate(
                        [
                            np.random.default_rng(
                                seed + b["index"]
                            ).random((b["n"], experts), dtype=np.float32)
                            for b in group
                        ],
                        axis=0,
                    )
                ).to(device)

                for nodes, ranks in TOPOLOGIES:
                    expert_ranks = core.linear_expert_ranks(experts, ranks)
                    rank_nodes = core.rank_node_ids(ranks, ranks // nodes)
                    # Owner ranks stay on the base seed so replicates vary
                    # only the subsample noise and the arms stay paired.
                    per_launch_sources = [
                        core.virtual_source_ranks(
                            b["n"], ranks, args.seed + b["index"]
                        )
                        for b in group
                    ]
                    big_sources = np.concatenate(per_launch_sources)
                    expert_ranks_t = torch.from_numpy(expert_ranks).to(device)
                    rank_nodes_t = torch.from_numpy(rank_nodes).to(device)
                    big_sources_t = torch.from_numpy(big_sources).to(device)

                    for arm, t_fix, freeze_slots in arms:
                        if t_fix is None:
                            big_ids = None
                        else:
                            big_ids = run_laser_routing(
                                big_values_t,
                                big_noise_t,
                                top_k=top_k,
                                max_candidates=c_param,
                                m_choices=m_param,
                                t_fix=t_fix,
                                expert_ranks=expert_ranks_t,
                                token_owner_ranks=big_sources_t,
                                num_ranks=ranks,
                                # Node tiers: the multi-node default for
                                # both arms.
                                rank_nodes=rank_nodes_t,
                                tiers=core.HIER_TIERS,
                                minimize_fanout=True,
                                freeze_top_slots=freeze_slots,
                                locality_stratified_pool=bool(freeze_slots),
                                scoring_func=scoring,
                            )
                        acc = np.zeros(6)
                        for slot, b in enumerate(group):
                            probs = b["probs"]
                            native = b["native"]
                            sources = per_launch_sources[slot]
                            n = b["n"]
                            ids = (
                                native
                                if big_ids is None
                                else big_ids[offsets[slot] : offsets[slot + 1]]
                            )
                            dest = expert_ranks[ids]
                            dest_node = rank_nodes[dest]
                            source_node = rank_nodes[sources][:, None]
                            acc[0] += float(
                                np.mean(dest_node != source_node)
                            ) * n
                            acc[1] += float(
                                np.mean(core.unique_per_row(dest_node))
                            ) * n
                            acc[2] += float(
                                np.mean(dest != sources[:, None])
                            ) * n
                            acc[3] += float(
                                np.mean(
                                    np.take_along_axis(probs, ids, 1).sum(1)
                                    / np.take_along_axis(
                                        probs, native, 1
                                    ).sum(1)
                                )
                            ) * n
                            acc[4] += float(
                                np.mean(
                                    (ids[:, :, None] == native[:, None, :])
                                    .any(2)
                                    .sum(1)
                                    / top_k
                                )
                            ) * n
                            acc[5] += n
                        a = acc / acc[5]
                        row = {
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
                        if args.phase != "prefill":
                            row["phase"] = phase
                        if args.seeds > 1:
                            row["seed"] = seed
                        # Trailing provenance column: how many distinct MoE
                        # layers this average covers.
                        row["layers"] = layer_count
                        rows_out.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "comm_tail_vs_comm.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)

    index = {
        (
            r["model"],
            r["nodes"],
            r["arm"],
            r.get("phase", "prefill"),
            r.get("seed", args.seed),
        ): r
        for r in rows_out
    }
    for phase in phases_in_use:
        for seed in seeds_in_use:
            scope = ""
            if args.phase != "prefill":
                scope += f", phase={phase}"
            if args.seeds > 1:
                scope += f", seed={seed}"
            print(f"\n=== LASER comm-tail vs LASER comm, node-tiered cost, "
                  f"M={args.m_choices} (comm t_fix={args.comm_t_fix}, "
                  f"tail t_fix={args.tail_t_fix}{scope}) ===\n")
            header = (f"{'model':9}{'nodes':7}{'arm':11}{'inter-node':12}"
                      f"{'cut vs topk':13}{'node fanout':13}{'remote':9}"
                      f"{'mass':9}{'retain':8}")
            print(header)
            print("-" * len(header))
            for model in args.models:
                for nodes, _ in TOPOLOGIES:
                    base = index.get((model, nodes, "topk", phase, seed))
                    if base is None:
                        continue
                    for arm in ("topk", "comm", "comm-tail"):
                        r = index[(model, nodes, arm, phase, seed)]
                        cut = (
                            "-" if arm == "topk" or base["inter_node"] <= 0
                            else f"{(base['inter_node'] - r['inter_node']) / base['inter_node'] * 100:.1f}%"
                        )
                        print(f"{model:9}{nodes:<7}{arm:11}"
                              f"{r['inter_node']:<12.3f}{cut:<13}"
                              f"{r['node_fanout']:<13.2f}{r['remote']:<9.3f}"
                              f"{r['mass'] * 100:<9.2f}"
                              f"{r['retention'] * 100:<8.2f}")
                    print()


if __name__ == "__main__":
    main()
