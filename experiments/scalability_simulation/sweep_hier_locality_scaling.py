#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Does the hierarchical (node-tiered) comm-cost gain decline with scale?

The 4-GPU-per-node matrix confounds two variables: adding nodes at a fixed
GPUs-per-node both raises the node count *and* shrinks each node's share of the
experts. This sweep separates them by walking the full
(nodes x gpus_per_node) grid, plus a pool-width sweep at a fixed large
topology, so the driver of any decline is identifiable.

The quantity that should predict the gain is how many of a token's M candidates
land on its own node: `M * gpus_per_node / ranks`. If that is the driver, the
gain depends on node *size*, not node *count*.

All assignments come from the production CUDA op.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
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

NODE_COUNTS = (2, 4, 8)
GPUS_PER_NODE = (2, 4, 8, 16)
MAX_RANKS = 128  # the op rejects fan-out mode above 128 ranks
POOL_SWEEP_M = (8, 12, 16, 22, 26, 30)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "hier_locality_scaling"
    )
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--m-values", type=int, nargs="+", default=[16, 22])
    parser.add_argument(
        "--layers",
        type=int,
        default=0,
        help="MoE layers to average over (0 = every layer, the published "
        "basis; the first-8 subset is biased by up to 2.4pp).",
    )
    parser.add_argument("--max-rows", type=int, default=1024)
    parser.add_argument("--phase", choices=("prefill", "decode", "all"),
                        default="prefill",
                        help="prefill = each layer's widest launch (the "
                             "published selection); decode = strided decode "
                             "steps (rows <= 1024), the serving population.")
    parser.add_argument("--decode-per-layer", type=int, default=10)
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--pool-sweep-gpus-per-node",
        type=int,
        default=4,
        help="Topology used for the pool-width sweep, at 8 nodes.",
    )
    return parser.parse_args()


def prefill_launches(trace: ScoreTrace, layers: int,
                     phase: str = "prefill",
                     decode_per_layer: int = 10) -> list[int]:
    """Launch set per MoE layer: the widest (prefill), or strided decode steps."""
    by_layer: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(trace.records):
        by_layer[str(record["layer_name"])].append(index)
    names = list(by_layer)
    if layers:
        names = names[:layers]
    chosen: list[int] = []
    for name in names:
        indices = by_layer[name]
        rows = [int(trace.records[i]["rows"]) for i in indices]
        widest = indices[int(np.argmax(rows))]
        if phase == "prefill":
            chosen.append(widest)
        elif phase == "all":
            chosen.extend(indices)
        else:
            decode = [i for i in indices
                      if i != widest and int(trace.records[i]["rows"]) <= 1024]
            step = max(len(decode) // decode_per_layer, 1)
            chosen.extend(decode[::step][:decode_per_layer])
    return sorted(chosen)


def inter_node_fraction(
    ids: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    rank_nodes: np.ndarray,
) -> tuple[float, float]:
    dest_node = rank_nodes[expert_ranks[ids]]
    source_node = rank_nodes[sources][:, None]
    crossing = dest_node != source_node
    ordered = np.sort(dest_node, axis=1)
    node_fanout = 1 + (ordered[:, 1:] != ordered[:, :-1]).sum(axis=1)
    return float(np.mean(crossing)), float(np.mean(node_fanout))


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("The production routing op needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    rows_out: list[dict] = []

    for model in args.models:
        base = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        launches = prefill_launches(trace, args.layers, args.phase,
                                     args.decode_per_layer)

        # (m_choices, nodes, gpus_per_node) -> accumulated counts
        totals: dict[tuple, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in launches:
                continue
            top_k = int(record["top_k"])
            experts = int(record["experts"])
            scoring = trace_scoring_func(record)
            values = np.ascontiguousarray(logits, dtype=np.float32)
            if values.shape[0] > args.max_rows:
                pick = np.linspace(0, values.shape[0] - 1, args.max_rows).astype(int)
                values = np.ascontiguousarray(values[pick])
            rows = values.shape[0]
            probs = core.probabilities(values, scoring)
            native = native_topk_ids(probs, record, top_k).astype(np.int32)
            native_mass = np.take_along_axis(probs, native, axis=1).sum(axis=1)
            rng = np.random.default_rng(args.seed + index)
            noise = rng.random((rows, experts), dtype=np.float32)
            gating_t = torch.from_numpy(values).to(device)
            noise_t = torch.from_numpy(noise).to(device)
            c_param = max(top_k, min(base.max_candidates, experts))

            grid = [
                (m, n, g)
                for m in args.m_values
                for n in NODE_COUNTS
                for g in GPUS_PER_NODE
                if n * g <= min(MAX_RANKS, experts)
            ]
            grid += [
                (m, 8, args.pool_sweep_gpus_per_node)
                for m in POOL_SWEEP_M
                if m not in args.m_values
                and 8 * args.pool_sweep_gpus_per_node <= min(MAX_RANKS, experts)
            ]
            # Two requested m values that clamp to the same m_param would run
            # the identical kernel config twice and double-count its tokens.
            seen_cells: set[tuple[int, int, int]] = set()
            deduped = []
            for m_choices, nodes, gpus_per_node in grid:
                cell = (
                    max(top_k, min(m_choices, c_param)), nodes, gpus_per_node
                )
                if cell in seen_cells:
                    continue
                seen_cells.add(cell)
                deduped.append((m_choices, nodes, gpus_per_node))
            grid = deduped

            # Topology tensors depend only on (ranks, gpus_per_node) and the
            # top-k arm's stats only on those too, so cache both across the
            # grid instead of rebuilding and re-scoring them per cell.
            rank_cache: dict[int, tuple] = {}
            node_cache: dict[tuple[int, int], tuple] = {}
            for m_choices, nodes, gpus_per_node in grid:
                ranks = nodes * gpus_per_node
                m_param = max(top_k, min(m_choices, c_param))
                if ranks not in rank_cache:
                    expert_ranks = core.linear_expert_ranks(experts, ranks)
                    sources = core.virtual_source_ranks(
                        rows, ranks, args.seed + index
                    )
                    rank_cache[ranks] = (
                        expert_ranks,
                        sources,
                        torch.from_numpy(expert_ranks).to(device),
                        torch.from_numpy(sources).to(device),
                    )
                expert_ranks, sources, expert_ranks_t, sources_t = rank_cache[
                    ranks
                ]
                if (ranks, gpus_per_node) not in node_cache:
                    rank_nodes = core.rank_node_ids(ranks, gpus_per_node)
                    node_cache[(ranks, gpus_per_node)] = (
                        rank_nodes,
                        torch.from_numpy(rank_nodes).to(device),
                        inter_node_fraction(
                            native, sources, expert_ranks, rank_nodes
                        ),
                    )
                rank_nodes, rank_nodes_t, topk_stats = node_cache[
                    (ranks, gpus_per_node)
                ]

                arms = {}
                for arm, tiers, node_arg in (
                    ("comm-flat", core.FLAT_TIERS, None),
                    ("comm-hier", core.HIER_TIERS, rank_nodes_t),
                ):
                    arms[arm] = run_laser_routing(
                        gating_t,
                        noise_t,
                        top_k=top_k,
                        max_candidates=c_param,
                        m_choices=m_param,
                        t_fix=args.t_fix,
                        expert_ranks=expert_ranks_t,
                        token_owner_ranks=sources_t,
                        num_ranks=ranks,
                        rank_nodes=node_arg,
                        tiers=tiers,
                        minimize_fanout=True,
                        scoring_func=scoring,
                    )
                bucket = totals[(m_param, nodes, gpus_per_node)]
                bucket["tokens"] += rows
                bucket["topk_inter"] += topk_stats[0] * rows
                bucket["topk_nodefanout"] += topk_stats[1] * rows
                # topk mass is mean(native_mass / native_mass) == 1 exactly.
                bucket["topk_mass"] += 1.0 * rows
                for arm, ids in arms.items():
                    crossing, node_fanout = inter_node_fraction(
                        ids, sources, expert_ranks, rank_nodes
                    )
                    bucket[f"{arm}_inter"] += crossing * rows
                    bucket[f"{arm}_nodefanout"] += node_fanout * rows
                    mass = np.take_along_axis(probs, ids, axis=1).sum(axis=1)
                    bucket[f"{arm}_mass"] += float(np.mean(mass / native_mass)) * rows
            print(f"  {model} launch {index} ({rows} rows)", flush=True)

        for (m_param, nodes, gpus_per_node), bucket in sorted(totals.items()):
            weight = bucket["tokens"]
            ranks = nodes * gpus_per_node
            record = {
                "model": model,
                "m_choices": m_param,
                "nodes": nodes,
                "gpus_per_node": gpus_per_node,
                "ranks": ranks,
                "experts": MODEL_SPECS[model].experts,
                "node_expert_share": gpus_per_node / ranks,
                "expected_same_node_pool": m_param * gpus_per_node / ranks,
                "tokens": int(weight),
            }
            for arm in ("topk", "comm-flat", "comm-hier"):
                record[f"{arm}_inter_node"] = bucket[f"{arm}_inter"] / weight
                record[f"{arm}_node_fanout"] = bucket[f"{arm}_nodefanout"] / weight
                record[f"{arm}_mass"] = bucket[f"{arm}_mass"] / weight
            baseline = record["topk_inter_node"]
            for arm in ("comm-flat", "comm-hier"):
                record[f"{arm}_inter_node_cut_pct"] = (
                    (baseline - record[f"{arm}_inter_node"]) / baseline * 100
                    if baseline > 0
                    else float("nan")
                )
                record[f"{arm}_inter_node_abs"] = baseline - record[f"{arm}_inter_node"]
            rows_out.append(record)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows_out[0])
    with (args.out_dir / "hier_scaling.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    report(rows_out, args)
    print(f"\nWrote {len(rows_out)} rows to {args.out_dir}")


def report(rows_out: list[dict], args: argparse.Namespace) -> None:
    for model in sorted({r["model"] for r in rows_out}):
        for m_choices in args.m_values:
            subset = [
                r
                for r in rows_out
                if r["model"] == model and r["m_choices"] == m_choices
            ]
            if not subset:
                continue
            print(f"\n=== {model}, M={m_choices}: inter-node cut (hier) ===")
            print("rows = nodes, cols = GPUs per node\n")
            gpns = sorted({r["gpus_per_node"] for r in subset})
            header = f"{'nodes':7}" + "".join(f"{g:>12}" for g in gpns)
            print(header)
            for nodes in sorted({r["nodes"] for r in subset}):
                cells = []
                for gpn in gpns:
                    match = [
                        r
                        for r in subset
                        if r["nodes"] == nodes and r["gpus_per_node"] == gpn
                    ]
                    cells.append(
                        f"{match[0]['comm-hier_inter_node_cut_pct']:>11.1f}%"
                        if match
                        else f"{'—':>12}"
                    )
                print(f"{nodes:<7}" + "".join(cells))


if __name__ == "__main__":
    main()
