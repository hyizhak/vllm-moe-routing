#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""When does each LASER variant have anything to work with?

Four axes behind one harness, because they share the trace loader, the arm
construction and the metric set. All assignments come from the production CUDA
op with the rank count supplied as data, so an N-rank decision is exact.

  --axis rows      Tokens per SOURCE rank, at fixed rank count. Post-balancing
                   is rank-local: each EP rank flattens only its own
                   contribution to every destination rank, against a cap of
                   ceil(factor * tokens_per_rank * top_k / ranks). When that
                   cap is 1 a rank has nothing to shed, while the global
                   imbalance -- which comes from different source ranks
                   AGREEING on popular experts -- is invisible to it. Reported
                   beside the measurement: the imbalance a purely multinomial
                   draw from the same whole-launch expert popularity would
                   produce at that width, and the width-independent asymptote
                   that popularity implies, so sampling noise and structure are
                   separated rather than asserted.

  --axis arms      The combined arms (comm + post-balance) against each single
                   arm. comm removes traffic volume and post-balance removes
                   rank skew, and writeup/load_vs_comm's byte attribution finds
                   those two components nearly disjoint -- but nothing had ever
                   checked whether the POLICIES compose. Sweep --capacity-factor
                   to trace the trade: post-balancing sheds into the token's
                   pool with no comm term, so it un-does locality directly.

  --axis ranks     Rank count at fixed width. As num_experts/ranks approaches 1
                   a rank owns one expert, so post-balance has nowhere to shed
                   and locality has nothing to choose.

  --axis placement Expert placement policy. Linear placement is what every
                   published LASER number assumes and is also what creates the
                   baseline imbalance, so a popularity-aware placer is the
                   competing intervention, not a detail.

Anchors, checked by --verify-anchors: comm and comm-tail at 32 ranks must
reproduce the inter-node fractions in writeup/comm_tail/topology_scaling.csv.
Arms carrying post-balance are driven once per source rank (as in serving) and
arms without it in a single call; with the dynamic load term off, routing is
independent per token, so the single call equals per-rank driving and the
paired comparison is not confounded by the driving path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from simulate_topology_matrix import metrics_for  # noqa: E402

GPUS_PER_NODE = 4

# freeze depth is a FRACTION of top_k, never a count: 4 guards 4 of deepseek's
# 6 slots but only 4 of qwen's 8, and the count formulation fails qwen's
# accuracy bar at -0.049 where the fraction passes at -0.013.
FREEZE_FRACTION = 0.75

# kind: how the arm is driven through the op.
#   native -> the model's own top-k, no op call
#   comm   -> comm-aware first stage (locality on, node tiers on multi-node)
#   pb     -> plain top-k first stage, then the hard rank rebalance
# post_balance runs the rank-local rebalance stage on top of whatever the first
# stage produced.
ARM_SPECS: dict[str, dict] = {
    "topk": {"kind": "native"},
    "comm": {"kind": "comm", "t_fix": 0.3, "freeze": False, "post_balance": False},
    "comm-tail": {
        "kind": "comm", "t_fix": 0.02, "freeze": True, "post_balance": False
    },
    "pb-only": {"kind": "pb", "t_fix": 0.3, "post_balance": True},
    # Same plain-top-k first stage as pb-only, but the move pool is widened by
    # the loosened threshold. Tests whether the load arm's ceiling is its pool
    # width. There is no freeze counterpart: laserPostBalancePlace takes no
    # freeze_top_slots, so the balancer may move the strongest slot too.
    "pb-mid": {"kind": "pb", "t_fix": 0.05, "post_balance": True},
    "pb-wide": {"kind": "pb", "t_fix": 0.02, "post_balance": True},
    "comm+pb": {"kind": "comm", "t_fix": 0.3, "freeze": False, "post_balance": True},
    "comm-tail+pb": {
        "kind": "comm", "t_fix": 0.02, "freeze": True, "post_balance": True
    },
}

AXIS_ARMS = {
    "rows": ("topk", "pb-only"),
    "arms": ("topk", "comm", "comm-tail", "pb-only", "comm+pb", "comm-tail+pb"),
    "ranks": ("topk", "pb-only", "comm-tail"),
    "placement": ("topk", "pb-only", "pb-mid", "comm-tail"),
}

PLACEMENTS = ("linear", "balanced", "random")


def expert_placement(
    kind: str, popularity: np.ndarray, num_ranks: int, seed: int
) -> np.ndarray:
    """Expert -> owner rank. Every placement gives each rank the same count.

    ``linear``   one linear owner per expert, what every published number
                 assumes and what creates the baseline imbalance.
    ``balanced`` popularity-descending greedy onto the least-loaded rank with
                 room -- what a popularity-aware placer (EPLB without
                 replication) approximates. LASER cannot express replicas, so
                 this is the strongest placement it can be compared against.
    ``random``   a shuffled control, to show ``balanced`` is doing more than
                 breaking the id ordering.
    """
    experts = popularity.size
    if kind == "linear":
        return core.linear_expert_ranks(experts, num_ranks)
    if kind == "random":
        order = np.random.default_rng(seed).permutation(experts)
    elif kind == "balanced":
        order = np.argsort(-popularity, kind="stable")
    else:
        raise ValueError(f"Unknown placement {kind!r}")
    cap = -(-experts // num_ranks)
    loads = np.zeros(num_ranks, dtype=np.float64)
    counts = np.zeros(num_ranks, dtype=np.int64)
    owner = np.empty(experts, dtype=np.int32)
    for expert in order:
        room = np.flatnonzero(counts < cap)
        rank = int(room[np.argmin(loads[room])])
        owner[expert] = rank
        loads[rank] += popularity[expert]
        counts[rank] += 1
    return owner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--axis", choices=sorted(AXIS_ARMS), required=True)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Override the axis default arm set.")
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument("--capacity-factor", type=float, nargs="+", default=[1.0],
                        help="Post-balance capacity, as a multiple of the mean "
                             "per-rank load. Several values sweep it; on a comm "
                             "base this is the knob that trades the traffic cut "
                             "against the rank-skew cut.")
    parser.add_argument("--layers", type=int, default=99,
                        help="MoE layers to average over (99 = all).")
    parser.add_argument("--tokens-per-rank", type=int, nargs="+",
                        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
                        help="--axis rows: the swept width, per SOURCE rank.")
    parser.add_argument("--rows", type=int, default=1024,
                        help="Rows per launch for the arms/ranks axes.")
    parser.add_argument("--ranks", type=int, nargs="+", default=None,
                        help="Rank counts. Default depends on the axis.")
    parser.add_argument("--gpus-per-node", type=int, default=GPUS_PER_NODE,
                        help="Node size. The inter-node traffic cut is known to "
                             "be invariant to this (comm_tail_report Table 3); "
                             "rank imbalance is not, since it tracks total rank "
                             "count. Vary it to separate the two.")
    parser.add_argument("--placements", nargs="+", default=None,
                        choices=PLACEMENTS,
                        help="Expert placement policies. Default: linear "
                             "everywhere except --axis placement.")
    parser.add_argument("--null-draws", type=int, default=256,
                        help="Monte-Carlo draws for the multinomial null.")
    parser.add_argument("--sources", choices=("roundrobin", "contiguous"),
                        default="roundrobin",
                        help="Token->owner-rank assignment. roundrobin is "
                             "what every published number assumes; contiguous "
                             "hands each rank a block of consecutive tokens, "
                             "keeping the within-rank correlation rank-local "
                             "post-balancing feeds on.")
    parser.add_argument("--launch-set",
                        choices=("widest", "decode", "decode-steps"),
                        default="widest",
                        help="Which captured launches feed each layer's row "
                             "pool. widest = the layer's widest (prefill) "
                             "launch, what every published number uses. "
                             "decode = every launch at or under "
                             "DECODE_MAX_ROWS rows, pooled: the continuous-"
                             "batching decode steps, the row population the "
                             "serving Iagg figures measure. decode-steps = "
                             "the same launches routed one step at a time.")
    parser.add_argument("--step-stride", type=int, default=1,
                        help="decode-steps only: route every Nth decode step "
                             "per layer. Post-balance arms cost one op call "
                             "per source rank per step, so wide-rank axes "
                             "need a stride; the per-step Iagg distribution "
                             "is tight in steady decode, so a subsampled p50 "
                             "tracks the full one closely.")
    parser.add_argument("--physical-sources", type=int, default=None,
                        help="Drive post-balance arms once per physical "
                             "launch: the width splits into this many "
                             "contiguous chunks (the serving DP degree), so "
                             "capacity is that launch's, charged against the "
                             "full rank count (VLLM_LASER_PB_VIRTUAL_RANKS). "
                             "Token owners still come from --sources over "
                             "the full rank count -- the virtual partition "
                             "serving computes locality against. Unset = one "
                             "launch per owner rank, the deployment shape.")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--verify-anchors", action="store_true",
                        help="Check reproducible cells against published numbers.")
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def default_ranks(axis: str) -> list[int]:
    if axis == "rows":
        return [8, 32]
    if axis == "ranks":
        return [4, 8, 16, 32, 64]
    return [8, 32]


DECODE_MAX_ROWS = 1024


def launch_groups(
    trace: ScoreTrace, layers: int, launch_set: str, stride: int = 1
) -> list[list[int]]:
    """Per-layer launch-index groups, each pooled into one row population.

    ``widest`` is the layer's single widest launch -- the (chunked-)prefill
    pass every published number replays. ``decode`` is every launch of
    DECODE_MAX_ROWS rows or fewer, pooled per layer -- the continuous-batching
    decode steps, the row population the serving Iagg figures are measured on.
    ``decode-steps`` keeps each of those launches as its own group, so every
    decode step is routed against its own synchronized token population --
    the serving computation itself, aggregated by mean instead of p50.
    The cutoff only has to separate decode widths (bounded by the serving
    batch, a few hundred) from prefill chunks (thousands of rows).
    """
    by_layer: dict[str, list[int]] = {}
    for index, record in enumerate(trace.records):
        by_layer.setdefault(str(record["layer_name"]), []).append(index)
    groups: list[list[int]] = []
    for indices in list(by_layer.values())[:layers]:
        if launch_set == "widest":
            groups.append(
                [max(indices, key=lambda i: int(trace.records[i]["rows"]))]
            )
        else:
            decode = [
                i for i in indices
                if int(trace.records[i]["rows"]) <= DECODE_MAX_ROWS
            ]
            if launch_set == "decode-steps":
                groups.extend([i] for i in decode[::stride])
            elif decode:
                groups.append(decode)
    return groups


def null_imbalance(
    rank_probs: np.ndarray, assignments: int, draws: int, seed: int
) -> float:
    """E[max rank load / mean] when `assignments` land iid on the same ranks.

    The null keeps the measured expert popularity (aggregated to ranks) and
    removes only the per-token structure, so the gap between this and the
    measured imbalance is what routing correlation adds on top of sampling.
    """
    if assignments <= 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(assignments, rank_probs, size=draws)
    mean = assignments / rank_probs.size
    return float(np.mean(counts.max(axis=1) / mean))


def route_arm(
    spec: dict,
    *,
    values: np.ndarray,
    noise: np.ndarray,
    native: np.ndarray,
    sources: np.ndarray,
    pb_chunks: np.ndarray | None = None,
    expert_ranks_t: torch.Tensor,
    nodes_t: torch.Tensor | None,
    tiers: tuple[float, float, float],
    top_k: int,
    c_param: int,
    m_param: int,
    freeze: int,
    num_ranks: int,
    capacity_factor: float,
    device: torch.device,
    scoring: str = "softmax",
) -> np.ndarray:
    """Assignments for one arm.

    Post-balancing is rank-local in serving -- it runs once per EP rank over
    that rank's own tokens, so its capacity is computed from that rank's own
    launch. Arms carrying it are therefore driven per launch: by ``pb_chunks``
    when given (the serving shape, where a fixed physical DP degree launches
    the op while owners span the whole virtual partition), else by owner rank
    (the deployment shape, one launch per EP rank). Arms without it are routed
    in a single call: with the dynamic load term off, routing is independent
    per token, so the two paths agree exactly.
    """
    if spec["kind"] == "native":
        return native

    post_balance = bool(spec["post_balance"])
    if spec["kind"] == "pb":
        # Plain top-k first stage: a pool of exactly top_k leaves the baseline
        # assignment untouched, then post-balance moves within the LASER pool.
        first_stage = {"max_candidates": top_k, "m_choices": top_k,
                       "minimize_fanout": False, "rank_nodes": None,
                       "freeze_top_slots": 0, "locality_stratified_pool": False}
        # pb-only keeps the configured m_choices for its move pool.
        pb_pool = (c_param, m_param)
    else:
        first_stage = {"max_candidates": c_param, "m_choices": m_param,
                       "minimize_fanout": True, "rank_nodes": nodes_t,
                       "freeze_top_slots": freeze,
                       "locality_stratified_pool": bool(freeze)}
        # On a comm base the serving path widens the post-balance move pool to
        # max_candidates for both bounds (layer.py: _laser_post_balance_*).
        pb_pool = (c_param, c_param)

    common = dict(
        top_k=top_k,
        t_fix=spec["t_fix"],
        expert_ranks=expert_ranks_t,
        num_ranks=num_ranks,
        tiers=tiers,
        post_balance=post_balance,
        pb_max_candidates=pb_pool[0] if post_balance else 0,
        pb_m_choices=pb_pool[1] if post_balance else 0,
        capacity_factor=capacity_factor,
        **first_stage,
    )

    if not post_balance:
        return run_laser_routing(
            torch.from_numpy(values).to(device),
            torch.from_numpy(noise).to(device),
            token_owner_ranks=torch.from_numpy(sources).to(device),
            scoring_func=scoring,
            **common,
        )

    ids = np.empty_like(native)
    chunks = sources if pb_chunks is None else pb_chunks
    for chunk in range(int(chunks.max()) + 1):
        mask = chunks == chunk
        if not mask.any():
            continue
        ids[mask] = run_laser_routing(
            torch.from_numpy(np.ascontiguousarray(values[mask])).to(device),
            torch.from_numpy(np.ascontiguousarray(noise[mask])).to(device),
            token_owner_ranks=torch.from_numpy(
                np.ascontiguousarray(sources[mask])
            ).to(device),
            scoring_func=scoring,
            **common,
        )
    return ids


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("The production routing op needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    arms = tuple(args.arms) if args.arms else AXIS_ARMS[args.axis]
    unknown = set(arms) - set(ARM_SPECS)
    if unknown:
        raise SystemExit(f"Unknown arms: {sorted(unknown)}")
    rank_counts = args.ranks or default_ranks(args.axis)
    args.placements = args.placements or (
        list(PLACEMENTS) if args.axis == "placement" else ["linear"]
    )
    out_dir = args.out_dir or HERE / "results" / f"applicability_{args.axis}"

    samples: list[dict] = []
    for model in args.models:
        base = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        groups = launch_groups(
            trace, args.layers, args.launch_set, args.step_stride
        )
        group_of = {i: g for g, members in enumerate(groups) for i in members}
        parts: dict[int, list[tuple[dict, np.ndarray]]] = {}
        for index, (record, logits) in enumerate(trace.launches()):
            group = group_of.get(index)
            if group is not None:
                parts.setdefault(group, []).append((record, logits))
        loaded: list[tuple[int, dict, np.ndarray, np.ndarray, str]] = []
        for group in sorted(parts):
            record = parts[group][0][0]
            arrays = [
                np.ascontiguousarray(logits, dtype=np.float32)
                for _, logits in parts[group]
            ]
            values = arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
            # Seeded like the single-launch path: by the group's first launch
            # index, which for widest IS the old per-launch index.
            index = min(groups[group])
            scoring = trace_scoring_func(record)
            # Expert popularity over the WHOLE row pool, so the structural
            # imbalance below is the width-independent asymptote rather than a
            # restatement of whatever the subsample happened to draw.
            full_probs = core.probabilities(values, scoring)
            full_native = native_topk_ids(full_probs, record, int(record["top_k"]))
            popularity = np.bincount(
                full_native.reshape(-1), minlength=int(record["experts"])
            ).astype(np.float64)
            loaded.append((index, record, values, popularity, scoring))
        top_k = int(loaded[0][1]["top_k"])
        freeze = min(max(int(round(FREEZE_FRACTION * top_k)), 1), top_k - 1)

        for num_ranks in rank_counts:
            gpus_per_node = min(args.gpus_per_node, num_ranks)
            nodes = core.rank_node_ids(num_ranks, gpus_per_node)
            multi_node = int(nodes.max()) > 0
            tiers = core.HIER_TIERS if multi_node else core.FLAT_TIERS
            nodes_t = torch.from_numpy(nodes).to(device) if multi_node else None

            if args.axis == "rows":
                widths = [t * num_ranks for t in args.tokens_per_rank]
            else:
                widths = [args.rows]

            # Only the post-balancing arms read the capacity factor, so the
            # others are routed once and reported against every factor.
            jobs: list[tuple[str, float | None, str]] = []
            for arm in arms:
                factors = (
                    args.capacity_factor
                    if ARM_SPECS[arm].get("post_balance") else [None]
                )
                jobs.extend(
                    (arm, f, p) for p in args.placements for f in factors
                )

            for width in widths:
                # Accumulators are token-weighted so a layer with a wider
                # launch does not count more than once per token.
                acc: dict[tuple[str, float | None, str], dict[str, float]] = {
                    job: {} for job in jobs
                }
                # decode-steps only: per-step rank imbalance, layer-averaged
                # the way the serving sidecar loader does it, so the p50 the
                # serving figures plot can be reproduced exactly (the mean
                # keeps feeding the main columns).
                step_iagg: dict[tuple[str, float | None, str],
                                dict[int, list[float]]] = {
                    job: {} for job in jobs
                }
                layer_steps: dict[str, int] = {}
                weight = 0.0
                null_acc: dict[str, float] = dict.fromkeys(args.placements, 0.0)
                structural_acc: dict[str, float] = dict.fromkeys(
                    args.placements, 0.0
                )
                gini_acc = 0.0
                skipped = False

                for index, record, values, popularity, scoring in loaded:
                    if width > values.shape[0]:
                        if args.launch_set == "decode-steps":
                            continue  # prefill-ramp straggler, others count
                        skipped = True
                        break
                    experts = int(record["experts"])
                    pick = np.linspace(0, values.shape[0] - 1, width).astype(int)
                    rows = np.ascontiguousarray(values[pick])
                    probs = core.probabilities(rows, scoring)
                    native = native_topk_ids(probs, record, top_k).astype(np.int32)
                    rng = np.random.default_rng(args.seed + index)
                    noise = rng.random((width, experts), dtype=np.float32)
                    sources = core.virtual_source_ranks(
                        width, num_ranks, args.seed + index, args.sources
                    )
                    pb_chunks = (
                        (np.arange(width, dtype=np.int64)
                         * args.physical_sources // width).astype(np.int32)
                        if args.physical_sources else None
                    )
                    ordinal = layer_steps.get(str(record["layer_name"]), 0)
                    layer_steps[str(record["layer_name"])] = ordinal + 1
                    ordered = np.sort(popularity)
                    n = ordered.size
                    gini_acc += float(
                        (2 * np.arange(1, n + 1) - n - 1).dot(ordered)
                        / (n * ordered.sum())
                    ) * width

                    placements: dict[str, np.ndarray] = {}
                    placements_t: dict[str, torch.Tensor] = {}
                    for kind in args.placements:
                        owner = expert_placement(
                            kind, popularity, num_ranks, args.seed + index
                        )
                        placements[kind] = owner
                        placements_t[kind] = torch.from_numpy(owner).to(device)
                        # Whole-launch expert popularity folded to ranks: the
                        # width-independent structural imbalance, and the rank
                        # weights for a purely multinomial draw at this width.
                        rank_pop = np.bincount(
                            owner, weights=popularity, minlength=num_ranks
                        )
                        rank_probs = rank_pop / rank_pop.sum()
                        null_acc[kind] += null_imbalance(
                            rank_probs, native.size, args.null_draws,
                            args.seed + index,
                        ) * width
                        structural_acc[kind] += (
                            float(rank_probs.max() * num_ranks) * width
                        )

                    for arm, factor, placement in jobs:
                        expert_ranks = placements[placement]
                        expert_ranks_t = placements_t[placement]
                        ids = route_arm(
                            ARM_SPECS[arm],
                            values=rows,
                            noise=noise,
                            native=native,
                            sources=sources,
                            pb_chunks=pb_chunks,
                            expert_ranks_t=expert_ranks_t,
                            nodes_t=nodes_t,
                            tiers=tiers,
                            top_k=top_k,
                            c_param=max(top_k, min(base.max_candidates, experts)),
                            m_param=max(
                                top_k,
                                min(args.m_choices,
                                    max(top_k, min(base.max_candidates, experts))),
                            ),
                            freeze=freeze if ARM_SPECS[arm].get("freeze") else 0,
                            num_ranks=num_ranks,
                            capacity_factor=factor if factor is not None else 1.0,
                            device=device,
                            scoring=scoring,
                        )
                        metrics = metrics_for(
                            ids, probs, native, sources, expert_ranks,
                            num_ranks, nodes, multi_node,
                        )
                        for key, value in metrics.items():
                            acc[arm, factor, placement][key] = (
                                acc[arm, factor, placement].get(key, 0.0)
                                + value * width
                            )
                        if args.launch_set == "decode-steps":
                            step_iagg[arm, factor, placement].setdefault(
                                ordinal, []
                            ).append(metrics["rank_imbalance"])
                    weight += width

                if skipped or weight <= 0:
                    print(f"  skip {model} ranks={num_ranks} width={width} "
                          f"(exceeds captured launch width)", flush=True)
                    continue

                tokens_per_rank = width / num_ranks
                per_rank_mean = tokens_per_rank * top_k / num_ranks
                for arm, factor, placement in jobs:
                    samples.append({
                        "model": model,
                        "experts": base.experts,
                        "top_k": top_k,
                        "ranks": num_ranks,
                        "nodes": num_ranks // gpus_per_node,
                        "experts_per_rank": base.experts / num_ranks,
                        "tokens": width,
                        "tokens_per_rank": tokens_per_rank,
                        # The cap post-balance enforces inside ONE source
                        # rank's launch. At 1 a rank has nothing to shed.
                        # Launch width is per PHYSICAL source, which only
                        # differs from tokens_per_rank under --physical-sources.
                        "local_cap": core.post_balance_capacity(
                            int(round(
                                width / (args.physical_sources or num_ranks)
                            )) * top_k,
                            num_ranks,
                            factor if factor is not None else 1.0,
                        ),
                        "per_rank_mean_load": per_rank_mean,
                        "arm": arm,
                        "capacity_factor": "" if factor is None else factor,
                        "placement": placement,
                        "popularity_gini": gini_acc / weight,
                        "imbalance_structural": structural_acc[placement] / weight,
                        "imbalance_null": null_acc[placement] / weight,
                        **{
                            k: v / weight
                            for k, v in acc[arm, factor, placement].items()
                        },
                        **({
                            "rank_imbalance_p50": float(np.median([
                                float(np.mean(vals))
                                for vals in step_iagg[
                                    arm, factor, placement
                                ].values()
                            ])),
                        } if step_iagg[arm, factor, placement] else {}),
                    })
                print(f"  {model} ranks={num_ranks:>3} width={width:>6} "
                      f"({tokens_per_rank:.0f} tok/rank) done", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in samples:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with (out_dir / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(samples)
    (out_dir / "metadata.json").write_text(
        json.dumps({
            "kind": f"applicability_{args.axis}",
            "axis": args.axis,
            "launch_set": args.launch_set,
            "step_stride": args.step_stride,
            "arms": list(arms),
            "models": args.models,
            "ranks": rank_counts,
            "gpus_per_node": args.gpus_per_node,
            "m_choices": args.m_choices,
            "capacity_factor": args.capacity_factor,
            "placements": args.placements,
            "layers": args.layers,
            "freeze_fraction": FREEZE_FRACTION,
            "t_fix": {a: ARM_SPECS[a].get("t_fix") for a in arms},
            "epsilon_high": 1.0,
            "expert_placement": args.placements,
            "token_owner_assignment": f"{args.sources} over EP ranks",
            "assignment_source": "torch.ops._moe_C.laser_routing",
            "seed": args.seed,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    report(args, samples, arms, out_dir)
    if args.verify_anchors:
        if args.sources == "roundrobin":
            verify_anchors(samples)
        else:
            print("\nanchor check skipped: the published anchors assume "
                  "round-robin token owners")
    print(f"\nWrote {len(samples):,} rows to {out_dir}")


def rel_pct(base_value: float, value: float, *, excess: bool = False) -> str:
    """Relative reduction as a display string, "-" where it is undefined.

    ``excess=True`` measures against the removable part of an imbalance
    (``I - 1``) rather than against the whole quantity, which is how the report
    states the post-balance figures.
    """
    denominator = base_value - 1.0 if excess else base_value
    if denominator <= 1e-9:
        return "-"
    return f"{(base_value - value) / denominator * 100:.1f}%"


def report(
    args: argparse.Namespace, samples: list[dict], arms: tuple[str, ...],
    out_dir: Path,
) -> None:
    index = {
        (r["model"], r["ranks"], r["tokens"], r["arm"], r["capacity_factor"],
         r["placement"]): r
        for r in samples
    }
    cells = sorted({(r["model"], r["ranks"], r["tokens"]) for r in samples},
                   key=lambda c: (c[0], c[1], c[2]))
    # (arm, factor) pairs in the order the arms were requested.
    pairs: list[tuple[str, object]] = []
    for arm in arms:
        for row in samples:
            key = (arm, row["capacity_factor"])
            if row["arm"] == arm and key not in pairs:
                pairs.append(key)
    first_factor = next((f for a, f in pairs if a == "pb-only"), "")
    first_placement = args.placements[0]

    def get(model, ranks, tokens, arm, factor=None, placement=None):
        if factor is None:
            factor = first_factor if ARM_SPECS[arm].get("post_balance") else ""
        return index.get((model, ranks, tokens, arm, factor,
                          placement or first_placement))

    if args.axis == "rows":
        print("\n=== Post-balance versus launch width: where does the "
              "rank-local cap stop binding? ===")
        print("cap = ceil(factor * tokens_per_rank * top_k / ranks), the limit "
              "a source rank enforces on ITS OWN contribution to one "
              "destination.\n")
        header = (f"{'model':9}{'ranks':7}{'tok/rank':10}{'cap':5}"
                  f"{'I topk':9}{'I null':9}{'I struct':10}{'I pb':9}"
                  f"{'excess removed':16}{'gini':7}")
        print(header)
        print("-" * len(header))
        last = None
        for model, ranks, tokens in cells:
            base = get(model, ranks, tokens, "topk")
            pb = get(model, ranks, tokens, "pb-only")
            if base is None or pb is None:
                continue
            if last is not None and (model, ranks) != last:
                print()
            last = (model, ranks)
            removed = rel_pct(
                base["rank_imbalance"], pb["rank_imbalance"], excess=True
            )
            print(f"{model:9}{ranks:<7}{base['tokens_per_rank']:<10.0f}"
                  f"{base['local_cap']:<5}{base['rank_imbalance']:<9.3f}"
                  f"{base['imbalance_null']:<9.3f}"
                  f"{base['imbalance_structural']:<10.3f}"
                  f"{pb['rank_imbalance']:<9.3f}{removed:<16}"
                  f"{base['popularity_gini']:<7.3f}")
        return

    if args.axis == "placement":
        print("\n=== Expert placement: does a popularity-aware placer subsume "
              "the load variant, and what does it cost locality? ===")
        print("Every placement gives each rank the same expert COUNT; only "
              "which experts differ. LASER cannot express EPLB replicas, so "
              "`balanced` is the strongest placement it can be compared "
              "against.\n")
        header = (f"{'model':9}{'ranks':7}{'placement':11}{'I topk':9}"
                  f"{'I struct':10}{'pb-only rm':12}{'pb-mid rm':12}"
                  f"{'inter-node':12}{'comm-tail cut':14}")
        print(header)
        print("-" * len(header))
        last = None
        for model, ranks, tokens in cells:
            for placement in args.placements:
                base = get(model, ranks, tokens, "topk", placement=placement)
                if base is None:
                    continue
                if last is not None and (model, ranks) != last:
                    print()
                last = (model, ranks)
                removed = []
                for arm in ("pb-only", "pb-mid"):
                    row = get(model, ranks, tokens, arm, placement=placement)
                    removed.append("-" if row is None else rel_pct(
                        base["rank_imbalance"], row["rank_imbalance"], excess=True
                    ))
                tail = get(model, ranks, tokens, "comm-tail", placement=placement)
                inter = base.get("inter_node_fraction", 0.0)
                cut = "-" if tail is None else rel_pct(
                    inter, tail["inter_node_fraction"]
                )
                print(f"{model:9}{ranks:<7}{placement:11}"
                      f"{base['rank_imbalance']:<9.3f}"
                      f"{base['imbalance_structural']:<10.3f}"
                      f"{removed[0]:<12}{removed[1]:<12}{inter:<12.3f}{cut:<14}")
        return

    if args.axis == "ranks":
        print("\n=== Rank count at fixed width: the experts-per-rank "
              "degeneracy ===\n")
        header = (f"{'model':9}{'ranks':7}{'exp/rank':10}{'I topk':9}{'I pb':9}"
                  f"{'excess removed':16}{'inter-node topk':17}"
                  f"{'comm-tail cut':14}")
        print(header)
        print("-" * len(header))
        last = None
        for model, ranks, tokens in cells:
            base = get(model, ranks, tokens, "topk")
            pb = get(model, ranks, tokens, "pb-only")
            tail = get(model, ranks, tokens, "comm-tail")
            if base is None:
                continue
            if last is not None and model != last:
                print()
            last = model
            removed = "-" if pb is None else rel_pct(
                base["rank_imbalance"], pb["rank_imbalance"], excess=True
            )
            inter = base.get("inter_node_fraction", 0.0)
            cut = "-" if tail is None else rel_pct(
                inter, tail["inter_node_fraction"]
            )
            print(f"{model:9}{ranks:<7}{base['experts_per_rank']:<10.2f}"
                  f"{base['rank_imbalance']:<9.3f}"
                  f"{(pb['rank_imbalance'] if pb else float('nan')):<9.3f}"
                  f"{removed:<16}{inter:<17.3f}{cut:<14}")
        return

    print("\n=== Do volume and skew compose? Combined arms against each "
          "single arm ===")
    print("`cap` is the post-balance capacity factor; blank where the arm has "
          "no post-balancing stage.\n")
    header = (f"{'model':9}{'nodes':7}{'arm':15}{'cap':6}{'inter-node':12}"
              f"{'cut':9}{'remote':9}{'fanout':9}{'I':8}{'excess rm':11}"
              f"{'mass':8}{'retain':8}")
    print(header)
    print("-" * len(header))
    for model, ranks, tokens in cells:
        base = get(model, ranks, tokens, "topk")
        if base is None:
            continue
        for arm, factor in pairs:
            row = index.get((model, ranks, tokens, arm, factor, first_placement))
            if row is None:
                continue
            inter = base.get("inter_node_fraction", 0.0)
            cut = "-" if arm == "topk" else rel_pct(
                inter, row["inter_node_fraction"]
            )
            removed = "-" if arm == "topk" else rel_pct(
                base["rank_imbalance"], row["rank_imbalance"], excess=True
            )
            cap = "" if factor == "" else f"{float(factor):.2f}"
            print(f"{model:9}{row['nodes']:<7}{arm:15}{cap:<6}"
                  f"{row.get('inter_node_fraction', 0.0):<12.3f}{cut:<9}"
                  f"{row['remote_fraction']:<9.3f}"
                  f"{row.get('node_fanout', 1.0):<9.2f}"
                  f"{row['rank_imbalance']:<8.3f}{removed:<11}"
                  f"{row['score_mass_ratio'] * 100:<8.2f}"
                  f"{row['topk_retention'] * 100:<8.2f}")
        print()


ANCHORS = [
    # (model, ranks, arm, metric, published, tolerance, source)
    # MEASURED serving Iagg (il_rank8_p50, decode, humaneval, m=22, capacity
    # 1.0) from the profiling-ll-pb-ep8sim-cf1p0 runs: the sim construction
    # (humaneval-bs256 decode steps, --physical-sources 2) must land on the
    # serving numbers. Tolerance covers the capture's greedy-generation
    # divergence from the recorded-token replay plus the pb stage's atomics.
    ("qwen", 8, "topk", "rank_imbalance_p50", 1.454, 0.02,
     "full-results/metrics_per_config.csv"),
    ("qwen", 8, "pb-only", "rank_imbalance_p50", 1.080, 0.02,
     "full-results/metrics_per_config.csv"),
    ("deepseek", 8, "topk", "rank_imbalance_p50", 1.192, 0.02,
     "full-results/metrics_per_config.csv"),
    ("deepseek", 8, "pb-only", "rank_imbalance_p50", 1.002, 0.02,
     "full-results/metrics_per_config.csv"),
]


def verify_anchors(samples: list[dict]) -> None:
    print("\n=== Anchor check: reproducible cells against published numbers ===\n")
    failures = 0
    for model, ranks, arm, metric, published, tol, source in ANCHORS:
        # The measured cells are linear placement, 512-token steps (bs256
        # over DP2), capacity 1.0 for the pb arm. Keying on
        # (model, ranks, arm) alone let a balanced/random-placement or
        # swept-factor row shadow the real cell and anchor the wrong number.
        wanted_factor = 1.0 if ARM_SPECS[arm].get("post_balance") else ""
        candidates = [
            r
            for r in samples
            if r["model"] == model
            and r["ranks"] == ranks
            and r["arm"] == arm
            and r["placement"] == "linear"
            and r["capacity_factor"] == wanted_factor
        ]
        row = next((r for r in candidates if r["tokens"] == 512), None)
        if row is None:
            if candidates:
                print(f"  SKIP  {model:9} {ranks:>3} ranks  {arm:13} "
                      f"(no 512-token linear cell to anchor against)")
            continue
        got = row[metric]
        ok = math.isclose(got, published, abs_tol=tol)
        failures += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {model:9} {ranks:>3} ranks  "
              f"{arm:13} {metric:20} {got:.3f} vs {published:.3f}  ({source})")
    if failures:
        raise SystemExit(
            f"{failures} anchor(s) disagree with published numbers -- treat new "
            "cells as a harness bug, not a finding."
        )


if __name__ == "__main__":
    main()
