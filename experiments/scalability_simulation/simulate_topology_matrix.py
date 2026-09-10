#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""LASER pb-only and comm-only routing across 4-GPU-per-node topologies.

Deployment points, all with 4 GPUs per node:

    4 GPUs / 1 node   ->  4 EP ranks
    4 GPUs x 2 nodes  ->  8 EP ranks
    4 GPUs x 4 nodes  -> 16 EP ranks
    4 GPUs x 8 nodes  -> 32 EP ranks

Every assignment comes from the production CUDA op, not from a reimplementation:
the rank count enters the op purely as data (expert->rank map, per-token owner
rank, rank->node map), so the decisions are the ones the deployed router would
make. `validate_kernel_vs_replay.py` is the accuracy check behind that claim.

Arms:
  topk       native model routing (baseline)
  pb-only    plain top-k, then the hard EP-rank post-balance inside the
             accuracy-bounded C-to-M pool (LASER load)
  comm-flat  locality routing with the committed binary local/remote cost
  comm-hier  locality routing with node-tiered cost (local/intra/inter)

pb-only runs once per EP rank over that rank's own tokens, as in serving.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    DEFAULT_TRACES,  # noqa: E402
    MODEL_M_VALUES,
    MODEL_SPECS,
    ScoreTrace,
    native_topk_ids,
)

# (label, ranks, gpus_per_node)
TOPOLOGIES = [
    ("4gpu-1node", 4, 4),
    ("4gpu-2node", 8, 4),
    ("4gpu-4node", 16, 4),
    ("4gpu-8node", 32, 4),
]
ARMS = ("topk", "pb-only", "comm-flat", "comm-hier")
METRICS = (
    "rank_imbalance",
    "max_violation",
    "remote_fraction",
    "inter_node_fraction",
    "rank_fanout",
    "node_fanout",
    "score_mass_ratio",
    "topk_retention",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "topology_matrix_4gpn"
    )
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--m-values", type=int, nargs="+", default=[])
    parser.add_argument("--t-fix", type=float, default=0.3)
    parser.add_argument("--capacity-factor", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild REPORT.md from an existing summary.csv without a GPU.",
    )
    parser.add_argument(
        "--decode-launches-per-layer",
        type=int,
        default=2,
        help="Decode launches sampled per layer alongside each prefill launch.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Subsample launches wider than this to it, like the sibling "
        "scripts (0 = off, replay every captured row).",
    )
    parser.add_argument(
        "--sources",
        choices=("roundrobin", "contiguous"),
        default="roundrobin",
        help="Token->owner-rank assignment. roundrobin is what every "
        "published number assumes; contiguous hands each rank a block of "
        "consecutive tokens, keeping the within-rank correlation rank-local "
        "post-balancing feeds on.",
    )
    return parser.parse_args()


def classify_phases(trace: ScoreTrace) -> dict[int, str]:
    """Launch index -> phase, from the trace's own structure.

    A fixed row threshold misclassifies the current 164-problem captures,
    whose decode steps run 133-164 rows. Instead a launch is prefill iff its
    width exceeds 8x the median width of its own layer's launches -- prefill
    chunks are orders of magnitude wider than the decode steps around them.
    """
    by_layer: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(trace.records):
        by_layer[str(record["layer_name"])].append(index)
    phases: dict[int, str] = {}
    for indices in by_layer.values():
        widths = np.asarray(
            [int(trace.records[i]["rows"]) for i in indices], dtype=np.float64
        )
        cutoff = 8.0 * float(np.median(widths))
        for launch, width in zip(indices, widths):
            phases[launch] = "prefill" if width > cutoff else "decode"
    return phases


def metrics_for(
    ids: np.ndarray,
    probs: np.ndarray,
    native: np.ndarray,
    sources: np.ndarray,
    expert_ranks: np.ndarray,
    num_ranks: int,
    rank_nodes: np.ndarray,
    multi_node: bool,
) -> dict[str, float]:
    dest = expert_ranks[ids]
    load = np.bincount(dest.reshape(-1), minlength=num_ranks)
    mean = ids.size / num_ranks
    native_mass = np.take_along_axis(probs, native, axis=1).sum(axis=1)
    selected_mass = np.take_along_axis(probs, ids, axis=1).sum(axis=1)
    # Slots are unique within a row, so a membership test counts the overlap.
    retained = (ids[:, :, None] == native[:, None, :]).any(axis=2).sum(axis=1)
    result = {
        "rank_imbalance": float(load.max() / mean),
        "max_violation": float((load.max() - mean) / mean),
        "remote_fraction": float(np.mean(dest != sources[:, None])),
        "rank_fanout": float(np.mean(core.unique_per_row(dest))),
        "score_mass_ratio": float(np.mean(selected_mass / native_mass)),
        "topk_retention": float(np.mean(retained / ids.shape[1])),
    }
    if multi_node:
        dest_node = rank_nodes[dest]
        source_node = rank_nodes[sources][:, None]
        result["inter_node_fraction"] = float(np.mean(dest_node != source_node))
        result["node_fanout"] = float(np.mean(core.unique_per_row(dest_node)))
    else:
        result["inter_node_fraction"] = 0.0
        result["node_fanout"] = 1.0
    return result


def select_launches(
    trace: ScoreTrace, decode_per_layer: int, phases: dict[int, str]
) -> list[int]:
    """Each layer's widest launch, plus a bounded decode sample from it.

    Decode samples come only from decode-classified launches: the old
    "anything but the widest" rule let a layer's second prefill chunk stand
    in for decode.
    """
    by_layer: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(trace.records):
        by_layer[str(record["layer_name"])].append(index)
    chosen: list[int] = []
    for indices in by_layer.values():
        rows = [int(trace.records[i]["rows"]) for i in indices]
        widest = indices[int(np.argmax(rows))]
        chosen.append(widest)
        decode = [
            i for i in indices if i != widest and phases[i] == "decode"
        ]
        if decode and decode_per_layer > 0:
            step = max(len(decode) // decode_per_layer, 1)
            chosen.extend(decode[::step][:decode_per_layer])
    return sorted(chosen)


def main() -> None:
    args = parse_args()
    if args.report_only:
        with (args.out_dir / "summary.csv").open(encoding="utf-8") as handle:
            summary = [
                {
                    key: (
                        value
                        if key in ("model", "topology", "phase", "arm")
                        else float(value)
                    )
                    for key, value in row.items()
                }
                for row in csv.DictReader(handle)
            ]
        for row in summary:
            row["m_choices"] = int(row["m_choices"])
            row["ranks"] = int(row["ranks"])
        write_report(args.out_dir / "REPORT.md", summary)
        print(f"Rebuilt {args.out_dir / 'REPORT.md'}")
        return
    if not torch.cuda.is_available():
        raise SystemExit("The production routing op needs a CUDA device.")
    device = torch.device("cuda")
    samples: list[dict] = []

    for model in args.models:
        base = MODEL_SPECS[model]
        m_values = args.m_values or list(MODEL_M_VALUES[model])
        trace = ScoreTrace(args.trace_dir / model)
        phases = classify_phases(trace)
        wanted = set(
            select_launches(trace, args.decode_launches_per_layer, phases)
        )
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            top_k = int(record["top_k"])
            experts = int(record["experts"])
            scoring = trace_scoring_func(record)
            values = np.ascontiguousarray(logits, dtype=np.float32)
            if args.max_rows and values.shape[0] > args.max_rows:
                pick = np.linspace(
                    0, values.shape[0] - 1, args.max_rows
                ).astype(int)
                values = np.ascontiguousarray(values[pick])
            rows = values.shape[0]
            probs = core.probabilities(values, scoring)
            native = native_topk_ids(probs, record, top_k).astype(np.int32)
            phase = phases[index]

            rng = np.random.default_rng(args.seed + index)
            noise = rng.random((rows, experts), dtype=np.float32)
            gating_t = torch.from_numpy(values).to(device)
            noise_t = torch.from_numpy(noise).to(device)

            c_param = max(top_k, min(base.max_candidates, experts))
            for label, num_ranks, gpus_per_node in TOPOLOGIES:
                # Topology data and the top-k arm's metrics depend only on
                # the topology, so build and score them once, not once per M.
                expert_ranks = core.linear_expert_ranks(experts, num_ranks)
                sources = core.virtual_source_ranks(
                    rows, num_ranks, args.seed + index, args.sources
                )
                nodes = core.rank_node_ids(num_ranks, gpus_per_node)
                multi_node = int(nodes.max()) > 0
                expert_ranks_t = torch.from_numpy(expert_ranks).to(device)
                sources_t = torch.from_numpy(sources).to(device)
                nodes_t = torch.from_numpy(nodes).to(device)
                rank_token_index = [
                    np.flatnonzero(sources == source)
                    for source in range(num_ranks)
                ]
                rank_index_t = [
                    torch.from_numpy(idx).to(device) if idx.size else None
                    for idx in rank_token_index
                ]
                topk_metrics = metrics_for(
                    native,
                    probs,
                    native,
                    sources,
                    expert_ranks,
                    num_ranks,
                    nodes,
                    multi_node,
                )

                for m_choices in m_values:
                    m_param = max(top_k, min(m_choices, c_param))

                    assignments = {"topk": native}
                    for arm, tiers, node_arg in (
                        ("comm-flat", core.FLAT_TIERS, None),
                        ("comm-hier", core.HIER_TIERS, nodes_t),
                    ):
                        if arm == "comm-hier" and not multi_node:
                            continue
                        assignments[arm] = run_laser_routing(
                            gating_t,
                            noise_t,
                            top_k=top_k,
                            max_candidates=c_param,
                            m_choices=m_param,
                            t_fix=args.t_fix,
                            expert_ranks=expert_ranks_t,
                            token_owner_ranks=sources_t,
                            num_ranks=num_ranks,
                            rank_nodes=node_arg,
                            tiers=tiers,
                            minimize_fanout=True,
                            scoring_func=scoring,
                        )

                    # pb-only: one op call per EP rank over its own tokens,
                    # sliced on-device from the single upload; every rank's
                    # call is queued and one synchronize covers them all.
                    pb_ids = np.empty_like(native)
                    pending: list[tuple[np.ndarray, torch.Tensor]] = []
                    for source in range(num_ranks):
                        idx = rank_token_index[source]
                        if idx.size == 0:
                            continue
                        idx_t = rank_index_t[source]
                        pending.append(
                            (
                                idx,
                                run_laser_routing(
                                    gating_t.index_select(0, idx_t),
                                    noise_t.index_select(0, idx_t),
                                    top_k=top_k,
                                    max_candidates=top_k,
                                    m_choices=top_k,
                                    t_fix=args.t_fix,
                                    expert_ranks=expert_ranks_t,
                                    token_owner_ranks=sources_t.index_select(
                                        0, idx_t
                                    ),
                                    num_ranks=num_ranks,
                                    minimize_fanout=False,
                                    post_balance=True,
                                    pb_max_candidates=c_param,
                                    pb_m_choices=m_param,
                                    capacity_factor=args.capacity_factor,
                                    scoring_func=scoring,
                                    sync=False,
                                ),
                            )
                        )
                    torch.cuda.synchronize()
                    for idx, ids_dev in pending:
                        pb_ids[idx] = ids_dev.cpu().numpy().astype(np.int32)
                    assignments["pb-only"] = pb_ids

                    for arm, ids in assignments.items():
                        metrics = (
                            topk_metrics
                            if arm == "topk"
                            else metrics_for(
                                ids,
                                probs,
                                native,
                                sources,
                                expert_ranks,
                                num_ranks,
                                nodes,
                                multi_node,
                            )
                        )
                        samples.append(
                            {
                                "model": model,
                                "m_choices": m_param,
                                "topology": label,
                                "ranks": num_ranks,
                                "gpus_per_node": gpus_per_node,
                                "nodes": num_ranks // gpus_per_node,
                                "arm": arm,
                                "phase": phase,
                                "launch": index,
                                "layer": record["layer_name"],
                                "tokens": rows,
                                **metrics,
                            }
                        )
            print(f"  {model} launch {index:>5} ({phase}, {rows} rows)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "samples.csv", samples)
    summary = summarize(samples)
    write_csv(args.out_dir / "summary.csv", summary)
    (args.out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "kind": "production_kernel_topology_matrix",
                "gpus_per_node": 4,
                "topologies": [list(t) for t in TOPOLOGIES],
                "t_fix": args.t_fix,
                "epsilon_high": 1.0,
                "capacity_factor": args.capacity_factor,
                "expert_placement": "single linear owner per expert",
                "token_owner_assignment": f"{args.sources} over EP ranks",
                "max_rows_per_launch": args.max_rows,
                "assignment_source": "torch.ops._moe_C.laser_routing",
                "models": args.models,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "REPORT.md", summary)
    print(f"\nWrote {len(samples):,} samples to {args.out_dir}")


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(samples: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in samples:
        grouped[
            (
                row["model"],
                row["m_choices"],
                row["topology"],
                row["ranks"],
                row["phase"],
                row["arm"],
            )
        ].append(row)
    output = []
    for key, rows in sorted(grouped.items()):
        model, m_choices, topology, ranks, phase, arm = key
        weights = np.asarray([r["tokens"] for r in rows], dtype=np.float64)
        record = {
            "model": model,
            "m_choices": m_choices,
            "topology": topology,
            "ranks": ranks,
            "nodes": ranks // 4,
            "phase": phase,
            "arm": arm,
            "launches": len(rows),
            "tokens": int(weights.sum()),
        }
        for metric in METRICS:
            values = np.asarray([r[metric] for r in rows], dtype=np.float64)
            record[metric] = float(np.average(values, weights=weights))
            record[f"{metric}_p95"] = float(np.quantile(values, 0.95))
        output.append(record)
    return output


def write_report(path: Path, summary: list[dict]) -> None:
    index = {
        (r["model"], r["m_choices"], r["topology"], r["phase"], r["arm"]): r
        for r in summary
    }
    lines = [
        "# LASER pb-only and comm-only across 4-GPU-per-node topologies",
        "",
        "Assignments come from the production CUDA routing op "
        "(`torch.ops._moe_C.laser_routing`) driven offline; the EP-rank count "
        "enters the op as data, so these are the decisions the deployed router "
        "makes at each size. See `results/kernel_validation/REPORT.md` for the "
        "kernel-versus-replay accuracy check.",
        "",
        "`I` is EP-rank load imbalance (max rank load / mean). `MV` is the max "
        "violation `(max - mean) / mean`. `Remote` is the fraction of "
        "(token, expert) assignments landing off the token's own rank; "
        "`Inter-node` is the fraction crossing a node boundary. `Mass` is "
        "selected router probability mass relative to native top-k.",
        "",
    ]
    models = sorted({r["model"] for r in summary})
    for model in models:
        m_values = sorted({r["m_choices"] for r in summary if r["model"] == model})
        for phase in ("prefill", "decode"):
            if not any(
                r["model"] == model and r["phase"] == phase for r in summary
            ):
                continue
            lines += [
                f"## {model} — {phase}",
                "",
                "| M | Topology | Ranks | Arm | I | MV | Remote | Inter-node | "
                "Rank fan-out | Node fan-out | Mass |",
                "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for m_choices in m_values:
                for topology, ranks, _ in TOPOLOGIES:
                    for arm in ARMS:
                        row = index.get(
                            (model, m_choices, topology, phase, arm)
                        )
                        if row is None:
                            continue
                        lines.append(
                            f"| {m_choices} | {topology} | {ranks} | {arm} | "
                            f"{row['rank_imbalance']:.3f} | "
                            f"{row['max_violation']:.3f} | "
                            f"{row['remote_fraction']:.3f} | "
                            f"{row['inter_node_fraction']:.3f} | "
                            f"{row['rank_fanout']:.2f} | "
                            f"{row['node_fanout']:.2f} | "
                            f"{row['score_mass_ratio'] * 100:.2f}% |"
                        )
            lines.append("")

    lines += [
        "## Gains versus top-k",
        "",
        "`Excess I removed` is the share of `I_topk - 1` that pb-only "
        "eliminates. `Remote cut` and `Inter-node cut` are relative reductions "
        "against the top-k baseline for the same launch set.",
        "",
        "| Model | M | Topology | Phase | pb-only excess I removed | "
        "comm-flat remote cut | comm-hier remote cut | "
        "comm-flat inter-node cut | comm-hier inter-node cut |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        m_values = sorted({r["m_choices"] for r in summary if r["model"] == model})
        for m_choices in m_values:
            for topology, _, _ in TOPOLOGIES:
                for phase in ("prefill", "decode"):
                    base = index.get((model, m_choices, topology, phase, "topk"))
                    if base is None:
                        continue
                    pb = index.get((model, m_choices, topology, phase, "pb-only"))
                    flat = index.get(
                        (model, m_choices, topology, phase, "comm-flat")
                    )
                    hier = index.get(
                        (model, m_choices, topology, phase, "comm-hier")
                    )
                    excess = base["rank_imbalance"] - 1.0
                    pb_gain = (
                        f"{(base['rank_imbalance'] - pb['rank_imbalance']) / excess * 100:.1f}%"
                        if pb and excess > 1e-9
                        else "—"
                    )

                    def cut(arm_row, metric):
                        if arm_row is None or base[metric] <= 0:
                            return "—"
                        value = (base[metric] - arm_row[metric]) / base[metric] * 100
                        return f"{value:.1f}%"

                    lines.append(
                        f"| {model} | {m_choices} | {topology} | {phase} | "
                        f"{pb_gain} | "
                        f"{cut(flat, 'remote_fraction')} | "
                        f"{cut(hier, 'remote_fraction')} | "
                        f"{cut(flat, 'inter_node_fraction')} | "
                        f"{cut(hier, 'inter_node_fraction')} |"
                    )
    lines += [
        "",
        "## Scope",
        "",
        "- Routing decisions only. Nothing here measures all-to-all latency; "
        "the gain a topology actually realises depends on its interconnect.",
        "- Experts have one linear owner, so ranks beyond the expert count "
        "would be empty. DeepSeek (64 experts) and Qwen3-30B-A3B (128) both "
        "still fill 32 ranks.",
        "- Token owner ranks are assigned round robin; a real scheduler's "
        "token-to-rank mapping is not modelled.",
        "- Router logits come from vanilla inference, so LASER's changed "
        "expert outputs are not fed back into later layers.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
