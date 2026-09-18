#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the new pool rules in the CUDA op against the offline design numbers.

`freeze_top_slots` and `locality_stratified_pool` were designed offline; this
runs the production op with those flags on the same captured logits and the
same 8-node/32-rank partition, so the kernel's inter-node fraction, score mass
and top-k retention can be compared with what the design predicted. A mismatch
means the kernel does not implement the rule that was evaluated.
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

# One entry per lm-eval arm, named after its results directory so the cut here
# and the accuracy there refer to the same configuration. This is the source for
# SIM_CUT in lm-eval/pool_rule_verdict.py and the Cut column of report Table 5.
# (arm, t_fix, freeze_top_slots, stratified, m_choices override)
ARMS = {
    "deepseek": [
        ("topk", None, 0, False, None),
        ("control-tfix0p3", 0.30, 0, False, None),
        ("control-tfix0p3-m32", 0.30, 0, False, 32),
        ("uniform-tfix0p05", 0.05, 0, False, None),
        ("frz3-tfix0p05-strat", 0.05, 3, True, None),
        ("frz3-tfix0p1-strat", 0.10, 3, True, None),
        ("frz3-tfix0p15-strat", 0.15, 3, True, None),
        ("frz4-tfix0p02-strat", 0.02, 4, True, None),
        ("frz4-tfix0p05-strat", 0.05, 4, True, None),
        ("frz4-tfix0p1-strat", 0.10, 4, True, None),
        ("frz4-tfix0p05-m32", 0.05, 4, True, 32),
    ],
    "qwen": [
        ("topk", None, 0, False, None),
        ("control-tfix0p3", 0.30, 0, False, None),
        ("control-tfix0p3-m32", 0.30, 0, False, 32),
        ("uniform-tfix0p05", 0.05, 0, False, None),
        ("frz4-tfix0p05-strat", 0.05, 4, True, None),
        ("frz4-tfix0p15-strat", 0.15, 4, True, None),
        ("frz5-tfix0p05-strat", 0.05, 5, True, None),
        ("frz5-tfix0p1-strat", 0.10, 5, True, None),
        ("frz6-tfix0p02-strat", 0.02, 6, True, None),
        ("frz6-tfix0p05-strat", 0.05, 6, True, None),
        ("frz6-tfix0p1-strat", 0.10, 6, True, None),
        ("frz6-tfix0p05-m32", 0.05, 6, True, 32),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace-dir", type=Path, default=DEFAULT_TRACES
    )
    parser.add_argument("--phase", choices=("prefill", "decode", "all"),
                        default="prefill",
                        help="prefill = each layer's widest launch (the "
                             "published selection); decode = strided decode "
                             "steps (rows <= 1024), the serving population.")
    parser.add_argument("--decode-per-layer", type=int, default=51)
    parser.add_argument("--models", nargs="+", default=["deepseek", "qwen"])
    parser.add_argument("--ranks", type=int, default=32)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--m-choices", type=int, default=22)
    parser.add_argument(
        "--layers",
        type=int,
        default=0,
        help="MoE layers to check (0 = every layer, the published basis; "
        "SIM_CUT in lm-eval/pool_rule_verdict.py is an all-layer table).",
    )
    parser.add_argument("--max-rows", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--out-dir", type=Path, default=HERE / "results" / "pool_rules",
        help="Writes pool_rules.csv, which lm-eval/pool_rule_verdict.py "
        "reads and cross-checks against its hardcoded SIM_CUT table.",
    )
    return parser.parse_args()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Needs a CUDA device.")
    args = parse_args()
    device = torch.device("cuda")
    ranks, gpn = args.ranks, args.gpus_per_node

    print(
        f"\n=== production op, {ranks // gpn} nodes x {gpn} GPUs "
        f"= {ranks} ranks, M={args.m_choices} ===\n"
    )
    header = (f"{'model':9}{'arm':22}{'M':5}{'xnode':9}{'cut%':8}{'mass%':9}"
              f"{'retain%':9}")
    print(header)
    print("-" * len(header))

    csv_rows: list[dict] = []
    for model in args.models:
        base = MODEL_SPECS[model]
        trace = ScoreTrace(args.trace_dir / model)
        by_layer: dict[str, list[int]] = {}
        for index, record in enumerate(trace.records):
            by_layer.setdefault(str(record["layer_name"]), []).append(index)
        names = list(by_layer)
        if args.layers:
            names = names[: args.layers]
        wanted: set[int] = set()
        for name in names:
            indices = by_layer[name]
            widest = max(indices, key=lambda i: int(trace.records[i]["rows"]))
            if args.phase == "prefill":
                wanted.add(widest)
            elif args.phase == "all":
                wanted.update(indices)
            else:
                decode = [
                    i for i in indices
                    if i != widest and int(trace.records[i]["rows"]) <= 1024
                ]
                step = max(len(decode) // args.decode_per_layer, 1)
                wanted.update(decode[::step][:args.decode_per_layer])
        # Per-launch invariants -- probabilities, the native baseline, the
        # noise draw, the virtual topology and the device uploads -- are
        # identical across arms, so build them once instead of once per arm.
        launches: list[dict] = []
        for index, (record, logits) in enumerate(trace.launches()):
            if index not in wanted:
                continue
            scoring = trace_scoring_func(record)
            values = np.ascontiguousarray(logits, dtype=np.float32)
            if values.shape[0] > args.max_rows:
                pick = np.linspace(0, values.shape[0] - 1, args.max_rows).astype(int)
                values = np.ascontiguousarray(values[pick])
            top_k = int(record["top_k"])
            experts = int(record["experts"])
            rows = values.shape[0]
            probs = core.probabilities(values, scoring)
            rng = np.random.default_rng(args.seed + index)
            noise = rng.random((rows, experts), dtype=np.float32)
            expert_ranks = core.linear_expert_ranks(experts, ranks)
            sources = core.virtual_source_ranks(rows, ranks, args.seed + index)
            rank_nodes = core.rank_node_ids(ranks, gpn)
            launches.append(
                {
                    "top_k": top_k,
                    "experts": experts,
                    "rows": rows,
                    "scoring": scoring,
                    "probs": probs,
                    "native": native_topk_ids(probs, record, top_k).astype(
                        np.int32
                    ),
                    "expert_ranks": expert_ranks,
                    "rank_nodes": rank_nodes,
                    "source_node": rank_nodes[sources][:, None],
                    "values_t": torch.from_numpy(values).to(device),
                    "noise_t": torch.from_numpy(noise).to(device),
                    "expert_ranks_t": torch.from_numpy(expert_ranks).to(device),
                    "sources_t": torch.from_numpy(sources).to(device),
                    "rank_nodes_t": torch.from_numpy(rank_nodes).to(device),
                }
            )

        baseline_inter = None
        for label, t_fix, freeze, stratified, m_override in ARMS[model]:
            totals = np.zeros(4)
            for launch in launches:
                top_k = launch["top_k"]
                probs = launch["probs"]
                native = launch["native"]
                rows = launch["rows"]

                if t_fix is None:
                    ids = native
                else:
                    c_param = max(
                        top_k, min(base.max_candidates, launch["experts"])
                    )
                    m_param = max(
                        top_k, min(m_override or args.m_choices, c_param)
                    )
                    ids = run_laser_routing(
                        launch["values_t"],
                        launch["noise_t"],
                        top_k=top_k,
                        max_candidates=c_param,
                        m_choices=m_param,
                        t_fix=t_fix,
                        expert_ranks=launch["expert_ranks_t"],
                        token_owner_ranks=launch["sources_t"],
                        num_ranks=ranks,
                        rank_nodes=launch["rank_nodes_t"],
                        tiers=core.HIER_TIERS,
                        minimize_fanout=True,
                        freeze_top_slots=freeze,
                        locality_stratified_pool=stratified,
                        scoring_func=launch["scoring"],
                    )
                totals[0] += float(
                    np.mean(
                        launch["rank_nodes"][launch["expert_ranks"][ids]]
                        != launch["source_node"]
                    )
                ) * rows
                totals[1] += float(
                    np.mean(
                        np.take_along_axis(probs, ids, 1).sum(1)
                        / np.take_along_axis(probs, native, 1).sum(1)
                    )
                ) * rows
                totals[2] += float(
                    np.mean(
                        (ids[:, :, None] == native[:, None, :]).any(2).sum(1) / top_k
                    )
                ) * rows
                totals[3] += rows
                if freeze:
                    # The contract the flag promises, checked per token.
                    assert np.array_equal(ids[:, :freeze], native[:, :freeze]), (
                        f"{model}/{label}: frozen slots diverged from native top-k"
                    )
                # Freezing retires an expert from the pool by hand, so the
                # no-duplicate-slot invariant is worth re-checking here.
                assert all(
                    len(set(map(int, row))) == top_k for row in ids
                ), f"{model}/{label}: duplicate expert in a token's slots"

            avg = totals / totals[3]
            if baseline_inter is None:
                baseline_inter = avg[0]
            cut = (baseline_inter - avg[0]) / baseline_inter * 100
            print(
                f"{model:9}{label:22}{m_override or args.m_choices:<5}"
                f"{avg[0]:<9.3f}{cut:<8.1f}"
                f"{avg[1] * 100:<9.2f}{avg[2] * 100:<9.2f}"
            )
            csv_rows.append(
                {
                    "model": model,
                    "arm": label,
                    "m_choices": m_override or args.m_choices,
                    "t_fix": "" if t_fix is None else t_fix,
                    "freeze_top_slots": freeze,
                    "stratified": stratified,
                    "inter_node": round(avg[0], 6),
                    "cut_pct": round(cut, 3),
                    "mass_pct": round(avg[1] * 100, 3),
                    "retain_pct": round(avg[2] * 100, 3),
                    "layers": len(launches),
                    "ranks": ranks,
                    "gpus_per_node": gpn,
                    "max_rows": args.max_rows,
                    "seed": args.seed,
                }
            )
        baseline_inter = None
    print()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "pool_rules.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
