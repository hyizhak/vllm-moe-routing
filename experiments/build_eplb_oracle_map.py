#!/usr/bin/env python3
"""Compute an EPLB placement OFFLINE from a captured score trace.

EPLB can normally only place from load it has already served: the first
rearrangement decides on whatever window happened to elapse, and on a serving
grid that window is warmup. This replays a captured router-logit trace, builds
the same per-rank demand matrix the live policy would have built, runs the
PRODUCTION placement algorithm against it, and writes the resulting map for
`VLLM_EPLB_INITIAL_MAP` -- so a run can be measured against a placement that
never had to learn anything, and against one built from the whole workload
rather than its first 300 steps.

It is an oracle in a specific, limited sense: it sees the whole trace, but the
trace is prefill logits from a vanilla run, so it does not see decode drift or
any feedback from LASER's own rerouting. Measured churn on the humaneval qwen
trace: consecutive windows share 73.6% of pins and a single window already
agrees with the whole-trace choice on 79.8%, so the headroom this buys over a
warmup-derived placement is real but bounded.

  python experiments/build_eplb_oracle_map.py \
      --trace-dir experiments/scalability_simulation/score_traces/humaneval/qwen \
      --ep-size 8 --nodes 4 --num-redundant 16 --out /path/oracle-n4x2-r16.npz

Then serve with VLLM_EPLB_INITIAL_MAP=/path/oracle-n4x2-r16.npz plus
--enable-eplb --num-redundant-experts 16 and a step interval past the run's
length (or VLLM_EPLB_MAX_REARRANGEMENTS) so nothing overwrites it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]


def load_rebalance_algo():
    """Import the production placement algorithm by path.

    Going through `vllm.distributed.eplb...` would drag in the whole vLLM
    package init; the module itself needs only numpy and torch.
    """
    path = REPO / "vllm" / "distributed" / "eplb" / "rebalance_algo.py"
    spec = importlib.util.spec_from_file_location("_eplb_rebalance_algo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--ep-size", type=int, required=True, help="num_gpus / EP size")
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--num-groups", type=int, default=1, help="expert groups; 1 for qwen")
    p.add_argument("--num-redundant", type=int, required=True)
    p.add_argument(
        "--pins-per-rank",
        type=int,
        default=-1,
        help="-1 spends ALL redundancy on rank pins, matching pins_per_rank=-1.",
    )
    p.add_argument("--seed", type=int, default=20260710,
                   help="Token->owner-rank assignment, matching the simulators.")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def widest_launch_per_layer(trace_dir: Path):
    index = sorted(trace_dir.glob("*.jsonl"))
    if not index:
        raise SystemExit(f"no *.jsonl index in {trace_dir}")
    records = [json.loads(line) for line in index[0].read_text().splitlines() if line]
    binary = index[0].with_suffix(".f32")
    if not binary.exists():
        raise SystemExit(
            f"{binary} is missing. The traces ship split-zstd; restore with\n"
            f"  cat {binary.name}.zst.part* | unzstd -o {binary.name}"
        )
    values = np.memmap(binary, dtype=np.float32, mode="r")
    best: dict[int, dict] = {}
    for r in records:
        layer = int(r["layer_name"].split(".")[2])
        if r["rows"] > best.get(layer, {"rows": 0})["rows"]:
            best[layer] = r
    return values, [best[k] for k in sorted(best)]


def main() -> int:
    args = parse_args()
    algo = load_rebalance_algo()
    values, layers = widest_launch_per_layer(args.trace_dir)
    num_experts = int(layers[0]["experts"])
    top_k = int(layers[0]["top_k"])
    ep = args.ep_size
    num_physical = num_experts + args.num_redundant
    if num_physical % ep:
        raise SystemExit(f"{num_physical} physical slots is not a multiple of ep {ep}")

    rng = np.random.default_rng(args.seed)
    weight = np.zeros((len(layers), num_experts), dtype=np.float64)
    demand = np.zeros((len(layers), ep, num_experts), dtype=np.float64)
    for li, r in enumerate(layers):
        rows = int(r["rows"])
        off = int(r["byte_offset"]) // 4
        logits = np.asarray(values[off:off + rows * num_experts]).reshape(rows, num_experts)
        top = np.argpartition(-logits, top_k, axis=1)[:, :top_k]
        # Round-robin owners on a shuffled row order: the same convention the
        # scalability simulators use, so the demand matrix is comparable.
        owners = np.arange(rows) % ep
        rng.shuffle(owners)
        weight[li] = np.bincount(top.ravel(), minlength=num_experts)
        for rank in range(ep):
            sel = top[owners == rank]
            demand[li, rank] = np.bincount(sel.ravel(), minlength=num_experts)

    p2l, _l2p, _count = algo.rebalance_experts(
        torch.tensor(weight),
        num_physical,
        args.num_groups,
        args.nodes,
        ep,
        demand=torch.tensor(demand),
        pins_per_rank=args.pins_per_rank,
    )
    p2l_np = p2l.cpu().numpy().astype(np.int32)

    per_rank = num_physical // ep
    homes = np.arange(num_experts) // (num_experts // ep)
    pinned = 0
    for li in range(len(layers)):
        for rank in range(ep):
            block = p2l_np[li, rank * per_rank:(rank + 1) * per_rank]
            pinned += int((homes[block] != rank).sum())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        physical_to_logical_map=p2l_np,
        meta=np.array(json.dumps({
            "trace_dir": str(args.trace_dir),
            "ep_size": ep, "nodes": args.nodes, "num_groups": args.num_groups,
            "num_experts": num_experts, "num_redundant": args.num_redundant,
            "top_k": top_k, "pins_per_rank": args.pins_per_rank, "seed": args.seed,
            "layers": len(layers),
        })),
    )
    print(f"layers={len(layers)} experts={num_experts} top_k={top_k} "
          f"ep={ep} nodes={args.nodes} physical={num_physical} ({per_rank}/rank)")
    print(f"non-home slots placed: {pinned} "
          f"({pinned / (len(layers) * ep):.2f} per rank per layer)")
    print(f"wrote {args.out}")
    print(f"serve with: VLLM_EPLB_INITIAL_MAP={args.out} "
          f"--enable-eplb --num-redundant-experts {args.num_redundant} "
          f"and a step interval past the run (or VLLM_EPLB_MAX_REARRANGEMENTS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
