"""Analyze MoE phase timing logs (dispatch / compute / combine vs step time).

Consumes the per-rank jsonl files written when the server runs with
VLLM_MOE_PHASE_TIMING=1 (see vllm/model_executor/layers/fused_moe/
phase_timer.py, or run_m_sweep.py --moe-timing-file). Reports the
communication share of MoE time and of total step time, split into
prefill/decode, plus the Amdahl ceiling this implies for comm-only routing.

Rows with seq == 0 predate the first real step (dummy/profile/capture runs)
and are dropped. Steps are classified as decode when the model_forward
num_tokens is <= --decode-token-threshold.

Example:
    python analyze_time_breakdown.py --log-prefix /tmp/moe_timing \
        --traffic-reduction 0.3
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict


def load_rows(log_prefix: str):
    paths = sorted(
        glob.glob(f"{log_prefix}.rank*.jsonl")
        + glob.glob(f"{log_prefix}.pid*.jsonl")
        # log_laser.py DP workers write <prefix>.dp<D>.rank<R>.jsonl
        + glob.glob(f"{log_prefix}.dp*.jsonl")
    )
    if not paths:
        sys.exit(f"No timing logs match {log_prefix}.rank*.jsonl")
    per_rank = {}
    for path in paths:
        tag = os.path.basename(path)[len(os.path.basename(log_prefix)) + 1 : -6]
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("seq", 0) > 0:
                    rows.append(row)
        per_rank[tag] = rows
        print(f"Loaded {len(rows)} rows from {path}")
    return per_rank


MOE_PHASES = ("dispatch", "compute", "combine")


def collect_step_classes(rows, decode_token_threshold: int, skip_first_steps: int = 0):
    """Group rows into matched steps and split decode/prefill/all.

    Returns {"decode"|"prefill"|"all": [step entries], "skipped": [...]} where
    each entry is {"total": ms, "num_tokens": n, "phases": {phase: ms}}. Only
    steps with a matched model_forward row are included (they form the
    step-time denominator). The first skip_first_steps matched steps (by seq)
    land in "skipped" instead: the very first DeepEP dispatch carries one-time
    NVSHMEM/IBGDA bootstrap costs of tens of SECONDS (rank0 of job 35184063:
    66s in a single layer-1 dispatch), which dwarfs every real step and
    corrupts the means. Shared by the CLI report and plot_time_breakdown.py."""
    steps = {}  # seq -> entry
    for row in rows:
        seq = row["seq"]
        entry = steps.setdefault(
            seq, {"total": None, "num_tokens": None, "phases": defaultdict(float)}
        )
        if row["kind"] == "model_forward":
            entry["total"] = row["ms"]
            entry["num_tokens"] = row["num_tokens"]
        else:
            entry["phases"][row["phase"]] += row["ms"]

    matched = {
        seq: e for seq, e in steps.items() if e["total"] is not None
    }
    ordered = [matched[seq] for seq in sorted(matched)]
    skipped = ordered[:skip_first_steps]
    kept = ordered[skip_first_steps:]
    return {
        "decode": [
            e for e in kept if e["num_tokens"] <= decode_token_threshold
        ],
        "prefill": [
            e for e in kept if e["num_tokens"] > decode_token_threshold
        ],
        "all": kept,
        "skipped": skipped,
    }


def summarize_rank(tag: str, rows, decode_token_threshold: int,
                   skip_first_steps: int = 0):
    classes = collect_step_classes(
        rows, decode_token_threshold, skip_first_steps
    )
    matched = classes["all"]

    print(f"\n===== {tag} =====")
    print(
        f"steps with model_forward: {len(matched)} "
        f"(decode {len(classes['decode'])}, prefill {len(classes['prefill'])})"
    )
    for entry in classes["skipped"]:
        print(
            f"  skipped warmup step : {entry['total']:9.3f} ms "
            f"({entry['num_tokens']} tokens, "
            f"dispatch {entry['phases']['dispatch']:.1f} ms)"
        )

    result = {}
    for name in ("decode", "prefill", "all"):
        entries = classes[name]
        if not entries:
            continue
        total_ms = sum(e["total"] for e in entries)
        phase_ms = {
            p: sum(e["phases"][p] for e in entries) for p in MOE_PHASES
        }
        moe_ms = sum(phase_ms.values())
        comm_ms = phase_ms["dispatch"] + phase_ms["combine"]
        comm_share_moe = comm_ms / moe_ms if moe_ms else 0.0
        comm_share_step = comm_ms / total_ms if total_ms else 0.0
        result[name] = comm_share_step

        print(f"\n-- {name} ({len(entries)} steps) --")
        print(f"  mean step time      : {total_ms / len(entries):9.3f} ms")
        for p in MOE_PHASES:
            print(
                f"  {p:<9} total     : {phase_ms[p]:9.1f} ms "
                f"({phase_ms[p] / total_ms:6.1%} of step)"
                if total_ms
                else f"  {p:<9} total     : {phase_ms[p]:9.1f} ms"
            )
        print(f"  MoE share of step   : {moe_ms / total_ms:6.1%}" if total_ms else "")
        print(f"  comm share of MoE   : {comm_share_moe:6.1%}")
        print(f"  comm share of step  : {comm_share_step:6.1%}")
    return result


def amdahl_table(comm_share: float, label: str, highlight: float | None):
    print(
        f"\nAmdahl ceiling ({label}, comm share c = {comm_share:.1%}): "
        "max speedup = 1 / (1 - c*z) for traffic reduction z"
    )
    grid = [z / 10 for z in range(1, 11)]
    if highlight is not None and highlight not in grid:
        grid = sorted(grid + [highlight])
    for z in grid:
        speedup = 1.0 / (1.0 - comm_share * z)
        marker = "  <-- --traffic-reduction" if z == highlight else ""
        print(f"  z = {z:4.0%}: max step speedup {speedup:6.3f}x{marker}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log-prefix", required=True)
    parser.add_argument(
        "--decode-token-threshold",
        type=int,
        default=1024,
        help="Steps with num_tokens <= this are classified as decode. "
        "Decode batches carry one token per running request, so set this "
        "just above the benchmark concurrency per rank; prefill chunks are "
        "typically >= 2048 tokens. (Mixed prefill+decode steps classify by "
        "total tokens — an inherent approximation.)",
    )
    parser.add_argument(
        "--traffic-reduction",
        type=float,
        default=None,
        help="Highlight this remote-traffic reduction fraction (0..1) in "
        "the Amdahl table.",
    )
    parser.add_argument(
        "--per-layer",
        action="store_true",
        help="Also print per-layer dispatch+combine totals.",
    )
    parser.add_argument(
        "--skip-first-steps",
        type=int,
        default=2,
        help="Drop this many initial steps per rank before aggregating; the "
        "first DeepEP dispatch pays one-time NVSHMEM/IBGDA bootstrap costs "
        "(tens of seconds) that corrupt the means. Skipped steps are printed. "
        "Set 0 for the old behavior.",
    )
    args = parser.parse_args()

    per_rank = load_rows(args.log_prefix)

    shares = []
    for tag, rows in per_rank.items():
        result = summarize_rank(
            tag, rows, args.decode_token_threshold, args.skip_first_steps
        )
        if "all" in result:
            shares.append(result)

        if args.per_layer:
            layer_comm = defaultdict(float)
            for row in rows:
                if row["kind"] == "moe_phase" and row["phase"] != "compute":
                    layer_comm[row.get("layer") or "?"] += row["ms"]
            print("\n  per-layer dispatch+combine (top 10):")
            top = sorted(layer_comm.items(), key=lambda kv: -kv[1])[:10]
            for layer, ms in top:
                print(f"    {ms:9.1f} ms  {layer}")

    for name in ("decode", "all"):
        values = [s[name] for s in shares if name in s]
        if values:
            amdahl_table(
                sum(values) / len(values),
                f"{name}, mean over ranks",
                args.traffic_reduction,
            )


if __name__ == "__main__":
    main()
