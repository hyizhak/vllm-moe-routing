#!/usr/bin/env python3
"""CPU-side decomposition of MoE decode steps from nsys traces.

Answers "where does the host spend its time inside each step?" — the
complement of the GPU interval analysis in analyze_time_breakdown.py. For
every decode step on the engine thread, the CPU window of the step NVTX
range is decomposed into:

  per location (dispatch / compute / combine phase ranges, or in-step):
    launch_ms      CUDA kernel-launch API time
    memcpy_ms      cudaMemcpy* API time
    sync_ms        blocking sync APIs (event/stream/device synchronize)
    other_api_ms   remaining CUDA API time
    gap_ms         CPU time inside the location NOT in any CUDA API call

The DeepEP HT dispatch python call blocks the CPU by SPINNING on
host-mapped memory until the peer's token counts arrive — that spin is not
a CUDA API call, so it appears as dispatch-phase ``gap_ms``. Comparing
paired runs (same replayed workload, different router) attributes the
step-time delta to specific host sections.

Usage:
  python analyze_cpu_blocking.py A=base.sqlite B=laser.sqlite \
      [--decode-token-threshold 1024] [--json-output out.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import nsys_intervals as ni  # noqa: E402

MS = 1_000_000.0

API_CLASSES = (
    ("launch", re.compile(r"^(cu|cuda)(Graph)?Launch")),
    ("memcpy", re.compile(r"^(cu|cuda)Mem(cpy|set)")),
    (
        "sync",
        re.compile(
            r"^(cu|cuda)(Event(Synchronize|Query)|StreamSynchronize"
            r"|DeviceSynchronize|CtxSynchronize|StreamQuery)"
        ),
    ),
)
LOCATIONS = ("dispatch", "compute", "combine", "step")
CLASSES = ("launch", "memcpy", "sync", "other_api", "gap")


def classify_api(name: str) -> str:
    for label, pattern in API_CLASSES:
        if pattern.match(name):
            return label
    return "other_api"


def analyze_trace(sqlite_path: str) -> dict[str, list[dict]]:
    """Per rank tag: list of per-step CPU decompositions (step order)."""
    path = Path(sqlite_path).resolve()
    uri = path.as_uri() + "?mode=ro"
    trace = ni.load_raw_trace(path)  # for step/phase markers only

    out: dict[str, list[dict]] = {}
    with sqlite3.connect(uri, uri=True) as connection:
        name_of = {
            int(i): str(v)
            for i, v in connection.execute("SELECT id, value FROM StringIds")
        }
        for (pid, tid), step_ranges in sorted(trace.steps.items()):
            phase_ranges = trace.phases.get((pid, tid), [])
            # globalTid carries a hardware id above bit 48; match the pid and
            # tid fields rather than reconstructing the full value.
            rows = connection.execute(
                "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                "WHERE ((globalTid >> 24) & 0xFFFFFF) = ? "
                "AND (globalTid & 0xFFFFFF) = ? ORDER BY start",
                (pid, tid),
            ).fetchall()

            # Per step accumulation.
            records = []
            api_index = 0
            for s_start, s_end, tokens in step_ranges:
                acc = {loc: dict.fromkeys(CLASSES, 0.0) for loc in LOCATIONS}
                api_in_loc = defaultdict(float)  # loc -> total api ns
                # advance to first api starting in window
                while api_index < len(rows) and rows[api_index][0] < s_start:
                    api_index += 1
                j = api_index
                while j < len(rows) and rows[j][0] < s_end:
                    a_start, a_end, name_id = rows[j]
                    j += 1
                    a_end = min(int(a_end), s_end)
                    duration = a_end - int(a_start)
                    if duration <= 0:
                        continue
                    p = ni._locate(phase_ranges, int(a_start))
                    location = phase_ranges[p][2] if p is not None else "step"
                    cls = classify_api(name_of.get(int(name_id), "?"))
                    acc[location][cls] += duration / MS
                    api_in_loc[location] += duration
                # gap per phase location = phase span - api time inside
                span_in_loc = defaultdict(int)
                for p_start, p_end, phase, _layer in phase_ranges:
                    if p_start >= s_start and p_end <= s_end:
                        span_in_loc[phase] += p_end - p_start
                window = s_end - s_start
                span_in_loc["step"] = window - sum(
                    v for k, v in span_in_loc.items() if k != "step"
                )
                for loc in LOCATIONS:
                    acc[loc]["gap"] = max(
                        span_in_loc.get(loc, 0) / MS - api_in_loc.get(loc, 0.0) / MS,
                        0.0,
                    )
                records.append(
                    {
                        "tokens": tokens,
                        "cpu_window_ms": window / MS,
                        "acc": acc,
                    }
                )
            out[f"pid{pid}.tid{tid}"] = records
    return out


def rank_token_signature(records: list[dict]) -> tuple[int, ...]:
    return tuple(r["tokens"] for r in records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs=2, metavar="LABEL=SQLITE")
    parser.add_argument("--decode-token-threshold", type=int, default=1024)
    parser.add_argument("--json-output", type=Path, default=None)
    args = parser.parse_args()

    labeled = []
    for item in args.reports:
        label, _, report = item.partition("=")
        labeled.append((label, report))
    (label_a, path_a), (label_b, path_b) = labeled
    print(f"A = {label_a}: {path_a}\nB = {label_b}: {path_b}")
    run_a = analyze_trace(path_a)
    run_b = analyze_trace(path_b)

    # Pair ranks across runs by token-sequence signature (pid order is a
    # spawn race), same policy as the GPU paired analysis.
    a_ranks = sorted(run_a)
    b_ranks = sorted(run_b)
    if len(a_ranks) == 2 and len(b_ranks) == 2:
        direct = sum(
            x != y
            for x, y in zip(
                rank_token_signature(run_a[a_ranks[0]]),
                rank_token_signature(run_b[b_ranks[0]]),
            )
        )
        swapped = sum(
            x != y
            for x, y in zip(
                rank_token_signature(run_a[a_ranks[0]]),
                rank_token_signature(run_b[b_ranks[1]]),
            )
        )
        if swapped < direct:
            b_ranks = [b_ranks[1], b_ranks[0]]

    payload = {"a": path_a, "b": path_b, "pairs": {}}
    for pair_index, (tag_a, tag_b) in enumerate(zip(a_ranks, b_ranks)):
        recs_a = [r for r in run_a[tag_a] if r["tokens"] <= args.decode_token_threshold]
        recs_b = [r for r in run_b[tag_b] if r["tokens"] <= args.decode_token_threshold]
        n = min(len(recs_a), len(recs_b))
        mismatch = sum(recs_a[i]["tokens"] != recs_b[i]["tokens"] for i in range(n))
        print(
            f"\n== pair{pair_index}: {tag_a} vs {tag_b} "
            f"(decode steps {len(recs_a)}/{len(recs_b)}, aligned {n}, "
            f"token mismatches {mismatch}) =="
        )

        def mean(records, loc, cls):
            return sum(r["acc"][loc][cls] for r in records) / max(len(records), 1)

        table = {}
        print(
            f"  {'location.class':<24}{'A ms/step':>12}{'B ms/step':>12}{'delta':>10}"
        )
        total_a = total_b = 0.0
        for loc in LOCATIONS:
            for cls in CLASSES:
                a_val = mean(recs_a[:n], loc, cls)
                b_val = mean(recs_b[:n], loc, cls)
                total_a += a_val
                total_b += b_val
                table[f"{loc}.{cls}"] = {"a": a_val, "b": b_val, "delta": b_val - a_val}
                if max(a_val, b_val) >= 0.05:
                    print(
                        f"  {loc + '.' + cls:<24}{a_val:>12.3f}"
                        f"{b_val:>12.3f}{b_val - a_val:>10.3f}"
                    )
        window_a = sum(r["cpu_window_ms"] for r in recs_a[:n]) / max(n, 1)
        window_b = sum(r["cpu_window_ms"] for r in recs_b[:n]) / max(n, 1)
        print(
            f"  {'TOTAL accounted':<24}{total_a:>12.3f}{total_b:>12.3f}"
            f"{total_b - total_a:>10.3f}"
        )
        print(
            f"  {'cpu step window':<24}{window_a:>12.3f}{window_b:>12.3f}"
            f"{window_b - window_a:>10.3f}"
        )
        table["cpu_window"] = {
            "a": window_a,
            "b": window_b,
            "delta": window_b - window_a,
        }
        payload["pairs"][f"pair{pair_index}"] = {
            "a_rank": tag_a,
            "b_rank": tag_b,
            "aligned": n,
            "token_mismatches": mismatch,
            "mean_ms_per_step": table,
        }

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nwrote {args.json_output}")


if __name__ == "__main__":
    main()
