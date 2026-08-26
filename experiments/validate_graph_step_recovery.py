#!/usr/bin/env python
"""A/B the GPU-projected and CPU-recovered step paths on one trace.

The CPU-recovery path (``load_cpu_step_ranges``) exists because under CUDA
graph replay with ``--cuda-graph-trace=node`` the ``vllm_moe_step`` NVTX range
encloses only a ``cudaGraphLaunch``.  Nsight does not trace graphs as a whole
at node granularity, so that range has no GPU operation to project onto and is
absent from ``nvtx_gpu_proj_trace`` entirely -- while the *phase* ranges
survive via ``CUDA_GRAPH_NODE_EVENTS``/``graphNodeId``.

That recovery is only trustworthy if, on a trace where BOTH paths work, they
agree.  This script takes such a trace, runs:

  A. the normal path -- projected steps straight from nvtx_gpu_proj_trace
  B. the recovery path -- projected steps DISCARDED and replaced with
     CPU-side NVTX steps

feeds each into the same ``load_graph_phase_rows`` (so the association goes
through the GraphLaunch correlationId in both cases), and compares per step:

    seq, num_tokens
    per phase in {dispatch, compute, combine}: count, GPU start, GPU end,
    duration

Any disagreement means the recovered steps are not interchangeable with the
projected ones and the recovery must not be trusted.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_time_breakdown import (  # noqa: E402
    discover_report_series,
    ensure_sqlite,
    load_cpu_step_ranges,
    load_graph_phase_rows,
    load_projected_ranges,
)

PHASES = ("dispatch", "compute", "combine")


def summarize(rows_by_tag: dict[str, list[dict[str, Any]]]) -> dict:
    """Collapse graph phase rows to {(tag, seq): {phase: (n, start, end)}}."""
    out: dict[tuple[str, int], dict[str, list[int]]] = defaultdict(dict)
    for tag, rows in rows_by_tag.items():
        for row in rows:
            if row.get("kind") != "moe_phase":
                continue
            key = (tag, int(row["seq"]))
            phase = str(row["phase"])
            start = int(row["gpu_start_ns"])
            end = int(row["gpu_end_ns"])
            ops = int(row["gpu_ops"])
            slot = out[key].get(phase)
            if slot is None:
                out[key][phase] = [ops, start, end]
            else:
                slot[0] += ops
                slot[1] = min(slot[1], start)
                slot[2] = max(slot[2], end)
    return out


def tokens_by_step(ranges) -> dict[tuple[str, int], int | None]:
    from analyze_time_breakdown import _indexed_steps

    return {
        (tag, seq): step.num_tokens for tag, seq, step in _indexed_steps(ranges)
    }


def run(report: Path, nsys_bin: str) -> dict:
    sqlite_path = ensure_sqlite(str(report), nsys_bin)
    series = [ensure_sqlite(str(c), nsys_bin) for c in discover_report_series(str(report))]
    if sqlite_path not in series:
        series.append(sqlite_path)

    projected = load_projected_ranges(sqlite_path, nsys_bin)
    n_proj_steps = sum(1 for r in projected if r.kind == "step")
    n_proj_phases = sum(1 for r in projected if r.kind == "phase")
    cpu_steps = load_cpu_step_ranges(sqlite_path)
    if not cpu_steps:
        for candidate in series:
            cpu_steps = load_cpu_step_ranges(candidate)
            if cpu_steps:
                break

    report_out: dict[str, Any] = {
        "trace": str(report),
        "projected_steps": n_proj_steps,
        "projected_phases": n_proj_phases,
        "cpu_recovered_steps": len(cpu_steps),
    }
    if n_proj_steps == 0:
        report_out["skipped"] = "no GPU-projected steps; nothing to compare against"
        return report_out
    if not cpu_steps:
        report_out["skipped"] = "no CPU-side step ranges recoverable"
        return report_out

    # A: projected steps as-is.  B: projected steps replaced by CPU-recovered.
    rows_a, _, _, _, diag_a = load_graph_phase_rows(sqlite_path, projected, series)
    ranges_b = [r for r in projected if r.kind != "step"] + list(cpu_steps)
    rows_b, _, _, _, diag_b = load_graph_phase_rows(sqlite_path, ranges_b, series)

    a, b = summarize(rows_a), summarize(rows_b)
    tok_a, tok_b = tokens_by_step(projected), tokens_by_step(ranges_b)

    keys = sorted(set(a) | set(b))
    mismatches: list[dict] = []
    identical = 0
    for key in keys:
        pa, pb = a.get(key), b.get(key)
        problems = []
        if pa is None or pb is None:
            problems.append("step present in only one path")
        else:
            if tok_a.get(key) != tok_b.get(key):
                problems.append(
                    f"num_tokens {tok_a.get(key)} vs {tok_b.get(key)}"
                )
            for phase in PHASES:
                va, vb = pa.get(phase), pb.get(phase)
                if va is None and vb is None:
                    continue
                if va is None or vb is None:
                    problems.append(f"{phase}: present in only one path")
                    continue
                if va[0] != vb[0]:
                    problems.append(f"{phase}.count {va[0]} vs {vb[0]}")
                if va[1] != vb[1]:
                    problems.append(f"{phase}.gpu_start {va[1]} vs {vb[1]}")
                if va[2] != vb[2]:
                    problems.append(f"{phase}.gpu_end {va[2]} vs {vb[2]}")
        if problems:
            mismatches.append({"step": f"{key[0]}#{key[1]}", "problems": problems})
        else:
            identical += 1

    per_step_counts = [len(v) for v in b.values()]
    report_out.update(
        {
            "steps_compared": len(keys),
            "identical_steps": identical,
            "mismatched_steps": len(mismatches),
            "mismatches": mismatches[:25],
            "diagnostics_projected_path": diag_a,
            "diagnostics_recovered_path": diag_b,
            "phases_per_step_recovered": {
                "min": min(per_step_counts) if per_step_counts else 0,
                "median": statistics.median(per_step_counts) if per_step_counts else 0,
                "max": max(per_step_counts) if per_step_counts else 0,
            },
        }
    )
    return report_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--nsys-bin", default="nsys")
    parser.add_argument("--json-output", type=Path, default=None)
    parser.add_argument(
        "--stop-after-first-comparable",
        action="store_true",
        help="Stop once a trace with GPU-projected steps has been compared.",
    )
    args = parser.parse_args()

    results = []
    for report in args.reports:
        print(f"\n=== {report}", flush=True)
        try:
            result = run(report, args.nsys_bin)
        except Exception as exc:  # noqa: BLE001
            result = {"trace": str(report), "error": f"{type(exc).__name__}: {exc}"}
        results.append(result)
        for key in (
            "projected_steps",
            "projected_phases",
            "cpu_recovered_steps",
            "steps_compared",
            "identical_steps",
            "mismatched_steps",
            "skipped",
            "error",
        ):
            if key in result:
                print(f"  {key}: {result[key]}", flush=True)
        for block in ("diagnostics_recovered_path", "phases_per_step_recovered"):
            if block in result:
                print(f"  {block}: {json.dumps(result[block])}", flush=True)
        for mismatch in result.get("mismatches", []):
            print(f"  MISMATCH {mismatch['step']}: {'; '.join(mismatch['problems'])}", flush=True)
        if args.stop_after_first_comparable and "steps_compared" in result:
            break

    if args.json_output:
        args.json_output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nwrote {args.json_output}")

    comparable = [r for r in results if "steps_compared" in r]
    if not comparable:
        print("\nNO COMPARABLE TRACE FOUND (none had GPU-projected steps)")
        raise SystemExit(2)
    bad = sum(r["mismatched_steps"] for r in comparable)
    print(
        f"\nVERDICT: {sum(r['identical_steps'] for r in comparable)} identical, "
        f"{bad} mismatched across {len(comparable)} trace(s)"
    )
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
