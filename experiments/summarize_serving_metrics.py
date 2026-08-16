#!/usr/bin/env python3
"""Per-(arm, arrival-rate) serving metrics for a run_m_sweep.py result root.

Replaces the win-table summarizer for serving sweeps: instead of computing
relative gains against a baseline arm, this reports **every key metric for
every arm at every arrival rate**, so the raw operating curve is visible and
any comparison can be made downstream.

An "arm" is one server configuration directory under the result root:

    <model_tag>-<parallelism>-results                      -> vanilla
    <model_tag>-topk-<parallelism>-results                 -> topk
    <model_tag>-laser-<mode>-<C>-<m>-<parallelism>-results -> laser (C, m)

Repeats: when an arm contains ``repeat-N`` subdirectories, ONLY those are
read and the per-metric value is aggregated across them (median by default).
Bench JSONs sitting at the arm root are ignored in that case — they are
leftovers from an earlier single-run sweep and generally come from a
different session than the repeats (verified on the 2026-08-11 tree, where
the arm-root files predate the repeats by ~19 h). An arm with no repeat
dirs falls back to its root files and is reported with n_repeats=1.

Arrival rate comes from each JSON's own ``request_rate`` field, not the
filename.

Usage:
  python summarize_serving_metrics.py full-results/serving-20260811/deepseek-gsm8k
  python summarize_serving_metrics.py full-results/serving-20260811/*-gsm8k \
      --combined-csv all_metrics.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

# (json key, column name, decimals) — the report's metric set.
METRICS: list[tuple[str, str, int]] = [
    ("output_throughput", "out_tok_s", 1),
    ("request_throughput", "req_s", 3),
    ("total_token_throughput", "tot_tok_s", 1),
    ("median_ttft_ms", "ttft_p50", 2),
    ("p99_ttft_ms", "ttft_p99", 2),
    ("median_tpot_ms", "tpot_p50", 2),
    ("p99_tpot_ms", "tpot_p99", 2),
    ("median_itl_ms", "itl_p50", 2),
    ("p99_itl_ms", "itl_p99", 2),
    ("median_e2el_ms", "e2el_p50", 1),
    ("p99_e2el_ms", "e2el_p99", 1),
    ("mean_prefill_time_ms", "prefill_ms", 2),
    ("mean_decode_time_ms", "decode_ms", 1),
    ("mean_queue_time_ms", "queue_ms", 3),
    ("mean_kv_cache_usage_perc", "kv_usage", 4),
    ("completed", "completed", 0),
    ("sent_requests", "sent", 0),
    ("duration", "duration_s", 1),
]

# Metrics rendered as an arm x arrival-rate matrix in the markdown report.
MATRIX_METRICS = [
    ("tpot_p50", "Median TPOT (ms) — lower is better"),
    ("tpot_p99", "p99 TPOT (ms)"),
    ("ttft_p50", "Median TTFT (ms)"),
    ("ttft_p99", "p99 TTFT (ms)"),
    ("itl_p50", "Median ITL (ms)"),
    ("itl_p99", "p99 ITL (ms)"),
    ("e2el_p50", "Median end-to-end latency (ms)"),
    ("out_tok_s", "Output throughput (tok/s) — higher is better"),
    ("req_s", "Request throughput (req/s)"),
    ("tot_tok_s", "Total token throughput (tok/s)"),
    ("completed", "Completed requests"),
    ("duration_s", "Measured window (s)"),
]

ARM_RE = re.compile(
    r"^(?P<model>.+?)"
    r"(?:-laser-(?P<mode>[a-z0-9-]+?)-(?P<candidates>\d+)-(?P<m>\d+)"
    r"|-(?P<topk>topk))?"
    r"-(?P<parallelism>[a-z0-9-]*)-results$"
)


def classify_arm(dir_name: str) -> dict[str, Any] | None:
    """Parse an arm directory name into (kind, m, max_candidates, mode)."""
    match = ARM_RE.match(dir_name)
    if not match:
        return None
    if match.group("m") is not None:
        return {
            "kind": "laser",
            "mode": match.group("mode"),
            "max_candidates": int(match.group("candidates")),
            "m": int(match.group("m")),
        }
    if match.group("topk"):
        return {"kind": "topk", "mode": "", "max_candidates": None, "m": None}
    return {"kind": "vanilla", "mode": "", "max_candidates": None, "m": None}


def arm_label(info: dict[str, Any]) -> str:
    if info["kind"] == "laser":
        return f"m{info['m']}"
    return info["kind"]


def sort_key(info: dict[str, Any]) -> tuple[int, int]:
    order = {"vanilla": 0, "topk": 1, "laser": 2}
    return (order.get(info["kind"], 3), info["m"] if info["m"] is not None else -1)


def repeat_files(arm_dir: Path) -> tuple[list[list[Path]], bool]:
    """Bench JSONs grouped per repeat; True when repeat-N dirs were used."""
    repeats = sorted(
        (d for d in arm_dir.glob("repeat-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[-1]),
    )
    if repeats:
        return [sorted(d.glob("bench_*.json")) for d in repeats], True
    return [sorted(arm_dir.glob("bench_*.json"))], False


def aggregate(values: list[float], how: str) -> float | None:
    if not values:
        return None
    if how == "mean":
        return statistics.fmean(values)
    return statistics.median(values)


def collect(result_root: Path, how: str) -> tuple[list[dict[str, Any]], list[str]]:
    """One row per (arm, arrival rate); plus warnings worth surfacing."""
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    arms: list[tuple[dict[str, Any], Path]] = []
    for path in sorted(result_root.iterdir()):
        if not path.is_dir() or not path.name.endswith("-results"):
            continue
        info = classify_arm(path.name)
        if info is None:
            warnings.append(f"unparsed arm directory: {path.name}")
            continue
        arms.append((info, path))

    for info, arm_dir in sorted(arms, key=lambda item: sort_key(item[0])):
        groups, used_repeats = repeat_files(arm_dir)
        if not used_repeats:
            warnings.append(
                f"{arm_dir.name}: no repeat-* dirs; using arm-root JSONs (n=1)"
            )
        # arrival rate -> list of per-repeat payloads
        by_rate: dict[float, list[dict[str, Any]]] = {}
        for group in groups:
            for path in group:
                try:
                    payload = json.loads(path.read_text())
                except json.JSONDecodeError:
                    warnings.append(f"unreadable JSON: {path}")
                    continue
                rate = payload.get("request_rate")
                if rate is None:
                    warnings.append(f"no request_rate: {path}")
                    continue
                by_rate.setdefault(float(rate), []).append(payload)

        for rate in sorted(by_rate):
            payloads = by_rate[rate]
            row: dict[str, Any] = {
                "result_root": result_root.name,
                "arm": arm_label(info),
                "kind": info["kind"],
                "mode": info["mode"],
                "max_candidates": info["max_candidates"],
                "m": info["m"],
                "arrival_rate": rate,
                "n_repeats": len(payloads),
                "repeat_source": "repeat-dirs" if used_repeats else "arm-root",
            }
            for key, column, _ in METRICS:
                values = [
                    float(p[key])
                    for p in payloads
                    if isinstance(p.get(key), (int, float))
                ]
                row[column] = aggregate(values, how)
            # Spread of the headline metric across repeats: stability check.
            tpots = [
                float(p["median_tpot_ms"])
                for p in payloads
                if isinstance(p.get("median_tpot_ms"), (int, float))
            ]
            row["tpot_p50_spread"] = (max(tpots) - min(tpots)) if tpots else None
            rows.append(row)

        incomplete = {
            rate for rate, payloads in by_rate.items() if len(payloads) != len(groups)
        }
        if incomplete:
            warnings.append(
                f"{arm_dir.name}: uneven repeat coverage at arrival rates "
                + ", ".join(str(r) for r in sorted(incomplete))
            )
    return rows, warnings


def decimals_for(column: str) -> int:
    for _, name, places in METRICS:
        if name == column:
            return places
    return 2


def render(rows: list[dict[str, Any]], warnings: list[str], how: str) -> str:
    root = rows[0]["result_root"] if rows else "(no data)"
    arms = sorted(
        {r["arm"] for r in rows},
        key=lambda a: (0, -1) if a in ("vanilla", "topk") else (1, int(a[1:])),
    )
    arms = [a for a in ("vanilla", "topk") if a in arms] + [
        a for a in arms if a not in ("vanilla", "topk")
    ]
    rates = sorted({r["arrival_rate"] for r in rows})
    index = {(r["arm"], r["arrival_rate"]): r for r in rows}

    out: list[str] = []
    out.append(f"# Serving metrics — {root}")
    out.append("")
    n_values = sorted({r["n_repeats"] for r in rows})
    out.append(
        f"Arms: {', '.join(arms)}. Arrival rates: "
        f"{', '.join(str(r) for r in rates)}. "
        f"Repeats per cell: {'/'.join(str(n) for n in n_values)} "
        f"(aggregated by {how})."
    )
    out.append("")
    if warnings:
        out.append("> **Warnings**")
        for warning in warnings:
            out.append(f"> - {warning}")
        out.append("")

    for column, title in MATRIX_METRICS:
        places = decimals_for(column)
        out.append(f"## {title}")
        out.append("")
        out.append("| arm | " + " | ".join(f"ar{r:g}" for r in rates) + " |")
        out.append("|---" * (len(rates) + 1) + "|")
        for arm in arms:
            cells = []
            for rate in rates:
                row = index.get((arm, rate))
                value = row.get(column) if row else None
                cells.append("—" if value is None else f"{value:.{places}f}")
            out.append(f"| {arm} | " + " | ".join(cells) + " |")
        out.append("")

    out.append("## Repeat stability (max-min of median TPOT across repeats, ms)")
    out.append("")
    out.append("| arm | " + " | ".join(f"ar{r:g}" for r in rates) + " |")
    out.append("|---" * (len(rates) + 1) + "|")
    for arm in arms:
        cells = []
        for rate in rates:
            row = index.get((arm, rate))
            value = row.get("tpot_p50_spread") if row else None
            cells.append("—" if value is None else f"{value:.2f}")
        out.append(f"| {arm} | " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_roots", nargs="+", type=Path)
    parser.add_argument(
        "--repeat-agg",
        choices=("median", "mean"),
        default="median",
        help="How to combine repeats of the same (arm, arrival rate).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where per-root reports go (default: <result-root>/summaries).",
    )
    parser.add_argument(
        "--combined-csv",
        type=Path,
        default=None,
        help="Also write every root's rows into one CSV at this path.",
    )
    args = parser.parse_args()

    combined: list[dict[str, Any]] = []
    for result_root in args.result_roots:
        root = result_root.resolve()
        if not root.is_dir():
            print(f"[skip] not a directory: {root}")
            continue
        rows, warnings = collect(root, args.repeat_agg)
        if not rows:
            print(f"[skip] no bench results under {root}")
            continue
        combined.extend(rows)

        outdir = args.output_dir or (root / "summaries")
        outdir.mkdir(parents=True, exist_ok=True)
        csv_path = outdir / f"{root.name}_metrics.csv"
        md_path = outdir / f"{root.name}_metrics.md"
        write_csv(rows, csv_path)
        md_path.write_text(render(rows, warnings, args.repeat_agg), encoding="utf-8")
        for warning in warnings:
            print(f"[warn] {root.name}: {warning}")
        print(f"wrote {csv_path}")
        print(f"wrote {md_path}")

    if args.combined_csv and combined:
        write_csv(combined, args.combined_csv)
        print(f"wrote {args.combined_csv}")


if __name__ == "__main__":
    main()
