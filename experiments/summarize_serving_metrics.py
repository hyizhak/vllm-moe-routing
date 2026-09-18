#!/usr/bin/env python3
"""Per-(arm, arrival-rate) serving metrics for a run_m_sweep.py result root.

Replaces the win-table summarizer for serving sweeps: instead of computing
relative gains against a baseline arm, this reports **every key metric for
every arm at every arrival rate**, so the raw operating curve is visible and
any comparison can be made downstream.

An "arm" is one server configuration directory under the result root:

    <model_tag>-<parallelism>-results                      -> vanilla
    <model_tag>-topk-<parallelism>-results                 -> topk
    <model_tag>-grouped-<G>-<K>-<parallelism>-results      -> grouped topk (G, K)
    <model_tag>-laser-<mode>-<C>-<m>-<parallelism>-results -> laser (C, m)
    <model_tag>-baseline-<tag>-<parallelism>-results       -> published baseline (tag)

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
    r"|-(?P<topk>topk)"
    r"|-grouped-(?P<ngroup>\d+)-(?P<kgroup>\d+)"
    r"|-baseline-(?P<baseline>[a-z0-9._]+))?"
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
    if match.group("ngroup"):
        return {
            "kind": "grouped",
            "mode": f"grouped-{match.group('ngroup')}-{match.group('kgroup')}",
            "max_candidates": None,
            "m": None,
        }
    if match.group("baseline"):
        # run_m_sweep --baseline-arm: Ada-K / SERE / Capacity-Aware arm; the
        # tag is hyphen-free, which is what makes this split unambiguous.
        return {
            "kind": "baseline",
            "mode": match.group("baseline"),
            "max_candidates": None,
            "m": None,
        }
    return {"kind": "vanilla", "mode": "", "max_candidates": None, "m": None}


def arm_label(info: dict[str, Any], qualify_laser: bool = False) -> str:
    """Row label. LASER arms are ``m<M>``; when a root holds more than one
    LASER variant (e.g. comm-only and pb-only side by side) the label carries
    the variant too (``comm-m22`` / ``pb-m22``), otherwise the two would
    collapse onto one row of the matrix tables."""
    if info["kind"] == "laser":
        if qualify_laser:
            mode = info["mode"]
            short = mode[: -len("-only")] if mode.endswith("-only") else mode
            return f"{short}-m{info['m']}"
        return f"m{info['m']}"
    if info["kind"] in ("grouped", "baseline"):
        return info["mode"]
    return info["kind"]


def sort_key(info: dict[str, Any]) -> tuple[int, int]:
    order = {"vanilla": 0, "topk": 1, "grouped": 2, "baseline": 3, "laser": 4}
    return (order.get(info["kind"], 4), info["m"] if info["m"] is not None else -1)


def clean_bench_files(directory: Path) -> list[Path]:
    """Bench JSONs excluding health-gate quarantined windows (renamed to
    ``*.contaminatedN.json`` before their re-run)."""
    return sorted(
        path
        for path in directory.glob("bench_*.json")
        if ".contaminated" not in path.name
    )


def repeat_files(arm_dir: Path) -> tuple[list[list[Path]], bool]:
    """Bench JSONs grouped per repeat; True when repeat-N dirs were used."""
    repeats = sorted(
        (d for d in arm_dir.glob("repeat-*") if d.is_dir()),
        key=lambda d: int(d.name.split("-")[-1]),
    )
    if repeats:
        return [clean_bench_files(d) for d in repeats], True
    return [clean_bench_files(arm_dir)], False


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

    laser_modes = {info["mode"] for info, _ in arms if info["kind"] == "laser"}
    qualify_laser = len(laser_modes) > 1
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
                if payload.get("health_contaminated"):
                    # The health gate re-ran this window once and the node was
                    # still degraded, so run_sweep kept the retry under the
                    # plain name but flagged it. Same verdict as a renamed
                    # *.contaminated*.json: it does not enter the aggregate.
                    warnings.append(
                        f"{arm_dir.name}/{path.parent.name}/{path.name}: "
                        "health_contaminated=true (kept retry) -- excluded"
                    )
                    continue
                by_rate.setdefault(float(rate), []).append(payload)

        for rate in sorted(by_rate):
            payloads = by_rate[rate]
            row: dict[str, Any] = {
                "result_root": result_root.name,
                "arm": arm_label(info, qualify_laser),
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


def arm_order(label: str) -> tuple[int, str, int]:
    """Table order: vanilla/topk, grouped, published baselines (by tag),
    then LASER m arms by m."""
    if label in ("vanilla", "topk"):
        return (0, label, -1)
    if label.startswith("grouped"):
        return (1, label, -1)
    m_match = re.fullmatch(r"(?:(?P<mode>[a-z][a-z-]*)-)?m(?P<m>\d+)", label)
    if m_match:
        return (3, m_match.group("mode") or "", int(m_match.group("m")))
    return (2, label, -1)


def render(rows: list[dict[str, Any]], warnings: list[str], how: str) -> str:
    root = rows[0]["result_root"] if rows else "(no data)"
    arms = sorted({r["arm"] for r in rows}, key=arm_order)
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
