"""Offline goodput-under-SLO computation from saved benchmark results.

Reads the raw per-request metrics persisted by utils/benchmark_serving.py
(ttfts/tpots/e2els/successes) and evaluates goodput for an arbitrary SLO
grid, so paper SLO choices can change without re-running sweeps.

SLO derivation rule (--tpot-multipliers / --e2el-multipliers): the SLO for
multiplier k is k x the BASELINE config's low-load latency, defined as the
median across repeats of the per-run median metric at the LOWEST arrival
rate present in the baseline results. --ttft-ms adds a fixed TTFT
constraint to every derived SLO. Absolute SLOs can be given directly with
(repeatable) --slo ttft:200,tpot:100,e2el:30000 in milliseconds.

Example:
    python compute_goodput.py --model mixtral -p dpep2-deepep-ht \
        --results-root new-results/ht-paper-final --mode comm-only \
        --tpot-multipliers 1.25,1.5,2 --outdir goodput-tables
"""

import argparse
import os
import statistics

import pandas as pd

from plot_throughput import (
    LASER_MODE_CONFIG,
    MODEL_LASER_CM,
    build_paths,
    load_records_from_result_tree,
    parse_slo_arg,
)
from utils.laser_common import compute_goodput_from_record

# (metric key in --slo terms, record column of the per-run median)
_BASELINE_MEDIAN_COLUMNS = {"tpot": "median_tpot", "e2el": "median_e2el"}


def load_raw_records(sources, label: str):
    """First source with a raw result dir wins; CSVs are useless here
    because per-request lists only exist in the raw jsons."""
    for source in sources:
        raw_dir = source["raw_dir"]
        if os.path.isdir(raw_dir):
            records = load_records_from_result_tree(raw_dir)
            if records:
                return records, raw_dir
    print(f"Warning: no raw result jsons found for {label}")
    return [], None


def filter_records(records, dataset: str):
    return [
        r
        for r in records
        if r.get("arrival_rate", 0) > 0
        and dataset in str(r.get("dataset", ""))
    ]


def baseline_low_load_ms(records, metric_key: str) -> float:
    """Median across repeats of the per-run median metric (ms) at the
    lowest arrival rate."""
    column = _BASELINE_MEDIAN_COLUMNS[metric_key]
    lowest_rate = min(r["arrival_rate"] for r in records)
    values = [
        r[column]
        for r in records
        if r["arrival_rate"] == lowest_rate and r.get(column) is not None
    ]
    if not values:
        raise ValueError(
            f"No '{column}' values at arrival_rate={lowest_rate} in the "
            "baseline results; cannot derive a relative SLO"
        )
    return float(statistics.median(values))


def parse_multipliers(arg: str | None) -> list[float]:
    if not arg:
        return []
    return [float(part) for part in arg.split(",") if part.strip()]


def build_slo_grid(args, baseline_records):
    """Returns a list of (label, slo_ms dict)."""
    grid = []
    for slo_arg in args.slo or []:
        grid.append((slo_arg, parse_slo_arg(slo_arg)))

    derived = []
    for metric_key, multipliers in (
        ("tpot", parse_multipliers(args.tpot_multipliers)),
        ("e2el", parse_multipliers(args.e2el_multipliers)),
    ):
        if not multipliers:
            continue
        base_ms = baseline_low_load_ms(baseline_records, metric_key)
        print(
            f"Baseline low-load median {metric_key}: {base_ms:.2f} ms "
            f"(SLO base for multipliers {multipliers})"
        )
        for mult in multipliers:
            slo_ms = {metric_key: mult * base_ms}
            label = f"{metric_key}<={mult}x"
            if args.ttft_ms is not None:
                slo_ms["ttft"] = args.ttft_ms
                label += f",ttft<={args.ttft_ms:g}ms"
            derived.append((label, slo_ms))
    grid.extend(derived)

    if not grid:
        raise ValueError(
            "No SLOs given; use --slo and/or --tpot-multipliers/"
            "--e2el-multipliers"
        )
    return grid


def goodput_rows(config_label, records, slo_grid):
    rows = []
    rates = sorted({r["arrival_rate"] for r in records})
    for rate in rates:
        rate_records = [r for r in records if r["arrival_rate"] == rate]
        for slo_label, slo_ms in slo_grid:
            results = [
                compute_goodput_from_record(r, slo_ms) for r in rate_records
            ]
            results = [res for res in results if res is not None]
            if not results:
                continue
            rows.append(
                {
                    "config": config_label,
                    "arrival_rate": rate,
                    "slo": slo_label,
                    **{
                        f"slo_{k}_ms": round(v, 3)
                        for k, v in sorted(slo_ms.items())
                    },
                    "request_goodput": statistics.mean(
                        res["request_goodput"] for res in results
                    ),
                    "slo_attainment": statistics.mean(
                        res["slo_attainment"] for res in results
                    ),
                    "n_runs": len(results),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", required=True, choices=list(MODEL_LASER_CM))
    parser.add_argument("-p", required=True, help="Parallelism label, e.g. dpep2-deepep-ht")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--mode", default="load", choices=list(LASER_MODE_CONFIG))
    parser.add_argument("--dataset", default="gsm8k")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument(
        "--m-values",
        nargs="+",
        type=int,
        default=None,
        help="Override the model default LASER m values for result paths.",
    )
    parser.add_argument(
        "--slo",
        action="append",
        default=None,
        help="Absolute SLO in ms, e.g. 'ttft:200,tpot:100'. Repeatable.",
    )
    parser.add_argument(
        "--tpot-multipliers",
        default=None,
        help="Comma-separated multipliers of the baseline low-load median "
        "TPOT, e.g. '1.25,1.5,2'.",
    )
    parser.add_argument(
        "--e2el-multipliers",
        default=None,
        help="Comma-separated multipliers of the baseline low-load median "
        "E2E latency.",
    )
    parser.add_argument(
        "--ttft-ms",
        type=float,
        default=None,
        help="Fixed TTFT constraint (ms) added to every derived SLO.",
    )
    parser.add_argument("--outdir", default=None, help="Write a CSV here too.")
    args = parser.parse_args()

    baseline_sources, laser_sources, laser_legends = build_paths(
        args.model,
        args.p,
        args.results_root,
        args.mode,
        max_candidates=args.max_candidates,
        m_list=args.m_values,
    )

    baseline_records, origin = load_raw_records(baseline_sources, "baseline")
    baseline_records = filter_records(baseline_records, args.dataset)
    if not baseline_records:
        raise SystemExit("No baseline records; cannot proceed")
    print(f"Loaded baseline records: {origin}")

    slo_grid = build_slo_grid(args, baseline_records)

    rows = goodput_rows("baseline", baseline_records, slo_grid)
    for sources, legend in zip(laser_sources, laser_legends):
        records, origin = load_raw_records(sources, legend)
        records = filter_records(records, args.dataset)
        if not records:
            continue
        print(f"Loaded LASER records: {origin}")
        rows.extend(goodput_rows(legend, records, slo_grid))

    if not rows:
        raise SystemExit(
            "No goodput rows computed. Old result jsons lack per-request "
            "metrics; re-run sweeps with the updated benchmark client."
        )

    df = pd.DataFrame(rows)
    for slo_label in df["slo"].unique():
        subset = df[df["slo"] == slo_label]
        print(f"\n=== SLO: {slo_label} ===")
        print(
            subset.pivot_table(
                index="arrival_rate",
                columns="config",
                values=["request_goodput", "slo_attainment"],
            ).to_string(float_format="%.3f")
        )

    if args.outdir:
        os.makedirs(args.outdir, exist_ok=True)
        out_csv = os.path.join(
            args.outdir,
            f"{args.model}_{args.p}_{args.mode}_{args.dataset}_goodput.csv",
        )
        df.to_csv(out_csv, index=False)
        print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
