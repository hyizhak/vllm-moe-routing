"""Write a markdown A/B summary per model x dataset from a serving sweep.

The text companion to plot_throughput.py: same --model/--p/--dataset/--mode
arguments, same result-tree discovery (build_paths + the shared record loader),
so any recipe that draws figures can emit the numbers behind them by swapping
the script name.

Three campaign conventions are baked in, because getting them wrong has
silently produced wrong headlines before:

1. WHOLE-DURATION METRICS ONLY. `output_throughput`, `mean_tpot_ms`,
   `p99_itl_ms`, `mean_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`
   -- never their `steady_*` counterparts, and no gating on
   `steady_state_valid` or drift. Both arms are driven by the same client at
   the same rate, so they drift together and drift does not bias the A/B;
   gating on it discards past-the-knee rungs by construction, which is exactly
   where the gain often lives.
2. comparable() IS THE GATE. Requests dropped, arms handed different offered
   work, or a contaminated health probe make a per-token comparison
   meaningless. Same definition as ~/analysis/decompose.py.
3. degenerate() ROWS ARE FLAGGED AND EXCLUDED FROM AGGREGATES. Prefill and
   decode inflated >=25% together is a load-triggered engine state, not the
   routing op's cost -- the probe on those same servers is within 4% of
   vanilla. They stay in the per-rung table, marked, so nothing is hidden.

Per-rung rows are never dropped from the tables: gates annotate, aggregates
respect them.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from datetime import datetime, timezone

import pandas as pd

from plot_throughput import (
    build_paths,
    filter_result_table,
    load_first_available_result_table,
    parse_int_items,
    parse_slo_arg,
)
from utils.laser_common import LASER_MODE_CONFIG
from utils.laser_common import THROUGHPUT_MODEL_LASER_CM as MODEL_LASER_CM

# Column names as the shared loader exposes them: it strips a leading "mean_"
# and a trailing "_ms", so mean_tpot_ms -> tpot and p99_itl_ms -> p99_itl.
THROUGHPUT_COL = "output_throughput"

# (column, heading, "lower is better")
# ACHIEVED request throughput (completed requests / duration). REPORTED, not
# gated and not part of the clean-sweep criterion: past the knee the offered
# rate stops describing the operating point, and two arms at the same offered
# ar can deliver materially different load -- a LASER arm delivering LESS work
# over a LONGER window will show a lower TPOT for that reason alone. Reading
# this column beside dTPOT is what separates a real win from a load mismatch.
# Measured example: deepseek n4x2 gsm8k ar=120 read dTPOT +14.3% at -21.5%
# achieved throughput and +41 s duration, while every qwen rung matched within
# 0.7% and its gains stand.
LOAD_COL = "request_throughput"

METRICS = [
    (THROUGHPUT_COL, "tput", False),
    (LOAD_COL, "ach req/s", False),
    ("tpot", "TPOT", True),
    ("itl", "ITL", True),
    ("p99_itl", "p99 ITL", True),
    ("median_ttft", "med TTFT", True),
    ("e2el", "e2el", True),
    ("p99_tpot", "p99 TPOT", True),
]

# The clean-sweep criterion: throughput not worse AND every latency metric
# better. Deliberately the same seven quantities used to curate
# serving-20260827-qwen235b-cleansweep.
SWEEP_LATENCY_COLS = ["tpot", "itl", "p99_itl", "median_ttft", "e2el", "p99_tpot"]

DEGENERATE_THRESHOLD_PCT = 25.0


def pct(new: float | None, old: float | None) -> float | None:
    """Percent change, or None when either side is missing or the base is 0."""
    if new is None or old is None:
        return None
    if pd.isna(new) or pd.isna(old) or not old:
        return None
    return 100.0 * (new / old - 1.0)


def fmt(value: float | None, places: int = 2, signed: bool = False) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.{places}f}" if signed else f"{value:.{places}f}"


def truthy(value) -> bool:
    return str(value).strip().lower() == "true"


def comparable(base: pd.Series, laser: pd.Series) -> tuple[bool, str]:
    """Did the two arms actually do the same work? Returns (ok, reason)."""
    vs, ls = base.get("sent_requests"), laser.get("sent_requests")
    vc, lc = base.get("completed"), laser.get("completed")
    if any(v is None or pd.isna(v) for v in (vs, ls, vc, lc)) or not vs or not ls:
        return False, "missing sent/completed"
    if vc < 0.99 * vs:
        return False, f"baseline dropped requests ({vc:.0f}/{vs:.0f})"
    if lc < 0.99 * ls:
        return False, f"laser dropped requests ({lc:.0f}/{ls:.0f})"
    if abs(ls - vs) / vs > 0.05:
        return False, f"different offered work (sent {vs:.0f} vs {ls:.0f})"
    if truthy(base.get("health_contaminated")) or truthy(
        laser.get("health_contaminated")
    ):
        return False, "health-contaminated"
    return True, ""


def degenerate(base: pd.Series, laser: pd.Series) -> bool:
    """Prefill AND decode both inflated >=25%: a load-triggered engine state."""
    dp = pct(laser.get("prefill_time"), base.get("prefill_time"))
    dd = pct(laser.get("decode_time"), base.get("decode_time"))
    if dp is None or dd is None:
        return False
    return dp >= DEGENERATE_THRESHOLD_PCT and dd >= DEGENERATE_THRESHOLD_PCT


def probe_cost(row: pd.Series) -> float | None:
    """Routing-op overhead the idle probe measured, in ms/token."""
    post, baseline = row.get("probe_post_tpot"), row.get("probe_baseline_tpot")
    if post is None or baseline is None or pd.isna(post) or pd.isna(baseline):
        return None
    return float(post) - float(baseline)


def clean_sweep(deltas: dict[str, float | None], tput_tolerance: float = 0.0) -> bool:
    """Throughput not worse AND every latency metric better.

    `tput_tolerance` in percent loosens "not worse" -- 0.0 is the strict
    definition the curated clean-sweep set used, but a rung sitting at
    -0.06% throughput is inside run-to-run noise, so pass e.g. 0.5 to stop
    noise alone from disqualifying an otherwise unanimous rung.
    """
    tput = deltas.get(THROUGHPUT_COL)
    if tput is None or tput < -abs(tput_tolerance):
        return False
    for col in SWEEP_LATENCY_COLS:
        value = deltas.get(col)
        if value is None or value >= 0:
            return False
    return True


def one_row_per_rate(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Collapse repeats to their mean so a rung is one row.

    n>1 is rare in this campaign; when it happens, averaging the repeats is
    what the plotter's own error bands are computed around.
    """
    if df.empty:
        return df
    numeric = df.select_dtypes(include="number").columns.tolist()
    passthrough = [c for c in ("health_contaminated",) if c in df.columns]
    grouped = df.groupby("arrival_rate", as_index=False)
    out = grouped[numeric].mean()
    for col in passthrough:
        # A rung is contaminated if ANY of its repeats was.
        flags = grouped[col].apply(lambda s: any(truthy(v) for v in s))
        out[col] = flags[col].values if isinstance(flags, pd.DataFrame) else flags.values
    repeats = grouped.size().rename(columns={"size": "n_repeats"})
    out = out.merge(repeats, on="arrival_rate")
    if (out["n_repeats"] > 1).any():
        print(f"[{label}] averaged repeats per rung: "
              f"{dict(zip(out['arrival_rate'], out['n_repeats']))}")
    return out


def build_rungs(base: pd.DataFrame, laser: pd.DataFrame,
                tput_tolerance: float = 0.0) -> list[dict]:
    """Pair the two arms by arrival rate and compute every delta."""
    rungs = []
    base_by_rate = {row["arrival_rate"]: row for _, row in base.iterrows()}
    for _, lrow in laser.iterrows():
        rate = lrow["arrival_rate"]
        brow = base_by_rate.get(rate)
        if brow is None:
            rungs.append({"rate": rate, "unpaired": True})
            continue
        deltas = {col: pct(lrow.get(col), brow.get(col)) for col, _, _ in METRICS}
        ok, reason = comparable(brow, lrow)
        rungs.append({
            "rate": rate,
            "unpaired": False,
            "base": brow,
            "laser": lrow,
            "deltas": deltas,
            "comparable": ok,
            "reason": reason,
            "degenerate": degenerate(brow, lrow),
            "sweep": clean_sweep(deltas, tput_tolerance),
            "probe_base": probe_cost(brow),
            "probe_laser": probe_cost(lrow),
        })
    return sorted(rungs, key=lambda r: r["rate"])


def git_head(repo_root: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def render(args, m_value, base, laser, laser_legend, sources) -> list[str]:
    rungs = build_rungs(base, laser, args.sweep_tput_tolerance)
    paired = [r for r in rungs if not r["unpaired"]]
    usable = [r for r in paired if r["comparable"] and not r["degenerate"]]

    lines = [f"## {laser_legend} vs baseline", ""]
    if not paired:
        lines += ["No rung was present in both arms.", ""]
        return lines

    lines += [
        f"- rungs: {len(paired)} paired"
        f" | {sum(r['comparable'] for r in paired)} comparable"
        f" | {sum(r['degenerate'] for r in paired)} degenerate"
        f" | {len(usable)} counted in the aggregate",
        f"- clean sweeps (throughput not worse"
        + (f" within {args.sweep_tput_tolerance:g}%"
           if args.sweep_tput_tolerance else "")
        + f" and all {len(SWEEP_LATENCY_COLS)} latency metrics better):"
        f" {sum(r['sweep'] for r in usable)}/{len(usable)}",
        "",
        "### Deltas (laser - baseline, %)",
        "",
    ]

    header = ["ar"] + [h for _, h in [(c, h) for c, h, _ in METRICS]] + ["flags"]
    rows = []
    for r in rungs:
        if r["unpaired"]:
            rows.append([fmt(r["rate"], 0)] + ["n/a"] * len(METRICS) + ["UNPAIRED"])
            continue
        flags = []
        if not r["comparable"]:
            flags.append(f"NOT-COMPARABLE ({r['reason']})")
        if r["degenerate"]:
            flags.append("DEGENERATE")
        if r["sweep"]:
            flags.append("clean-sweep")
        rows.append(
            [fmt(r["rate"], 0)]
            + [fmt(r["deltas"][col], 2, signed=True) for col, _, _ in METRICS]
            + ["; ".join(flags) or "-"]
        )
    lines += md_table(header, rows) + [""]

    lines += ["### Absolute", "",
              "b = baseline, l = laser. Probe = idle-probe routing overhead, "
              "ms/token.", ""]
    abs_header = ["ar", "n", "tput b", "tput l", "TPOT b", "TPOT l",
                  "p99 ITL b", "p99 ITL l", "medTTFT b", "medTTFT l",
                  "probe b", "probe l"]
    abs_rows = []
    for r in paired:
        b, l = r["base"], r["laser"]
        abs_rows.append([
            fmt(r["rate"], 0), fmt(l.get("n_repeats", 1), 0),
            fmt(b[THROUGHPUT_COL], 1), fmt(l[THROUGHPUT_COL], 1),
            fmt(b["tpot"]), fmt(l["tpot"]),
            fmt(b["p99_itl"], 1), fmt(l["p99_itl"], 1),
            fmt(b["median_ttft"], 1), fmt(l["median_ttft"], 1),
            fmt(r["probe_base"]), fmt(r["probe_laser"]),
        ])
    lines += md_table(abs_header, abs_rows) + [""]

    if usable:
        lines += ["### Aggregate over comparable, non-degenerate rungs", ""]
        agg_rows = []
        for col, head, lower_better in METRICS:
            values = [r["deltas"][col] for r in usable
                      if r["deltas"][col] is not None]
            if not values:
                agg_rows.append([head, "n/a", "n/a", "n/a", "n/a"])
                continue
            series = pd.Series(values)
            better = sum(v < 0 for v in values) if lower_better else \
                sum(v > 0 for v in values)
            # "best" is the most favourable delta, which is the MINIMUM for a
            # lower-is-better metric and the MAXIMUM for throughput.
            best = series.min() if lower_better else series.max()
            worst = series.max() if lower_better else series.min()
            agg_rows.append([
                head, fmt(series.median(), 2, signed=True),
                fmt(best, 2, signed=True), fmt(worst, 2, signed=True),
                f"{better}/{len(values)}",
            ])
        lines += md_table(
            ["metric", "median", "best", "worst", "rungs better"], agg_rows
        ) + [""]
    else:
        lines += ["_No rung is both comparable and non-degenerate, so no "
                  "aggregate is reported._", ""]

    lines += ["<details><summary>Source directories</summary>", ""]
    lines += [f"- baseline: `{sources['baseline']}`",
              f"- laser: `{sources['laser']}`", "", "</details>", ""]
    return lines


def main():
    parser = argparse.ArgumentParser(
        description="Markdown A/B summary for one model x dataset x LASER mode."
    )
    parser.add_argument("--model", required=True, choices=list(MODEL_LASER_CM))
    parser.add_argument("--p", required=True, help="Parallelism suffix label")
    parser.add_argument("--dataset", default="gsm8k")
    parser.add_argument("--mode", choices=list(LASER_MODE_CONFIG), default="laser")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--outdir", default="summaries")
    parser.add_argument(
        "--baseline-kind", choices=["auto", "vanilla", "topk"], default="auto"
    )
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--m-values", nargs="+", default=None)
    parser.add_argument(
        "--x-axis", default="arrival_rate",
        help="Sweep variable to pair rungs on (as in plot_throughput.py).",
    )
    parser.add_argument(
        "--sweep-tput-tolerance", type=float, default=0.0,
        help="Percent of throughput regression still counted as 'not worse' "
             "for the clean-sweep flag. Default 0.0 = the strict definition "
             "used to curate the qwen235b clean-sweep set.",
    )
    parser.add_argument("--slo", default=None, help="e.g. 'ttft:200,tpot:100'")
    parser.add_argument(
        "--outfile", default=None,
        help="Override the output path. Default: "
             "<outdir>/<model>_<p>_<dataset>_<mode tag>.md, matching the "
             "plotter's figure stems.",
    )
    parser.add_argument(
        "--title", default=None, help="Override the H1 title."
    )
    args = parser.parse_args()

    m_values = parse_int_items(args.m_values)
    slo_ms = parse_slo_arg(args.slo)
    baseline_sources, laser_sources, laser_legends = build_paths(
        args.model, args.p, args.results_root, args.mode,
        baseline_kind=args.baseline_kind,
        max_candidates=args.max_candidates,
        m_list=m_values,
    )
    plotted_m = m_values if m_values is not None else MODEL_LASER_CM[args.model]["m_list"]

    baseline_raw, baseline_origin = load_first_available_result_table(
        baseline_sources, "baseline", prefer_raw=slo_ms is not None
    )
    baseline = filter_result_table(
        baseline_raw, args.dataset, slo_ms=slo_ms, x_column=args.x_axis
    )
    if baseline.empty:
        raise ValueError(f"No baseline rows matched dataset '{args.dataset}'")
    baseline = one_row_per_rate(baseline, "baseline")

    c = args.max_candidates if args.max_candidates is not None \
        else MODEL_LASER_CM[args.model]["c"]
    filename_tag = LASER_MODE_CONFIG[args.mode]["filename_tag"]
    title = args.title or (
        f"{args.model} / {args.dataset} / {args.p} / "
        f"{LASER_MODE_CONFIG[args.mode].get('folder_prefix', args.mode)}"
    )

    lines = [
        f"# {title}",
        "",
        f"- generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- model: `{args.model}` | dataset filter: `{args.dataset}` | "
        f"parallelism: `{args.p}`",
        f"- LASER mode: `{args.mode}` | max_candidates C={c} | "
        f"m values: {', '.join(str(m) for m in plotted_m)}",
        f"- baseline kind: `{args.baseline_kind}` | paired on: `{args.x_axis}`",
        f"- results root: `{args.results_root}`",
        f"- repo HEAD: `{git_head(os.path.dirname(os.path.abspath(__file__)) + '/..')}`",
        "",
        "Metrics are the benchmark's DEFAULT whole-duration ones "
        "(`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, "
        "`median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their "
        "`steady_*` counterparts, and no gating on `steady_state_valid` or "
        "drift. Rungs are gated by `comparable()` and flagged by "
        "`degenerate()`; both definitions match `~/analysis/decompose.py`.",
        "",
    ]

    for m, sources in zip(plotted_m, laser_sources):
        try:
            laser_raw, laser_origin = load_first_available_result_table(
                sources, f"laser m={m}", prefer_raw=slo_ms is not None
            )
        except Exception as exc:  # noqa: BLE001 - a missing m is normal
            lines += [f"## m={m}", "", f"_Not found: {exc}_", ""]
            continue
        laser = filter_result_table(
            laser_raw, args.dataset, slo_ms=slo_ms, x_column=args.x_axis
        )
        if laser.empty:
            lines += [f"## m={m}", "",
                      f"_No rows matched dataset '{args.dataset}'._", ""]
            continue
        laser = one_row_per_rate(laser, f"laser m={m}")
        legend = laser_legends[plotted_m.index(m)]
        lines += render(
            args, m, baseline, laser, legend,
            {"baseline": baseline_origin, "laser": laser_origin},
        )

    # filename_tag already carries its own leading underscore ("_comm_only")
    # and is empty for --mode laser, so concatenate rather than join.
    outfile = args.outfile or os.path.join(
        args.outdir, f"{args.model}_{args.p}_{args.dataset}{filename_tag}.md"
    )
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    with open(outfile, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"Saved: {outfile}")


if __name__ == "__main__":
    main()
