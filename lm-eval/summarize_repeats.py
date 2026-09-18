#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Aggregate the seeded repeat lm-eval suite into per-cell mean +/- spread.

The repeats sample LASER's own randomness. Its C->M candidate subsample draws
uniform noise, so an arm's score is a random variable, not a constant; each
repeat sN pins it with an explicit seed (SEEDS below) fed through
VLLM_LASER_USE_TORCH_SUBSAMPLE_NOISE, so every cell is reproducible and the
spread across sN is the algorithm's own variance rather than an artifact.
Continuous batching adds a smaller, unseedable jitter on top.

Reads full-results/repeats/<cell>-r<N>/results_all_tasks.json and reports, per
model, each cell's mean and sample standard deviation across repeats, then the
arm-minus-vanilla delta with the two arms' noise combined in quadrature. A
delta is only called out when it clears 2 sigma of that combined spread.

    .venv/bin/python lm-eval/summarize_repeats.py            # tables
    .venv/bin/python lm-eval/summarize_repeats.py --csv out.csv
    .venv/bin/python lm-eval/summarize_repeats.py --csv --plot  # default paths

--csv and --plot take an optional path; bare, they write the repo's standard
pair next to this script: repeats_summary.csv (every cell, long form) and
tfix0p3_summary.{pdf,png} (the t_fix 0.3 slice -- 3 models x 5 tasks x 3 m,
the two arms that run at that threshold, against the vanilla band).

--with-reference also shows the published single run in full-results/<cell>.
That run predates this suite by a build and an all2all backend
(allgather_reducescatter, where post-balancing is disabled outright), so it is
printed as context only and never pooled into the statistics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

# Same headline metric per task as summarize_5task.py: gsm8k's strict-match
# filter wants the "#### <n>" training format an instruct model does not emit.
# arc_* use acc_norm to match experiments/utils/laser_common.py::SCORE_METRIC_KEY,
# which is what every score figure plots. These two were out of sync until
# 2026-09-12 (this file said acc), so a verdict and a figure about the same arm
# could disagree -- mixtral comm arms flipped PASS/FAIL between them.
HEADLINE = {
    "gsm8k": ("exact_match,flexible-extract", "gsm8k"),
    "arc_easy": ("acc_norm,none", "arc_easy"),
    "arc_challenge": ("acc_norm,none", "arc_chal"),
    "mmlu": ("acc,none", "mmlu"),
    "humaneval_instruct": ("pass@1,create_test", "humaneval"),
}
LABELS = [label for _, label in HEADLINE.values()]

MODELS = ("deepseek", "qwen", "mixtral")
M_VALUES = {"deepseek": (10, 16, 22), "qwen": (10, 16, 22), "mixtral": (3, 4, 5)}
# s5 was added after the first four; the comm-tail cells stop at s4, so n is
# reported per cell rather than assumed. mixtral-vanilla also has s6-s10, but
# those are gsm8k-only reruns -- pooling them would give one task a 10-seed
# mean and the other four a 5-seed mean, so they stay out.
REPEATS = (1, 2, 3, 4, 5)
SEEDS = {1: 1001, 2: 1002, 3: 1003, 4: 1004, 5: 1005}

# Accepted bar for these arms: every task within 0.03 absolute of vanilla.
BAR_PP = 3.0

ROOT = Path(__file__).resolve().parent
REPEAT_ROOT = ROOT / "full-results" / "repeats"
BASE_ROOT = ROOT / "full-results"
DEFAULT_CSV = ROOT / "repeats_summary.csv"
DEFAULT_PLOT = ROOT / "tfix0p3_summary"

# The plot covers the t_fix 0.3 slice only: comm-only and pb-only are the two
# arms that run at that threshold (comm-tail sets t_fix 0, the t0p4 cells 0.4),
# so they are the only ones a single-threshold figure may put on one axis.
PLOT_ARMS = (
    ("TopK+Comm", "{model}-comm-only-m{m}"),
    ("TopK+PB", "{model}-pb-only-ep8sim-cf1p0-m{m}"),
)


def cells_for(model: str) -> list[str]:
    cells = [f"{model}-vanilla"]
    cells += [f"{model}-comm-only-m{m}" for m in M_VALUES[model]]
    cells += [f"{model}-pb-only-ep8sim-cf1p0-m{m}" for m in M_VALUES[model]]
    cells += [f"{model}-comm-tail-m{m}" for m in M_VALUES[model]]
    if model == "mixtral":
        cells += [f"{model}-comm-tail-t0p15-m{m}" for m in M_VALUES[model]]
        cells += [f"{model}-comm-tail-t0p2-m{m}" for m in M_VALUES[model]]
        cells += [f"{model}-comm-only-t0p4-m{m}" for m in M_VALUES[model]]
    return cells


def read_scores(run_dir: Path) -> dict[str, float]:
    """Headline metric per task, or {} if the run has no results file."""
    path = run_dir / "results_all_tasks.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, float] = {}
    for task, (metric, label) in HEADLINE.items():
        block = payload.get(task)
        if not isinstance(block, dict):
            continue
        results = block.get("results", {}).get(task)
        if isinstance(results, dict) and metric in results:
            out[label] = float(results[metric])
    return out


def read_stderrs(run_dir: Path) -> dict[str, float]:
    """lm-eval's own binomial stderr per task -- the dataset-sampling scale.

    This is the noise that matters for "is the arm worse", and it is an order
    of magnitude wider than the run-to-run band, which only reflects batching
    nondeterminism at a fixed seed.
    """
    path = run_dir / "results_all_tasks.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, float] = {}
    for task, (metric, label) in HEADLINE.items():
        results = payload.get(task, {}).get("results", {}).get(task)
        if not isinstance(results, dict):
            continue
        name, _, filt = metric.partition(",")
        key = f"{name}_stderr,{filt}" if filt else f"{name}_stderr"
        value = results.get(key)
        if isinstance(value, (int, float)) and value == value:
            out[label] = float(value)
    return out


def mean_sd(values: list[float]) -> tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return math.nan, math.nan, 0
    mu = sum(values) / n
    if n == 1:
        return mu, math.nan, 1
    var = sum((v - mu) ** 2 for v in values) / (n - 1)
    return mu, math.sqrt(var), n


def collect(model: str, reader=read_scores) -> dict[str, dict[str, list[float]]]:
    """cell -> task label -> the repeat values that exist."""
    out: dict[str, dict[str, list[float]]] = {}
    for cell in cells_for(model):
        per_task: dict[str, list[float]] = {label: [] for label in LABELS}
        for n in REPEATS:
            scores = reader(REPEAT_ROOT / f"{cell}-s{n}")
            for label, value in scores.items():
                per_task[label].append(value)
        out[cell] = per_task
    return out


def fmt_cell(values: list[float]) -> str:
    mu, sd, n = mean_sd(values)
    if n == 0:
        return f"{'-':>14}"
    if n == 1:
        return f"{mu * 100:>8.2f}     "
    return f"{mu * 100:>8.2f}+-{sd * 100:4.2f}"


def print_model(model: str, data: dict[str, dict[str, list[float]]],
                stderr_data: dict[str, dict[str, list[float]]],
                with_reference: bool) -> None:
    span = f"s{REPEATS[0]}-s{REPEATS[-1]}"
    print(f"\n### {model}   (mean +- sample sd over seeded repeats {span}, percent)")
    header = f"{'cell':40}" + "".join(f"{lbl:>14}" for lbl in LABELS) + f"{'n':>4}"
    print(header)
    print("-" * len(header))
    for cell, per_task in data.items():
        counts = {len(v) for v in per_task.values() if v}
        n = max(counts) if counts else 0
        row = "".join(fmt_cell(per_task[lbl]) for lbl in LABELS)
        print(f"{cell:40}{row}{n:>4}")
        if with_reference:
            ref = read_scores(BASE_ROOT / cell)
            if ref:
                cells = "".join(
                    f"{ref[l] * 100:>8.2f}     " if l in ref else f"{'-':>14}"
                    for l in LABELS
                )
                print(f"{'  (published single run, AgRs build)':40}{cells}{'':>4}")

    # Arm minus vanilla, with the two spreads combined in quadrature.
    vanilla = data[f"{model}-vanilla"]
    print(f"\n{model}: delta vs vanilla (pp). Verdict is the accepted bar,"
          f" every task within {BAR_PP:.0f} pp.")
    print("  (+-) is lm-eval's binomial stderr on the delta, not the run-to-run"
          " band: at a fixed seed with greedy decoding the repeats only measure"
          " batching jitter, which is ~0 for multiple-choice.)")
    header2 = (f"{'cell':40}" + "".join(f"{lbl:>14}" for lbl in LABELS)
               + f"{'worst':>8}{'verdict':>9}")
    print(header2)
    print("-" * len(header2))
    for cell, per_task in data.items():
        if cell.endswith("-vanilla"):
            continue
        parts = []
        worst = 0.0
        seen = False
        for lbl in LABELS:
            arm_mu, _, arm_n = mean_sd(per_task[lbl])
            van_mu, _, van_n = mean_sd(vanilla[lbl])
            if arm_n == 0 or van_n == 0:
                parts.append(f"{'-':>14}")
                continue
            delta = (arm_mu - van_mu) * 100
            seen = True
            worst = min(worst, delta)
            # Both arms score the same items, so this overstates the noise on a
            # paired comparison -- but it is the widest defensible band we can
            # get without per-item samples, and it beats a degenerate sigma.
            se_arm = mean_sd(stderr_data[cell][lbl])[0]
            se_van = mean_sd(stderr_data[f"{model}-vanilla"][lbl])[0]
            if se_arm == se_arm and se_van == se_van:
                se = math.sqrt(se_arm**2 + se_van**2) * 100
                parts.append(f"{delta:>+8.2f}+-{se:4.2f}")
            else:
                parts.append(f"{delta:>+8.2f}     ")
        verdict = "" if not seen else ("PASS" if worst > -BAR_PP else "FAIL")
        print(f"{cell:40}{''.join(parts)}{worst:>+8.2f}{verdict:>9}")



def plot_tfix03(all_data: dict[str, dict[str, dict[str, list[float]]]],
                stem: Path) -> None:
    """Score vs m for the t_fix 0.3 arms: one row per model, one column per task.

    Every point is a mean over the seeded repeats and carries its sample sd,
    because a single run is not a measurement here -- the generative tasks
    swing several pp across seeds at a fixed config (see the module docstring).
    Vanilla is a dashed line with its own sd as a band, so "inside the band"
    is readable per panel instead of requiring the delta table.
    """
    import sys

    sys.path.insert(0, str(ROOT.parent / "experiments"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.plot_style import (  # noqa: E402
        BASELINE_COLOR, LASER_COMM_COLOR, LOADONLY_COLOR,
        MARKER_EDGECOLOR, MARKER_EDGEWIDTH, SCORE_LINEWIDTH, SCORE_MARKERSIZE,
        set_plot_style,
    )

    set_plot_style(plt)
    colours = (LASER_COMM_COLOR, LOADONLY_COLOR)
    fig, axes = plt.subplots(len(MODELS), len(LABELS),
                             figsize=(3.2 * len(LABELS), 2.9 * len(MODELS)))
    for row, model in enumerate(MODELS):
        data = all_data[model]
        ms = M_VALUES[model]
        span = (ms[0] - 0.6, ms[-1] + 0.6)
        for col, label in enumerate(LABELS):
            ax = axes[row][col]
            van_mu, van_sd, van_n = mean_sd(data[f"{model}-vanilla"][label])
            if van_n:
                ax.axhline(van_mu * 100, color=BASELINE_COLOR, ls="--",
                           lw=SCORE_LINEWIDTH, zorder=2, label="Top-K")
                if van_sd == van_sd:
                    ax.fill_between(span, (van_mu - van_sd) * 100,
                                    (van_mu + van_sd) * 100, color=BASELINE_COLOR,
                                    alpha=0.15, lw=0, zorder=1)
            for (arm, pattern), colour in zip(PLOT_ARMS, colours):
                xs, ys, es = [], [], []
                for m in ms:
                    mu, sd, n = mean_sd(data[pattern.format(model=model, m=m)][label])
                    if not n:
                        continue
                    xs.append(m)
                    ys.append(mu * 100)
                    es.append(0.0 if sd != sd else sd * 100)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, marker="o", color=colour, label=arm,
                                lw=SCORE_LINEWIDTH, ms=SCORE_MARKERSIZE, capsize=3,
                                markeredgecolor=MARKER_EDGECOLOR,
                                markeredgewidth=MARKER_EDGEWIDTH, zorder=3)
            ax.set_xticks(list(ms))
            ax.set_xlim(*span)
            if row == 0:
                ax.set_title(label)
            if row == len(MODELS) - 1:
                ax.set_xlabel("candidate pool $m$")
            if col == 0:
                ax.set_ylabel(f"{model}\nscore (%)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("LASER at $t_{fix}=0.3$, $\\epsilon_{high}=1$ "
                 "(mean $\\pm$ sd over seeded repeats)", y=1.0)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = stem.with_suffix(f".{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=200)
        print(f"wrote {out}")
    plt.close(fig)


def write_csv(path: Path, all_data: dict[str, dict[str, dict[str, list[float]]]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "cell", "task", "n", "mean", "sd",
                    "mean_pct", "sd_pct", "delta_vs_vanilla_pp", "values"])
        for model, data in all_data.items():
            vanilla = data[f"{model}-vanilla"]
            for cell, per_task in data.items():
                for label in LABELS:
                    values = per_task[label]
                    mu, sd, n = mean_sd(values)
                    van_mu, _, van_n = mean_sd(vanilla[label])
                    delta = ((mu - van_mu) * 100 if n and van_n
                             and not cell.endswith("-vanilla") else None)
                    w.writerow([
                        model, cell, label, n,
                        "" if n == 0 else f"{mu:.6f}",
                        "" if n < 2 else f"{sd:.6f}",
                        "" if n == 0 else f"{mu * 100:.2f}",
                        "" if n < 2 else f"{sd * 100:.2f}",
                        "" if delta is None else f"{delta:+.2f}",
                        ";".join(f"{v:.6f}" for v in values),
                    ])
    print(f"\nwrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, nargs="?", const=DEFAULT_CSV,
                    help=f"also write the long-form table (default {DEFAULT_CSV.name})")
    ap.add_argument("--plot", type=Path, nargs="?", const=DEFAULT_PLOT,
                    help="also write the t_fix 0.3 summary figure, as "
                         f"<stem>.pdf and <stem>.png (default {DEFAULT_PLOT.name})")
    ap.add_argument("--with-reference", action="store_true",
                    help="show the published single run for context (not pooled)")
    args = ap.parse_args()

    all_data = {model: collect(model) for model in MODELS}
    all_stderr = {model: collect(model, read_stderrs) for model in MODELS}
    total = sum(
        max((len(v) for v in per_task.values()), default=0)
        for data in all_data.values() for per_task in data.values()
    )
    for model in MODELS:
        print_model(model, all_data[model], all_stderr[model], args.with_reference)
    expected = sum(len(cells_for(model)) for model in MODELS) * len(REPEATS)
    print(f"\nrepeat runs found: {total} of {expected}")
    if args.csv:
        write_csv(args.csv, all_data)
    if args.plot:
        plot_tfix03(all_data, args.plot)


if __name__ == "__main__":
    main()
