#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Figures for the selected LASER arms, with seed error bars.

Unlike the older score figures, which plot a single run per point, every point
here is the mean of the seeded repeats (SEEDS) and carries its +/- sd. That
matters: mixtral's comm arms have a seed sd up to 5.3 pp on gsm8k, so a
one-run point there is not a measurement.

gsm8k comes from the uncapped reruns (max_gen_toks 1024). Cells left at
lm-eval's 256-token default score 5-21 pp lower, so plotting one against an
uncapped baseline draws a failure that is not there -- which is why comm-tail,
never rerun, is not on these axes. See writeup/selected_arms/gsm8k_length.md.

arc_* use acc_norm, matching laser_common.SCORE_METRIC_KEY (what every other
score figure plots).
"""
from __future__ import annotations
import json, statistics as st, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.plot_style import (  # noqa: E402
    BASELINE_COLOR, LOADONLY_COLOR, LASER_COMM_COLOR,
    MARKER_EDGECOLOR, MARKER_EDGEWIDTH, SCORE_LINEWIDTH, SCORE_MARKERSIZE,
    set_plot_style,
)

METRIC = {"gsm8k": "exact_match,flexible-extract", "arc_easy": "acc_norm,none",
          "arc_challenge": "acc_norm,none", "mmlu": "acc,none",
          "humaneval_instruct": "pass@1,create_test"}
LABEL = {"gsm8k": "GSM8K", "arc_easy": "ARC-Easy", "arc_challenge": "ARC-Challenge",
         "mmlu": "MMLU", "humaneval_instruct": "HumanEval"}
TASKS = list(METRIC)
SEEDS = (1, 2, 3, 4, 5)
BAR_PP = 3.0
ROOT = Path(__file__).resolve().parent.parent / "lm-eval" / "full-results" / "repeats"
OUT = Path(__file__).resolve().parent / "writeup" / "selected_arms" / "figures"

MODELS = {
    "deepseek": dict(ms=(10, 16, 22), comm=("TopK+Comm", "deepseek-comm-only-m{m}")),
    "qwen":     dict(ms=(10, 16, 22), comm=("TopK+Comm", "qwen-comm-only-m{m}")),
    "mixtral":  dict(ms=(3, 4, 5),    comm=("TopK+Comm", "mixtral-comm-only-m{m}")),
}
PB = ("TopK+PB", "{mo}-pb-only-ep8sim-cf1p0-m{m}")


def score(cell, seed, task):
    p = ROOT / f"{cell}-s{seed}" / "results_all_tasks.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())[task]["results"][task][METRIC[task]] * 100
    except (KeyError, json.JSONDecodeError):
        return None


def stat(cell, task):
    v = [score(cell, s, task) for s in SEEDS]
    v = [x for x in v if x is not None]
    if not v:
        return None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def paired(cell, van, task):
    d = [score(cell, s, task) - score(van, s, task) for s in SEEDS
         if score(cell, s, task) is not None and score(van, s, task) is not None]
    return (st.mean(d), st.stdev(d) if len(d) > 1 else 0.0) if d else None


def absolute_figure(mo, cfg):
    """Score vs m, one panel per task, baseline as a band."""
    van = f"{mo}-vanilla"
    fig, axes = plt.subplots(1, len(TASKS), figsize=(4.0 * len(TASKS), 3.6))
    ms = cfg["ms"]
    for ax, task in zip(axes, TASKS):
        b = stat(van, task)
        if b:
            ax.axhline(b[0], color=BASELINE_COLOR, ls="--", lw=SCORE_LINEWIDTH, label="Top-K", zorder=2)
            ax.fill_between([ms[0] - 1, ms[-1] + 1], b[0] - b[1], b[0] + b[1],
                            color=BASELINE_COLOR, alpha=0.15, lw=0, zorder=1)
        for (lbl, pat), colour in ((cfg["comm"], LASER_COMM_COLOR),
                                   ((PB[0], PB[1].format(mo=mo, m="{m}")), LOADONLY_COLOR)):
            xs, ys, es = [], [], []
            for m in ms:
                s = stat(pat.format(m=m), task)
                if s:
                    xs.append(m); ys.append(s[0]); es.append(s[1])
            if xs:
                ax.errorbar(xs, ys, yerr=es, marker="o", color=colour, label=lbl,
                            lw=SCORE_LINEWIDTH, ms=SCORE_MARKERSIZE, capsize=3,
                            markeredgecolor=MARKER_EDGECOLOR, markeredgewidth=MARKER_EDGEWIDTH,
                            zorder=3)
        ax.set_title(LABEL[task]); ax.set_xlabel("candidate pool $m$")
        ax.set_xticks(list(ms)); ax.set_xlim(ms[0] - 1, ms[-1] + 1)
    axes[0].set_ylabel("score (%)")
    axes[0].legend(frameon=False, fontsize=9, loc="best")
    fig.suptitle(f"{mo} — selected arms vs Top-K (mean ± sd over {len(SEEDS)} seeds)", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{mo}_selected_arms.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def delta_figure():
    """Worst-task delta vs m for all three models, against the acceptance bar."""
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4.4 * len(MODELS), 3.8), sharey=True)
    for ax, (mo, cfg) in zip(axes, MODELS.items()):
        van = f"{mo}-vanilla"
        ax.axhline(0, color="grey", lw=0.8, zorder=1)
        ax.axhline(-BAR_PP, color="crimson", ls=":", lw=1.4, zorder=2,
                   label=f"bar (−{BAR_PP:.0f} pp)")
        for (lbl, pat), colour in ((cfg["comm"], LASER_COMM_COLOR),
                                   ((PB[0], PB[1].format(mo=mo, m="{m}")), LOADONLY_COLOR)):
            xs, ys, es = [], [], []
            for m in cfg["ms"]:
                cell = pat.format(m=m)
                ds = {t: paired(cell, van, t) for t in TASKS}
                ds = {t: v for t, v in ds.items() if v}
                if not ds:
                    continue
                w = min(ds, key=lambda t: ds[t][0])
                xs.append(m); ys.append(ds[w][0]); es.append(ds[w][1] / 2)  # SE of the mean
            if xs:
                ax.errorbar(xs, ys, yerr=es, marker="o", color=colour, label=lbl,
                            lw=SCORE_LINEWIDTH, ms=SCORE_MARKERSIZE, capsize=3,
                            markeredgecolor=MARKER_EDGECOLOR, markeredgewidth=MARKER_EDGEWIDTH,
                            zorder=3)
        ax.set_title(f"{mo}  ({cfg['comm'][0]})"); ax.set_xlabel("candidate pool $m$")
        ax.set_xticks(list(cfg["ms"]))
        # Per-panel legend, not a shared one: the comm arm is a DIFFERENT
        # algorithm on mixtral (CommTail t0.2 freeze 1) than on the other two
        # (plain Comm t0.3), so one legend would mislabel a whole series.
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("worst-task Δ vs Top-K (pp)")
    fig.suptitle("Worst-task accuracy cost, paired per seed (error bars = SE of mean)", y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"worst_task_delta.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    set_plot_style(plt)
    for mo, cfg in MODELS.items():
        absolute_figure(mo, cfg)
    delta_figure()
    print("wrote:")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.relative_to(Path(__file__).resolve().parent.parent)}  ({f.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
