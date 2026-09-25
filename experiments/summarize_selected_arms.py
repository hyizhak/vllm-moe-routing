#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Headline tables for the selected LASER arms, from the seeded repeat suite.

Two arms per model, both at t_fix 0.3: comm-only and post-balance-only.

Mixtral used to be carried here as comm-tail (t_fix 0.2, freeze 1) because
comm-only appeared to fail gsm8k at m5 by 3.9 sigma. That failure was an
artifact: the comm arms' gsm8k ran under lm-eval's default 256-token
generation cap while vanilla had already been rerun uncapped, so the column
compared a truncated arm against an untruncated baseline. With every cell on
the uncapped reruns (max_gen_toks 1024) mixtral comm-only clears gsm8k at all
three m, and comm-tail -- which was never rerun, so its gsm8k is still capped
and not comparable -- is out of this table.

Scores use the SAME metric set the figures plot
(experiments/utils/laser_common.py::SCORE_METRIC_KEY) -- arc_* are acc_norm.
Deltas are PAIRED per seed: arm(s) - vanilla(s), so the harness setup cancels.
"""
from __future__ import annotations
import argparse, csv, json, os, statistics as st
from pathlib import Path

METRIC = {"gsm8k": "exact_match,flexible-extract", "arc_easy": "acc_norm,none",
          "arc_challenge": "acc_norm,none", "mmlu": "acc,none",
          "humaneval_instruct": "pass@1,create_test"}
LABEL = {"gsm8k": "GSM8K", "arc_easy": "ARC-Easy", "arc_challenge": "ARC-Chal",
         "mmlu": "MMLU", "humaneval_instruct": "HumanEval"}
TASKS = list(METRIC)
SEEDS = (1, 2, 3, 4, 5)
BAR_PP = 3.0
ROOT = Path(__file__).resolve().parent.parent / "lm-eval" / "full-results" / "repeats"

MODELS = {
    "deepseek": dict(ms=(10, 16, 22), comm=("TopK+Comm (t0.3)", "deepseek-comm-only-m{m}")),
    "qwen":     dict(ms=(10, 16, 22), comm=("TopK+Comm (t0.3)", "qwen-comm-only-m{m}")),
    "mixtral":  dict(ms=(3, 4, 5),    comm=("TopK+Comm (t0.3)", "mixtral-comm-only-m{m}")),
}
PB = ("TopK+PB (ep8sim, cf1.0)", "{mo}-pb-only-ep8sim-cf1p0-m{m}")


def score(cell: str, seed: int, task: str) -> float | None:
    path = ROOT / f"{cell}-s{seed}" / "results_all_tasks.json"
    if not path.exists():
        return None
    try:
        blob = json.loads(path.read_text())
        return blob[task]["results"][task][METRIC[task]] * 100
    except (KeyError, json.JSONDecodeError):
        return None


def series(cell: str, task: str):
    vals = [score(cell, s, task) for s in SEEDS]
    vals = [v for v in vals if v is not None]
    return vals


def paired(cell: str, van: str, task: str):
    ds = [score(cell, s, task) - score(van, s, task) for s in SEEDS
          if score(cell, s, task) is not None and score(van, s, task) is not None]
    return ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    rows, md = [], []
    for mo, cfg in MODELS.items():
        van = f"{mo}-vanilla"
        md.append(f"\n### {mo}\n")
        md.append("| arm | m | " + " | ".join(LABEL[t] for t in TASKS) + " | worst | verdict |")
        md.append("|---|---|" + "---|" * (len(TASKS) + 2))
        cells = [("Top-K (vanilla)", van, None)]
        for lbl, pat in (cfg["comm"], (PB[0], PB[1].format(mo=mo, m="{m}"))):
            for m in cfg["ms"]:
                cells.append((lbl, pat.format(m=m), m))
        for lbl, cell, m in cells:
            vals = {t: series(cell, t) for t in TASKS}
            if not any(vals.values()):
                continue
            cs = []
            for t in TASKS:
                v = vals[t]
                cs.append(f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else "—")
            if m is None:
                md.append(f"| **{lbl}** | — | " + " | ".join(cs) + " | — | — |")
            else:
                ds = {t: paired(cell, van, t) for t in TASKS}
                mus = {t: st.mean(d) for t, d in ds.items() if d}
                w = min(mus, key=mus.get)
                verdict = "PASS" if mus[w] > -BAR_PP else "FAIL"
                md.append(f"| {lbl} | {m} | " + " | ".join(
                    f"{st.mean(ds[t]):+.2f} ± {st.stdev(ds[t]):.2f}" for t in TASKS)
                    + f" | **{mus[w]:+.2f}** ({LABEL[w]}) | **{verdict}** |")
            for t in TASKS:
                v = vals[t]
                if not v:
                    continue
                d = paired(cell, van, t) if m is not None else []
                rows.append(dict(model=mo, arm=lbl, m=m if m is not None else "",
                                 task=t, metric=METRIC[t], n=len(v),
                                 mean=f"{st.mean(v):.4f}",
                                 sd=f"{st.stdev(v):.4f}" if len(v) > 1 else "",
                                 delta=f"{st.mean(d):.4f}" if d else "",
                                 delta_sd=f"{st.stdev(d):.4f}" if len(d) > 1 else "",
                                 values=";".join(f"{x:.4f}" for x in v)))
    text = "\n".join(md)
    print(text)
    note = (f"\n(paired per seed, n={len(SEEDS)}, seeds "
            f"{1000 + SEEDS[0]}-{1000 + SEEDS[-1]}; arc_* = acc_norm; "
            f"bar = every task within {BAR_PP:.0f} pp)")
    print(note)
    if args.md:
        # Regenerating overwrites this file, so anything hand-written lives in
        # the sibling gsm8k_length.md and is reached through this header.
        head = (f"# LASER selected arms — 5-task lm-eval, {len(SEEDS)} seeded repeats\n\n"
                "GSM8K scores here are the uncapped reruns (max_gen_toks 1024). "
                "Completion-length and\nquality-vs-length analysis of the same "
                "arms: [`gsm8k_length.md`](gsm8k_length.md).\n")
        args.md.write_text(head + text + note + "\n")
        print(f"\nwrote {args.md}")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
