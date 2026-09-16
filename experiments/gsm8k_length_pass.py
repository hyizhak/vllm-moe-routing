#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""GSM8K completion-length and quality-vs-length analysis, per routing arm.

Reads the per-sample gsm8k records the s5 runs log (log_samples: [gsm8k]) and
answers a question the aggregate scores cannot: *how* the arms differ, not just
how much. Two arms can land on the same exact-match rate while one of them
rambles, truncates, or fails specifically on the long multi-step problems.

Reported per arm:
  * completion length in the model's own tokens -- mean, median, p95;
  * the truncation rate, i.e. the fraction of requests that hit max_gen_toks
    (1024 after the uncapped rerun) and were cut mid-reasoning;
  * the complementary stop rate, and the degenerate outcomes -- empty
    generations and extraction failures ("[invalid]" under flexible-extract);
  * length split by correct vs incorrect, and the pass rate inside and outside
    the truncated set.

Two figures per (model, m): the stacked length histogram, and pass rate vs
length over equal-population buckets, which is the request-level quality-vs-
length view.

LIMITATIONS, both from lm-eval's sample records rather than from this script:
  * Per-request latency is not logged at all, so a latency distribution for
    correct vs incorrect requests cannot be built from these files. Generated
    length is the stand-in: decode is one step per output token, so the
    correct-vs-incorrect length split below IS the decode-time split, up to
    scheduling effects. True wall-clock per request needs the serving harness,
    not lm-eval.
  * finish_reason is not logged either, so EOS cannot be separated from a stop
    on gsm8k's until-strings ("Question:", "</s>", "<|im_end|>"). What is
    recoverable is truncated-at-cap vs stopped-before-cap, which is the
    distinction that matters for a suppressed score; the stop column pools the
    two early-termination causes and is labelled accordingly.
  * Only gsm8k carries samples: the s5 configs set log_samples: [gsm8k], since
    logging every task writes MMLU's ~14k pairs into each result file. A
    request-level HumanEval view needs a rerun with humaneval_instruct added
    to that list.

    .venv/bin/python experiments/gsm8k_length_pass.py            # figures + table
    .venv/bin/python experiments/gsm8k_length_pass.py --csv out.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path
from typing import NamedTuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.plot_style import (  # noqa: E402
    BASELINE_COLOR,
    LARGE_RCPARAMS,
    LASER_COMM_COLOR,
    LASER_LOAD_COLOR,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    PLOT_FIGSIZE,
    SCORE_LINEWIDTH,
    SCORE_MARKERSIZE,
    create_legend_canvas,
    save_legend_pdf,
    set_plot_style,
)

ROOT = Path(__file__).resolve().parent.parent / "lm-eval" / "full-results" / "repeats"
OUT = Path(__file__).resolve().parent / "writeup" / "selected_arms" / "figures"
SEED = 5  # only the s5 runs carry per-sample records
FILTER = "flexible-extract"  # gsm8k's meaningful filter for an instruct model

MODELS = {"deepseek": (10, 16, 22), "qwen": (10, 16, 22), "mixtral": (3, 4, 5)}
# Length is counted in the model's OWN tokens: that is the convention in the
# literature (output tokens) and it is also the quantity that maps to decode
# steps, hence latency. Word counts under-report by ~2x and vary by tokenizer.
TOKENIZER_ID = {
    "deepseek": "deepseek-ai/deepseek-moe-16b-chat",
    "qwen": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "mixtral": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
}
_TOK: dict = {}


def tokenizer(model: str):
    if model not in _TOK:
        from transformers import AutoTokenizer
        _TOK[model] = AutoTokenizer.from_pretrained(TOKENIZER_ID[model],
                                                    trust_remote_code=True)
    return _TOK[model]
# arm label -> (cell pattern, colour). t_fix 0.3 throughout -- the t0p3 cells
# carry no t_fix tag in their names. The t_fix 0.4 arms used to be selectable
# here through a TFIX_ARMS env var; they are not analysed any more, so the
# switch is gone rather than left as a second unused output set.
ARMS = [
    ("Top-K",       "{mo}-vanilla",                   BASELINE_COLOR),
    ("LASER-Comm",  "{mo}-comm-only-m{m}",            LASER_COMM_COLOR),
    ("LASER-Load",  "{mo}-pb-only-ep8sim-cf1p0-m{m}", LASER_LOAD_COLOR),
]
# Correct-vs-incorrect within one arm: same hue, different saturation, so the
# eye reads arm by colour and outcome by shade.
FAIL_ALPHA = 0.35

# max_gen_toks for the uncapped gsm8k reruns (lm-eval/configs/gsm8k-rerun).
# lm-eval's own default of 256 truncated ~30% of chains and suppressed every
# absolute gsm8k number; the reruns raised it and merged back in place.
MAX_GEN_TOKS = 1024
# A cell whose longest completion falls short of the cap but piles up at its
# own maximum was generated under a different cap -- almost certainly a run
# that missed the rerun. Counting its truncations against 1024 would report a
# flat 0%, so the cap is re-derived per cell and the discrepancy is announced.
CAP_PLATEAU_MIN = 5


class Sample(NamedTuple):
    """One gsm8k request, as much of it as lm-eval's records preserve."""

    tokens: int      # completion length in the model's own tokens
    passed: bool     # flexible-extract exact_match
    empty: bool      # the model returned nothing but whitespace
    invalid: bool    # the flexible extractor found no answer to score


def _resp_text(sample: dict) -> str:
    """The model's raw generation.

    Must be `resps`, not `filtered_resps`: the latter is the *extracted* answer
    the metric scores ("18", or "[invalid]" when extraction fails), so reading
    it gives a length of ~1 token for every row.
    """
    v = sample.get("resps")
    while isinstance(v, list) and v:
        v = v[0]
    return v if isinstance(v, str) else ""


def _passed(sample: dict) -> bool | None:
    """gsm8k's flexible-extract exact_match for this sample."""
    for key in ("exact_match", "exact_match,flexible-extract"):
        if key in sample:
            try:
                return float(sample[key]) >= 0.5
            except (TypeError, ValueError):
                pass
    return None


def _invalid(sample: dict) -> bool:
    """The flexible extractor found nothing to score in this generation."""
    v = sample.get("filtered_resps")
    while isinstance(v, list) and v:
        v = v[0]
    return v == "[invalid]"


def cap_for(rows: list[Sample], cell: str) -> int:
    """The generation cap this cell actually ran under.

    MAX_GEN_TOKS unless the cell tops out below it with a plateau at its own
    maximum, which means it predates the uncapped rerun.
    """
    if not rows:
        return MAX_GEN_TOKS
    top = max(r.tokens for r in rows)
    if top >= MAX_GEN_TOKS:
        return MAX_GEN_TOKS
    if sum(r.tokens == top for r in rows) >= CAP_PLATEAU_MIN:
        print(f"  note: {cell} tops out at {top} tokens, not {MAX_GEN_TOKS} -- "
              f"reading its cap as {top} (run predates the uncapped rerun)")
        return top
    return MAX_GEN_TOKS


def load_samples(cell: str, model: str) -> list[Sample]:
    """One Sample per gsm8k request in this cell's s5 run."""
    run = ROOT / f"{cell}-s{SEED}"
    # lm-eval writes samples inline, but they are 25x the aggregate results
    # and stay out of git, so lm-eval/split_sample_logs.py moves them to a
    # sidecar. Read that first and fall back to the inline copy, which is what
    # a fresh eval produces before it has been split.
    sidecar = run / "gsm8k_samples.json"
    source = sidecar if sidecar.exists() else run / "results_all_tasks.json"
    if not source.exists():
        return []
    try:
        blob = json.loads(source.read_text())
    except json.JSONDecodeError:
        return []
    samples = blob if source is sidecar else (blob.get("gsm8k") or {}).get("samples")
    if isinstance(samples, dict):
        samples = samples.get("gsm8k")
    if not isinstance(samples, list):
        return []
    tok = tokenizer(model)
    # lm-eval logs one row PER FILTER, so gsm8k yields 2x1319 rows. Keep only
    # flexible-extract: strict-match expects the "#### <n>" training format an
    # instruct model never emits and scores a flat 0, so averaging both filters
    # halves the pass rate.
    out = []
    for s in samples:
        if not isinstance(s, dict) or s.get("filter") != FILTER:
            continue
        ok = _passed(s)
        if ok is None:
            continue
        text = _resp_text(s)
        out.append(Sample(
            tokens=len(tok.encode(text, add_special_tokens=False)),
            passed=ok,
            empty=not text.strip(),
            invalid=_invalid(s),
        ))
    return out


def collect(model: str, m: int) -> dict[str, list[Sample]]:
    got = {}
    for label, pat, _ in ARMS:
        rows = load_samples(pat.format(mo=model, m=m), model)
        if rows:
            got[label] = rows
    return got


SLUG = {"Top-K": "topk", "LASER-Comm": "comm", "LASER-Load": "load"}
# Kept in every filename so a figure states the t_fix it came from on its face.
_SFX = "_t0p3"


def model_scale(per_m: dict[int, dict[str, list[Sample]]]) -> tuple[list[int], float]:
    """Bins and y-limit shared by every panel of one model.

    Scoped to the model, not to one m: the writeup lays these out as a row per
    model x arm running the Top-K baseline against the arm's m rungs, so panels
    from different m sit side by side and their heights have to mean the same
    thing. Per-m bins would silently rescale across a row.
    """
    allv = [r.tokens for data in per_m.values()
            for rows in data.values() for r in rows]
    if not allv:
        return [0, 10], 1.0
    hi = int(st.quantiles(allv, n=100)[98]) if len(allv) > 100 else max(allv)
    step = max(1, hi // 25 or 1)
    bins = list(range(0, max(hi, 10) + step, step))

    import numpy as np

    ymax = 0
    for data in per_m.values():
        for rows in data.values():
            counts, _ = np.histogram([r.tokens for r in rows], bins=bins)
            ymax = max(ymax, int(counts.max()))
    return bins, ymax * 1.12


def figure(model: str, m: int, data: dict[str, list[Sample]],
           bins: list[int], ymax: float) -> None:
    """One square figure per arm, on the model-wide scale so all panels compare."""
    arms = [(l, c) for l, _, c in ARMS if l in data]
    if not arms:
        return

    for label, colour in arms:
        rows = data[label]
        ok = [r.tokens for r in rows if r.passed]
        no = [r.tokens for r in rows if not r.passed]
        fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
        ax.hist([ok, no], bins=bins, stacked=True, color=[colour, colour],
                edgecolor="white", linewidth=0.6)
        for patch in ax.containers[1]:
            patch.set_alpha(FAIL_ALPHA)
        ax.set_xlabel("generated length (tokens)")
        ax.set_ylabel("GSM8K problems")
        ax.set_ylim(0, ymax)
        fig.tight_layout()
        # Top-K is the same run at every m -- the baseline does not depend on
        # the candidate pool -- so it is written once per model, without an m
        # in the name. Emitting it per m produced byte-identical copies whose
        # filenames implied a dependence that is not there.
        stem = (f"{model}_gsm8k_length_topk{_SFX}" if label == "Top-K"
                else f"{model}_m{m}_gsm8k_length_{SLUG[label]}{_SFX}")
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", dpi=200)
        plt.close(fig)


def _rate(value: float) -> str:
    """A percentage, or "-" for an empty bucket (no truncated requests)."""
    return "-" if value != value else f"{value:.1f}%"


def pct(numerator: int, total: int) -> float:
    return 100.0 * numerator / total if total else float("nan")


def percentile(values: list[int], q: float) -> float:
    """Nearest-rank percentile; st.quantiles needs n > 1 and interpolates."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return float(ordered[idx])


def stats(rows: list[Sample], cap: int) -> dict[str, object]:
    """Completion-length and termination summary for one arm."""
    toks = [r.tokens for r in rows]
    ok = [r.tokens for r in rows if r.passed]
    bad = [r.tokens for r in rows if not r.passed]
    truncated = [r for r in rows if r.tokens >= cap]
    stopped = [r for r in rows if r.tokens < cap]
    # Every *_pct column is a percentage, not a fraction, so the CSV reads the
    # same way the table does.
    return dict(
        n=len(rows),
        pass_pct=pct(len(ok), len(rows)),
        mean_tok=st.mean(toks) if toks else float("nan"),
        median_tok=st.median(toks) if toks else float("nan"),
        p95_tok=percentile(toks, 0.95),
        max_tok=max(toks) if toks else float("nan"),
        cap=cap,
        trunc_pct=pct(len(truncated), len(rows)),
        stop_pct=pct(len(stopped), len(rows)),
        empty_pct=pct(sum(r.empty for r in rows), len(rows)),
        invalid_pct=pct(sum(r.invalid for r in rows), len(rows)),
        mean_tok_pass=st.mean(ok) if ok else float("nan"),
        mean_tok_fail=st.mean(bad) if bad else float("nan"),
        median_tok_pass=st.median(ok) if ok else float("nan"),
        median_tok_fail=st.median(bad) if bad else float("nan"),
        pass_pct_trunc=pct(sum(r.passed for r in truncated), len(truncated)),
        pass_pct_stop=pct(sum(r.passed for r in stopped), len(stopped)),
    )


def quality_bins(rows: list[Sample], edges: list[float]) -> list[tuple[int, float, float]]:
    """(count, pass rate, binomial stderr) per length bucket."""
    out = []
    for lo, hi in zip(edges, edges[1:]):
        # Half-open buckets, closed on the last one so the cap pile-up lands
        # inside it rather than being dropped.
        take = [r for r in rows
                if lo <= r.tokens < hi or (hi == edges[-1] and r.tokens == hi)]
        n = len(take)
        if not n:
            out.append((0, float("nan"), float("nan")))
            continue
        rate = sum(r.passed for r in take) / n
        out.append((n, 100 * rate, 100 * math.sqrt(rate * (1 - rate) / n)))
    return out


def quality_figure(model: str, m: int, data: dict[str, list[Sample]]) -> None:
    """Pass rate vs completion length -- the request-level quality view.

    Buckets are equal-population deciles of the arms pooled, not fixed token
    widths: the length distribution is heavily right-skewed, so fixed widths
    put almost every request in the first two buckets and leave the tail
    buckets too thin to read a rate off. Error bars are the binomial stderr
    within the bucket.
    """
    arms = [(l, c) for l, _, c in ARMS if l in data]
    if not arms:
        return
    pooled = sorted(r.tokens for rows in data.values() for r in rows)
    if len(pooled) < 50:
        return
    edges = [float(pooled[0])]
    for q in range(1, 10):
        edge = float(pooled[min(len(pooled) - 1, q * len(pooled) // 10)])
        if edge > edges[-1]:
            edges.append(edge)
    edges.append(float(pooled[-1]))
    centres = [(lo + hi) / 2 for lo, hi in zip(edges, edges[1:])]

    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
    for label, colour in arms:
        bins = quality_bins(data[label], edges)
        xs = [c for c, (n, _, _) in zip(centres, bins) if n]
        ys = [r for n, r, _ in bins if n]
        es = [e for n, _, e in bins if n]
        ax.errorbar(xs, ys, yerr=es, marker="o", color=colour, label=label,
                    lw=SCORE_LINEWIDTH, ms=SCORE_MARKERSIZE, capsize=3,
                    markeredgecolor=MARKER_EDGECOLOR, markeredgewidth=MARKER_EDGEWIDTH)
    ax.set_xlabel("generated length (tokens)")
    ax.set_ylabel("GSM8K pass rate (%)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{model}_m{m}_gsm8k_quality_vs_length{_SFX}.{ext}",
                    bbox_inches="tight", dpi=200)
    plt.close(fig)


def _save_legend(path: Path) -> None:
    """Write a legend canvas as both PDF and PNG.

    PDF is what the paper figures use; the PNG is what gsm8k_length.md can
    actually display, since markdown will not render a PDF inline.
    """
    save_legend_pdf(plt, path)
    plt.savefig(path.with_suffix(".png"), dpi=200, bbox_inches=None, pad_inches=0.0)


def legend_pdf() -> None:
    """Separate legend files, as the other score figures ship."""
    for label, _, colour in ARMS:
        fig, ax = create_legend_canvas(plt)
        h = [plt.Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor="white", label="correct"),
             plt.Rectangle((0, 0), 1, 1, facecolor=colour, edgecolor="white",
                           alpha=FAIL_ALPHA, label="incorrect")]
        ax.legend(handles=h, ncol=2, frameon=False, loc="center")
        _save_legend(OUT / f"gsm8k_length_legend_{SLUG[label]}{_SFX}.pdf")
    fig, ax = create_legend_canvas(plt)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white", label=l)
         for l, _, c in ARMS]
    ax.legend(handles=h, ncol=3, frameon=False, loc="center")
    _save_legend(OUT / f"gsm8k_length_legend_arms{_SFX}.pdf")

    # The quality figure draws lines with markers, not filled bars, so it gets
    # its own legend rather than borrowing the histograms' colour swatches --
    # a swatch key next to a line plot misreads as a different series type.
    fig, ax = create_legend_canvas(plt)
    h = [plt.Line2D([], [], color=c, marker="o", label=l,
                    lw=SCORE_LINEWIDTH, ms=SCORE_MARKERSIZE,
                    markeredgecolor=MARKER_EDGECOLOR,
                    markeredgewidth=MARKER_EDGEWIDTH)
         for l, _, c in ARMS]
    ax.legend(handles=h, ncol=len(ARMS), frameon=False, loc="center")
    _save_legend(OUT / f"gsm8k_quality_legend_arms{_SFX}.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--m", type=int, help="only this m rung")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_plot_style(plt, sns=sns, rc_params=LARGE_RCPARAMS)
    rows, made = [], 0
    header = (f"{'model':9}{'m':>4}  {'arm':12}{'n':>6}{'pass%':>7}"
              f"{'mean':>7}{'med':>6}{'p95':>6}{'trunc%':>8}{'stop%':>7}"
              f"{'empty%':>8}{'inval%':>8}{'med ok':>8}{'med bad':>9}"
              f"{'pass|trunc':>12}{'pass|stop':>11}")
    print(header)
    print("-" * len(header))
    for model, ms in MODELS.items():
        wanted = [m for m in ms if not args.m or m == args.m]
        per_m = {m: collect(model, m) for m in wanted}
        per_m = {m: d for m, d in per_m.items() if d}
        if not per_m:
            continue
        # One scale for the whole model, so a row mixing m rungs stays honest.
        bins, ymax = model_scale(per_m)
        for i, (m, data) in enumerate(per_m.items()):
            # Top-K only on the first rung; see the naming note in figure().
            panels = data if i == 0 else {k: v for k, v in data.items() if k != "Top-K"}
            figure(model, m, panels, bins, ymax)
            quality_figure(model, m, data)
            made += 2
            for label, pattern, _ in ARMS:
                if label not in data:
                    continue
                r = data[label]
                st_ = stats(r, cap_for(r, pattern.format(mo=model, m=m)))
                print(f"{model:9}{m:>4}  {label:12}{st_['n']:>6}"
                      f"{st_['pass_pct']:>6.1f}%{st_['mean_tok']:>7.0f}"
                      f"{st_['median_tok']:>6.0f}{st_['p95_tok']:>6.0f}"
                      f"{st_['trunc_pct']:>7.2f}%{st_['stop_pct']:>6.2f}%"
                      f"{st_['empty_pct']:>7.2f}%{st_['invalid_pct']:>7.2f}%"
                      f"{st_['median_tok_pass']:>8.0f}{st_['median_tok_fail']:>9.0f}"
                      f"{_rate(st_['pass_pct_trunc']):>12}"
                      f"{_rate(st_['pass_pct_stop']):>11}")
                rows.append(dict(model=model, m=m, arm=label, **st_))
    if not rows:
        print("\nNo per-sample gsm8k records yet -- the s5 runs write them "
              "(log_samples: [gsm8k]). Re-run once those finish.")
        return
    legend_pdf()
    print("\ntrunc% = hit max_gen_toks and was cut mid-chain. stop% is its "
          "complement:\n  EOS or one of gsm8k's until-strings, which lm-eval's "
          "records cannot separate\n  (no finish_reason is logged). inval% = "
          "the flexible extractor found no\n  answer to score. Per-request "
          "latency is not logged at all; generated\n  length is the decode-step "
          "stand-in for it.")
    print(f"\nwrote {made} figures to {OUT}")
    if args.csv:
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
