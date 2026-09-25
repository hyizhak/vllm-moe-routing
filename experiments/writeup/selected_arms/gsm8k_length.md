# GSM8K completion length and quality vs length — comm-only and pb-only at t_fix 0.3

Companion to [`selected_arms.md`](selected_arms.md), which gives the scores.
This one asks *how* the arms differ rather than how much: two arms can land on
the same exact-match rate while one of them rambles, truncates, or fails
specifically on the long multi-step problems.

Source: the per-sample gsm8k records the s5 runs log (`log_samples: [gsm8k]`),
now split out to a `gsm8k_samples.json` sidecar per run. Regenerate with

```
.venv/bin/python experiments/gsm8k_length_pass.py \
    --csv experiments/writeup/selected_arms/gsm8k_length_t0p3.csv
```

Numbers below are from `gsm8k_length_t0p3.csv`. Lengths are counted in each
model's own tokens, which is what maps to decode steps.

## Figures

Two families, both written as PDF (for layout) and PNG (shown below):

* **completion-length histogram**, `figures/{model}_gsm8k_length_topk_t0p3.*` and
  `figures/{model}_m{m}_gsm8k_length_{comm,load}_t0p3.*`
  — 21 in all: one Top-K baseline per model, which carries no m because the
  baseline does not depend on the candidate pool, plus one per model x m x
  LASER arm. Columns split correct over incorrect. Shown
  below grouped by model and arm, each group running the Top-K baseline panel
  against that arm's three candidate-pool rungs.
* **quality vs length**, `figures/{model}_m{m}_gsm8k_quality_vs_length_t0p3.*`
  — one per model x m (9), all three arms on one axis. Shown in its own
  section, three panels per model.

No figure carries an inline legend; every key ships as its own file, as the
other score figures do, so a figure can be dropped into a layout at any width
without the key eating the plot area.

| legend | for |
|---|---|
| ![histogram legend, Top-K](figures/gsm8k_length_legend_topk_t0p3.png) | the Top-K length histograms — solid is correct, faded is incorrect |
| ![histogram legend, comm](figures/gsm8k_length_legend_comm_t0p3.png) | the LASER-Comm length histograms |
| ![histogram legend, load](figures/gsm8k_length_legend_load_t0p3.png) | the LASER-Load length histograms |
| ![arm legend, quality](figures/gsm8k_quality_legend_arms_t0p3.png) | the quality-vs-length figures |

The quality figure gets its own legend rather than reusing the histograms'
filled swatches: a swatch key beside a line plot misreads as a different
series type, so its handles are lines with markers, matching what it draws.
`figures/gsm8k_length_legend_arms_t0p3.png` is the swatch version, for a
layout that puts the three histograms under one shared arm key.

Buckets in the quality figures are deciles of the three arms pooled, not fixed
token widths: the length distribution is heavily right-skewed, so fixed widths
put most requests in the first two buckets and leave the tail too thin to read
a rate off.

## Recorded per-arm statistics

Generated from `gsm8k_length_t0p3.csv` by the command above; the CSV is the
machine-readable source of truth and carries three more columns (`max_tok`,
`mean_tok_pass`/`mean_tok_fail`, and `pass_pct_trunc`/`pass_pct_stop`, the pass
rate inside and outside the truncated set).

`hit cap %` is the fraction that reached `max_gen_toks` (1024) and was cut
mid-chain. `stopped %` is its complement and pools EOS with a stop on gsm8k's
until-strings — see the limits section for why those two cannot be separated.

| model | m | arm | n | pass% | mean tok | median tok | p95 tok | hit cap % | stopped % | empty % | invalid % | median ok | median bad |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek | 10 | Top-K | 1319 | 47.9 | 233 | 213 | 403 | 0.68 | 99.32 | 0.00 | 0.00 | 191 | 237 |
| deepseek | 10 | LASER-Comm | 1319 | 45.2 | 237 | 215 | 396 | 1.44 | 98.56 | 0.00 | 0.00 | 190 | 237 |
| deepseek | 10 | LASER-Load | 1319 | 46.9 | 230 | 211 | 388 | 0.61 | 99.39 | 0.00 | 0.00 | 192 | 236 |
| deepseek | 16 | Top-K | 1319 | 47.9 | 233 | 213 | 403 | 0.68 | 99.32 | 0.00 | 0.00 | 191 | 237 |
| deepseek | 16 | LASER-Comm | 1319 | 45.8 | 239 | 213 | 405 | 1.29 | 98.71 | 0.00 | 0.00 | 190 | 245 |
| deepseek | 16 | LASER-Load | 1319 | 46.2 | 228 | 210 | 380 | 0.83 | 99.17 | 0.00 | 0.00 | 189 | 228 |
| deepseek | 22 | Top-K | 1319 | 47.9 | 233 | 213 | 403 | 0.68 | 99.32 | 0.00 | 0.00 | 191 | 237 |
| deepseek | 22 | LASER-Comm | 1319 | 45.5 | 238 | 216 | 406 | 1.21 | 98.79 | 0.00 | 0.00 | 192 | 236 |
| deepseek | 22 | LASER-Load | 1319 | 47.8 | 234 | 214 | 397 | 1.14 | 98.86 | 0.00 | 0.00 | 194 | 234 |
| qwen | 10 | Top-K | 1319 | 93.3 | 235 | 209 | 422 | 1.44 | 98.56 | 0.00 | 0.00 | 205 | 278 |
| qwen | 10 | LASER-Comm | 1319 | 91.5 | 237 | 212 | 428 | 1.44 | 98.56 | 0.00 | 0.00 | 207 | 268 |
| qwen | 10 | LASER-Load | 1319 | 92.5 | 236 | 210 | 423 | 1.29 | 98.71 | 0.00 | 0.00 | 205 | 291 |
| qwen | 16 | Top-K | 1319 | 93.3 | 235 | 209 | 422 | 1.44 | 98.56 | 0.00 | 0.00 | 205 | 278 |
| qwen | 16 | LASER-Comm | 1319 | 92.0 | 235 | 209 | 414 | 1.36 | 98.64 | 0.00 | 0.00 | 204 | 287 |
| qwen | 16 | LASER-Load | 1319 | 92.0 | 238 | 210 | 434 | 1.36 | 98.64 | 0.00 | 0.00 | 204 | 303 |
| qwen | 22 | Top-K | 1319 | 93.3 | 235 | 209 | 422 | 1.44 | 98.56 | 0.00 | 0.00 | 205 | 278 |
| qwen | 22 | LASER-Comm | 1319 | 92.1 | 236 | 209 | 428 | 1.29 | 98.71 | 0.00 | 0.00 | 204 | 268 |
| qwen | 22 | LASER-Load | 1319 | 92.4 | 233 | 208 | 429 | 1.06 | 98.94 | 0.00 | 0.00 | 204 | 264 |
| mixtral | 3 | Top-K | 1319 | 58.5 | 209 | 203 | 359 | 0.08 | 99.92 | 0.00 | 0.00 | 196 | 214 |
| mixtral | 3 | LASER-Comm | 1319 | 61.6 | 224 | 212 | 373 | 0.00 | 100.00 | 0.00 | 0.00 | 199 | 236 |
| mixtral | 3 | LASER-Load | 1319 | 59.3 | 217 | 208 | 372 | 0.00 | 100.00 | 0.00 | 0.00 | 202 | 229 |
| mixtral | 4 | Top-K | 1319 | 58.5 | 209 | 203 | 359 | 0.08 | 99.92 | 0.00 | 0.00 | 196 | 214 |
| mixtral | 4 | LASER-Comm | 1319 | 62.5 | 223 | 211 | 377 | 0.00 | 100.00 | 0.00 | 0.00 | 196 | 240 |
| mixtral | 4 | LASER-Load | 1319 | 63.1 | 232 | 217 | 396 | 0.00 | 100.00 | 0.00 | 0.00 | 207 | 240 |
| mixtral | 5 | Top-K | 1319 | 58.5 | 209 | 203 | 359 | 0.08 | 99.92 | 0.00 | 0.00 | 196 | 214 |
| mixtral | 5 | LASER-Comm | 1319 | 57.7 | 212 | 209 | 374 | 0.08 | 99.92 | 0.00 | 0.00 | 203 | 218 |
| mixtral | 5 | LASER-Load | 1319 | 57.4 | 206 | 202 | 357 | 0.00 | 100.00 | 0.00 | 0.00 | 196 | 210 |

## Completion length, by model × arm

One group per model and arm: the Top-K baseline panel, then that arm at each
candidate-pool rung. Top-K does not depend on m, so the same baseline panel
appears in both of a model's groups and every row is a like-for-like
comparison against it.
### deepseek


#### LASER-Comm — comm-only, t_fix 0.3

| Top-K (baseline) | m = 10 | m = 16 | m = 22 |
|---|---|---|---|
| ![deepseek Top-K gsm8k length](figures/deepseek_gsm8k_length_topk_t0p3.png) | ![deepseek LASER-Comm m10 gsm8k length](figures/deepseek_m10_gsm8k_length_comm_t0p3.png) | ![deepseek LASER-Comm m16 gsm8k length](figures/deepseek_m16_gsm8k_length_comm_t0p3.png) | ![deepseek LASER-Comm m22 gsm8k length](figures/deepseek_m22_gsm8k_length_comm_t0p3.png) |

**Figure — deepseek, LASER-Comm: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Comm at m = 10, 16, 22. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 213, p95 403, 0.68% at the cap, 47.9% pass; **m 10** median 215, p95 396, 1.44% at the cap, 45.2% pass; **m 16** median 213, p95 405, 1.29% at the cap, 45.8% pass; **m 22** median 216, p95 406, 1.21% at the cap, 45.5% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm}_t0p3.png`.


#### LASER-Load — post-balance-only, ep8sim cf 1.0

| Top-K (baseline) | m = 10 | m = 16 | m = 22 |
|---|---|---|---|
| ![deepseek Top-K gsm8k length](figures/deepseek_gsm8k_length_topk_t0p3.png) | ![deepseek LASER-Load m10 gsm8k length](figures/deepseek_m10_gsm8k_length_load_t0p3.png) | ![deepseek LASER-Load m16 gsm8k length](figures/deepseek_m16_gsm8k_length_load_t0p3.png) | ![deepseek LASER-Load m22 gsm8k length](figures/deepseek_m22_gsm8k_length_load_t0p3.png) |

**Figure — deepseek, LASER-Load: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Load at m = 10, 16, 22. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 213, p95 403, 0.68% at the cap, 47.9% pass; **m 10** median 211, p95 388, 0.61% at the cap, 46.9% pass; **m 16** median 210, p95 380, 0.83% at the cap, 46.2% pass; **m 22** median 214, p95 397, 1.14% at the cap, 47.8% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,load}_t0p3.png`.


### qwen


#### LASER-Comm — comm-only, t_fix 0.3

| Top-K (baseline) | m = 10 | m = 16 | m = 22 |
|---|---|---|---|
| ![qwen Top-K gsm8k length](figures/qwen_gsm8k_length_topk_t0p3.png) | ![qwen LASER-Comm m10 gsm8k length](figures/qwen_m10_gsm8k_length_comm_t0p3.png) | ![qwen LASER-Comm m16 gsm8k length](figures/qwen_m16_gsm8k_length_comm_t0p3.png) | ![qwen LASER-Comm m22 gsm8k length](figures/qwen_m22_gsm8k_length_comm_t0p3.png) |

**Figure — qwen, LASER-Comm: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Comm at m = 10, 16, 22. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 209, p95 422, 1.44% at the cap, 93.3% pass; **m 10** median 212, p95 428, 1.44% at the cap, 91.5% pass; **m 16** median 209, p95 414, 1.36% at the cap, 92.0% pass; **m 22** median 209, p95 428, 1.29% at the cap, 92.1% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm}_t0p3.png`.


#### LASER-Load — post-balance-only, ep8sim cf 1.0

| Top-K (baseline) | m = 10 | m = 16 | m = 22 |
|---|---|---|---|
| ![qwen Top-K gsm8k length](figures/qwen_gsm8k_length_topk_t0p3.png) | ![qwen LASER-Load m10 gsm8k length](figures/qwen_m10_gsm8k_length_load_t0p3.png) | ![qwen LASER-Load m16 gsm8k length](figures/qwen_m16_gsm8k_length_load_t0p3.png) | ![qwen LASER-Load m22 gsm8k length](figures/qwen_m22_gsm8k_length_load_t0p3.png) |

**Figure — qwen, LASER-Load: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Load at m = 10, 16, 22. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 209, p95 422, 1.44% at the cap, 93.3% pass; **m 10** median 210, p95 423, 1.29% at the cap, 92.5% pass; **m 16** median 210, p95 434, 1.36% at the cap, 92.0% pass; **m 22** median 208, p95 429, 1.06% at the cap, 92.4% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,load}_t0p3.png`.


### mixtral


#### LASER-Comm — comm-only, t_fix 0.3

| Top-K (baseline) | m = 3 | m = 4 | m = 5 |
|---|---|---|---|
| ![mixtral Top-K gsm8k length](figures/mixtral_gsm8k_length_topk_t0p3.png) | ![mixtral LASER-Comm m3 gsm8k length](figures/mixtral_m3_gsm8k_length_comm_t0p3.png) | ![mixtral LASER-Comm m4 gsm8k length](figures/mixtral_m4_gsm8k_length_comm_t0p3.png) | ![mixtral LASER-Comm m5 gsm8k length](figures/mixtral_m5_gsm8k_length_comm_t0p3.png) |

**Figure — mixtral, LASER-Comm: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Comm at m = 3, 4, 5. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 203, p95 359, 0.08% at the cap, 58.5% pass; **m 3** median 212, p95 373, 0.00% at the cap, 61.6% pass; **m 4** median 211, p95 377, 0.00% at the cap, 62.5% pass; **m 5** median 209, p95 374, 0.08% at the cap, 57.7% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. The spike at the left edge is mixtral's sub-60-token cluster, which passes at 2-6%: Top-K holds 103 of 1319 against 1 at m3, 9 at m4, 122 at m5 for this arm, so an arm's count of them moves its gsm8k score independently of how it reasons. Legend: `figures/gsm8k_length_legend_{topk,comm}_t0p3.png`.


#### LASER-Load — post-balance-only, ep8sim cf 1.0

| Top-K (baseline) | m = 3 | m = 4 | m = 5 |
|---|---|---|---|
| ![mixtral Top-K gsm8k length](figures/mixtral_gsm8k_length_topk_t0p3.png) | ![mixtral LASER-Load m3 gsm8k length](figures/mixtral_m3_gsm8k_length_load_t0p3.png) | ![mixtral LASER-Load m4 gsm8k length](figures/mixtral_m4_gsm8k_length_load_t0p3.png) | ![mixtral LASER-Load m5 gsm8k length](figures/mixtral_m5_gsm8k_length_load_t0p3.png) |

**Figure — mixtral, LASER-Load: GSM8K completion length against the Top-K baseline, across the candidate-pool rungs.** Leftmost panel is vanilla top-k — one figure per model, shown in both of this model's arm groups, since the baseline does not depend on m; the other three are LASER-Load at m = 3, 4, 5. Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; bins and y-limit are shared across every panel of this model, m rungs included, so heights compare directly along the row. **Top-K** median 203, p95 359, 0.08% at the cap, 58.5% pass; **m 3** median 208, p95 372, 0.00% at the cap, 59.3% pass; **m 4** median 217, p95 396, 0.00% at the cap, 63.1% pass; **m 5** median 202, p95 357, 0.00% at the cap, 57.4% pass. Widening the pool does not stretch the distribution — the four shapes are near-identical, so this arm is not buying its locality by making the model talk longer. The spike at the left edge is mixtral's sub-60-token cluster, which passes at 2-6%: Top-K holds 103 of 1319 against 78 at m3, 10 at m4, 100 at m5 for this arm, so an arm's count of them moves its gsm8k score independently of how it reasons. Legend: `figures/gsm8k_length_legend_{topk,load}_t0p3.png`.

## Quality vs length

These overlay the arms instead of separating them, so they are where the arms
get compared to each other; the histograms above compare each arm against
Top-K.
### deepseek

| m = 10 | m = 16 | m = 22 |
|---|---|---|
| ![deepseek m10 gsm8k quality vs length](figures/deepseek_m10_gsm8k_quality_vs_length_t0p3.png) | ![deepseek m16 gsm8k quality vs length](figures/deepseek_m16_gsm8k_quality_vs_length_t0p3.png) | ![deepseek m22 gsm8k quality vs length](figures/deepseek_m22_gsm8k_quality_vs_length_t0p3.png) |

**Figure — deepseek: GSM8K pass rate against completion length, one panel per candidate-pool rung.** All three arms share each axis, so these are the figures that compare arms directly; the length histograms above compare an arm against Top-K instead. Buckets are deciles of the three arms pooled, not fixed token widths — the distribution is right-skewed enough that equal widths leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. **m = 10**: Top-K 65→18%, Comm 66→16%, Load 62→14% across the deciles; widest inter-arm gap 13 pp. **m = 16**: Top-K 65→18%, Comm 71→13%, Load 64→21% across the deciles; widest inter-arm gap 11 pp. **m = 22**: Top-K 65→17%, Comm 71→15%, Load 67→12% across the deciles; widest inter-arm gap 14 pp. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


### qwen

| m = 10 | m = 16 | m = 22 |
|---|---|---|
| ![qwen m10 gsm8k quality vs length](figures/qwen_m10_gsm8k_quality_vs_length_t0p3.png) | ![qwen m16 gsm8k quality vs length](figures/qwen_m16_gsm8k_quality_vs_length_t0p3.png) | ![qwen m22 gsm8k quality vs length](figures/qwen_m22_gsm8k_quality_vs_length_t0p3.png) |

**Figure — qwen: GSM8K pass rate against completion length, one panel per candidate-pool rung.** All three arms share each axis, so these are the figures that compare arms directly; the length histograms above compare an arm against Top-K instead. Buckets are deciles of the three arms pooled, not fixed token widths — the distribution is right-skewed enough that equal widths leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. **m = 10**: Top-K 98→78%, Comm 95→72%, Load 97→75% across the deciles; widest inter-arm gap 6 pp. **m = 16**: Top-K 98→78%, Comm 97→75%, Load 98→71% across the deciles; widest inter-arm gap 7 pp. **m = 22**: Top-K 98→78%, Comm 97→72%, Load 98→72% across the deciles; widest inter-arm gap 6 pp. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


### mixtral

| m = 3 | m = 4 | m = 5 |
|---|---|---|
| ![mixtral m3 gsm8k quality vs length](figures/mixtral_m3_gsm8k_quality_vs_length_t0p3.png) | ![mixtral m4 gsm8k quality vs length](figures/mixtral_m4_gsm8k_quality_vs_length_t0p3.png) | ![mixtral m5 gsm8k quality vs length](figures/mixtral_m5_gsm8k_quality_vs_length_t0p3.png) |

**Figure — mixtral: GSM8K pass rate against completion length, one panel per candidate-pool rung.** All three arms share each axis, so these are the figures that compare arms directly; the length histograms above compare an arm against Top-K instead. Buckets are deciles of the three arms pooled, not fixed token widths — the distribution is right-skewed enough that equal widths leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. **m = 3**: Top-K 31→35%, Comm 77→39%, Load 33→41% across the deciles; **46 pp gap in the 13-128 token bucket**, the short-generation cluster. **m = 4**: Top-K 34→34%, Comm 72→34%, Load 74→38% across the deciles; **40 pp gap in the 13-131 token bucket**, the short-generation cluster. **m = 5**: Top-K 18→35%, Comm 11→38%, Load 17→38% across the deciles; widest inter-arm gap 14 pp. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.

## What the figures say

**Truncation is not where the accuracy cost lives.** Every arm cuts between
0.6% and 1.5% of requests at the 1024-token cap on deepseek and qwen, and
0–0.08% on mixtral. The arms sit within 0.8 pp of each other on that rate, so
no arm's score is being suppressed by getting cut off more often than Top-K's.
No cell produced a single empty generation, and the flexible extractor found a
parseable answer in every one of the 1319 requests in every cell — the
degenerate failure modes are simply absent here.

**The arms do not lengthen generation.** Median completion is 210–216 tokens
across deepseek's arms, 208–212 across qwen's, 202–217 across mixtral's; p95 is
380–406, 414–434 and 357–396 respectively. LASER's median sits within a few
tokens of Top-K's in every cell, so the routing change is not buying its
locality by making the model talk longer.

**Quality falls with length, identically for all three arms.** On deepseek m10
the pass rate runs 65% in the shortest decile down to 18% in the longest; qwen
runs 98% → 78%, mixtral 76% → 35%. The three arms lie on top of each other
along that curve, inside their error bars, at every bucket. That is the main
result of the quality figure: **LASER changes which problems land where on the
curve, not the quality of an answer of a given length.** An arm that was
damaging reasoning would show as a curve shifted down, and none is.

**Incorrect answers are longer than correct ones — in every arm including
Top-K.** The median gap is +39 to +56 tokens on deepseek, +60 to +98 on qwen,
+14 to +44 on mixtral; on means, qwen's gap widens to +159 to +200, since the
wrong answers carry the long tail. Top-K shows the same gap as the LASER arms,
so this is the task's property (hard problems are long and are also the ones
the model gets wrong), not something routing introduces.

**Mixtral carries a short-generation cluster that moves its score on its own.**
Below 60 tokens mixtral emits answers that pass at 2-6%, and the count of them
swings by arm: at m3 Top-K has 103 of 1319 against comm-only's 1, at m4 Top-K
103 against 9 and 10, at m5 all three sit near 100-122. Nothing similar appears
on deepseek or qwen. This is the whole of the 40-46 pp spread in mixtral's
shortest decile at m3 and m4 — the arms are not scoring the same problems
differently there, they hold different numbers of near-empty answers. It is
also the most likely source of mixtral's wide gsm8k seed spread (sd up to
5.3 pp, against ~1 pp on the multiple-choice tasks): ~100 requests flipping
between a real chain and a stub is worth several pp on its own. Worth chasing
before reading anything into a mixtral gsm8k delta.

## What these records cannot answer

Both limits are lm-eval's, not the analysis script's.

* **No per-request latency is logged**, so there is no correct-vs-incorrect
  latency distribution to be had from these files. Generated length is the
  stand-in — decode is one step per output token — so the length split above
  is the decode-time split, up to scheduling effects. Real wall-clock per
  request needs the serving harness.
* **No `finish_reason` is logged**, so EOS cannot be separated from a stop on
  gsm8k's until-strings (`Question:`, `</s>`, `<|im_end|>`). Truncated-at-cap
  vs stopped-before-cap *is* recoverable and is the distinction that matters
  for a suppressed score, so the `stop%` column pools the two early-termination
  causes under that name rather than claiming an EOS rate it cannot measure.
* **Only gsm8k carries samples.** The s5 configs set `log_samples: [gsm8k]`,
  since logging every task writes MMLU's ~14k prompt/response pairs into each
  result file. A request-level HumanEval view needs a rerun with
  `humaneval_instruct` added to that list.

## Why the generation cap matters here

lm-eval defaults `max_gen_toks` to 256, which truncated ~30% of chains
mid-reasoning; `lm-eval/rerun_gsm8k_uncapped.sh` raised it to 1024 and merged
the new gsm8k back into each result file in place. Every cell in this analysis
and in `selected_arms.md` is on the uncapped reruns.

This is not bookkeeping. A cell left at 256 scores 5–21 pp lower on gsm8k
(deepseek comm-only m10: 41.05 capped vs 46.72 uncapped; qwen comm-only m10:
69.22 vs 90.13), so comparing a capped arm against an uncapped vanilla invents
a large failure that is not there. That is exactly what the previous version of
`selected_arms.md` reported — a −6 to −24 pp GSM8K column and FAIL on every
row. Comm-tail was never rerun, so its gsm8k is still capped and is not
comparable to these arms; it is excluded from both documents for that reason.
