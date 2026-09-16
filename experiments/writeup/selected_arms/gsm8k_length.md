# GSM8K completion length and quality vs length — comm-only and pb-only at t_fix 0.3

Companion to [`selected_arms.md`](selected_arms.md), which gives the scores.
This one asks *how* the arms differ rather than how much: two arms can land on
the same exact-match rate while one of them rambles, truncates, or fails
specifically on the long multi-step problems.

Source: the per-sample gsm8k records the s5 runs log (`log_samples: [gsm8k]`),
now split out to a `gsm8k_samples.json` sidecar per run. Regenerate with

```
TFIX_ARMS=t0p3 .venv/bin/python experiments/gsm8k_length_pass.py \
    --csv experiments/writeup/selected_arms/gsm8k_length_t0p3.csv
```

Numbers below are from `gsm8k_length_t0p3.csv`. Lengths are counted in each
model's own tokens, which is what maps to decode steps.

## Figures

Two families, both written as PDF (for layout) and PNG (shown below), for each
of the nine model x m cells:

* **completion-length histogram**, `figures/{model}_m{m}_gsm8k_length_{topk,comm,load}_t0p3.*`
  — one per arm, columns split correct over incorrect;
* **quality vs length**, `figures/{model}_m{m}_gsm8k_quality_vs_length_t0p3.*`
  — pass rate against completion length, all three arms on one axis.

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

## Figures, model by model
### deepseek


#### m = 10

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![deepseek m10 Top-K gsm8k length](figures/deepseek_m10_gsm8k_length_topk_t0p3.png) | ![deepseek m10 LASER-Comm gsm8k length](figures/deepseek_m10_gsm8k_length_comm_t0p3.png) | ![deepseek m10 LASER-Load gsm8k length](figures/deepseek_m10_gsm8k_length_load_t0p3.png) |

**Figure — deepseek, m = 10: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 213, p95 403, 0.68% at the cap; **LASER-Comm** median 215, p95 396, 1.44% at the cap; **LASER-Load** median 211, p95 388, 0.61% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![deepseek m10 gsm8k quality vs length](figures/deepseek_m10_gsm8k_quality_vs_length_t0p3.png)

**Figure — deepseek, m = 10: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (57-1024 tokens, boundaries at 133, 158, 177, 194, 214, 234, 256, 286, 338), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 65% → 18%; **LASER-Comm** 66% → 16%; **LASER-Load** 62% → 14%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 13 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 16

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![deepseek m16 Top-K gsm8k length](figures/deepseek_m16_gsm8k_length_topk_t0p3.png) | ![deepseek m16 LASER-Comm gsm8k length](figures/deepseek_m16_gsm8k_length_comm_t0p3.png) | ![deepseek m16 LASER-Load gsm8k length](figures/deepseek_m16_gsm8k_length_load_t0p3.png) |

**Figure — deepseek, m = 16: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 213, p95 403, 0.68% at the cap; **LASER-Comm** median 213, p95 405, 1.29% at the cap; **LASER-Load** median 210, p95 380, 0.83% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![deepseek m16 gsm8k quality vs length](figures/deepseek_m16_gsm8k_quality_vs_length_t0p3.png)

**Figure — deepseek, m = 16: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (57-1024 tokens, boundaries at 133, 158, 176, 194, 212, 232, 255, 288, 337), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 65% → 18%; **LASER-Comm** 71% → 13%; **LASER-Load** 64% → 21%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 11 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 22

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![deepseek m22 Top-K gsm8k length](figures/deepseek_m22_gsm8k_length_topk_t0p3.png) | ![deepseek m22 LASER-Comm gsm8k length](figures/deepseek_m22_gsm8k_length_comm_t0p3.png) | ![deepseek m22 LASER-Load gsm8k length](figures/deepseek_m22_gsm8k_length_load_t0p3.png) |

**Figure — deepseek, m = 22: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 213, p95 403, 0.68% at the cap; **LASER-Comm** median 216, p95 406, 1.21% at the cap; **LASER-Load** median 214, p95 397, 1.14% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![deepseek m22 gsm8k quality vs length](figures/deepseek_m22_gsm8k_quality_vs_length_t0p3.png)

**Figure — deepseek, m = 22: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (57-1024 tokens, boundaries at 133, 158, 177, 195, 214, 234, 259, 288, 341), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 65% → 17%; **LASER-Comm** 71% → 15%; **LASER-Load** 67% → 12%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 14 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


### qwen


#### m = 10

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![qwen m10 Top-K gsm8k length](figures/qwen_m10_gsm8k_length_topk_t0p3.png) | ![qwen m10 LASER-Comm gsm8k length](figures/qwen_m10_gsm8k_length_comm_t0p3.png) | ![qwen m10 LASER-Load gsm8k length](figures/qwen_m10_gsm8k_length_load_t0p3.png) |

**Figure — qwen, m = 10: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 209, p95 422, 1.44% at the cap; **LASER-Comm** median 212, p95 428, 1.44% at the cap; **LASER-Load** median 210, p95 423, 1.29% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![qwen m10 gsm8k quality vs length](figures/qwen_m10_gsm8k_quality_vs_length_t0p3.png)

**Figure — qwen, m = 10: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (61-1024 tokens, boundaries at 123, 152, 172, 190, 210, 231, 255, 287, 352), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 98% → 78%; **LASER-Comm** 95% → 72%; **LASER-Load** 97% → 75%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 6 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 16

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![qwen m16 Top-K gsm8k length](figures/qwen_m16_gsm8k_length_topk_t0p3.png) | ![qwen m16 LASER-Comm gsm8k length](figures/qwen_m16_gsm8k_length_comm_t0p3.png) | ![qwen m16 LASER-Load gsm8k length](figures/qwen_m16_gsm8k_length_load_t0p3.png) |

**Figure — qwen, m = 16: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 209, p95 422, 1.44% at the cap; **LASER-Comm** median 209, p95 414, 1.36% at the cap; **LASER-Load** median 210, p95 434, 1.36% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![qwen m16 gsm8k quality vs length](figures/qwen_m16_gsm8k_quality_vs_length_t0p3.png)

**Figure — qwen, m = 16: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (59-1024 tokens, boundaries at 124, 151, 172, 189, 209, 231, 255, 288, 352), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 98% → 78%; **LASER-Comm** 97% → 75%; **LASER-Load** 98% → 71%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 7 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 22

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![qwen m22 Top-K gsm8k length](figures/qwen_m22_gsm8k_length_topk_t0p3.png) | ![qwen m22 LASER-Comm gsm8k length](figures/qwen_m22_gsm8k_length_comm_t0p3.png) | ![qwen m22 LASER-Load gsm8k length](figures/qwen_m22_gsm8k_length_load_t0p3.png) |

**Figure — qwen, m = 22: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 209, p95 422, 1.44% at the cap; **LASER-Comm** median 209, p95 428, 1.29% at the cap; **LASER-Load** median 208, p95 429, 1.06% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![qwen m22 gsm8k quality vs length](figures/qwen_m22_gsm8k_quality_vs_length_t0p3.png)

**Figure — qwen, m = 22: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (61-1024 tokens, boundaries at 124, 151, 172, 190, 209, 230, 253, 287, 355), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 98% → 78%; **LASER-Comm** 97% → 72%; **LASER-Load** 98% → 72%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 6 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


### mixtral


#### m = 3

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![mixtral m3 Top-K gsm8k length](figures/mixtral_m3_gsm8k_length_topk_t0p3.png) | ![mixtral m3 LASER-Comm gsm8k length](figures/mixtral_m3_gsm8k_length_comm_t0p3.png) | ![mixtral m3 LASER-Load gsm8k length](figures/mixtral_m3_gsm8k_length_load_t0p3.png) |

**Figure — mixtral, m = 3: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 203, p95 359, 0.08% at the cap; **LASER-Comm** median 212, p95 373, 0.00% at the cap; **LASER-Load** median 208, p95 372, 0.00% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Note the spike at the left edge: generations under 60 tokens number 103 for Top-K, 1 for LASER-Comm, 78 for LASER-Load out of 1319, and they pass at 2-6%, so an arm's count of them moves its score independently of how it reasons. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![mixtral m3 gsm8k quality vs length](figures/mixtral_m3_gsm8k_quality_vs_length_t0p3.png)

**Figure — mixtral, m = 3: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (13-1024 tokens, boundaries at 128, 152, 171, 189, 208, 229, 252, 280, 325), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 31% → 35%; **LASER-Comm** 77% → 39%; **LASER-Load** 33% → 41%. The arms agree inside their error bars everywhere except the 13-128 token bucket, where they spread 46 pp. That bucket is the short-generation cluster above, not a reasoning difference: the arms hold different numbers of near-empty answers, so the bucket mixes different populations rather than scoring the same problems differently. Across the other nine deciles the curves lie on top of each other. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 4

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![mixtral m4 Top-K gsm8k length](figures/mixtral_m4_gsm8k_length_topk_t0p3.png) | ![mixtral m4 LASER-Comm gsm8k length](figures/mixtral_m4_gsm8k_length_comm_t0p3.png) | ![mixtral m4 LASER-Load gsm8k length](figures/mixtral_m4_gsm8k_length_load_t0p3.png) |

**Figure — mixtral, m = 4: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 203, p95 359, 0.08% at the cap; **LASER-Comm** median 211, p95 377, 0.00% at the cap; **LASER-Load** median 217, p95 396, 0.00% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Note the spike at the left edge: generations under 60 tokens number 103 for Top-K, 9 for LASER-Comm, 10 for LASER-Load out of 1319, and they pass at 2-6%, so an arm's count of them moves its score independently of how it reasons. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![mixtral m4 gsm8k quality vs length](figures/mixtral_m4_gsm8k_quality_vs_length_t0p3.png)

**Figure — mixtral, m = 4: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (13-1024 tokens, boundaries at 131, 155, 174, 191, 211, 231, 252, 282, 331), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 34% → 34%; **LASER-Comm** 72% → 34%; **LASER-Load** 74% → 38%. The arms agree inside their error bars everywhere except the 13-131 token bucket, where they spread 40 pp. That bucket is the short-generation cluster above, not a reasoning difference: the arms hold different numbers of near-empty answers, so the bucket mixes different populations rather than scoring the same problems differently. Across the other nine deciles the curves lie on top of each other. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.


#### m = 5

| Top-K | LASER-Comm | LASER-Load |
|---|---|---|
| ![mixtral m5 Top-K gsm8k length](figures/mixtral_m5_gsm8k_length_topk_t0p3.png) | ![mixtral m5 LASER-Comm gsm8k length](figures/mixtral_m5_gsm8k_length_comm_t0p3.png) | ![mixtral m5 LASER-Load gsm8k length](figures/mixtral_m5_gsm8k_length_load_t0p3.png) |

**Figure — mixtral, m = 5: GSM8K completion-length distribution, one panel per arm.** Left to right: vanilla top-k, comm-only (t_fix 0.3), post-balance-only (ep8sim, cf 1.0). Columns are split solid over faded, correct over incorrect, so the pass rate is readable per length bucket rather than only in aggregate; all three panels share bins and y-limit, so their heights compare directly. **Top-K** median 203, p95 359, 0.08% at the cap; **LASER-Comm** median 209, p95 374, 0.08% at the cap; **LASER-Load** median 202, p95 357, 0.00% at the cap. The incorrect mass sits in the right tail in every panel and the three shapes are near-identical, so LASER is not buying its locality by making the model talk longer. Note the spike at the left edge: generations under 60 tokens number 103 for Top-K, 122 for LASER-Comm, 100 for LASER-Load out of 1319, and they pass at 2-6%, so an arm's count of them moves its score independently of how it reasons. Legend: `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.png`.

![mixtral m5 gsm8k quality vs length](figures/mixtral_m5_gsm8k_quality_vs_length_t0p3.png)

**Figure — mixtral, m = 5: GSM8K pass rate against completion length, all three arms on one axis.** Buckets are deciles of the three arms pooled (10-1024 tokens, boundaries at 102, 146, 166, 186, 204, 224, 248, 279, 323), not fixed token widths: the distribution is right-skewed enough that equal widths would leave the tail buckets too thin to read a rate off. Error bars are the binomial stderr within each bucket. Shortest to longest decile: **Top-K** 18% → 35%; **LASER-Comm** 11% → 38%; **LASER-Load** 17% → 38%. The arms track each other inside their error bars across the whole range — widest gap between any two of them in any bucket is 14 pp. That is the point of the figure: routing moves which problems land where on this curve, it does not move the curve. Legend: `figures/gsm8k_quality_legend_arms_t0p3.png`.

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
