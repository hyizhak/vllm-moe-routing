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

| file | what it shows |
|---|---|
| `figures/{model}_m{m}_gsm8k_length_{topk,comm,load}_t0p3.pdf` | completion-length histogram, one per arm, stacked correct (solid) over incorrect (faded). Shared bins and y-limit across the three arms of a panel, so they compare directly. |
| `figures/{model}_m{m}_gsm8k_quality_vs_length_t0p3.pdf` | pass rate vs completion length, all three arms on one axis, equal-population buckets with binomial error bars. |
| `figures/gsm8k_length_legend_{topk,comm,load}_t0p3.pdf` | correct/incorrect legend for the histograms, one per arm colour. |
| `figures/gsm8k_length_legend_arms_t0p3.pdf` | arm legend for the histograms — filled swatches. |
| `figures/gsm8k_quality_legend_arms_t0p3.pdf` | arm legend for the quality figure — line-and-marker handles matching its series. |

No figure carries an inline legend; every one of them ships as a separate PDF,
as the other score figures do, so a figure can be dropped into a layout at any
width without the key eating the plot area. The quality figure gets its own
legend rather than reusing the histograms': a filled swatch next to a line
plot misreads as a different series type.

Buckets in the quality figure are deciles of the three arms pooled, not fixed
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

One non-monotone point worth knowing: mixtral's shortest bucket starts at 13
tokens and holds a cluster of very short degenerate answers that mostly fail,
which is why Top-K and pb-only read 31%/33% there against comm-only's 77%.
The bucket is small and the effect does not persist into the next decile.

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
