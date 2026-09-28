# deepseek / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:37:22+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 3 paired | 3 comparable | 0 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -2.77 | +3.34 | +3.56 | -7.67 | -6.45 | +2.82 | +5.92 | - |
| 1024 | +2.96 | -0.54 | -1.64 | +4.06 | -19.74 | -2.49 | -0.92 | - |
| 2048 | +2.06 | -1.33 | -1.53 | -0.22 | -5.89 | -1.87 | -0.80 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 17559.5 | 17073.3 | 27.34 | 28.25 | 82.7 | 76.3 | 306.6 | 286.8 | 0.07 | 0.22 |
| 1024 | 1 | 22355.4 | 23016.4 | 39.13 | 38.92 | 136.4 | 141.9 | 1582.7 | 1270.2 | 0.00 | 0.17 |
| 2048 | 1 | 20623.3 | 21049.1 | 80.59 | 79.52 | 360.2 | 359.4 | 2859.9 | 2691.4 | 0.00 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.06 | +2.96 | -2.77 | 2/3 |
| TPOT | -0.54 | -1.33 | +3.34 | 2/3 |
| ITL | -1.53 | -1.64 | +3.56 | 2/3 |
| p99 ITL | -0.22 | -7.67 | +4.06 | 2/3 |
| med TTFT | -6.45 | -19.74 | -5.89 | 3/3 |
| e2el | -1.87 | -2.49 | +2.82 | 2/3 |
| p99 TPOT | -0.80 | -0.92 | +5.92 | 2/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/deepseek-gsm8k/deepseek-laser-pb-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
