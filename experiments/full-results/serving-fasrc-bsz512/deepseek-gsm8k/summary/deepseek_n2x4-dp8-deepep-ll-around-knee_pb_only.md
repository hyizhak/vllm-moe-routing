# deepseek / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:33:47+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 12 | -0.62 | +7.54 | +7.54 | -6.45 | +1.22 | +7.46 | +6.30 | - |
| 24 | -0.72 | +1.92 | +1.92 | -14.30 | -2.79 | +1.86 | -1.70 | - |
| 36 | -0.76 | -1.39 | -1.39 | -6.50 | -3.18 | -1.41 | -4.04 | - |
| 48 | -0.59 | -4.77 | -4.83 | -5.56 | -4.85 | -4.77 | -5.37 | - |
| 63 | -0.60 | -6.12 | -5.90 | -10.48 | -4.87 | -6.12 | -6.67 | - |
| 72 | -0.06 | -5.84 | -6.14 | -8.09 | -7.24 | -5.90 | -6.37 | clean-sweep |
| 85 | +0.07 | -6.10 | -6.84 | -9.64 | -14.24 | -6.16 | -5.85 | clean-sweep |
| 98 | +0.26 | -14.52 | -17.26 | -27.14 | -9.54 | -15.26 | -26.50 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 2853.5 | 2835.9 | 19.18 | 20.62 | 38.7 | 36.2 | 49.2 | 49.8 | 0.03 | 0.08 |
| 24 | 1 | 5359.6 | 5321.2 | 23.92 | 24.38 | 44.6 | 38.3 | 57.0 | 55.4 | 0.05 | 0.10 |
| 36 | 1 | 8043.4 | 7981.9 | 29.01 | 28.61 | 48.4 | 45.3 | 65.5 | 63.4 | 0.02 | 0.06 |
| 48 | 1 | 10544.1 | 10482.3 | 34.35 | 32.71 | 61.2 | 57.8 | 76.2 | 72.5 | 0.16 | 0.05 |
| 63 | 1 | 13559.8 | 13478.3 | 38.40 | 36.05 | 83.3 | 74.6 | 91.1 | 86.7 | 0.25 | 0.19 |
| 72 | 1 | 15396.6 | 15387.0 | 39.79 | 37.47 | 98.7 | 90.7 | 105.3 | 97.7 | 0.07 | 0.03 |
| 85 | 2 | 17786.7 | 17798.7 | 42.12 | 39.55 | 132.9 | 120.1 | 154.4 | 132.4 | 0.06 | 0.12 |
| 98 | 1 | 20034.7 | 20087.4 | 49.59 | 42.39 | 212.3 | 154.7 | 311.3 | 281.6 | 0.03 | 0.19 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.59 | +0.26 | -0.76 | 2/8 |
| TPOT | -5.30 | -14.52 | +7.54 | 6/8 |
| ITL | -5.37 | -17.26 | +7.54 | 6/8 |
| p99 ITL | -8.86 | -27.14 | -5.56 | 8/8 |
| med TTFT | -4.86 | -14.24 | +1.22 | 7/8 |
| e2el | -5.34 | -15.26 | +7.46 | 6/8 |
| p99 TPOT | -5.61 | -26.50 | +6.30 | 7/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k/deepseek-laser-pb-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
