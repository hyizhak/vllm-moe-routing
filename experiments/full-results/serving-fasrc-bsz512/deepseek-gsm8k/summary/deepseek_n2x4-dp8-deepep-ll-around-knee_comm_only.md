# deepseek / gsm8k / n2x4-dp8-deepep-ll-around-knee / comm-only (full-results)

- generated: 2026-09-03T14:33:42+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 1 degenerate | 7 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/7

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 12 | -0.34 | +2.24 | +2.24 | -2.97 | +0.48 | +2.21 | +1.94 | - |
| 24 | -0.21 | +0.20 | +0.20 | -4.50 | -2.01 | +0.18 | -1.12 | - |
| 36 | -0.27 | +2.53 | +2.53 | +7.74 | +2.39 | +2.54 | +14.77 | - |
| 48 | -0.37 | -0.31 | -0.34 | -4.27 | +0.14 | -0.32 | -0.58 | - |
| 63 | -0.25 | -0.28 | -0.15 | +2.30 | +1.48 | -0.26 | -0.45 | - |
| 72 | -17.71 | +195.26 | +191.79 | +273.70 | +174.21 | +195.00 | +209.00 | DEGENERATE |
| 85 | -8.71 | +17.50 | +16.68 | +5.40 | +1.80 | +17.16 | +58.65 | - |
| 98 | -0.09 | +0.25 | +0.50 | +3.20 | +1.57 | +0.56 | +0.13 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 2853.5 | 2843.8 | 19.18 | 19.61 | 38.7 | 37.6 | 49.2 | 49.5 | 0.03 | 0.05 |
| 24 | 1 | 5359.6 | 5348.1 | 23.92 | 23.97 | 44.6 | 42.6 | 57.0 | 55.9 | 0.05 | 0.04 |
| 36 | 1 | 8043.4 | 8021.3 | 29.01 | 29.74 | 48.4 | 52.2 | 65.5 | 67.0 | 0.02 | 0.06 |
| 48 | 1 | 10544.1 | 10505.4 | 34.35 | 34.25 | 61.2 | 58.6 | 76.2 | 76.3 | 0.16 | 0.01 |
| 63 | 1 | 13559.8 | 13525.8 | 38.40 | 38.29 | 83.3 | 85.2 | 91.1 | 92.5 | 0.25 | 0.02 |
| 72 | 1 | 15396.6 | 12669.5 | 39.79 | 117.50 | 98.7 | 368.9 | 105.3 | 288.7 | 0.07 | 0.21 |
| 85 | 2 | 17786.7 | 16236.8 | 42.12 | 49.50 | 132.9 | 140.1 | 154.4 | 157.2 | 0.06 | 0.09 |
| 98 | 1 | 20034.7 | 20016.6 | 49.59 | 49.72 | 212.3 | 219.1 | 311.3 | 316.2 | 0.03 | 0.05 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.27 | -0.09 | -8.71 | 0/7 |
| TPOT | +0.25 | -0.31 | +17.50 | 2/7 |
| ITL | +0.50 | -0.34 | +16.68 | 2/7 |
| p99 ITL | +2.30 | -4.50 | +7.74 | 3/7 |
| med TTFT | +1.48 | -2.01 | +2.39 | 1/7 |
| e2el | +0.56 | -0.32 | +17.16 | 2/7 |
| p99 TPOT | +0.13 | -1.12 | +58.65 | 3/7 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/deepseek-gsm8k/deepseek-laser-comm-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
