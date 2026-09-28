# deepseek / gsm8k / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:36:36+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -0.95 | +1.92 | +1.92 | -2.56 | -3.18 | +1.84 | -2.05 | - |
| 8 | +0.37 | -4.92 | -4.92 | -11.65 | -4.81 | -4.92 | -8.59 | clean-sweep |
| 12 | +0.69 | -2.57 | -2.57 | -2.49 | -2.13 | -2.56 | -3.01 | clean-sweep |
| 20 | +1.96 | -2.48 | -2.48 | -2.82 | -3.46 | -2.51 | -2.33 | clean-sweep |
| 28 | +3.61 | -3.29 | -3.29 | -2.08 | -5.07 | -3.29 | -3.16 | clean-sweep |
| 32 | +1.48 | -1.92 | -1.92 | -2.59 | -1.66 | -1.93 | -2.68 | clean-sweep |
| 48 | +1.44 | -1.77 | -1.77 | -0.86 | -1.71 | -1.75 | -1.82 | clean-sweep |
| 80 | +3.75 | -3.52 | -3.52 | +16.93 | -2.45 | -3.78 | -2.44 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 860.5 | 43.18 | 44.01 | 123.7 | 120.5 | 142.8 | 138.3 | 0.04 | 0.06 |
| 8 | 1 | 1679.6 | 1685.8 | 79.18 | 75.29 | 191.2 | 168.9 | 197.4 | 187.9 | 0.00 | 0.01 |
| 12 | 1 | 2299.6 | 2315.4 | 124.55 | 121.35 | 243.3 | 237.3 | 273.3 | 267.4 | 0.00 | 0.02 |
| 20 | 1 | 2774.8 | 2829.2 | 146.44 | 142.80 | 279.2 | 271.3 | 368.7 | 356.0 | 0.01 | 0.02 |
| 28 | 1 | 3001.0 | 3109.2 | 147.86 | 143.00 | 364.1 | 356.5 | 453.4 | 430.4 | 0.00 | 0.18 |
| 32 | 1 | 3100.6 | 3146.6 | 144.37 | 141.59 | 402.4 | 392.0 | 486.4 | 478.4 | 0.00 | 0.09 |
| 48 | 1 | 3200.3 | 3246.3 | 146.54 | 143.94 | 605.7 | 600.5 | 940.3 | 924.3 | 0.00 | 0.02 |
| 80 | 1 | 3305.4 | 3429.4 | 136.63 | 131.82 | 777.1 | 908.6 | 3385.3 | 3302.3 | 0.01 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.46 | +3.75 | -0.95 | 7/8 |
| TPOT | -2.53 | -4.92 | +1.92 | 7/8 |
| ITL | -2.53 | -4.92 | +1.92 | 7/8 |
| p99 ITL | -2.52 | -11.65 | +16.93 | 7/8 |
| med TTFT | -2.82 | -5.07 | -1.66 | 8/8 |
| e2el | -2.53 | -4.92 | +1.84 | 7/8 |
| p99 TPOT | -2.56 | -8.59 | -1.82 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-pb-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -6.49 | +100.06 | +100.06 | +83.46 | +78.62 | +99.71 | +106.16 | DEGENERATE |
| 8 | -17.63 | +105.73 | +105.73 | +69.67 | +81.98 | +105.40 | +106.44 | DEGENERATE |
| 12 | -27.30 | +67.34 | +67.34 | +57.63 | +66.51 | +67.31 | +57.66 | DEGENERATE |
| 20 | -28.87 | +45.37 | +45.37 | +73.47 | +53.79 | +45.50 | +44.99 | DEGENERATE |
| 28 | +1.32 | -1.66 | -1.66 | -11.59 | -4.41 | -1.69 | -1.58 | clean-sweep |
| 32 | -32.36 | +50.34 | +50.34 | +46.13 | +45.08 | +50.23 | +54.04 | DEGENERATE |
| 48 | +3.74 | -3.68 | -3.68 | +0.57 | +2.60 | -3.57 | -2.39 | - |
| 80 | +3.94 | -3.82 | -3.82 | +7.55 | -4.81 | -4.07 | -2.64 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 812.4 | 43.18 | 86.38 | 123.7 | 227.0 | 142.8 | 255.1 | 0.04 | 0.63 |
| 8 | 1 | 1679.6 | 1383.5 | 79.18 | 162.90 | 191.2 | 324.4 | 197.4 | 359.2 | 0.00 | 0.59 |
| 12 | 1 | 2299.6 | 1671.7 | 124.55 | 208.42 | 243.3 | 383.6 | 273.3 | 455.0 | 0.00 | 0.47 |
| 20 | 1 | 2774.8 | 1973.7 | 146.44 | 212.88 | 279.2 | 484.4 | 368.7 | 567.0 | 0.01 | 0.72 |
| 28 | 1 | 3001.0 | 3040.7 | 147.86 | 145.40 | 364.1 | 321.9 | 453.4 | 433.4 | 0.00 | 0.00 |
| 32 | 1 | 3100.6 | 2097.3 | 144.37 | 217.04 | 402.4 | 588.0 | 486.4 | 705.7 | 0.00 | 0.87 |
| 48 | 1 | 3200.3 | 3320.1 | 146.54 | 141.14 | 605.7 | 609.2 | 940.3 | 964.8 | 0.00 | 0.00 |
| 80 | 1 | 3305.4 | 3435.5 | 136.63 | 131.41 | 777.1 | 835.7 | 3385.3 | 3222.4 | 0.01 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.74 | +3.94 | +1.32 | 3/3 |
| TPOT | -3.68 | -3.82 | -1.66 | 3/3 |
| ITL | -3.68 | -3.82 | -1.66 | 3/3 |
| p99 ITL | +0.57 | -11.59 | +7.55 | 1/3 |
| med TTFT | -4.41 | -4.81 | +2.60 | 2/3 |
| e2el | -3.57 | -4.07 | -1.69 | 3/3 |
| p99 TPOT | -2.39 | -2.64 | -1.58 | 3/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-pb-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -5.95 | +98.14 | +98.14 | +76.16 | +72.27 | +97.73 | +101.71 | DEGENERATE |
| 8 | -17.39 | +106.81 | +106.81 | +78.26 | +75.27 | +106.44 | +108.55 | DEGENERATE |
| 12 | -26.63 | +65.26 | +65.26 | +60.71 | +62.64 | +65.25 | +54.05 | DEGENERATE |
| 20 | -30.51 | +48.95 | +48.95 | +84.45 | +58.23 | +49.07 | +45.57 | DEGENERATE |
| 28 | -31.29 | +49.55 | +49.55 | +87.56 | +52.54 | +49.73 | +52.98 | DEGENERATE |
| 32 | +1.55 | -1.76 | -1.76 | -6.49 | -3.21 | -1.80 | -1.66 | clean-sweep |
| 48 | +2.61 | -3.08 | -3.08 | +0.24 | -5.14 | -3.01 | -1.88 | - |
| 80 | +3.73 | -4.19 | -4.19 | -6.77 | -6.21 | -3.87 | -2.39 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 817.1 | 43.18 | 85.55 | 123.7 | 217.9 | 142.8 | 246.0 | 0.04 | 0.94 |
| 8 | 1 | 1679.6 | 1387.5 | 79.18 | 163.76 | 191.2 | 340.8 | 197.4 | 346.0 | 0.00 | 0.92 |
| 12 | 1 | 2299.6 | 1687.1 | 124.55 | 205.82 | 243.3 | 391.1 | 273.3 | 444.4 | 0.00 | 0.73 |
| 20 | 1 | 2774.8 | 1928.3 | 146.44 | 218.12 | 279.2 | 515.0 | 368.7 | 583.4 | 0.01 | 0.97 |
| 28 | 1 | 3001.0 | 2061.9 | 147.86 | 221.12 | 364.1 | 682.9 | 453.4 | 691.6 | 0.00 | 0.00 |
| 32 | 1 | 3100.6 | 3148.7 | 144.37 | 141.83 | 402.4 | 376.2 | 486.4 | 470.8 | 0.00 | 0.00 |
| 48 | 1 | 3200.3 | 3283.7 | 146.54 | 142.03 | 605.7 | 607.2 | 940.3 | 891.9 | 0.00 | 0.00 |
| 80 | 1 | 3305.4 | 3428.8 | 136.63 | 130.90 | 777.1 | 724.4 | 3385.3 | 3174.9 | 0.01 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.61 | +3.73 | +1.55 | 3/3 |
| TPOT | -3.08 | -4.19 | -1.76 | 3/3 |
| ITL | -3.08 | -4.19 | -1.76 | 3/3 |
| p99 ITL | -6.49 | -6.77 | +0.24 | 2/3 |
| med TTFT | -5.14 | -6.21 | -3.21 | 3/3 |
| e2el | -3.01 | -3.87 | -1.80 | 3/3 |
| p99 TPOT | -1.88 | -2.39 | -1.66 | 3/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-pb-only-32-22-dpep4-deepep-ll-results`

</details>
