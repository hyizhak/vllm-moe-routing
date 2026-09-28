# deepseek / gsm8k / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:36:30+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 3 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -0.64 | -8.58 | -8.58 | -14.53 | -12.29 | -8.64 | -11.00 | - |
| 8 | -17.82 | +109.72 | +109.72 | +83.84 | +78.75 | +109.37 | +109.44 | DEGENERATE |
| 12 | -26.83 | +65.65 | +65.65 | +66.51 | +72.69 | +65.65 | +56.72 | DEGENERATE |
| 20 | -29.96 | +47.64 | +47.64 | +76.31 | +64.27 | +47.80 | +46.62 | DEGENERATE |
| 28 | +10.89 | -10.59 | -10.59 | -24.20 | -19.18 | -10.68 | -9.34 | clean-sweep |
| 32 | +11.24 | -11.22 | -11.22 | -28.12 | -17.51 | -11.34 | -11.17 | clean-sweep |
| 48 | +12.04 | -10.74 | -10.74 | -21.96 | -28.30 | -11.06 | -10.52 | clean-sweep |
| 80 | +11.35 | -9.44 | -9.44 | +28.94 | -27.22 | -10.43 | -10.18 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 863.2 | 43.18 | 39.47 | 123.7 | 105.7 | 142.8 | 125.3 | 0.04 | 0.00 |
| 8 | 1 | 1679.6 | 1380.3 | 79.18 | 166.06 | 191.2 | 351.5 | 197.4 | 352.8 | 0.00 | 1.08 |
| 12 | 1 | 2299.6 | 1682.6 | 124.55 | 206.32 | 243.3 | 405.2 | 273.3 | 471.9 | 0.00 | 0.83 |
| 20 | 1 | 2774.8 | 1943.6 | 146.44 | 216.20 | 279.2 | 492.3 | 368.7 | 605.7 | 0.01 | 0.99 |
| 28 | 1 | 3001.0 | 3327.9 | 147.86 | 132.21 | 364.1 | 276.0 | 453.4 | 366.5 | 0.00 | 0.02 |
| 32 | 1 | 3100.6 | 3449.3 | 144.37 | 128.16 | 402.4 | 289.2 | 486.4 | 401.2 | 0.00 | 0.04 |
| 48 | 1 | 3200.3 | 3585.7 | 146.54 | 130.80 | 605.7 | 472.7 | 940.3 | 674.2 | 0.00 | 0.03 |
| 80 | 1 | 3305.4 | 3680.5 | 136.63 | 123.74 | 777.1 | 1002.0 | 3385.3 | 2463.7 | 0.01 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +11.24 | +12.04 | -0.64 | 4/5 |
| TPOT | -10.59 | -11.22 | -8.58 | 5/5 |
| ITL | -10.59 | -11.22 | -8.58 | 5/5 |
| p99 ITL | -21.96 | -28.12 | +28.94 | 4/5 |
| med TTFT | -19.18 | -28.30 | -12.29 | 5/5 |
| e2el | -10.68 | -11.34 | -8.64 | 5/5 |
| p99 TPOT | -10.52 | -11.17 | -9.34 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-comm-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 3 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -0.06 | -13.71 | -13.71 | -23.17 | -20.62 | -13.83 | -16.16 | clean-sweep |
| 8 | -17.50 | +105.06 | +105.06 | +74.03 | +68.20 | +104.65 | +105.42 | DEGENERATE |
| 12 | -26.29 | +63.89 | +63.89 | +57.22 | +68.91 | +63.91 | +55.02 | DEGENERATE |
| 20 | +15.13 | -15.05 | -15.05 | -17.28 | -17.60 | -15.09 | -14.98 | clean-sweep |
| 28 | +15.47 | -14.48 | -14.48 | -26.09 | -21.33 | -14.57 | -13.73 | clean-sweep |
| 32 | -33.11 | +51.44 | +51.44 | +93.97 | +85.26 | +52.04 | +52.31 | DEGENERATE |
| 48 | -20.46 | +23.04 | +23.04 | +99.78 | +118.61 | +25.40 | +38.62 | - |
| 80 | +16.57 | -15.75 | -15.75 | +7.43 | -2.15 | -14.50 | -9.24 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 868.3 | 43.18 | 37.26 | 123.7 | 95.0 | 142.8 | 113.4 | 0.04 | 0.01 |
| 8 | 1 | 1679.6 | 1385.7 | 79.18 | 162.37 | 191.2 | 332.8 | 197.4 | 332.0 | 0.00 | 0.95 |
| 12 | 1 | 2299.6 | 1695.1 | 124.55 | 204.12 | 243.3 | 382.6 | 273.3 | 461.6 | 0.00 | 0.95 |
| 20 | 1 | 2774.8 | 3194.5 | 146.44 | 124.39 | 279.2 | 231.0 | 368.7 | 303.8 | 0.01 | 0.01 |
| 28 | 1 | 3001.0 | 3465.2 | 147.86 | 126.45 | 364.1 | 269.1 | 453.4 | 356.7 | 0.00 | 0.00 |
| 32 | 1 | 3100.6 | 2074.1 | 144.37 | 218.63 | 402.4 | 780.5 | 486.4 | 901.2 | 0.00 | 0.09 |
| 48 | 1 | 3200.3 | 2545.6 | 146.54 | 180.31 | 605.7 | 1210.1 | 940.3 | 2055.7 | 0.00 | 0.55 |
| 80 | 1 | 3305.4 | 3853.0 | 136.63 | 115.11 | 777.1 | 834.8 | 3385.3 | 3312.6 | 0.01 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +15.13 | +16.57 | -20.46 | 3/5 |
| TPOT | -14.48 | -15.75 | +23.04 | 4/5 |
| ITL | -14.48 | -15.75 | +23.04 | 4/5 |
| p99 ITL | -17.28 | -26.09 | +99.78 | 3/5 |
| med TTFT | -17.60 | -21.33 | +118.61 | 4/5 |
| e2el | -14.50 | -15.09 | +25.40 | 4/5 |
| p99 TPOT | -13.73 | -16.16 | +38.62 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-comm-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 6 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -6.17 | +99.66 | +99.66 | +100.36 | +77.52 | +99.31 | +105.28 | DEGENERATE |
| 8 | -17.50 | +106.07 | +106.07 | +82.35 | +76.71 | +105.72 | +105.54 | DEGENERATE |
| 12 | -26.37 | +64.46 | +64.46 | +59.19 | +63.92 | +64.44 | +54.83 | DEGENERATE |
| 20 | -29.66 | +46.92 | +46.92 | +99.85 | +66.54 | +47.13 | +43.97 | DEGENERATE |
| 28 | -32.40 | +52.32 | +52.32 | +98.30 | +92.38 | +52.90 | +51.39 | DEGENERATE |
| 32 | -32.59 | +49.71 | +49.71 | +85.75 | +126.66 | +50.63 | +48.97 | DEGENERATE |
| 48 | +17.69 | -15.16 | -15.16 | -27.16 | -37.65 | -15.58 | -15.21 | clean-sweep |
| 80 | +19.01 | -15.29 | -15.29 | +29.73 | -22.13 | -16.26 | -15.91 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 868.8 | 815.2 | 43.18 | 86.20 | 123.7 | 247.9 | 142.8 | 253.5 | 0.04 | 1.06 |
| 8 | 1 | 1679.6 | 1385.6 | 79.18 | 163.17 | 191.2 | 348.7 | 197.4 | 348.8 | 0.00 | 0.99 |
| 12 | 1 | 2299.6 | 1693.1 | 124.55 | 204.83 | 243.3 | 387.4 | 273.3 | 447.9 | 0.00 | 0.99 |
| 20 | 1 | 2774.8 | 1951.9 | 146.44 | 215.14 | 279.2 | 558.0 | 368.7 | 614.1 | 0.01 | 1.01 |
| 28 | 1 | 3001.0 | 2028.6 | 147.86 | 225.23 | 364.1 | 722.0 | 453.4 | 872.3 | 0.00 | 1.02 |
| 32 | 1 | 3100.6 | 2090.2 | 144.37 | 216.13 | 402.4 | 747.4 | 486.4 | 1102.6 | 0.00 | 0.89 |
| 48 | 1 | 3200.3 | 3766.5 | 146.54 | 124.32 | 605.7 | 441.2 | 940.3 | 586.3 | 0.00 | 0.02 |
| 80 | 1 | 3305.4 | 3933.8 | 136.63 | 115.74 | 777.1 | 1008.1 | 3385.3 | 2636.1 | 0.01 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +18.35 | +19.01 | +17.69 | 2/2 |
| TPOT | -15.23 | -15.29 | -15.16 | 2/2 |
| ITL | -15.23 | -15.29 | -15.16 | 2/2 |
| p99 ITL | +1.28 | -27.16 | +29.73 | 1/2 |
| med TTFT | -29.89 | -37.65 | -22.13 | 2/2 |
| e2el | -15.92 | -16.26 | -15.58 | 2/2 |
| p99 TPOT | -15.56 | -15.91 | -15.21 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-gsm8k/deepseek-laser-comm-only-32-22-dpep4-deepep-ll-results`

</details>
