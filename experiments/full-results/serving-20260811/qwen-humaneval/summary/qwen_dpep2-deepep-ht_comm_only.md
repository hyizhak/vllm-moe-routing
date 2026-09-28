# qwen / humaneval / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:32:43+00:00
- model: `qwen` | dataset filter: `humaneval` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22, 26, 30
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/qwen-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.96 | +4.52 | +4.52 | +2.72 | +3.30 | +4.51 | +5.07 | - |
| 4 | -1.02 | +5.67 | +5.67 | +1.79 | +3.90 | +5.65 | +6.22 | - |
| 8 | -0.88 | -0.46 | -0.46 | -2.98 | -5.05 | -0.50 | -2.41 | - |
| 12 | +0.06 | -3.10 | -3.10 | -3.87 | -6.52 | -3.14 | -3.53 | clean-sweep |
| 16 | -0.85 | -0.56 | -0.56 | +3.48 | -4.93 | -0.59 | -2.39 | - |
| 20 | -0.71 | +1.13 | +1.13 | -1.41 | -1.72 | +1.11 | +1.01 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 422.0 | 417.9 | 63.16 | 66.01 | 131.1 | 134.7 | 139.9 | 144.6 | 0.28 | 0.37 |
| 4 | 3 | 771.1 | 763.2 | 70.77 | 74.78 | 164.8 | 167.7 | 162.1 | 168.5 | 0.30 | 0.39 |
| 8 | 3 | 1523.5 | 1510.1 | 114.75 | 114.22 | 273.1 | 265.0 | 259.5 | 246.4 | 0.45 | 0.66 |
| 12 | 3 | 1996.8 | 1997.9 | 183.38 | 177.69 | 410.1 | 394.3 | 383.3 | 358.3 | 0.37 | 0.48 |
| 16 | 3 | 2585.8 | 2563.9 | 188.19 | 187.13 | 405.9 | 420.0 | 390.4 | 371.2 | 0.74 | 0.79 |
| 20 | 3 | 3175.7 | 3153.0 | 188.61 | 190.74 | 410.1 | 404.4 | 407.6 | 400.6 | 0.39 | 1.15 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.86 | +0.06 | -1.02 | 1/6 |
| TPOT | +0.33 | -3.10 | +5.67 | 3/6 |
| ITL | +0.33 | -3.10 | +5.67 | 3/6 |
| p99 ITL | +0.19 | -3.87 | +3.48 | 3/6 |
| med TTFT | -3.33 | -6.52 | +3.90 | 4/6 |
| e2el | +0.30 | -3.14 | +5.65 | 3/6 |
| p99 TPOT | -0.69 | -3.53 | +6.22 | 3/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-humaneval/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-humaneval/qwen-laser-comm-only-32-10-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.97 | +3.65 | +3.65 | -2.14 | -0.72 | +3.62 | +3.19 | - |
| 4 | -0.97 | +2.11 | +2.11 | -6.22 | -2.78 | +2.05 | +1.12 | - |
| 8 | +2.13 | -12.79 | -12.79 | -9.32 | -13.79 | -12.79 | -15.14 | clean-sweep |
| 12 | +6.89 | -14.72 | -14.72 | -10.73 | -12.57 | -14.71 | -11.45 | clean-sweep |
| 16 | +4.98 | -8.25 | -8.25 | -6.57 | -6.40 | -8.23 | -5.75 | clean-sweep |
| 20 | +5.24 | -7.89 | -7.89 | -8.15 | -6.00 | -7.87 | -3.94 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 422.0 | 417.9 | 63.16 | 65.46 | 131.1 | 128.3 | 139.9 | 138.9 | 0.28 | 0.48 |
| 4 | 3 | 771.1 | 763.6 | 70.77 | 72.26 | 164.8 | 154.6 | 162.1 | 157.6 | 0.30 | 0.56 |
| 8 | 3 | 1523.5 | 1556.0 | 114.75 | 100.08 | 273.1 | 247.6 | 259.5 | 223.7 | 0.45 | 0.80 |
| 12 | 3 | 1996.8 | 2134.5 | 183.38 | 156.38 | 410.1 | 366.1 | 383.3 | 335.1 | 0.37 | 0.40 |
| 16 | 3 | 2585.8 | 2714.5 | 188.19 | 172.66 | 405.9 | 379.2 | 390.4 | 365.4 | 0.74 | 0.60 |
| 20 | 3 | 3175.7 | 3342.0 | 188.61 | 173.73 | 410.1 | 376.7 | 407.6 | 383.2 | 0.39 | 1.16 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.56 | +6.89 | -0.97 | 4/6 |
| TPOT | -8.07 | -14.72 | +3.65 | 4/6 |
| ITL | -8.07 | -14.72 | +3.65 | 4/6 |
| p99 ITL | -7.36 | -10.73 | -2.14 | 6/6 |
| med TTFT | -6.20 | -13.79 | -0.72 | 6/6 |
| e2el | -8.05 | -14.71 | +3.62 | 4/6 |
| p99 TPOT | -4.84 | -15.14 | +3.19 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-humaneval/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-humaneval/qwen-laser-comm-only-32-16-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.80 | +3.30 | +3.30 | -7.42 | -2.64 | +3.26 | +2.88 | - |
| 4 | -0.86 | +0.50 | +0.50 | -9.83 | -5.44 | +0.43 | -0.91 | - |
| 8 | +2.85 | -17.86 | -17.86 | -16.15 | -19.27 | -17.84 | -22.19 | clean-sweep |
| 12 | +10.44 | -18.80 | -18.80 | -12.52 | -10.69 | -18.74 | -13.11 | clean-sweep |
| 16 | +8.23 | -10.40 | -10.40 | +2.86 | -2.64 | -10.32 | -2.80 | - |
| 20 | +7.76 | -9.47 | -9.47 | +4.81 | -1.84 | -9.39 | -0.25 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.0 | 418.6 | 63.16 | 65.24 | 131.1 | 121.4 | 139.9 | 136.2 | 0.28 | 0.01 |
| 4 | 4 | 771.1 | 764.4 | 70.77 | 71.12 | 164.8 | 148.6 | 162.1 | 153.3 | 0.30 | 0.12 |
| 8 | 4 | 1523.5 | 1566.9 | 114.75 | 94.26 | 273.1 | 229.0 | 259.5 | 209.5 | 0.45 | 0.48 |
| 12 | 4 | 1996.8 | 2205.4 | 183.38 | 148.91 | 410.1 | 358.8 | 383.3 | 342.3 | 0.37 | 0.76 |
| 16 | 4 | 2585.8 | 2798.5 | 188.19 | 168.61 | 405.9 | 417.5 | 390.4 | 380.1 | 0.74 | 0.67 |
| 20 | 4 | 3175.7 | 3422.0 | 188.61 | 170.74 | 410.1 | 429.9 | 407.6 | 400.1 | 0.39 | 0.97 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +5.30 | +10.44 | -0.86 | 4/6 |
| TPOT | -9.94 | -18.80 | +3.30 | 4/6 |
| ITL | -9.94 | -18.80 | +3.30 | 4/6 |
| p99 ITL | -8.62 | -16.15 | +4.81 | 4/6 |
| med TTFT | -4.04 | -19.27 | -1.84 | 6/6 |
| e2el | -9.85 | -18.74 | +3.26 | 4/6 |
| p99 TPOT | -1.86 | -22.19 | +2.88 | 5/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-humaneval/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-humaneval/qwen-laser-comm-only-32-22-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=26) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.95 | +2.47 | +2.47 | -7.41 | -5.41 | +2.41 | +2.06 | - |
| 4 | -1.00 | +0.07 | +0.07 | -9.55 | -4.29 | +0.00 | -1.49 | - |
| 8 | +3.26 | -18.86 | -18.86 | -16.60 | -17.75 | -18.84 | -22.24 | clean-sweep |
| 12 | +10.44 | -19.02 | -19.02 | -10.91 | -11.05 | -18.96 | -13.31 | clean-sweep |
| 16 | +8.75 | -11.01 | -11.01 | +2.03 | -1.69 | -10.92 | -2.62 | - |
| 20 | +7.99 | -10.01 | -10.01 | +0.03 | -2.82 | -9.94 | -1.67 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.0 | 418.0 | 63.16 | 64.72 | 131.1 | 121.4 | 139.9 | 132.4 | 0.28 | 0.00 |
| 4 | 4 | 771.1 | 763.4 | 70.77 | 70.81 | 164.8 | 149.1 | 162.1 | 155.2 | 0.30 | 0.56 |
| 8 | 4 | 1523.5 | 1573.1 | 114.75 | 93.11 | 273.1 | 227.8 | 259.5 | 213.4 | 0.45 | 0.57 |
| 12 | 4 | 1996.8 | 2205.3 | 183.38 | 148.51 | 410.1 | 365.4 | 383.3 | 340.9 | 0.37 | 0.87 |
| 16 | 4 | 2585.8 | 2812.0 | 188.19 | 167.47 | 405.9 | 414.1 | 390.4 | 383.8 | 0.74 | 1.04 |
| 20 | 4 | 3175.7 | 3429.3 | 188.61 | 169.72 | 410.1 | 410.3 | 407.6 | 396.1 | 0.39 | 1.04 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +5.62 | +10.44 | -1.00 | 4/6 |
| TPOT | -10.51 | -19.02 | +2.47 | 4/6 |
| ITL | -10.51 | -19.02 | +2.47 | 4/6 |
| p99 ITL | -8.48 | -16.60 | +2.03 | 4/6 |
| med TTFT | -4.85 | -17.75 | -1.69 | 6/6 |
| e2el | -10.43 | -18.96 | +2.41 | 4/6 |
| p99 TPOT | -2.15 | -22.24 | +2.06 | 5/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-humaneval/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-humaneval/qwen-laser-comm-only-32-26-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=30) vs baseline

- rungs: 6 paired | 6 comparable | 0 degenerate | 6 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/6

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.91 | +2.60 | +2.60 | -3.90 | -2.42 | +2.56 | +1.88 | - |
| 4 | -0.76 | -0.21 | -0.21 | -10.88 | -5.41 | -0.28 | -1.74 | - |
| 8 | +3.15 | -18.80 | -18.80 | -13.63 | -18.30 | -18.77 | -22.54 | clean-sweep |
| 12 | +10.64 | -18.65 | -18.65 | -9.60 | -9.43 | -18.58 | -12.51 | clean-sweep |
| 16 | +8.56 | -10.57 | -10.57 | +4.40 | -0.42 | -10.47 | -2.00 | - |
| 20 | +6.69 | -7.05 | -7.05 | +8.01 | -0.58 | -6.96 | +1.30 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 422.0 | 418.1 | 63.16 | 64.80 | 131.1 | 126.0 | 139.9 | 136.5 | 0.28 | 0.23 |
| 4 | 4 | 771.1 | 765.2 | 70.77 | 70.62 | 164.8 | 146.9 | 162.1 | 153.4 | 0.30 | 0.56 |
| 8 | 4 | 1523.5 | 1571.5 | 114.75 | 93.18 | 273.1 | 235.9 | 259.5 | 212.0 | 0.45 | 0.60 |
| 12 | 4 | 1996.8 | 2209.3 | 183.38 | 149.18 | 410.1 | 370.8 | 383.3 | 347.1 | 0.37 | 0.44 |
| 16 | 4 | 2585.8 | 2807.2 | 188.19 | 168.29 | 405.9 | 423.7 | 390.4 | 388.8 | 0.74 | 0.76 |
| 20 | 4 | 3175.7 | 3388.1 | 188.61 | 175.31 | 410.1 | 443.0 | 407.6 | 405.3 | 0.39 | 1.27 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +4.92 | +10.64 | -0.91 | 4/6 |
| TPOT | -8.81 | -18.80 | +2.60 | 5/6 |
| ITL | -8.81 | -18.80 | +2.60 | 5/6 |
| p99 ITL | -6.75 | -13.63 | +8.01 | 4/6 |
| med TTFT | -3.91 | -18.30 | -0.42 | 6/6 |
| e2el | -8.72 | -18.77 | +2.56 | 5/6 |
| p99 TPOT | -1.87 | -22.54 | +1.88 | 4/6 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/qwen-humaneval/qwen-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/qwen-humaneval/qwen-laser-comm-only-32-30-dpep2-deepep-ht-results`

</details>
