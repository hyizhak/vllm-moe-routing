# mixtral / gsm8k / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:36:43+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.17 | -2.31 | -2.31 | -12.90 | -9.42 | -2.41 | -4.40 | clean-sweep |
| 5 | +0.24 | -5.96 | -5.96 | -13.73 | -9.89 | -5.99 | -7.20 | clean-sweep |
| 8 | +0.60 | -9.88 | -9.88 | -13.78 | -10.69 | -9.89 | -10.53 | clean-sweep |
| 12 | +1.56 | -14.85 | -14.85 | -20.13 | -16.10 | -14.86 | -17.42 | clean-sweep |
| 17 | +2.88 | -16.95 | -16.95 | -21.76 | -16.10 | -16.94 | -20.24 | clean-sweep |
| 20 | +3.24 | -18.89 | -18.89 | -19.76 | -18.32 | -18.88 | -21.83 | clean-sweep |
| 30 | +7.14 | -20.46 | -20.46 | -20.23 | -19.24 | -20.46 | -18.58 | clean-sweep |
| 50 | +9.74 | -15.76 | -15.76 | -14.36 | -17.49 | -15.78 | -14.88 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 465.2 | 35.35 | 34.53 | 87.6 | 76.3 | 106.6 | 96.6 | 0.00 | 0.19 |
| 5 | 1 | 1094.7 | 1097.3 | 43.91 | 41.29 | 97.3 | 83.9 | 116.2 | 104.7 | 0.31 | 0.27 |
| 8 | 1 | 1723.7 | 1734.1 | 54.02 | 48.68 | 105.7 | 91.2 | 132.7 | 118.5 | 0.30 | 0.05 |
| 12 | 1 | 2532.8 | 2572.4 | 72.52 | 61.75 | 138.3 | 110.5 | 163.6 | 137.3 | 0.70 | 0.10 |
| 17 | 1 | 3348.9 | 3445.4 | 97.01 | 80.57 | 174.3 | 136.4 | 210.9 | 176.9 | 0.06 | 0.08 |
| 20 | 1 | 3782.2 | 3904.7 | 111.64 | 90.55 | 195.3 | 156.7 | 238.3 | 194.6 | 0.64 | 0.15 |
| 30 | 1 | 4901.3 | 5251.3 | 164.04 | 130.48 | 325.9 | 260.0 | 337.3 | 272.4 | 0.00 | 0.06 |
| 50 | 1 | 5832.9 | 6401.2 | 311.64 | 262.52 | 728.9 | 624.2 | 631.6 | 521.2 | 0.65 | 0.10 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.22 | +9.74 | -0.17 | 7/8 |
| TPOT | -15.31 | -20.46 | -2.31 | 8/8 |
| ITL | -15.31 | -20.46 | -2.31 | 8/8 |
| p99 ITL | -17.06 | -21.76 | -12.90 | 8/8 |
| med TTFT | -16.10 | -19.24 | -9.42 | 8/8 |
| e2el | -15.32 | -20.46 | -2.41 | 8/8 |
| p99 TPOT | -16.15 | -21.83 | -4.40 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-comm-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.28 | -3.46 | -3.46 | -17.96 | -14.10 | -3.60 | -6.31 | clean-sweep |
| 5 | +0.39 | -9.55 | -9.55 | -17.67 | -15.85 | -9.61 | -12.04 | clean-sweep |
| 8 | +0.88 | -15.11 | -15.11 | -21.11 | -16.80 | -15.13 | -16.01 | clean-sweep |
| 12 | +2.26 | -21.06 | -21.06 | -27.19 | -21.81 | -21.05 | -24.07 | clean-sweep |
| 17 | +3.92 | -25.62 | -25.62 | -29.72 | -25.44 | -25.61 | -30.13 | clean-sweep |
| 20 | +4.66 | -27.07 | -27.07 | -31.36 | -25.19 | -27.05 | -31.06 | clean-sweep |
| 30 | +10.33 | -28.42 | -28.42 | -30.35 | -26.90 | -28.42 | -27.14 | clean-sweep |
| 50 | +14.94 | -23.65 | -23.65 | -29.93 | -23.67 | -23.67 | -22.22 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 464.6 | 35.35 | 34.13 | 87.6 | 71.9 | 106.6 | 91.6 | 0.00 | 0.19 |
| 5 | 1 | 1094.7 | 1099.0 | 43.91 | 39.71 | 97.3 | 80.1 | 116.2 | 97.8 | 0.31 | 0.18 |
| 8 | 1 | 1723.7 | 1739.0 | 54.02 | 45.86 | 105.7 | 83.4 | 132.7 | 110.4 | 0.30 | 0.21 |
| 12 | 1 | 2532.8 | 2590.1 | 72.52 | 57.25 | 138.3 | 100.7 | 163.6 | 127.9 | 0.70 | 0.17 |
| 17 | 1 | 3348.9 | 3480.1 | 97.01 | 72.15 | 174.3 | 122.5 | 210.9 | 157.2 | 0.06 | 0.19 |
| 20 | 1 | 3782.2 | 3958.6 | 111.64 | 81.42 | 195.3 | 134.0 | 238.3 | 178.3 | 0.64 | 0.07 |
| 30 | 1 | 4901.3 | 5407.8 | 164.04 | 117.41 | 325.9 | 227.0 | 337.3 | 246.6 | 0.00 | 0.11 |
| 50 | 1 | 5832.9 | 6704.1 | 311.64 | 237.95 | 728.9 | 510.7 | 631.6 | 482.1 | 0.65 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.09 | +14.94 | -0.28 | 7/8 |
| TPOT | -22.35 | -28.42 | -3.46 | 8/8 |
| ITL | -22.35 | -28.42 | -3.46 | 8/8 |
| p99 ITL | -28.46 | -31.36 | -17.67 | 8/8 |
| med TTFT | -22.74 | -26.90 | -14.10 | 8/8 |
| e2el | -22.36 | -28.42 | -3.60 | 8/8 |
| p99 TPOT | -23.15 | -31.06 | -6.31 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-comm-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.27 | -4.27 | -4.27 | -19.87 | -16.07 | -4.42 | -7.46 | clean-sweep |
| 5 | +0.46 | -10.75 | -10.75 | -19.80 | -14.75 | -10.80 | -13.47 | clean-sweep |
| 8 | +1.03 | -16.51 | -16.51 | -21.71 | -18.21 | -16.53 | -17.21 | clean-sweep |
| 12 | +2.18 | -23.29 | -23.29 | -27.98 | -22.88 | -23.29 | -27.21 | clean-sweep |
| 17 | +4.53 | -28.28 | -28.28 | -34.82 | -27.65 | -28.28 | -33.15 | clean-sweep |
| 20 | +4.85 | -30.05 | -30.05 | -32.50 | -27.80 | -30.02 | -34.37 | clean-sweep |
| 30 | +11.14 | -32.20 | -32.20 | -34.01 | -29.73 | -32.19 | -31.76 | clean-sweep |
| 50 | +16.96 | -26.24 | -26.24 | -28.21 | -26.53 | -26.26 | -24.33 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 466.0 | 464.7 | 35.35 | 33.84 | 87.6 | 70.2 | 106.6 | 89.5 | 0.00 | 0.26 |
| 5 | 1 | 1094.7 | 1099.8 | 43.91 | 39.19 | 97.3 | 78.0 | 116.2 | 99.1 | 0.31 | 0.30 |
| 8 | 1 | 1723.7 | 1741.6 | 54.02 | 45.10 | 105.7 | 82.8 | 132.7 | 108.6 | 0.30 | 0.43 |
| 12 | 1 | 2532.8 | 2588.1 | 72.52 | 55.63 | 138.3 | 99.6 | 163.6 | 126.2 | 0.70 | 0.26 |
| 17 | 1 | 3348.9 | 3500.6 | 97.01 | 69.57 | 174.3 | 113.6 | 210.9 | 152.6 | 0.06 | 0.24 |
| 20 | 1 | 3782.2 | 3965.7 | 111.64 | 78.09 | 195.3 | 131.8 | 238.3 | 172.0 | 0.64 | 0.24 |
| 30 | 1 | 4901.3 | 5447.5 | 164.04 | 111.22 | 325.9 | 215.1 | 337.3 | 237.0 | 0.00 | 0.21 |
| 50 | 1 | 5832.9 | 6822.4 | 311.64 | 229.86 | 728.9 | 523.2 | 631.6 | 464.1 | 0.65 | 0.20 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.36 | +16.96 | -0.27 | 7/8 |
| TPOT | -24.76 | -32.20 | -4.27 | 8/8 |
| ITL | -24.76 | -32.20 | -4.27 | 8/8 |
| p99 ITL | -28.10 | -34.82 | -19.80 | 8/8 |
| med TTFT | -24.70 | -29.73 | -14.75 | 8/8 |
| e2el | -24.77 | -32.19 | -4.42 | 8/8 |
| p99 TPOT | -25.77 | -34.37 | -7.46 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-gsm8k/mixtral-laser-comm-only-6-5-dpep4-deepep-ll-results`

</details>
