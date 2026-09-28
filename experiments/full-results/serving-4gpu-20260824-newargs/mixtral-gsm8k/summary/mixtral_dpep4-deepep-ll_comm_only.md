# mixtral / gsm8k / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:35:12+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.11 | -2.60 | -2.60 | -14.51 | -13.66 | -2.75 | -5.48 | clean-sweep |
| 5 | +0.37 | -6.44 | -6.44 | -16.06 | -11.19 | -6.51 | -6.34 | clean-sweep |
| 8 | +0.60 | -11.11 | -11.11 | -21.77 | -13.48 | -11.15 | -11.94 | clean-sweep |
| 12 | +1.47 | -17.16 | -17.16 | -17.06 | -16.12 | -17.15 | -17.53 | clean-sweep |
| 17 | +2.70 | -21.12 | -21.12 | -16.30 | -21.16 | -21.12 | -23.65 | clean-sweep |
| 20 | +3.14 | -19.15 | -19.15 | -22.19 | -20.68 | -19.18 | -20.23 | clean-sweep |
| 30 | +8.81 | -8.96 | -8.96 | -8.50 | -12.84 | -9.01 | -8.36 | clean-sweep |
| 50 | +8.68 | -8.26 | -8.26 | -7.36 | -32.56 | -8.61 | -8.71 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 481.9 | 25.35 | 24.69 | 73.6 | 62.9 | 92.7 | 80.1 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1139.1 | 32.26 | 30.18 | 83.8 | 70.3 | 97.8 | 86.9 | 0.05 | 0.07 |
| 8 | 1 | 1787.7 | 1798.4 | 40.13 | 35.67 | 96.1 | 75.1 | 111.8 | 96.7 | 0.01 | 0.03 |
| 12 | 1 | 2645.7 | 2684.5 | 56.15 | 46.51 | 112.0 | 92.9 | 135.3 | 113.5 | 0.00 | 0.04 |
| 17 | 1 | 3522.8 | 3617.8 | 79.31 | 62.56 | 120.6 | 101.0 | 182.7 | 144.1 | 0.05 | 0.12 |
| 20 | 1 | 3975.9 | 4100.7 | 89.87 | 72.66 | 143.7 | 111.8 | 208.7 | 165.6 | 0.13 | 0.02 |
| 30 | 1 | 4634.1 | 5042.4 | 92.28 | 84.02 | 142.6 | 130.5 | 219.7 | 191.5 | 0.22 | 0.05 |
| 50 | 1 | 5241.5 | 5696.6 | 87.77 | 80.53 | 139.1 | 128.9 | 423.9 | 285.9 | 0.00 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.08 | +8.81 | -0.11 | 7/8 |
| TPOT | -10.04 | -21.12 | -2.60 | 8/8 |
| ITL | -10.04 | -21.12 | -2.60 | 8/8 |
| p99 ITL | -16.18 | -22.19 | -7.36 | 8/8 |
| med TTFT | -14.89 | -32.56 | -11.19 | 8/8 |
| e2el | -10.08 | -21.12 | -2.75 | 8/8 |
| p99 TPOT | -10.32 | -23.65 | -5.48 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-comm-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.06 | -3.19 | -3.19 | -21.87 | -17.56 | -3.39 | -6.23 | clean-sweep |
| 5 | +0.69 | -10.69 | -10.69 | -23.01 | -16.95 | -10.79 | -10.32 | clean-sweep |
| 8 | +0.94 | -16.08 | -16.08 | -27.54 | -20.70 | -16.14 | -17.41 | clean-sweep |
| 12 | +2.17 | -24.82 | -24.82 | -29.66 | -22.74 | -24.82 | -26.99 | clean-sweep |
| 17 | +3.53 | -29.58 | -29.58 | -23.39 | -29.37 | -29.58 | -32.86 | clean-sweep |
| 20 | +4.38 | -28.33 | -28.33 | -31.89 | -30.21 | -28.35 | -30.44 | clean-sweep |
| 30 | +14.52 | -14.26 | -14.26 | -12.96 | -18.45 | -14.32 | -13.57 | clean-sweep |
| 50 | +13.23 | -11.95 | -11.95 | -13.95 | -37.94 | -12.38 | -12.29 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 482.1 | 25.35 | 24.54 | 73.6 | 57.5 | 92.7 | 76.4 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1142.6 | 32.26 | 28.81 | 83.8 | 64.5 | 97.8 | 81.2 | 0.05 | 0.03 |
| 8 | 1 | 1787.7 | 1804.6 | 40.13 | 33.68 | 96.1 | 69.6 | 111.8 | 88.6 | 0.01 | 0.00 |
| 12 | 1 | 2645.7 | 2703.2 | 56.15 | 42.21 | 112.0 | 78.8 | 135.3 | 104.5 | 0.00 | 0.07 |
| 17 | 1 | 3522.8 | 3647.0 | 79.31 | 55.84 | 120.6 | 92.4 | 182.7 | 129.1 | 0.05 | 0.14 |
| 20 | 1 | 3975.9 | 4150.2 | 89.87 | 64.41 | 143.7 | 97.9 | 208.7 | 145.7 | 0.13 | 0.06 |
| 30 | 1 | 4634.1 | 5307.2 | 92.28 | 79.12 | 142.6 | 124.1 | 219.7 | 179.1 | 0.22 | 0.08 |
| 50 | 1 | 5241.5 | 5934.7 | 87.77 | 77.29 | 139.1 | 119.7 | 423.9 | 263.1 | 0.00 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.85 | +14.52 | -0.06 | 7/8 |
| TPOT | -15.17 | -29.58 | -3.19 | 8/8 |
| ITL | -15.17 | -29.58 | -3.19 | 8/8 |
| p99 ITL | -23.20 | -31.89 | -12.96 | 8/8 |
| med TTFT | -21.72 | -37.94 | -16.95 | 8/8 |
| e2el | -15.23 | -29.58 | -3.39 | 8/8 |
| p99 TPOT | -15.49 | -32.86 | -6.23 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-comm-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.02 | -4.84 | -4.84 | -24.91 | -18.58 | -5.04 | -9.10 | clean-sweep |
| 5 | +0.70 | -12.61 | -12.61 | -24.85 | -20.08 | -12.72 | -13.51 | clean-sweep |
| 8 | +1.16 | -18.39 | -18.39 | -30.79 | -23.22 | -18.45 | -20.31 | clean-sweep |
| 12 | +2.32 | -26.82 | -26.82 | -27.82 | -24.78 | -26.81 | -29.11 | clean-sweep |
| 17 | +4.07 | -32.84 | -32.84 | -27.05 | -32.84 | -32.84 | -36.08 | clean-sweep |
| 20 | +5.21 | -32.36 | -32.36 | -31.40 | -32.90 | -32.37 | -34.92 | clean-sweep |
| 30 | +17.25 | -16.41 | -16.41 | -14.96 | -20.54 | -16.47 | -15.10 | clean-sweep |
| 50 | +15.41 | -13.71 | -13.71 | -12.71 | -40.41 | -14.16 | -13.97 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 482.3 | 25.35 | 24.13 | 73.6 | 55.3 | 92.7 | 75.5 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1142.8 | 32.26 | 28.19 | 83.8 | 63.0 | 97.8 | 78.2 | 0.05 | 0.13 |
| 8 | 1 | 1787.7 | 1808.4 | 40.13 | 32.75 | 96.1 | 66.5 | 111.8 | 85.8 | 0.01 | 0.05 |
| 12 | 1 | 2645.7 | 2707.1 | 56.15 | 41.09 | 112.0 | 80.9 | 135.3 | 101.8 | 0.00 | 0.07 |
| 17 | 1 | 3522.8 | 3666.2 | 79.31 | 53.26 | 120.6 | 88.0 | 182.7 | 122.7 | 0.05 | 0.02 |
| 20 | 1 | 3975.9 | 4183.1 | 89.87 | 60.78 | 143.7 | 98.6 | 208.7 | 140.1 | 0.13 | 0.09 |
| 30 | 1 | 4634.1 | 5433.5 | 92.28 | 77.14 | 142.6 | 121.3 | 219.7 | 174.6 | 0.22 | 0.09 |
| 50 | 1 | 5241.5 | 6049.3 | 87.77 | 75.74 | 139.1 | 121.5 | 423.9 | 252.6 | 0.00 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.19 | +17.25 | -0.02 | 7/8 |
| TPOT | -17.40 | -32.84 | -4.84 | 8/8 |
| ITL | -17.40 | -32.84 | -4.84 | 8/8 |
| p99 ITL | -25.98 | -31.40 | -12.71 | 8/8 |
| med TTFT | -24.00 | -40.41 | -18.58 | 8/8 |
| e2el | -17.46 | -32.84 | -5.04 | 8/8 |
| p99 TPOT | -17.71 | -36.08 | -9.10 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-comm-only-6-5-dpep4-deepep-ll-results`

</details>
