# mixtral / gsm8k / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:35:19+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 6/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.25 | +1.88 | +1.88 | -5.98 | -5.31 | +1.78 | +0.52 | - |
| 5 | -0.11 | -0.21 | -0.12 | -6.24 | -4.33 | -0.26 | -0.12 | clean-sweep |
| 8 | -0.03 | -1.63 | -1.63 | -11.67 | -4.76 | -1.67 | -2.68 | clean-sweep |
| 12 | +0.07 | -2.49 | -2.49 | -3.38 | -3.01 | -2.50 | -3.13 | clean-sweep |
| 17 | +0.38 | -5.18 | -5.18 | -4.49 | -6.50 | -5.19 | -5.79 | clean-sweep |
| 20 | +0.31 | -3.74 | -3.74 | -4.77 | -4.72 | -3.74 | -3.87 | clean-sweep |
| 30 | +0.94 | -1.15 | -1.15 | +0.23 | -2.28 | -1.18 | -0.99 | - |
| 50 | +1.52 | -1.61 | -1.61 | -2.72 | -21.78 | -1.76 | -2.08 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 481.2 | 25.35 | 25.83 | 73.6 | 69.2 | 92.7 | 87.8 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1133.6 | 32.26 | 32.19 | 83.8 | 78.6 | 97.8 | 93.6 | 0.05 | 0.00 |
| 8 | 1 | 1787.7 | 1787.2 | 40.13 | 39.47 | 96.1 | 84.8 | 111.8 | 106.4 | 0.01 | 0.00 |
| 12 | 1 | 2645.7 | 2647.7 | 56.15 | 54.75 | 112.0 | 108.3 | 135.3 | 131.2 | 0.00 | 0.00 |
| 17 | 1 | 3522.8 | 3536.1 | 79.31 | 75.19 | 120.6 | 115.2 | 182.7 | 170.9 | 0.05 | 0.42 |
| 20 | 1 | 3975.9 | 3988.2 | 89.87 | 86.51 | 143.7 | 136.8 | 208.7 | 198.9 | 0.13 | 0.42 |
| 30 | 1 | 4634.1 | 4677.6 | 92.28 | 91.22 | 142.6 | 142.9 | 219.7 | 214.7 | 0.22 | 0.62 |
| 50 | 1 | 5241.5 | 5321.3 | 87.77 | 86.36 | 139.1 | 135.4 | 423.9 | 331.6 | 0.00 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.19 | +1.52 | -0.25 | 5/8 |
| TPOT | -1.62 | -5.18 | +1.88 | 7/8 |
| ITL | -1.62 | -5.18 | +1.88 | 7/8 |
| p99 ITL | -4.63 | -11.67 | +0.23 | 7/8 |
| med TTFT | -4.74 | -21.78 | -2.28 | 8/8 |
| e2el | -1.72 | -5.19 | +1.78 | 7/8 |
| p99 TPOT | -2.38 | -5.79 | +0.52 | 7/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-pb-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 5/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.25 | +1.96 | +1.96 | -5.59 | -5.09 | +1.86 | +0.97 | - |
| 5 | +0.03 | +0.36 | +0.36 | -5.70 | -4.15 | +0.29 | +1.82 | - |
| 8 | -0.00 | -1.37 | -1.37 | -11.80 | -5.86 | -1.43 | -2.81 | clean-sweep |
| 12 | +0.18 | -2.68 | -2.68 | -2.91 | -3.76 | -2.69 | -1.90 | clean-sweep |
| 17 | +0.38 | -5.52 | -5.52 | -2.58 | -6.42 | -5.52 | -6.23 | clean-sweep |
| 20 | +0.49 | -3.38 | -3.38 | -2.84 | -4.06 | -3.38 | -3.19 | clean-sweep |
| 30 | +1.55 | -1.86 | -1.86 | -3.56 | -1.39 | -1.85 | -1.80 | clean-sweep |
| 50 | +1.62 | -1.57 | -1.57 | +0.68 | -22.87 | -1.80 | -1.94 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 481.2 | 25.35 | 25.85 | 73.6 | 69.5 | 92.7 | 88.0 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1135.2 | 32.26 | 32.38 | 83.8 | 79.0 | 97.8 | 93.8 | 0.05 | 0.12 |
| 8 | 1 | 1787.7 | 1787.6 | 40.13 | 39.58 | 96.1 | 84.7 | 111.8 | 105.2 | 0.01 | 0.00 |
| 12 | 1 | 2645.7 | 2650.4 | 56.15 | 54.64 | 112.0 | 108.8 | 135.3 | 130.2 | 0.00 | 0.16 |
| 17 | 1 | 3522.8 | 3536.2 | 79.31 | 74.93 | 120.6 | 117.5 | 182.7 | 171.0 | 0.05 | 0.08 |
| 20 | 1 | 3975.9 | 3995.4 | 89.87 | 86.83 | 143.7 | 139.6 | 208.7 | 200.3 | 0.13 | 0.23 |
| 30 | 1 | 4634.1 | 4705.9 | 92.28 | 90.57 | 142.6 | 137.5 | 219.7 | 216.6 | 0.22 | 0.00 |
| 50 | 1 | 5241.5 | 5326.4 | 87.77 | 86.39 | 139.1 | 140.1 | 423.9 | 326.9 | 0.00 | 0.62 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.28 | +1.62 | -0.25 | 6/8 |
| TPOT | -1.71 | -5.52 | +1.96 | 6/8 |
| ITL | -1.71 | -5.52 | +1.96 | 6/8 |
| p99 ITL | -3.23 | -11.80 | +0.68 | 7/8 |
| med TTFT | -4.62 | -22.87 | -1.39 | 8/8 |
| e2el | -1.83 | -5.52 | +1.86 | 6/8 |
| p99 TPOT | -1.92 | -6.23 | +1.82 | 6/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-pb-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 5/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.23 | +1.72 | +1.72 | -5.70 | -4.79 | +1.63 | +0.71 | - |
| 5 | +0.18 | +0.17 | +0.26 | -5.07 | -2.36 | +0.12 | +1.23 | - |
| 8 | -0.01 | -0.57 | -0.57 | -7.69 | -3.88 | -0.61 | -1.28 | clean-sweep |
| 12 | -0.14 | -2.83 | -2.83 | -3.46 | -3.87 | -2.84 | -2.09 | clean-sweep |
| 17 | +0.33 | -4.73 | -4.73 | -6.01 | -6.89 | -4.75 | -5.17 | clean-sweep |
| 20 | +0.49 | -4.63 | -4.63 | -9.09 | -5.77 | -4.64 | -4.33 | clean-sweep |
| 30 | +0.92 | -1.08 | -1.08 | +1.13 | -1.48 | -1.09 | -0.82 | - |
| 50 | +1.57 | -1.62 | -1.62 | -2.04 | -22.42 | -1.81 | -2.03 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 482.4 | 481.2 | 25.35 | 25.79 | 73.6 | 69.4 | 92.7 | 88.3 | 0.00 | 0.00 |
| 5 | 1 | 1134.8 | 1136.8 | 32.26 | 32.32 | 83.8 | 79.5 | 97.8 | 95.5 | 0.05 | 0.00 |
| 8 | 1 | 1787.7 | 1787.6 | 40.13 | 39.90 | 96.1 | 88.7 | 111.8 | 107.4 | 0.01 | 0.09 |
| 12 | 1 | 2645.7 | 2642.1 | 56.15 | 54.56 | 112.0 | 108.2 | 135.3 | 130.1 | 0.00 | 0.21 |
| 17 | 1 | 3522.8 | 3534.4 | 79.31 | 75.55 | 120.6 | 113.4 | 182.7 | 170.1 | 0.05 | 0.05 |
| 20 | 1 | 3975.9 | 3995.3 | 89.87 | 85.71 | 143.7 | 130.6 | 208.7 | 196.7 | 0.13 | 0.00 |
| 30 | 1 | 4634.1 | 4676.6 | 92.28 | 91.28 | 142.6 | 144.2 | 219.7 | 216.4 | 0.22 | 0.28 |
| 50 | 1 | 5241.5 | 5323.7 | 87.77 | 86.35 | 139.1 | 136.3 | 423.9 | 328.8 | 0.00 | 0.22 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.26 | +1.57 | -0.23 | 5/8 |
| TPOT | -1.35 | -4.73 | +1.72 | 6/8 |
| ITL | -1.35 | -4.73 | +1.72 | 6/8 |
| p99 ITL | -5.38 | -9.09 | +1.13 | 7/8 |
| med TTFT | -4.34 | -22.42 | -1.48 | 8/8 |
| e2el | -1.45 | -4.75 | +1.63 | 6/8 |
| p99 TPOT | -1.66 | -5.17 | +1.23 | 6/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-gsm8k/mixtral-laser-pb-only-6-5-dpep4-deepep-ll-results`

</details>
