# mixtral / humaneval / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:35:33+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 7/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.10 | -0.88 | -0.88 | -6.92 | -3.08 | -0.97 | -2.04 | clean-sweep |
| 5 | +0.21 | -3.59 | -3.59 | -6.64 | -9.36 | -3.64 | -2.14 | clean-sweep |
| 8 | +0.56 | -7.24 | -7.24 | -6.31 | -10.41 | -7.25 | -4.81 | clean-sweep |
| 12 | +0.94 | -7.19 | -7.19 | -4.96 | -7.49 | -7.18 | -6.43 | clean-sweep |
| 17 | +1.76 | -5.74 | -5.74 | -6.87 | -7.63 | -5.79 | -6.17 | clean-sweep |
| 20 | +4.96 | -5.64 | -5.64 | -1.12 | -5.93 | -5.65 | -5.39 | clean-sweep |
| 30 | +5.60 | -5.72 | -5.72 | -3.42 | -6.12 | -6.00 | -5.71 | clean-sweep |
| 50 | +5.60 | -5.69 | -5.69 | -3.77 | +3.13 | -5.56 | -5.85 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 481.0 | 27.76 | 27.52 | 114.5 | 106.6 | 122.7 | 118.9 | 0.00 | 0.00 |
| 5 | 1 | 1131.1 | 1133.5 | 40.08 | 38.65 | 117.0 | 109.3 | 147.2 | 133.4 | 0.22 | 0.00 |
| 8 | 1 | 1763.7 | 1773.6 | 56.36 | 52.28 | 118.3 | 110.8 | 184.1 | 165.0 | 0.70 | 0.60 |
| 12 | 1 | 2559.5 | 2583.7 | 83.01 | 77.04 | 127.1 | 120.8 | 256.9 | 237.7 | 0.00 | 0.61 |
| 17 | 1 | 3404.4 | 3464.2 | 99.22 | 93.53 | 149.4 | 139.2 | 348.5 | 321.9 | 0.67 | 0.26 |
| 20 | 1 | 3725.6 | 3910.3 | 102.23 | 96.46 | 149.5 | 147.9 | 385.7 | 362.8 | 0.05 | 0.65 |
| 30 | 1 | 4162.0 | 4395.0 | 100.57 | 94.82 | 151.0 | 145.8 | 943.2 | 885.5 | 0.66 | 0.69 |
| 50 | 1 | 4352.6 | 4596.1 | 103.13 | 97.26 | 151.3 | 145.6 | 1061.9 | 1095.2 | 0.16 | 0.64 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.35 | +5.60 | +0.10 | 8/8 |
| TPOT | -5.70 | -7.24 | -0.88 | 8/8 |
| ITL | -5.70 | -7.24 | -0.88 | 8/8 |
| p99 ITL | -5.64 | -6.92 | -1.12 | 8/8 |
| med TTFT | -6.80 | -10.41 | +3.13 | 7/8 |
| e2el | -5.72 | -7.25 | -0.97 | 8/8 |
| p99 TPOT | -5.55 | -6.43 | -2.04 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-pb-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.14 | -0.80 | -0.80 | -7.15 | -1.72 | -0.88 | -0.83 | clean-sweep |
| 5 | +0.11 | -3.09 | -3.09 | -6.84 | -8.71 | -3.17 | -3.05 | clean-sweep |
| 8 | +0.58 | -6.71 | -6.71 | -6.41 | -7.14 | -6.70 | -4.32 | clean-sweep |
| 12 | +0.85 | -6.90 | -6.90 | -8.87 | -7.07 | -6.90 | -6.22 | clean-sweep |
| 17 | +1.65 | -6.15 | -6.15 | -6.58 | -8.07 | -6.20 | -6.23 | clean-sweep |
| 20 | +4.83 | -5.61 | -5.61 | -0.51 | -8.14 | -5.62 | -5.14 | clean-sweep |
| 30 | +5.77 | -5.78 | -5.78 | -1.95 | -5.86 | -6.11 | -5.82 | clean-sweep |
| 50 | +5.92 | -5.98 | -5.98 | -3.38 | -4.89 | -5.85 | -5.99 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 481.2 | 27.76 | 27.54 | 114.5 | 106.4 | 122.7 | 120.6 | 0.00 | 0.00 |
| 5 | 1 | 1131.1 | 1132.3 | 40.08 | 38.84 | 117.0 | 109.0 | 147.2 | 134.4 | 0.22 | 0.00 |
| 8 | 1 | 1763.7 | 1774.0 | 56.36 | 52.58 | 118.3 | 110.7 | 184.1 | 171.0 | 0.70 | 0.19 |
| 12 | 1 | 2559.5 | 2581.2 | 83.01 | 77.29 | 127.1 | 115.8 | 256.9 | 238.8 | 0.00 | 0.00 |
| 17 | 1 | 3404.4 | 3460.6 | 99.22 | 93.12 | 149.4 | 139.6 | 348.5 | 320.3 | 0.67 | 0.12 |
| 20 | 1 | 3725.6 | 3905.5 | 102.23 | 96.50 | 149.5 | 148.8 | 385.7 | 354.3 | 0.05 | 0.53 |
| 30 | 1 | 4162.0 | 4402.1 | 100.57 | 94.75 | 151.0 | 148.0 | 943.2 | 887.9 | 0.66 | 0.00 |
| 50 | 1 | 4352.6 | 4610.1 | 103.13 | 96.96 | 151.3 | 146.1 | 1061.9 | 1010.1 | 0.16 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.25 | +5.92 | +0.11 | 8/8 |
| TPOT | -5.88 | -6.90 | -0.80 | 8/8 |
| ITL | -5.88 | -6.90 | -0.80 | 8/8 |
| p99 ITL | -6.49 | -8.87 | -0.51 | 8/8 |
| med TTFT | -7.10 | -8.71 | -1.72 | 8/8 |
| e2el | -5.98 | -6.90 | -0.88 | 8/8 |
| p99 TPOT | -5.48 | -6.23 | -0.83 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-pb-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.06 | -1.03 | -1.03 | -6.51 | -4.64 | -1.14 | -1.01 | clean-sweep |
| 5 | +0.08 | -2.96 | -2.96 | -6.97 | -8.14 | -3.02 | -2.22 | clean-sweep |
| 8 | +0.57 | -7.98 | -7.98 | -6.39 | -11.24 | -7.99 | -7.25 | clean-sweep |
| 12 | +1.19 | -7.81 | -7.81 | -8.29 | -8.97 | -7.81 | -6.73 | clean-sweep |
| 17 | +1.62 | -5.99 | -5.99 | -6.46 | -7.74 | -6.05 | -6.30 | clean-sweep |
| 20 | +4.97 | -5.72 | -5.72 | -4.61 | -3.54 | -5.72 | -5.09 | clean-sweep |
| 30 | +5.20 | -5.39 | -5.39 | -4.05 | -7.14 | -5.66 | -5.54 | clean-sweep |
| 50 | +5.72 | -5.76 | -5.76 | -3.19 | -4.95 | -5.67 | -5.93 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 480.8 | 27.76 | 27.48 | 114.5 | 107.1 | 122.7 | 117.0 | 0.00 | 0.00 |
| 5 | 1 | 1131.1 | 1132.0 | 40.08 | 38.90 | 117.0 | 108.9 | 147.2 | 135.2 | 0.22 | 0.31 |
| 8 | 1 | 1763.7 | 1773.8 | 56.36 | 51.86 | 118.3 | 110.7 | 184.1 | 163.4 | 0.70 | 0.37 |
| 12 | 1 | 2559.5 | 2590.0 | 83.01 | 76.53 | 127.1 | 116.6 | 256.9 | 233.9 | 0.00 | 0.00 |
| 17 | 1 | 3404.4 | 3459.4 | 99.22 | 93.28 | 149.4 | 139.8 | 348.5 | 321.5 | 0.67 | 0.06 |
| 20 | 1 | 3725.6 | 3910.6 | 102.23 | 96.38 | 149.5 | 142.6 | 385.7 | 372.0 | 0.05 | 0.61 |
| 30 | 1 | 4162.0 | 4378.3 | 100.57 | 95.15 | 151.0 | 144.9 | 943.2 | 875.8 | 0.66 | 0.51 |
| 50 | 1 | 4352.6 | 4601.4 | 103.13 | 97.18 | 151.3 | 146.4 | 1061.9 | 1009.4 | 0.16 | 0.58 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.40 | +5.72 | +0.06 | 8/8 |
| TPOT | -5.74 | -7.98 | -1.03 | 8/8 |
| ITL | -5.74 | -7.98 | -1.03 | 8/8 |
| p99 ITL | -6.43 | -8.29 | -3.19 | 8/8 |
| med TTFT | -7.44 | -11.24 | -3.54 | 8/8 |
| e2el | -5.69 | -7.99 | -1.14 | 8/8 |
| p99 TPOT | -5.73 | -7.25 | -1.01 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-pb-only-6-5-dpep4-deepep-ll-results`

</details>
