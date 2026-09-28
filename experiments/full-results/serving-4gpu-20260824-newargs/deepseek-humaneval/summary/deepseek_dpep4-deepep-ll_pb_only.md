# deepseek / humaneval / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:34:53+00:00
- model: `deepseek` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 3 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -0.75 | +0.77 | +0.77 | -5.02 | -7.54 | +0.66 | -1.43 | - |
| 8 | -13.88 | +52.60 | +52.60 | +44.56 | +43.70 | +52.54 | +53.17 | DEGENERATE |
| 12 | -20.65 | +32.26 | +32.26 | +34.33 | +49.18 | +33.02 | +28.39 | DEGENERATE |
| 20 | -23.15 | +30.15 | +30.15 | +32.47 | +100.94 | +33.28 | +30.65 | DEGENERATE |
| 28 | +1.93 | -1.93 | -1.93 | -4.29 | -2.36 | -2.11 | -1.93 | clean-sweep |
| 32 | +2.16 | -2.05 | -2.05 | -1.67 | -6.77 | -2.23 | -2.12 | clean-sweep |
| 48 | +1.98 | -1.92 | -1.92 | -1.82 | -2.07 | -2.05 | -2.17 | clean-sweep |
| 80 | +1.70 | -1.75 | -1.75 | -2.26 | +2.48 | -1.77 | -1.97 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 873.3 | 49.86 | 50.24 | 184.3 | 175.1 | 221.6 | 204.9 | 0.00 | 0.00 |
| 8 | 1 | 1656.1 | 1426.1 | 107.81 | 164.52 | 187.9 | 271.6 | 353.7 | 508.3 | 0.06 | 0.86 |
| 12 | 1 | 2278.7 | 1808.2 | 139.82 | 184.94 | 211.6 | 284.2 | 502.0 | 748.8 | 0.02 | 0.57 |
| 20 | 1 | 2722.4 | 2092.1 | 143.46 | 186.71 | 210.5 | 278.8 | 1292.4 | 2596.9 | 0.02 | 2.18 |
| 28 | 1 | 2830.5 | 2885.2 | 147.97 | 145.11 | 220.6 | 211.1 | 2775.7 | 2710.3 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 2920.5 | 148.77 | 145.72 | 219.2 | 215.5 | 2915.4 | 2718.1 | 0.01 | 0.03 |
| 48 | 1 | 2889.4 | 2946.7 | 155.63 | 152.64 | 221.2 | 217.1 | 1851.2 | 1812.9 | 0.01 | 0.01 |
| 80 | 1 | 2929.8 | 2979.8 | 160.65 | 157.84 | 222.5 | 217.4 | 1141.0 | 1169.3 | 0.02 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.93 | +2.16 | -0.75 | 4/5 |
| TPOT | -1.92 | -2.05 | +0.77 | 4/5 |
| ITL | -1.92 | -2.05 | +0.77 | 4/5 |
| p99 ITL | -2.26 | -5.02 | -1.67 | 5/5 |
| med TTFT | -2.36 | -7.54 | +2.48 | 4/5 |
| e2el | -2.05 | -2.23 | +0.66 | 4/5 |
| p99 TPOT | -1.97 | -2.17 | -1.43 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-pb-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 3 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -5.40 | +30.27 | +30.27 | +32.99 | +6.54 | +29.96 | +42.37 | - |
| 8 | -14.49 | +55.31 | +55.31 | +44.41 | +46.88 | +55.29 | +55.20 | DEGENERATE |
| 12 | -21.05 | +33.26 | +33.26 | +35.34 | +57.42 | +34.14 | +29.92 | DEGENERATE |
| 20 | -22.84 | +29.78 | +29.78 | +32.04 | +109.64 | +32.70 | +28.00 | DEGENERATE |
| 28 | +1.49 | -1.48 | -1.48 | -3.77 | -2.55 | -1.71 | -1.64 | clean-sweep |
| 32 | +1.84 | -1.81 | -1.81 | -2.34 | -6.82 | -1.93 | -1.55 | clean-sweep |
| 48 | +1.60 | -1.77 | -1.77 | -2.27 | +6.56 | -1.72 | -2.18 | - |
| 80 | +1.44 | -1.55 | -1.55 | -2.65 | +9.46 | -1.53 | -1.74 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 832.4 | 49.86 | 64.95 | 184.3 | 245.1 | 221.6 | 236.1 | 0.00 | 0.77 |
| 8 | 1 | 1656.1 | 1416.2 | 107.81 | 167.45 | 187.9 | 271.3 | 353.7 | 519.6 | 0.06 | 0.35 |
| 12 | 1 | 2278.7 | 1799.1 | 139.82 | 186.33 | 211.6 | 286.4 | 502.0 | 790.2 | 0.02 | 0.93 |
| 20 | 1 | 2722.4 | 2100.8 | 143.46 | 186.19 | 210.5 | 277.9 | 1292.4 | 2709.4 | 0.02 | 1.75 |
| 28 | 1 | 2830.5 | 2872.8 | 147.97 | 145.78 | 220.6 | 212.3 | 2775.7 | 2705.0 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 2911.4 | 148.77 | 146.07 | 219.2 | 214.1 | 2915.4 | 2716.5 | 0.01 | 0.00 |
| 48 | 1 | 2889.4 | 2935.5 | 155.63 | 152.87 | 221.2 | 216.1 | 1851.2 | 1972.6 | 0.01 | 0.03 |
| 80 | 1 | 2929.8 | 2971.9 | 160.65 | 158.15 | 222.5 | 216.6 | 1141.0 | 1249.0 | 0.02 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.49 | +1.84 | -5.40 | 4/5 |
| TPOT | -1.55 | -1.81 | +30.27 | 4/5 |
| ITL | -1.55 | -1.81 | +30.27 | 4/5 |
| p99 ITL | -2.34 | -3.77 | +32.99 | 4/5 |
| med TTFT | +6.54 | -6.82 | +9.46 | 2/5 |
| e2el | -1.71 | -1.93 | +29.96 | 4/5 |
| p99 TPOT | -1.64 | -2.18 | +42.37 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-pb-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -7.51 | +96.95 | +96.95 | +36.82 | +41.33 | +95.99 | +94.53 | DEGENERATE |
| 8 | -14.59 | +56.95 | +56.95 | +42.72 | +49.91 | +56.95 | +58.26 | DEGENERATE |
| 12 | -20.68 | +32.28 | +32.28 | +34.57 | +61.28 | +33.23 | +28.79 | DEGENERATE |
| 20 | -22.47 | +30.14 | +30.14 | +30.22 | +71.42 | +31.92 | +31.07 | DEGENERATE |
| 28 | +1.75 | -1.82 | -1.82 | -3.14 | -2.24 | -1.98 | -1.95 | clean-sweep |
| 32 | +1.80 | -1.79 | -1.79 | -1.75 | -7.15 | -1.99 | -1.82 | clean-sweep |
| 48 | +1.79 | -1.69 | -1.69 | -1.64 | -2.11 | -1.81 | -2.19 | clean-sweep |
| 80 | +1.61 | -1.72 | -1.72 | -1.31 | -2.10 | -1.71 | -1.78 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 813.8 | 49.86 | 98.20 | 184.3 | 252.2 | 221.6 | 313.1 | 0.00 | 0.04 |
| 8 | 1 | 1656.1 | 1414.5 | 107.81 | 169.21 | 187.9 | 268.1 | 353.7 | 530.3 | 0.06 | 0.98 |
| 12 | 1 | 2278.7 | 1807.5 | 139.82 | 184.95 | 211.6 | 284.7 | 502.0 | 809.6 | 0.02 | 0.65 |
| 20 | 1 | 2722.4 | 2110.8 | 143.46 | 186.70 | 210.5 | 274.1 | 1292.4 | 2215.4 | 0.02 | 0.82 |
| 28 | 1 | 2830.5 | 2880.1 | 147.97 | 145.28 | 220.6 | 213.7 | 2775.7 | 2713.5 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 2910.2 | 148.77 | 146.10 | 219.2 | 215.4 | 2915.4 | 2707.0 | 0.01 | 0.00 |
| 48 | 1 | 2889.4 | 2941.2 | 155.63 | 153.00 | 221.2 | 217.5 | 1851.2 | 1812.2 | 0.01 | 0.02 |
| 80 | 1 | 2929.8 | 2977.0 | 160.65 | 157.89 | 222.5 | 219.5 | 1141.0 | 1117.1 | 0.02 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.77 | +1.80 | +1.61 | 4/4 |
| TPOT | -1.75 | -1.82 | -1.69 | 4/4 |
| ITL | -1.75 | -1.82 | -1.69 | 4/4 |
| p99 ITL | -1.70 | -3.14 | -1.31 | 4/4 |
| med TTFT | -2.18 | -7.15 | -2.10 | 4/4 |
| e2el | -1.90 | -1.99 | -1.71 | 4/4 |
| p99 TPOT | -1.89 | -2.19 | -1.78 | 4/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-pb-only-32-22-dpep4-deepep-ll-results`

</details>
