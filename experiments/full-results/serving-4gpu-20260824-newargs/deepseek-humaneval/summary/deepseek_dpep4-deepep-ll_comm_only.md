# deepseek / humaneval / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:34:47+00:00
- model: `deepseek` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -7.38 | +100.10 | +100.10 | +35.87 | +53.24 | +99.14 | +95.66 | DEGENERATE |
| 8 | -13.97 | +54.44 | +54.44 | +46.08 | +48.49 | +54.44 | +55.22 | DEGENERATE |
| 12 | -21.11 | +33.10 | +33.10 | +32.37 | +59.07 | +34.01 | +29.08 | DEGENERATE |
| 20 | -22.70 | +29.27 | +29.27 | +30.83 | +104.06 | +32.46 | +28.39 | DEGENERATE |
| 28 | +9.98 | -9.37 | -9.37 | -7.84 | -21.01 | -9.97 | -9.58 | clean-sweep |
| 32 | +10.03 | -9.31 | -9.31 | -7.72 | -18.80 | -9.79 | -9.43 | clean-sweep |
| 48 | +10.51 | -9.53 | -9.53 | -7.41 | -9.13 | -9.79 | -10.15 | clean-sweep |
| 80 | +9.79 | -9.10 | -9.10 | -7.48 | +1.04 | -9.10 | -9.41 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 815.0 | 49.86 | 99.77 | 184.3 | 250.4 | 221.6 | 339.5 | 0.00 | 1.84 |
| 8 | 1 | 1656.1 | 1424.7 | 107.81 | 166.51 | 187.9 | 274.4 | 353.7 | 525.2 | 0.06 | 0.82 |
| 12 | 1 | 2278.7 | 1797.6 | 139.82 | 186.10 | 211.6 | 280.1 | 502.0 | 798.5 | 0.02 | 1.48 |
| 20 | 1 | 2722.4 | 2104.5 | 143.46 | 185.46 | 210.5 | 275.3 | 1292.4 | 2637.2 | 0.02 | 0.83 |
| 28 | 1 | 2830.5 | 3113.1 | 147.97 | 134.11 | 220.6 | 203.3 | 2775.7 | 2192.6 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 3145.5 | 148.77 | 134.91 | 219.2 | 202.3 | 2915.4 | 2367.2 | 0.01 | 0.03 |
| 48 | 1 | 2889.4 | 3193.2 | 155.63 | 140.79 | 221.2 | 204.8 | 1851.2 | 1682.2 | 0.01 | 0.03 |
| 80 | 1 | 2929.8 | 3216.7 | 160.65 | 146.03 | 222.5 | 205.8 | 1141.0 | 1152.9 | 0.02 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +10.01 | +10.51 | +9.79 | 4/4 |
| TPOT | -9.34 | -9.53 | -9.10 | 4/4 |
| ITL | -9.34 | -9.53 | -9.10 | 4/4 |
| p99 ITL | -7.60 | -7.84 | -7.41 | 4/4 |
| med TTFT | -13.97 | -21.01 | +1.04 | 3/4 |
| e2el | -9.79 | -9.97 | -9.10 | 4/4 |
| p99 TPOT | -9.51 | -10.15 | -9.41 | 4/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-comm-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -7.01 | +96.40 | +96.40 | +37.01 | +44.41 | +95.37 | +93.69 | DEGENERATE |
| 8 | -13.79 | +53.03 | +53.03 | +41.96 | +46.88 | +52.94 | +53.51 | DEGENERATE |
| 12 | -20.76 | +32.66 | +32.66 | +32.47 | +65.85 | +33.60 | +29.00 | DEGENERATE |
| 20 | -22.20 | +28.43 | +28.43 | +29.12 | +91.61 | +31.27 | +28.89 | DEGENERATE |
| 28 | +14.52 | -12.74 | -12.74 | -11.77 | -29.15 | -13.66 | -13.37 | clean-sweep |
| 32 | +14.58 | -12.90 | -12.90 | -10.44 | -25.85 | -13.50 | -12.79 | clean-sweep |
| 48 | +14.74 | -12.94 | -12.94 | -10.55 | -11.79 | -13.23 | -13.40 | clean-sweep |
| 80 | +14.45 | -12.76 | -12.76 | -10.52 | -14.32 | -12.82 | -13.03 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 818.3 | 49.86 | 97.92 | 184.3 | 252.5 | 221.6 | 320.0 | 0.00 | 0.87 |
| 8 | 1 | 1656.1 | 1427.6 | 107.81 | 164.98 | 187.9 | 266.7 | 353.7 | 519.5 | 0.06 | 0.86 |
| 12 | 1 | 2278.7 | 1805.6 | 139.82 | 185.49 | 211.6 | 280.3 | 502.0 | 832.5 | 0.02 | 2.22 |
| 20 | 1 | 2722.4 | 2118.1 | 143.46 | 184.24 | 210.5 | 271.8 | 1292.4 | 2476.4 | 0.02 | 0.86 |
| 28 | 1 | 2830.5 | 3241.6 | 147.97 | 129.12 | 220.6 | 194.6 | 2775.7 | 1966.7 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 3275.6 | 148.77 | 129.57 | 219.2 | 196.3 | 2915.4 | 2161.8 | 0.01 | 0.02 |
| 48 | 1 | 2889.4 | 3315.2 | 155.63 | 135.50 | 221.2 | 197.8 | 1851.2 | 1633.0 | 0.01 | 0.01 |
| 80 | 1 | 2929.8 | 3353.2 | 160.65 | 140.15 | 222.5 | 199.1 | 1141.0 | 977.6 | 0.02 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +14.55 | +14.74 | +14.45 | 4/4 |
| TPOT | -12.83 | -12.94 | -12.74 | 4/4 |
| ITL | -12.83 | -12.94 | -12.74 | 4/4 |
| p99 ITL | -10.54 | -11.77 | -10.44 | 4/4 |
| med TTFT | -20.08 | -29.15 | -11.79 | 4/4 |
| e2el | -13.37 | -13.66 | -12.82 | 4/4 |
| p99 TPOT | -13.20 | -13.40 | -12.79 | 4/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-comm-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -6.85 | +97.77 | +97.77 | +36.26 | +49.39 | +96.80 | +95.51 | DEGENERATE |
| 8 | -14.08 | +55.23 | +55.23 | +43.55 | +46.75 | +55.18 | +56.27 | DEGENERATE |
| 12 | -21.04 | +33.15 | +33.15 | +36.78 | +56.35 | +34.04 | +29.68 | DEGENERATE |
| 20 | -21.17 | +26.75 | +26.75 | +32.01 | +88.37 | +29.57 | +25.30 | DEGENERATE |
| 28 | +14.53 | -12.94 | -12.94 | -10.65 | -27.21 | -13.85 | -12.87 | clean-sweep |
| 32 | +15.28 | -13.44 | -13.44 | -11.07 | -25.43 | -14.11 | -13.36 | clean-sweep |
| 48 | +15.24 | -13.44 | -13.44 | -10.48 | -12.26 | -13.69 | -13.45 | clean-sweep |
| 80 | +15.13 | -13.32 | -13.32 | -10.42 | -14.31 | -13.37 | -13.41 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 880.0 | 819.7 | 49.86 | 98.61 | 184.3 | 251.2 | 221.6 | 331.0 | 0.00 | 0.07 |
| 8 | 1 | 1656.1 | 1422.8 | 107.81 | 167.35 | 187.9 | 269.7 | 353.7 | 519.1 | 0.06 | 2.22 |
| 12 | 1 | 2278.7 | 1799.4 | 139.82 | 186.18 | 211.6 | 289.4 | 502.0 | 784.8 | 0.02 | 0.90 |
| 20 | 1 | 2722.4 | 2146.1 | 143.46 | 181.84 | 210.5 | 277.8 | 1292.4 | 2434.5 | 0.02 | 0.73 |
| 28 | 1 | 2830.5 | 3241.8 | 147.97 | 128.82 | 220.6 | 197.1 | 2775.7 | 2020.4 | 0.01 | 0.00 |
| 32 | 1 | 2858.8 | 3295.6 | 148.77 | 128.77 | 219.2 | 194.9 | 2915.4 | 2174.1 | 0.01 | 0.01 |
| 48 | 1 | 2889.4 | 3329.7 | 155.63 | 134.71 | 221.2 | 198.0 | 1851.2 | 1624.2 | 0.01 | 0.00 |
| 80 | 1 | 2929.8 | 3373.0 | 160.65 | 139.24 | 222.5 | 199.3 | 1141.0 | 977.8 | 0.02 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +15.18 | +15.28 | +14.53 | 4/4 |
| TPOT | -13.38 | -13.44 | -12.94 | 4/4 |
| ITL | -13.38 | -13.44 | -12.94 | 4/4 |
| p99 ITL | -10.57 | -11.07 | -10.42 | 4/4 |
| med TTFT | -19.87 | -27.21 | -12.26 | 4/4 |
| e2el | -13.77 | -14.11 | -13.37 | 4/4 |
| p99 TPOT | -13.39 | -13.45 | -12.87 | 4/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-humaneval/deepseek-laser-comm-only-32-22-dpep4-deepep-ll-results`

</details>
