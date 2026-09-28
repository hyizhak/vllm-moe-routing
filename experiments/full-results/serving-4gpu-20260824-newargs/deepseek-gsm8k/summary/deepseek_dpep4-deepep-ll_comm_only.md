# deepseek / gsm8k / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:35:00+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 6 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -3.92 | +79.83 | +79.83 | +43.45 | +46.97 | +79.27 | +77.13 | DEGENERATE |
| 8 | -13.82 | +93.40 | +93.40 | +54.19 | +61.75 | +93.03 | +106.09 | DEGENERATE |
| 12 | -19.96 | +57.47 | +57.47 | +50.96 | +54.55 | +57.46 | +50.40 | DEGENERATE |
| 20 | -22.35 | +30.21 | +30.21 | +37.27 | +53.04 | +30.61 | +26.32 | DEGENERATE |
| 28 | -24.86 | +30.90 | +30.90 | +30.76 | +140.06 | +33.07 | +29.97 | DEGENERATE |
| 32 | -25.08 | +32.81 | +32.81 | +32.45 | +120.62 | +35.10 | +33.77 | DEGENERATE |
| 48 | +10.07 | -9.51 | -9.51 | -2.56 | -8.16 | -9.31 | -8.40 | clean-sweep |
| 80 | +11.45 | -10.47 | -10.47 | -4.33 | -9.03 | -10.45 | -10.75 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 848.4 | 36.40 | 65.46 | 119.6 | 171.6 | 129.5 | 190.3 | 0.00 | 0.04 |
| 8 | 1 | 1718.9 | 1481.4 | 68.68 | 132.82 | 167.1 | 257.7 | 179.6 | 290.5 | 0.00 | 0.98 |
| 12 | 1 | 2366.7 | 1894.4 | 113.15 | 178.17 | 188.8 | 285.1 | 257.5 | 398.0 | 0.04 | 0.96 |
| 20 | 1 | 2920.9 | 2268.0 | 137.89 | 179.54 | 207.1 | 284.2 | 349.8 | 535.3 | 0.02 | 0.86 |
| 28 | 1 | 3256.4 | 2446.7 | 136.21 | 178.31 | 214.8 | 280.9 | 502.5 | 1206.2 | 0.05 | 0.87 |
| 32 | 1 | 3378.8 | 2531.4 | 130.94 | 173.91 | 209.6 | 277.6 | 549.0 | 1211.3 | 0.03 | 0.89 |
| 48 | 1 | 3452.4 | 3800.1 | 134.25 | 121.48 | 195.2 | 190.2 | 901.4 | 827.9 | 0.01 | 0.00 |
| 80 | 1 | 3507.1 | 3908.7 | 136.28 | 122.01 | 207.4 | 198.4 | 720.0 | 654.9 | 0.03 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +10.76 | +11.45 | +10.07 | 2/2 |
| TPOT | -9.99 | -10.47 | -9.51 | 2/2 |
| ITL | -9.99 | -10.47 | -9.51 | 2/2 |
| p99 ITL | -3.45 | -4.33 | -2.56 | 2/2 |
| med TTFT | -8.59 | -9.03 | -8.16 | 2/2 |
| e2el | -9.88 | -10.45 | -9.31 | 2/2 |
| p99 TPOT | -9.58 | -10.75 | -8.40 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-comm-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 6 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -4.53 | +79.61 | +79.61 | +40.44 | +47.65 | +79.01 | +73.87 | DEGENERATE |
| 8 | -13.44 | +86.73 | +86.73 | +49.24 | +57.60 | +86.40 | +97.14 | DEGENERATE |
| 12 | -19.65 | +56.94 | +56.94 | +48.76 | +50.49 | +56.91 | +49.53 | DEGENERATE |
| 20 | -22.24 | +30.46 | +30.46 | +36.45 | +45.05 | +30.75 | +28.07 | DEGENERATE |
| 28 | -23.76 | +30.36 | +30.36 | +30.99 | +141.63 | +32.51 | +29.33 | DEGENERATE |
| 32 | -24.41 | +33.17 | +33.17 | +35.68 | +73.62 | +33.83 | +34.64 | DEGENERATE |
| 48 | +15.37 | -13.83 | -13.83 | -10.47 | -12.23 | -13.70 | -13.29 | clean-sweep |
| 80 | +17.33 | -14.96 | -14.96 | -6.24 | -12.22 | -14.89 | -14.87 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 843.0 | 36.40 | 65.38 | 119.6 | 168.0 | 129.5 | 191.2 | 0.00 | 0.97 |
| 8 | 1 | 1718.9 | 1487.8 | 68.68 | 128.24 | 167.1 | 249.4 | 179.6 | 283.1 | 0.00 | 1.02 |
| 12 | 1 | 2366.7 | 1901.6 | 113.15 | 177.58 | 188.8 | 280.9 | 257.5 | 387.5 | 0.04 | 0.96 |
| 20 | 1 | 2920.9 | 2271.1 | 137.89 | 179.89 | 207.1 | 282.5 | 349.8 | 507.3 | 0.02 | 0.84 |
| 28 | 1 | 3256.4 | 2482.7 | 136.21 | 177.56 | 214.8 | 281.4 | 502.5 | 1214.1 | 0.05 | 0.89 |
| 32 | 1 | 3378.8 | 2553.9 | 130.94 | 174.38 | 209.6 | 284.4 | 549.0 | 953.2 | 0.03 | 0.99 |
| 48 | 1 | 3452.4 | 3983.0 | 134.25 | 115.68 | 195.2 | 174.8 | 901.4 | 791.2 | 0.01 | 0.01 |
| 80 | 1 | 3507.1 | 4115.0 | 136.28 | 115.89 | 207.4 | 194.4 | 720.0 | 632.0 | 0.03 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +16.35 | +17.33 | +15.37 | 2/2 |
| TPOT | -14.39 | -14.96 | -13.83 | 2/2 |
| ITL | -14.39 | -14.96 | -13.83 | 2/2 |
| p99 ITL | -8.35 | -10.47 | -6.24 | 2/2 |
| med TTFT | -12.23 | -12.23 | -12.22 | 2/2 |
| e2el | -14.30 | -14.89 | -13.70 | 2/2 |
| p99 TPOT | -14.08 | -14.87 | -13.29 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-comm-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -4.34 | +79.72 | +79.72 | +38.81 | +46.85 | +79.12 | +75.11 | DEGENERATE |
| 8 | -13.50 | +88.24 | +88.24 | +51.40 | +56.35 | +87.91 | +98.41 | DEGENERATE |
| 12 | -19.62 | +56.72 | +56.72 | +48.05 | +50.97 | +56.71 | +49.14 | DEGENERATE |
| 20 | -21.77 | +29.15 | +29.15 | +36.46 | +57.03 | +29.56 | +25.89 | DEGENERATE |
| 28 | -23.79 | +30.64 | +30.64 | +31.00 | +138.72 | +32.69 | +29.51 | DEGENERATE |
| 32 | +14.59 | -13.23 | -13.23 | -14.87 | -16.50 | -13.50 | -11.70 | clean-sweep |
| 48 | +17.48 | -15.25 | -15.25 | -1.73 | -28.84 | -15.45 | -15.32 | clean-sweep |
| 80 | +18.07 | -15.52 | -15.52 | -9.38 | -12.54 | -15.46 | -15.42 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 844.6 | 36.40 | 65.42 | 119.6 | 166.0 | 129.5 | 190.2 | 0.00 | 0.09 |
| 8 | 1 | 1718.9 | 1486.9 | 68.68 | 129.28 | 167.1 | 253.0 | 179.6 | 280.8 | 0.00 | 1.65 |
| 12 | 1 | 2366.7 | 1902.3 | 113.15 | 177.33 | 188.8 | 279.6 | 257.5 | 388.8 | 0.04 | 0.99 |
| 20 | 1 | 2920.9 | 2285.0 | 137.89 | 178.09 | 207.1 | 282.6 | 349.8 | 549.2 | 0.02 | 0.99 |
| 28 | 1 | 3256.4 | 2481.5 | 136.21 | 177.95 | 214.8 | 281.4 | 502.5 | 1199.5 | 0.05 | 0.83 |
| 32 | 1 | 3378.8 | 3871.7 | 130.94 | 113.62 | 209.6 | 178.4 | 549.0 | 458.4 | 0.03 | 0.03 |
| 48 | 1 | 3452.4 | 4055.8 | 134.25 | 113.78 | 195.2 | 191.9 | 901.4 | 641.5 | 0.01 | 0.12 |
| 80 | 1 | 3507.1 | 4140.8 | 136.28 | 115.12 | 207.4 | 187.9 | 720.0 | 629.7 | 0.03 | 0.05 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +17.48 | +18.07 | +14.59 | 3/3 |
| TPOT | -15.25 | -15.52 | -13.23 | 3/3 |
| ITL | -15.25 | -15.52 | -13.23 | 3/3 |
| p99 ITL | -9.38 | -14.87 | -1.73 | 3/3 |
| med TTFT | -16.50 | -28.84 | -12.54 | 3/3 |
| e2el | -15.45 | -15.46 | -13.50 | 3/3 |
| p99 TPOT | -15.32 | -15.42 | -11.70 | 3/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-comm-only-32-22-dpep4-deepep-ll-results`

</details>
