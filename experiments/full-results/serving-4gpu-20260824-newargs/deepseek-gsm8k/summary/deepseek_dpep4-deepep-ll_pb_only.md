# deepseek / gsm8k / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:35:06+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -4.36 | +79.57 | +79.57 | +42.30 | +44.67 | +78.98 | +73.24 | DEGENERATE |
| 8 | -13.25 | +85.61 | +85.61 | +47.43 | +52.19 | +85.20 | +96.54 | DEGENERATE |
| 12 | -20.35 | +58.46 | +58.46 | +45.29 | +58.57 | +58.45 | +51.16 | DEGENERATE |
| 20 | -22.32 | +30.70 | +30.70 | +37.88 | +49.49 | +31.00 | +28.09 | DEGENERATE |
| 28 | -23.56 | +30.29 | +30.29 | +30.77 | +138.75 | +32.26 | +28.93 | DEGENERATE |
| 32 | +1.62 | -2.07 | -2.07 | +1.52 | +3.13 | -2.00 | -1.73 | - |
| 48 | +1.59 | -1.90 | -1.90 | +7.37 | -1.19 | -1.76 | -1.99 | - |
| 80 | +1.78 | -1.73 | -1.73 | -1.15 | -1.16 | -1.73 | -1.78 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 844.5 | 36.40 | 65.36 | 119.6 | 170.2 | 129.5 | 187.3 | 0.00 | 0.93 |
| 8 | 1 | 1718.9 | 1491.3 | 68.68 | 127.47 | 167.1 | 246.4 | 179.6 | 273.4 | 0.00 | 0.06 |
| 12 | 1 | 2366.7 | 1885.1 | 113.15 | 179.30 | 188.8 | 274.4 | 257.5 | 408.3 | 0.04 | 1.00 |
| 20 | 1 | 2920.9 | 2268.9 | 137.89 | 180.21 | 207.1 | 285.5 | 349.8 | 522.8 | 0.02 | 0.36 |
| 28 | 1 | 3256.4 | 2489.3 | 136.21 | 177.47 | 214.8 | 280.9 | 502.5 | 1199.7 | 0.05 | 0.88 |
| 32 | 1 | 3378.8 | 3433.5 | 130.94 | 128.23 | 209.6 | 212.8 | 549.0 | 566.2 | 0.03 | 0.02 |
| 48 | 1 | 3452.4 | 3507.3 | 134.25 | 131.70 | 195.2 | 209.6 | 901.4 | 890.7 | 0.01 | 0.00 |
| 80 | 1 | 3507.1 | 3569.4 | 136.28 | 133.92 | 207.4 | 205.0 | 720.0 | 711.6 | 0.03 | 0.04 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.62 | +1.78 | +1.59 | 3/3 |
| TPOT | -1.90 | -2.07 | -1.73 | 3/3 |
| ITL | -1.90 | -2.07 | -1.73 | 3/3 |
| p99 ITL | +1.52 | -1.15 | +7.37 | 1/3 |
| med TTFT | -1.16 | -1.19 | +3.13 | 2/3 |
| e2el | -1.76 | -2.00 | -1.73 | 3/3 |
| p99 TPOT | -1.78 | -1.99 | -1.73 | 3/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-pb-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 6 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -4.63 | +83.94 | +83.94 | +45.39 | +49.30 | +83.35 | +75.96 | DEGENERATE |
| 8 | -13.41 | +85.88 | +85.88 | +50.22 | +54.54 | +85.50 | +96.15 | DEGENERATE |
| 12 | -19.41 | +55.79 | +55.79 | +43.38 | +56.23 | +55.77 | +49.04 | DEGENERATE |
| 20 | -21.96 | +29.36 | +29.36 | +35.51 | +59.16 | +29.80 | +25.23 | DEGENERATE |
| 28 | -23.82 | +32.20 | +32.20 | +30.54 | +44.92 | +32.62 | +32.35 | DEGENERATE |
| 32 | -24.33 | +33.32 | +33.32 | +32.59 | +73.66 | +33.68 | +34.27 | DEGENERATE |
| 48 | +1.24 | -1.48 | -1.48 | +4.61 | -1.57 | -1.43 | -1.76 | - |
| 80 | +1.85 | -1.73 | -1.73 | -3.32 | -1.07 | -1.75 | -1.99 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 842.0 | 36.40 | 66.95 | 119.6 | 173.9 | 129.5 | 193.3 | 0.00 | 0.35 |
| 8 | 1 | 1718.9 | 1488.4 | 68.68 | 127.66 | 167.1 | 251.0 | 179.6 | 277.6 | 0.00 | 0.90 |
| 12 | 1 | 2366.7 | 1907.3 | 113.15 | 176.28 | 188.8 | 270.8 | 257.5 | 402.3 | 0.04 | 0.98 |
| 20 | 1 | 2920.9 | 2279.3 | 137.89 | 178.37 | 207.1 | 280.6 | 349.8 | 556.7 | 0.02 | 0.88 |
| 28 | 1 | 3256.4 | 2480.6 | 136.21 | 180.07 | 214.8 | 280.4 | 502.5 | 728.2 | 0.05 | 0.98 |
| 32 | 1 | 3378.8 | 2556.6 | 130.94 | 174.57 | 209.6 | 277.9 | 549.0 | 953.5 | 0.03 | 0.82 |
| 48 | 1 | 3452.4 | 3495.1 | 134.25 | 132.27 | 195.2 | 204.2 | 901.4 | 887.3 | 0.01 | 0.01 |
| 80 | 1 | 3507.1 | 3571.8 | 136.28 | 133.91 | 207.4 | 200.5 | 720.0 | 712.2 | 0.03 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.54 | +1.85 | +1.24 | 2/2 |
| TPOT | -1.60 | -1.73 | -1.48 | 2/2 |
| ITL | -1.60 | -1.73 | -1.48 | 2/2 |
| p99 ITL | +0.65 | -3.32 | +4.61 | 1/2 |
| med TTFT | -1.32 | -1.57 | -1.07 | 2/2 |
| e2el | -1.59 | -1.75 | -1.43 | 2/2 |
| p99 TPOT | -1.88 | -1.99 | -1.76 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-pb-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -4.72 | +84.35 | +84.35 | +46.61 | +51.72 | +83.77 | +75.45 | DEGENERATE |
| 8 | -13.47 | +88.96 | +88.96 | +53.96 | +57.85 | +88.57 | +98.94 | DEGENERATE |
| 12 | -19.85 | +57.02 | +57.02 | +47.74 | +58.15 | +57.02 | +50.45 | DEGENERATE |
| 20 | -22.57 | +30.73 | +30.73 | +36.32 | +54.61 | +31.10 | +27.01 | DEGENERATE |
| 28 | -23.49 | +30.30 | +30.30 | +31.07 | +136.89 | +32.11 | +29.19 | DEGENERATE |
| 32 | +0.97 | -1.37 | -1.37 | +1.02 | +27.40 | -1.27 | -1.64 | - |
| 48 | +1.31 | -1.39 | -1.39 | +3.98 | -4.21 | -1.45 | -1.68 | - |
| 80 | +1.55 | -1.47 | -1.47 | +2.86 | -0.96 | -1.46 | -1.54 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 883.0 | 841.3 | 36.40 | 67.10 | 119.6 | 175.4 | 129.5 | 196.5 | 0.00 | 0.74 |
| 8 | 1 | 1718.9 | 1487.4 | 68.68 | 129.77 | 167.1 | 257.3 | 179.6 | 283.5 | 0.00 | 0.00 |
| 12 | 1 | 2366.7 | 1896.8 | 113.15 | 177.67 | 188.8 | 279.0 | 257.5 | 407.2 | 0.04 | 0.95 |
| 20 | 1 | 2920.9 | 2261.7 | 137.89 | 180.26 | 207.1 | 282.3 | 349.8 | 540.8 | 0.02 | 0.87 |
| 28 | 1 | 3256.4 | 2491.5 | 136.21 | 177.48 | 214.8 | 281.6 | 502.5 | 1190.3 | 0.05 | 0.83 |
| 32 | 1 | 3378.8 | 3411.5 | 130.94 | 129.15 | 209.6 | 211.7 | 549.0 | 699.5 | 0.03 | 0.00 |
| 48 | 1 | 3452.4 | 3497.5 | 134.25 | 132.38 | 195.2 | 203.0 | 901.4 | 863.4 | 0.01 | 0.01 |
| 80 | 1 | 3507.1 | 3561.3 | 136.28 | 134.28 | 207.4 | 213.3 | 720.0 | 713.0 | 0.03 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.31 | +1.55 | +0.97 | 3/3 |
| TPOT | -1.39 | -1.47 | -1.37 | 3/3 |
| ITL | -1.39 | -1.47 | -1.37 | 3/3 |
| p99 ITL | +2.86 | +1.02 | +3.98 | 0/3 |
| med TTFT | -0.96 | -4.21 | +27.40 | 2/3 |
| e2el | -1.45 | -1.46 | -1.27 | 3/3 |
| p99 TPOT | -1.64 | -1.68 | -1.54 | 3/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/deepseek-gsm8k/deepseek-laser-pb-only-32-22-dpep4-deepep-ll-results`

</details>
