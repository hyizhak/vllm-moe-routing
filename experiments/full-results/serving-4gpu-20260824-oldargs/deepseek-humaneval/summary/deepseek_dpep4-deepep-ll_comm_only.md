# deepseek / humaneval / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:36:17+00:00
- model: `deepseek` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.12 | +94.91 | +94.91 | +49.87 | +57.19 | +94.23 | +114.15 | DEGENERATE |
| 8 | -20.14 | +69.92 | +69.92 | +56.94 | +69.16 | +69.80 | +64.25 | DEGENERATE |
| 12 | -27.76 | +46.16 | +46.16 | +63.46 | +84.55 | +46.58 | +44.78 | DEGENERATE |
| 20 | -28.37 | +40.91 | +40.91 | +141.06 | +200.35 | +43.68 | +40.39 | DEGENERATE |
| 28 | +9.32 | -9.13 | -9.13 | -28.79 | -38.41 | -10.47 | -9.70 | clean-sweep |
| 32 | -12.16 | +12.52 | +12.52 | +12.74 | +12.71 | +12.98 | +12.73 | - |
| 48 | +11.76 | -10.63 | -10.63 | +1.99 | -14.50 | -10.87 | -10.71 | - |
| 80 | +10.33 | -9.46 | -9.46 | +43.97 | -2.49 | -9.59 | -9.82 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 787.5 | 61.33 | 119.53 | 285.2 | 427.4 | 240.0 | 377.2 | 0.00 | 0.94 |
| 8 | 1 | 1592.6 | 1271.9 | 128.45 | 218.26 | 441.1 | 692.3 | 347.6 | 588.0 | 0.04 | 0.82 |
| 12 | 1 | 2001.0 | 1445.4 | 169.98 | 248.44 | 523.8 | 856.2 | 509.4 | 940.0 | 0.01 | 0.88 |
| 20 | 1 | 2386.2 | 1709.2 | 171.97 | 242.33 | 750.2 | 1808.5 | 918.2 | 2757.7 | 0.02 | 0.68 |
| 28 | 1 | 2570.3 | 2809.9 | 170.86 | 155.25 | 1477.8 | 1052.3 | 2541.5 | 1565.3 | 0.04 | 0.13 |
| 32 | 1 | 2645.5 | 2323.8 | 158.52 | 178.36 | 2278.1 | 2568.3 | 4323.3 | 4872.8 | 0.00 | 0.90 |
| 48 | 1 | 2659.2 | 2972.0 | 156.77 | 140.11 | 1821.3 | 1857.5 | 7229.4 | 6181.4 | 0.00 | 0.01 |
| 80 | 1 | 2738.1 | 3020.9 | 150.15 | 135.94 | 809.1 | 1164.9 | 8286.8 | 8080.6 | 0.00 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +9.83 | +11.76 | -12.16 | 3/4 |
| TPOT | -9.30 | -10.63 | +12.52 | 3/4 |
| ITL | -9.30 | -10.63 | +12.52 | 3/4 |
| p99 ITL | +7.36 | -28.79 | +43.97 | 1/4 |
| med TTFT | -8.49 | -38.41 | +12.71 | 3/4 |
| e2el | -10.03 | -10.87 | +12.98 | 3/4 |
| p99 TPOT | -9.76 | -10.71 | +12.73 | 3/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-comm-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.06 | +93.88 | +93.88 | +42.45 | +55.36 | +93.27 | +113.27 | DEGENERATE |
| 8 | -19.69 | +66.56 | +66.56 | +53.74 | +59.61 | +66.38 | +59.76 | DEGENERATE |
| 12 | -27.46 | +45.35 | +45.35 | +58.49 | +76.89 | +45.69 | +43.93 | DEGENERATE |
| 20 | -29.04 | +43.89 | +43.89 | +105.40 | +122.59 | +45.37 | +42.10 | DEGENERATE |
| 28 | -16.47 | +17.53 | +17.53 | +62.65 | +63.58 | +19.82 | +21.50 | - |
| 32 | -16.61 | +21.20 | +21.20 | +10.82 | +13.10 | +20.58 | +23.83 | - |
| 48 | +16.43 | -13.43 | -13.43 | -24.11 | -27.73 | -14.46 | -13.94 | clean-sweep |
| 80 | +14.93 | -12.87 | -12.87 | +21.90 | -6.68 | -12.96 | -13.25 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 788.0 | 61.33 | 118.90 | 285.2 | 406.2 | 240.0 | 372.9 | 0.00 | 1.08 |
| 8 | 1 | 1592.6 | 1278.9 | 128.45 | 213.95 | 441.1 | 678.2 | 347.6 | 554.8 | 0.04 | 1.07 |
| 12 | 1 | 2001.0 | 1451.5 | 169.98 | 247.07 | 523.8 | 830.2 | 509.4 | 901.0 | 0.01 | 1.00 |
| 20 | 1 | 2386.2 | 1693.1 | 171.97 | 247.44 | 750.2 | 1541.0 | 918.2 | 2043.8 | 0.02 | 1.02 |
| 28 | 1 | 2570.3 | 2147.1 | 170.86 | 200.82 | 1477.8 | 2403.6 | 2541.5 | 4157.4 | 0.04 | 1.09 |
| 32 | 1 | 2645.5 | 2206.2 | 158.52 | 192.12 | 2278.1 | 2524.6 | 4323.3 | 4889.8 | 0.00 | 0.81 |
| 48 | 1 | 2659.2 | 3096.1 | 156.77 | 135.71 | 1821.3 | 1382.1 | 7229.4 | 5225.0 | 0.00 | 0.03 |
| 80 | 1 | 2738.1 | 3146.8 | 150.15 | 130.82 | 809.1 | 986.3 | 8286.8 | 7733.5 | 0.00 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.77 | +16.43 | -16.61 | 2/4 |
| TPOT | +2.33 | -13.43 | +21.20 | 2/4 |
| ITL | +2.33 | -13.43 | +21.20 | 2/4 |
| p99 ITL | +16.36 | -24.11 | +62.65 | 1/4 |
| med TTFT | +3.21 | -27.73 | +63.58 | 2/4 |
| e2el | +3.43 | -14.46 | +20.58 | 2/4 |
| p99 TPOT | +4.13 | -13.94 | +23.83 | 2/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-comm-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 5 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.30 | +97.10 | +97.10 | +47.40 | +56.20 | +96.46 | +120.84 | DEGENERATE |
| 8 | -19.79 | +65.63 | +65.63 | +48.17 | +58.07 | +65.50 | +55.03 | DEGENERATE |
| 12 | -27.33 | +44.74 | +44.74 | +64.73 | +87.66 | +45.20 | +43.59 | DEGENERATE |
| 20 | -27.55 | +39.01 | +39.01 | +131.12 | +176.40 | +41.55 | +39.19 | DEGENERATE |
| 28 | -20.67 | +26.12 | +26.12 | +37.55 | +36.37 | +26.61 | +33.62 | DEGENERATE |
| 32 | -7.00 | +6.24 | +6.24 | +14.01 | +12.96 | +7.06 | +9.38 | - |
| 48 | +9.79 | -9.91 | -9.91 | -38.77 | -2.85 | -8.97 | -3.88 | clean-sweep |
| 80 | +15.76 | -13.98 | -13.98 | +6.12 | -6.70 | -13.68 | -13.43 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 786.0 | 61.33 | 120.88 | 285.2 | 420.3 | 240.0 | 374.9 | 0.00 | 0.67 |
| 8 | 1 | 1592.6 | 1277.4 | 128.45 | 212.75 | 441.1 | 653.6 | 347.6 | 549.4 | 0.04 | 0.84 |
| 12 | 1 | 2001.0 | 1454.1 | 169.98 | 246.03 | 523.8 | 862.9 | 509.4 | 955.9 | 0.01 | 0.57 |
| 20 | 1 | 2386.2 | 1728.7 | 171.97 | 239.05 | 750.2 | 1734.0 | 918.2 | 2537.8 | 0.02 | 0.00 |
| 28 | 1 | 2570.3 | 2039.1 | 170.86 | 215.50 | 1477.8 | 2032.7 | 2541.5 | 3466.0 | 0.04 | 0.95 |
| 32 | 1 | 2645.5 | 2460.3 | 158.52 | 168.41 | 2278.1 | 2597.2 | 4323.3 | 4883.8 | 0.00 | 0.03 |
| 48 | 1 | 2659.2 | 2919.6 | 156.77 | 141.23 | 1821.3 | 1115.2 | 7229.4 | 7023.5 | 0.00 | 0.00 |
| 80 | 1 | 2738.1 | 3169.7 | 150.15 | 129.15 | 809.1 | 858.7 | 8286.8 | 7731.9 | 0.00 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +9.79 | +15.76 | -7.00 | 2/3 |
| TPOT | -9.91 | -13.98 | +6.24 | 2/3 |
| ITL | -9.91 | -13.98 | +6.24 | 2/3 |
| p99 ITL | +6.12 | -38.77 | +14.01 | 1/3 |
| med TTFT | -2.85 | -6.70 | +12.96 | 2/3 |
| e2el | -8.97 | -13.68 | +7.06 | 2/3 |
| p99 TPOT | -3.88 | -13.43 | +9.38 | 2/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-comm-only-32-22-dpep4-deepep-ll-results`

</details>
