# deepseek / humaneval / dpep4-deepep-ll / post-balance-only (full-results)

- generated: 2026-09-03T14:36:23+00:00
- model: `deepseek` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 10, 16, 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=10) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.51 | +96.13 | +96.13 | +48.51 | +57.01 | +95.49 | +116.23 | DEGENERATE |
| 8 | -18.84 | +61.78 | +61.78 | +48.01 | +48.40 | +61.54 | +52.24 | DEGENERATE |
| 12 | -26.71 | +43.34 | +43.34 | +59.69 | +72.26 | +43.67 | +41.21 | DEGENERATE |
| 20 | -28.66 | +42.85 | +42.85 | +121.16 | +136.93 | +44.57 | +40.89 | DEGENERATE |
| 28 | -14.41 | +16.94 | +16.94 | +42.40 | +40.19 | +18.22 | +35.47 | - |
| 32 | -16.66 | +22.57 | +22.57 | -11.52 | -10.95 | +19.66 | +28.44 | - |
| 48 | +3.51 | -5.80 | -5.80 | -35.96 | +15.62 | -3.41 | -2.81 | - |
| 80 | +2.51 | -2.01 | -2.01 | -6.99 | -4.52 | -2.52 | -2.73 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 784.2 | 61.33 | 120.28 | 285.2 | 423.5 | 240.0 | 376.8 | 0.00 | 0.92 |
| 8 | 1 | 1592.6 | 1292.6 | 128.45 | 207.80 | 441.1 | 652.9 | 347.6 | 515.8 | 0.04 | 0.00 |
| 12 | 1 | 2001.0 | 1466.5 | 169.98 | 243.65 | 523.8 | 836.5 | 509.4 | 877.4 | 0.01 | 0.95 |
| 20 | 1 | 2386.2 | 1702.3 | 171.97 | 245.65 | 750.2 | 1659.3 | 918.2 | 2175.5 | 0.02 | 0.96 |
| 28 | 1 | 2570.3 | 2199.9 | 170.86 | 199.80 | 1477.8 | 2104.3 | 2541.5 | 3563.0 | 0.04 | 0.82 |
| 32 | 1 | 2645.5 | 2204.8 | 158.52 | 194.29 | 2278.1 | 2015.6 | 4323.3 | 3849.8 | 0.00 | 0.46 |
| 48 | 1 | 2659.2 | 2752.6 | 156.77 | 147.67 | 1821.3 | 1166.4 | 7229.4 | 8358.8 | 0.00 | 0.00 |
| 80 | 1 | 2738.1 | 2806.9 | 150.15 | 147.13 | 809.1 | 752.6 | 8286.8 | 7911.9 | 0.00 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -5.95 | +3.51 | -16.66 | 2/4 |
| TPOT | +7.46 | -5.80 | +22.57 | 2/4 |
| ITL | +7.46 | -5.80 | +22.57 | 2/4 |
| p99 ITL | -9.25 | -35.96 | +42.40 | 3/4 |
| med TTFT | +5.55 | -10.95 | +40.19 | 2/4 |
| e2el | +7.85 | -3.41 | +19.66 | 2/4 |
| p99 TPOT | +12.85 | -2.81 | +35.47 | 2/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-pb-only-32-10-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=16) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.72 | +102.63 | +102.63 | +43.88 | +57.42 | +101.87 | +127.70 | DEGENERATE |
| 8 | -19.06 | +62.96 | +62.96 | +50.73 | +47.88 | +62.72 | +53.72 | DEGENERATE |
| 12 | -26.65 | +43.20 | +43.20 | +87.95 | +95.32 | +43.72 | +41.04 | DEGENERATE |
| 20 | -28.05 | +41.83 | +41.83 | +109.95 | +135.85 | +43.42 | +42.07 | DEGENERATE |
| 28 | -13.61 | +13.60 | +13.60 | +47.39 | +45.94 | +15.52 | +26.77 | - |
| 32 | -11.24 | +12.26 | +12.26 | +16.86 | +14.95 | +13.35 | +16.30 | - |
| 48 | +3.89 | -4.23 | -4.23 | -26.26 | +0.63 | -3.75 | -3.52 | - |
| 80 | +2.27 | -1.71 | -1.71 | +1.63 | -3.42 | -2.19 | -2.48 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 782.4 | 61.33 | 124.27 | 285.2 | 410.3 | 240.0 | 377.8 | 0.00 | 0.91 |
| 8 | 1 | 1592.6 | 1289.1 | 128.45 | 209.32 | 441.1 | 664.9 | 347.6 | 514.0 | 0.04 | 0.78 |
| 12 | 1 | 2001.0 | 1467.7 | 169.98 | 243.41 | 523.8 | 984.5 | 509.4 | 994.9 | 0.01 | 0.89 |
| 20 | 1 | 2386.2 | 1716.8 | 171.97 | 243.90 | 750.2 | 1575.1 | 918.2 | 2165.6 | 0.02 | 0.85 |
| 28 | 1 | 2570.3 | 2220.6 | 170.86 | 194.10 | 1477.8 | 2178.2 | 2541.5 | 3709.2 | 0.04 | 0.53 |
| 32 | 1 | 2645.5 | 2348.1 | 158.52 | 177.95 | 2278.1 | 2662.1 | 4323.3 | 4969.5 | 0.00 | 0.00 |
| 48 | 1 | 2659.2 | 2762.8 | 156.77 | 150.14 | 1821.3 | 1343.0 | 7229.4 | 7275.1 | 0.00 | 0.03 |
| 80 | 1 | 2738.1 | 2800.2 | 150.15 | 147.58 | 809.1 | 822.3 | 8286.8 | 8003.0 | 0.00 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -4.49 | +3.89 | -13.61 | 2/4 |
| TPOT | +5.28 | -4.23 | +13.60 | 2/4 |
| ITL | +5.28 | -4.23 | +13.60 | 2/4 |
| p99 ITL | +9.24 | -26.26 | +47.39 | 1/4 |
| med TTFT | +7.79 | -3.42 | +45.94 | 1/4 |
| e2el | +5.58 | -3.75 | +15.52 | 2/4 |
| p99 TPOT | +6.91 | -3.52 | +26.77 | 2/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-pb-only-32-16-dpep4-deepep-ll-results`

</details>

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 4 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 4 | -8.74 | +96.25 | +96.25 | +50.69 | +57.19 | +95.58 | +115.11 | DEGENERATE |
| 8 | -19.72 | +66.31 | +66.31 | +59.43 | +55.84 | +66.10 | +55.90 | DEGENERATE |
| 12 | -27.11 | +45.11 | +45.11 | +52.97 | +64.44 | +45.33 | +43.27 | DEGENERATE |
| 20 | -29.04 | +44.94 | +44.94 | +95.85 | +83.46 | +45.81 | +45.55 | DEGENERATE |
| 28 | -21.92 | +29.79 | +29.79 | +11.63 | +0.34 | +28.54 | +39.51 | - |
| 32 | -12.26 | +13.85 | +13.85 | +2.34 | -0.85 | +13.18 | +19.31 | - |
| 48 | +2.70 | -3.99 | -3.99 | -53.76 | +15.08 | -2.63 | -2.42 | - |
| 80 | +1.80 | -1.13 | -1.13 | +4.39 | -2.81 | -1.64 | -1.68 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1 | 857.1 | 782.2 | 61.33 | 120.35 | 285.2 | 429.7 | 240.0 | 377.3 | 0.00 | 0.89 |
| 8 | 1 | 1592.6 | 1278.5 | 128.45 | 213.63 | 441.1 | 703.3 | 347.6 | 541.7 | 0.04 | 0.69 |
| 12 | 1 | 2001.0 | 1458.5 | 169.98 | 246.65 | 523.8 | 801.3 | 509.4 | 837.6 | 0.01 | 0.86 |
| 20 | 1 | 2386.2 | 1693.3 | 171.97 | 249.26 | 750.2 | 1469.3 | 918.2 | 1684.5 | 0.02 | 0.96 |
| 28 | 1 | 2570.3 | 2006.9 | 170.86 | 221.75 | 1477.8 | 1649.7 | 2541.5 | 2550.1 | 0.04 | 0.89 |
| 32 | 1 | 2645.5 | 2321.3 | 158.52 | 180.47 | 2278.1 | 2331.5 | 4323.3 | 4286.5 | 0.00 | 0.00 |
| 48 | 1 | 2659.2 | 2731.0 | 156.77 | 150.51 | 1821.3 | 842.2 | 7229.4 | 8319.4 | 0.00 | 0.00 |
| 80 | 1 | 2738.1 | 2787.3 | 150.15 | 148.45 | 809.1 | 844.7 | 8286.8 | 8053.6 | 0.00 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -5.23 | +2.70 | -21.92 | 2/4 |
| TPOT | +6.36 | -3.99 | +29.79 | 2/4 |
| ITL | +6.36 | -3.99 | +29.79 | 2/4 |
| p99 ITL | +3.37 | -53.76 | +11.63 | 1/4 |
| med TTFT | -0.26 | -2.81 | +15.08 | 2/4 |
| e2el | +5.77 | -2.63 | +28.54 | 2/4 |
| p99 TPOT | +8.82 | -2.42 | +39.51 | 2/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/deepseek-humaneval/deepseek-laser-pb-only-32-22-dpep4-deepep-ll-results`

</details>
