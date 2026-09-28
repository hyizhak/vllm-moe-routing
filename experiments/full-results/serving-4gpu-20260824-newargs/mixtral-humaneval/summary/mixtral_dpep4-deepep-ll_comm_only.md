# mixtral / humaneval / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:35:27+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.23 | -4.75 | -4.75 | -16.02 | -10.63 | -4.93 | -7.53 | clean-sweep |
| 5 | +0.48 | -12.19 | -12.19 | -15.85 | -16.64 | -12.25 | -13.93 | clean-sweep |
| 8 | +1.42 | -19.13 | -19.13 | -15.46 | -22.70 | -19.13 | -20.03 | clean-sweep |
| 12 | +2.84 | -20.85 | -20.85 | -18.91 | -24.28 | -20.86 | -22.57 | clean-sweep |
| 17 | +3.60 | -15.89 | -15.89 | -15.72 | -21.53 | -16.00 | -16.86 | clean-sweep |
| 20 | +7.89 | -13.42 | -13.42 | -11.23 | -18.94 | -13.58 | -13.34 | clean-sweep |
| 30 | +13.37 | -11.86 | -11.86 | -8.70 | -33.97 | -13.18 | -12.40 | clean-sweep |
| 50 | +14.38 | -12.93 | -12.93 | -8.25 | -13.79 | -13.12 | -13.30 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 481.7 | 27.76 | 26.44 | 114.5 | 96.2 | 122.7 | 109.6 | 0.00 | 0.04 |
| 5 | 1 | 1131.1 | 1136.5 | 40.08 | 35.20 | 117.0 | 98.5 | 147.2 | 122.7 | 0.22 | 0.09 |
| 8 | 1 | 1763.7 | 1788.7 | 56.36 | 45.58 | 118.3 | 100.0 | 184.1 | 142.3 | 0.70 | 0.09 |
| 12 | 1 | 2559.5 | 2632.2 | 83.01 | 65.71 | 127.1 | 103.1 | 256.9 | 194.6 | 0.00 | 0.09 |
| 17 | 1 | 3404.4 | 3527.1 | 99.22 | 83.45 | 149.4 | 126.0 | 348.5 | 273.4 | 0.67 | 0.09 |
| 20 | 1 | 3725.6 | 4019.4 | 102.23 | 88.50 | 149.5 | 132.7 | 385.7 | 312.7 | 0.05 | 0.10 |
| 30 | 1 | 4162.0 | 4718.5 | 100.57 | 88.64 | 151.0 | 137.8 | 943.2 | 622.8 | 0.66 | 0.20 |
| 50 | 1 | 4352.6 | 4978.5 | 103.13 | 89.79 | 151.3 | 138.8 | 1061.9 | 915.5 | 0.16 | 0.04 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.22 | +14.38 | +0.23 | 8/8 |
| TPOT | -13.18 | -20.85 | -4.75 | 8/8 |
| ITL | -13.18 | -20.85 | -4.75 | 8/8 |
| p99 ITL | -15.59 | -18.91 | -8.25 | 8/8 |
| med TTFT | -20.23 | -33.97 | -10.63 | 8/8 |
| e2el | -13.38 | -20.86 | -4.93 | 8/8 |
| p99 TPOT | -13.64 | -22.57 | -7.53 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-comm-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.25 | -7.57 | -7.57 | -23.76 | -19.18 | -7.84 | -11.67 | clean-sweep |
| 5 | +0.79 | -17.46 | -17.46 | -22.89 | -23.89 | -17.57 | -19.77 | clean-sweep |
| 8 | +1.83 | -26.48 | -26.48 | -21.97 | -31.86 | -26.51 | -26.61 | clean-sweep |
| 12 | +4.06 | -30.29 | -30.29 | -22.98 | -32.50 | -30.29 | -33.16 | clean-sweep |
| 17 | +5.10 | -23.44 | -23.44 | -23.16 | -29.81 | -23.57 | -24.51 | clean-sweep |
| 20 | +9.63 | -20.15 | -20.15 | -16.34 | -26.56 | -20.31 | -20.29 | clean-sweep |
| 30 | +18.71 | -15.88 | -15.88 | -11.72 | -49.30 | -17.58 | -16.59 | clean-sweep |
| 50 | +20.00 | -17.25 | -17.25 | -13.32 | -17.24 | -17.55 | -17.59 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 481.8 | 27.76 | 25.66 | 114.5 | 87.3 | 122.7 | 99.1 | 0.00 | 0.00 |
| 5 | 1 | 1131.1 | 1140.0 | 40.08 | 33.09 | 117.0 | 90.2 | 147.2 | 112.0 | 0.22 | 0.11 |
| 8 | 1 | 1763.7 | 1795.9 | 56.36 | 41.44 | 118.3 | 92.3 | 184.1 | 125.5 | 0.70 | 0.00 |
| 12 | 1 | 2559.5 | 2663.5 | 83.01 | 57.87 | 127.1 | 97.9 | 256.9 | 173.4 | 0.00 | 0.09 |
| 17 | 1 | 3404.4 | 3578.0 | 99.22 | 75.96 | 149.4 | 114.8 | 348.5 | 244.6 | 0.67 | 0.06 |
| 20 | 1 | 3725.6 | 4084.3 | 102.23 | 81.63 | 149.5 | 125.1 | 385.7 | 283.2 | 0.05 | 0.10 |
| 30 | 1 | 4162.0 | 4940.8 | 100.57 | 84.60 | 151.0 | 133.3 | 943.2 | 478.2 | 0.66 | 0.07 |
| 50 | 1 | 4352.6 | 5223.0 | 103.13 | 85.33 | 151.3 | 131.1 | 1061.9 | 878.8 | 0.16 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +4.58 | +20.00 | +0.25 | 8/8 |
| TPOT | -18.80 | -30.29 | -7.57 | 8/8 |
| ITL | -18.80 | -30.29 | -7.57 | 8/8 |
| p99 ITL | -22.43 | -23.76 | -11.72 | 8/8 |
| med TTFT | -28.19 | -49.30 | -17.24 | 8/8 |
| e2el | -18.95 | -30.29 | -7.84 | 8/8 |
| p99 TPOT | -20.03 | -33.16 | -11.67 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-comm-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.35 | -8.53 | -8.53 | -26.56 | -21.35 | -8.83 | -12.57 | clean-sweep |
| 5 | +0.90 | -19.60 | -19.60 | -26.48 | -27.06 | -19.71 | -23.06 | clean-sweep |
| 8 | +2.09 | -29.43 | -29.43 | -25.27 | -33.38 | -29.45 | -28.88 | clean-sweep |
| 12 | +4.47 | -33.65 | -33.65 | -25.61 | -36.54 | -33.66 | -36.89 | clean-sweep |
| 17 | +5.72 | -27.65 | -27.65 | -26.15 | -34.81 | -27.80 | -27.95 | clean-sweep |
| 20 | +9.71 | -22.94 | -22.94 | -20.39 | -31.26 | -23.15 | -22.86 | clean-sweep |
| 30 | +20.25 | -16.89 | -16.89 | -14.32 | -52.94 | -18.75 | -17.42 | clean-sweep |
| 50 | +22.54 | -19.10 | -19.10 | -14.74 | -14.69 | -19.41 | -19.34 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 480.6 | 482.2 | 27.76 | 25.40 | 114.5 | 84.1 | 122.7 | 96.5 | 0.00 | 0.00 |
| 5 | 1 | 1131.1 | 1141.2 | 40.08 | 32.23 | 117.0 | 86.0 | 147.2 | 107.4 | 0.22 | 0.00 |
| 8 | 1 | 1763.7 | 1800.5 | 56.36 | 39.78 | 118.3 | 88.4 | 184.1 | 122.7 | 0.70 | 0.00 |
| 12 | 1 | 2559.5 | 2673.9 | 83.01 | 55.08 | 127.1 | 94.6 | 256.9 | 163.1 | 0.00 | 0.00 |
| 17 | 1 | 3404.4 | 3599.1 | 99.22 | 71.78 | 149.4 | 110.4 | 348.5 | 227.2 | 0.67 | 0.00 |
| 20 | 1 | 3725.6 | 4087.4 | 102.23 | 78.78 | 149.5 | 119.1 | 385.7 | 265.1 | 0.05 | 0.26 |
| 30 | 1 | 4162.0 | 5004.8 | 100.57 | 83.58 | 151.0 | 129.4 | 943.2 | 443.8 | 0.66 | 0.06 |
| 50 | 1 | 4352.6 | 5333.5 | 103.13 | 83.43 | 151.3 | 129.0 | 1061.9 | 906.0 | 0.16 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +5.09 | +22.54 | +0.35 | 8/8 |
| TPOT | -21.27 | -33.65 | -8.53 | 8/8 |
| ITL | -21.27 | -33.65 | -8.53 | 8/8 |
| p99 ITL | -25.44 | -26.56 | -14.32 | 8/8 |
| med TTFT | -32.32 | -52.94 | -14.69 | 8/8 |
| e2el | -21.43 | -33.66 | -8.83 | 8/8 |
| p99 TPOT | -22.96 | -36.89 | -12.57 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-newargs/mixtral-humaneval/mixtral-laser-comm-only-6-5-dpep4-deepep-ll-results`

</details>
