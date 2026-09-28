# mixtral / humaneval / dpep4-deepep-ll / comm-only (full-results)

- generated: 2026-09-03T14:36:54+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep4-deepep-ll`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.18 | -5.55 | -5.55 | -17.82 | -8.33 | -5.64 | -9.67 | clean-sweep |
| 5 | +0.75 | -11.40 | -11.40 | -13.53 | -13.89 | -11.45 | -13.59 | clean-sweep |
| 8 | +1.77 | -18.77 | -18.77 | -18.77 | -20.21 | -18.79 | -21.80 | clean-sweep |
| 12 | +3.92 | -20.14 | -20.14 | -20.46 | -19.34 | -20.14 | -24.26 | clean-sweep |
| 17 | +6.29 | -17.68 | -17.68 | -19.82 | -15.95 | -17.68 | -16.69 | clean-sweep |
| 20 | +8.66 | -19.99 | -19.99 | -25.53 | -19.19 | -20.00 | -18.09 | clean-sweep |
| 30 | +12.08 | -18.31 | -18.31 | -24.36 | -24.79 | -18.37 | -17.44 | clean-sweep |
| 50 | +14.63 | -15.63 | -15.63 | -34.64 | -51.17 | -16.66 | -15.35 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 464.0 | 39.15 | 36.97 | 144.3 | 118.6 | 138.5 | 127.0 | 0.00 | 0.28 |
| 5 | 1 | 1086.0 | 1094.1 | 54.67 | 48.44 | 184.4 | 159.5 | 165.7 | 142.7 | 0.00 | 0.14 |
| 8 | 1 | 1690.0 | 1719.8 | 77.07 | 62.60 | 207.9 | 168.9 | 213.7 | 170.5 | 0.52 | 0.20 |
| 12 | 1 | 2402.3 | 2496.6 | 113.65 | 90.76 | 292.0 | 232.2 | 270.5 | 218.1 | 0.00 | 0.20 |
| 17 | 1 | 3079.1 | 3272.8 | 154.57 | 127.24 | 365.1 | 292.7 | 355.0 | 298.3 | 0.12 | 0.21 |
| 20 | 1 | 3383.0 | 3676.1 | 181.57 | 145.27 | 422.0 | 314.3 | 424.0 | 342.7 | 0.08 | 0.10 |
| 30 | 1 | 4108.5 | 4604.7 | 262.38 | 214.34 | 735.7 | 556.5 | 711.4 | 535.1 | 0.00 | 0.22 |
| 50 | 1 | 4670.2 | 5353.3 | 456.67 | 385.28 | 3252.9 | 2125.9 | 4154.9 | 2028.9 | 0.11 | 0.17 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +5.11 | +14.63 | -0.18 | 7/8 |
| TPOT | -18.00 | -20.14 | -5.55 | 8/8 |
| ITL | -18.00 | -20.14 | -5.55 | 8/8 |
| p99 ITL | -20.14 | -34.64 | -13.53 | 8/8 |
| med TTFT | -19.27 | -51.17 | -8.33 | 8/8 |
| e2el | -18.03 | -20.14 | -5.64 | 8/8 |
| p99 TPOT | -17.06 | -24.26 | -9.67 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-comm-only-6-3-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.05 | -7.51 | -7.51 | -26.34 | -16.26 | -7.66 | -12.45 | clean-sweep |
| 5 | +1.16 | -15.90 | -15.90 | -24.09 | -19.67 | -15.99 | -17.24 | clean-sweep |
| 8 | +2.28 | -25.36 | -25.36 | -25.88 | -26.65 | -25.36 | -27.48 | clean-sweep |
| 12 | +5.23 | -28.70 | -28.70 | -30.64 | -28.54 | -28.70 | -31.75 | clean-sweep |
| 17 | +8.42 | -25.67 | -25.67 | -26.62 | -25.83 | -25.66 | -23.60 | clean-sweep |
| 20 | +11.41 | -27.39 | -27.39 | -31.30 | -28.17 | -27.40 | -25.70 | clean-sweep |
| 30 | +16.43 | -24.23 | -24.23 | -33.07 | -31.96 | -24.32 | -23.79 | clean-sweep |
| 50 | +20.47 | -21.96 | -21.96 | -53.41 | -63.98 | -23.29 | -22.36 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 464.7 | 39.15 | 36.21 | 144.3 | 106.3 | 138.5 | 116.0 | 0.00 | 0.23 |
| 5 | 1 | 1086.0 | 1098.7 | 54.67 | 45.97 | 184.4 | 140.0 | 165.7 | 133.1 | 0.00 | 0.23 |
| 8 | 1 | 1690.0 | 1728.5 | 77.07 | 57.52 | 207.9 | 154.1 | 213.7 | 156.7 | 0.52 | 0.25 |
| 12 | 1 | 2402.3 | 2527.9 | 113.65 | 81.03 | 292.0 | 202.5 | 270.5 | 193.3 | 0.00 | 0.14 |
| 17 | 1 | 3079.1 | 3338.5 | 154.57 | 114.90 | 365.1 | 267.9 | 355.0 | 263.3 | 0.12 | 0.07 |
| 20 | 1 | 3383.0 | 3769.0 | 181.57 | 131.84 | 422.0 | 289.9 | 424.0 | 304.6 | 0.08 | 0.10 |
| 30 | 1 | 4108.5 | 4783.4 | 262.38 | 198.81 | 735.7 | 492.5 | 711.4 | 484.1 | 0.00 | 0.09 |
| 50 | 1 | 4670.2 | 5626.2 | 456.67 | 356.37 | 3252.9 | 1515.5 | 4154.9 | 1496.7 | 0.11 | 0.06 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +6.83 | +20.47 | -0.05 | 7/8 |
| TPOT | -24.79 | -28.70 | -7.51 | 8/8 |
| ITL | -24.79 | -28.70 | -7.51 | 8/8 |
| p99 ITL | -28.63 | -53.41 | -24.09 | 8/8 |
| med TTFT | -27.41 | -63.98 | -16.26 | 8/8 |
| e2el | -24.84 | -28.70 | -7.66 | 8/8 |
| p99 TPOT | -23.70 | -31.75 | -12.45 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-comm-only-6-4-dpep4-deepep-ll-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 8/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.12 | -8.69 | -8.69 | -29.57 | -17.39 | -8.86 | -15.00 | clean-sweep |
| 5 | +1.07 | -17.49 | -17.49 | -24.20 | -22.21 | -17.53 | -19.94 | clean-sweep |
| 8 | +2.45 | -28.06 | -28.06 | -28.04 | -30.58 | -28.08 | -30.95 | clean-sweep |
| 12 | +6.14 | -31.77 | -31.77 | -29.39 | -31.28 | -31.77 | -35.20 | clean-sweep |
| 17 | +9.40 | -29.76 | -29.76 | -30.17 | -28.61 | -29.75 | -27.89 | clean-sweep |
| 20 | +12.90 | -31.94 | -31.94 | -38.39 | -34.51 | -31.96 | -30.45 | clean-sweep |
| 30 | +18.39 | -26.89 | -26.89 | -35.12 | -35.46 | -26.99 | -26.69 | clean-sweep |
| 50 | +22.66 | -24.17 | -24.17 | -56.40 | -68.26 | -25.54 | -24.58 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 464.9 | 464.3 | 39.15 | 35.74 | 144.3 | 101.6 | 138.5 | 114.4 | 0.00 | 0.24 |
| 5 | 1 | 1086.0 | 1097.6 | 54.67 | 45.10 | 184.4 | 139.8 | 165.7 | 128.9 | 0.00 | 0.30 |
| 8 | 1 | 1690.0 | 1731.4 | 77.07 | 55.44 | 207.9 | 149.6 | 213.7 | 148.3 | 0.52 | 0.14 |
| 12 | 1 | 2402.3 | 2549.8 | 113.65 | 77.54 | 292.0 | 206.2 | 270.5 | 185.8 | 0.00 | 0.28 |
| 17 | 1 | 3079.1 | 3368.7 | 154.57 | 108.58 | 365.1 | 255.0 | 355.0 | 253.4 | 0.12 | 0.25 |
| 20 | 1 | 3383.0 | 3819.3 | 181.57 | 123.58 | 422.0 | 260.0 | 424.0 | 277.7 | 0.08 | 0.11 |
| 30 | 1 | 4108.5 | 4864.0 | 262.38 | 191.82 | 735.7 | 477.3 | 711.4 | 459.1 | 0.00 | 0.07 |
| 50 | 1 | 4670.2 | 5728.5 | 456.67 | 346.28 | 3252.9 | 1418.2 | 4154.9 | 1318.9 | 0.11 | 0.03 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +7.77 | +22.66 | -0.12 | 7/8 |
| TPOT | -27.48 | -31.94 | -8.69 | 8/8 |
| ITL | -27.48 | -31.94 | -8.69 | 8/8 |
| p99 ITL | -29.87 | -56.40 | -24.20 | 8/8 |
| med TTFT | -30.93 | -68.26 | -17.39 | 8/8 |
| e2el | -27.53 | -31.96 | -8.86 | 8/8 |
| p99 TPOT | -27.29 | -35.20 | -15.00 | 8/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-dpep4-deepep-ll-results`
- laser: `./full-results/serving-4gpu-20260824-oldargs/mixtral-humaneval/mixtral-laser-comm-only-6-5-dpep4-deepep-ll-results`

</details>
