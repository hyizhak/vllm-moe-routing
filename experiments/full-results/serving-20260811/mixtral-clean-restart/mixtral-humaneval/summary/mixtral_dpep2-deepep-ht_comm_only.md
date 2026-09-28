# mixtral / humaneval / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:33:20+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.16 | -2.44 | -2.44 | -8.35 | -5.64 | -2.66 | -1.19 | clean-sweep |
| 4 | +0.18 | -11.25 | -11.25 | -12.46 | -10.72 | -11.23 | -12.18 | clean-sweep |
| 6 | +8.48 | -6.81 | -6.81 | +0.63 | +0.57 | -6.04 | -2.36 | - |
| 8 | +4.92 | -19.72 | -19.72 | -16.92 | -12.65 | -20.31 | -22.41 | clean-sweep |
| 10 | +12.55 | -12.98 | -12.98 | -3.16 | +5.80 | -12.47 | -10.35 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 413.7 | 413.0 | 79.84 | 77.89 | 189.0 | 173.2 | 184.3 | 173.9 | 0.00 | 0.04 |
| 4 | 3 | 749.5 | 750.8 | 103.43 | 91.79 | 232.1 | 203.2 | 232.0 | 207.1 | 0.29 | 0.18 |
| 6 | 3 | 1022.4 | 1109.1 | 126.42 | 117.81 | 254.3 | 255.9 | 251.5 | 252.9 | 0.74 | 0.15 |
| 8 | 3 | 1378.0 | 1445.8 | 167.02 | 134.09 | 328.2 | 272.6 | 328.8 | 287.2 | 0.62 | 0.43 |
| 10 | 3 | 1522.6 | 1713.6 | 186.81 | 162.57 | 311.0 | 301.2 | 321.8 | 340.5 | 0.69 | 0.82 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +4.92 | +12.55 | -0.16 | 4/5 |
| TPOT | -11.25 | -19.72 | -2.44 | 5/5 |
| ITL | -11.25 | -19.72 | -2.44 | 5/5 |
| p99 ITL | -8.35 | -16.92 | +0.63 | 4/5 |
| med TTFT | -5.64 | -12.65 | +5.80 | 3/5 |
| e2el | -11.23 | -20.31 | -2.66 | 5/5 |
| p99 TPOT | -10.35 | -22.41 | -1.19 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-laser-comm-only-6-3-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.86 | -4.47 | -4.47 | -11.87 | -7.62 | -4.66 | -3.80 | - |
| 4 | +0.47 | -17.07 | -17.07 | -19.13 | -16.01 | -17.19 | -23.20 | clean-sweep |
| 6 | +9.38 | -13.48 | -13.48 | -5.75 | -3.26 | -13.13 | -13.63 | clean-sweep |
| 8 | +6.38 | -23.64 | -23.64 | -18.22 | -15.37 | -24.19 | -25.91 | clean-sweep |
| 10 | +14.62 | -18.36 | -18.36 | -4.23 | -2.92 | -18.26 | -18.96 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 413.7 | 406.0 | 79.84 | 76.27 | 189.0 | 166.6 | 184.3 | 170.3 | 0.00 | 0.00 |
| 4 | 3 | 749.5 | 753.0 | 103.43 | 85.78 | 232.1 | 187.7 | 232.0 | 194.8 | 0.29 | 0.34 |
| 6 | 3 | 1022.4 | 1118.3 | 126.42 | 109.38 | 254.3 | 239.7 | 251.5 | 243.3 | 0.74 | 0.79 |
| 8 | 3 | 1378.0 | 1465.9 | 167.02 | 127.54 | 328.2 | 268.4 | 328.8 | 278.2 | 0.62 | 0.84 |
| 10 | 3 | 1522.6 | 1745.2 | 186.81 | 152.51 | 311.0 | 297.9 | 321.8 | 312.5 | 0.69 | 0.53 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +6.38 | +14.62 | -1.86 | 4/5 |
| TPOT | -17.07 | -23.64 | -4.47 | 5/5 |
| ITL | -17.07 | -23.64 | -4.47 | 5/5 |
| p99 ITL | -11.87 | -19.13 | -4.23 | 5/5 |
| med TTFT | -7.62 | -16.01 | -2.92 | 5/5 |
| e2el | -17.19 | -24.19 | -4.66 | 5/5 |
| p99 TPOT | -18.96 | -25.91 | -3.80 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-laser-comm-only-6-4-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -3.48 | -5.04 | -5.04 | -15.88 | -11.00 | -5.25 | -6.39 | - |
| 4 | -0.50 | -18.16 | -18.16 | -20.08 | -19.42 | -18.39 | -26.25 | clean-sweep |
| 6 | +10.09 | -19.61 | -19.61 | -12.53 | -12.40 | -19.49 | -23.20 | clean-sweep |
| 8 | +6.98 | -25.42 | -25.42 | -21.74 | -17.55 | -25.95 | -27.88 | clean-sweep |
| 10 | +15.30 | -19.02 | -19.02 | -4.15 | -0.45 | -18.89 | -19.29 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 413.7 | 399.3 | 79.84 | 75.82 | 189.0 | 159.0 | 184.3 | 164.0 | 0.00 | 0.00 |
| 4 | 3 | 749.5 | 745.7 | 103.43 | 84.65 | 232.1 | 185.5 | 232.0 | 186.9 | 0.29 | 1.18 |
| 6 | 3 | 1022.4 | 1125.5 | 126.42 | 101.64 | 254.3 | 222.4 | 251.5 | 220.3 | 0.74 | 0.41 |
| 8 | 3 | 1378.0 | 1474.1 | 167.02 | 124.57 | 328.2 | 256.8 | 328.8 | 271.1 | 0.62 | 0.49 |
| 10 | 3 | 1522.6 | 1755.6 | 186.81 | 151.29 | 311.0 | 298.1 | 321.8 | 320.4 | 0.69 | 0.55 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +6.98 | +15.30 | -3.48 | 3/5 |
| TPOT | -19.02 | -25.42 | -5.04 | 5/5 |
| ITL | -19.02 | -25.42 | -5.04 | 5/5 |
| p99 ITL | -15.88 | -21.74 | -4.15 | 5/5 |
| med TTFT | -12.40 | -19.42 | -0.45 | 5/5 |
| e2el | -18.89 | -25.95 | -5.25 | 5/5 |
| p99 TPOT | -23.20 | -27.88 | -6.39 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
