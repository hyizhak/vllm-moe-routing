# mixtral / humaneval / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:33:25+00:00
- model: `mixtral` | dataset filter: `humaneval` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/mixtral-humaneval`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.21 | -2.32 | -2.32 | -8.78 | -4.33 | -2.35 | -2.08 | clean-sweep |
| 4 | -3.66 | +1.30 | +1.30 | -11.20 | -8.40 | +2.03 | -0.45 | - |
| 6 | +1.05 | -0.76 | -0.76 | +3.94 | -0.15 | -0.35 | +1.41 | - |
| 8 | +4.24 | -8.89 | -8.89 | -5.66 | +0.07 | -9.05 | -9.61 | - |
| 10 | +5.07 | -8.91 | -8.91 | -3.20 | -0.69 | -8.86 | -8.85 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 413.5 | 412.6 | 77.83 | 76.02 | 180.1 | 164.2 | 180.4 | 172.5 | 0.04 | 0.09 |
| 4 | 4 | 749.7 | 722.2 | 101.48 | 102.80 | 224.7 | 199.6 | 231.7 | 212.2 | 0.19 | 0.23 |
| 6 | 4 | 1073.8 | 1085.0 | 117.07 | 116.18 | 232.5 | 241.7 | 246.4 | 246.0 | 0.15 | 0.51 |
| 8 | 4 | 1390.2 | 1449.0 | 145.20 | 132.28 | 275.0 | 259.4 | 286.0 | 286.3 | 0.88 | 0.24 |
| 10 | 4 | 1653.2 | 1736.9 | 166.86 | 151.99 | 293.8 | 284.4 | 312.0 | 309.9 | 0.30 | 0.84 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.05 | +5.07 | -3.66 | 3/5 |
| TPOT | -2.32 | -8.91 | +1.30 | 4/5 |
| ITL | -2.32 | -8.91 | +1.30 | 4/5 |
| p99 ITL | -5.66 | -11.20 | +3.94 | 4/5 |
| med TTFT | -0.69 | -8.40 | +0.07 | 4/5 |
| e2el | -2.35 | -9.05 | +2.03 | 4/5 |
| p99 TPOT | -2.08 | -9.61 | +1.41 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-humaneval/mixtral-laser-comm-only-6-3-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -3.47 | +9.82 | +9.82 | -9.77 | +9.33 | +14.37 | +25.30 | - |
| 4 | +0.36 | -9.41 | -9.41 | -14.59 | -10.21 | -8.98 | -12.80 | clean-sweep |
| 6 | +4.45 | -11.66 | -11.66 | -4.09 | -8.31 | -11.63 | -13.02 | clean-sweep |
| 8 | +1.62 | +2.21 | +2.21 | +26.31 | +7.87 | +5.65 | +11.61 | - |
| 10 | +5.71 | -9.00 | -9.00 | -1.03 | +0.44 | -8.93 | -7.65 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 413.5 | 399.2 | 77.83 | 85.47 | 180.1 | 162.5 | 180.4 | 197.2 | 0.04 | 0.04 |
| 4 | 4 | 749.7 | 752.4 | 101.48 | 91.92 | 224.7 | 191.9 | 231.7 | 208.0 | 0.19 | 0.57 |
| 6 | 4 | 1073.8 | 1121.6 | 117.07 | 103.43 | 232.5 | 223.0 | 246.4 | 225.9 | 0.15 | 0.87 |
| 8 | 4 | 1390.2 | 1412.6 | 145.20 | 148.41 | 275.0 | 347.4 | 286.0 | 308.6 | 0.88 | 1.01 |
| 10 | 4 | 1653.2 | 1747.5 | 166.86 | 151.85 | 293.8 | 290.8 | 312.0 | 313.4 | 0.30 | 0.82 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.62 | +5.71 | -3.47 | 4/5 |
| TPOT | -9.00 | -11.66 | +9.82 | 3/5 |
| ITL | -9.00 | -11.66 | +9.82 | 3/5 |
| p99 ITL | -4.09 | -14.59 | +26.31 | 4/5 |
| med TTFT | +0.44 | -10.21 | +9.33 | 2/5 |
| e2el | -8.93 | -11.63 | +14.37 | 3/5 |
| p99 TPOT | -7.65 | -13.02 | +25.30 | 3/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-humaneval/mixtral-laser-comm-only-6-4-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.71 | -0.14 | -0.14 | -12.76 | -6.07 | +1.68 | +10.24 | - |
| 4 | +0.15 | -14.61 | -14.61 | -16.08 | -17.30 | -14.74 | -20.87 | clean-sweep |
| 6 | +4.69 | -13.85 | -13.85 | -6.50 | -8.98 | -13.81 | -15.99 | clean-sweep |
| 8 | +5.38 | -9.98 | -9.98 | -4.31 | -2.59 | -9.54 | -7.62 | clean-sweep |
| 10 | +6.89 | -12.35 | -12.35 | -2.31 | -1.14 | -12.27 | -10.82 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 413.5 | 406.4 | 77.83 | 77.72 | 180.1 | 157.1 | 180.4 | 169.4 | 0.04 | 0.08 |
| 4 | 4 | 749.7 | 750.8 | 101.48 | 86.65 | 224.7 | 188.6 | 231.7 | 191.6 | 0.19 | 0.63 |
| 6 | 4 | 1073.8 | 1124.1 | 117.07 | 100.85 | 232.5 | 217.4 | 246.4 | 224.3 | 0.15 | 0.56 |
| 8 | 4 | 1390.2 | 1464.9 | 145.20 | 130.71 | 275.0 | 263.1 | 286.0 | 278.6 | 0.88 | 0.38 |
| 10 | 4 | 1653.2 | 1767.0 | 166.86 | 146.25 | 293.8 | 287.1 | 312.0 | 308.5 | 0.30 | 0.84 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +4.69 | +6.89 | -1.71 | 4/5 |
| TPOT | -12.35 | -14.61 | -0.14 | 5/5 |
| ITL | -12.35 | -14.61 | -0.14 | 5/5 |
| p99 ITL | -6.50 | -16.08 | -2.31 | 5/5 |
| med TTFT | -6.07 | -17.30 | -1.14 | 5/5 |
| e2el | -12.27 | -14.74 | +1.68 | 4/5 |
| p99 TPOT | -10.82 | -20.87 | +10.24 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-humaneval/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-humaneval/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
