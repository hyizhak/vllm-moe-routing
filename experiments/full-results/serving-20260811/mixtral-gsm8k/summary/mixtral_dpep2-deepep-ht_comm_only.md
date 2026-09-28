# mixtral / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:33:10+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 4/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -7.61 | +20.80 | +20.80 | -1.06 | -1.06 | +23.40 | +45.86 | - |
| 4 | -0.03 | -2.32 | -2.32 | -2.96 | -5.50 | -2.38 | -1.68 | clean-sweep |
| 6 | +0.69 | -9.45 | -9.45 | -12.15 | -9.45 | -9.76 | -14.25 | clean-sweep |
| 8 | +1.72 | -7.98 | -7.98 | -11.50 | -8.07 | -7.98 | -8.92 | clean-sweep |
| 10 | +4.75 | -17.01 | -17.01 | -15.47 | -15.20 | -17.95 | -19.65 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 409.7 | 378.5 | 72.55 | 87.64 | 110.8 | 109.6 | 141.8 | 140.3 | 0.35 | 0.30 |
| 4 | 4 | 742.1 | 741.9 | 80.94 | 79.06 | 128.8 | 125.0 | 162.0 | 153.1 | 0.09 | 0.51 |
| 6 | 4 | 1118.4 | 1126.1 | 100.15 | 90.69 | 177.3 | 155.8 | 198.0 | 179.3 | 0.15 | 0.56 |
| 8 | 4 | 1460.5 | 1485.7 | 117.23 | 107.88 | 218.0 | 192.9 | 233.5 | 214.6 | 0.46 | 0.77 |
| 10 | 4 | 1690.9 | 1771.3 | 159.74 | 132.56 | 281.8 | 238.2 | 304.5 | 258.2 | 0.52 | 0.39 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.69 | +4.75 | -7.61 | 3/5 |
| TPOT | -7.98 | -17.01 | +20.80 | 4/5 |
| ITL | -7.98 | -17.01 | +20.80 | 4/5 |
| p99 ITL | -11.50 | -15.47 | -1.06 | 5/5 |
| med TTFT | -8.07 | -15.20 | -1.06 | 5/5 |
| e2el | -7.98 | -17.95 | +23.40 | 4/5 |
| p99 TPOT | -8.92 | -19.65 | +45.86 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-laser-comm-only-6-3-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.07 | +7.44 | +7.44 | -8.06 | -1.12 | +8.96 | +18.97 | - |
| 4 | -6.13 | +12.57 | +12.57 | -7.72 | -4.10 | +15.39 | +33.73 | - |
| 6 | +1.00 | -12.38 | -12.38 | -18.52 | -13.13 | -12.70 | -17.87 | clean-sweep |
| 8 | -0.05 | -10.75 | -10.75 | -16.60 | -12.50 | -10.76 | -12.37 | clean-sweep |
| 10 | +0.58 | -15.40 | -15.40 | -17.07 | -22.26 | -16.41 | -15.12 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 409.7 | 405.3 | 72.55 | 77.95 | 110.8 | 101.9 | 141.8 | 140.2 | 0.35 | 0.20 |
| 4 | 4 | 742.1 | 696.6 | 80.94 | 91.11 | 128.8 | 118.9 | 162.0 | 155.4 | 0.09 | 0.11 |
| 6 | 4 | 1118.4 | 1129.6 | 100.15 | 87.75 | 177.3 | 144.5 | 198.0 | 172.0 | 0.15 | 0.63 |
| 8 | 4 | 1460.5 | 1459.8 | 117.23 | 104.63 | 218.0 | 181.8 | 233.5 | 204.3 | 0.46 | 0.67 |
| 10 | 4 | 1690.9 | 1700.7 | 159.74 | 135.14 | 281.8 | 233.7 | 304.5 | 236.7 | 0.52 | 0.92 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.05 | +1.00 | -6.13 | 2/5 |
| TPOT | -10.75 | -15.40 | +12.57 | 3/5 |
| ITL | -10.75 | -15.40 | +12.57 | 3/5 |
| p99 ITL | -16.60 | -18.52 | -7.72 | 5/5 |
| med TTFT | -12.50 | -22.26 | -1.12 | 5/5 |
| e2el | -10.76 | -16.41 | +15.39 | 3/5 |
| p99 TPOT | -12.37 | -17.87 | +33.73 | 3/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-laser-comm-only-6-4-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -2.37 | +16.22 | +16.22 | -4.46 | -0.33 | +20.22 | +30.19 | - |
| 4 | -1.11 | -3.12 | -3.12 | -9.14 | -8.15 | -3.16 | -0.27 | - |
| 6 | +1.07 | -13.42 | -13.42 | -19.25 | -14.76 | -13.73 | -19.25 | clean-sweep |
| 8 | -2.77 | -7.83 | -7.83 | -21.29 | -14.27 | -7.88 | -6.40 | - |
| 10 | +6.95 | -23.15 | -23.15 | -21.11 | -20.79 | -24.00 | -25.35 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 409.7 | 400.0 | 72.55 | 84.32 | 110.8 | 105.9 | 141.8 | 141.3 | 0.35 | 0.00 |
| 4 | 4 | 742.1 | 733.8 | 80.94 | 78.42 | 128.8 | 117.1 | 162.0 | 148.8 | 0.09 | 0.68 |
| 6 | 4 | 1118.4 | 1130.3 | 100.15 | 86.71 | 177.3 | 143.2 | 198.0 | 168.8 | 0.15 | 0.29 |
| 8 | 4 | 1460.5 | 1420.1 | 117.23 | 108.05 | 218.0 | 171.6 | 233.5 | 200.2 | 0.46 | 0.45 |
| 10 | 4 | 1690.9 | 1808.3 | 159.74 | 122.77 | 281.8 | 222.3 | 304.5 | 241.2 | 0.52 | 0.46 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -1.11 | +6.95 | -2.77 | 2/5 |
| TPOT | -7.83 | -23.15 | +16.22 | 4/5 |
| ITL | -7.83 | -23.15 | +16.22 | 4/5 |
| p99 ITL | -19.25 | -21.29 | -4.46 | 5/5 |
| med TTFT | -14.27 | -20.79 | -0.33 | 5/5 |
| e2el | -7.88 | -24.00 | +20.22 | 4/5 |
| p99 TPOT | -6.40 | -25.35 | +30.19 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-gsm8k/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
