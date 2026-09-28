# mixtral / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:33:15+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 3, 4, 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=3) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -0.12 | -0.05 | -0.05 | -2.56 | -2.71 | +0.07 | -2.52 | - |
| 4 | +0.18 | +1.56 | +1.56 | -6.36 | -2.92 | +1.51 | +10.14 | - |
| 6 | +0.60 | -6.02 | -6.02 | -8.20 | -6.43 | -6.03 | -7.50 | clean-sweep |
| 8 | +1.87 | -8.54 | -8.54 | -9.82 | -7.44 | -8.53 | -10.02 | clean-sweep |
| 10 | +2.92 | -9.05 | -9.05 | -2.93 | -8.26 | -9.04 | -8.50 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 398.8 | 398.3 | 74.27 | 74.23 | 111.9 | 109.1 | 143.0 | 139.1 | 0.00 | 0.00 |
| 4 | 3 | 704.7 | 706.0 | 81.22 | 82.48 | 131.5 | 123.1 | 161.3 | 156.6 | 0.22 | 0.11 |
| 6 | 3 | 1118.7 | 1125.4 | 96.70 | 90.88 | 173.5 | 159.3 | 193.7 | 181.2 | 0.47 | 0.37 |
| 8 | 3 | 1458.3 | 1485.5 | 118.38 | 108.27 | 218.5 | 197.1 | 233.1 | 215.8 | 0.59 | 0.52 |
| 10 | 3 | 1717.1 | 1767.4 | 147.96 | 134.57 | 260.2 | 252.6 | 280.7 | 257.5 | 0.50 | 0.58 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.60 | +2.92 | -0.12 | 4/5 |
| TPOT | -6.02 | -9.05 | +1.56 | 4/5 |
| ITL | -6.02 | -9.05 | +1.56 | 4/5 |
| p99 ITL | -6.36 | -9.82 | -2.56 | 5/5 |
| med TTFT | -6.43 | -8.26 | -2.71 | 5/5 |
| e2el | -6.03 | -9.04 | +1.51 | 3/5 |
| p99 TPOT | -7.50 | -10.02 | +10.14 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-laser-comm-only-6-3-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=4) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.07 | -0.77 | -0.77 | -5.00 | -3.23 | -0.74 | -3.80 | clean-sweep |
| 4 | +1.34 | +0.56 | +0.56 | -8.50 | -5.17 | +0.62 | +10.11 | - |
| 6 | +0.96 | -9.18 | -9.18 | -16.14 | -11.17 | -9.19 | -11.52 | clean-sweep |
| 8 | -8.04 | -7.42 | -7.42 | -14.33 | -12.70 | -7.46 | -10.07 | - |
| 10 | +4.62 | -14.41 | -14.41 | -9.96 | -13.12 | -14.40 | -13.90 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 398.8 | 399.1 | 74.27 | 73.69 | 111.9 | 106.3 | 143.0 | 138.3 | 0.00 | 0.00 |
| 4 | 3 | 704.7 | 714.2 | 81.22 | 81.67 | 131.5 | 120.3 | 161.3 | 153.0 | 0.22 | 0.19 |
| 6 | 3 | 1118.7 | 1129.4 | 96.70 | 87.82 | 173.5 | 145.5 | 193.7 | 172.1 | 0.47 | 0.45 |
| 8 | 3 | 1458.3 | 1341.0 | 118.38 | 109.60 | 218.5 | 187.2 | 233.1 | 203.5 | 0.59 | 0.84 |
| 10 | 3 | 1717.1 | 1796.5 | 147.96 | 126.63 | 260.2 | 234.3 | 280.7 | 243.9 | 0.50 | 0.83 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.96 | +4.62 | -8.04 | 4/5 |
| TPOT | -7.42 | -14.41 | +0.56 | 4/5 |
| ITL | -7.42 | -14.41 | +0.56 | 4/5 |
| p99 ITL | -9.96 | -16.14 | -5.00 | 5/5 |
| med TTFT | -11.17 | -13.12 | -3.23 | 5/5 |
| e2el | -7.46 | -14.40 | +0.62 | 4/5 |
| p99 TPOT | -10.07 | -13.90 | +10.11 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-laser-comm-only-6-4-dpep2-deepep-ht-results`

</details>

## LASER-Comm (d=5) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 3/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.10 | -1.01 | -1.01 | -5.46 | -5.28 | -0.86 | -3.63 | clean-sweep |
| 4 | +2.81 | +0.71 | +0.71 | -9.63 | -6.23 | +0.77 | +10.03 | - |
| 6 | +1.20 | -10.66 | -10.66 | -13.26 | -13.04 | -10.68 | -13.47 | clean-sweep |
| 8 | -7.71 | -6.55 | -6.55 | -14.43 | -15.23 | -6.61 | -6.86 | - |
| 10 | +5.24 | -16.86 | -16.86 | -15.41 | -13.23 | -16.83 | -16.42 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3 | 398.8 | 399.2 | 74.27 | 73.52 | 111.9 | 105.8 | 143.0 | 135.4 | 0.00 | 0.00 |
| 4 | 3 | 704.7 | 724.6 | 81.22 | 81.79 | 131.5 | 118.8 | 161.3 | 151.3 | 0.22 | 0.52 |
| 6 | 3 | 1118.7 | 1132.2 | 96.70 | 86.39 | 173.5 | 150.5 | 193.7 | 168.4 | 0.47 | 0.59 |
| 8 | 3 | 1458.3 | 1345.9 | 118.38 | 110.63 | 218.5 | 187.0 | 233.1 | 197.6 | 0.59 | 0.80 |
| 10 | 3 | 1717.1 | 1807.2 | 147.96 | 123.01 | 260.2 | 220.1 | 280.7 | 243.5 | 0.50 | 1.41 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +1.20 | +5.24 | -7.71 | 4/5 |
| TPOT | -6.55 | -16.86 | +0.71 | 4/5 |
| ITL | -6.55 | -16.86 | +0.71 | 4/5 |
| p99 ITL | -13.26 | -15.41 | -5.46 | 5/5 |
| med TTFT | -13.04 | -15.23 | -5.28 | 5/5 |
| e2el | -6.61 | -16.83 | +0.77 | 4/5 |
| p99 TPOT | -6.86 | -16.42 | +10.03 | 4/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
