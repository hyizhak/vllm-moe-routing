# mixtral / gsm8k / n2x4-dp8-deepep-ll-eager / post-balance-only (full-results)

- generated: 2026-09-03T14:36:12+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=5) vs baseline

- rungs: 12 paired | 9 comparable | 0 degenerate | 9 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/9

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 15 | -1.05 | +11.23 | +11.23 | +9.68 | +13.91 | +11.24 | +10.05 | - |
| 30 | -1.04 | +11.15 | +11.15 | +7.52 | +7.69 | +11.13 | +10.76 | - |
| 44 | -1.04 | +9.93 | +9.93 | +15.88 | +9.40 | +9.92 | +9.41 | - |
| 58 | -1.13 | +10.17 | +10.17 | +19.49 | +7.47 | +10.16 | +14.21 | - |
| 75 | -1.46 | +10.67 | +10.83 | +22.09 | +9.77 | +10.74 | +17.27 | - |
| 89 | -1.85 | +10.27 | +10.93 | +16.28 | +17.78 | +10.52 | +20.74 | - |
| 110 | -2.03 | +4.97 | +2.66 | -4.02 | +17.46 | +6.99 | +3.76 | - |
| 150 | -2.05 | -16.62 | -19.01 | -19.90 | +29.66 | -6.19 | -17.01 | - |
| 190 | +0.80 | -8.83 | -8.01 | -11.86 | +60.52 | +4.39 | -6.38 | - |
| 240 | -5.14 | -5.62 | -15.19 | -20.33 | +5.15 | +6.11 | -3.45 | NOT-COMPARABLE (baseline dropped requests (10503/10935)) |
| 300 | +17.19 | -10.16 | -25.49 | -21.00 | -3.45 | +1.53 | -2.77 | NOT-COMPARABLE (baseline dropped requests (11323/12446)) |
| 360 | -21.72 | -17.84 | -26.49 | -7.67 | -4.76 | -3.78 | +2.74 | NOT-COMPARABLE (baseline dropped requests (11958/13999)) |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 1 | 3395.1 | 3359.5 | 23.38 | 26.00 | 25.9 | 28.4 | 43.4 | 49.4 | 0.00 | 0.00 |
| 30 | 1 | 6577.3 | 6508.7 | 23.74 | 26.39 | 28.0 | 30.1 | 47.8 | 51.4 | 0.00 | 0.09 |
| 44 | 1 | 9567.3 | 9467.9 | 24.40 | 26.83 | 33.5 | 38.8 | 50.5 | 55.3 | 0.00 | 0.14 |
| 58 | 1 | 12497.4 | 12356.0 | 25.06 | 27.61 | 40.9 | 48.8 | 55.1 | 59.2 | 0.02 | 0.02 |
| 75 | 1 | 16247.5 | 16010.1 | 26.15 | 28.95 | 54.6 | 66.7 | 64.5 | 70.8 | 0.13 | 0.17 |
| 89 | 1 | 19034.2 | 18682.3 | 27.11 | 29.89 | 70.3 | 81.8 | 77.5 | 91.3 | 0.03 | 0.20 |
| 110 | 1 | 22369.6 | 21914.5 | 28.47 | 29.88 | 103.2 | 99.0 | 461.7 | 542.3 | 0.12 | 0.00 |
| 150 | 1 | 25267.5 | 24748.8 | 41.00 | 34.19 | 342.8 | 274.6 | 5155.2 | 6684.1 | 0.00 | 0.04 |
| 190 | 1 | 25235.4 | 25437.1 | 43.01 | 39.22 | 391.6 | 345.2 | 11573.7 | 18577.9 | 0.05 | 0.22 |
| 240 | 1 | 25374.6 | 24070.0 | 41.11 | 38.80 | 417.0 | 332.2 | 21064.5 | 22150.2 | 0.01 | 0.05 |
| 300 | 1 | 18138.0 | 21256.0 | 40.66 | 36.53 | 445.1 | 351.6 | 22505.5 | 21728.9 | 0.04 | 0.07 |
| 360 | 1 | 24221.7 | 18961.9 | 45.33 | 37.24 | 474.5 | 438.1 | 24988.9 | 23799.7 | 0.08 | 0.09 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -1.13 | +0.80 | -2.05 | 1/9 |
| TPOT | +10.17 | -16.62 | +11.23 | 2/9 |
| ITL | +10.17 | -19.01 | +11.23 | 2/9 |
| p99 ITL | +9.68 | -19.90 | +22.09 | 3/9 |
| med TTFT | +13.91 | +7.47 | +60.52 | 0/9 |
| e2el | +10.16 | -6.19 | +11.24 | 1/9 |
| p99 TPOT | +10.05 | -17.01 | +20.74 | 2/9 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/mixtral-gsm8k/mixtral-laser-pb-only-6-5-n2x4-dp8-deepep-ll-eager-results`

</details>
