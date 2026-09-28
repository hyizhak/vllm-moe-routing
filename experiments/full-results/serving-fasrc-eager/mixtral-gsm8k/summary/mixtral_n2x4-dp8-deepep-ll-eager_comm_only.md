# mixtral / gsm8k / n2x4-dp8-deepep-ll-eager / comm-only (full-results)

- generated: 2026-09-03T14:36:05+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 12 paired | 9 comparable | 0 degenerate | 9 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/9

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 15 | -0.71 | +7.66 | +7.66 | +6.22 | +8.92 | +7.66 | +7.08 | - |
| 30 | -0.72 | +7.85 | +7.85 | +5.80 | +3.90 | +7.83 | +7.69 | - |
| 44 | -0.77 | +6.40 | +6.40 | +13.41 | +4.72 | +6.39 | +6.24 | - |
| 58 | -0.72 | +6.23 | +6.23 | +13.17 | +5.05 | +6.23 | +11.48 | - |
| 75 | -0.93 | +7.02 | +7.39 | +18.97 | +4.76 | +7.06 | +13.97 | - |
| 89 | -1.21 | +7.25 | +7.65 | +11.07 | +10.77 | +7.38 | +17.64 | - |
| 110 | -2.16 | +3.14 | +1.71 | -3.64 | +37.98 | +6.40 | +2.08 | - |
| 150 | -0.47 | -14.92 | -14.41 | -9.62 | +37.77 | +2.60 | -11.13 | - |
| 190 | -2.37 | -14.18 | -15.36 | -10.10 | +65.56 | +1.18 | +2.23 | - |
| 240 | -7.94 | -8.94 | -14.99 | -24.02 | +2.64 | +2.80 | -6.85 | NOT-COMPARABLE (baseline dropped requests (10503/10935)) |
| 300 | +42.98 | -1.45 | -5.23 | -10.97 | -2.96 | +0.97 | -12.00 | NOT-COMPARABLE (baseline dropped requests (11323/12446)) |
| 360 | -22.78 | -11.42 | -20.78 | -14.12 | -14.18 | -4.13 | -0.18 | NOT-COMPARABLE (baseline dropped requests (11958/13999)) |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 1 | 3395.1 | 3371.1 | 23.38 | 25.17 | 25.9 | 27.5 | 43.4 | 47.3 | 0.00 | 0.00 |
| 30 | 1 | 6577.3 | 6529.9 | 23.74 | 25.61 | 28.0 | 29.6 | 47.8 | 49.6 | 0.00 | 0.03 |
| 44 | 1 | 9567.3 | 9493.4 | 24.40 | 25.97 | 33.5 | 38.0 | 50.5 | 52.9 | 0.00 | 0.22 |
| 58 | 1 | 12497.4 | 12407.4 | 25.06 | 26.62 | 40.9 | 46.2 | 55.1 | 57.9 | 0.02 | 0.04 |
| 75 | 1 | 16247.5 | 16096.6 | 26.15 | 27.99 | 54.6 | 65.0 | 64.5 | 67.6 | 0.13 | 0.12 |
| 89 | 1 | 19034.2 | 18804.2 | 27.11 | 29.07 | 70.3 | 78.1 | 77.5 | 85.8 | 0.03 | 0.10 |
| 110 | 1 | 22369.6 | 21886.0 | 28.47 | 29.36 | 103.2 | 99.4 | 461.7 | 637.0 | 0.12 | 0.11 |
| 150 | 1 | 25267.5 | 25149.3 | 41.00 | 34.89 | 342.8 | 309.8 | 5155.2 | 7102.2 | 0.00 | 0.16 |
| 190 | 1 | 25235.4 | 24636.5 | 43.01 | 36.91 | 391.6 | 352.0 | 11573.7 | 19161.6 | 0.05 | 0.21 |
| 240 | 1 | 25374.6 | 23360.6 | 41.11 | 37.44 | 417.0 | 316.8 | 21064.5 | 21621.2 | 0.01 | 0.09 |
| 300 | 1 | 18138.0 | 25934.2 | 40.66 | 40.07 | 445.1 | 396.2 | 22505.5 | 21839.8 | 0.04 | 0.26 |
| 360 | 1 | 24221.7 | 18704.5 | 45.33 | 40.15 | 474.5 | 407.5 | 24988.9 | 21444.4 | 0.08 | 0.12 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.77 | -0.47 | -2.37 | 0/9 |
| TPOT | +6.40 | -14.92 | +7.85 | 2/9 |
| ITL | +6.40 | -15.36 | +7.85 | 2/9 |
| p99 ITL | +6.22 | -10.10 | +18.97 | 3/9 |
| med TTFT | +8.92 | +3.90 | +65.56 | 0/9 |
| e2el | +6.40 | +1.18 | +7.83 | 0/9 |
| p99 TPOT | +7.08 | -11.13 | +17.64 | 1/9 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/mixtral-gsm8k/mixtral-laser-comm-only-6-5-n2x4-dp8-deepep-ll-eager-results`

</details>
