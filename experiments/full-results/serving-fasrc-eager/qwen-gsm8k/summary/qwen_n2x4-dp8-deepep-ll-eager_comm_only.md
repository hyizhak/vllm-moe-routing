# qwen / gsm8k / n2x4-dp8-deepep-ll-eager / comm-only (full-results)

- generated: 2026-09-03T14:35:40+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 11 paired | 11 comparable | 0 degenerate | 11 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/11

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | -0.37 | +7.22 | +7.22 | +5.77 | +7.47 | +7.22 | +6.69 | - |
| 12 | -0.44 | +8.74 | +8.74 | +6.51 | +7.27 | +8.73 | +9.07 | - |
| 18 | -0.51 | +9.52 | +9.52 | +11.43 | +9.71 | +9.53 | +10.39 | - |
| 24 | -0.50 | +10.15 | +10.15 | +14.14 | +8.31 | +10.14 | +13.18 | - |
| 33 | -0.64 | +10.96 | +10.96 | +37.37 | +9.06 | +10.98 | +19.45 | - |
| 44 | -0.81 | +9.01 | +9.01 | +17.29 | +9.71 | +9.04 | +12.20 | - |
| 54 | -1.79 | +9.71 | +9.58 | +13.30 | +12.23 | +9.78 | +10.74 | - |
| 63 | -0.15 | -0.23 | -0.34 | -0.92 | -2.25 | -0.27 | -1.91 | clean-sweep |
| 72 | -0.08 | -0.25 | -0.21 | -0.89 | +4.69 | +0.81 | +1.17 | - |
| 82 | +0.80 | +26.17 | +25.18 | +50.70 | -56.58 | +14.12 | +50.00 | - |
| 92 | +5.99 | -9.12 | -9.17 | -1.27 | -18.26 | -9.11 | -4.14 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1420.5 | 1415.3 | 33.45 | 35.86 | 43.4 | 46.0 | 62.5 | 67.1 | 0.00 | 0.00 |
| 12 | 1 | 2761.6 | 2749.3 | 34.40 | 37.40 | 45.1 | 48.0 | 64.7 | 69.4 | 0.00 | 0.00 |
| 18 | 1 | 4159.8 | 4138.5 | 36.49 | 39.96 | 47.9 | 53.4 | 69.2 | 75.9 | 0.05 | 0.16 |
| 24 | 1 | 5551.2 | 5523.2 | 39.24 | 43.22 | 53.2 | 60.7 | 75.6 | 81.9 | 0.08 | 0.19 |
| 33 | 1 | 7783.9 | 7734.3 | 45.01 | 49.94 | 65.0 | 89.3 | 88.7 | 96.8 | 0.04 | 0.60 |
| 44 | 1 | 10247.4 | 10164.2 | 53.00 | 57.78 | 97.5 | 114.4 | 109.3 | 119.9 | 0.10 | 0.55 |
| 54 | 1 | 12167.7 | 11950.3 | 61.70 | 67.69 | 142.6 | 161.6 | 137.5 | 154.3 | 0.10 | 0.72 |
| 63 | 1 | 14242.9 | 14222.1 | 83.11 | 82.92 | 254.3 | 251.9 | 192.1 | 187.8 | 0.11 | 0.00 |
| 72 | 1 | 15899.7 | 15887.6 | 96.96 | 96.72 | 372.0 | 368.7 | 561.8 | 588.1 | 0.12 | 0.26 |
| 82 | 1 | 16141.5 | 16270.2 | 104.50 | 131.84 | 468.1 | 705.4 | 7168.1 | 3112.5 | 0.00 | 0.98 |
| 92 | 1 | 15150.9 | 16058.9 | 167.04 | 151.81 | 929.0 | 917.2 | 12017.4 | 9822.6 | 0.09 | 0.85 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.44 | +5.99 | -1.79 | 2/11 |
| TPOT | +9.01 | -9.12 | +26.17 | 3/11 |
| ITL | +9.01 | -9.17 | +25.18 | 3/11 |
| p99 ITL | +11.43 | -1.27 | +50.70 | 3/11 |
| med TTFT | +7.47 | -56.58 | +12.23 | 3/11 |
| e2el | +9.04 | -9.11 | +14.12 | 2/11 |
| p99 TPOT | +10.39 | -4.14 | +50.00 | 2/11 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/qwen-gsm8k/qwen-laser-comm-only-32-22-n2x4-dp8-deepep-ll-eager-results`

</details>
