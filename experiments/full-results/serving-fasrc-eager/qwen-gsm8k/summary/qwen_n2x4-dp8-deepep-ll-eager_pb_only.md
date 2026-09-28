# qwen / gsm8k / n2x4-dp8-deepep-ll-eager / post-balance-only (full-results)

- generated: 2026-09-03T14:35:48+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 11 paired | 11 comparable | 0 degenerate | 11 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/11

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | -0.60 | +14.29 | +14.29 | +16.10 | +15.07 | +14.30 | +14.26 | - |
| 12 | -0.80 | +19.58 | +19.58 | +17.36 | +19.34 | +19.58 | +21.09 | - |
| 18 | -0.98 | +21.88 | +21.88 | +21.83 | +20.00 | +21.86 | +22.79 | - |
| 24 | -3.45 | +22.16 | +22.16 | +32.22 | +22.59 | +30.50 | +26.94 | - |
| 33 | -1.36 | +20.08 | +20.08 | +53.17 | +17.28 | +20.09 | +24.92 | - |
| 44 | -1.41 | +14.47 | +14.42 | +22.25 | +14.16 | +14.49 | +19.44 | - |
| 54 | -2.13 | +9.69 | +9.88 | +13.29 | +11.14 | +9.75 | +9.68 | - |
| 63 | -0.13 | -3.05 | -3.20 | -9.90 | -6.38 | -3.13 | -7.64 | clean-sweep |
| 72 | +0.32 | -7.30 | -7.33 | -12.18 | +19.87 | -6.10 | -9.66 | - |
| 82 | -1.33 | -3.32 | -3.12 | +14.89 | +29.22 | +4.99 | +1.77 | - |
| 92 | +5.34 | -40.14 | -39.75 | -36.92 | +60.41 | -21.49 | -46.29 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1420.5 | 1411.9 | 33.45 | 38.23 | 43.4 | 50.4 | 62.5 | 71.9 | 0.00 | 0.09 |
| 12 | 1 | 2761.6 | 2739.6 | 34.40 | 41.13 | 45.1 | 52.9 | 64.7 | 77.3 | 0.00 | 0.24 |
| 18 | 1 | 4159.8 | 4119.0 | 36.49 | 44.47 | 47.9 | 58.4 | 69.2 | 83.0 | 0.05 | 0.20 |
| 24 | 1 | 5551.2 | 5359.8 | 39.24 | 47.93 | 53.2 | 70.4 | 75.6 | 92.7 | 0.08 | 0.27 |
| 33 | 1 | 7783.9 | 7678.1 | 45.01 | 54.05 | 65.0 | 99.6 | 88.7 | 104.1 | 0.04 | 0.23 |
| 44 | 1 | 10247.4 | 10102.7 | 53.00 | 60.67 | 97.5 | 119.2 | 109.3 | 124.8 | 0.10 | 0.26 |
| 54 | 1 | 12167.7 | 11908.9 | 61.70 | 67.68 | 142.6 | 161.5 | 137.5 | 152.8 | 0.10 | 0.23 |
| 63 | 1 | 14242.9 | 14224.7 | 83.11 | 80.57 | 254.3 | 229.1 | 192.1 | 179.8 | 0.11 | 0.42 |
| 72 | 1 | 15899.7 | 15949.9 | 96.96 | 89.88 | 372.0 | 326.7 | 561.8 | 673.4 | 0.12 | 0.74 |
| 82 | 1 | 16141.5 | 15927.0 | 104.50 | 101.03 | 468.1 | 537.8 | 7168.1 | 9262.3 | 0.00 | 0.55 |
| 92 | 1 | 15150.9 | 15960.4 | 167.04 | 99.99 | 929.0 | 586.1 | 12017.4 | 19277.6 | 0.09 | 0.88 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.98 | +5.34 | -3.45 | 2/11 |
| TPOT | +14.29 | -40.14 | +22.16 | 4/11 |
| ITL | +14.29 | -39.75 | +22.16 | 4/11 |
| p99 ITL | +16.10 | -36.92 | +53.17 | 3/11 |
| med TTFT | +19.34 | -6.38 | +60.41 | 1/11 |
| e2el | +14.30 | -21.49 | +30.50 | 3/11 |
| p99 TPOT | +14.26 | -46.29 | +26.94 | 3/11 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/qwen-gsm8k/qwen-laser-pb-only-32-22-n2x4-dp8-deepep-ll-eager-results`

</details>
