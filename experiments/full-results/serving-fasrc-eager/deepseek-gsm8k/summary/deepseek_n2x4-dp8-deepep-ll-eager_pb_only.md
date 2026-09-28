# deepseek / gsm8k / n2x4-dp8-deepep-ll-eager / post-balance-only (full-results)

- generated: 2026-09-03T14:35:59+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 12 paired | 12 comparable | 0 degenerate | 12 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/12

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 12 | -0.66 | +4.23 | +4.23 | +3.40 | +4.15 | +4.23 | +4.03 | - |
| 24 | -0.55 | +4.97 | +4.97 | +5.36 | +6.56 | +4.97 | +5.49 | - |
| 36 | -0.73 | +5.88 | +5.88 | +8.20 | +6.73 | +5.89 | +6.00 | - |
| 48 | -0.92 | +6.73 | +6.73 | +15.72 | +8.50 | +6.74 | +6.86 | - |
| 63 | -0.79 | +7.04 | +6.97 | +10.88 | +7.97 | +7.05 | +8.32 | - |
| 72 | -1.30 | +7.28 | +8.03 | +12.56 | +7.51 | +7.28 | +7.44 | - |
| 85 | -1.55 | +6.53 | +7.21 | +10.60 | +10.43 | +6.60 | +4.65 | - |
| 98 | -0.62 | +4.73 | +4.85 | +6.22 | +44.50 | +5.91 | +5.95 | - |
| 115 | -0.56 | -1.21 | -1.78 | +4.45 | +27.52 | +3.26 | -1.45 | - |
| 135 | +2.51 | -0.98 | -0.61 | +7.21 | -10.53 | -5.41 | -2.80 | - |
| 160 | -0.68 | -2.18 | -11.66 | -10.01 | -2.43 | -4.97 | -12.83 | - |
| 190 | +3.07 | -11.06 | -7.34 | -1.68 | +7.52 | -4.58 | -15.86 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 2650.9 | 2633.5 | 36.02 | 37.55 | 45.7 | 47.3 | 66.0 | 68.7 | 0.00 | 0.00 |
| 24 | 1 | 4983.6 | 4956.3 | 35.88 | 37.67 | 45.1 | 47.5 | 66.9 | 71.3 | 0.07 | 0.02 |
| 36 | 1 | 7519.0 | 7464.0 | 36.16 | 38.29 | 49.0 | 53.0 | 69.5 | 74.2 | 0.00 | 0.01 |
| 48 | 1 | 9910.5 | 9819.3 | 36.25 | 38.69 | 57.1 | 66.1 | 73.7 | 79.9 | 0.00 | 0.18 |
| 63 | 1 | 12903.0 | 12800.4 | 36.71 | 39.29 | 70.5 | 78.1 | 79.3 | 85.6 | 0.16 | 0.05 |
| 72 | 1 | 14720.7 | 14529.2 | 37.03 | 39.73 | 81.3 | 91.5 | 84.8 | 91.1 | 0.03 | 0.29 |
| 85 | 1 | 17161.9 | 16896.7 | 38.14 | 40.63 | 102.2 | 113.0 | 98.4 | 108.7 | 0.13 | 0.31 |
| 98 | 1 | 19100.3 | 18982.6 | 40.09 | 41.98 | 129.9 | 138.0 | 172.6 | 249.4 | 0.21 | 0.29 |
| 115 | 1 | 19494.8 | 19385.9 | 62.46 | 61.71 | 372.1 | 388.6 | 6201.7 | 7908.3 | 0.26 | 0.07 |
| 135 | 1 | 18505.0 | 18969.9 | 69.41 | 68.73 | 451.2 | 483.7 | 19695.7 | 17622.3 | 0.52 | 0.11 |
| 160 | 1 | 20181.1 | 20044.7 | 62.15 | 60.79 | 625.5 | 562.9 | 27439.6 | 26773.3 | 0.35 | 0.21 |
| 190 | 1 | 20420.6 | 21048.0 | 63.12 | 56.14 | 718.3 | 706.2 | 33673.3 | 36205.4 | 0.17 | 0.17 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.67 | +3.07 | -1.55 | 2/12 |
| TPOT | +4.85 | -11.06 | +7.28 | 4/12 |
| ITL | +4.91 | -11.66 | +8.03 | 4/12 |
| p99 ITL | +6.71 | -10.01 | +15.72 | 2/12 |
| med TTFT | +7.51 | -10.53 | +44.50 | 2/12 |
| e2el | +5.43 | -5.41 | +7.28 | 3/12 |
| p99 TPOT | +5.07 | -15.86 | +8.32 | 4/12 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/deepseek-gsm8k/deepseek-laser-pb-only-32-22-n2x4-dp8-deepep-ll-eager-results`

</details>
