# deepseek / gsm8k / n2x4-dp8-deepep-ll-eager / comm-only (full-results)

- generated: 2026-09-03T14:35:53+00:00
- model: `deepseek` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-eager`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-eager/deepseek-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 12 paired | 12 comparable | 0 degenerate | 12 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/12

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 12 | -0.35 | +2.43 | +2.43 | +2.57 | +3.55 | +2.44 | +3.06 | - |
| 24 | -0.25 | +2.86 | +2.86 | +5.31 | +3.67 | +2.86 | +4.33 | - |
| 36 | -0.41 | +4.01 | +4.01 | +5.79 | +4.36 | +4.01 | +4.02 | - |
| 48 | -0.57 | +4.59 | +4.59 | +6.78 | +4.49 | +4.58 | +4.34 | - |
| 63 | -0.65 | +4.72 | +4.65 | +1.39 | +4.59 | +4.71 | +5.48 | - |
| 72 | -1.08 | +5.79 | +5.89 | +5.76 | +5.53 | +5.78 | +5.64 | - |
| 85 | -0.64 | +5.22 | +4.30 | +4.07 | +7.52 | +5.27 | +3.72 | - |
| 98 | +1.54 | +7.17 | +7.06 | +7.76 | +38.08 | +7.41 | +16.63 | - |
| 115 | -2.83 | +2.85 | +1.80 | +4.91 | +56.16 | +9.11 | +2.31 | - |
| 135 | -0.51 | +4.59 | +4.81 | +11.14 | -11.11 | -1.52 | +4.59 | - |
| 160 | +1.23 | -5.25 | -11.47 | -29.96 | -19.36 | -17.08 | -12.75 | clean-sweep |
| 190 | +8.51 | -15.16 | -14.49 | -14.83 | +8.24 | -12.01 | -23.31 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 1 | 2650.9 | 2641.7 | 36.02 | 36.90 | 45.7 | 46.9 | 66.0 | 68.3 | 0.00 | 0.00 |
| 24 | 1 | 4983.6 | 4971.4 | 35.88 | 36.91 | 45.1 | 47.5 | 66.9 | 69.3 | 0.07 | 0.34 |
| 36 | 1 | 7519.0 | 7487.8 | 36.16 | 37.61 | 49.0 | 51.8 | 69.5 | 72.6 | 0.00 | 0.32 |
| 48 | 1 | 9910.5 | 9854.0 | 36.25 | 37.91 | 57.1 | 61.0 | 73.7 | 77.0 | 0.00 | 0.27 |
| 63 | 1 | 12903.0 | 12819.5 | 36.71 | 38.44 | 70.5 | 71.4 | 79.3 | 82.9 | 0.16 | 0.47 |
| 72 | 1 | 14720.7 | 14562.0 | 37.03 | 39.18 | 81.3 | 85.9 | 84.8 | 89.5 | 0.03 | 0.71 |
| 85 | 1 | 17161.9 | 17051.5 | 38.14 | 40.13 | 102.2 | 106.4 | 98.4 | 105.8 | 0.13 | 0.34 |
| 98 | 1 | 19100.3 | 19393.8 | 40.09 | 42.96 | 129.9 | 140.0 | 172.6 | 238.4 | 0.21 | 0.70 |
| 115 | 1 | 19494.8 | 18942.3 | 62.46 | 64.25 | 372.1 | 390.3 | 6201.7 | 9684.6 | 0.26 | 0.11 |
| 135 | 1 | 18505.0 | 18410.0 | 69.41 | 72.60 | 451.2 | 501.5 | 19695.7 | 17507.6 | 0.52 | 0.18 |
| 160 | 1 | 20181.1 | 20428.3 | 62.15 | 58.88 | 625.5 | 438.1 | 27439.6 | 22126.7 | 0.35 | 0.00 |
| 190 | 1 | 20420.6 | 22158.0 | 63.12 | 53.55 | 718.3 | 611.7 | 33673.3 | 36449.4 | 0.17 | 0.50 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.46 | +8.51 | -2.83 | 3/12 |
| TPOT | +4.30 | -15.16 | +7.17 | 2/12 |
| ITL | +4.15 | -14.49 | +7.06 | 2/12 |
| p99 ITL | +5.11 | -29.96 | +11.14 | 2/12 |
| med TTFT | +4.54 | -19.36 | +56.16 | 2/12 |
| e2el | +4.30 | -17.08 | +9.11 | 3/12 |
| p99 TPOT | +4.17 | -23.31 | +16.63 | 2/12 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-eager/deepseek-gsm8k/deepseek-n2x4-dp8-deepep-ll-eager-results`
- laser: `./full-results/serving-fasrc-eager/deepseek-gsm8k/deepseek-laser-comm-only-32-22-n2x4-dp8-deepep-ll-eager-results`

</details>
