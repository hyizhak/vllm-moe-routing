# deepseek / random / n2x4-dp8-pf2048-ds / comm-only (full-results)

- generated: 2026-09-03T14:34:03+00:00
- model: `deepseek` | dataset filter: `random` | parallelism: `n2x4-dp8-pf2048-ds`
- LASER mode: `comm-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260903-prefill-heavy/deepseek`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=22) vs baseline

- rungs: 4 paired | 4 comparable | 0 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 16 | +0.15 | +1.40 | +1.40 | +13.40 | +16.95 | +2.86 | +11.43 | - |
| 20 | +2.61 | -2.74 | -2.74 | -0.47 | -17.28 | -9.62 | -3.01 | clean-sweep |
| 24 | +2.98 | -3.01 | -3.10 | +1.18 | -9.88 | -7.40 | -2.94 | - |
| 28 | +2.74 | -2.75 | -2.72 | -10.79 | -7.27 | -6.24 | -2.76 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 1 | 1929.8 | 1932.6 | 105.46 | 106.94 | 119.6 | 135.7 | 925.7 | 1082.6 | 0.05 | 0.03 |
| 20 | 1 | 2086.3 | 2140.6 | 108.47 | 105.50 | 127.4 | 126.8 | 11061.8 | 9150.9 | 0.07 | 0.00 |
| 24 | 1 | 2091.1 | 2153.4 | 109.57 | 106.28 | 123.5 | 125.0 | 23901.2 | 21539.8 | 0.05 | 0.04 |
| 28 | 1 | 2099.6 | 2157.2 | 109.99 | 106.97 | 136.5 | 121.7 | 37373.6 | 34655.3 | 0.05 | 0.01 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +2.67 | +2.98 | +0.15 | 4/4 |
| TPOT | -2.74 | -3.01 | +1.40 | 3/4 |
| ITL | -2.73 | -3.10 | +1.40 | 3/4 |
| p99 ITL | +0.35 | -10.79 | +13.40 | 2/4 |
| med TTFT | -8.58 | -17.28 | +16.95 | 3/4 |
| e2el | -6.82 | -9.62 | +2.86 | 3/4 |
| p99 TPOT | -2.85 | -3.01 | +11.43 | 3/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260903-prefill-heavy/deepseek/deepseek-n2x4-dp8-pf2048-ds-results`
- laser: `./full-results/serving-20260903-prefill-heavy/deepseek/deepseek-laser-comm-only-32-22-n2x4-dp8-pf2048-ds-results`

</details>
