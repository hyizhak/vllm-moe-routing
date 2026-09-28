# mixtral / random / n2x4-dp8-pf2048-mx / comm-only (full-results)

- generated: 2026-09-03T14:34:08+00:00
- model: `mixtral` | dataset filter: `random` | parallelism: `n2x4-dp8-pf2048-mx`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260903-prefill-heavy/mixtral`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 5 paired | 5 comparable | 0 degenerate | 5 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 5/5

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 8 | -0.14 | -8.63 | -8.63 | -6.42 | -9.10 | -8.73 | -9.79 | clean-sweep |
| 11 | +0.06 | -10.34 | -10.34 | -9.72 | -9.10 | -10.34 | -9.22 | clean-sweep |
| 14 | +0.11 | -9.20 | -9.20 | -9.97 | -9.24 | -9.27 | -8.78 | clean-sweep |
| 17 | +0.06 | -9.37 | -9.37 | -10.90 | -9.82 | -9.41 | -9.21 | clean-sweep |
| 20 | -0.06 | -9.10 | -9.10 | -11.68 | -13.38 | -9.22 | -9.52 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1 | 928.6 | 927.3 | 43.79 | 40.01 | 57.8 | 54.1 | 323.7 | 294.3 | 0.00 | 0.00 |
| 11 | 1 | 1310.6 | 1311.3 | 51.00 | 45.73 | 59.6 | 53.8 | 340.0 | 309.1 | 0.05 | 0.01 |
| 14 | 1 | 1656.3 | 1658.1 | 53.86 | 48.90 | 60.6 | 54.6 | 350.6 | 318.2 | 0.02 | 0.04 |
| 17 | 1 | 2010.6 | 2011.9 | 55.48 | 50.28 | 62.0 | 55.2 | 361.4 | 325.9 | 0.05 | 0.00 |
| 20 | 1 | 2374.7 | 2373.2 | 56.24 | 51.13 | 63.7 | 56.3 | 393.2 | 340.6 | 0.04 | 0.02 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.06 | +0.11 | -0.14 | 3/5 |
| TPOT | -9.20 | -10.34 | -8.63 | 5/5 |
| ITL | -9.20 | -10.34 | -8.63 | 5/5 |
| p99 ITL | -9.97 | -11.68 | -6.42 | 5/5 |
| med TTFT | -9.24 | -13.38 | -9.10 | 5/5 |
| e2el | -9.27 | -10.34 | -8.73 | 5/5 |
| p99 TPOT | -9.22 | -9.79 | -8.78 | 5/5 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260903-prefill-heavy/mixtral/mixtral-n2x4-dp8-pf2048-mx-results`
- laser: `./full-results/serving-20260903-prefill-heavy/mixtral/mixtral-laser-comm-only-6-5-n2x4-dp8-pf2048-mx-results`

</details>
