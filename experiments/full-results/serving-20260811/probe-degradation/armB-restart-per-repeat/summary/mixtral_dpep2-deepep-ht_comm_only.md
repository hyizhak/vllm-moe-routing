# mixtral / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:32:37+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/probe-degradation/armB-restart-per-repeat`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 2/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | +0.03 | -0.88 | -0.88 | -8.40 | -5.41 | -0.72 | -3.67 | clean-sweep |
| 10 | +6.95 | -13.56 | -13.56 | -20.73 | -7.54 | -13.48 | -12.08 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 399.0 | 399.2 | 74.22 | 73.57 | 114.9 | 105.3 | 143.5 | 135.7 | 0.00 | 0.00 |
| 10 | 4 | 1673.7 | 1790.1 | 158.10 | 136.67 | 323.1 | 256.2 | 285.1 | 263.6 | 0.52 | 0.27 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +3.49 | +6.95 | +0.03 | 2/2 |
| TPOT | -7.22 | -13.56 | -0.88 | 2/2 |
| ITL | -7.22 | -13.56 | -0.88 | 2/2 |
| p99 ITL | -14.56 | -20.73 | -8.40 | 2/2 |
| med TTFT | -6.47 | -7.54 | -5.41 | 2/2 |
| e2el | -7.10 | -13.48 | -0.72 | 2/2 |
| p99 TPOT | -7.87 | -12.08 | -3.67 | 2/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/probe-degradation/armB-restart-per-repeat/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/probe-degradation/armB-restart-per-repeat/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
