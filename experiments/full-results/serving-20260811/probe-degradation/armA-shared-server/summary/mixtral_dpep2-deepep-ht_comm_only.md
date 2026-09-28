# mixtral / gsm8k / dpep2-deepep-ht / comm-only (full-results)

- generated: 2026-09-03T14:32:31+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `dpep2-deepep-ht`
- LASER mode: `comm-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-20260811/probe-degradation/armA-shared-server`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Comm (d=5) vs baseline

- rungs: 2 paired | 2 comparable | 0 degenerate | 2 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/2

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 2 | -1.39 | +9.40 | +9.40 | -9.41 | -0.83 | +9.85 | +26.07 | - |
| 10 | +2.46 | -5.36 | -5.36 | -8.35 | -3.59 | -4.57 | -2.02 | clean-sweep |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 4 | 410.1 | 404.4 | 71.74 | 78.48 | 110.4 | 100.0 | 141.8 | 140.6 | 0.00 | 0.05 |
| 10 | 4 | 1714.7 | 1756.9 | 147.62 | 139.72 | 272.6 | 249.8 | 277.3 | 267.4 | 0.15 | 0.18 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +0.53 | +2.46 | -1.39 | 1/2 |
| TPOT | +2.02 | -5.36 | +9.40 | 1/2 |
| ITL | +2.02 | -5.36 | +9.40 | 1/2 |
| p99 ITL | -8.88 | -9.41 | -8.35 | 2/2 |
| med TTFT | -2.21 | -3.59 | -0.83 | 2/2 |
| e2el | +2.64 | -4.57 | +9.85 | 1/2 |
| p99 TPOT | +12.03 | -2.02 | +26.07 | 1/2 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-20260811/probe-degradation/armA-shared-server/mixtral-dpep2-deepep-ht-results`
- laser: `./full-results/serving-20260811/probe-degradation/armA-shared-server/mixtral-laser-comm-only-6-5-dpep2-deepep-ht-results`

</details>
