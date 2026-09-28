# mixtral / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:37:32+00:00
- model: `mixtral` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=6 | m values: 5
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=5) vs baseline

- rungs: 3 paired | 3 comparable | 0 degenerate | 3 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/3

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -1.83 | +2.74 | +2.65 | +1.16 | -15.08 | +1.92 | +1.94 | - |
| 1024 | +6.80 | -6.38 | +4.46 | +4.10 | -12.55 | -7.04 | +0.99 | - |
| 2048 | +11.16 | -29.76 | -30.46 | -16.60 | +57.65 | -11.62 | -12.95 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 20373.2 | 20001.4 | 23.29 | 23.93 | 50.7 | 51.3 | 375.6 | 319.0 | 0.00 | 0.00 |
| 1024 | 1 | 25483.8 | 27216.9 | 34.40 | 32.20 | 138.2 | 143.8 | 1396.1 | 1220.9 | 0.00 | 0.00 |
| 2048 | 1 | 21787.5 | 24219.5 | 67.11 | 47.14 | 382.0 | 318.5 | 3669.5 | 5784.9 | 0.01 | 0.00 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +6.80 | +11.16 | -1.83 | 2/3 |
| TPOT | -6.38 | -29.76 | +2.74 | 2/3 |
| ITL | +2.65 | -30.46 | +4.46 | 1/3 |
| p99 ITL | +1.16 | -16.60 | +4.10 | 1/3 |
| med TTFT | -12.55 | -15.08 | +57.65 | 2/3 |
| e2el | -7.04 | -11.62 | +1.92 | 2/3 |
| p99 TPOT | +0.99 | -12.95 | +1.94 | 1/3 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k/mixtral-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/mixtral-gsm8k/mixtral-laser-pb-only-6-5-n2x4-dp8-deepep-ll-around-knee-results`

</details>
