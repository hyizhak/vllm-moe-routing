# qwen / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:37:11+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `max_concurrency`
- results root: `./full-results/serving-fasrc-closedloop/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 4 paired | 4 comparable | 0 degenerate | 4 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 1/4

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 512 | -4.96 | +5.76 | +5.76 | -5.69 | +0.59 | +5.24 | +5.29 | - |
| 1024 | +63.05 | -39.93 | -39.96 | -24.92 | -19.80 | -38.75 | -45.91 | clean-sweep |
| 2048 | +7.67 | -9.18 | -8.90 | -2.91 | +56.36 | -7.06 | -2.67 | - |
| 4096 | +16.51 | -36.12 | -31.15 | +6.63 | +58.93 | -11.57 | -16.25 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 1 | 9862.1 | 9373.4 | 49.47 | 52.32 | 151.0 | 142.4 | 384.1 | 386.4 | 0.28 | 0.30 |
| 1024 | 1 | 8638.3 | 14084.9 | 112.71 | 67.70 | 217.3 | 163.1 | 778.7 | 624.5 | 0.57 | 0.24 |
| 2048 | 1 | 11927.1 | 12841.8 | 156.82 | 142.43 | 422.6 | 410.4 | 1842.8 | 2881.5 | 0.52 | 0.00 |
| 4096 | 1 | 14004.2 | 16316.9 | 195.43 | 124.83 | 782.6 | 834.5 | 20162.3 | 32044.6 | 0.42 | 0.61 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | +12.09 | +63.05 | -4.96 | 3/4 |
| TPOT | -22.65 | -39.93 | +5.76 | 3/4 |
| ITL | -20.02 | -39.96 | +5.76 | 3/4 |
| p99 ITL | -4.30 | -24.92 | +6.63 | 3/4 |
| med TTFT | +28.48 | -19.80 | +58.93 | 1/4 |
| e2el | -9.32 | -38.75 | +5.24 | 3/4 |
| p99 TPOT | -9.46 | -45.91 | +5.29 | 3/4 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-closedloop/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-closedloop/qwen-gsm8k/qwen-laser-pb-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
