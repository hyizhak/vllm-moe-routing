# qwen / gsm8k / n2x4-dp8-deepep-ll-around-knee / post-balance-only (full-results)

- generated: 2026-09-03T14:33:36+00:00
- model: `qwen` | dataset filter: `gsm8k` | parallelism: `n2x4-dp8-deepep-ll-around-knee`
- LASER mode: `post-balance-only` | max_candidates C=32 | m values: 22
- baseline kind: `vanilla` | paired on: `arrival_rate`
- results root: `./full-results/serving-fasrc-bsz512/qwen-gsm8k`
- repo HEAD: `7720aa88a`

Metrics are the benchmark's DEFAULT whole-duration ones (`output_throughput`, `mean_tpot_ms`, `mean_itl_ms`, `p99_itl_ms`, `median_ttft_ms`, `mean_e2el_ms`, `p99_tpot_ms`) -- not their `steady_*` counterparts, and no gating on `steady_state_valid` or drift. Rungs are gated by `comparable()` and flagged by `degenerate()`; both definitions match `~/analysis/decompose.py`.

## LASER-Load (d=22) vs baseline

- rungs: 8 paired | 8 comparable | 0 degenerate | 8 counted in the aggregate
- clean sweeps (throughput not worse within 0.5% and all 6 latency metrics better): 0/8

### Deltas (laser - baseline, %)

| ar | tput | TPOT | ITL | p99 ITL | med TTFT | e2el | p99 TPOT | flags |
|---|---|---|---|---|---|---|---|---|
| 6 | -0.83 | +5.60 | +5.60 | +1.54 | +1.09 | +5.56 | +5.86 | - |
| 12 | -0.44 | +0.93 | +0.93 | -2.92 | -0.34 | +0.92 | +2.31 | - |
| 18 | -0.19 | +0.27 | +0.27 | +1.62 | -0.64 | +0.27 | +0.12 | - |
| 24 | -0.30 | +0.27 | +0.27 | +1.94 | +1.07 | +0.28 | -0.45 | - |
| 33 | +0.25 | -0.38 | -0.38 | -4.07 | +0.19 | -0.38 | -0.22 | - |
| 44 | -0.20 | +0.12 | +0.12 | +3.20 | +2.44 | +0.15 | +0.45 | - |
| 54 | +0.35 | -0.04 | -0.04 | +2.75 | +8.65 | +0.03 | +0.33 | - |
| 63 | +0.46 | -0.41 | -0.41 | +0.64 | +4.52 | -0.08 | +0.66 | - |

### Absolute

b = baseline, l = laser. Probe = idle-probe routing overhead, ms/token.

| ar | n | tput b | tput l | TPOT b | TPOT l | p99 ITL b | p99 ITL l | medTTFT b | medTTFT l | probe b | probe l |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1 | 1421.2 | 1409.4 | 52.61 | 55.55 | 119.6 | 121.5 | 144.4 | 146.0 | 0.28 | 0.00 |
| 12 | 1 | 2676.6 | 2664.9 | 106.09 | 107.07 | 167.7 | 162.8 | 204.9 | 204.2 | 0.15 | 0.00 |
| 18 | 1 | 3903.7 | 3896.3 | 132.25 | 132.61 | 190.0 | 193.0 | 242.1 | 240.6 | 0.18 | 0.02 |
| 24 | 1 | 5082.0 | 5066.5 | 150.02 | 150.43 | 242.5 | 247.2 | 276.4 | 279.4 | 0.35 | 0.00 |
| 33 | 1 | 6978.6 | 6995.7 | 170.98 | 170.33 | 344.7 | 330.7 | 314.8 | 315.4 | 0.51 | 0.06 |
| 44 | 1 | 9126.9 | 9108.2 | 186.95 | 187.18 | 470.1 | 485.1 | 368.5 | 377.5 | 0.71 | 0.28 |
| 54 | 2 | 10929.7 | 10968.3 | 189.70 | 189.63 | 540.9 | 555.8 | 514.7 | 559.2 | 0.46 | 0.21 |
| 63 | 1 | 12134.9 | 12190.6 | 192.25 | 191.47 | 626.7 | 630.7 | 2708.1 | 2830.6 | 0.63 | 0.44 |

### Aggregate over comparable, non-degenerate rungs

| metric | median | best | worst | rungs better |
|---|---|---|---|---|
| tput | -0.20 | +0.46 | -0.83 | 3/8 |
| TPOT | +0.20 | -0.41 | +5.60 | 3/8 |
| ITL | +0.20 | -0.41 | +5.60 | 3/8 |
| p99 ITL | +1.58 | -4.07 | +3.20 | 2/8 |
| med TTFT | +1.08 | -0.64 | +8.65 | 2/8 |
| e2el | +0.21 | -0.38 | +5.56 | 2/8 |
| p99 TPOT | +0.39 | -0.45 | +5.86 | 2/8 |

<details><summary>Source directories</summary>

- baseline: `./full-results/serving-fasrc-bsz512/qwen-gsm8k/qwen-n2x4-dp8-deepep-ll-around-knee-results`
- laser: `./full-results/serving-fasrc-bsz512/qwen-gsm8k/qwen-laser-pb-only-32-22-n2x4-dp8-deepep-ll-around-knee-results`

</details>
