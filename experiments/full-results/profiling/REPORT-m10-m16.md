# LASER comm-only controlled A/B profiling — M ∈ {10, 16} extension

2026-08-15. Extends the 2026-08-12 sweep (`REPORT.md`) downward in candidate-pool width M for the two models whose serving gains are under study. 8 cells (2 models x 2 datasets x bs{32,256}/rank) x 2 m-values = 16 configs, DP=EP=2, DeepEP high-throughput, eager, forced-token replay, symmetric (forward + reversed recordings). **All 16 configs pass every validity gate in both directions.**

Produced by `run_profiling.py` with `MODEL_MS` overridden to `{deepseek: [10, 16], qwen: [10, 16]}` for the invocation; no script was modified. Sweep log: `sweep-m10-m16.log`.

## Baseline sharing with the 2026-08-12 sweep

The forward direction replays `recorded_tokens` (the *baseline* recording), which does not depend on m. Each new cell's primary m-dir (m10) was therefore seeded with `prompts.rank*` and `recorded_tokens.rank*` copied from the completed m22 dir of the same cell, so every m-value in a cell — new and old — replays the identical prompt set and forced-token stream and the deltas are directly comparable. The `prompts` and `record` engine stages were skipped accordingly; `replay-base` was re-run because the 2026-08-12 baseline traces had been reclaimed.

## Per-step decode wall delta (LASER - baseline, ms; mean over ranks)

| config | fwd | rev | valid (f/r) | trims (f/r) |
|---|---|---|---|---|
| deepseek-gsm8k-bs32-m10 | -7.74 | -6.52 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs32-m16 | -7.71 | -7.15 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs256-m10 | -5.22 | -5.09 | True/True | (4, 2)/(4, 2) |
| deepseek-gsm8k-bs256-m16 | -11.32 | -11.06 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs32-m10 | -6.31 | -7.05 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs32-m16 | -6.73 | -7.77 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs256-m10 | -8.15 | -9.52 | True/True | (4, 2)/(4, 2) |
| deepseek-humaneval-bs256-m16 | -17.77 | -20.71 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs32-m10 | +1.24 | +3.97 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs32-m16 | +3.11 | +0.66 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs256-m10 | -1.02 | +1.95 | True/True | (4, 2)/(4, 2) |
| qwen-gsm8k-bs256-m16 | -14.20 | -10.35 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs32-m10 | +3.09 | +4.41 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs32-m16 | +4.00 | +1.91 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs256-m10 | +2.93 | +0.50 | True/True | (4, 2)/(4, 2) |
| qwen-humaneval-bs256-m16 | -16.81 | -21.41 | True/True | (4, 3)/(4, 2) |

## M-response: forward delta-wall (ms) in context of the full sweep

New values in **bold**; m22/m26/m30 are the 2026-08-12 rows.

| cell | **m10** | **m16** | m22 | m26 | m30 |
|---|---|---|---|---|---|
| deepseek-gsm8k-bs32 | **-7.74** | **-7.71** | -6.33 | -6.42 | -6.37 |
| deepseek-gsm8k-bs256 | **-5.22** | **-11.32** | -10.61 | -10.73 | -10.37 |
| deepseek-humaneval-bs32 | **-6.31** | **-6.73** | -8.06 | -6.82 | -6.60 |
| deepseek-humaneval-bs256 | **-8.15** | **-17.77** | -21.00 | -21.29 | -21.37 |
| qwen-gsm8k-bs32 | **+1.24** | **+3.11** | +1.47 | +2.82 | +2.56 |
| qwen-gsm8k-bs256 | **-1.02** | **-14.20** | -18.76 | -19.33 | -19.40 |
| qwen-humaneval-bs32 | **+3.09** | **+4.00** | +3.86 | +0.96 | +2.34 |
| qwen-humaneval-bs256 | **+2.93** | **-16.81** | -27.89 | -30.39 | -30.82 |

## Mechanism: assignment-level remote fraction (RF) vs M

Forward direction, trims (4, 2), from the DeepEP HT sidecars. Assignment-level RF, reported as the per-step median (`rf_p50`) — the metric carried by both the 2026-08-12 and the new CSV, so the columns are comparable. Baseline RF is pinned at 0.500 by EP=2; the m-columns are the RF LASER achieves. Lower is less cross-GPU all-to-all traffic.

| cell | baseline | **m10** | **m16** | m22 | m26 | m30 |
|---|---|---|---|---|---|---|
| deepseek-gsm8k-bs32 | 0.500 | **0.415** | **0.389** | 0.388 | 0.388 | 0.388 |
| deepseek-gsm8k-bs256 | 0.500 | **0.416** | **0.390** | 0.390 | 0.389 | 0.389 |
| deepseek-humaneval-bs32 | 0.500 | **0.365** | **0.305** | 0.301 | 0.300 | 0.300 |
| deepseek-humaneval-bs256 | 0.500 | **0.370** | **0.312** | 0.308 | 0.308 | 0.308 |
| qwen-gsm8k-bs32 | 0.500 | **0.455** | **0.386** | 0.375 | 0.374 | 0.374 |
| qwen-gsm8k-bs256 | 0.500 | **0.454** | **0.385** | 0.372 | 0.372 | 0.371 |
| qwen-humaneval-bs32 | 0.498 | **0.432** | **0.314** | 0.290 | 0.288 | 0.287 |
| qwen-humaneval-bs256 | 0.500 | **0.435** | **0.327** | 0.304 | 0.303 | 0.302 |

## Findings

- **The gain has a knee in M, and M=10 is below it at large batch.** At bs256 the delta collapses to a fraction of the large-M gain (deepseek gsm8k -5.22 vs -10.6; deepseek humaneval -8.15 vs -21.0) and for qwen it inverts into a regression (gsm8k -1.02, humaneval +2.93, against -18.8 and -27.9 at m22).
- **The knee sits at a different M per model.** deepseek gsm8k is already at plateau by M=16; deepseek humaneval and both qwen datasets are still climbing at 16 (85%, 76% and 60% of their m22 gain respectively) and only saturate at 22-30.
- **RF explains it directly.** M=10 barely moves the remote fraction for qwen (0.454 vs 0.500 baseline at gsm8k bs256; 0.435 at humaneval bs256), so there is no wire-volume saving to pay for the routing work — hence the regression. M=16 reaches 0.385/0.327 and the gain reappears. A pool that cannot reach enough rank-local experts converts none of its freedom into traffic reduction.
- **At bs32 the delta is flat in M** for both models (deepseek -6.3..-8.1 across all five M; qwen a +1.0..+4.0 regression across all five). This is consistent with the small-batch delta being host-side routing cost rather than wire volume, which is why the candidate-pool width barely matters there. Note the RF column still improves with M at bs32 — the traffic reduction happens, it just does not show up in step wall at that batch.
- **I_agg is essentially unchanged by M** (see the CSV): this is the comm/locality variant, so it trades locality, not load.

## Notes

- `qwen-humaneval-bs256-m16` needed forward tail trim 3: rank1 diverged by one token at raw step 256 of 259 (drain edge), the same signature `mixtral-humaneval-bs256-m4` hit in the 2026-08-12 sweep. Re-analysed from the retained traces at trims (4, 3): all gates pass, delta-wall -16.81 ms (was -16.84 ms at (4, 2) with the dirty gate). Everything else ran at trims (4, 2).
- Companion data: `iagg_rf_assignment_m10_m16.csv` (new configs; the 2026-08-12 `iagg_rf_assignment.csv` is left untouched). Per-config figures under `<config>/figures/`, per-stage logs in each config dir.
- Raw traces reclaimed and sidecars gzipped per the harness disk lifecycle; all analysis outputs retained.
