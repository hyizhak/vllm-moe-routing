# What the old-args serving runs already say, and why they are being re-run

Audit of every old-args serving sweep on disk, done before launching
`serving-4gpu-20260908-oldargs`. Numbers come from
`summarize_serving_metrics.py` over each result root; the per-root CSV/MD sit
in each root's `summaries/`.

## What "old args" is

The 2026-08-24 campaign was measured under two scheduler settings so the
operating point would not be a hidden variable (7ff337ea3):

| | `max_num_batched_tokens` | `max_num_seqs` | MoE quantum |
|---|---|---|---|
| old args | 8192 | 1024 | 512 |
| new args | 256 | 256 | 256 |

8192/1024 is not an arbitrary pair: it is exactly the H100 `OPENAI_API_SERVER`
usage-context default (`EngineArgs._set_default_args`, `device_memory >= 70
GiB`). The mixtral and qwen sweeps predate 67f93cab6, so they picked those
values up without passing a flag -- which is why `max_num_batched_tokens` is
absent from their `non-default args` line but `SchedulerConfig` still reports
8192. Once 67f93cab6 pinned the budget to 256 under `deepep_low_latency` + EP
+ dp>1, reproducing old args requires passing both flags explicitly. The
re-run does.

## The old-args runs

Three sweeps, all DP4 + EP + `deepep_low_latency`, 7 arms each (vanilla, plus
comm-only and pb-only at 3 m), `mc512_np512`, 60 s windows, 1 repeat:

| root | models | arrival grid |
|---|---|---|
| `full-results/serving-4gpu-20260824-oldargs` | deepseek, mixtral | 4-80 / 2-50 |
| `results/pb-comm-20260819-131638/4gpu` | qwen | 2-36 (gsm8k), 1-30 (humaneval) |

**Every sweep used a different arrival grid**, so the three models cannot be
compared at a common offered rate. That is the first reason for the re-run;
the unified grid is 1 2 4 6 8 12 16 20 28 36 48.

## Findings

### 1. mixtral is clean, and is the strongest result on disk

Monotone in arrival rate, ordered in m (m5 > m4 > m3 at every rate), both
datasets, no invalid steady-state window anywhere in the sweep:

| | comm-only best (m5) | pb-only best |
|---|---|---|
| mixtral-gsm8k @ ar50 | +17.0% out_tok/s, -26.4% TPOT p50 | +2.1%, -3.6% |
| mixtral-humaneval @ ar50 | +22.7% out_tok/s, -32.8% TPOT p50 | +8.0%, -8.1% |

Both gains grow with load and are ~0 below ar5, which is what a comm-time
saving should look like.

### 2. qwen is usable, with one broken arm

Gains grow with load to +21.2% out_tok/s / -13.3% TPOT (gsm8k, comm-only m16,
ar36) and +28.7% / -25.4% (humaneval, comm-only m22, ar30).

`qwen-laser-pb-only-32-22` (gsm8k) stops after ar14 -- 4 of 8 points, all four
with `steady_state_valid=False`, and the ar14 point reads -87.5% out_tok/s /
+637% TPOT. That arm is truncated and contaminated; treat it as absent.

### 3. deepseek's old-args sweep is not readable as a serving gain

The deepseek arms are **non-monotone in arrival rate by ±30% throughput and
±100% TPOT**, and it is not a measurement artifact:

`deepseek-gsm8k`, TPOT p50 vs vanilla, per arrival rate:

| arm | ar4 | ar8 | ar12 | ar20 | ar28 | ar32 | ar48 | ar80 |
|---|---|---|---|---|---|---|---|---|
| comm-only m10 | -7.6% | +110.6% | +75.7% | +46.8% | -10.2% | -11.7% | -10.7% | -9.3% |
| pb-only m16 | +109.3% | +105.0% | +75.9% | -1.8% | -1.8% | +48.8% | -4.3% | -4.8% |
| pb-only m10 | +1.9% | -4.0% | -2.9% | -2.7% | -3.4% | -1.9% | -1.9% | -3.5% |

Ruled out:

- **Not a bad steady-state window.** The slow cells mostly carry
  `steady_state_valid=True` with `steady_concurrency_drift` 0.00 at a 512
  plateau (comm-only m10 at ar12/ar20: TPOT 224/230 ms against vanilla's
  127/157).
- **Not a degraded node.** The single-request health probe is flat at
  19.4-20.6 ms across every bench in the arm, slow ones included, against a
  19.42 ms baseline -- far inside the 1.5x contamination ratio, and
  `health_contaminated=False` everywhere.
- **Not thermal drift or a cold server.** All 8 benches are one server
  lifetime in ascending-rate order (23:37 -> 00:03) and the *last*, highest
  rate is the fastest. pb-only m16 also flips slow -> fast -> slow -> fast
  within that one lifetime.

What the numbers do say is that deepseek has a **load crossover**: below
ar~20 the LASER arms are up to 2.1x slower per output token than top-k
(comm-only m10 at ar8: 174.4 ms TPOT p50 against vanilla's 82.8), and
from ar~28 up they are ~10% faster (comm-only m10: 3328 vs 3001 out_tok/s at
ar28, +10.9%). The in-flight count moves with it -- at ar8 vanilla plateaus at
186 while comm-only m10 sits at 390 -- so the arm is slower first and backs up
second, not the other way round. deepseek routes top-6 of 64 experts with
`max_candidates=32`; mixtral routes top-2 of 8 and shows no such regime, which
is consistent with a fixed per-step routing cost that only pays for itself
once the batch is large.

The old grid samples that crossover badly: 4 8 12 20 | 28 32 48 80 puts half
its points in the losing regime and never brackets the crossing. The unified
grid (1 2 4 6 8 12 16 20 | 28 36 48) has eight points at or below 20, which is
what locating it needs.

Note also that this box has **no tuned `batched=true` MoE config**: the
`batched=true` configs shipped in 77deb53d02 are all `device_name=NVIDIA_H200`
and this is 4x H100 PCIe, so the batched expert kernel of the LL decode path
runs on the fallback heuristic config here regardless of 2f3ab192a7.

## Why re-run at all

Independent of the above, three fixes landed after these sweeps and all three
touch what they measure:

- `746137ee56` -- `batched_triton_kernel`, the LL decode path's expert kernel,
  was classified `OTHER_MOE`, putting all expert GEMM outside `compute_active`.
- `9c1dfc476d` -- the nsys capture window closed at graph capture.
- `2f3ab192a7` -- `try_get_optimal_moe_config` never accepted `batched`, so no
  tuned batched config was ever loaded.

`7bbc9d024d` dropped every LL profiling suite for the first of those. The
companion profiling re-run is `full-results/profiling-ll`
(`run_oldargs_profiling.sh`), which also adds the bs512 cell that
`SchedulerConfig` rejected outright until `ec28fece2` tied the scheduler budget
and the MoE dispatch quantum to `--max-num-seqs`.

That re-run needs a newer Nsight Systems than the box ships: 2023.4.4 cannot
import the LASER replay trace at all, and its captures carry no
`CUDA_GRAPH_NODE_EVENTS` table even when asked for node granularity, which is
how kernels inside CUDA graphs get attributed under `FULL_AND_PIECEWISE`. See
`NSYS_SETUP.md`. Serving is unaffected -- it captures no traces.
