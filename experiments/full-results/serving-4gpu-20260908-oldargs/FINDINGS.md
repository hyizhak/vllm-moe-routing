# Old-args serving campaign, 2026-09-15

Scope: gsm8k only, 3 models, DP4 + EP, `deepep_low_latency`, old args
(`max_num_batched_tokens 8192`, `max_num_seqs 1024`, MoE quantum 512),
`t_fix 0.3` and `epsilon_high 1` for every model, arrival rates
1 2 4 6 8 12 16 20 28 36 48, one repeat, 7 arms per model (vanilla + comm-only
and post-balance-only at three m each), `max_concurrency 512`.

Companion profiling: `~/DATA/profiling-ll` (same operating point, largest m
only). Read `profiling-ll/READING_CAVEAT.md` before quoting profiling deltas.

## How to read these numbers

**Below the knee, throughput is client-limited and its delta is not a
capacity measurement.** At ar 4 the vanilla and comm/m22 arms both served
their offered load -- 225 vs 224 requests, 57600 vs 57344 output tokens -- and
the reported -5.7% tok/s is just the longer wall clock (70 s vs 66 s) over the
same work. Use TPOT/TTFT below the knee and throughput at or above it.

The knee for deepseek gsm8k is where the 512-concurrency cap binds:
`steady_concurrency_plateau` reaches 512 at ar 16 and stays there.

## deepseek gsm8k

TPOT p50 vs the vanilla arm (lower is better) -- the meaningful metric below
the knee:

| ar | base TPOT | comm/m10 | comm/m16 | comm/m22 | pb/m10 | pb/m16 | pb/m22 |
|---|---|---|---|---|---|---|---|
| 1 | 23.8 | -2.2% | -2.3% | -2.4% | -1.8% | -2.0% | -1.5% |
| 4 | 44.5 | +106.9% | +103.3% | +105.2% | +102.8% | +109.4% | +107.9% |
| 8 | 80.7 | +112.3% | +110.4% | +112.8% | +118.5% | +113.5% | +115.9% |
| 12 | 126.5 | +72.9% | +74.4% | +75.0% | +72.6% | +76.2% | +70.0% |
| 16 | 152.3 | +44.2% | +44.6% | +44.6% | +42.9% | +46.6% | **-1.7%** |
| 20 | 156.4 | +46.6% | +44.8% | **-15.7%** | -1.9% | +5.8% | **-1.7%** |
| 28 | 155.4 | +48.1% | +49.2% | **-14.2%** | -0.2% | +5.8% | -0.2% |
| 36 | 151.7 | +43.9% | +49.7% | **-13.4%** | -2.1% | +7.3% | -0.1% |
| 48 | 149.4 | +46.8% | +43.7% | **-8.3%** | -2.8% | +3.5% | -1.2% |

Throughput at and above the knee (tok/s vs vanilla):

| ar | base tok/s | comm/m22 | pb/m10 | pb/m22 |
|---|---|---|---|---|
| 16 | 2600 | -27.7% | -26.8% | +1.1% |
| 20 | 2802 | **+14.8%** | +0.8% | +0.4% |
| 28 | 3009 | **+16.4%** | +1.6% | +1.1% |
| 36 | 3224 | **+13.5%** | +1.9% | +0.5% |
| 48 | 3235 | **+8.1%** | +2.0% | +1.2% |

### comm-only needs the widest pool, and only pays above the knee

comm/m22 crosses over between ar 16 and ar 20 and then holds +8 to +16%
throughput with TPOT down 8-16%. comm/m10 and comm/m16 never cross: they lose
27-32% throughput and run +44 to +49% TPOT at every rate from 12 up. The
profiling run's "comm needs m >= 16" becomes, for serving on this workload,
"m = 22" -- m16 is not enough.

This is why the m sweep is worth its cost in the serving phase even though
profiling runs largest-m only: measuring m22 alone would have produced the
+16% headline and hidden that the other two settings are catastrophic.

### post-balance-only is roughly neutral

pb/m10 and pb/m22 land within +-2% of vanilla on both metrics above the knee,
and pb/m22 is the only arm that is already neutral at ar 16. pb/m16 is
consistently the worst of the three (-5% throughput, +4 to +7% TPOT), which
matches no profiling prediction and is worth one confirming repeat before it
is quoted.

## mixtral gsm8k, comm-only -- the cleanest result in the campaign

Monotone in m, gains growing with load, no sub-knee penalty, and no
catastrophic setting:

| ar | base tok/s | base TPOT | m3 tok/s | m4 tok/s | m5 tok/s | m3 TPOT | m4 TPOT | m5 TPOT |
|---|---|---|---|---|---|---|---|---|
| 4 | 847 | 42.3 | -0.6% | -0.7% | -0.3% | +2.4% | -1.2% | -2.4% |
| 8 | 1723 | 55.8 | -0.7% | +0.1% | +0.1% | +1.4% | -5.7% | **-8.3%** |
| 12 | 2534 | 74.4 | -0.0% | +0.9% | +1.0% | -3.4% | -12.2% | **-14.8%** |
| 16 | 3207 | 94.6 | +0.7% | +2.0% | +2.5% | -5.2% | -13.5% | **-16.9%** |
| 20 | 3707 | 108.2 | +2.0% | +4.4% | +4.7% | -3.3% | -9.6% | -12.8% |
| 28 | 4140 | 112.6 | -0.1% | +5.1% | **+7.4%** | -3.0% | -8.2% | -10.7% |
| 36 | 4391 | 108.5 | +1.5% | +7.0% | **+9.1%** | -0.1% | -6.0% | -8.0% |
| 48 | 4451 | 107.3 | +3.0% | +7.4% | **+8.6%** | -3.7% | -7.9% | -8.9% |

m5 > m4 > m3 at nearly every rate, so the widest pool wins here too -- but
unlike deepseek the narrow settings are merely neutral rather than
catastrophic (m3 stays within +-3%). mixtral also reaches a far higher
absolute throughput than deepseek (4451 vs 3235 tok/s at ar 48) and never
saturates the 512 cap in the way deepseek does at ar 16.

Note the m5 TPOT gain peaks at ar 16 (-16.9%) and then shrinks to -8.9% by
ar 48, while the throughput gain keeps growing to +9.1%. Past the knee the
server trades latency back for throughput, so the two metrics peak at
different points on the curve.

## The sub-knee TPOT penalty is deepseek-only, and it is the shared-expert stream

deepseek's LASER arms run +103% to +119% TPOT at ar 4-8. mixtral's do not --
they *improve* TPOT there (comm/m5: -2.4% at ar 4, -8.3% at ar 8). The
difference is shared experts:

| model | shared experts | LASER disables the stream | sub-knee TPOT |
|---|---|---|---|
| deepseek-moe-16b | 2 (of 64 routed, top-6) | yes, every MoE layer | **+105%** |
| Mixtral-8x7B | none | logged, but a no-op | **-2 to -8%** |

`fused_moe/layer.py:424` forces `disable_shared_experts_stream` whenever
`uses_laser_routing` is set, so on deepseek every one of the 28 MoE layers
loses shared-expert / routed-expert stream overlap. At low occupancy the
shared-expert GEMM is a large fraction of a short step and the lost overlap
dominates; at saturation it is amortised, which is exactly where the penalty
disappears. mixtral has no shared experts, so the same code path costs
nothing.

This also explains the two facts that ruled out a routing-cost explanation:
the penalty is ~25x larger than LASER's measured 1.3-1.9 ms/step of routing
work, and it is identical for comm-only and post-balance-only even though
comm's routing work is about twice pb's. `uses_laser_routing` is mode-blind,
so both modes lose the same overlap.

**Careful with the log line.** `logger.info_once` fires once per distinct
message, so deepseek's vanilla arm logging "Disabling MoE shared_experts cuda
stream for this layer" means *some* layer disabled it, not all of them, while
LASER's "for LASER routing" applies to every layer. Comparing the two log
lines alone is not evidence; the cross-model comparison is.

Prediction, testable by the qwen sweep: qwen3-30B-A3B has no shared experts
either (`n_shared_experts` unset, 128 experts, top-8), so it should behave
like mixtral and show no sub-knee TPOT penalty.

**This is a fixable implementation cost, not a property of the routing.** If
LASER's router can run without taking the shared-expert stream away -- the
gate is a blanket `or uses_laser_routing`, not a measured incompatibility --
deepseek's sub-knee regression should largely disappear and its crossover
should move down from ar 20. Worth confirming before LASER is described as
saturation-only on shared-expert models.

## This resolves the old campaign's bimodality

`full-results/serving-4gpu-20260824-oldargs` showed deepseek arms swinging
between -30% and +15% with no clear pattern (see that campaign's
`OLDARGS_AUDIT.md`). Its grid -- 4 8 12 20 28 32 48 80 -- put a single point
near the crossover and half the points in the client-limited regime, so the
curve read as unstable rather than monotone-with-a-knee. The 1..48 grid has
eight points at or below 20 and resolves it.
