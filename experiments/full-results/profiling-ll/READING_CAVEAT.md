# How to read these results

Three things bite when reading `dwall` and the per-step CSVs. Found while the
sweep was running, on the first nine cells of `deepseek-gsm8k`.

## 1. Use the REVERSED direction. The forward baseline is stale.

`run_profiling.py` measures `replay_base` **once per workload** and shares it
into every variant/m directory ("the baseline recording and profiled baseline
replay depend on neither LASER variant nor m"). The reversed direction instead
measures `replay_base_r` and `replay_laser_r` per cell, minutes apart.

This box is shared, and co-tenant traffic moves absolute timings by ~10% --
it moves both arms together, so it cancels in a contemporaneous pair and does
not in a stale one. `laser-load/...-bpr512`, decode-step means, 4 ranks:

| pair | arm A | arm B | delta | gap |
|---|---|---|---|---|
| m10 fwd | 237.32 (22:34) | 235.81 (22:50) | -1.51 | 16 min |
| m22 fwd | 237.32 (22:34) | 210.41 (01:23) | **-26.9** | 2h49 |
| m22 rev | 213.30 (01:49) | 210.20 (02:04) | -3.10 | 15 min |

From ~00:48 the machine runs ~10% faster: **top-k itself** measures 213 where
it previously measured 237 (m16 rev A, m22 rev A). m22's reported
`dwall=-27.17ms` is entirely that drift against a 3-hour-old baseline; its
true delta is the reversed -3.10 ms, consistent with m10 and m16 reversed.

So for every cell except the one that measured the baseline, **the forward
delta is only as good as the machine's stability since then**, and there is no
flag for it. The reversed delta is contemporaneous by construction. Prefer it.

## 2. The reversed baseline is neutral -- verified, not assumed

`REPLAY_TOKENS` gives the reversed stages the **laser**-recorded token
sequence, so reversed arm A is top-k replaying tokens top-k would not have
produced. Whether that matters is measurable, and it turns out not to:

    load bs512 m10:  fwd A (top-k on baseline tok) 237.32
                     rev A (top-k on laser tok)    237.31
    load bs256 m10:  fwd A 119.15    rev A 118.84

Top-k performs the same on either sequence, so **for the load variant the
reversed baseline is neutral** -- accuracy-bounded post-balancing barely
perturbs what the model emits. Its reversed deltas are the measurement:

| arm | bs256 rev | bs512 rev |
|---|---|---|
| load/m10 | -1.05% | -0.60% |
| load/m16 | -0.86% | -1.48% |
| load/m22 | -0.82% | -1.45% |

driven by combine (-4.4% to -5.0% at bs256) with dispatch flat to within
0.25%, against a fixed +0.8-0.9 ms of added routing work per step.

The same check now also passes for the **comm** variant, at bs512:

    comm bs512 m10:  fwd A (top-k on baseline tok) 237.32
                     rev A (top-k on laser tok)    236.27    (0.44% apart)

so its reversed baseline is neutral too, and its reversed deltas are
measurements rather than upper bounds:

| arm | bs256 rev | bs512 rev |
|---|---|---|
| comm/m10 | -8.17% | **-8.68%** |
| comm/m16 | -10.81% | |
| comm/m22 | -11.08% | |

comm is by a wide margin the stronger variant. The bs256 *forward* numbers
that made it look like a wash (-0.45%, -0.80%, +2.54%) are stale-baseline
artifacts, not measurements.

comm's two components also trade off with m. At bs256/m10 it helped
dispatch only (-7.7%) and *hurt* combine (+3.9%); at bs512/m10 it takes
-14.96% off dispatch **and** -14.01% off combine, for -14.36% of total comm
time, at a cost of +1.27 ms of routing work (higher than load's +0.85 ms, as
locality scoring should be). Both variants improve slightly from bs256 to
bs512 at m >= 16; see the batch-trend section below for why the m10 cells
look otherwise.

Machine speed oscillates rather than drifting once -- top-k measures 237
(22:34), 213 (00:48-02:04), 236 (03:00) -- so a stale baseline can err in
either direction, and only contemporaneous pairs are readable.

## 3. Two kinds of `valid=False`, and only one matters

`M-DONE ... valid=` does not say why. Classify from the cell's `paired.json`:

**Benign** -- only `non_moe_delta_within_noise` fails, marginally. Its
threshold is a fixed 0.2 ms, but LASER's router glue lands partly in generic
elementwise kernels counted as non-MoE (the gate's own detail says
"informational: generic elementwise may carry router glue") and that glue
scales with batch while the threshold does not. `laser-load/...-bpr512-m10`
fails at 0.2329 ms with nothing else failing, and its two baselines agree to
0.01 ms. Expect bs512 cells to trip this systematically.

**Genuine** -- `per_step_tokens_identical` or
`non_moe_kernel_signature_identical` report mismatches: the step pairing is
corrupted and that direction is unusable. `laser-comm/...-bpr256-m16` forward
is the example (5 token mismatches per rank pair, 93 kernel-signature
mismatches on rankpair1, LASER replay one decode step short at 2129 vs 2130).

## The batch trend is m-dependent, not a property of the variant

Reversed-direction step deltas, deepseek-gsm8k:

| arm | bs256 | bs512 |
|---|---|---|
| load/m10 | -1.05% | -0.60% |
| load/m16 | -0.86% | **-1.48%** |
| load/m22 | -0.82% | **-1.45%** |
| comm/m10 | -8.17% | -8.68% |
| comm/m16 | -10.81% | -11.61% (fwd) |
| comm/m22 | -11.08% | -11.86% |

Only load/m10 degrades from bs256 to bs512; load/m16 and load/m22 nearly
double, and every comm setting improves slightly. So m10 is simply a poor
setting at bs512 rather than evidence that post-balancing scales badly. An
earlier version of this file generalised the m10 result to the variant --
that was wrong.

What is fixed per step is the added routing work: other_moe goes 0.46 -> 1.26
ms at bs256 and 0.49 -> 1.31 ms at bs512 for load, and up to 1.77 ms for comm.
Because it does not grow with the batch, it costs relatively less at bs512,
which is part of why m16/m22 improve there.

## The load variant has a break-even, and humaneval is below it

`load/m10` bs256, reversed direction, both datasets:

| | step | comm | dispatch | combine | compute | other_moe |
|---|---|---|---|---|---|---|
| gsm8k top-k | 118.84 | 71.47 | 25.66 | 45.81 | 40.79 | 0.46 |
| gsm8k load | 117.60 | 69.43 | 25.68 | 43.75 | 40.79 | 1.26 |
| gsm8k delta | **-1.24** | -2.04 | +0.01 | **-2.06** | +0.01 | **+0.80** |
| humaneval top-k | 146.26 | 92.62 | 32.37 | 60.25 | 46.18 | 0.47 |
| humaneval load | 146.90 | 92.46 | 32.67 | 59.79 | 46.18 | 1.26 |
| humaneval delta | **+0.65** | -0.16 | +0.30 | **-0.46** | -0.00 | **+0.78** |

Certified in both directions (`dwall=+0.58/+0.68ms valid=True/True`), so the
humaneval regression is a measurement, not a gate artifact.

The added routing work is identical across datasets (+0.80 vs +0.78 ms) --
it is a fixed per-step cost. The only thing that differs is how much combine
there is to reclaim: -2.06 ms on gsm8k against -0.46 ms on humaneval, 4.5x.

That makes CLAUDE.md's rule ("serving-gain magnitude tracks baseline EP-rank
load imbalance") quantitative: **post-balancing has to reclaim more than
~0.8 ms of combine per step to break even.** gsm8k clears it 2.6x; humaneval
does not clear it at all and the variant is a net regression there. The
threshold is checkable from a baseline profile before enabling the variant,
and it predicts no load-variant serving gain on humaneval.

## The two variants are anti-correlated across datasets

deepseek, bs256, reversed direction, step-time delta vs top-k, full m sweep
(every humaneval cell gate-clean):

| | load/m10 | load/m16 | load/m22 | comm/m10 | comm/m16 | comm/m22 |
|---|---|---|---|---|---|---|
| gsm8k | -1.05% | -0.86% | -0.82% | -8.17% | -10.81% | -11.08% |
| humaneval | **+0.44%** | **+0.60%** | **+0.60%** | -11.58% | -16.51% | **-17.05%** |

On humaneval the two variants are 17.6 pp apart at m22 (-17.05% against
+0.60%) on the *same* workload. Picking the wrong variant there does not cost
a smaller win, it costs the whole win plus a regression.

Components (same cells):

| | comm total | dispatch | combine | other_moe |
|---|---|---|---|---|
| gsm8k comm | -14.63% | -17.5% | -13.1% | +1.16 ms |
| humaneval comm | **-20.67%** | **-21.6%** | **-20.1%** | +1.48 ms |
| gsm8k load | -2.86% | +0.1% | -4.5% | +0.80 ms |
| humaneval load | -0.18% | +0.9% | -0.8% | +0.78 ms |

comm is *better* on humaneval on every component, on the same workload where
load regresses, and the m >= 16 preference holds on both datasets -- more
strongly on humaneval (m10 -> m16 is ~5 pp there against ~2.6 pp on gsm8k).
comm's routing overhead is also *higher* on humaneval (1.7-2.0 ms against
1.3-1.6 ms) and it still wins by more, because ~29% of a 92 ms comm time is
~27 ms and the overhead is irrelevant at that scale. The `comm/m10 humaneval` cell is `valid=True/True` with the
directions agreeing to 1.4 ms -- the cleanest comm measurement in the sweep.

This is the orthogonality CLAUDE.md posits, showing up as an actual sign
split: load tracks baseline EP-rank **load imbalance**, comm tracks baseline
**remote-assignment fraction**, and these two datasets separate them.
humaneval has too little imbalance for post-balancing to pay its fixed
+0.8 ms, and enough remote traffic for locality routing to take a fifth off
both halves of the collective.

Consequence: the variant choice is per workload, not global, and it is
decided by two cheap baseline measurements. Choosing wrong costs a regression,
not merely a smaller gain.

