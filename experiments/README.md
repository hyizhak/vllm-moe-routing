# LASER experiment ledger

This is the status and artifact index for the LASER serving-gain campaign. It
separates results that are ready to cite from partial or exploratory results.
The detailed mechanism report remains in
[`writeup/profiling/profiling_report.md`](writeup/profiling/profiling_report.md).

**Status snapshot:** 2026-08-12 15:48 EDT. The repeated serving sweep is still
running, so the status in Section 3 is a point-in-time record.

## 1. Status at a glance

| Experiment | Variant | Status | Canonical conclusion or next gate |
|---|---|---|---|
| Controlled decode-step profiling | comm-only + locality | **Finished** | 36/36 configurations passed the forward and reverse replay gates. LASER reduces large-batch exposed communication on all three models. |
| Repeated online serving suite | comm-only + locality | **Running** | Mixtral/GSM8K is complete at 3/3 repetitions. Mixtral/HumanEval is running; the DeepSeek and Qwen repeated cells remain. |
| Exact-setting lm-eval parity | comm-only + locality | **Planned / required** | Do not select a serving `m` until the same `C`, `m`, `epsilon_high=1`, and `t_fix` pass a matched top-k accuracy check. |
| Historical post-balance pilots | post-balancing-only | **Finished, exploratory** | Mixtral gains under some skewed and HumanEval loads; DeepSeek's retained full-skew run regresses. All retained summaries are `n=1`, so none is a final claim. |
| Repeated post-balance campaign | post-balancing-only | **Planned** | Re-run with calibrated skew, fixed capacity factor, at least three repetitions, and exact-setting lm-eval parity. |
| DeepEP-HT CUDA-graph safety A/B | both | **Finished** | PIECEWISE is unsafe for DP+EP DeepEP-HT on this stack; canonical measurements remain eager. |
| Hierarchical multi-node locality | comm-only + locality | **Planned** | Add intra-node/inter-node cost tiers, then validate on a recorded multi-node topology. |

### Status rules

- **Finished** means the planned matrix is complete, validity/health gates pass,
  and the report names its source files.
- **Running** means a process is active or only part of the planned matrix has
  the required repetition count.
- **Exploratory** means the run completed but has too few repetitions, obsolete
  settings, an unmatched control, or another limitation that prevents a final
  claim.
- **Planned** entries intentionally contain `TBD` placeholders. Fill them before
  starting the run, then replace them with immutable artifact paths and results.

## 2. Campaign conventions

The serving baseline is vanilla vLLM top-k routing. The two LASER variants have
different intended gain mechanisms:

- **comm-only + locality** moves assignments toward experts on the token's EP
  owner rank and optionally trims peer fan-out. Its primary explanatory metric
  is remote-assignment fraction.
- **post-balancing-only** first performs plain top-k assignment, then moves slots
  away from EP ranks above
  `ceil(post_balance_capacity_factor * mean_rank_load)`. Its primary
  explanatory metric is the maximum EP-rank load relative to the mean.

For the current campaign, keep `epsilon_high=1`. Tune only `t_fix`; a larger
`t_fix` makes the accuracy-bounded candidate pool tighter and normally leaves
less freedom for locality or load balancing. A setting is acceptable only when
matched lm-eval scores remain at top-k parity. Serving speed alone is not an
acceptance criterion.

Unless a table says otherwise:

- positive throughput gain is better;
- positive latency reduction is better;
- negative `LASER - baseline` step time is better;
- `C` means `max_candidates`, while `m` means `m_choices`;
- the current locality bias is `5.0`, routing chunk size is `32`, and noise is
  disabled;
- final online summaries use medians over three independent measured repeats.

## 3. Running experiment: repeated comm-only serving

### 3.1 Purpose and command

This suite measures user-visible throughput and latency without Nsight. It is
the online-serving companion to the completed controlled profiling campaign.
The driver is [`run_serving_suite.sh`](run_serving_suite.sh), and all outputs go
to [`full-results/serving-20260811/`](full-results/serving-20260811/).

The active invocation uses:

```bash
cd experiments
bash run_serving_suite.sh
```

The append-only local `full-results/serving-20260811/suite.log` contains
an interrupted first attempt, a complete one-repeat seed suite, and the current
three-repeat suite. For final results, use only summaries whose rows say
`n=3/3`; root-level one-repeat files are useful for diagnosis but are not part
of the final median.

### 3.2 Settings

| Dimension | Setting |
|---|---|
| Hardware/topology | 2 x NVIDIA RTX PRO 6000 Blackwell, 96 GB each; no NVLink; GPUs on different NUMA nodes (`SYS` path) |
| Parallelism | DP=2, EP=2, TP=1 |
| All-to-all | DeepEP high-throughput |
| CUDA graphs | `CUDAGraphMode.NONE` (forced for DP+EP DeepEP-HT on this stack) |
| Baseline | Vanilla vLLM top-k; no LASER `additional_config` |
| LASER mode | `comm_cost_only=true`, `enable_locality=true`, locality bias `5.0` |
| Accuracy controls | `epsilon_high=1`, `t_fix=0.3` in every stage |
| Prefix caching | Disabled |
| Datasets | Hugging Face `openai/gsm8k` and `openai/openai_humaneval` |
| Request shape | Dataset-defined input; output capped at 256 tokens |
| Load generation | Fixed arrival rate, maximum concurrency 512, prompt pool 512 |
| Warmup and window | 256 warmup prompts, then 60 seconds measured |
| Repetitions | 3 per baseline/LASER setting; median reported |
| Health gate | Decode probe ratio 1.5, 45 s cooldown, at most 8 waits, 1 contaminated-run retry |
| Primary metrics | Output/total-token throughput, TTFT, TPOT, E2E, p99 latency |
| Mechanism metric | Assignment remote fraction from the balancing logs |

| Model | Checkpoint | `C` | `m` values | Arrival rates (requests/s) |
|---|---|---:|---|---|
| Mixtral | `neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8` | 6 | 3, 4, 5 | 2, 4, 6, 8, 10 |
| DeepSeek | `deepseek-ai/deepseek-moe-16b-chat` | 32 | 22, 26, 30 | 2, 4, 8, 12, 16, 20 |
| Qwen | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 32 | 22, 26, 30 | 2, 4, 8, 12, 16, 20 |

The full canonical matrix contains 408 benchmark points:
`2 Mixtral cells * 4 settings * 5 rates * 3 repeats` plus
`4 DeepSeek/Qwen cells * 4 settings * 6 rates * 3 repeats`.

### 3.3 Progress at the snapshot

| Cell | Required final points | State |
|---|---:|---|
| Mixtral / GSM8K | 60 | **Complete.** All baseline and `m={3,4,5}` points have 3/3 clean repeats and a regenerated median summary. |
| Mixtral / HumanEval | 60 | **Running.** Baseline repeats are complete; LASER repeats are in progress, starting with `m=3`. |
| DeepSeek / GSM8K | 72 | Three-repeat suite pending. A one-repeat seed summary exists and is provisional. |
| DeepSeek / HumanEval | 72 | Three-repeat suite pending. A one-repeat seed summary exists and is provisional. |
| Qwen / GSM8K | 72 | Three-repeat suite pending. A one-repeat seed summary exists and is provisional. |
| Qwen / HumanEval | 72 | Three-repeat suite pending. A one-repeat seed summary exists and is provisional. |

The health gate caught one degraded Mixtral/GSM8K `m=4`, arrival-rate 2 run.
The contaminated JSON was retained with a `.contaminated1.json` suffix, the
point was retried, and the final summary reports clean `n=3/3` rows.

### 3.4 Completed cell: Mixtral/GSM8K

These are three-repeat medians at arrival rate 10. They are a completed cell,
not the final cross-model conclusion.

| `m` | Output-throughput gain | TPOT reduction | E2E reduction | Remote fraction | RF reduction vs top-k |
|---:|---:|---:|---:|---:|---:|
| 3 | +2.28% | 6.91% | 7.00% | 0.4464 | 10.78% |
| 4 | +3.86% | 12.36% | 12.20% | 0.4284 | 14.38% |
| 5 | +4.50% | 14.55% | 14.59% | 0.4226 | 15.55% |

Source: the [median summary](full-results/serving-20260811/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_summary.md)
and [all median rows](full-results/serving-20260811/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv).
Not every arrival rate improves every metric; for example, `m=5` at arrival
rate 8 has -7.88% output-throughput gain while E2E improves by 7.59%. Use the
full CSV rather than quoting only the best row.

The final figures for this completed cell are:

- [throughput](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_throughput.pdf)
- [TPOT](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_tpot.pdf)
- [TTFT](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_ttft.pdf)
- [mean latency](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_latency.pdf)
- [p99 latency](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_p99_latency.pdf)
- [throughput versus latency](full-results/serving-20260811/mixtral-gsm8k/figures/mixtral_dpep2-deepep-ht_gsm8k_comm_only_throughput_vs_latency.pdf)

Figures already present for the other five cells were generated from their
one-repeat seed data. Treat them as provisional and regenerate them after the
corresponding summary reaches `n=3/3`:

```bash
cd experiments
bash make_serving_figures.sh full-results/serving-20260811 dpep2-deepep-ht
```

### 3.5 Completion checklist

- [ ] Every expected baseline and LASER rate has three clean repeats.
- [ ] Every final summary row says `n=3/3` and has no contaminated input.
- [ ] Summaries and figures are regenerated after the last repeat, not from the
      one-repeat seed suite.
- [ ] Report medians together with repeat spread; do not report only the best
      arrival rate.
- [ ] Select an `m` only after the exact configuration passes the lm-eval gate
      in Section 6.2.
- [ ] Record the final code commit and dirty-diff identifier: **TBD**.
- [ ] Replace this section's snapshot with a dated final-results table: **TBD**.

## 4. Finished canonical experiment: controlled timing breakdown

### 4.1 Question and design

The profiling campaign asks whether LASER changes decode-step time for the same
work, and which physical GPU state accounts for the change. Baseline and LASER
therefore replay the same recorded token stream in both directions. This avoids
free-running batch-composition drift.

| Dimension | Setting |
|---|---|
| Date | 2026-08-12 |
| Hardware | Same 2-GPU Blackwell, cross-NUMA PCIe host as Section 3 |
| Software recorded in run metadata | vLLM `0.1.dev11689+gdbcefa05e.d20260706`; PyTorch `2.9.0+cu130` |
| Parallelism/backend | DP=2, EP=2, TP=1; DeepEP high-throughput; eager |
| Matrix | 3 models x 2 datasets x 2 decode batches x 3 `m` values = 36 configurations |
| Decode batches | 32 and 256 sequences per rank |
| Routing settings | Same `C/m`, `epsilon_high=1`, `t_fix=0.3`, and locality settings as Section 3 |
| Sampling | Temperature 0, `ignore_eos=true`, 256 generated tokens, seed 0 |
| Engine | Prefix cache off, max model length 2048, GPU memory utilization 0.85, max batched tokens 16384 |
| Replay directions | Forward: baseline-recorded tokens; reverse: LASER-recorded tokens |
| Analysis trims | Head 4 and tail 2 steps; one reversed Mixtral/HumanEval cell uses tail 3 |
| Exclusive states | expert compute, comm/compute overlap, exposed comm, routing/MoE glue, idle, non-MoE |

All 36 forward and 36 reverse comparisons pass equal-step, token-identity,
non-MoE kernel-signature, near-zero non-MoE delta, and zero-preemption gates.
[`sweep_failures.json`](full-results/profiling/sweep_failures.json) is empty.

### 4.2 Selected results

`Delta wall` is LASER minus baseline; negative values are wins. These are the
selected pool widths used in the paper-style figures. The full 36-row table is
[`writeup/sweep_delta_wall.csv`](writeup/profiling/sweep_delta_wall.csv).

| Model | Dataset | Seqs/rank | Selected `m` | Baseline wall (ms) | Delta wall fwd (ms) | E2E change fwd | Delta wall rev (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | GSM8K | 32 | 22 | 57.40 | -6.33 | -11.0% | -7.25 |
| DeepSeek | GSM8K | 256 | 22 | 93.68 | -10.61 | -11.3% | -11.53 |
| DeepSeek | HumanEval | 32 | 22 | 57.80 | -8.06 | -13.9% | -6.27 |
| DeepSeek | HumanEval | 256 | 22 | 97.70 | -21.00 | -21.5% | -20.24 |
| Qwen | GSM8K | 32 | 26 | 86.86 | +2.82 | +3.2% | +4.14 |
| Qwen | GSM8K | 256 | 26 | 148.37 | -19.33 | -13.0% | -18.96 |
| Qwen | HumanEval | 32 | 26 | 85.97 | +0.96 | +1.1% | +4.01 |
| Qwen | HumanEval | 256 | 26 | 150.56 | -30.39 | -20.2% | -27.50 |
| Mixtral | GSM8K | 32 | 5 | 78.94 | -1.15 | -1.5% | -1.11 |
| Mixtral | GSM8K | 256 | 5 | 168.28 | -23.46 | -13.9% | -22.13 |
| Mixtral | HumanEval | 32 | 5 | 79.00 | -1.12 | -1.4% | -1.72 |
| Mixtral | HumanEval | 256 | 5 | 172.42 | -28.44 | -16.5% | -26.73 |

The result has two regimes:

- At 256 sequences/rank, all three models win because a lower remote fraction
  reduces exposed DeepEP communication. Qwen has the largest fully exposed
  communication share; DeepSeek also gains from less SM contention with its
  shared-expert GEMMs.
- At 32 sequences/rank, only DeepSeek has a substantial win, mainly from less
  host-paced GPU idle. Qwen regresses slightly and Mixtral is nearly flat.
- An earlier 512-sequence/rank Mixtral study regressed by 27-39 ms/step even
  though remote traffic fell. The evidence points to a DeepEP copy-efficiency
  cliff, not increased bytes or load imbalance; Section 6.4 keeps the causal
  microbenchmark open.

Read the [full profiling report](writeup/profiling/profiling_report.md) for the accounting
identity, confidence checks, and limitations, or the compact
[execution-time breakdown](writeup/execution_time_breakdown.md).

### 4.3 Figure and data index

| Evidence | PNG | PDF | What it shows |
|---|---|---|---|
| DeepSeek/GSM8K, batch 32 | [PNG](writeup/profiling/figures/fig1a_deepseek_gsm8k_bs32_breakdown.png) | [PDF](writeup/profiling/figures/fig1a_deepseek_gsm8k_bs32_breakdown.pdf) | Small-batch gain appears mainly as reclaimed idle time. |
| DeepSeek/GSM8K, batch 256 | [PNG](writeup/profiling/figures/fig1b_deepseek_gsm8k_bs256_breakdown.png) | [PDF](writeup/profiling/figures/fig1b_deepseek_gsm8k_bs256_breakdown.pdf) | Large-batch gain appears mainly as less exposed communication. |
| DeepSeek/GSM8K waterfall | [PNG](writeup/profiling/figures/fig2_deepseek_gsm8k_bs256_waterfall.png) | [PDF](writeup/profiling/figures/fig2_deepseek_gsm8k_bs256_waterfall.pdf) | Term-by-term accounting of the batch-256 win. |
| DeepSeek/HumanEval waterfall | [PNG](writeup/profiling/figures/fig3_deepseek_humaneval_bs256_waterfall.png) | [PDF](writeup/profiling/figures/fig3_deepseek_humaneval_bs256_waterfall.pdf) | Exposed comm and SM-contention relief both contribute. |
| Qwen and Mixtral, batch 256 | [Qwen PNG](writeup/profiling/figures/fig4a_qwen_gsm8k_bs256_breakdown.png), [Mixtral PNG](writeup/profiling/figures/fig4b_mixtral_gsm8k_bs256_breakdown.png) | [Qwen PDF](writeup/profiling/figures/fig4a_qwen_gsm8k_bs256_breakdown.pdf), [Mixtral PDF](writeup/profiling/figures/fig4b_mixtral_gsm8k_bs256_breakdown.pdf) | Cross-model generalization and architecture-dependent comm exposure. |
| HumanEval, batch 256 | [DeepSeek](writeup/profiling/figures/fig5a_deepseek_humaneval_bs256_breakdown.png), [Qwen](writeup/profiling/figures/fig5b_qwen_humaneval_bs256_breakdown.png), [Mixtral](writeup/profiling/figures/fig5c_mixtral_humaneval_bs256_breakdown.png) | [DeepSeek PDF](writeup/profiling/figures/fig5a_deepseek_humaneval_bs256_breakdown.pdf), [Qwen PDF](writeup/profiling/figures/fig5b_qwen_humaneval_bs256_breakdown.pdf), [Mixtral PDF](writeup/profiling/figures/fig5c_mixtral_humaneval_bs256_breakdown.pdf) | Lower achievable remote fraction gives larger HumanEval wins. |
| Qwen and Mixtral, batch 32 | [Qwen PNG](writeup/profiling/figures/fig6a_qwen_gsm8k_bs32_breakdown.png), [Mixtral PNG](writeup/profiling/figures/fig6b_mixtral_gsm8k_bs32_breakdown.png) | [Qwen PDF](writeup/profiling/figures/fig6a_qwen_gsm8k_bs32_breakdown.pdf), [Mixtral PDF](writeup/profiling/figures/fig6b_mixtral_gsm8k_bs32_breakdown.pdf) | Routing/idle costs offset the small communication saving. |
| Per-step delta CDFs | [DeepSeek PNG](writeup/profiling/figures/fig7a_deepseek_gsm8k_bs256_cdf.png), [Qwen PNG](writeup/profiling/figures/fig7b_qwen_humaneval_bs256_cdf.png) | [DeepSeek PDF](writeup/profiling/figures/fig7a_deepseek_gsm8k_bs256_cdf.pdf), [Qwen PDF](writeup/profiling/figures/fig7b_qwen_humaneval_bs256_cdf.pdf) | Wins are distributed across steps rather than driven by outliers. |

Derived, reviewable tables live beside the report:

- [`sweep_delta_wall.csv`](writeup/profiling/sweep_delta_wall.csv): all wall-time deltas;
- [`breakdown_segments.csv`](writeup/breakdown_segments.csv): mutually exclusive
  GPU states;
- [`waterfall_terms.csv`](writeup/waterfall_terms.csv): attribution terms and
  residual;
- [`assignment_rf.csv`](writeup/assignment_rf.csv): assignment remote fractions;
- [`cdf_summary.csv`](writeup/cdf_summary.csv): per-step robustness.

The immutable source layer is
[`full-results/profiling/`](full-results/profiling/): per-configuration
`paired.json`, step CSVs, run metadata, logs, and figures. The raw Nsight traces
were intentionally reclaimed after successful analysis; the deterministic
replay harness can reproduce them.

## 5. Other completed experiments

### 5.1 DeepEP-HT PIECEWISE versus eager safety A/B

The 2026-08-10 diagnostic is complete. Plain top-k PIECEWISE failed without
Nsight after three completed requests, while plain top-k eager completed all
3/3 repeats with 995 requests and 254,720 output tokens per repeat. A replay
synchronization localized the first observed illegal access to DP rank 1 after
graph piece 2. LASER happened to complete three PIECEWISE repeats and was about
25% faster in output throughput than eager, but the graph mode is not safe
because the baseline fails.

Decision: keep DP+EP DeepEP high-throughput in `CUDAGraphMode.NONE`. See the
[full diagnosis](new-results/deepep-ht-piecewise-vs-none-serving-metrics-20260810/PIECEWISE_DIAGNOSTIC_AND_SERVING_AB.md).

### 5.2 Historical post-balancing-only pilots

These pilots established boundary behavior but are not canonical. Each retained
summary has one repetition, and several use older candidate-pool settings.

| Setting | Headline result | Source |
|---|---|---|
| 2 GPU, DeepEP-HT, Mixtral, natural GSM8K, `C=6`, `m=3/4/5`, `t_fix=0.3` | Output throughput was flat-to-negative; best E2E reduction was +0.27%. | [summary](new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_gsm8k_median_summary.md) |
| 2 GPU, DeepEP-HT, Mixtral, natural HumanEval, same pool settings | Best output-throughput gain +5.62% at arrival 10; best E2E reduction +6.93% at arrival 8. | [summary](new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_humaneval_median_summary.md) |
| 8 GPU, DeepEP-LL, Mixtral, natural HumanEval, `C=6`, `m=5`, capacity factor 1.1 | Near-flat throughput (best +0.24%); best E2E reduction +2.50%. | [summary](aws-results/pb-only-humaneval/8gpu/summaries/mixtral_dpep8-deepep-ll_post-balance-only_humaneval_median_summary.md) |
| 8 GPU, DeepEP-LL, Mixtral, fully skewed synthetic traffic, `C=6`, `m=5`, `t_fix=0`, capacity factor 1.1 | Best throughput gain +3.68%; best E2E reduction +10.29%. | [summary](aws-results/pb-only-imbalanced/8gpu/summaries/tfix0/mixtral_dpep8-deepep-ll_post-balance-only_full-skew_tfix0_median_summary.md) |
| 8 GPU, DeepEP-LL, DeepSeek, fully skewed synthetic traffic, `C=12`, `m=9`, `t_fix=0`, capacity factor 1.1 | Regressed: best listed throughput gain -6.04% and best E2E reduction -6.76%. | [summary](aws-results/pb-only-imbalanced/8gpu/summaries/tfix0/deepseek_dpep8-deepep-ll_post-balance-only_full-skew_tfix0_median_summary.md) |

The synthetic token id `16756` was calibrated for Mixtral, not DeepSeek. That
is an additional reason not to treat the retained DeepSeek result as the final
post-balancing verdict.

### 5.3 Historical score-preservation studies

The completed [candidate-pool report](../lm-eval/candidate-pool-sweeps/REPORT.md)
uses full zero-shot GSM8K (1,319 examples), ARC-Challenge (1,172), and HumanEval
(164), with DP=EP=2, locality routing, `epsilon_high=1`, and `t_fix=0.3`. Under
its historical acceptance rule, score drop had to be below 0.03 on all tasks.

| Model | Historical candidate-pool result |
|---|---|
| Mixtral | No strict-valid `C`; the minimum feasible `C=4` failed at least one task for all requested offsets. |
| DeepSeek | `C=64`, `m=63/62/61` passed; maximum observed non-negative drop was 0.014505. |
| Qwen | `C=128`, `m=127/126/125` passed; `m=125` was close to the boundary at 0.027304 and needs repeats. |

This study varies `C/m` and does not match the current serving matrix
(`C=6/32`, `m=3-5/22-30`). It is supporting evidence only. The current project
rule is to freeze `C/m` and tune only `t_fix`, so exact-setting parity remains a
planned gate.

## 6. Planned experiments and report placeholders

### 6.1 Finalize the repeated comm-only serving suite

| Field | Placeholder |
|---|---|
| Completion date | **TBD** |
| Code revision and diff identifier | **TBD** |
| Missing/retried points | **TBD** |
| Chosen accuracy-valid `m` per model | **TBD -- depends on Section 6.2** |
| Best stable throughput gain by model/dataset | **TBD** |
| Median TPOT/E2E reduction and repeat spread | **TBD** |
| Final aggregate figure path | **TBD** |
| Final conclusion and limitations | **TBD** |

### 6.2 Exact-setting `t_fix` and lm-eval parity

Hold `epsilon_high=1`, locality mode, `C`, and `m` fixed to the serving settings.
Sweep only `t_fix`, using the same top-k checkpoint, prompts, decoding, and
metric implementation. At minimum cover GSM8K, ARC-Challenge, and HumanEval;
include MMLU if it will appear in the final claim.

| Model | `C` | `m` values | `t_fix` grid | Tasks | Top-k score | Accepted `t_fix` | Worst score delta | Verdict |
|---|---:|---|---|---|---:|---:|---:|---|
| Mixtral | 6 | 3, 4, 5 | **TBD** | GSM8K, ARC-C, HumanEval, **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
| DeepSeek | 32 | 22, 26, 30 | **TBD** | GSM8K, ARC-C, HumanEval, **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
| Qwen | 32 | 22, 26, 30 | **TBD** | GSM8K, ARC-C, HumanEval, **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

Acceptance rule: define the numerical parity margin **before** running and
record it here: **TBD**. If no `t_fix` preserves quality for a serving setting,
exclude that setting from the serving headline rather than relaxing the gate
after seeing the result.

### 6.3 Canonical post-balancing-only campaign

Run natural traffic and a calibrated imbalanced workload. Freeze the capacity
factor before the measured sweep; only `t_fix` is tuned for quality.

| Field | Placeholder |
|---|---|
| Models | Mixtral, DeepSeek, **TBD** |
| Hardware/topology | **TBD** |
| Parallelism/backend | **TBD** |
| Natural datasets | GSM8K, HumanEval, **TBD** |
| Synthetic skew levels | **TBD**, including a balanced control |
| Model-specific calibrated hot-token ids | **TBD** |
| Fixed capacity factor | **TBD** |
| Accuracy-valid `t_fix` per model | **TBD from matched lm-eval** |
| Arrival-rate grids | **TBD from a baseline saturation pilot** |
| Repetitions | At least 3 |
| Required mechanism outputs | Baseline/final max-rank load, mean load, imbalance ratio, moved-slot count, post-balance overflow, MoE step time |
| Acceptance | Accuracy parity plus a repeat-stable serving gain that tracks lower max-rank load |

Planned result table:

| Model | Dataset/skew | Baseline max/mean rank load | TopK+PB max/mean | Throughput gain | TPOT reduction | E2E reduction | Repeats | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

Planned figures:

1. Maximum EP-rank load versus arrival rate: **TBD path**.
2. Throughput and TPOT versus arrival rate: **TBD path**.
3. Serving gain versus baseline load-imbalance ratio: **TBD path**.
4. Moved-slot fraction and overflow versus layer: **TBD path**.

### 6.4 Mixtral batch-512 DeepEP assignment microbenchmark

The unresolved profiling result is lower communication volume but slower
DeepEP dispatch/combine at 512 sequences/rank. Build a microbenchmark that
holds token count, per-expert load, rank load, and kernel count constant while
changing only assignment layout/coalescing.

| Field | Placeholder |
|---|---|
| Assignment patterns | top-k recording, LASER recording, shuffled control, coalesced control |
| Batch sizes | 128, 256, 384, 512, **TBD** |
| Metrics | dispatch/combine duration, bytes, effective bandwidth, rows/launch, channel utilization, start skew |
| Repetitions | **TBD** |
| Hypothesis test | Does the slowdown follow assignment layout after bytes and load are controlled? |
| Result | **TBD** |
| Figure | **TBD** |

### 6.5 Same-kernel top-k policy control

Run top-k policy through the LASER fused routing implementation. This separates
the policy effect from the cheaper host/routing implementation observed for
DeepSeek at batch 32.

| Field | Placeholder |
|---|---|
| Cells | DeepSeek GSM8K/HumanEval, batch 32 and 256; **TBD** |
| Arms | vanilla top-k, same-kernel top-k, LASER locality |
| Replay directions/repetitions | **TBD** |
| Primary comparison | vanilla top-k versus same-kernel top-k at batch 32 |
| Result and figure | **TBD** |

### 6.6 Multi-node hierarchical locality

Extend binary local/remote costs to explicit intra-node and inter-node tiers.

| Field | Placeholder |
|---|---|
| Nodes and GPUs/node | **TBD** |
| Interconnects and measured bandwidth/latency | **TBD** |
| Cost tiers | local GPU, intra-node peer, inter-node peer |
| EP placement | **TBD** |
| Baselines | top-k, binary locality, hierarchical locality |
| Workloads and arrival rates | **TBD** |
| Metrics | tiered assignment fractions, peer fan-out, bytes by tier, throughput, TPOT, E2E |
| Accuracy-valid `t_fix` | **TBD** |
| Result and figures | **TBD** |

## 7. Template for adding an experiment

Copy this block into the appropriate status section before launching a new
experiment:

```markdown
### <experiment id and short title>

- Status: Planned | Running | Finished | Exploratory
- Owner/start/end: TBD
- Hypothesis: TBD
- Code revision + dirty diff: TBD
- Hardware/topology: TBD
- Model checkpoints: TBD
- Datasets and request construction: TBD
- Baseline and treatment: TBD
- Routing settings (`epsilon_high`, `t_fix`, `C`, `m`, mode): TBD
- Parallelism, backend, and CUDA-graph mode: TBD
- Load grid, warmup, duration, and repetitions: TBD
- Primary metrics and predeclared acceptance gates: TBD
- Result root and logs: TBD
- Summary tables: TBD
- Figures and captions: TBD
- Result: TBD
- Limitations/failures/retries: TBD
- Follow-up decision: TBD
```

## 8. Artifact ownership

- `full-results/`: canonical campaigns and their source-level analyses;
- `writeup/`: derived tables, selected figures, and narrative reports;
- `new-results/`: pilots and exploratory reruns unless promoted explicitly;
- `aws-results/`: imported historical multi-GPU runs;
- `balancing_log*/`: assignment/load observations used to explain mechanisms;
- `lm-eval/`: accuracy artifacts and score-preservation reports.

Do not silently promote a pilot by copying its best number into a final table.
Promotion requires documenting the exact settings, repetition count, health and
accuracy gates, and immutable artifact path here.
