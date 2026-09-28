# LASER-Load bottleneck breakdown

Where **LASER-Load** (post-balance) spends and saves time inside a decode step, and why its serving gain is several times larger than the kernel gain that produces it. **LASER-Comm** is measured alongside at every point, because the two arms turn out to have the same *shape* — a fixed cost against a batch-scaling benefit — and differ only in the size of each term.

**Dataset, up front.** Every figure is **HumanEval**, Qwen3-30B-A3B, 2 nodes × 4 H200 (n2x4-dp8, EP8), DeepEP **low-latency**, **eager**, `t_fix = 0.30`, `C = 32 / m = 22`, `post_balance_capacity_factor = 1.0`. GSM8K was captured in the same campaigns and appears only in §6, where it is needed: it is the cell that validates the capture direction and the §5 curve fit, and the cell whose baseline is unstable. Per-step numbers are decode steps only, means over 8 rank pairs, forward capture direction, reported as LASER − vanilla so **negative is faster**.

---

## 1\. Summary

- **The bottleneck is a fixed cost racing a scaling benefit, and that is the whole story.** LASER-Load pays a routing tax that does **not** move with batch — `+4.68` ms/step at 172 tokens/rank and `+4.86` at 345 — against a comm win that roughly doubles with it, `−6.39 → −15.04`. Net `−1.13` ms (−1.7%) at bpr256 and `−9.72` ms (−8.7%) at bpr512. The accounting is exact: `run_profiling` reports residual 0.0, and all 16 rows of `step_ledger.csv` close to <0.01 ms.
- **LASER-Comm has the identical structure with both terms shrunk.** Its tax is ~2.4× cheaper (`+1.98 / +2.11`) but its win is ~3× smaller (`−1.93 / −5.08`), so it is still a **net regression at bpr256** (`+0.38` ms/step) and only turns positive by bpr512 (`−2.48`). Its crossover sits between 172 and 345 tokens/rank; LASER-Load's sits below 172.
- **The two arms are mechanistically orthogonal, and bytes are not what buys the time.** LASER-Load's win is **96–97% skew** with **90% of it in combine**, and it moves almost no traffic (3.2–6.6 MB/step). LASER-Comm is the mirror: its volume term *exceeds* its win because its skew residual is **positive** (`+1.03`, `+2.08`) — it buys bytes by giving balance back. It moves **16× more wire** for a delta 3.0–3.3× smaller.
- **The cost is certain and the benefit is not.** The tax lands on **100.0% of decode steps** with a p50–p90 spread of ~0.13 ms. The win lands on 88–96% of steps with a p99 tail on the wrong side. Net step time improves on only **60% of steps at bpr256** against 79% at bpr512. A near-deterministic cost netted against a high-variance gain is why the small-batch cells read as noise.
- **The serving gain is ~2× the kernel gain, and the multiplier is the queue.** Dropping the serving ladder's own operating points onto the replay's step-time-vs-batch line splits HumanEval's −17.1% TPOT at `ar=74` into a **−9.5% kernel** term (LASER-Load against vanilla at vanilla's own batch) and a **−10.1% queueing** term (LASER-Load also *runs* a smaller batch, 380 → 320 tokens/rank, because its in-flight plateau is 3042 → 2561). Total −19.7% predicted against −17.1% observed.
- **That construction is validated on GSM8K, not here.** The GSM8K line predicts its ladder to **1.5% mean error**; HumanEval's is off by **~21% in both capture directions**. Figure 4 therefore illustrates the decomposition; §6 states what it rests on.
- **Not formally controlled.** The replay gates (`per_step_tokens_identical`, `non_moe_kernel_signature_identical`) fail on most node-cells. Deltas agree across valid and invalid cells to <1 ms, so the numbers look trustworthy, but the A/B is not controlled until the replay divergence is fixed.

---

## 2\. Setup & method

**What a "step ledger" is.** Each cell runs the same prompt shard twice under Nsight — `replay_base` (vanilla) and `replay_laser` — with per-step token counts matched, then attributes the difference in decode-step wall time to five disjoint terms: `comm_only`, `other_moe_excl` (the routing op itself, which is the tax), `compute_active`, `non_moe_excl` and `gpu_idle`. The five sum to `d_step_wall` with residual 0.0 by construction, which is why Figure 1 is drawn as a waterfall rather than a grouped bar — every millisecond of the net change is attributed, not just the large ones.

**Batch is the per-rank *prompt* count, not the token count.** `bpr256` and `bpr512` set prompts per rank; the realised mean decode tokens per rank are **172.4** and **344.5** on HumanEval, because sequences finish. Every x-axis and every "tok/rank" figure in this report uses the realised count, which is what the serving comparison in §5 must be matched against.

**The two arms.** LASER-Load is `post_balance_only` — plain top-k, then a hard EP-rank post-balancing stage sheds slots from ranks over `ceil(cf × mean_rank_load)` into each token's accuracy-bounded candidate pool. LASER-Comm is `comm_cost_only` + `enable_locality`, steering tokens toward experts local to the owner rank. Both are measured against their own `replay_base`; the bpr256 arms come from separate captures, so §6 checks that their baselines agree.

**Provenance.** bpr256 LASER-Load: capture `48316084`, analysis `48678353`. bpr512 both arms: capture `48680948`, analysis `48680949`. bpr256 LASER-Comm: capture `48736704`, analysis `48736705`. Serving ladder: `45247212` (n2x4, both datasets, 9 rungs × 4 arms, same-job vanilla). Analysis jobs exit 1 whenever any cell is judged invalid, so a `FAILED` analysis can still hold complete output — check `analysis*/paired.json` before believing the exit code.

---

## 3\. The step ledger

![](figures/fig1a_ledger_humaneval_bpr256.png)![](figures/fig1b_ledger_humaneval_bpr512.png)

**Figure 1\.** LASER-Load's decode step, vanilla to post-balance, as an exact waterfall. **(a)** bpr256, 172 tokens/rank. **(b)** bpr512, 345 tokens/rank. `routing` is the routing op's own GPU time, `comm` the change in exposed communication, `other` the summed compute / non-MoE / idle terms, each under 0.3 ms in every cell. Bars close on the measured LASER-Load step with nothing left over. Legend: `fig1_ledger_legend.pdf`.

| | base step | tokens/rank | comm | routing tax | other | **net** |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| LASER-Load bpr256 | 68.09 | 172.4 | −6.39 | **+4.68** | +0.58 | **−1.13** (−1.7%) |
| LASER-Load bpr512 | 111.68 | 344.5 | −15.04 | **+4.86** | +0.47 | **−9.72** (−8.7%) |
| LASER-Comm bpr256 | 68.12 | 172.5 | −1.93 | **+1.98** | +0.33 | **+0.38** (+0.6%) |
| LASER-Comm bpr512 | 111.68 | 344.5 | −5.08 | **+2.11** | +0.50 | **−2.48** (−2.2%) |

**The tax is flat and the win is not.** Doubling the batch moves LASER-Load's tax by 0.18 ms (+3.8%) and its comm win by 8.65 ms (+135%). That asymmetry is sufficient to explain the crossover without appealing to anything else: below some batch the fixed term dominates, above it the scaling term does. **LASER-Comm makes the same trade at a smaller scale** — 2.4× cheaper tax, 3× smaller win — and because its win is the one that shrinks more, its crossover lands at a *higher* batch, between 172 and 345 tokens/rank, where LASER-Load's is already below 172.

This is also the cleanest available statement of when *not* to enable either arm. The tax is paid per step regardless of load; only the benefit is load-dependent.

---

## 4\. What the win is made of

![](figures/fig2a_split_volume_skew.png)![](figures/fig2b_split_dispatch_combine.png)

**Figure 2\.** The comm delta decomposed, two ways. Every bar is the same measured `d_comm` cut along a different seam: **(a)** into the volume term `Δwire / base_bw_GBps` and the skew residual that remains, **(b)** into the dispatch and combine phases. Both are exact partitions and agree with each other to three decimals, so the panels are the same bar drawn twice. Bars diverge from zero because LASER-Comm's skew term has the **opposite sign** to its volume term and a one-directional stack would hide it. Δwire per step, top row down: **−3.2, −6.6, −52.0, −103.6 MB**. Legend: `fig2_split_legend.pdf`.

| | d_comm | volume | skew | dispatch | combine | Δwire | achieved BW |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| LASER-Load bpr256 | −6.39 | −0.25 | **−6.15** | −0.62 | **−5.77** | −3.2 MB | 12.97 GB/s |
| LASER-Load bpr512 | −15.04 | −0.40 | **−14.64** | −1.51 | **−13.53** | −6.6 MB | 16.98 GB/s |
| LASER-Comm bpr256 | −1.93 | **−4.01** | **+2.08** | −1.04 | −0.89 | −52.0 MB | 12.98 GB/s |
| LASER-Comm bpr512 | −5.08 | **−6.11** | **+1.03** | −2.44 | −2.64 | −103.6 MB | 16.98 GB/s |

**Cutting the wire is not what makes the step faster here.** LASER-Load's win is 96–97% skew and 90% of it sits in combine — it is removing *wait*, not bytes. LASER-Comm moves 16× more traffic for a delta 3.0–3.3× smaller. Price the bytes correctly and the reason is visible: the volume term is `Δwire / base_bw_GBps` at the **achieved** LL bandwidth (13–17 GB/s), not a link rate, so 103.6 MB is worth only 6.11 ms.

**LASER-Comm's skew penalty is what sinks it at the smaller batch.** Its volume gain scales with batch (−4.01 → −6.11) but the balance it destroys does not shrink to match. At bpr256 the **+2.08 ms penalty is larger than the −1.93 ms net win it is subtracted from**; at bpr512 it is +1.03 against −5.08. The arm is selling balance to buy bytes, and at small batch the balance is worth more than the bytes.

---

## 5\. Certain cost, uncertain gain

![](figures/fig3a_dists_humaneval_bpr256.png)![](figures/fig3b_dists_humaneval_bpr512.png)

**Figure 3\.** The same LASER-Load data unaveraged: per-step distribution of the routing tax, the comm win and the net step delta. Thick bar p50–p90, thin p90–p99, diamond the mean. **(a)** bpr256. **(b)** bpr512. Legend: `fig3_dists_legend.pdf`.

| | routing tax | comm win | net step |
| :---- | :---- | :---- | :---- |
| bpr256 | **100.0%** of steps pay it; p50 4.76, p90 4.89 | 88% improve | **60%** improve |
| bpr512 | **100.0%** of steps pay it; p50 4.96, p90 5.09 | 96% improve | **79%** improve |

**The two terms have completely different variance, and that is the practical finding.** The tax is effectively deterministic — every step, 0.13 ms between p50 and p90. The win is a distribution with a tail on the wrong side. Netting one against the other leaves a step that improves on only 60% of steps at bpr256, which is why a mean of −1.13 ms there is easy to mistake for noise and why single-direction small-batch measurements have been unreliable throughout this campaign (§6).

---

## 6\. From kernel to serving

![](figures/fig4_batch_curve_humaneval.png)

**Figure 4\.** Step time against per-rank batch, with the serving ladder's operating points dropped on unfitted. The two replay batches give each arm a line; serving points are `steady_concurrency_plateau / 8` against measured `mean_tpot_ms`, n2x4, 9 rungs. Shaded span marks the two replay batches — outside it both lines are extrapolation, drawn dashed. The **vertical** gap between lines is the kernel effect at fixed batch; the **horizontal** shift between operating points is the queueing feedback LASER-Load earns by holding a smaller queue. Legend: `fig4_batch_curve_legend.pdf`.

At `ar=74`: vanilla holds 3042 requests in flight (380 tokens/rank), LASER-Load 2561 (320).

| | step time |  |
| :---- | ----: | :---- |
| vanilla on its curve | 120.73 ms | (observed TPOT 127.5) |
| LASER-Load at vanilla's batch | 109.23 ms | **kernel −9.5%** |
| LASER-Load at its own batch | 97.00 ms | **queueing −10.1%** |
| total | | **−19.7%** vs observed **−17.1%** |

**The serving win is roughly twice the kernel win, and the difference is the queue.** A faster step drains the queue, a shorter queue means a smaller per-rank batch, and a smaller batch is cheaper again. The serving ladder shows the same shape end to end: LASER-Load is **+7.6 to +12.5% worse** below `ar≈40` where the tax dominates, crosses zero at `ar≈48`, and reaches **−16.4% e2el** at `ar=74`. LASER-Comm tracks it at a third of the amplitude (+2.1% low, −8.9% at `ar=74`).

**What this construction rests on, and it is not HumanEval.** The claim that the replay line *is* the serving line is established on GSM8K, where it predicts observed TPOT to **1.53% mean error** across rungs with B ≤ 320 (33.4 observed against 32.2 predicted at `ar=6`; 38.2 against 38.2 at `ar=24`; 72.8 against 73.0 at `ar=62`). **HumanEval's line is off by ~21%**, and in *both* capture directions (20.96% forward, 20.80% reversed), so it is not a direction artifact — the HumanEval curve genuinely does not track its own ladder. Figure 4's split is therefore the construction applied to HumanEval, not evidence from it. The GSM8K numbers are kernel −7.4% / queueing −17.3%, total −24.7% against −22.0% observed.

**Forward is the reference direction, and the serving data chooses it.** Seven of eight cells agree between capture directions to ≤0.42 ms on net step. The exception is bpr256/GSM8K (−0.82 forward against −7.49 reversed), and the drift is in the **baseline**: three independent captures of that same vanilla cell give **69.07 / 70.75 / 77.48 ms** while LASER-Load's own step reproduces to 0.05 ms. HumanEval's baseline, by contrast, reproduces to **0.04%** (68.09 / 68.12 / 68.04) — which is the reason this report presents HumanEval. Independently, the forward GSM8K curve predicts its ladder to 1.5% where the reversed one is off by 22%.

---

## 7\. Limits

- **The A/B is not formally controlled.** `per_step_tokens_identical` and `non_moe_kernel_signature_identical` fail on most node-cells — tens of mismatched steps on some rank pairs, others clean. Deltas are consistent across valid and invalid cells to <1 ms, so the numbers look sound, but the replay divergence should be fixed before these are quoted as controlled measurements.
- **Figure 4 is a two-point linear fit**, extrapolated beyond its anchors and, on HumanEval, a poor fit to the ladder it is compared against (§6). The top rung of each ladder saturates past where the fit holds and both arms visibly leave the lines there; the decomposition uses the second-highest rung for that reason.
- **Replay and serving are matched on topology (n2x4) but not on anything else.** The replay runs phase-aligned sequences with `ignore_eos`, which plausibly inflates expert-load skew and therefore LASER-Load's headroom.
- **Eager only.** No graph-mode counterpart exists for these cells, and the campaign's qwen graph-mode pathology (TPOT inflated 2–4× by something post-balance cannot remove) means eager and graph numbers should not be mixed.
- **n = 1 per cell.** No repeats anywhere in the profiling matrix.

---

## 8\. Artifacts & reproduction

Data lives beside this report, written by `collect_bottleneck_data.py`; nothing is recomputed at plot time.

| file | feeds |
| :---- | :---- |
| `step_ledger.csv` | Figure 1, §3 — exact accounting, both arms, both directions |
| `comm_split.csv` | Figure 2, §4 — volume/skew and dispatch/combine, Δwire, achieved BW |
| `step_dists.csv` | Figure 3, §5 — per-step percentiles and improving fractions |
| `serving_ladder.csv` | Figure 4, §6 — 4 cells × 9 rungs, vanilla + pb + comm |
| `batch_curve.csv` | Figure 4 — replay step-time anchors vs decode tokens per rank |

```
.venv/bin/python experiments/writeup/laser_load_bottleneck/collect_bottleneck_data.py
.venv/bin/python experiments/writeup/laser_load_bottleneck/plot_laser_load_figures.py
```

Figures are square 6×6 panels with legends on their own canvases, per the house style in `experiments/utils/plot_style.py`. `REF_DIRECTION` in the plot script selects the capture direction; the CSVs carry both.
