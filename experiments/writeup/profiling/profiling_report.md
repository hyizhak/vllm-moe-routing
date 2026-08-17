# LASER comm profiling report

Complete timing-breakdown report for the workload-controlled A/B profiling campaign of **LASER comm** vs a top-k baseline (canonical sweep, 2026-08-12). LASER comm routes each token toward experts local to its owner EP rank to reduce cross-GPU all-to-all traffic.

---

## 1\. Summary

- **deepseek-moe-16b-chat** (top-6-of-64 \+ shared expert, 27 MoE layers): LASER wins in both regimes — small batch −6.3 ms/step (−11.0%), large batch −10.6 (gsm8k) to −21.0 ms/step (humaneval, −21.5%). Uniquely gains an SM-contention relief term because its shared-expert GEMMs overlap comm.
- **Qwen3-30B-A3B** (fine-grained, no shared-expert overlap): comm is ≈73% of the step and fully exposed → the largest large-batch wins (−19.3 gsm8k / −30.4 humaneval ms/step at bs256) but **no small-batch win** (slightly slower, \+2.8 ms at bs32).
- **Mixtral-8x7B** (top-2-of-8, large dense experts): compute-heavy → comm a smaller share but still a solid large-batch win (−23.5 gsm8k / −28.4 humaneval ms/step at bs256, m4); \~flat at bs32 (compute-bound).
- **Regime split.** The gain has two distinct mechanisms. At small decode batch (32 seqs/rank) it is LASER's cheaper *host-side routing implementation*, surfacing as reclaimed GPU idle; deepseek-specific. At large batch (256 seqs/rank) it is a real *communication-volume reduction* on the GPU, and holds across all three models. Every result is replay-direction-robust (fwd/rev).

Per-step deltas for the 12 selected cells are in Table 1; all 36 configs (3 m-values each) are in [`sweep_delta_wall.csv`](https://drive.google.com/file/d/1pHkxJrdmoQfUiseww-0ikWrs-CTrT-QU/view?usp=drive_link).

**Table 1\.** Per-step decode wall delta (LASER − baseline, ms) at the selected pool width (deepseek m22, qwen m26, mixtral m5), both replay directions.

| Model | Dataset | seqs/rank | Baseline (ms) | Δwall fwd (ms) | %E2E fwd | Δwall rev (ms) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| deepseek | gsm8k | 32 | 57.40 | −6.33 | −11.0% | −7.25 |
| deepseek | gsm8k | 256 | 93.68 | −10.61 | −11.3% | −11.53 |
| deepseek | humaneval | 32 | 57.80 | −8.06 | −13.9% | −6.27 |
| deepseek | humaneval | 256 | 97.70 | −21.00 | −21.5% | −20.24 |
| qwen | gsm8k | 32 | 86.86 | \+2.82 | \+3.2% | \+4.14 |
| qwen | gsm8k | 256 | 148.37 | −19.33 | −13.0% | −18.96 |
| qwen | humaneval | 32 | 85.97 | \+0.96 | \+1.1% | \+4.01 |
| qwen | humaneval | 256 | 150.56 | −30.39 | −20.2% | −27.50 |
| mixtral | gsm8k | 32 | 78.94 | −1.15 | −1.5% | −1.11 |
| mixtral | gsm8k | 256 | 168.28 | −23.46 | −13.9% | −22.13 |
| mixtral | humaneval | 32 | 79.00 | −1.12 | −1.4% | −1.72 |
| mixtral | humaneval | 256 | 172.42 | −28.44 | −16.5% | −26.73 |

---

## 2\. Setup & method

**Hardware.** 2× NVIDIA RTX PRO 6000 Blackwell, 96 GB each. **No NVLink** and the two GPUs sit on **different NUMA nodes**, so DeepEP "intranode" P2P traverses PCIe across the socket interconnect.

**Serving config.** DP=2 \+ EP=2, DeepEP **high-throughput** all-to-all, **eager** (CUDAGraphMode.NONE is forced for DeepEP-HT with DP/EP on this stack). Models: deepseek-moe-16b-chat (top-6-of-64 \+ shared expert), Qwen3-30B-A3B (fine-grained, no shared-expert overlap), Mixtral-8x7B (top-2-of-8, large dense experts). Sweep \= 3 models × 2 datasets (gsm8k, humaneval) × 2 batch sizes (32, 256 seqs/rank) × 3 pool widths m \= 36 configs. C \= 6 for mixtral, and 32 for deepseek and qwen.

**Forced-token step-identical replay.** Baseline top-k and LASER replay the *same* recorded decode token stream with identical engine config, so both arms execute step-identical work and differ only in the routing policy.

**Interval decomposition.** Each Nsight Systems trace is decomposed per decode step and per EP rank into mutually exclusive GPU states. This is necessary because DeepEP-HT communication runs on its **own CUDA stream** and overlaps expert compute; a naive per-kernel time sum double-counts the overlap. The analyzer attributes every nanosecond of GPU op time to exactly one of: expert compute (not overlapped), comm-compute overlap, exposed comm (incl. spin-wait), routing/MoE glue, idle/uncovered, and non-MoE.

**Validity**. equal step counts; per-step token counts identical; non-MoE kernel-signature (name+grid CRC per step) identical; Δnon-MoE within noise (≈0 ms); zero preemptions. Every paired accounting closes to a **0.000 ms residual by construction**.

**Both directions.** Every config is reported in **fwd** (replay baseline-recorded tokens) and **rev** (replay LASER-recorded tokens). Displayed figures use fwd; rev is the direction-robustness check.

**Instrumentation overhead**: the DeepEP-stats sidecar's pinned D2H staging costs 30–72 µs/step (0.021–0.071% of step wall) across 140 run-ranks; Nsight's own in-trace PROFILER\_OVERHEAD fraction is 1.7e-4–1.4e-3. Both are paid identically by the A and B arms and cancel in the paired deltas by construction.

---

## 3\. Deepseek deep-dive: the two regimes and their mechanisms

Deepseek is the one model profiled in both regimes with a CPU-side mechanism study, so it anchors the causal story.

### 3.1 Two regimes ![][image1]![][image2]![][image3]

**Figure 1\.** Exclusive decode-step time (ms), baseline vs LASER, fwd, deepseek/gsm8k. Segments bottom→top: expert compute not overlapped (solid orange); comm-compute overlap (light blue, diagonal hatch — deepseek only); comm kernels incl. spin-wait (solid dark blue); routing \+ MoE glue (green, thin — dotted green sub-band \= LASER's routing-kernel cost); idle/uncovered (white cross-hatch); non-MoE (solid grey, top). (a) bs32: the idle band shrinks while comm is \~flat. (b) bs256: the comm band shrinks.

At **bs32** the step falls 57.40 → 51.07 ms (−6.33 ms, −11.0% E2E; numbers\_fwd). The reduction is almost entirely reclaimed GPU idle (26.88 → 20.89 ms); exposed comm moves only −0.2 ms. At **bs256** the step falls 93.68 → 83.07 ms (−10.61 ms, −11.3%) and now exposed comm carries the win (33.40 → 24.46 ms) while idle is already small and \~flat. On humaneval — where LASER reaches a lower remote fraction (0.31 vs 0.39, so more comm is eliminable; humaneval's baseline is *not* more comm-exposed, 35.0% vs 35.6% of step) — the large-batch win grows to −21.00 ms/step (97.70 → 76.69 ms, −21.5%), with exposed comm 34.19 → 22.74 ms and the overlap band 30.16 → 19.71 ms (numbers\_fwd; see also Fig. 5a in §4).

### 3.2 Exact accounting identity

The exclusive decomposition yields a term-by-term waterfall that closes with zero residual ([`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=sharing)). For **deepseek/gsm8k bs256 (fwd)**:

Δwall \= Δcomm \+ Δoverlap(SM-relief) \+ Δexpert-compute \+ LASER-routing

        \+ ΔMoE-glue \+ Δidle \+ Δnon-MoE \+ residual

−10.609 \= −8.934 − 2.047 − 0.078 \+ 0.808 \+ 0.008 − 0.361 − 0.005 − 0.000

The win is dominated by **exposed comm-kernel time −8.9 ms**, with a secondary **SM-contention-relief −2.0 ms** term (§3.4); expert compute is unchanged (−0.1 ms); **LASER adds a \+0.8 ms routing-kernel cost**; idle contributes −0.4 ms.
![][image4]

**Figure 2\.** Waterfall attribution, deepseek/gsm8k bs256 (fwd), baseline 93.7 ms → LASER 83.1 ms; residual −0.000 ms. Each x-axis bar is a term above.

On humaneval the same structure holds but the two comm terms are far larger ([`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=sharing), deepseek-humaneval-bs256-m22 fwd): comm −11.5 ms, SM-relief −10.5 ms, expert compute −0.1 ms, LASER routing \+1.1 ms, idle −0.1 ms → −21.0 ms.

![][image5]

**Figure 3\.** Waterfall attribution, deepseek/humaneval bs256 (fwd); comm and SM-relief are near-equal and together dominate.

### 3.3 The bs32 mechanism is CPU-side

The bs32 idle win is not a communication effect — it is a **host-side routing implementation** effect.

- LASER's own routing kernel adds a small GPU cost: \+0.6 ms (gsm8k) to \+0.9 ms (humaneval) at bs32 for deepseek here (+1.1 ms at bs256 humaneval); across the full sweep the waterfall routing term spans \+0.2 ms (mixtral, 8 experts) to \+2.2 ms (qwen, many experts) ([`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=sharing)).
- The DeepEP-HT **dispatch host-spin** (the CPU polling mapped memory for the inter-rank count exchange) is **9.14 ms/step in every LASER run and 9.1–10.3 ms in baseline runs** — LASER pins it at a floor and does **not** remove it (Δ ≤ 0.06 ms forward). This ≈9 ms/step is the single largest fixed overhead in the config and is router-independent.
- The delta is **host time in the routing section**: in-step non-API gap −5.4…−6.5 ms plus kernel-launch API time −0.7…−0.9 ms. Baseline top-k routing issues \~10 small CUDA ops per layer × 27 layers of eager python/launch overhead; LASER's single fused `laserRoutingSoftmax` launch removes it. In a host-paced eager decode step this host time starves the GPU, which is why it appears as in-envelope bubble / idle on the GPU side.

Consequence: **at small batch the measured serving gain is dominated by LASER's cheaper host-side routing implementation, not by communication-wait reduction.**

### 3.4 Bytes-to-time comm conversion and SM-contention relief

**Bytes-to-time.** The sidecar's byte accounting predicts the change in comm-*active* time from volume alone ("bytes-predicted d\_comm tick"). The right measured quantity to compare it to is Δcomm-active \= Δcomm\_only \+ Δoverlap (comm is active during the overlap window too). At bs256 the two match closely: deepseek/gsm8k predicts −10.80 ms vs measured Δcomm-active −8.93 \+ (−2.05) \= −10.98 ms; humaneval predicts −21.40 ms vs measured −11.45 \+ (−10.45) \= −21.91 ms (numbers\_fwd, breakdown\_segments.csv). Namely, at large batch comm volume converts to comm-active time ≈1:1. The overlap component of that Δcomm-active (−2.05 gsm8k / −10.45 humaneval) is exactly what the waterfall books as SM-contention relief below — the same window shrinking, viewed as the compute in it running faster once comm vacates SMs. By contrast, the controlled-ab bs32 run shows volume **under-converting** (volume predicts −2.0…−2.2 ms of comm-active; measured only −0.75…−0.95 ms) because decode-size HT comm is latency/sync-bound on this PCIe box — the rest of the benefit surfaces as the idle/bubble reduction of §3.3. Effective baseline bandwidth rises 0.56–0.58 → 0.87–0.92 GB/s from bs32 to bs256, i.e. comm moves from latency-bound toward volume-bound — exactly where the router's remote fraction reduction pays.

**SM-contention relief.** The overlap-band reduction is *not* per-row compute work: in the controlled-ab humaneval study, per-expert assignment aggregates are identical (Σ per-expert \= 1538.3 in both arms), every compute-kernel count is identical, and fused\_moe GEMM time is unchanged (−0.4%). The entire reduction sits in the comm-compute overlap window, where the overlapped shared-expert GEMMs run −29% and act\_and\_mul −15% faster once the concurrent DeepEP kernels (dispatch −34%, combine −25%, tracking the volume cut) stop occupying SMs. This is the −2.0 ms (gsm8k) / −10.5 ms (humaneval) SM-relief term in the sweep waterfalls, and it is unique to deepseek because only deepseek overlaps a shared-expert GEMM with the all-to-all.

---

## 4\. Generalization across models and datasets

![][image6]
![][image7]![][image8]

**Figure 4\.** Cross-model large-batch breakdowns, bs256 gsm8k (fwd). (a) qwen (m26): comm ≈73% of step, fully exposed (no overlap band). (b) mixtral (m5): compute-heavy (large orange band ≈31% of step).

**The large-batch comm win holds across all three models, and its size tracks the baseline exposed-comm fraction**, which is architectural (baseline segments from [`breakdown_segments.csv`](https://drive.google.com/file/d/1j-OuHFrXB5sLQy64dFu9eQUdI1a22An1/view?usp=drive_link), fwd, selected m):

| Model | exposed comm (comm-only) | overlap | compute-only | ⇒ exposed-comm fraction |
| :---- | :---- | :---- | :---- | :---- |
| deepseek gsm8k bs256 | 33.40 ms | 29.70 ms | 15.67 ms | ≈35% (≈30 ms comm hidden by overlap) |
| qwen gsm8k bs256 | 108.84 ms | 0.00 ms | 23.81 ms | ≈73% (nothing hidden) |
| mixtral gsm8k bs256 | 102.28 ms | 0.00 ms | 51.96 ms | ≈61% (compute ≈31%) |

- **qwen** has no shared-expert overlap, so its comm is almost fully exposed (≈73% of the step) and nearly the entire comm reduction is exposed-comm time. At the selected m26, qwen posts −19.33 ms (−13.0%) on gsm8k and −30.39 ms (−20.2%) on humaneval; its waterfall is essentially all comm (gsm8k bs256: Δcomm −22.32 ms, SM-relief 0, routing \+2.00 ms — the largest routing cost, from qwen's many experts; [`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=drive_link)).
- **mixtral** is compute-heavy (compute-only ≈31% of a 168 ms step), so comm is a smaller share (≈61%) but still large; wins are solid and grow with pool width m: gsm8k bs256 m3/m4/m5 \= −12.73/−18.97/−23.46 ms, humaneval \= −15.28/−25.18/ −28.44 ms ([`sweep_delta_wall.csv`](https://drive.google.com/file/d/1pHkxJrdmoQfUiseww-0ikWrs-CTrT-QU/view?usp=drive_link)).
- **deepseek** hides ≈30 ms of comm under its shared-expert overlap (only ≈35% exposed), so its comm win is moderate, but it uniquely recovers the SM-relief term (§3.4).

**Humaneval across models (Figure 5).** Humaneval yields larger win for every model because LASER reaches a lower remote fraction on it, so more comm is eliminable.

![][image9]
![][image10]![][image11]![][image12]

**Figure 5\.** (a) deepseek/humaneval bs256 breakdown (fwd) — large comm \+ overlap bands both shrink. (b) qwen/humaneval bs256 breakdown (fwd) — comm ≈72% of step, fully exposed, giving a −30.4 ms/step win at the selected m26. (c) mixtral/humaneval bs256 breakdown (fwd) — compute-heavy but a solid comm win (−28.4 ms/step at the selected m5).

**Remote-fraction explanation ([`assignment_rf.csv`](https://drive.google.com/file/d/16yj67JtEGd6-6ZU8d9ioA1le2aONYl3N/view?usp=drive_link)).** The baseline remote-fraction (RF) is pinned at ≈0.500 for every config because EP=2 makes essentially every token span both ranks. LASER lowers it to ≈0.29–0.42 depending on model/dataset/m. Within each model, **humaneval reaches a lower LASER RF than gsm8k → a larger comm win**. RF also falls with pool width m (more assignment freedom), e.g. mixtral gsm8k m3/m4/m5 → 0.414/0.377/0.364, matching the m-ordered wins above. Lower LASER RF ⇒ larger comm win is the consistent driver.

**qwen's missing small-batch win (Figure 4).** Unlike deepseek, qwen and mixtral get **no** small-batch gain. At the selected m26, qwen is slightly *slower* at bs32 (+2.82 ms gsm8k, \+0.96 ms humaneval; Table 1), and its bs32 waterfall shows why: Δcomm is favorable (−2.22 ms) but the \+1.77 ms LASER routing-kernel cost plus a \+2.71 ms idle term outweigh it ([`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=drive_link), qwen-gsm8k-bs32-m26 fwd). The small-batch idle win is deepseek-specific: it depends on the baseline routing being *expensive* on the host (deepseek's top-6-of-64 chain), whereas qwen/mixtral baseline routing is already cheap and they are latency/compute-bound at bs32 — mixtral's bs32 step is dominated by expert compute (compute-only ≈41.6 ms of a 78.9 ms step, ≈53%; [`breakdown_segments.csv`](https://drive.google.com/file/d/1j-OuHFrXB5sLQy64dFu9eQUdI1a22An1/view?usp=drive_link)), so its Δwall is \~flat (−0.5…−1.2 ms across m).
![][image13]
![][image14]![][image15]

**Figure 6\.** qwen/mixtral gsm8k bs32 breakdown (fwd). LASER’s routing cost makes the step marginally slower, and the marginal communication reduction is outweighed by exposed fixed host-launch and cross-rank synchronization latency.

**Per-step robustness ([`cdf_summary.csv`](https://drive.google.com/file/d/1zsAJQTvA4etQZ9ft4ZcT0rI3D60aHhn2/view?usp=drive_link)).** The deltas are not driven by outlier steps: 90.1–99.6% of individual decode steps are faster across the bs256 forward configs (79.8–99.6% including the reverse legs; min is mixtral-humaneval-bs256-m3 rev), and the fwd/rev symmetry holds throughout (Table 1 rev column; e.g. qwen/humaneval bs256 fwd −30.39 vs rev −27.50; deepseek/gsm8k bs256 fwd −10.61 vs rev −11.53).

![][image16]![][image17]

**Figure 7\.** (a) Per-step Δwall CDF, deepseek/gsm8k bs256 — mass concentrated at the mean, 96.4% of steps faster. (b) Per-step Δwall CDF, qwen/humaneval bs256 — 98.4% of steps faster.

---

## 5\. Artifacts & companion CSVs

[**Figures**](https://drive.google.com/drive/folders/1GDeNtptLcGkT4G0cFGVBYVKeseQ-Aztb?usp=sharing).

CSVs:

- [**`sweep_delta_wall.csv`](https://drive.google.com/file/d/1pHkxJrdmoQfUiseww-0ikWrs-CTrT-QU/view?usp=drive_link)** — all 36 configs: baseline wall, Δwall fwd/rev, %E2E, validity.
- [**`breakdown_segments.csv`](https://drive.google.com/file/d/1j-OuHFrXB5sLQy64dFu9eQUdI1a22An1/view?usp=drive_link)** — per (config, direction, router) exclusive segments (compute-only, overlap, comm-only, MoE-glue, idle, non-MoE) \+ wall±CI.
- [**`waterfall_terms.csv`](https://drive.google.com/file/d/1mKv9sXyQjCO3G83yUbrmI-_aNhDr9qS2/view?usp=drive_link)** — per (config, direction) the 8 waterfall terms \+ residual.
- [**`assignment_rf.csv`](https://drive.google.com/file/d/16yj67JtEGd6-6ZU8d9ioA1le2aONYl3N/view?usp=drive_link)** — baseline vs LASER assignment remote-fraction (p50) and reduction, per config.
- [**`cdf_summary.csv`](https://drive.google.com/file/d/1zsAJQTvA4etQZ9ft4ZcT0rI3D60aHhn2/view?usp=drive_link)** — per bs256 (config, direction): n\_steps, mean Δwall, % steps faster.