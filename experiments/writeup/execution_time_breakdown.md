# Execution Time Breakdown

We attribute LASER's decode-step speedup to physical GPU states under a
workload-controlled comparison against a top-k baseline. The profiled policy is
**LASER comm-only + locality**, which routes each token toward experts local to
its owner rank to cut cross-GPU all-to-all traffic. Measurements are on
2× NVIDIA RTX PRO 6000 Blackwell (96 GB, no NVLink; the two GPUs sit on different
NUMA nodes, so DeepEP "intranode" P2P crosses the socket interconnect over PCIe),
serving DP=2 + EP=2 with DeepEP high-throughput all-to-all in eager mode.

**Method.** Baseline and LASER replay the *same* recorded decode token stream
(forced-token replay), so both arms execute step-identical work and differ only
in routing policy. Each Nsight Systems trace is decomposed per decode step and EP
rank into **mutually exclusive** states: DeepEP-HT comm runs on its own CUDA
stream, so a naive kernel-time sum double-counts comm that overlaps expert
compute — instead every nanosecond of GPU time is assigned to exactly one of
{expert compute, comm∩compute overlap, exposed comm incl. spin-wait, routing/MoE
glue, idle, non-MoE}. Deltas are paired means over ranks in both directions
(fwd = baseline-recorded tokens, rev = LASER-recorded). All 36 configs passed
every validity gate (equal step counts, per-step token identity, non-MoE
kernel-CRC match, Δnon-MoE ≈ 0, zero preemptions) in both directions, and each
attribution closes to a 0.000 ms residual (REPORT.md). DeepEP kernels spin-wait
on the peer, so per-rank comm splits are not individually meaningful — the
physical quantity is the cross-rank comm sum.

**Two regimes (Figure 1).** The mechanism flips with decode batch size. At small
batch (32 seqs/rank) the step is host-paced and the win surfaces as **reclaimed
GPU idle** with comm flat: deepseek/gsm8k falls 57.40 → 51.07 ms (−6.33 ms,
−11.0% E2E), the idle band shrinks 26.88 → 20.89 ms, and exposed comm barely
moves (−0.2 ms; Fig. 1a). At large batch (256 seqs/rank) the GPU is saturated and
the win is a genuine **communication-volume reduction**: the same cell falls
93.68 → 83.07 ms (−10.61 ms, −11.3%) with exposed comm 33.40 → 24.46 ms (Fig. 1b).
The effect grows on work where LASER can eliminate more comm: deepseek/humaneval
bs256 falls 97.70 → 76.69 ms (−21.00 ms, −21.5%), exposed comm 34.19 → 22.74 ms
(numbers_fwd; the driver is a lower LASER remote-fraction, not a more
comm-exposed baseline — see Generalization).

**Attribution (Figures 2–3).** The exclusive decomposition accounts for the
large-batch win term by term with zero residual. For deepseek/gsm8k bs256 the
−10.61 ms splits as: exposed comm-kernel time −8.9 ms (dominant); SM-contention
relief −2.0 ms (shorter DeepEP kernels stop stealing SMs from the overlapped
shared-expert GEMMs); expert compute −0.1 ms; **LASER's added routing-kernel cost
+0.8 ms**; MoE glue +0.0 ms; idle −0.4 ms (waterfall_fwd). LASER is thus not free,
but the comm reduction dominates. On comm-exposed work both comm terms grow: for
deepseek/humaneval bs256, comm −11.5 ms and SM-relief −10.5 ms, routing +1.1 ms
(Fig. 3).

**Generalization and architecture (Figure 4).** The large-batch comm win holds
across models, and its size tracks the baseline **exposed-comm fraction**, set by
architecture. qwen (fine-grained, no shared-expert overlap) leaves comm almost
fully exposed — ≈73% of the step (Fig. 4a) — so nearly the entire reduction is
exposed-comm time and qwen posts the largest wins overall: at the selected m26,
gsm8k improves by −19.33 ms (−13.0%) and humaneval by −30.39 ms (−20.2%).
mixtral (large dense experts) is compute-heavy (compute ≈31%, comm ≈61%), so
comm is a smaller share but still a solid win at the selected m5: gsm8k bs256
−23.46 ms (−13.9%) and humaneval −28.44 ms (−16.5%; Fig. 4b).
deepseek's shared-expert overlap hides ≈30 ms of comm, leaving only ≈35% exposed,
so its win is moderate but uniquely gains the SM-relief term. The trend also
holds within each model: humaneval beats gsm8k, tracking humaneval's lower LASER
remote-fraction (deepseek 0.31 vs 0.39; qwen 0.30 vs 0.37 — more achievable
locality; assignment_rf.csv, baseline remote-fraction pinned at ≈0.500 since EP=2
makes every token span both ranks). Results are direction-robust: rev deltas
match fwd in sign and comparable magnitude for all 12 cells (Table 1), and
90.5–99.6% of individual large-batch steps are faster (fwd 91.7–99.6%;
cdf_summary.csv).

**Boundaries.** Two costs are permanent: at small batch LASER never removes the
≈9.14 ms/step DeepEP dispatch spin-wait floor (router-independent at bs32; at
bs512 it scales and differs between arms), and it adds a +0.2…+2.2 ms routing
kernel (largest on qwen, ≈+0.2 ms on mixtral; waterfall_terms.csv). The
small-batch idle win is deepseek-specific — qwen is slightly *slower* at bs32
(+2.82 ms) and mixtral is nearly flat (−1.15 ms), their baseline routing already cheap
and they latency/compute-bound there. One regime is out of scope: in an
earlier bs512 sweep mixtral comm-only *regressed* +27…+39 ms/step — a DeepEP
intranode copy-efficiency cliff between 256 and 512 seqs/rank (profiling-v1-notes)
— so we cap mixtral comm-only at ≤256 seqs/rank on this box and flag the
copy-efficiency microbench as future work.

---

**Figure 1.** Exclusive decode-step time (ms), baseline vs LASER, forward
direction, deepseek/gsm8k. Segments bottom→top: expert compute not overlapped
(solid orange); comm∩compute overlap (light blue with diagonal hatch — present
for deepseek only; qwen/mixtral have no shared-expert overlap so this band is
absent); comm kernels incl. spin-wait (solid dark blue); routing + MoE glue
(green, thin — the dotted green sub-band is LASER's added routing-kernel cost);
idle/uncovered (white cross-hatch); non-MoE (solid grey, top). The short black
dotted tick across each LASER bar marks the predicted top of the full
comm-active stack (overlap plus comm-only), from the measured wire-byte change
at baseline effective bandwidth. **(a)** bs32: the idle band shrinks while comm
is ~flat — the small-batch, host-paced regime.
**(b)** bs256: the comm band shrinks — the large-batch, volume-bound regime.

[insert figures/breakdown_legend.png — shared key for all breakdown panels]

[insert figures/fig1a_deepseek_gsm8k_bs32_breakdown.png]

[insert figures/fig1b_deepseek_gsm8k_bs256_breakdown.png]

**Figure 2.** Term-by-term attribution of the deepseek/gsm8k bs256 large-batch
win (fwd), from baseline (93.7 ms) to LASER (83.1 ms). Exposed comm −8.9 ms
dominates; SM-contention relief −2.0 ms; expert compute −0.1 ms; LASER
routing-kernel cost +0.8 ms; MoE glue +0.0 ms; idle −0.4 ms; non-MoE −0.0 ms;
residual −0.000 ms. The x-axis names every term.

[insert figures/fig2_deepseek_gsm8k_bs256_waterfall.png]

**Figure 3.** Waterfall attribution of deepseek/humaneval bs256 (fwd). Exposed
comm and SM-contention relief are near-equal and together dominate the win.

[insert figures/fig3_deepseek_humaneval_bs256_waterfall.png]

**Figure 4.** Cross-model large-batch breakdowns at bs256 (gsm8k, fwd), same key
as Figure 1. **(a)** qwen (m26): comm is ≈73% of the step and fully exposed (no
overlap band) — the comm band shrinks the most in absolute terms. **(b)** mixtral
(m5): compute-heavy (large orange band, ≈31% of the step); comm is a smaller
share but still shrinks for a solid win.

[insert figures/fig4a_qwen_gsm8k_bs256_breakdown.png]

[insert figures/fig4b_mixtral_gsm8k_bs256_breakdown.png]

**Figure 6.** Cross-model small-batch breakdowns at bs32 (gsm8k, fwd), same key
as Figure 1. **(a)** qwen (m26): the comm saving is offset by routing cost and
additional uncovered GPU gaps, making the step 2.82 ms slower. **(b)** mixtral
(m5): expert compute dominates and is unchanged; lower comm is mostly replaced
by uncovered gaps, leaving a modest 1.15 ms win.

[insert figures/fig6a_qwen_gsm8k_bs32_breakdown.png]

[insert figures/fig6b_mixtral_gsm8k_bs32_breakdown.png]

---

**Table 1.** Per-step decode wall delta (LASER − baseline, ms) at the selected
pool width per model (deepseek m22, qwen m26, mixtral m5), both replay
directions. Baseline wall and %E2E from per-config numbers files; Δwall from
REPORT.md. Full per-m data in `sweep_delta_wall.csv`.

| Model | Dataset | seqs/rank | Baseline (ms) | Δwall fwd (ms) | %E2E fwd | Δwall rev (ms) |
|---|---|---|---|---|---|---|
| deepseek | gsm8k | 32 | 57.40 | −6.33 | −11.0% | −7.25 |
| deepseek | gsm8k | 256 | 93.68 | −10.61 | −11.3% | −11.53 |
| deepseek | humaneval | 32 | 57.80 | −8.06 | −13.9% | −6.27 |
| deepseek | humaneval | 256 | 97.70 | −21.00 | −21.5% | −20.24 |
| qwen | gsm8k | 32 | 86.86 | +2.82 | +3.2% | +4.14 |
| qwen | gsm8k | 256 | 148.37 | −19.33 | −13.0% | −18.96 |
| qwen | humaneval | 32 | 85.97 | +0.96 | +1.1% | +4.01 |
| qwen | humaneval | 256 | 150.56 | −30.39 | −20.2% | −27.50 |
| mixtral | gsm8k | 32 | 78.94 | −1.15 | −1.5% | −1.11 |
| mixtral | gsm8k | 256 | 168.28 | −23.46 | −13.9% | −22.13 |
| mixtral | humaneval | 32 | 79.00 | −1.12 | −1.4% | −1.72 |
| mixtral | humaneval | 256 | 172.42 | −28.44 | −16.5% | −26.73 |
