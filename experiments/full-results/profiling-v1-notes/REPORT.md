# Controlled profiling sweep: 3 models × all m-values × 2 datasets × 2 batch sizes

2026-08-11. Full workload-controlled (forced-token replay) router A/B sweep
via `run_profiling.py`: {deepseek-moe-16b, Mixtral-8x7B-FP8, Qwen3-30B-A3B}
× candidate m-values {22,26,30} (deepseek/qwen; max_candidates 32) and
{3,4,5} (mixtral; max_candidates 6) × {gsm8k, humaneval} × {32 seqs/rank,
512 (gsm8k) / 256 (humaneval) seqs/rank}. Every m-config ran SYMMETRICALLY
(forward = replaying baseline-recorded tokens, reversed = replaying
LASER-recorded tokens). **All 36 m-configs plus the confound probe are
validity-gate-clean in both directions** (step counts, per-step tokens,
attention-kernel workload signature, router-independent Δnon-MoE, zero
preemptions; head/tail trims 4/2 absorb the racy chunked-prefill flight,
recorded per-config in paired.json). Per-config artifacts (paired JSON,
per-step CSVs, kernel maps, summaries, gzipped sidecars) live in each
`<model>-<dataset>-<size>-m<K>/` directory; raw traces were reclaimed
after valid analysis (disk) and are exactly reproducible via the harness.

Full numbers: `results_table.md`. Δ values are mean per-step ms
(LASER − baseline, decode steps, ranks pooled; negative = LASER faster).

## Headline structure

| regime | deepseek (top-6/64) | qwen (top-8/128) | mixtral (top-2/8) |
|---|---|---|---|
| small batch (32/rank) | **−6.5…−8.2** | +0.3…+3.9 | −0.2…−1.5 |
| large batch | **−18.9…−22.6** | **−24.2…−39.1** | humaneval-256: **−10.9…−26.3**; gsm8k-256 (probe): **−21.1…−22.9**; gsm8k-512: **+23.4…+39.0** |

1. **Large batch is the volume-bound regime and LASER's win regime.** For
   the high-fanout models the gain is carried almost entirely by exposed
   comm kernels (Δcomm_only ≈ Δwall; qwen's Δcomm even exceeds Δwall with
   the difference paid to routing glue), scaling with the measured wire-
   volume reduction — the bandwidth-bound story from the deepseek deep-dive
   (FOLLOWUP.md) generalises to qwen unchanged.
2. **Small-batch gains exist only where the baseline router was
   host-inefficient.** deepseek's −7 ms/step is the host-side
   routing-implementation effect (its baseline top-k chain launches ~6
   ops/layer; see `analyze_cpu_blocking.py` decomposition). qwen and
   mixtral baselines already use fused single-kernel gating, so there is no
   host win; their comm kernels DO shrink (−2…−4 ms) but LASER's own
   routing/glue overhead eats it: net ≈0 (mixtral) to slightly negative
   (qwen +0.3…+3.9 — worst for wider pools at 48 layers × 128 experts).
3. **The one regression is a batch-size cliff, not a dataset effect.**
   mixtral gsm8k at 512 seqs/rank: +27/+27/+39 ms (m=3/4/5), valid both
   directions — while the SAME model+dataset at 256 seqs/rank (full
   m-sweep, all valid) gains −13.3/−19.7/−22.9 (fwd; rev −12.8/−19.1/
   −21.1), matching humaneval-256's m-trend almost exactly.
   Kernel-level: identical launch counts, balanced expert loads, improved
   skew, 11 % less wire volume, yet each DeepEP dispatch launch +28 % and
   combine +24 % slower — a per-launch copy-efficiency collapse under
   LASER's assignment pattern that engages between 256 and 512 seqs/rank
   for mixtral's top-2-of-8 geometry on this cross-NUMA PCIe box.
   Root-causing it needs a DeepEP microbenchmark with controlled
   assignment patterns (queued as follow-up in FINDINGS.md).

## Operational guidance derived (this box: DP=EP=2, HT, PCIe)

- deepseek-class (many experts, multi-op baseline routing): enable LASER
  comm-only at every batch size; m-insensitive within the tested range.
- qwen-class: enable at large per-rank batches (−24…−39 ms, m=30 best at
  gsm8k); at small batches it costs ~1–4 ms/step — gate on batch size.
- mixtral-class (top-2, few experts): enable up to ~256 seqs/rank
  (−11…−26 ms, wider m better); DISABLE (or cap batch) beyond — the bs512
  regression is large, m-worsening, and direction-robust.

## Provenance / method

- Harness: `run_profiling.py` (resumable, disk-guarded, shared baseline
  stages per cell) → `run_controlled_ab.py` (symmetric directions default)
  → `analyze_time_breakdown.py --paired` (interval-correct, exact
  accounting, validity gates). Gate hardenings added during the sweep and
  re-applied to affected configs: attention-only workload signature
  (mixtral's baseline renorm kernels leaked into the broad non-MoE CRC),
  router-independent Δnon-MoE gate groups (qwen's LASER glue leaked in),
  rank pairing before trims. One cell (qwen-gsm8k-small) was partially
  re-run after an operator error deleted its shared baseline trace
  mid-cell; its final numbers come from the re-run and pass all gates.
- Mechanism references: `experiments/controlled-ab/FOLLOWUP.md` (deepseek
  deep-dive: host-routing vs volume vs SM-contention attribution),
  `FINDINGS.md` (mixtral regression detail), `plots/paper/` (figures).
