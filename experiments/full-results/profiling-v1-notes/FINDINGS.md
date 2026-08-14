# Profiling sweep findings log

Running notes on gate-valid results that need more than a table row.
(Cross-config tables are assembled at sweep end; per-config artifacts in
each m-dir.)

## mixtral-gsm8k-large m=3: LASER comm-only is SLOWER (+27.2/+28.1 ms/step)

Valid in both replay directions (forward re-gated with trim-tail 3: one
tail-drain step mismatched). Δwall ≈ Δcomm_only (+27.1/+27.8) — purely a
comm effect. Facts from the artifacts:

- Wire volume DOWN: remote token-copies −1.9k/step/rank, remote fraction
  0.499 → 0.444; recv rows 809 → 778 per layer-step.
- Per-expert aggregate load UNCHANGED (shares 0.25 ± 0.01 both runs; mean
  max-expert share 0.335 → 0.326).
- Inter-rank dispatch-start skew tiny and IMPROVED (0.064 → 0.031 ms);
  notify faster (43 → 30 µs/launch).
- Identical kernel counts (18432), but per-launch duration UP:
  intranode::dispatch 1341 → 1712 µs (+28 %), combine 1608 → 1992 µs
  (+24 %).

I.e., the DeepEP HT copy kernels themselves became less efficient per
token under the m=3 assignment despite moving less data on a balanced
load. Leading hypothesis: the LASER-altered token→expert assignment
pattern degrades copy coalescing / channel utilisation inside the
intranode kernels on this cross-NUMA PCIe box; proving it needs a DeepEP
microbenchmark with controlled assignment patterns (out of scope for the
sweep). UPDATE (m=4 landed): +27.22 ms, valid both directions — same magnitude as
m=3, so the regression is NOT pool-width-dependent: it is systematic for
mixtral + LASER comm-only at bs512 on this box (top-2-of-8, 4 experts/
rank, cross-NUMA PCIe). The prior serving observation
([mixtral-commonly-m5-highload-collapse]: m=5 collapses to baseline at
high load, m=4 robust) was measured at serving concurrency ~32-64, i.e.
the SMALL-batch regime here (where we see −0.2..−1.2 ms, consistent);
the bs512 regression is a new, larger-batch regime those benches never
reached.

FINAL (cell complete): m3 +27.2, m4 +27.2, m5 +39.0 ms — all valid both
directions. The floor (+27) is m-independent; the widest pool (m5, most
assignment freedom) adds another +12 ms, consistent with the
copy-coalescing hypothesis (more deviation from the natural top-k
assignment → more scattered send/recv patterns) and with the serving-time
m=5 fragility. ## mixtral: the large-batch sign FLIPS between cells

Full mixtral picture (all valid both directions; m5-humaneval-large
reversed re-gated with tail-trim 3 after a single tail-drain step):

| cell | m3 | m4 | m5 |
|---|---|---|---|
| gsm8k bs32      | −0.19 | −0.67 | −1.16 |
| humaneval bs32  | −0.58 | −0.49 | −0.73 |
| gsm8k bs512     | **+27.2** | **+27.2** | **+39.0** |
| humaneval bs256 | **−10.9** | **−19.5** | **−23.8** (rev −26.3) |

So the bs512-gsm8k regression is NOT "mixtral at large batch" generally:
at bs256-humaneval LASER gives large, m-increasing GAINS. The two cells
differ in BOTH batch size (512 vs 256) and dataset, so the regression's
trigger (DeepEP HT copy-efficiency collapse at 512 seqs/rank vs routing
distribution) is confounded. Post-sweep probe queued: one
mixtral-gsm8k-bs256 cell to split the confound. PROBE RESULT (mixtral-gsm8k-bs256-m5, valid both directions): −22.9/−21.1
ms — matches humaneval-bs256. **The regression is a batch-size cliff
(between 256 and 512 seqs/rank), not a dataset effect.** Operational: cap
mixtral comm-only at ~256 seqs/rank on this box. Root cause (why DeepEP
intranode per-launch copy efficiency collapses under the LASER assignment
pattern only at 512) still needs a DeepEP microbenchmark with controlled
assignment patterns — the one open mechanism question of the sweep.
