# LASER routing-stats sidecar — EAGER cells only

Copied 2026-09-10 from `/n/netscratch/yu_lab/Lab/hyizhan/profiling/` (originals
left in place). Fractions extracted with `~/analysis/read_laser_stats.py`.

WHAT IS AND IS NOT HERE
  Only cells served with `-O.cudagraph_mode=NONE`. Graph-captured cells are
  EXCLUDED because under capture ~95% of recorded assignments land on expert 0,
  which makes the sidecar's fractions meaningless.
  * `deepep-ll-qwen4x2-commtail-43589661` is dropped ENTIRELY — no cudagraph
    flag on any of its 3 serve commands, so it ran with graphs on. It was the
    only campaign with a clean vanilla/comm/comm_tail split, so that comparison
    is not available in eager form.
  * `laser-graph-vs-eager-*` contributed only their `eager/` cell; the
    `graphs/` and `graphs_strict/` cells were left behind.
  * 44159557/44159558 print `CUDAGRAPHS=ON` in their log banner. That banner is
    WRONG — all 20 of their serve commands carry `-O.cudagraph_mode=NONE`.
    Verified before copying.

VANILLA IS EMPTY BY CONSTRUCTION
  Every `vanilla/` directory is empty. The sidecar hooks LASER layers only, so a
  no-LASER arm emits no records at all. This is the same one-sided property that
  makes the sidecar a tax on the LASER arm (+5.6 ms/step at ar=6 falling to
  +0.4 ms by ar=54) and the reason it is off in all wall-clock runs. The
  baselines quoted below are the ANALYTIC top-k values from the geometry, not
  measurements: remote 0.8750 at EP8; inter-node 0.5000 at n2x4, 0.7500 at n4x2.

## qwen-n2x4-eager-44162416-gsm8k

n2x4 (2 nodes x 4), gsm8k — top-k baseline: remote 0.8750, inter-node 0.5000

| arm | local | remote | intra-node | INTER-NODE | inter/remote |
|---|---|---|---|---|---|
| comm015 | 0.2817 | 0.7183 | 0.6020 | 0.1163 | 0.1619 |
| comm030 | 0.1871 | 0.8129 | 0.4773 | 0.3356 | 0.4129 |
| vanilla | — | — | — | — | — (empty: no LASER layers) |

## qwen-n4x2-eager-oracle-44159558-gsm8k

n4x2 (4 nodes x 2), gsm8k — top-k baseline: remote 0.8750, inter-node 0.7500

| arm | local | remote | intra-node | INTER-NODE | inter/remote |
|---|---|---|---|---|---|
| comm015 | 0.2833 | 0.7167 | 0.2772 | 0.4396 | 0.6133 |
| comm015_oracle | 0.2794 | 0.7206 | 0.2724 | 0.4482 | 0.6220 |
| comm030 | 0.1886 | 0.8114 | 0.1865 | 0.6248 | 0.7701 |
| comm030_oracle | 0.2449 | 0.7551 | 0.2399 | 0.5152 | 0.6823 |
| vanilla | — | — | — | — | — (empty: no LASER layers) |

## qwen-n4x2-eager-oracle-44159557-humaneval

n4x2 (4 nodes x 2), humaneval — top-k baseline: remote 0.8750, inter-node 0.7500

| arm | local | remote | intra-node | INTER-NODE | inter/remote |
|---|---|---|---|---|---|
| comm015 | 0.2836 | 0.7164 | 0.2778 | 0.4386 | 0.6123 |
| comm015_oracle | 0.2778 | 0.7222 | 0.2715 | 0.4507 | 0.6240 |
| comm030 | 0.1964 | 0.8036 | 0.1943 | 0.6094 | 0.7583 |
| comm030_oracle | 0.2381 | 0.7619 | 0.2352 | 0.5267 | 0.6913 |
| vanilla | — | — | — | — | — (empty: no LASER layers) |

## graph-vs-eager probe — eager cell only

Single node, ep_size=2, so inter-node is trivially 0 and only `remote` is
informative (top-k baseline 0.5000 at EP2).

| job | local | remote |
|---|---|---|
| 43616466 | 0.6651 | 0.3349 |
| 43684164 | 0.6653 | 0.3347 |
| 43693845 | 0.6656 | 0.3344 |
