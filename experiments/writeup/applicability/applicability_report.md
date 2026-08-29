# LASER applicability report — whether to use LASER, and which variant

Audit-derived decision rules for deploying **LASER comm** (comm-only + locality,
including **comm-tail**) and **LASER load** (post-balancing-only), with the
evidence behind each rule and its current confidence. Companion documents:
[`profiling_report.md`](../profiling/profiling_report.md) (where LASER comm's
decode win comes from), [`comm_tail_report.md`](../comm_tail/comm_tail_report.md)
(scale-out behavior), [`load_vs_comm_report.md`](../load_vs_comm/load_vs_comm_report.md)
(mechanism separation). The validation campaign that closes this report's open
rules is specified in [`experiment_plan.md`](experiment_plan.md).

**Status (2026-08-29):** rules R1–R8 are falsifiable predictions; the local
(Tier-A) validation campaign has run. R1 is code-enforced **and
conformance-tested** (E0). R2's threshold is **measured** — a 96–192
seqs/rank crossover band per model×dataset (E1a; serving-knee mapping E1b in
flight). R3 is **back-tested** at 94–100% sign agreement excl. documented
artifacts, including out-of-sample E1a cells (E2). R4's break-even is
**bounded to (0.08, 0.162)** with 0.15 as the operating threshold
(E3-partial). E9's EPLB interaction is **answered from recorded data**
(axis-dependent, §4). R7's composition is **locally verified functional**
(E6a smoke; its cost matches the independently measured pb stage cost), and
E4's local prep is done — pb stage cost is model-dependent (deepseek ≈ free,
qwen +8–14 ms/step under forced firing). R5 (load variant at real EP ≥ 8 on
natural traffic) and R6's wall-time validation remain **open —
cluster-gated** (E4/E5/E6b), E7 accuracy is **skipped by direction**, and
E8 is designed but not run. Every Tier-A item in the plan is now either
completed or explicitly dispositioned.

---

## 1. The two algorithms, one accuracy contract

Both variants share the stage-1 candidate contract (CUDA op
`csrc/moe/laser_routing_kernels.cu`; Triton fallback
`fused_moe.py::_laser_routing_kernel`): per token, compute baseline top-k, admit
experts with score ≥ `t_fix · s(1)` (∪ baseline top-k), cap at `C`, subsample to
`m`. Every reassignment stays inside that pool, so `t_fix` alone bounds the
score mass at risk; with the campaign convention `epsilon_high = 1` the pool is
built for every token.

- **LASER comm** re-sorts the pool by score minus a tier-separated locality
  cost (binary local/remote on one node; local/intra/inter tiers auto-enabled
  multi-node, `layer.py::_laser_resolve_comm_tiers`), plus an incremental
  fan-out charge (`minimize_fanout`). **comm-tail** pins the strongest
  `round(0.75 · top_k)` slots to native routing and widens the pool for the
  tail (`t_fix` 0.02–0.05). Gain mechanism: fewer remote/inter-node bytes.
- **LASER load** (`post_balance_only`) keeps plain top-k assignment, then a
  rank-local hard rebalance inside the same op sheds slots (weakest first) from
  ranks above `ceil(cf · mean_rank_load)` into each token's pool, with atomic
  reserve/rollback capacity claims. Gain mechanism: removes the straggler
  rank's combine wait — skew, not bytes (best measured cell: −36.3% comm time
  with a −4.0 MB byte change, `load_vs_comm_report.md`).

A framing fact that shapes the accuracy rules: LASER **replaces** native
routing rather than wrapping it. `_setup_laser_routing` forces
`use_grouped_topk = False`, drops `e_score_correction_bias`, and accepts only
softmax/sigmoid scoring (`layer.py:2372-2401`). For models whose shipped router
uses expert groups or bias correction (DeepSeek-V3 style), even LASER's
"untouched" first stage differs from the native model.

## 2. Hard eligibility gates (code-enforced — R1)

These decide *can it run*, before any performance question. Each is enforced
(no-op, warning, or hard error) in the implementation; E0 in the plan pins them
with conformance tests.

| Gate | Requirement | Enforcement |
|---|---|---|
| EP size | `ep_size > 1` for pb-only and comm-tail (explicit no-ops otherwise); locality needs an EP `expert_map` | `config.py` docstrings + `layer.py` plan rebuild |
| Batch locality | post-balance needs rank-local routing (DeepEP HT/LL); force-disabled on union-batch backends (AgRs/naive with DP>1, PCP>1) | `layer.py:3778-3796`, warning |
| All-to-all kernels | locality cost vector filled only when `use_all2all_kernels` ∧ `expert_map` present; inert (loud warning) otherwise | `layer.py:3179`, `3222-3242` |
| MoE TP | single-launch fast path requires `tp_size == 1`; pb and comm-tail require the fast path | `layer.py:3722-3734` |
| CUDA op | freeze/stratified raise without it (Triton fallback would silently measure a different algorithm); hierarchical tiers degrade to binary on Triton | `layer.py:3746-3762`, `5000-5013` |
| Router type | grouped top-k / `e_score_correction_bias` overridden; softmax/sigmoid only | `layer.py:2379-2397` |
| Scale limits | `minimize_fanout` ≤ 128 locality ranks; full-occupancy kernel at C ≤ 16, reduced-occupancy to C ≤ 32, generic fallback beyond | `layer.py:3622`, `laser_routing_kernels.cu:59` |
| Model wiring | mixtral / qwen3_moe / deepseek_v2 / llama4 only | `laser_model_config.py` |

## 3. Decision rules and their evidence

**R1 — Gate check.** Any gate in §2 fails → vanilla top-k. *Backed by code;
E0 adds regression tests.*

**R2 — Load switch: the decode-batch crossover is a 96–192 seqs/rank band,
model×dataset dependent (E1a-measured, 2026-08-28).** Below the band every
arm is parity-to-loss; above it wins are deep and monotone until layout
effects bite. Measured crossovers (comm-only, DeepEP-HT, DP2+EP2, drift-gated
fwd/rev replays; full table in `experiment_plan.md` E1): deepseek (64, 128],
qwen-humaneval (96, 128], mixtral-gsm8k ≈ (96, 128], qwen-gsm8k (128, 192],
mixtral-humaneval (64, 96]. Deployment reading: **≥192 seqs/rank wins
everywhere measured (−6…−13% step); below 96 any win is ≤3 ms** —
humaneval-like traffic (lower reachable RF) crosses earlier than gsm8k-like.
The rule carries **two thresholds** (E1b, 2026-08-29): the *mechanism
crossover* above (fixed-batch step time) and the *serving switch-on* — the
TPOT knee under arrival load, which sits well below it because bursty decode
batches exceed the crossover intermittently and per-step savings compound
through queue feedback. Measured knees (restart-per-repeat, n=3):
qwen-gsm8k ar 6–8 (≈40–63 in-system seqs/rank), qwen-humaneval below ar 4
(wins at every tested rate); throughput gains lag TPOT (≈0 until ar 10).
Mixtral's serving knee is unresolvable at n=3 — the vanilla baseline arm
carries 15–17 ms repeat spreads while the LASER arm holds 0.5–3.3 ms — so
mixtral deployment claims rest on the controlled crossover. **Use the knee
to decide when to switch LASER on; use the crossover for mechanism claims.**
Footnote: the mixtral batch cap is dataset-dependent — at 384 the gsm8k win
collapses to −3.1 ms (bs512-cliff precursor) while humaneval grows to −23.8
→ E8 owns the explanation.

**R3 — Measure the three proxies before choosing.** Baseline EP-rank
imbalance (max/mean), remote-assignment fraction, and exposed-comm share of
step time, via the graph-safe `log_routing_stats` sidecar (never `log_metrics`,
which disables the fast path being measured) plus interval decomposition.
Direction is consistent everywhere measured (RF ↓ ⇒ comm win ↑ within every
model×dataset; pb gain requires skew), but the proxies' *quantitative*
predictive power has never been back-tested → E2.

**R4 — Comm variant needs exposed comm above a break-even measured to lie in
(0.08, 0.162) of step time (E3-partial, 2026-08-29), plus
volume-convertibility.** Across 30 load-sufficient drift-gated cells, comm
arms win at every measured share from 0.162 to 0.746, and the only sub-0.15
datum — the ≈8%-share CUDA-graphs point — regresses +2.5–5.8% despite traffic
converting ≈1:1 (`comm_tail_report.md` §6.2). No measurement exists between
8% and 16%, so **0.15 stays the operating threshold**; tightening it needs
the Tier-B low-share levers (E3, cluster). Share is a gate, not a multiplier:
above it, magnitude is set by conversion × ΔRF (mixtral at 0.70 share wins ≈
deepseek at 0.37). Convertibility remains backend-dependent: DeepEP-LL at
small decode batch is overhead-bound (dispatch+combine flat ≈7.3 ms across RF
0.40→0.50, `kernel_optimization/notes/perf_log.md`); on H200 heavy load,
70–85% of comm-only's delta is byte-model-explained
(`load_vs_comm_report.md`). Figure:
`writeup/applicability/figures/e3_comm_share_breakeven.pdf`.

**R5 — Load variant needs real rank imbalance (OPEN).** At EP=2, baseline
imbalance is 1.03–1.15, mostly under cap; pb almost never fires and costs
+1.4…+14.6 ms/step (all models/datasets except mixtral-humaneval, −1…−3.3;
`full-results/profiling-ht-pb-ep2-cf1p0`). At 32 ranks baseline imbalance is
1.98 (deepseek) / 3.55 (qwen) (`comm_tail_report.md` §7), and the best measured
pb cell (qwen-gsm8k, 2×4 H200, heavy decode) won −12.2% step. But the
synthetic-skew pilots were n=1 with mis-calibrated skew (mixtral won +3.68%
throughput; deepseek regressed −6.0…−6.9% with TPOT up to +51%), natural-traffic
pilots were near-flat, and pb's routing overhead is 3–4× comm's (+8.2–8.6
ms/step vs +2.1–2.4 on H200). **No repeated, accuracy-gated, natural-traffic pb
win at real EP ≥ 8 exists.** The rule's imbalance threshold τ (provisionally
max/mean ≥ ~1.3) is uncalibrated → E4.

**R6 — EP=2–4 single-node → comm-only suffices; multi-node / EP ≥ 4 →
comm-tail.** comm-only's inter-node cut halves per node doubling
(23.1% → 13.1% → 5.8% at 2→4→8 nodes; at served `t_fix = 0.3` only 9.0/64
deepseek experts qualify, an exact oracle bound), while comm-tail holds
33.0% → 31.1% → 27.7% — a 4.8× gap at 8 nodes (`comm_tail_report.md`). *The
decisions are production-op-exact, but multi-node wall-time validation is
missing → E5.*

**R7 — Both signals present → comm-tail + `post_balance: true` layered
(NEVER MEASURED).** The op supports pb on any assignment mode, and the
mechanisms are distinct (bytes vs skew); LL evidence shows comm moves can
*raise* imbalance (m=9: RF 0.498→0.452 while imbalance 0.100→0.145), which pb
should recover. Risk: pb's least-loaded-rank destination policy can undo
locality (RF ↑ post-balance) — the sidecar's pre/post-balance counters and the
`post_balance_accuracy_first` policy exist to quantify/mitigate → E6.

**R8 — Accuracy gate always.** A setting ships only if exact-setting lm-eval
stays at top-k parity (worst-task absolute delta ≤ 0.03, the bar used in
`comm_tail_report.md`; predeclare before running). Known passing points:
comm-tail unified setting (freeze 0.75·top_k, `t_fix` 0.02–0.05) at −0.021 /
−0.013 worst-task (deepseek/qwen); pb cf 1.0 at MMLU −0.0006. Known failure
mode: freeze as a *count* (qwen −0.049). Models with grouped/bias-corrected
native routers need the full matrix rerun, not spot checks (§1). *The
README §6.2 matrix is still mostly TBD → E7.*

## 4. Amplifiers and dampers (second-order factors)

Factors that shift magnitudes within a rule rather than flipping it:

- **Model routing architecture.** `top_k` bounds per-move damage and comm-tail
  granularity (qwen 8 / deepseek 6 cheap tails; mixtral 2 freezes only 1 slot;
  llama4 `top_k = 1` resolves to freeze 0 — comm-tail degenerates). Expert
  granularity sets pool needs: qwen (128 experts) has ~0 gain at C=16 and an
  RF knee at m≈22 vs deepseek's m≈16.
- **Exposure/overlap.** DeepSeek's shared-expert GEMM hides ~64% of comm (less
  to save, but a −7.7…−7.9 ms SM-contention relief term appears); qwen's comm
  is ~75% exposed → largest % wins.
- **Workload shape.** HumanEval consistently reaches lower LASER RF and wins
  bigger than GSM8K at matched settings; reachable RF is workload-dependent.
- **EPLB — axis-dependent, not a uniform damper (E9, measured EP2 +
  simulated EP4/8).** On the *load* axis the levers fight: EPLB spreads
  tokens, locality concentrates them — at EP=2 comm+EPLB is never the best
  arm, and deepseek additionally pays the shared-expert-overlap disable
  (#28377). On the *comm* axis at scale they stack: replicated hot experts
  become local to more nodes, and comm+EPLB cuts inter-node assignment to
  0.349/0.287 (deepseek/qwen) vs comm-only's 0.401/0.400 in EP8 replay.
  pb is the EPLB-off load lever; under EPLB it is redundant (attribution is
  EP-exact since `dd004af3e`, accuracy-neutral). Details in
  `experiment_plan.md` E9.
- **Baseline hygiene.** Two documented traps: stale pre-tuning baselines
  (tuned MoE configs moved mixtral TPOT −46%) and host-side routing-impl gaps
  masquerading as algorithm gains (the deepseek bs32 "win" vanished against a
  fused-topk baseline). Every campaign compares against the best available
  top-k implementation, re-measured on the current kernel config.

## 5. Rule → experiment traceability

| Rule | Confidence today | Closes with |
|---|---|---|
| R1 gates | **tested** (E0, 10 conformance tests passing) | — |
| R2 crossover band 96–192/rank | **measured** for all 3 models × 2 datasets (E1a); serving mapping pending | E1b (+E8 for the mixtral cap) |
| R3 proxy triage | **back-tested**: comm 90% raw / 94–100% excl. artifacts incl. out-of-sample E1a cells; load 83% / 100% | E4 for load at real EP ≥ 8 |
| R4 comm-share break-even ∈ (0.08, 0.162) | **measured interval** (E3-partial); 0.15 operating threshold | E3 Tier-B points to tighten |
| R5 pb needs imbalance ≥ ~τ | **open** at EP ≥ 8 natural; local prep done (stage cost: deepseek ≈ free, qwen +8–14 ms; mixtral may bind at EP2) | E4 canonical campaign (cluster) |
| R6 comm-tail at scale | traffic-exact, wall missing | E5 (cluster) |
| R7 combined arm | **functional** (E6a smoke, `--mode comm-tail-pb`); benefit case open | E6b (cluster) |
| R8 accuracy parity | **skipped by direction** (2026-08-28); pb-vacuity caveat on historical results stands | — |
