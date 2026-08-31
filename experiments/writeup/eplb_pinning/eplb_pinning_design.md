# Rank-pinned EPLB replicas for LASER comm

**Status: implemented 2026-08-31** (`rebalance_algo.py::rebalance_experts_rank_pinned`,
`EplbState.rearrange` demand gather, `EPLBConfig.placement_policy`; see §6 for
what landed and how it is tested; the §5 evaluation — sim arms and the
serving A/B — is still pending). Written as a design 2026-08-31. Companion to
[`../applicability/applicability_report.md`](../applicability/applicability_report.md)
§7.2 (placement) and to commit `5cc5d0a8b7` (LASER locality state refreshed
from `EplbState.rearrange`), which this design assumes.

**One sentence.** Change the EPLB placement policy so that each EP rank holds a
replica of the hottest expert that is *not local to that specific rank*, so the
head of every rank's remote traffic — the part LASER comm routing can never
move — becomes local by placement instead.

---

## 1. Why placement, and why per-rank

Three established results box in what routing alone can do:

1. **The frozen head is untouchable by routing.** comm-tail freezes
   `round(0.75 * top_k)` slots per token precisely because reassigning them
   costs the most score mass. Those slots carry the majority of assignment
   mass, and whenever they land on a remote expert that traffic is
   structurally unreachable: no `t_fix`, pool width or tier setting moves it.
   The routing arms only ever compete for the tail.
2. **The `t_fix >= 0.3` accuracy floor caps the tail's freedom.** Under the
   floor the candidate pool is tight, so even the tail's reachable reduction is
   bounded. Replication spends **no accuracy budget at all** — a replica
   computes the identical logical expert, so lm-eval parity is exact by
   construction, not something to re-verify per setting.
3. **Single-copy placement cannot localize a hot expert for more than one
   rank.** The applicability report's placement study (§7.2) showed a
   popularity-balanced single-copy placer is complementary to comm-tail
   (deepseek imbalance 1.279 → 1.040 at 8 ranks with the comm-tail cut flat,
   27.7% → 28.0% at 32 ranks) — but with one copy per expert, a globally hot
   expert is still remote for R−1 of R ranks no matter where it sits.
   Replication is the only mechanism that multiplies an expert's homes.

The current EPLB policy already replicates — but it points the replicas at the
wrong objective for us (§2). Per-rank pinning is the locality-optimal way to
spend replica slots: each redundant slot on rank `r` converts the single
largest term of rank `r`'s remote demand into local hits, for every token,
frozen or not, at zero routing cost and zero accuracy cost.

Evidence that the two levers stack in serving: on qwen235b (2×4 H200, TP4/DP2,
gsm8k, job 43035433) EPLB alone with 16 redundant experts was worth **+11.4%
output throughput** at ar27 — pure load balancing, before any locality-aware
placement. The comm arm added nothing on top *only* because LASER was routing
against a stale placement; commit `5cc5d0a8b7` fixed that, and this design is
the follow-through on the placement side.

---

## 2. The current EPLB policy, reviewed

What exists today, verified in code:

**Signal.** `eplb_map_to_physical_and_record` (`fused_moe.py`) scatter-adds
each rank's *own dispatched tokens* into `expert_load_pass
[num_moe_layers, num_physical_experts]` — send-side in origin. But
`EplbState.step` all-reduces it (`_sync_load_pass`) before windowing, so by the
time `rearrange` maps the window to logical ids and calls the policy, the
source-rank dimension is gone. **The current stats cannot express "hottest
expert w.r.t. rank r" even in principle.**

**Policy** (`rebalance_algo.py`, DeepSeek EPLB):

1. `balanced_packing` packs expert groups onto nodes by load.
2. `replicate_experts` greedily gives the next redundant slot to the expert
   with max `weight / logcnt` — the highest *global* per-replica load.
3. `balanced_packing` packs physical slots onto GPUs to flatten per-GPU load.

The objective is purely min-max replica load. Locality never enters: which rank
wants an expert has no representation, and the GPU a replica lands on is chosen
only for load. Falls back to the same routine with one group/node when
`num_groups % num_nodes != 0`.

**Initial map.** `build_initial_global_physical_to_logical_map` appends all
redundant slots at the end of the physical range — at EP=8 with 16 redundant
experts, every replica starts on rank 7. Only the first rearrange fixes this.

**Dispatch (already locality-aware — repo modification).** With `expert_map`
threaded in, `eplb_map_to_physical_and_record` sends each assignment to the
replica **on the token's own rank when one exists**, else to the deterministic
owner-based fallback `ep_rank % replica_count`. This is the piece that makes a
well-placed replica actually absorb traffic, for LASER *and* for the plain
top-k baseline.

**LASER consumption (already done, commit `5cc5d0a8b7`).**
`_laser_expert_replica_rank_mask` reads the live multi-owner placement;
locality costs (binary, tiered, continuous) are filled from it;
`EplbState.rearrange` triggers `_laser_maybe_refresh_for_eplb` outside the
CUDA graphs, with pointer-stability verification. Known residual gap:
`laser_expert_locality_ranks` is still filled from the static owner-rank
formula (EPLB-blind); latent for DeepEP LL, live for the AgRs and
`minimize_fanout` arms.

**Conclusion:** the consumption side (dispatch + LASER costs) is finished. The
production side — *where replicas go* — is the gap, and it is exactly one
policy function plus one missing statistic.

---

## 3. Design

### 3.1 Demand signal: the existing window already has it

As implemented, the demand matrix needs **zero new recording and zero hot-path
changes**: `expert_load_window` is stored per rank and never synced — only a
clone of it is all-reduced (`_sync_load_pass` for the balancedness log, and
the explicit `_allreduce_list` inside `rearrange`). So each rank's own
physical→logical collapse of its window sum *is* its send-side demand row
(collapsing over replicas undoes replica resolution). `rearrange` clones that
row **before** the in-place all-reduce and all-gathers the rows into
`D[num_ranks, num_moe_layers, num_logical]`, handed to the policy as
`[layers, ranks, logical]`. Cost: one all-gather of a few MB at rearrange
(every `step_interval = 3000` steps), nothing per forward.

(The design originally proposed a separately recorded logical stat; reading
the sync code showed the window is already per-rank, which is strictly
better — no graph-capture concerns at all.)

Granularity note: rows are per *dispatching EP rank* — definitionally the unit
dispatch-locality is decided at, so DP/TP duplication conventions match the
existing load stat automatically.

Bias note: the recorded ids are **post-LASER-reassignment**. Under
comm-tail the head slots are frozen, so the demand *argmax* — the only thing
the policy consumes — is essentially unbiased; the tail is bent toward
already-local experts, which only *understates* the benefit of a pin. A
pre-reassignment capture inside `laser_routing` is a possible later flag if
plain-comm (unfrozen) arms show distortion; not in scope now.

### 3.2 Placement policy: `rank_pinned`

New policy in `rebalance_algo.py`, selected by `EPLBConfig.placement_policy`.
The default is `"auto"`: **rank-pinned placement is on by default whenever the
model runs a comm-aware LASER arm** (comm-only / comm-tail / explicit
`enable_locality`, detected by the same duck-typed module walk the LASER
refresh hook uses, so the resolution is identical on every rank), and
`balanced` otherwise; an explicit `"balanced"` / `"rank_pinned"` always wins.
`EPLBConfig.pins_per_rank` sizes the reservation; its default `-1` pins
**all** redundancy — rank pinning fully replaces the greedy replication
(user decision 2026-08-31) — while an explicit positive value caps the pins
and leaves the remainder to the greedy policy, for experiments.
`rebalance_experts` gains keyword-only
`demand` / `pins_per_rank` arguments. Effective pins are clamped to
`num_redundant_experts // EP size`; a clamp to zero (not enough redundancy)
warns once and falls back to the balanced policy, as do elastic-EP
rearrangements, where the per-rank windows do not exist.

**Homes — static linear, never rearranged (replica-only; user decision
2026-08-31).** Logical experts keep the vanilla non-EPLB layout forever: rank
`g` holds its contiguous linear share (first `E % R` ranks one larger, the
same convention as `determine_expert_map` and LASER's owner-rank formula) at
the front of its physical block, spare slots at the tail. No load-driven
packing of normal experts at all — the earlier drafts' phase 1 (balanced
packing at reduced budget, then balanced single-copy) is gone. Consequences:

- Rearranges only ever rewrite **spare slots**: `shuffle_layer` skips
  unchanged slots, so weight movement per rearrange is at most
  `EP_size × pins` expert copies, not a whole-placement shuffle. (One
  exception: the loader's initial map packs redundant slots at the tail of
  the *global* range, so the first rearrange moves normal experts once into
  their static homes; after that, never again.)
- Hysteresis is absolute: pins are judged against a constant home map, so a
  pin can never suppress or re-trigger itself.
- The trade, carried deliberately: the balanced single-copy placement's
  imbalance cut (§7.2 measured deepseek I 1.279 → 1.040 at 8 ranks) is given
  up; load mitigation now rides entirely on demand pins (a globally hot
  expert non-local to many ranks still gets many replicas). Watch the
  per-rearrange predicted max/mean log and the sim's `I` column.
- LASER's static owner-rank formula and the offline replay's linear
  placement now describe the homes *exactly*, not approximately.

**Pins — every spare slot, every rearrange.** For each EP rank `r`, each
spare slot pins a replica of

```
e*(r) = argmax_e  D[r, e] * c(r, nearest_phase1_replica_rank(e))
```

onto one of rank `r`'s reserved slots, where `c` is the comm-cost tier of
reaching the nearest phase-1 replica from `r` (binary local/remote on a single
node; `local=0 / intra_node / inter_node` on multi-node, mirroring LASER's
own tier default). With binary costs this is literally "the hottest non-local
expert w.r.t. rank r"; with tiers it prefers localizing inter-node demand —
the expensive hop — when two candidates have comparable mass.

Properties:

- **"Non-local" is judged against the static home placement, not the final
  placement.** If pins were judged against the previous *pinned* map, a
  successful pin would make its expert "local", the next rearrange would pick
  the runner-up and drop the pin, and the expert would oscillate. Static
  homes make this stability unconditional — no extra state, no decay knob.
- **If the candidate is already homed on `r`**, take the next expert down
  (per-rank uniqueness also holds across that rank's pins). A rank with no
  recorded non-local
  demand at all (cold start, the profile rearrange) spends its slot as the
  balanced policy would — greedy per-replica-load argmax, skipping experts
  already on the rank — so reserved slots are never wasted.
- **Load accounting is exact, not modeled.** Dispatch is deterministic given a
  placement (local-first, else `ep_rank % count`), so the per-rank load of any
  candidate placement is exactly computable from `D` — the same
  attribute-like-dispatch principle `_refresh_laser_locality_state` already
  established for post-balance. Implemented as
  `rebalance_algo.predicted_rank_loads`; `rearrange` logs the chosen
  placement's predicted max/mean rank load. A guard that vetoes
  imbalance-worsening pins is deferred until the sim shows it is needed (§7).

**Deliberate invariant break:** DeepSeek-hierarchical keeps all replicas of an
expert within one node; a pin may cross node boundaries — that is the entire
point (localizing *inter-node* demand). Weight rearrangement
(`rearrange_expert_weights_inplace`) is placement-agnostic and needs no change.
Nothing in this stack uses DeepSeek's node-limited dispatch.

### 3.3 What explicitly does not change

- Dispatch: local-first replica selection is already in place and is what
  makes pins effective for baseline top-k too.
- LASER refresh: `rearrange` → `_laser_maybe_refresh_for_eplb` already rebuilds
  cost vectors from the live map; a pinned expert reads cost 0 on its rank in
  the very next step after rearrange.
- Accuracy: placement-only. A unit test asserts logical-output equivalence;
  no per-setting lm-eval is required (unlike every `t_fix` change).
- Kernels: none. `laser_routing`, post-balance, DeepEP paths untouched.

### 3.4 In-scope fix: `laser_expert_locality_ranks` (done)

Pinning widens the gap `5cc5d0a8b7` documented: the static owner-rank formula
becomes wrong for exactly the experts we pin. Implemented: the refresh now
fills it from the same dispatch-matched owner map post-balance attribution
uses (local replica when one exists, else the `ep_rank % count` replica —
exactly the peer a token would reach), so the AgRs / `minimize_fanout` arms
see pins instead of fighting them.

---

## 4. Interaction with the LASER arms

- **comm-only (the primary arm):** under the `t_fix >= 0.3` floor the pool is
  tight, so the head slots effectively cannot move even though nothing is
  frozen — the hot expert's score IS `s_max`, and a tight pool rarely offers
  a local substitute for it. Pins localize exactly that head mass, and every
  pin also *widens the local candidate set* the remaining slots can route
  into. Demand recorded post-reassignment is slightly more biased here than
  under comm-tail (no frozen slots), but in the conservative direction
  (§3.1).
- **comm-tail (compatible by construction):** same story with the head
  explicitly frozen — pins localize what `freeze_top_slots` pins in place;
  the tail keeps being routed, and the placement study already showed
  comm-tail's cut is flat across placements. The two levers address disjoint
  mass. Both arms trigger the `auto` placement default.
- **post-balance / EMA arms:** per-expert owner attribution already matches
  dispatch exactly under EPLB (rebuilt at refresh); pins additionally shed the
  pinned expert's demand off its home rank, which is imbalance-reducing in the
  common case where the hot expert's home rank is the straggler.
- **Upper bound to expect, per layer:**
  `ΔRF_max = Σ_r Σ_{e in top-m non-local} D[r, e] / Σ_r Σ_e D[r, e]` with
  `m = num_redundant // num_gpus` pins per rank —
  directly measurable from the shipped router-score traces *before* any
  implementation, and the first number the eval produces (§5). The companion
  diagnostic is **head-remote share**: the fraction of remote assignment mass
  carried by frozen slots, which bounds what routing alone could ever reclaim.

---

## 5. Evaluation plan

Order matters: the op-replay harness prices the idea before serving time.

1. **Op-exact replay (extend `applicability/collect_report_data.py`).** The
   harness already runs the production op at 4–64 ranks over the shipped
   zstd router-score traces and already sweeps placements (`placement.csv`).
   Add a `rank_pinned` placement arm: derive `D` from the traces (owner ranks
   are assigned by the harness), run phase 1 + phase 2 offline
   (`rebalance_algo` is pure torch), and report inter-node cut, remote cut,
   imbalance `I`, head-remote share, and realized vs predicted `ΔRF_max`, for
   {top-k, comm, comm-tail} × {linear, balanced, rank-pinned r8/r16} on
   deepseek and qwen at 8–64 ranks.
2. **Serving A/B (2×4 H200, qwen235b, r16).** Baseline first: rerun the
   43035433 matrix post-`5cc5d0a8b7` (EPLB-balanced × {top-k, comm-tail});
   then EPLB-rank-pinned on both routing arms. RF via `laser_stats_log`
   (`log_metrics` is rejected for comm-tail); throughput / mean TPOT / mean
   E2EL on the same arrival-rate grid.
3. **No lm-eval arm.** Placement-only, covered by the equivalence unit test.

---

## 6. What landed (2026-08-31)

| Where | What |
| :---- | :---- |
| `vllm/config/parallel.py` | `EPLBConfig.placement_policy` (`"auto"` \| `"balanced"` \| `"rank_pinned"`, default `auto` = rank-pinned iff a LASER comm arm is active), `pins_per_rank` (default -1 = pin ALL redundancy; positive caps pins, rest greedy) |
| `rebalance_algo.py` | `rebalance_experts_rank_pinned` (STATIC linear homes — normal experts never rearranged — + tier-weighted demand pins in every spare slot + greedy cold-start fallback), `predicted_rank_loads` (exact dispatch-rule load predictor), `rebalance_experts(..., demand=, pins_per_rank=)` dispatch |
| `eplb_state.py` | `_model_requests_laser_comm` + `auto` policy resolution; per-rank demand row cloned from the (never-synced) window sum before the in-place all-reduce, all-gathered per model, threaded to the policy; clamp/fallback warnings; predicted max/mean rank-load log |
| `layer.py::_refresh_laser_locality_state` | `laser_expert_locality_ranks` filled from the dispatch-matched owner map (§3.4), closing the `5cc5d0a8b7` EPLB-blind gap |
| `tests/distributed/test_eplb_rank_pinned.py` | policy invariants on CPU: pin = argmax non-local demand per rank; already-local experts skipped; inter-node tier weighting (and its single-node collapse); greedy cold-start fallback; clamp ≡ balanced; two-pins-per-rank ordering; determinism; `predicted_rank_loads` hand examples (local-first + modulo spread) |
| `tests/distributed/test_eplb_rank_pinned_rearrange.py` | 2-rank gloo integration of the full `rearrange` wiring: demand cloned pre-reduce, gather rank order (a row swap changes the expected map), placement applied in place, log2phy front-packed, LASER refresh hook fires — pinned expert reads cost 0 and dispatch-owner = pinning rank, per rank. Weight shuffle itself is no-op'd (covered on GPUs by `test_eplb_execute`) |
| `tests/kernels/moe/test_laser_eplb_refresh.py` | two new tests pinning the dispatch-matched `laser_expert_locality_ranks` fill, including its rank-specificity |

No hot-path (per-forward) changes at all — the demand signal falls out of the
existing per-rank window (§3.1). Non-goals held: no dispatch changes, no
kernel changes, no DeepEP-LL work, no pre-reassignment demand capture.

Verified: the two new test files plus `test_eplb_algo`,
`test_laser_eplb_refresh`, `test_laser_locality`, `test_laser_tuner`,
`test_laser_routing`, `test_laser_pool_rules_dispatch` all pass (266 tests,
2×H200 box, 2026-08-31). `test_eplb_fused_moe_layer` needs two free GPUs and
was not runnable that day (a root-owned server held GPU 0).

## 7. Risks and open questions

- **Spending redundancy on locality instead of balance** can raise max replica
  load vs. pure greedy — and the default now spends ALL of it, so this risk is
  fully carried by design. Watch the per-rearrange predicted max/mean log and
  the sim's `I` column per arm; `pins_per_rank` caps the spend if it ever
  hurts. Note the mitigating structure: a globally hot expert non-local to
  many ranks gets pinned by many ranks, reproducing greedy-style replication
  but with dispatch-matched attribution.
- **Pin churn across rearranges** costs weight copies — but under replica-only
  homes that is the ONLY weight movement there is (at most `EP_size × pins`
  copies per rearrange, vs. a whole-placement shuffle for the balanced
  policy). Residual churn tracks real demand drift at a 3000-step cadence.
- **Post-reassignment demand bias** (plain-comm arms only) — conservative
  direction, monitored in the sim by comparing pre/post-routing demand from
  traces.
- **Resolved (2026-08-31):** all redundancy is pinned (top-m per rank);
  the greedy remainder exists only under an explicit `pins_per_rank` cap or
  when the expert count does not divide the GPU count.
- **Open:** a load guard that vetoes a pin when `predicted_rank_loads` says it
  worsens max/mean beyond a factor — deferred; the predictor and its log are
  in, so the sim/serving data will show whether pins ever hurt balance enough
  to need it.
- **Open:** if fewer redundant slots than ranks ever matters, award pins to
  the ranks with the largest `D[r, e*(r)]` mass (uneven reservation needs a
  capacity-aware `balanced_packing`); today that config just falls back to
  balanced with a warning.
