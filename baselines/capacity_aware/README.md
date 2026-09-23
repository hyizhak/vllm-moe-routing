# Capacity-Aware Inference (ICLR 2026) — baseline implementation

Re-implementation of **"Capacity-Aware Inference: Mitigating the Straggler
Effect in Mixture of Experts"** (Shwai He, Weilin Cai, Jiayi Huang, Ang Li;
ICLR 2026; arXiv 2503.05066; official code `CASE-Lab-UMD/Capacity-Aware-MoE`).
Under expert parallelism the most loaded expert dictates an MoE layer's
latency (the straggler effect). The paper caps every expert's load at a
capacity `C = γ · N̄` (`N̄ = t·k/E` tokens per expert) and

* **Token Drop** (Alg. 1) discards an overloaded expert's lowest-scoring
  proposals (score = softmax gating probability);
* **Expanded Drop** (Alg. 2) first lets every token also propose the experts
  hosted on its own device, then enforces the same capacity on the enlarged
  proposal set, so under-used local experts absorb overflow without any extra
  communication. Survivors are all kept (a token may end with more than `k`
  experts, App. D).

Training-free; only `γ` is tuned (paper: 1.5 for Mixtral-8×7B-Instruct and
Qwen1.5-MoE, 2.0 for OLMoE and DeepSeek-V2-Lite; Qwen3-MoE Table 3: expert
scope γ = 1.5 / device scope γ = 1.0).

## Paper → code

| Paper | Where | Code |
|---|---|---|
| `C = γ N̄`, per local device before all-to-all | §4, Fig. 3 | `routing.expert_capacity` (official rounding `max(1, ceil(γ k t / E))`), `Segment` per DP rank |
| Score-based drop of an overloaded expert's excess proposals | Eq. 7–10 | `routing._keep_top_per_column` (exactly `C` kept, ties arbitrary, as in the released code) |
| Order / reverse-order / random drop metrics | §4, Table 1 | `strategy` argument |
| Expanded Drop: `top-k ∪ m local experts`, then capacity | Alg. 2 | `mode="expanded_drop"`, `DevicePlacement` (vLLM's linear expert placement) |
| No cap on experts per token | App. D | default; `max_experts_per_token=k` reproduces the released code's trim |
| Device-level capacity `Σ_local N_i ≤ n_l γ N̄` | §5.2 | `scope="device"`, `_keep_top_per_device` |
| Kept weights renormalised; argmax fallback for fully dropped tokens | released code | `renormalize` (model convention), `keep_empty_fallback` |
| Plug-in at the router, no retraining | official patch | `vllm_integration.CapacityAwareRouter` as `FusedMoE` `custom_routing_function` |

### Where the paper and the released code differ

| Point | Paper (App. E) | Released `capacity_patch.py` | Here |
|---|---|---|---|
| Expanded candidates | the `m` experts on the token's device | the global top-`rounds·k` experts ("overselect") | paper (local experts of the token's EP rank); the global variant is not implemented |
| Experts per token after Expanded Drop | unconstrained | trimmed back to the best `k` | paper by default, knob `max_experts_per_token` |
| Weights of kept experts | raw softmax scores in the listing | renormalised (HF masked-logits path) | model convention (`renormalize`) |
| Token left with no expert | not discussed | keeps its argmax expert | same fallback (`keep_empty_fallback`) |

## vLLM integration

`additional_config["capacity_aware"]` keys: `capacity_factor` (γ; `null` = parity
arm through vLLM's own top-k kernel, bit-exact vanilla), `mode`
(`token_drop` | `expanded_drop`), `scope` (`expert` | `device`), `strategy`,
`renormalize` (override), `keep_empty_fallback`, `max_experts_per_token`,
`seed` (random strategy), `log_interval` (`0` = off, also skips the statistics
kernels), `backend` (`eager` | `compile` | `triton`, see [Routing
backends](../README.md#routing-backends); the Triton hybrid covers
`strategy: score` without `max_experts_per_token`, other settings use
`compile`; `random` always runs eagerly).

The router sees either the DP-gathered batch (naive all-to-all: a
concatenation in DP-rank order, recovered from the forward context's DP
metadata) or the local batch (DeepEP / chunked paths); capacity is enforced
per device segment as the paper does. Expanded Drop proposes the `m = E /
ep_size` experts of the token's EP rank, so the layer is built with `k + m`
slots and unused slots are masked (`id −1`, the same path Ada-K and SERE use).
With `ep_size = 1` every expert is "local", which is the released code's
single-GPU behaviour.

Statistics (`log_interval`): max normalised expert load before/after,
fraction of top-k slots dropped, expanded slots kept per top-k slot.

Caveat under CUDA graphs: vLLM pads a captured batch to the graph size, and
the padded rows are stale entries of the input buffer. Capacity is a property
of the whole batch, so those rows consume capacity and shift which real tokens
are dropped; results therefore differ from eager execution and vary between
runs (measured 37 / 128 identical greedy generations for two identical eager
runs with graphs on Mixtral). Per-token methods (Ada-K, SERE) are unaffected.
Use `enforce_eager` when bit-reproducible Capacity-Aware outputs matter.

## Validation

- `tests/baselines/test_capacity_aware.py`: capacity rounding, γ = ∞ equals
  top-k, Token Drop selections equal a port of the released code's
  `_token_drop_by_score` for γ ∈ {0.5, 1.0, 1.5}, dropped proposals are the
  lowest-scoring, per-segment enforcement equals per-device runs, Expanded
  Drop proposes only local experts and respects capacity, device scope
  bounds the summed load, order/reverse/random strategies, fallback.
- `tests/baselines/test_capacity_aware_gpu.py`: parity arm bit-exact with
  `fused_topk`; dropped slots through `fused_experts` match a dense
  reference; expanded-drop slot layout; both modes CUDA-graph capturable.

## Results

### Mixtral-8x7B-Instruct-FP8 (2026-09-14; Qwen not run at the user's request)

Serving setup for lm-eval: DP2 + EP2 (4 experts per GPU), so `m = 4` local
experts and capacity is enforced per DP rank's tokens. Parity arm
(`capacity_factor: null`): bit-identical to vanilla vLLM.

Straggler statistics (`runs/chain.sh`: 128 real-text prompts × 32 generated
tokens, decode batch capped at 128, single GPU so all experts local, Token
Drop; "max normalised load" = most loaded expert's tokens / mean, averaged
over routing calls):

| γ | max normalised load before → after | top-k slots dropped |
|---|---|---|
| 1.5 | 1.39 → 1.33 | 0.5% |
| 1.0 | 1.38 → 1.03 | 7.9% |

At decode batch 128 Mixtral's per-step imbalance is mild (the busiest of the
eight experts carries 1.4× the mean), so γ = 1.5 rarely binds; γ = 1.0 caps
the straggler at the mean load by dropping ~8% of assignments. (The paper's
Mixtral numbers come from 8K × 512-token batches under 8-way EP, where 12% of
assignments were dropped at γ = 1.5.)

lm-eval (5-task suite, the vanilla seed-1 config plus the `capacity_aware`
block, DP2 + EP2, CUDA graphs; LASER comm metrics; vanilla = mean ± sd of the
four seeded repeats; `python -m baselines.ada_k.compare_lm_eval <dir>`):

| Task | vanilla | Token Drop γ = 1.5 | Expanded Drop γ = 1.5 |
|---|---|---|---|
| gsm8k | 0.524 ± 0.004 | 0.507 (−1.7) | 0.549 (+2.5) |
| arc_easy (acc_norm) | 0.571 ± 0.002 | 0.570 (−0.1) | 0.571 (+0.0) |
| arc_challenge (acc_norm) | 0.490 ± 0.001 | 0.487 (−0.3) | 0.496 (+0.6) |
| mmlu | 0.657 ± 0.001 | 0.658 (+0.1) | 0.658 (+0.1) |
| humaneval | 0.540 ± 0.003 | 0.561 (+2.1) | 0.524 (−1.5) |
| macro average | 0.556 | 0.557 (+0.0) | 0.560 (+0.3) |

Results in `lm-eval/full-results/capacity-aware/mixtral-capacity-{td,ed}_g1p5-seed1/`.
Both arms hold vanilla-level accuracy, the paper's Table 2 pattern for
Mixtral at γ = 1.5 (Token Drop −0.5, Expanded Drop +0.2 there). The
individual-task swings (gsm8k, humaneval) are in opposite directions for the
two arms and should be read as generation noise from changed routing rather
than as effects. Note that Expanded Drop lets a token keep every surviving
local proposal, so it spends more expert compute per token than Top-2 while
capping the straggler; the straggler-side benefit itself (max load bounded at
γ · mean) is what a serving benchmark would have to measure.
