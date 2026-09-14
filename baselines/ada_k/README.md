# Ada-K Routing (ICLR 2025) — baseline implementation

Re-implementation of **"Ada-K Routing: Boosting the Efficiency of MoE-based
LLMs"** (Tongtian Yue, Longteng Guo, Jie Cheng, Xuange Gao, Hua Huang, Jing
Liu; ICLR 2025). Ada-K replaces the fixed `k` of Top-K routing with a
per-token count `k*` chosen by a lightweight, learnable **allocator** in every
MoE layer, trained with PPO while the LLM stays frozen. The official
repository (`ivattyue/Ada-K`) is a placeholder, so this implementation is
built from the paper alone; every choice the paper does not pin down is an
explicit, documented knob (see "Unspecified in the paper").

## What the method is (paper → code)

| Paper | Equation | Code |
|---|---|---|
| Router probabilities and Top-K weights | (1)–(3) | `routing.variable_topk` — the model's own softmax / normalisation convention, `k` per token |
| Allocator `P_alloc(x) = softmax(W_alloc x)` over counts `1..N` | (4) | `allocator.AdaKAllocator` — bias-free linear `hidden → N`, fp32 master weight; matches the paper's parameter counts (Mixtral-8x7B: 32×4096×8 = 1.05M) |
| `k* ~ P_alloc(x)` | (5) | `AdaKAllocator.decide(mode="sample")`; `argmax` at inference |
| Reward: last-layer token log-likelihood | (6) | `train.AdaKTrainer._token_logprobs`; reward for position `t` is `log P(x_{t+1} | x_≤t)` |
| PPO clipped objective, importance ratio | (7)–(8) | `losses.ppo_clipped_loss` |
| Advantage vs. default Top-K baseline, `γ^(L−l)` | (9) | `losses.layer_advantages`; baseline = a second forward pass with plain Top-K |
| Activation regulariser `Σ_n n·P(n)` averaged over layers | (10) | `losses.activation_regularization` |
| `L = L_RL + λ L_reg` | (11) | `losses.ada_k_loss` / `AdaKTrainer._ppo_update` |
| P-Warm pseudo-labels `n_i(p)` (nucleus size) | (12) | `routing.top_p_expert_count` |
| `p*` = threshold whose mean count is closest to `k` | (13) | `routing.select_top_p_threshold`, `AdaKTrainer.select_p` |
| Warm-start cross-entropy on pseudo-labels | §3.3 | `losses.warm_start_loss`, `AdaKTrainer.warm_start` (`mode: p`); K-Warm = `mode: k`; none = `mode: none` |
| Shared experts kept as-is | §4.1 | `hf/adapters.py` (`spec.shared`) |

Hyper-parameters follow Table 11 and §4.1: AdamW, lr 1e-3, weight decay 0.1,
bf16, batch 64, max length 2048, one epoch over 10k SFT samples, cosine decay
for the warm start and constant lr for PPO, `λ = 3e-3`, 2 PPO epochs per batch.
Data follows Table 12 (Alpaca-GPT4, UltraChat-200k, LIMA, Open-Platypus,
CodeAlpaca-20k, WikiQA, MathInstruct; even mix, random 10k; LIMA is gated and
skipped unless you have access).

### Unspecified in the paper (and the default here)

| Choice | Default | Knob |
|---|---|---|
| Inference decision rule | deterministic `argmax` of `P_alloc` (the trained policy's mode) | `decision: sample` for stochastic |
| PPO clip `ε` | 0.2 | `ppo.clip_eps` |
| Discount `γ` across layers | 1.0 (all layers share the last-layer advantage) | `ppo.gamma` |
| Reward token alignment | causal: the allocator decisions at position `t` are credited with the log-likelihood of the label at `t+1` | fixed |
| Which tokens carry the LM reward | all non-pad tokens ("caption loss") | `data.loss_on: response` restricts to assistant turns |
| Data formatting | the tokenizer's chat template | `data.use_chat_template: false` for a plain prompt/response layout |
| Source proportions | even across sources | `data.sources` |
| Advantage normalisation | off (raw log-likelihood gaps, Eq. 9) | `ppo.advantage_normalize` |
| `p` grid for Eq. (13) | 0.05 … 0.95 step 0.05 | `warm_start.p_grid`; `warm_start.p: 0.3` reproduces the paper's Table 11 value directly |
| Allocator init before warm start | `nn.Linear` default (Kaiming-uniform) | — |
| "As Reward" regulariser ablation (Table 5) | not default; implemented approximately as a per-layer count penalty inside the advantage | `ppo.reg_mode: reward` |

### One deliberate efficiency: no backward pass through the LLM

The backbone is frozen and the allocator's output only reaches the model via
the non-differentiable sample, so every gradient of Eq. (11) lives in the
allocator parameters alone. The trainer therefore runs the two forward passes
(sampled and Top-K baseline) under `no_grad`, records each layer's allocator
input, action and old log-probability, and back-propagates the PPO and
regulariser losses through the allocators only. This is mathematically the same
objective and gradient as back-propagating through the whole frozen network
with gradient checkpointing (as the paper's Table 11 suggests they did), at a
fraction of the memory.

## Layout

```
baselines/ada_k/
  allocator.py        AdaKAllocator (Eq. 4-5)
  routing.py          variable_topk, top-p counts, p* selection, expected count (Eq. 1-3, 10, 12, 13)
  losses.py           PPO loss, advantages, regulariser, warm-start CE (Eq. 6-11)
  checkpoint.py       allocators.safetensors + allocator_config.json
  data.py             Table 12 data mixture, chat-template tokenisation, reward masks
  hf/adapters.py      MoESpec for Mixtral / Qwen3-MoE / Qwen2-MoE / OLMoE / DeepSeek(remote code)
  hf/patch.py         AdaKMoEBlock (Ada-K forward + rollout recording), patch_model
  train.py            stages: select-p, warm-start, ppo   (python -m baselines.ada_k.train)
  evaluate.py         Act / Rate / k* histogram / NLL vs Top-K   (python -m baselines.ada_k.evaluate)
  vllm_integration.py AdaKConfig, AdaKRouter (vLLM custom_routing_function), stats
  vllm_probe.py       offline vLLM probe used for the parity check below
  configs/            per-model YAML (olmoe_1b_7b, qwen3_30b_a3b, mixtral_8x7b, deepseek_moe_16b, qwen1p5_moe_a2p7b)
```

vLLM side (this repo's fork):

- `vllm/model_executor/layers/fused_moe/ada_k.py` — import shim.
- `vllm/model_executor/layers/fused_moe/fused_moe.py` — the Triton fused-MoE kernels
  now index rows with int64. With `top_k = num_experts` slots the intermediate
  cache holds `M × top_k × N` elements, which exceeds 2^31 for Mixtral shapes
  above ~9.4k tokens (any vLLM profile batch); the int32 row offsets wrapped
  and the kernel raised an illegal memory access. Pre-existing bug, exposed by
  Ada-K's larger slot budget; regression test in `tests/baselines/test_ada_k_gpu.py`.
- `vllm/model_executor/layers/fused_moe/moe_align_block_size.py` — opt-in handling of
  masked slots (`expert id -1`) for the Triton `fused_experts` path: such slots
  are routed into a virtual expert whose blocks the GEMM kernels zero-fill (the
  same mechanism EP uses for non-local experts). Off unless an Ada-K router is
  constructed. DeepEP dispatch already treats `-1` as "no selection".
- `vllm/model_executor/models/{mixtral,qwen3_moe,deepseek_v2,olmoe}.py` — read
  `additional_config["ada_k"]`, build one `AdaKRouter` per MoE layer, and hand
  it to `FusedMoE` as `custom_routing_function` with `top_k = max_k` slots.
  Ada-K is mutually exclusive with LASER and EPLB; DeepSeek support covers the
  plain-softmax gate (deepseek-moe-16b), not grouped/noaux-tc gates.

## Usage

Activate the environment first: `source .venv/bin/activate` and
`export HF_HOME=~/data/huggingface`.

### 1. Train allocators (HuggingFace, frozen LLM)

```bash
python -m baselines.ada_k.train --config baselines/ada_k/configs/qwen3_30b_a3b.yaml --stage all
# stages individually:
python -m baselines.ada_k.train --config ... --stage select-p
python -m baselines.ada_k.train --config ... --stage warm-start
python -m baselines.ada_k.train --config ... --stage ppo --override init_allocators=baselines/ada_k/runs/qwen3_30b_a3b/warm_start
# any config key can be overridden: --override ppo.reg_coef=5e-3 data.num_samples=2000
```

Outputs under `output_dir`: `train_examples.jsonl` (the sampled data),
`train_log.jsonl`, `warm_start/` and `ppo/` checkpoints, `resolved_config.yaml`.
`ppo.reg_coef` (λ) is the accuracy/activation trade-off knob of Fig. 2.
`ppo.save_every: N` re-saves `ppo/` every N batches so a crash keeps progress.
Follow a run with

```bash
python -m baselines.ada_k.progress baselines/ada_k/runs/mixtral_8x7b
```

which prints batches done, seconds per batch, an ETA per stage and the latest
PPO statistics (advantage, sampled and expected k, clip fraction).

### 2. Activation statistics and likelihood (HuggingFace)

```bash
python -m baselines.ada_k.evaluate --config baselines/ada_k/configs/qwen3_30b_a3b.yaml \
    --allocators baselines/ada_k/runs/qwen3_30b_a3b/ppo --num-samples 256
```

Reports `act` (mean activated experts per token, overall and per layer),
`rate = 1 - act/k`, the `k*` histogram, `fraction_above_cap` (share of tokens
whose `k*` exceeds `k, 2k, 4k, ...`; use it to pick vLLM's `max_k`), and the
per-token NLL of Ada-K vs. default Top-K on the same tokens.

### 3. Serve / lm-eval with vLLM

```bash
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --data-parallel-size 2 --enable-expert-parallel \
  --additional-config '{"ada_k": {"allocator_path": "baselines/ada_k/runs/qwen3_30b_a3b/ppo",
                                  "decision": "argmax", "max_k": 16, "log_interval": 200}}'
```

`ada_k` keys: `allocator_path` (required), `decision` (`argmax` | `sample` |
`fixed`), `fixed_k`, `temperature`, `min_k`, `max_k` (slot budget; `null` =
all `N` experts, the paper's decision space — large values inflate fused-MoE
work buffers, so set it from `fraction_above_cap`), `renormalize` (override
the model's convention), `seed`, `log_interval` (routing calls between
`Act`/`Rate` log lines; the counters also accumulate under CUDA graphs, log
lines print from eager calls only; `0` = off and skips the statistics kernels),
`backend` (`eager` | `compile` | `triton`, see [Routing
backends](../README.md#routing-backends); `decision: argmax` only -- `sample`
stays eager).

lm-eval templates live in `lm-eval/configs/ada-k/`; they are the vanilla
per-model configs with `additional_config.ada_k` added and run through
`lm-eval/run_lm_eval.py` exactly like the LASER arms. `decision: fixed` with
`fixed_k = k` is a parity arm that must reproduce vanilla scores.

For serving benchmarks, start the server as above and reuse the harness in
`experiments/` (the `ada_k` block is just another `--additional-config`).

## Validation performed

- `tests/baselines/test_ada_k_routing.py` — Eq. (2), (7)–(10), (12), (13) against
  hand-computed values; checkpoint round-trip.
- `tests/baselines/test_ada_k_hf_patch.py` — the patched block reproduces the
  stock HuggingFace forward of Mixtral, Qwen3-MoE, Qwen2-MoE and OLMoE exactly
  when `k*` is pinned to the default `k`; variable `k*` changes outputs and the
  rollout recorder returns the expected shapes.
- `tests/baselines/test_ada_k_gpu.py` — masked slots through vLLM's Triton
  `fused_experts` match a dense reference; `AdaKRouter` at fixed `k` equals
  vLLM's `fused_topk` bit-for-bit; argmax routing masks/normalises correctly.
- End-to-end on `allenai/OLMoE-1B-7B-0924-Instruct` (64 experts, top-8): a
  192-sample toy run through select-p → P-Warm → PPO → checkpoint →
  `evaluate.py` → vLLM (`vllm_probe.py`, greedy decoding of four prompts with
  prompt log-probs, one process per arm):
  - vanilla vs. Ada-K `decision: fixed, fixed_k: 8, max_k: 8`: **bit-identical**
    tokens and log-probs;
  - vanilla vs. Ada-K `fixed_k: 8, max_k: 16` (half the slots masked):
    **bit-identical**, i.e. masked slots are exact no-ops on the Triton path;
  - Ada-K `argmax`: the first generated token equals the HuggingFace model's
    greedy next token on all four prompts, and the serving-side `Act` over the
    prompt tokens (7.52) matches the HuggingFace evaluator on the same prompts
    (7.56; the residual is bf16 tie-breaking in the two top-k kernels).

  Two numerics notes from that check: the router takes its top-`max_k`
  probabilities from vLLM's `topk_softmax` kernel (a `torch.softmax` +
  `torch.topk` re-implementation differs by ~1e-7 and breaks bf16 ties
  differently, which 16 bf16 layers amplify to ~0.1 in log-prob), and vLLM's
  `moe_sum` accumulates in bf16 for `top_k ∈ {2,3,4}` but in fp32 above, so
  padding a `k ≤ 4` model (Mixtral) to more than 4 slots changes results at
  the bf16-ulp level. Use `max_k = k` for an exact parity arm on such models.

Run the tests with `pytest tests/baselines -q` (GPU tests skip without CUDA).

## Mixtral-8x7B run (paper recipe, 2026-09-13)

`configs/mixtral_8x7b.yaml`, `--stage all`: 10,000 SFT samples (3.97M tokens,
mean 397; six sources, LIMA gated), FP8 checkpoint decompressed to bf16 and
split over the two RTX PRO 6000s. Wall time: 1.5 min load, 3 min data build,
35 min P-Warm (157 steps, 13.5 s each), 68 min PPO (157 batches, 26 s each).
Artefacts under `runs/mixtral_8x7b/` (`warm_start/`, `ppo/`, `train_log.jsonl`).

| Stage | Observation |
|---|---|
| Eq. (13) | `p* = 0.60` on the 0.05 grid: mean nucleus size 2.08 at `k = 2` (Table 11 reports 0.3 for the paper's models; Mixtral's router is flatter) |
| P-Warm | pseudo-label CE 2.39 → 0.86, label accuracy 0.12 → 0.60 |
| PPO | expected `k` 2.06 → 1.66; token-weighted advantage over Top-2 grew from +0.036 to +0.067 nats/token; 156/157 batches positive; clip fraction ≈ 0.001 after the first updates |

HF evaluation (`evaluate.py`, 255 held-out samples from the same mixture,
93k tokens, `argmax`):

| Metric | Top-2 | Ada-K after P-Warm only | Ada-K after PPO |
|---|---|---|---|
| Act (experts / token) | 2.00 | 2.01 (Rate −0.5%) | 1.59 (Rate 20.3%) |
| NLL / token | 1.857 | 1.817 | 1.769 |
| `k*` histogram | — | 1: 26%, 2: 50%, 3: 20%, ≥4: 3% | 1: 53.8%, 2: 36.9%, 3: 7.2%, ≥4: 2.1% |
| Per-layer Act | — | — | 1.0–1.2 in layers 0–5, up to 2.2 mid-depth, ≈1.5 late (the paper's Fig. 4 pattern) |

The paper's Mixtral-8x7B numbers are Act 1.40 / Rate 30% with a +0.6-point
accuracy gain; this run lands at a milder reduction with the same λ. The
trade-off is `ppo.reg_coef` (paper Fig. 2).

### lm-eval (5-task suite, this repo's zero-shot generative protocol)

`lm-eval/configs/ada-k/mixtral_ada_k_ppo_5task_seed1.yaml`, identical to the
vanilla seed-1 repeat except for `additional_config.ada_k` (argmax, `max_k` 8),
served DP2 + EP2 like every other arm. Metrics follow the LASER comm reports
(`experiments/utils/laser_common.py::SCORE_METRIC_KEY`): normalised accuracy
for the ARC tasks, accuracy for MMLU, flexible-extract exact match for gsm8k,
pass@1 for HumanEval. Vanilla is the mean of the four seeded repeats; the sd
column is their run-to-run spread, i.e. the parity noise floor.

| Task | vanilla mean ± sd (n=4) | Ada-K PPO argmax | Δ (pp) | Δ / sd |
|---|---|---|---|---|
| gsm8k | 0.524 ± 0.004 | 0.450 | −7.5 | −19 |
| arc_easy (acc_norm) | 0.571 ± 0.002 | 0.558 | −1.3 | −6.1 |
| arc_challenge (acc_norm) | 0.490 ± 0.001 | 0.482 | −0.8 | −6.4 |
| mmlu | 0.657 ± 0.001 | 0.635 | −2.2 | −30 |
| humaneval | 0.540 ± 0.003 | 0.512 | −2.7 | −9.0 |
| macro average | 0.556 | 0.527 | −2.9 | |

Reproduce with
`python -m baselines.ada_k.compare_lm_eval lm-eval/full-results/ada-k/mixtral-ada-k-ppo-seed1`.

At 20% fewer expert activations the allocators cost accuracy on every task,
most on gsm8k. The paper's Table 3 reports the opposite for Mixtral-8x7B (+0.6
average at 30% fewer), under a different protocol: log-likelihood
multiple-choice scoring on the bf16 base model with few-shot prompts, versus
zero-shot generation on the FP8 instruct checkpoint here. The trained
allocators do improve the quantity the reward optimises, teacher-forced
next-token likelihood (held-out NLL 1.857 → 1.769 in HF; 1.938 → 1.893 through
vLLM's FP8 path on the same texts).

Known limitation: `decision: sample` draws through a per-router
`torch.Generator`, which CUDA-graph capture rejects; run that arm with
`enforce_eager: true` (the argmax and fixed arms capture fine).

## Smoke run (OLMoE-1B-7B, 192 samples, not a result)

Only a pipeline check: `p* = 0.35` (mean nucleus size 7.16 vs `k = 8` on the
0.05 grid), P-Warm label accuracy rising over 12 steps, PPO ratios ≈ 1 with
clip fractions < 1%, expected `k` drifting down under λ. `evaluate.py` on the
resulting checkpoint reports Act 7.68 (Rate 4%) with NLL 1.746 vs 1.727 for
Top-K — i.e. an undertrained allocator, as expected from 3% of the paper's
data. The full recipe (`data.num_samples: 10000`) is what produces comparable
numbers.
