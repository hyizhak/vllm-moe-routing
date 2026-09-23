# SERE — Similarity-based Expert Re-routing (ICLR 2026) — baseline implementation

Re-implementation of **"SERE: Similarity-based Expert Re-routing for Efficient
Batch Decoding in MoE Models"** (Juntong Wu, Jialiang Cheng, Fuyu Lv, Ou Dan,
Li Yuan; ICLR 2026; official code `JL-Cheng/SERE`). SERE is a training-free,
batch-level expert-skipping method for the memory-bound decode stage: within a
decode batch, the union of every token's top-S experts is kept ("primary"),
and each remaining active expert either hands its tokens to its most similar
primary expert (if a pre-computed similarity clears a threshold ρ) or is kept
as a "critical" expert. Router weights are never changed; fewer distinct
experts run per layer per step.

## Paper → code

| Paper | Where | Code |
|---|---|---|
| Expert similarity from calibration activations, all tokens through all experts | §3.1, Alg. 1 | `calibrate.py` (`_ExpertOutputCollector`), `similarity.SimilarityAccumulator` |
| Frobenius similarity `1 − ‖X_E − X_F‖_F / max` | App. A.2.2, Eq. 10–11 | `similarity.frobenius_similarity_matrix` (exact streaming accumulation) |
| Cosine (mean per-token cosine, mapped to [0,1]) and linear CKA | App. A.2.1, A.2.3 | `similarity.cosine_similarity_matrix`, `cka_linear_similarity` |
| Primary set = union of per-token top-S | §3.2.2, Eq. 2 | `rerouting.primary_expert_mask` |
| Secondary → most similar primary if `sim ≥ ρ`, else critical | Eq. 3–5 | `rerouting.reroute_experts` |
| CUDA kernel semantics: retained mask from top-S, strict `>` scan from expert 0, keep original iff `ρ > 0 and best < ρ`, weights untouched | Alg. 2 | same function (ties → lowest primary index, `ρ = 0` always re-routes) |
| vLLM plugin: re-route right after `fused_topk`, prefill and decode alike | §3.3, official `sere_qwen3_moe.py` | `vllm_integration.SERERouter` as `FusedMoE` `custom_routing_function` |

Paper defaults reproduced: Frobenius metric, FineWeb-Edu calibration with 400
sequences × 128 tokens (first 128 tokens of texts at least that long), `S`
("select_top_k") ∈ {1, 2}, `ρ` ("threshold") ∈ {0.0, 0.3} for Qwen1.5-MoE /
DeepSeek-V2-Lite and 0.5 for Qwen3-30B-A3B (Tables 1–3, Fig. 8).

### Choices this implementation makes

| Topic | Here | Note |
|---|---|---|
| Duplicate slots after re-routing | merged: a token whose two slots land on the same expert runs it once with the summed weight, the freed slot is masked (`id −1`) | mathematically identical output (MoE output is linear in the weight); Algorithm 2 leaves both slots. `merge_duplicates: false` reproduces the kernel literally |
| Calibration batching | micro-batches with exact sufficient statistics | equals one forward over all 400 sequences (the official script runs one batch); linear CKA is in-memory only |
| Similarity storage | separate `similarity.safetensors` + JSON per calibration run | the official plugin bakes matrices into a re-saved checkpoint |
| Batch scope | whatever token batch reaches the MoE layer on the device (prefill and decode); with DP + naive dispatch that is the DP-gathered batch | same as the plugin under vLLM |
| Masked-slot execution | reuses the Ada-K path (virtual zero-filled expert on Triton, native −1 on DeepEP) | validated bit-exact in `tests/baselines` |

## Layout

```
baselines/sere/
  rerouting.py         Algorithm 2 in shape-static torch (CUDA-graph safe) + duplicate merging
  similarity.py        Frobenius / cosine / CKA metrics, streaming accumulator, save/load
  calibrate.py         HF calibration CLI (Alg. 1)              python -m baselines.sere.calibrate
  vllm_integration.py  SEREConfig, SERERouter, stats             additional_config["sere"]
vllm/model_executor/layers/fused_moe/sere.py               import shim
vllm/model_executor/layers/fused_moe/baseline_routing.py   shared Ada-K / SERE resolver used by the model files
lm-eval/configs/sere/                                       Mixtral arms + templates
```

## Usage

```bash
source .venv/bin/activate; export HF_HOME=~/data/huggingface
# 1) similarity matrices (Frobenius, FineWeb-Edu 400x128) -- a few minutes
python -m baselines.sere.calibrate --config baselines/ada_k/configs/mixtral_8x7b.yaml \
    --out baselines/sere/runs/mixtral_8x7b/fineweb_frobenius
# 2) serve
vllm serve neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8 --data-parallel-size 2 --enable-expert-parallel \
  --additional-config '{"sere": {"similarity_path": "baselines/sere/runs/mixtral_8x7b/fineweb_frobenius",
                                 "select_top_k": 1, "threshold": 0.3, "log_interval": 200}}'
# 3) lm-eval
cd lm-eval && python run_lm_eval.py configs/sere/mixtral_sere_top1_rho0p3_5task_seed1.yaml
```

`sere` keys: `similarity_path` (required), `select_top_k` (S; equal to the
model's top-k gives a bit-exact vanilla parity arm), `threshold` (ρ),
`merge_duplicates` (default true), `log_interval` (routing calls between
log lines reporting active experts per layer before/after re-routing and the
re-routed slot fraction; counters accumulate under CUDA graphs too, `0` = off
and skips the statistics kernels), `backend` (`eager` | `compile` | `triton`,
see [Routing backends](../README.md#routing-backends)). SERE and Ada-K are
mutually exclusive with each other, with LASER and with EPLB.

## Validation

- `tests/baselines/test_sere_rerouting.py`: Figure 3 worked example, ρ = 0 and
  ρ = 1 limits, tie-breaking, masked-slot pass-through, duplicate merging
  preserves per-expert weight, streaming Frobenius equals one-shot and matches
  Eq. 10–11 by hand, cosine/CKA ranges, save/load round trip.
- `tests/baselines/test_sere_gpu.py`: `select_top_k = K` is bit-identical to
  vLLM's `fused_topk`; ρ = 0 shrinks the active set to the primary experts and
  the merged routing matches Algorithm 2's raw duplicate routing through
  `fused_experts`; an all-low similarity matrix with ρ = 0.5 re-routes nothing.

## Mixtral-8x7B run (2026-09-14)

Calibration: `runs/mixtral_8x7b/fineweb_frobenius/` — Frobenius similarity,
FineWeb-Edu `sample-10BT`, 400 sequences × 128 tokens (407 texts scanned),
122 s on the bf16-decompressed FP8 checkpoint split over both GPUs.

Under the paper's metric Mixtral's eight experts are close to maximally
distant almost everywhere: the mean best-partner similarity is 0.01–0.19 in
30 of the 32 layers, so no expert has a partner at or above ρ = 0.3 there.
Layer 1 is the exception (seven experts at 0.98 to each other and one
"critical" expert at similarity 0 to all, the stripe pattern of the paper's
Fig. 4) and layer 31 reaches 0.33–0.40. Consequences for the two paper
settings with `select_top_k = 1` (K = 2 leaves S = 1 as the only choice):

| Arm | What actually happens on Mixtral |
|---|---|
| ρ = 0.3 | re-routing only in layers 1 and 31; ≈1% of slots move on the probe prompts (active experts per layer 4.86 → 4.78 on 4-token decode batches) |
| ρ = 0.0 | every secondary slot moves to a primary expert in every layer, whatever the similarity |

vLLM checks (`baselines/ada_k/vllm_probe.py --additional-config`): the parity
arm (`select_top_k = 2`) is bit-identical to vanilla; the ρ = 0.3 arm changes
prompt log-probs by at most 0.18 on the probe prompts.

lm-eval (5-task suite, the vanilla seed-1 config plus the `sere` block, served
DP2 + EP2 with CUDA graphs; LASER comm metrics, vanilla = mean ± run-to-run sd
of the four seeded repeats; `python -m baselines.ada_k.compare_lm_eval <dir>`):

| Task | vanilla | SERE top-1, ρ = 0.3 | SERE top-1, ρ = 0.0 |
|---|---|---|---|
| gsm8k | 0.524 ± 0.004 | 0.522 | 0.539 |
| arc_easy (acc_norm) | 0.571 ± 0.002 | 0.571 | 0.569 |
| arc_challenge (acc_norm) | 0.490 ± 0.001 | 0.491 | 0.486 |
| mmlu | 0.657 ± 0.001 | 0.657 | 0.658 |
| humaneval | 0.540 ± 0.003 | 0.549 | 0.555 |
| macro average | 0.556 | 0.558 | 0.561 |

Both arms sit at vanilla parity (results in
`lm-eval/full-results/sere/mixtral-sere-top1-rho{0p3,0p0}-seed1/`). The reason
is structural rather than a property of the thresholds: with only eight
experts, the union of the batch's top-1 experts already covers most or all
of them once a decode batch has more than a handful of tokens, so there is
little left to re-route at serving batch sizes (see the batch-regime
measurement below). SERE's headroom scales with experts-per-batch-token,
which is why the paper's gains appear on 60–128-expert models at batch 16.

Batch-regime measurement (`runs/mixtral_8x7b/batch_regime.sh`: 128 real-text
prompts of 64 tokens, 32 generated tokens each, decode batch capped with
`max_num_seqs`, router statistics averaged over all routing calls; "active"
= distinct experts a layer runs per step):

| Decode batch | ρ | active experts / layer before → after | slots re-routed |
|---|---|---|---|
| 16 (paper's setting) | 0.0 | 7.87 → 6.92 | 3.6% |
| 16 | 0.3 | 7.88 → 7.83 | 0.2% |
| 128 (this repo's lm-eval concurrency) | 0.0 | 8.00 → 7.97 | 0.0% |
| 128 | 0.3 | 8.00 → 8.00 | 0.0% |

At the batch sizes a server actually runs, Mixtral's Top-2 routing already
activates all eight experts and the batch's top-1 union covers them too, so
SERE has nothing to skip: the lm-eval parity above is the method being a
near no-op on this model, not evidence about its accuracy cost. On the
128-expert Qwen3-30B-A3B (`lm-eval/configs/sere/qwen_sere_eval_config.yaml`)
the same machinery has real headroom; that run has not been done.

## Qwen3-30B-A3B run (2026-09-14)

Calibration: `runs/qwen3_30b_a3b/fineweb_frobenius/` — same recipe (Frobenius,
FineWeb-Edu 400 × 128), 664 s for 48 layers × 128 experts on one
GPU. The layer-wise mean similarity reproduces the paper's Fig. 4 pattern:
highest in the first layers (layer 1: 0.94, layer 2: 0.90, layer 3: 0.87), lowest
mid-network (layer 6: 0.24), a secondary bump around layer 22 (0.70).
Parity probe (`select_top_k = 8`): bit-identical to vanilla.

Batch-regime measurement (`runs/qwen3_30b_a3b/chain.sh`: 128 real-text prompts
× 32 generated tokens; decode batch capped at the paper's 16 and at this
repo's lm-eval concurrency of 64; router statistics over all routing calls):

| Decode batch | Arm | active experts / layer before → after | slots re-routed |
|---|---|---|---|
| 16 | top-2, ρ = 0.5 | 72.5 → 44.7 (−38%) | 18.4% |
| 16 | top-1, ρ = 0.5 | 71.1 → 38.7 (−46%) | 25.8% |
| 16 | top-2, ρ = 0.0 | 71.6 → 27.8 (−61%) | 29.5% |
| 64 | top-2, ρ = 0.5 | 109.9 → 78.5 (−29%) | 9.2% |
| 64 | top-1, ρ = 0.5 | 109.1 → 65.8 (−40%) | 16.3% |
| 64 | top-2, ρ = 0.0 | 110.5 → 64.5 (−42%) | 13.4% |

Here SERE does what the paper describes: with 128 experts a batch of 16
tokens activates ~72 distinct experts per layer under Top-8 and re-routing
removes roughly 40% of them at ρ = 0.5 (the paper's Fig. 7a reports ~66 active
experts at batch 16 and a 1.4× TPOT speed-up for this model).

lm-eval (5-task suite, the vanilla Qwen seed-1 config plus the `sere` block,
DP2 + EP2, `max_num_seqs` 64; LASER comm metrics; vanilla = mean ± sd of the
four seeded repeats):

| Task | vanilla | SERE top-2, ρ = 0.5 | SERE top-1, ρ = 0.5 |
|---|---|---|---|
| gsm8k | 0.721 ± 0.003 | 0.700 (−2.1) | 0.636 (−8.5) |
| arc_easy (acc_norm) | 0.604 ± 0.003 | 0.601 (−0.4) | 0.595 (−0.9) |
| arc_challenge (acc_norm) | 0.478 ± 0.002 | 0.475 (−0.2) | 0.484 (+0.6) |
| mmlu | 0.797 ± 0.000 | 0.795 (−0.2) | 0.793 (−0.4) |
| humaneval | 0.930 ± 0.005 | 0.896 (−3.4) | 0.902 (−2.7) |
| macro average | 0.706 | 0.694 (−1.3) | 0.682 (−2.4) |

Results in `lm-eval/full-results/sere/qwen-sere-{top2_rho0p5,top1_rho0p5}-seed1/`
(`python -m baselines.ada_k.compare_lm_eval <dir> --model qwen`). The
paper's Table 3 for this model reports −1.9 points at top-2 / ρ = 0.5 and
−18 points at top-1 / ρ = 0.5 on its OpenCompass suite; here the top-2 arm
costs −1.3 points for ~29% (batch 64) to ~38% (batch 16) fewer active experts
per layer, and the top-1 arm −2.4 points for ~40–46% fewer, with gsm8k the
most sensitive task in both cases, as in the paper's threshold analysis
(App. C.1: reasoning tasks need higher ρ).
