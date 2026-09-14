# Baselines

Faithful re-implementations of published MoE-routing methods, kept separate
from the LASER code so each can be compared against vanilla Top-K and LASER
under the same serving and lm-eval harnesses.

| Baseline | Paper | Directory | Status |
|---|---|---|---|
| Ada-K routing | Yue et al., "Ada-K Routing: Boosting the Efficiency of MoE-based LLMs", ICLR 2025 | [`ada_k/`](ada_k/) | Implemented from the paper (official code not released); pipeline validated end-to-end on OLMoE-1B-7B |
| SERE | Wu, Cheng et al., "SERE: Similarity-based Expert Re-routing for Efficient Batch Decoding in MoE Models", ICLR 2026 | [`sere/`](sere/) | Implemented following the paper and the official kernel semantics; training-free (calibration only) |
| Capacity-Aware Inference | He, Cai, Huang, Li, "Capacity-Aware Inference: Mitigating the Straggler Effect in Mixture of Experts", ICLR 2026 | [`capacity_aware/`](capacity_aware/) | Token Drop and Expanded Drop from the paper's Alg. 1-2 with per-device capacity; released-code variants as knobs; training-free |

Conventions:

- Each baseline is a Python package under `baselines/<name>/` with a README
  that maps the paper's equations onto the code and lists every choice the
  paper leaves unspecified together with the default used here.
- Training-side code targets HuggingFace `transformers`; serving-side code
  plugs into this repo's vLLM fork through `--additional-config` so the
  existing `lm-eval/` and `experiments/` harnesses apply unchanged.
- Trained artefacts, cached data and logs go under `baselines/<name>/runs/`
  (git-ignored). Unit tests live in `tests/baselines/`.

## Routing backends

The papers' methods are all *routing-side*: the expert GEMMs are untouched, so
the only speed the baselines can lose to our implementation is the overhead of
the router itself. Written naively in PyTorch each router is 16-58 small kernel
launches per MoE layer, which in eager mode costs more than SERE-style methods
save. Every router therefore runs its post-top-k logic through one of three
backends, chosen per baseline with the `backend` key (`eager` | `compile` |
`triton`) or globally with `BASELINES_ROUTING_BACKEND`. The default is `compile`.

- `eager` -- the reference PyTorch code.
- `compile` -- the same functions fused by `torch.compile(dynamic=True)`
  ([`common/compile.py`](common/compile.py)); compiled lazily during vLLM's
  warm-up runs, composes with vLLM's CUDA-graph capture, permanent eager
  fallback with one warning if compilation fails.
- `triton` -- hand-written kernels in `baselines/<name>/kernels.py`; expert ids
  are bit-identical to eager and weights agree to 1e-6
  (`tests/baselines/test_backends_gpu.py`). Capacity-Aware keeps one
  `torch.topk` per DP segment and supports `strategy: score` without
  `max_experts_per_token` only (anything else falls back to `compile` with a
  warning).

All three backends return **bit-identical** weights and ids
(`tests/baselines/test_backends_gpu.py` asserts `torch.equal`). Two details
make that hold rather than "close to 1e-7": the kept probabilities are summed
in a fixed left-to-right slot order in every backend
([`common/numerics.py`](common/numerics.py)), and the renormalising division
is performed with correctly rounded IEEE division everywhere -- `tl.math.div_rn`
in the Triton kernels, and an eager `torch.div` *outside* the compiled region
for the `compile` backend, because Inductor's fused `/` is an approximate
division that differs from PyTorch in the last ulp for ~30% of quotients.
Without this, one-ulp weight differences amplify through 32 bf16 layers into
different greedy generations, which would make the backends impossible to
cross-check inside the engine (SERE, which never touches weights, is exact
either way).

Statistics (`log_interval > 0`) add a few kernels of their own, so `log_interval:
0` (the default) also disables them.

**In-engine validation** (Mixtral-8x7B-FP8, one GPU, 128 held-out prompts × 32
greedy tokens, `baselines/ada_k/vllm_probe.py`): with `enforce_eager`, the
`compile` and `triton` backends reproduce the eager backend's 128 generations
and prompt log-probs exactly for Ada-K, SERE, Capacity token drop and Capacity
expanded drop. `BASELINES_ROUTING_CHECK=1` additionally makes every router
recompute each call with the eager reference inside the engine and dump the
first mismatch (`baselines/common/selfcheck.py`); full runs of the Triton
capacity path and the compiled Ada-K path reported zero mismatching calls.
Generation-level comparisons are a noisy instrument, though: the engine itself
is not run-to-run deterministic (two identical eager Ada-K runs agreed on 93
and 123 of 128 generations in two trials, most likely cuBLAS algorithm
selection in the fp32 allocator GEMM amplified by 32 bf16 layers), and with
CUDA graphs enabled (`--cuda-graphs`) vLLM pads decode batches with stale
rows, which Capacity-Aware's batch-coupled capacity turns into genuine
run-to-run variation (37 / 128 identical generations between two eager runs).
Judge a backend by the bit-exact tests and the self-check, not by a single
generation diff.

Per-layer router overhead on one RTX PRO 6000 Blackwell, measured with
`python -m baselines.common.bench_routing` (Mixtral shape E=8, k=2, h=4096;
Qwen3-30B shape E=128, k=8, h=2048; trained Mixtral artefacts, synthetic Qwen
allocators). "graph" = CUDA-graph replay (the serving decode regime), "eager" =
launched from Python (prefills above the capture size). Values are
mixtral / qwen3.

| router (slots mixtral / qwen3) | eager backend: graph us, T=64 | compile | triton | eager backend: eager us, T=4096 | compile | triton | kernels eager / compile / triton |
|---|---|---|---|---|---|---|---|
| vanilla `fused_topk` (2 / 8) | 4 / 5 | | | 24 / 23 | | | 1 |
| Ada-K argmax (8 / 32) | 38 / 69 | 17 / 25 | 15 / 25 | 364 / 670 | 246 / 263 | 154 / 152 | 21-45 / 7-8 / 5 |
| SERE top-S (2 / 8) | 73 / 91 | 15 / 17 | 15 / 19 | 917 / 904 | 284 / 286 | 236 / 227 | 57-58 / 12 / 9 |
| Capacity token drop γ1.5 (2 / 8) | 62 / 77 | 35 / 38 | 33 / 37 | 507 / 592 | 499 / 501 | 249 / 249 | 33-39 / 15 / 11 |
| Capacity expanded drop γ1.5 (6 / 72) | 95 / 181 | 42 / 46 | 33 / 50 | 855 / 1796 | 573 / 570 | 251 / 306 | 57-123 / 19 / 11 |

For scale, the Triton `fused_experts` compute at vanilla routing is 2.8 ms
(Mixtral) / 0.8 ms (Qwen3) per layer at T=64 and 20.5 ms / 2.3 ms at T=4096:
under CUDA graphs the fused routers cost 0.5-6% of the expert time where the
eager routers cost 1-23%. The eager column is the *reference* path and pays
for exactness: the fixed-order slot sum is one tiny kernel per slot there
(fused into a single kernel by both other backends), which is why eager Qwen
Expanded Drop with 72 slots is 123 launches. Two remaining hot spots are
inherent to the methods rather than to the backend: Ada-K's allocator is an
fp32 hidden×E GEMM (~90 us at T=4096 on Mixtral's h=4096), and Expanded Drop
with 64 local Qwen experts packs 72 slots per token (the Triton finalize loops
over them, which is why its T=4096 time trails `compile` there).
