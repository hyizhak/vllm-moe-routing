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
