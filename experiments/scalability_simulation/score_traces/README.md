# Captured router score traces

Per-layer router scores recorded by `capture_router_scores.py` from vanilla
eager inference (model-native routing, no LASER). These are the ground-truth
inputs for the `simulate_*_from_scores.py` family and the applicability /
comm-tail sweeps.

Each capture directory holds:

- `manifest.json` — model, dataset, prompt count, seed, capture scope.
- `outputs.json` — the generated completions (sanity check for the replay).
- `rank0-pid*.jsonl` — index: one record per MoE layer chunk with
  `byte_offset`/`byte_length` into the score binary, `rows x experts` shape,
  and the routing config (`top_k`, `scoring_func`, `renormalize`, ...).
- `rank0-pid*.f32` — the raw float32 score matrix the index addresses.

The raw `.f32` binaries are not committed (GitHub's 100 MB limit); they ship
zstd-compressed, split into <100 MB parts where needed. Restore them next to
the index before running the simulators:

```
# single archive
unzstd rank0-pidXXXX.f32.zst

# split archive
cat rank0-pidXXXX.f32.zst.part* | unzstd -o rank0-pidXXXX.f32
```

Captures, each for qwen (Qwen3-30B-A3B, 128 experts, top-8) and deepseek
(deepseek-moe-16b, 64 experts, top-6):

- `humaneval/` — 164 prompts, 64 max tokens, seed 20260710.
- `humaneval-32prompt/` — 32-prompt smoke variant.
- `humaneval-bs256/` — the profiling-ll-pb-ep8sim serving workload replayed
  exactly: the 512-prompt multiset of both DP ranks' shards
  (`ep8sim_prompts.json`, reconstructed from the deterministic builder in
  run_controlled_ab.py and sha256-verified against the recorded
  `worker_meta.rank*.json` hashes), greedy, `ignore_eos`, 256 new tokens,
  prefix caching off, seed 0. Every layer carries ~251 synchronized 512-row
  decode launches — the input for the serving-matched Iagg sweep
  (`sweep_applicability.py --launch-set decode-steps --physical-sources 2`).
