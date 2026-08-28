#!/usr/bin/env bash
# Tune the BATCHED fused-MoE Triton configs for the three wired MoE models at
# ep2 and ep8, on this box's H200s.
#
# Kernel: the DeepEP low-latency decode path runs BatchedTritonExperts
# (batched_triton_kernel, ~73% of decode GPU time here), NOT the contiguous
# fused_experts that benchmark_moe.py tunes. So this drives
# benchmark_batched_moe.py, whose sweep axis is max_num_tokens (per-expert
# capacity) -- the key BatchedTritonExperts actually looks its config up with.
# Emitted files carry a ",batched=true" selector so they cannot collide with
# the contiguous configs.
#
# EP note: benchmark_moe.py with --enable-expert-parallel sets
# E = num_experts / tp_size, so "-tp 2" and "-tp 8" ARE ep2 and ep8. The
# tuned config depends only on (E, N, dtype, GPU type), not on how many GPUs
# are physically present -- so the ep8 configs are valid for the 2x4 H200
# box even though they are tuned here.
#
# GPU pinning: GPUs 2-3 were running another job, so Ray is restricted to
# GPUs 0-1 via CUDA_VISIBLE_DEVICES. Widen it if the box frees up.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export HF_HOME=/home/yizhan/data/huggingface   # the profile value has a literal ~
export CUDA_VISIBLE_DEVICES="${MOE_TUNE_GPUS:-0,1}"

# Tuned JSONs are written straight to the directory vLLM actually reads at
# runtime, so they take effect with no copy step. Logs stay out of the source
# tree. Delete the E=*.json files to revert to vLLM's default heuristic.
CONFIGDIR="${MOE_TUNE_CONFIGDIR:-vllm/model_executor/layers/fused_moe/configs}"
OUTDIR="${MOE_TUNE_OUTDIR:-experiments/full-results/moe-tuning}"
mkdir -p "$OUTDIR" "$CONFIGDIR"

# model_tag | hf id | trust_remote_code | dtype flag
JOBS=(
  "deepseek|deepseek-ai/deepseek-moe-16b-chat|1|"
  "qwen|Qwen/Qwen3-30B-A3B-Instruct-2507|1|"
  "mixtral|neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8|0|--dtype fp8_w8a8"
)

for ep in 2 8; do
  for job in "${JOBS[@]}"; do
    IFS='|' read -r tag model trc dtype <<< "$job"
    log="$OUTDIR/${tag}-ep${ep}.log"
    extra=""
    [ "$trc" = "1" ] && extra="--trust-remote-code"
    echo "=== $(date -Is)  START ${tag} ep${ep}" | tee -a "$OUTDIR/progress.log"
    # shellcheck disable=SC2086
    .venv/bin/python benchmarks/kernels/benchmark_batched_moe.py \
      --model "$model" $extra $dtype \
      -tp "$ep" --enable-expert-parallel \
      --tune --save-dir "$CONFIGDIR" \
      > "$log" 2>&1
    rc=$?
    echo "=== $(date -Is)  END   ${tag} ep${ep} rc=${rc}" | tee -a "$OUTDIR/progress.log"
  done
done

echo "=== $(date -Is)  ALL DONE" | tee -a "$OUTDIR/progress.log"
ls -la "$CONFIGDIR"/E=*device_name=NVIDIA_H200*batched=true.json 2>/dev/null
