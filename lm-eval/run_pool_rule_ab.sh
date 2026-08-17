#!/usr/bin/env bash
# Run the candidate-pool rule A/B across all five lm-eval tasks.
#
# Each arm brings up its own vLLM server (DP=2 + EP), evaluates gsm8k,
# arc_easy, arc_challenge, mmlu and humaneval_instruct, then tears it down.
# Arms are sequential because they contend for the same two GPUs.
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
LOG_DIR="${LOG_DIR:-lm-eval/pool-rule-logs}"
mkdir -p "$LOG_DIR"

CONFIGS=(
  lm-eval/configs/pool-rules/deepseek_control-tfix0p3.yaml
  lm-eval/configs/pool-rules/deepseek_frz4-tfix0p05-strat.yaml
  lm-eval/configs/pool-rules/qwen_control-tfix0p3.yaml
  lm-eval/configs/pool-rules/qwen_frz4-tfix0p05-strat.yaml
)

export HF_HOME="${HF_HOME:-$HOME/data/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
# A silent fallback to the generic routing path would evaluate a different
# algorithm than the one being tested.
export VLLM_LASER_DISABLE_FALLBACK=1

for cfg in "${CONFIGS[@]}"; do
  name="$(basename "$cfg" .yaml)"
  echo "=== $name : $(date -Is) ==="
  .venv/bin/python lm-eval/run_lm_eval.py "$cfg" > "$LOG_DIR/$name.log" 2>&1
  status=$?
  echo "=== $name exit=$status : $(date -Is) ==="
  if [ $status -ne 0 ]; then
    echo "--- tail of $LOG_DIR/$name.log ---"
    tail -25 "$LOG_DIR/$name.log"
  fi
done

echo "=== summary ==="
.venv/bin/python lm-eval/summarize_5task.py \
  lm-eval/full-results/deepseek-vanilla \
  lm-eval/full-results/deepseek-control-tfix0p3 \
  lm-eval/full-results/deepseek-frz4-tfix0p05-strat \
  lm-eval/full-results/qwen-vanilla \
  lm-eval/full-results/qwen-control-tfix0p3 \
  lm-eval/full-results/qwen-frz4-tfix0p05-strat
