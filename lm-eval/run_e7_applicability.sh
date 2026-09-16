#!/usr/bin/env bash
# E7 applicability accuracy campaign driver (experiment_plan.md E7).
# Sequential: one vLLM server owns both GPUs at a time. Restart-safe:
# run_lm_eval.py skips configs whose output already covers all tasks.
set -u
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HOME=~/data/huggingface

CONFIG_DIR=configs/generated/e7-applicability
STATUS_LOG=full-results/e7_status.log
mkdir -p full-results
touch "$STATUS_LOG"

# Order: deepseek (smallest, fastest signal) -> mixtral (incl. comm-tail)
# -> qwen (heaviest). pb arm first so the pb-active check lands early.
RUNS=(
  e7-deepseek-pb-cf1p0-ht
  e7-deepseek-vanilla-ht
  e7-deepseek-pb-cf1p0-ep8sim-ht
  e7-mixtral-commtail-frz1-t0p02
  e7-mixtral-commtail-frz1-t0p05
  e7-mixtral-vanilla-ht
  e7-mixtral-pb-cf1p0-ht
  e7-mixtral-pb-cf1p0-ep8sim-ht
  e7-qwen-vanilla-ht
  e7-qwen-pb-cf1p0-ht
  e7-qwen-pb-cf1p0-ep8sim-ht
)

for run in "${RUNS[@]}"; do
  cfg="$CONFIG_DIR/$run.yaml"
  out="full-results/$run"
  echo "[e7 $(date +%F\ %T)] START $run" | tee -a "$STATUS_LOG"
  python run_lm_eval.py "$cfg" > "full-results/${run}.runner.log" 2>&1
  rc=$?

  verdict="rc=$rc"
  serve_log="$out/vllm_serve.log"
  if [[ "$run" == *pb-* && -f "$serve_log" ]]; then
    # pb validity check: the union-batch disable warning must be ABSENT.
    if grep -q "post-balancing disabled" "$serve_log"; then
      verdict="$verdict PB-DISABLED(BAD)"
    else
      verdict="$verdict pb-enabled-ok"
    fi
  fi
  if [[ -f "$out/results_all_tasks.json" ]]; then
    verdict="$verdict results-json-present"
  else
    verdict="$verdict RESULTS-MISSING"
  fi
  echo "[e7 $(date +%F\ %T)] DONE  $run $verdict" | tee -a "$STATUS_LOG"
done

echo "[e7 $(date +%F\ %T)] CAMPAIGN-COMPLETE" | tee -a "$STATUS_LOG"
