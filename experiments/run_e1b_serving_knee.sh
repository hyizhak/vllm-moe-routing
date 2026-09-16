#!/usr/bin/env bash
# E1b (experiment_plan.md): serving-knee refinement around each model's
# light-load flip, under uniform hygiene (fresh root, restart-per-repeat,
# 3-repeat medians). ar -> realized decode seqs/rank is derived afterwards
# via Little's law (request_throughput x e2el) from the summary CSVs, so no
# extra instrumentation rides along.
#
# qwen:    ar {4,6,8,10} on gsm8k + humaneval (flip was between ar4 and ar8)
# mixtral: ar {2,3,4,5} on humaneval (ar2 regressed -3.5%, ar4 ~ flat)
set -u
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HOME=~/data/huggingface
ROOT=full-results/serving-e1b-knee
mkdir -p "$ROOT"

knee() {
  local model=$1 dataset=$2 mval=$3 rates=$4
  echo "[e1b $(date +%F\ %T)] KNEE $model $dataset (m: $mval; ar: $rates)"
  python run_m_sweep.py --model "$model" --dataset "$dataset" \
    --mode comm-only --m-values $mval --include-vanilla \
    --data-parallel-size 2 --enable-expert-parallel \
    --all2all-backend deepep_high_throughput \
    --arrival-rates $rates --request-duration 60 --repeats 3 \
    --restart-per-repeat \
    --result-root "$ROOT/$model-$dataset" \
    && echo "[e1b $(date +%F\ %T)] DONE $model-$dataset" \
    || echo "[e1b $(date +%F\ %T)] FAIL $model-$dataset"
}

knee qwen    gsm8k     22 "4 6 8 10"
knee qwen    humaneval 22 "4 6 8 10"
knee mixtral humaneval 5  "2 3 4 5"

echo "[e1b $(date +%F\ %T)] E1B-COMPLETE"
