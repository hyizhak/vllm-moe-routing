#!/usr/bin/env bash
# Fresh serving suite (2026-08-11, user-specified arrival grids):
#   mixtral:        arrival rates 2 4 6 8 10
#   deepseek/qwen:  arrival rates 2 4 8 12 16 20
# baseline (vanilla) + LASER comm-only at each model's m-values, both
# datasets, default concurrency cap 512, 60 s measured windows.
# Plus mc1024 saturation probes (the controlled bs512 regime), unprofiled
# for TPOT and nsys-disposable for interval decomposition.
# All results under experiments/full-results/serving-20260811/.
set -u
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HOME=~/data/huggingface
ROOT=full-results/serving-20260811
mkdir -p "$ROOT"

sweep() {
  local model=$1 dataset=$2 mvals=$3 rates=$4
  echo "[suite $(date +%H:%M:%S)] SWEEP $model $dataset (m: $mvals; ar: $rates)"
  python run_m_sweep.py --model "$model" --dataset "$dataset" \
    --mode comm-only --m-values $mvals --include-vanilla \
    --data-parallel-size 2 --enable-expert-parallel \
    --all2all-backend deepep_high_throughput \
    --arrival-rates $rates --request-duration 60 --repeats 3 \
    --result-root "$ROOT/$model-$dataset" \
    && echo "[suite $(date +%H:%M:%S)] DONE $model-$dataset" \
    || echo "[suite $(date +%H:%M:%S)] FAIL $model-$dataset"
}

probe() {
  local model=$1 mvals=$2 extra=$3 tag=$4
  echo "[suite $(date +%H:%M:%S)] PROBE $model gsm8k mc1024 $tag"
  python run_m_sweep.py --model "$model" --dataset gsm8k \
    --mode comm-only --m-values $mvals --include-vanilla \
    --data-parallel-size 2 --enable-expert-parallel \
    --all2all-backend deepep_high_throughput \
    --concurrency-prompts 1024x1024 --arrival-rates 64 \
    --request-duration 60 \
    --result-root "$ROOT/$model-gsm8k-mc1024$tag" $extra \
    && echo "[suite $(date +%H:%M:%S)] DONE $model-mc1024$tag" \
    || echo "[suite $(date +%H:%M:%S)] FAIL $model-mc1024$tag"
}

sweep mixtral  gsm8k     "3 4 5"    "2 4 6 8 10"
sweep mixtral  humaneval "3 4 5"    "2 4 6 8 10"
sweep deepseek gsm8k     "22 26 30" "2 4 8 12 16 20"
sweep deepseek humaneval "22 26 30" "2 4 8 12 16 20"
sweep qwen     gsm8k     "22 26 30" "2 4 8 12 16 20"
sweep qwen     humaneval "22 26 30" "2 4 8 12 16 20"

echo "[suite $(date +%H:%M:%S)] SUITE-COMPLETE"
