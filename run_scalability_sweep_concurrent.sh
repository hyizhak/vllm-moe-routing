#!/bin/bash
# =============================================================================
# Concurrent wrapper around run_scalability_sweep.sh — does NOT modify or
# re-implement it, just invokes it many times as background subprocesses, one
# process per (model, dataset, mode) combo, each restricted to a disjoint GPU
# slice via CUDA_VISIBLE_DEVICES.
#
# For each GPU count `g` being swept, the GPU_IDS_POOL is divided into
# floor(pool_size / g) "slots"; that many combos run at once as a worker
# pool -- as soon as one combo's server run finishes, the next queued combo
# reuses its slot's GPU ids/port. With the default 8-GPU pool:
#   GPUS=2 -> 4 combos run concurrently (4 x 2 = 8 GPUs)
#   GPUS=4 -> 2 combos run concurrently (2 x 4 = 8 GPUs)
#   GPUS=8 -> 1 combo at a time (needs the whole box)
# Different GPU counts are still processed one after another (all GPUS=2 work
# finishes before GPUS=4 starts, etc.) -- only the combos *within* one GPU
# count run in parallel.
#
# All concurrent jobs share ONE $RESULT_ROOT (run_scalability_sweep.sh
# already namespaces results under $RESULT_ROOT/<g>gpu/<dataset>/<mode>/, so
# this is safe) but get their own GPU_IDS slice, PORT, LOG_DIR and
# TORCHINDUCTOR_CACHE_DIR/TMPDIR to avoid port collisions and concurrent-
# compile cache races.
#
# A combo that fails is reported but does not stop the others already
# running in the same GPU-count pool; the wrapper still exits non-zero
# before moving to the next GPU count if anything failed.
#
# Caveat carried over from the earlier discussion: concurrent DP+EP servers
# share the box's NVLink/PCIe fabric and CPU, so saturation-knee numbers
# measured this way may be noisier than a fully serial sweep. Use this when
# you're time-constrained and can tolerate that; for a clean scalability
# curve prefer running run_scalability_sweep.sh serially.
#
# Everything is env-overridable (same knobs as run_scalability_sweep.sh, plus
# GPU_IDS_POOL/BASE_PORT/SWEEP_SCRIPT below, forwarded to every combo).
# Examples:
#   ./run_scalability_sweep_concurrent.sh                    # full 2/4/8 sweep, auto-concurrency
#   DRY_RUN=1 ./run_scalability_sweep_concurrent.sh          # print, run nothing
#   GPUS="2 4" MODELS="mixtral" ./run_scalability_sweep_concurrent.sh
#   GPU_IDS_POOL="0 1 2 3" ./run_scalability_sweep_concurrent.sh  # only 4 physical GPUs -> GPUS=2 runs 2 at a time
# =============================================================================

set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-/tmp/workspace/vllm-moe-routing}"
SCR="${SCR:-/tmp/workspace}"
STAMP="$(date +%Y%m%d-%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_DIR/experiments/aws_results/scalability-${STAMP}}"
LOG_ROOT="${LOG_ROOT:-$SCR/experiment-logs/scalability-concurrent/${STAMP}}"
mkdir -p "$RESULT_ROOT" "$LOG_ROOT"

SWEEP_SCRIPT="${SWEEP_SCRIPT:-$PROJECT_DIR/run_scalability_sweep.sh}"
[ -f "$SWEEP_SCRIPT" ] || { echo "FATAL: $SWEEP_SCRIPT not found"; exit 1; }

GPUS="${GPUS:-2 4 8}"
MODELS="${MODELS:-mixtral deepseek}"
DATASETS="${DATASETS:-gsm8k humaneval}"
MODES="${MODES:-comm-only post-balance}"
GPU_IDS_POOL="${GPU_IDS_POOL:-0 1 2 3 4 5 6 7}"
BASE_PORT="${BASE_PORT:-8000}"
DRY_RUN="${DRY_RUN:-0}"

pool_arr=($GPU_IDS_POOL)
pool_size=${#pool_arr[@]}

echo "========== CONCURRENT SCALABILITY SWEEP =========="
date
echo "SWEEP_SCRIPT=$SWEEP_SCRIPT"
echo "RESULT_ROOT=$RESULT_ROOT"
echo "LOG_ROOT=$LOG_ROOT"
echo "GPUS=[$GPUS]  MODELS=[$MODELS]  DATASETS=[$DATASETS]  MODES=[$MODES]"
echo "GPU_IDS_POOL=[$GPU_IDS_POOL] (size=$pool_size)  DRY_RUN=$DRY_RUN"
echo

# launch_combo <slot> <g> <model> <dataset> <mode> -- backgrounds the job
# directly in THIS shell (not via command substitution, which would fork a
# subshell and make the job unreachable by this script's `wait`) and sets
# LAST_PID.
launch_combo() {
    local s="$1" g="$2" model="$3" dataset="$4" mode="$5"
    local ids="${pool_arr[*]:$((s * g)):g}"
    local port=$((BASE_PORT + s))
    local job_tag="${g}gpu-slot${s}-${model}-${dataset}-${mode}"
    local job_log_dir="$LOG_ROOT/$job_tag"
    local job_cache_dir="$SCR/torchinductor-cache-${job_tag}"
    local job_tmp_dir="$SCR/tmp-${job_tag}"
    mkdir -p "$job_log_dir" "$job_cache_dir" "$job_tmp_dir"
    echo "  [slot $s] launch GPUS=$g model=$model dataset=$dataset mode=$mode GPU_IDS=[$ids] PORT=$port"
    (
        GPUS="$g" \
        GPU_IDS="$ids" \
        PORT="$port" \
        MODELS="$model" \
        DATASETS="$dataset" \
        MODES="$mode" \
        RESULT_ROOT="$RESULT_ROOT" \
        LOG_DIR="$job_log_dir" \
        TORCHINDUCTOR_CACHE_DIR="$job_cache_dir" \
        TMPDIR="$job_tmp_dir" \
        DRY_RUN="$DRY_RUN" \
        bash "$SWEEP_SCRIPT"
    ) &
    LAST_PID=$!
}

for g in $GPUS; do
    concurrency=$(( pool_size / g ))
    if [ "$concurrency" -lt 1 ]; then
        echo "FATAL: GPUS=$g exceeds GPU_IDS_POOL size $pool_size ($GPU_IDS_POOL)."
        exit 2
    fi

    combos=()
    for model in $MODELS; do
        for dataset in $DATASETS; do
            for mode in $MODES; do
                combos+=("$model|$dataset|$mode")
            done
        done
    done

    echo "---- GPUS=$g : ${#combos[@]} combos, $concurrency concurrent (${concurrency}x${g}=$((concurrency * g))/${pool_size} GPUs) ----"

    declare -A slot_pid=()
    idx=0
    fail=0

    for ((s = 0; s < concurrency && idx < ${#combos[@]}; s++)); do
        IFS='|' read -r model dataset mode <<< "${combos[$idx]}"
        launch_combo "$s" "$g" "$model" "$dataset" "$mode"
        slot_pid[$s]="$LAST_PID"
        idx=$((idx + 1))
    done

    while [ "${#slot_pid[@]}" -gt 0 ]; do
        done_pid=""
        wait -n -p done_pid "${slot_pid[@]}" || fail=1
        for s in "${!slot_pid[@]}"; do
            if [ "${slot_pid[$s]}" = "$done_pid" ]; then
                unset "slot_pid[$s]"
                if [ "$idx" -lt "${#combos[@]}" ]; then
                    IFS='|' read -r model dataset mode <<< "${combos[$idx]}"
                    launch_combo "$s" "$g" "$model" "$dataset" "$mode"
                    slot_pid[$s]="$LAST_PID"
                    idx=$((idx + 1))
                fi
                break
            fi
        done
    done
    unset slot_pid

    echo "---- GPUS=$g done (fail=$fail) ----"
    echo
    [ "$fail" -eq 0 ] || { echo "FATAL: at least one combo failed for GPUS=$g; stopping before the next GPU count."; exit 3; }
done

echo "========== ALL DONE =========="
date
echo "Results: $RESULT_ROOT"
echo "Logs:    $LOG_ROOT"
