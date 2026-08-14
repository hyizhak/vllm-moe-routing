#!/bin/bash
# =============================================================================
# post-balance-only (TopK+PB) benchmark on the *natural* humaneval dataset for
# mixtral + deepseek, via experiments/run_m_sweep.py. Direct run, NO SLURM.
#
# Standalone companion to run_scalability_sweep.sh, run_pb_only_imbalanced_sweep.sh,
# and run_laser_sweep.sh (does not use or modify any of them). Mode and dataset
# are fixed on purpose:
#   --mode post-balance-only : plain top-k assignment, then the hard EP-rank
#                              rebalance (LaserConfig.post_balance_only). The
#                              swept m value is the post-balance move-pool
#                              width, not the assignment width.
#   --dataset humaneval : real OpenAI HumanEval coding prompts served as-is
#                              from HF (experiments/utils/benchmark_dataset.py
#                              HumanEvalDataset). This is a *natural*, non-
#                              skewed load -- unlike --dataset imbalanced-random,
#                              humaneval has no hot-token mechanism, so this
#                              sweep measures post-balancing overhead/benefit
#                              on ordinary traffic rather than an artificially
#                              imbalanced one. For a skewed-load run, use
#                              run_pb_only_imbalanced_sweep.sh instead.
#
# Parallelism: DP = #GPUs, TP = 1, EP enabled, deepep_low_latency all2all,
# matching the committed dpepN-deepep-ll runs. Arrival rates bracket the
# measured saturation knee (mixtral 96 QPS @ 4 GPU, deepseek 80 QPS @ 4 GPU),
# scaled linearly in #GPUs.
#
# Resume-safety: before launching a (gpu, model) server, the script checks
# whether that model's PB-variant result folder already exists under
# $RESULT_ROOT/<g>gpu/ (i.e. <model>-laser-pb-only-*-<parallelism_label>-results)
# and skips the whole launch if so, instead of re-booting the server only to
# have run_m_sweep.py skip already-done points one by one. Set FORCE_RERUN=1
# to re-run anyway.
#
# Everything below is env-overridable. Examples:
#   ./run_pb_only_humaneval_sweep.sh                    # all 8 GPUs, both models
#   DRY_RUN=1 ./run_pb_only_humaneval_sweep.sh          # print, run nothing
#   MODELS="mixtral" ./run_pb_only_humaneval_sweep.sh
#   GPUS="4" ./run_pb_only_humaneval_sweep.sh
#   MIXTRAL_M="3 4 5" ./run_pb_only_humaneval_sweep.sh
#   FORCE_RERUN=1 ./run_pb_only_humaneval_sweep.sh      # redo models even if already done
# =============================================================================

set -Eeuo pipefail

# ------------------------------------------------------------------ paths ----
PROJECT_DIR="${PROJECT_DIR:-/tmp/workspace/vllm-moe-routing}"
SCR="${SCR:-/tmp/workspace}"
STAMP="$(date +%Y%m%d-%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_DIR/experiments/aws-results/pb-only-humaneval}"
LOG_DIR="${LOG_DIR:-$SCR/experiment-logs/pb-only-humaneval/${STAMP}}"

mkdir -p "$LOG_DIR" "$SCR/tmp" "$RESULT_ROOT"
exec > >(stdbuf -oL tee -a "$LOG_DIR/main.log") \
     2> >(stdbuf -oL tee -a "$LOG_DIR/main.err" >&2)

# ------------------------------------------------------------- experiment ----
MODE="post-balance-only"                      # fixed: this script's purpose
DATASET="humaneval"                           # fixed: this script's purpose
GPUS="${GPUS:-8}"                             # GPU counts (space list allowed)
MODELS="${MODELS:-mixtral deepseek}"

# Per-GPU saturation QPS, derived from the measured 4-GPU knee
# (mixtral 96 / deepseek 80).
MIXTRAL_SAT_PER_GPU="${MIXTRAL_SAT_PER_GPU:-2}"
DEEPSEEK_SAT_PER_GPU="${DEEPSEEK_SAT_PER_GPU:-2}"

# Bracket multipliers around the scaled saturation point (locate the knee).
MULTIPLIERS="${MULTIPLIERS:-0.25 0.5 0.7 0.85 1.0 1.15 1.3}"

# Single m per model = largest of candidate_m_values (mixtral [3,4,5]->5,
# deepseek [7,8,9]->9). In post-balance-only mode m is the move-pool width.
MIXTRAL_M="${MIXTRAL_M:-5}"
DEEPSEEK_M="${DEEPSEEK_M:-9}"

# Physical GPU ids available on the box; a run needing N takes the first N.
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"

# ------------------------------------------------------------- run knobs -----
# deepep_low_latency to stay consistent with the measured knees and the
# committed dpepN-deepep-ll results.
ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-deepep_low_latency}"
PORT="${PORT:-8000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
SLEEP_AFTER_STOP="${SLEEP_AFTER_STOP:-20}"
# DP+EP deepep_low_latency servers can crash on a cold torch-compile cache;
# retry unattended launches a few times.
SERVER_LAUNCH_RETRIES="${SERVER_LAUNCH_RETRIES:-3}"
REPEATS="${REPEATS:-1}"
POST_BALANCE_CAPACITY_FACTOR="${POST_BALANCE_CAPACITY_FACTOR:-1.1}"
REQUEST_DURATION="${REQUEST_DURATION:-60}"    # empty -> template default
WARMUP_PROMPTS="${WARMUP_PROMPTS:-}"          # empty -> template default (256)
INCLUDE_VANILLA="${INCLUDE_VANILLA:-1}"
# humaneval result filenames (bench_..._openai_humaneval.json) parse fine
# with the current tooling, so in-run summaries are safe here (unlike the
# imbalanced-random sweep, where filenames contain dots).
SUMMARIZE_WINS="${SUMMARIZE_WINS:-1}"
DRY_RUN="${DRY_RUN:-0}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"
# Skip a (gpu, model) launch entirely when its PB-variant result folder
# already exists (see header). FORCE_RERUN=1 disables the skip.
FORCE_RERUN="${FORCE_RERUN:-0}"

truthy() { case "${1,,}" in 1|true|yes|y|on) return 0;; *) return 1;; esac; }

# --------------------------------------------------------- runtime env -------
export TMPDIR="${TMPDIR:-$SCR/tmp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SCR/torchinductor-cache}"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR"
# deepep_low_latency DP chunking (NVSHMEM_QP_DEPTH must stay >= (chunk+1)*2
# while chunk=512).
export VLLM_MOE_DP_CHUNK_SIZE="${VLLM_MOE_DP_CHUNK_SIZE:-512}"
export NVSHMEM_QP_DEPTH="${NVSHMEM_QP_DEPTH:-2048}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# Single node: skip the aws-ofi-nccl (EFA) net plugin. Its libnccl-net.so
# trips DeepEP's duplicate-NCCL-runtime check at import, and its RDMA init
# fails on this box anyway (no EFA), so NCCL falls back regardless.
export NCCL_NET_PLUGIN="${NCCL_NET_PLUGIN:-none}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-ERROR}"
export VLLM_LOGGING_COLOR="${VLLM_LOGGING_COLOR:-0}"

cd "$PROJECT_DIR"
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
PY="${PY:-python}"
command -v "$PY" >/dev/null 2>&1 || PY="$PROJECT_DIR/.venv/bin/python"

SWEEP="$PROJECT_DIR/experiments/run_m_sweep.py"
[ -f "$SWEEP" ] || { echo "FATAL: run_m_sweep.py not found at $SWEEP"; exit 1; }

SWEEP_HELP="$("$PY" "$SWEEP" --help 2>&1 || true)"
grep -q -- "post-balance-only" <<<"$SWEEP_HELP" || {
    echo "FATAL: this checkout's run_m_sweep.py does not support --mode post-balance-only."
    echo "       (Also check that its dependencies import: $PY $SWEEP --help)"
    exit 2
}

# ------------------------------------------------------------- helpers -------
per_gpu_sat()   { case "$1" in mixtral) echo "$MIXTRAL_SAT_PER_GPU";; deepseek) echo "$DEEPSEEK_SAT_PER_GPU";; *) echo 0;; esac; }
m_values_for()  { case "$1" in mixtral) echo "$MIXTRAL_M";; deepseek) echo "$DEEPSEEK_M";; *) echo "";; esac; }

# variant_result_exists <model> -> true if the current $g/$PLABEL's PB-variant
# result folder for <model> is already on disk (folder_prefix "laser-pb-only"
# from run_m_sweep.py's variant_tag() for --mode post-balance-only).
variant_result_exists() {
    local model="$1"
    local -a matches
    shopt -s nullglob
    matches=("$RESULT_ROOT/${g}gpu/${model}-laser-pb-only-"*"-${PLABEL}-results")
    shopt -u nullglob
    [ "${#matches[@]}" -gt 0 ]
}

# arrival_rates <per_gpu_sat> <ngpu>  -> unique sorted integer QPS bracket
arrival_rates() {
    local base=$(( $1 * $2 ))
    awk -v base="$base" -v mults="$MULTIPLIERS" 'BEGIN{
        n=split(mults,a," "); for(i=1;i<=n;i++){v=int(base*a[i]+0.5); if(v<1)v=1; print v}
    }' | sort -n -u | tr "\n" " "
}

cuda_devices() {  # first N ids from GPU_IDS, comma-joined
    local n="$1"; local -a ids=($GPU_IDS)
    [ "${#ids[@]}" -ge "$n" ] || { echo "FATAL: need $n GPUs but GPU_IDS has ${#ids[@]}" >&2; return 1; }
    local IFS=,; echo "${ids[*]:0:$n}"
}

print_cmd() { printf "  +"; printf " %q" "$@"; printf "\n"; }

# ------------------------------------------------------------- plan ----------
echo "========== POST-BALANCE-ONLY HUMANEVAL (NATURAL LOAD) SWEEP =========="
date
echo "PROJECT_DIR=$PROJECT_DIR"
echo "RESULT_ROOT=$RESULT_ROOT"
echo "LOG_DIR=$LOG_DIR"
echo "GPUS=[$GPUS]  MODELS=[$MODELS]  MODE=$MODE  DATASET=$DATASET"
echo "CAPACITY_FACTOR=$POST_BALANCE_CAPACITY_FACTOR"
echo "MULTIPLIERS=[$MULTIPLIERS]  REPEATS=$REPEATS  DRY_RUN=$DRY_RUN"
echo
echo "Plan:"
for g in $GPUS; do
    for model in $MODELS; do
        echo "  $model ${g}GPU: m=[$(m_values_for "$model")] rates=[$(arrival_rates "$(per_gpu_sat "$model")" "$g")]"
    done
done
nl() { local c=0; for x in $1; do c=$((c+1)); done; echo $c; }
launches=$(( $(nl "$GPUS") * $(nl "$MODELS") * ( $(truthy "$INCLUDE_VANILLA" && echo 1 || echo 0) + 1 ) * REPEATS ))
echo
echo "~${launches} server launches. At ~6 arrival points x ${REQUEST_DURATION:-120}s + warmup + startup,"
echo "budget roughly 8-15 min per launch."

# ------------------------------------------------------------- main loop -----
for g in $GPUS; do
    DP="$g"; TP=1
    DEV="$(cuda_devices "$g")" || exit 1
    PLABEL="dpep${DP}-deepep-ll"

    for model in $MODELS; do
        MV="$(m_values_for "$model")"
        [ -n "$MV" ] || { echo "WARNING: no m values for model '$model', skipping."; continue; }
        if variant_result_exists "$model" && ! truthy "$FORCE_RERUN"; then
            echo "SKIP ${g}GPU | $model | $DATASET | $MODE — result folder already exists under $RESULT_ROOT/${g}gpu (set FORCE_RERUN=1 to redo)."
            continue
        fi
        RATES="$(arrival_rates "$(per_gpu_sat "$model")" "$g")"
        CFG="$PROJECT_DIR/experiments/combos-${model}.yaml"

        ARGS=(
            --model "$model"
            --dataset "$DATASET"
            --mode "$MODE"
            --post-balance-capacity-factor "$POST_BALANCE_CAPACITY_FACTOR"
            --data-parallel-size "$DP"
            --tensor-parallel-size "$TP"
            --enable-expert-parallel
            --all2all-backend "$ALL2ALL_BACKEND"
            --disable-prefix-caching
            --parallelism-label "$PLABEL"
            --m-values $MV
            --arrival-rates $RATES
            --port "$PORT"
            --startup-timeout "$STARTUP_TIMEOUT"
            --sleep-after-stop "$SLEEP_AFTER_STOP"
            --server-launch-retries "$SERVER_LAUNCH_RETRIES"
            --repeats "$REPEATS"
            --result-root "$RESULT_ROOT/${g}gpu"
        )
        [ -f "$CFG" ] && ARGS+=(--config-template "$CFG") || ARGS+=(--no-config-template)
        [ -n "$REQUEST_DURATION" ] && ARGS+=(--request-duration "$REQUEST_DURATION")
        [ -n "$WARMUP_PROMPTS" ]   && ARGS+=(--warmup-prompts "$WARMUP_PROMPTS")
        truthy "$INCLUDE_VANILLA"  && ARGS+=(--include-vanilla)  || ARGS+=(--no-include-vanilla)
        truthy "$SUMMARIZE_WINS"   && ARGS+=(--summarize-wins)   || ARGS+=(--no-summarize-wins)
        truthy "$DRY_RUN"          && ARGS+=(--dry-run)
        [ -n "$SERVE_EXTRA_ARGS" ] && { ARGS+=(--serve-extra-args); read -r -a _sea <<<"$SERVE_EXTRA_ARGS"; ARGS+=("${_sea[@]}"); }

        echo
        echo "========== ${g}GPU | $model | $DATASET | $MODE =========="
        echo "CUDA_VISIBLE_DEVICES=$DEV  DP=$DP TP=$TP  m=$MV  rates=[$RATES]"
        echo "result-root=$RESULT_ROOT/${g}gpu"
        print_cmd "$PY" experiments/run_m_sweep.py "${ARGS[@]}"

        if truthy "$DRY_RUN"; then
            CUDA_VISIBLE_DEVICES="$DEV" "$PY" experiments/run_m_sweep.py "${ARGS[@]}"
        else
            CUDA_VISIBLE_DEVICES="$DEV" /usr/bin/time -v \
                "$PY" experiments/run_m_sweep.py "${ARGS[@]}"
        fi
        echo "========== DONE ${g}GPU | $model | $DATASET | $MODE =========="
    done
done

echo
echo "========== SWEEP COMPLETE =========="
date
echo "Results: $RESULT_ROOT"
echo "Logs:    $LOG_DIR"
