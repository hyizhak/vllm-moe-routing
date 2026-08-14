#!/bin/bash
# =============================================================================
# LASER GPU-scalability sweep (2 / 4 / 8 GPUs) — direct run, NO SLURM.
#
# Derived from the laser-load-comm SLURM template, stripped of SLURM/module
# machinery and re-parameterized to measure scalability with expert count /
# GPU count. For each GPU count we sweep a *scaled* arrival-rate bracket around
# the saturation point so the latency/throughput knee and the LASER-vs-vanilla
# delta are captured with a handful of points per config instead of a full
# dense sweep.
#
# Parallelism (comm-only / post-balance): DP = #GPUs, TP = 1, EP enabled,
# deepep_low_latency all2all. So #GPUs == --data-parallel-size.
#
# Arrival-rate scaling: linear in #GPUs from the known 4-GPU saturation points
#   mixtral  : 96 QPS @ 4 GPU  -> 24 QPS/GPU
#   deepseek : 80 QPS @ 4 GPU  -> 20 QPS/GPU
# Per (model, #GPU): rate = round(per_gpu_sat * #GPU * mult) for each mult in
# MULTIPLIERS. 0.7..1.3 brackets the knee below and above so scaling can be
# read even if it is sub-linear.
#
# Everything below is env-overridable. Examples:
#   ./run_scalability_sweep.sh                       # full 2/4/8 sweep
#   GPUS="4" MODELS="mixtral" DATASETS="gsm8k" ./run_scalability_sweep.sh
#   DRY_RUN=1 ./run_scalability_sweep.sh             # print commands, run nothing
#   MULTIPLIERS="0.9 1.0 1.1" ./run_scalability_sweep.sh   # cheaper 3-point bracket
# =============================================================================

set -Eeuo pipefail

# ------------------------------------------------------------------ paths ----
PROJECT_DIR="${PROJECT_DIR:-/tmp/workspace/vllm-moe-routing}"
SCR="${SCR:-/tmp/workspace}"
STAMP="$(date +%Y%m%d-%H%M%S)"
RESULT_ROOT="${RESULT_ROOT:-$PROJECT_DIR/experiments/aws-results/scalability-${STAMP}}"
LOG_DIR="${LOG_DIR:-$SCR/experiment-logs/scalability/${STAMP}}"

mkdir -p "$LOG_DIR" "$SCR/tmp" "$RESULT_ROOT"
exec > >(stdbuf -oL tee -a "$LOG_DIR/main.log") \
     2> >(stdbuf -oL tee -a "$LOG_DIR/main.err" >&2)

# ------------------------------------------------------------- experiment ----
GPUS="${GPUS:-2 4 8}"                         # GPU counts to sweep
MODELS="${MODELS:-mixtral deepseek}"
DATASETS="${DATASETS:-gsm8k humaneval}"
MODES="${MODES:-comm-only post-balance}"

# Per-GPU saturation QPS, derived from the measured 4-GPU knee.
MIXTRAL_SAT_PER_GPU="${MIXTRAL_SAT_PER_GPU:-4}"    # 96 / 4
DEEPSEEK_SAT_PER_GPU="${DEEPSEEK_SAT_PER_GPU:-4}"  # 80 / 4

# Bracket multipliers around the scaled saturation point (locate the knee).
MULTIPLIERS="${MULTIPLIERS:-0.5 1.0 2.0}"

# Single m per model = largest of candidate_m_values (mixtral [3,4,5]->5,
# deepseek [7,8,9]->9) to keep the sweep short. Set to a space list for several.
MIXTRAL_M="${MIXTRAL_M:-5}"
DEEPSEEK_M="${DEEPSEEK_M:-9}"

# Physical GPU ids available on the box; a run needing N takes the first N.
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6 7}"

# ------------------------------------------------------------- run knobs -----
# NOTE: run_m_sweep's --all2all-backend default flipped to deepep_high_throughput
# in the pulled code, but the measured 4-GPU knee (mixtral 96 / deepseek 80) and
# the committed dpep4-deepep-ll results are all deepep_low_latency, so we pin ll
# explicitly here to keep the scalability curve consistent with those numbers.
ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-deepep_low_latency}"
PORT="${PORT:-8000}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-900}"
SLEEP_AFTER_STOP="${SLEEP_AFTER_STOP:-20}"
# DP+EP deepep_low_latency servers can crash on a cold torch-compile cache
# (DeepEP LL kernel race at startup); run_m_sweep --server-launch-retries
# relaunches the server that many times. Bumped above the default (1) so an
# unattended 2/4/8 sweep survives cold-cache startup flakes.
SERVER_LAUNCH_RETRIES="${SERVER_LAUNCH_RETRIES:-3}"
REPEATS="${REPEATS:-1}"
EPSILON_HIGH="${EPSILON_HIGH:-1.0}"
T_FIX="${T_FIX:-0.3}"                          # matches the new run_m_sweep default
LOCALITY_BIAS="${LOCALITY_BIAS:-5.0}"
POST_BALANCE_CAPACITY_FACTOR="${POST_BALANCE_CAPACITY_FACTOR:-1.1}"
REQUEST_DURATION="${REQUEST_DURATION:-60}"      # empty -> template default (120s)
WARMUP_PROMPTS="${WARMUP_PROMPTS:-}"          # empty -> template default (256)
INCLUDE_VANILLA="${INCLUDE_VANILLA:-1}"
SUMMARIZE_WINS="${SUMMARIZE_WINS:-1}"
DRY_RUN="${DRY_RUN:-0}"
SERVE_EXTRA_ARGS="${SERVE_EXTRA_ARGS:-}"

truthy() { case "${1,,}" in 1|true|yes|y|on) return 0;; *) return 1;; esac; }

# --------------------------------------------------------- runtime env -------
export TMPDIR="${TMPDIR:-$SCR/tmp}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SCR/torchinductor-cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv_cache}"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$UV_CACHE_DIR"
# deepep_low_latency DP chunking (kept from the SLURM template; NVSHMEM_QP_DEPTH
# must stay >= (chunk+1)*2 while chunk=512).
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

# --------------------------------------------------- mode-support preflight --
SWEEP_HELP="$("$PY" "$SWEEP" --help 2>&1 || true)"
mode_supported() { grep -q -- "$1" <<<"$SWEEP_HELP"; }
has_capacity_factor() { grep -q -- "--post-balance-capacity-factor" <<<"$SWEEP_HELP"; }

SUPPORTED_MODES=()
for m in $MODES; do
    case "$m" in
        comm-only|comm|load) mode_supported "$m" && SUPPORTED_MODES+=("$m") ;;
        post-balance|post-balance-only|tuner)
            if mode_supported "$m"; then
                SUPPORTED_MODES+=("$m")
            else
                echo "WARNING: mode '$m' is NOT supported by this checkout's run_m_sweep.py"
                echo "         (--mode choices seen: $(grep -o -- '--mode {[^}]*}' <<<"$SWEEP_HELP" | head -1))."
                echo "         Skipping '$m'. Pull the post-balance branch to include it."
            fi ;;
        *) echo "WARNING: unknown mode '$m' skipped." ;;
    esac
done
[ "${#SUPPORTED_MODES[@]}" -gt 0 ] || { echo "FATAL: no supported modes to run."; exit 2; }

# ------------------------------------------------------------- helpers -------
per_gpu_sat() { case "$1" in mixtral) echo "$MIXTRAL_SAT_PER_GPU";; deepseek) echo "$DEEPSEEK_SAT_PER_GPU";; *) echo 0;; esac; }
m_values_for() { case "$1" in mixtral) echo "$MIXTRAL_M";; deepseek) echo "$DEEPSEEK_M";; *) echo "";; esac; }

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

# ------------------------------------------------------------- plan / estimate
echo "========== SCALABILITY SWEEP =========="
date
echo "PROJECT_DIR=$PROJECT_DIR"
echo "RESULT_ROOT=$RESULT_ROOT"
echo "LOG_DIR=$LOG_DIR"
echo "GPUS=[$GPUS]  MODELS=[$MODELS]  DATASETS=[$DATASETS]  MODES=[${SUPPORTED_MODES[*]}]"
echo "MULTIPLIERS=[$MULTIPLIERS]  REPEATS=$REPEATS  DRY_RUN=$DRY_RUN"
echo
echo "Arrival-rate plan (QPS):"
for model in $MODELS; do
    for g in $GPUS; do
        echo "  $model  ${g}GPU (m=$(m_values_for "$model")): $(arrival_rates "$(per_gpu_sat "$model")" "$g")"
    done
done

# rough server-launch count (1 laser + 1 vanilla) per (gpu,model,dataset,mode)
nl() { local c=0; for x in $1; do c=$((c+1)); done; echo $c; }
launches=$(( $(nl "$GPUS") * $(nl "$MODELS") * $(nl "$DATASETS") * ${#SUPPORTED_MODES[@]} * 2 * REPEATS ))
echo
echo "~${launches} server launches (1 laser + 1 vanilla each). At ~3 arrival points x 60s + startup,"
echo "budget roughly 4-8 min per launch. Trim MULTIPLIERS / DATASETS / MODES to fit your window."
echo

# ------------------------------------------------------------- main loop -----
for g in $GPUS; do
    DP="$g"; TP=1
    DEV="$(cuda_devices "$g")" || exit 1
    PLABEL="dpep${DP}-deepep-ll"

    for model in $MODELS; do
        MV="$(m_values_for "$model")"
        RATES="$(arrival_rates "$(per_gpu_sat "$model")" "$g")"
        for dataset in $DATASETS; do
            for mode in "${SUPPORTED_MODES[@]}"; do
                MODE_RESULT_ROOT="$RESULT_ROOT/${g}gpu/$dataset/$mode"
                CFG="$PROJECT_DIR/experiments/combos-${model}.yaml"

                ARGS=(
                    --model "$model"
                    --dataset "$dataset"
                    --mode "$mode"
                    --data-parallel-size "$DP"
                    --tensor-parallel-size "$TP"
                    --enable-expert-parallel
                    --all2all-backend "$ALL2ALL_BACKEND"
                    --disable-prefix-caching
                    --parallelism-label "$PLABEL"
                    --m-values $MV
                    --arrival-rates $RATES
                    --epsilon-high "$EPSILON_HIGH"
                    --t-fix "$T_FIX"
                    --locality-bias "$LOCALITY_BIAS"
                    --port "$PORT"
                    --startup-timeout "$STARTUP_TIMEOUT"
                    --sleep-after-stop "$SLEEP_AFTER_STOP"
                    --repeats "$REPEATS"
                    --result-root "$MODE_RESULT_ROOT"
                )
                # --server-launch-retries is only in the updated run_m_sweep; add
                # it only when supported so the script still works on older checkouts.
                grep -q -- "--server-launch-retries" <<<"$SWEEP_HELP" \
                    && ARGS+=(--server-launch-retries "$SERVER_LAUNCH_RETRIES")
                [ -f "$CFG" ] && ARGS+=(--config-template "$CFG") || ARGS+=(--no-config-template)
                [ -n "$REQUEST_DURATION" ] && ARGS+=(--request-duration "$REQUEST_DURATION")
                [ -n "$WARMUP_PROMPTS" ]   && ARGS+=(--warmup-prompts "$WARMUP_PROMPTS")
                truthy "$INCLUDE_VANILLA"  && ARGS+=(--include-vanilla)   || ARGS+=(--no-include-vanilla)
                truthy "$SUMMARIZE_WINS"   && ARGS+=(--summarize-wins)    || ARGS+=(--no-summarize-wins)
                case "$mode" in
                    post-balance|post-balance-only|tuner)
                        has_capacity_factor && ARGS+=(--post-balance-capacity-factor "$POST_BALANCE_CAPACITY_FACTOR") ;;
                esac
                truthy "$DRY_RUN" && ARGS+=(--dry-run)
                [ -n "$SERVE_EXTRA_ARGS" ] && { ARGS+=(--serve-extra-args); read -r -a _sea <<<"$SERVE_EXTRA_ARGS"; ARGS+=("${_sea[@]}"); }

                echo
                echo "========== ${g}GPU | $model | $dataset | $mode =========="
                echo "CUDA_VISIBLE_DEVICES=$DEV  DP=$DP TP=$TP  m=$MV  rates=[$RATES]"
                echo "result-root=$MODE_RESULT_ROOT"
                print_cmd "$PY" experiments/run_m_sweep.py "${ARGS[@]}"

                if truthy "$DRY_RUN"; then
                    CUDA_VISIBLE_DEVICES="$DEV" "$PY" experiments/run_m_sweep.py "${ARGS[@]}"
                else
                    CUDA_VISIBLE_DEVICES="$DEV" /usr/bin/time -v \
                        "$PY" experiments/run_m_sweep.py "${ARGS[@]}"
                fi
                echo "========== DONE ${g}GPU | $model | $dataset | $mode =========="
            done
        done
    done
done

echo
echo "========== SWEEP COMPLETE =========="
date
echo "Results: $RESULT_ROOT"
echo "Logs:    $LOG_DIR"
