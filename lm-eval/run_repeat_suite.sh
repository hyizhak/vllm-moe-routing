#!/usr/bin/env bash
# Run-to-run variance suite: 4 repeats x 21 cells (3 models x {vanilla,
# comm-only x3 m, pb-only x3 m}) x 5 lm-eval tasks = 84 runs.
#
# Ordering is REPEAT-MAJOR: the whole 21-cell grid completes at s1 before s2
# starts, so an interrupted suite still leaves whole repeats of every
# cell rather than 4 repeats of a few cells. Models are grouped inside a pass
# to keep the weight page-cache warm.
#
# Each run brings up its own vLLM server (DP=2 + EP, deepep_high_throughput)
# and tears it down (backend and seed come from the config); arms are
# sequential because they share the two GPUs.
# Re-running is safe: run_lm_eval.py skips an output dir that already has all
# five tasks, so this doubles as the resume path.
#
#   ./run_repeat_suite.sh              # everything still outstanding
#   DRY_RUN=1 ./run_repeat_suite.sh    # print the order, run nothing
#   REPEATS="2 3" ./run_repeat_suite.sh
#   GPUS=0,1 ./run_repeat_suite.sh
#   ONLY_CELLS="mixtral-comm-tail-t0p2-m3" ./run_repeat_suite.sh
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
CFG_DIR="lm-eval/configs/repeats"
LOG_DIR="${LOG_DIR:-lm-eval/repeat-logs}"
STATUS="$LOG_DIR/status.csv"
REPEATS="${REPEATS:-1 2 3 4}"
# Candidate pool to pick a free PAIR from, re-picked before every run. The
# box is shared and ownership churns mid-sweep, so pinning one pair either
# stalls behind another user or races their benchmarks.
GPUS="${GPUS:-0,1,2,3}"
DRY_RUN="${DRY_RUN:-0}"
# Highest per-GPU MiB still considered "free" -- an idle H200 reports a few MiB.
FREE_MIB="${FREE_MIB:-2000}"
# How long to wait for someone else's job to release the GPUs before skipping.
WAIT_MAX_S="${WAIT_MAX_S:-28800}"

mkdir -p "$LOG_DIR"
[ -f "$STATUS" ] || echo "cell,repeat,started,ended,seconds,exit,note" > "$STATUS"

export HF_HOME="${HF_HOME:-$HOME/data/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# CUDA_VISIBLE_DEVICES is set per run, from the pair picked below.
# The all2all backend and the LASER env come from each config, so they are
# recorded with the run instead of depending on this shell.

# ---- ordering -------------------------------------------------------------
cells_for_model() {
  local model="$1" ms
  case "$model" in
    mixtral) ms="3 4 5" ;;
    *)       ms="10 16 22" ;;
  esac
  echo "${model}-vanilla"
  for m in $ms; do echo "${model}-comm-only-m${m}"; done
  for m in $ms; do echo "${model}-pb-only-ep8sim-cf1p0-m${m}"; done
  for m in $ms; do echo "${model}-comm-tail-m${m}"; done
  # Mixtral only: comm-tail at t_fix 0.15 as well as 0. Its freeze caps at
  # 1 of 2 slots, so the threshold is the only other lever it has; 0.15 was
  # rejected once at n=1 (2026-08-18) and is re-measured here with 4 seeds.
  if [ "$model" = "mixtral" ]; then
    for m in $ms; do echo "${model}-comm-tail-t0p15-m${m}"; done
  fi
}

ORDER=()
for n in $REPEATS; do
  for model in ${MODELS:-deepseek qwen mixtral}; do
    while read -r cell; do ORDER+=("${cell}|${n}"); done < <(cells_for_model "$model")
  done
done

# ONLY_CELLS replaces the walk with an explicit space-separated cell list,
# crossed with REPEATS. For gated escalation arms: their configs exist and are
# reproducible, but they must not run as part of the default sweep.
if [ -n "${ONLY_CELLS:-}" ]; then
  ORDER=()
  for n in $REPEATS; do
    for want in $ONLY_CELLS; do ORDER+=("${want}|${n}"); done
  done
fi

TOTAL=${#ORDER[@]}
if [ "$DRY_RUN" = "1" ]; then
  printf '%s\n' "${ORDER[@]}" | nl -w3 -s'  ' | sed 's/|/  s/'
  echo "total: $TOTAL runs"
  exit 0
fi

# ---- GPU guards -----------------------------------------------------------
# Never touch another user's processes: wait them out, and only reap vLLM
# leftovers this account owns.
PAIR=""

# A GPU counts as free only if it is BOTH near-empty AND has no other
# account's process on it. Memory alone is not enough: a job that started a
# few seconds ago has not allocated yet and would read as idle, and claiming
# it would land us on top of someone else's run.
gpu_free() {
  local idx="$1" used uuid pid owner
  used=$(nvidia-smi --id="$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
  [ -n "$used" ] || return 1
  [ "$used" -le "$FREE_MIB" ] || return 1
  uuid=$(nvidia-smi --id="$idx" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  [ -n "$uuid" ] || return 1
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
               | grep -F "$uuid" | cut -d, -f2 | tr -d ' '); do
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$owner" ] && [ "$owner" != "$(whoami)" ] && return 1
  done
  return 0
}

# Two free GPUs from the pool, or failure. Memory is the test, not utilization:
# another user's idle-but-loaded engine still owns the card.
pick_free_pair() {
  local free=() idx
  for idx in ${GPUS//,/ }; do gpu_free "$idx" && free+=("$idx"); done
  [ "${#free[@]}" -ge 2 ] || return 1
  # Re-confirm after a pause. Cheap insurance against the check-then-claim
  # race: our model load takes ~30 s, and a neighbour who grabs the card in
  # that window would collide with us (and we with them).
  sleep 8
  gpu_free "${free[0]}" && gpu_free "${free[1]}" || return 1
  PAIR="${free[0]},${free[1]}"
  return 0
}

reap_own_vllm() {
  local pid owner
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    [ "$owner" = "$(whoami)" ] || continue
    ps -o args= -p "$pid" 2>/dev/null | grep -qE "vllm|VLLM::EngineCore" || continue
    echo "    reaping own leftover vLLM pid $pid"
    kill -TERM "$pid" 2>/dev/null
  done
  sleep 10
}

wait_for_gpus() {
  local waited=0
  pick_free_pair && return 0
  reap_own_vllm
  while ! pick_free_pair; do
    [ "$waited" -ge "$WAIT_MAX_S" ] && return 1
    [ $((waited % 600)) -eq 0 ] &&
      echo "    no free pair in {$GPUS}; yielding to its owner (${waited}s)..."
    sleep 60; waited=$((waited + 60))
  done
  echo "    resumed on GPUs $PAIR"
  return 0
}

# ---- run ------------------------------------------------------------------
echo "=== repeat suite: $TOTAL runs, GPU pool {$GPUS}, started $(date -Is) ==="
i=0; done_n=0; fail_n=0; skip_n=0; elapsed_total=0
for entry in "${ORDER[@]}"; do
  cell="${entry%|*}"; n="${entry#*|}"
  i=$((i + 1))
  name="${cell}-s${n}"
  cfg="$CFG_DIR/${name}.yaml"
  if [ ! -f "$cfg" ]; then
    echo "[$i/$TOTAL] $name : MISSING CONFIG"; fail_n=$((fail_n + 1)); continue
  fi

  if ! wait_for_gpus; then
    echo "[$i/$TOTAL] $name : SKIPPED (GPUs held by another job > ${WAIT_MAX_S}s)"
    echo "$cell,$n,,,,,gpus-busy" >> "$STATUS"; skip_n=$((skip_n + 1)); continue
  fi

  export CUDA_VISIBLE_DEVICES="$PAIR"
  started=$(date -Is); t0=$(date +%s)
  printf '[%d/%d] %-46s start %s' "$i" "$TOTAL" "$name" "$(date +%H:%M:%S)"
  .venv/bin/python lm-eval/run_lm_eval.py "$cfg" > "$LOG_DIR/${name}.log" 2>&1
  status=$?
  t1=$(date +%s); secs=$((t1 - t0))
  echo "$cell,$n,$started,$(date -Is),$secs,$status,gpu$PAIR" >> "$STATUS"

  if [ $status -eq 0 ]; then
    done_n=$((done_n + 1)); elapsed_total=$((elapsed_total + secs))
    eta=""
    if [ "$done_n" -gt 0 ]; then
      mean=$((elapsed_total / done_n))
      eta=" | mean ${mean}s, ~$(( (TOTAL - i) * mean / 3600 ))h left"
    fi
    printf '  ok  %ds%s\n' "$secs" "$eta"
  else
    fail_n=$((fail_n + 1))
    printf '  FAIL exit=%d after %ds -- see %s\n' "$status" "$secs" "$LOG_DIR/${name}.log"
    tail -12 "$LOG_DIR/${name}.log" | sed 's/^/      /'
  fi
  reap_own_vllm
done

echo "=== suite finished $(date -Is): ok=$done_n fail=$fail_n skipped=$skip_n of $TOTAL ==="
