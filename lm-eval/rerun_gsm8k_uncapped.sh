#!/usr/bin/env bash
# Re-run gsm8k alone with the generation cap raised, merging the new result
# back into each existing result file IN PLACE.
#
# WHY: gsm8k.yaml sets no max_gen_toks, so lm-eval's API default of 256
# (api_models.py:123) applied and truncated ~30% of chains mid-reasoning --
# those scored 11-20% against ~53% for the rest. The cap was identical across
# arms so it never biased a paired delta, but it suppressed every absolute
# gsm8k number. These configs set vllm_server.model_args.max_gen_toks=1024.
#
# MERGE MECHANICS: run_lm_eval.py loads the existing results_all_tasks.json,
# skips tasks already present, and writes the union back. So removing just the
# gsm8k key (originals backed up first) makes it re-run gsm8k and leave the
# other four tasks untouched. Re-running this script is the resume path.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
JOBS="${JOBS:-/tmp/claude-1083/gsm8k_rerun_jobs.tsv}"
LOG_DIR="${LOG_DIR:-lm-eval/repeat-logs/gsm8k-rerun}"
BACKUP="${BACKUP:-lm-eval/full-results/gsm8k-cap256-backup}"
GPUS="${GPUS:-0,1,2,3}"
FREE_MIB="${FREE_MIB:-2000}"
WAIT_MAX_S="${WAIT_MAX_S:-28800}"
mkdir -p "$LOG_DIR" "$BACKUP"
export HF_HOME="${HF_HOME:-$HOME/data/huggingface}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

PAIR=""
gpu_free() {
  local idx="$1" used uuid pid owner
  used=$(nvidia-smi --id="$idx" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)
  [ -n "$used" ] && [ "$used" -le "$FREE_MIB" ] || return 1
  uuid=$(nvidia-smi --id="$idx" --query-gpu=uuid --format=csv,noheader 2>/dev/null | tr -d ' ')
  for pid in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
               | grep -F "$uuid" | cut -d, -f2 | tr -d ' '); do
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$owner" ] && [ "$owner" != "$(whoami)" ] && return 1
  done
  return 0
}
pick_pair() {
  local free=() idx
  for idx in ${GPUS//,/ }; do gpu_free "$idx" && free+=("$idx"); done
  [ "${#free[@]}" -ge 2 ] || return 1
  sleep 8; gpu_free "${free[0]}" && gpu_free "${free[1]}" || return 1
  PAIR="${free[0]},${free[1]}"
}
reap_own() {
  local pid owner
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    owner=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')
    [ "$owner" = "$(whoami)" ] || continue
    ps -o args= -p "$pid" 2>/dev/null | grep -qE "vllm|VLLM::EngineCore" || continue
    kill -TERM "$pid" 2>/dev/null
  done
  sleep 10
}
wait_pair() {
  local w=0
  pick_pair && return 0
  reap_own
  while ! pick_pair; do
    [ "$w" -ge "$WAIT_MAX_S" ] && return 1
    [ $((w % 600)) -eq 0 ] && echo "    no free pair in {$GPUS}; waiting (${w}s)..."
    sleep 60; w=$((w+60))
  done
}

TOTAL=$(wc -l < "$JOBS"); i=0; ok=0; fail=0
echo "=== gsm8k uncapped rerun: $TOTAL cells, max_gen_toks=1024, started $(date -Is) ==="
while IFS=$'\t' read -r cfg res; do
  i=$((i+1)); name="$(basename "$cfg" .yaml)"
  [ -f "$cfg" ] || { echo "[$i/$TOTAL] $name MISSING CONFIG"; fail=$((fail+1)); continue; }
  json="$res/results_all_tasks.json"
  # Idempotent: skip a cell already re-run (backup exists AND gsm8k present).
  if [ -f "$BACKUP/$name.json" ] && .venv/bin/python -c "
import json,sys; sys.exit(0 if 'gsm8k' in json.load(open('$json')) else 1)" 2>/dev/null; then
    echo "[$i/$TOTAL] $name  already re-run, skip"; ok=$((ok+1)); continue
  fi
  [ -f "$BACKUP/$name.json" ] || cp "$json" "$BACKUP/$name.json"
  .venv/bin/python - "$json" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d.pop("gsm8k", None)
ft = d.get("_failed_tasks") or {}
ft.pop("gsm8k", None)
if ft: d["_failed_tasks"] = ft
else: d.pop("_failed_tasks", None)
json.dump(d, open(p, "w"), indent=2, default=str)
PY
  wait_pair || { echo "[$i/$TOTAL] $name SKIPPED (no GPUs)"; fail=$((fail+1)); continue; }
  export CUDA_VISIBLE_DEVICES="$PAIR"
  t0=$(date +%s)
  printf '[%d/%d] %-52s gpu%s start %s' "$i" "$TOTAL" "$name" "$PAIR" "$(date +%H:%M:%S)"
  .venv/bin/python lm-eval/run_lm_eval.py "$cfg" > "$LOG_DIR/$name.log" 2>&1
  st=$?; secs=$(( $(date +%s) - t0 ))
  if [ $st -eq 0 ]; then ok=$((ok+1)); printf '  ok %ds\n' "$secs"
  else fail=$((fail+1)); printf '  FAIL exit=%d (%ds)\n' "$st" "$secs"; tail -6 "$LOG_DIR/$name.log" | sed 's/^/      /'; fi
  reap_own
done < "$JOBS"
echo "=== done $(date -Is): ok=$ok fail=$fail of $TOTAL ==="
