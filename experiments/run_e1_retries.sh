#!/usr/bin/env bash
# E1 retry pass: rerun drift-flagged crossover cells (up to 3 attempts each)
# plus the mixtral bs384 cliff probe. A cell is clean when the proxy
# assembler's fwd/rev wall-drift gate (both arms, 10%) stops flagging it.
set -u
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HOME=~/data/huggingface

ROOT=full-results/profiling-crossover
LOG=full-results/e1-retries.log
touch "$LOG"

flagged() {  # prints "model dataset batch" per currently flagged cell
  python summarize_applicability_proxies.py \
    --extra-root crossover=$ROOT:comm \
    --out full-results/profiling-crossover/.retry_check.csv >/dev/null 2>&1
  python - <<'EOF'
import csv
for r in csv.DictReader(open("full-results/profiling-crossover/.retry_check.csv")):
    if r["source"] == "crossover" and r["gates_ok"] != "True":
        print(r["model"], r["dataset"], r["load_level"])
EOF
}

rerun_cell() {  # model dataset batch
  local model=$1 dataset=$2 batch=$3 mval
  case "$model" in qwen) mval=22;; mixtral) mval=5;; deepseek) mval=22;; esac
  local cell="$ROOT/laser-comm/$model-$dataset-deepep-ht-n1x2-dp2-bpr$batch-m$mval"
  echo "[e1r $(date +%F\ %T)] RERUN $model-$dataset bpr$batch (deleting $cell)" | tee -a "$LOG"
  rm -rf "$cell"
  python run_profiling.py --only "$model" --model-m "$model=$mval" \
    --variants comm-only --batches "$batch" \
    --all2all-backend deepep_high_throughput \
    --dp-size 2 --data-parallel-size-local 2 \
    --root "$ROOT" >> "$LOG" 2>&1
}

for attempt in 1 2 3; do
  mapfile -t cells < <(flagged)
  if [ "${#cells[@]}" -eq 0 ]; then
    echo "[e1r $(date +%F\ %T)] ALL-CLEAN after $((attempt-1)) retry rounds" | tee -a "$LOG"
    break
  fi
  echo "[e1r $(date +%F\ %T)] attempt $attempt: ${#cells[@]} flagged cells" | tee -a "$LOG"
  for cell in "${cells[@]}"; do
    rerun_cell $cell
  done
done

mapfile -t remaining < <(flagged)
if [ "${#remaining[@]}" -gt 0 ]; then
  printf "[e1r] STILL-FLAGGED after 3 rounds: %s\n" "${remaining[@]}" | tee -a "$LOG"
fi

echo "[e1r $(date +%F\ %T)] BS384-PROBE mixtral" | tee -a "$LOG"
python run_profiling.py --only mixtral --model-m mixtral=5 \
  --variants comm-only --batches 384 \
  --all2all-backend deepep_high_throughput \
  --dp-size 2 --data-parallel-size-local 2 \
  --root "$ROOT" >> "$LOG" 2>&1 \
  && echo "[e1r $(date +%F\ %T)] BS384-DONE" | tee -a "$LOG" \
  || echo "[e1r $(date +%F\ %T)] BS384-FAIL" | tee -a "$LOG"

echo "[e1r $(date +%F\ %T)] E1-RETRIES-COMPLETE" | tee -a "$LOG"
