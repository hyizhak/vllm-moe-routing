#!/usr/bin/env bash
# Post-E1b GPU queue (experiment_plan.md):
#   E4 local prep  — (a) pb kernel stage cost at serving C/m, cf 1.0
#                    (b) ep8sim pb-only controlled cells at cf 1.0, bs256:
#                        stage cost + moved slots under heavy pb firing.
#                        NOT a wall-gain claim: dispatch is unchanged at EP2.
#   E6a smoke      — comm-tail vs comm-tail-pb (new --mode comm-tail-pb) on
#                    qwen-humaneval at high load, pb firing via 8 virtual
#                    ranks. Predeclared: combined arm completes and TPOT sits
#                    within [comm-tail, comm-tail +2%] (pb stage cost only);
#                    >5% degradation or a crash = composition bug.
set -u
cd "$(dirname "$0")"
source ../.venv/bin/activate
export HF_HOME=~/data/huggingface
LOG=full-results/e4prep-e6a.log
touch "$LOG"
say() { echo "[e4/6 $(date +%F\ %T)] $*" | tee -a "$LOG"; }

# ---- E4 prep (a): kernel-level pb stage cost -------------------------------
say "E4PREP-BENCH start"
for model in deepseek qwen mixtral; do
  python kernel_optimization/bench_post_balance.py --bench --model "$model" \
    --capacity-factor 1.0 >> "$LOG" 2>&1 \
    && say "E4PREP-BENCH $model ok" || say "E4PREP-BENCH $model FAIL"
done

# ---- E4 prep (b): ep8sim pb-only controlled cells --------------------------
say "E4PREP-EP8SIM start (6 cells, bs256, cf 1.0)"
VLLM_LASER_PB_VIRTUAL_RANKS=8 python run_profiling.py \
  --only deepseek qwen mixtral \
  --model-m deepseek=22 --model-m qwen=22 --model-m mixtral=5 \
  --variants post-balance-only --post-balance-capacity-factor 1.0 \
  --batches 256 \
  --all2all-backend deepep_high_throughput \
  --dp-size 2 --data-parallel-size-local 2 \
  --root full-results/profiling-ht-pb-ep8sim-cf1p0 >> "$LOG" 2>&1 \
  && say "E4PREP-EP8SIM done" || say "E4PREP-EP8SIM FAIL"

# ---- E6a: combined-arm smoke ------------------------------------------------
E6ROOT=full-results/serving-e6a-smoke/qwen-humaneval
say "E6A control arm (comm-tail) start"
python run_m_sweep.py --model qwen --dataset humaneval \
  --mode comm-tail --m-values 22 --t-fix 0.05 --include-vanilla \
  --data-parallel-size 2 --enable-expert-parallel \
  --all2all-backend deepep_high_throughput \
  --arrival-rates 12 --request-duration 60 --repeats 2 --restart-per-repeat \
  --result-root "$E6ROOT" >> "$LOG" 2>&1 \
  && say "E6A control done" || say "E6A control FAIL"

say "E6A combined arm (comm-tail-pb, 8 virtual pb ranks) start"
VLLM_LASER_PB_VIRTUAL_RANKS=8 python run_m_sweep.py --model qwen --dataset humaneval \
  --mode comm-tail-pb --m-values 22 --t-fix 0.05 \
  --post-balance-capacity-factor 1.0 --include-vanilla \
  --data-parallel-size 2 --enable-expert-parallel \
  --all2all-backend deepep_high_throughput \
  --arrival-rates 12 --request-duration 60 --repeats 2 --restart-per-repeat \
  --result-root "$E6ROOT" >> "$LOG" 2>&1 \
  && say "E6A combined done" || say "E6A combined FAIL"

say "E4PREP-E6A-COMPLETE"
