#!/usr/bin/env bash
# t_fix sweep under s(k) anchoring (t_fix_reference: topk), gsm8k +
# arc_challenge, for DeepSeek 12-9 and Mixtral 6-4 comm-only configs.
#
# Under s(k) the knob spans its full meaning over [0, 1]:
#   t=0   -> candidate pool is bound only by max_candidates (most freedom)
#   t=1   -> pool collapses to ~the baseline top-k (near-baseline accuracy)
# so the grid covers 0..1.0; the interesting accuracy knee is usually in
# the upper range (the earlier 12-9 gsm8k pilot refined 0.8-0.9).
#
# Usage:
#   ./run_sk_tfix_sweep.sh                 # both models, full grid
#   THRESHOLDS="0.7 0.8 0.9" ./run_sk_tfix_sweep.sh   # custom grid
#
# Results land in tfix-sweeps/<run-name>/accuracy_vs_tfix.{csv,pdf}.
# NOTE: needs the rebuilt _moe_C extension (t_fix_reference support) —
# already installed by the working-tree build; servers are launched with
# DP2/EP2, so both GPUs must be free.

set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-../.venv/bin/python}"
THRESHOLDS="${THRESHOLDS:-0.6 0.65 0.7 0.75 0.8 0.83 0.85 0.9}"

"$PYTHON" run_tfix_sweep.py \
    configs/comm/deepseek-e06-t03/deepseek_laser-comm-only-sk-topk-12-9_eval_config.yaml \
    configs/comm/mixtral-e06-t03/mixtral_laser-comm-only-sk-topk-6-4_eval_config.yaml \
    --thresholds $THRESHOLDS \
    --continue-on-error
