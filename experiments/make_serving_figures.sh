#!/usr/bin/env bash
# Paper-style serving figures for a full-results serving root, written
# DIRECTLY into each sweep's results dir (<root>/<model>-<dataset>/figures)
# rather than the shared plots/ dir.
#
# Wraps plot_throughput.py, which already applies utils/plot_style.py
# (Times New Roman, whitegrid paper theme, ROUTING_VARIANT_COLORS, separate
# legend PDFs) and the model-default c/m lists from THROUGHPUT_MODEL_LASER_CM.
#
# Usage:
#   bash make_serving_figures.sh [ROOT] [P_SUFFIX]
# Defaults: ROOT=full-results/serving-20260811, P_SUFFIX=dpep2-deepep-ht

set -u

ROOT="${1:-full-results/serving-20260811}"
P="${2:-dpep2-deepep-ht}"

status=0
for sweep_dir in "$ROOT"/*-*/; do
  sweep=$(basename "$sweep_dir")
  model="${sweep%%-*}"
  dataset="${sweep#*-}"
  case "$model" in
    mixtral|deepseek|qwen|llama4) ;;
    *) continue ;;  # not a model-dataset sweep dir
  esac
  # Skip sweeps with no baseline results yet. Multi-repeat sweeps keep every
  # window under repeat-N/, so check both layouts.
  compgen -G "$sweep_dir/${model}-${P}-results/bench_*.json" > /dev/null \
    || compgen -G "$sweep_dir/${model}-${P}-results/repeat-*/bench_*.json" > /dev/null || {
    echo "[skip] $sweep: no baseline results yet"
    continue
  }
  echo "=== $sweep ==="
  python plot_throughput.py \
    --model "$model" --p "$P" --dataset "$dataset" \
    --mode comm-only \
    --results-root "$sweep_dir" \
    --outdir "$sweep_dir/figures" \
    || { echo "[fail] $sweep"; status=1; }
done
exit $status
