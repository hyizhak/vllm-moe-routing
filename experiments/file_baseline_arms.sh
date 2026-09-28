#!/usr/bin/env bash
# File the published-baseline arms of a deepep_ll_qwen_baselines.sbatch
# campaign into the curated qwen serving ladder, then regenerate that
# ladder's per-cell metric tables.
#
#   usage: experiments/file_baseline_arms.sh <serving-grid> <topo> [<ladder>]
#
#     serving-grid  $CAMPAIGN_ROOT/serving-grid of the finished job
#     topo          n2x4 | n4x2   (must match the campaign's allocation)
#     ladder        curated root, default
#                   experiments/full-results/serving-20260909-qwen-ladder
#
# WHAT IT DOES, and why each step is the way it is.
#
# 1. The campaign writes <ds>/<arm>/qwen/qwen-baseline-<tag>-<topo>-dp8-results
#    with the bench JSONs at the directory root. The curated ladder drops the
#    "-dp8" suffix and keeps benches one level down in repeat-1/, because
#    summarize_serving_metrics reads ONLY repeat-N subdirectories when any
#    exist. Filing an arm with root-level JSONs next to arms that use repeat-1
#    would silently mix two conventions, so the copy normalises to repeat-1/.
#
# 2. The campaign's own vanilla is NOT filed as an arm. The curated cell
#    already has a vanilla, measured in the same job as its LASER arms, and
#    two arms both meaning "vanilla" would be read as a real difference. It
#    goes to recheck/ instead and is reported as drift -- which is the whole
#    point of having measured it: it prices how much of any baseline-vs-LASER
#    gap is just run-to-run and cross-day variation.
#
# Idempotent: an arm already filed is left alone unless --force is passed.
set -Eeuo pipefail

FORCE=0
ARGS=()
for a in "$@"; do
    case "$a" in
        --force) FORCE=1 ;;
        *) ARGS+=("$a") ;;
    esac
done
set -- "${ARGS[@]}"

if [ $# -lt 2 ]; then
    sed -n '2,30p' "$0" >&2
    exit 2
fi

SERVING_GRID="${1%/}"
TOPO="$2"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LADDER="${3:-$REPO_ROOT/experiments/full-results/serving-20260909-qwen-ladder}"
MODEL="${MODEL:-qwen}"

case "$TOPO" in
    n2x4|n4x2) ;;
    *) echo "ERROR: topo must be n2x4 or n4x2, got '$TOPO'" >&2; exit 2 ;;
esac
[ -d "$SERVING_GRID" ] || { echo "ERROR: no such serving grid: $SERVING_GRID" >&2; exit 2; }
[ -d "$LADDER" ] || { echo "ERROR: no such ladder root: $LADDER" >&2; exit 2; }

echo "serving grid : $SERVING_GRID"
echo "topology     : $TOPO"
echo "ladder       : $LADDER"
echo

filed=0
skipped=0
for ds in gsm8k humaneval; do
    cell="$LADDER/$MODEL-$ds-$TOPO"
    if [ ! -d "$cell" ]; then
        echo "  $ds: no curated cell at $cell -- skipping"
        continue
    fi
    echo "  $ds -> $(basename "$cell")"

    # The campaign leaves each baseline arm in two places: its own
    # <arm>/ root and the combined/ root that also holds the vanilla.
    # Read combined/ when it exists so each arm is considered once;
    # globbing */ would file every arm twice.
    if [ -d "$SERVING_GRID/$ds/combined/$MODEL" ]; then
        src_roots=("$SERVING_GRID/$ds/combined/$MODEL")
    else
        src_roots=("$SERVING_GRID/$ds"/*/"$MODEL")
    fi
    for src in "${src_roots[@]}"/"$MODEL"-baseline-*-"$TOPO"-dp8-results; do
        [ -d "$src" ] || continue
        n=$(find "$src" -maxdepth 1 -name "bench_*.json" | wc -l)
        if [ "$n" -eq 0 ]; then
            echo "    ! $(basename "$src") has no bench JSONs -- skipping"
            skipped=$((skipped + 1))
            continue
        fi
        # qwen-baseline-<tag>-<topo>-dp8-results -> qwen-baseline-<tag>-<topo>-results
        dest_name="$(basename "$src" | sed "s/-$TOPO-dp8-results$/-$TOPO-results/")"
        dest="$cell/$dest_name"
        if [ -e "$dest" ] && [ "$FORCE" -ne 1 ]; then
            echo "    = $dest_name already filed (--force to replace)"
            skipped=$((skipped + 1))
            continue
        fi
        rm -rf "$dest"
        mkdir -p "$dest/repeat-1"
        cp -a "$src"/bench_*.json "$dest/repeat-1/"
        # The server log is the provenance for the arm: it carries the
        # "<router> routing enabled" line with the settings as served.
        for log in "$src"/server*.log; do
            [ -e "$log" ] && cp -a "$log" "$dest/" || true
        done
        echo "    + $dest_name  ($n rungs)"
        filed=$((filed + 1))
    done

    # The same-job vanilla, kept out of the arm namespace (see header).
    van="$SERVING_GRID/$ds/vanilla/$MODEL/$MODEL-$TOPO-dp8-results"
    if [ -d "$van" ] && [ "$(find "$van" -maxdepth 1 -name 'bench_*.json' | wc -l)" -gt 0 ]; then
        rc="$cell/recheck/$MODEL-$TOPO-results"
        mkdir -p "$rc/repeat-1"
        cp -a "$van"/bench_*.json "$rc/repeat-1/"
        echo "    + recheck/$(basename "$rc")  (same-job vanilla, not an arm)"
    fi
done

echo
echo "filed $filed arm(s), skipped $skipped"
if [ "$filed" -eq 0 ]; then
    exit 0
fi

echo
echo "========== REGENERATING PER-CELL METRIC TABLES =========="
# shellcheck disable=SC1091
[ -f "$REPO_ROOT/.venv/bin/activate" ] && source "$REPO_ROOT/.venv/bin/activate"
cd "$REPO_ROOT/experiments"
for ds in gsm8k humaneval; do
    cell="$LADDER/$MODEL-$ds-$TOPO"
    [ -d "$cell" ] || continue
    python summarize_serving_metrics.py "$cell" \
        --repeat-agg median --output-dir "$cell/summary"
done

echo
echo "Next: draw the arms with"
echo "  python experiments/plot_throughput.py --help   # --extra-arm PATH=LABEL[=COLOUR]"
echo "and take the two published-baseline hues from"
echo "  experiments/utils/plot_style.py::PUBLISHED_BASELINE_COLORS"
