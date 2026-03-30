import argparse
import json
import os
from typing import Iterable, Optional, List, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager as fm

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"


def _set_plot_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    fm.fontManager.addfont("utils/times-new-roman/times.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesbd.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesbi.ttf")
    fm.fontManager.addfont("utils/times-new-roman/timesi.ttf")

    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix",
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "axes.labelsize": 24,
    })


def _infer_step_from_layer_reset(records: List[Dict]) -> List[Dict]:
    if not records:
        return []
    step_counter = 0
    prev_layer = float("inf")
    out = []
    for r in records:
        layer = r.get("layer", None)
        if layer is None:
            continue
        if layer < prev_layer:
            step_counter += 1
        r = dict(r)
        r["step"] = step_counter
        out.append(r)
        prev_layer = layer
    return out


def _load_records(path: str,
                  warmup_steps: int,
                  max_step_frac: float,
                  layer: Optional[int]) -> List[Dict]:
    if not os.path.exists(path):
        return []

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    if warmup_steps > 0 or max_step_frac < 1.0:
        step_records = _infer_step_from_layer_reset(records)
        if step_records:
            max_step = max(r.get("step", 0) for r in step_records)
            step_cutoff = int(max_step * max_step_frac)
            records = [
                r for r in step_records
                if r.get("step", 0) > warmup_steps and r.get("step", 0) <= step_cutoff
            ]

    if layer is not None:
        records = [r for r in records if r.get("layer") == layer]

    return records


def _resolve_log_path(args: argparse.Namespace) -> str:
    if args.log_file:
        return args.log_file

    if not args.model or not args.dataset:
        raise ValueError("--model and --dataset are required when --log-file is not set")

    if args.mode == "topk":
        filename = f"{args.model}-{args.dataset}-topk_moe_chunked_log.jsonl"
    else:
        if args.c is None or args.m is None:
            raise ValueError("--c and --m are required for laser mode")
        filename = f"{args.model}-{args.dataset}-laser-{args.c}-{args.m}_moe_chunked_log.jsonl"

    return os.path.join(LOG_DIR, filename)


def _upper_tri_pairs(n: int) -> List[Tuple[int, int]]:
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
    return pairs


def _accumulate_stats(records: Iterable[Dict]):
    total_candidate_counts = None
    total_pair_upper = None
    total_tokens = 0
    total_pool_size_sum = 0.0
    num_experts = None
    pool_kind = None

    for r in records:
        if "candidate_counts" not in r or "pair_counts_upper" not in r:
            continue

        candidate_counts = np.array(r["candidate_counts"], dtype=np.float64)
        record_num_experts = r.get("num_experts", len(candidate_counts))
        if num_experts is None:
            num_experts = int(record_num_experts)
        if len(candidate_counts) != num_experts:
            continue

        pair_upper = np.array(r["pair_counts_upper"], dtype=np.float64)
        expected_pairs = num_experts * (num_experts - 1) // 2
        if pair_upper.size != expected_pairs:
            continue

        if total_candidate_counts is None:
            total_candidate_counts = candidate_counts
        else:
            total_candidate_counts += candidate_counts

        if total_pair_upper is None:
            total_pair_upper = pair_upper
        else:
            total_pair_upper += pair_upper

        tokens = int(r.get("candidate_tokens", 0))
        total_tokens += tokens

        pool_size_mean = r.get("candidate_pool_size_mean")
        if pool_size_mean is not None:
            total_pool_size_sum += float(pool_size_mean) * tokens

        if pool_kind is None:
            pool_kind = r.get("candidate_pool_kind")

    return {
        "candidate_counts": total_candidate_counts,
        "pair_counts_upper": total_pair_upper,
        "total_tokens": total_tokens,
        "pool_size_sum": total_pool_size_sum,
        "num_experts": num_experts,
        "pool_kind": pool_kind,
    }


def _plot_inclusion_hist(freq: np.ndarray, out_path: str, title: Optional[str]):
    plt.figure(figsize=(8, 5))
    sns.histplot(freq, bins=30, color="#2E86AB", edgecolor="white")
    plt.xlabel("Expert inclusion frequency")
    plt.ylabel("Count of experts")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def _plot_pair_heatmap(counts: np.ndarray, num_experts: int, out_path: str,
                       title: Optional[str], tick_step: int,
                       vmin: Optional[float], vmax: Optional[float],
                       cbar_label: str):
    matrix = np.zeros((num_experts, num_experts), dtype=np.float64)
    triu = np.triu_indices(num_experts, k=1)
    matrix[triu] = counts
    matrix[(triu[1], triu[0])] = counts

    # Log-scale for readability while keeping zeros visible.
    display = np.log1p(matrix)
    if vmin is None:
        vmin = 0.0
    if vmax is None:
        vmax = float(np.quantile(display, 0.99))
        if vmax <= vmin:
            vmax = vmin + 1.0

    plt.figure(figsize=(8, 7))
    ax = sns.heatmap(
        display,
        cmap="viridis",
        square=True,
        cbar_kws={"label": cbar_label},
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="#E0E0E0",
    )
    ticks = np.arange(0, num_experts, tick_step, dtype=int)
    ax.set_xticks(ticks + 0.5)
    ax.set_yticks(ticks + 0.5)
    ax.set_xticklabels(ticks, rotation=0)
    ax.set_yticklabels(ticks, rotation=0)
    ax.set_xlabel("Expert j")
    ax.set_ylabel("Expert i")
    if title:
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close()


def _gini(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=np.float64).flatten()
    vals = vals[vals >= 0]
    if vals.size == 0:
        return 0.0
    mean = float(vals.mean())
    if mean == 0.0:
        return 0.0
    sorted_vals = np.sort(vals)
    n = sorted_vals.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * sorted_vals) / (n * np.sum(sorted_vals))) - (n + 1.0) / n)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot candidate-pool co-occurrence and inclusion frequency."
    )
    parser.add_argument("--log-file", type=str, default=None, help="Path to a JSONL log file.")
    parser.add_argument("--model", type=str, default=None, help="Model name (e.g. mixtral).")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset key (e.g. gsm8k).")
    parser.add_argument("--mode", type=str, choices=["laser", "topk"], default="laser")
    parser.add_argument("--c", type=int, default=None, help="max_candidates (laser mode).")
    parser.add_argument("--m", type=int, default=None, help="m_choices (laser mode).")
    parser.add_argument("--layer", type=int, default=None, help="Filter to a single layer index.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Drop initial steps.")
    parser.add_argument(
        "--max-step-frac",
        type=float,
        default=0.6,
        help="Use only the first fraction of steps (0-1].",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for saved plot filenames.",
    )
    parser.add_argument(
        "--heatmap-tick-step",
        type=int,
        default=None,
        help="Tick step for heatmap axes (use to keep ticks consistent across runs).",
    )
    parser.add_argument(
        "--heatmap-vmin",
        type=float,
        default=None,
        help="Minimum value for heatmap color scale (on log1p counts).",
    )
    parser.add_argument(
        "--heatmap-vmax",
        type=float,
        default=None,
        help="Maximum value for heatmap color scale (on log1p counts).",
    )
    parser.add_argument(
        "--norm",
        action="store_true",
        help="Normalize counts by mean pool size.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path = _resolve_log_path(args)

    records = _load_records(
        log_path,
        warmup_steps=args.warmup_steps,
        max_step_frac=args.max_step_frac,
        layer=args.layer,
    )

    if not records:
        raise SystemExit(f"No records found in {log_path}")

    stats = _accumulate_stats(records)
    candidate_counts = stats["candidate_counts"]
    pair_counts_upper = stats["pair_counts_upper"]
    total_tokens = stats["total_tokens"]
    num_experts = stats["num_experts"]

    if candidate_counts is None or pair_counts_upper is None or total_tokens == 0:
        raise SystemExit("No candidate pool stats found in the log file (fallback logging only).")

    pool_kind = stats["pool_kind"]
    pool_size_mean = (
        stats["pool_size_sum"] / max(total_tokens, 1)
        if stats["pool_size_sum"] > 0
        else None
    )
    normalized_by_pool = args.norm

    os.makedirs(PLOT_DIR, exist_ok=True)
    _set_plot_style()

    prefix = args.output_prefix
    if prefix is None:
        prefix = args.model + f"_{args.dataset}_{args.mode}"

    inclusion_freq = candidate_counts / max(total_tokens, 1)
    inclusion_title = "Expert inclusion frequency"
    if pool_kind:
        inclusion_title += f" ({pool_kind})"
    if pool_size_mean is not None:
        inclusion_title += f" | mean pool size {pool_size_mean:.2f}"
        if pool_size_mean > 0:
            inclusion_freq = inclusion_freq / pool_size_mean
            normalized_by_pool = True
            inclusion_title += " (normalized)"

    inclusion_path = os.path.join(PLOT_DIR, f"{prefix}_candidate_inclusion_hist.pdf")
    _plot_inclusion_hist(inclusion_freq, inclusion_path, inclusion_title)

    pair_counts = pair_counts_upper
    pair_norm_denom = None
    if pool_size_mean is not None:
        pair_norm_denom = max(pool_size_mean * (pool_size_mean - 1.0) / 2.0, 1.0)
        pair_counts = pair_counts / pair_norm_denom
    pair_title = "Pair co-occurrence heatmap"
    if pool_kind:
        pair_title += f" ({pool_kind})"
    if normalized_by_pool:
        pair_title += " (normalized)"
    if args.heatmap_tick_step is None:
        heatmap_tick_step = max(1, num_experts // 8)
    else:
        heatmap_tick_step = max(1, args.heatmap_tick_step)

    pair_path = os.path.join(PLOT_DIR, f"{prefix}_pair_cooccurrence_heatmap.pdf")
    cbar_label = "log(1 + co-occurrence count)"
    if normalized_by_pool:
        cbar_label = "log(1 + normalized co-occurrence)"
    _plot_pair_heatmap(
        pair_counts,
        num_experts,
        pair_path,
        pair_title,
        heatmap_tick_step,
        args.heatmap_vmin,
        args.heatmap_vmax,
        cbar_label,
    )

    num_pairs = pair_counts.size
    sorted_counts = np.sort(pair_counts)
    top_1pct_threshold = np.quantile(pair_counts, 0.99)
    top_01pct_threshold = np.quantile(pair_counts, 0.999)

    top_1pct_count = max(1, int(np.ceil(0.01 * num_pairs)))
    top_01pct_count = max(1, int(np.ceil(0.001 * num_pairs)))

    pairs = _upper_tri_pairs(num_experts)
    top_indices = np.argsort(-pair_counts)
    top_1pct_indices = top_indices[:top_1pct_count]
    top_01pct_indices = top_indices[:top_01pct_count]

    print("=== Candidate pool summary ===")
    print(f"Log file: {log_path}")
    print(f"Total tokens: {total_tokens}")
    print(f"Num experts: {num_experts}")
    if pool_kind:
        print(f"Pool kind: {pool_kind}")
    if pool_size_mean is not None:
        print(f"Mean pool size: {pool_size_mean:.2f}")
    if normalized_by_pool:
        print("Normalized by mean pool size for inclusion/pair co-occurrence.")
    inclusion_gini = _gini(inclusion_freq)
    pair_gini = _gini(pair_counts)
    print(f"Gini (expert inclusion): {inclusion_gini:.4f}")
    print(f"Gini (pair co-occurrence): {pair_gini:.4f}")
    print(f"Total pairs: {num_pairs}")
    print(f"Top 1% threshold: {top_1pct_threshold:.2f} (pairs: {top_1pct_count})")
    print(f"Top 0.1% threshold: {top_01pct_threshold:.2f} (pairs: {top_01pct_count})")

    def _print_top(label: str, indices: np.ndarray, limit: int = 10):
        print(f"\n{label} (showing top {min(limit, len(indices))})")
        for idx in indices[:limit]:
            i, j = pairs[int(idx)]
            norm_count = pair_counts[int(idx)]
            raw_count = pair_counts_upper[int(idx)]
            raw_freq = raw_count / max(total_tokens, 1)
            freq = norm_count / max(total_tokens, 1)
            if normalized_by_pool:
                print(
                    f"  ({i}, {j}): raw={raw_count:.0f}  freq={freq:.6f}  raw_freq={raw_freq:.6f}"
                )
            else:
                print(f"  ({i}, {j}): {raw_count:.0f}  freq={freq:.6f}")

    _print_top("Top 1% pairs", top_1pct_indices)
    _print_top("Top 0.1% pairs", top_01pct_indices)

    print("\nSaved plots:")
    print(f"  {inclusion_path}")
    print(f"  {pair_path}")


if __name__ == "__main__":
    main()
