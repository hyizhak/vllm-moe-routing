import argparse
import itertools
import json
import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager as fm


LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

MODEL_NUM_LAYERS = {
    "mixtral": 32,
    "deepseek": 27,
    "qwen": 48,
}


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


def _set_mv_layer_plot_style():
    _set_plot_style()
    plt.rcParams.update({
        "xtick.labelsize": 32,
        "ytick.labelsize": 32,
        "axes.labelsize": 36,
    })


def _infer_step_from_layer_reset(records: list[dict]) -> list[dict]:
    if not records:
        return []

    step_counter = 0
    prev_layer = float("inf")
    out = []
    for record in records:
        layer = record.get("layer")
        if layer is None:
            continue
        if layer < prev_layer:
            step_counter += 1
        record = dict(record)
        record["step"] = step_counter
        out.append(record)
        prev_layer = layer
    return out


def _load_records(
    path: str,
    warmup_steps: int,
    max_step_frac: float,
    layer: Optional[int],
) -> list[dict]:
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

    step_records = _infer_step_from_layer_reset(records)
    if step_records:
        max_step = max(record.get("step", 0) for record in step_records)
        step_cutoff = int(max_step * max_step_frac)
        records = [
            record
            for record in step_records
            if record.get("step", 0) > warmup_steps
            and record.get("step", 0) <= step_cutoff
        ]

    if layer is not None:
        records = [record for record in records if record.get("layer") == layer]

    return records


def _resolve_log_path(args: argparse.Namespace) -> str:
    if args.log_file:
        return args.log_file

    if not args.model or not args.dataset:
        raise ValueError("--model and --dataset are required when --log-file is not set")

    if args.mode == "topk":
        filename = f"{args.model}-{args.dataset}-topk_moe_chunked_log.jsonl"
    elif args.mode == "comm-only":
        if args.c is None or args.m is None:
            raise ValueError("--c and --m are required for comm-only mode")
        filename = (
            f"{args.model}-{args.dataset}-laser-comm-only-"
            f"{args.c}-{args.m}_moe_chunked_log.jsonl"
        )
    elif args.mode == "comm":
        if args.c is None or args.m is None:
            raise ValueError("--c and --m are required for comm mode")
        filename = (
            f"{args.model}-{args.dataset}-laser-comm-"
            f"{args.c}-{args.m}_moe_chunked_log.jsonl"
        )
    else:
        if args.c is None or args.m is None:
            raise ValueError("--c and --m are required for laser mode")
        filename = (
            f"{args.model}-{args.dataset}-laser-"
            f"{args.c}-{args.m}_moe_chunked_log.jsonl"
        )

    return os.path.join(LOG_DIR, filename)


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
    return float(
        (2.0 * np.sum(index * sorted_vals) / (n * np.sum(sorted_vals)))
        - (n + 1.0) / n
    )


def _records_to_distribution_df(records: list[dict]) -> pd.DataFrame:
    rows = []
    for record in records:
        counts = record.get("gpu_node_assignment_counts")
        if counts is None:
            counts = record.get("laser_gpu_node_assignment_counts")
        if counts is None:
            continue

        counts = [float(value) for value in counts]
        total = sum(counts)
        node_count = int(record.get("gpu_node_count", len(counts)))
        for node_idx, count in enumerate(counts):
            rows.append({
                "step": int(record.get("step", 0)),
                "layer": int(record.get("layer", -1)),
                "logger_gpu_node": int(record.get("gpu_node_rank", -1)),
                "gpu_node": node_idx,
                "gpu_node_count": node_count,
                "assignments": count,
                "fraction": count / max(total, 1.0),
                "laser_remote_fraction": record.get("laser_remote_fraction"),
                "laser_comm_cost_only": bool(
                    record.get("laser_comm_cost_only", False)
                ),
                "laser_enable_locality": bool(
                    record.get("laser_enable_locality", False)
                ),
                "expert_placement_strategy": record.get(
                    "expert_placement_strategy",
                    "linear",
                ),
            })

    return pd.DataFrame(rows)


def _distribution_to_rank_traffic_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    traffic_df = df.rename(
        columns={
            "logger_gpu_node": "src_rank",
            "gpu_node": "dst_rank",
            "assignments": "tokens_sent",
        }
    ).copy()
    traffic_df["src_rank"] = traffic_df["src_rank"].astype(int)
    traffic_df["dst_rank"] = traffic_df["dst_rank"].astype(int)
    traffic_df["tokens_sent"] = traffic_df["tokens_sent"].astype(float)
    traffic_df["is_remote"] = traffic_df["src_rank"] != traffic_df["dst_rank"]
    return traffic_df


def _infer_num_layers(df: pd.DataFrame, model: Optional[str]) -> int:
    if model in MODEL_NUM_LAYERS:
        return MODEL_NUM_LAYERS[model]
    if df.empty or "layer" not in df:
        return 0
    return int(df["layer"].max()) + 1


def _rank_pair_label(src_rank: int, dst_rank: int) -> str:
    if src_rank < 0:
        return f"Rank ? $\\rightarrow$ {dst_rank}"
    return f"Rank {src_rank} $\\rightarrow$ {dst_rank}"


def _rank_pair_styles(pair_count: int) -> list[dict]:
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
    linestyles = itertools.cycle(["--", "-.", ":"])

    styles = []
    for i in range(pair_count):
        styles.append({
            "color": colors[i % len(colors)],
            "marker": next(markers),
            "linestyle": next(linestyles),
        })
    return styles


def _save_rank_tokens_legend_only(
    legend_specs: list[dict],
    out_path: str,
) -> None:
    if not legend_specs:
        return

    _set_mv_layer_plot_style()

    ncol = len(legend_specs) if len(legend_specs) <= 6 else 6
    nrow = (len(legend_specs) + ncol - 1) // ncol
    fig_width = max(10.5, 1.9 * ncol)
    fig_height = max(1.0, 0.65 * nrow)

    fig = plt.figure(figsize=(fig_width, fig_height))
    ax = fig.add_subplot(111)

    handles = []
    labels = []
    for spec in legend_specs:
        handle, = ax.plot(
            [],
            [],
            marker=spec["marker"],
            linestyle=spec["linestyle"],
            color=spec["color"],
            linewidth=2.5,
            markersize=10,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label=spec["label"],
        )
        handles.append(handle)
        labels.append(spec["label"])

    ax.axis("off")
    ax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)


def _plot_rank_tokens_vs_layer(
    rank_traffic_df: pd.DataFrame,
    out_path: str,
    legend_path: str,
    num_layers: int,
    include_local: bool,
    title: Optional[str],
) -> bool:
    plot_df = rank_traffic_df.copy()
    if not include_local:
        plot_df = plot_df[plot_df["is_remote"]]
    if plot_df.empty:
        return False

    layer_pair = (
        plot_df.groupby(["layer", "src_rank", "dst_rank"], as_index=False)[
            "tokens_sent"
        ]
        .mean()
        .sort_values(["src_rank", "dst_rank", "layer"])
    )
    pair_totals = layer_pair.groupby(["src_rank", "dst_rank"])["tokens_sent"].sum()
    active_pairs = [
        pair
        for pair, total in pair_totals.items()
        if total > 0.0
    ]
    if not active_pairs:
        return False

    _set_mv_layer_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=(6, 6), layout="tight")
    styles = _rank_pair_styles(len(active_pairs))
    legend_specs = []

    for style, (src_rank, dst_rank) in zip(styles, active_pairs):
        pair_df = layer_pair[
            (layer_pair["src_rank"] == src_rank)
            & (layer_pair["dst_rank"] == dst_rank)
        ]
        label = _rank_pair_label(int(src_rank), int(dst_rank))
        ax.plot(
            pair_df["layer"],
            pair_df["tokens_sent"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
            linewidth=1.3,
            markersize=5.5,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            alpha=0.9,
            label=label,
        )
        legend_specs.append({**style, "label": label})

    ax.set_xlabel("Layer")
    ylabel = "No. tokens assigned" if include_local else "No. tokens sent"
    ax.set_ylabel(ylabel)
    if num_layers > 0:
        ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))
    ax.set_ylim(bottom=0.0)
    if title:
        ax.set_title(title)

    plt.tight_layout()
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    _save_rank_tokens_legend_only(legend_specs, legend_path)
    return True


def _plot_overall_bar(df: pd.DataFrame, out_path: str, title: Optional[str]):
    total_by_node = df.groupby("gpu_node", as_index=False)["assignments"].sum()
    total_assignments = total_by_node["assignments"].sum()
    total_by_node["fraction"] = total_by_node["assignments"] / max(
        total_assignments,
        1.0,
    )

    fig, ax = plt.subplots(1, 1, figsize=(8, 5), layout="tight")
    sns.barplot(
        data=total_by_node,
        x="gpu_node",
        y="fraction",
        color="#2E86AB",
        edgecolor="white",
        ax=ax,
    )
    ax.set_xlabel("GPU node")
    ax.set_ylabel("Assignment fraction")
    ax.set_ylim(0.0, max(1.0, total_by_node["fraction"].max() * 1.15))
    if title:
        ax.set_title(title)
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _plot_layer_heatmap(df: pd.DataFrame, out_path: str, title: Optional[str]):
    layer_node = (
        df.groupby(["layer", "gpu_node"], as_index=False)["assignments"].sum()
    )
    layer_totals = layer_node.groupby("layer")["assignments"].transform("sum")
    layer_node["fraction"] = layer_node["assignments"] / layer_totals.clip(lower=1.0)
    matrix = layer_node.pivot(
        index="layer",
        columns="gpu_node",
        values="fraction",
    ).fillna(0.0)

    fig_width = max(7, matrix.shape[1] * 0.9)
    fig_height = max(5, matrix.shape[0] * 0.22)
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height), layout="tight")
    sns.heatmap(
        matrix,
        cmap="viridis",
        vmin=0.0,
        vmax=max(float(matrix.max().max()), 1.0 / max(matrix.shape[1], 1)),
        cbar_kws={"label": "Assignment fraction"},
        linewidths=0.2,
        linecolor="#E0E0E0",
        ax=ax,
    )
    ax.set_xlabel("GPU node")
    ax.set_ylabel("Layer")
    if title:
        ax.set_title(title)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process LASER communication-aware GPU-node distribution logs."
    )
    parser.add_argument("--log-file", type=str, default=None, help="Path to JSONL log file.")
    parser.add_argument("--model", type=str, default=None, help="Model name.")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset key.")
    parser.add_argument(
        "--mode",
        choices=["laser", "comm", "comm-only", "topk"],
        default="comm-only",
    )
    parser.add_argument("--c", type=int, default=None, help="max_candidates.")
    parser.add_argument("--m", type=int, default=None, help="m_choices.")
    parser.add_argument("--layer", type=int, default=None, help="Filter to a layer.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Drop warmup steps.")
    parser.add_argument(
        "--max-step-frac",
        type=float,
        default=0.6,
        help="Use only the first fraction of steps.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="Prefix for saved plot and CSV filenames.",
    )
    parser.add_argument(
        "--include-local-rank-traffic",
        action="store_true",
        help=(
            "Include same-rank token assignments in the rank-token layer plot. "
            "By default only inter-rank traffic is plotted."
        ),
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

    df = _records_to_distribution_df(records)
    if df.empty:
        raise SystemExit(
            "No GPU-node distribution fields found. Re-run logging with the "
            "updated comm-aware LASER code."
        )

    os.makedirs(PLOT_DIR, exist_ok=True)
    _set_plot_style()

    prefix = args.output_prefix
    if prefix is None:
        if args.model and args.dataset:
            prefix = f"{args.model}_{args.dataset}_{args.mode}"
        else:
            prefix = os.path.splitext(os.path.basename(log_path))[0]

    csv_path = os.path.join(PLOT_DIR, f"{prefix}_gpu_node_distribution.csv")
    bar_path = os.path.join(PLOT_DIR, f"{prefix}_gpu_node_assignment_bar.pdf")
    heatmap_path = os.path.join(PLOT_DIR, f"{prefix}_layer_gpu_node_heatmap.pdf")
    rank_csv_path = os.path.join(PLOT_DIR, f"{prefix}_rank_tokens.csv")
    rank_layer_path = os.path.join(PLOT_DIR, f"{prefix}_rank_tokens_vs_layer.pdf")
    rank_legend_path = os.path.join(PLOT_DIR, f"{prefix}_rank_tokens_legend.pdf")

    df.to_csv(csv_path, index=False)
    _plot_overall_bar(df, bar_path, "GPU-node assignment distribution")
    _plot_layer_heatmap(df, heatmap_path, "Layer-wise GPU-node assignment distribution")
    rank_traffic_df = _distribution_to_rank_traffic_df(df)
    rank_traffic_df.to_csv(rank_csv_path, index=False)
    rank_layer_saved = _plot_rank_tokens_vs_layer(
        rank_traffic_df,
        rank_layer_path,
        rank_legend_path,
        _infer_num_layers(df, args.model),
        args.include_local_rank_traffic,
        None,
    )

    total_by_node = df.groupby("gpu_node")["assignments"].sum().sort_index()
    total_assignments = float(total_by_node.sum())
    fractions = total_by_node / max(total_assignments, 1.0)
    remote_fraction = pd.to_numeric(
        df["laser_remote_fraction"],
        errors="coerce",
    ).dropna()

    print("=== Comm distribution summary ===")
    print(f"Log file: {log_path}")
    print(f"Total assignments: {total_assignments:.0f}")
    print(f"GPU nodes: {len(total_by_node)}")
    print(f"Distribution gini: {_gini(fractions.to_numpy()):.4f}")
    if not remote_fraction.empty:
        print(f"Mean remote fraction: {remote_fraction.mean():.4f}")
    remote_tokens = rank_traffic_df[rank_traffic_df["is_remote"]][
        "tokens_sent"
    ].sum()
    print(f"Total inter-rank tokens: {remote_tokens:.0f}")
    print("Assignment fractions by GPU node:")
    for node_idx, frac in fractions.items():
        print(f"  {int(node_idx)}: {frac:.4f}")

    print("\nSaved outputs:")
    print(f"  {csv_path}")
    print(f"  {bar_path}")
    print(f"  {heatmap_path}")
    print(f"  {rank_csv_path}")
    if rank_layer_saved:
        print(f"  {rank_layer_path}")
        print(f"  {rank_legend_path}")
    else:
        print("  Rank-token layer plot skipped: no inter-rank token traffic found.")


if __name__ == "__main__":
    main()
