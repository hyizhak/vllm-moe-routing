import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

SCORE_DIR = "../lm-eval/"

DATASET_CHOICES = ["gsm8k", "arc_easy", "arc_challenge", "mmlu"]

MODEL_CONFIGS = {
    "mixtral": {"values": [3, 4, 5], "num_layers": 32, "warmup_steps": 5, "I_max": 2},
    "deepseek": {"values": [9, 12, 15], "num_layers": 27, "warmup_steps": 5, "I_max": 12},
    "qwen": {"values": [9, 10, 11, 12, 13, 14], "num_layers": 48, "warmup_steps": 5, "I_max": 12},
}

SCORE_METRIC_KEY = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc,none",
    "arc_challenge": "acc,none",
    "mmlu": "acc,none",
}

# Combined plot order + titles
DATASET_ORDER = ["gsm8k", "mmlu", "arc_easy", "arc_challenge"]
DATASET_TITLES = {
    "gsm8k": "GSM",
    "mmlu": "MMLU",
    "arc_easy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
}

# ====== Style constants ======
LASER_COLOR = "#E74C3C"   # red-ish
VANILLA_COLOR = "#2E5AAC" # blue-ish
LOADONLY_COLOR = "#00A99D"


# ====================================================


def _set_plot_style():
    sns.set_theme(
        style="whitegrid",
        rc={
            "axes.spines.right": False,
            "axes.spines.top": False,
            "grid.alpha": 0.18,
            "axes.grid": True,
            "font.size": 11,
            "axes.titlesize": 18,
            "axes.labelsize": 12,
            "legend.frameon": False,
        },
    )


def _infer_step_from_layer_reset(records: list[dict]) -> pd.DataFrame | None:
    """Shared helper: add 'step' by detecting layer index wrap-around."""
    if not records:
        return None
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
    return pd.DataFrame(out) if out else None


def load_single_log(model: str, dataset_key: str, c_val: int, m_value: int, warmup_steps: int):
    """
    LASER log:
      {model}-{dataset}-laser-{c}-{m}_moe_chunked_log.jsonl
    """
    filename = f"{model}-{dataset_key}-laser-{c_val}-{m_value}_moe_chunked_log.jsonl"
    file_path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(file_path):
        print(f"Warning: File not found: {file_path}")
        return None

    records = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = _infer_step_from_layer_reset(records)
    if df is None or df.empty:
        print(f"Warning: No valid records in {file_path}")
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)  # drop last 40% steps as padding
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        print(f"Warning: All data removed after padding filtering in {file_path}")
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        print(f"Warning: Only warmup steps present in {file_path}")
        return None

    return df_clean


def load_topk_log(model: str, dataset_key: str, warmup_steps: int):
    """
    TopK baseline:
      {model}-{dataset}-topk_moe_chunked_log.jsonl
    """
    filename = f"{model}-{dataset_key}-topk_moe_chunked_log.jsonl"
    path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(path):
        print(f"Warning: Top-K log not found: {path}")
        return None

    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = _infer_step_from_layer_reset(records)
    if df is None or df.empty:
        print(f"Warning: No valid records in Top-K log {path}")
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)  # drop last 40% steps as padding
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        print(f"Warning: All data removed after padding filtering in {path}")
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        print(f"Warning: Only warmup steps present in Top-K log {path}")
        return None

    return df_clean


def _load_score_from_json(path: str, dataset_key: str) -> float | None:
    if not os.path.exists(path):
        print(f"Warning: Score JSON not found: {path}")
        return None

    try:
        with open(path, "r") as f:
            obj = json.load(f)
    except Exception as e:
        print(f"Warning: Failed to read score JSON {path}: {e}")
        return None

    metric = SCORE_METRIC_KEY.get(dataset_key)
    if metric is None:
        print(f"Warning: No SCORE_METRIC_KEY for dataset={dataset_key}")
        return None

    try:
        node = obj[dataset_key] if dataset_key in obj else obj
        val = node["results"][dataset_key][metric]
        if isinstance(val, dict) and "value" in val:
            val = val["value"]
        return float(val)
    except Exception:
        print(f"Warning: Score not found in {path} for dataset={dataset_key}, metric={metric}")
        return None


def score_json_path_for_setting(
    model: str,
    dataset_key: str,
    c_value: int,
    m_value: int | None,   # None -> topk
) -> str:
    # keep your original folder naming logic
    if m_value is None:
        sub_dir = f"{model}-results"
    elif dataset_key.startswith("arc_"):
        sub_dir = f"{model}-laser-{c_value}-{m_value}-arc-results"
    else:
        sub_dir = f"{model}-laser-{c_value}-{m_value}-gsm8k-results"
    return os.path.join(SCORE_DIR, sub_dir, "results_all_tasks.json")


# ---------------- MV plot (unchanged behavior) ----------------

def _save_mv_plot(
    model: str,
    dataset_key: str,
    c_value: int,
    num_layers: int,
    warmup_steps: int,
    values: list[int],
):
    """MV vs layer, saved separately (keep your behavior)."""
    _set_plot_style()
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    # Top-K baseline
    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None and "mv" in df_topk.columns:
        layer_mv_topk = df_topk.groupby("layer")["mv"].mean()
        ax.plot(
            layer_mv_topk.index,
            layer_mv_topk.values,
            linestyle="--",
            linewidth=2,
            color="black",
            label="topk",
        )

    # LASER
    colors = sns.color_palette("viridis", len(values))
    for idx, m in enumerate(values):
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps)
        if df is None or "mv" not in df.columns:
            continue
        layer_mv = df.groupby("layer")["mv"].mean()
        ax.plot(
            layer_mv.index,
            layer_mv.values,
            marker="o",
            markersize=3.5,
            linewidth=2,
            color=colors[idx],
            label=f"m={m}",
        )

    ax.set_title(f"[{model} | {dataset_key}] MV vs Layer")
    ax.set_xlabel("Layer ID")
    ax.set_ylabel("MV")
    ax.set_xticks(range(0, num_layers, max(1, num_layers // 16)))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_mv_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved MV plot to {out_path}")


# ---------------- Stats collection ----------------

def _collect_stats_for_dataset(model: str, dataset_key: str, c_value: int):
    """
    x-axis: leftmost is 'topk', then m values.
    - topk value is computed once from topk logs / score json.
    - vanilla series: repeats the topk value across all ticks (topk + all m ticks).
    - laser series: starts at topk point (same value as vanilla at topk), then uses LASER values for each m.
    """
    cfg = MODEL_CONFIGS[model]
    m_values = list(cfg["values"])
    warmup_steps = cfg["warmup_steps"]

    # ---- topk once ----
    topk_p50 = topk_p95 = None
    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None and "il" in df_topk.columns:
        step_iagg = df_topk.groupby("step")["il"].mean()
        topk_p50 = float(step_iagg.quantile(0.50))
        topk_p95 = float(step_iagg.quantile(0.95))

    topk_score_path = score_json_path_for_setting(model, dataset_key, c_value, m_value=None)
    topk_score = _load_score_from_json(topk_score_path, dataset_key)

    topk = {"p50": topk_p50, "p95": topk_p95, "score": topk_score}

    # ---- LASER per m ----
    rows = []
    for m in m_values:
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps)

        p50 = p95 = None
        if df is not None and "il" in df.columns:
            step_iagg = df.groupby("step")["il"].mean()
            p50 = float(step_iagg.quantile(0.50))
            p95 = float(step_iagg.quantile(0.95))

        score_path = score_json_path_for_setting(model, dataset_key, c_value, m_value=m)
        score = _load_score_from_json(score_path, dataset_key)

        rows.append({"m": int(m), "p50": p50, "p95": p95, "score": score})

    laser_df = pd.DataFrame(rows).sort_values("m").reset_index(drop=True)
    return m_values, laser_df, topk


# ---------------- Legend (global, fixed order) ----------------

def _legend_handles_for_global(model):
    from matplotlib.lines import Line2D

    h_laser_p50 = Line2D([0], [0], color=LASER_COLOR, marker="o", linewidth=2.2, markersize=8)
    h_laser_p95 = Line2D([0], [0], color=LASER_COLOR, marker="D", linestyle="--", linewidth=2.2, markersize=8)

    h_van_p50 = Line2D([0], [0], color=VANILLA_COLOR, marker="^", linewidth=2.2, markersize=9)
    h_van_p95 = Line2D([0], [0], color=VANILLA_COLOR, marker="s", linestyle=":", linewidth=2.2, markersize=8)

    h_loadonly = Line2D([0], [0], color=LOADONLY_COLOR, linestyle=":", linewidth=3.0)

    handles = [h_laser_p50, h_laser_p95, h_van_p50, h_van_p95, h_loadonly]
    labels = [
        "LASER (Iagg P50)",
        "LASER (Iagg P95)",
        f"vanilla {model} (P50)",
        f"vanilla {model} (P95)",
        "Load-only (I=1)",
    ]
    return handles, labels


# ---------------- Plot helpers: build x positions with left 'topk' ----------------

def _build_x_axis(m_values: list[int]):
    """
    Return:
      x_pos: [0, 1, ..., N]
      x_labels: ["topk", "<m1>", ..., "<mN>"]
    """
    n = len(m_values)
    x_pos = list(range(n + 1))
    x_labels = ["topk"] + [str(m) for m in m_values]
    return x_pos, x_labels


def _values_for_vanilla_across_ticks(topk_val, n_m: int):
    """Length n_m+1 list: [topk] + [topk]*n_m"""
    if topk_val is None:
        return None
    return [topk_val] + [topk_val] * n_m


def _values_for_laser_starting_at_topk(topk_val, laser_vals: list[float | None]):
    """
    Length n_m+1 list: [topk] + laser_vals
    If topk_val is None, return None (can't anchor left point cleanly).
    """
    if topk_val is None:
        return None
    return [topk_val] + laser_vals


# ---------------- Plotting: single dataset ----------------

def plot_balance_analysis(model: str, dataset_key: str, c_value: int):
    if model not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model}'")

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    warmup_steps = cfg["warmup_steps"]
    num_layers = cfg["num_layers"]
    I_max = cfg["I_max"]

    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f"Processing SINGLE: model='{model}', dataset='{dataset_key}', c={c_value}...")

    # MV saved separately (unchanged)
    _save_mv_plot(model, dataset_key, c_value, num_layers, warmup_steps, values)

    # collect stats
    m_values, laser_df, topk = _collect_stats_for_dataset(model, dataset_key, c_value)
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    _set_plot_style()
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10.6, 7.6), sharex=True)

    # ---- Top: Iagg ----
    ax_top.axhline(1.0, linestyle=":", linewidth=2.6, color=LOADONLY_COLOR)

    # vanilla across all ticks
    van_p50 = _values_for_vanilla_across_ticks(topk["p50"], n_m)
    van_p95 = _values_for_vanilla_across_ticks(topk["p95"], n_m)

    if van_p50 is not None:
        ax_top.plot(x_pos, van_p50, color=VANILLA_COLOR, marker="^", markersize=7, linewidth=2.2)
    if van_p95 is not None:
        ax_top.plot(x_pos, van_p95, color=VANILLA_COLOR, marker="s", markersize=6, linewidth=2.2, linestyle=":")

    # laser: starts at topk then goes through m
    laser_p50_list = laser_df["p50"].tolist()
    laser_p95_list = laser_df["p95"].tolist()

    las_p50 = _values_for_laser_starting_at_topk(topk["p50"], laser_p50_list)
    las_p95 = _values_for_laser_starting_at_topk(topk["p95"], laser_p95_list)

    if las_p50 is not None:
        ax_top.plot(x_pos, las_p50, color=LASER_COLOR, marker="o", markersize=6, linewidth=2.2)
    if las_p95 is not None:
        ax_top.plot(x_pos, las_p95, color=LASER_COLOR, marker="D", markersize=6, linewidth=2.2, linestyle="--")

    ax_top.set_title(DATASET_TITLES.get(dataset_key, dataset_key))
    ax_top.set_ylabel("Iagg")
    ax_top.set_ylim(0.8, I_max)

    # ---- Bottom: Score ----
    van_score = _values_for_vanilla_across_ticks(topk["score"], n_m)
    if van_score is not None:
        ax_bot.plot(x_pos, van_score, color=VANILLA_COLOR, marker="^", markersize=6, linewidth=2.0, linestyle="--")

    laser_score_list = laser_df["score"].tolist()
    las_score = _values_for_laser_starting_at_topk(topk["score"], laser_score_list)
    if las_score is not None:
        ax_bot.plot(x_pos, las_score, color=LASER_COLOR, marker="o", markersize=5, linewidth=2.0)

    ax_bot.set_ylabel("Score")
    ax_bot.set_xlabel("m")
    ax_bot.set_ylim(0, 1)

    ax_bot.set_xticks(x_pos)
    ax_bot.set_xticklabels(x_labels)

    # Global legend at bottom
    handles, labels = _legend_handles_for_global(model)
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.02))
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_iagg_score_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved iagg+score plot to {out_path}")


# ---------------- Plotting: combined all datasets ----------------

def plot_balance_analysis_all(model: str, c_value: int):
    if model not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model}'")

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    warmup_steps = cfg["warmup_steps"]
    num_layers = cfg["num_layers"]

    os.makedirs(PLOT_DIR, exist_ok=True)
    print(f"Processing ALL: model='{model}', c={c_value}...")

    # MV saved separately for each dataset (unchanged)
    for d in DATASET_ORDER:
        _save_mv_plot(model, d, c_value, num_layers, warmup_steps, values)

    _set_plot_style()
    ncols = len(DATASET_ORDER)
    fig, axes = plt.subplots(2, ncols, figsize=(3.45 * ncols, 6.9), sharex="col")

    # x axis (same m values across datasets per model)
    m_values = list(MODEL_CONFIGS[model]["values"])
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    for j, dataset_key in enumerate(DATASET_ORDER):
        ax_top = axes[0, j]
        ax_bot = axes[1, j]

        _, laser_df, topk = _collect_stats_for_dataset(model, dataset_key, c_value)

        # ---- Top: Iagg ----
        ax_top.axhline(1.0, linestyle=":", linewidth=2.6, color=LOADONLY_COLOR)

        van_p50 = _values_for_vanilla_across_ticks(topk["p50"], n_m)
        van_p95 = _values_for_vanilla_across_ticks(topk["p95"], n_m)
        if van_p50 is not None:
            ax_top.plot(x_pos, van_p50, color=VANILLA_COLOR, marker="^", markersize=6.5, linewidth=2.0)
        if van_p95 is not None:
            ax_top.plot(x_pos, van_p95, color=VANILLA_COLOR, marker="s", markersize=5.8, linewidth=2.0, linestyle=":")

        las_p50 = _values_for_laser_starting_at_topk(topk["p50"], laser_df["p50"].tolist())
        las_p95 = _values_for_laser_starting_at_topk(topk["p95"], laser_df["p95"].tolist())
        if las_p50 is not None:
            ax_top.plot(x_pos, las_p50, color=LASER_COLOR, marker="o", markersize=5.8, linewidth=2.0)
        if las_p95 is not None:
            ax_top.plot(x_pos, las_p95, color=LASER_COLOR, marker="D", markersize=5.8, linewidth=2.0, linestyle="--")

        ax_top.set_title(DATASET_TITLES.get(dataset_key, dataset_key))
        if j == 0:
            ax_top.set_ylabel("Iagg")
        ax_top.set_ylim(0, 12)

        # ---- Bottom: Score ----
        van_score = _values_for_vanilla_across_ticks(topk["score"], n_m)
        if van_score is not None:
            ax_bot.plot(x_pos, van_score, color=VANILLA_COLOR, marker="^", markersize=5.6, linewidth=1.9, linestyle="--")

        las_score = _values_for_laser_starting_at_topk(topk["score"], laser_df["score"].tolist())
        if las_score is not None:
            ax_bot.plot(x_pos, las_score, color=LASER_COLOR, marker="o", markersize=5.0, linewidth=1.9)

        if j == 0:
            ax_bot.set_ylabel("Score")
        ax_bot.set_xlabel("m")
        ax_bot.set_ylim(0, 1)

        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels(x_labels)

    # Global legend bottom center
    handles, labels = _legend_handles_for_global(model)
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.02))
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    out_path = os.path.join(PLOT_DIR, f"{model}_ALL_iagg_score_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved combined ALL plot to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Balance Analysis from LASER logs")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model name (e.g., mixtral, deepseek, qwen)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=DATASET_CHOICES + ["all"],
        help="Dataset key (gsm8k, arc_easy, arc_challenge, mmlu) or 'all'",
    )
    parser.add_argument(
        "--c",
        type=int,
        required=True,
        help="C value used in LASER routing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.dataset == "all":
        plot_balance_analysis_all(args.model, args.c)
    else:
        plot_balance_analysis(args.model, args.dataset, args.c)
