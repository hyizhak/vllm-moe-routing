import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import rcParams
from matplotlib import font_manager as fm
import itertools
import numpy as np

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

SCORE_DIR = "../lm-eval/"

DATASET_CHOICES = ["gsm8k", "arc_easy", "arc_challenge", "mmlu", "humaneval"]

MODEL_CONFIGS = {
    "mixtral": {"values": [3, 4, 5], "num_layers": 32, "warmup_steps": 5, "I_max": 1.7},
    "deepseek": {"values": [9, 12, 15], "num_layers": 27, "warmup_steps": 5, "I_max": 12},
    "qwen": {"values": [9, 10, 11, 12, 13, 14], "num_layers": 48, "warmup_steps": 5, "I_max": 12.2},
}

SCORE_METRIC_KEY = {
    "gsm8k": "exact_match,flexible-extract",
    "arc_easy": "acc_norm,none",
    "arc_challenge": "acc_norm,none",
    "mmlu": "acc,none",
    "humaneval_instruct": "pass@1,create_test"
}

# ====== Style constants ======
BASELINE_COLOR = "navy"
LASER_COLOR = "orangered"
LOADONLY_COLOR = "#00A99D"

# ====================================================


def _set_plot_style():
    """
    - seaborn whitegrid, paper context
    - Times New Roman (via explicit TTF addfont)
    - no top/right spines
    - light grid
    - vector-friendly font embedding for PDF/PS
    """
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
        "xtick.labelsize": 32,
        "ytick.labelsize": 32,
        "axes.labelsize": 36,
    })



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
    filename = f"{model}-{dataset_key}-laser-{c_val}-{m_value}_moe_chunked_log.jsonl"
    file_path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(file_path):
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
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        return None

    return df_clean


def load_topk_log(model: str, dataset_key: str, warmup_steps: int):
    filename = f"{model}-{dataset_key}-topk_moe_chunked_log.jsonl"
    path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(path):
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
        return None

    max_step = df["step"].max()
    cutoff_step = int(max_step * 0.6)
    df = df[df["step"] <= cutoff_step]

    if df.empty:
        return None

    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        return None

    return df_clean


def _load_score_from_json(path: str, dataset_key: str) -> float | None:
    if dataset_key.startswith("humaneval"):
        dataset_key = "humaneval_instruct"
        
    if not os.path.exists(path):
        return None

    try:
        with open(path, "r") as f:
            obj = json.load(f)
    except Exception:
        return None

    metric = SCORE_METRIC_KEY.get(dataset_key)
    if metric is None:
        return None

    try:
        node = obj[dataset_key] if dataset_key in obj else obj
        val = node["results"][dataset_key][metric]
        if isinstance(val, dict) and "value" in val:
            val = val["value"]
        return float(val)
    except Exception:
        return None


def score_json_path_for_setting(model: str, dataset_key: str, c_value: int, m_value: int | None) -> str:
    if m_value is None:
        sub_dir = f"{model}-results"
    elif dataset_key.startswith("arc_"):
        sub_dir = f"{model}-laser-{c_value}-{m_value}-arc-results"
    elif dataset_key.startswith("humaneval"):
        sub_dir = f"{model}-laser-{c_value}-{m_value}-humaneval-results"
    else:
        sub_dir = f"{model}-laser-{c_value}-{m_value}-gsm8k-results"

    path = os.path.join(SCORE_DIR, sub_dir, "results_all_tasks.json")
    if os.path.exists(path):
        return path

    return os.path.join(SCORE_DIR, "results", sub_dir, "results_all_tasks.json")


# ---------------- Data Collection Helpers ----------------

def _collect_stats_for_dataset(model: str, dataset_key: str, c_value: int):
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


def _build_x_axis(m_values: list[int]):
    """Returns x_pos list and x_labels (TopK, m1, m2...)"""
    n = len(m_values)
    x_pos = list(range(n + 1))
    x_labels = ["topk"] + [str(m) for m in m_values]
    return x_pos, x_labels


def _values_for_vanilla_across_ticks(topk_val, n_m: int):
    if topk_val is None:
        return None
    return [topk_val] + [topk_val] * n_m


def _values_for_laser_starting_at_topk(topk_val, laser_vals: list[float | None]):
    if topk_val is None:
        return None
    return [topk_val] + laser_vals


# ---------------- INDIVIDUAL PLOT FUNCTIONS ----------------

def save_mv_plot(model: str, dataset_key: str, c_value: int):
    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    num_layers = cfg["num_layers"]
    warmup_steps = cfg["warmup_steps"]

    _set_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=(6, 6), layout="tight")

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
    linestyles = itertools.cycle(["--", "-.", ":"])

    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None and "mv" in df_topk.columns:
        layer_mv_topk = df_topk.groupby("layer")["mv"].mean()
        ax.plot(
            layer_mv_topk.index,
            layer_mv_topk.values,
            c=BASELINE_COLOR,
            marker="o",
            markersize=5.5,
            linewidth=1.3,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label="Top-k baseline",
            zorder=10,
        )

    for i, m in enumerate(values):
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps)
        if df is None or "mv" not in df.columns:
            continue

        layer_mv = df.groupby("layer")["mv"].mean()
        ax.plot(
            layer_mv.index,
            layer_mv.values,
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i % len(colors)],
            linewidth=1.3,
            markersize=5.5,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            alpha=0.9,
            label=f"LASER (c={c_value}, m={m})",
        )

    ax.set_xlabel("Layer")
    ax.set_ylabel("MV")
    ax.set_xticks(range(0, num_layers, max(1, num_layers // 8)))

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_mv.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print(f"Saved MV plot: {out_path}")


def save_mv_legend_only(model: str, c_value: int):
    """
    Legend-only image for MV plots.
    """
    _set_plot_style()

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]

    fig = plt.figure(figsize=(10.5, 1.0))
    ax = fig.add_subplot(111)

    handles = []
    labels = []

    # Baseline handle (matches MV baseline style)
    h_base, = ax.plot(
        [],
        [],
        marker="o",
        linestyle="-",
        color=BASELINE_COLOR,
        linewidth=2.5,
        markersize=10,
        markeredgewidth=0.8,
        markeredgecolor="gray",
        label="Top-k baseline",
    )
    handles.append(h_base)
    labels.append("Top-k baseline")

    # LASER handles (match MV LASER style)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    markers = itertools.cycle(["s", "^", "v", "D", "P", "X"])
    linestyles = itertools.cycle(["--", "-.", ":"])

    for i, m in enumerate(values):
        h, = ax.plot(
            [],
            [],
            marker=next(markers),
            linestyle=next(linestyles),
            color=colors[i % len(colors)],
            linewidth=2.5,
            markersize=10,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label=f"LASER (c={c_value}, d={m})",
        )
        handles.append(h)
        labels.append(f"LASER (c={c_value}, d={m})")

    ax.axis("off")

    ax.legend(
        handles,
        labels,
        loc="center",
        ncol=len(handles),
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    out_path = os.path.join(PLOT_DIR, f"{model}_mv_legend.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.)
    plt.close(fig)
    print(f"Saved MV legend-only plot: {out_path}")


def save_iagg_plot(model: str, dataset_key: str, c_value: int):
    # Collect Data
    cfg = MODEL_CONFIGS[model]
    I_max = cfg["I_max"]
    m_values, laser_df, topk = _collect_stats_for_dataset(model, dataset_key, c_value)
    
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    _set_plot_style()
    # 6x6 Square
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), layout="tight")

    ax.axhline(
        1.0,
        linestyle=":",
        linewidth=2.5,
        color=LOADONLY_COLOR,
        label="Load-only (I=1)",
    )

    # Vanilla (Baseline) - plotted across all ticks
    van_p50 = _values_for_vanilla_across_ticks(topk["p50"], n_m)
    van_p95 = _values_for_vanilla_across_ticks(topk["p95"], n_m)

    if van_p50 is not None:
        ax.plot(
            x_pos, van_p50,
            c=BASELINE_COLOR,
            marker="o",
            markersize=10,
            linewidth=2.5,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label="Vanilla P50",
        )
    if van_p95 is not None:
        ax.plot(
            x_pos, van_p95,
            c=BASELINE_COLOR,
            marker="D",
            markersize=10,
            linewidth=2.5,
            linestyle="--",
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label="Vanilla P95",
        )

    # LASER
    las_p50 = _values_for_laser_starting_at_topk(topk["p50"], laser_df["p50"].tolist())
    las_p95 = _values_for_laser_starting_at_topk(topk["p95"], laser_df["p95"].tolist())

    if las_p50 is not None:
        ax.plot(
            x_pos, las_p50,
            c=LASER_COLOR, marker="o",
            markersize=10, linewidth=2.5,
            markeredgewidth=0.8, markeredgecolor="gray",
            label="LASER P50",
        )
    if las_p95 is not None:
        ax.plot(
            x_pos, las_p95,
            c=LASER_COLOR, marker="D",
            markersize=10, linewidth=2.5, linestyle="--",
            markeredgewidth=0.8, markeredgecolor="gray",
            label="LASER P95",
        )

    # Italics for Iagg
    ax.set_ylabel(r"$I_{\mathrm{agg}}$")  
    ax.set_xlabel(r"$d$")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim((20-I_max)/19, I_max)
    
    # Legend
    # ax.legend(frameon=False, ncol=1)

    # print the Iagg
    print("Iagg values:")
    if van_p50 is not None:
        print("Vanilla P50:", van_p50)
    if van_p95 is not None:
        print("Vanilla P95:", van_p95)
    if las_p50 is not None:
        print("LASER P50:", las_p50)
    if las_p95 is not None:
        print("LASER P95:", las_p95)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_iagg.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
    print(f"Saved Iagg plot: {out_path}")


def save_score_plot(model: str, dataset_key: str, c_value: int):
    # Collect Data
    m_values, laser_df, topk = _collect_stats_for_dataset(model, dataset_key, c_value)
    
    x_pos, x_labels = _build_x_axis(m_values)
    n_m = len(m_values)

    _set_plot_style()
    # 6x6 Square
    fig, ax = plt.subplots(1, 1, figsize=(6, 6), layout="tight")

    # Vanilla Score
    van_score = _values_for_vanilla_across_ticks(topk["score"], n_m)
    if van_score is not None:
        ax.plot(
            x_pos, van_score,
            c=BASELINE_COLOR,
            marker="o",
            markersize=6.5,
            linewidth=1.5,
            markeredgewidth=0.8,
            markeredgecolor="gray",
            label="Vanilla",
        )

    # LASER Score
    las_score = _values_for_laser_starting_at_topk(topk["score"], laser_df["score"].tolist())
    if las_score is not None:
        ax.plot(
            x_pos, las_score,
            c=LASER_COLOR, marker="o",
            markersize=6.5, linewidth=1.5,
            markeredgecolor="gray", markeredgewidth=0.8,
            label="LASER",
        )

    ax.set_ylabel("Score")
    ax.set_xlabel(r"$d$")  # Italic d
    ax.set_ylim(0, 1)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    
    # ax.legend(frameon=False)

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_score.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.)
    plt.close(fig)
    print(f"Saved Score plot: {out_path}")


def save_global_legend_only():
    """
    Save a single global legend for Iagg + Score plots.
    Dataset-independent. Generated once per run.
    """
    _set_plot_style()

    fig, ax = plt.subplots(1, 1, figsize=(10.5, 1.0))
    ax.axis("off")

    handles = []
    labels = []

    # ---------- Iagg ----------
    h_loadonly, = ax.plot(
        [], [],
        linestyle=":",
        linewidth=2.5,
        color=LOADONLY_COLOR,
        label="Load-only (I=1)",
    )
    handles.append(h_loadonly)
    labels.append("Load-only (I=1)")

    h_van_p50, = ax.plot(
        [], [],
        c=BASELINE_COLOR, marker="o",
        markersize=10, linewidth=2.5,
        markeredgewidth=0.8, markeredgecolor="gray",
        label="Vanilla P50",
    )
    handles.append(h_van_p50)
    labels.append("Vanilla P50")

    h_van_p95, = ax.plot(
        [], [],
        c=BASELINE_COLOR, marker="D",
        markersize=10, linewidth=2.5, linestyle="--",
        markeredgewidth=0.8, markeredgecolor="gray",
        label="Vanilla P95",
    )
    handles.append(h_van_p95)
    labels.append("Vanilla P95")

    h_las_p50, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="o",
        markersize=10, linewidth=2.5,
        markeredgewidth=0.8, markeredgecolor="gray",
        label="LASER P50",
    )
    handles.append(h_las_p50)
    labels.append("LASER P50")

    h_las_p95, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="D",
        markersize=10, linewidth=2.5, linestyle="--",
        markeredgewidth=0.8, markeredgecolor="gray",
        label="LASER P95",
    )
    handles.append(h_las_p95)
    labels.append("LASER P95")

    # ---------- Score ----------
    h_score_van, = ax.plot(
        [], [],
        c=BASELINE_COLOR,
        marker="o",
        markersize=6.5,
        linewidth=1.5,
        markeredgewidth=0.8,
        markeredgecolor="gray",
        label="Score: Vanilla",
    )
    handles.append(h_score_van)
    labels.append("Score: Vanilla")

    h_score_las, = ax.plot(
        [], [],
        c=LASER_COLOR, marker="o",
        markersize=6.5, linewidth=1.5,
        markeredgecolor="gray", markeredgewidth=0.8,
        label="Score: LASER",
    )
    handles.append(h_score_las)
    labels.append("Score: LASER")

    ax.legend(
        handles,
        labels,
        loc="center",
        ncol=len(handles),
        frameon=False,
        columnspacing=1.2,
        handlelength=2.0,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    out_path = os.path.join(PLOT_DIR, "balance_legend_global.pdf")
    sns.despine(fig)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.)
    plt.close(fig)
    print(f"Saved global legend-only plot: {out_path}")

# ---------------- MAIN ----------------

def process_datasets(model: str, datasets: list[str], c_value: int):
    os.makedirs(PLOT_DIR, exist_ok=True)
    
    for dataset in datasets:

        print(f"--- Processing {dataset} ---")

        # 1. MV Plot
        save_mv_plot(model, dataset, c_value)
        
        # 2. Iagg Plot
        save_iagg_plot(model, dataset, c_value)
        
        # 3. Score Plot
        save_score_plot(model, dataset, c_value)

    save_global_legend_only()
    save_mv_legend_only(model, c_value)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot Balance Analysis (Individual 6x6 Plots)")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Model name",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=DATASET_CHOICES + ["all"],
        help="Dataset key or 'all'",
    )
    parser.add_argument(
        "--c",
        type=int,
        required=True,
        help="C value",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    if args.dataset == "all":
        target_datasets = DATASET_CHOICES
    else:
        target_datasets = [args.dataset]
        
    process_datasets(args.model, target_datasets, args.c)
