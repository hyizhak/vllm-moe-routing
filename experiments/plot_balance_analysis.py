import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

MODEL_CONFIGS = {
    "mixtral": {"values": [3, 4, 5], "num_layers": 32, "warmup_steps": 5},
    "deepseek": {"values": [9, 12, 15], "num_layers": 27, "warmup_steps": 5},
    "qwen": {"values": [9, 10, 11, 12, 13, 14], "num_layers": 48, "warmup_steps": 5},
}

# =================================================


def load_single_log(model, c_val, m_value, warmup_steps):
    """
    Load one LASER log for given (model, c, m), and remove warmup steps.
    """
    filename = f"{model}-laser-{c_val}-{m_value}_moe_chunked_log.jsonl"
    file_path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(file_path):
        print(f"Warning: File not found: {file_path}")
        return None

    data = []
    step_counter = 0
    prev_layer = float("inf")

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                layer = record["layer"]
                if layer < prev_layer:
                    step_counter += 1
                record["step"] = step_counter
                data.append(record)
                prev_layer = layer
            except json.JSONDecodeError:
                continue

    if not data:
        print(f"Warning: No valid records in {file_path}")
        return None

    df = pd.DataFrame(data)
    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        print(f"Warning: Only warmup steps present in {file_path}")
        return None

    return df_clean


def load_topk_log(model, warmup_steps):
    """
    Load Top-K baseline log for given model, and remove warmup steps.
    """
    filename = f"{model}-topk_moe_chunked_log.jsonl"
    path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(path):
        print(f"Warning: Top-K log not found: {path}")
        return None

    data = []
    step_counter = 0
    prev_layer = float("inf")

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                layer = rec["layer"]
                if layer < prev_layer:
                    step_counter += 1
                rec["step"] = step_counter
                data.append(rec)
                prev_layer = layer
            except json.JSONDecodeError:
                continue

    if not data:
        print(f"Warning: No valid records in Top-K log {path}")
        return None

    df = pd.DataFrame(data)
    df_clean = df[df["step"] > warmup_steps]
    if df_clean.empty:
        print(f"Warning: Only warmup steps present in Top-K log {path}")
        return None

    return df_clean


def plot_balance_analysis(model, c_value):
    """
    For a given model and c (max_candidates), plot:
      (1) MV vs layer
      (2) Aggregate imbalance (P50 / P95) vs routing setting
          where the x-axis is: topk, m_1, m_2, ...
          with equal spacing between all points.
    """
    if model not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model}'")

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    warmup_steps = cfg["warmup_steps"]
    num_layers = cfg["num_layers"]

    sns.set_theme(style="whitegrid")
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    print(f"Processing logs for model='{model}', c={c_value} (warmup={warmup_steps})...")

    agg_stats = []  # will store rows for topk + all m

    # ================= Top-K baseline =================
    df_topk = load_topk_log(model, warmup_steps)
    if df_topk is not None:
        # Left plot: MV vs layer, Top-K as dashed black
        layer_mv_topk = df_topk.groupby("layer")["mv"].mean()
        ax1.plot(
            layer_mv_topk.index,
            layer_mv_topk.values,
            linestyle="--",
            linewidth=2,
            color="black",
            label="topk",
        )

        # Right plot: aggregate imbalance
        step_il_topk = df_topk.groupby("step")["il"].mean()
        p50_topk = step_il_topk.quantile(0.50)
        p95_topk = step_il_topk.quantile(0.95)
        print(f"  topk: P50={p50_topk:.2f}, P95={p95_topk:.2f}")

        agg_stats.append(
            {
                "m": 0,           # numeric id for ordering; will relabel to "topk"
                "p50": p50_topk,
                "p95": p95_topk,
                "is_topk": True,
            }
        )

    # ================= LASER runs for each m =================
    colors = sns.color_palette("viridis", len(values))

    for idx, m in enumerate(values):
        df = load_single_log(model, c_value, m, warmup_steps)
        if df is None:
            print(f"Skipping m={m} (no valid data).")
            continue

        # Left: MV vs layer
        layer_mv = df.groupby("layer")["mv"].mean()
        ax1.plot(
            layer_mv.index,
            layer_mv.values,
            marker="o",
            markersize=4,
            linewidth=2,
            color=colors[idx],
            label=f"m={m}",
        )

        # Right: step-level IL stats
        step_il = df.groupby("step")["il"].mean()
        p50 = step_il.quantile(0.50)
        p95 = step_il.quantile(0.95)
        print(f"  m={m}: P50={p50:.2f}, P95={p95:.2f}")

        agg_stats.append(
            {"m": m, "p50": p50, "p95": p95, "is_topk": False}
        )

    # ================= Plot 1: MV vs layer =================
    ax1.set_title(f"[{model}] Max violation (MV) vs Layer ID")
    ax1.set_xlabel("Layer ID")
    ax1.set_ylabel("MV")
    ax1.set_xticks(range(0, num_layers, max(1, num_layers // 16)))
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    # ================= Plot 2: Aggregate imbalance =================
    if agg_stats:
        df_stats = pd.DataFrame(agg_stats)

        # Sort so that m=0 (topk) is first, then m ascending
        df_stats = df_stats.sort_values("m").reset_index(drop=True)

        # Create an equally spaced x-position for each row
        df_stats["x"] = range(len(df_stats))

        # P95 curve
        sns.lineplot(
            data=df_stats,
            x="x",
            y="p95",
            marker="v",
            markersize=8,
            linewidth=2.5,
            color="#d62728",
            label="P95",
            ax=ax2,
        )

        # P50 curve
        sns.lineplot(
            data=df_stats,
            x="x",
            y="p50",
            marker="o",
            markersize=8,
            linewidth=2.5,
            color="#ff7f0e",
            label="P50",
            ax=ax2,
        )

        # Annotate each point
        for _, row in df_stats.iterrows():
            x_pos = row["x"]
            ax2.text(
                x_pos,
                row["p95"],
                f"{row['p95']:.1f}",
                color="#d62728",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
            ax2.text(
                x_pos,
                row["p50"],
                f"{row['p50']:.1f}",
                color="#ff7f0e",
                ha="center",
                va="top",
                fontweight="bold",
            )

        # Build tick labels: first topk, then numeric m's
        tick_positions = list(df_stats["x"])
        tick_labels = []
        for _, row in df_stats.iterrows():
            if row["is_topk"]:
                tick_labels.append("topk")
            else:
                tick_labels.append(str(int(row["m"])))

        ax2.set_xticks(tick_positions)
        ax2.set_xticklabels(tick_labels)

        ax2.set_title(f"[{model}] Aggregate imbalance (P50 & P95)")
        ax2.set_xlabel("Routing setting (m Choices)")
        ax2.set_ylabel("Imbalance (lower is better)")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_balance_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved plot to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze LASER MoE balancing logs with Top-K baseline."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mixtral",
        choices=list(MODEL_CONFIGS.keys()),
    )
    parser.add_argument(
        "--c",
        type=int,
        default=6,
        help="max_candidates value used in log filenames.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_balance_analysis(args.model, args.c)
