import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

DATASET_CHOICES = ["gsm8k", "arc_easy", "arc_challenge", "mmlu"]

MODEL_CONFIGS = {
    "mixtral": {"values": [3, 4, 5], "num_layers": 32, "warmup_steps": 5},
    "deepseek": {"values": [9, 12, 15], "num_layers": 27, "warmup_steps": 5},
    "qwen": {"values": [9, 10, 11, 12, 13, 14], "num_layers": 48, "warmup_steps": 5},
}

# =================================================


def load_single_log(model: str, dataset_key: str, c_val: int, m_value: int, warmup_steps: int):
    """
    Load one LASER log for given (model, dataset, c, m), and remove warmup steps.
    Filename pattern aligns with your sweep script:
      {model}-{dataset}-laser-{c}-{m}_moe_chunked_log.jsonl
    """
    filename = f"{model}-{dataset_key}-laser-{c_val}-{m_value}_moe_chunked_log.jsonl"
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


def load_topk_log(model: str, dataset_key: str, warmup_steps: int):
    """
    Load Top-K baseline log for given (model, dataset), and remove warmup steps.
    Filename pattern aligns with your sweep script:
      {model}-{dataset}-topk_moe_chunked_log.jsonl
    """
    filename = f"{model}-{dataset_key}-topk_moe_chunked_log.jsonl"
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


def plot_balance_analysis(model: str, dataset_key: str, c_value: int):
    """
    For a given (model, dataset, c), plot:
      (1) MV vs layer
      (2) Aggregate imbalance (P50/P95) vs routing setting (topk, m1, m2, ...)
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

    print(f"Processing logs: model='{model}', dataset='{dataset_key}', c={c_value} (warmup={warmup_steps})...")

    agg_stats = []

    # ================= Top-K baseline =================
    df_topk = load_topk_log(model, dataset_key, warmup_steps)
    if df_topk is not None:
        layer_mv_topk = df_topk.groupby("layer")["mv"].mean()
        ax1.plot(
            layer_mv_topk.index,
            layer_mv_topk.values,
            linestyle="--",
            linewidth=2,
            color="black",
            label="topk",
        )

        step_il_topk = df_topk.groupby("step")["il"].mean()
        p50_topk = step_il_topk.quantile(0.50)
        p95_topk = step_il_topk.quantile(0.95)
        print(f"  topk: P50={p50_topk:.2f}, P95={p95_topk:.2f}")

        agg_stats.append({"m": 0, "p50": p50_topk, "p95": p95_topk, "is_topk": True})

    # ================= LASER runs for each m =================
    colors = sns.color_palette("viridis", len(values))

    for idx, m in enumerate(values):
        df = load_single_log(model, dataset_key, c_value, m, warmup_steps)
        if df is None:
            print(f"Skipping m={m} (no valid data).")
            continue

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

        step_il = df.groupby("step")["il"].mean()
        p50 = step_il.quantile(0.50)
        p95 = step_il.quantile(0.95)
        print(f"  m={m}: P50={p50:.2f}, P95={p95:.2f}")

        agg_stats.append({"m": m, "p50": p50, "p95": p95, "is_topk": False})

    # ================= Plot 1: MV vs layer =================
    ax1.set_title(f"[{model} | {dataset_key}] Max violation (MV) vs Layer ID")
    ax1.set_xlabel("Layer ID")
    ax1.set_ylabel("MV")
    ax1.set_xticks(range(0, num_layers, max(1, num_layers // 16)))
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    # ================= Plot 2: Aggregate imbalance =================
    if agg_stats:
        df_stats = pd.DataFrame(agg_stats).sort_values("m").reset_index(drop=True)
        df_stats["x"] = range(len(df_stats))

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

        for _, row in df_stats.iterrows():
            x_pos = row["x"]
            ax2.text(x_pos, row["p95"], f"{row['p95']:.1f}", color="#d62728",
                     ha="center", va="bottom", fontweight="bold")
            ax2.text(x_pos, row["p50"], f"{row['p50']:.1f}", color="#ff7f0e",
                     ha="center", va="top", fontweight="bold")

        tick_labels = ["topk" if r["is_topk"] else str(int(r["m"])) for _, r in df_stats.iterrows()]
        ax2.set_xticks(list(df_stats["x"]))
        ax2.set_xticklabels(tick_labels)

        ax2.set_title(f"[{model} | {dataset_key}] Aggregate imbalance (P50 & P95)")
        ax2.set_xlabel("Routing setting (m Choices)")
        ax2.set_ylabel("Imbalance (lower is better)")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend()

    plt.tight_layout()
    out_path = os.path.join(PLOT_DIR, f"{model}_{dataset_key}_balance_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved plot to {out_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze LASER MoE balancing logs with Top-K baseline."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_CONFIGS.keys()),
        help="Which model logs to analyze.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=DATASET_CHOICES,
        help="Which dataset logs to analyze: gsm8k, arc_easy, arc_challenge, mmlu.",
    )
    parser.add_argument(
        "--c",
        type=int,
        required=True,
        help="max_candidates value used in log filenames.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_balance_analysis(args.model, args.dataset, args.c)
