import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= Configuration =================

LOG_DIR = "balancing_log"
PLOT_DIR = "plots"

# Per-model configuration.
# You can customize:
#   - values: the list of m values to sweep
#   - num_layers: for x-axis ticks in the MV vs. layer plot
#   - warmup_steps: number of initial forward passes (steps) to discard
MODEL_CONFIGS = {
    "mixtral": {
        "values": [3, 4, 5],
        "num_layers": 32,
        "warmup_steps": 0,
    },
    "deepseek": {
        "values": [9, 12, 15],
        "num_layers": 27,
        "warmup_steps": 0,
    },
    "qwen": {
        "values": [10, 12, 14, 16, 18, 20],
        "num_layers": 48,
        "warmup_steps": 0,
    },
}

# ===============================================


def load_single_log(model: str, c_val: int, m_value: int, warmup_steps: int) -> pd.DataFrame | None:
    """
    Load a single JSONL log file for a given model, c (max_candidates), and m (m_choices),
    then parse forward passes (steps) based on layer index reset.

    Parameters
    ----------
    model : str
        Model name key (e.g., "mixtral", "deepseek", "qwen").
    c_val : int
        max_candidates value used in the filename.
    m_value : int
        m_choices value used in the filename.
    warmup_steps : int
        Number of initial steps to discard as warmup.

    Returns
    -------
    df_clean : pd.DataFrame or None
        Cleaned DataFrame containing the log records after warmup.
        Returns None if the log file does not exist or is empty.
    """
    filename = f"{model}-laser-{c_val}-{m_value}_moe_chunked_log.jsonl"
    file_path = os.path.join(LOG_DIR, filename)

    if not os.path.exists(file_path):
        print(f"Warning: File not found: {file_path}")
        return None

    data = []
    step_counter = 0
    prev_layer = float("inf")

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                layer = record["layer"]

                # Detect a new forward pass when layer index resets (e.g., 31 -> 0)
                if layer < prev_layer:
                    step_counter += 1

                record["step"] = step_counter
                data.append(record)
                prev_layer = layer
            except json.JSONDecodeError:
                # Skip malformed lines silently
                continue

    if not data:
        print(f"Warning: No valid records found in {file_path}")
        return None

    df = pd.DataFrame(data)

    # Remove warmup steps
    df_clean = df[df["step"] > warmup_steps].copy()
    if df_clean.empty:
        print(f"Warning: Only warmup steps present in {file_path}, nothing left after filtering.")
        return None

    return df_clean


def plot_balance_analysis(model: str, c_value: int) -> None:
    """
    Main analysis and plotting routine for a single model and c (max_candidates).

    This function:
      - Loads log files for the configured m values
      - Produces:
          (1) Max violation (MV) vs. layer plot
          (2) Aggregate imbalance P50 / P95 vs. m plot
      - Saves the figure under PLOT_DIR.

    Parameters
    ----------
    model : str
        Model name key in MODEL_CONFIGS ("mixtral", "deepseek", "qwen").
    c_value : int
        The max_candidates value (c) used when running the experiments.
    """
    if model not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model '{model}'. Available: {list(MODEL_CONFIGS.keys())}")

    cfg = MODEL_CONFIGS[model]
    values = cfg["values"]
    num_layers = cfg["num_layers"]
    warmup_steps = cfg["warmup_steps"]

    os.makedirs(PLOT_DIR, exist_ok=True)

    # Seaborn / Matplotlib styling
    sns.set_theme(style="whitegrid")

    agg_stats = []  # for the P50/P95 vs m plot

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    colors = sns.color_palette("viridis", len(values))

    print(f"Processing logs for model='{model}', c={c_value} "
          f"(removing first {warmup_steps} steps as warmup)...")

    # ================= Loop through each m value =================
    for idx, m in enumerate(values):
        df = load_single_log(model, c_value, m, warmup_steps)
        if df is None or df.empty:
            print(f"Skipping m={m} (no valid data after warmup).")
            continue

        # --- Plot 1: Max violation vs layer (MV per layer) ---
        layer_mv = df.groupby("layer")["mv"].mean()

        ax1.plot(
            layer_mv.index,
            layer_mv.values,
            marker="o",
            markersize=4,
            linewidth=2,
            label=f"m={m}",
            color=colors[idx],
        )

        # --- Plot 2: Aggregate imbalance statistics (P50, P95 of step-level IL) ---
        # Step-level aggregate imbalance: mean IL over layers within each step
        step_il_mean = df.groupby("step")["il"].mean()

        p50 = step_il_mean.quantile(0.50)
        p95 = step_il_mean.quantile(0.95)

        agg_stats.append({"m": m, "p50": p50, "p95": p95})
        print(f"  m={m}: P50={p50:.2f}, P95={p95:.2f}")

    # ================= Configure Plot 1 (MV vs layer) =================
    ax1.set_title(f"[{model}] Max violation (MV) vs Layer ID", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Layer ID", fontsize=12)
    ax1.set_ylabel("Max violation (MV)", fontsize=12)
    ax1.legend(title="M choices (m)")
    ax1.set_xticks(range(0, num_layers, max(1, num_layers // 16)))
    ax1.grid(True, linestyle="--", alpha=0.6)

    # ================= Configure Plot 2 (P50 & P95 vs m) =================
    if agg_stats:
        df_stats = pd.DataFrame(agg_stats)

        # P95 line: worst 5% imbalance
        sns.lineplot(
            data=df_stats,
            x="m",
            y="p95",
            marker="v",
            markersize=8,
            linewidth=2.5,
            color="#d62728",
            label="P95 (worst 5%)",
            ax=ax2,
        )

        # P50 line: median imbalance
        sns.lineplot(
            data=df_stats,
            x="m",
            y="p50",
            marker="o",
            markersize=8,
            linewidth=2.5,
            color="#ff7f0e",
            label="P50 (median)",
            ax=ax2,
        )

        # Annotate each point with its value
        for _, row in df_stats.iterrows():
            ax2.text(
                row["m"],
                row["p95"],
                f"{row['p95']:.1f}",
                color="#d62728",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
            ax2.text(
                row["m"],
                row["p50"],
                f"{row['p50']:.1f}",
                color="#ff7f0e",
                ha="center",
                va="top",
                fontweight="bold",
            )

        ax2.set_title(f"[{model}] Aggregate imbalance (P50 & P95)", fontsize=14, fontweight="bold")
        ax2.set_xlabel("M choices (m)", fontsize=12)
        ax2.set_ylabel("Aggregate imbalance (lower is better)", fontsize=12)
        ax2.set_xticks(values)
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    out_path = os.path.join(PLOT_DIR, f"{model}_laser_chunked_balance_analysis_c{c_value}.png")
    plt.savefig(out_path, dpi=300)
    print(f"Saved plot to {out_path}")


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    args : argparse.Namespace
        Arguments containing:
          - model: which model config to use ("mixtral", "deepseek", "qwen")
          - c: max_candidates value used in log filenames
    """
    parser = argparse.ArgumentParser(
        description="Analyze LASER MoE balancing logs for different models."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mixtral",
        choices=list(MODEL_CONFIGS.keys()),
        help="Model name (affects log filename prefix and model-specific config).",
    )
    parser.add_argument(
        "--c",
        type=int,
        default=6,
        help="max_candidates value used when running experiments (for log filename).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_balance_analysis(model=args.model, c_value=args.c)
