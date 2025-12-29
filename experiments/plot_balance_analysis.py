import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import sys

# ================= Configuration =================
LOG_DIR = "balancing_log"
VALUES = [3, 4, 5]  # The  values swept
WARMUP_STEPS = 5            # Number of initial forward passes to discard
# ===============================================

def load_single_log(model, c_val, m_value):
    """
    Loads a specific JSONL log file for a given 'c' value.
    Parses steps based on layer reset logic.
    """
    file_path = os.path.join(LOG_DIR, f"{model}-laser-{c_val}-{m_value}_moe_log.jsonl")
    
    if not os.path.exists(file_path):
        print(f"Warning: File not found: {file_path}")
        return None

    data = []
    step_counter = 0
    prev_layer = float('inf')

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                record = json.loads(line)
                layer = record['layer']
                
                # Detect new forward pass: if layer index resets (e.g., 31 -> 0)
                if layer < prev_layer:
                    step_counter += 1
                
                record['step'] = step_counter
                data.append(record)
                prev_layer = layer
            except json.JSONDecodeError:
                continue
    
    df = pd.DataFrame(data)
    
    # Filter Warmup: Keep only steps AFTER the warmup period
    df_clean = df[df['step'] > WARMUP_STEPS].copy()
    # Filter Anormalies: Remove rows with integer 'mv' or 'il'
    df_clean = df_clean[~(df_clean['mv'] % 1 == 0.0)]
    df_clean = df_clean[~(df_clean['il'] % 1 == 0.0)]
    
    return df_clean

def main(model, c_value):
    # Set plot style
    sns.set_theme(style="whitegrid")
    
    # Store aggregated data for Plot 2
    agg_stats = []
    
    # Create a figure with 2 subplots (1 row, 2 cols)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Color palette for different 'c' values in Plot 1
    colors = sns.color_palette("viridis", len(VALUES))

    print(f"Processing logs (Removing first {WARMUP_STEPS} steps as warmup)...")

    # ================= Loop through each C value =================
    for idx, m in enumerate(VALUES):
        df = load_single_log(model, c_value, m)
        
        if df is None or df.empty:
            print(f"Skipping m={m} (No valid data)")
            continue

        # --- Analysis for Plot 1: MV per Layer ---
        layer_mv = df.groupby('layer')['mv'].mean()
        
        ax1.plot(
            layer_mv.index, 
            layer_mv.values, 
            marker='o', 
            markersize=4,
            linewidth=2,
            label=f'm={m}',
            color=colors[idx]
        )

        # --- Analysis for Plot 2: P50 and P95 of I_agg ---
        # 1. Calculate Aggregate Imbalance (Mean of IL) for EACH step
        step_il_sum = df.groupby('step')['il'].mean()
        
        # 2. Calculate Percentiles (P50, P95) across all steps
        p50 = step_il_sum.quantile(0.50)
        p95 = step_il_sum.quantile(0.95)
        
        agg_stats.append({"m": m, "p50": p50, "p95": p95})
        print(f"  m={m}: P50={p50:.2f}, P95={p95:.2f}")

    # ================= Plot 1 Configuration (Max MV) =================
    ax1.set_title(f"Max violation (MV) vs. Layer ID", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Layer ID", fontsize=12)
    ax1.set_ylabel("Max violation (MV)", fontsize=12)
    ax1.legend(title="M Choices (m)")
    ax1.set_xticks(range(0, 32, 2))
    ax1.grid(True, linestyle='--', alpha=0.6)

    # ================= Plot 2 Configuration (P50 & P95) =================
    if agg_stats:
        df_stats = pd.DataFrame(agg_stats)
        
        # Plot P95 Line (Red - Worst Case)
        sns.lineplot(
            data=df_stats, x='m', y='p95', 
            marker='v', markersize=8, linewidth=2.5, 
            color='#d62728', label='P95 (Worst 5%)', ax=ax2
        )
        
        # Plot P50 Line (Orange - Severe Case)
        sns.lineplot(
            data=df_stats, x='m', y='p50', 
            marker='o', markersize=8, linewidth=2.5, 
            color='#ff7f0e', label='P50 (Median)', ax=ax2
        )
        
        # Annotate points
        for index, row in df_stats.iterrows():
            # Label P95 (above point)
            ax2.text(row['m'], row['p95'], f'{row["p95"]:.1f}', 
                     color='#d62728', ha='center', va='bottom', fontweight='bold')
            # Label P50 (below point)
            ax2.text(row['m'], row['p50'], f'{row["p50"]:.1f}', 
                     color='#ff7f0e', ha='center', va='top', fontweight='bold')

        ax2.set_title("Aggregate Imbalance (P50 & P95)", fontsize=14, fontweight='bold')
        ax2.set_xlabel("M Choices (m)", fontsize=12)
        ax2.set_ylabel("Aggregate Imbalance Sum (Lower is Better)", fontsize=12)
        ax2.set_xticks(VALUES)
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(f"plots/{model}_laser_balance_analysis.png", dpi=300)

if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "mixtral"
    c_value = sys.argv[2] if len(sys.argv) > 2 else "6"
    main(model, int(c_value))