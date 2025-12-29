import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import itertools  # For automatic cycling of colors and markers

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
# 1. Change laser_data to a list of file paths
laser_files = [
    "mixtral-laser-6-3-tp2-analysis/all_results_combined.csv",
    "mixtral-laser-6-4-tp2-analysis/all_results_combined.csv",
    "mixtral-laser-6-5-tp2-analysis/all_results_combined.csv",
]
# laser_files = [
#     "deepseek-laser-10-7-tp2-analysis/all_results_combined.csv",
#     "deepseek-laser-10-8-tp2-analysis/all_results_combined.csv",
#     "deepseek-laser-10-9-tp2-analysis/all_results_combined.csv",
# ]

# 2. Corresponding legend names (must match the length of laser_files)
laser_legends = [
    "LASER (c=6, m=3)",
    "LASER (c=6, m=4)",
    "LASER (c=6, m=5)",
]
# laser_legends = [
#     "LASER (c=10, m=7)",
#     "LASER (c=10, m=8)",
#     "LASER (c=10, m=9)",
# ]

baseline_data = "mixtral-fp8-tp2-analysis/all_results_combined.csv"
# baseline_data = "deepseek-tp2-analysis/all_results_combined.csv"

# ------------------------------------------------------------
# Helper Function
# ------------------------------------------------------------
def add_decode_token_throughput(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ensure tpot is numeric, handling potential non-numeric characters
    df["tpot"] = pd.to_numeric(df["tpot"], errors='coerce')
    
    df["decode_token_throughput"] = 1000.0 / df["tpot"]
    df["decode_token_throughput"] = df["decode_token_throughput"].replace(
        [np.inf, -np.inf], np.nan
    )
    df.loc[df["decode_token_throughput"] <= 0, "decode_token_throughput"] = np.nan
    return df

# ------------------------------------------------------------
# Data Loading
# ------------------------------------------------------------
# Load Baseline
df_baseline = pd.read_csv(baseline_data).sort_values(by="arrival_rate")
df_baseline = add_decode_token_throughput(df_baseline)

# Load all Laser data
dfs_laser = []
for fpath in laser_files:
    if os.path.exists(fpath):
        df = pd.read_csv(fpath).sort_values(by="arrival_rate")
        df = add_decode_token_throughput(df)
        dfs_laser.append(df)
    else:
        print(f"Warning: File not found {fpath}")
        dfs_laser.append(None) # Placeholder to prevent index misalignment

# Collect all appearing arrival_rates for x-axis ticks
all_rates_set = set(df_baseline["arrival_rate"].unique())
for df in dfs_laser:
    if df is not None:
        all_rates_set.update(df["arrival_rate"].unique())
all_rates = sorted(list(all_rates_set))

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Setup color and marker generators to automatically distinguish multiple lines
# Baseline uses fixed black solid line
baseline_color = 'black'
baseline_marker = 'o'
baseline_style = '-'

# Laser uses a color cycle for variants
colors = plt.cm.tab10(np.linspace(0, 1, 10)) # Use tab10 colormap
markers = itertools.cycle(['s', '^', 'v', 'D', 'P', 'X']) # Cycle markers
linestyles = itertools.cycle(['--', '-.', ':']) # Cycle linestyles

# --- Plot Baseline (Reference) ---
ax1.plot(
    df_baseline["arrival_rate"], df_baseline["p99_e2el"],
    marker=baseline_marker, linestyle=baseline_style, color=baseline_color,
    linewidth=2.5, label="Baseline (Mixtral)", zorder=10
)
ax2.plot(
    df_baseline["arrival_rate"], df_baseline["decode_token_throughput"],
    marker=baseline_marker, linestyle=baseline_style, color=baseline_color,
    linewidth=2.5, label="Baseline (Mixtral)", zorder=10
)

# --- Plot All LASER Variants ---
for i, df in enumerate(dfs_laser):
    if df is None: continue
    
    label = laser_legends[i]
    color = colors[i % len(colors)]
    marker = next(markers)
    style = next(linestyles)
    
    # Plot E2EL
    ax1.plot(
        df["arrival_rate"], df["p99_e2el"],
        marker=marker, linestyle=style, color=color,
        linewidth=2, label=label, alpha=0.8
    )
    
    # Plot Throughput
    ax2.plot(
        df["arrival_rate"], df["decode_token_throughput"],
        marker=marker, linestyle=style, color=color,
        linewidth=2, label=label, alpha=0.8
    )

# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

# Left: E2EL
ax1.set_title("p99 End-to-End Latency (E2EL)", fontsize=14, fontweight="bold")
ax1.set_xlabel("Request Rate (req/s)", fontsize=12)
ax1.set_ylabel("ms / token", fontsize=12)
ax1.set_xticks(all_rates)
ax1.grid(True, linestyle="--", alpha=0.7)
ax1.legend(fontsize=10, loc='best') # Let legend automatically find the best position

# Right: Throughput
ax2.set_title("Decode Token Throughput (Derived from TPOT)",
              fontsize=14, fontweight="bold")
ax2.set_xlabel("Request Rate (req/s)", fontsize=12)
ax2.set_ylabel("tokens / second", fontsize=12)
ax2.set_xticks(all_rates)
ax2.grid(True, linestyle="--", alpha=0.7)
ax2.legend(fontsize=10, loc='best')

plt.tight_layout()
os.makedirs("plots", exist_ok=True)
output_path = "plots/mixtral_laser_comparison.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"Plot saved to {output_path}")