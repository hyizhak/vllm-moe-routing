import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

laser_data = "mixtral-laser-analysis/all_results_combined.csv"
baseline_data = "mixtral-fp8-analysis/all_results_combined.csv"

df_laser = pd.read_csv(laser_data).sort_values(by="arrival_rate")
df_baseline = pd.read_csv(baseline_data).sort_values(by="arrival_rate")

all_rates = sorted(set(df_laser["arrival_rate"].unique()).union(df_baseline["arrival_rate"].unique()))
xmin, xmax = min(all_rates), max(all_rates)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- TPOT ---
ax1.plot(df_baseline["arrival_rate"], df_baseline["tpot"],
         marker="o", linestyle="-", label="Baseline (Mixtral FP8)", linewidth=2)
ax1.plot(df_laser["arrival_rate"], df_laser["tpot"],
         marker="s", linestyle="--", label="LASER (Ours)", linewidth=2)

ax1.set_title("Time Per Output Token (TPOT)", fontsize=14, fontweight="bold")
ax1.set_xlabel("Request Rate (req/s)", fontsize=12)
ax1.set_ylabel("ms / token", fontsize=12)
ax1.grid(True, linestyle="--", alpha=0.7)
ax1.legend(fontsize=11)
ax1.set_xticks(all_rates)

# --- Throughput ---
ax2.plot(df_baseline["arrival_rate"], df_baseline["request_throughput"],
         marker="o", linestyle="-", label="Baseline (Mixtral FP8)", linewidth=2)
ax2.plot(df_laser["arrival_rate"], df_laser["request_throughput"],
         marker="s", linestyle="--", label="LASER (Ours)", linewidth=2)

# Add ideal line y = x to show saturation clearly
xx = np.array([xmin, xmax], dtype=np.float32)
ax2.plot(xx, xx, linestyle=":", linewidth=2, label="Ideal (y = x)")

ax2.set_title("Request Throughput", fontsize=14, fontweight="bold")
ax2.set_xlabel("Request Rate (req/s)", fontsize=12)
ax2.set_ylabel("Throughput (req/s)", fontsize=12)
ax2.grid(True, linestyle="--", alpha=0.7)
ax2.legend(fontsize=11)
ax2.set_xticks(all_rates)

plt.tight_layout()
os.makedirs("plots", exist_ok=True)
plt.savefig("plots/mixtral_laser_tpot_throughput.png", dpi=300, bbox_inches="tight")
plt.close(fig)
