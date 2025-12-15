import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

laser_data = "mixtral-laser-analysis/all_results_combined.csv"
baseline_data = "mixtral-fp8-analysis/all_results_combined.csv"

df_laser = pd.read_csv(laser_data).sort_values(by="arrival_rate")
df_baseline = pd.read_csv(baseline_data).sort_values(by="arrival_rate")

# ------------------------------------------------------------
# Decode token throughput derived from TPOT
#   tpot: ms / token  -->  tokens / second
# ------------------------------------------------------------
def add_decode_token_throughput(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["decode_token_throughput"] = 1000.0 / df["tpot"].astype(float)
    df["decode_token_throughput"] = df["decode_token_throughput"].replace(
        [np.inf, -np.inf], np.nan
    )
    df.loc[df["decode_token_throughput"] <= 0, "decode_token_throughput"] = np.nan
    return df

df_laser = add_decode_token_throughput(df_laser)
df_baseline = add_decode_token_throughput(df_baseline)

all_rates = sorted(
    set(df_laser["arrival_rate"].unique()).union(
        df_baseline["arrival_rate"].unique()
    )
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# ------------------------------------------------------------
# Left: TPOT
# ------------------------------------------------------------
ax1.plot(
    df_baseline["arrival_rate"], df_baseline["tpot"],
    marker="o", linestyle="-", linewidth=2, label="Baseline (Mixtral FP8)"
)
ax1.plot(
    df_laser["arrival_rate"], df_laser["tpot"],
    marker="s", linestyle="--", linewidth=2, label="LASER (Ours)"
)

ax1.set_title("Time Per Output Token (TPOT)", fontsize=14, fontweight="bold")
ax1.set_xlabel("Request Rate (req/s)", fontsize=12)
ax1.set_ylabel("ms / token", fontsize=12)
ax1.set_xticks(all_rates)
ax1.grid(True, linestyle="--", alpha=0.7)
ax1.legend(fontsize=11)

# ------------------------------------------------------------
# Right: Decode Token Throughput
# ------------------------------------------------------------
ax2.plot(
    df_baseline["arrival_rate"], df_baseline["decode_token_throughput"],
    marker="o", linestyle="-", linewidth=2, label="Baseline (Mixtral FP8)"
)
ax2.plot(
    df_laser["arrival_rate"], df_laser["decode_token_throughput"],
    marker="s", linestyle="--", linewidth=2, label="LASER (Ours)"
)

ax2.set_title("Decode Token Throughput (Derived from TPOT)",
              fontsize=14, fontweight="bold")
ax2.set_xlabel("Request Rate (req/s)", fontsize=12)
ax2.set_ylabel("tokens / second", fontsize=12)
ax2.set_xticks(all_rates)
ax2.grid(True, linestyle="--", alpha=0.7)
ax2.legend(fontsize=11)

plt.tight_layout()
os.makedirs("plots", exist_ok=True)
plt.savefig(
    "plots/mixtral_laser_tpot_and_token_throughput.png",
    dpi=300,
    bbox_inches="tight",
)
