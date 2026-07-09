#!/usr/bin/env python
"""Plot post-balancing derive_pools latency per optimization round.

Reads a small hand-maintained series (round -> {deepseek, qwen} derive_pools
avg_ms in us) and emits an SVG of latency + speedup vs baseline. Kept simple
and self-contained so it has no dependency on the JSON layout evolving.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# (round_label, deepseek_us, mixtral_us). derive_pools avg, bf16 4096 tok.
# Cross-round comparisons use the interleaved same-process A/B medians.
SERIES = [
    ("baseline", 298.1, 21.1),
    ("R1 predecessor-sel", 121.1, 21.1),
    ("R2 warp-per-token", 19.18, 14.35),
]


def main():
    labels = [s[0] for s in SERIES]
    ds = [s[1] for s in SERIES]
    mx = [s[2] for s in SERIES]
    x = range(len(SERIES))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(x, ds, "o-", label="deepseek E=64")
    ax1.plot(x, mx, "s-", label="mixtral E=8")
    ax1.set_ylabel("derive_pools latency (us)")
    ax1.set_title("Post-balance derive_pools latency per round")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(x, [ds[0] / v for v in ds], "o-", label="deepseek")
    ax2.plot(x, [mx[0] / v for v in mx], "s-", label="mixtral")
    ax2.set_ylabel("speedup vs baseline")
    ax2.set_title("Speedup vs baseline")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out = HERE / "plots" / "post_balance_derive_pools_rounds_2026-07-09.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    main()
