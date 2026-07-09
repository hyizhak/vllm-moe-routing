#!/usr/bin/env python
"""Plot the post-balance re-audit rounds (the 'Enable LASER pool' C->M kernel).

Distinct from plot_post_balance_rounds.py (which tracks the pre-C->M kernel).
Interleaved same-process A/B medians, bf16 4096 tok, deepseek.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

# (label, derive_us, count_us, place_us) — deepseek, bf16, 4096 tok.
SERIES = [
    ("pool-base (1b4bae40f)", 36.7, 20.2, 13.8),
    ("R4 warp-parallel C->M", 30.6, 20.2, 13.8),
]


def main():
    labels = [s[0] for s in SERIES]
    x = range(len(SERIES))
    derive = [s[1] for s in SERIES]
    count = [s[2] for s in SERIES]
    place = [s[3] for s in SERIES]
    total = [d + c + p for d, c, p in zip(derive, count, place)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.bar(x, derive, label="derive_pools")
    ax1.bar(x, count, bottom=derive, label="count_and_mark")
    ax1.bar(x, place, bottom=[d + c for d, c in zip(derive, count)],
            label="place")
    ax1.set_ylabel("stage latency (us)")
    ax1.set_title("Post-balance stage (deepseek, bf16, 4096 tok)")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.legend()

    ax2.plot(x, [derive[0] / v for v in derive], "o-", label="derive_pools")
    ax2.plot(x, [total[0] / v for v in total], "s-", label="stage total")
    ax2.set_ylabel("speedup vs pool-base")
    ax2.set_title("Re-audit speedup")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    out = HERE / "plots" / "post_balance_reaudit_2026-07-09.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    main()
