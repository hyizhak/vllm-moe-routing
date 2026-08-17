#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Apply the acceptance bar to each candidate comm-only pool rule.

A rule ships only if it clears all three gates:

  1. scores    every task within `--max-drop` absolute of vanilla
  2. comm      a real inter-node cut on the 4 GPUs x 8 nodes (32-rank) replay
  3. cost      routing-op time not much above the current rules

Gate 1 reads the lm-eval trees, gate 2 the 32-rank verification, gate 3 the
CUDA-event benchmark. Sources:

  lm-eval/full-results/<model>-<arm>/results_all_tasks.json
  experiments/scalability_simulation/verify_pool_rules.py
  experiments/scalability_simulation/results/pool_rule_overhead/*.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from summarize_5task import HEADLINE, scores  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OVERHEAD_CSV = (
    REPO
    / "experiments"
    / "scalability_simulation"
    / "results"
    / "pool_rule_overhead"
    / "pool_rule_overhead.csv"
)

# Inter-node fraction at 32 ranks / 8 nodes, M=22, from verify_pool_rules.py.
# Keyed (model, arm dir suffix) -> (inter_node, cut_pct).
SIM_CUT = {
    ("deepseek", "control-tfix0p3"): (0.846, 3.4),
    ("deepseek", "control-tfix0p3-m32"): (0.843, 3.8),
    ("deepseek", "frz4-tfix0p05-strat"): (0.653, 25.5),
    ("deepseek", "frz3-tfix0p05-strat"): (0.559, 36.2),
    ("deepseek", "frz4-tfix0p02-strat"): (0.634, 27.6),
    ("deepseek", "frz3-tfix0p1-strat"): (0.653, 25.4),
    ("deepseek", "frz4-tfix0p1-strat"): (0.712, 18.7),
    ("deepseek", "frz3-tfix0p15-strat"): (0.739, 15.7),
    ("deepseek", "frz4-tfix0p05-m32"): (0.664, 24.2),
    ("qwen", "control-tfix0p3"): (0.825, 5.5),
    ("qwen", "control-tfix0p3-m32"): (0.809, 7.3),
    ("qwen", "frz4-tfix0p05-strat"): (0.591, 32.3),
    ("qwen", "frz5-tfix0p05-strat"): (0.649, 25.6),
    ("qwen", "frz6-tfix0p05-strat"): (0.712, 18.5),
    ("qwen", "frz5-tfix0p1-strat"): (0.676, 22.5),
    ("qwen", "frz6-tfix0p1-strat"): (0.730, 16.4),
    ("qwen", "frz6-tfix0p02-strat"): (0.710, 18.7),
    ("qwen", "frz4-tfix0p15-strat"): (0.692, 20.7),
    ("qwen", "frz6-tfix0p05-m32"): (0.724, 17.1),
}
# Measured AFTER the warp-parallel C-to-M rewrite. 4096 tokens, CUDA events,
# averaged over 8 real prefill launches (random gating misstates how many
# experts clear t_fix, which decides the work, so it is not usable here).
# Measured routing-op time at 4096 tokens (CUDA events, warp fast path)
# relative to the SERVED default -- t_fix 0.3 at m_choices 22, i.e. 53.80us on
# DeepSeek and 57.59us on Qwen. That is the "old algorithm" the cost has to
# match. M=32 arms skip the C-to-M subsample stage entirely
# (use_all_candidates), which is where the wide-pool cost lived, so they come
# in below the served baseline despite the wider pool.
# Source: results/pool_rule_overhead/pool_rule_overhead_m{22,32}.csv
COST_RATIO = {
    ("deepseek", "control-tfix0p3"): 1.00,
    ("deepseek", "frz4-tfix0p05-strat"): 1.26,
    ("deepseek", "frz3-tfix0p05-strat"): 1.26,
    ("deepseek", "frz4-tfix0p02-strat"): 1.26,
    ("deepseek", "frz3-tfix0p1-strat"): 1.26,
    ("deepseek", "frz4-tfix0p1-strat"): 1.26,
    ("deepseek", "frz3-tfix0p15-strat"): 1.26,
    ("deepseek", "frz4-tfix0p05-m32"): 0.82,
    ("qwen", "control-tfix0p3"): 1.00,
    ("qwen", "frz4-tfix0p05-strat"): 1.08,
    ("qwen", "frz5-tfix0p05-strat"): 1.08,
    ("qwen", "frz6-tfix0p05-strat"): 1.08,
    ("qwen", "frz5-tfix0p1-strat"): 1.08,
    ("qwen", "frz6-tfix0p1-strat"): 1.08,
    ("qwen", "frz6-tfix0p02-strat"): 1.08,
    ("qwen", "frz4-tfix0p15-strat"): 1.08,
    ("qwen", "frz6-tfix0p05-m32"): 0.7,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "full-results")
    parser.add_argument("--max-drop", type=float, default=0.03)
    parser.add_argument("--max-cost-ratio", type=float, default=1.6)
    parser.add_argument("--tokens", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    labels = [label for _, label in HEADLINE.values()]

    header = (
        f"{'model':9}{'arm':22}"
        + "".join(f"{lbl:>10}" for lbl in labels)
        + f"{'worst':>9}{'cut%':>8}{'cost':>7}  verdict"
    )
    print(f"\nbar: every task within {args.max_drop:.2f} absolute of vanilla; "
          f"routing cost <= {args.max_cost_ratio:.2f}x at {args.tokens} tokens")
    print(
        "CAUTION: LASER arms are NOT reproducible run to run. The C-to-M\n"
        "subsample noise comes from a device counter consumed per launch, and\n"
        "lm-eval batches requests concurrently, so launch composition and\n"
        "therefore routing differ between runs. One config measured three\n"
        "times gave gsm8k 39.50 / 40.86 / 41.24 -- a 1.7pp spread against a\n"
        "3pp bar. Treat single-task verdicts within ~1pp of the bar as ties;\n"
        "only arms clearing by a wide margin are safe calls.\n"
    )
    print(header)
    print("-" * len(header))

    for model in ("deepseek", "qwen"):
        base_dir = args.results_dir / f"{model}-vanilla"
        if not (base_dir / "results_all_tasks.json").exists():
            continue
        base = scores(base_dir / "results_all_tasks.json")
        arms = sorted(
            {arm for (m, arm) in SIM_CUT if m == model},
            key=lambda a: (a != "control-tfix0p3", a),
        )
        for arm in arms:
            path = args.results_dir / f"{model}-{arm}" / "results_all_tasks.json"
            if not path.exists():
                continue
            values = scores(path)
            cells, worst, incomplete = "", 0.0, False
            for label in labels:
                if label not in values or label not in base:
                    cells += f"{'—':>10}"
                    incomplete = True
                    continue
                delta = values[label] - base[label]
                worst = min(worst, delta)
                cells += f"{delta * 100:>+9.2f} "
            cut = SIM_CUT[(model, arm)][1]
            ratio = COST_RATIO.get((model, arm))
            ratio_cell = f"{ratio:>6.2f}x" if ratio else f"{'—':>7}"

            if arm == "control-tfix0p3":
                verdict = "baseline (today's rules)"
            elif incomplete:
                verdict = "INCOMPLETE"
            elif -worst > args.max_drop:
                verdict = f"REJECT (scores {-worst:.4f})"
            elif ratio and ratio > args.max_cost_ratio:
                verdict = f"REJECT (cost {ratio:.2f}x)"
            elif cut <= SIM_CUT[(model, "control-tfix0p3")][1]:
                verdict = "REJECT (no comm gain)"
            else:
                verdict = "ACCEPT"
            print(
                f"{model:9}{arm:22}{cells}{-worst:>9.4f}{cut:>8.1f}{ratio_cell}  {verdict}"
            )
        print()


if __name__ == "__main__":
    main()
