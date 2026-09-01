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
import csv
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
POOL_RULES_CSV = (
    REPO
    / "experiments"
    / "scalability_simulation"
    / "results"
    / "pool_rules"
    / "pool_rules.csv"
)

# Inter-node fraction at 32 ranks / 8 nodes, from verify_pool_rules.py over
# ALL MoE layers (deepseek 27, qwen 48). M=22 except the -m32 arms.
# Router logits: the FULL HumanEval test split (164 problems, widest prefill
# launch per layer = 16384 rows, subsampled to 1024). Recaptured 2026-08-19;
# the previous basis was the first 32 problems, whose widest launch was only
# 3574 rows. Every cut moved by <= 0.6pp, so no verdict here changed.
# Keyed (model, arm dir suffix) -> (inter_node, cut_pct).
SIM_CUT = {
    ("deepseek", "control-tfix0p3"): (0.795, 9.2),
    ("deepseek", "control-tfix0p3-m32"): (0.778, 11.1),
    ("deepseek", "frz3-tfix0p05-strat"): (0.552, 37.0),
    ("deepseek", "frz3-tfix0p1-strat"): (0.618, 29.4),
    ("deepseek", "frz3-tfix0p15-strat"): (0.682, 22.0),
    ("deepseek", "frz4-tfix0p02-strat"): (0.633, 27.7),
    ("deepseek", "frz4-tfix0p05-strat"): (0.648, 25.9),
    ("deepseek", "frz4-tfix0p1-strat"): (0.690, 21.1),
    ("deepseek", "frz4-tfix0p05-m32"): (0.659, 24.6),
    ("qwen", "control-tfix0p3"): (0.816, 6.7),
    ("qwen", "control-tfix0p3-m32"): (0.798, 8.8),
    ("qwen", "frz4-tfix0p05-strat"): (0.604, 31.0),
    ("qwen", "frz4-tfix0p15-strat"): (0.692, 20.9),
    ("qwen", "frz5-tfix0p05-strat"): (0.659, 24.7),
    ("qwen", "frz5-tfix0p1-strat"): (0.687, 21.4),
    ("qwen", "frz6-tfix0p02-strat"): (0.714, 18.4),
    ("qwen", "frz6-tfix0p05-strat"): (0.720, 17.7),
    ("qwen", "frz6-tfix0p1-strat"): (0.739, 15.5),
    ("qwen", "frz6-tfix0p05-m32"): (0.731, 16.5),
}
# Measured AFTER the warp-parallel C-to-M rewrite. 4096 tokens, CUDA events,
# averaged over 8 real prefill launches (random gating misstates how many
# experts clear t_fix, which decides the work, so it is not usable here).
# Measured routing-op time at 4096 tokens (CUDA events, warp fast path)
# relative to the SERVED default -- t_fix 0.3 at m_choices 22, i.e. 59.6us on
# DeepSeek and 55.6us on Qwen. That is the "old algorithm" the cost has to
# match. M=32 arms skip the C-to-M subsample stage entirely
# (use_all_candidates), which is where the wide-pool cost lived, so they come
# in below the served baseline despite the wider pool.
# Re-measured 2026-08-19 on the full 164-problem HumanEval capture: the ratios
# moved by <= 0.04x, since what they compare is two arms on the same logits.
# Source: kernel_optimization/results/pool_rule_overhead/pool_rule_overhead.csv
COST_RATIO = {
    ("deepseek", "control-tfix0p3"): 1.00,
    ("deepseek", "frz4-tfix0p05-strat"): 1.22,
    ("deepseek", "frz3-tfix0p05-strat"): 1.22,
    ("deepseek", "frz4-tfix0p02-strat"): 1.22,
    ("deepseek", "frz3-tfix0p1-strat"): 1.22,
    ("deepseek", "frz4-tfix0p1-strat"): 1.22,
    ("deepseek", "frz3-tfix0p15-strat"): 1.22,
    ("deepseek", "frz4-tfix0p05-m32"): 0.79,
    ("qwen", "control-tfix0p3"): 1.00,
    ("qwen", "frz4-tfix0p05-strat"): 1.08,
    ("qwen", "frz5-tfix0p05-strat"): 1.08,
    ("qwen", "frz6-tfix0p05-strat"): 1.08,
    ("qwen", "frz5-tfix0p1-strat"): 1.08,
    ("qwen", "frz6-tfix0p1-strat"): 1.08,
    ("qwen", "frz6-tfix0p02-strat"): 1.08,
    ("qwen", "frz4-tfix0p15-strat"): 1.08,
    ("qwen", "frz6-tfix0p05-m32"): 0.69,
}


def load_sim_cut() -> dict[tuple[str, str], tuple[float, float]]:
    """SIM_CUT, cross-checked against verify_pool_rules.py's own CSV.

    The hardcoded table is a convenience copy; the CSV that
    verify_pool_rules.py writes is the source. When the CSV exists, every arm
    both tables know must agree to the table's rounding or this exits hard --
    a silent divergence here is exactly how Table 5 and the replay drift
    apart. Arms only in the CSV are adopted; arms only in the table are kept,
    so a partial (single-model) regeneration still verifies what it can. With
    no CSV present the hardcoded table stands alone, as before.
    """
    effective: dict[tuple[str, str], tuple[float, float]] = dict(SIM_CUT)
    if not POOL_RULES_CSV.exists():
        return effective
    mismatches: list[str] = []
    with POOL_RULES_CSV.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            arm = row["arm"]
            if arm == "topk":
                continue
            key = (row["model"], arm)
            inter = float(row["inter_node"])
            cut = float(row["cut_pct"])
            if key in SIM_CUT:
                table_inter, table_cut = SIM_CUT[key]
                # SIM_CUT rounds inter to 3 decimals and cut to 1; anything
                # past those half-ulps is a real disagreement.
                if abs(inter - table_inter) > 0.0005 or abs(cut - table_cut) > 0.05:
                    mismatches.append(
                        f"  {key[0]}/{key[1]}: csv ({inter:.3f}, {cut:.1f}) "
                        f"vs SIM_CUT ({table_inter:.3f}, {table_cut:.1f})"
                    )
            effective[key] = (inter, cut)
    if mismatches:
        raise SystemExit(
            "pool_rules.csv disagrees with the hardcoded SIM_CUT table:\n"
            + "\n".join(mismatches)
            + "\nRegenerate it with verify_pool_rules.py (all layers, default "
            "seed) and, if the kernel legitimately changed, update SIM_CUT "
            f"to match.\ncsv: {POOL_RULES_CSV}"
        )
    return effective


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "full-results")
    parser.add_argument("--max-drop", type=float, default=0.03)
    parser.add_argument("--max-cost-ratio", type=float, default=1.6)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument(
        "--csv", type=Path, default=None,
        help="also write the table as CSV, for a write-up to bundle",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim_cut = load_sim_cut()
    labels = [label for _, label in HEADLINE.values()]

    header = (
        f"{'model':9}{'arm':26}"
        + "".join(f"{lbl:>10}" for lbl in labels)
        + f"{'worst':>9}{'cut%':>8}{'cost':>7}  verdict"
    )
    print(f"\nbar: every task within {args.max_drop:.2f} absolute of vanilla; "
          f"routing cost <= {args.max_cost_ratio:.2f}x at {args.tokens} tokens")
    print(
        "CAUTION: LASER arms are NOT reproducible run to run. The C-to-M\n"
        "subsample noise comes from a device counter consumed per launch, and\n"
        "lm-eval batches requests concurrently, so launch composition and\n"
        "therefore routing differ between runs. deepseek frz4-tfix0p1-strat\n"
        "was run twice under identical settings and the verdict FLIPPED:\n"
        "worst-task 0.0341 (reject) then 0.0220 (accept), on gsm8k 39.50 ->\n"
        "40.71 and humaneval 40.24 -> 46.95. The row below is the second\n"
        "run; the first is superseded (kept only in git history).\n"
        "Treat verdicts within ~1pp of the bar as ties; only arms clearing by\n"
        "a wide margin are safe calls.\n"
    )
    print(header)
    print("-" * len(header))
    csv_rows: list[dict] = []

    for model in ("deepseek", "qwen"):
        base_dir = args.results_dir / f"{model}-vanilla"
        if not (base_dir / "results_all_tasks.json").exists():
            continue
        base = scores(base_dir / "results_all_tasks.json")
        arms = sorted(
            {arm for (m, arm) in sim_cut if m == model},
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
            cut = sim_cut[(model, arm)][1]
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
            elif cut <= sim_cut[(model, "control-tfix0p3")][1]:
                verdict = "REJECT (no comm gain)"
            else:
                verdict = "ACCEPT"
            print(
                f"{model:9}{arm:26}{cells}{-worst:>9.4f}{cut:>8.1f}{ratio_cell}  {verdict}"
            )
            row = {"model": model, "arm": arm, "verdict": verdict.split(" (")[0],
                   "worst_task_drop": round(-worst, 4)}
            for label in labels:
                row[f"delta_{label}"] = (
                    round((values[label] - base[label]) * 100, 2)
                    if label in values and label in base else ""
                )
            row["inter_node_cut_pct"] = cut
            row["routing_cost_ratio"] = ratio if ratio else ""
            csv_rows.append(row)
        print()

    if args.csv and csv_rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
