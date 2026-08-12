#!/usr/bin/env python3
"""EXACT per-token pb-only (LASER load) replay from real score traces.

pb-only = plain top-k assignment, then the deterministic EP-rank post-balance
(post_balance_ids) confined to each token's t_fix candidate pool. The top-k
assignment comes from the REAL captured logits (no max-entropy reconstruction),
so this is the exact per-token version of the earlier aggregate projection.
Metric: EP-rank load imbalance (max-rank-load / mean) at 8 ranks, native top-k
vs post-balance. (Rank imbalance is node-agnostic, so 8 ranks == 2 nodes x 4.)
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from simulate_from_scores import (  # noqa: E402
    MODEL_M_VALUES,
    MODEL_SPECS,
    ScoreTrace,
    laser_candidate_subset,
    linear_expert_ranks,
    native_topk_ids,
    post_balance_ids,
    probabilities,
    virtual_source_ranks,
)

G, CAP, SEED, MAXLAUNCH = 8, 1.1, 1234, 150
DATASETS = ["gsm8k", "humaneval"]


def rank_imbalance(ids, eranks, num_ranks):
    load = np.bincount(eranks[ids].reshape(-1), minlength=num_ranks)
    return float(load.max() / (ids.size / num_ranks))


def main():
    print(
        "\n=== EXACT pb-only replay from real score traces — "
        "EP-rank imbalance @ 8 ranks (=2x4) ===\n"
    )
    print(
        f"{'model':9}{'dataset':11}{'C':4}{'M':4}{'topk imb':10}"
        f"{'pb-only imb':13}{'excess removed':14}"
    )
    print("-" * 65)
    for model, base_spec in MODEL_SPECS.items():
        for m_choices in MODEL_M_VALUES[model]:
            for ds in DATASETS:
                d = HERE / "score_traces" / ds / model
                if not d.is_dir():
                    print(f"{model:9}{ds:11}(no trace)")
                    continue
                tr = ScoreTrace(d)
                tk_imb, pb_imb = [], []
                for i, (rec, logits) in enumerate(tr.launches(MAXLAUNCH)):
                    tkk = int(rec["top_k"])
                    num_experts = int(rec["experts"])
                    spec = SimpleNamespace(
                        max_candidates=base_spec.max_candidates,
                        top_k=tkk,
                        m_choices=m_choices,
                        experts=num_experts,
                    )
                    p = probabilities(logits, rec.get("scoring_func", "softmax"))
                    if p.shape[0] > 512:
                        p = p[np.linspace(0, p.shape[0] - 1, 512).astype(int)]
                    rows = p.shape[0]
                    if rows < 128:
                        # Serving-relevant batches only (drop tiny decode).
                        continue
                    er = linear_expert_ranks(num_experts, G)
                    src = virtual_source_ranks(rows, G, SEED + i)
                    nat = native_topk_ids(p, rec, tkk)
                    sub = laser_candidate_subset(
                        p,
                        spec,
                        t_fix=0.3,
                        seed=SEED,
                        # PB consumes the second generated-counter range in
                        # the production combined op.
                        sequence=2 * i + 1,
                    )
                    pb, _ = post_balance_ids(nat, p, sub, src, er, G, CAP)
                    tk_imb.append(rank_imbalance(nat, er, G))
                    pb_imb.append(rank_imbalance(pb, er, G))
                med = statistics.median
                ti, pi = med(tk_imb), med(pb_imb)
                exc = (ti - pi) / (ti - 1.0) * 100 if ti > 1.0 + 1e-9 else 0.0
                print(
                    f"{model:9}{ds:11}{base_spec.max_candidates:<4}"
                    f"{m_choices:<4}{ti:<10.2f}{pi:<13.2f}{exc:.0f}%"
                )


if __name__ == "__main__":
    main()
