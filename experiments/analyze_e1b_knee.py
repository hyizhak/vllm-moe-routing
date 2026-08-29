#!/usr/bin/env python3
"""E1b: map serving arrival rates to realized concurrency and locate the
serving-side flip against E1a's controlled crossover bands.

Reads the `*_metrics.csv` summaries (summarize_serving_metrics.py output,
median-of-repeats per arm x arrival rate) under
full-results/serving-e1b-knee/. Realized in-system concurrency comes from
Little's law: L = req_s x e2el_p50; decode sequences per rank ~= L / dp_size
(DP2 here) — an approximation that ignores the prefill fraction of E2E,
stated alongside, not hidden. Knee verdict per (model, dataset): the
arrival-rate interval where the TPOT reduction crosses zero, and the
corresponding baseline seqs/rank interval to compare with E1a's band.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "full-results" / "serving-e1b-knee"
DP_SIZE = 2


def main() -> None:
    cells: dict[str, dict[float, dict[str, dict]]] = {}
    for csv_path in sorted(ROOT.glob("*/summaries/*_metrics.csv")):
        with csv_path.open() as fh:
            for row in csv.DictReader(fh):
                ar = float(row["arrival_rate"])
                kind = "vanilla" if row["kind"] == "vanilla" else "laser"
                cells.setdefault(row["result_root"], {}).setdefault(ar, {})[kind] = row
    if not cells:
        print(f"no metrics summaries under {ROOT}")
        return

    print(
        f"{'cell':18s} {'ar':>4s} {'tpot_red%':>9s} {'thpt_gain%':>10s} "
        f"{'L_base':>7s} {'seqs/rank':>9s} {'n':>3s}"
    )
    verdict_pts: dict[str, list] = {}
    for cell, by_ar in sorted(cells.items()):
        for ar, arms in sorted(by_ar.items()):
            if "vanilla" not in arms or "laser" not in arms:
                continue
            v, l = arms["vanilla"], arms["laser"]
            tpot_red = 100 * (float(v["tpot_p50"]) - float(l["tpot_p50"])) / float(v["tpot_p50"])
            thpt = 100 * (float(l["out_tok_s"]) - float(v["out_tok_s"])) / float(v["out_tok_s"])
            l_base = float(v["req_s"]) * float(v["e2el_p50"]) / 1000.0
            spr = l_base / DP_SIZE
            verdict_pts.setdefault(cell, []).append((ar, tpot_red, thpt, spr))
            print(
                f"{cell:18s} {ar:4.0f} {tpot_red:9.2f} {thpt:10.2f} "
                f"{l_base:7.1f} {spr:9.1f} {v['n_repeats']:>3s}"
            )

    print("\nKnee verdicts (TPOT-reduction sign flip; seqs/rank ~= L_base/2,"
          " prefill share not removed):")
    for cell, pts in sorted(verdict_pts.items()):
        pts.sort()
        flip = None
        for (ar0, red0, _, s0), (ar1, red1, _, s1) in zip(pts, pts[1:]):
            if red0 <= 0 < red1:
                flip = (ar0, ar1, s0, s1)
        if flip:
            print(
                f"  {cell}: flip in ar ({flip[0]:.0f}, {flip[1]:.0f}] "
                f"= ~({flip[2]:.0f}, {flip[3]:.0f}] baseline seqs/rank"
            )
        else:
            all_pos = all(p[1] > 0 for p in pts)
            verdict = ("TPOT wins at every tested rate" if all_pos
                       else "no upward flip in grid")
            print(f"  {cell}: {verdict} (ar {pts[0][0]:.0f}-{pts[-1][0]:.0f}, "
                  f"~{pts[0][3]:.0f}-{pts[-1][3]:.0f} seqs/rank)")


if __name__ == "__main__":
    main()
