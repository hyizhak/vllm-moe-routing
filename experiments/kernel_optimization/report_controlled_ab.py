"""Report a controlled-A/B cell: harness mean next to decode-only medians.

`summary.json`'s `mean_critical_*_ms` averages the single prefill step in with
every decode step. Prefill is an order of magnitude larger (3.3s vs 50ms at
bs256/max-tokens 256), so on a short run its variance alone dominates: a 66-step
cell once read -3.1% on the mean where the decode median said -14.6%, purely
because one prefill landed 55% slow. Decode medians on the critical rank are
what a routing change actually moves, and printing both makes a disagreement
between them visible instead of silent.

Usage:
  .venv/bin/python experiments/kernel_optimization/report_controlled_ab.py \
      experiments/full-results/<sweep-dir> [variant ...]
"""
import csv, json, statistics as st, sys, pathlib

argv = sys.argv[1:]
csv_out = None
if "--csv" in argv:
    i = argv.index("--csv")
    csv_out = pathlib.Path(argv[i + 1])
    del argv[i:i + 2]
root = pathlib.Path(argv[0])
variants = argv[1:] or ["comm-only", "comm-tail"]

def cell(d, which):
    out = {}
    s = json.loads((d / which / "summary.json").read_text())
    c = s["paired"]["critical_rank"]
    out["mean_moe"] = (c["a"]["mean_critical_moe_wall_ms"],
                       c["b"]["mean_critical_moe_wall_ms"])
    out["mean_step"] = (c["a"]["mean_critical_step_wall_ms"],
                        c["b"]["mean_critical_step_wall_ms"])
    for side in ("A", "B"):
        rows = list(csv.DictReader((d / which / f"{side}.steps.csv").open()))
        by_rank = {}
        for r in rows:
            by_rank.setdefault(r["rank"], []).append(r)
        crit = max(by_rank.values(),
                   key=lambda rs: st.mean(float(r["moe_wall_ms"]) for r in rs))
        dec = [r for r in crit if r["phase"] == "decode"]
        pre = [float(r["moe_wall_ms"]) for r in crit if r["phase"] == "prefill"]
        out[f"{side}_moe_med"] = st.median(float(r["moe_wall_ms"]) for r in dec)
        out[f"{side}_step_med"] = st.median(float(r["step_wall_ms"]) for r in dec)
        out[f"{side}_comm_med"] = st.median(float(r["comm_only_ms"]) for r in dec)
        out[f"{side}_prefill"] = pre[0] if pre else float("nan")
        out[f"{side}_n"] = len(dec)
        # Per-rank comm medians. Under DeepEP LL the dispatch/combine kernels
        # spin-wait for the peer, so a rank-work imbalance surfaces as the
        # FAST rank's comm time: the min-rank median is the traffic-ish
        # floor, the max-rank median includes the straggler wait. The
        # critical-rank comm above lands on either arbitrarily when the two
        # ranks' MoE walls are equal, which makes it direction-noisy.
        per_rank_comm = sorted(
            st.median(float(r["comm_only_ms"]) for r in rs
                      if r["phase"] == "decode")
            for rs in by_rank.values()
        )
        out[f"{side}_comm_lo"] = per_rank_comm[0]
        out[f"{side}_comm_hi"] = per_rank_comm[-1]
    return out

def pct(a, b):
    return (b - a) / a * 100

def cell_dir(v):
    """The cell directory for variant `v`, whatever campaign tree this is.

    Cell names carry their provenance -- deepseek-gsm8k-bs256-m22-comm-tail --
    so globbing for the variant suffix lets one report serve the gsm8k and
    HumanEval trees, and lets the CSV say which dataset each row was measured
    on instead of leaving that to a write-up's prose.
    """
    # Require the paired analysis: a campaign tree also holds side runs named
    # after the same variant (certify-comm-only and friends) that never went
    # through the A/B stages.
    matches = sorted(p for p in root.glob(f"*-{v}")
                     if (p / "analysis" / "summary.json").exists())
    return matches[0] if matches else None

hdr = (f"{'variant':11}{'dir':5}{'n':5}{'prefill A/B ms':18}"
       f"{'MoE med A->B ms':20}{'dMoE':8}{'dStep':8}{'dComm':8}")
print("\n" + hdr)
print("-" * len(hdr))
summary = {}
csv_rows = []
for v in variants:
    d = cell_dir(v)
    if d is None:
        print(f"{v:11} (missing)")
        continue
    model, dataset = d.name.split("-")[:2]
    for which, lbl in (("analysis", "fwd"), ("analysis_reversed", "rev")):
        c = cell(d, which)
        dm = pct(c["A_moe_med"], c["B_moe_med"])
        ds = pct(c["A_step_med"], c["B_step_med"])
        dc = pct(c["A_comm_med"], c["B_comm_med"])
        summary.setdefault(v, []).append((dm, ds, dc))
        csv_rows.append({
            "model": model, "dataset": dataset,
            "variant": v, "direction": lbl, "decode_steps": c["A_n"],
            "moe_med_base_ms": round(c["A_moe_med"], 3),
            "moe_med_laser_ms": round(c["B_moe_med"], 3),
            "step_med_base_ms": round(c["A_step_med"], 3),
            "step_med_laser_ms": round(c["B_step_med"], 3),
            "comm_med_base_ms": round(c["A_comm_med"], 3),
            "comm_med_laser_ms": round(c["B_comm_med"], 3),
            "comm_lo_base_ms": round(c["A_comm_lo"], 3),
            "comm_lo_laser_ms": round(c["B_comm_lo"], 3),
            "comm_hi_base_ms": round(c["A_comm_hi"], 3),
            "comm_hi_laser_ms": round(c["B_comm_hi"], 3),
            "moe_delta_pct": round(dm, 2),
            "step_delta_pct": round(ds, 2),
            "comm_delta_pct": round(dc, 2),
            "comm_lo_delta_pct": round(pct(c["A_comm_lo"], c["B_comm_lo"]), 2),
            "comm_hi_delta_pct": round(pct(c["A_comm_hi"], c["B_comm_hi"]), 2),
        })
        print(f"{v:11}{lbl:5}{c['A_n']:<5}"
              f"{c['A_prefill']:.0f}/{c['B_prefill']:.0f}".ljust(11)
              + " " * 7
              + f"{c['A_moe_med']:.2f} -> {c['B_moe_med']:.2f}".ljust(20)
              + f"{dm:<+8.1f}{ds:<+8.1f}{dc:<+8.1f}")
        print(f"{'':16}comm per-rank med lo/hi: "
              f"A {c['A_comm_lo']:.2f}/{c['A_comm_hi']:.2f} -> "
              f"B {c['B_comm_lo']:.2f}/{c['B_comm_hi']:.2f}  "
              f"(lo {pct(c['A_comm_lo'], c['B_comm_lo']):+.1f}%, "
              f"hi {pct(c['A_comm_hi'], c['B_comm_hi']):+.1f}%)")
        print(f"{'':16}harness mean (incl. prefill): MoE "
              f"{c['mean_moe'][0]:.2f} -> {c['mean_moe'][1]:.2f} "
              f"({pct(*c['mean_moe']):+.1f}%)   step "
              f"{c['mean_step'][0]:.2f} -> {c['mean_step'][1]:.2f} "
              f"({pct(*c['mean_step']):+.1f}%)")
print()
for v, rows in summary.items():
    print(f"{v:11} decode-median mean over directions: "
          f"MoE {st.mean(r[0] for r in rows):+.1f}%  "
          f"step {st.mean(r[1] for r in rows):+.1f}%  "
          f"comm {st.mean(r[2] for r in rows):+.1f}%")

if csv_out and csv_rows:
    # Both directions per variant, so a report can quote the mean and a reader
    # can still see fwd/rev separately.
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nwrote {csv_out}")
