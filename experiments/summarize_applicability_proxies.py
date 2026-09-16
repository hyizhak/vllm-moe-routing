#!/usr/bin/env python3
"""E2 (experiment_plan.md): assemble the applicability proxy table and
back-test the decision rules' sign predictions against every completed
controlled cell.

One row per measured A/B cell, drawn from:

1. Blackwell DeepEP-HT comm-only controlled profiling
   (writeup/profiling/breakdown_segments.csv + assignment_rf.csv, and
   sweep_delta_wall.csv for the batch-grid cells without a breakdown row).
2. Blackwell DeepEP-HT pb-only EP2 profiling
   (full-results/profiling-ht-pb-ep2-cf1p0/*/analysis*/paired.json).
3. H200 2x4 DeepEP-LL dp8 load-vs-comm mechanism cells
   (writeup/load_vs_comm/mechanism_deltas.csv).
4. Any additional run_profiling.py root passed via --extra-root (e.g. the E1
   crossover grid), read through the same paired.json reader as (2).

Back-tested rules (predeclared, see experiment_plan.md E2):
  comm arm: predict WIN iff load_level >= 128 seqs/rank (R2) AND exposed comm
            share >= 0.15 (R4; borrowed shares count, flagged).
  load arm: predict WIN iff load_level >= 128 AND the deployment has real
            rank imbalance (EP2 cells: no; H200 dp8 cells: yes — assumption
            recorded in the `imbalance_prior` column).
Actual WIN = mean d_wall < -0.5 ms; LOSS = > +0.5 ms; |d| <= 0.5 ms is FLAT
and excluded from the agreement score (reported separately).

Output: writeup/applicability/proxy_table.csv + a per-family agreement
summary on stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
PROFILING_DIR = EXPERIMENTS_DIR / "writeup" / "profiling"
LOADCOMM_CSV = EXPERIMENTS_DIR / "writeup" / "load_vs_comm" / "mechanism_deltas.csv"
PB_EP2_ROOT = EXPERIMENTS_DIR / "full-results" / "profiling-ht-pb-ep2-cf1p0"
OUT_CSV = EXPERIMENTS_DIR / "writeup" / "applicability" / "proxy_table.csv"

WIN_MS = -0.5
LOSS_MS = 0.5
COMM_SHARE_MIN = 0.15
LOAD_LEVEL_MIN = 128

FIELDS = [
    "source", "family", "hardware", "backend", "model", "dataset",
    "load_level", "m", "comm_share_base", "comm_share_borrowed",
    "rf_base", "rf_laser", "d_rf", "routing_overhead_ms", "imbalance_prior",
    "d_wall_ms", "d_wall_pct", "gates_ok", "predicted", "actual", "agree",
    "note",
]

# Documented anomalies (see the source reports); the summary prints agreement
# both with and without them.
KNOWN_ARTIFACTS = {
    # load_vs_comm_report.md: deepseek light-load "wins" are reduced
    # idle/cadence, explicitly not mechanism evidence.
    ("h200-load-vs-comm", "deepseek", 64): "cadence-artifact-per-report",
    # pb-ht-profiling 2026-08-19: mixtral-humaneval is the lone pb-EP2
    # exception (-1..-3.3 ms), unexplained by rank skew.
    ("pb-ep2-ht", "mixtral", 256, "humaneval"): "known-pb-ep2-exception",
}


def artifact_note(row: dict) -> str:
    if (row["source"], row["model"], row["load_level"]) in KNOWN_ARTIFACTS:
        return KNOWN_ARTIFACTS[(row["source"], row["model"], row["load_level"])]
    key = (row["source"], row["model"], row["load_level"], row["dataset"])
    return KNOWN_ARTIFACTS.get(key, "")


def _f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_csv_rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------- source 1 --
def blackwell_comm_rows() -> list[dict]:
    segs = read_csv_rows(PROFILING_DIR / "breakdown_segments.csv")
    rf = read_csv_rows(PROFILING_DIR / "assignment_rf.csv")
    sweep = read_csv_rows(PROFILING_DIR / "sweep_delta_wall.csv")

    rf_by_key: dict[tuple, list[dict]] = {}
    for row in rf:
        rf_by_key.setdefault(
            (row["model"], row["dataset"], row["seqs_per_rank"], row["m"]), []
        ).append(row)

    # (model, dataset, bs, m) -> {router -> [rows over directions]}
    cells: dict[tuple, dict[str, list[dict]]] = {}
    for row in segs:
        key = (row["model"], row["dataset"], row["seqs_per_rank"], row["m"])
        cells.setdefault(key, {}).setdefault(row["router"], []).append(row)

    out = []
    comm_share_lookup: dict[tuple, float] = {}
    for key, routers in sorted(cells.items()):
        base = routers.get("Baseline", [])
        laser = routers.get("LASER", [])
        if not base or not laser:
            continue
        wall_b = statistics.mean(_f(r["wall_ms"]) for r in base)
        comm_share = statistics.mean(
            _f(r["comm_only_ms"]) / _f(r["wall_ms"]) for r in base
        )
        d_wall = statistics.mean(_f(r["wall_ms"]) for r in laser) - wall_b
        overhead = statistics.mean(
            _f(r["other_moe_excl_ms"]) for r in laser
        ) - statistics.mean(_f(r["other_moe_excl_ms"]) for r in base)
        rf_rows = rf_by_key.get(key, [])
        rf_b = statistics.mean(_f(r["rf_baseline_p50"]) for r in rf_rows) if rf_rows else None
        rf_l = statistics.mean(_f(r["rf_laser_p50"]) for r in rf_rows) if rf_rows else None
        model, dataset, bs, m = key
        comm_share_lookup[(model, dataset, int(bs))] = comm_share
        out.append({
            "source": "blackwell-profiling", "family": "comm",
            "hardware": "blackwell-2gpu", "backend": "deepep-ht",
            "model": model, "dataset": dataset, "load_level": int(bs), "m": m,
            "comm_share_base": round(comm_share, 4), "comm_share_borrowed": False,
            "rf_base": rf_b, "rf_laser": rf_l,
            "d_rf": round(rf_b - rf_l, 4) if rf_b is not None and rf_l is not None else None,
            "routing_overhead_ms": round(overhead, 3), "imbalance_prior": "low-ep2",
            "d_wall_ms": round(d_wall, 3),
            "d_wall_pct": round(100 * d_wall / wall_b, 2),
            "gates_ok": True,
        })

    seen = {(r["model"], r["dataset"], r["load_level"], r["m"]) for r in out}
    for row in sweep:
        key = (row["model"], row["dataset"], int(row["seqs_per_rank"]), row["m"])
        if key in seen:
            continue
        if row.get("valid_fwd") not in ("True", "true", "1"):
            continue
        deltas = [_f(row["dwall_fwd_ms"])]
        if row.get("valid_rev") in ("True", "true", "1") and _f(row.get("dwall_rev_ms")) is not None:
            deltas.append(_f(row["dwall_rev_ms"]))
        d_wall = statistics.mean(deltas)
        model, dataset, bs, m = key
        borrowed = min(
            (k for k in comm_share_lookup if k[0] == model and k[1] == dataset),
            key=lambda k: abs(k[2] - bs), default=None,
        )
        out.append({
            "source": "blackwell-batchgrid", "family": "comm",
            "hardware": "blackwell-2gpu", "backend": "deepep-ht",
            "model": model, "dataset": dataset, "load_level": bs, "m": m,
            "comm_share_base": round(comm_share_lookup[borrowed], 4) if borrowed else None,
            "comm_share_borrowed": bool(borrowed),
            "rf_base": None, "rf_laser": None, "d_rf": None,
            "routing_overhead_ms": None, "imbalance_prior": "low-ep2",
            "d_wall_ms": round(d_wall, 3),
            "d_wall_pct": round(100 * d_wall / _f(row["baseline_wall_ms"]), 2)
            if _f(row.get("baseline_wall_ms")) else None,
            "gates_ok": True,
        })
    return out


def deepseek_batchgrid_rows(existing: list[dict]) -> list[dict]:
    """deepseek's dedicated batch grid (tuned-20260820 campaign, m=22).

    reduction_ms is baseline - laser, so d_wall = -reduction_ms.
    """
    path = EXPERIMENTS_DIR / "full-results" / "profiling-tuned-20260820" / "deepseek_delta_vs_batch.csv"
    if not path.exists():
        return []
    seen = {(r["model"], r["dataset"], r["load_level"])
            for r in existing if r["source"] == "blackwell-profiling"}
    share_lookup = {
        (r["model"], r["dataset"], r["load_level"]): r["comm_share_base"]
        for r in existing if r["source"] == "blackwell-profiling"
    }
    by_cell: dict[tuple, list[dict]] = {}
    for row in read_csv_rows(path):
        if row.get("valid") not in ("True", "true", "1"):
            continue
        by_cell.setdefault((row["dataset"], int(row["seqs_per_rank"])), []).append(row)
    out = []
    for (dataset, bs), rows in sorted(by_cell.items()):
        if ("deepseek", dataset, bs) in seen:
            continue
        d_wall = statistics.mean(-_f(r["reduction_ms"]) for r in rows)
        base_wall = statistics.mean(_f(r["baseline_wall_ms"]) for r in rows)
        borrowed = min(
            (k for k in share_lookup if k[0] == "deepseek" and k[1] == dataset),
            key=lambda k: abs(k[2] - bs), default=None,
        )
        out.append({
            "source": "blackwell-batchgrid", "family": "comm",
            "hardware": "blackwell-2gpu", "backend": "deepep-ht",
            "model": "deepseek", "dataset": dataset, "load_level": bs, "m": "22",
            "comm_share_base": share_lookup.get(borrowed), "comm_share_borrowed": True,
            "rf_base": None, "rf_laser": None, "d_rf": None,
            "routing_overhead_ms": None, "imbalance_prior": "low-ep2",
            "d_wall_ms": round(d_wall, 3),
            "d_wall_pct": round(100 * d_wall / base_wall, 2),
            "gates_ok": True,
        })
    return out


# ---------------------------------------------------------------- source 2 --
def _paired_delta(paired_path: Path) -> tuple[float, float, bool] | None:
    """(d_wall_laser_minus_base_ms, base_wall_ms, gates_ok) from paired.json."""
    try:
        blob = json.loads(paired_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    crit = blob.get("critical_rank") or {}
    a, b = crit.get("a") or {}, crit.get("b") or {}
    wall_a, wall_b = _f(a.get("mean_critical_step_wall_ms")), _f(b.get("mean_critical_step_wall_ms"))
    if wall_a is None or wall_b is None:
        return None
    # Orient by which report is the baseline replay (A/B can be swapped in
    # the reversed-direction analysis).
    a_report = str((blob.get("a") or {}).get("report", ""))
    a_is_base = "replay_base" in a_report or "replay-base" in a_report
    d = (wall_b - wall_a) if a_is_base else (wall_a - wall_b)
    base_wall = wall_a if a_is_base else wall_b
    laser_wall = wall_b if a_is_base else wall_a
    gates = blob.get("gates") or {}
    gates_ok = all(g.get("pass") is not False for g in gates.values() if isinstance(g, dict))
    return d, base_wall, laser_wall, gates_ok


# Fwd/rev replays measure the SAME baseline config in separate engine boots;
# a large drift between their baseline walls is a transient-server-state
# contamination (the documented qwen/mixtral bad-window failure) that the
# structural gates cannot see. Cells above this are excluded from scoring.
BASELINE_DRIFT_MAX = 0.10


def paired_root_rows(root: Path, source: str, family: str, backend: str,
                     imbalance_prior: str) -> list[dict]:
    """Rows from a run_profiling/controlled-ab result root.

    Handles both layouts: <cell>/analysis[_reversed]/paired.json (pb-ep2
    root) and <root>/laser-*/<cell>/analysis*/<node>/paired.json (E1 grid).
    """
    out = []
    for cell in sorted(root.glob("**/analysis*/")):
        # Both layouts, and in the multi-node layout the top-level
        # paired.json is an index without critical_rank — _paired_delta
        # returns None for it and the per-node files carry the data.
        paired_files = sorted(cell.glob("paired.json")) + sorted(cell.glob("*/paired.json"))
        if not paired_files:
            continue
        cell_dir = cell.parent
        name = cell_dir.name  # e.g. deepseek-gsm8k-bs256-m22 / qwen-gsm8k-...-bpr32-m22
        parts = name.split("-")
        model = parts[0]
        dataset = parts[1] if len(parts) > 1 else "?"
        bs = next((p[3:] for p in parts if p.startswith("bpr")),
                  next((p[2:] for p in parts if p.startswith("bs")), None))
        m = next((p[1:] for p in parts if p.startswith("m") and p[1:].isdigit()), None)
        deltas, base_walls, laser_walls, gates_flags = [], [], [], []
        for pf in paired_files:
            got = _paired_delta(pf)
            if got:
                deltas.append(got[0]); base_walls.append(got[1])
                laser_walls.append(got[2]); gates_flags.append(got[3])
        if not deltas:
            continue
        key = (model, dataset, bs, m, cell_dir)
        out.append({
            "_dedupe": key[:4],
            "_base_wall": statistics.mean(base_walls),
            "_laser_wall": statistics.mean(laser_walls),
            "source": source, "family": family,
            "hardware": "blackwell-2gpu", "backend": backend,
            "model": model, "dataset": dataset,
            "load_level": int(bs) if bs and bs.isdigit() else None, "m": m,
            "comm_share_base": None, "comm_share_borrowed": False,
            "rf_base": None, "rf_laser": None, "d_rf": None,
            "routing_overhead_ms": None, "imbalance_prior": imbalance_prior,
            "d_wall_ms": round(statistics.mean(deltas), 3),
            "d_wall_pct": round(100 * statistics.mean(deltas) / statistics.mean(base_walls), 2),
            "gates_ok": all(gates_flags),
        })
    # Merge the analysis/analysis_reversed pair of the same cell dir, and
    # apply the baseline-drift health gate across the two directions.
    merged: dict[tuple, dict] = {}
    for row in out:
        k = row.pop("_dedupe")
        if k in merged:
            prev = merged[k]
            drifts = {}
            for side in ("_base_wall", "_laser_wall"):
                walls = (prev.pop(side), row.pop(side))
                drifts[side] = abs(walls[0] - walls[1]) / min(walls)
            prev["d_wall_ms"] = round((prev["d_wall_ms"] + row["d_wall_ms"]) / 2, 3)
            prev["d_wall_pct"] = round((prev["d_wall_pct"] + row["d_wall_pct"]) / 2, 2)
            prev["gates_ok"] = prev["gates_ok"] and row["gates_ok"]
            worst = max(drifts, key=drifts.get)
            if drifts[worst] > BASELINE_DRIFT_MAX:
                prev["gates_ok"] = False
                side_name = "baseline" if worst == "_base_wall" else "laser"
                prev["note"] = f"{side_name}-drift-{drifts[worst]:.0%}-rerun-needed"
        else:
            merged[k] = row
    for row in merged.values():
        row.pop("_base_wall", None)
        row.pop("_laser_wall", None)
    return list(merged.values())


# ---------------------------------------------------------------- source 3 --
def h200_rows() -> list[dict]:
    out = []
    for row in read_csv_rows(LOADCOMM_CSV):
        base_wall, base_comm = _f(row["base_wall_ms"]), _f(row["base_comm_ms"])
        deltas = [d for d in (_f(row["d_wall_ms"]), _f(row.get("d_wall_rev_ms"))) if d is not None]
        d_wall = statistics.mean(deltas)
        out.append({
            "source": "h200-load-vs-comm", "family": row["arm"],
            "hardware": "h200-2x4-dp8", "backend": "deepep-ll",
            "model": row["model"], "dataset": row["dataset"],
            "load_level": int(row["prompts_per_rank"]), "m": None,
            "comm_share_base": round(base_comm / base_wall, 4),
            "comm_share_borrowed": False,
            "rf_base": None, "rf_laser": None, "d_rf": None,
            "routing_overhead_ms": _f(row.get("d_other_moe_ms")),
            "imbalance_prior": "high-dp8" if row["arm"] == "load" else "n/a",
            "d_wall_ms": round(d_wall, 3),
            "d_wall_pct": round(100 * d_wall / base_wall, 2),
            "gates_ok": True,
        })
    return out


# ----------------------------------------------------------------- scoring --
def predict(row: dict) -> str:
    load_ok = (row["load_level"] or 0) >= LOAD_LEVEL_MIN
    if row["family"] == "comm":
        share = row["comm_share_base"]
        share_ok = share is not None and share >= COMM_SHARE_MIN
        return "win" if (load_ok and share_ok) else "loss"
    # load / pb family
    imbalance_ok = str(row["imbalance_prior"]).startswith("high")
    return "win" if (load_ok and imbalance_ok) else "loss"


def actual(row: dict) -> str:
    d = row["d_wall_ms"]
    if d <= WIN_MS:
        return "win"
    if d >= LOSS_MS:
        return "loss"
    return "flat"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extra-root", action="append", default=[], metavar="NAME=PATH:FAMILY",
        help=(
            "Extra run_profiling result root to ingest through the paired.json "
            "reader, e.g. crossover=full-results/profiling-crossover:comm"
        ),
    )
    parser.add_argument("--out", type=Path, default=OUT_CSV)
    args = parser.parse_args()

    rows: list[dict] = []
    rows += blackwell_comm_rows()
    rows += deepseek_batchgrid_rows(rows)
    rows += paired_root_rows(
        PB_EP2_ROOT, "pb-ep2-ht", "load", "deepep-ht", "low-ep2 (1.03-1.15)"
    )
    rows += h200_rows()
    for spec in args.extra_root:
        name, rest = spec.split("=", 1)
        path, family = rest.rsplit(":", 1)
        rows += paired_root_rows(
            EXPERIMENTS_DIR / path, name, family, "deepep-ht", "low-ep2"
        )

    # Rows from paired-json roots carry no comm-share measurement; borrow the
    # nearest-batch share measured for the same model+dataset on the same
    # box (flagged), so R4 is applied rather than silently failed.
    share_lookup = {
        (r["model"], r["dataset"], r["load_level"]): r["comm_share_base"]
        for r in rows
        if r["source"] == "blackwell-profiling" and r["comm_share_base"] is not None
    }
    for row in rows:
        if row["family"] == "comm" and row["comm_share_base"] is None:
            nearest = min(
                (k for k in share_lookup
                 if k[0] == row["model"] and k[1] == row["dataset"]),
                key=lambda k: abs(k[2] - (row["load_level"] or 0)),
                default=None,
            )
            if nearest is not None:
                row["comm_share_base"] = share_lookup[nearest]
                row["comm_share_borrowed"] = True

    for row in rows:
        row["predicted"] = predict(row)
        row["actual"] = actual(row)
        row["agree"] = (row["predicted"] == row["actual"]) if row["actual"] != "flat" else ""
        row["note"] = row.get("note") or artifact_note(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["family"], r["source"], r["model"],
                                               r["dataset"], r["load_level"] or 0)):
            writer.writerow({k: row.get(k) for k in FIELDS})
    print(f"wrote {len(rows)} rows -> {args.out}")

    for family in sorted({r["family"] for r in rows}):
        fam = [r for r in rows if r["family"] == family]
        unhealthy = [r for r in fam if not r["gates_ok"]]
        for r in unhealthy:
            print(f"    UNHEALTHY (excluded) {r['source']}/{r['model']}-"
                  f"{r['dataset']}@{r['load_level']}: {r['note']}")
        healthy = [r for r in fam if r["gates_ok"]]
        scored = [r for r in healthy if r["actual"] != "flat"]
        agree = sum(1 for r in scored if r["agree"])
        flats = len(healthy) - len(scored)
        pct = 100 * agree / len(scored) if scored else float("nan")
        clean = [r for r in scored if not r["note"]]
        agree_clean = sum(1 for r in clean if r["agree"])
        pct_clean = 100 * agree_clean / len(clean) if clean else float("nan")
        print(
            f"family={family:5s} cells={len(fam):3d} scored={len(scored):3d} "
            f"flat={flats:2d} agreement={agree}/{len(scored)} ({pct:.0f}%); "
            f"excl. documented artifacts {agree_clean}/{len(clean)} ({pct_clean:.0f}%)"
        )
        for r in scored:
            if not r["agree"]:
                print(
                    f"    MISS {r['source']}/{r['model']}-{r['dataset']}"
                    f"@{r['load_level']}: predicted {r['predicted']}, "
                    f"measured {r['actual']} (d_wall {r['d_wall_ms']} ms, "
                    f"comm_share {r['comm_share_base']})"
                )


if __name__ == "__main__":
    main()
