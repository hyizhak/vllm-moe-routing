"""Run summarize_throughput.py over every curated serving set it can find.

Discovers cells from the result-tree layout instead of taking a hand-written
list, so a newly curated set is picked up with no edit here:

    <root>/serving-*/<cell>/<model>-<p>-results/                  baseline
    <root>/serving-*/<cell>/<model>-<folder_prefix>-<C>-<m>-<p>-results/

For every (cell, LASER mode) pair that actually has arms on disk it recovers
the model, the parallelism label, C, and the full set of m values, reads the
dataset names out of the benchmark records themselves, and emits one markdown
summary per model x dataset x mode. Also writes an INDEX.md with the headline
delta for each so the whole corpus can be skimmed at once.

Two layout quirks are handled because both exist in full-results/:
  * a cell directory may be named "<model>-<dataset>" (most sets) or just
    "<model>" (serving-20260903-prefill-heavy) -- the dataset is read from the
    records either way, never parsed out of the directory name;
  * a closed-loop sweep carries arrival_rate == 0 in every record, which the
    plotter's arrival_rate > 0 filter drops entirely, so the x-axis falls back
    to max_concurrency / num_prompts for those.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import defaultdict

from utils.laser_common import LASER_MODE_CONFIG
from utils.laser_common import THROUGHPUT_MODEL_LASER_CM as MODEL_LASER_CM
from utils.laser_common import load_benchmark_records_from_dir

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUMMARIZER = os.path.join(SCRIPT_DIR, "summarize_throughput.py")

# folder_prefix -> mode name, aliases included. Longest prefix wins:
# "laser-comm-only" must beat "laser-comm", and "laser" must be tried last.
PREFIX_TO_MODE: list[tuple[str, str]] = sorted(
    (
        (prefix, mode)
        for mode, cfg in LASER_MODE_CONFIG.items()
        for prefix in [cfg["folder_prefix"], *(cfg.get("folder_prefix_aliases") or [])]
    ),
    key=lambda item: -len(item[0]),
)

X_AXIS_FALLBACKS = ["arrival_rate", "max_concurrency", "num_prompts"]

# The record's dataset tag is the HF path with separators flattened
# ("openai_gsm8k", "openai_openai_humaneval"), but every pre-existing figure
# and every PROVENANCE recipe in this repo names datasets by the short alias
# ("gsm8k", "humaneval"). Emitting the long form produced a SECOND set of
# figures alongside the existing ones -- same data, different stem -- so
# normalise to the short label. It stays a valid --dataset filter because
# filter_result_table matches by substring.
DATASET_LABEL_PREFIXES = ("openai_openai_", "openai_")


def short_dataset_label(dataset: str, all_datasets: list[str]) -> str:
    """Shortest unambiguous label for a dataset tag within one cell.

    Only shortens when the short form still identifies exactly one of the
    cell's datasets by substring -- otherwise "gsm8k" would also select
    "openai_gsm8k_8shot" and silently merge two workloads into one table.
    """
    candidate = dataset
    for prefix in DATASET_LABEL_PREFIXES:
        if candidate.startswith(prefix):
            candidate = candidate[len(prefix):]
            break
    if candidate == dataset:
        return dataset
    matches = [d for d in all_datasets if candidate in d]
    return candidate if matches == [dataset] else dataset


def parse_arm_dir(name: str) -> dict | None:
    """Recover (model, mode, c, m, p) from a *-results directory name."""
    if not name.endswith("-results"):
        return None
    stem = name[: -len("-results")]
    for model in sorted(MODEL_LASER_CM, key=len, reverse=True):
        if not stem.startswith(f"{model}-"):
            continue
        rest = stem[len(model) + 1 :]
        for prefix, mode in PREFIX_TO_MODE:
            match = re.match(rf"^{re.escape(prefix)}-(\d+)-(\d+)-(.+)$", rest)
            if match:
                return {"model": model, "mode": mode, "c": int(match.group(1)),
                        "m": int(match.group(2)), "p": match.group(3)}
        # Not a LASER arm: a baseline is "<model>-<p>" or "<model>-topk-<p>".
        kind = "topk" if rest.startswith("topk-") else "vanilla"
        p = rest[len("topk-") :] if kind == "topk" else rest
        return {"model": model, "mode": None, "kind": kind, "p": p}
    return None


def datasets_and_axis(arm_dir: str) -> tuple[list[str], str]:
    """Dataset tags present in an arm, and the x-axis its records support."""
    records = []
    for sub in [arm_dir] + [
        os.path.join(arm_dir, d)
        for d in sorted(os.listdir(arm_dir))
        if d.startswith("repeat-") and os.path.isdir(os.path.join(arm_dir, d))
    ]:
        try:
            records.extend(load_benchmark_records_from_dir(sub))
        except (FileNotFoundError, NotADirectoryError):
            continue
    if not records:
        return [], "arrival_rate"

    datasets = sorted({str(r.get("dataset")) for r in records if r.get("dataset")})
    axis = "arrival_rate"
    for candidate in X_AXIS_FALLBACKS:
        values = [r.get(candidate) for r in records]
        if any(v is not None and float(v) > 0 for v in values if v is not None):
            axis = candidate
            break
    return datasets, axis


def discover(root: str) -> list[dict]:
    """One job per (cell, model, dataset, mode) that has both arms on disk.

    Walks the whole tree rather than assuming a fixed depth or a "serving-*"
    name: a CELL is any directory holding "*-results" subdirectories. That
    covers every layout present under experiments/ --
      full-results/serving-*/<model>-<dataset>/          (the curated sets)
      full-results/serving-*/<variant>/<model>-<dataset>/ (clean-restart, probe)
      full-results/dp8-gsm8k/<dataset>/<mode>/           (older trees)
      new-results/<run>/<dataset>/<mode>/
    """
    jobs = []
    for cell_dir, subdirs, _ in os.walk(root):
        arms = {}
        for entry in sorted(subdirs):
            info = parse_arm_dir(entry)
            if info:
                arms[entry] = info
        if not arms:
            continue
        rel = os.path.relpath(cell_dir, root)
        set_name = rel.split(os.sep)[0] if rel != "." else os.path.basename(root)
        cell_name = rel

        baselines = {(i["model"], i["p"]): (name, i["kind"])
                     for name, i in arms.items() if i["mode"] is None}
        laser = defaultdict(list)
        for name, i in arms.items():
            if i["mode"] is not None:
                laser[(i["model"], i["p"], i["mode"], i["c"])].append((i["m"], name))
        if not laser:
            continue

        for (model, p, mode, c), ms in sorted(laser.items()):
            base = baselines.get((model, p))
            if base is None:
                print(f"[skip] {cell_name} {model} {mode}: no baseline arm "
                      f"for p={p}", file=sys.stderr)
                continue
            _, base_kind = base
            probe = os.path.join(cell_dir, sorted(ms)[0][1])
            datasets, axis = datasets_and_axis(probe)
            if not datasets:
                print(f"[skip] {cell_name} {model} {mode}: no parseable "
                      f"benchmark records", file=sys.stderr)
                continue
            for dataset in datasets:
                jobs.append({
                    "sole_dataset": len(datasets) == 1,
                    "dataset_tag": dataset,
                    "set": set_name, "cell": cell_name, "cell_dir": cell_dir,
                    "model": model, "p": p, "mode": mode, "c": c,
                    "m_values": [m for m, _ in sorted(ms)],
                    "dataset": short_dataset_label(dataset, datasets),
                    "baseline_kind": base_kind,
                    "x_axis": axis,
                })
    return jobs


def output_path(job: dict, outdir: str, strip_dataset: bool) -> str:
    """Where a job's markdown lands.

    `strip_dataset` drops the dataset tag from the filename, which is only
    unambiguous when the cell holds a single dataset -- otherwise two datasets
    would write to the same path, so the tag is kept regardless.
    """
    tag = LASER_MODE_CONFIG[job["mode"]]["filename_tag"]
    # Dataset tags carry '/' -> '_' already, but keep the filename safe anyway.
    safe_dataset = re.sub(r"[^A-Za-z0-9._-]", "_", job["dataset"])
    if strip_dataset and job.get("sole_dataset"):
        return os.path.join(outdir, f"{job['model']}_{job['p']}{tag}.md")
    return os.path.join(outdir, f"{job['model']}_{job['p']}_{safe_dataset}{tag}.md")


def run_job(job: dict, outdir: str, tolerance: float, dry_run: bool,
            strip_dataset: bool = False) -> str | None:
    outfile = output_path(job, outdir, strip_dataset)
    cmd = [
        sys.executable, SUMMARIZER,
        "--model", job["model"], "--p", job["p"],
        "--dataset", job["dataset"], "--mode", job["mode"],
        "--max-candidates", str(job["c"]),
        "--m-values", *[str(m) for m in job["m_values"]],
        "--baseline-kind", job["baseline_kind"],
        "--results-root", job["cell_dir"],
        "--outdir", outdir,
        "--outfile", outfile,
        "--x-axis", job["x_axis"],
        "--sweep-tput-tolerance", str(tolerance),
        "--title", f"{job['model']} / {job['dataset']} / {job['p']} / "
                   f"{job['mode']} ({job['set']})",
    ]
    if dry_run:
        print("  " + " ".join(cmd))
        return None
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()
        print(f"  FAILED: {tail[-1] if tail else 'unknown error'}", file=sys.stderr)
        return None
    return outfile


PLOTTER = os.path.join(SCRIPT_DIR, "plot_throughput.py")


def run_plot(job: dict, outdir: str, dry_run: bool) -> int:
    """Draw the figure set for one cell/mode with plot_throughput.py."""
    cmd = [
        sys.executable, PLOTTER,
        "--model", job["model"], "--p", job["p"],
        "--dataset", job["dataset"], "--mode", job["mode"],
        "--max-candidates", str(job["c"]),
        "--m-values", *[str(m) for m in job["m_values"]],
        "--baseline-kind", job["baseline_kind"],
        "--results-root", job["cell_dir"],
        "--outdir", outdir,
        "--x-axis", job["x_axis"],
        # n=1 is the norm in this corpus; ci95 would draw zero-width bands.
        "--error-stat", "none",
        "--metrics", "systems",
    ]
    if dry_run:
        print("  " + " ".join(cmd))
        return 0
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout).strip().splitlines()
        print(f"  PLOT FAILED: {tail[-1] if tail else 'unknown'}", file=sys.stderr)
        return 0
    return sum(1 for line in result.stdout.splitlines()
               if line.startswith(("Saved:", "Saved legend:")))


def render_pngs(root: str, dpi: int, dry_run: bool) -> tuple[int, int]:
    """Give every pdf under root a same-stem png companion if it lacks one.

    Pure format conversion, so it runs over EVERY figures directory found --
    including ones this script did not draw (writeup/, the top-level
    figures/ dump) -- and skips a pdf whose png is already newer.
    """
    made = skipped = 0
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if not name.endswith(".pdf"):
                continue
            pdf = os.path.join(dirpath, name)
            png = pdf[:-4] + ".png"
            if os.path.exists(png) and os.path.getmtime(png) >= os.path.getmtime(pdf):
                skipped += 1
                continue
            if dry_run:
                print(f"  pdftoppm -> {png}")
                made += 1
                continue
            out = subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", pdf, pdf[:-4]],
                capture_output=True, text=True,
            )
            if out.returncode == 0:
                made += 1
            else:
                print(f"  PNG FAILED {pdf}: {out.stderr.strip()}", file=sys.stderr)
    return made, skipped


def summary_stats(path: str) -> dict:
    """Parse the counts and the aggregate medians back out of a summary.

    Cheaper and less brittle than re-deriving them: the summary file is the
    single source of truth for what its own tables say.
    """
    stats = {"rungs": "?", "comparable": "?", "degenerate": "?", "counted": "?",
             "sweeps": "?", "d_tput": "n/a", "d_ach": "n/a", "d_tpot": "n/a"}
    in_aggregate = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("- rungs:"):
                m = re.search(r"(\d+) paired \| (\d+) comparable \| (\d+) "
                              r"degenerate \| (\d+) counted", line)
                if m:
                    stats.update(rungs=m.group(1), comparable=m.group(2),
                                 degenerate=m.group(3), counted=m.group(4))
            elif line.startswith("- clean sweeps"):
                m = re.search(r"(\d+)/(\d+)\s*$", line)
                if m:
                    stats["sweeps"] = f"{m.group(1)}/{m.group(2)}"
            elif line.startswith("### Aggregate"):
                in_aggregate = True
            elif in_aggregate and line.startswith("|"):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] == "tput":
                    stats["d_tput"] = cells[1]
                elif len(cells) >= 2 and cells[0] == "ach req/s":
                    stats["d_ach"] = cells[1]
                elif len(cells) >= 2 and cells[0] == "TPOT":
                    stats["d_tpot"] = cells[1]
            elif in_aggregate and line.startswith("<details"):
                break
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", default=os.path.join(SCRIPT_DIR, "full-results"),
        help="Directory holding the serving-* sets. Default: experiments/full-results.",
    )
    parser.add_argument(
        "--outdir", default=None,
        help="Where summaries go. Default: <set>/<cell>/summary next to the "
             "results, mirroring how figures are stored.",
    )
    parser.add_argument(
        "--modes", nargs="+", default=None,
        help="Restrict to these LASER modes (e.g. comm-only post-balance-only). "
             "Default: every mode found on disk.",
    )
    parser.add_argument("--sets", nargs="+", default=None,
                        help="Restrict to these serving-* set names.")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--sweep-tput-tolerance", type=float, default=0.0)
    parser.add_argument("--index", default=None,
                        help="Path for the INDEX.md roll-up. Default: <root>/INDEX.md")
    parser.add_argument(
        "--strip-dataset-tag", action="store_true",
        help="Leave the dataset out of the output filename when the cell holds "
             "only one dataset (a cell with several keeps it, or the files "
             "would collide). Keeps INDEX.md links correct, unlike renaming "
             "the files by hand afterwards.",
    )
    parser.add_argument(
        "--plots", action="store_true",
        help="Also run plot_throughput.py for every discovered cell, writing "
             "into <cell>/figures.",
    )
    parser.add_argument(
        "--no-summaries", action="store_true",
        help="Skip the markdown pass (useful with --plots or --png alone).",
    )
    parser.add_argument(
        "--png", action="store_true",
        help="Give every pdf under --root a same-stem png companion, including "
             "figure dirs this script did not draw. Skips up-to-date pngs.",
    )
    parser.add_argument("--png-dpi", type=int, default=150)
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the commands without running them.")
    args = parser.parse_args()

    jobs = discover(args.root)
    if args.modes:
        jobs = [j for j in jobs if j["mode"] in args.modes]
    if args.sets:
        jobs = [j for j in jobs if j["set"] in args.sets]
    if args.models:
        jobs = [j for j in jobs if j["model"] in args.models]
    if not jobs:
        print("No matching cells found.", file=sys.stderr)
        return 1

    print(f"{len(jobs)} cells discovered under {args.root}\n")
    written = []
    plotted = [0]
    for job in jobs:
        outdir = args.outdir or os.path.join(job["cell_dir"], "summary")
        os.makedirs(outdir, exist_ok=True)
        label = (f"{job['cell']} {job['model']} {job['dataset']} "
                 f"{job['mode']} C={job['c']} m={job['m_values']} "
                 f"x={job['x_axis']}")
        print(f"- {label}")
        if not args.no_summaries:
            path = run_job(job, outdir, args.sweep_tput_tolerance,
                           args.dry_run, args.strip_dataset_tag)
            if path:
                written.append((job, path))
        if args.plots:
            figdir = os.path.join(job["cell_dir"], "figures")
            os.makedirs(figdir, exist_ok=True)
            n = run_plot(job, figdir, args.dry_run)
            if n:
                print(f"    {n} figures -> {figdir}")
                plotted[0] += n

    if args.png:
        print("\nPNG pass...")
        made, skipped = render_pngs(args.root, args.png_dpi, args.dry_run)
        print(f"  {made} png written, {skipped} already up to date")

    if args.dry_run:
        return 0

    if args.plots:
        print(f"\n{plotted[0]} figures drawn")
    if args.no_summaries:
        return 0

    index_path = args.index or os.path.join(args.root, "INDEX.md")
    lines = [
        "# Serving A/B summaries",
        "",
        f"Generated by `summarize_all_throughput.py` over `{args.root}`; "
        f"{len(written)} summaries.",
        "",
        "Whole-duration metrics, `comparable()`-gated, `degenerate()` rungs "
        "excluded from aggregates. See each file for the per-rung tables.",
        "",
    ]
    by_set = defaultdict(list)
    for job, path in written:
        by_set[job["set"]].append((job, path))
    for set_name in sorted(by_set):
        lines += [f"## {set_name}", "",
                  "| model | dataset | parallelism | mode | median dTput% "
                  "| median dAch% | median dTPOT% | sweeps | paired | cmp "
                  "| degen | counted | file |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for job, path in sorted(
            by_set[set_name],
            key=lambda jp: (jp[0]["model"], jp[0]["dataset"], jp[0]["mode"]),
        ):
            rel = os.path.relpath(path, os.path.dirname(index_path))
            s = summary_stats(path)
            lines.append(
                f"| {job['model']} | {job['dataset']} | `{job['p']}` "
                f"| {job['mode']} | {s['d_tput']} | {s['d_ach']} | {s['d_tpot']} "
                f"| {s['sweeps']} | {s['rungs']} | {s['comparable']} "
                f"| {s['degenerate']} | {s['counted']} "
                f"| [md]({rel}) |"
            )
        lines.append("")
    with open(index_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"\nWrote {len(written)} summaries; index: {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
