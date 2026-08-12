"""Plot the Nsight Systems MoE GPU-time breakdown.

Consumes ``.nsys-rep`` or exported ``.sqlite`` profiles (see
analyze_time_breakdown.py) and renders paper-style horizontal stacked bars:
one bar per run and step class (decode/prefill), with dispatch, combine,
expert compute, and the non-MoE remainder.  The dispatch+combine share of the
projected model-forward GPU span is annotated at each bar end.

Examples:
    # one or more runs, labelled
    python plot_time_breakdown.py \
        --report "DeepSeek comm-only=results/deepseek_comm.nsys-rep"

    # discover profiles in a result directory
    python plot_time_breakdown.py --report-dir results
"""

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import seaborn as sns
from analyze_time_breakdown import collect_step_classes, load_rows
from utils.plot_style import (
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    MEDIUM_RCPARAMS,
    create_legend_canvas,
    save_legend_pdf,
    set_plot_style,
)

PLOT_DIR = "plots"

# Segment order and colors (stacked left to right). The two communication
# phases share a blue family (combine additionally hatched); expert compute
# is warm; the non-MoE remainder is a deliberately neutral fold. CVD
# separation of the chromatic slots validated (dataviz six checks).
PHASE_SPECS = [
    {
        "key": "dispatch",
        "label": "Dispatch (all-to-all)",
        "color": "#0072B2",
        "hatch": None,
    },
    {
        "key": "combine",
        "label": "Combine (all-to-all)",
        "color": "#56B4E9",
        "hatch": "//",
    },
    {"key": "compute", "label": "Expert compute", "color": "#E69F00", "hatch": None},
    {"key": "other", "label": "Non-MoE", "color": "#999999", "hatch": None},
]

CLASS_LABELS = {"decode": "Decode", "prefill": "Prefill"}


def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=MEDIUM_RCPARAMS)


def parse_report_arg(item: str) -> tuple[str, str]:
    """ "LABEL=report" -> (LABEL, report); infer a label for bare paths."""
    label, sep, report = item.partition("=")
    if sep:
        return label, report
    return report_label(item), item


def report_label(report: str) -> str:
    name = os.path.basename(report)
    name = re.sub(r"\.(nsys-rep|sqlite)$", "", name)
    return name


def discover_reports(report_dir: str) -> list[tuple[str, str]]:
    """Prefer existing SQLite exports and avoid loading both file formats."""
    by_stem = {}
    for path in sorted(glob.glob(os.path.join(report_dir, "*.nsys-rep"))):
        by_stem[re.sub(r"\.nsys-rep$", "", path)] = path
    for path in sorted(glob.glob(os.path.join(report_dir, "*.sqlite"))):
        by_stem[re.sub(r"\.sqlite$", "", path)] = path
    return [(report_label(path), path) for path in by_stem.values()]


# Bucket widths (tokens) for batch-matched standardization.
MATCH_BUCKET_WIDTH = {"decode": 64, "prefill": 1024}
MATCH_MIN_STEPS = 3


def pool_run_entries(
    report: str,
    decode_token_threshold: int,
    skip_first_steps: int = 0,
    nsys_bin: str = "nsys",
) -> dict[str, list]:
    """Matched projected steps per class, pooled across worker processes."""
    per_rank = load_rows(report, nsys_bin)
    pooled: dict[str, list] = {"decode": [], "prefill": []}
    for rows in per_rank.values():
        classes = collect_step_classes(rows, decode_token_threshold, skip_first_steps)
        for name in pooled:
            pooled[name].extend(classes[name])
    return pooled


def _bucketize(entries, cls: str):
    buckets = {}
    width = MATCH_BUCKET_WIDTH[cls]
    for e in entries:
        buckets.setdefault(e["num_tokens"] // width, []).append(e)
    return buckets


def common_bucket_weights(all_runs_entries: list[list], cls: str) -> dict:
    """Pooled token-share weights over buckets every run populates.

    Restricting to shared buckets and weighting them identically for every
    run removes the batch-size composition confounder (different chunking
    or decode concurrency between runs)."""
    per_run_buckets = [_bucketize(entries, cls) for entries in all_runs_entries]
    shared = set(per_run_buckets[0])
    for buckets in per_run_buckets[1:]:
        shared &= set(buckets)
    shared = {
        b
        for b in shared
        if all(len(buckets[b]) >= MATCH_MIN_STEPS for buckets in per_run_buckets)
    }
    weights = {
        b: sum(sum(e["num_tokens"] for e in buckets[b]) for buckets in per_run_buckets)
        for b in shared
    }
    total = sum(weights.values())
    return {b: w / total for b, w in weights.items()} if total else {}


def stats_from_entries(
    entries, normalize: str, cls: str, weights: dict | None = None
) -> dict | None:
    """Phase times per class for one run.

    normalize="step": mean ms per step (comparable across runs only at
    matched batch sizes). "tokens": ms per 1k processed tokens (robust to
    chunking, but not to decode-concurrency differences). "matched": ms per
    1k tokens standardized over the common bucket weights — fair for both
    prefill and decode across runs with different generation streams."""
    if not entries:
        return None

    def bucket_cost(bucket_entries):
        toks = sum(e["num_tokens"] for e in bucket_entries)
        total = sum(e["total"] for e in bucket_entries) / toks * 1000.0
        phases = {
            p["key"]: sum(e["phases"][p["key"]] for e in bucket_entries) / toks * 1000.0
            for p in PHASE_SPECS
            if p["key"] != "other"
        }
        return total, phases

    if normalize == "matched":
        if not weights:
            return None
        buckets = _bucketize(entries, cls)
        total = 0.0
        phases = {p["key"]: 0.0 for p in PHASE_SPECS if p["key"] != "other"}
        for b, w in weights.items():
            b_total, b_phases = bucket_cost(buckets[b])
            total += w * b_total
            for key, value in b_phases.items():
                phases[key] += w * value
        covered = sum(len(buckets[b]) for b in weights)
        steps = f"{covered}/{len(entries)}"
    else:
        if normalize == "tokens":
            denom = sum(e["num_tokens"] for e in entries) / 1000.0
        else:
            denom = len(entries)
        total = sum(e["total"] for e in entries) / denom
        phases = {
            p["key"]: sum(e["phases"][p["key"]] for e in entries) / denom
            for p in PHASE_SPECS
            if p["key"] != "other"
        }
        steps = str(len(entries))

    phases["other"] = max(total - sum(phases.values()), 0.0)
    comm = phases["dispatch"] + phases["combine"]
    return {
        "steps": steps,
        "total_ms": total,
        "phases": phases,
        "comm_share": comm / total if total else 0.0,
    }


def plot_breakdown(runs, classes, outdir, name, normalize="step"):
    bars = []  # (bar label, stats)
    for label, stats_by_class in runs:
        for cls in classes:
            if cls in stats_by_class:
                bar_label = (
                    f"{label}\n{CLASS_LABELS[cls]}"
                    if len(runs) > 1
                    else CLASS_LABELS[cls]
                )
                bars.append((bar_label, stats_by_class[cls]))
    if not bars:
        raise SystemExit("No matched steps found in the given timing logs.")

    _set_plot_style()
    height = max(1.1 * len(bars) + 1.0, 2.6)
    fig, ax = plt.subplots(1, 1, figsize=(8, height), layout="tight")

    y_positions = range(len(bars) - 1, -1, -1)
    max_total = max(stats["total_ms"] for _, stats in bars)
    for y, (bar_label, stats) in zip(y_positions, bars):
        left = 0.0
        for spec in PHASE_SPECS:
            width = stats["phases"][spec["key"]]
            ax.barh(
                y,
                width,
                left=left,
                height=0.62,
                color=spec["color"],
                hatch=spec["hatch"],
                edgecolor="white",
                linewidth=1.0,
            )
            # Direct-label segments that are wide enough to hold text.
            if width > 0.09 * max_total:
                ax.text(
                    left + width / 2,
                    y,
                    f"{width:.1f}",
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if spec["key"] == "dispatch" else "black",
                )
            left += width
        ax.text(
            left + 0.015 * max_total,
            y,
            f"comm {stats['comm_share']:.0%}",
            ha="left",
            va="center",
            fontsize=14,
            color="dimgray",
        )

    ax.set_yticks(list(y_positions))
    ax.set_yticklabels([label for label, _ in bars])
    xlabels = {
        "step": "Mean time per step (ms)",
        "tokens": "Time per 1k tokens (ms)",
        "matched": "Time per 1k tokens (ms)\n(batch-size matched)",
    }
    ax.set_xlabel(xlabels[normalize])
    ax.set_xlim(0, max_total * 1.22)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)

    os.makedirs(outdir, exist_ok=True)
    pdf_path = os.path.join(outdir, f"{name}.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}")

    legend_fig, legend_ax = create_legend_canvas(plt)
    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=spec["color"],
            hatch=spec["hatch"],
            edgecolor="white",
            linewidth=1.0,
        )
        for spec in PHASE_SPECS
    ]
    legend_ax.legend(
        handles,
        [spec["label"] for spec in PHASE_SPECS],
        loc="center",
        ncol=len(PHASE_SPECS),
        columnspacing=LEGEND_COLUMNSPACING,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
    )
    legend_path = os.path.join(outdir, f"{name}_legend.pdf")
    save_legend_pdf(plt, legend_path)
    plt.close(legend_fig)
    print(f"Saved legend: {legend_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--report",
        action="append",
        default=[],
        metavar="[LABEL=]REPORT",
        help="Nsight .nsys-rep/.sqlite input (repeatable), optionally labelled.",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        help="Discover every .nsys-rep/.sqlite profile in this directory.",
    )
    parser.add_argument("--decode-token-threshold", type=int, default=1024)
    parser.add_argument("--skip-first-steps", type=int, default=0)
    parser.add_argument("--nsys-bin", default="nsys")
    parser.add_argument(
        "--normalize",
        choices=["step", "tokens", "matched"],
        default="matched",
        help="Bar units. 'matched' (default): ms per 1k tokens "
        "standardized over batch-size buckets shared by all runs — fair "
        "for cross-config comparison (removes both the prefill-chunking "
        "and the decode-concurrency confounders). 'step': mean ms per "
        "step (single-run view). 'tokens': ms per 1k processed tokens.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["decode", "prefill"],
        choices=["decode", "prefill"],
    )
    parser.add_argument("--outdir", default=PLOT_DIR)
    parser.add_argument("--name", default="time_breakdown")
    args = parser.parse_args()

    reports = [parse_report_arg(item) for item in args.report]
    if args.report_dir:
        reports.extend(discover_reports(args.report_dir))
    if not reports:
        raise SystemExit("Give --report and/or --report-dir.")

    pooled_runs = []
    for label, report in reports:
        pooled = pool_run_entries(
            report,
            args.decode_token_threshold,
            args.skip_first_steps,
            args.nsys_bin,
        )
        if any(pooled.values()):
            pooled_runs.append((label, pooled))
        else:
            print(f"[warn] no matched steps for {report}; skipped")
    if not pooled_runs:
        raise SystemExit("No usable timing logs.")

    weights: dict[str, dict] = {}
    if args.normalize == "matched":
        for cls in args.classes:
            entry_lists = [pooled[cls] for _, pooled in pooled_runs if pooled[cls]]
            if entry_lists:
                weights[cls] = common_bucket_weights(entry_lists, cls)
                if not weights[cls]:
                    print(
                        f"[warn] no shared {cls} batch-size buckets across "
                        "runs; those bars are dropped"
                    )

    runs = []
    for label, pooled in pooled_runs:
        stats_by_class = {}
        for cls in ("decode", "prefill"):
            stats = stats_from_entries(
                pooled[cls], args.normalize, cls, weights.get(cls)
            )
            if stats:
                stats_by_class[cls] = stats
                if args.normalize == "matched":
                    print(
                        f"{label} / {cls}: {stats['steps']} steps inside shared buckets"
                    )
        if stats_by_class:
            runs.append((label, stats_by_class))

    plot_breakdown(runs, args.classes, args.outdir, args.name, normalize=args.normalize)


if __name__ == "__main__":
    main()
