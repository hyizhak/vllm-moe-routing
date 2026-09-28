import argparse
import itertools
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Single source of truth for legend wording, shared with the MV/RF per-layer
# figures so both carry the same variant names.
from plot_balance_score import MODE_LABELS as MV_MODE_LABELS
from utils.laser_common import (
    GOODPUT_SLO_KEYS,
    LASER_MODE_CONFIG,
    compute_goodput_from_record,
)
from utils.laser_common import (
    THROUGHPUT_MODEL_LASER_CM as MODEL_LASER_CM,
)
from utils.laser_common import (
    load_benchmark_records_from_dir as load_records_from_dir,
)
from utils.plot_style import (
    BASELINE_COLOR,
    LASER_COMM_COLOR,
    LASER_LOAD_COLOR,
    LOADONLY_COLOR,
    IAGG_LINEWIDTH,
    IAGG_MARKERSIZE,
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLELENGTH,
    LEGEND_HANDLETEXTPAD,
    LEGEND_LINEWIDTH,
    LEGEND_PLOT_FIGSIZE,
    LEGEND_MARKERSIZE,
    MARKER_EDGECOLOR,
    MARKER_EDGEWIDTH,
    MV_LINESTYLES,
    MV_MARKERS,
    PLOT_FIGSIZE,
    THROUGHPUT_RCPARAMS,
    create_legend_canvas,
    legend_layout,
    routing_variant_colors,
    row_major_legend_items,
    save_legend_pdf,
    set_plot_style,
)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
SYSTEM_METRICS = [
    "throughput_vs_latency",
    "latency",
    "p99_latency",
    "ttft",
    "tpot",
    "throughput",
]
DIAGNOSTIC_METRICS = [
    "request_throughput",
    "completion_rate",
    "queue_time",
    "prefill_time",
    "decode_time",
    "goodput",
    "slo_attainment",
]
METRIC_SPECS = {
    "goodput": {
        "columns": ["request_goodput"],
        "ylabel": "Good requests / second",
        "title": "Goodput under SLO",
        "suffix": "goodput",
    },
    "slo_attainment": {
        "columns": ["slo_attainment"],
        "ylabel": "Fraction of requests meeting SLO",
        "title": "SLO Attainment",
        "suffix": "slo_attainment",
    },
    "latency": {
        "columns": ["median_e2el"],
        "ylabel": "Median E2E latency (ms)",
        "title": "E2E Latency",
        "suffix": "latency",
    },
    "p99_latency": {
        "columns": ["p99_e2el"],
        "ylabel": "P99 E2E latency (ms)",
        "title": "P99 E2E Latency",
        "suffix": "p99_latency",
    },
    "ttft": {
        "columns": ["median_ttft"],
        "ylabel": "Median TTFT (ms)",
        "title": "Time to First Token",
        "suffix": "ttft",
    },
    "p99_ttft": {
        "columns": ["p99_ttft"],
        "ylabel": "P99 TTFT (ms)",
        "title": "P99 Time to First Token",
        "suffix": "p99_ttft",
    },
    "tpot": {
        "columns": ["median_tpot", "median_itl"],
        "ylabel": "Median TPOT (ms/token)",
        "title": "Time per Output Token",
        "suffix": "tpot",
    },
    "p99_tpot": {
        "columns": ["p99_tpot", "p99_itl"],
        "ylabel": "P99 TPOT (ms/token)",
        "title": "P99 Time per Output Token",
        "suffix": "p99_tpot",
    },
    "throughput": {
        "columns": ["total_token_throughput", "output_throughput"],
        "ylabel": "Tokens / second",
        "title": "Token Throughput",
        "suffix": "throughput",
    },
    "output_throughput": {
        "columns": ["output_throughput"],
        "ylabel": "Output tokens / second",
        "title": "Output Token Throughput",
        "suffix": "output_throughput",
    },
    "total_throughput": {
        "columns": ["total_token_throughput"],
        "ylabel": "Total tokens / second",
        "title": "Total Token Throughput",
        "suffix": "total_throughput",
    },
    "request_throughput": {
        "columns": ["request_throughput"],
        "ylabel": "Completed requests / second",
        "title": "Request Throughput",
        "suffix": "request_throughput",
    },
    "completion_rate": {
        "columns": ["completion_rate"],
        "ylabel": "Completed / sent requests",
        "title": "Completion Rate",
        "suffix": "completion_rate",
    },
    "queue_time": {
        "columns": ["queue_time"],
        "ylabel": "Mean queue time (ms)",
        "title": "Queue Time",
        "suffix": "queue_time",
    },
    "prefill_time": {
        "columns": ["prefill_time"],
        "ylabel": "Mean prefill time (ms)",
        "title": "Prefill Time",
        "suffix": "prefill_time",
    },
    "decode_time": {
        "columns": ["decode_time"],
        "ylabel": "Mean decode time (ms)",
        "title": "Decode Time",
        "suffix": "decode_time",
    },
}
TRADEOFF_SPECS = {
    "throughput_vs_latency": {
        "x_metric": "throughput",
        "y_metric": "latency",
        "xlabel": "Tokens / second",
        "ylabel": "Median E2E latency (ms)",
        "suffix": "throughput_vs_latency",
    },
    "throughput_vs_p99_latency": {
        "x_metric": "throughput",
        "y_metric": "p99_latency",
        "xlabel": "Tokens / second",
        "ylabel": "P99 E2E latency (ms)",
        "suffix": "throughput_vs_p99_latency",
    },
}


def _set_plot_style():
    set_plot_style(plt, sns=sns, rc_params=THROUGHPUT_RCPARAMS)


def _baseline_legend_label(mode: str, override: str | None = None) -> str:
    return override or "Top-k baseline"


# Colors for --extra-arm series. These are NOT LASER m variants, so they take
# fixed style-module hues instead of a ROUTING_VARIANT_COLORS m slot (which
# would imply a d value the arm does not have).
EXTRA_ARM_COLORS = (LOADONLY_COLOR, LASER_COMM_COLOR, LASER_LOAD_COLOR)


def parse_extra_arms(
    items: list[str] | None,
) -> tuple[list[dict], list[str], list[str | None]]:
    """Parse ``--extra-arm PATH=LABEL[=COLOR]`` into (sources, legends, colors).

    PATH is a ``*-results`` directory (or its ``*-analysis`` sibling stem),
    so an arm living outside this root -- e.g. the same vanilla arm under a
    different sweep root, as in an EPLB on/off A/B -- can be drawn alongside
    the baseline with the normal arm styling.

    COLOR pins the series hue. Pass it whenever an arm means the same thing
    across a figure set (a published baseline, say) so it keeps one colour
    everywhere instead of taking whichever cycle slot it landed in; omit it
    to keep the positional EXTRA_ARM_COLORS default.
    """
    sources, legends, colors = [], [], []
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--extra-arm needs PATH=LABEL[=COLOR], got {item!r}")
        path, rest = item.split("=", 1)
        # Split the colour off the RIGHT and only when it really is one: arm
        # labels legitimately contain "=" ("LASER-Load (d=22)"), so a
        # left-to-right split would cut the label in half and hand matplotlib
        # the remainder as a colour.
        head, sep, tail = rest.rpartition("=")
        if sep and mcolors.is_color_like(tail):
            label, color = head, tail
        else:
            label, color = rest, None
        path = path.rstrip("/")
        stem = path[: -len("-results")] if path.endswith("-results") else path
        sources.append([build_source(os.path.dirname(stem), os.path.basename(stem))])
        legends.append(label)
        colors.append(color)
    return sources, legends, colors

# ------------------------------------------------------------
# Path construction
# ------------------------------------------------------------
def build_source(results_root: str, folder_stem: str):
    return {
        "analysis_csv": os.path.join(
            results_root, f"{folder_stem}-analysis", "all_results_combined.csv"
        ),
        "raw_dir": os.path.join(results_root, f"{folder_stem}-results"),
    }


def dedupe_sources(sources):
    seen = set()
    unique = []
    for source in sources:
        key = (source["analysis_csv"], source["raw_dir"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(source)
    return unique


def parallelism_candidates(p: str):
    candidates = [p]
    deepep_ll_suffix = "-deepep-ll"
    if p.endswith(deepep_ll_suffix):
        candidates.append(p[: -len(deepep_ll_suffix)])
    elif p.startswith("dpep"):
        candidates.append(f"{p}{deepep_ll_suffix}")
    return candidates


# LASER_MODE_CONFIG keys this mode "post-balance-only"; MODE_LABELS uses
# "pb-only" for the same variant.
MV_MODE_ALIASES = {"post-balance-only": "pb-only"}


def legend_label_prefix(mode: str, mode_config: dict) -> str:
    """MV/RF legend wording, falling back to the mode's own label_prefix."""
    return MV_MODE_LABELS.get(
        MV_MODE_ALIASES.get(mode, mode), mode_config["label_prefix"]
    )


def build_paths(
    model: str,
    p: str,
    results_root: str,
    mode: str,
    baseline_kind: str = "auto",
    max_candidates: int | None = None,
    m_list: list[int] | None = None,
):
    if model not in MODEL_LASER_CM:
        raise ValueError(f"Unknown model '{model}'")
    if mode not in LASER_MODE_CONFIG:
        raise ValueError(f"Unknown LASER mode '{mode}'")

    p_candidates = parallelism_candidates(p)
    topk_sources = [
        build_source(results_root, f"{model}-topk-{p_candidate}")
        for p_candidate in p_candidates
    ]
    vanilla_sources = [
        build_source(results_root, f"{model}-{p_candidate}")
        for p_candidate in p_candidates
    ]
    if baseline_kind == "topk":
        baseline_sources = dedupe_sources(topk_sources)
    elif baseline_kind == "vanilla":
        baseline_sources = dedupe_sources(vanilla_sources)
    elif baseline_kind == "auto":
        baseline_sources = dedupe_sources(topk_sources + vanilla_sources)
    else:
        raise ValueError(f"Unknown baseline kind '{baseline_kind}'")

    c = max_candidates if max_candidates is not None else MODEL_LASER_CM[model]["c"]
    m_list = m_list if m_list is not None else MODEL_LASER_CM[model]["m_list"]
    mode_config = LASER_MODE_CONFIG[mode]
    folder_prefixes = [
        mode_config["folder_prefix"],
        *mode_config.get("folder_prefix_aliases", []),
    ]

    laser_sources = [
        dedupe_sources(
            [
                build_source(
                    results_root,
                    f"{model}-{folder_prefix}-{c}-{m}-{p_candidate}",
                )
                for p_candidate in p_candidates
                for folder_prefix in folder_prefixes
            ]
        )
        for m in m_list
    ]

    laser_legends = [
        f"{legend_label_prefix(mode, mode_config)} (d={m})" for m in m_list
    ]

    return baseline_sources, laser_sources, laser_legends


def parse_int_items(items: list[str] | None) -> list[int] | None:
    if items is None:
        return None
    values: list[int] = []
    for item in items:
        for part in item.split(","):
            part = part.strip()
            if part:
                values.append(int(part))
    return values


def load_result_table(source, prefer_raw: bool = False):
    analysis_csv = source["analysis_csv"]
    raw_dir = source["raw_dir"]
    raw_records = []

    if os.path.isdir(raw_dir):
        raw_records = load_records_from_result_tree(raw_dir)
        # prefer_raw: --slo goodput recomputation needs the per-request
        # lists, which only exist in the raw jsons (the analysis CSV drops
        # them), so skip the CSV preference in that case.
        if raw_records and (prefer_raw or has_repeat_dirs(raw_dir)):
            return pd.DataFrame(raw_records), raw_dir

    if os.path.exists(analysis_csv):
        return pd.read_csv(analysis_csv), analysis_csv

    if raw_records:
        return pd.DataFrame(raw_records), raw_dir

    raise FileNotFoundError(
        "No result table found. Tried "
        f"{analysis_csv} and raw JSON directory {raw_dir}"
    )


def has_repeat_dirs(raw_dir: str):
    return any(
        name.startswith("repeat-")
        and os.path.isdir(os.path.join(raw_dir, name))
        for name in os.listdir(raw_dir)
    )


def repeat_sort_key(name: str):
    suffix = name.removeprefix("repeat-")
    try:
        return (0, int(suffix))
    except ValueError:
        return (1, suffix)


def tag_records(records, repeat_label: str):
    tagged = []
    for record in records:
        record = dict(record)
        record["repeat"] = repeat_label
        tagged.append(record)
    return tagged


def load_records_from_result_tree(raw_dir: str):
    records = tag_records(load_records_from_dir(raw_dir), "root")
    repeat_dirs = [
        name for name in os.listdir(raw_dir)
        if name.startswith("repeat-")
        and os.path.isdir(os.path.join(raw_dir, name))
    ]
    for repeat_dir in sorted(repeat_dirs, key=repeat_sort_key):
        records.extend(
            tag_records(
                load_records_from_dir(os.path.join(raw_dir, repeat_dir)),
                repeat_dir.removeprefix("repeat-"),
            )
        )
    return records


def load_first_available_result_table(sources, label: str, prefer_raw=False):
    errors = []
    for source in sources:
        try:
            return load_result_table(source, prefer_raw=prefer_raw)
        except FileNotFoundError as exc:
            errors.append(str(exc))

    tried = "\n".join(f"  - {err}" for err in errors)
    raise FileNotFoundError(f"{label} data not found. Tried:\n{tried}")


# Closed-loop sweeps (request_rate=inf) carry arrival_rate == 0 in every record
# and vary max_concurrency / num_prompts instead, so the whole ladder would be
# dropped by the arrival_rate > 0 filter below. --x-axis re-points the sweep
# variable at one of these columns; everything downstream (grouping, error
# bands, tradeoff merges) keys on "arrival_rate", so the chosen column is
# copied into it rather than threaded through every call site.
X_AXIS_COLUMNS = {
    "arrival_rate": "Request Rate (req/s)",
    "num_prompts": "Requests in flight",
    "max_concurrency": "Max concurrency",
}


def filter_result_table(
    df: pd.DataFrame, dataset: str, slo_ms=None, x_column: str = "arrival_rate"
):
    if "arrival_rate" not in df.columns:
        raise KeyError("Required column 'arrival_rate' not found")
    if "dataset" not in df.columns:
        raise KeyError("Required column 'dataset' not found")
    if x_column != "arrival_rate":
        if x_column not in df.columns:
            raise KeyError(f"Required column '{x_column}' not found")
        df = df.assign(arrival_rate=df[x_column])

    filtered = (
        df[df["arrival_rate"] > 0]
        .loc[lambda x: x["dataset"].astype(str).str.contains(dataset, na=False)]
        .sort_values("arrival_rate")
    )
    return add_derived_metrics(filtered, slo_ms=slo_ms)


def parse_slo_arg(slo_arg: str | None) -> dict[str, float] | None:
    """Parse "ttft:200,tpot:100,e2el:30000" (ms) into an SLO dict."""
    if not slo_arg:
        return None
    slo_ms = {}
    for part in slo_arg.split(","):
        key, _, value = part.strip().partition(":")
        if not value:
            raise ValueError(
                f"Bad --slo item '{part}'; expected KEY:VALUE_MS with KEY "
                f"in {GOODPUT_SLO_KEYS}"
            )
        slo_ms[key] = float(value)
    unknown = set(slo_ms) - set(GOODPUT_SLO_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown --slo keys {sorted(unknown)}; valid: {GOODPUT_SLO_KEYS}"
        )
    return slo_ms


def add_derived_metrics(df: pd.DataFrame, slo_ms=None):
    df = df.copy()
    if slo_ms:
        goodputs = []
        attainments = []
        for record in df.to_dict("records"):
            result = compute_goodput_from_record(record, slo_ms)
            goodputs.append(
                result["request_goodput"] if result else np.nan
            )
            attainments.append(
                result["slo_attainment"] if result else np.nan
            )
        df["request_goodput"] = goodputs
        df["slo_attainment"] = attainments
    if "completion_rate" not in df.columns and "completed" in df.columns:
        denominator = None
        if "sent_requests" in df.columns:
            denominator = df["sent_requests"]
        elif "num_prompts" in df.columns:
            denominator = df["num_prompts"]

        if denominator is not None:
            df["completion_rate"] = np.where(
                denominator.astype(float) > 0,
                df["completed"].astype(float) / denominator.astype(float),
                np.nan,
            )
    return df


def resolve_metric_names(metric_args):
    if not metric_args:
        return list(SYSTEM_METRICS)

    requested = []
    for item in metric_args:
        requested.extend(part.strip() for part in item.split(",") if part.strip())

    if "all" in requested:
        names = [*TRADEOFF_SPECS, *METRIC_SPECS]
    else:
        names = []
        for name in requested:
            if name == "systems":
                names.extend(SYSTEM_METRICS)
            elif name == "diagnostics":
                names.extend(DIAGNOSTIC_METRICS)
            elif name in METRIC_SPECS or name in TRADEOFF_SPECS:
                names.append(name)
            else:
                raise ValueError(
                    f"Unknown metric '{name}'. Valid metrics: "
                    f"{', '.join(sorted((*METRIC_SPECS, *TRADEOFF_SPECS)))}, "
                    "systems, diagnostics, all"
                )

    out = []
    seen = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def resolve_metric_column(df: pd.DataFrame, metric_name: str):
    skipped = []
    for column in METRIC_SPECS[metric_name]["columns"]:
        # Skip all-null columns: e.g. request_goodput is present but None
        # in runs that never passed --goodput.
        if column in df.columns and df[column].notna().any():
            if skipped:
                print(
                    f"Note: metric '{metric_name}' falling back to column "
                    f"'{column}' (all-null: {skipped})"
                )
            return column
        if column in df.columns:
            skipped.append(column)
    return None


def error_column(summary: pd.DataFrame, error_stat: str):
    if error_stat == "none":
        return pd.Series(np.zeros(len(summary)), index=summary.index)

    count = summary["count"].astype(float)
    if error_stat == "minmax":
        # The min-max band is asymmetric about a median centre, so callers
        # read lo/hi through band_bounds(). This half-spread only decides
        # whether a band is worth drawing at all.
        half = (summary["hi"] - summary["lo"]).astype(float) / 2.0
        return half.where(count > 1, 0.0)
    std = summary["std"].fillna(0.0).astype(float)
    if error_stat == "std":
        err = std
    else:
        err = std / np.sqrt(count.clip(lower=1))
        if error_stat == "ci95":
            err = err * 1.96

    return err.where(count > 1, 0.0)


def summarize_metric(
    df: pd.DataFrame,
    metric_name: str,
    error_stat: str,
    repeat_agg: str = "mean",
):
    """Collapse repeats of each arrival rate to one point.

    ``repeat_agg`` picks the centre: "mean" (historical default) or "median".
    Use "median" whenever the figure sits beside a table from
    summarize_serving_metrics.py, which medians its repeats -- on a bimodal
    arm (mixtral's transient server-state mode) the two differ by more than
    the effects being plotted. The column stays named "mean" so every
    downstream consumer is unchanged; lo/hi carry the observed spread.
    """
    column = resolve_metric_column(df, metric_name)
    if column is None:
        return None, None

    summary = (
        df.groupby("arrival_rate", as_index=False)[column]
        .agg(mean=repeat_agg, std="std", count="count", lo="min", hi="max")
        .sort_values("arrival_rate")
    )
    summary["err"] = error_column(summary, error_stat)
    return column, summary


def band_bounds(summary: pd.DataFrame, error_stat: str):
    """(lower, upper) edges of a series' shaded band."""
    if error_stat == "minmax":
        return (
            summary["lo"].to_numpy(dtype=float),
            summary["hi"].to_numpy(dtype=float),
        )
    centre = summary["mean"].to_numpy(dtype=float)
    err = summary["err"].to_numpy(dtype=float)
    return centre - err, centre + err


def plot_metric_band(
    ax,
    summary: pd.DataFrame,
    color,
    alpha: float = 0.14,
    error_stat: str = "std",
):
    if summary["err"].le(0).all():
        return
    x = summary["arrival_rate"].to_numpy(dtype=float)
    lower, upper = band_bounds(summary, error_stat)
    ax.fill_between(x, lower, upper, color=color, alpha=alpha, linewidth=0)


def summarize_tradeoff(
    df: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    error_stat: str,
    repeat_agg: str = "mean",
):
    x_col, x_summary = summarize_metric(df, x_metric, error_stat, repeat_agg)
    y_col, y_summary = summarize_metric(df, y_metric, error_stat, repeat_agg)
    if x_col is None or y_col is None:
        return None, None, None

    summary = x_summary.merge(
        y_summary,
        on="arrival_rate",
        suffixes=("_x", "_y"),
    )
    return x_col, y_col, summary


def _tradeoff_bars(summary: pd.DataFrame, axis: str, error_stat: str):
    """Error-bar lengths for one axis: 2xN (below, above) under minmax,
    which is asymmetric about a median, else the symmetric err column."""
    if error_stat != "minmax":
        return summary[f"err_{axis}"].to_numpy(dtype=float)
    centre = summary[f"mean_{axis}"].to_numpy(dtype=float)
    return np.vstack(
        (
            centre - summary[f"lo_{axis}"].to_numpy(dtype=float),
            summary[f"hi_{axis}"].to_numpy(dtype=float) - centre,
        )
    )


def plot_tradeoff_errors(ax, summary: pd.DataFrame, color, error_stat: str = "std"):
    if summary["err_x"].le(0).all() and summary["err_y"].le(0).all():
        return
    ax.errorbar(
        summary["mean_x"],
        summary["mean_y"],
        xerr=_tradeoff_bars(summary, "x", error_stat),
        yerr=_tradeoff_bars(summary, "y", error_stat),
        fmt="none",
        ecolor=color,
        elinewidth=1.0,
        capsize=2,
        alpha=0.35,
        zorder=1,
    )


def thin_tick_labels_to_fit(fig, ax, pad_frac: float = 0.15):
    """Blank x tick labels that would overprint, measured on the renderer.

    A tick mark stays at every measured rate so gridline positions are
    unchanged; only the label TEXT is dropped.  An earlier version required a
    minimum gap expressed as a fraction of the data span, which cannot be
    right in general: label width is fixed in points while the data gap is
    not, so the same rule that spaced deepseek 12..98 let mixtral's
    15/44/75/110/150/190 touch.  Measuring the drawn extents is exact for
    whatever font, figsize and ladder are in play.

    First and last are always kept; the rest are kept greedily left to right
    whenever they clear the previously kept label by pad_frac of their own
    width.
    """
    fig.canvas.draw()
    labels = ax.get_xticklabels()
    if len(labels) < 3:
        return
    boxes = [t.get_window_extent() for t in labels]
    keep = [0, len(labels) - 1]
    last = boxes[0]
    for idx in range(1, len(labels) - 1):
        box = boxes[idx]
        pad = box.width * pad_frac
        if box.x0 - last.x1 >= pad and boxes[-1].x0 - box.x1 >= pad:
            keep.append(idx)
            last = box
    keep = set(keep)
    # Must go through set_xticklabels: mutating the Text artists is discarded,
    # because with the default ScalarFormatter matplotlib regenerates every
    # tick label at draw time, and savefig(bbox_inches="tight") redraws.
    # set_xticklabels installs a FixedFormatter, which persists.
    ax.set_xticks([t.get_position()[0] for t in labels])
    ax.set_xticklabels(
        [t.get_text() if i in keep else "" for i, t in enumerate(labels)]
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_LASER_CM.keys()))
    parser.add_argument(
        "--p",
        required=True,
        help="Parallelism suffix, e.g. tp2 / ep2 / dpep2 / pp2",
    )
    parser.add_argument(
        "--dataset", 
        default="gsm8k", 
        help="Dataset name"
    )
    parser.add_argument(
        "--mode",
        choices=list(LASER_MODE_CONFIG.keys()),
        default="laser",
        help="LASER variant folder prefix to plot",
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--outdir", default="plots")
    parser.add_argument(
        "--baseline-kind",
        choices=["auto", "vanilla", "topk"],
        default="auto",
        help=(
            "Baseline result family to plot. 'auto' preserves the old "
            "topk-then-vanilla search order."
        ),
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Override the model default LASER candidate count for result paths.",
    )
    parser.add_argument(
        "--m-values",
        nargs="*",
        default=None,
        help=(
            "Override the model default LASER m values for result paths. "
            "Pass with no values to plot no LASER arms at all (useful with "
            "--extra-arm)."
        ),
    )
    parser.add_argument(
        "--filename-tag",
        default=None,
        help=(
            "Override the mode's filename tag in output names (rule: the "
            "filename identifies the figure). E.g. '_eplb'."
        ),
    )
    parser.add_argument(
        "--baseline-label",
        default=None,
        help="Legend label for the baseline series. Default: 'Top-k baseline'.",
    )
    parser.add_argument(
        "--extra-arm",
        action="append",
        default=None,
        metavar="PATH=LABEL[=COLOR]",
        help=(
            "Plot an additional arm from an arbitrary results directory, "
            "e.g. a sibling sweep root. An optional third field pins the "
            "series colour, so an arm that appears in several figures keeps "
            "one hue across them (see utils.plot_style."
            "PUBLISHED_BASELINE_COLORS). Repeatable."
        ),
    )
    parser.add_argument(
        "--laser-color",
        default=None,
        help=(
            "Draw every LASER arm in this colour instead of the per-d "
            "ROUTING_VARIANT_COLORS palette. Use it when the figure "
            "contrasts routing VARIANTS rather than pool widths, so that "
            "e.g. LASER-Comm is the same colour for every model "
            "(utils.plot_style.LASER_COMM_COLOR / LASER_LOAD_COLOR)."
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=SYSTEM_METRICS,
        help=(
            "Metrics to plot. Use 'systems' for the paper default, "
            "'diagnostics' for queue/prefill/decode, or 'all'. "
            f"Available: {', '.join((*TRADEOFF_SPECS, *METRIC_SPECS))}"
        ),
    )
    parser.add_argument(
        "--x-axis",
        choices=list(X_AXIS_COLUMNS),
        default="arrival_rate",
        help=(
            "Sweep variable for the x axis. Use num_prompts or max_concurrency "
            "for closed-loop sweeps, whose arrival_rate is 0 everywhere."
        ),
    )
    parser.add_argument(
        "--error-stat",
        choices=["none", "std", "sem", "ci95", "minmax"],
        default="ci95",
        help=(
            "Error statistic for repeated runs. Line plots use bands; "
            "tradeoff plots use x/y error bars. 'minmax' draws the observed "
            "spread, which is the honest companion to --repeat-agg median "
            "(a bad boot widens the band instead of moving the line). "
            "Default: ci95."
        ),
    )
    parser.add_argument(
        "--max-arrival-rate",
        type=float,
        default=None,
        help=(
            "Drop rungs above this arrival rate. For rungs whose end-to-end "
            "latency has run away from anything a deployment would serve, "
            "which otherwise dominate the x-axis and the y-scale."
        ),
    )
    parser.add_argument(
        "--repeat-agg",
        choices=["mean", "median"],
        default="mean",
        help=(
            "How to collapse repeats of the same arrival rate. Use 'median' "
            "to match summarize_serving_metrics.py, so a figure and the "
            "table beside it report the same number. Default: mean."
        ),
    )
    parser.add_argument(
        "--slo",
        default=None,
        help=(
            "Recompute goodput/slo_attainment offline from per-request "
            "data for this SLO, e.g. 'ttft:200,tpot:100,e2el:30000' (ms). "
            "Requires result jsons with per-request metrics."
        ),
    )
    args = parser.parse_args()
    metric_names = resolve_metric_names(args.metrics)
    m_values = parse_int_items(args.m_values)
    plotted_m_values = (
        MODEL_LASER_CM[args.model]["m_list"]
        if m_values is None
        else m_values
    )
    use_post_balance_gradient = (
        args.model == "mixtral" and args.mode == "post-balance-only"
    )
    slo_ms = parse_slo_arg(args.slo)

    def _series_colors():
        if args.laser_color:
            # One fixed hue for the LASER arms instead of the per-d palette:
            # for a figure whose point is the ROUTING VARIANT rather than the
            # pool width, the variant's colour has to mean the same thing in
            # every panel, and the per-d palette is keyed per model.
            base = [args.laser_color] * len(plotted_m_values)
        else:
            base = list(
                routing_variant_colors(
                    args.model,
                    plotted_m_values,
                    post_balance_gradient=use_post_balance_gradient,
                )
            )
        extra_defaults = list(EXTRA_ARM_COLORS[: len(laser_legends) - len(base)])
        extra = [
            pinned or fallback
            for pinned, fallback in zip(
                extra_colors, extra_defaults + [None] * len(extra_colors)
            )
        ]
        return base + extra

    baseline_sources, laser_sources, laser_legends = build_paths(
        args.model,
        args.p,
        args.results_root,
        args.mode,
        baseline_kind=args.baseline_kind,
        max_candidates=args.max_candidates,
        m_list=m_values,
    )
    extra_sources, extra_legends, extra_colors = parse_extra_arms(args.extra_arm)
    laser_sources += extra_sources
    laser_legends += extra_legends
    # ------------------------------------------------------------
    # Data loading + FILTER arrival_rate == 0
    # ------------------------------------------------------------
    baseline_data, baseline_origin = load_first_available_result_table(
        baseline_sources, "Baseline", prefer_raw=slo_ms is not None
    )
    print(f"Loaded baseline data: {baseline_origin}")
    df_baseline = filter_result_table(
        baseline_data, args.dataset, slo_ms=slo_ms, x_column=args.x_axis
    )
    if df_baseline.empty:
        raise ValueError(f"No baseline rows matched dataset '{args.dataset}'")

    dfs_laser = []
    for sources, legend in zip(laser_sources, laser_legends):
        try:
            df, origin = load_first_available_result_table(
                sources, legend, prefer_raw=slo_ms is not None
            )
            print(f"Loaded LASER data: {origin}")
            dfs_laser.append(
                filter_result_table(
                    df, args.dataset, slo_ms=slo_ms, x_column=args.x_axis
                )
            )
        except FileNotFoundError as exc:
            print(f"Warning: {exc}")
            dfs_laser.append(None)

    if args.max_arrival_rate is not None:
        def _cap(df):
            return None if df is None else df[
                df["arrival_rate"] <= args.max_arrival_rate
            ]

        df_baseline = _cap(df_baseline)
        dfs_laser = [_cap(df) for df in dfs_laser]
        if df_baseline.empty:
            raise ValueError(
                f"--max-arrival-rate {args.max_arrival_rate:g} removed every "
                "baseline rung"
            )

    # Collect arrival rates for ticks
    all_rates = sorted(
        set(df_baseline["arrival_rate"]).union(
            *[set(df["arrival_rate"]) for df in dfs_laser if df is not None]
        )
    )

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------
    # Generic Plotting Function
    # ------------------------------------------------------------
    def plot_metric(metric_name):
        spec = METRIC_SPECS[metric_name]
        _baseline_col, baseline_summary = summarize_metric(
            df_baseline,
            metric_name,
            args.error_stat,
            args.repeat_agg,
        )
        if baseline_summary is None:
            print(
                f"Warning: skipping metric '{metric_name}', none of "
                f"{spec['columns']} found in baseline data"
            )
            return

        _set_plot_style()
        # Create a square figure (6x6 inches)
        fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

        # Reset cycle iterators so both plots have same colors for same models
        colors = _series_colors()
        markers = itertools.cycle(MV_MARKERS)
        linestyles = itertools.cycle(MV_LINESTYLES)

        baseline_label = _baseline_legend_label(args.mode, args.baseline_label)

        # 1. Plot Baseline
        ax.plot(
            baseline_summary["arrival_rate"],
            baseline_summary["mean"],
            c=BASELINE_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=baseline_label,
            zorder=10,
        )
        plot_metric_band(
            ax, baseline_summary, BASELINE_COLOR, error_stat=args.error_stat
        )

        # 2. Plot LASER variants
        for i, df in enumerate(dfs_laser):
            if df is None:
                continue

            color = colors[i]
            marker = next(markers)
            style = next(linestyles)
            label = laser_legends[i]

            _current_col, current_summary = summarize_metric(
                df,
                metric_name,
                args.error_stat,
                args.repeat_agg,
            )

            if current_summary is not None:
                ax.plot(
                    current_summary["arrival_rate"],
                    current_summary["mean"],
                    marker=marker,
                    linestyle=style,
                    color=color,
                    linewidth=IAGG_LINEWIDTH,
                    markersize=IAGG_MARKERSIZE,
                    markeredgewidth=MARKER_EDGEWIDTH,
                    markeredgecolor=MARKER_EDGECOLOR,
                    label=label,
                )
                plot_metric_band(
                    ax, current_summary, color, error_stat=args.error_stat
                )

        # 3. Formatting
        # Figure titles are supplied by the surrounding paper layout.

        plt.xlabel(X_AXIS_COLUMNS[args.x_axis])
        plt.ylabel(spec["ylabel"])

        plt.xticks(all_rates)
        thin_tick_labels_to_fit(fig, ax)
        # plt.legend(loc="best")
        
        # Save
        filename_tag = (
            args.filename_tag
            if args.filename_tag is not None
            else LASER_MODE_CONFIG[args.mode]["filename_tag"]
        )
        outname = (
            f"{args.model}_{args.p}_{args.dataset}"
            f"{filename_tag}_{spec['suffix']}.pdf"
        )
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        print(f"Saved: {output_path}")
        plt.close(fig)

    def plot_tradeoff(metric_name):
        spec = TRADEOFF_SPECS[metric_name]
        x_metric = spec["x_metric"]
        y_metric = spec["y_metric"]
        _baseline_x_col, _baseline_y_col, baseline_summary = summarize_tradeoff(
            df_baseline,
            x_metric,
            y_metric,
            args.error_stat,
            args.repeat_agg,
        )
        if baseline_summary is None:
            print(
                f"Warning: skipping metric '{metric_name}', missing baseline "
                f"columns for {x_metric} or {y_metric}"
            )
            return

        _set_plot_style()
        fig, ax = plt.subplots(1, 1, figsize=PLOT_FIGSIZE, layout="tight")

        colors = _series_colors()
        markers = itertools.cycle(MV_MARKERS)
        linestyles = itertools.cycle(MV_LINESTYLES)

        baseline_curve = baseline_summary.sort_values("arrival_rate")
        baseline_label = _baseline_legend_label(args.mode, args.baseline_label)
        ax.plot(
            baseline_curve["mean_x"],
            baseline_curve["mean_y"],
            c=BASELINE_COLOR,
            marker="o",
            markersize=IAGG_MARKERSIZE,
            linewidth=IAGG_LINEWIDTH,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=baseline_label,
            zorder=10,
        )
        plot_tradeoff_errors(
            ax, baseline_curve, BASELINE_COLOR, error_stat=args.error_stat
        )

        for i, df in enumerate(dfs_laser):
            if df is None:
                continue

            _x_col, _y_col, summary = summarize_tradeoff(
                df,
                x_metric,
                y_metric,
                args.error_stat,
                args.repeat_agg,
            )
            if summary is None:
                print(
                    f"Warning: skipping {laser_legends[i]} for '{metric_name}', "
                    f"missing columns for {x_metric} or {y_metric}"
                )
                continue

            curve = summary.sort_values("arrival_rate")
            color = colors[i]
            ax.plot(
                curve["mean_x"],
                curve["mean_y"],
                marker=next(markers),
                linestyle=next(linestyles),
                color=color,
                linewidth=IAGG_LINEWIDTH,
                markersize=IAGG_MARKERSIZE,
                markeredgewidth=MARKER_EDGEWIDTH,
                markeredgecolor=MARKER_EDGECOLOR,
                label=laser_legends[i],
            )
            plot_tradeoff_errors(ax, curve, color, error_stat=args.error_stat)

        plt.xlabel(spec["xlabel"])
        plt.ylabel(spec["ylabel"])

        filename_tag = (
            args.filename_tag
            if args.filename_tag is not None
            else LASER_MODE_CONFIG[args.mode]["filename_tag"]
        )
        outname = (
            f"{args.model}_{args.p}_{args.dataset}"
            f"{filename_tag}_{spec['suffix']}.pdf"
        )
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.02,
        )
        print(f"Saved: {output_path}")
        plt.close(fig)

    def save_legend_only():
        # Create a dummy figure
        n_entries = len(laser_legends) + 1
        figsize, ncol, font_size = legend_layout(n_entries)
        fig, ax = create_legend_canvas(plt, font_size=font_size, figsize=figsize)

        handles = []
        labels = []
        baseline_label = _baseline_legend_label(args.mode, args.baseline_label)

        # ---- Baseline (must match plot style) ----
        h_base, = ax.plot(
            [],
            [],
            marker="o",
            linestyle="-",
            color=BASELINE_COLOR,
            linewidth=LEGEND_LINEWIDTH,
            markersize=LEGEND_MARKERSIZE,
            markeredgewidth=MARKER_EDGEWIDTH,
            markeredgecolor=MARKER_EDGECOLOR,
            label=baseline_label,
        )
        handles.append(h_base)
        labels.append(baseline_label)

        # ---- LASER variants ----
        colors = _series_colors()
        markers = itertools.cycle(MV_MARKERS)
        linestyles = itertools.cycle(MV_LINESTYLES)

        for i, label in enumerate(laser_legends):
            h, = ax.plot(
                [],
                [],
                marker=next(markers),
                linestyle=next(linestyles),
                color=colors[i],
                linewidth=LEGEND_LINEWIDTH,
                markersize=LEGEND_MARKERSIZE,
                markeredgewidth=MARKER_EDGEWIDTH,
                markeredgecolor=MARKER_EDGECOLOR,
                label=label,
            )
            handles.append(h)
            labels.append(label)

        # A wrapped legend fills columns; reorder so it reads across rows.
        if ncol < n_entries:
            handles = row_major_legend_items(handles, ncol)
            labels = row_major_legend_items(labels, ncol)

        ax.legend(
            handles,
            labels,
            loc="center",
            ncol=ncol,
            frameon=False,
            columnspacing=LEGEND_COLUMNSPACING,
            handlelength=LEGEND_HANDLELENGTH,
            handletextpad=LEGEND_HANDLETEXTPAD,
            borderaxespad=LEGEND_BORDERAXESPAD,
        )

        filename_tag = (
            args.filename_tag
            if args.filename_tag is not None
            else LASER_MODE_CONFIG[args.mode]["filename_tag"]
        )
        outname = f"{args.model}{filename_tag}_throughput_legend.pdf"
        output_path = os.path.join(args.outdir, outname)
        sns.despine(fig)
        save_legend_pdf(plt, output_path)
        plt.close(fig)

        print(f"Saved legend: {output_path}")


    # ------------------------------------------------------------
    # Generate Plots
    # ------------------------------------------------------------
    
    for metric_name in metric_names:
        if metric_name in TRADEOFF_SPECS:
            plot_tradeoff(metric_name)
        else:
            plot_metric(metric_name)

    save_legend_only()

if __name__ == "__main__":
    main()
