#!/usr/bin/env python3
"""Paper-ready time-breakdown figures for the LASER controlled A/B results.

Reads analyser outputs (per-step CSVs, paired JSON, summary JSON). For older
analyses whose paired JSON predates compressed-sidecar support, the
bytes-predicted comm marker is reconstructed from the preserved JSONL.gz
sidecars and the emitted per-step tables; raw sqlite traces are not needed.

Figures (all segments are MUTUALLY EXCLUSIVE interval states; each bar's
segments sum to step_wall_ms and the script asserts it, tol 0.1%):

  1  Grouped stacked bars: mean per-step exclusive decomposition,
     baseline vs LASER per config (--direction fwd|rev).
  2  Delta-step waterfall for the volume-bound config (gsm8k bs512),
     closing to the recorded residual.
  3  Paired per-step delta-CDF for gsm8k-bs512 and humaneval-bs256,
     both directions.

Outputs PDF+PNG (300 dpi, embedded TrueType fonts), a printed numbers
table (also saved), and draft captions with the required caveats.

Usage:
  # Overview of the four controlled-ab deepseek configs (legacy default):
  python plot_paper_breakdown.py [--direction fwd|rev] [--figures 1 2 3]

  # One shared key for every breakdown panel:
  python plot_paper_breakdown.py --legend-only --outdir writeup/profiling/figures

  # Complete figure set used by the profiling report and paper section:
  python plot_paper_breakdown.py --writeup --outdir writeup/profiling/figures

  # Per-config figures written into <config-dir>/figures/ (named by the
  # config directory, i.e. model/dataset/batch/m):
  python plot_paper_breakdown.py --config-dir \
      full-results/profiling/qwen-gsm8k-large-m30
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from utils.plot_style import (  # noqa: E402
    LEGEND_BORDERAXESPAD,
    LEGEND_COLUMNSPACING,
    LEGEND_HANDLETEXTPAD,
    MEDIUM_RCPARAMS,
    create_legend_canvas,
    row_major_legend_items,
    save_legend_pdf,
    set_plot_style,
)

ROOT = Path(__file__).resolve().parent / "controlled-ab"
PROFILING_ROOT = Path(__file__).resolve().parent / "full-results" / "profiling"
CONFIGS = [
    ("gsm8k\nbs32", "deepseek-gsm8k", True),
    ("gsm8k\nbs512", "deepseek-gsm8k-bs512", False),
    ("humaneval\nbs32", "deepseek-humaneval-bs32", True),
    ("humaneval\nbs256", "deepseek-humaneval-bs256", False),
]
CDF_CONFIGS = [
    ("gsm8k bs512", "deepseek-gsm8k-bs512", "#0072B2"),
    ("humaneval bs256", "deepseek-humaneval-bs256", "#E69F00"),
]
WATERFALL_CONFIG = "deepseek-gsm8k-bs512"

# Serving-selected configurations used consistently by both writeups.
WRITEUP_M_SELECTION = {"deepseek": 22, "qwen": 26, "mixtral": 5}
WRITEUP_BREAKDOWNS = [
    (
        "fig1a_deepseek_gsm8k_bs32_breakdown",
        f"deepseek-gsm8k-bs32-m{WRITEUP_M_SELECTION['deepseek']}",
        True,
    ),
    (
        "fig1b_deepseek_gsm8k_bs256_breakdown",
        f"deepseek-gsm8k-bs256-m{WRITEUP_M_SELECTION['deepseek']}",
        False,
    ),
    (
        "fig4a_qwen_gsm8k_bs256_breakdown",
        f"qwen-gsm8k-bs256-m{WRITEUP_M_SELECTION['qwen']}",
        False,
    ),
    (
        "fig4b_mixtral_gsm8k_bs256_breakdown",
        f"mixtral-gsm8k-bs256-m{WRITEUP_M_SELECTION['mixtral']}",
        False,
    ),
    (
        "fig5a_deepseek_humaneval_bs256_breakdown",
        f"deepseek-humaneval-bs256-m{WRITEUP_M_SELECTION['deepseek']}",
        False,
    ),
    (
        "fig5b_qwen_humaneval_bs256_breakdown",
        f"qwen-humaneval-bs256-m{WRITEUP_M_SELECTION['qwen']}",
        False,
    ),
    (
        "fig5c_mixtral_humaneval_bs256_breakdown",
        f"mixtral-humaneval-bs256-m{WRITEUP_M_SELECTION['mixtral']}",
        False,
    ),
    (
        "fig6a_qwen_gsm8k_bs32_breakdown",
        f"qwen-gsm8k-bs32-m{WRITEUP_M_SELECTION['qwen']}",
        True,
    ),
    (
        "fig6b_mixtral_gsm8k_bs32_breakdown",
        f"mixtral-gsm8k-bs32-m{WRITEUP_M_SELECTION['mixtral']}",
        True,
    ),
]

# Exclusive state lattice (bottom -> top). Sum over SEGMENTS == step_wall.
SEGMENTS = [
    (
        "compute_only_ms",
        "Expert compute (not overlapped)",
        dict(facecolor="#E69F00", edgecolor="white", hatch=None),
    ),
    (
        "comm_compute_overlap_ms",
        "Comm ∩ compute overlap",
        dict(facecolor="#56B4E9", edgecolor="#E69F00", hatch="//"),
    ),
    (
        "comm_only_ms",
        "Comm kernels (incl. spin-wait)",
        dict(facecolor="#0072B2", edgecolor="white", hatch=None),
    ),
    (
        "other_moe_excl_ms",
        "Routing + MoE glue",
        dict(facecolor="#009E73", edgecolor="white", hatch=None),
    ),
    (
        "gpu_idle_ms",
        "Idle / uncovered",
        dict(facecolor="#FFFFFF", edgecolor="#888888", hatch="xx"),
    ),
    (
        "non_moe_excl_ms",
        "Non-MoE",
        dict(facecolor="#BBBBBB", edgecolor="white", hatch=None),
    ),
]
SEG_KEYS = [key for key, _, _ in SEGMENTS]

# Project plotting style (utils/plot_style.py): Times New Roman, seaborn
# whitegrid paper theme, MEDIUM tick/label sizes, frameless legends saved as
# separate legend PDFs. Applied via apply_style() in main().
ANNOT_FONTSIZE = 13
TICK_ANNOT_FONTSIZE = 14


def apply_style() -> None:
    set_plot_style(
        plt,
        rc_params={
            **MEDIUM_RCPARAMS,
            "savefig.dpi": 300,
            "axes.titlesize": 22,
            "legend.fontsize": 16,
            "xtick.labelsize": 16,
            "ytick.labelsize": 18,
            "axes.labelsize": 22,
        },
    )


REPORT_LINES: list[str] = []


def report(line: str = "") -> None:
    REPORT_LINES.append(line)
    print(line)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def analysis_dir(config_dir: str | Path, direction: str) -> Path:
    base = Path(config_dir)
    if not base.is_absolute() and not base.exists():
        base = ROOT / config_dir
    return base / ("analysis" if direction == "fwd" else "analysis_reversed")


def load_steps_csv(path: Path) -> dict[str, list[dict]]:
    per_rank: dict[str, list[dict]] = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            per_rank[row["rank"]].append(row)
    for rows in per_rank.values():
        rows.sort(key=lambda r: int(r["step_id"]))
    return per_rank


def paired_step_rows(adir: Path) -> tuple[dict, list[tuple[dict, dict]]]:
    """(paired_json, aligned decode row pairs pooled over rank pairs),
    applying the recorded trims and rank pairing."""
    paired = json.loads((adir / "paired.json").read_text())
    steps_a = load_steps_csv(adir / "A.steps.csv")
    steps_b = load_steps_csv(adir / "B.steps.csv")
    trim_head = paired.get("trim_head", 0)
    trim_tail = paired.get("trim_tail", 0)
    pooled: list[tuple[dict, dict]] = []
    for pair in paired["rank_pairs"].values():
        rows_a = steps_a[pair["a_rank"]]
        rows_b = steps_b[pair["b_rank"]]
        end_a = len(rows_a) - trim_tail
        end_b = len(rows_b) - trim_tail
        rows_a = rows_a[trim_head:end_a]
        rows_b = rows_b[trim_head:end_b]
        n = min(len(rows_a), len(rows_b))
        if n != pair["aligned_steps"]:
            raise SystemExit(
                f"{adir}: aligned {n} != paired.json {pair['aligned_steps']}"
            )
        for i in range(n):
            if rows_a[i]["phase"] == "decode" and rows_b[i]["phase"] == "decode":
                pooled.append((rows_a[i], rows_b[i]))
    return paired, pooled


def _sidecar_window(rows: list[dict], forwards: list[dict], label: str) -> list[dict]:
    """Mirror the analyser's token-sequence alignment for an emitted rank."""
    real = [forward for forward in forwards if not forward["dummy"]]
    trace_tokens = [int(row["tokens"]) for row in rows]
    side_tokens = [int(forward["tokens"]) for forward in real]
    n = len(trace_tokens)
    matches = [
        offset
        for offset in range(len(side_tokens) - n + 1)
        if side_tokens[offset : offset + n] == trace_tokens
    ]
    if not matches:
        raise ValueError(f"{label}: no sidecar window matches {n} emitted steps")
    offset = matches[-1]
    return real[offset : offset + n]


def reconstruct_byte_predictions(adir: Path, paired: dict) -> list[float]:
    """Recover per-rank bytes-predicted Δcomm from step CSVs + sidecars.

    Some selected-m analyses reuse a baseline directory by symlink. The
    baseline sidecars were gzip-compressed after their owning cell completed,
    so old analyser runs omitted byte attribution even though all inputs were
    preserved. This implements the same formula as paired_compare().
    """
    from analyze_time_breakdown import load_sidecar_files

    suffix = "_r" if adir.name == "analysis_reversed" else ""
    config_dir = adir.parent
    sidecars_a = load_sidecar_files(
        str(config_dir / f"replay_base{suffix}" / "ht_sidecar")
    )
    sidecars_b = load_sidecar_files(
        str(config_dir / f"replay_laser{suffix}" / "ht_sidecar")
    )
    steps_a = load_steps_csv(adir / "A.steps.csv")
    steps_b = load_steps_csv(adir / "B.steps.csv")
    trim_head = int(paired.get("trim_head", 0))
    trim_tail = int(paired.get("trim_tail", 0))
    predictions = []

    for pair_tag, pair in paired["rank_pairs"].items():
        rank_a, rank_b = pair["a_rank"], pair["b_rank"]
        rows_a, rows_b = steps_a[rank_a], steps_b[rank_b]
        pid_a = int(rank_a.split(".", 1)[0].removeprefix("pid"))
        pid_b = int(rank_b.split(".", 1)[0].removeprefix("pid"))
        aligned_a = _sidecar_window(rows_a, sidecars_a[pid_a], rank_a)
        aligned_b = _sidecar_window(rows_b, sidecars_b[pid_b], rank_b)

        end_a = len(rows_a) - trim_tail
        end_b = len(rows_b) - trim_tail
        rows_a = rows_a[trim_head:end_a]
        rows_b = rows_b[trim_head:end_b]
        aligned_a = aligned_a[trim_head:end_a]
        aligned_b = aligned_b[trim_head:end_b]
        n = min(len(rows_a), len(rows_b))
        if n != pair["aligned_steps"]:
            raise ValueError(
                f"{pair_tag}: aligned {n} steps, expected {pair['aligned_steps']}"
            )

        byte_rows = [
            (side_a, side_b, row_a, row_b)
            for side_a, side_b, row_a, row_b in zip(
                aligned_a[:n], aligned_b[:n], rows_a[:n], rows_b[:n]
            )
            if row_a["phase"] == "decode" and row_b["phase"] == "decode"
        ]
        total_a_bytes = sum(row[0]["bytes_wire"] for row in byte_rows)
        total_a_comm = sum(float(row[2]["comm_active_ms"]) for row in byte_rows)
        if not byte_rows or not total_a_comm:
            raise ValueError(f"{pair_tag}: insufficient decode byte data")
        bandwidth_a = total_a_bytes / total_a_comm
        mean_d_bytes = np.mean(
            [row[1]["bytes_wire"] - row[0]["bytes_wire"] for row in byte_rows]
        )
        predictions.append(float(mean_d_bytes / bandwidth_a))
    return predictions


def byte_prediction(adir: Path, paired: dict) -> tuple[float, str]:
    """Return pooled bytes-predicted Δcomm and its artifact source."""
    stored = []
    for pair in paired["rank_pairs"].values():
        attr = pair.get("byte_attribution_decode") or {}
        value = attr.get("volume_predicted_d_comm_ms")
        if value is not None and np.isfinite(float(value)):
            stored.append(float(value))
    if len(stored) == len(paired["rank_pairs"]):
        return float(np.mean(stored)), "paired.json"
    try:
        reconstructed = reconstruct_byte_predictions(adir, paired)
    except (FileNotFoundError, KeyError, ValueError) as error:
        report(f"[byte-prediction unavailable] {adir}: {error}")
        return float("nan"), "unavailable"
    return float(np.mean(reconstructed)), "step CSV + sidecar"


def seg_matrix(rows: list[dict]) -> np.ndarray:
    """[n_steps, n_segments] exclusive segment values + wall assertion.

    Older per-step CSVs (analyses generated before 2026-08-11 ~12:30) lack
    the explicit other_moe_excl_ms / non_moe_excl_ms columns. Their SUM is
    exactly wall − comm_only − overlap − compute_only − gpu_idle; the split
    uses the non-MoE union as the non_moe_excl estimate (non-MoE ops almost
    never overlap MoE states; validated ≪1 % on regenerated analyses) and
    assigns the remainder to other_moe_excl, so the exclusive-sum assertion
    still holds exactly by construction."""

    def row_values(r: dict) -> list[float]:
        if "other_moe_excl_ms" in r and r["other_moe_excl_ms"] != "":
            return [float(r[k]) for k in SEG_KEYS]
        wall = float(r["step_wall_ms"])
        comm_only = float(r["comm_only_ms"])
        overlap = float(r["comm_compute_overlap_ms"])
        compute_only = float(r["compute_only_ms"])
        idle = float(r["gpu_idle_ms"])
        remainder = max(wall - comm_only - overlap - compute_only - idle, 0.0)
        non_moe_est = min(float(r["non_moe_ms"]), remainder)
        out = {
            "compute_only_ms": compute_only,
            "comm_compute_overlap_ms": overlap,
            "comm_only_ms": comm_only,
            "other_moe_excl_ms": remainder - non_moe_est,
            "gpu_idle_ms": idle,
            "non_moe_excl_ms": non_moe_est,
        }
        return [out[k] for k in SEG_KEYS]

    values = np.array([row_values(r) for r in rows], dtype=float)
    wall = np.array([float(r["step_wall_ms"]) for r in rows])
    err = np.abs(values.sum(axis=1) - wall)
    rel = err / np.maximum(wall, 1e-9)
    if rel.max() > 1e-3:
        raise SystemExit(
            f"exclusive segments do not sum to step_wall: max rel err "
            f"{rel.max():.2e} (step {int(np.argmax(rel))})"
        )
    return values


def decode_group_sums(summary: dict, run_label: str) -> tuple[dict, int]:
    """Pooled decode-class OTHER_MOE group sums (ms) + steps for one run."""
    groups: dict[str, float] = defaultdict(float)
    steps = 0
    for tag, classes in summary["ranks"].items():
        if not tag.startswith(run_label + "/"):
            continue
        decode = classes.get("decode")
        if not decode:
            continue
        steps += decode["steps"]
        for key, value in decode["moe_breakdown_sum_ms"].items():
            groups[key] += value
        groups["_dummy_interstice"] += decode["dummy_moe_ms"] + decode["interstice_ms"]
    return groups, steps


# ---------------------------------------------------------------------------
# Figure 1: grouped exclusive stacked bars
# ---------------------------------------------------------------------------


def figure1(
    direction: str, outdir: Path, configs=None, out_name: str | None = None
) -> None:
    configs = configs if configs is not None else CONFIGS
    out_name = out_name or f"fig1_breakdown_{direction}"
    report(f"\n===== Figure 1 (direction={direction}) =====")
    width = max(3.6 + 2.4 * len(configs), 6.0)
    fig, ax = plt.subplots(figsize=(min(width, 14.0), 6.0), layout="constrained")
    group_width, bar_width = 1.0, 0.34
    bar_ticks, bar_ticklabels = [], []
    group_centers, group_names = [], []
    legend_done = False

    for gi, (label, config_dir, is_small) in enumerate(configs):
        adir = analysis_dir(config_dir, direction)
        paired, pooled = paired_step_rows(adir)
        summary = json.loads((adir / "summary.json").read_text())
        x0 = gi * group_width
        group_centers.append(x0 + (bar_width + 0.06) / 2)
        group_names.append(label.replace("\n", " "))
        pred_dcomm, pred_source = byte_prediction(adir, paired)

        for ri, run_label in enumerate(("A", "B")):
            rows = [pair[0 if run_label == "A" else 1] for pair in pooled]
            values = seg_matrix(rows)
            means = values.mean(axis=0)
            wall = np.array([float(r["step_wall_ms"]) for r in rows])
            ci95 = 1.96 * wall.std(ddof=1) / np.sqrt(len(wall))
            x = x0 + ri * (bar_width + 0.06)
            bottom = 0.0
            seg_tops = {}
            for si, (key, seg_label, style) in enumerate(SEGMENTS):
                height = means[si]
                ax.bar(
                    x,
                    height,
                    bar_width,
                    bottom=bottom,
                    label=seg_label if not legend_done else None,
                    linewidth=0.6,
                    **style,
                )
                # Routing sub-hatch inside "Routing + MoE glue" for the
                # small-batch groups: proportional to summed kernel time.
                if key == "other_moe_excl_ms" and is_small:
                    groups, steps = decode_group_sums(summary, run_label)
                    routing_pool = groups.get("moe_routing", 0.0)
                    glue_pool = sum(
                        v
                        for k, v in groups.items()
                        if k.startswith("moe_")
                        and k != "moe_routing"
                        and not k.startswith("moe_breakdown")
                    ) + groups.get("moe_layout", 0.0)
                    denom = routing_pool + glue_pool
                    frac = routing_pool / denom if denom else 0.0
                    ax.bar(
                        x,
                        height * frac,
                        bar_width,
                        bottom=bottom,
                        facecolor="#009E73",
                        edgecolor="white",
                        hatch="..",
                        linewidth=0.6,
                        label=(
                            "Routing sub-portion (of glue segment)"
                            if not legend_done
                            else None
                        ),
                    )
                seg_tops[key] = (bottom, bottom + height)
                bottom += height
            legend_done = True
            ax.errorbar(
                x,
                bottom,
                yerr=ci95,
                fmt="none",
                ecolor="black",
                elinewidth=0.9,
                capsize=2.0,
            )
            # Bytes-predicted comm tick on every supported LASER bar.
            if run_label == "B" and np.isfinite(pred_dcomm):
                rows_a = [pair[0] for pair in pooled]
                a_comm_active = np.mean([float(r["comm_active_ms"]) for r in rows_a])
                # comm-active is the union represented by the adjacent
                # overlap + comm-only bands, so anchor its predicted height
                # at the bottom of the overlap band.
                y0, _y1 = seg_tops["comm_compute_overlap_ms"]
                y_tick = y0 + max(a_comm_active + pred_dcomm, 0.0)
                ax.plot(
                    [x - bar_width / 2, x + bar_width / 2],
                    [y_tick, y_tick],
                    color="black",
                    linewidth=1.2,
                    linestyle=(0, (2, 1)),
                )
            name = "Baseline" if run_label == "A" else "LASER"
            bar_ticks.append(x)
            bar_ticklabels.append(name)
            report(
                f"Fig1[{direction}] {config_dir} {name}: n={len(rows)} "
                f"wall={wall.mean():.3f}±{ci95:.3f} | "
                + " ".join(
                    f"{SEG_KEYS[si]}={means[si]:.3f}" for si in range(len(SEG_KEYS))
                )
            )
        if np.isfinite(pred_dcomm):
            report(
                f"Fig1[{direction}] {config_dir}: bytes-predicted "
                f"d_comm tick = {pred_dcomm:+.3f} ms "
                f"({pred_source})"
            )

    ax.set_xticks(bar_ticks)
    ax.set_xticklabels(bar_ticklabels, fontsize=TICK_ANNOT_FONTSIZE)
    for center, name in zip(group_centers, group_names):
        ax.annotate(
            name,
            xy=(center, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -42),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=18,
        )
    ax.set_ylabel("Mean decode step time (ms)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.04)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    save(fig, outdir, out_name)


def save_breakdown_legend(outdir: Path, out_name: str = "breakdown_legend") -> None:
    """Save one standalone key shared by all breakdown panels."""
    legend_fig, legend_ax = create_legend_canvas(plt)
    legend_fig.set_size_inches(13.3, 1.8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, linewidth=0.8, **style) for _, _, style in SEGMENTS
    ]
    labels = [
        "Expert compute only",
        "Comm ∩ compute",
        "Comm only (incl. spin-wait)",
        "Routing + MoE glue",
        "Idle / uncovered",
        "Non-MoE",
    ]
    handles.extend(
        [
            plt.Rectangle(
                (0, 0),
                1,
                1,
                facecolor="#009E73",
                edgecolor="white",
                hatch="..",
                linewidth=0.8,
            ),
            Line2D([0], [0], color="black", linewidth=1.2, linestyle=(0, (2, 1))),
        ]
    )
    labels.extend(
        [
            "Routing kernels (sub-band)",
            "Bytes-predicted comm",
        ]
    )
    ncol = 4
    handles = row_major_legend_items(handles, ncol)
    labels = row_major_legend_items(labels, ncol)
    legend_ax.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        columnspacing=LEGEND_COLUMNSPACING,
        handletextpad=LEGEND_HANDLETEXTPAD,
        borderaxespad=LEGEND_BORDERAXESPAD,
    )
    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"{out_name}.pdf"
    png_path = outdir / f"{out_name}.png"
    save_legend_pdf(plt, pdf_path)
    legend_fig.savefig(png_path, dpi=300, bbox_inches=None, pad_inches=0.0)
    plt.close(legend_fig)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")


# ---------------------------------------------------------------------------
# Figure 2: waterfall
# ---------------------------------------------------------------------------


def figure2(
    direction: str,
    outdir: Path,
    config_dir: str | None = None,
    title_label: str | None = None,
    out_name: str | None = None,
) -> None:
    config_dir = config_dir or WATERFALL_CONFIG
    title_label = title_label or "gsm8k bs512"
    out_name = out_name or f"fig2_waterfall_{direction}"
    report(f"\n===== Figure 2 waterfall ({config_dir}, {direction}) =====")
    adir = analysis_dir(config_dir, direction)
    paired, pooled = paired_step_rows(adir)
    summary = json.loads((adir / "summary.json").read_text())
    pairs = list(paired["rank_pairs"].values())

    def delta(key: str) -> float:
        return float(np.mean([p["delta_stats_decode"][key]["mean"] for p in pairs]))

    rows_a = [p[0] for p in pooled]
    rows_b = [p[1] for p in pooled]
    start = float(np.mean([float(r["step_wall_ms"]) for r in rows_a]))
    end = float(np.mean([float(r["step_wall_ms"]) for r in rows_b]))
    d_wall = delta("wall")

    groups_a, steps_a = decode_group_sums(summary, "A")
    groups_b, steps_b = decode_group_sums(summary, "B")
    d_routing = (
        groups_b.get("moe_routing", 0.0) / steps_b
        - groups_a.get("moe_routing", 0.0) / steps_a
    )
    d_other_excl = delta("other_moe_excl")
    terms = [
        ("Δ comm kernels\n(exposed)", delta("comm_only"), "#0072B2"),
        ("Δ overlap:\nSM-contention relief", delta("comm_compute_overlap"), "#56B4E9"),
        ("Δ expert compute\n(not overlapped)", delta("compute_only"), "#E69F00"),
        ("LASER routing\nkernel cost", d_routing, "#009E73"),
        ("Δ MoE glue\n(rest)", d_other_excl - d_routing, "#66C2A4"),
        ("Δ idle /\nuncovered", delta("gpu_idle"), "#AAAAAA"),
        ("Δ non-MoE\n(validity)", delta("non_moe_excl"), "#DDDDDD"),
    ]
    residual = d_wall - sum(v for _, v, _ in terms)
    if abs(residual) > 0.02:
        raise SystemExit(f"waterfall does not close: residual {residual:.4f}")
    if abs((start + d_wall) - end) > 0.02:
        raise SystemExit("start + d_wall != end")

    report(
        f"start (baseline) = {start:.3f} ms; end (LASER) = {end:.3f} ms; "
        f"d_wall = {d_wall:+.3f}"
    )
    for name, value, _ in terms:
        report(f"  {name.replace(chr(10), ' '):<38} {value:+7.3f} ms")
    report(f"  {'residual':<38} {residual:+7.3f} ms")

    fig, ax = plt.subplots(figsize=(7.5, 6.0), layout="constrained")
    positions = np.arange(len(terms) + 2)
    cumulative = start
    span = abs(d_wall)
    ax.bar(0, start, 0.62, color="#888888", edgecolor="white")
    ax.text(
        0,
        start + 0.05 * span,
        f"{start:.1f}",
        ha="center",
        fontsize=TICK_ANNOT_FONTSIZE,
    )
    for i, (name, value, color) in enumerate(terms, start=1):
        bottom = cumulative + min(value, 0.0)
        ax.bar(i, abs(value), 0.62, bottom=bottom, color=color, edgecolor="white")
        above = value > 0
        ax.text(
            i,
            cumulative + value + (0.04 if above else -0.10) * span,
            f"{value:+.1f}",
            ha="center",
            fontsize=ANNOT_FONTSIZE,
        )
        cumulative += value
    ax.bar(len(terms) + 1, end, 0.62, color="#444444", edgecolor="white")
    ax.text(
        len(terms) + 1,
        end + 0.05 * span,
        f"{end:.1f}",
        ha="center",
        fontsize=TICK_ANNOT_FONTSIZE,
    )
    ax.axhline(start, color="gray", linewidth=0.5, linestyle=":")
    ax.axhline(end, color="gray", linewidth=0.5, linestyle=":")
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["Baseline", *[t[0] for t in terms], "LASER"],
        rotation=38,
        ha="right",
        fontsize=13,
    )
    ax.set_ylabel("Mean decode step time (ms)")
    # Zoom to the transition region (endpoint bars are clipped; their labels
    # carry the absolute values — say so in the caption).
    lo = min(start, end) - 0.30 * abs(d_wall)
    hi = max(start, end) + 0.18 * abs(d_wall)
    ax.set_ylim(lo, hi)
    ax.set_title(
        f"{title_label} ({direction}); residual {residual:+.3f} ms",
        fontsize=18,
    )
    save(fig, outdir, out_name)


# ---------------------------------------------------------------------------
# Figure 3: paired per-step delta CDF
# ---------------------------------------------------------------------------


def figure3(outdir: Path, cdf_configs=None, out_name: str = "fig3_delta_cdf") -> None:
    cdf_configs = cdf_configs if cdf_configs is not None else CDF_CONFIGS
    report("\n===== Figure 3 delta-CDF =====")
    fig, ax = plt.subplots(figsize=(7.0, 5.2), layout="constrained")
    for label, config_dir, color in cdf_configs:
        for direction, alpha, style in (("fwd", 1.0, "-"), ("rev", 0.55, "--")):
            adir = analysis_dir(config_dir, direction)
            paired, pooled = paired_step_rows(adir)
            deltas = np.array(
                [float(b["step_wall_ms"]) - float(a["step_wall_ms"]) for a, b in pooled]
            )
            # Cross-check against the paired JSON.
            recorded = np.mean(
                [
                    p["delta_stats_decode"]["wall"]["mean"]
                    for p in paired["rank_pairs"].values()
                ]
            )
            if abs(deltas.mean() - recorded) > max(0.001 * abs(recorded), 0.02):
                raise SystemExit(
                    f"{config_dir} {direction}: CDF mean {deltas.mean():.4f} "
                    f"!= paired {recorded:.4f}"
                )
            xs = np.sort(deltas)
            ys = np.arange(1, len(xs) + 1) / len(xs)
            frac = float((deltas < 0).mean())
            ax.plot(
                xs,
                ys,
                color=color,
                alpha=alpha,
                linestyle=style,
                linewidth=2.2,
                label=f"{label} {direction} ({frac:.1%} faster)",
            )
            report(
                f"Fig3 {label} {direction}: n={len(deltas)} "
                f"mean={deltas.mean():+.3f} ms, faster on {frac:.2%}"
            )
    ax.axvline(0, color="black", linewidth=1.0)
    ax.set_xlabel("Per-step Δ step time, LASER − baseline (ms)")
    ax.set_ylabel("Fraction of steps")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, fontsize=14, loc="upper left")
    save(fig, outdir, out_name)


# ---------------------------------------------------------------------------


def save(fig, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = outdir / f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        print(f"Saved: {path}")
    plt.close(fig)


MODEL_MOE_LAYERS = 27  # deepseek-moe-16b (config constant, not a result)


def routing_launches_per_layer_step(adir: Path, label: str) -> float:
    """Routing kernel launches per (layer, step) from the kernel map."""
    kmap = json.loads((adir / f"{label}.kernel_map.json").read_text())
    launches = sum(
        row["count"]
        for row in kmap["observed"]
        if row["group"] == "moe_routing" and row["location"] == "step"
    )
    summary = json.loads((adir / "summary.json").read_text())
    steps = sum(
        classes[name]["steps"]
        for tag, classes in summary["ranks"].items()
        if tag.startswith(label + "/")
        for name in ("decode", "prefill")
        if name in classes
    )
    return launches / max(steps * MODEL_MOE_LAYERS, 1)


def captions(direction: str, outdir: Path) -> None:
    # Coverage + exclusion magnitudes for the caption, from the analyser
    # outputs (never retyped).
    adir = analysis_dir("deepseek-gsm8k", direction)
    summary = json.loads((adir / "summary.json").read_text())
    routing_a = routing_launches_per_layer_step(adir, "A")
    routing_b = routing_launches_per_layer_step(adir, "B")
    diag = summary["reports"][0]["interval"]["diagnostics"]
    attributed = 1.0 - diag["unattributed_fraction"]
    fallback = diag["rule_fallback_ms"]
    n_assert = len(diag["assertion_errors"])
    excl = []
    for _, config_dir, _ in CONFIGS:
        s = json.loads(
            (analysis_dir(config_dir, direction) / "summary.json").read_text()
        )
        total = 0.0
        for tag, classes in s["ranks"].items():
            d = classes.get("decode")
            if d:
                total += d["dummy_moe_ms"] + d["interstice_ms"]
        excl.append(f"{config_dir.split('-', 1)[1]}: {total:.0f} ms")
    text = f"""# Draft captions ({direction})

**Figure 1.** Mean per-step decode-time decomposition into mutually
exclusive interval states (segments sum to the measured step wall; asserted
to 0.1%), baseline top-k vs. LASER comm-aware routing under step-identical
forced-token replay ({direction} direction; ranks pooled, n per bar printed
in the numbers table; error bars: 95% CI of the per-step mean). "Comm
kernels (incl. spin-wait)": DeepEP HT dispatch/combine kernels spin-wait on
the peer, so kernel time = transfer + wait. Shared-expert GEMMs are expert
compute that by design executes inside the combine window, hence they
appear largely in the overlap segment — intended, not a classification
artifact. The dotted tick across each LASER bar marks the predicted top of the
full comm-active stack (overlap + comm-only), using the sidecar byte-volume
change at baseline effective bandwidth.
Hatched sub-portion of the routing+glue segment (small-batch groups):
routing kernels, allocated proportionally to summed kernel time — the
GPU-side marker of the host-routing mechanism (measured
{routing_a:.1f} routing-kernel launches per MoE layer-step for the
baseline vs. {routing_b:.1f} for LASER, from the kernel-map artifact). Dummy DP
forwards and between-step (interstice) work are excluded from all bars
(total excluded GPU time per config: {"; ".join(excl)}). Kernel
classification covers {attributed:.2%} of GPU time (fallback {fallback:.1f}
ms, {n_assert} interval-sanity violations); validity gates passed:
step-identical replay, Δnon-MoE ≈ 0, zero preemptions.

**Figure 2.** Waterfall of the mean per-step time change (LASER −
baseline) for the volume-bound config (gsm8k, 512 seqs/rank, {direction}),
from the zero-residual exact accounting of the paired analysis. The y-axis
is zoomed to the transition region; the Baseline/LASER endpoint bars are
clipped and their labels carry the absolute step times. The LASER
routing-kernel cost appears as its own positive term; "SM-contention
relief" is the shrinkage of the comm∩compute overlap window, where the
concurrently running DeepEP kernels compete with expert GEMMs for SMs.
Δnon-MoE ≈ 0 is the experiment's validity check, and the printed residual
is the accounting closure.

**Figure 3.** Empirical CDF of per-step paired Δ step-wall for the two
large-batch configs, forward (solid) and reversed (dashed) replay
directions. Negative = LASER faster; annotations give the fraction of
steps improved. Steps are index-paired under step-identical replay, ranks
pooled.
"""
    path = outdir / f"captions_{direction}.md"
    path.write_text(text, encoding="utf-8")
    print(f"Saved: {path}")


def per_config_figures(config_dir: Path) -> None:
    """All figures for ONE config, written into <config-dir>/figures/ and
    named after the config (model-dataset-batch-m)."""
    label = config_dir.name
    outdir = config_dir / "figures"
    is_small = "small" in label or "bs32" in label
    for direction in ("fwd", "rev"):
        if not (analysis_dir(config_dir, direction) / "paired.json").exists():
            print(f"[skip] {label} {direction}: no paired.json")
            continue
        REPORT_LINES.clear()
        figure1(
            direction,
            outdir,
            configs=[(label.replace("-", " "), str(config_dir), is_small)],
            out_name=f"{label}_breakdown_{direction}",
        )
        figure2(
            direction,
            outdir,
            config_dir=str(config_dir),
            title_label=label.replace("-", " "),
            out_name=f"{label}_waterfall_{direction}",
        )
        (outdir / f"{label}_numbers_{direction}.txt").write_text(
            "\n".join(REPORT_LINES) + "\n", encoding="utf-8"
        )
    save_breakdown_legend(outdir)
    REPORT_LINES.clear()
    figure3(
        outdir,
        cdf_configs=[(label.replace("-", " "), str(config_dir), "#0072B2")],
        out_name=f"{label}_delta_cdf",
    )


def writeup_figures(outdir: Path) -> None:
    """Regenerate the report/paper figures at the selected m per model."""
    REPORT_LINES.clear()
    for out_name, config_name, is_small in WRITEUP_BREAKDOWNS:
        config_dir = PROFILING_ROOT / config_name
        figure1(
            "fwd",
            outdir,
            configs=[(config_name.replace("-", " "), str(config_dir), is_small)],
            out_name=out_name,
        )
    save_breakdown_legend(outdir)

    for out_name, config_name in (
        (
            "fig2_deepseek_gsm8k_bs256_waterfall",
            f"deepseek-gsm8k-bs256-m{WRITEUP_M_SELECTION['deepseek']}",
        ),
        (
            "fig3_deepseek_humaneval_bs256_waterfall",
            f"deepseek-humaneval-bs256-m{WRITEUP_M_SELECTION['deepseek']}",
        ),
    ):
        figure2(
            "fwd",
            outdir,
            config_dir=str(PROFILING_ROOT / config_name),
            title_label=config_name.replace("-", " "),
            out_name=out_name,
        )

    for out_name, config_name, color in (
        (
            "fig7a_deepseek_gsm8k_bs256_cdf",
            f"deepseek-gsm8k-bs256-m{WRITEUP_M_SELECTION['deepseek']}",
            "#0072B2",
        ),
        (
            "fig7b_qwen_humaneval_bs256_cdf",
            f"qwen-humaneval-bs256-m{WRITEUP_M_SELECTION['qwen']}",
            "#E69F00",
        ),
    ):
        figure3(
            outdir,
            cdf_configs=[
                (
                    config_name.replace("-", " "),
                    str(PROFILING_ROOT / config_name),
                    color,
                )
            ],
            out_name=out_name,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=("fwd", "rev"), default="fwd")
    parser.add_argument("--figures", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--outdir", type=Path, default=Path("plots/paper"))
    parser.add_argument(
        "--legend-only",
        action="store_true",
        help="Write one shared breakdown legend to --outdir and exit.",
    )
    parser.add_argument(
        "--writeup",
        action="store_true",
        help="Regenerate the complete report/paper figure set at the selected m.",
    )
    parser.add_argument(
        "--config-dir",
        action="append",
        type=Path,
        default=None,
        help="Generate per-config figures into "
        "<config-dir>/figures/ (repeatable; overrides the "
        "legacy overview mode).",
    )
    args = parser.parse_args()
    apply_style()

    if args.legend_only:
        save_breakdown_legend(args.outdir)
        return

    if args.writeup:
        writeup_figures(args.outdir)
        return

    if args.config_dir:
        for config_dir in args.config_dir:
            per_config_figures(config_dir.resolve())
        return

    if 1 in args.figures:
        figure1(args.direction, args.outdir)
        save_breakdown_legend(args.outdir)
    if 2 in args.figures:
        figure2(args.direction, args.outdir)
    if 3 in args.figures:
        figure3(args.outdir)
    captions(args.direction, args.outdir)
    numbers = args.outdir / f"numbers_{args.direction}.txt"
    numbers.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")
    print(f"Saved: {numbers}")


if __name__ == "__main__":
    main()
