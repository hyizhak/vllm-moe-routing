"""Render the timeline figure for a monitored LASER tuner run.

Joins the timestamped streams produced by run_tuner_monitored.py on wall
clock and draws stacked, time-aligned panels:

  arm strip        applied tuner arm per DP rank (categorical lanes)
  throughput       generation + prompt tokens/s (/metrics counter rates)
  latency          interval mean TTFT + inter-token latency (histograms)
  queue            running + waiting requests
  load imbalance   max/mean EP-rank load (global: rank_counts summed
                   across DP workers) + per-expert imbalance
  remote fraction  fraction of assignments landing off-rank (per-rank
                   faint, assignment-weighted mean bold)
  token fan-out    mean distinct EP ranks per token

The applied arm is also shaded behind every metric panel (rank-0 view),
so cause (arm switch) lines up visually with effect (metric shifts).
Load-phase boundaries from run_meta.json are drawn as vertical rules.

Usage:
  python experiments/plot_tuner_timeline.py --run-dir <dir> [--out fig.png]
  python experiments/plot_tuner_timeline.py --synthetic  # render demo data

Colors are the pre-validated reference categorical palette from the
dataviz method (worst adjacent CVD deltaE 24.2 in this fixed slot
order). Metric series use slots 1-4; arm identities use slots 5-8 so
band fills can never be confused with series strokes. Low-contrast
slots rely on direct labels (relief rule).
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Reference palette (light mode), fixed slot order — see dataviz skill.
SLOT = {
    1: "#2a78d6",  # blue
    2: "#1baf7a",  # aqua
    3: "#eda100",  # yellow
    4: "#008300",  # green
    5: "#4a3aa7",  # violet
    6: "#e34948",  # red
    7: "#e87ba4",  # magenta
    8: "#eb6834",  # orange
}
ARM_SLOTS = (5, 6, 7, 8)  # arm i -> SLOT[ARM_SLOTS[i]]; >4 arms fold to gray
ARM_OTHER = "#9a9891"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#7a786f"
GRID = "#e8e7e3"
SURFACE = "#fcfcfb"
REF_LINE = "#b7b5ad"


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn tail line from a killed process
    return records


def rank_files(run_dir: Path, stem: str) -> dict[int, Path]:
    """Map rank -> file for `<stem>` / `<stem>.rankN` layouts."""
    out: dict[int, Path] = {}
    base = run_dir / stem
    if base.exists():
        out[0] = base
    for path in run_dir.glob(f"{stem}.rank*"):
        try:
            out[int(path.suffix.replace(".rank", ""))] = path
        except ValueError:
            continue
    return dict(sorted(out.items()))


def load_run(run_dir: Path) -> dict:
    meta = {}
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    poll_path = run_dir / "metrics_poll.jsonl"
    poll = read_jsonl(poll_path) if poll_path.exists() else []
    stats = {
        rank: read_jsonl(path)
        for rank, path in rank_files(run_dir, "routing_stats.jsonl").items()
    }
    tuner = {
        rank: read_jsonl(path)
        for rank, path in rank_files(run_dir, "tuner_epochs.jsonl").items()
    }
    return {"meta": meta, "poll": poll, "stats": stats, "tuner": tuner}


# ----------------------------------------------------------------------
# Derivations
# ----------------------------------------------------------------------


def _rate(t: np.ndarray, cum: np.ndarray) -> np.ndarray:
    """Per-second rate from cumulative counter samples (len n -> n-1)."""
    dt = np.diff(t)
    dv = np.diff(cum)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(dt > 0, dv / dt, np.nan)
    rate[dv < 0] = np.nan  # counter reset
    return rate


def _interval_mean(t: np.ndarray, h_sum: np.ndarray, h_count: np.ndarray) -> np.ndarray:
    ds = np.diff(h_sum)
    dc = np.diff(h_count)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(dc > 0, ds / dc, np.nan)
    mean[(ds < 0) | (dc < 0)] = np.nan
    return mean


def derive_poll(poll: list[dict]) -> dict:
    if len(poll) < 2:
        return {}
    t = np.array([r["t"] for r in poll], dtype=float)

    def counter(name: str) -> np.ndarray:
        return np.array(
            [r.get("counters", {}).get(name, np.nan) for r in poll],
            dtype=float,
        )

    def gauge(name: str) -> np.ndarray:
        return np.array(
            [r.get("gauges", {}).get(name, np.nan) for r in poll], dtype=float
        )

    def hist(name: str, field: str) -> np.ndarray:
        return np.array(
            [r.get("hist", {}).get(name, {}).get(field, np.nan) for r in poll],
            dtype=float,
        )

    tm = 0.5 * (t[1:] + t[:-1])
    out = {
        "t": t,
        "tm": tm,
        "gen_tps": _rate(t, counter("vllm:generation_tokens_total")),
        "prompt_tps": _rate(t, counter("vllm:prompt_tokens_total")),
        "running": gauge("vllm:num_requests_running"),
        "waiting": gauge("vllm:num_requests_waiting"),
    }
    itl = "vllm:inter_token_latency_seconds"
    if not np.isfinite(hist(itl, "count")).any():
        itl = "vllm:time_per_output_token_seconds"  # older metric name
    out["ttft_ms"] = 1e3 * _interval_mean(
        t,
        hist("vllm:time_to_first_token_seconds", "sum"),
        hist("vllm:time_to_first_token_seconds", "count"),
    )
    out["itl_ms"] = 1e3 * _interval_mean(t, hist(itl, "sum"), hist(itl, "count"))
    return out


def derive_stats(stats: dict[int, list[dict]], bin_s: float) -> dict:
    """Time-bucket every rank's interval records onto one grid; sum
    rank_counts across DP workers for the global per-EP-rank load."""
    all_records = [
        (rank, r)
        for rank, records in stats.items()
        for r in records
        if r.get("t") is not None
    ]
    if not all_records:
        return {}
    times = np.array([r["t"] for _, r in all_records])
    t_lo, t_hi = float(times.min()), float(times.max())
    # Widen the bin to the observed per-rank sampling cadence, or slow
    # steps leave alternating empty bins and the lines shred into dashes.
    dts = [
        float(np.median(np.diff([r["t"] for r in records])))
        for records in stats.values()
        if len(records) > 3
    ]
    if dts:
        bin_s = max(bin_s, 1.25 * max(dts))
    nbins = max(1, int(math.ceil((t_hi - t_lo) / bin_s)) + 1)
    edges = t_lo + bin_s * np.arange(nbins + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])

    ep_size = max(int(r.get("ep_size", 1) or 1) for _, r in all_records)
    rank_counts = np.zeros((nbins, ep_size))
    assignments = np.zeros(nbins)
    tokens = np.zeros(nbins)
    fanout_sum = np.zeros(nbins)
    remote_w = np.zeros(nbins)
    remote_wsum = np.zeros(nbins)
    exp_imb_w = np.zeros(nbins)
    exp_imb_wsum = np.zeros(nbins)

    per_rank_remote: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for rank, records in stats.items():
        rt = np.array([r["t"] for r in records], dtype=float)
        rr = np.array(
            [
                r["remote_frac"] if r.get("remote_frac") is not None else np.nan
                for r in records
            ],
            dtype=float,
        )
        per_rank_remote[rank] = (rt, rr)

    for _rank, r in all_records:
        idx = min(int((r["t"] - t_lo) / bin_s), nbins - 1)
        rc = r.get("rank_counts") or []
        rank_counts[idx, : len(rc)] += np.asarray(rc, dtype=float)
        a = float(r.get("assignments") or 0.0)
        assignments[idx] += a
        tok = float(r.get("routed_tokens") or 0.0)
        tokens[idx] += tok
        if r.get("token_fanout_mean") is not None and tok > 0:
            fanout_sum[idx] += r["token_fanout_mean"] * tok
        if r.get("remote_frac") is not None and a > 0:
            remote_w[idx] += r["remote_frac"] * a
            remote_wsum[idx] += a
        if r.get("expert_imbalance") is not None and a > 0:
            exp_imb_w[idx] += r["expert_imbalance"] * a
            exp_imb_wsum[idx] += a

    with np.errstate(divide="ignore", invalid="ignore"):
        totals = rank_counts.sum(axis=1)
        rank_imb = np.where(
            totals > 0,
            rank_counts.max(axis=1) * ep_size / totals,
            np.nan,
        )
        fanout = np.where(tokens > 0, fanout_sum / tokens, np.nan)
        remote = np.where(remote_wsum > 0, remote_w / remote_wsum, np.nan)
        exp_imb = np.where(exp_imb_wsum > 0, exp_imb_w / exp_imb_wsum, np.nan)

    return {
        "t": centers,
        "rank_imbalance": rank_imb,
        "expert_imbalance": exp_imb,
        "remote_frac": remote,
        "fanout": fanout,
        "ep_size": ep_size,
        "per_rank_remote": per_rank_remote,
        "empty": totals <= 0,
    }


def arm_segments(records: list[dict]) -> list[tuple[float, float, str]]:
    """Contiguous (t_start, t_end, arm_label) runs from stats or tuner
    records carrying an arm label."""
    points = [
        (r["t"], r.get("arm_label") or r.get("strategy"))
        for r in records
        if r.get("t") is not None
        and (r.get("arm_label") or r.get("strategy")) is not None
    ]
    if not points:
        return []
    points.sort()
    segments = []
    start_t, label = points[0]
    last_t = points[0][0]
    for t, lab in points[1:]:
        if lab != label:
            segments.append((start_t, t, label))
            start_t, label = t, lab
        last_t = t
    segments.append((start_t, last_t, label))
    return [(a, b, lab) for a, b, lab in segments if b > a]


def collect_arm_labels(run: dict) -> list[str]:
    labels: list[str] = []
    for records in list(run["stats"].values()) + list(run["tuner"].values()):
        for r in records:
            lab = r.get("arm_label") or r.get("strategy")
            if lab is not None and lab not in labels:
                labels.append(lab)
    return labels


def arm_color(label: str, labels: list[str]) -> str:
    try:
        idx = labels.index(label)
    except ValueError:
        return ARM_OTHER
    if idx < len(ARM_SLOTS):
        return SLOT[ARM_SLOTS[idx]]
    return ARM_OTHER


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------


def style_axis(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_2, labelsize=8.5, length=3)


def panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=10, color=INK, pad=4, fontweight="semibold")


def end_label(ax, x, y, text: str, color: str) -> None:
    """Direct label at the last finite point: colored key dash + ink text."""
    finite = np.isfinite(np.asarray(y, dtype=float))
    if not finite.any():
        return
    i = np.where(finite)[0][-1]
    ax.annotate(
        text,
        xy=(x[i], y[i]),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        color=INK_2,
        va="center",
        annotation_clip=False,
    )
    ax.plot([x[i]], [y[i]], marker="o", ms=4, color=color, zorder=5, clip_on=False)


def legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if len(labels) >= 2:
        ax.legend(
            handles,
            labels,
            loc="upper left",
            fontsize=8,
            frameon=False,
            labelcolor=INK_2,
            handlelength=1.4,
            borderaxespad=0.2,
            ncols=min(len(labels), 4),
        )


def shade_arms(ax, segments, labels, x0) -> None:
    for t_a, t_b, lab in segments:
        ax.axvspan(
            (t_a - x0) / 60.0,
            (t_b - x0) / 60.0,
            color=arm_color(lab, labels),
            alpha=0.10,
            linewidth=0,
            zorder=0,
        )


def draw_phases(ax, phases, x0, label_rates=False) -> None:
    for phase in phases:
        t_start = phase.get("t_start")
        if t_start is None:
            continue
        x = (t_start - x0) / 60.0
        ax.axvline(x, color=REF_LINE, linewidth=1.0, zorder=1)
        if label_rates:
            ax.annotate(
                f"{phase.get('arrival_rate', '?'):g} QPS",
                xy=(x, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(3, -2),
                textcoords="offset points",
                fontsize=8.5,
                color=INK_2,
                va="top",
            )


def _prepare(run: dict, bin_s: float) -> dict:
    """Everything the panels draw from, derived once."""
    meta = run["meta"]
    poll = derive_poll(run["poll"])
    stats = derive_stats(run["stats"], bin_s=bin_s)
    arm_labels = collect_arm_labels(run)

    # Arm shading from the rank-0 stats series (per-sample truth),
    # falling back to the rank-0 tuner epoch log.
    stats_ranks = sorted(run["stats"])
    shade_src: list[dict] = []
    if stats_ranks:
        shade_src = run["stats"][stats_ranks[0]]
    elif run["tuner"]:
        shade_src = run["tuner"][sorted(run["tuner"])[0]]
    shade_segs = arm_segments(shade_src)

    # Common time origin: first load phase start, else first sample.
    candidates = [
        p.get("t_start") for p in meta.get("phases", []) if p.get("t_start") is not None
    ]
    for series in (poll.get("t"), stats.get("t")):
        if series is not None and len(series):
            candidates.append(float(series[0]))
    if not candidates:
        raise SystemExit("No timestamped data found in the run directory.")
    x0 = min(candidates)

    def minutes(t):
        return (np.asarray(t, dtype=float) - x0) / 60.0

    n_lane_ranks = len(stats_ranks) or len(run["tuner"])
    return {
        "run": run,
        "meta": meta,
        "poll": poll,
        "stats": stats,
        "arm_labels": arm_labels,
        "shade_segs": shade_segs,
        "x0": x0,
        "minutes": minutes,
        "phases": meta.get("phases", []),
        "stats_ranks": stats_ranks,
        "n_lane_ranks": n_lane_ranks,
        "have_arms": bool(arm_labels) and n_lane_ranks > 0,
    }


def _subtitle(ctx: dict) -> str:
    meta = ctx["meta"]
    arms_desc = ", ".join(ctx["arm_labels"]) if ctx["arm_labels"] else ("tuner off")
    return (
        f"{meta.get('model', '?')} · dp={meta.get('dp', '?')} "
        f"tp={meta.get('tp', '?')} · {meta.get('all2all_backend', '?')} · "
        f"arms: {arms_desc} · dataset {meta.get('dataset', '?')}"
    )


def draw_arms(ax, ctx) -> None:
    minutes = ctx["minutes"]
    run = ctx["run"]
    arm_labels = ctx["arm_labels"]
    style_axis(ax)
    ax.grid(False)
    if not ctx["have_arms"]:
        panel_title(ax, "Applied tuner arm — no tuner data")
        ax.set_yticks([])
        return
    panel_title(ax, "Applied tuner arm (per DP rank)")
    lane_ranks = ctx["stats_ranks"] or sorted(run["tuner"])
    for lane, rank in enumerate(lane_ranks):
        source = run["stats"].get(rank) or run["tuner"].get(rank) or []
        for t_a, t_b, lab in arm_segments(source):
            ax.barh(
                lane,
                width=minutes(t_b) - minutes(t_a),
                left=minutes(t_a),
                height=0.62,
                color=arm_color(lab, arm_labels),
                linewidth=0,
            )
    ax.set_yticks(range(len(lane_ranks)))
    ax.set_yticklabels([f"rank {r}" for r in lane_ranks], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_ylim(len(lane_ranks) - 0.4, -0.6)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=arm_color(lab, arm_labels))
        for lab in arm_labels
    ]
    ax.legend(
        handles,
        arm_labels,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=8,
        frameon=False,
        labelcolor=INK_2,
        ncols=min(len(arm_labels), 4),
        borderaxespad=0.0,
    )


def draw_throughput(ax, ctx) -> None:
    poll = ctx["poll"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "Throughput (tokens/s, /metrics counters)")
    if poll:
        x = minutes(poll["tm"])
        ax.plot(x, poll["gen_tps"], color=SLOT[1], linewidth=2.0, label="generation")
        ax.plot(x, poll["prompt_tps"], color=SLOT[2], linewidth=1.6, label="prompt")
        end_label(ax, x, poll["gen_tps"], "gen", SLOT[1])
        end_label(ax, x, poll["prompt_tps"], "prompt", SLOT[2])
    ax.set_ylabel("tokens/s", fontsize=9, color=INK_2)
    ax.set_ylim(bottom=0)
    legend(ax)


def draw_latency(ax, ctx) -> None:
    poll = ctx["poll"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "Latency (interval mean, /metrics histograms, log scale)")
    if poll:
        x = minutes(poll["tm"])
        ax.plot(x, poll["ttft_ms"], color=SLOT[1], linewidth=2.0, label="TTFT")
        ax.plot(x, poll["itl_ms"], color=SLOT[2], linewidth=2.0, label="inter-token")
        end_label(ax, x, poll["ttft_ms"], "TTFT", SLOT[1])
        end_label(ax, x, poll["itl_ms"], "ITL", SLOT[2])
        finite = np.concatenate(
            [
                poll["ttft_ms"][np.isfinite(poll["ttft_ms"])],
                poll["itl_ms"][np.isfinite(poll["itl_ms"])],
            ]
        )
        if finite.size:
            ax.set_yscale("log")
    ax.set_ylabel("ms", fontsize=9, color=INK_2)
    legend(ax)


def draw_queue(ax, ctx) -> None:
    poll = ctx["poll"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "Scheduler queue (requests)")
    if poll:
        x = minutes(poll["t"])
        ax.plot(x, poll["running"], color=SLOT[1], linewidth=1.8, label="running")
        ax.plot(x, poll["waiting"], color=SLOT[3], linewidth=1.8, label="waiting")
        end_label(ax, x, poll["running"], "running", SLOT[1])
        end_label(ax, x, poll["waiting"], "waiting", SLOT[3])
    ax.set_ylim(bottom=0)
    legend(ax)


def draw_imbalance(ax, ctx) -> None:
    stats = ctx["stats"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "MoE load imbalance (max/mean; 1.0 = perfectly balanced)")
    if stats:
        x = minutes(stats["t"])
        ax.plot(
            x,
            stats["rank_imbalance"],
            color=SLOT[1],
            linewidth=2.0,
            label=f"EP-rank load (x{stats['ep_size']} ranks)",
        )
        ax.plot(
            x,
            stats["expert_imbalance"],
            color=SLOT[2],
            linewidth=1.4,
            label="per-expert load",
        )
        end_label(ax, x, stats["rank_imbalance"], "rank", SLOT[1])
        end_label(ax, x, stats["expert_imbalance"], "expert", SLOT[2])
        ax.axhline(1.0, color=REF_LINE, linewidth=1.0, linestyle="--", zorder=1)
        ax.set_ylim(bottom=0.9)
    legend(ax)


def draw_remote(ax, ctx) -> None:
    stats = ctx["stats"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "Remote assignment fraction (off-rank experts)")
    if stats:
        for _rank, (rt, rr) in sorted(stats["per_rank_remote"].items()):
            ax.plot(minutes(rt), rr, color=SLOT[1], linewidth=0.9, alpha=0.30)
        x = minutes(stats["t"])
        ax.plot(
            x,
            stats["remote_frac"],
            color=SLOT[1],
            linewidth=2.2,
            label="weighted mean (thin: per DP rank)",
        )
        end_label(ax, x, stats["remote_frac"], "mean", SLOT[1])
        finite = stats["remote_frac"][np.isfinite(stats["remote_frac"])]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        ep = stats["ep_size"]
        uniform = (ep - 1) / ep if ep > 1 else None
        if uniform is not None:
            hi = max(hi, uniform)
        pad = max(0.03, 0.15 * (hi - lo))
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad) + 0.01)
        if uniform is not None:
            ax.axhline(uniform, color=REF_LINE, linewidth=1.0, linestyle="--", zorder=1)
            ax.annotate(
                f"uniform routing ({uniform:.2f})",
                xy=(0.005, uniform),
                xycoords=("axes fraction", "data"),
                fontsize=8,
                color=INK_3,
                va="bottom",
            )
    legend(ax)


def draw_fanout(ax, ctx) -> None:
    stats = ctx["stats"]
    minutes = ctx["minutes"]
    style_axis(ax)
    panel_title(ax, "Token fan-out (mean distinct EP ranks per token)")
    if stats:
        x = minutes(stats["t"])
        ax.plot(x, stats["fanout"], color=SLOT[1], linewidth=2.2, label="mean fan-out")
        end_label(ax, x, stats["fanout"], "fan-out", SLOT[1])
        finite = stats["fanout"][np.isfinite(stats["fanout"])]
        if finite.size:
            lo, hi = float(finite.min()), float(finite.max())
            pad = max(0.2, 0.2 * (hi - lo))
            ax.set_ylim(max(0.0, lo - pad), hi + pad)
            if lo - pad <= 1.0:
                ax.axhline(1.0, color=REF_LINE, linewidth=1.0, linestyle="--", zorder=1)


# (key, draw_fn, combined-figure height ratio). The arm strip's height is
# computed from the lane count at render time.
PANELS = [
    ("arms", draw_arms, None),
    ("throughput", draw_throughput, 2.0),
    ("latency", draw_latency, 2.0),
    ("queue", draw_queue, 1.2),
    ("load_imbalance", draw_imbalance, 1.7),
    ("remote_fraction", draw_remote, 1.5),
    ("token_fanout", draw_fanout, 1.5),
]


def _decorate(ax, ctx, *, shade: bool, label_rates: bool) -> None:
    if shade:
        shade_arms(ax, ctx["shade_segs"], ctx["arm_labels"], ctx["x0"])
    draw_phases(ax, ctx["phases"], ctx["x0"], label_rates=label_rates)


def render(
    run: dict,
    out_path: Path,
    bin_s: float,
    separate: bool = True,
) -> None:
    ctx = _prepare(run, bin_s)
    arms_h = 0.55 + 0.3 * max(ctx["n_lane_ranks"], 1) if ctx["have_arms"] else 0.001
    heights = [arms_h if h is None else h for _, _, h in PANELS]

    # --- combined figure ------------------------------------------------
    fig, axes = plt.subplots(
        len(PANELS),
        1,
        figsize=(13.5, 15.5),
        sharex=True,
        gridspec_kw={"height_ratios": heights, "hspace": 0.42},
    )
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(top=0.93, bottom=0.045, left=0.065, right=0.93)
    fig.suptitle(
        "LASER online tuner — monitored serving run",
        x=0.065,
        y=0.985,
        ha="left",
        va="top",
        fontsize=14,
        color=INK,
        fontweight="bold",
    )
    fig.text(0.065, 0.962, _subtitle(ctx), fontsize=9.5, color=INK_2)
    for ax, (key, draw, _h) in zip(axes, PANELS):
        draw(ax, ctx)
        _decorate(ax, ctx, shade=key != "arms", label_rates=key == "arms")
    axes[-1].set_xlabel("minutes since load start", fontsize=9.5, color=INK_2)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"Wrote {out_path}")

    if not separate:
        return

    # --- one standalone figure per panel ---------------------------------
    out_dir = out_path.parent
    for key, draw, _h in PANELS:
        height = 2.4 if key == "arms" else 3.4
        fig, ax = plt.subplots(figsize=(13.5, height))
        fig.patch.set_facecolor(SURFACE)
        fig.subplots_adjust(
            top=0.80 if key == "arms" else 0.84,
            bottom=0.20 if key == "arms" else 0.16,
            left=0.065,
            right=0.93,
        )
        draw(ax, ctx)
        # Standalone panels carry their own phase labels and context line.
        _decorate(ax, ctx, shade=key != "arms", label_rates=True)
        ax.set_xlabel("minutes since load start", fontsize=9.5, color=INK_2)
        fig.text(0.065, 0.975, _subtitle(ctx), fontsize=8.5, color=INK_3, va="top")
        panel_path = out_dir / f"fig_{key}.png"
        fig.savefig(panel_path, dpi=180, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)
        print(f"Wrote {panel_path}")


# ----------------------------------------------------------------------
# Synthetic demo data (design check without a server run)
# ----------------------------------------------------------------------


def synthetic_run() -> dict:
    rng = np.random.default_rng(7)
    t0 = 1_700_000_000.0
    duration = 6 * 60.0
    arms = ["l0/pb_off", "l0/pb1.1"]
    phases = [
        {"phase": 0, "arrival_rate": 8, "t_start": t0, "t_end": t0 + duration / 3},
        {
            "phase": 1,
            "arrival_rate": 16,
            "t_start": t0 + duration / 3,
            "t_end": t0 + 2 * duration / 3,
        },
        {
            "phase": 2,
            "arrival_rate": 8,
            "t_start": t0 + 2 * duration / 3,
            "t_end": t0 + duration,
        },
    ]

    poll = []
    gen = prompt = 0.0
    ttft_s = ttft_c = itl_s = itl_c = 0.0
    for i, t in enumerate(np.arange(t0, t0 + duration, 2.0)):
        rate = [8, 16, 8][min(int(3 * (t - t0) / duration), 2)]
        gen += (rate * 110 + rng.normal(0, 120)) * 2.0
        prompt += (rate * 60 + rng.normal(0, 60)) * 2.0
        reqs = rate * 2.0
        ttft_c += reqs
        ttft_s += reqs * (0.08 + 0.004 * rate + rng.normal(0, 0.004))
        n_itl = reqs * 128
        itl_c += n_itl
        itl_s += n_itl * (0.011 + 0.0006 * rate + rng.normal(0, 0.0004))
        poll.append(
            {
                "t": float(t),
                "counters": {
                    "vllm:generation_tokens_total": gen,
                    "vllm:prompt_tokens_total": prompt,
                },
                "gauges": {
                    "vllm:num_requests_running": rate * 6 + rng.normal(0, 3),
                    "vllm:num_requests_waiting": max(
                        0.0, (rate - 12) * 8 + rng.normal(0, 2)
                    ),
                },
                "hist": {
                    "vllm:time_to_first_token_seconds": {
                        "sum": ttft_s,
                        "count": ttft_c,
                        "buckets": {},
                    },
                    "vllm:inter_token_latency_seconds": {
                        "sum": itl_s,
                        "count": itl_c,
                        "buckets": {},
                    },
                },
            }
        )

    stats: dict[int, list[dict]] = {0: [], 1: []}
    epoch_s = 20.0
    for rank in (0, 1):
        arm_seq = rng.integers(0, 2, size=int(duration / epoch_s))
        arm_seq[:3] = [0, 1, 0]
        arm_seq[8:] = arm_seq[8:] * 0 + 1  # converge to pb-on
        for i, t in enumerate(np.arange(t0 + 10, t0 + duration, 4.0)):
            arm = int(arm_seq[min(int((t - t0) / epoch_s), len(arm_seq) - 1)])
            pb_on = arm == 1
            imb = (1.15 if pb_on else 1.7) + rng.normal(0, 0.05)
            base = 4000.0
            counts = rng.dirichlet(np.ones(8) * (30 if pb_on else 6)) * base * 8
            stats[rank].append(
                {
                    "t": float(t),
                    "arm": arm,
                    "arm_label": arms[arm],
                    "ep_size": 8,
                    "ep_rank": rank * 4,
                    "routed_tokens": base,
                    "assignments": base * 6,
                    "rank_counts": counts.tolist(),
                    "remote_frac": (0.84 if pb_on else 0.76) + rng.normal(0, 0.015),
                    "token_fanout_mean": (4.4 if pb_on else 3.6) + rng.normal(0, 0.08),
                    "expert_imbalance": imb * 1.6,
                    "rank_imbalance_local": imb,
                }
            )

    meta = {
        "model": "deepseek (synthetic demo)",
        "dp": 2,
        "tp": 1,
        "dataset": "random",
        "all2all_backend": "deepep_low_latency",
        "phases": phases,
    }
    return {"meta": meta, "poll": poll, "stats": stats, "tuner": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--out", type=Path, default=None, help="Default: <run-dir>/tuner_timeline.png"
    )
    parser.add_argument(
        "--bin-seconds",
        type=float,
        default=5.0,
        help="Routing-stat aggregation bin width.",
    )
    parser.add_argument(
        "--no-separate",
        action="store_true",
        help="Only the combined figure; skip the per-panel fig_<name>.png files.",
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="Render demo data (design check)."
    )
    args = parser.parse_args()

    if args.synthetic:
        run = synthetic_run()
        out = args.out or Path("tuner_timeline_synthetic.png")
    else:
        if args.run_dir is None:
            raise SystemExit("--run-dir is required (or use --synthetic)")
        run = load_run(args.run_dir)
        out = args.out or (args.run_dir / "tuner_timeline.png")
    render(run, out, bin_s=args.bin_seconds, separate=not args.no_separate)


if __name__ == "__main__":
    main()
