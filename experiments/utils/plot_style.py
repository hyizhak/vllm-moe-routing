from __future__ import annotations

from pathlib import Path
from typing import Any


BASELINE_COLOR = "navy"
LASER_LOAD_COLOR = "#FD8D3C"
LASER_COMM_COLOR = "#D94801"
# Backward-compatible default for plots that do not distinguish the variant.
LASER_COLOR = LASER_LOAD_COLOR
LOADONLY_COLOR = "#00A99D"

# Shared by the MV, remote-fraction, and serving plots.  Colors are keyed by
# (model, d), so the same configuration has the same color in every figure and
# no color refers to two different model/configuration pairs.
ROUTING_VARIANT_COLORS = {
    "mixtral": {
        3: "#0072B2",
        4: "#E69F00",
        5: "#009E73",
        8: "#6A3D9A",
    },
    "deepseek": {
        # The [10, 16, 22] grid reuses the colors the old [22, 26, 30] grid
        # used, position for position, so figures stay visually consistent
        # across the grid change.
        7: "#D55E00",
        8: "#CC79A7",
        9: "#56B4E9",
        10: "#7570B3",
        16: "#E7298A",
        22: "#66A61E",
        # 26/30 are legacy grid points (still present as profiling cells, so
        # the plotters discover them); they take fresh hues since the new grid
        # took their old ones.
        26: "#1B9E77",
        30: "#A6761D",
        64: "#7F7F7F",
    },
    "qwen": {
        9: "#E41A1C",
        10: "#377EB8",
        11: "#4DAF4A",
        12: "#984EA3",
        13: "#FF7F00",
        14: "#00A6D6",
        16: "#B15928",
        22: "#A50F15",
        26: "#2171B5",
        30: "#238B45",
    },
    # Qwen3-235B-A22B.  Registered 2026-08-25 for the TP4xDP2 serving campaign
    # (job 41772583).  Fresh hues rather than a reuse of "qwen"'s, so no color
    # denotes two different (model, d) pairs -- the invariant stated above.
    # Chosen by maximin search over OKLab dE, including against BASELINE_COLOR
    # navy, which every serving figure draws alongside them: worst-case pair is
    # 20.0 normal / 20.0 under the worst of deuter-/prot-/tritanopia, against
    # floors of 15 and 8.  (An earlier indigo pick for d=16 scored 9.7/4.4 vs
    # navy -- two dark blues -- and was rejected.)
    "qwen235b": {
        10: "#DDCC77",
        16: "#0077BB",
        22: "#994F00",
    },
    "llama4": {
        2: "#8C564B",
        3: "#17BECF",
        4: "#BCBD22",
    },
}

# Lighter shades for Mixtral post-balance/skewed runs.  They preserve each
# Mixtral d value's base hue while remaining visually distinct from the main
# MV, remote-fraction, and serving series.
MIXTRAL_POST_BALANCE_COLORS = {
    3: "#4DA0CB",
    4: "#EDBC4D",
    5: "#4DBB96",
    8: "#9677B7",
}

# Fixed hues for arms that are NOT a LASER d variant, so the same method is
# the same colour in every figure that draws it. The two LASER variants take
# LASER_COMM_COLOR / LASER_LOAD_COLOR above (one family, two shades); these
# are Okabe-Ito picks that stay clear of that family and of the navy baseline.
PUBLISHED_BASELINE_COLORS = {
    "ada_k": "#CC79A7",          # reddish purple
    "capacity_aware": "#009E73",  # bluish green
    "sere": "#56B4E9",           # sky blue (not plotted yet)
}

PLOT_FIGSIZE = (6, 6)
LEGEND_PLOT_FIGSIZE = (13.3, 1.0)
# A legend too wide for one row wraps onto a taller canvas at a slightly
# smaller size. Which legends wrap follows the ENTRY COUNT, not the model, so
# two models with the same number of arms get identical legends.
LEGEND_WRAPPED_PLOT_FIGSIZE = (13.3, 1.8)
LEGEND_WRAP_NCOL = 4
LEGEND_MAX_SINGLE_ROW_ENTRIES = 5

MV_MARKERS = ["s", "^", "v", "D", "P", "X"]
MV_LINESTYLES = ["--", "-.", ":"]
MV_MARKERSIZE = 5.5
MV_LINEWIDTH = 1.3

IAGG_MARKERSIZE = 10
IAGG_LINEWIDTH = 2.5
SCORE_MARKERSIZE = 6.5
SCORE_LINEWIDTH = 1.5

LEGEND_MARKERSIZE = 11
LEGEND_LINEWIDTH = 2.8
LEGEND_FONTSIZE = 15.75
LEGEND_WRAPPED_FONTSIZE = 14.56
LEGEND_COLUMNSPACING = 1.0
LEGEND_HANDLELENGTH = 2.0
LEGEND_HANDLETEXTPAD = 0.5
LEGEND_BORDERAXESPAD = 0.0

MARKER_EDGEWIDTH = 0.9
MARKER_EDGECOLOR = "#4A4A4A"

FONT_DIR = Path(__file__).resolve().parent / "times-new-roman"
FONT_FILES = ("times.ttf", "timesbd.ttf", "timesbi.ttf", "timesi.ttf")

BASE_RCPARAMS = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
}

LARGE_RCPARAMS = {
    "xtick.labelsize": 32,
    "ytick.labelsize": 32,
    "axes.labelsize": 36,
}

MEDIUM_RCPARAMS = {
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "axes.labelsize": 24,
}

THROUGHPUT_RCPARAMS = {
    "xtick.labelsize": 22,
    "ytick.labelsize": 24,
    "axes.labelsize": 28,
}


def register_times_newroman(font_manager: Any, warn: bool = False) -> None:
    try:
        for font_name in FONT_FILES:
            font_path = FONT_DIR / font_name
            if font_path.exists():
                font_manager.fontManager.addfont(str(font_path))
    except Exception as exc:
        if warn:
            print(f"[warn] failed to register Times New Roman fonts: {exc}")


def set_plot_style(
    plt: Any,
    sns: Any | None = None,
    rc_params: dict[str, Any] | None = None,
    font_manager: Any | None = None,
    warn: bool = False,
) -> Any | None:
    if sns is None:
        try:
            import seaborn as sns  # type: ignore[no-redef]
        except ImportError:
            sns = None

    if sns is not None:
        sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

    if font_manager is None:
        try:
            from matplotlib import font_manager as font_manager  # type: ignore[no-redef]
        except Exception as exc:
            if warn:
                print(f"[warn] failed to import matplotlib font manager: {exc}")
            font_manager = None

    if font_manager is not None:
        register_times_newroman(font_manager, warn=warn)

    params = dict(BASE_RCPARAMS)
    if rc_params:
        params.update(rc_params)
    plt.rcParams.update(params)
    return sns


def legend_layout(n_entries: int) -> tuple[tuple[float, float], int, float]:
    """Canvas size, column count, and font size for an ``n_entries`` legend.

    Keyed on the entry count alone: every model with the same number of arms
    gets the same legend. Only a legend with more entries than fit across the
    fixed canvas width wraps to two rows and drops a font step.
    """
    if n_entries < 1:
        raise ValueError(f"Legend needs at least one entry, got {n_entries}")
    if n_entries > LEGEND_MAX_SINGLE_ROW_ENTRIES:
        return (
            LEGEND_WRAPPED_PLOT_FIGSIZE,
            LEGEND_WRAP_NCOL,
            LEGEND_WRAPPED_FONTSIZE,
        )
    return LEGEND_PLOT_FIGSIZE, n_entries, LEGEND_FONTSIZE


def routing_variant_colors(
    model: str,
    d_values: list[int],
    *,
    post_balance_gradient: bool = False,
) -> tuple[str, ...]:
    """Return the stable, unique colors for a model's d configurations."""
    if model not in ROUTING_VARIANT_COLORS:
        raise ValueError(f"No routing color palette for model {model!r}")
    palette = (
        MIXTRAL_POST_BALANCE_COLORS
        if post_balance_gradient and model == "mixtral"
        else ROUTING_VARIANT_COLORS[model]
    )
    missing = [d_value for d_value in d_values if d_value not in palette]
    if missing:
        raise ValueError(
            f"No routing colors for {model} d values: "
            f"{', '.join(map(str, missing))}"
        )
    return tuple(palette[d_value] for d_value in d_values)


def row_major_legend_items(items: list[Any], ncol: int) -> list[Any]:
    """Reorder items so Matplotlib's column fill reads across rows."""
    if ncol <= 0:
        raise ValueError(f"Legend column count must be positive, got {ncol}")
    nrows = (len(items) + ncol - 1) // ncol
    return [
        items[index]
        for column in range(ncol)
        for row in range(nrows)
        if (index := row * ncol + column) < len(items)
    ]


def create_legend_canvas(
    plt: Any,
    font_size: float | None = None,
    figsize: tuple[float, float] | None = None,
):
    plt.rcParams["legend.fontsize"] = LEGEND_FONTSIZE if font_size is None else font_size
    fig, ax = plt.subplots(
        1, 1, figsize=LEGEND_PLOT_FIGSIZE if figsize is None else figsize
    )
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.axis("off")
    return fig, ax


def save_legend_pdf(plt: Any, path: str | Path, dpi: int = 300) -> None:
    plt.savefig(path, dpi=dpi, bbox_inches=None, pad_inches=0.0)
