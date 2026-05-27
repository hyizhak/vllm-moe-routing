from __future__ import annotations

from pathlib import Path
from typing import Any


BASELINE_COLOR = "navy"
LASER_COLOR = "orangered"
LOADONLY_COLOR = "#00A99D"

PLOT_FIGSIZE = (6, 6)
LEGEND_PLOT_FIGSIZE = (10.5, 1.0)

MV_MARKERS = ["s", "^", "v", "D", "P", "X"]
MV_LINESTYLES = ["--", "-.", ":"]
MV_MARKERSIZE = 5.5
MV_LINEWIDTH = 1.3

IAGG_MARKERSIZE = 10
IAGG_LINEWIDTH = 2.5
SCORE_MARKERSIZE = 6.5
SCORE_LINEWIDTH = 1.5

LEGEND_MARKERSIZE = 10
LEGEND_LINEWIDTH = 2.5
LEGEND_COLUMNSPACING = 1.2
LEGEND_HANDLELENGTH = 2.0
LEGEND_HANDLETEXTPAD = 0.5
LEGEND_BORDERAXESPAD = 0.0

MARKER_EDGEWIDTH = 0.8
MARKER_EDGECOLOR = "gray"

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
