"""Derived metric CSVs as a drop-in replacement for the profiling sidecars.

The raw sidecars (``ht_sidecar/*.jsonl*``, ~3.5 GB across the DeepEP LL
roots) are not tracked, so a fresh clone cannot run the plotters against
them. ``export_metrics.py`` distils every profiled cell into two tracked
tables, and this module re-serves those tables through the same interface
:class:`~utils.ht_sidecar_source.ProfilingSidecarSource` exposes
(``m_values`` / ``topk_frame()`` / ``laser_frame(m)``), so the plotters
need no structural change to render from them.

What survives the round trip, and what does not:

- Per-layer figures (RF-vs-layer, MV-vs-layer) are *exact*. They reduce to
  ``groupby("layer_idx")[col].mean()``, and metrics_per_layer.csv stores
  precisely that mean, so one synthetic row per layer reproduces it.
- Per-m figures (RF-vs-d, I_agg-vs-d) need quantiles over a distribution
  the CSV does not carry. The quantiles themselves are stored, so they ride
  along in ``DataFrame.attrs`` and the plotters read them from there rather
  than recomputing. ``_stat()`` in each plotter does that lookup and falls
  back to recomputation when the frame came from sidecars.
- Anything needing the raw per-(step, layer) distribution -- a percentile
  that was never exported, per-step scatter, a different rank partition --
  is NOT recoverable here. Use the sidecars for that.

Quantile basis matters: ``<m>_p*`` are quantiles over per-step means and
``<m>_flat_p*`` over the flat (step, layer) distribution. plot_balance_score
uses the former for I_agg-vs-d, plot_comm_score the latter for RF-vs-d;
attrs carry both under their exported names so each plotter picks its own.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .ht_sidecar_source import _layer_index

__all__ = ["MetricsCsvSource", "load_metric_tables"]

# Quantiles published into DataFrame.attrs for the per-m plots.
_ATTR_STATS = (
    "il_p50", "il_p95", "il_p99",
    "mv_p50", "mv_p95", "mv_p99",
    "il_rank8_p50", "il_rank8_p95", "il_rank8_p99",
    "mv_rank8_p50", "mv_rank8_p95", "mv_rank8_p99",
    "rf_p50", "rf_p95", "rf_p99",
    "il_flat_p50", "il_flat_p95", "il_flat_p99",
    "mv_flat_p50", "mv_flat_p95", "mv_flat_p99",
    "il_rank8_flat_p50", "il_rank8_flat_p95", "il_rank8_flat_p99",
    "mv_rank8_flat_p50", "mv_rank8_flat_p95", "mv_rank8_flat_p99",
    "rf_flat_p50", "rf_flat_p95", "rf_flat_p99",
    "rf_pooled",
)

# Per-layer column -> synthetic frame column. The frame mimics one decode
# step whose per-layer values are the CSV's across-step means, which is what
# every per-layer reduction in the plotters consumes.
_LAYER_COLS = {
    "il_mean": "il",
    "mv_mean": "mv",
    "il_rank8_mean": "il_rank8",
    "mv_rank8_mean": "mv_rank8",
    "rf_mean": "remote_fraction",
}


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_metric_tables(results_root: Path) -> tuple[list[dict], list[dict]]:
    """(per-config rows, per-layer rows) from the two tracked CSVs."""
    root = Path(results_root)
    tables = []
    for name in ("metrics_per_config.csv", "metrics_per_layer.csv"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found -- regenerate it with experiments/export_metrics.py"
            )
        with open(path, newline="", encoding="utf-8") as handle:
            tables.append(list(csv.DictReader(handle)))
    return tables[0], tables[1]


class MetricsCsvSource:
    """CSV-backed stand-in for :class:`ProfilingSidecarSource`.

    ``root`` is the profiling directory the sidecar source would have read;
    only its basename is used, to select the matching ``root`` column value.
    ``variant`` names the LASER arm as ``export_metrics.py`` labels it
    (``comm-only``, ``pb-only-ep8sim-cf1p0``, ...).

    The top-k baseline is recorded once, under ``profiling-ll``/``topk``,
    because every root shares it; baseline lookups therefore ignore ``root``
    and match on ``variant == 'topk'`` alone.
    """

    def __init__(
        self,
        root: Path,
        model: str,
        dataset: str,
        batch: int,
        variant: str,
        results_root: Path | None = None,
        phase: str = "decode",
        m_values: "list[int] | None" = None,
    ) -> None:
        self.root_name = Path(root).name
        self.model = model
        self.dataset = dataset
        self.batch = int(batch)
        self.variant = variant
        self.phase = phase
        base = Path(results_root) if results_root else Path(root).parent
        self.cfg_rows, self.layer_rows = load_metric_tables(base)

        self._cfg: dict[tuple, dict] = {}
        for row in self.cfg_rows:
            if self._matches(row, any_root=row.get("variant") == "topk"):
                self._cfg[(row["variant"], int(row["m"]))] = row
        self._layers: dict[tuple, list[dict]] = defaultdict(list)
        for row in self.layer_rows:
            if self._matches(row, any_root=row.get("variant") == "topk"):
                self._layers[(row["variant"], int(row["m"]))].append(row)

        found = sorted(m for variant, m in self._cfg if variant == self.variant)
        if m_values is not None:
            keep = {int(m) for m in m_values}
            found = [m for m in found if m in keep]
        self._m_values = found

        # Display-only stand-ins for the sidecar source's directory layout.
        # plot_comm_score builds a human-readable label out of these; nothing
        # reads from the paths, and the CSV holds only the forward direction.
        self.suffix = ""
        self.m_dirs = {
            m: Path(root) / f"{model}-{dataset}-bs{self.batch}-m{m}"
            for m in self._m_values
        }

    def _matches(self, row: dict, any_root: bool) -> bool:
        return (
            (any_root or row.get("root") == self.root_name)
            and row.get("model") == self.model
            and row.get("dataset") == self.dataset
            and int(row.get("batch") or 0) == self.batch
            and row.get("phase") == self.phase
        )

    @property
    def m_values(self) -> list[int]:
        return list(self._m_values)

    def _frame(self, variant: str, m: int) -> pd.DataFrame:
        rows = self._layers.get((variant, m))
        if not rows:
            return pd.DataFrame()
        records = []
        for row in rows:
            record = {
                "step": 0,
                "layer": row["layer"],
                "layer_idx": _layer_index(row["layer"]),
                "tokens_sent": float("nan"),
                "total_assignments": float("nan"),
                "rf_kind": "assignment",
            }
            for src, dst in _LAYER_COLS.items():
                record[dst] = _num(row.get(src))
            records.append(record)
        frame = pd.DataFrame(records).sort_values("layer_idx").reset_index(drop=True)

        cfg = self._cfg.get((variant, m)) or {}
        frame.attrs.update(
            {key: _num(cfg[key]) for key in _ATTR_STATS if cfg.get(key) not in (None, "")}
        )
        frame.attrs["source"] = "metrics_csv"
        return frame

    def topk_frame(self) -> pd.DataFrame:
        for _variant, m in sorted(k for k in self._cfg if k[0] == "topk"):
            return self._frame("topk", m)
        return pd.DataFrame()

    def laser_frame(self, m: int) -> pd.DataFrame:
        return self._frame(self.variant, int(m))

    def describe(self) -> str:
        return (
            f"{self.model}-{self.dataset}-bs{self.batch} "
            f"(m: {self._m_values or 'none'}, csv variant: {self.variant})"
        )
