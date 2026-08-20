"""DeepEP HT profiling sidecars as the data source for balance/comm plots.

The balancing-log model instrumentation (il / mv / remote-fraction JSONL
written from the MoE forward, at the cost of .item() syncs on the
measurement path) was removed; the profiling sidecar
(``VLLM_DEEPEP_HT_STATS_DIR``, emitted by every controlled-A/B replay with
zero added synchronisation) replaces it. This module turns a sidecar
directory into a per-(decode step, MoE layer) metrics frame and locates the
sidecars inside a ``full-results/profiling`` cell.

This module is the authoritative definition, consumed by ``export_metrics``
and the plotters:

- ``il``  = max / mean over the GLOBAL per-expert assignment counts (the
  per-rank ``per_expert`` receive vectors concatenated across EP ranks).
- ``mv``  = (max - mean) / mean over the same counts.
- ``rf``  = remote / total assignments. Assignment-level when the sidecar
  carries the send-side ``send_per_expert`` vector (runs after 2026-08-11),
  otherwise the copy-level fraction (deduplicated token-copies crossing
  ranks via ``send_to_rank``); ``rf_kind`` labels which one it is.
- Decode-only filter: ``send_rows`` within ±10% of the per-rank batch size,
  then the last ``sampling.max_tokens`` steps. The second stage matters for
  DeepEP LL traces, where ``VLLM_MOE_DP_CHUNK_SIZE`` caps every dispatch at
  256 tokens so bs256 prefill chunks are indistinguishable from decode steps
  by ``send_rows`` alone (they inflated rf_p50 by ~0.011 and il_p50 by ~0.17).

Aggregation (per-step means, quantiles, per-layer means) is left to the
callers so each plot keeps its historical semantics.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

__all__ = [
    "load_rows",
    "load_step_layer_frame",
    "decode_step_budget",
    "discover_cell_dirs",
    "ProfilingSidecarSource",
]


def load_rows(sidecar_dir: Path):
    """Yield sidecar rows from plain or gzipped JSONL files."""
    sidecar_dir = Path(sidecar_dir)
    attempt = None
    meta_path = sidecar_dir.parent / "run_meta.json"
    if meta_path.exists():
        attempt = json.loads(meta_path.read_text(encoding="utf-8")).get(
            "profile_attempt"
        )
    paths = (
        sidecar_dir.glob(f"node*/{attempt}/*.jsonl*")
        if attempt
        else sidecar_dir.rglob("*.jsonl*")
    )
    for path in sorted(paths):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield json.loads(line)


def _expected_rank_count(by_rank: dict) -> int:
    """EP size for a (step, layer) group: authoritative from the
    ``send_to_rank`` vector length (one slot per EP rank), falling back to
    the highest reporting rank id. Guards EP > 2 deployments against
    silently computing global counts from an incomplete rank set."""
    for row in by_rank.values():
        send_to = row.get("send_to_rank")
        if send_to:
            return len(send_to)
    return max(max(by_rank) + 1, 2)


def decode_step_budget(sidecar_dir: Path) -> int | None:
    """Number of decode steps the replay generated, from the stage's
    ``run_meta.json`` (``sampling.max_tokens``).

    Needed because the ``send_rows`` decode filter alone is ambiguous under
    DeepEP LL: ``VLLM_MOE_DP_CHUNK_SIZE`` (default 256) caps every dispatch
    at 256 tokens, so at bs256 a chunked-prefill call carries exactly as many
    rows as a decode step and passes the filter. Under HT there is no such
    cap -- prefill calls carry the whole chunk and fall outside the window --
    which is why this only matters for LL traces.
    """
    meta_path = Path(sidecar_dir).parent / "run_meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for worker in (meta.get("workers") or {}).values():
        max_tokens = (worker.get("sampling") or {}).get("max_tokens")
        if max_tokens:
            return int(max_tokens)
    return None


_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def _layer_index(layer: str) -> int:
    """Numeric layer index from a module path like model.layers.7.mlp.experts."""
    match = _LAYER_RE.search(str(layer))
    return int(match.group(1)) if match else -1


def load_step_layer_frame(
    sidecar_dir: Path,
    batch: int,
    decode_steps: int | None = None,
    phase: str = "decode",
) -> pd.DataFrame:
    """One row per (step, MoE layer) with balance + comm metrics.

    Columns: ``step``, ``layer``, ``il``, ``mv``, ``tokens_sent`` (remote
    assignments/copies), ``total_assignments``, ``remote_fraction``,
    ``rf_kind``. Rows where not every EP rank reported are dropped (global
    counts would be incomplete).

    ``phase`` selects which part of the replay is measured, and the two are
    NOT interchangeable -- pooled RF runs up to 0.034 above decode-only RF
    on the same trace (qwen-humaneval), so a figure and a headline number
    computed on different phases do not describe the same quantity:

    ``"decode"``
        Autoregressive steps only. Applies the ``send_rows`` window (±10% of
        the per-rank batch) and then keeps the last ``decode_steps`` distinct
        step ids. The second stage matters for DeepEP LL, where
        ``VLLM_MOE_DP_CHUNK_SIZE`` caps every dispatch at 256 tokens, so a
        bs256 prefill chunk is indistinguishable from a decode step by
        ``send_rows`` alone. Decode always follows prefill, so the tail is
        the decode phase.
    ``"all"``
        Every non-dummy row, prefill chunks included -- the pooled
        convention. Both filters are skipped, so ``decode_steps`` is ignored.

    Note that the replay forces ``max_tokens=256, ignore_eos=True`` on every
    dataset, so even loglikelihood-scored MCQ tasks (arc, mmlu) carry a full
    256-step decode phase here that they never execute under lm-eval.
    """
    if phase not in ("decode", "all"):
        raise ValueError(f"Unknown phase {phase!r}")
    lo, hi = int(batch * 0.9), int(batch * 1.1) + 2
    per_layer_step: dict[tuple, dict] = defaultdict(dict)
    for row in load_rows(sidecar_dir):
        if row.get("dummy"):
            continue
        if phase == "decode" and not (lo <= row["send_rows"] <= hi):
            continue
        # Degraded LL rows can carry per_expert: null (staging ring wrapped
        # before the read); treat the rank as missing so the completeness
        # check below drops the (step, layer) group instead of crashing.
        if not row.get("per_expert"):
            continue
        per_layer_step[(row["seq"], row["layer"])][row["ep_rank"]] = row

    if phase == "decode" and decode_steps:
        steps = sorted({seq for seq, _layer in per_layer_step})
        if len(steps) > decode_steps:
            keep = set(steps[-decode_steps:])
            per_layer_step = {
                key: value
                for key, value in per_layer_step.items()
                if key[0] in keep
            }

    records = []
    for (seq, layer), by_rank in sorted(per_layer_step.items()):
        ranks = sorted(by_rank)
        if len(ranks) < _expected_rank_count(by_rank):
            continue
        counts: list[int] = []
        for rank in ranks:
            counts.extend(by_rank[rank]["per_expert"])
        total = sum(counts)
        if total == 0:
            continue
        mean = total / len(counts)

        remote = denom = 0
        if all(by_rank[rank].get("send_per_expert") for rank in ranks):
            rf_kind = "assignment"
            experts_per_rank = len(by_rank[ranks[0]]["per_expert"])
            for rank in ranks:
                spe = by_rank[rank]["send_per_expert"]
                own = set(range(rank * experts_per_rank, (rank + 1) * experts_per_rank))
                denom += sum(spe)
                remote += sum(v for e, v in enumerate(spe) if e not in own)
        else:
            rf_kind = "copy"
            for rank in ranks:
                send_to = by_rank[rank].get("send_to_rank")
                if not send_to:
                    continue
                denom += sum(send_to)
                remote += sum(send_to) - send_to[rank]

        # Rank-level load at the physical (2) and simulated (8) partitions.
        # Latency is set by the
        # slowest RANK (each GPU runs its local experts sequentially), so skew
        # among experts inside one rank cannot affect step time. EP=2 aggregates
        # 32-64 experts per rank and hides the skew, so the 8-rank view is the
        # informative one; experts sit in contiguous blocks, so re-partitioning
        # the global count vector reproduces it exactly.
        rank_stats: dict[str, float] = {}
        for ep in (2, 8):
            il_rank = mv_rank = float("nan")
            if len(counts) % ep == 0:
                width = len(counts) // ep
                loads = [sum(counts[i * width:(i + 1) * width]) for i in range(ep)]
                rank_mean = sum(loads) / ep
                if rank_mean:
                    il_rank = max(loads) / rank_mean
                    mv_rank = (max(loads) - rank_mean) / rank_mean
            rank_stats[f"il_rank{ep}"] = il_rank
            rank_stats[f"mv_rank{ep}"] = mv_rank

        records.append(
            {
                "step": seq,
                "layer": layer,
                **rank_stats,
                # Numeric index parsed from the module path. The raw name sorts
                # lexicographically (1, 10, 11, ... 2, 20), which scrambles any
                # per-layer x-axis, so plots should group on this instead.
                "layer_idx": _layer_index(layer),
                "il": max(counts) / mean,
                "mv": (max(counts) - mean) / mean,
                "tokens_sent": float(remote),
                "total_assignments": float(denom),
                "remote_fraction": (remote / denom) if denom else float("nan"),
                "rf_kind": rf_kind,
            }
        )
    return pd.DataFrame(records)


LEGACY_RUN_DIR_RE = re.compile(r"^(.+)-bs(\d+)-m(\d+)$")
MULTINODE_RUN_DIR_RE = re.compile(
    r"^(.+)-deepep-(?:ht|ll)-n\d+x\d+-dp\d+-bpr(\d+)-m(\d+)$"
)


def discover_cell_dirs(
    root: Path,
    model: str,
    dataset: str,
    batch: int,
    router_variant: str = "comm",
) -> dict[int, Path]:
    """m -> run dir for one (model, dataset, batch) profiling cell."""
    result: dict[int, Path] = {}
    root = Path(root)
    variant_root = root / f"laser-{router_variant}"
    paths = {
        *root.glob(f"{model}-{dataset}-bs{batch}-m*"),
        *root.glob(f"{model}-{dataset}-deepep-*-n*x*-dp*-bpr{batch}-m*"),
        *variant_root.glob(
            f"{model}-{dataset}-deepep-*-n*x*-dp*-bpr{batch}-m*"
        ),
    }
    for path in sorted(paths):
        match = LEGACY_RUN_DIR_RE.match(path.name)
        if match is None:
            match = MULTINODE_RUN_DIR_RE.match(path.name)
        if (
            match
            and path.is_dir()
            and match.group(1) == f"{model}-{dataset}"
            and int(match.group(2)) == batch
        ):
            m = int(match.group(3))
            if m in result:
                raise ValueError(
                    f"Ambiguous profiling runs for m={m}: "
                    f"{result[m]} and {path}"
                )
            result[m] = path
    return result


class ProfilingSidecarSource:
    """topk + per-m LASER metric frames for one profiling cell.

    ``replay_base`` is shared (symlinked) across a cell's m-dirs, so the
    top-k frame comes from the first m-dir that has one; the reversed
    baseline (``replay_base_r``) is recorded per m-dir and the primary
    (lowest-m) run is used.
    """

    def __init__(
        self,
        root: Path,
        model: str,
        dataset: str,
        batch: int,
        direction: str = "fwd",
        m_values: "list[int] | None" = None,
        phase: str = "decode",
    ) -> None:
        if direction not in ("fwd", "rev"):
            raise ValueError(f"Unknown direction {direction!r}")
        self.root = Path(root)
        self.model = model
        self.dataset = dataset
        self.batch = int(batch)
        self.phase = phase
        self.suffix = "" if direction == "fwd" else "_r"
        self.m_dirs = discover_cell_dirs(
            self.root,
            model,
            dataset,
            self.batch,
            router_variant="comm",
        )
        # Restrict to the configured grid. Superseded m values stay on disk as
        # profiling cells (deepseek/qwen still have m26/m30 from the earlier
        # [22, 26, 30] sweep), and plotting all of them silently widens every
        # figure's x-axis past the grid the model is actually configured for.
        if m_values is not None:
            keep = {int(m) for m in m_values}
            self.m_dirs = {m: d for m, d in self.m_dirs.items() if m in keep}
        self._cache: dict[tuple, pd.DataFrame] = {}

    @property
    def m_values(self) -> list[int]:
        return sorted(self.m_dirs)

    def _stage_sidecar(self, m: int, stage: str) -> Path | None:
        side = self.m_dirs[m] / stage / "ht_sidecar"
        return side if side.is_dir() else None

    def _frame(self, key: tuple, side: Path | None) -> pd.DataFrame:
        if key not in self._cache:
            self._cache[key] = (
                load_step_layer_frame(
                    side, self.batch, decode_step_budget(side), phase=self.phase
                )
                if side is not None
                else pd.DataFrame()
            )
        return self._cache[key]

    def topk_frame(self) -> pd.DataFrame:
        for m in self.m_values:
            side = self._stage_sidecar(m, f"replay_base{self.suffix}")
            if side is not None:
                return self._frame(("topk",), side)
        return pd.DataFrame()

    def laser_frame(self, m: int) -> pd.DataFrame:
        if m not in self.m_dirs:
            return pd.DataFrame()
        side = self._stage_sidecar(m, f"replay_laser{self.suffix}")
        return self._frame(("laser", m), side)

    def describe(self) -> str:
        return (
            f"{self.model}-{self.dataset}-bs{self.batch} "
            f"(m: {self.m_values or 'none'}, root: {self.root})"
        )
