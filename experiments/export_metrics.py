"""Persist I_agg / MV / RF -- aggregate and per-layer -- for every profiled cell.

Writes two CSVs under experiments/full-results/:

  metrics_per_config.csv  one row per (root, model, dataset, m, variant, phase)
  metrics_per_layer.csv   one row per (that key, layer)

Definitions come from utils/ht_sidecar_source, which is authoritative:

  il / I_agg  max / mean over the GLOBAL per-expert assignment counts
  mv          (max - mean) / mean over the same counts
  rf          remote / total assignments (assignment-level, send_per_expert)

Both expert-level and RANK-level il/mv are emitted. Rank-level is what
post_balance actually optimises (cap = factor * mean_rank_load), and it is
reported at the physical EP=2 partition and at the 8-rank partition the
VLLM_LASER_PB_VIRTUAL_RANKS=8 runs simulated.

phase='decode' applies the decode-tail filter (send_rows window + last
max_tokens steps); phase='all' pools prefill and decode, which is the pooled
convention used for the RF headline numbers.

Two quantile bases are emitted per metric, because the plotters disagree:

  <m>_p50/p95/p99       quantile over PER-STEP means (layers averaged within
                        a step first). plot_balance_score's I_agg-vs-d uses
                        this basis.
  <m>_flat_p50/p95/p99  quantile over the flat (step, layer) distribution.
                        plot_comm_score's RF-vs-d uses this basis.

They agree at p50 (~0.005 apart on RF) but not in the tail -- averaging over
layers erases cross-layer spread, so per-step rf_p95 runs ~0.06 below the
flat rf_p95. Emitting both is what lets the plotters render from this CSV
instead of the untracked sidecars.
"""
import argparse
import csv
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.ht_sidecar_source import (  # noqa: E402
    decode_step_budget,
    load_step_layer_frame,
)

ROOT = Path(__file__).resolve().parent / 'full-results'
CELL_RE = re.compile(r'^(?P<model>[^-]+)-(?P<dataset>.+)-bs(?P<batch>\d+)-'
                     r'm(?P<m>\d+)(?P<suffix>.*)$')


def quant(vals, q):
    if not vals:
        return float('nan')
    v = sorted(vals)
    p = q * (len(v) - 1)
    lo = int(p)
    fr = p - lo
    return v[-1] if lo + 1 >= len(v) else v[lo] * (1 - fr) + v[lo + 1] * fr


def records_for_phase(sidecar, batch, phase):
    """(step, layer) records for one phase, straight from the plotters' loader.

    This deliberately delegates to load_step_layer_frame instead of
    reapplying the phase filters here. The two used to be independent
    implementations and disagreed on which steps survive -- this module kept
    a step only when EVERY layer fell inside the send_rows window, while the
    loader filters row by row and then takes the tail -- which shifted the
    exported statistics by up to 0.019 against what the plotters draw from
    the very same sidecars. Since the CSV exists to stand in for those
    sidecars, one loader has to be authoritative for both.
    """
    sidecar = Path(sidecar)
    frame = load_step_layer_frame(
        sidecar, batch, decode_step_budget(sidecar), phase=phase
    )
    if frame.empty:
        return []
    out = []
    for rec in frame.to_dict('records'):
        row = {'step': rec['step'], 'layer': rec['layer']}
        for name in ('il', 'mv', 'il_rank2', 'mv_rank2', 'il_rank8', 'mv_rank8'):
            value = rec.get(name)
            if value is not None and value == value:  # drop NaN
                row[name] = value
        rf = rec.get('remote_fraction')
        if rf is not None and rf == rf:
            row['rf'] = rf
            row['rem'] = rec['tokens_sent']
            row['den'] = rec['total_assignments']
            # Which RF definition the loader could compute: 'assignment' when
            # the sidecar carries send_per_expert (runs after 2026-08-11),
            # else the copy-level fallback. The two are not comparable, so the
            # label travels with the numbers.
            row['rf_kind'] = rec.get('rf_kind')
        out.append(row)
    return out


METRICS = ('il', 'mv', 'il_rank2', 'mv_rank2', 'il_rank8', 'mv_rank8', 'rf')


def apply_trim(records, trim_head, trim_tail):
    """Drop whole steps from each end, as the paired trace analysis does.

    The controlled-A/B gates trim the racy chunked-prefill head and the
    drain-edge tail before comparing runs; trimming the sidecar the same way
    keeps these metrics on the same step span as the numbers they are read
    beside. Trimming is by step position, not row, so a step is dropped with
    all of its layers.
    """
    if not (trim_head or trim_tail) or not records:
        return records
    steps = sorted({r['step'] for r in records})
    stop = len(steps) - trim_tail if trim_tail else len(steps)
    kept = set(steps[trim_head:stop])
    if not kept:
        raise ValueError(
            f'Trimming head={trim_head}, tail={trim_tail} removes all '
            f'{len(steps)} steps'
        )
    return [r for r in records if r['step'] in kept]


# Columns that identify a row rather than measure it.
_KEY_FIELDS = ('root', 'model', 'dataset', 'batch', 'm', 'tag', 'variant',
               'phase', 'layer')
# Columns that must agree between directions before they may be averaged.
_MATCH_FIELDS = ('n_steps', 'n_layers', 'rf_kind')


def average_directions(row_lists):
    """Mean of the same rows across replay directions.

    Guards first: coverage (n_steps/n_layers) and rf_kind must agree, since
    averaging an assignment-level RF with a copy-level one, or a 254-step leg
    with a 267-step one, would silently produce a number that describes
    neither leg.
    """
    merged = collections.OrderedDict()
    for rows in row_lists:
        for row in rows:
            key = tuple(row.get(f) for f in _KEY_FIELDS)
            merged.setdefault(key, []).append(row)
    out = []
    for key, group in merged.items():
        if len(group) != len(row_lists):
            continue  # present in only one direction; not averageable
        for field in _MATCH_FIELDS:
            values = {r.get(field) for r in group}
            if len(values) != 1:
                raise ValueError(
                    f'Cannot average directions for {key}: {field} differs '
                    f'({values})'
                )
        row = dict(group[0], direction='avg')
        for field, value in group[0].items():
            if field in _KEY_FIELDS or field in _MATCH_FIELDS:
                continue
            if field == 'direction':
                continue
            try:
                nums = [float(r[field]) for r in group]
            except (TypeError, ValueError):
                continue  # non-numeric (e.g. blank): keep the first leg's
            row[field] = round(sum(nums) / len(nums), 6)
        out.append(row)
    return out


def summarize(by_phase, key, cfg_rows, layer_rows):
    for phase in ('all', 'decode'):
        sel = by_phase.get(phase) or []
        if not sel:
            continue
        # per-config: mean over layers within a step, then percentiles
        by_step = collections.defaultdict(lambda: collections.defaultdict(list))
        by_layer = collections.defaultdict(lambda: collections.defaultdict(list))
        rem = den = 0
        for r in sel:
            for mname in METRICS:
                if mname in r:
                    by_step[r['step']][mname].append(r[mname])
                    by_layer[r['layer']][mname].append(r[mname])
            rem += r.get('rem', 0)
            den += r.get('den', 0)
        # rem/den are kept alongside the ratio so pooled RF can be re-pooled
        # across cells (datasets, m) with the correct assignment weights --
        # averaging rf_pooled would weight a 164-problem humaneval cell like a
        # 14k-question mmlu one.
        # A cell should be all one RF kind; join if not, so a mixed cell is
        # visible rather than silently averaged across two definitions.
        kinds = sorted({r['rf_kind'] for r in sel if r.get('rf_kind')})
        row = dict(key, phase=phase, n_steps=len(by_step), n_layers=len(by_layer),
                   rf_kind='/'.join(kinds),
                   rf_pooled=round(rem / den, 6) if den else '',
                   remote_assignments=int(rem), total_assignments=int(den))
        for mname in METRICS:
            series = [sum(v[mname]) / len(v[mname])
                      for v in by_step.values() if v.get(mname)]
            # Flat basis: every (step, layer) observation, un-averaged. Keeps
            # the cross-layer spread that the per-step mean throws away.
            flat = [r[mname] for r in sel if mname in r]
            for q, tag in ((.5, 'p50'), (.95, 'p95'), (.99, 'p99')):
                row[f'{mname}_{tag}'] = (round(quant(series, q), 6)
                                         if series else '')
                row[f'{mname}_flat_{tag}'] = (round(quant(flat, q), 6)
                                              if flat else '')
        cfg_rows.append(row)
        for layer, vals in by_layer.items():
            lrow = dict(key, phase=phase, layer=layer,
                        n_steps=len(vals.get('il', [])))
            for mname in METRICS:
                v = vals.get(mname)
                lrow[f'{mname}_p50'] = round(quant(v, .5), 6) if v else ''
                lrow[f'{mname}_p95'] = round(quant(v, .95), 6) if v else ''
                lrow[f'{mname}_mean'] = round(sum(v) / len(v), 6) if v else ''
            layer_rows.append(lrow)


# Roots that recorded their own top-k baseline. Every other root reuses the
# baseline of the tree it was branched from, so its replay_base is skipped to
# avoid emitting the same rows twice. The HT and LL trees each own one: they
# are different all2all backends, so their baselines are not interchangeable.
BASELINE_ROOTS = ('profiling', 'profiling-ll')

ALL_ROOTS = {
    # DeepEP high-throughput (the serving-gain tree).
    'profiling': 'comm-only',
    # DeepEP low-latency.
    'profiling-ll': 'topk/comm-only',
    'profiling-ll-pb-cf1p1': 'pb-only-ep2-cf1p1',
    'profiling-ll-pb-ep8-cf1p1': 'pb-only-ep8sim-cf1p1',
    'profiling-ll-pb-ep2-cf1p0': 'pb-only-ep2-cf1p0',
    'profiling-ll-pb-ep8sim-cf1p0': 'pb-only-ep8sim-cf1p0',
    'profiling-ll-capfactor': 'pb-only-capfactor',
    'profiling-ll-cf-timed': 'pb-only-cf-timed',
    'profiling-ll-ep2-cf1p0-timed': 'pb-only-ep2-cf1p0-timed',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--roots',
        nargs='+',
        default=None,
        choices=sorted(ALL_ROOTS),
        help='Result trees under full-results/ to export (default: all).',
    )
    parser.add_argument(
        '--direction',
        choices=('fwd', 'rev', 'avg'),
        default='fwd',
        help=(
            'Which replay leg to read: fwd = replay_base/replay_laser, '
            'rev = the _r reversed replays, avg = the mean of both fixed '
            'token-stream directions. The leg is recorded in a direction '
            'column, so exporting fwd and rev separately also keeps them '
            'distinguishable in one CSV.'
        ),
    )
    parser.add_argument('--trim-head', type=int, default=0)
    parser.add_argument(
        '--trim-tail',
        type=int,
        default=0,
        help=(
            'Drop this many whole steps from each end before summarising, '
            'matching the trims the paired trace analysis applies.'
        ),
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=ROOT,
        help='Directory for the two CSVs (default: experiments/full-results).',
    )
    return parser.parse_args()


def collect(args, direction):
    """Config and per-layer rows for one replay direction."""
    suffix = '' if direction == 'fwd' else '_r'
    roots = {
        name: ALL_ROOTS[name] for name in (args.roots or ALL_ROOTS)
    }
    cfg_rows, layer_rows = [], []
    for root, _label in roots.items():
        base = ROOT / root
        if not base.is_dir():
            continue
        for cell in sorted(base.glob('*-bs*-m*')):
            mt = CELL_RE.match(cell.name)
            if not mt:
                continue
            batch = int(mt.group('batch'))
            for stage, variant in ((f'replay_base{suffix}', 'topk'),
                                   (f'replay_laser{suffix}', 'laser')):
                sc = cell / stage / 'ht_sidecar'
                if not sc.is_dir():
                    continue
                if variant == 'topk' and root not in BASELINE_ROOTS:
                    continue  # shared baseline, recorded once
                by_phase = {
                    p: apply_trim(records_for_phase(sc, batch, p),
                                  args.trim_head, args.trim_tail)
                    for p in ('all', 'decode')
                }
                if not any(by_phase.values()):
                    continue
                key = dict(root=root, model=mt.group('model'),
                           dataset=mt.group('dataset'), batch=batch,
                           m=int(mt.group('m')),
                           tag=mt.group('suffix').lstrip('-'),
                           direction=direction,
                           variant=('topk' if variant == 'topk'
                                    else _label_variant(root)))
                summarize(by_phase, key, cfg_rows, layer_rows)
                print(f'  {root}/{cell.name}/{stage}: '
                      f"{len(by_phase['all'])} all / "
                      f"{len(by_phase['decode'])} decode step-layer rows",
                      flush=True)
    return cfg_rows, layer_rows


def main():
    args = parse_args()
    if args.trim_head < 0 or args.trim_tail < 0:
        raise SystemExit('--trim-head and --trim-tail must be non-negative')
    if args.direction == 'avg':
        legs = [collect(args, d) for d in ('fwd', 'rev')]
        cfg_rows = average_directions([leg[0] for leg in legs])
        layer_rows = average_directions([leg[1] for leg in legs])
    else:
        cfg_rows, layer_rows = collect(args, args.direction)
    for rows, name in ((cfg_rows, 'metrics_per_config.csv'),
                       (layer_rows, 'metrics_per_layer.csv')):
        if not rows:
            continue
        cols = list(rows[0])
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / name
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print('wrote', out, len(rows), 'rows')


def _label_variant(root):
    return {'profiling': 'comm-only',
            'profiling-ll': 'comm-only',
            'profiling-ll-pb-cf1p1': 'pb-only-ep2-cf1p1',
            'profiling-ll-pb-ep8-cf1p1': 'pb-only-ep8sim-cf1p1',
            'profiling-ll-pb-ep2-cf1p0': 'pb-only-ep2-cf1p0',
            'profiling-ll-pb-ep8sim-cf1p0': 'pb-only-ep8sim-cf1p0',
            'profiling-ll-capfactor': 'pb-only-capfactor',
            'profiling-ll-cf-timed': 'pb-only-cf-timed',
            'profiling-ll-ep2-cf1p0-timed': 'pb-only-ep2-cf1p0-timed'}[root]


if __name__ == '__main__':
    main()
