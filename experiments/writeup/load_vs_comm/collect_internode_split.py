#!/usr/bin/env python3
"""Split every dispatched row copy by fabric, per cell, for both arms.

The n2x4-dp8 testbed puts EP ranks 0-3 on one node and 4-7 on the other, so the
objective is the INTER-NODE (InfiniBand) hop; own-rank rows never move and
same-node rows travel NVLink.  `byte_attribution_decode` in the analyzer does
not make this distinction -- its `bytes_wire` charges every non-own-rank copy at
one blended effective bandwidth -- so this script recovers the split straight
from the DeepEP sidecar's `send_to_rank` vector:

    own    send_to_rank[ep_rank]                    no transfer
    nvl    other ranks with rank//4 == ep_rank//4   NVLink
    ib     ranks on the other node                  InfiniBand

Per-step-per-rank absolutes: group on (file, seq), mean over steps, then mean
over the 8 ranks.  Steady decode only (`send_rows == prompts_per_rank`) -- the
same matched filter for both arms, and it excludes warmup/prefill/drain without
needing the paired analysis's trim.  Bytes follow the analyzer's convention
(analyze_time_breakdown.py:1827): 2 * rows * token_bytes, dispatch payload plus
combine return.

Usage: collect_internode_split.py [out.csv]
"""
import csv, json, os, glob, sys
from collections import defaultdict

BASE = ('/n/netscratch/yu_lab/Lab/hyizhan/profiling/deepep-ll-n2x4-dp8-39501108'
        '/controlled-profiling')
RANKS_PER_NODE = 4
NODE = lambda r: r // RANKS_PER_NODE
MODELS = (('qwen', 22), ('deepseek', 22), ('mixtral', 5))


def scan(side_dir, bpr):
    """(own, nvl, ib) rows per step per rank, meaned over ranks."""
    per_rank, token_bytes = [], None
    for fn in sorted(glob.glob(os.path.join(side_dir, 'ht_sidecar', '*', '*', '*.jsonl'))):
        steps = defaultdict(lambda: [0, 0, 0])
        with open(fn) as fh:
            for line in fh:
                if '"dummy":true' in line or '"dummy": true' in line:
                    continue
                r = json.loads(line)
                if r.get('dummy') or int(r.get('send_rows', 0)) != bpr:
                    continue
                s2r = r.get('send_to_rank')
                if not s2r:
                    continue
                ep = int(r['ep_rank'])
                token_bytes = int(r.get('token_bytes', 0))
                acc = steps[int(r['seq'])]
                for j, v in enumerate(s2r):
                    acc[0 if j == ep else (1 if NODE(j) == NODE(ep) else 2)] += v
        if steps:
            per_rank.append([sum(v[i] for v in steps.values()) / len(steps)
                             for i in range(3)] + [len(steps)])
    if not per_rank:
        return None
    o, n, i = (sum(p[k] for p in per_rank) / len(per_rank) for k in range(3))
    return dict(own=o, nvl=n, ib=i, disp=o + n + i, token_bytes=token_bytes,
                ranks=len(per_rank), steps=sum(p[3] for p in per_rank) / len(per_rank))


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'internode_split.csv')
    rows = []
    for arm in ('laser-comm', 'laser-load'):
        for model, m in MODELS:
            for ds in ('gsm8k', 'humaneval'):
                for bpr in (512, 64):
                    cell = os.path.join(
                        BASE, arm, f'{model}-{ds}-deepep-ll-n2x4-dp8-bpr{bpr}-m{m}')
                    b = scan(os.path.join(cell, 'replay_base'), bpr)
                    l = scan(os.path.join(cell, 'replay_laser'), bpr)
                    if not b or not l:
                        print(f'  MISSING {arm} {model}-{ds}-bpr{bpr}', file=sys.stderr)
                        continue
                    mb = lambda r, tb: 2 * r * tb / 1e6
                    rec = dict(
                        arm='comm' if arm == 'laser-comm' else 'load',
                        model=model, dataset=ds, prompts_per_rank=bpr,
                        steps=round(b['steps'], 1),
                        base_own=round(b['own'], 1), base_nvl=round(b['nvl'], 1),
                        base_ib=round(b['ib'], 1), base_disp=round(b['disp'], 1),
                        laser_own=round(l['own'], 1), laser_nvl=round(l['nvl'], 1),
                        laser_ib=round(l['ib'], 1), laser_disp=round(l['disp'], 1),
                        base_ib_share=round(b['ib'] / b['disp'], 4),
                        laser_ib_share=round(l['ib'] / l['disp'], 4),
                        d_ib_rows=round(l['ib'] - b['ib'], 1),
                        d_ib_pct=round(100 * (l['ib'] - b['ib']) / b['ib'], 2),
                        d_nvl_rows=round(l['nvl'] - b['nvl'], 1),
                        d_nvl_pct=round(100 * (l['nvl'] - b['nvl']) / b['nvl'], 2),
                        d_ib_MB=round(mb(l['ib'], l['token_bytes'])
                                      - mb(b['ib'], b['token_bytes']), 1),
                        d_wire_MB=round(mb(l['nvl'] + l['ib'], l['token_bytes'])
                                        - mb(b['nvl'] + b['ib'], b['token_bytes']), 1),
                    )
                    rec['ib_over_wire'] = (round(rec['d_ib_MB'] / rec['d_wire_MB'], 3)
                                           if rec['d_wire_MB'] else '')
                    rows.append(rec)
                    print(f"{rec['arm']:5} {model:9} {ds:10} bpr{bpr:<4} "
                          f"IB {rec['base_ib']:>9,.0f} -> {rec['laser_ib']:>9,.0f} "
                          f"({rec['d_ib_pct']:>7.2f}%)  share {rec['base_ib_share']:.4f} -> "
                          f"{rec['laser_ib_share']:.4f}   NVLink {rec['d_nvl_pct']:>+7.2f}%  "
                          f"dIB {rec['d_ib_MB']:>8,.1f} MB  dwire {rec['d_wire_MB']:>8,.1f} MB")
                    sys.stdout.flush()
    if rows:
        with open(out_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f'\nwrote {out_path} ({len(rows)} cells)')


if __name__ == '__main__':
    main()
