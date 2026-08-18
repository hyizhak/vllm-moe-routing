#!/usr/bin/env python3
"""Post-hoc routing-state fingerprint for a profiled A/B stage.

Reads trace.2.sqlite and prints the invariants that separate a healthy
engine instance from the anomalous one observed on 2026-08-18
(comm-tail fwd replay: decode-GEMM median 269 us vs 780-820 healthy,
laser-op avg 23 us vs 49, combine avg 207 us vs 51):
  decode-GEMM median, laser-op avg, dispatch/combine avg, per-kernel
  clock controls (attention, silu).
Exit code 1 if --expect-gemm-min is given and the median falls below it.
"""
import sqlite3
import sys

path = sys.argv[1]
expect_min = None
if "--expect-gemm-min" in sys.argv:
    expect_min = float(sys.argv[sys.argv.index("--expect-gemm-min") + 1])

db = sqlite3.connect(path)

def stat(pattern):
    return db.execute(
        "SELECT count(*), avg(k.end-k.start)/1e3 "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.demangledName=s.id "
        f"WHERE s.value LIKE '{pattern}'"
    ).fetchone()

rows = [r[0] for r in db.execute(
    "SELECT (k.end-k.start)/1000.0 FROM CUPTI_ACTIVITY_KIND_KERNEL k "
    "JOIN StringIds s ON k.demangledName=s.id "
    "WHERE s.value='batched_triton_kernel' ORDER BY k.start")]
n = len(rows)
mid = sorted(rows[n // 3:2 * n // 3])
gemm_med = mid[len(mid) // 2] if mid else float("nan")

out = {"decode_gemm_med_us": round(gemm_med, 1)}
for pat, label in (("%laserRouting%", "laser_op"),
                   ("%internode_ll::dispatch%", "dispatch"),
                   ("%internode_ll::combine%", "combine"),
                   ("%FlashAttnFwdSm90%", "attn_clockctl"),
                   ("%act_and_mul%", "silu_clockctl")):
    cnt, avg = stat(pat)
    out[label] = f"n={cnt} avg={avg:.1f}us" if cnt else "absent"
for k, v in out.items():
    print(f"{k:22} {v}")
if expect_min is not None and gemm_med < expect_min:
    print(f"FINGERPRINT FAIL: decode-GEMM median {gemm_med:.0f} < {expect_min:.0f}")
    sys.exit(1)
print("FINGERPRINT OK" if expect_min is not None else "")
