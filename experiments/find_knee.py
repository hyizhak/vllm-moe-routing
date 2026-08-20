#!/usr/bin/env python3
"""Find the serving knee from a vanilla probe result dir and emit an arrival-rate
ladder that brackets it.

The knee is the highest offered rate the server still *keeps up with*: achieved
throughput tracks offered, and per-token latency has not yet lifted off its
low-load floor. That is strictly below capacity (the throughput ceiling reached
while already thrashing), so a ladder anchored on capacity puts rungs at rates
the server can never serve.

This previously took `max(achieved throughput)` as the knee. With a single input
point offered far above capacity -- which is how it was actually driven -- that
is just the collapse-throughput of one overloaded run, and the emitted ladder
ran up to 1.5x of it. In job 39501108 that produced rungs of 78 and 98 req/s for
a server whose ceiling was 65, and the two arms crossed their (different)
ceilings at different rates, so LASER-vs-vanilla in that band compared points on
opposite sides of a cliff. Latency is what separates knee from capacity, so it
is now required.
"""

import glob
import json
import os
import re
import sys

# Saturation gates, in priority order.
#
# PRIMARY -- mean_queue_time_ms: vLLM's own scheduler queue wait, recorded
# server-side in every bench json.  It has no client-measured denominator, so
# it is immune to the drain artifact described below, and it has three orders
# of magnitude of dynamic range across the transition.  Job 40228591 vanilla:
#   mixtral  52/74/89/105/121 -> 0.00 0.00 0.00 0.03 0.44
#   qwen     24/34/44/54/63   -> 0.00 0.00 0.09 2.49 3.27
#   deepseek 28/38/47/55/63   -> 0.00 0.00 0.00 0.00 0.00  (never saturated)
QUEUE_LIFTOFF_MS = 1.0

# FALLBACK when the server metric is absent -- drain normalised by ONE
# REQUEST'S OWN LATENCY.  When issuing stops the client still waits out
# everything in flight, so even a perfectly healthy run overshoots its send
# window by roughly one e2e latency.
#
# This replaces a gate of `duration > 1.10 x window`, i.e. a flat 6 s allowance
# on a 60 s window.  That was dimensionally wrong: the allowance has to scale
# with e2el.  A model with 44 s e2el (qwen, 256 output tokens at ~170 ms each)
# could never pass it at ANY load, and one with 10.7 s e2el (deepseek) passed
# only by rounding, at its lowest rung.  On job 40228591 it reported "no
# offered rate was served cleanly" for qwen and knee=28 for deepseek; both were
# artifacts, and the normalised form agrees with the queue-wait gate on all
# three models (deepseek flat 0.46-0.51, mixtral 0.72-0.82 then 1.17, qwen
# 0.64 -> 0.96 at 54 -> 1.10).
#
# Deliberately NOT gated on achieved/offered: request_throughput is
# completed/duration and duration includes the drain tail, so it reads ~0.90
# even at healthy low load.  That is dilution, not saturation.
DRAIN_PER_E2EL = 0.9

# Second gate in both modes: per-token latency lifting off its low-load floor.
TPOT_LIFTOFF = 1.5

# A send window shorter than a few e2e latencies is ramp-dominated: most
# requests live mostly in the ramp-up or the drain, so NEITHER throughput nor
# latency is a steady-state number and no gate can rescue the run.
MIN_WINDOW_PER_E2EL = 4.0

# The harness never actually delivers the offered rate (job 40228591: 87-94%
# of nominal on all 60 benches, degrading as rate rises).  Below this, the
# ladder is measuring the client.
MIN_SEND_EFFICIENCY = 0.85

LADDER = (0.50, 0.70, 0.85, 1.00, 1.15)


def load(directory):
    pts = []
    for path in glob.glob(os.path.join(directory, "bench_*.json")):
        if re.search(r"\.contaminated\d*\.json$", path):
            continue  # health-gate quarantined window; clean rerun sits beside it
        try:
            with open(path, encoding="utf-8") as source:
                blob = json.load(source)
        except Exception:
            continue
        if blob.get("health_contaminated"):
            continue
        offered = blob.get("request_rate")
        achieved = blob.get("request_throughput")
        if offered is None or achieved is None:
            continue
        pts.append(
            {
                "offered": float(offered),
                "achieved": float(achieved),
                "tpot": blob.get("mean_tpot_ms"),
                "duration": blob.get("duration"),
                "window": blob.get("request_duration"),
                "queue_ms": blob.get("mean_queue_time_ms"),
                "e2el": (blob.get("median_e2el_ms") or 0) / 1000.0 or None,
                "sent": blob.get("sent_requests"),
            }
        )
    pts.sort(key=lambda p: p["offered"])
    return pts


def _delivered(p):
    """True offered rate: what the client actually put on the wire."""
    if p["sent"] and p["window"]:
        return p["sent"] / p["window"]
    return p["offered"]


def find_knee(pts):
    """Return (knee, capacity, note). knee is None when every point saturated."""
    tpots = [p["tpot"] for p in pts if p["tpot"]]
    floor = min(tpots) if tpots else None
    have_queue = any(p["queue_ms"] is not None for p in pts)

    served = []
    for p in pts:
        if p["offered"] <= 0:
            continue
        if have_queue:
            if p["queue_ms"] is None or p["queue_ms"] > QUEUE_LIFTOFF_MS:
                continue
        else:
            if not (p["window"] and p["duration"] and p["e2el"]):
                continue  # cannot judge drain without all three
            if (p["duration"] - p["window"]) / p["e2el"] > DRAIN_PER_E2EL:
                continue
        if floor and p["tpot"] and p["tpot"] > TPOT_LIFTOFF * floor:
            continue
        served.append(p["offered"])

    mode = "server queue wait" if have_queue else "drain per e2e latency"
    if served:
        # Capacity = the highest rate actually DELIVERED while still keeping up.
        # Deliberately not max(achieved): request_throughput is completed over a
        # duration that includes the drain, so it understates by the dilution
        # factor and would put capacity below the knee it is meant to bound.
        by_offered = {p["offered"]: p for p in pts}
        capacity = max(_delivered(by_offered[r]) for r in served)
        return max(served), capacity, f"highest rate served cleanly, by {mode}"
    # Nothing was served: the ceiling is below the lowest rate tested, so the
    # only honest anchor is the smallest rate we know was already too much.
    capacity = min(_delivered(p) for p in pts)
    return None, capacity, f"no offered rate was served cleanly, by {mode}"


def audit(pts):
    """Warn about conditions under which NO gate produces a trustworthy knee."""
    ramp = [p for p in pts if p["window"] and p["e2el"]
            and p["window"] / p["e2el"] < MIN_WINDOW_PER_E2EL]
    if ramp:
        worst = min(p["window"] / p["e2el"] for p in ramp)
        print(
            f"[knee] WARNING: {len(ramp)}/{len(pts)} point(s) have a send window "
            f"under {MIN_WINDOW_PER_E2EL:g}x their own e2e latency (worst "
            f"{worst:.2f}x). Those runs are ramp-dominated -- most requests "
            "spend most of their life ramping up or draining, so neither "
            "throughput nor latency is a steady-state number. Lengthen "
            "--request-duration or shorten the output length.",
            file=sys.stderr,
        )
    slow = [p for p in pts if p["sent"] and p["window"] and p["offered"] > 0
            and (p["sent"] / p["window"]) / p["offered"] < MIN_SEND_EFFICIENCY]
    if slow:
        print(
            f"[knee] WARNING: {len(slow)}/{len(pts)} point(s) delivered under "
            f"{MIN_SEND_EFFICIENCY:.0%} of the offered rate -- the client, not "
            "the server, is the limiter there. Use sent_requests/"
            "request_duration as the true offered rate.",
            file=sys.stderr,
        )


def main():
    if len(sys.argv) < 2:
        print("usage: find_knee.py RESULT_DIR", file=sys.stderr)
        return 2
    pts = load(sys.argv[1])
    if not pts:
        print("4 8 12 16 20")
        print("[knee] no usable benchmarks; emitting conservative ladder", file=sys.stderr)
        return 0

    if len(pts) < 3:
        print(
            f"[knee] WARNING: only {len(pts)} usable point(s) "
            f"({[p['offered'] for p in pts]}). A knee cannot be located from "
            "this; sweep at least 4-5 offered rates spanning low load to "
            "saturation. Falling back to 0.75x capacity.",
            file=sys.stderr,
        )

    audit(pts)
    knee, capacity, note = find_knee(pts)
    fallback = knee is None or len(pts) < 3
    if fallback:
        knee = 0.75 * capacity
        note = (
            f"{note}; using 0.75 x capacity as a provisional anchor -- "
            "re-measure with rates below this before trusting it"
        )
        print(f"[knee] WARNING: {note}", file=sys.stderr)

    if fallback:
        ladder = sorted({max(1, int(round(min(knee * f, capacity)))) for f in LADDER})
    else:
        # knee was observed to be served, so the 1.15x top rung is a deliberate
        # one-step overshoot that makes the bend visible.
        ladder = sorted({max(1, int(round(knee * f))) for f in LADDER})
    print(" ".join(str(x) for x in ladder))
    print(
        f"[knee] knee={knee:.1f} req/s  sustained_capacity={capacity:.1f} req/s  ({note})",
        file=sys.stderr,
    )
    for p in pts:
        if p["window"] and p["duration"] and p["e2el"]:
            drain = f"{(p['duration'] - p['window']) / p['e2el']:.2f}"
        else:
            drain = "n/a"
        tpot = f"{p['tpot']:.1f}" if p["tpot"] else "n/a"
        queue = f"{p['queue_ms']:.2f}" if p["queue_ms"] is not None else "n/a"
        deliv = (
            f"{p['sent'] / p['window']:.1f}"
            if (p["sent"] and p["window"]) else "n/a"
        )
        print(
            f"[knee]   offered={p['offered']:>7.1f} delivered={deliv:>7} "
            f"achieved={p['achieved']:>7.1f} queue_ms={queue:>6} "
            f"drain/e2el={drain:>5} tpot_ms={tpot:>7}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
