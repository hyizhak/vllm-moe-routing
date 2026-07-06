# Measuring Goodput and the MoE Time Breakdown

## 1. Goodput under SLO

### Inline (seamless with the existing m-sweep workflow)

Yes — no new flags on `run_m_sweep.py`. Add an `slo:` block to the workload
template (`experiments/combos.yaml`, or whatever you pass via
`--config-template`); `run_m_sweep.py` copies every template key into the
per-run `run_sweep.py` config, which turns it into `--goodput` for the
benchmark client:

```yaml
# in combos.yaml / combos-<model>.yaml — all keys optional, any subset
slo:
  ttft_ms: 2000
  tpot_ms: 100
  e2el_ms: 30000
```

A request counts as "good" only if it meets **all** listed SLOs. Every
result json then contains `request_goodput` (good requests/s) and
`slo_attainment` (fraction of completed requests meeting the SLO), and the
existing analysis picks them up automatically:

- `plot_throughput.py --metrics goodput,slo_attainment ...` (also included
  in `diagnostics`)
- `summarize_laser_wins.py` (both metrics are in `HIGHER_IS_BETTER`)

### Offline (choose/refine SLOs after the sweep, no re-running)

Per-request `ttfts`/`tpots`/`e2els`/`successes` are now **always saved** in
every result json (~20 KB extra, no flag needed), so goodput for any SLO can
be recomputed later:

```bash
# SLO grid + baseline-derived multipliers, one table+CSV per model
python compute_goodput.py --model deepseek -p dpep2 --mode comm-only \
    --results-root results \
    --slo ttft:2000,tpot:100 --tpot-multipliers 1.25,1.5,2

# or recompute goodput inside the plots for an arbitrary SLO
python plot_throughput.py --model deepseek --p dpep2 --mode comm-only \
    --metrics goodput --slo tpot:100,ttft:2000
```

The multiplier rule: SLO = k × the **baseline** config's median metric at
its lowest arrival rate (printed when it runs).

**Caveats**
- Only jsons produced after this change carry per-request data. Old result
  dirs still load fine (goodput plots/rows are skipped gracefully), but
  `run_sweep.py` **skips existing result files** — use a fresh `--result-dir`
  (or delete old jsons) so a sweep doesn't end up half old-format.
- `--slo` in `plot_throughput.py` needs the raw jsons (it automatically
  prefers them over the `-analysis` CSV, which drops per-request lists).

## 2. MoE time breakdown (dispatch / compute / combine vs step time)

### What it measures and how

CUDA events bracket the three MoE phases of every layer forward —
DeepEP/PPLX runs are bracketed inside `FusedMoEModularKernel`, and the
allgather_reducescatter (naive DP) path is bracketed around
`get_ep_group().dispatch` / `quant_method.apply` / `combine` — plus one
"total" bracket around each whole model forward. Events are harvested
lazily (no sync in the step) and written to per-rank jsonl files. From
those you get: comm share of MoE time, comm share of step time
(decode/prefill split), per-layer comm totals, and the Amdahl ceiling
table (`max speedup = 1/(1 − c·z)` for traffic reduction z).

### Captured automatically by `log_laser.py`

`log_laser.py` runs now record the time breakdown **by default** alongside
the balancing logs (generation there is already `enforce_eager`, so phase
coverage is complete). Per experiment you get, next to
`balancing_log/<run>_moe_chunked_log.jsonl`:

- `balancing_log/<run>_moe_timing[.dp<D>].rank<R>.jsonl` — raw per-phase rows
- `balancing_log/<run>_moe_timing_summary.txt` — the analyzer report
  (comm shares + Amdahl table; headline lines are also echoed to stdout)

Opt out with `--no-moe-timing`. To re-analyze later:
`python analyze_time_breakdown.py --log-prefix balancing_log/<run>_moe_timing`.

### For serving runs — the old log scripts are NOT enough

`enable_laser_logging` / `laser_moe_log.jsonl` / the balancing logs are a
separate channel and contain no timing. The breakdown needs:

1. **The timing env toggle** on the server. Either directly:

   ```bash
   VLLM_MOE_PHASE_TIMING=1 VLLM_MOE_PHASE_TIMING_FILE=/tmp/moe_timing \
       vllm serve ... -O.cudagraph_mode=NONE
   ```

   or through the harness (sets the env per server run, one file stem per
   sweep setting):

   ```bash
   python run_m_sweep.py ... --moe-timing-file /tmp/moe_timing \
       --cudagraph-mode none
   ```

2. **Eager mode** (`cudagraph NONE`) for full phase coverage: captured
   decode graphs never execute the Python brackets, so with graphs on you
   only get step totals, no per-phase rows. (Step totals remain valid
   either way.) Because of the eager overhead, do timing in a dedicated
   run, not in the paper throughput runs — with the env unset the timer
   costs nothing.

3. **The analyzer**:

   ```bash
   python analyze_time_breakdown.py --log-prefix /tmp/moe_timing \
       --traffic-reduction 0.3 --per-layer
   ```

   `--decode-token-threshold` (default 1024) classifies steps as decode
   when `num_tokens` ≤ threshold; set it just above your per-rank
   concurrency. Warmup/dummy-batch rows are excluded automatically.

### Reference numbers from this box (2×A100, DP2/EP2 AgRs, deepseek-moe, gsm8k ar=2)

Decode: dispatch+combine ≈ **26–28 % of step time** (≈ 41 % of MoE time);
prefill ≈ 15 %. Amdahl: a 30 % remote-traffic cut caps decode speedup at
≈ 1.09× — i.e. the observed 7–10 % TPOT gains are close to the ceiling of
this configuration.
