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

Lightweight NVTX ranges identify the three MoE phases of every layer forward
and each whole model forward. Nsight Systems projects eager launches directly.
For CUDA graphs, a short startup capture associates the same phase ranges with
the graph-node IDs created inside them; node-level tracing then joins those IDs
to measured graph replays. Profiling itself does not change CUDA graph mode;
the normal platform compatibility checks still apply (notably, DP+EP DeepEP HT
is forced eager). The vLLM process no longer creates timing events,
synchronizes, drains an event ring, or writes a JSON row for every phase.

The analyzer reports communication share of MoE GPU time, communication share
of the projected model-forward GPU span (decode/prefill split), per-layer
communication totals, and the Amdahl ceiling
(`max speedup = 1/(1 − c·z)`). It also reads Nsight's
`PROFILER_OVERHEAD` records and reports both overhead inside the measured
trace span and all recorded profiler work. An unprofiled A/B run is still the
authoritative measurement of end-to-end slowdown.

### Captured automatically by `log_laser.py`

`log_laser.py` runs capture an Nsight report **by default** (generation there
is already `enforce_eager`, so phase coverage is complete). The driver
re-launches itself under `nsys`, gates capture around `LLM.generate`, and
writes:

- `balancing_log/<model>-<dataset>_moe_time_breakdown*.nsys-rep`
- `balancing_log/<model>-<dataset>_moe_time_breakdown*.sqlite`
- matching `_summary.txt` and `_summary.json` analyzer outputs

Nsight adds `.1`, `.2`, ... when one launch contains multiple capture windows.
The analyzer automatically uses a metadata-only first report to decode graph
nodes and omits it from timing summaries.

Opt out with `--no-nsys-profile` (`--no-moe-timing` is retained as an alias),
or choose an output stem with `--nsys-output`. To re-analyze later:

```bash
python analyze_time_breakdown.py \
    balancing_log/deepseek-gsm8k_moe_time_breakdown*.nsys-rep --per-layer
```

### For serving runs — the old log scripts are NOT enough

`enable_laser_logging` / `laser_moe_log.jsonl` / the balancing logs are a
separate channel and contain no timing. The breakdown needs:

1. **Use the serving harness** (recommended):

   ```bash
   python run_m_sweep.py ... --nsys-profile
   ```

   It prepends the low-overhead Nsight settings (`cuda,nvtx` only; CPU
   sampling, context-switch tracing, backtraces, CUDA-event tracing, and
   periodic flushes off), enables vLLM's CUDA-profiler endpoint, requests CUDA
   graph tracing at node granularity, exports SQLite, and runs the analyzer
   after server shutdown.

   Profiling is disposable by default. The harness runs at most 64 diagnostic
   requests (configurable with `--nsys-profile-prompts`, with injection also
   bounded by `--nsys-capture-seconds`), leaves collection active until all
   requests drain, terminates that server, then waits for Nsight export. A
   profiled CUDA context is never reused for a serving measurement. Use a
   separate unprofiled run for throughput, latency, and goodput. The diagnostic
   benchmark JSON records the request count and profiler-control latency; the
   capture manifest records that the server was disposable, whether it was
   reused, total profiled-server wall time, and shutdown/export time.

   Every variant result directory receives
   `moe_time_breakdown*.{nsys-rep,sqlite}` and summary files. Use
   `--nsys-output-dir DIR` to centralize them. `--no-nsys-disposable` is only
   for explicit profiler-lifecycle debugging.

   The equivalent manual server/client flow is:

   ```bash
   VLLM_TORCH_CUDA_PROFILE=1 VLLM_MOE_NSYS_PROFILE=1 \
   VLLM_WORKER_MULTIPROC_METHOD=spawn \
   nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
       --backtrace=none --cuda-event-trace=false --cuda-flush-interval=0 \
       --flush-on-cudaprofilerstop=false \
       --cuda-graph-trace=node:host-only \
       --capture-range=cudaProfilerApi --capture-range-end=repeat \
       --wait=all --export=sqlite --force-overwrite=true \
       --output=/tmp/moe_time_breakdown vllm serve ...

   python utils/benchmark_serving.py ... --profile --profile-disposable
   # After the diagnostic requests drain, terminate the server and let nsys
   # finish/export. Do not use this process for an unprofiled serving run.
   ```

2. **CUDA graphs are preserved where the serving backend supports them**:
   phase ranges execute once while vLLM constructs its normal graphs. The
   analyzer maps graph-node creation IDs to node-level replay activity, so it
   does not need Python phase ranges during each replay.
   `VLLM_MOE_NSYS_CAPTURE_GRAPHS=1` gates the short startup metadata capture.
   With `VLLM_MOE_NSYS_PROFILE` unset, the MoE annotation hot path is disabled.

   DeepEP high-throughput with DP/EP is the exception. Sustained unprofiled
   serving reproduced an asynchronous illegal memory access with PIECEWISE
   graphs, and a synchronization immediately after replay localized it to a
   graph piece rather than to Nsight, logits, or sampling. vLLM therefore
   forces `CUDAGraphMode.NONE` for this backend. A requested PIECEWISE/FULL
   mode is not treated as a prestarted graph capture by the profiler harness.
   Use another all-to-all backend for graph-enabled profiling.

   Node-level graph tracing is inherently more expensive than graph-level
   tracing. The analyzer reports Nsight's in-window `PROFILER_OVERHEAD` while
   capture finalization is logged separately. Neither number substitutes for
   an independent unprofiled A/B run: shutdown/export latency is not request
   overhead, and the diagnostic workload itself runs under tracing.

3. **The analyzer**:

   ```bash
   python analyze_time_breakdown.py /tmp/moe_time_breakdown*.nsys-rep \
       --traffic-reduction 0.3 --per-layer
   ```

   `--decode-token-threshold` (default 1024) classifies steps as decode
   when `num_tokens` ≤ threshold; set it just above your per-rank
   concurrency. Graph-construction-only ranges do not form projected serving
   steps. `--skip-first-steps` remains available if an analysis should discard
   early diagnostic steps.

### Reference numbers from this box (2×A100, DP2/EP2 AgRs, deepseek-moe, gsm8k ar=2)

Decode: dispatch+combine ≈ **26–28 % of step time** (≈ 41 % of MoE time);
prefill ≈ 15 %. Amdahl: a 30 % remote-traffic cut caps decode speedup at
≈ 1.09× — i.e. the observed 7–10 % TPOT gains are close to the ceiling of
this configuration.
