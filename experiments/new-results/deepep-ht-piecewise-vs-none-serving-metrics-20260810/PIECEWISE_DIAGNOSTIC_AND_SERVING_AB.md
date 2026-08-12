# DeepEP HT PIECEWISE diagnosis and serving A/B

Date: 2026-08-10

## Decision

Do not enable PIECEWISE CUDA graphs by default for DP+EP DeepEP
high-throughput. The failure reproduces without Nsight and is therefore a
serving/backend graph-compatibility issue, not a profiler-created fault.
DeepEP HT remains eager (`CUDAGraphMode.NONE`).

The timeout and transport-sequence symptoms are asynchronous downstream
failures. A diagnostic synchronization immediately after each CUDA graph
replay caught the first observable illegal access on DP rank 1 after graph
piece 2 at `BatchDescriptor(num_tokens=120, uniform_decode=False,
has_lora=False)`. Per-DeepEP-stage, end-of-model, logits, and sampling
synchronizations did not identify a later origin. The trace is in
`../deepep-ht-piecewise-async-diagnostic-boundaries-full-20260810/`.

## Profiler versus serving isolation

- Plain Top-k PIECEWISE, no Nsight: failed in repeat 1 after only 3 completed
  requests; both ranks later surfaced DeepEP CPU receive timeouts.
- Plain Top-k eager, no Nsight: 3/3 repeats completed, 995 requests and
  254,720 output tokens per repeat.
- Eager Nsight start/stop followed by live unprofiled serving: completed
  cleanly.
- PIECEWISE Nsight lifecycle testing also failed, so profiling can add a
  second graph-lifecycle stressor, but it is not required to trigger the core
  serving failure.

## Conditional LASER performance result

LASER comm/locality happened to complete 3/3 PIECEWISE repeats and 3/3 eager
repeats on Mixtral/GSM8K at arrival rate 64 (995 completed requests and
254,720 output tokens per repeat). Values below are means over those three
fresh, unprofiled runs.

| Metric | PIECEWISE | Eager | PIECEWISE change |
|---|---:|---:|---:|
| Completion duration | 60.115 s | 75.128 s | -19.98% |
| Request throughput | 16.552 req/s | 13.244 req/s | +24.97% |
| Output throughput | 4,237.25 tok/s | 3,390.57 tok/s | +24.97% |
| Mean / median / p99 TTFT | 812.5 / 787.2 / 1,581.3 ms | 757.4 / 716.8 / 1,501.1 ms | +7.28% / +9.82% / +5.34% |
| Mean / median / p99 TPOT | 194.5 / 195.9 / 214.4 ms | 250.6 / 253.2 / 264.8 ms | -22.40% / -22.63% / -19.03% |
| Mean / median / p99 E2E | 50,406 / 50,880 / 55,005 ms | 64,663 / 65,292 / 67,949 ms | -22.05% / -22.07% / -19.05% |
| Mean prefill time | 522.4 ms | 484.1 ms | +7.91% |
| Mean decode time | 49,605.8 ms | 63,914.5 ms | -22.39% |
| Mean prefill + decode | 50,128.2 ms | 64,398.6 ms | -22.16% |
| Mean queue time | 0.0206 ms | 0.0192 ms | +7.33% |

PIECEWISE therefore has a real decode-side speed benefit for the LASER
workload, at the cost of worse prefill/TTFT. It is still not an acceptable
default: plain Top-k failed, and the synchronized run eventually caught an
illegal graph replay even when most client requests had completed.

The benchmark JSON's `mean_kv_cache_usage_perc` is not usable for this A/B: it
was derived from two endpoint samples of a gauge that returns to zero. The
periodic server logs observed peaks of about 35.5% for PIECEWISE and 38.8% for
eager, but those coarse samples are reported only as context, not as a precise
mean or performance claim.
