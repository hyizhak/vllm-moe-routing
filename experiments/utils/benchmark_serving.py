# SPDX-License-Identifier: Apache-2.0
r"""Benchmark online serving throughput.

On the server side, run one of the following commands:
    vLLM OpenAI API server
    vllm serve <your_model> \
        --swap-space 16 \
        --disable-log-requests

On the client side, run:
    python benchmarks/benchmark_serving.py \
        --backend <backend> \
        --model <your_model> \
        --dataset-name sharegpt \
        --dataset-path <path to dataset> \
        --request-rate <request_rate> \ # By default <request_rate> is inf
        --num-prompts <num_prompts> # By default <num_prompts> is 1000

    when using tgi backend, add
        --endpoint /generate_stream
    to the end of the command above.
"""

import argparse
import asyncio
import gc
import json
import math
import os
import random
import time
import warnings
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional
import re
import aiohttp

import numpy as np
from tqdm.asyncio import tqdm
from transformers import PreTrainedTokenizerBase

from backend_request_func import (
    ASYNC_REQUEST_FUNCS,
    OPENAI_COMPATIBLE_BACKENDS,
    RequestFuncInput,
    RequestFuncOutput,
)

try:
    from vllm.transformers_utils.tokenizer import get_tokenizer
except ImportError:
    from backend_request_func import get_tokenizer

try:
    from vllm.utils import FlexibleArgumentParser
except ImportError:
    from argparse import ArgumentParser as FlexibleArgumentParser

from benchmark_dataset import (
    AIMODataset,
    ASRDataset,
    BurstGPTDataset,
    ConversationDataset,
    HuggingFaceDataset,
    GSM8KDataset,
    HumanEvalDataset,
    ImbalancedRandomDataset,
    InstructCoderDataset,
    MTBenchDataset,
    NextEditPredictionDataset,
    RandomDataset,
    SampleRequest,
    ShareGPTDataset,
    SonnetDataset,
    VisionArenaDataset,
)
from benchmark_utils import convert_to_pytorch_benchmark_format, write_to_json

MILLISECONDS_TO_SECONDS_CONVERSION = 1000

PROM_TIMEOUT = aiohttp.ClientTimeout(total=60)

async def _fetch_prometheus_text(base_url: str) -> str:
    url = base_url.rstrip("/") + "/metrics"
    async with aiohttp.ClientSession(timeout=PROM_TIMEOUT, trust_env=True) as s:
        async with s.get(url) as r:
            r.raise_for_status()
            return await r.text()

# Sums all samples of a metric (across engines/models/labels).
_METRIC_LINE_RE_TMPL = r'^{name}(?:\{{[^}}]*\}})?\s+([0-9eE+\-\.]+)\s*$'

def _sum_metric_value(text: str, metric_name: str) -> float:
    pat = re.compile(_METRIC_LINE_RE_TMPL.format(name=re.escape(metric_name)), re.M)
    vals = [float(m.group(1)) for m in pat.finditer(text)]
    return float(sum(vals)) if vals else 0.0

def _counter_delta(text0: str, text1: str, metric_name: str) -> float:
    """Return delta(metric_name) over [text0,text1]."""
    v0 = _sum_metric_value(text0, metric_name)
    v1 = _sum_metric_value(text1, metric_name)
    return v1 - v0

def _hist_mean(text0: str, text1: str, base: str) -> float:
    """Return delta(_sum)/delta(_count) for histogram 'base' over [text0,text1]."""
    s0 = _sum_metric_value(text0, base + "_sum")
    c0 = _sum_metric_value(text0, base + "_count")
    s1 = _sum_metric_value(text1, base + "_sum")
    c1 = _sum_metric_value(text1, base + "_count")
    ds, dc = (s1 - s0), (c1 - c0)
    return (ds / dc) if dc > 0 else 0.0

def _gauge_triplet(text0: str, text1: str, metric_names: list[str]) -> tuple[float, float, float, str]:
    """
    Try several gauge names in order; return (start, end, delta, used_name).
    This handles deployments where names differ (e.g., kv_cache vs gpu_cache).
    """
    for name in metric_names:
        v0 = _sum_metric_value(text0, name)
        v1 = _sum_metric_value(text1, name)
        if v0 != 0.0 or v1 != 0.0:
            return v0, v1, (v1 - v0), name
    # If all are zero, still report using the first name
    v0 = _sum_metric_value(text0, metric_names[0])
    v1 = _sum_metric_value(text1, metric_names[0])
    return v0, v1, (v1 - v0), metric_names[0]


@dataclass
class BenchmarkMetrics:
    completed: int
    total_input: int
    total_output: int
    request_throughput: float
    request_goodput: float
    output_throughput: float
    total_token_throughput: float
    mean_ttft_ms: float
    median_ttft_ms: float
    std_ttft_ms: float
    percentiles_ttft_ms: list[tuple[float, float]]
    mean_tpot_ms: float
    median_tpot_ms: float
    std_tpot_ms: float
    percentiles_tpot_ms: list[tuple[float, float]]
    mean_itl_ms: float
    median_itl_ms: float
    std_itl_ms: float
    percentiles_itl_ms: list[tuple[float, float]]
    # E2EL stands for end-to-end latency per request.
    # It is the time taken on the client side from sending
    # a request to receiving a complete response.
    mean_e2el_ms: float
    median_e2el_ms: float
    std_e2el_ms: float
    percentiles_e2el_ms: list[tuple[float, float]]
    # Server-side metrics, to be filled in later.
    server_mean_prefill_time_ms: float = 0.0
    server_mean_decode_time_ms: float = 0.0
    server_mean_infer_time_ms: float = 0.0
    server_mean_queue_time_ms: float = 0.0
    server_mean_kv_cache_usage_perc: float = 0.0


async def get_request(
    input_requests: list[SampleRequest],
    request_rate: float,
    burstiness: float = 1.0,
    request_duration: Optional[float] = None,
    max_requests: Optional[int] = None,
) -> AsyncGenerator[SampleRequest, None]:
    """
    Asynchronously generates requests at a specified rate
    with OPTIONAL burstiness.

    Args:
        input_requests:
            A list of input requests, each represented as a SampleRequest.
        request_rate:
            The rate at which requests are generated (requests/s).
        burstiness (optional):
            The burstiness factor of the request generation.
            Only takes effect when request_rate is not inf.
            Default value is 1, which follows a Poisson process.
            Otherwise, the request intervals follow a gamma distribution.
            A lower burstiness value (0 < burstiness < 1) results
            in more bursty requests, while a higher burstiness value
            (burstiness > 1) results in a more uniform arrival of requests.
        request_duration (optional):
            If set, generate requests until this many seconds have elapsed.
            The request list is reused as needed.
        max_requests (optional):
            If set, generate at most this many requests. The request list is
            reused as needed.
    """
    if not input_requests:
        return
    if request_duration is not None and request_duration <= 0:
        return
    if max_requests is not None and max_requests <= 0:
        return
    if request_duration is not None and (
        request_rate == float("inf") or request_rate <= 0
    ):
        raise ValueError(
            "--request-duration requires a positive finite --request-rate"
        )

    # Calculate scale parameter theta to maintain the desired request_rate.
    assert burstiness > 0, (
        f"A positive burstiness factor is expected, but given {burstiness}."
    )
    theta = 1.0 / (request_rate * burstiness)

    start_time = time.perf_counter()
    request_idx = 0
    sent_requests = 0

    while True:
        if max_requests is not None and sent_requests >= max_requests:
            break
        if (
            request_duration is None
            and max_requests is None
            and sent_requests >= len(input_requests)
        ):
            break
        if (
            request_duration is not None
            and time.perf_counter() - start_time >= request_duration
        ):
            break

        request = input_requests[request_idx % len(input_requests)]
        request_idx += 1
        sent_requests += 1
        yield request

        if request_rate == float("inf"):
            # If the request rate is infinity, then we don't need to wait.
            continue

        # Sample the request interval from the gamma distribution.
        # If burstiness is 1, it follows exponential distribution.
        interval = np.random.gamma(shape=burstiness, scale=theta)
        if request_duration is not None:
            remaining = request_duration - (time.perf_counter() - start_time)
            if remaining <= 0:
                break
            interval = min(interval, remaining)
        # The next request will be sent after the interval.
        await asyncio.sleep(interval)


# Every key compute_steady_state_metrics() can report.  The function returns
# this exact key set on EVERY path, including the ones where no steady state
# could be measured, so that (a) callers may read any field without guarding on
# presence and (b) every result JSON carries the same schema regardless of how
# the run went.  Numeric fields are None when unavailable; steady_state_warning
# then says why.
_STEADY_KEYS = (
    "steady_window_start_s",
    "steady_window_end_s",
    "steady_window_s",
    "steady_window_frac_of_duration",
    "steady_concurrency_plateau",
    "steady_concurrency_drift",
    "steady_output_tokens",
    "steady_output_throughput",
    "steady_mean_itl_ms",
    "steady_median_itl_ms",
    "steady_p99_itl_ms",
)


def _no_steady_state(warning):
    """Full-schema result for a run with no measurable steady state."""
    return {
        "steady_state_valid": False,
        "steady_state_warning": warning,
        **{k: None for k in _STEADY_KEYS},
    }


def compute_steady_state_metrics(outputs, benchmark_start_time):
    """Score the run over its steady-state plateau instead of its whole duration.

    An open-loop run has three phases: concurrency ramps up for ~one e2e
    latency, plateaus while issuing continues, then drains to zero after
    issuing stops.  Scoring over the whole benchmark blends all three, which
    biases BOTH families of metric and does so by an amount that scales with
    e2e latency -- so two arms with different latency are not comparable:

      * throughput is X/duration and duration includes the drain, so it reads
        low by drain/(window+drain);
      * per-token latency is pooled over requests that decoded while
        concurrency was falling to zero, which is faster than steady state, so
        it reads optimistically.

    Tokens are attributed to WHEN THEY WERE EMITTED (start + ttft + cumulative
    itl), not to the request that owns them.  That matters: the obvious
    alternative -- keep only requests entirely inside the window -- silently
    drops the slowest requests, biasing toward fast ones exactly when queueing
    starts to matter.  Token-emission accounting has no length bias; a long
    request simply contributes its tokens to whichever windows they land in.

    Always returns the same key set (see _STEADY_KEYS); numeric fields are
    None and steady_state_valid is False when there is nothing trustworthy
    to report, so callers never have to test for a key's presence.
    """
    spans = []  # (start, end) relative to benchmark start
    emissions = []  # (emission_time, itl_seconds) per generated token
    for out in outputs:
        if not out.success or not out.start_time:
            continue
        start = out.start_time - benchmark_start_time
        spans.append((start, start + out.latency))
        if not out.ttft:
            continue
        t = start + out.ttft
        # The first token is counted for throughput but carries no inter-token
        # gap: its "latency" is ttft, which is prefill plus queue wait, not a
        # decode-step time. Folding it into the ITL statistics would contaminate
        # a decode-rate metric with prefill.
        emissions.append((t, None))
        for gap in out.itl:
            t += gap
            emissions.append((t, gap))
    if len(spans) < 2 or not emissions:
        return _no_steady_state(
            "no steady state: fewer than 2 requests carried start times, or no "
            "tokens were generated."
        )

    send_end = max(start for start, _ in spans)
    if send_end <= 0:
        return _no_steady_state(
            "no steady state: every request started at or before the benchmark "
            "start, so there is no send window to measure over."
        )

    # Where does the ramp end?  In an open-loop run with arrival rate r and
    # request latency L, in-flight count is N(t) = r * min(t, L): concurrency
    # climbs while there are arrivals but no departures, and plateaus exactly
    # when the first requests start completing, i.e. at t = L.  So the median
    # request latency IS the fill time -- there is no threshold to tune.
    #
    # An earlier version took the MEDIAN in-flight count as the plateau and cut
    # at 0.9x of it.  That silently breaks once the ramp dominates the window:
    # at e2el/W = 0.89 the median sample sits mid-ramp, the threshold fires at
    # t=30s instead of t=53.5s, and 79% of the "steady" window is still ramping
    # (throughput read 17.5% low).  Latency-based fill time is exact instead.
    latencies = sorted(e - s for s, e in spans)
    ramp_end = latencies[len(latencies) // 2]

    events = sorted([(s, 1) for s, _ in spans] + [(e, -1) for _, e in spans])
    curve, live = [], 0
    for t, delta in events:
        live += delta
        if t <= send_end:
            curve.append((t, live))
    if not curve:
        return _no_steady_state(
            "no steady state: the in-flight concurrency curve is empty."
        )
    conc = sorted(c for _, c in curve)
    plateau = conc[min(len(conc) - 1, int(0.95 * len(conc)))]  # p95, not median

    window_start, window_end = ramp_end, send_end
    span = window_end - window_start
    if span <= 0:
        return _no_steady_state(
            f"no steady state at all: the {ramp_end:.1f}s ramp consumed the "
            f"whole {send_end:.1f}s send window. Lengthen --request-duration "
            "or shorten the output length. Usually means the offered rate is "
            "far past capacity."
        )

    inside = [gap for t, gap in emissions if window_start <= t <= window_end]
    if not inside:
        return _no_steady_state(
            f"no steady state: no tokens were emitted inside the "
            f"{window_start:.1f}s-{window_end:.1f}s window."
        )

    itls_ms = sorted(gap * 1000 for gap in inside if gap is not None)
    if not itls_ms:
        return _no_steady_state(
            "no steady state: the window contains only first tokens, so there "
            "are no inter-token gaps to summarise."
        )

    # Is the plateau actually flat?  Cutting the ramp at the fill time assumes a
    # steady state exists; it does not prove one.  A server that is slowly
    # losing ground (or still warming) keeps accumulating in-flight work, and
    # the window would then average over a moving operating point -- which is
    # precisely the thing this function exists to avoid.  Measure it: compare
    # mean concurrency over the first and last third of the window.
    inner = [c for t, c in curve if window_start <= t <= window_end]
    drift = None
    if len(inner) >= 6:
        third = len(inner) // 3
        head = sum(inner[:third]) / third
        tail = sum(inner[-third:]) / third
        drift = (tail - head) / head if head else None

    # A plateau much shorter than one latency is not measurable: any error in
    # the fill-time estimate then contaminates a large share of the window.
    min_span = 0.25 * ramp_end
    valid = span >= min_span
    warning = None
    if not valid:
        warning = (
            f"steady window {span:.1f}s is under {min_span:.1f}s (0.25 x the "
            f"{ramp_end:.1f}s fill time): this run is ramp-dominated and these "
            "numbers are NOT steady state. Lengthen --request-duration or "
            "shorten the output length."
        )
    elif drift is not None and abs(drift) > 0.10:
        valid = False
        warning = (
            f"in-flight count drifted {drift:+.0%} across the window "
            f"({head:.0f} -> {tail:.0f}): the server had not settled, so this "
            "is an average over a moving operating point rather than a steady "
            "state. Usually means the offered rate is past capacity."
        )

    pick = lambda q: itls_ms[min(len(itls_ms) - 1, int(q * len(itls_ms)))]
    return {
        "steady_state_valid": valid,
        "steady_state_warning": warning,
        "steady_window_start_s": window_start,
        "steady_window_end_s": window_end,
        "steady_window_s": span,
        "steady_window_frac_of_duration": span / (max(e for _, e in spans) or 1),
        "steady_concurrency_plateau": plateau,
        "steady_concurrency_drift": drift,
        "steady_output_tokens": len(inside),
        "steady_output_throughput": len(inside) / span,
        "steady_mean_itl_ms": sum(itls_ms) / len(itls_ms),
        "steady_median_itl_ms": pick(0.50),
        "steady_p99_itl_ms": pick(0.99),
    }


def calculate_metrics(
    input_requests: list[SampleRequest],
    outputs: list[RequestFuncOutput],
    dur_s: float,
    tokenizer: PreTrainedTokenizerBase,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
    goodput_config_dict: dict[str, float],
) -> tuple[BenchmarkMetrics, list[int]]:
    actual_output_lens: list[int] = []
    total_input = 0
    completed = 0
    good_completed = 0
    itls: list[float] = []
    tpots: list[float] = []
    all_tpots: list[float] = []
    ttfts: list[float] = []
    e2els: list[float] = []

    for i in range(len(outputs)):
        if outputs[i].success:
            output_len = outputs[i].output_tokens

            if not output_len:
                # We use the tokenizer to count the number of output tokens
                # for some serving backends instead of looking at
                # len(outputs[i].itl) since multiple output tokens may be
                # bundled together
                # Note : this may inflate the output token count slightly
                output_len = len(
                    tokenizer(
                        outputs[i].generated_text, add_special_tokens=False
                    ).input_ids
                )
            actual_output_lens.append(output_len)
            total_input += input_requests[i].prompt_len
            tpot = 0
            if output_len > 1:
                latency_minus_ttft = outputs[i].latency - outputs[i].ttft
                tpot = latency_minus_ttft / (output_len - 1)
                tpots.append(tpot)
            # Note: if output_len <= 1, we regard tpot as 0 for goodput
            all_tpots.append(tpot)
            itls += outputs[i].itl
            ttfts.append(outputs[i].ttft)
            e2els.append(outputs[i].latency)
            completed += 1
        else:
            actual_output_lens.append(0)

    if goodput_config_dict:
        valid_metrics = []
        slo_values = []

        if "ttft" in goodput_config_dict:
            valid_metrics.append(ttfts)
            slo_values.append(
                goodput_config_dict["ttft"] / MILLISECONDS_TO_SECONDS_CONVERSION
            )
        if "tpot" in goodput_config_dict:
            valid_metrics.append(all_tpots)
            slo_values.append(
                goodput_config_dict["tpot"] / MILLISECONDS_TO_SECONDS_CONVERSION
            )
        if "e2el" in goodput_config_dict:
            valid_metrics.append(e2els)
            slo_values.append(
                goodput_config_dict["e2el"] / MILLISECONDS_TO_SECONDS_CONVERSION
            )

        for req_metric in zip(*valid_metrics):
            is_good_req = all([s >= r for s, r in zip(slo_values, req_metric)])
            if is_good_req:
                good_completed += 1

    if completed == 0:
        warnings.warn(
            "All requests failed. This is likely due to a misconfiguration "
            "on the benchmark arguments.",
            stacklevel=2,
        )
    metrics = BenchmarkMetrics(
        completed=completed,
        total_input=total_input,
        total_output=sum(actual_output_lens),
        request_throughput=completed / dur_s,
        request_goodput=good_completed / dur_s,
        output_throughput=sum(actual_output_lens) / dur_s,
        total_token_throughput=(total_input + sum(actual_output_lens)) / dur_s,
        mean_ttft_ms=np.mean(ttfts or 0)
        * 1000,  # ttfts is empty if streaming is not supported by backend
        std_ttft_ms=np.std(ttfts or 0) * 1000,
        median_ttft_ms=np.median(ttfts or 0) * 1000,
        percentiles_ttft_ms=[
            (p, np.percentile(ttfts or 0, p) * 1000) for p in selected_percentiles
        ],
        mean_tpot_ms=np.mean(tpots or 0) * 1000,
        std_tpot_ms=np.std(tpots or 0) * 1000,
        median_tpot_ms=np.median(tpots or 0) * 1000,
        percentiles_tpot_ms=[
            (p, np.percentile(tpots or 0, p) * 1000) for p in selected_percentiles
        ],
        mean_itl_ms=np.mean(itls or 0) * 1000,
        std_itl_ms=np.std(itls or 0) * 1000,
        median_itl_ms=np.median(itls or 0) * 1000,
        percentiles_itl_ms=[
            (p, np.percentile(itls or 0, p) * 1000) for p in selected_percentiles
        ],
        mean_e2el_ms=np.mean(e2els or 0) * 1000,
        std_e2el_ms=np.std(e2els or 0) * 1000,
        median_e2el_ms=np.median(e2els or 0) * 1000,
        percentiles_e2el_ms=[
            (p, np.percentile(e2els or 0, p) * 1000) for p in selected_percentiles
        ],
    )

    return metrics, actual_output_lens

def update_server_metrics(
    metrics_snapshot_before: str,
    metrics_snapshot_after: str,
    metrics: BenchmarkMetrics,
) -> None:
    server_mean_prefill_s = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_prefill_time_seconds")
    server_mean_decode_s  = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_decode_time_seconds")
    server_mean_infer_s   = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_inference_time_seconds")
    server_mean_queue_s   = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_queue_time_seconds")
    server_mean_e2e_s     = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:e2e_request_latency_seconds")
    server_mean_ttft_s    = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:time_to_first_token_seconds")

    server_mean_prompt_tok = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_prompt_tokens")
    server_mean_gen_tok    = _hist_mean(metrics_snapshot_before, metrics_snapshot_after, "vllm:request_generation_tokens")

    kv_start, kv_end, kv_delta, kv_used_name = _gauge_triplet(
        metrics_snapshot_before, metrics_snapshot_after,
        ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"]
    )

    metrics.server_mean_prefill_time_ms = server_mean_prefill_s * MILLISECONDS_TO_SECONDS_CONVERSION
    metrics.server_mean_decode_time_ms = server_mean_decode_s * MILLISECONDS_TO_SECONDS_CONVERSION
    metrics.server_mean_infer_time_ms = server_mean_infer_s * MILLISECONDS_TO_SECONDS_CONVERSION
    metrics.server_mean_queue_time_ms = server_mean_queue_s * MILLISECONDS_TO_SECONDS_CONVERSION
    metrics.server_mean_kv_cache_usage_perc = kv_delta / metrics.completed if metrics.completed > 0 else 0.0


async def benchmark(
    backend: str,
    api_url: str,
    base_url: str,
    model_id: str,
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    input_requests: list[SampleRequest],
    logprobs: Optional[int],
    request_rate: float,
    burstiness: float,
    disable_tqdm: bool,
    profile: bool,
    profile_duration: Optional[float],
    profile_max_requests: Optional[int],
    profile_prestarted: bool,
    profile_disposable: bool,
    selected_percentile_metrics: list[str],
    selected_percentiles: list[float],
    ignore_eos: bool,
    goodput_config_dict: dict[str, float],
    max_concurrency: Optional[int],
    lora_modules: Optional[Iterable[str]],
    extra_body: Optional[dict],
    warmup_prompts: int,
    request_duration: Optional[float],
):
    if backend in ASYNC_REQUEST_FUNCS:
        request_func = ASYNC_REQUEST_FUNCS[backend]
    else:
        raise ValueError(f"Unknown backend: {backend}")

    print("Starting initial single prompt test run...")
    test_prompt, test_prompt_len, test_output_len, test_mm_content = (
        input_requests[0].prompt,
        input_requests[0].prompt_len,
        input_requests[0].expected_output_len,
        input_requests[0].multi_modal_data,
    )

    assert test_mm_content is None or isinstance(test_mm_content, dict)
    test_input = RequestFuncInput(
        model=model_id,
        model_name=model_name,
        prompt=test_prompt,
        api_url=api_url,
        prompt_len=test_prompt_len,
        output_len=test_output_len,
        logprobs=logprobs,
        multi_modal_content=test_mm_content,
        ignore_eos=ignore_eos,
        extra_body=extra_body,
    )

    test_output = await request_func(request_func_input=test_input)
    if not test_output.success:
        raise ValueError(
            "Initial test run failed - Please make sure benchmark arguments "
            f"are correctly specified. Error: {test_output.error}"
        )
    else:
        print("Initial test run completed. Starting main benchmark run...")

    lora_module_names = list(lora_modules) if lora_modules else None

    distribution = "Poisson process" if burstiness == 1.0 else "Gamma distribution"

    print(f"Traffic request rate: {request_rate}")
    print(f"Burstiness factor: {burstiness} ({distribution})")
    print(f"Maximum request concurrency: {max_concurrency}")

    progress_total = len(input_requests)
    if request_duration is not None and request_rate != float("inf"):
        progress_total = math.ceil(request_rate * request_duration)

    # This can be used once the minimum Python version is 3.10 or higher,
    # and it will simplify the code in limited_request_func.
    #    semaphore = (asyncio.Semaphore(max_concurrency)
    #                 if max_concurrency else contextlib.nullcontext())
    semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency else None

    async def limited_request_func(request_func_input, pbar):
        if semaphore is None:
            return await request_func(request_func_input=request_func_input, pbar=pbar)
        async with semaphore:
            return await request_func(request_func_input=request_func_input, pbar=pbar)

    async def run_request_phase(
        *,
        phase_input_requests: list[SampleRequest],
        phase_pbar,
        phase_request_duration: Optional[float] = None,
        phase_max_requests: Optional[int] = None,
    ) -> tuple[list[SampleRequest], list[RequestFuncOutput], float]:
        phase_start_time = time.perf_counter()
        phase_tasks: list[asyncio.Task] = []
        sent_input_requests: list[SampleRequest] = []
        async for request in get_request(
            phase_input_requests,
            request_rate,
            burstiness,
            request_duration=phase_request_duration,
            max_requests=phase_max_requests,
        ):
            prompt, prompt_len, output_len, mm_content = (
                request.prompt,
                request.prompt_len,
                request.expected_output_len,
                request.multi_modal_data,
            )
            req_model_id, req_model_name = model_id, model_name
            if lora_module_names:
                req_lora_module = random.choice(lora_module_names)
                req_model_id, req_model_name = req_lora_module, req_lora_module

            request_func_input = RequestFuncInput(
                model=req_model_id,
                model_name=req_model_name,
                prompt=prompt,
                api_url=api_url,
                prompt_len=prompt_len,
                output_len=output_len,
                logprobs=logprobs,
                multi_modal_content=mm_content,
                ignore_eos=ignore_eos,
                extra_body=extra_body,
            )
            sent_input_requests.append(request)
            phase_tasks.append(
                asyncio.create_task(
                    limited_request_func(
                        request_func_input=request_func_input,
                        pbar=phase_pbar,
                    )
                )
            )
        phase_outputs: list[RequestFuncOutput] = await asyncio.gather(*phase_tasks)
        phase_duration = time.perf_counter() - phase_start_time
        return sent_input_requests, phase_outputs, phase_duration

    warmup_duration = None
    warmup_completed = 0
    warmup_request_count = 0
    if warmup_prompts > 0:
        print(f"Starting warmup run with {warmup_prompts} requests...")
        _, warmup_outputs, warmup_duration = await run_request_phase(
            phase_input_requests=input_requests,
            phase_pbar=None,
            phase_max_requests=warmup_prompts,
        )
        warmup_request_count = len(warmup_outputs)
        warmup_completed = sum(1 for output in warmup_outputs if output.success)
        print(
            "Warmup run completed: "
            f"{warmup_completed}/{len(warmup_outputs)} successful "
            f"in {warmup_duration:.2f}s. Starting measured benchmark run..."
        )

    profile_start_endpoint_ms = None
    profile_stop_endpoint_ms = None
    profile_control_overhead_ms = None
    profile_capture_window_seconds = None
    profile_request_phase_seconds = None
    profile_request_sent = 0
    profile_request_completed = 0
    profile_phase_overhead_vs_warmup_percent = None
    profile_started = False
    profile_stopped = False
    bounded_profile_phase = (
        profile
        and not profile_disposable
        and (
            profile_prestarted
            or profile_duration is not None
            or profile_max_requests is not None
        )
    )

    async def call_profile_endpoint(endpoint: str) -> tuple[float, bool]:
        profile_input = RequestFuncInput(
            model=model_id,
            model_name=model_name,
            prompt=test_prompt,
            api_url=base_url + endpoint,
            prompt_len=test_prompt_len,
            output_len=test_output_len,
            logprobs=logprobs,
            multi_modal_content=test_mm_content,
            ignore_eos=ignore_eos,
            extra_body=extra_body,
        )
        endpoint_start_time = time.perf_counter()
        profile_output = await request_func(request_func_input=profile_input)
        endpoint_ms = (time.perf_counter() - endpoint_start_time) * 1000
        return endpoint_ms, profile_output.success

    if profile:
        if profile_prestarted:
            print("Profiler was prestarted during CUDA graph construction")
            profile_start_endpoint_ms = 0.0
            profile_started = True
            profile_request_phase_seconds = warmup_duration
            profile_request_sent = warmup_request_count
            profile_request_completed = warmup_completed

            if profile_disposable:
                print(
                    "Disposable capture remains active until server shutdown"
                )
            else:
                # Graph-node metadata and serving activity share one
                # collection. Stop only at an idle boundary.
                profile_stop_endpoint_ms, profile_stopped = (
                    await call_profile_endpoint("/stop_profile")
                )
                if profile_stopped:
                    print("Prestarted profiler stopped after warmup drained")
        else:
            print("Starting profiler...")
            profile_start_endpoint_ms, profile_started = (
                await call_profile_endpoint("/start_profile")
            )
            profile_window_start = time.perf_counter()
            if profile_started:
                print("Profiler started")

        if bounded_profile_phase and not profile_prestarted:
            print(
                "Running bounded profiling phase "
                f"(duration={profile_duration}, "
                f"max_requests={profile_max_requests})..."
            )
            (
                profiled_input_requests,
                profiled_outputs,
                profile_request_phase_seconds,
            ) = await run_request_phase(
                phase_input_requests=input_requests,
                phase_pbar=None,
                phase_request_duration=profile_duration,
                phase_max_requests=profile_max_requests,
            )
            profile_request_sent = len(profiled_input_requests)
            profile_request_completed = sum(
                1 for output in profiled_outputs if output.success
            )

            # Stop only after every profiled request has drained. DeepEP HT
            # spans the data-parallel ranks, and pausing one rank inside an
            # in-flight dispatch/combine while Nsight closes its capture can
            # desynchronize the transport sequence. At idle, both ranks can
            # stop tracing without perturbing a CUDA graph replay or DeepEP.
            stop_request_time = time.perf_counter()
            profile_capture_window_seconds = (
                stop_request_time - profile_window_start
            )
            profile_stop_endpoint_ms, profile_stopped = (
                await call_profile_endpoint("/stop_profile")
            )
            if profile_stopped:
                print("Profiler stopped after bounded phase")

            if (
                warmup_duration is not None
                and warmup_duration > 0
                and warmup_request_count == profile_request_sent
                and warmup_completed == warmup_request_count
                and profile_request_completed == profile_request_sent
            ):
                profile_phase_overhead_vs_warmup_percent = (
                    profile_request_phase_seconds / warmup_duration - 1.0
                ) * 100.0

    pbar = None if disable_tqdm else tqdm(total=progress_total)
    metrics_snapshot_before = await _fetch_prometheus_text(base_url)

    benchmark_start_time = time.perf_counter()
    measured_input_requests, outputs, _ = await run_request_phase(
        phase_input_requests=input_requests,
        phase_pbar=pbar,
        phase_request_duration=request_duration,
    )
    # Record the complete request workload. A disposable capture deliberately
    # remains active and this result is diagnostic-only; other capture modes
    # stop before or immediately after this duration is recorded.
    benchmark_duration = time.perf_counter() - benchmark_start_time

    if profile:
        if profile_disposable:
            profile_request_phase_seconds = benchmark_duration
            profile_request_sent = len(measured_input_requests)
            profile_request_completed = sum(
                1 for output in outputs if output.success
            )
            if not profile_prestarted:
                profile_capture_window_seconds = (
                    time.perf_counter() - profile_window_start
                )
            assert profile_start_endpoint_ms is not None
            profile_control_overhead_ms = profile_start_endpoint_ms
            print(
                "Disposable profiler remains active; the harness must "
                "terminate this server before any unprofiled serving run"
            )
        elif not bounded_profile_phase:
            print("Stopping profiler...")
            stop_request_time = time.perf_counter()
            profile_stop_endpoint_ms, profile_stopped = (
                await call_profile_endpoint("/stop_profile")
            )
            profile_capture_window_seconds = (
                stop_request_time - profile_window_start
            )
        if not profile_disposable:
            if profile_stopped:
                print("Profiler stopped")
            assert profile_start_endpoint_ms is not None
            assert profile_stop_endpoint_ms is not None
            profile_control_overhead_ms = (
                profile_start_endpoint_ms + profile_stop_endpoint_ms
            )

    if pbar is not None:
        pbar.close()

    metrics_snapshot_after = await _fetch_prometheus_text(base_url)

    metrics, actual_output_lens = calculate_metrics(
        input_requests=measured_input_requests,
        outputs=outputs,
        dur_s=benchmark_duration,
        tokenizer=tokenizer,
        selected_percentile_metrics=selected_percentile_metrics,
        selected_percentiles=selected_percentiles,
        goodput_config_dict=goodput_config_dict,
    )

    update_server_metrics(metrics_snapshot_before, metrics_snapshot_after, metrics)

    print("{s:{c}^{n}}".format(s=" Serving Benchmark Result ", n=50, c="="))
    print("{:<40} {:<10}".format("Successful requests:", metrics.completed))
    print("{:<40} {:<10.2f}".format("Benchmark duration (s):", benchmark_duration))
    if profile:
        print(
            "{:<40} {:<10.2f}".format(
                "Profiler start endpoint (ms):", profile_start_endpoint_ms
            )
        )
        if profile_stop_endpoint_ms is not None:
            print(
                "{:<40} {:<10.2f}".format(
                    "Profiler stop endpoint (ms):", profile_stop_endpoint_ms
                )
            )
        print(
            "{:<40} {:<10.2f}".format(
                "Profiler control overhead (ms):",
                profile_control_overhead_ms,
            )
        )
        if profile_capture_window_seconds is not None:
            print(
                "{:<40} {:<10.2f}".format(
                    "Profiler capture window (s):",
                    profile_capture_window_seconds,
                )
            )
        if profile_request_phase_seconds is not None:
            print(
                "{:<40} {:<10.2f}".format(
                    "Profile request phase (s):",
                    profile_request_phase_seconds,
                )
            )
            print(
                "{:<40} {:<10}".format(
                    "Profile requests completed:",
                    f"{profile_request_completed}/{profile_request_sent}",
                )
            )
        if profile_phase_overhead_vs_warmup_percent is not None:
            print(
                "{:<40} {:<10.2f}".format(
                    "Profile phase vs warmup (%):",
                    profile_phase_overhead_vs_warmup_percent,
                )
            )
    print("{:<40} {:<10}".format("Total input tokens:", metrics.total_input))
    print("{:<40} {:<10}".format("Total generated tokens:", metrics.total_output))
    print(
        "{:<40} {:<10.2f}".format(
            "Request throughput (req/s):", metrics.request_throughput
        )
    )
    if goodput_config_dict:
        print(
            "{:<40} {:<10.2f}".format(
                "Request goodput (req/s):", metrics.request_goodput
            )
        )
    print(
        "{:<40} {:<10.2f}".format(
            "Output token throughput (tok/s):", metrics.output_throughput
        )
    )
    print(
        "{:<40} {:<10.2f}".format(
            "Total Token throughput (tok/s):", metrics.total_token_throughput
        )
    )

    steady = compute_steady_state_metrics(outputs, benchmark_start_time)
    # Read through .get(): compute_steady_state_metrics reports the same keys on
    # every path, but the numeric ones are None whenever no steady state could
    # be measured -- which is exactly the overload case this block used to crash
    # on (KeyError: 'steady_window_s') and take the whole sweep down with it.
    if steady.get("steady_window_s") is not None:
        print(
            "{:<40} {:<10.2f}".format(
                "Steady-state window (s):", steady["steady_window_s"]
            )
        )
        print(
            "{:<40} {:<10.2f}".format(
                "Steady output throughput (tok/s):",
                steady["steady_output_throughput"],
            )
        )
    elif steady:
        # compute_steady_state_metrics found no plateau (the ramp consumed
        # the whole send window) and returned only the validity flag plus its
        # warning; report that instead of crashing the whole sweep.
        print(
            "Steady-state window: none -- "
            + (steady.get("steady_state_warning") or "ramp-dominated run")
        )
    else:
        print("{:<40} {:<10}".format("Steady-state window (s):", "unavailable"))
    # Print the warning rather than only burying it in the JSON. An invalid
    # steady state means the offered rate is past capacity and the run's
    # headline numbers are an average over a moving operating point -- the
    # single most important thing to know while a rate ladder is running.
    if not steady.get("steady_state_valid"):
        print(
            "*** STEADY STATE INVALID: "
            + (steady.get("steady_state_warning") or "reason unavailable")
        )

    result = {
        **steady,
        "request_start_offsets_s": [
            out.start_time - benchmark_start_time
            for out in outputs
            if out.success and out.start_time
        ],
        "duration": benchmark_duration,
        "request_duration": request_duration,
        "profile_enabled": profile,
        "profile_prestarted": profile_prestarted,
        "profile_disposable": profile_disposable,
        "profile_terminated_with_server": profile_disposable,
        "profile_start_endpoint_ms": profile_start_endpoint_ms,
        "profile_stop_endpoint_ms": profile_stop_endpoint_ms,
        "profile_control_overhead_ms": profile_control_overhead_ms,
        "profile_duration_requested_seconds": profile_duration,
        "profile_max_requests": profile_max_requests,
        "profile_capture_window_seconds": profile_capture_window_seconds,
        "profile_request_phase_seconds": profile_request_phase_seconds,
        "profile_request_sent": profile_request_sent,
        "profile_request_completed": profile_request_completed,
        "profile_phase_overhead_vs_warmup_percent": (
            profile_phase_overhead_vs_warmup_percent
        ),
        "sent_requests": len(outputs),
        "warmup_prompts": warmup_prompts,
        "completed": metrics.completed,
        "total_input_tokens": metrics.total_input,
        "total_output_tokens": metrics.total_output,
        "request_throughput": metrics.request_throughput,
        "request_goodput": metrics.request_goodput if goodput_config_dict else None,
        "slo_attainment": (
            metrics.request_goodput / metrics.request_throughput
            if goodput_config_dict and metrics.request_throughput
            else None
        ),
        "goodput_slo": goodput_config_dict or None,
        "output_throughput": metrics.output_throughput,
        "total_token_throughput": metrics.total_token_throughput,
        "input_lens": [output.prompt_len for output in outputs],
        "output_lens": actual_output_lens,
        "ttfts": [output.ttft for output in outputs],
        "e2els": [output.latency for output in outputs],
        # Same semantics as calculate_metrics: TPOT counts as 0 when a
        # request produced <= 1 output token, so offline goodput matches.
        "tpots": [
            (output.latency - output.ttft) / (output_len - 1)
            if output.success and output_len > 1
            else 0.0
            for output, output_len in zip(outputs, actual_output_lens)
        ],
        "successes": [output.success for output in outputs],
        "itls": [output.itl for output in outputs],
        "generated_texts": [output.generated_text for output in outputs],
        "errors": [output.error for output in outputs],
        "mean_prefill_time_ms": metrics.server_mean_prefill_time_ms,
        "mean_decode_time_ms": metrics.server_mean_decode_time_ms,
        "mean_infer_time_ms": metrics.server_mean_infer_time_ms,
        "mean_queue_time_ms": metrics.server_mean_queue_time_ms,
        "mean_kv_cache_usage_perc": metrics.server_mean_kv_cache_usage_perc,
    }

    def process_one_metric(
        # E.g., "ttft"
        metric_attribute_name: str,
        # E.g., "TTFT"
        metric_name: str,
        # E.g., "Time to First Token"
        metric_header: str,
    ):
        # This function prints and adds statistics of the specified
        # metric.
        if metric_attribute_name not in selected_percentile_metrics:
            return
        print("{s:{c}^{n}}".format(s=metric_header, n=50, c="-"))
        print(
            "{:<40} {:<10.2f}".format(
                f"Mean {metric_name} (ms):",
                getattr(metrics, f"mean_{metric_attribute_name}_ms"),
            )
        )
        print(
            "{:<40} {:<10.2f}".format(
                f"Median {metric_name} (ms):",
                getattr(metrics, f"median_{metric_attribute_name}_ms"),
            )
        )
        result[f"mean_{metric_attribute_name}_ms"] = getattr(
            metrics, f"mean_{metric_attribute_name}_ms"
        )
        result[f"median_{metric_attribute_name}_ms"] = getattr(
            metrics, f"median_{metric_attribute_name}_ms"
        )
        result[f"std_{metric_attribute_name}_ms"] = getattr(
            metrics, f"std_{metric_attribute_name}_ms"
        )
        for p, value in getattr(metrics, f"percentiles_{metric_attribute_name}_ms"):
            p_word = str(int(p)) if int(p) == p else str(p)
            print("{:<40} {:<10.2f}".format(f"P{p_word} {metric_name} (ms):", value))
            result[f"p{p_word}_{metric_attribute_name}_ms"] = value

    process_one_metric("ttft", "TTFT", "Time to First Token")
    process_one_metric("tpot", "TPOT", "Time per Output Token (excl. 1st token)")
    process_one_metric("itl", "ITL", "Inter-token Latency")
    process_one_metric("e2el", "E2EL", "End-to-end Latency")

    print("=" * 50)

    return result


def check_goodput_args(args):
    # Check and parse goodput arguments
    goodput_config_dict = {}
    VALID_NAMES = ["ttft", "tpot", "e2el"]
    if args.goodput:
        goodput_config_dict = parse_goodput(args.goodput)
        for slo_name, slo_val in goodput_config_dict.items():
            if slo_name not in VALID_NAMES:
                raise ValueError(
                    f"Invalid metric name found, {slo_name}: {slo_val}. "
                    "The service level objective name should be one of "
                    f"{str(VALID_NAMES)}. "
                )
            if slo_val < 0:
                raise ValueError(
                    f"Invalid value found, {slo_name}: {slo_val}. "
                    "The service level objective value should be "
                    "non-negative."
                )
    return goodput_config_dict


def parse_goodput(slo_pairs):
    goodput_config_dict = {}
    try:
        for slo_pair in slo_pairs:
            slo_name, slo_val = slo_pair.split(":")
            goodput_config_dict[slo_name] = float(slo_val)
    except ValueError as err:
        raise argparse.ArgumentTypeError(
            "Invalid format found for service level objectives. "
            'Specify service level objectives for goodput as "KEY:VALUE" '
            "pairs, where the key is a metric name, and the value is a "
            "number in milliseconds."
        ) from err
    return goodput_config_dict


def save_to_pytorch_benchmark_format(
    args: argparse.Namespace, results: dict[str, Any], file_name: str
) -> None:
    metrics = [
        "median_ttft_ms",
        "mean_ttft_ms",
        "std_ttft_ms",
        "p99_ttft_ms",
        "median_tpot_ms",
        "mean_tpot_ms",
        "std_tpot_ms",
        "p99_tpot_ms",
        "median_itl_ms",
        "mean_itl_ms",
        "std_itl_ms",
        "p99_itl_ms",
        "median_e2el_ms",
        "mean_e2el_ms",
        "std_e2el_ms",
        "p99_e2el_ms",
        "mean_prefill_time_ms",
        "mean_decode_time_ms",
        "mean_infer_time_ms",
        "mean_queue_time_ms",
        "mean_kv_cache_usage_perc",
    ]
    # These raw data might be useful, but they are rather big. They can be added
    # later if needed
    ignored_metrics = ["ttfts", "itls", "generated_texts", "errors"]
    pt_records = convert_to_pytorch_benchmark_format(
        args=args,
        metrics={k: [results[k]] for k in metrics},
        extra_info={
            k: results[k]
            for k in results
            if k not in metrics and k not in ignored_metrics
        },
    )
    if pt_records:
        # Don't use json suffix here as we don't want CI to pick it up
        pt_file = f"{os.path.splitext(file_name)[0]}.pytorch.json"
        write_to_json(pt_file, pt_records)


def main(args: argparse.Namespace):
    print(args)
    random.seed(args.seed)
    np.random.seed(args.seed)

    backend = args.backend
    model_id = args.model
    model_name = args.served_model_name
    tokenizer_id = args.tokenizer if args.tokenizer is not None else args.model
    tokenizer_mode = args.tokenizer_mode

    if args.base_url is not None:
        api_url = f"{args.base_url}{args.endpoint}"
        base_url = f"{args.base_url}"
    else:
        api_url = f"http://{args.host}:{args.port}{args.endpoint}"
        base_url = f"http://{args.host}:{args.port}"

    tokenizer = get_tokenizer(
        tokenizer_id,
        tokenizer_mode=tokenizer_mode,
        trust_remote_code=args.trust_remote_code,
    )
    selected_hot_token_ids: list[int] = []

    if args.dataset_name is None:
        raise ValueError(
            "Please specify '--dataset-name' and the corresponding "
            "'--dataset-path' if required."
        )

    if args.dataset_name == "sonnet":
        dataset = SonnetDataset(dataset_path=args.dataset_path)
        # For the "sonnet" dataset, formatting depends on the backend.
        if args.backend == "openai-chat":
            input_requests = dataset.sample(
                num_requests=args.num_prompts,
                input_len=args.sonnet_input_len,
                output_len=args.sonnet_output_len,
                prefix_len=args.sonnet_prefix_len,
                tokenizer=tokenizer,
                return_prompt_formatted=False,
            )
        else:
            assert tokenizer.chat_template or tokenizer.default_chat_template, (
                "Tokenizer/model must have chat template for sonnet dataset."
            )
            input_requests = dataset.sample(
                num_requests=args.num_prompts,
                input_len=args.sonnet_input_len,
                output_len=args.sonnet_output_len,
                prefix_len=args.sonnet_prefix_len,
                tokenizer=tokenizer,
                return_prompt_formatted=True,
            )

    elif args.dataset_name == "hf":
        # all following datasets are implemented from the
        # HuggingFaceDataset base class
        if args.dataset_path in GSM8KDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = GSM8KDataset
            args.hf_split = "train"
            args.hf_subset = "main"
        elif args.dataset_path in HumanEvalDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = HumanEvalDataset
            args.hf_split = "test"  # HumanEval usually only has a 'test' split
            args.hf_subset = None
        elif args.dataset_path in VisionArenaDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = VisionArenaDataset
            args.hf_split = "train"
            args.hf_subset = None
        elif args.dataset_path in InstructCoderDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = InstructCoderDataset
            args.hf_split = "train"
        elif args.dataset_path in MTBenchDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = MTBenchDataset
            args.hf_split = "train"
        elif args.dataset_path in ConversationDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = ConversationDataset
        elif args.dataset_path in AIMODataset.SUPPORTED_DATASET_PATHS:
            dataset_class = AIMODataset
            args.hf_split = "train"
        elif args.dataset_path in NextEditPredictionDataset.SUPPORTED_DATASET_PATHS:  # noqa: E501
            dataset_class = NextEditPredictionDataset
            args.hf_split = "train"
        elif args.dataset_path in ASRDataset.SUPPORTED_DATASET_PATHS:
            dataset_class = ASRDataset
            args.hf_split = "train"
        else:
            supported_datasets = set(
                [
                    dataset_name
                    for cls in HuggingFaceDataset.__subclasses__()
                    for dataset_name in cls.SUPPORTED_DATASET_PATHS
                ]
            )
            raise ValueError(
                f"Unsupported dataset path: {args.dataset_path}. "
                "Huggingface dataset only supports dataset_path"
                f" from one of following: {supported_datasets}. "
                "Please consider contributing if you would "
                "like to add support for additional dataset formats."
            )

        if dataset_class.IS_MULTIMODAL and backend not in [
            "openai-chat",
            "openai-audio",
        ]:
            # multi-modal benchmark is only available on OpenAI Chat backend.
            raise ValueError(
                "Multi-modal content is only supported on 'openai-chat' and "
                "'openai-audio' backend."
            )
        sample_kwargs = {}
        if args.few_shot > 0:
            # Only GSM8K/HumanEval samplers understand few_shot; passing it
            # to a sampler without the kwarg fails loudly rather than being
            # silently ignored.
            sample_kwargs["few_shot"] = args.few_shot
        input_requests = dataset_class(
            dataset_path=args.dataset_path,
            dataset_subset=args.hf_subset,
            dataset_split=args.hf_split,
            random_seed=args.seed,
        ).sample(
            num_requests=args.num_prompts,
            tokenizer=tokenizer,
            output_len=args.hf_output_len,
            **sample_kwargs,
        )

    elif args.dataset_name == "imbalanced-random":
        if args.imbalance_direct_token_ids and backend not in (
            "vllm",
            "openai",
            "lmdeploy",
            "sglang",
            "scalellm",
        ):
            raise ValueError(
                "Exact token-id prompts require an OpenAI completions-compatible "
                f"backend, got {backend!r}. Use --no-imbalance-direct-token-ids "
                "only when exact token preservation is not required."
            )
        imbalanced_dataset = ImbalancedRandomDataset(
            random_seed=args.seed, dataset_path=args.dataset_path
        )
        input_requests = imbalanced_dataset.sample(
            tokenizer=tokenizer,
            num_requests=args.num_prompts,
            input_len=args.random_input_len,
            output_len=args.random_output_len,
            range_ratio=args.random_range_ratio,
            imbalance=args.imbalance,
            num_hot_tokens=args.imbalance_num_hot_tokens,
            hot_token_ids=(
                [args.imbalance_hot_token_id]
                if args.imbalance_hot_token_id is not None
                else None
            ),
            direct_token_ids=args.imbalance_direct_token_ids,
            skew_prompt=args.imbalance_skew_phase in ("prefill", "both"),
        )
        selected_hot_token_ids = imbalanced_dataset.selected_hot_token_ids

    else:
        # For datasets that follow a similar structure, use a mapping.
        dataset_mapping = {
            "sharegpt": lambda: ShareGPTDataset(
                random_seed=args.seed, dataset_path=args.dataset_path
            ).sample(
                tokenizer=tokenizer,
                num_requests=args.num_prompts,
                output_len=args.sharegpt_output_len,
            ),
            "burstgpt": lambda: BurstGPTDataset(
                random_seed=args.seed, dataset_path=args.dataset_path
            ).sample(tokenizer=tokenizer, num_requests=args.num_prompts),
            "random": lambda: RandomDataset(dataset_path=args.dataset_path).sample(
                tokenizer=tokenizer,
                num_requests=args.num_prompts,
                prefix_len=args.random_prefix_len,
                input_len=args.random_input_len,
                output_len=args.random_output_len,
                range_ratio=args.random_range_ratio,
            ),
        }

        try:
            input_requests = dataset_mapping[args.dataset_name]()
        except KeyError as err:
            raise ValueError(f"Unknown dataset: {args.dataset_name}") from err
    goodput_config_dict = check_goodput_args(args)

    # Collect the sampling parameters.
    sampling_params = {
        k: v
        for k, v in {
            "top_p": args.top_p,
            "top_k": args.top_k,
            "min_p": args.min_p,
            "temperature": args.temperature,
        }.items()
        if v is not None
    }

    # Sampling parameters are only supported by openai-compatible backend.
    if sampling_params and args.backend not in OPENAI_COMPATIBLE_BACKENDS:
        raise ValueError(
            "Sampling parameters are only supported by openai-compatible backends."
        )

    if "temperature" not in sampling_params:
        sampling_params["temperature"] = 0.0  # Default to greedy decoding.

    if args.dataset_name == "imbalanced-random" and args.imbalance_skew_phase in (
        "decode",
        "both",
    ):
        if len(selected_hot_token_ids) != 1:
            raise ValueError(
                "Exact decode skew requires one calibrated hot token; set "
                "--imbalance-num-hot-tokens 1 or --imbalance-hot-token-id."
            )
        sampling_params.update(
            {
                "allowed_token_ids": selected_hot_token_ids,
                "ignore_eos": True,
                "return_token_ids": True,
            }
        )

    # Avoid GC processing "static" data - reduce pause times.
    gc.collect()
    gc.freeze()

    benchmark_result = asyncio.run(
        benchmark(
            backend=backend,
            api_url=api_url,
            base_url=base_url,
            model_id=model_id,
            model_name=model_name,
            tokenizer=tokenizer,
            input_requests=input_requests,
            logprobs=args.logprobs,
            request_rate=args.request_rate,
            burstiness=args.burstiness,
            disable_tqdm=args.disable_tqdm,
            profile=args.profile,
            profile_duration=args.profile_duration,
            profile_max_requests=args.profile_max_requests,
            profile_prestarted=args.profile_prestarted,
            profile_disposable=args.profile_disposable,
            selected_percentile_metrics=args.percentile_metrics.split(","),
            selected_percentiles=[float(p) for p in args.metric_percentiles.split(",")],
            ignore_eos=args.ignore_eos,
            goodput_config_dict=goodput_config_dict,
            max_concurrency=args.max_concurrency,
            lora_modules=args.lora_modules,
            extra_body=sampling_params,
            warmup_prompts=args.warmup_prompts,
            request_duration=args.request_duration,
        )
    )

    # Save config and results to json
    if args.save_result or args.append_result:
        result_json: dict[str, Any] = {}

        # Setup
        current_dt = datetime.now().strftime("%Y%m%d-%H%M%S")
        result_json["date"] = current_dt
        result_json["backend"] = backend
        result_json["model_id"] = model_id
        result_json["tokenizer_id"] = tokenizer_id
        result_json["num_prompts"] = args.num_prompts
        if args.dataset_name == "imbalanced-random":
            result_json.update(
                {
                    "imbalance": args.imbalance,
                    "imbalance_skew_phase": args.imbalance_skew_phase,
                    "imbalance_direct_token_ids": (
                        args.imbalance_direct_token_ids
                    ),
                    "imbalance_hot_token_ids": selected_hot_token_ids,
                    "imbalance_forced_decode": (
                        args.imbalance_skew_phase in ("decode", "both")
                    ),
                }
            )

        # Metadata
        if args.metadata:
            for item in args.metadata:
                if "=" in item:
                    kvstring = item.split("=")
                    result_json[kvstring[0].strip()] = kvstring[1].strip()
                else:
                    raise ValueError(
                        "Invalid metadata format. Please use KEY=VALUE format."
                    )
        # Traffic
        result_json["request_rate"] = (
            args.request_rate if args.request_rate < float("inf") else "inf"
        )
        result_json["burstiness"] = args.burstiness
        result_json["max_concurrency"] = args.max_concurrency
        result_json["warmup_prompts"] = args.warmup_prompts
        result_json["request_duration"] = args.request_duration

        # Merge with benchmark result
        result_json = {**result_json, **benchmark_result}

        if not args.save_detailed:
            # Remove bulky fields (ITL traces, texts). Per-request scalar
            # latency lists (ttfts/tpots/e2els/successes) are always kept so
            # goodput can be recomputed offline for any SLO.
            for field in [
                "input_lens",
                "output_lens",
                "itls",
                "generated_texts",
                "errors",
            ]:
                if field in result_json:
                    del result_json[field]

        # Save to file
        base_model_id = model_id.split("/")[-1]
        max_concurrency_str = (
            f"-concurrency{args.max_concurrency}"
            if args.max_concurrency is not None
            else ""
        )
        file_name = f"{backend}-{args.request_rate}qps{max_concurrency_str}-{base_model_id}-{current_dt}.json"  # noqa
        if args.result_filename:
            file_name = args.result_filename
        if args.result_dir:
            file_name = os.path.join(args.result_dir, file_name)
        with open(
            file_name, mode="a+" if args.append_result else "w", encoding="utf-8"
        ) as outfile:
            # Append a newline.
            if args.append_result and outfile.tell() != 0:
                outfile.write("\n")
            json.dump(result_json, outfile)
        save_to_pytorch_benchmark_format(args, result_json, file_name)


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="Benchmark the online serving throughput."
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="vllm",
        choices=list(ASYNC_REQUEST_FUNCS.keys()),
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Server or API base url if not using http host and port.",
    )
    # Use 127.0.0.1 here instead of localhost to force the use of ipv4
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--endpoint",
        type=str,
        default="/v1/completions",
        help="API endpoint.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="sharegpt",
        choices=["sharegpt", "burstgpt", "sonnet", "random", "imbalanced-random", "hf"],
        help="Name of the dataset to benchmark on.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to the sharegpt/sonnet dataset. "
        "Or the huggingface dataset ID if using HF dataset.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum number of concurrent requests. This can be used "
        "to help simulate an environment where a higher level component "
        "is enforcing a maximum number of concurrent requests. While the "
        "--request-rate argument controls the rate at which requests are "
        "initiated, this argument will control how many are actually allowed "
        "to execute at a time. This means that when used in combination, the "
        "actual request rate may be lower than specified with --request-rate, "
        "if the server is not processing requests fast enough to keep up.",
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Name of the model.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        help="Name or path of the tokenizer, if not using the default tokenizer.",  # noqa: E501
    )
    parser.add_argument("--use-beam-search", action="store_true")
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=1000,
        help="Number of prompts to process.",
    )
    parser.add_argument(
        "--logprobs",
        type=int,
        default=None,
        help=(
            "Number of logprobs-per-token to compute & return as part of "
            "the request. If unspecified, then either (1) if beam search "
            "is disabled, no logprobs are computed & a single dummy "
            "logprob is returned for each token; or (2) if beam search "
            "is enabled 1 logprob per token is computed"
        ),
    )
    parser.add_argument(
        "--request-rate",
        type=float,
        default=float("inf"),
        help="Number of requests per second. If this is inf, "
        "then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process or gamma distribution "
        "to synthesize the request arrival times.",
    )
    parser.add_argument(
        "--request-duration",
        type=float,
        default=None,
        help="If set, send requests for this many seconds instead of stopping "
        "after --num-prompts requests. Requires a finite --request-rate.",
    )
    parser.add_argument(
        "--warmup-prompts",
        type=int,
        default=0,
        help="Number of warmup requests to send before collecting benchmark "
        "statistics. Warmup request data and server metric deltas are excluded.",
    )
    parser.add_argument(
        "--burstiness",
        type=float,
        default=1.0,
        help="Burstiness factor of the request generation. "
        "Only take effect when request_rate is not inf. "
        "Default value is 1, which follows Poisson process. "
        "Otherwise, the request intervals follow a gamma distribution. "
        "A lower burstiness value (0 < burstiness < 1) results in more "
        "bursty requests. A higher burstiness value (burstiness > 1) "
        "results in a more uniform arrival of requests.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from huggingface",
    )
    parser.add_argument(
        "--disable-tqdm",
        action="store_true",
        help="Specify to disable tqdm progress bar.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help=(
            "Profile only the measured request window. The server may use "
            "Torch Profiler (VLLM_TORCH_PROFILER_DIR) or CUDA profiler API "
            "capture under Nsight Systems (VLLM_TORCH_CUDA_PROFILE=1)."
        ),
    )
    parser.add_argument(
        "--profile-duration",
        type=float,
        default=None,
        help=(
            "Bound a dedicated profiled request phase to this many seconds of "
            "request injection. Profiling stops after those requests drain, "
            "then the measured serving workload runs unprofiled. By default, "
            "capture spans the complete measured workload."
        ),
    )
    parser.add_argument(
        "--profile-max-requests",
        type=int,
        default=None,
        help=(
            "Bound a dedicated profiled request phase to at most this many "
            "requests. It can be combined with --profile-duration; whichever "
            "injection bound is reached first applies. The profiler stops "
            "only after all profiled requests drain."
        ),
    )
    parser.add_argument(
        "--profile-prestarted",
        action="store_true",
        help=(
            "Treat CUDA collection as already active from graph construction, "
            "stop it after warmup requests drain, and run the measured "
            "workload unprofiled."
        ),
    )
    parser.add_argument(
        "--profile-disposable",
        action="store_true",
        help=(
            "Leave capture active after the benchmark and require the harness "
            "to terminate the profiled server. Use this to isolate all actual "
            "serving measurements from the profiler lifecycle."
        ),
    )
    parser.add_argument(
        "--save-result",
        action="store_true",
        help="Specify to save benchmark results to a json file",
    )
    parser.add_argument(
        "--save-detailed",
        action="store_true",
        help="When saving the results, whether to include per request "
        "information such as response, error, ttfs, tpots, etc.",
    )
    parser.add_argument(
        "--append-result",
        action="store_true",
        help="Append the benchmark result to the existing json file.",
    )
    parser.add_argument(
        "--metadata",
        metavar="KEY=VALUE",
        nargs="*",
        help="Key-value pairs (e.g, --metadata version=0.3.3 tp=1) "
        "for metadata of this run to be saved in the result JSON file "
        "for record keeping purposes.",
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="Specify directory to save benchmark json results."
        "If not specified, results are saved in the current directory.",
    )
    parser.add_argument(
        "--result-filename",
        type=str,
        default=None,
        help="Specify the filename to save benchmark json results."
        "If not specified, results will be saved in "
        "{backend}-{args.request_rate}qps-{base_model_id}-{current_dt}.json"
        " format.",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Set ignore_eos flag when sending the benchmark request."
        "Warning: ignore_eos is not supported in deepspeed_mii and tgi.",
    )
    parser.add_argument(
        "--percentile-metrics",
        type=str,
        default="ttft,tpot,itl",
        help="Comma-separated list of selected metrics to report percentils. "
        "This argument specifies the metrics to report percentiles. "
        'Allowed metric names are "ttft", "tpot", "itl", "e2el". '
        'Default value is "ttft,tpot,itl".',
    )
    parser.add_argument(
        "--metric-percentiles",
        type=str,
        default="99",
        help="Comma-separated list of percentiles for selected metrics. "
        'To report 25-th, 50-th, and 75-th percentiles, use "25,50,75". '
        'Default value is "99". '
        'Use "--percentile-metrics" to select metrics.',
    )
    parser.add_argument(
        "--goodput",
        nargs="+",
        required=False,
        help='Specify service level objectives for goodput as "KEY:VALUE" '
        "pairs, where the key is a metric name, and the value is in "
        'milliseconds. Multiple "KEY:VALUE" pairs can be provided, '
        "separated by spaces. Allowed request level metric names are "
        '"ttft", "tpot", "e2el". For more context on the definition of '
        "goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 "
        "and the blog: https://hao-ai-lab.github.io/blogs/distserve",
    )

    # group for dataset specific arguments
    sonnet_group = parser.add_argument_group("sonnet dataset options")
    sonnet_group.add_argument(
        "--sonnet-input-len",
        type=int,
        default=550,
        help="Number of input tokens per request, used only for sonnet dataset.",
    )
    sonnet_group.add_argument(
        "--sonnet-output-len",
        type=int,
        default=150,
        help="Number of output tokens per request, used only for sonnet dataset.",
    )
    sonnet_group.add_argument(
        "--sonnet-prefix-len",
        type=int,
        default=200,
        help="Number of prefix tokens per request, used only for sonnet dataset.",
    )

    sharegpt_group = parser.add_argument_group("sharegpt dataset options")
    sharegpt_group.add_argument(
        "--sharegpt-output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the output length "
        "from the ShareGPT dataset.",
    )

    random_group = parser.add_argument_group("random dataset options")
    random_group.add_argument(
        "--random-input-len",
        type=int,
        default=1024,
        help="Number of input tokens per request, used only for random sampling.",
    )
    random_group.add_argument(
        "--random-output-len",
        type=int,
        default=128,
        help="Number of output tokens per request, used only for random sampling.",
    )
    random_group.add_argument(
        "--random-range-ratio",
        type=float,
        default=0.0,
        help="Range ratio for sampling input/output length, "
        "used only for random sampling. Must be in the range [0, 1) to define "
        "a symmetric sampling range"
        "[length * (1 - range_ratio), length * (1 + range_ratio)].",
    )
    random_group.add_argument(
        "--random-prefix-len",
        type=int,
        default=0,
        help=(
            "Number of fixed prefix tokens before the random context "
            "in a request. "
            "The total input length is the sum of `random-prefix-len` and "
            "a random "
            "context length sampled from [input_len * (1 - range_ratio), "
            "input_len * (1 + range_ratio)]."
        ),
    )

    imbalance_group = parser.add_argument_group("imbalanced-random dataset options")
    imbalance_group.add_argument(
        "--imbalance",
        type=float,
        default=ImbalancedRandomDataset.DEFAULT_IMBALANCE,
        help="Fraction x in [0, 1] of token positions set to a hot token for "
        "the 'imbalanced-random' dataset. Use --imbalance-hot-token-id with a "
        "router-calibrated token when rank-load skew is required; repeated "
        "token ids alone do not guarantee repeated expert assignments. "
        "0 = random prompt, 1 = all hot. Reuses "
        "--random-input-len / --random-output-len / --random-range-ratio for "
        "length control.",
    )
    imbalance_group.add_argument(
        "--imbalance-num-hot-tokens",
        type=int,
        default=1,
        help="Size of the shared hot-token set. Decode forcing requires 1.",
    )
    imbalance_group.add_argument(
        "--imbalance-hot-token-id",
        type=int,
        default=ImbalancedRandomDataset.DEFAULT_CALIBRATED_HOT_TOKEN_ID,
        help=(
            "Mixtral-calibrated non-special token id shared by every request. "
            "Override it after calibrating another model or expert placement."
        ),
    )
    imbalance_group.add_argument(
        "--imbalance-direct-token-ids",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Send list[int] prompts to the completions API so the requested "
            "hot-token distribution survives serving tokenization exactly."
        ),
    )
    imbalance_group.add_argument(
        "--imbalance-skew-phase",
        choices=["prefill", "decode", "both"],
        default="both",
        help=(
            "Apply the calibrated skew to the prompt, forced decode, or both. "
            "Decode skew uses allowed_token_ids and fixed output length."
        ),
    )

    hf_group = parser.add_argument_group("hf dataset options")
    hf_group.add_argument(
        "--hf-subset", type=str, default=None, help="Subset of the HF dataset."
    )
    hf_group.add_argument(
        "--hf-split", type=str, default=None, help="Split of the HF dataset."
    )
    hf_group.add_argument(
        "--hf-output-len",
        type=int,
        default=None,
        help="Output length for each request. Overrides the output lengths "
        "from the sampled HF dataset.",
    )
    hf_group.add_argument(
        "--few-shot",
        type=int,
        default=0,
        help="Prepend this many fixed solved exemplars to each prompt "
        "(GSM8K: up to 8 CoT exemplars; HumanEval: up to 4 solved "
        "functions). 0 keeps the zero-shot template. Longer, more "
        "production-like prefill.",
    )

    sampling_group = parser.add_argument_group("sampling parameters")
    sampling_group.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p sampling parameter. Only has effect on openai-compatible backends.",
    )
    sampling_group.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling parameter. Only has effect on openai-compatible backends.",
    )
    sampling_group.add_argument(
        "--min-p",
        type=float,
        default=None,
        help="Min-p sampling parameter. Only has effect on openai-compatible backends.",
    )
    sampling_group.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Temperature sampling parameter. Only has effect on "
        "openai-compatible backends. If not specified, default to greedy "
        "decoding (i.e. temperature==0.0).",
    )

    parser.add_argument(
        "--tokenizer-mode",
        type=str,
        default="auto",
        choices=["auto", "slow", "mistral", "custom"],
        help='The tokenizer mode.\n\n* "auto" will use the '
        'fast tokenizer if available.\n* "slow" will '
        "always use the slow tokenizer. \n* "
        '"mistral" will always use the `mistral_common` tokenizer. \n*'
        '"custom" will use --tokenizer to select the preregistered tokenizer.',
    )

    parser.add_argument(
        "--served-model-name",
        type=str,
        default=None,
        help="The model name used in the API. "
        "If not specified, the model name will be the "
        "same as the ``--model`` argument. ",
    )

    parser.add_argument(
        "--lora-modules",
        nargs="+",
        default=None,
        help="A subset of LoRA module names passed in when "
        "launching the server. For each request, the "
        "script chooses a LoRA module at random.",
    )

    args = parser.parse_args()

    if args.warmup_prompts < 0:
        parser.error("--warmup-prompts must be non-negative")
    if args.request_rate <= 0:
        parser.error(
            "--request-rate must be positive; omit it to send as fast as possible"
        )
    if args.request_duration is not None and args.request_duration <= 0:
        args.request_duration = None
    if args.request_duration is not None and (
        args.request_rate == float("inf") or args.request_rate <= 0
    ):
        parser.error("--request-duration requires a positive finite --request-rate")
    if args.profile_duration is not None and args.profile_duration <= 0:
        parser.error("--profile-duration must be positive")
    if args.profile_max_requests is not None and args.profile_max_requests <= 0:
        parser.error("--profile-max-requests must be positive")
    if args.profile_prestarted and not args.profile:
        parser.error("--profile-prestarted requires --profile")
    if args.profile_disposable and not args.profile:
        parser.error("--profile-disposable requires --profile")

    main(args)
