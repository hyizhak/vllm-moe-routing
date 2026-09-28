import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from statistics import median

import yaml

# Path to benchmark_serving.py
BENCHMARK_SCRIPT = "utils/benchmark_serving.py"
CONFIG_FILE = "combos.yaml"


def probe_decode_tpot(
    base_url: str,
    model: str,
    *,
    probe_tokens: int = 64,
    timed_probes: int = 3,
    timeout_s: float = 180.0,
) -> float | None:
    """Median single-request decode latency (ms/token) via streaming completions.

    A single greedy request still exercises DeepEP dispatch/combine across the
    whole EP group, so a straggler rank anywhere in the deployment shows up
    here. Returns None when the probe cannot be measured (server unreachable,
    non-streaming response, <2 tokens) — callers must treat None as "no
    verdict", not "healthy".
    """
    url = f"{base_url.rstrip('/')}/v1/completions"
    tpots: list[float] = []
    # First request is an untimed warmup so one-time costs (graph capture,
    # cache allocation after idle) don't pollute the measurement.
    for attempt in range(timed_probes + 1):
        payload = {
            "model": model,
            "prompt": "The quick brown fox jumps over the lazy dog. " * 4,
            "max_tokens": 8 if attempt == 0 else probe_tokens,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": True,
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t_first = t_last = None
        chunks = 0
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                for raw_line in response:
                    line = raw_line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    if line == b"data: [DONE]":
                        break
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"[health] probe request failed: {exc}")
            return None
        if attempt == 0:
            continue
        if chunks >= 2:
            tpots.append((t_last - t_first) * 1000.0 / (chunks - 1))
    if not tpots:
        print("[health] probe got no streamed tokens; cannot measure TPOT")
        return None
    return median(tpots)


class HealthGate:
    """Detects intermittent node-level slowdowns around each benchmark.

    Job 35184063 (2x4 H200 DP8) showed silent multi-minute episodes of a
    uniform ~2.2-3x decode slowdown that switch on/off mid-benchmark and hit
    vanilla and LASER servers alike, contaminating A/B comparisons. The gate
    probes single-request decode TPOT before and after every benchmark,
    compares against the best (minimum) probe seen for this server, delays
    the benchmark while the node is degraded, and flags results whose pre- or
    post-probe exceeded ratio * baseline so they can be retried and excluded
    from summaries.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        ratio: float,
        cooldown_s: float,
        max_waits: int,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.ratio = ratio
        self.cooldown_s = cooldown_s
        self.max_waits = max_waits
        self.min_tpot: float | None = None

    def probe(self) -> float | None:
        tpot = probe_decode_tpot(self.base_url, self.model)
        if tpot is not None:
            self.min_tpot = tpot if self.min_tpot is None else min(self.min_tpot, tpot)
        return tpot

    def degraded(self, tpot: float | None) -> bool:
        return (
            tpot is not None
            and self.min_tpot is not None
            and tpot > self.ratio * self.min_tpot
        )

    def await_healthy(self) -> float | None:
        """Probe until healthy or the wait budget runs out; return last probe."""
        tpot = self.probe()
        waits = 0
        while self.degraded(tpot) and waits < self.max_waits:
            waits += 1
            print(
                f"[health] decode probe {tpot:.2f} ms/token vs baseline "
                f"{self.min_tpot:.2f} (> {self.ratio}x): node degraded; "
                f"waiting {self.cooldown_s:.0f}s ({waits}/{self.max_waits})"
            )
            time.sleep(self.cooldown_s)
            tpot = self.probe()
        return tpot


def annotate_result(
    outfile: str,
    *,
    pre_tpot: float | None,
    post_tpot: float | None,
    baseline_tpot: float | None,
    contaminated: bool,
    attempt: int,
) -> None:
    """Record the health probes inside the benchmark JSON so downstream
    analysis (summarize_laser_wins) can exclude or flag contaminated cells."""
    try:
        with open(outfile, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[health] could not annotate {outfile}: {exc}")
        return
    data["probe_pre_tpot_ms"] = pre_tpot
    data["probe_post_tpot_ms"] = post_tpot
    data["probe_baseline_tpot_ms"] = baseline_tpot
    data["health_contaminated"] = contaminated
    data["health_attempt"] = attempt
    tmpfile = outfile + ".tmp"
    with open(tmpfile, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmpfile, outfile)


def report_result(outfile, input_len, output_len, arrival_rate) -> None:
    """Echo the run's headline numbers, reading them back from the result JSON.

    Reports the benchmark's DEFAULT whole-duration metrics. The steady-window
    figures are still computed and stored in the JSON, but they are a
    diagnostic note here, not the headline: gating on ``steady_state_valid``
    threw away most of a ladder (40911898: 22 of 30 points) for concurrency
    drift that does not bias an A/B comparison, because both arms are driven by
    the same client at the same rate and drift together.

    Deliberately reads the file rather than parsing the client's stdout: the
    stdout is captured and dropped on the success path, and the JSON is the
    artifact every downstream consumer already trusts. Never raises -- a
    reporting problem must not fail a benchmark that otherwise succeeded.
    """
    if not outfile:
        return
    try:
        with open(outfile) as f:
            d = json.load(f)
    except Exception as exc:  # noqa: BLE001 - reporting only
        print(f"[result] could not read {outfile}: {exc}")
        return

    def fmt(key, spec=".1f"):
        v = d.get(key)
        return format(v, spec) if isinstance(v, (int, float)) else "n/a"

    print(
        f"[result] io=({input_len},{output_len}) ar={arrival_rate}: "
        f"tput={fmt('output_throughput')} tok/s "
        f"tpot={fmt('mean_tpot_ms', '.2f')} ms "
        f"itl_p99={fmt('p99_itl_ms', '.1f')} ms "
        f"ttft_p50={fmt('median_ttft_ms', '.1f')} ms "
        f"e2el={fmt('mean_e2el_ms', '.0f')} ms"
    )

    # Steady window, demoted to a note. Still worth printing: a huge drift with
    # a tiny window means the ladder has run past capacity, which is a reason to
    # stop climbing even though it does not invalidate the A/B at this rung.
    span = d.get("steady_window_s")
    drift = d.get("steady_concurrency_drift")
    if span is not None and drift is not None:
        state = "ok" if d.get("steady_state_valid") else "drifting"
        print(
            f"[result]   (steady note: {state}, window={span:.1f}s "
            f"drift={drift:+.1%})"
        )


def benchmark_max_concurrency_args(concurrency: int | None) -> list[str]:
    """Translate the config's system-wide client concurrency into CLI args."""
    if concurrency is None:
        return []
    value = int(concurrency)
    if value <= 0:
        raise ValueError(f"concurrency must be positive, got {concurrency!r}")
    return ["--max-concurrency", str(value)]


def run_benchmark(common_args, result_dir, dataset, dataset_path,
                  input_len, output_len, concurrency, num_prompts, arrival_rate=0,
                  warmup_prompts=0, request_duration=None, imbalance=None,
                  gate=None, bench_retries=0, few_shot=0):
    """Run benchmark for a single combination of parameters.

    Returns (ok, contaminated): ok mirrors the old bool (exit 0 + JSON
    written); contaminated is True when the health gate saw a degraded node
    probe before or after the final attempt (see HealthGate).
    """
    args = common_args.copy()
    args += ["--dataset-name", dataset]

    if dataset_path:
        args += ["--dataset-path", dataset_path]

    if dataset in ("random", "imbalanced-random"):
        args += ["--random-input-len", str(input_len), "--random-output-len", str(output_len)]
        if dataset == "imbalanced-random":
            # Token-distribution skew; calibrated hot ids can make the
            # resulting MoE rank-load skew reproducible.
            args += ["--imbalance", str(imbalance)]
    elif dataset == "sharegpt":
        input_len, output_len = 0, 0  # ShareGPT dataset defines its own lengths
    elif dataset == "hf":
        args += ["--hf-output-len", str(output_len)]
        input_len = 0  # HF dataset defines its own input lengths

    if few_shot > 0:
        # Only the GSM8K/HumanEval samplers understand few_shot; the CLI arg is
        # inert elsewhere, so guard on >0 rather than on the dataset name.
        args += ["--few-shot", str(few_shot)]

    args += ["--num-prompts", str(num_prompts)]
    args += benchmark_max_concurrency_args(concurrency)
    if arrival_rate > 0:
        args += ["--request-rate", str(arrival_rate)]
        if request_duration is not None:
            args += ["--request-duration", str(request_duration)]
    elif request_duration is not None:
        print(
            "Ignoring request_duration for arrival_rate=0; "
            "using --num-prompts as the stop condition."
        )
    if warmup_prompts > 0:
        args += ["--warmup-prompts", str(warmup_prompts)]

    os.makedirs(result_dir, exist_ok=True)

    dataset_tag = dataset_path if dataset == "hf" else dataset
    dataset_tag = dataset_tag.replace("/", "_").replace("\\", "_").replace(" ", "_")
    if few_shot > 0:
        # An hf dataset reports input_len 0, so the io tag cannot distinguish a
        # few-shot run from its zero-shot twin -- without this they collide on
        # the same filename in the same result dir.
        dataset_tag = f"{dataset_tag}_{few_shot}shot"
    if dataset == "imbalanced-random":
        # Keep runs at different imbalance levels in separate files.
        dataset_tag = f"{dataset_tag}_imb{imbalance}"
        if "--imbalance-skew-phase" in args:
            phase_idx = args.index("--imbalance-skew-phase") + 1
            dataset_tag += f"_{args[phase_idx]}"
        if "--imbalance-hot-token-id" in args:
            hot_idx = args.index("--imbalance-hot-token-id") + 1
            dataset_tag += f"_hot{args[hot_idx]}"
    args += ["--metadata", f"dataset={dataset_tag}"]

    outfile = os.path.join(
        result_dir,
        f"bench_io{input_len}x{output_len}_mc{concurrency}_np{num_prompts}_ar{arrival_rate}_{dataset_tag}.json"
    )
    args += ["--save-result", "--result-filename", outfile]

    if outfile and os.path.exists(outfile):
        print(f"Skipping existing result: {outfile}")
        return True, False

    attempt = 0
    while True:
        # Hold the benchmark while the node is in a degraded episode; the
        # probe values land in the result JSON either way.
        pre_tpot = gate.await_healthy() if gate else None

        print(f"Running: {' '.join(args)}")
        ret = subprocess.run(args, capture_output=True, text=True)

        # A benchmark counts as done only if it exited 0 AND wrote its result JSON.
        # A server that dies mid-run makes the client exit non-zero with no file;
        # returning that here lets main() surface it instead of silently continuing.
        ok = ret.returncode == 0 and bool(outfile) and os.path.exists(outfile)
        if not ok:
            print(
                f"Error for io=({input_len},{output_len}), mc={concurrency}, np={num_prompts}, "
                f"ar={arrival_rate}, {dataset_tag}: rc={ret.returncode} "
                f"result_written={bool(outfile) and os.path.exists(outfile)}\n{ret.stderr}"
            )
            subprocess.run(["sleep", "5"])
            return ok, False

        post_tpot = gate.probe() if gate else None
        contaminated = gate is not None and (
            gate.degraded(pre_tpot) or gate.degraded(post_tpot)
        )
        if gate is not None:
            annotate_result(
                outfile,
                pre_tpot=pre_tpot,
                post_tpot=post_tpot,
                baseline_tpot=gate.min_tpot,
                contaminated=contaminated,
                attempt=attempt,
            )

        if contaminated and attempt < bench_retries:
            # Quarantine under a name parse_benchmark_filename ignores, so the
            # data survives for forensics but stays out of every summary/plot.
            attempt += 1
            quarantine = f"{outfile[:-len('.json')]}.contaminated{attempt}.json"
            os.replace(outfile, quarantine)
            print(
                f"[health] CONTAMINATED bench (pre={pre_tpot}, post={post_tpot}, "
                f"baseline={gate.min_tpot}); quarantined to {quarantine}; "
                f"retrying ({attempt}/{bench_retries})"
            )
            continue

        if contaminated:
            print(
                f"[health] WARNING: result remains contaminated after "
                f"{attempt} retr{'y' if attempt == 1 else 'ies'}: {outfile}"
            )
        # Surface the headline numbers in the SWEEP log. benchmark_serving
        # prints them itself, but subprocess.run(capture_output=True) above
        # swallows the client's stdout on success and only stderr is echoed on
        # failure -- so without this nothing a human reads sees the result.
        report_result(outfile, input_len, output_len, arrival_rate)
        print(
            f"Finished io=({input_len},{output_len}), mc={concurrency}, np={num_prompts}, "
            f"ar={arrival_rate}, {dataset_tag}, saved: {outfile}"
        )
        subprocess.run(["sleep", "5"])
        return ok, contaminated


def main():
    # -----------------------------
    # CLI: force result_dir
    # -----------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=str,
        required=True,
        help="Result directory to write JSON outputs (required).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_FILE,
        help="Path to YAML config (default: combos.yaml)",
    )
    parser.add_argument(
        "--warmup-prompts",
        type=int,
        default=None,
        help=(
            "Override warmup requests sent before each benchmark. "
            f"Default: config warmup_prompts or 0."
        ),
    )
    parser.add_argument(
        "--request-duration",
        type=float,
        default=None,
        help=(
            "Override measured request duration in seconds for finite-QPS runs. "
            f"Default: config request_duration or None."
        ),
    )
    parser.add_argument(
        "--health-probe",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Probe single-request decode TPOT before/after each benchmark to "
            "detect intermittent node slowdowns; delays benches while degraded "
            "and flags/retries contaminated results. Default: config "
            "health_probe or on."
        ),
    )
    parser.add_argument(
        "--health-ratio",
        type=float,
        default=None,
        help=(
            "Probe TPOT above ratio * best-seen TPOT counts as degraded. "
            "Default: config health_ratio or 1.5."
        ),
    )
    parser.add_argument(
        "--health-cooldown",
        type=float,
        default=None,
        help=(
            "Seconds to wait between probes while degraded. "
            "Default: config health_cooldown_s or 45."
        ),
    )
    parser.add_argument(
        "--health-max-waits",
        type=int,
        default=None,
        help=(
            "Max cooldown waits before running the benchmark anyway "
            "(it still gets flagged). Default: config health_max_waits or 8."
        ),
    )
    parser.add_argument(
        "--bench-retries",
        type=int,
        default=None,
        help=(
            "Re-run a benchmark up to N times when its health probes flag "
            "contamination. Default: config bench_retries or 1."
        ),
    )
    args = parser.parse_args()

    # -----------------------------
    # Load YAML (no result_dir here)
    # -----------------------------
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    result_dir = args.result_dir
    model = cfg["model"]
    base_url = cfg["base_url"]
    tokenizer = cfg["tokenizer"]
    datasets = cfg.get("datasets", ["random", ""])
    io_pairs = cfg.get("input_output", [])
    cp_pairs = cfg.get("concurrency_prompts", [])
    arrival_rates = cfg.get("arrival_rate", [0])
    warmup_prompts = cfg.get("warmup_prompts", 0)
    request_duration = cfg.get("request_duration", None)
    few_shot = int(cfg.get("few_shot", 0) or 0)
    slo = cfg.get("slo") or {}
    save_detailed = bool(cfg.get("save_detailed", False))
    benchmark_extra_args = cfg.get("benchmark_extra_args", [])
    if not isinstance(benchmark_extra_args, list) or not all(
        isinstance(value, str) for value in benchmark_extra_args
    ):
        raise ValueError("benchmark_extra_args must be a list of strings")

    valid_slo_keys = {"ttft_ms", "tpot_ms", "e2el_ms"}
    unknown_slo_keys = set(slo) - valid_slo_keys
    if unknown_slo_keys:
        raise ValueError(
            f"Unknown slo keys {sorted(unknown_slo_keys)}; "
            f"expected a subset of {sorted(valid_slo_keys)}"
        )
    for key, value in slo.items():
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"slo.{key} must be a number, got {value!r}")
        if value <= 0:
            raise ValueError(f"slo.{key} must be positive, got {value}")
        slo[key] = value

    if args.warmup_prompts is not None:
        warmup_prompts = args.warmup_prompts
    if args.request_duration is not None:
        request_duration = args.request_duration

    def pick(cli_value, cfg_key, default):
        if cli_value is not None:
            return cli_value
        cfg_value = cfg.get(cfg_key)
        return default if cfg_value is None else cfg_value

    health_probe = bool(pick(args.health_probe, "health_probe", True))
    health_ratio = float(pick(args.health_ratio, "health_ratio", 1.5))
    health_cooldown = float(pick(args.health_cooldown, "health_cooldown_s", 45.0))
    health_max_waits = int(pick(args.health_max_waits, "health_max_waits", 8))
    bench_retries = int(pick(args.bench_retries, "bench_retries", 1))

    warmup_prompts = int(warmup_prompts or 0)
    if warmup_prompts < 0:
        raise ValueError("warmup_prompts must be non-negative")
    if request_duration is not None:
        request_duration = float(request_duration)
        if request_duration <= 0:
            request_duration = None

    common_args = [
        sys.executable, BENCHMARK_SCRIPT,
        "--backend", "vllm",
        "--model", model,
        "--base-url", base_url,
        "--tokenizer", tokenizer,
        "--percentile-metrics", "ttft,tpot,itl,e2el"
    ]
    common_args += benchmark_extra_args

    if slo:
        # benchmark_serving.py expects "KEY:VALUE" pairs in milliseconds,
        # e.g. --goodput ttft:200 tpot:100 e2el:30000.
        common_args += ["--goodput"] + [
            f"{key[:-3]}:{value}" for key, value in sorted(slo.items())
        ]
    if save_detailed:
        common_args += ["--save-detailed"]

    gate = None
    if health_probe:
        gate = HealthGate(
            base_url,
            model,
            ratio=health_ratio,
            cooldown_s=health_cooldown,
            max_waits=health_max_waits,
        )
        print(
            f"[health] gate enabled: ratio={health_ratio}, "
            f"cooldown={health_cooldown}s, max_waits={health_max_waits}, "
            f"bench_retries={bench_retries}"
        )

    failures = []
    contaminated_cells = []
    for entry in datasets:
        # Dataset entries are [name, path] or, for imbalanced-random, an
        # optional 3rd field [name, path, imbalance] where imbalance is a
        # float in [0, 1] or a list of floats to sweep.
        dataset, dataset_path = entry[0], entry[1]
        imbalance_values = entry[2] if len(entry) > 2 else 1.0
        if not isinstance(imbalance_values, (list, tuple)):
            imbalance_values = [imbalance_values]
        # Non-imbalanced datasets ignore imbalance; run them exactly once.
        if dataset != "imbalanced-random":
            imbalance_values = [None]

        for imbalance in imbalance_values:
            for input_len, output_len in io_pairs:
                for concurrency, num_prompts in cp_pairs:
                    for arrival_rate in arrival_rates:
                        ok, contaminated = run_benchmark(
                            common_args, result_dir,
                            dataset, dataset_path,
                            input_len, output_len,
                            concurrency, num_prompts,
                            arrival_rate,
                            warmup_prompts,
                            request_duration,
                            imbalance,
                            gate,
                            bench_retries,
                            few_shot,
                        )
                        cell = (
                            f"{dataset} ar={arrival_rate} io=({input_len},{output_len}) "
                            f"mc={concurrency} np={num_prompts}"
                            + (f" imb={imbalance}" if imbalance is not None else "")
                            + (f" {few_shot}shot" if few_shot > 0 else "")
                        )
                        if not ok:
                            failures.append(cell)
                        elif contaminated:
                            contaminated_cells.append(cell)
    if contaminated_cells:
        print(f"\n[run_sweep] WARNING: {len(contaminated_cells)} benchmark(s) remain "
              f"CONTAMINATED by node slowdown episodes after retries (flagged "
              f"health_contaminated in their JSONs):")
        for x in contaminated_cells:
            print(f"  - {x}")
    if failures:
        print(f"\n[run_sweep] ERROR: {len(failures)} benchmark(s) FAILED (server likely "
              f"died mid-run); results are INCOMPLETE:")
        for x in failures:
            print(f"  - {x}")
        sys.exit(1)


if __name__ == "__main__":
    main()
