# SPDX-License-Identifier: Apache-2.0
"""Find token ids that create sustained MoE rank skew in online serving.

Start a vLLM server with LASER logging enabled and point this script at both
the server and its JSONL routing log. Each candidate is used directly as prompt
token ids and is also forced throughout decode with ``allowed_token_ids``.
Candidates are ranked using the measured pre-balance EP-rank distributions,
separately for prefill and decode.
"""

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from vllm.transformers_utils.tokenizer import get_tokenizer


def _load_records(path: Path, offset: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as log_file:
        log_file.seek(offset)
        for line in log_file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                records.append(record)
    return records


def _phase_summary(
    records: list[dict[str, Any]],
    phase: str,
    active_dp_ranks: set[int],
) -> dict[str, float | int]:
    shares: list[float] = []
    imbalance_ratios: list[float] = []
    for record in records:
        if int(record.get("gpu_node_rank", -1)) not in active_dp_ranks:
            continue
        record_phase = record.get("routing_phase")
        # Logs written by older servers did not infer decode from
        # FlashAttention query_start_loc. A one-token router call is the decode
        # step for this sequential calibration workload.
        if (
            record_phase == "prefill"
            and record.get("num_prefill_tokens") == 1
            and record.get("num_decode_tokens") == 0
        ):
            record_phase = "decode"
        if record_phase != phase:
            continue
        counts = record.get("pre_balance_gpu_node_assignment_counts")
        if not isinstance(counts, list) or not counts:
            continue
        total = float(sum(counts))
        if total <= 0:
            continue
        hot = float(max(counts))
        shares.append(hot / total)
        imbalance_ratios.append(hot / (total / len(counts)))
    if not shares:
        return {"records": 0, "mean_hot_share": 0.0, "mean_imbalance": 0.0}
    return {
        "records": len(shares),
        "mean_hot_share": sum(shares) / len(shares),
        "min_hot_share": min(shares),
        "mean_imbalance": sum(imbalance_ratios) / len(imbalance_ratios),
    }


def _active_dp_ranks(records: list[dict[str, Any]]) -> set[int]:
    """Exclude one-row placeholders emitted by idle DPEP ranks."""
    max_prefill_by_rank: dict[int, int] = {}
    for record in records:
        rank = int(record.get("gpu_node_rank", -1))
        num_prefill = int(record.get("num_prefill_tokens", 0))
        max_prefill_by_rank[rank] = max(
            max_prefill_by_rank.get(rank, 0), num_prefill
        )
    active = {
        rank for rank, max_prefill in max_prefill_by_rank.items() if max_prefill > 1
    }
    if active:
        return active
    return {rank for rank in max_prefill_by_rank if rank >= 0}


def _request_candidate(
    base_url: str,
    model: str,
    token_id: int,
    input_len: int,
    output_len: int,
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "prompt": [token_id] * input_len,
        "allowed_token_ids": [token_id],
        "temperature": 0.0,
        "max_tokens": output_len,
        "min_tokens": output_len,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"candidate {token_id} failed with HTTP {error.code}: {body}"
        ) from error


def _candidate_ids(args: argparse.Namespace) -> list[int]:
    tokenizer = get_tokenizer(args.tokenizer)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    if args.candidate_token_ids:
        candidates = args.candidate_token_ids
    else:
        population = [
            token_id
            for token_id in range(tokenizer.vocab_size)
            if token_id not in special_ids
        ]
        candidates = random.Random(args.seed).sample(
            population, min(args.candidate_count, len(population))
        )
    invalid = [
        token_id
        for token_id in candidates
        if token_id < 0
        or token_id >= tokenizer.vocab_size
        or token_id in special_ids
    ]
    if invalid:
        raise ValueError(f"candidate ids must be valid non-special tokens: {invalid}")
    return list(dict.fromkeys(candidates))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--candidate-token-ids", type=int, nargs="+")
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument("--input-len", type=int, default=256)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--top-results", type=int, default=10)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args()

    if args.input_len < 1 or args.output_len < 1:
        parser.error("--input-len and --output-len must be positive")
    if not args.log_file.exists():
        parser.error(f"routing log does not exist: {args.log_file}")

    results: list[dict[str, Any]] = []
    for index, token_id in enumerate(_candidate_ids(args), start=1):
        offset = args.log_file.stat().st_size
        response = _request_candidate(
            args.base_url,
            args.model,
            token_id,
            args.input_len,
            args.output_len,
            args.timeout,
        )
        choices = response.get("choices") or []
        returned_token_ids = choices[0].get("token_ids") if choices else None
        decode_forced_verified = (
            isinstance(returned_token_ids, list)
            and len(returned_token_ids) == args.output_len
            and all(value == token_id for value in returned_token_ids)
        )
        # Model logging flushes each JSONL entry, but allow the engine process
        # a brief scheduling window after the HTTP response is assembled.
        time.sleep(0.05)
        records = _load_records(args.log_file, offset)
        active_dp_ranks = _active_dp_ranks(records)
        prefill = _phase_summary(records, "prefill", active_dp_ranks)
        decode = _phase_summary(records, "decode", active_dp_ranks)
        score = min(
            float(prefill["mean_hot_share"]),
            float(decode["mean_hot_share"]),
        )
        result = {
            "token_id": token_id,
            "score": score,
            "prefill": prefill,
            "decode": decode,
            "decode_forced_verified": decode_forced_verified,
            "active_dp_ranks": sorted(active_dp_ranks),
            "response_id": response.get("id"),
        }
        results.append(result)
        print(
            f"[{index}] token={token_id} score={score:.4f} "
            f"prefill={float(prefill['mean_hot_share']):.4f} "
            f"decode={float(decode['mean_hot_share']):.4f}"
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    output = {
        "model": args.model,
        "tokenizer": args.tokenizer,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "results": results,
    }
    print(json.dumps(results[: args.top_results], indent=2))
    if args.result_file is not None:
        args.result_file.parent.mkdir(parents=True, exist_ok=True)
        args.result_file.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
