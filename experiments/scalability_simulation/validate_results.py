#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate completeness and invariants of the committed scalability results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "humaneval"
AGGREGATE_MODELS = {
    "mixtral": (8, 2, 5),
    "deepseek": (64, 6, 9),
    "qwen": (128, 8, 12),
}
OVERHEAD_MODEL_SHAPES = {
    "mixtral": (8, 2),
    "deepseek": (64, 6),
    "qwen": (128, 8),
}
GPUS = {2, 4, 8, 16, 32}
METHODS = {"topk", "comm_cost", "comm_cost_post_balance"}
TOKENS = {64, 128, 256, 512}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_simulation(results: Path) -> None:
    summary = read_csv(results / "scalability_summary.csv")
    expected = {
        (model, str(gpus), method)
        for model in AGGREGATE_MODELS
        for gpus in GPUS
        for method in METHODS
    }
    actual = {(row["model"], row["gpus"], row["method"]) for row in summary}
    require(actual == expected, "Scalability summary does not contain the full matrix")
    require(len(summary) == 45, "Expected exactly 45 summary rows")
    for row in summary:
        model = row["model"]
        top_k = AGGREGATE_MODELS[model][1]
        for quantile in ("p05", "p50", "p95"):
            imbalance = float(row[f"rank_imbalance_{quantile}"])
            remote = float(row[f"remote_fraction_{quantile}"])
            fanout = float(row[f"token_fanout_{quantile}"])
            require(imbalance >= 1.0 - 1e-9, f"Invalid imbalance in {row}")
            require(0.0 <= remote <= 1.0, f"Invalid remote fraction in {row}")
            require(1.0 <= fanout <= top_k + 1e-9, f"Invalid fan-out in {row}")
            if row["method"] == "comm_cost_post_balance":
                comm_row = next(
                    candidate
                    for candidate in summary
                    if candidate["model"] == row["model"]
                    and candidate["gpus"] == row["gpus"]
                    and candidate["method"] == "comm_cost"
                )
                require(
                    imbalance <= float(comm_row[f"rank_imbalance_{quantile}"]) + 1e-9,
                    f"Post-balance increased imbalance in {row}",
                )

    samples = read_csv(results / "trace_samples.csv")
    require(len(samples) == 34_560, "Unexpected paired trace sample count")
    require(
        all(int(row["gpus"]) in GPUS for row in samples),
        "Unexpected GPU count in trace samples",
    )
    mitigation = read_csv(results / "mitigation_summary.csv")
    require(len(mitigation) == 15, "Expected one mitigation row/model/GPU")

    metadata = json.loads((results / "metadata.json").read_text(encoding="utf-8"))
    require(metadata["dataset"] == "HumanEval", "Wrong simulation dataset")
    require(set(metadata["gpu_counts"]) == GPUS, "Wrong metadata GPU counts")
    require(len(metadata["source_logs"]) == 6, "Expected six source traces")
    for source in metadata["source_logs"]:
        source_path = REPO_ROOT / source["path"]
        require(source_path.exists(), f"Missing source trace {source_path}")
        require(sha256(source_path) == source["sha256"], f"Hash drift: {source_path}")

    for model in AGGREGATE_MODELS:
        for suffix in ("png", "pdf"):
            figure = results / f"{model}_scalability.{suffix}"
            require(figure.stat().st_size > 10_000, f"Missing/empty figure {figure}")

    for stem in (
        "scalability_overview",
        "mitigation_tradeoffs",
        "routing_overhead",
    ):
        for suffix in ("png", "pdf"):
            figure = results / "figures" / f"{stem}.{suffix}"
            require(figure.stat().st_size > 10_000, f"Missing/empty figure {figure}")


def validate_overhead(results: Path) -> None:
    overhead = results / "overhead"
    metadata = json.loads((overhead / "metadata.json").read_text(encoding="utf-8"))
    declared_settings = {
        setting["model"]: (
            int(setting["experts"]),
            int(setting["top_k"]),
            int(setting["max_candidates"]),
            int(setting["m_choices"]),
        )
        for setting in metadata.get("model_settings", [])
    }
    e2e = json.loads((overhead / "e2e_correctness.json").read_text(encoding="utf-8"))
    require(e2e.get("e2e_pass") is True, "Production-op E2E check did not pass")
    components = read_csv(overhead / "overhead_components.csv")
    scale = read_csv(overhead / "overhead_scale.csv")
    require(len(components) == 12, "Expected 12 measured model/token shapes")
    require(len(scale) == 15, "Expected 15 launch-scale rows")
    require(
        {(row["model"], int(row["tokens"])) for row in components}
        == {(model, tokens) for model in OVERHEAD_MODEL_SHAPES for tokens in TOKENS},
        "Overhead component matrix is incomplete",
    )
    require(
        {(row["model"], int(row["gpus"])) for row in scale}
        == {(model, gpus) for model in OVERHEAD_MODEL_SHAPES for gpus in GPUS},
        "Overhead launch-scale matrix is incomplete",
    )

    raw = overhead / "raw"
    require(len(list(raw.glob("*_routing.json"))) == 12, "Expected 12 routing JSONs")
    require(
        len(list(raw.glob("*_post_balance.json"))) == 12,
        "Expected 12 post-balance JSONs",
    )
    for model, (experts, top_k) in OVERHEAD_MODEL_SHAPES.items():
        first_route = json.loads(
            (raw / f"{model}_{min(TOKENS)}_routing.json").read_text(encoding="utf-8")
        )
        first_config = first_route["config"]
        recorded_setting = (
            int(first_config["num_experts"]),
            int(first_config["top_k"]),
            int(first_config["max_candidates"]),
            int(first_config["m_choices"][0]),
        )
        if model in declared_settings:
            require(
                declared_settings[model] == recorded_setting,
                f"Overhead metadata/raw C/M mismatch for {model}",
            )
        require(
            recorded_setting[:2] == (experts, top_k),
            f"Overhead model shape mismatch for {model}",
        )
        max_candidates, m_choices = recorded_setting[2:]
        for tokens in TOKENS:
            route = json.loads(
                (raw / f"{model}_{tokens}_routing.json").read_text(encoding="utf-8")
            )
            config = route["config"]
            require(config["num_tokens"] == tokens, "Routing token-shape mismatch")
            require(config["num_experts"] == experts, "Routing expert mismatch")
            require(config["top_k"] == top_k, "Routing top-k mismatch")
            require(
                config["max_candidates"] == max_candidates,
                "Routing C mismatch",
            )
            require(config["m_choices"] == [m_choices], "Routing M mismatch")
            require("RTX PRO 6000" in config["device"], "Unexpected routing GPU")

            pb = json.loads(
                (raw / f"{model}_{tokens}_post_balance.json").read_text(
                    encoding="utf-8"
                )
            )
            shape = pb["shape"]
            require(shape["num_tokens"] == tokens, "PB token-shape mismatch")
            require(shape["num_experts"] == experts, "PB expert mismatch")
            require(
                shape["max_candidates"] == max_candidates,
                "PB C mismatch",
            )
            require(shape["m_choices"] == m_choices, "PB M mismatch")
            require(pb["capacity_factor"] == 1.1, "PB capacity mismatch")
            require(
                float(pb["bench"]["active_stage_net"]["p50_ms"]) > 0.0,
                "Missing active-stage timing",
            )
            if tokens == max(TOKENS):
                require(pb.get("check_ok") is True, "Largest PB shape failed checks")


def main() -> None:
    results = parse_args().results
    validate_simulation(results)
    validate_overhead(results)
    print(
        "PASS: full simulation, source hashes, figures, and overhead matrix validated"
    )


if __name__ == "__main__":
    main()
