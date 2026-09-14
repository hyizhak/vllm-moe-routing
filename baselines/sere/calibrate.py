"""Compute SERE expert-similarity matrices on a HuggingFace MoE model.

Algorithm 1 of the paper: run calibration sequences through the frozen model
with its normal routing, and at every MoE layer push *all* tokens through
*every* expert, accumulating pairwise similarities of the expert outputs.
Defaults follow the paper's final setting: Frobenius similarity on 400
FineWeb-Edu sequences of 128 tokens.

    python -m baselines.sere.calibrate \
        --config baselines/ada_k/configs/mixtral_8x7b.yaml \
        --out baselines/sere/runs/mixtral_8x7b/fineweb_frobenius

The ``--config`` file is the same model YAML the Ada-K trainer uses (only its
``model`` section is read: name, dtype, device_map, decompression).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Any

import torch

from baselines.ada_k.hf.adapters import find_moe_blocks
from baselines.ada_k.train import load_config
from baselines.sere.similarity import (
    SIMILARITY_METHODS,
    SimilarityAccumulator,
    save_similarity,
)

logger = logging.getLogger("sere.calibrate")

DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_DATASET_CONFIG = "sample-10BT"


def load_calibration_sequences(
    tokenizer,
    num_sequences: int,
    seq_len: int,
    dataset: str = DEFAULT_DATASET,
    dataset_config: str | None = DEFAULT_DATASET_CONFIG,
    text_column: str = "text",
    data_file: str | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """``[num_sequences, seq_len]`` token ids: the first ``seq_len`` tokens of
    texts that are at least that long (the paper's N x Length sampling)."""
    if data_file:
        if data_file.endswith(".parquet"):
            import pandas as pd

            texts = pd.read_parquet(data_file)[text_column].tolist()
        elif data_file.endswith(".jsonl"):
            with open(data_file, encoding="utf-8") as f:
                texts = [json.loads(line)[text_column] for line in f if line.strip()]
        else:
            with open(data_file, encoding="utf-8") as f:
                texts = [line.strip() for line in f if line.strip()]
        iterator = iter(texts)
    else:
        from datasets import load_dataset

        kwargs: dict[str, Any] = {"split": "train", "streaming": True}
        if dataset_config:
            kwargs["name"] = dataset_config
        stream = load_dataset(dataset, **kwargs).shuffle(seed=seed, buffer_size=10_000)
        iterator = (row[text_column] for row in stream)

    rows: list[list[int]] = []
    scanned = 0
    for text in iterator:
        scanned += 1
        ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        if len(ids) >= seq_len:
            rows.append(ids[:seq_len])
        if len(rows) >= num_sequences:
            break
    if len(rows) < num_sequences:
        logger.warning(
            "only %d of %d requested sequences found", len(rows), num_sequences
        )
    logger.info(
        "calibration set: %d sequences x %d tokens (scanned %d texts)",
        len(rows),
        seq_len,
        scanned,
    )
    return torch.tensor(rows, dtype=torch.long)


class _ExpertOutputCollector:
    """Forward pre-hook on an MoE block: evaluates every expert on the block
    input and feeds the accumulator. The block's own routed forward proceeds
    untouched, so later layers see standard-routing inputs."""

    def __init__(
        self, spec, accumulator: SimilarityAccumulator, expert_chunk: int
    ) -> None:
        self.spec = spec
        self.accumulator = accumulator
        self.expert_chunk = expert_chunk

    @torch.no_grad()
    def __call__(self, module, args) -> None:
        hidden = args[0].reshape(-1, self.spec.hidden_size)
        outputs = []
        for expert in self.spec.experts:
            outputs.append(expert(hidden).to(torch.float32))
        self.accumulator.update(torch.stack(outputs))


def calibrate(
    model,
    token_ids: torch.Tensor,
    method: str = "frobenius",
    micro_batch: int = 16,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    blocks = find_moe_blocks(model)
    accumulators: dict[int, SimilarityAccumulator] = {}
    handles = []
    for _name, module, spec in blocks:
        acc = SimilarityAccumulator(spec.num_experts, method)
        accumulators[spec.layer_idx] = acc
        handles.append(
            module.register_forward_pre_hook(_ExpertOutputCollector(spec, acc, 8))
        )
    device = model.get_input_embeddings().weight.device
    t0 = time.time()
    try:
        for start in range(0, token_ids.shape[0], micro_batch):
            batch = token_ids[start : start + micro_batch].to(device)
            with torch.no_grad():
                model(input_ids=batch, use_cache=False)
            logger.info(
                "calibrated %d / %d sequences",
                min(start + micro_batch, token_ids.shape[0]),
                token_ids.shape[0],
            )
    finally:
        for h in handles:
            h.remove()
    matrices = {idx: acc.finalize().cpu() for idx, acc in accumulators.items()}
    spec0 = blocks[0][2]
    stats = {
        "seconds": round(time.time() - t0, 1),
        "avg_similarity_per_layer": {
            str(i): round(_offdiag_mean(m), 4) for i, m in sorted(matrices.items())
        },
    }
    meta = {
        "method": method,
        "num_experts": spec0.num_experts,
        "default_top_k": spec0.top_k,
        "hidden_size": spec0.hidden_size,
        "num_moe_layers": len(matrices),
        "num_sequences": int(token_ids.shape[0]),
        "seq_len": int(token_ids.shape[1]),
        "stats": stats,
    }
    return matrices, meta


def _offdiag_mean(m: torch.Tensor) -> float:
    n = m.shape[0]
    if n < 2:
        return 1.0
    return float((m.sum() - m.diagonal().sum()) / (n * (n - 1)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config", required=True, help="model YAML (model section is used)"
    )
    parser.add_argument(
        "--out", required=True, help="output directory for similarity.safetensors"
    )
    parser.add_argument("--method", default="frobenius", choices=SIMILARITY_METHODS)
    parser.add_argument("--num-sequences", type=int, default=400)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--dataset-config", default=DEFAULT_DATASET_CONFIG)
    parser.add_argument("--text-column", default="text")
    parser.add_argument(
        "--data-file",
        default=None,
        help="parquet/jsonl/txt with a text column instead of the Hub dataset",
    )
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    cfg = load_config(args.config, [])

    from transformers import AutoModelForCausalLM, AutoTokenizer

    mc = cfg.model
    kwargs: dict[str, Any] = dict(
        torch_dtype=getattr(torch, mc.dtype),
        device_map=mc.device_map,
        trust_remote_code=mc.trust_remote_code,
    )
    if mc.attn_implementation:
        kwargs["attn_implementation"] = mc.attn_implementation
    if mc.decompress_quantized:
        from transformers import CompressedTensorsConfig

        kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
    logger.info("loading %s", mc.name_or_path)
    model = (
        AutoModelForCausalLM.from_pretrained(mc.name_or_path, **kwargs)
        .eval()
        .requires_grad_(False)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        mc.name_or_path, trust_remote_code=mc.trust_remote_code
    )
    token_ids = load_calibration_sequences(
        tokenizer,
        args.num_sequences,
        args.seq_len,
        args.dataset,
        args.dataset_config,
        args.text_column,
        args.data_file,
        args.seed,
    )
    matrices, meta = calibrate(model, token_ids, args.method, args.micro_batch)
    meta.update(
        {
            "model_name_or_path": mc.name_or_path,
            "dataset": args.data_file or f"{args.dataset}:{args.dataset_config}",
            "seed": args.seed,
        }
    )
    save_similarity(args.out, matrices, meta)
    logger.info(
        "saved %d similarity matrices to %s (%.1fs)",
        len(matrices),
        args.out,
        meta["stats"]["seconds"],
    )
    print(json.dumps(meta["stats"]["avg_similarity_per_layer"]))


if __name__ == "__main__":
    main()
