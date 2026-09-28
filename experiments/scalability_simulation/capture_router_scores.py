#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run vanilla inference and capture every MoE router-logit launch.

HumanEval by default; --dataset gsm8k captures the other workload the
serving grids use. The trace is model-native routing only, so it is
topology-independent -- one single-GPU capture serves any EP size, which
is what lets `build_eplb_oracle_map.py` place for 8 ranks from it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
TRACE_ROOT = Path(__file__).resolve().parent / "score_traces"
# alias -> (hf id, config, split, prompt formatter attribute in dataset_utils,
#           dataset column holding the question)
DATASETS = {
    "humaneval": ("openai/openai_humaneval", None, "test",
                  "format_humaneval_prompt", "prompt"),
    "gsm8k": ("openai/gsm8k", "main", "test", "format_gsm8k_prompt", "question"),
}
MODEL_PATHS = {
    "mixtral": "neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8",
    "deepseek": "deepseek-ai/deepseek-moe-16b-chat",
    "qwen": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_PATHS, required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="humaneval")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to score_traces/<dataset>/, matching the shipped layout.",
    )
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--prompts-json", type=Path, default=None,
                        help="JSON file with {'main': [raw prompt strings]}. "
                             "Bypasses the humaneval instruct formatting so a "
                             "profiling run's exact prompt multiset (e.g. the "
                             "sha-verified ep8sim shards) can be replayed.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--ignore-eos", action="store_true",
                        help="Decode every sequence to --max-tokens, as the "
                             "profiling runs do; keeps the decode launch "
                             "width constant.")
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = MODEL_PATHS[args.model]
    hf_id, hf_config, hf_split, formatter_name, column = DATASETS[args.dataset]
    out_root = args.output_dir if args.output_dir else TRACE_ROOT / args.dataset
    out_dir = out_root / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = list(out_dir.glob("rank*-pid*.jsonl"))
    existing += list(out_dir.glob("rank*-pid*.f16"))
    existing += list(out_dir.glob("rank*-pid*.f32"))
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Capture files already exist in {out_dir}; pass --overwrite"
        )
    if args.overwrite:
        for path in existing:
            path.unlink()
    trigger = out_dir / ".capture-enabled"
    os.environ["VLLM_ROUTER_SCORE_CAPTURE_DIR"] = str(out_dir)
    os.environ["VLLM_ROUTER_SCORE_CAPTURE_TRIGGER"] = str(trigger)
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from datasets import load_dataset

    from experiments.utils import dataset_utils
    from vllm import LLM, SamplingParams

    if args.prompts_json is not None:
        prompts = json.loads(args.prompts_json.read_text(encoding="utf-8"))["main"]
    else:
        formatter = getattr(dataset_utils, formatter_name)
        dataset = (
            load_dataset(hf_id, hf_config, split=hf_split)
            if hf_config
            else load_dataset(hf_id, split=hf_split)
        )
        prompts = [
            formatter(str(row[column]))
            for row in dataset.select(range(min(args.num_prompts, len(dataset))))
        ]

    # Construct the engine before creating the trigger so profiling/dummy
    # forwards are excluded from the trace.
    engine_kwargs = dict(
        model=model_path,
        tensor_parallel_size=1,
        trust_remote_code=True,
        enforce_eager=True,
        # Off, matching the profiling engines: with a cycled prompt multiset,
        # caching would drop the duplicate prefills from the captured stream.
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    if args.max_num_seqs is not None:
        engine_kwargs["max_num_seqs"] = args.max_num_seqs
    llm = LLM(**engine_kwargs)
    trigger.touch()
    try:
        outputs = llm.generate(
            prompts,
            SamplingParams(
                temperature=0.0,
                max_tokens=args.max_tokens,
                ignore_eos=args.ignore_eos,
                seed=args.seed,
            ),
            use_tqdm=True,
        )
    finally:
        trigger.unlink(missing_ok=True)

    generated = [output.outputs[0].text for output in outputs]
    manifest = {
        "model": args.model,
        "model_path": model_path,
        "dataset": (
            str(args.prompts_json)
            if args.prompts_json is not None
            else f"{hf_id}:{hf_split}" + (f" ({hf_config})" if hf_config else "")
        ),
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "ignore_eos": args.ignore_eos,
        "max_num_seqs": args.max_num_seqs,
        "max_model_len": args.max_model_len,
        "seed": args.seed,
        "prompt_characters": sum(map(len, prompts)),
        "generated_characters": sum(map(len, generated)),
        "capture_format": "float32 binary + JSONL index",
        "capture_scope": "vanilla model-native routing, eager inference",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "outputs.json").write_text(
        json.dumps(generated, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Captured {args.model} router scores in {out_dir}")


if __name__ == "__main__":
    main()
