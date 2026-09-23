# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ada-K routing baseline (Yue et al., ICLR 2025) -- vLLM entry point.

The implementation lives in ``baselines/ada_k`` at the repository root so it
can be shared with the HuggingFace trainer. This shim makes it importable from
the installed ``vllm`` package even when the repo root is not on ``sys.path``
(the editable install only maps the ``vllm`` package).
"""

import pathlib
import sys


def _import_integration():
    try:
        import baselines.ada_k.vllm_integration as integration
    except ModuleNotFoundError as exc:
        if exc.name not in ("baselines", "baselines.ada_k"):
            raise
        repo_root = pathlib.Path(__file__).resolve().parents[4]
        if not (repo_root / "baselines" / "ada_k").is_dir():
            raise ModuleNotFoundError(
                "Ada-K baseline requested but baselines/ada_k was not found at "
                f"{repo_root}; run from the vllm-moe-routing checkout"
            ) from exc
        sys.path.insert(0, str(repo_root))
        import baselines.ada_k.vllm_integration as integration
    return integration


_integration = _import_integration()

AdaKConfig = _integration.AdaKConfig
AdaKRouter = _integration.AdaKRouter
parse_ada_k_config = _integration.parse_ada_k_config
get_ada_k_stats = _integration.get_ada_k_stats

__all__ = ["AdaKConfig", "AdaKRouter", "parse_ada_k_config", "get_ada_k_stats"]
