# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SERE baseline (Wu, Cheng et al., ICLR 2026) -- vLLM entry point shim.

The implementation lives in ``baselines/sere`` at the repository root; this
module makes it importable from the installed ``vllm`` package.
"""

import pathlib
import sys


def _import_integration():
    try:
        import baselines.sere.vllm_integration as integration
    except ModuleNotFoundError as exc:
        if exc.name not in ("baselines", "baselines.sere"):
            raise
        repo_root = pathlib.Path(__file__).resolve().parents[4]
        if not (repo_root / "baselines" / "sere").is_dir():
            raise ModuleNotFoundError(
                "SERE baseline requested but baselines/sere was not found at "
                f"{repo_root}; run from the vllm-moe-routing checkout"
            ) from exc
        sys.path.insert(0, str(repo_root))
        import baselines.sere.vllm_integration as integration
    return integration


_integration = _import_integration()

SEREConfig = _integration.SEREConfig
SERERouter = _integration.SERERouter
parse_sere_config = _integration.parse_sere_config
get_sere_stats = _integration.get_sere_stats

__all__ = ["SEREConfig", "SERERouter", "parse_sere_config", "get_sere_stats"]
