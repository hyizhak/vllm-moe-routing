# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capacity-Aware Inference baseline (He et al., ICLR 2026) -- vLLM shim."""

import pathlib
import sys


def _import_integration():
    try:
        import baselines.capacity_aware.vllm_integration as integration
    except ModuleNotFoundError as exc:
        if exc.name not in ("baselines", "baselines.capacity_aware"):
            raise
        repo_root = pathlib.Path(__file__).resolve().parents[4]
        if not (repo_root / "baselines" / "capacity_aware").is_dir():
            raise ModuleNotFoundError(
                "Capacity-aware baseline requested but baselines/capacity_aware was "
                f"not found at {repo_root}; run from the vllm-moe-routing checkout"
            ) from exc
        sys.path.insert(0, str(repo_root))
        import baselines.capacity_aware.vllm_integration as integration
    return integration


_integration = _import_integration()

CapacityAwareConfig = _integration.CapacityAwareConfig
CapacityAwareRouter = _integration.CapacityAwareRouter
parse_capacity_aware_config = _integration.parse_capacity_aware_config
get_capacity_aware_stats = _integration.get_capacity_aware_stats

__all__ = [
    "CapacityAwareConfig",
    "CapacityAwareRouter",
    "parse_capacity_aware_config",
    "get_capacity_aware_stats",
]
