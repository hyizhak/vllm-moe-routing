# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.platforms.cuda import CudaPlatformBase


def _config(cudagraph_mode: CUDAGraphMode):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="auto",
            all2all_backend="deepep_high_throughput",
            data_parallel_size=2,
        ),
        model_config=None,
        cache_config=None,
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=cudagraph_mode,
        ),
    )


@pytest.mark.parametrize(
    "requested_mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_deepep_high_throughput_disables_cudagraphs(requested_mode):
    config = _config(requested_mode)

    CudaPlatformBase.check_and_update_config(config)

    compilation_config = config.compilation_config
    assert compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert compilation_config.splitting_ops is None


def test_deepep_high_throughput_respects_explicit_no_cudagraphs():
    config = _config(CUDAGraphMode.NONE)

    CudaPlatformBase.check_and_update_config(config)

    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
    assert config.compilation_config.splitting_ops is None
