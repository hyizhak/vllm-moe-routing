# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)


class _MoEModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.init_calls = 0

    def maybe_init_modular_kernel(self):
        self.init_calls += 1


class LaserMoE(_MoEModule):
    pass


class _PlainModule(torch.nn.Module):
    pass


def _make_communicator(*, is_ep_communicator: bool = True):
    communicator = object.__new__(DeviceCommunicatorBase)
    communicator.is_ep_communicator = is_ep_communicator
    return communicator


def test_prepare_communication_buffer_uses_moe_capability_not_class_name():
    moe_module = LaserMoE()
    model = torch.nn.Sequential(_PlainModule(), moe_module)

    assert moe_module.__class__.__name__ not in {"FusedMoE", "SharedFusedMoE"}

    _make_communicator().prepare_communication_buffer_for_model(model)

    assert moe_module.init_calls == 1


def test_prepare_communication_buffer_noops_for_non_ep_communicator():
    moe_module = LaserMoE()

    communicator = _make_communicator(is_ep_communicator=False)
    communicator.prepare_communication_buffer_for_model(moe_module)

    assert moe_module.init_calls == 0
