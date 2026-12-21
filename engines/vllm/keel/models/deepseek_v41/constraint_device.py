# SPDX-License-Identifier: Apache-2.0
"""Bind shared constraint batches to the selected CUDA DSO and mirror ring."""

import ctypes
from functools import cache
from pathlib import Path

import torch

from vllm.keel.runtime import constraint_device as device_plans
from vllm.keel.runtime.constraint_device import (
    _Tables as _Tables,
    preview_bans as preview_bans,
)

from . import ops
from .workspace import copy_host_mirror


@cache
def _native_dso():
    if not torch.cuda.is_available() or not ops.has_native_ops():
        return None
    # Reopen only the DSO selected by ops. Loading another build in this
    # process could double-register its torch.library operators.
    for path in Path(__file__).resolve().parent.glob("_C*.so"):
        if str(path.resolve()) not in torch.ops.loaded_libraries:
            continue
        return ctypes.CDLL(str(path))
    return None


# Resolve the selected library only when a caller probes a kernel.
def _native_rollout():
    return device_plans._native_rollout(_native_dso())


def _native_advance_verify():
    return device_plans._native_advance_verify(_native_dso())


def _native_gather_draft():
    return device_plans._native_gather_draft(_native_dso())


class DevicePlanBatch(device_plans.DevicePlanBatch):
    def __init__(self, capacity: int, device: torch.device, *, hints: bool = False):
        super().__init__(
            capacity,
            device,
            hints=hints,
            native_dso=_native_dso() if device.type == "cuda" else None,
            copy_host_mirror=copy_host_mirror,
        )
