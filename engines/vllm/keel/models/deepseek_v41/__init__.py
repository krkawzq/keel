# SPDX-License-Identifier: Apache-2.0
"""Keel-native DeepSeek V4.1 model assembly (FP8 weights + planar B1 FP4 KV + native SM90 MLA)."""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "CudaGraphBucketRunner": ".graph_runner",
    "DeepSeekV41Config": ".config",
    "DeepSeekV41KeelEngine": ".engine",
    "MtpDraftExecutor": ".spec_mtp",
    "Sm90NativeSparseMlaBackend": ".mla_kernels",
    "SpecVerifyExecutor": ".spec_verify",
    "ops": ".ops",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(target, __name__)
    value = module if name == "ops" else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
