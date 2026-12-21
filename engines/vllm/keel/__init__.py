# SPDX-License-Identifier: Apache-2.0
"""Standalone Keel engine slave package inside vLLM."""

from __future__ import annotations

from typing import Any

from vllm.keel.ipc.protocol import (
    CORE_SCHEMA_DIGEST,
    FAULT_EXT_MALFORMED,
    PROTOCOL_VERSION,
    AccessRights,
    AuxBufferAttach,
    BackingOwnership,
    CacheAuthority,
    CacheStorage,
    Coverage,
    ExecMode,
    ExecutionRole,
    FinishReason,
    InputSource,
    KvLayout,
    PartPlacement,
    PartSpec,
    RegionBacking,
    RegionBinding,
    RegionHandleKind,
    SchedulerOwner,
    StepShape,
    StructuredFailure,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "create_engine": ("vllm.keel.models.registry", "create_engine"),
    "list_engines": ("vllm.keel.models.registry", "list_engines"),
    "register_engine": ("vllm.keel.models.registry", "register_engine"),
    "EngineCoordinator": ("vllm.keel.runtime.coordinator", "EngineCoordinator"),
    "SlaveConn": ("vllm.keel.runtime.coordinator", "SlaveConn"),
    "SlaveListener": ("vllm.keel.runtime.coordinator", "SlaveListener"),
    "AttachedKvPool": ("vllm.keel.runtime.engine_base", "AttachedKvPool"),
    "KeelModelEngine": ("vllm.keel.runtime.engine_base", "KeelModelEngine"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        import importlib

        mod = importlib.import_module(target[0])
        return getattr(mod, target[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AccessRights",
    "AttachedKvPool",
    "AuxBufferAttach",
    "BackingOwnership",
    "CORE_SCHEMA_DIGEST",
    "CacheAuthority",
    "CacheStorage",
    "Coverage",
    "EngineCoordinator",
    "ExecMode",
    "ExecutionRole",
    "FAULT_EXT_MALFORMED",
    "FinishReason",
    "InputSource",
    "KeelModelEngine",
    "KvLayout",
    "PROTOCOL_VERSION",
    "PartPlacement",
    "PartSpec",
    "RegionBacking",
    "RegionBinding",
    "RegionHandleKind",
    "SchedulerOwner",
    "SlaveConn",
    "SlaveListener",
    "StepShape",
    "StructuredFailure",
    "create_engine",
    "list_engines",
    "register_engine",
]
