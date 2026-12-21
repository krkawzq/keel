# SPDX-License-Identifier: Apache-2.0
"""Explicit registry for Keel model engine implementations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vllm.keel.runtime.engine_base import KeelModelEngine
from vllm.keel.runtime.extensions import StepExtension

EngineFactory = Callable[..., KeelModelEngine]


@dataclass(frozen=True, slots=True)
class RuntimePolicy:
    owns_tp: bool = False
    headless_member: Callable[[dict], bool] | None = None
    run_member: Callable[..., None] | None = None
    trace_rank_zero: bool = False
    worker_gc: Callable[[], bool] | None = None

    def uses_worker_gc(self, kwargs: dict) -> bool:
        return bool(
            self.worker_gc
            and kwargs.get("freeze_static_heap")
            and not kwargs.get("dry_run")
            and self.worker_gc()
        )


@dataclass(frozen=True, slots=True)
class EngineDescriptor:
    engine_factory: EngineFactory
    runtime: RuntimePolicy = RuntimePolicy()
    step_extensions: tuple[StepExtension, ...] = ()


_REGISTRY: dict[str, EngineDescriptor] = {}
_BUILTINS_LOADED = False


def _create_deepseek_v41(**kwargs: Any) -> KeelModelEngine:
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine

    return DeepSeekV41KeelEngine.from_kwargs(**kwargs)


def _ensure_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    from vllm.keel.models.deepseek_v41_policy import ENGRAM, worker_gc_enabled
    from vllm.keel.models.dummy import DummyModelEngine
    from vllm.keel.runtime.vllm_request_adapter import VllmRequestAdapter

    _REGISTRY.update(
        dummy=EngineDescriptor(DummyModelEngine.from_kwargs),
        native_vllm=EngineDescriptor(
            VllmRequestAdapter.from_kwargs,
            RuntimePolicy(
                owns_tp=True,
                headless_member=VllmRequestAdapter.is_headless_member,
                run_member=VllmRequestAdapter.run_member,
            ),
        ),
        deepseek_v41=EngineDescriptor(
            _create_deepseek_v41,
            RuntimePolicy(trace_rank_zero=True, worker_gc=worker_gc_enabled),
            (ENGRAM,),
        ),
    )
    _BUILTINS_LOADED = True


def register_engine(
    name: str, factory: EngineFactory | EngineDescriptor, overwrite: bool = False
) -> None:
    """Register a factory with default policies or an explicit descriptor."""
    _ensure_builtins()
    if not name:
        raise ValueError("engine name must be non-empty")
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"Keel engine {name!r} is already registered")
    _REGISTRY[name] = (
        factory if isinstance(factory, EngineDescriptor) else EngineDescriptor(factory)
    )


def find_engine(name: str) -> EngineDescriptor | None:
    """Remote workers can register engines absent from the coordinator."""
    _ensure_builtins()
    return _REGISTRY.get(name)


def engine_descriptor(name: str) -> EngineDescriptor:
    desc = find_engine(name)
    if desc is None:
        known = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown Keel engine {name!r} (registered: {known})")
    return desc


def create_engine(name: str, **kwargs: Any) -> KeelModelEngine:
    """Instantiate a registered engine with its local extension contracts."""
    desc = engine_descriptor(name)
    engine = desc.engine_factory(**kwargs)
    if desc.step_extensions:
        engine.step_extensions = desc.step_extensions
    return engine


def list_engines() -> list[str]:
    """Return sorted names of all registered Keel model engines."""
    _ensure_builtins()
    return sorted(_REGISTRY)
