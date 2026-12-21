# SPDX-License-Identifier: Apache-2.0
"""In-process idle GPU utilization controller for vLLM-Keel slave engines.

Load and serving runners have disjoint lifetimes. A serving runner can
reserve its workspace before the memory offer, but only ACTIVE sessions
permit background chunks. Each rank gates its own work without step RPCs.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

try:
    from vllm.v1.worker.gpu_idle import GpuPowerIdleRunner, IdleGpuRunner
except ImportError:  # Upstream vLLM does not bundle an idle power runner.
    GpuPowerIdleRunner = None  # type: ignore[assignment]
    IdleGpuRunner = Any  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

DEFAULT_STALLED_SLOT_RESUME_DELAY_S = 0.02


def validate_idle_gpu_utilization(value: float | None) -> float | None:
    """Validate and normalize ``idle_gpu_utilization``.

    ``None`` or ``0.0`` disables keepalive and returns ``None``. Any other value
    must be a finite float in ``(0.0, 1.0]``.
    """
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
    ):
        raise ValueError(
            f"idle_gpu_utilization must be a number in [0, 1], got {value!r}"
        )
    val = float(value)
    if val == 0.0:
        return None
    return val


class KeelIdleGpuController:
    """Per-rank lifecycle and work-gating controller for Keel engines."""

    def __init__(
        self,
        *,
        device: torch.device | None,
        target_utilization: float | None,
        stalled_slot_resume_delay_s: float = DEFAULT_STALLED_SLOT_RESUME_DELAY_S,
        power_ratio_control: bool = True,
        has_active_slots: Callable[[], bool] | None = None,
        runner_factory: Callable[..., IdleGpuRunner] | None = None,
    ) -> None:
        self.device = device
        self.target_utilization = validate_idle_gpu_utilization(target_utilization)
        if (
            isinstance(stalled_slot_resume_delay_s, bool)
            or not isinstance(stalled_slot_resume_delay_s, (int, float))
            or not math.isfinite(stalled_slot_resume_delay_s)
            or stalled_slot_resume_delay_s < 0
        ):
            raise ValueError(
                "stalled_slot_resume_delay_s must be finite and non-negative"
            )
        self.stalled_slot_resume_delay_s = stalled_slot_resume_delay_s
        self._has_active_slots = has_active_slots
        self._lock = threading.RLock()
        self._load_depth = 0
        self._armed = False
        self.power_ratio_control = bool(power_ratio_control)
        self._runner_factory = runner_factory or GpuPowerIdleRunner
        self._load_runner: IdleGpuRunner | None = None
        self._serving_runner: IdleGpuRunner | None = None
        self._active = False
        self._failed = False
        self._work_depth = 0

    @property
    def enabled(self) -> bool:
        return (
            self.target_utilization is not None
            and self.device is not None
            and self.device.type == "cuda"
            and self._runner_factory is not None
        )

    @property
    def is_active(self) -> bool:
        with self._lock:
            runner = self._serving_runner
            return self._active and runner is not None and runner.is_running

    @property
    def serving_runner(self) -> IdleGpuRunner | None:
        with self._lock:
            return self._serving_runner

    def _build_runner(self) -> IdleGpuRunner:
        assert self.device is not None and self.target_utilization is not None
        return self._runner_factory(
            device=self.device,
            target_utilization=self.target_utilization,
            power_ratio_control=self.power_ratio_control,
        )

    def _start(self, *, loading: bool) -> IdleGpuRunner | None:
        runner = None
        try:
            runner = self._build_runner()
            runner.start()
            if loading:
                runner.resume()
            return runner
        except BaseException as exc:
            if runner is not None:
                runner.stop()
            if not isinstance(exc, Exception):
                raise
            logger.exception("Failed to initialize GPU keepalive on %s", self.device)
            return None

    def start_load(self) -> None:
        with self._lock:
            if (
                self.enabled
                and self._load_runner is None
                and self._serving_runner is None
                and not self._active
                and not self._work_depth
            ):
                self._load_runner = self._start(loading=True)

    def stop_load(self) -> None:
        with self._lock:
            runner = self._load_runner
            if runner is not None:
                runner.stop()
                self._load_runner = None
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    logger.exception("Failed to release the loading cache")

    @contextmanager
    def load_scope(self) -> Iterator[None]:
        with self._lock:
            if not self._load_depth:
                self.start_load()
            self._load_depth += 1
        try:
            yield
        except BaseException:
            self.deactivate()
            raise
        finally:
            with self._lock:
                self._load_depth -= 1
                if not self._load_depth:
                    self.stop_load()
                    if self._active and not self._work_depth:
                        self._resume(self._has_active_slots)

    def reserve(self) -> None:
        """Calibrate once so the offer includes the actual serving allocation."""
        with self._lock:
            if not self.enabled or self._failed or self._work_depth or self._load_depth:
                return
            self.stop_load()
            if self._serving_runner is None:
                self._serving_runner = self._start(loading=False)
                self._failed = self._serving_runner is None

    def _resume(self, slots: Callable[[], bool] | None) -> None:
        if self._armed or self._load_depth:
            return
        if self._serving_runner is None:
            self.reserve()
            if self._failed:
                self._active = False
                return
        runner = self._serving_runner
        assert runner is not None
        try:
            if not runner.is_running:
                raise RuntimeError("GPU idle worker exited")
            delay = self.stalled_slot_resume_delay_s if slots and slots() else 0.0
            runner.resume(delay_s=delay)
            self._armed = True
        except Exception:
            logger.exception("Disabling GPU keepalive on %s", self.device)
            self._failed = True
            self.deactivate()

    def activate(self) -> None:
        with self._lock:
            if not self.enabled or self._failed or self._active:
                return
            self._active = True
            if not self._work_depth:
                self._resume(self._has_active_slots)

    def deactivate(self) -> None:
        with self._lock:
            self._active = self._armed = False
            self.stop_load()
            if self._serving_runner is not None:
                self._serving_runner.stop()
                self._serving_runner = None

    def __enter__(self) -> None:
        with self._lock:
            if self._armed:
                assert self._serving_runner is not None
                self._serving_runner.pause()
                self._armed = False
            self._work_depth += 1

    def _leave(self, slots: Callable[[], bool] | None, failed: bool) -> None:
        with self._lock:
            self._work_depth -= 1
            if failed:
                # A failed pipeline can leave transfers on side streams.
                self.deactivate()
            elif not self._work_depth and self._active:
                self._resume(slots)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._leave(self._has_active_slots, exc_type is not None)

    @contextmanager
    def work_scope(
        self, has_active_slots: Callable[[], bool] | None = None
    ) -> Iterator[None]:
        self.__enter__()
        try:
            yield
        except BaseException:
            self._leave(None, True)
            raise
        else:
            self._leave(has_active_slots or self._has_active_slots, False)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            runner = self._serving_runner
            running = runner is not None and runner.is_running
            ratio = runner.last_power_ratio if runner is not None else None
            return {
                "enabled": self.enabled,
                "target_utilization": self.target_utilization,
                "active": self._active and running,
                "failed": self._failed or (runner is not None and not running),
                "running": running,
                "effective_duty": round(runner.effective_duty, 4) if runner else None,
                "last_power_ratio": round(ratio, 4) if ratio is not None else None,
                "step_count": runner.step_count if runner else 0,
            }
