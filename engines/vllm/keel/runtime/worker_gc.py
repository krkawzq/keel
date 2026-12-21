# SPDX-License-Identifier: Apache-2.0
"""Cyclic GC policy for an interpreter owned by one inference worker."""

import gc
import logging
import time

from .env import env_bool

logger = logging.getLogger(__name__)
FULL_INTERVAL_S = 30.0
BUSY_CEILING_S = 300.0
YOUNG_HIGH_WATER = 250_000
MINOR_PASSES = 10


def idle_gc_enabled(default: str = "1") -> bool:
    return env_bool("KEEL_WORKER_GC_IDLE", default or "1")


class WorkerGC:
    """Control collections after static objects have been frozen."""

    def __init__(self) -> None:
        self._last_full = time.monotonic()
        self._full_interval = FULL_INTERVAL_S
        self._was_enabled = gc.isenabled()
        gc.disable()

    def full_overdue(self) -> bool:
        """Allow a full pass alongside CPU-only compiler jobs after one grace interval."""
        return time.monotonic() - self._last_full >= 2 * FULL_INTERVAL_S

    def busy_due(self) -> bool:
        """Check net tracked allocations without scanning the heap or blocking."""
        young, middle, _ = gc.get_count()
        return (
            young >= YOUNG_HIGH_WATER or middle >= 60
            or time.monotonic() - self._last_full >= BUSY_CEILING_S
        )

    def generation_due(self, *, pressure_only: bool) -> int | None:
        young, middle, _ = gc.get_count()
        if (
            young >= YOUNG_HIGH_WATER or middle >= 60
            or time.monotonic() - self._last_full >= self._full_interval
        ):
            return 2
        # Reclaim short-lived cycles that survived a minor collection without
        # scanning the long-lived heap during an inter-request gap.
        if not pressure_only and middle >= MINOR_PASSES:
            return 1
        return 0 if not pressure_only and young >= 700 else None

    def collect_idle(self, *, pressure_only: bool) -> None:
        generation = self.generation_due(pressure_only=pressure_only)
        if generation is None:
            return
        start = time.monotonic()
        freed = gc.collect(generation)
        if generation == 2:
            self._last_full = time.monotonic()
            # An empty scan can wait until the compiler grace deadline. Net
            # allocation pressure and the busy ceiling always take precedence.
            self._full_interval = FULL_INTERVAL_S if freed else 2 * FULL_INTERVAL_S
        elapsed_ms = (time.monotonic() - start) * 1000
        if elapsed_ms > 5:
            logger.warning(
                "Slow idle GC generation=%d freed=%d duration_ms=%.2f",
                generation, freed, elapsed_ms,
            )

    def restore(self) -> None:
        if self._was_enabled:
            gc.enable()
        else:
            gc.disable()
