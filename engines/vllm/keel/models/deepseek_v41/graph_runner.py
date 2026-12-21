# SPDX-License-Identifier: Apache-2.0
"""Bucketed CUDA graph capture, replay and static buffer ownership."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import torch

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.diagnostics import (
    attach_graph_diag_context,
    emit_failure_diagnostic,
    sample_cuda_memory_safe,
)
from vllm.keel.runtime.tracing import current_step_trace
from vllm.keel.runtime.vmm_offload import (
    CaptureCleanupError,
    GraphReloadOomError,
    OffloadableCudaGraph,
    RoleVmmManager,
)

from . import ops
from .config import strict_no_runtime_cg_enabled as _strict_no_runtime_cg_enabled
from .contract import FUSED_SPEC_FAST_MAX_BATCH
from .graph_variants import _fast_precapture_enabled, _parse_precapture_variant_dims
from .kernel_types import StepBucket
from .sampling import _decode_capture_aux
from .spec_verify import _VerifyFilterAuxBuffers
from .step_context import StaticGraphStepBuffers
from .workspace import DeepSeekV41Workspace

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class GraphCounters:
    """Cumulative events, independent of cache eviction and counter resets."""

    startup_capture_count: int = 0
    runtime_capture_count: int = 0
    capture_miss_count: int = 0
    eager_fallback_count: int = 0
    graph_replay_count: int = 0
    graph_reload_count: int = 0


class GraphVmmManager(RoleVmmManager):
    """Observe ViT capture at the shared graph boundary, including lazy capture."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.vision_counters = GraphCounters()
        self._warming_vision = False

    @contextlib.contextmanager
    def vision_warmup(self):
        previous = self._warming_vision
        self._warming_vision = True
        try:
            yield
        finally:
            self._warming_vision = previous

    def capture(self, graph, *, tag, pool, stream):
        scope = super().capture(graph, tag=tag, pool=pool, stream=stream)
        if tag == "vision_graph":
            return self._vision_capture(scope)
        return scope

    @contextlib.contextmanager
    def _vision_capture(self, scope):
        # ViT enters capture only on a cache miss. Failed captures also miss.
        stats = self.vision_counters
        stats.capture_miss_count += 1
        with scope as value:
            yield value
        if self._warming_vision:
            stats.startup_capture_count += 1
        else:
            stats.runtime_capture_count += 1


def _graph_family(mode: ExecMode, variant: Any) -> str:
    if mode == ExecMode.SPEC_DRAFT:
        return "draft"
    if mode == ExecMode.SPEC_VERIFY:
        return "verify"
    if isinstance(variant, tuple) and variant and variant[0] == "fused_spec":
        return "fused_spec"
    return "decode"


def graph_family_stats(
    runner: CudaGraphBucketRunner,
    stage: Any,
    vision: Any,
    fused_fallbacks: int,
) -> dict[str, Any]:
    """Snapshot counters without waking offloaded components or allocating buffers."""
    stats: dict[str, Any] = runner.graph_stats()
    # A split round can replay both Draft and Verify without any eager step.
    stats["fused_spec"]["split_fallback_count"] = fused_fallbacks
    stats["stage2_prefill"] = (
        stage.graph_stats() if stage is not None
        else {**asdict(GraphCounters()), "cached_graph_count": 0}
    )
    vmm = runner.vmm
    tracked = isinstance(vmm, GraphVmmManager)
    vit: dict[str, int | None] = asdict(
        vmm.vision_counters if tracked else GraphCounters()
    )
    if vision is not None:
        # Injected managers may not expose capture events. Cache size cannot
        # distinguish reuse, recapture after invalidation, or failed attempts.
        if not tracked:
            vit["startup_capture_count"] = None
            vit["runtime_capture_count"] = None
            vit["capture_miss_count"] = None
        vit["graph_replay_count"] = vision.graph_replays
        vit["eager_fallback_count"] = vision.eager_fallbacks
        if vmm.enabled:
            vit["graph_reload_count"] = getattr(vision, "graph_reload_count", None)
    vit["cached_graph_count"] = (
        len(vision.captured_graph_buckets()) if vision is not None else 0
    )
    stats["vision"] = vit
    return stats


class CudaGraphBucketRunner:
    """Manages CUDA Graph captures and static buffers keyed by ``(ExecMode, bucket_rows, variant)``."""

    def __init__(
        self, device: torch.device, *, rank: int = 0, tp_size: int = 1,
        vmm: RoleVmmManager | None = None,
    ) -> None:
        self.device = device
        self.vmm = vmm or RoleVmmManager(enabled=False)
        self.resident = True
        self.rank = rank
        self.tp_size = tp_size
        self.decode_filter_aux: dict[Any, _VerifyFilterAuxBuffers] = {}
        self._graphs: dict[tuple[ExecMode, int, Any], torch.cuda.CUDAGraph] = {}
        self._rec272_fences: dict[torch.cuda.CUDAGraph, list[Any]] = {}
        self._static_buffers: dict[tuple[ExecMode, int, Any], StaticGraphStepBuffers] = {}
        self._failed_keys: set[tuple[ExecMode, int, Any]] = set()
        self._registered_buckets: list[tuple[ExecMode, int]] = []
        self._buckets_by_mode: dict[ExecMode, list[int]] = {}
        self._graph_pool: Any = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._aux_streams: list[torch.cuda.Stream] = []
        self._last_launched_keys: dict[str, tuple[ExecMode, int, Any]] = {}
        self._precapturing: bool = False
        self._precapture_warmed_regimes: set[tuple[Any, ...]] = set()
        self.precapture_cg_captures: int = 0
        self.precapture_warmup_runs: int = 0
        self.precapture_warmup_s: float = 0.0
        self.precapture_capture_s: float = 0.0
        self._counters = {
            name: GraphCounters() for name in ("decode", "draft", "verify", "fused_spec")
        }
        self._graph_counters: dict[tuple[ExecMode, int, Any], GraphCounters] = {}
        self.capture_count = 0
        self._eager_before_reset = 0
        self.eager_decode_fallbacks: int = 0
        self.eager_fallback_events: list[dict[str, Any]] = []
        self.replay_count: int = 0
        self._pending_dependent_draft: tuple[DeepSeekV41Workspace, int, int] | None = None
        self._dependent_block_arange: dict[int, torch.Tensor] = {}
        self._gbmask_cache_len: int = -1
        self._has_verify_gbmask: bool = False
        self._verify_widths_cache_len: int = -1
        self._verify_widths: dict[tuple[int, bool, int], int] = {}
        self._rec272_cache_len: int = -1
        self._has_verify_rec272: bool = False
        self._fused_buckets_cache_len: int = -1
        self._fused_spec_buckets: tuple[int, ...] = ()
        self._verify_plan_cache_key: tuple[int, int] = (-1, -1)
        self._verify_plan_bufs_by_bucket: dict[
            int, list[tuple[int, bool, StaticGraphStepBuffers | None]]
        ] = {}
        self._fused_engram_buffers: dict[
            tuple[ExecMode, int, Any],
            tuple[StaticGraphStepBuffers, StaticGraphStepBuffers],
        ] = {}

    @contextlib.contextmanager
    def precapture_scope(self) -> Iterator[None]:
        prev = self._precapturing
        self._precapturing = True
        self._precapture_warmed_regimes.clear()
        self.precapture_warmup_runs = 0
        self.precapture_warmup_s = 0.0
        self.precapture_capture_s = 0.0
        token = _decode_capture_aux.set(self.decode_filter_aux)
        try:
            yield
        finally:
            _decode_capture_aux.reset(token)
            self._precapturing = prev
            self._precapture_warmed_regimes.clear()

    @staticmethod
    def strict_no_runtime_cg_enabled() -> bool:
        return _strict_no_runtime_cg_enabled()

    @property
    def runtime_cg_capture_keys(self) -> list[tuple[ExecMode, int, Any]]:
        # Decode-family capture is only legal within precapture_scope.
        return []

    @property
    def runtime_cg_captures(self) -> int:
        """Only covers this startup-only runner. See graph_families for ViT and prefill."""
        return len(self.runtime_cg_capture_keys)

    def graph_stats(self) -> dict[str, dict[str, int]]:
        stats = {
            family: {**asdict(counts), "cached_graph_count": 0}
            for family, counts in self._counters.items()
        }
        for mode, _, variant in self._graphs:
            stats[_graph_family(mode, variant)]["cached_graph_count"] += 1
        return stats

    def reset_runtime_counters(self) -> None:
        self._eager_before_reset += self.eager_decode_fallbacks
        self.eager_decode_fallbacks = 0
        self.eager_fallback_events.clear()
        self.replay_count = 0

    def record_eager_fallback(
        self, mode: ExecMode, num_reqs: int, reason: str
    ) -> None:
        self.eager_decode_fallbacks += 1
        if len(self.eager_fallback_events) < 64:
            self.eager_fallback_events.append(
                {"mode": mode.to_json(), "num_reqs": int(num_reqs), "reason": reason}
            )
        # Only log aggregate dispatch metadata, with bounded noise on frequent misses.
        count = self.eager_decode_fallbacks
        if not self._precapturing and (count <= 8 or count & (count - 1) == 0):
            logger.warning(
                "engine.eager_fallback mode=%s batch=%d reason=%s count=%d",
                mode.to_json(), num_reqs, reason, count,
            )
        if not self._precapturing and self.strict_no_runtime_cg_enabled():
            raise RuntimeError(
                f"KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG: eager fallback in mode={mode.to_json()} "
                f"B={num_reqs} ({reason})"
            )

        self._counters[_graph_family(mode, None)].eager_fallback_count += 1

    def register_buckets(self, buckets: list[StepBucket]) -> None:
        self._registered_buckets.clear()
        self._buckets_by_mode.clear()
        for bucket in buckets:
            mode = ExecMode(bucket.mode)
            rows_sorted = sorted({int(r) for r in bucket.rows if int(r) > 0})
            self._buckets_by_mode[mode] = rows_sorted
            for r in rows_sorted:
                self._registered_buckets.append((mode, r))

    def select_bucket(self, mode: ExecMode, num_reqs: int) -> int | None:
        """Return the smallest registered bucket size ``>= num_reqs`` for ``mode``."""
        if num_reqs <= 0:
            return None
        rows = self._buckets_by_mode.get(mode, ())
        i = bisect_left(rows, num_reqs)
        return rows[i] if i < len(rows) else None

    def reachable_buckets(self, mode: ExecMode, limit: int) -> Iterator[int | None]:
        """Yield each distinct answer to select_bucket for 1..limit once."""
        if limit <= 0:
            return
        for rows in self._buckets_by_mode.get(mode, ()):
            yield rows
            if rows >= limit:
                return
        # A reachable size above the last bucket has no captured graph.
        yield None

    def select_fused_spec_bucket(self, num_reqs: int) -> int | None:
        """Return the smallest precaptured fused-spec bucket ``>= num_reqs`` in ``(1, 2, 4, 8)``."""
        if num_reqs <= 0 or num_reqs > FUSED_SPEC_FAST_MAX_BATCH:
            return None
        if self._precapturing:
            for b in (1, 2, 4, 8):
                if b >= num_reqs:
                    return b
            return None
        n = len(self._graphs)
        if n != self._fused_buckets_cache_len:
            self._fused_spec_buckets = tuple(
                sorted(
                    {
                        b
                        for (m, b, v) in self._graphs
                        if m == ExecMode.DECODE
                        and isinstance(v, tuple)
                        and v
                        and v[0] == "fused_spec"
                    }
                )
            )
            self._fused_buckets_cache_len = n
        for b in self._fused_spec_buckets:
            if b >= num_reqs:
                return b
        return None

    def find_captured_draft_width(
        self,
        bucket_rows: int,
        any_stochastic: bool,
        min_width: int,
        max_width: int,
        *,
        banned_cap: int = 0,
        trim_lm: bool = True,
    ) -> int | None:
        """Return the smallest precaptured ``SPEC_DRAFT`` active_steps ``>= min_width``."""
        b = int(bucket_rows)
        for w in range(max(1, int(min_width)), max(1, int(max_width)) + 1):
            eff_trim = trim_lm and (w < ops.DRAFT_BLOCK_SIZE)
            variant: tuple[Any, ...] = (
                (bool(any_stochastic), w, eff_trim, int(banned_cap))
                if banned_cap > 0
                else (bool(any_stochastic), w, eff_trim)
            )
            if (ExecMode.SPEC_DRAFT, b, variant) in self._graphs:
                return w
        return None

    def is_failed(self, mode: ExecMode, bucket_rows: int, variant: Any = 0) -> bool:
        return (mode, int(bucket_rows), variant) in self._failed_keys

    def add_aux_stream(self, stream: Any) -> None:
        """Register one auxiliary CUDA stream for warmup/capture failure draining."""
        if stream is None:
            return
        for existing in self._aux_streams:
            if existing is stream:
                return
        self._aux_streams.append(stream)

    def register_aux_streams(self, streams: Any) -> None:
        """Track auxiliary CUDA streams that warmup/capture bodies may launch onto."""
        for stream in streams or ():
            self.add_aux_stream(stream)

    def _lru_key_for(
        self, mode: ExecMode, bucket_rows: int, variant: Any
    ) -> tuple[Any, ...]:
        return ("decode_runner", int(mode), int(bucket_rows), variant)

    def active_paired_keys(
        self, mode: ExecMode
    ) -> tuple[tuple[ExecMode, int, Any], ...]:
        """Return recently launched keys that must not be evicted by ``mode``."""
        families: tuple[str, ...]
        if mode == ExecMode.SPEC_VERIFY:
            families = ("draft", "verify")
        elif mode == ExecMode.SPEC_DRAFT:
            families = ("verify", "draft")
        else:
            families = ("decode", "fused_spec")
        keys = [
            self._last_launched_keys[fam]
            for fam in families
            if fam in self._last_launched_keys
        ]
        return tuple(keys)

    def _drain_capture_streams(
        self, cur_stream: torch.cuda.Stream, cap_stream: torch.cuda.Stream
    ) -> None:
        """Order and drain capture and auxiliary streams back onto ``cur_stream``."""
        cur_stream.wait_stream(cap_stream)
        for aux in self._aux_streams:
            cur_stream.wait_stream(aux)
        cap_stream.synchronize()
        for aux in self._aux_streams:
            aux.synchronize()

    def _graph_diag_context(
        self,
        mode: ExecMode,
        bucket_rows: int,
        variant: Any,
        graph: Any,
        *,
        was_offloaded: bool,
    ) -> dict[str, Any]:
        try:
            mem = sample_cuda_memory_safe(self.device)
            captured = len(self._graphs)
            instantiated = sum(
                1
                for g in self._graphs.values()
                if not getattr(g, "is_offloaded", False)
            )
            vmm_tags = None
            if hasattr(self.vmm, "tag_stats"):
                try:
                    vmm_tags = self.vmm.tag_stats()
                except BaseException:
                    vmm_tags = None
            return {
                "rank": self.rank,
                "tp_size": self.tp_size,
                "mode": mode.to_json() if hasattr(mode, "to_json") else str(mode),
                "bucket_rows": int(bucket_rows),
                "graph_family": _graph_family(mode, variant),
                "was_offloaded": bool(was_offloaded),
                "exec_resident": not bool(getattr(graph, "is_offloaded", False))
                if graph is not None
                else False,
                "free_bytes": mem.get("free_bytes"),
                "total_bytes": mem.get("total_bytes"),
                "torch_allocated_bytes": mem.get("torch_allocated_bytes"),
                "torch_reserved_bytes": mem.get("torch_reserved_bytes"),
                "vmm_tag_stats": vmm_tags,
                "captured_graphs": captured,
                "instantiated_graphs": instantiated,
                "device": self.device,
            }
        except BaseException:
            return {
                "rank": getattr(self, "rank", None),
                "tp_size": getattr(self, "tp_size", None),
            }

    def ensure_graph_ready(
        self,
        mode: ExecMode,
        bucket_rows: int,
        variant: Any = 0,
        *,
        protected_keys: Any = (),
    ) -> bool:
        """Reload an offloaded graph before mutating step state or publishing masks.

        Returns ``True`` when the graph executable is resident and ready to launch,
        or ``False`` when pre-launch reload OOM triggered a TP-agreed eager fallback.
        Non-OOM or post-cleanup errors emit structured diagnostics and re-raise.
        """
        if not self.resident:
            raise RuntimeError("decode graph is offloaded")
        if self._precapturing and self.vmm._defer_instantiate:
            return True
        key = (mode, int(bucket_rows), variant)
        graph = self._graphs.get(key)
        if graph is None:
            return False
        if not hasattr(graph, "is_offloaded") or not hasattr(graph, "reload"):
            return True
        lru_key = self._lru_key_for(mode, bucket_rows, variant)
        if getattr(graph, "_lru_key", None) is None:
            graph._lru_key = lru_key
        was_offloaded = bool(graph.is_offloaded)
        needs_ready = was_offloaded or (
            self.vmm.tp_cpu_group is not None
            and getattr(graph, "tp_ready", None) is not self.vmm._replay_epoch
        )
        if not needs_ready:
            self.vmm.touch_graph(graph, key=lru_key)
            return True
        all_protected_keys = set(protected_keys) | set(self.active_paired_keys(mode))
        protected = [
            self._graphs[k] for k in all_protected_keys if k in self._graphs
        ]
        try:
            self.vmm.ensure_replay_ready(graph, protected_graphs=protected)
        except GraphReloadOomError as exc:
            ctx = self._graph_diag_context(
                mode, bucket_rows, variant, graph, was_offloaded=was_offloaded
            )
            attach_graph_diag_context(exc, ctx)
            emit_failure_diagnostic(
                exc,
                event="engine.cuda_graph_reload_oom_fallback",
                rank=self.rank,
                tp_size=self.tp_size,
                graph_context=ctx,
            )
            return False
        except BaseException as exc:
            ctx = self._graph_diag_context(
                mode, bucket_rows, variant, graph, was_offloaded=was_offloaded
            )
            attach_graph_diag_context(exc, ctx)
            emit_failure_diagnostic(
                exc,
                event="engine.cuda_graph_failed",
                rank=self.rank,
                tp_size=self.tp_size,
                graph_context=ctx,
            )
            raise
        if was_offloaded:
            counters = self._graph_counters.get(key)
            if counters is None:
                counters = self._counters[_graph_family(mode, variant)]
                self._graph_counters[key] = counters
            counters.graph_reload_count += 1
        return True

    def offload_to_host(self):
        if not self.vmm.enabled:
            return
        self.vmm.fence_offload()
        self.resident = False
        self._last_launched_keys.clear()
        for graph in self._graphs.values():
            self.vmm.untrack_graph(graph)
            graph.offload()
        self.vmm.sleep_tag("decode_graph")
        # Sampling filter keys and page-table versions track mutable device
        # values. Snapshot them together with aranges and sentinel rows.
        self.vmm.sleep_tag("decode_static", offload=True)

    def reload_from_host(self, stream=None):
        if self.vmm.enabled:
            with self.vmm.restoring("decode_static"):
                self.vmm.wake_tag("decode_graph")
            if not self.vmm._defer_instantiate and not self.vmm.lazy_graph_reload:
                for (mode, bucket_rows, variant), graph in self._graphs.items():
                    offloaded = getattr(graph, "is_offloaded", False)
                    graph.reload(stream)
                    self.vmm.touch_graph(
                        graph, key=self._lru_key_for(mode, bucket_rows, variant)
                    )
                    if offloaded:
                        self._counters[
                            _graph_family(mode, variant)
                        ].graph_reload_count += 1
        self.resident = True

    def make_filter_aux(self, *args, **kwargs):
        vote = self.vmm.tp_phase("sampling buffers") if self._precapturing else (
            contextlib.nullcontext()
        )
        with vote, self.vmm.use_pool("decode_static"):
            return _VerifyFilterAuxBuffers(*args, **kwargs)

    def get_or_create_buffers(
        self,
        mode: ExecMode,
        bucket_rows: int,
        variant: Any,
        factory: Any,
    ) -> StaticGraphStepBuffers:
        key = (mode, int(bucket_rows), variant)
        if not self.resident:
            raise RuntimeError("decode buffers are offloaded")
        bufs = self._static_buffers.get(key)
        if bufs is None:
            vote = self.vmm.tp_phase("decode buffers") if self._precapturing else (
                contextlib.nullcontext()
            )
            with vote, self.vmm.use_pool("decode_static"):
                bufs = factory()
                # Both startup and on-demand graphs gather an extra sentinel row.
                # Bind a request-indexed slab when the resident slot table is full.
                if (
                    bufs._zero_copy_idx_pt
                    and bufs.page_table_idx.shape[0] < bufs.req_cap
                ):
                    bufs.page_table_idx = bufs.workspace.get_graph_page_table_idx(
                        bufs.req_cap, bufs.max_pages_cap
                    )
                    bufs._zero_copy_idx_pt = False
                    bufs.step_meta.swa_metadata.page_table_idx_is_slot_indexed = False
                    for meta in bufs.step_meta.indexer_metadata_by_source.values():
                        meta.block_table = bufs.page_table_idx
            self._static_buffers[key] = bufs
        if mode == ExecMode.DECODE and isinstance(variant, tuple) and (
            len(variant) == 2 or (len(variant) == 5 and (variant[3] or variant[4]))
        ):
            cap = variant[4] if len(variant) == 5 else 0
            if (bucket_rows, cap) in self.decode_filter_aux:
                return bufs
            width = bufs.cfg.vocab_size // self.tp_size
            self.decode_filter_aux[bucket_rows, cap] = (
                self.make_filter_aux(
                    bufs.req_cap,
                    cap,
                    self.device,
                    vocab_begin=self.rank * width,
                    local_width=width,
                    vocab_size=bufs.cfg.vocab_size,
                    row_cap=bucket_rows,
                )
            )
        return bufs

    @property
    def registered_keys(self) -> list[tuple[ExecMode, int]]:
        return list(self._registered_buckets)

    @property
    def captured_keys(self) -> list[tuple[ExecMode, int]]:
        unique = {(m, r) for (m, r, _v) in self._graphs.keys()}
        return sorted(unique, key=lambda kv: (int(kv[0]), kv[1]))

    def _precapture_warmup_keys(
        self, mode: ExecMode, bucket_rows: int, variant: Any
    ) -> list[tuple[Any, ...]]:
        """Return warmup regime keys for this graph without marking them warmed yet."""
        total_t, block_size, flags = _parse_precapture_variant_dims(mode, bucket_rows, variant)
        keys: list[tuple[Any, ...]] = [
            ("shape", mode, int(bucket_rows), block_size),
            ("t", total_t),
            ("flags", mode, flags),
        ]
        if mode in (ExecMode.DECODE, ExecMode.SPEC_VERIFY) and flags:
            # Also track (mode, ctx_regime, block_size) since sparse MLA dispatches on both.
            keys.append(("mla", mode, flags[0], block_size))
        return keys

    def _precapture_needs_warmup(
        self, mode: ExecMode, bucket_rows: int, variant: Any
    ) -> bool:
        """Return True if any shape or feature axis for this graph needs warmup."""
        keys = self._precapture_warmup_keys(mode, bucket_rows, variant)
        return any(k not in self._precapture_warmed_regimes for k in keys)

    def capture_bucket(
        self,
        mode: ExecMode,
        bucket_rows: int,
        fn: Any,
        *,
        warmup_iters: int = 1,
        before_iter: Any = None,
        variant: Any = 0,
    ) -> None:
        """Warm up and capture ``fn()`` into a CUDA Graph for ``(mode, bucket_rows, variant)``."""
        if not self.resident:
            raise RuntimeError("decode graph is offloaded")
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return
        if not self._precapturing and self.strict_no_runtime_cg_enabled():
            raise RuntimeError(
                f"KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG: runtime CUDA Graph capture forbidden for "
                f"mode={mode.to_json()} bucket={int(bucket_rows)} variant={variant!r}"
            )
        if not self._precapturing:
            raise RuntimeError("CUDA graphs may only be captured during startup")

        # Keep preparation, warmup, and capture in non-nested sequential TP
        # phases so a single-rank failure never desynchronizes collective votes.
        with self.vmm.tp_phase("decode capture prep"):
            if (
                mode == ExecMode.DECODE
                and isinstance(variant, tuple)
                and len(variant) in (2, 5)
            ):
                cap = variant[4] if len(variant) == 5 else 0
                aux = self.decode_filter_aux.get((bucket_rows, cap))
                if aux is not None:
                    capture_body = fn
                    buffers = self._static_buffers[mode, bucket_rows, variant]
                    # Unshared TP batches upload only -1 hints. A shared lease
                    # enables the same buffer at the same captured address.
                    controls = aux.constraints.head_args(
                        buffers.row_requests, bind_shared=True
                    )

                    def fn():
                        token = ops._decode_head.set(controls)
                        try:
                            capture_body()
                        finally:
                            ops._decode_head.reset(token)

            if self._graph_pool is None and not self.vmm.enabled:
                self._graph_pool = torch.cuda.graphs.graph_pool_handle()
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._capture_stream

            fast_precap = self._precapturing and _fast_precapture_enabled()
            eff_warmup = max(0, int(warmup_iters))
            warmup_keys: list[tuple[Any, ...]] = []
            if fast_precap and eff_warmup == 1:
                warmup_keys = self._precapture_warmup_keys(mode, bucket_rows, variant)
                if not any(
                    k not in self._precapture_warmed_regimes for k in warmup_keys
                ):
                    eff_warmup = 0

            cur_stream = torch.cuda.current_stream(self.device)
        t_prof = time.perf_counter() if self._precapturing else 0.0
        if eff_warmup > 0 or not fast_precap:
            with self.vmm.tp_phase("decode warmup"):
                # Warm up on the dedicated capture stream so PyTorch's caching
                # allocator reuses free blocks on the stream bound to the pool.
                try:
                    cap_stream.wait_stream(cur_stream)
                    with torch.cuda.stream(cap_stream):
                        for _ in range(eff_warmup):
                            if before_iter is not None:
                                before_iter()
                            fn()
                        if before_iter is not None:
                            before_iter()
                    self._drain_capture_streams(cur_stream, cap_stream)
                    torch.cuda.synchronize(self.device)
                except BaseException:
                    # Wait for capture and aux streams on cur_stream before
                    # restoring snapshot state so partial writes cannot race.
                    try:
                        self._drain_capture_streams(cur_stream, cap_stream)
                    except BaseException as drain_exc:
                        raise CaptureCleanupError(
                            "failed to drain CUDA streams after warmup failure"
                        ) from drain_exc
                    if before_iter is not None:
                        try:
                            before_iter()
                        except BaseException as restore_exc:
                            raise CaptureCleanupError(
                                "failed to restore snapshot after warmup failure"
                            ) from restore_exc
                    raise
            if warmup_keys:
                self._precapture_warmed_regimes.update(warmup_keys)

            import torch.distributed as dist

            use_dist_barrier = (
                dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            )
            if use_dist_barrier:
                dist.barrier()
            if self._precapturing:
                self.precapture_warmup_runs += 1
                self.precapture_warmup_s += time.perf_counter() - t_prof
        else:
            # All kernels, allocator pools, and workspace buffers for this shape
            # and feature set were already warmed on cap_stream. Keep the
            # stream handoff and snapshot reset inside a TP phase so a
            # single-rank failure stays synchronized across peers.
            with self.vmm.tp_phase("decode warmup"):
                cap_stream.wait_stream(cur_stream)
                if before_iter is not None:
                    with torch.cuda.stream(cap_stream):
                        before_iter()

        t_cap = time.perf_counter() if self._precapturing else 0.0
        graph = None
        fences: list[Any] = []
        lru_key = self._lru_key_for(mode, bucket_rows, variant)
        try:
            with self.vmm.tp_phase("decode capture"):
                graph = self.vmm.new_graph()
                if hasattr(graph, "_lru_key"):
                    graph._lru_key = lru_key
                try:
                    from vllm.distributed import (
                        graph_capture,
                        model_parallel_is_initialized,
                    )

                    use_vllm_gc = model_parallel_is_initialized()
                except Exception:
                    use_vllm_gc = False

                from .engram import record272_capture_fences

                token = record272_capture_fences.set(
                    fences if mode == ExecMode.SPEC_VERIFY else None
                )
                try:
                    if use_vllm_gc:
                        with (
                            graph_capture(self.device, stream=cap_stream) as gc_ctx,
                            self.vmm.capture(
                                graph,
                                tag="decode_graph",
                                pool=self._graph_pool,
                                stream=gc_ctx.stream,
                            ),
                        ):
                            fn()
                    else:
                        with self.vmm.capture(
                            graph,
                            tag="decode_graph",
                            pool=self._graph_pool,
                            stream=cap_stream,
                        ):
                            fn()
                finally:
                    record272_capture_fences.reset(token)
                cur_stream.wait_stream(cap_stream)
        except BaseException:
            if graph is not None:
                self.vmm.untrack_graph(graph)
                try:
                    if hasattr(graph, "destroy"):
                        graph.destroy()
                    elif hasattr(graph, "reset"):
                        graph.reset()
                except BaseException as destroy_exc:
                    raise CaptureCleanupError(
                        "failed to destroy discarded capture after TP failure"
                    ) from destroy_exc
            raise

        if fences:
            self._rec272_fences[graph] = fences
        if self._precapturing:
            self.precapture_capture_s += time.perf_counter() - t_cap

        self._graphs[(mode, int(bucket_rows), variant)] = graph
        self.vmm.touch_graph(graph, key=lru_key)
        self.precapture_cg_captures += 1
        self.capture_count += 1
        self._counters[_graph_family(mode, variant)].startup_capture_count += 1

    def try_capture_bucket(
        self,
        mode: ExecMode,
        bucket_rows: int,
        fn: Any,
        *,
        warmup_iters: int = 1,
        before_iter: Any = None,
        variant: Any = 0,
    ) -> bool:
        """Capture ``fn()`` and fall back cleanly to eager on unsupported capture ops."""
        key = (mode, int(bucket_rows), variant)
        if not self._precapturing and self.strict_no_runtime_cg_enabled():
            raise RuntimeError(
                f"KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG: runtime CUDA Graph "
                f"capture forbidden for mode={mode.to_json()} "
                f"bucket={int(bucket_rows)} variant={variant!r}"
            )
        if not self._precapturing or key in self._failed_keys:
            return False
        try:
            self.capture_bucket(
                mode,
                bucket_rows,
                fn,
                warmup_iters=warmup_iters,
                before_iter=before_iter,
                variant=variant,
            )
            return True
        except Exception as exc:
            cleanup_err: CaptureCleanupError | None = (
                exc if isinstance(exc, CaptureCleanupError) else None
            )
            discarded = self._graphs.pop(key, None)
            self._rec272_fences.pop(discarded, None)
            if discarded is not None:
                self.vmm.untrack_graph(discarded)
                try:
                    if hasattr(discarded, "destroy"):
                        discarded.destroy()
                    elif hasattr(discarded, "reset"):
                        discarded.reset()
                except BaseException as destroy_exc:
                    if cleanup_err is None:
                        cleanup_err = CaptureCleanupError(
                            "failed to destroy discarded capture after TP failure"
                        )
                        cleanup_err.__cause__ = destroy_exc
            if (
                cleanup_err is None
                and self.device.type == "cuda"
                and torch.cuda.is_available()
                and self._capture_stream is not None
            ):
                try:
                    cur_stream = torch.cuda.current_stream(self.device)
                    self._drain_capture_streams(cur_stream, self._capture_stream)
                except BaseException as drain_exc:
                    cleanup_err = CaptureCleanupError(
                        "failed to drain capture streams after capture failure"
                    )
                    cleanup_err.__cause__ = drain_exc
            if cleanup_err is None and before_iter is not None:
                try:
                    before_iter()
                except BaseException as restore_exc:
                    cleanup_err = CaptureCleanupError(
                        "failed to restore snapshot after capture failure"
                    )
                    cleanup_err.__cause__ = restore_exc
            # Vote on cleanup integrity across TP ranks so no rank falls back
            # to eager while a peer failed destroy/drain/restore.
            try:
                cleanup_ok = self.vmm.tp_min(1 if cleanup_err is None else 0)
            except BaseException as vote_exc:
                if cleanup_err is not None:
                    raise cleanup_err from cleanup_err.__cause__
                raise CaptureCleanupError(
                    "failed to synchronize TP capture cleanup status"
                ) from vote_exc
            if cleanup_ok == 0:
                if cleanup_err is not None:
                    raise cleanup_err from cleanup_err.__cause__
                raise CaptureCleanupError(
                    "TP peer failed capture cleanup; eager fallback unsafe"
                ) from exc
            self._failed_keys.add(key)
            logger.warning(
                "CUDA Graph capture failed for mode=%s bucket=%d variant=%r (%s); "
                "falling back to eager execution",
                mode,
                bucket_rows,
                variant,
                type(exc).__name__,
            )
            return False

    def has_graph(
        self, mode: ExecMode, bucket_rows: int, variant: Any = None
    ) -> bool:
        b = int(bucket_rows)
        if variant is not None:
            # Count exact key probes. A miss can still hit a broader variant.
            if (mode, b, variant) in self._graphs:
                return True
            self._counters[_graph_family(mode, variant)].capture_miss_count += 1
            return False
        return any(m == mode and r == b for (m, r, _v) in self._graphs.keys())

    def has_verify_gbmask(self) -> bool:
        """O(1) cached check for precaptured ``SPEC_VERIFY`` ``gbmask`` graphs."""
        n = len(self._graphs)
        if n != self._gbmask_cache_len:
            self._has_verify_gbmask = any(
                m == ExecMode.SPEC_VERIFY
                and isinstance(v, tuple)
                and "gbmask" in v
                for (m, _b, v) in self._graphs
            )
            self._gbmask_cache_len = n
        return self._has_verify_gbmask

    def refresh_verify_widths(self) -> None:
        """Index reachable Verify shapes outside the serving loop when possible."""
        n = len(self._graphs)
        if n != self._verify_widths_cache_len:
            self._verify_widths.clear()
            for mode, b, v in self._graphs:
                if mode != ExecMode.SPEC_VERIFY:
                    continue
                if not isinstance(v, tuple) or len(v) < 3:
                    continue
                _, width, _ = _parse_precapture_variant_dims(mode, b, v)
                for ctx in range(int(v[0]) + 1):
                    key = (b, "trunk_logits" in v, ctx)
                    previous = self._verify_widths.get(key, 0)
                    self._verify_widths[key] = max(width, previous)
            self._verify_widths_cache_len = n

    def max_verify_width(self, rows: int, trunk: bool, regime: int) -> int:
        """Upper bound across captured variants and legal context promotions."""
        self.refresh_verify_widths()
        return self._verify_widths.get((rows, trunk, regime), 0)

    def has_verify_trunk_logits_bucket(self, bucket_rows: int) -> bool:
        return self.max_verify_width(bucket_rows, True, 0) > 0

    def has_verify_rec272(self) -> bool:
        """O(1) cached check for precaptured ``SPEC_VERIFY`` ``rec272`` graphs."""
        n = len(self._graphs)
        if n != self._rec272_cache_len:
            self._has_verify_rec272 = any(
                m == ExecMode.SPEC_VERIFY
                and isinstance(v, tuple)
                and "rec272" in v
                for (m, _b, v) in self._graphs
            )
            self._rec272_cache_len = n
        return self._has_verify_rec272

    def _resolve_dependent_mtp_positions(
        self,
        bufs: StaticGraphStepBuffers,
        ws: DeepSeekV41Workspace,
        num_reqs: int,
        block_size: int,
    ) -> None:
        """Populate MTP position tensors on-device from ``ws.swa_draft_valid_end`` without host sync."""
        slot_idx = bufs.req_slot_ids[:num_reqs].to(torch.long)
        pos = ws.swa_draft_valid_end.index_select(0, slot_idx)
        bufs.committed_tokens[:num_reqs].copy_(pos)
        bufs.seq_lens[:num_reqs].copy_(pos + block_size)
        bufs.query_spans[:num_reqs, 2].copy_(pos)
        if bufs.anchor_positions is not None:
            bufs.anchor_positions[:num_reqs].copy_(pos)
        arange_block = self._dependent_block_arange.get(block_size)
        if arange_block is None or arange_block.device != pos.device:
            arange_block = torch.arange(block_size, dtype=torch.int32, device=pos.device)
            self._dependent_block_arange[block_size] = arange_block
        bufs.positions_i32[: num_reqs * block_size].copy_(
            (pos.unsqueeze(1) + arange_block.unsqueeze(0)).reshape(-1)
        )
        if not bufs._use_gpu_gather:
            bufs.positions[: num_reqs * block_size].copy_(
                bufs.positions_i32[: num_reqs * block_size]
            )

    def replay(self, mode: ExecMode, bucket_rows: int, variant: Any = 0) -> None:
        if not self.resident:
            raise RuntimeError("decode graph is offloaded")
        if self._precapturing and self.vmm._defer_instantiate:
            # Dummy batches need no outputs from the optional warmup replay.
            return
        if mode == ExecMode.SPEC_DRAFT and self._pending_dependent_draft is not None:
            ws, num_reqs, block_size = self._pending_dependent_draft
            bufs = self._static_buffers.get((mode, int(bucket_rows), variant))
            if (
                bufs is not None
                and num_reqs > 0
                and not (
                    bufs._use_gpu_gather
                    and getattr(bufs, "_gather_supports_dependent_pos", False)
                )
            ):
                self._resolve_dependent_mtp_positions(bufs, ws, num_reqs, block_size)
        self.replay_count += 1
        key = (mode, int(bucket_rows), variant)
        graph = self._graphs.get(key)
        if graph is None:
            self._counters[_graph_family(mode, variant)].capture_miss_count += 1
            raise RuntimeError("decode graph bucket is not captured")
        counters = self._graph_counters.get(key)
        if counters is None:
            counters = self._counters[_graph_family(mode, variant)]
            self._graph_counters[key] = counters
        offloaded = bool(getattr(graph, "is_offloaded", False))
        is_offloadable = hasattr(graph, "is_offloaded") and hasattr(graph, "reload")
        lru_key = self._lru_key_for(mode, bucket_rows, variant)
        if is_offloadable and getattr(graph, "_lru_key", None) is None:
            graph._lru_key = lru_key
        try:
            if is_offloadable and (
                offloaded
                or (
                    self.vmm.tp_cpu_group is not None
                    and getattr(graph, "tp_ready", None) is not self.vmm._replay_epoch
                )
            ):
                protected = [
                    self._graphs[k]
                    for k in self.active_paired_keys(mode)
                    if k in self._graphs
                ]
                self.vmm.ensure_replay_ready(graph, protected_graphs=protected)
            elif is_offloadable:
                self.vmm.touch_graph(graph, key=lru_key)
            if offloaded:
                counters.graph_reload_count += 1
            trace = current_step_trace.get()
            if trace is None:
                graph.replay()
            else:
                trunk = isinstance(variant, tuple) and "trunk_logits" in variant
                trace.metrics.update(
                    bucket_B=int(bucket_rows),
                    exec_path="trunk_cg" if trunk else "full_cg",
                )
                if mode == ExecMode.SPEC_DRAFT:
                    _, width, _ = _parse_precapture_variant_dims(
                        mode, bucket_rows, variant
                    )
                    trace.metrics["graph_K"] = width
                elif (
                    isinstance(variant, tuple)
                    and len(variant) >= 4
                    and variant[0] == "fused_spec"
                ):
                    trace.metrics.update(
                        target_vw=trace.K + 1, actual_vw=int(variant[3]) + 1
                    )
                trace.replay(graph)
            if isinstance(graph, OffloadableCudaGraph):
                graph.record_replay_event(
                    torch.cuda.current_stream(self.device)
                    if self.device.type == "cuda" and torch.cuda.is_available()
                    else None
                )
        except BaseException as exc:
            ctx = self._graph_diag_context(
                mode, bucket_rows, variant, graph, was_offloaded=offloaded
            )
            attach_graph_diag_context(exc, ctx)
            emit_failure_diagnostic(
                exc,
                event="engine.cuda_graph_failed",
                rank=self.rank,
                tp_size=self.tp_size,
                graph_context=ctx,
            )
            raise
        self._last_launched_keys[_graph_family(mode, variant)] = key
        counters.graph_replay_count += 1
        if mode == ExecMode.SPEC_VERIFY and self._rec272_fences:
            for ctrl, event in self._rec272_fences.get(graph, ()):
                ctrl._rec272_replay_fence = event

    def verify_plan_signature(self, bucket_rows: int | None) -> int:
        """Return a deterministic 64-bit digest of Verify graph and adaptive-plan state."""
        if bucket_rows is None or bucket_rows <= 0:
            return 0
        cache_key = (len(self._static_buffers), len(self._graphs))
        if self._verify_plan_cache_key != cache_key:
            by_bucket: dict[
                int, list[tuple[str, int, bool, StaticGraphStepBuffers | None]]
            ] = {}
            seen: set[tuple[int, Any]] = set()
            for mode, b_rows, variant in self._static_buffers:
                if mode == ExecMode.SPEC_VERIFY:
                    seen.add((int(b_rows), variant))
            for mode, b_rows, variant in self._graphs:
                if mode == ExecMode.SPEC_VERIFY:
                    seen.add((int(b_rows), variant))
            for b_rows, variant in seen:
                v_repr = repr(variant)
                v_digest = int.from_bytes(
                    hashlib.blake2b(v_repr.encode(), digest_size=8).digest(),
                    "little",
                )
                key = (ExecMode.SPEC_VERIFY, b_rows, variant)
                has_g = key in self._graphs
                bufs = self._static_buffers.get(key)
                by_bucket.setdefault(b_rows, []).append(
                    (v_repr, v_digest, has_g, bufs)
                )
            self._verify_plan_bufs_by_bucket = {
                b_rows: [
                    (v_digest, has_g, bufs)
                    for _, v_digest, has_g, bufs in sorted(entries, key=lambda e: e[0])
                ]
                for b_rows, entries in by_bucket.items()
            }
            self._verify_plan_cache_key = cache_key

        entries = self._verify_plan_bufs_by_bucket.get(int(bucket_rows))
        if not entries:
            return 0
        mask64 = 0xFFFFFFFFFFFFFFFF
        prime = 0x100000001B3
        h = 0xCBF29CE484222325
        h = ((h ^ len(entries)) * prime) & mask64
        for v_digest, has_g, bufs in entries:
            h = ((h ^ v_digest) * prime) & mask64
            flags = (
                (1 if has_g else 0)
                | (2 if (bufs is not None and getattr(bufs, "has_adaptive_plan", False)) else 0)
                | (4 if (bufs is not None and getattr(bufs, "ragged_verify", False)) else 0)
            )
            h = ((h ^ flags) * prime) & mask64
        return h

    def clear(self) -> None:
        for graph in self._graphs.values():
            self.vmm.untrack_graph(graph)
        self._graphs.clear()
        self._last_launched_keys.clear()
        self._graph_counters.clear()
        self._rec272_fences.clear()
        self._fused_engram_buffers.clear()
        self.decode_filter_aux.clear()
        self._static_buffers.clear()
        self._failed_keys.clear()
        self._registered_buckets.clear()
        self._buckets_by_mode.clear()
        self._graph_pool = None
        self._capture_stream = None
        self._precapturing = False
        self.precapture_cg_captures = 0
        self._pending_dependent_draft = None
        self._dependent_block_arange.clear()
        self._gbmask_cache_len = -1
        self._has_verify_gbmask = False
        self._verify_widths_cache_len = -1
        self._verify_widths.clear()
        self._rec272_cache_len = -1
        self._has_verify_rec272 = False
        self._fused_buckets_cache_len = -1
        self._fused_spec_buckets = ()
        self._verify_plan_cache_key = (-1, -1)
        self._verify_plan_bufs_by_bucket.clear()
        self.reset_runtime_counters()
