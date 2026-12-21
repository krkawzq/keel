# SPDX-License-Identifier: Apache-2.0
"""Rank-local physical residency for serially replayed CUDA graph families."""

import ctypes
import hashlib
import logging
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from typing import Any

import torch

from vllm.device_allocator import alloc_conf

from .diagnostics import attach_cleanup_error
from .env import env_bool

logger = logging.getLogger(__name__)

_CUDA_ERROR_MEMORY_ALLOCATION = 2
_RELOAD_VOTE_READY = 1
_RELOAD_VOTE_RETRYABLE_OOM = 0
_RELOAD_VOTE_FATAL = -1
_RETRYABLE_RELOAD_APIS = frozenset({"cudaGraphInstantiate", "cudaGraphUpload"})
_I62_MASK = (1 << 62) - 1


def _digest_i62(value: object) -> int:
    """Return a deterministic positive 62-bit integer digest for TP voting."""
    raw = hashlib.blake2b(repr(value).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(raw, "little") & _I62_MASK


class RoleVmmManager:
    """Use one persistent pool per tag on the rank's CUDA device.

    Allocation and role changes are serialized on the rank control thread.
    The allocator's current tag and PyTorch allocator settings are process-wide.
    """

    def __init__(
        self, device=None, *, enabled=True, backend=None, lazy_graph_reload_default=True
    ):
        self.device = torch.device(device) if device is not None else None
        self._prefix = f"keel:{id(self)}:"
        self._pools: dict[str, int] = {}
        self._immutable: set[str] = set()
        self._sleeping: set[str] = set()
        self._uncertain: set[str] = set()
        self._pool_depth = 0
        self._defer_instantiate: bool = False
        self._lazy_graph_reload = env_bool(
            "KEEL_LAZY_GRAPH_RELOAD", lazy_graph_reload_default
        )
        self._upload_stream = None
        self._replay_epoch = object()
        self._lru_execs: OrderedDict[int, weakref.ref[Any]] = OrderedDict()
        self._next_graph_seq: int = 0
        self.lru_eviction_count: int = 0
        self.reload_oom_fallback_count: int = 0
        self._copy_stream = None
        self._pending_restores: dict[str, list] = {}
        self._offload_fenced = False
        self._batch_restores = False
        self._memcpy_async = None
        self.tp_cpu_group = None
        self._batch_conf = None
        self.alloc = None
        if enabled and backend is None and torch.cuda.is_available():
            try:
                from vllm.device_allocator import cumem

                if cumem.cumem_available and torch.version.cuda:
                    backend = cumem
            except (ImportError, OSError, RuntimeError, AssertionError):
                pass
        if enabled and backend is not None:
            self.alloc = backend.CuMemAllocator.get_instance()
        self._backend = backend

    @property
    def enabled(self) -> bool:
        return self.alloc is not None

    @property
    def lazy_graph_reload(self) -> bool:
        return self.enabled and self._lazy_graph_reload

    def allocation_tag(self, tag: str) -> str:
        """Scope labels to this manager within the process-wide allocator."""
        return self._prefix + tag

    def cudagraph_mem_pool(self, tag: str) -> torch.cuda.memory.MemPool | None:
        if self.alloc is None:
            return None
        label = self.allocation_tag(tag)
        if tag not in self._pools:
            owner = self._backend.get_pluggable_allocator(
                self.alloc.python_malloc_callback, self.alloc.python_free_callback
            )
            pool = torch.cuda.memory.MemPool(owner._allocator)
            pool._keel_role = (self, tag)
            # Let CuMemAllocator release the pools before their non-owning
            # allocator pointers become invalid at interpreter shutdown.
            entries = self.alloc.allocator_and_pools.setdefault(label, [])
            entries.append((pool, owner))
            self._pools[tag] = len(entries) - 1
        return self.alloc.allocator_and_pools[label][self._pools[tag]][0]

    @contextmanager
    def capture_batch(self):
        """Read the allocator snapshot once for a serialized capture ladder."""
        if not self.enabled:
            yield
            return
        previous = self._batch_conf
        self._batch_conf = alloc_conf.current_alloc_conf()
        try:
            yield
        finally:
            self._batch_conf = previous

    @contextmanager
    def _tag_scope(self, tag: str) -> Iterator[None]:
        alloc = self.alloc
        if alloc is None:
            yield
            return
        if tag in self._pending_restores:
            self.sync_copy_stream()
        if tag in self._sleeping or tag in self._uncertain:
            raise RuntimeError(f"cannot allocate in sleeping pool {tag}")
        # A lazy derived weight can occupy a free block of a segment whose
        # host image predates that weight. Refresh the image on the next sleep.
        if tag in self._immutable:
            for _, data in self._entries(tag):
                if data.cpu_backup_tensor is not None:
                    self._backend.release_cpu_backup(data.cpu_backup_tensor)
                    data.cpu_backup_tensor = None
            self._immutable.remove(tag)
        conf = self._batch_conf
        if conf is None:
            conf = alloc_conf.current_alloc_conf()
        key = alloc_conf.EXPANDABLE_SEGMENTS
        expandable = self._pool_depth == 0 and alloc_conf.conf_flag_enabled(conf, key)
        if expandable:
            alloc_conf.set_alloc_conf(alloc_conf.with_conf_flag(conf, key, False))
        old = alloc.current_tag
        alloc.current_tag = self.allocation_tag(tag)
        self._pool_depth += 1
        try:
            yield
        finally:
            self._pool_depth -= 1
            alloc.current_tag = old
            if expandable:
                alloc_conf.set_alloc_conf(conf)

    @contextmanager
    def use_pool(self, tag: str) -> Iterator[None]:
        if self.alloc is None:
            yield
            return
        with self._tag_scope(tag), torch.cuda.memory.use_mem_pool(
            self.cudagraph_mem_pool(tag)
        ):
            yield

    def _entries(self, tag=None):
        if self.alloc is not None:
            label = self.allocation_tag(tag) if tag is not None else None
            for ptr, data in list(self.alloc.pointer_to_data.items()):
                if (
                    self.device is not None
                    and self.device.index is not None
                    and data.handle[0] != self.device.index
                ):
                    continue
                if data.tag == label or (
                    label is None and data.tag.startswith(self._prefix)
                ):
                    yield ptr, data

    def _unmap(self, tag, data):
        try:
            self._backend.unmap_and_release(data.handle)
        except BaseException:
            # The driver may have unmapped the address before release failed.
            self._uncertain.add(tag)
            raise
        data.is_asleep = True

    def synchronize(self):
        if self.enabled:
            torch.cuda.synchronize(self.device)
            for ref in list(self._lru_execs.values()):
                graph = ref()
                if graph is not None and hasattr(graph, "mark_replay_complete"):
                    graph.mark_replay_complete()

    def fence_offload(self) -> None:
        if not self._offload_fenced:
            self.synchronize()

    @contextmanager
    def retiring_pools(self):
        """Share a device fence only while tearing down idle role components.

        The control thread excludes new producers. Between fence and exit,
        graph destruction and host backup are the only operations allowed.
        Each D2H batch still retires before its source is unmapped.
        """
        self.fence_offload()
        prior = self._offload_fenced
        self._offload_fenced = True
        try:
            yield
        finally:
            self._offload_fenced = prior

    @contextmanager
    def restore_pools(self):
        """Overlap lazy graph remaps with independent pinned slab restores."""
        if self._batch_restores or not self.lazy_graph_reload:
            yield
            return
        self._batch_restores = True
        try:
            yield
        finally:
            self._batch_restores = False
            if self._pending_restores:
                self.sync_copy_stream()

    @contextmanager
    def defer_instantiate(self):
        """Keep inactive captures without allocating their driver executables."""
        previous = self._defer_instantiate
        self._defer_instantiate = True
        try:
            yield
        finally:
            self._defer_instantiate = previous

    def trim_graph_mem(self):
        if not self.enabled:
            return
        lib = getattr(getattr(self._backend, "libcudart", None), "lib", None)
        trim = getattr(lib, "cudaDeviceGraphMemTrim", None)
        self.synchronize()
        if callable(trim):
            idx = self.device.index if self.device is not None else None
            if idx is None and torch.cuda.is_available():
                idx = torch.cuda.current_device()
            status = trim(idx or 0)
            if isinstance(status, int) and status:
                raise RuntimeError(f"cudaDeviceGraphMemTrim failed: {status}")
        torch.cuda.empty_cache()

    def tp_min(self, value: int) -> int:
        """Use Gloo so voting is still possible after a local CUDA OOM."""
        if self.tp_cpu_group is None:
            return value
        import torch.distributed as dist

        with torch.inference_mode(False):
            vote = torch.tensor(value, dtype=torch.int64, device="cpu")
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=self.tp_cpu_group)
            return int(vote.item())

    @contextmanager
    def tp_phase(self, name: str):
        """Agree before the next collective or fallback, outside role transactions."""
        if self.tp_cpu_group is None:
            yield
            return
        failure = None
        try:
            yield
        except Exception as exc:
            failure = exc
        status = 1 if failure is None else 0
        if isinstance(failure, CaptureCleanupError):
            status = -1
        try:
            status = self.tp_min(status)
        except Exception as exc:
            raise CaptureCleanupError(f"TP agreement failed during {name}") from exc
        if status < 0:
            raise CaptureCleanupError(f"unsafe CUDA stream during {name}") from failure
        if failure is not None:
            raise failure
        if not status:
            raise RuntimeError(f"TP peer failed during {name}")

    def invalidate_replay_votes(self):
        # A peer may offload and roll back even when this rank rejects the
        # requested profile before touching its own executables.
        self._replay_epoch = object()
        self._lru_execs.clear()

    def _assign_lru_identity(self, graph, key: object = None) -> None:
        if key is not None:
            graph._lru_key = key
        elif getattr(graph, "_lru_key", None) is None:
            self._next_graph_seq += 1
            graph._lru_key = ("seq", self._next_graph_seq)

    def touch_graph(self, graph, *, key: object = None) -> None:
        """Record an executable as most-recently used via a weak reference."""
        if getattr(graph, "exec_t", None) is None:
            return
        self._assign_lru_identity(graph, key)
        gid = id(graph)
        if gid not in self._lru_execs:
            lru = self._lru_execs

            def _drop(_ref, *, _gid=gid):
                lru.pop(_gid, None)

            self._lru_execs[gid] = weakref.ref(graph, _drop)
        self._lru_execs.move_to_end(gid)

    def untrack_graph(self, graph) -> None:
        self._lru_execs.pop(id(graph), None)

    def _is_retryable_reload_oom(self, exc: BaseException) -> bool:
        if self._uncertain:
            return False
        if getattr(exc, "_keel_cleanup_errors", None):
            return False
        if isinstance(exc, CudaGraphError):
            return (
                exc.code == _CUDA_ERROR_MEMORY_ALLOCATION
                and exc.api in _RETRYABLE_RELOAD_APIS
            )
        return isinstance(exc, MemoryError) and not isinstance(
            exc, GraphReloadOomError
        )

    def _safe_offload_graph(
        self, graph, primary_exc: BaseException | None, stage: str
    ) -> BaseException | None:
        self.untrack_graph(graph)
        try:
            graph.offload()
            return None
        except BaseException as cleanup_exc:
            if primary_exc is not None:
                rec = attach_cleanup_error(primary_exc, cleanup_exc, stage)
            else:
                rec = {"stage": stage, "type": type(cleanup_exc).__name__}
            logger.warning("CUDA graph cleanup failed: %s", rec)
            return cleanup_exc

    def _evict_cold_execs(
        self, *, exclude: set[int], max_evict: int = 8
    ) -> tuple[int, BaseException | None]:
        """Evict retired cold executables identically across all TP ranks.

        Validates candidate identity and order across ranks via deterministic
        key digests and only destroys ``cudaGraphExec_t`` instances whose last
        GPU replay completion event is proven finished on every rank, without
        issuing a device-wide synchronize.
        """
        candidates: list[tuple[int, Any]] = []
        for gid, ref in list(self._lru_execs.items()):
            graph = ref()
            if graph is None:
                self._lru_execs.pop(gid, None)
                continue
            if gid in exclude or getattr(graph, "exec_t", None) is None:
                continue
            self._assign_lru_identity(graph)
            candidates.append((_digest_i62(graph._lru_key), graph))

        if self.tp_cpu_group is not None:
            n_local = len(candidates)
            try:
                n_min = self.tp_min(n_local)
                n_max = -self.tp_min(-n_local)
            except BaseException as exc:
                err = CaptureCleanupError(
                    "TP agreement failed during graph eviction"
                )
                err.__cause__ = exc
                return 0, err
            if n_min == 0 or n_min != n_max:
                return 0, None
            order_sig = _digest_i62(tuple(sig for sig, _ in candidates))
            try:
                sig_min = self.tp_min(order_sig)
                sig_max = -self.tp_min(-order_sig)
            except BaseException as exc:
                err = CaptureCleanupError(
                    "TP agreement failed during graph eviction"
                )
                err.__cause__ = exc
                return 0, err
            if sig_min != sig_max:
                # Never evict unilaterally when rank LRU identities or order diverge.
                return 0, None

        evicted = 0
        for _sig, cand in candidates:
            if evicted >= max_evict:
                break
            complete = (
                cand.is_replay_complete()
                if hasattr(cand, "is_replay_complete")
                else True
            )
            if self.tp_cpu_group is not None:
                try:
                    agreed = self.tp_min(1 if complete else 0)
                except BaseException as exc:
                    err = CaptureCleanupError(
                        "TP agreement failed during graph eviction"
                    )
                    err.__cause__ = exc
                    return evicted, err
                if agreed != 1:
                    continue
            elif not complete:
                continue
            cleanup_exc = self._safe_offload_graph(cand, None, "lru_evict_offload")
            if self.tp_cpu_group is not None:
                try:
                    ok = self.tp_min(1 if cleanup_exc is None else -1)
                except BaseException as exc:
                    err = CaptureCleanupError(
                        "TP agreement failed after graph eviction"
                    )
                    err.__cause__ = exc
                    return evicted, err
                if ok < 0:
                    return evicted, cleanup_exc or CaptureCleanupError(
                        "TP peer failed during graph eviction"
                    )
            elif cleanup_exc is not None:
                return evicted, cleanup_exc
            evicted += 1
            self.lru_eviction_count += 1
        return evicted, None

    def _reload_one(self, graph, *, use_upload_stream: bool) -> None:
        if use_upload_stream:
            # The compute stream may already be waiting on a producer.
            if self._upload_stream is None:
                self._upload_stream = torch.cuda.Stream(device=self.device)
            graph.reload(self._upload_stream)
            self._upload_stream.synchronize()
        else:
            graph.reload()

    def ensure_replay_ready(
        self, graph, *, protected_graphs: Iterable[object] = ()
    ):
        """Ensure an offloadable graph executable is resident across TP ranks.

        On pre-launch ``cudaErrorMemoryAllocation`` (code 2) during instantiate
        or upload, performs one TP-consistent LRU eviction of cold retired
        executables and retries once. If still out of memory, raises
        ``GraphReloadOomError`` across all ranks so callers can fall back to
        eager execution before mutating step state.
        """
        if not hasattr(graph, "is_offloaded") or not hasattr(graph, "reload"):
            return
        exclude = {id(graph)}
        for g in protected_graphs:
            exclude.add(id(g))

        if self.tp_cpu_group is None:
            if not graph.is_offloaded:
                self.touch_graph(graph)
                return
            for attempt in (0, 1):
                try:
                    self._reload_one(graph, use_upload_stream=False)
                except BaseException as exc:
                    cleanup_exc = self._safe_offload_graph(
                        graph, exc, "ensure_replay_ready_offload"
                    )
                    if cleanup_exc is not None or not self._is_retryable_reload_oom(
                        exc
                    ):
                        raise
                    if attempt == 0:
                        evicted, evict_err = self._evict_cold_execs(exclude=exclude)
                        if evict_err is not None:
                            raise evict_err from exc
                        if evicted > 0:
                            continue
                    self.reload_oom_fallback_count += 1
                    raise GraphReloadOomError(
                        "CUDA graph reload exhausted device memory"
                    ) from exc
                self.touch_graph(graph)
                return
            return

        if graph.tp_ready is self._replay_epoch and not graph.is_offloaded:
            self.touch_graph(graph)
            return

        for attempt in (0, 1):
            local_exc: BaseException | None = None
            local_vote = _RELOAD_VOTE_READY
            if graph.is_offloaded:
                try:
                    self._reload_one(graph, use_upload_stream=True)
                except BaseException as exc:
                    local_exc = exc
                    local_vote = (
                        _RELOAD_VOTE_RETRYABLE_OOM
                        if self._is_retryable_reload_oom(exc)
                        else _RELOAD_VOTE_FATAL
                    )
            try:
                global_vote = self.tp_min(local_vote)
            except BaseException as comm_exc:
                self._safe_offload_graph(
                    graph, comm_exc, "ensure_replay_ready_comm_offload"
                )
                raise CaptureCleanupError(
                    "TP agreement failed during graph reload"
                ) from comm_exc

            if global_vote == _RELOAD_VOTE_READY:
                graph.tp_ready = self._replay_epoch
                self.touch_graph(graph)
                return

            cleanup_exc = self._safe_offload_graph(
                graph, local_exc, "ensure_replay_ready_offload"
            )
            if global_vote == _RELOAD_VOTE_FATAL:
                if local_exc is not None:
                    raise local_exc
                if cleanup_exc is not None:
                    raise cleanup_exc
                raise RuntimeError("TP peer fatal error during graph reload")

            # All ranks are READY or RETRYABLE_OOM. Verify rollback offload.
            try:
                cleanup_vote = self.tp_min(1 if cleanup_exc is None else -1)
            except BaseException as comm_exc:
                raise CaptureCleanupError(
                    "TP agreement failed during graph reload cleanup"
                ) from comm_exc
            if cleanup_vote < 0:
                if local_exc is not None:
                    raise local_exc
                if cleanup_exc is not None:
                    raise cleanup_exc
                raise CaptureCleanupError("TP peer failed graph reload cleanup")

            if attempt == 0:
                evicted, evict_err = self._evict_cold_execs(exclude=exclude)
                if evict_err is not None:
                    raise evict_err from local_exc
                if evicted > 0:
                    continue

            self.reload_oom_fallback_count += 1
            if local_exc is not None:
                api_detail = (
                    f" ({local_exc.api})"
                    if isinstance(local_exc, CudaGraphError)
                    else ""
                )
                raise GraphReloadOomError(
                    f"CUDA graph reload{api_detail} exhausted device memory"
                ) from local_exc
            raise GraphReloadOomError(
                "TP peer CUDA graph reload exhausted device memory"
            )

    @contextmanager
    def restoring(self, tag):
        self.wake_tag(tag, defer_sync=True)
        try:
            yield
        finally:
            if not self._batch_restores:
                self.sync_copy_stream()

    def _get_memcpy_async(self):
        if self._memcpy_async is not None:
            return self._memcpy_async
        lib = getattr(getattr(self._backend, "libcudart", None), "lib", None)
        fn = getattr(lib, "cudaMemcpyAsync", None)
        if callable(fn) and torch.cuda.is_available():
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=self.device)
            self._memcpy_async = fn
            return fn
        return None

    def _copy_batch(
        self, transfers: list[tuple[int, int, int]], *, defer_sync: bool = False
    ) -> None:
        """Issue pinned H2D/D2H transfers asynchronously on one stream."""
        if not transfers:
            return
        fn = self._get_memcpy_async()
        if fn is None:
            memcpy = self._backend.libcudart.cudaMemcpy
            for dst, src, size in transfers:
                memcpy(dst, src, size)
            return
        raw_stream = ctypes.c_void_p(self._copy_stream.cuda_stream)
        try:
            for dst, src, size in transfers:
                code = fn(ctypes.c_void_p(dst), ctypes.c_void_p(src), size, 4, raw_stream)
                if code:
                    raise RuntimeError(f"cudaMemcpyAsync failed with CUDA error {code}")
        except BaseException:
            # Earlier copies still own their host slabs and device mappings.
            self._copy_stream.synchronize()
            raise
        if not defer_sync:
            self._copy_stream.synchronize()

    def sync_copy_stream(self) -> None:
        """Wait for any deferred async host/device backups or restores to complete."""
        if self._copy_stream is None:
            return
        try:
            self._copy_stream.synchronize()
        except BaseException:
            pending, self._pending_restores = self._pending_restores, {}
            for tag, entries in pending.items():
                self._sleeping.add(tag)
                for data in reversed(entries):
                    self._unmap(tag, data)
            raise
        self._pending_restores.clear()

    def preallocate_host_backups(
        self, tag: str, *, snapshot: bool = False, immutable_backup: bool = False
    ) -> None:
        """Pin host backup slabs once at startup so the first role switch skips cudaHostRegister."""
        if not self.enabled or tag in self._uncertain or tag in self._sleeping:
            return
        if tag in self._pending_restores:
            self.sync_copy_stream()
        if snapshot:
            self._immutable.discard(tag)
        backend = self._backend
        entries = [(ptr, data) for ptr, data in self._entries(tag) if not data.is_asleep]
        transfers: list[tuple[int, int, int]] = []
        created_backups: list[tuple[object, object]] = []
        try:
            for ptr, data in entries:
                backup = data.cpu_backup_tensor
                if backup is None:
                    backup = backend.create_cpu_backup(data.handle[1])
                    created_backups.append((data, backup))
                if snapshot:
                    transfers.append((backup.data_ptr(), ptr, data.handle[1]))
            if transfers:
                self.synchronize()
                self._copy_batch(transfers)
        except BaseException:
            for _, backup in created_backups:
                backend.release_cpu_backup(backup)
            raise
        for data, backup in created_backups:
            data.cpu_backup_tensor = backup
        if snapshot and immutable_backup:
            self._immutable.add(tag)

    def sleep_tag(
        self, tag: str, *, offload: bool = False, immutable_backup: bool = False
    ) -> int:
        if tag in self._uncertain:
            raise RuntimeError(f"uncertain mapping state for {tag}")
        if tag in self._pending_restores:
            self.sync_copy_stream()
        self.fence_offload()
        backend = self._backend
        reuse = offload and immutable_backup and tag in self._immutable
        if not reuse and tag not in self._sleeping:
            self._immutable.discard(tag)
        entries = [(ptr, data) for ptr, data in self._entries(tag) if not data.is_asleep]
        transfers: list[tuple[int, int, int]] = []
        created_backups: list[tuple[object, object]] = []
        try:
            for ptr, data in entries:
                size = data.handle[1]
                backup = data.cpu_backup_tensor
                if offload and (backup is None or not reuse):
                    if backup is None:
                        backup = backend.create_cpu_backup(size)
                        created_backups.append((data, backup))
                    transfers.append((backup.data_ptr(), ptr, size))
                elif not offload and backup is not None:
                    backend.release_cpu_backup(backup)
                    data.cpu_backup_tensor = None
            self._copy_batch(transfers)
        except BaseException:
            for _, backup in created_backups:
                backend.release_cpu_backup(backup)
            raise
        for data, backup in created_backups:
            data.cpu_backup_tensor = backup
        self._sleeping.add(tag)
        if entries and offload and immutable_backup:
            self._immutable.add(tag)
        freed = 0
        for _, data in entries:
            self._unmap(tag, data)
            freed += data.handle[1]
        return freed

    def wake_tag(self, tag: str, *, defer_sync: bool = False) -> int:
        if tag in self._uncertain:
            raise RuntimeError(f"uncertain mapping state for {tag}")
        if tag in self._pending_restores:
            self.sync_copy_stream()
        backend = self._backend
        woken: list[object] = []
        transfers: list[tuple[int, int, int]] = []
        restored = 0
        try:
            for ptr, data in self._entries(tag):
                if not data.is_asleep:
                    continue
                size = data.handle[1]
                backend.create_and_map(data.handle)
                data.is_asleep = False
                woken.append(data)
                backup = data.cpu_backup_tensor
                if backup is not None:
                    transfers.append((ptr, backup.data_ptr(), size))
                restored += size
            self._copy_batch(transfers, defer_sync=defer_sync)
        except BaseException:
            # Retain valid host copies and roll back any mappings opened in this call.
            for data in reversed(woken):
                self._unmap(tag, data)
            raise
        if defer_sync and transfers and self._copy_stream is not None:
            self._pending_restores[tag] = woken
        self._sleeping.discard(tag)
        return restored

    def release_host_backups(self):
        """Release this manager's registered slabs after final device retirement."""
        if not self.enabled:
            return
        self.sync_copy_stream()
        self._immutable.clear()
        for _, data in self._entries():
            if data.cpu_backup_tensor is not None:
                self._backend.release_cpu_backup(data.cpu_backup_tensor)
                data.cpu_backup_tensor = None

    def is_tag_asleep(self, tag: str) -> bool:
        states = [data.is_asleep for _, data in self._entries(tag)]
        return bool(states) and all(states)

    def tag_stats(self) -> dict[str, dict]:
        stats: dict[str, dict] = {}
        for _, data in self._entries():
            tag = data.tag.removeprefix(self._prefix)
            row = stats.setdefault(tag, dict(resident=0, asleep=0, host=0))
            size = data.handle[1]
            row["asleep" if data.is_asleep else "resident"] += size
            if data.cpu_backup_tensor is not None:
                row["host"] += size
        return stats

    def new_graph(self):
        if self.enabled:
            return OffloadableCudaGraph(self._backend.libcudart.lib)
        return torch.cuda.CUDAGraph()

    def capture(self, graph, *, tag, pool, stream):
        if not self.enabled:
            return torch.cuda.graph(graph, pool=pool, stream=stream)
        return offloadable_cuda_graph(
            graph, stream=stream, mem_pool=self.cudagraph_mem_pool(tag)
        )


class CaptureCleanupError(RuntimeError):
    """The capture stream cannot safely be reused for eager execution."""


class CudaGraphError(RuntimeError):
    """Structured CUDA runtime error raised by graph capture, reload, or launch."""

    def __init__(self, api: str, code: int):
        self.api = str(api)
        self.code = int(code)
        super().__init__(f"{self.api} failed with CUDA error {self.code}")


class GraphReloadOomError(MemoryError, RuntimeError):
    """Pre-launch CUDA Graph reload exhausted device memory across TP ranks."""


class OffloadableCudaGraph:
    """Retain the capture and release the driver executable between roles."""

    def __init__(self, cudart=None):
        if cudart is None:
            from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

            cudart = CudaRTLibrary().lib
        self._rt = cudart
        self.tp_ready = None
        self._py_graph = None
        self.graph_t = None
        self.exec_t = None
        self._replay_event: torch.cuda.Event | None = None
        self._replay_recorded: bool = False
        self._replay_completion_unknown: bool = False
        self._lru_key: object = None

    def _call(self, name, *args):
        code = getattr(self._rt, name)(*args)
        if code:
            raise CudaGraphError(name, code)

    def mark_replay_complete(self) -> None:
        """Clear pending replay markers after a proven device synchronization."""
        self._replay_recorded = False
        self._replay_completion_unknown = False

    def record_replay_event(self, stream=None) -> None:
        """Record a lightweight GPU completion marker after launching."""
        if not torch.cuda.is_available():
            return
        try:
            if self._replay_event is None:
                self._replay_event = torch.cuda.Event(enable_timing=False)
            self._replay_event.record(
                stream if stream is not None else torch.cuda.current_stream()
            )
            self._replay_recorded = True
            self._replay_completion_unknown = False
        except Exception:
            # Never reuse an older event or treat an unrecorded launch as done.
            self._replay_recorded = False
            self._replay_completion_unknown = True

    def is_replay_complete(self) -> bool:
        """Return True only when completion of the last launch is established."""
        if self._replay_completion_unknown:
            return False
        if not self._replay_recorded or self._replay_event is None:
            return True
        try:
            done = bool(self._replay_event.query())
            if done:
                self._replay_recorded = False
            return done
        except Exception:
            self._replay_recorded = False
            self._replay_completion_unknown = True
            return False

    @staticmethod
    def _stream(stream):
        if stream is None:
            stream = torch.cuda.current_stream()
        return ctypes.c_void_p(stream.cuda_stream)

    @property
    def is_offloaded(self) -> bool:
        return self.graph_t is not None and self.exec_t is None

    def capture_begin(self, stream):
        if self.graph_t is not None:
            raise RuntimeError("graph already captured")
        self._call("cudaStreamBeginCapture", self._stream(stream), 0)

    def _drain_capture(self, stream):
        raw = self._stream(stream)
        try:
            status = ctypes.c_int()
            self._call("cudaStreamIsCapturing", raw, ctypes.byref(status))
            if status.value:
                # An invalidated capture also needs an end on its origin.
                discarded = ctypes.c_void_p()
                self._rt.cudaStreamEndCapture(raw, ctypes.byref(discarded))
                if discarded.value:
                    self._call("cudaGraphDestroy", discarded)
                self._call("cudaStreamIsCapturing", raw, ctypes.byref(status))
                if status.value:
                    raise CaptureCleanupError("capture still active")
        except CaptureCleanupError:
            raise
        except BaseException as exc:
            raise CaptureCleanupError("cannot drain CUDA capture") from exc

    def _end(self, stream):
        handle = ctypes.c_void_p()
        raw = self._stream(stream)
        try:
            self._call("cudaStreamEndCapture", raw, ctypes.byref(handle))
        except BaseException:
            self._drain_capture(stream)
            raise
        self.graph_t = handle

    def attach_pytorch_graph(self, py_graph, stream=None, *, instantiate: bool = True):
        """Keep the PyTorch capture alive for subsequent executable reloads."""
        if self.graph_t is not None or self._py_graph is not None:
            raise RuntimeError("graph already captured")
        raw_handle = py_graph.raw_cuda_graph()
        if not raw_handle:
            py_graph.reset()
            raise RuntimeError("captured CUDAGraph has null cudaGraph_t")
        self._py_graph = py_graph
        self.graph_t = ctypes.c_void_p(raw_handle)
        if not instantiate:
            return
        try:
            self.reload(stream)
        except BaseException as exc:
            try:
                self.destroy()
            except BaseException as cleanup_exc:
                attach_cleanup_error(exc, cleanup_exc, "attach_pytorch_graph_destroy")
            raise

    def capture_end(self, stream):
        self._end(stream)
        try:
            self.reload(stream)
        except BaseException as exc:
            try:
                self.destroy()
            except BaseException as cleanup_exc:
                attach_cleanup_error(exc, cleanup_exc, "capture_end_destroy")
            raise

    def replay(self, stream=None):
        if self.exec_t is None:
            raise RuntimeError("CUDA graph is offloaded or has no executable")
        self._call("cudaGraphLaunch", self.exec_t, self._stream(stream))

    def offload(self):
        self.tp_ready = None
        self._replay_recorded = False
        self._replay_completion_unknown = False
        if self.exec_t is not None:
            exec_t = self.exec_t
            self.exec_t = None
            self._call("cudaGraphExecDestroy", exec_t)

    def reload(self, stream=None):
        if self.exec_t is not None:
            return
        if self.graph_t is None:
            raise RuntimeError("no CUDA graph to reload")
        handle = ctypes.c_void_p()
        self._call(
            "cudaGraphInstantiate",
            ctypes.byref(handle),
            self.graph_t,
            ctypes.c_ulonglong(0),
        )
        self.exec_t = handle
        try:
            self._call("cudaGraphUpload", handle, self._stream(stream))
        except BaseException as exc:
            try:
                self.offload()
            except BaseException as cleanup_exc:
                attach_cleanup_error(exc, cleanup_exc, "graph_reload_offload")
            raise

    def destroy(self):
        offload_exc: BaseException | None = None
        try:
            self.offload()
        except BaseException as exc:
            offload_exc = exc
        if self._py_graph is not None:
            py_graph, self._py_graph = self._py_graph, None
            self.graph_t = None
            try:
                py_graph.reset()
            except BaseException as reset_exc:
                if offload_exc is not None:
                    attach_cleanup_error(offload_exc, reset_exc, "graph_destroy_reset")
                else:
                    raise
        elif self.graph_t is not None:
            graph_t = self.graph_t
            self.graph_t = None
            try:
                self._call("cudaGraphDestroy", graph_t)
            except BaseException as destroy_exc:
                if offload_exc is not None:
                    attach_cleanup_error(offload_exc, destroy_exc, "graph_destroy")
                else:
                    raise
        if offload_exc is not None:
            raise offload_exc

    def __del__(self):
        try:  # noqa: SIM105 - module globals may be gone during shutdown
            self.destroy()
        except Exception:
            pass


@contextmanager
def offloadable_cuda_graph(graph, *, stream, mem_pool=None):
    # Capture through PyTorch's keep_graph=True CUDAGraph so CUDACachingAllocator
    # enters graph-capture pool mode cleanly without instantiating cudaGraphExec_t.
    # The capture pool ID scopes allocations without nesting use_mem_pool.
    role = getattr(mem_pool, "_keel_role", None)
    if role is not None:
        manager, tag = role
        tag_scope = manager._tag_scope(tag)
    else:
        tag_scope = nullcontext()
    pool_id = mem_pool.id if mem_pool is not None else None
    py_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with tag_scope:
        try:
            with torch.cuda.graph(py_graph, pool=pool_id, stream=stream):
                yield
        except BaseException:
            with suppress(BaseException):
                py_graph.reset()
            graph._drain_capture(stream)
            raise
    graph.attach_pytorch_graph(
        py_graph,
        stream=stream,
        instantiate=role is None or not manager._defer_instantiate,
    )
