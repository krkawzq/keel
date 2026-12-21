# SPDX-License-Identifier: Apache-2.0
"""Single-process Keel Slave IPC connection and coordinator event loop."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import json
import os
import socket
import stat
import struct
import sys
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.codec import _peek_step_mode_and_members
from vllm.keel.ipc.cuda_vmm import IpcDesc, IpcKind, VmmQuarantineError
from vllm.keel.ipc.protocol import ENGINE_FD_ENV, close_fds
from vllm.keel.ipc.shm_ring import (
    F_GET_SEALS,
    F_SEAL_GROW,
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    default_ipc_spin_us,
    verify_sealed_memfd,
)

from .elastic import CONTROL_LIMIT, EXTENSION, EXTENSIONS
from .elastic_bulk import INLINE_STATE_BYTES, decode_import, encode_export
from .elastic_wire import EXTENT_ACTIONS, extent_request
from .diagnostics import emit_failure_diagnostic
from .env import env_bool, env_int
from .extensions import validate_candidates
from .engine_base import ExtCallError, binding_digest, validate_plan
from .portable import encode as encode_portable
from .step import is_async_pipeline_mode, is_prefill_pipeline_mode
from .tp_worker import intersect_shapes


def _peek_step_mode(raw: bytes | memoryview) -> p.ExecMode | None:
    """Return the StepBatch ExecMode for a raw STEP_SUBMIT record, or None for ops-only."""
    return _peek_step_mode_and_members(raw)[0]


@dataclass(frozen=True, slots=True)
class _PrefillPipeInfo:
    all_slots: frozenset[int]
    non_map_op_slots: frozenset[int]
    reusable_slots: frozenset[int]


_PREFILL_PIPE_ALLOWED_OPS = (
    c.MapPagesOp,
    c.AcquireOp,
    c.ReleaseOp,
    c.SaveOp,
    c.RestoreOp,
)


def _peek_prefill_pipeline_info(
    raw: bytes | memoryview, registry: Any = None
) -> _PrefillPipeInfo | None:
    """Return slot overlap metadata when ``raw`` is eligible for depth-2 prefill overlap."""
    try:
        submit = c.decode_step_submit(raw)
    except Exception:
        return None
    batch = submit.step
    if (
        batch is None
        or not is_prefill_pipeline_mode(batch.shape.mode)
        or not batch.members
        or submit.ext
        or any(not isinstance(op, _PREFILL_PIPE_ALLOWED_OPS) for op in submit.ops)
        or any(m.chained is not None for m in batch.members)
    ):
        return None
    if batch.step_ext_bytes:
        if registry is None or not registry.prefill_safe(
            batch.ext[: batch.step_ext_bytes]
        ):
            return None
    all_slots: set[int] = set()
    non_map_op_slots: set[int] = set()
    release_or_save_slots: set[int] = set()
    for op in submit.ops:
        s = op.slot_ref.slot
        all_slots.add(s)
        if not isinstance(op, c.MapPagesOp):
            non_map_op_slots.add(s)
            if isinstance(op, (c.ReleaseOp, c.SaveOp)):
                release_or_save_slots.add(s)
    non_sample_members: set[int] = set()
    for m in batch.members:
        s = m.slot_ref.slot
        all_slots.add(s)
        if not (m.flags & p.MEMBER_FLAG_SAMPLE):
            non_sample_members.add(s)
    return _PrefillPipeInfo(
        all_slots=frozenset(all_slots),
        non_map_op_slots=frozenset(non_map_op_slots),
        reusable_slots=frozenset(non_sample_members - release_or_save_slots),
    )


def _can_prefill_pipe_overlap(
    prev: _PrefillPipeInfo, curr: _PrefillPipeInfo
) -> bool:
    """Allow disjoint ops/members and same-slot non-sampling ChunkedPrefill continuation."""
    if not curr.non_map_op_slots.isdisjoint(prev.all_slots):
        return False
    shared = curr.all_slots & prev.all_slots
    return not shared or shared.issubset(prev.reusable_slots)


def _peek_ops_only_overlap_slots(raw: bytes | memoryview) -> frozenset[int] | None:
    """Return touched slots when ``raw`` is an ops-only Release/MapPages ticket."""
    try:
        submit = c.decode_step_submit(raw)
    except Exception:
        return None
    if (
        submit.step is not None
        or submit.ext
        or not submit.ops
        or any(not isinstance(op, (c.ReleaseOp, c.MapPagesOp)) for op in submit.ops)
    ):
        return None
    return frozenset(op.slot_ref.slot for op in submit.ops)


class SlaveListener:
    """Unix domain socket listener for standalone Keel engine slave processes."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._bind()
            self._bound = self._path.lstat()
            self._sock.listen(1)
        except BaseException:
            self._sock.close()
            raise

    def _bind(self) -> None:
        path = str(self._path)
        try:
            self._sock.bind(path)
            return
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
        try:
            previous = self._path.lstat()
            if stat.S_ISSOCK(previous.st_mode):
                # Share the inode guard with Rust. A datagram probe cannot
                # consume the single accept of a live stream listener.
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as probe:
                    key = f"keel-reclaim-{previous.st_dev}-{previous.st_ino}"
                    probe.bind(b"\0" + key.encode())
                    if probe.connect_ex(path) == errno.ECONNREFUSED and os.path.samestat(
                        previous, self._path.lstat()
                    ):
                        self._path.unlink()
        except FileNotFoundError:
            pass
        self._sock.bind(path)

    def accept(self) -> SlaveConn:
        conn_sock, _ = self._sock.accept()
        return SlaveConn.from_socket(conn_sock)

    def close(self) -> None:
        if self._sock.fileno() < 0:
            return
        try:
            if os.path.samestat(self._bound, self._path.lstat()):
                self._path.unlink()
        except FileNotFoundError:
            pass
        finally:
            self._sock.close()


class SlaveConn:
    """Slave-side dual-channel IPC connection matching `keel_engine::SlaveConn`."""

    def __init__(self, control_sock: socket.socket) -> None:
        _, uid, _ = struct.unpack(
            "3i", control_sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        if uid != os.getuid():
            control_sock.close()
            raise PermissionError("unexpected engine peer")
        control_sock.set_inheritable(False)
        control_sock.setblocking(False)
        self._control = control_sock
        self._ring_fd = -1
        self._rings: SharedRings | None = None
        self._cmd_reader: RingReader | None = None
        self._evt_writer: RingWriter | None = None
        self._cmd_signal: EventFd | None = None
        self._evt_signal: EventFd | None = None
        self._closed = False

    @classmethod
    def from_env(cls) -> SlaveConn:
        raw = os.environ.get(ENGINE_FD_ENV)
        if raw is None:
            raise FileNotFoundError(f"environment variable {ENGINE_FD_ENV} is not set")
        try:
            raw_fd = int(raw)
        except ValueError as exc:
            raise ValueError(f"invalid {ENGINE_FD_ENV} value: {raw!r}") from exc
        sock = socket.socket(fileno=raw_fd)
        return cls(sock)

    @classmethod
    def from_socket(cls, sock: socket.socket) -> SlaveConn:
        return cls(sock)

    @property
    def rings_attached(self) -> bool:
        return self._rings is not None

    def attach_ring(self, cmd_capacity: int, evt_capacity: int, fds: list[int]) -> None:
        if len(fds) != 3:
            close_fds(fds)
            raise ValueError(f"AttachRing expected 3 fds, got {len(fds)}")
        shm_fd, cmd_fd, evt_fd = fds

        try:
            if self.rings_attached or any(
                os.readlink(f"/proc/self/fd/{fd}") != "anon_inode:[eventfd]"
                or os.get_blocking(fd)
                for fd in (cmd_fd, evt_fd)
            ):
                raise ValueError("invalid ring signals or duplicate attach")
        except Exception:
            close_fds(fds)
            raise
        try:
            shared = SharedRings.attach(
                shm_fd, cmd_capacity, evt_capacity, close_fd=True
            )
        except Exception:
            close_fds([cmd_fd, evt_fd])
            raise

        cmd_signal = EventFd(cmd_fd, owned=True)
        evt_signal = EventFd(evt_fd, owned=True)
        self._rings = shared
        self._cmd_signal = cmd_signal
        self._evt_signal = evt_signal
        self._ring_fd = cmd_signal.fd
        self._cmd_reader = RingReader(shared, commands=True, signal=evt_signal)
        self._evt_writer = RingWriter(shared, commands=False, signal=evt_signal)

    def _detach_ring(self) -> None:
        if self._cmd_signal is not None:
            self._cmd_signal.close()
            self._cmd_signal = None
            self._ring_fd = -1
        if self._evt_signal is not None:
            self._evt_signal.close()
            self._evt_signal = None
        if self._rings is not None:
            self._rings.close()
            self._rings = None
        self._cmd_reader = None
        self._evt_writer = None

    def drain_cmd_signal(self) -> int:
        if self._cmd_signal is None:
            return 0
        return self._cmd_signal.drain()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._detach_ring()
        self._control.close()


def _take(fds):
    owned = fds[:]
    fds.clear()
    return owned


def _check_host(fd, size, write):
    verify_sealed_memfd(fd, size, exact=True)
    if not fcntl.fcntl(fd, F_GET_SEALS) & F_SEAL_GROW:
        raise ValueError("mutable backing extent")
    mode = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE
    if mode == os.O_WRONLY or (write and mode != os.O_RDWR):
        raise ValueError("incompatible FD access")


class _PendingEventNotifier:
    """Daemon waiter that converts pending GPU event completion into asyncio wakeups.

    For real CUDA events, the main thread captures a dependency onto a dedicated
    waiter stream with a private CUDA event before handing that private event to
    the background thread. This avoids concurrent ``record``/``synchronize`` races
    on pooled engine events while delivering low-latency ``wake.set`` notifications
    on GPU completion (set ``KEEL_COORDINATOR_BLOCKING_EVENT_WAIT=1`` to enable
    ``blocking=True`` OS-interrupt event synchronization).
    """

    __slots__ = (
        "_cv",
        "_loop",
        "_wake",
        "_closed",
        "_wait_item",
        "_armed_source",
        "_error",
        "_wait_stream",
        "_free_wait_evs",
        "_blocking_sync",
        "_thread",
    )

    def __init__(self, loop: asyncio.AbstractEventLoop, wake: asyncio.Event) -> None:
        self._cv = threading.Condition(threading.Lock())
        self._loop = loop
        self._wake = wake
        self._closed = False
        self._wait_item: tuple[Any, Any, bool] | None = None
        self._armed_source: Any = None
        self._error: Exception | None = None
        self._wait_stream: Any = None
        self._free_wait_evs: deque[Any] = deque()
        self._blocking_sync = env_bool("KEEL_COORDINATOR_BLOCKING_EVENT_WAIT")
        self._thread = threading.Thread(
            target=self._run, name="keel-gpu-event-waiter", daemon=True
        )
        self._thread.start()

    def check_error(self) -> None:
        with self._cv:
            error = self._error
        if error is not None:
            raise RuntimeError("GPU completion wait failed") from error

    def arm(self, ev: Any) -> bool:
        """Arm wakeup for ``ev``. Returns True if ``ev`` has already completed."""
        self.check_error()
        if ev.query():
            return True
        with self._cv:
            if self._closed:
                return False
            if ev is self._armed_source:
                return False
            wait_ev = ev
            pooled = False
            if getattr(ev, "cuda_event", 0):
                import torch

                if self._wait_stream is None:
                    self._wait_stream = torch.cuda.Stream()
                priv_ev = (
                    self._free_wait_evs.popleft()
                    if self._free_wait_evs
                    else torch.cuda.Event(
                        enable_timing=False, blocking=self._blocking_sync
                    )
                )
                self._wait_stream.wait_event(ev)
                priv_ev.record(self._wait_stream)
                wait_ev = priv_ev
                pooled = True
            prev_item = self._wait_item
            if prev_item is not None and prev_item[2] and len(self._free_wait_evs) < 4:
                self._free_wait_evs.append(prev_item[1])
            self._armed_source = ev
            self._wait_item = (ev, wait_ev, pooled)
            self._cv.notify()
        return False

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._wait_item = None
            self._armed_source = None
            self._cv.notify_all()
        # An unresponsive driver must not block session shutdown indefinitely.
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._wait_item is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                source_ev, wait_ev, pooled = self._wait_item
                self._wait_item = None
            try:
                wait_ev.synchronize()
            except Exception as exc:
                with self._cv:
                    self._error = exc
                    self._closed = True
                    self._wait_item = self._armed_source = None
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._wake.set)
                return
            with self._cv:
                if pooled and len(self._free_wait_evs) < 4:
                    self._free_wait_evs.append(wait_ev)
                if self._armed_source is source_ev and self._wait_item is None:
                    self._armed_source = None
                closed = self._closed
            if not closed and not self._loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._wake.set)


class EngineCoordinator:
    _pending_prefill: bytes | None = None
    _async_tail: bytes | None = None
    _prefill_pool: ThreadPoolExecutor | None = None
    _prefill_wake: threading.Event | None = None
    _ordered_aux: frozenset[int] = frozenset()

    def __init__(
        self, engine, conn, control_timeout_s=30.0, poll_interval_s=0.05, spin_us=None
    ):
        self.engine = engine
        self.conn = conn
        self.timeout = control_timeout_s
        self.interval = poll_interval_s
        self.spin = (
            default_ipc_spin_us("KEEL_COORDINATOR_SPIN_US")
            if spin_us is None
            else max(0, int(spin_us))
        )
        self._small_batch_max_b = max(
            0, env_int("KEEL_COORDINATOR_SMALL_BATCH_MAX_B", 32)
        )
        if spin_us is None and self.spin == 0:
            self.small_batch_spin = 0
        else:
            default_spin = self.spin if spin_us is not None else max(self.spin, 450)
            self.small_batch_spin = max(
                0, env_int("KEEL_COORDINATOR_SMALL_BATCH_SPIN_US", default_spin)
            )
        self._hot_yield_every = max(
            1, env_int("KEEL_COORDINATOR_YIELD_EVERY", 64)
        )
        self._last_step_members = 0
        self.reader = p.ControlFrameReader(p.CTRL_KIND_REQUEST)
        self.state = p.SessionState.CONNECTED
        self.offer = None
        self.plan = None
        self.plan_id = None
        self.prefill_depth2 = False
        self.bindings = []
        self.buffers = {}
        self.buffer_generations = {}
        self.pending = deque()
        self.pending_bytes = 0
        self._deferred_records = deque()
        self.tasks = {}
        self._async_aux = {}
        self._pending_tp_aux = {}
        self._loop = None
        self._wake = None
        self.serve_oldest_aux = False
        self.cancelled = set()
        self.preparing = None
        self.last_rpc = 0
        self.last_ticket = 0
        self.active_ticket: int | None = None
        self.close_rpc = None
        self.request = False
        self.stopped = False
        self._session_active = False
        self._transition_failed = False
        self.depth = max(1, env_int("KEEL_PIPELINE_DEPTH", 2))

    def _reply(self, rpc, status, fds=(), **data):
        try:
            p.send_frame(
                self.conn._control,
                p.CTRL_KIND_REPLY,
                rpc,
                dict(status=status, **data),
                fds,
                self.timeout,
            )
        finally:
            close_fds(fds)

    def _deactivate(self, *, abort=False):
        if self._session_active:
            self._session_active = False
            try:
                if abort:
                    cancel = getattr(self.engine, "abort_pending_steps", None)
                    if callable(cancel):
                        cancel()
                self.engine.on_session_inactive()
            except Exception as exc:
                self._transition_failed = True
                raise RuntimeError(str(exc)) from exc

    def _shutdown(self, drain):
        if self._prefill_pool is not None:
            self._prefill_pool.shutdown()
            self._prefill_pool = None
        self._loop = self._wake = None
        # Detach local waiters without waiting for a shared compilation or
        # publishing another receipt to a closing connection.
        for ticket, fut in self._async_aux.items():
            if ticket not in self._ordered_aux:
                cancel = getattr(fut, "cancel_aux", None)
                if callable(cancel):
                    with contextlib.suppress(Exception):
                        cancel()
        try:
            self._deactivate(abort=not drain)
        finally:
            try:
                self.engine.shutdown(drain)
            finally:
                self.stopped = True
                self._async_aux.clear()
                self._pending_tp_aux.clear()
                self._ordered_aux = frozenset()
                self._pending_prefill = None
                self._async_tail = None
                self.tasks.clear()
                self.cancelled.clear()
                self._deferred_records.clear()
                self.pending.clear()
                self.pending_bytes = 0

    def _error(
        self,
        rpc,
        exc,
        *,
        fatal=False,
        domain=p.FaultDomain.NEGOTIATION,
        code=sc.FAULT_CODE_INVALID_ARGUMENT,
        mutation=p.MutationStatus.UNAPPLIED,
    ):
        if fatal:
            self.state = p.SessionState.CLOSED
            try:
                self._shutdown(False)
                self.bindings.clear()
                self.buffers.clear()
            except Exception:
                mutation = p.MutationStatus.INDETERMINATE
        detail = str(exc).encode()[:1024].decode(errors="ignore")
        err = p.StructuredFailure(
            domain, code, p.FaultScope.SESSION, False, mutation, detail
        )
        self._reply(rpc, "error", **err.to_dict())

    def _validate_binding(self, b, fds):
        b.validate()
        expected = b.expected_fd_count()
        if len(fds) != expected:
            raise ValueError(
                f"invalid binding FD count: expected {expected}, got {len(fds)}"
            )
        if (
            b.handle_kind.value not in self.plan["backing"]["handle_kinds"]
            or not 0 <= b.kind < len(self.offer["kv_kinds"])
            or b.rank < 0
            or not 0 < b.slot_count < 1 << 31
            or b.backing_extent >= 1 << 64
            or b.offset % b.alignment
            or not (b.access.read and b.access.write)
        ):
            raise ValueError("invalid binding")
        if any(
            (x.rank == b.rank and (x.kind == b.kind or x.region_id == b.region_id))
            or (
                x.region_id == b.region_id
                and (x.region_gen != b.region_gen or x.kind != b.kind)
            )
            for x in self.bindings
        ):
            raise ValueError("conflicting region binding")
        p.validate_non_overlapping_views(self.bindings + [b])
        kind = self.offer["kv_kinds"][b.kind]
        row = next((x for x in kind["ranks"] if x["rank"] == b.rank), None)
        if (
            not row
            or b.gpu_uuid != row.get("gpu_uuid")
            or b.coverage.value != kind["coverage"]
            or b.storage.value != kind["schema"].get("storage", "fixed")
            or b.part_ids != row["part_ids"]
            or b.dtype != row["dtype"]
            or b.packing != row["packing"]
            or b.alignment != kind["schema"].get("align", 1)
        ):
            raise ValueError("unoffered region geometry")
        if p.binding_sharding(b.sharding) != p.binding_sharding(kind["schema"]):
            raise ValueError("sharding mismatch")
        if b.storage == p.CacheStorage.FIXED and [x.len for x in b.placements] != [
            x["len"] for x in row["parts"]
        ]:
            raise ValueError("invalid part sizes")
        if b.backing.type == "shared_host_memfd":
            if (
                b.handle_kind != p.RegionHandleKind.SHARED_HOST_MEMFD
                or b.backing.len < b.backing_extent
            ):
                raise ValueError("invalid memfd length or type")
            _check_host(fds[0], b.backing.len, True)
        else:
            desc = IpcDesc.from_hex(b.backing.desc_hex)
            granularity = next(
                (x.get("alloc_granularity") for x in self.offer["memory"]["ranks"]
                 if x["rank"] == b.rank),
                None,
            )
            if (
                type(granularity) is not int or granularity <= 0
                or desc.alloc_len % granularity
                or (b.segmented is None and desc.len < b.backing_extent)
                or (b.segmented is not None and (
                    b.segmented.granularity % granularity
                    or desc.offset
                    or not b.segmented.planes
                    or desc.alloc_len != b.segmented.planes[0].base_len
                ))
                or b.backing.handle_kind != b.handle_kind
                or desc.kind != IpcKind.VMM
            ):
                raise ValueError("invalid VMM descriptor")

    def _prepare(self, req):
        purpose = p.PreparePurpose(req["purpose"])
        if (
            purpose == p.PreparePurpose.REATTACH
            and not self.plan["resources"]["requires_kv_preservation"]
        ):
            raise ValueError("preservation not negotiated")
        digest = binding_digest(self.bindings)
        if digest != req["binding_digest"]:
            raise ValueError("binding digest mismatch")
        expected = {
            (k["id"], r["rank"]) for k in self.offer["kv_kinds"] for r in k["ranks"]
        }
        if expected != {(b.kind, b.rank) for b in self.bindings}:
            raise ValueError("incomplete binding")
        actual = self.engine.prepare_ranks(purpose)
        ranks = {x["rank"]: x for x in self.offer["memory"]["ranks"]}
        if self.request and not ranks:
            ranks = {i: {} for i in range(self.plan["identity"]["world_size"])}
        if len(actual) != len(ranks) or {r["rank"] for r in actual} != ranks.keys():
            raise ValueError("partial TP prepare receipt")
        for r in actual:
            rank = r["rank"]
            if (
                r.get("gpu_uuid") != ranks[rank].get("gpu_uuid")
                or r["mapped_region_bytes"]
                != sum(b.backing_extent for b in self.bindings if b.rank == rank)
                or r["post_prepare_free_bytes"]
                < self.plan["resources"]["reserved_private_peak_bytes"]
            ):
                raise ValueError(f"invalid rank {rank} receipt")
        preserved = bool(actual) and all(r["preserved_kv"] for r in actual)
        if purpose == p.PreparePurpose.REATTACH and not preserved:
            raise ValueError("missing preservation receipt")
        shapes = intersect_shapes([r.get("captured_shapes") for r in actual])
        resources = self.plan["resources"]
        eager = []
        for s in self.plan["execution"].get("shapes", []):
            if s not in (shapes or []):
                if s in resources["allow_eager_fallback_shapes"]:
                    eager.append(s)
                elif resources["strict_graph_capture"]:
                    raise ValueError("missing strict graph shape")
        return dict(
            plan_id=self.plan_id,
            purpose=purpose.value,
            binding_digest=digest,
            preserved_kv=preserved,
            effective_limits=self.plan["limits"],
            captured_shapes=shapes,
            eager_fallback_shapes=eager,
            rank_receipts=actual,
        )

    def _check_freeze_tickets(self, slot):

        def touches(items):
            return any(item.slot_ref.slot == slot for item in items)

        for tag, raw in self.pending:
            if tag == sc.RING_TAG_STEP_DONE:
                done = c.decode_step_done(raw)
                if touches(done.results) or touches(done.op_statuses):
                    raise ValueError("unpublished completion for frozen slot")
        aux = [*self.tasks.values(), *(cmd for cmd, _ in self._pending_tp_aux.values())]
        for tag, _, raw in self._deferred_records:
            if tag == sc.RING_TAG_STEP_SUBMIT:
                submit = c.decode_step_submit(raw)
                if touches(submit.ops) or submit.step and touches(submit.step.members):
                    raise ValueError("deferred ticket for frozen slot")
            elif tag == sc.RING_TAG_AUX_SUBMIT:
                aux.append(c.decode_ring_message(tag, raw))
        aux.extend(getattr(job, "_cmd", None) for job in self._async_aux.values())
        for cmd in aux:
            if (cmd is not None and len(cmd.metadata) == 16
                    and self.engine.registry.lookup(cmd.task_schema_id, "aux")
                    == "std.constraint_prepare"
                    and struct.unpack_from("<I", cmd.metadata)[0] == slot):
                raise ValueError("unretired mask preparation for frozen slot")

    def _control(self, rpc, msg, fds):
        method = msg["method"]
        if (
            method not in ("bind_region", "attach_ring", "attach_buffer", "ext_call")
            and fds
        ):
            raise ValueError("unexpected descriptors")
        if method == "health":
            ok, detail = (
                (False, "preparing") if self.preparing else self.engine.health()
            )
            self._reply(
                rpc,
                "health_ok",
                ready=ok and self.state == p.SessionState.ACTIVE,
                session_state=self.state.value,
                detail=detail,
            )
            return
        if self.preparing or self.close_rpc:
            raise ValueError("mutation pending")
        if method == "shutdown":
            drain = msg["drain"]
            if not isinstance(drain, bool):
                raise ValueError("shutdown drain must be boolean")
            self.state = p.SessionState.DRAINING
            # A step engine's inactive hook consumes its pending receipt.
            # Keep it active until the ring has delivered the last ticket.
            if not drain or self.request:
                self._deactivate(abort=not drain)
            self.close_rpc = rpc
            self.drain = drain
            if self.request and self.drain:
                # The master waits for ACK and cannot issue another credit.
                for sid in list(self.engine.streams):
                    self.engine.dispatch(c.RequestCancel(sid, p.CancelReason.DRAIN))
            return
        if method == "hello" and self.offer is None:
            if (
                msg["protocol_version"] != p.PROTOCOL_VERSION
                or msg["core_schema_digest"] != p.CORE_SCHEMA_DIGEST
            ):
                self._error(
                    rpc,
                    ValueError("core schema mismatch"),
                    fatal=True,
                    code=sc.FAULT_CODE_SCHEMA_MISMATCH,
                )
                return
            if (
                not isinstance(msg["session_id"], list)
                or len(bytes(msg["session_id"])) != 16
            ):
                raise ValueError("invalid nonce")
            self.offer = self.engine.offer(msg["session_id"])
            validate_candidates(self.offer["extensions"])
            for k, n in self.offer["limits"].items():
                self.offer["limits"][k] = min(n, msg["limits"][k])
            self._reply(rpc, "offer", **self.offer)
            return
        if method == "select" and self.offer and self.plan is None:
            plan = msg["plan"]
            validate_plan(plan, self.offer)
            if type(msg["plan_id"]) is not int or not 0 < msg["plan_id"] < 1 << 64:
                raise ValueError("invalid plan id")
            self.engine.select(plan)
            self.plan = plan
            self.plan_id = msg["plan_id"]
            self.prefill_depth2 = any(
                d.get("namespace") == "vendor.keel"
                and d.get("name") == "prefill_depth2"
                and d.get("scope") == "step"
                for d in plan.get("extensions", ())
            )
            self.request = plan["execution"]["owner"] == "request"
            if self.request and getattr(self.engine, "_direct", None):
                self.engine = self.engine._direct
            self.state = p.SessionState.SELECTED
            self._reply(
                rpc,
                "selected",
                plan_id=self.plan_id,
                effective_limits=plan["limits"],
                extension_table=self.engine.registry.table,
            )
            return
        if not self.plan or (
            method in ("prepare", "activate", "attach_ring")
            and msg.get("plan_id") != self.plan_id
        ):
            raise ValueError("plan mismatch")
        if (
            method == "attach_ring"
            and self.state == p.SessionState.SELECTED
            and msg["plan_id"] == self.plan_id
        ):
            self.conn.attach_ring(msg["cmd_capacity"], msg["evt_capacity"], _take(fds))
            self.engine.set_output_limit(
                min(
                    self.conn._evt_writer.max_payload,
                    self.plan["limits"]["max_unconsumed_bytes"],
                )
            )
            self._reply(rpc, "ring_attached", plan_id=self.plan_id)
            return
        if not self.conn.rings_attached:
            raise ValueError("ring required")
        if method == "activate" and self.state == p.SessionState.PREPARED:
            if not self.engine.health()[0]:
                raise RuntimeError("engine unhealthy")
            # Activation may fail after a subset of TP ranks has started.
            self._session_active = True
            try:
                self.engine.on_session_active()
            except Exception as exc:
                raise RuntimeError(str(exc)) from exc
            self.state = p.SessionState.ACTIVE
            reg = {
                k: self.plan[k]
                for k in (
                    "identity",
                    "execution",
                    "roles",
                    "cache",
                    "movement",
                    "generation",
                    "aux",
                    "limits",
                )
            }
            reg.update(
                backing=self.plan["backing"]["ownership"],
                kv_kinds=self.offer["kv_kinds"],
                captured_shapes=self.prepared["captured_shapes"],
            )
            self._reply(
                rpc,
                "ready",
                plan_id=self.plan_id,
                session_id=self.offer["session_id"],
                registration=reg,
            )
            return
        if method == "ext_call":
            idx = msg["schema_id"]
            if type(idx) is not int:
                raise ValueError("invalid extension schema id")
            name = self.engine.registry.lookup(idx, "control")
            desc = self.engine.registry.table[idx - 1]["descriptor"]
            if (
                msg["mutating"] is not desc["control_mutating"]
                or len(fds) != desc["control_fd_arity"][0]
            ):
                raise ValueError("invalid control extension")
            elastic = desc in EXTENSIONS
            single = elastic and (
                desc["name"] in ("slot_freeze", "cut_receipt", "cut_receipt_fd")
                or desc["name"] == "slot_thaw" and "thaw_slot" in msg["params"]
            )
            if elastic and (self.state != p.SessionState.ACTIVE or self.request):
                raise ValueError("continuation requires an active Step session")
            if elastic and not single:
                if (
                    self.pending or self._deferred_records or self.tasks
                    or self._async_aux or self._pending_tp_aux
                    or self._engine_has_pending()
                    or self.conn._cmd_reader.has_data()
                ):
                    raise ValueError("continuation requires retired tickets")
            if elastic and desc["name"] in EXTENT_ACTIONS:
                body = extent_request(desc["name"], msg["params"], fds)
                if not any(
                    b.rank == body["rank"] and b.region_id == body["region_id"]
                    and b.region_gen == body["region_gen"] and b.segmented is not None
                    for b in self.bindings
                ):
                    raise ValueError("unknown or stale segmented region")
            if desc == EXTENSION:
                encode_portable(msg["params"], CONTROL_LIMIT)
            applied = False
            try:
                # The owner loop retains the pipeline tail and its completion.
                # Export reads the immutable bytes certified at freeze.
                if single and desc["name"] not in ("cut_receipt", "cut_receipt_fd"):
                    action = (
                        "freeze_slot" if desc["name"] == "slot_freeze" else "thaw_slot"
                    )
                    self._check_freeze_tickets(msg["params"][action]["slot"]["slot"])
                if elastic and desc["name"] == "resume_manifest_fd":
                    params = decode_import(msg["params"], fds[0])
                    result, out = self.engine.ext_call("std.resume_manifest", params, [])
                elif elastic and desc["name"] in ("cut_receipt", "cut_receipt_fd"):
                    result, out = self.engine.ext_call("std.cut_receipt", msg["params"], [])
                    if out:
                        close_fds(out)
                        raise ValueError("unexpected checkpoint descriptors")
                    if desc["name"] == "cut_receipt_fd":
                        result, out = encode_export(result)
                    else:
                        # Reject a large read-only probe before JSON expansion.
                        body = result["exported"]
                        state = body["state"]
                        if len(state) > INLINE_STATE_BYTES:
                            raise ValueError("UnsupportedCut: use cut_receipt_fd")
                        if isinstance(state, bytes):
                            result = dict(exported=dict(body, state=list(state)))
                else:
                    result, out = self.engine.ext_call(
                        name if elastic else desc["name"], msg["params"], _take(fds)
                    )
                applied = True
                if len(out) != desc["control_fd_arity"][1]:
                    close_fds(out)
                    raise ValueError("invalid control reply FD count")
                self._reply(rpc, "ext_reply", out, schema_id=idx, result=result)
            except Exception as exc:
                if elastic and (
                    applied or self._transition_failed
                    or getattr(self.engine, "_transport_failed", False)
                    or getattr(self.engine, "_elastic_failed", False)
                ):
                    detail = (
                        exc if getattr(exc, "code", None) == VmmQuarantineError.code
                        else RuntimeError("unconfirmed slot mutation")
                    )
                    self._error(
                        rpc, detail,
                        fatal=True, domain=p.FaultDomain.EXECUTION,
                        code=sc.FAULT_CODE_INTERNAL,
                        mutation=p.MutationStatus.INDETERMINATE,
                    )
                    return
                if elastic and str(exc).startswith("UnsupportedCut:"):
                    self._error(rpc, exc, domain=p.FaultDomain.EXECUTION,
                                code=sc.FAULT_CODE_UNSUPPORTED_FEATURE)
                    return
                if elastic and isinstance(
                    exc, (AttributeError, OverflowError, struct.error)
                ):
                    raise ValueError("invalid continuation payload") from exc
                raise
            return
        if method in ("detach_buffer", "unbind_region"):
            if (
                self.pending
                or self._deferred_records
                or self.tasks
                or self._async_aux
                or self._pending_tp_aux
                or self._engine_has_pending()
                or self.conn._cmd_reader.has_data()
                or getattr(self.engine, "streams", {})
            ):
                raise ValueError("drain required")
            if method == "detach_buffer":
                i = msg["buffer_id"]
                if self.buffers[i].generation != msg["generation"]:
                    raise ValueError("stale buffer")
                if not self._release_mapping(rpc, self.engine.detach_buffer, i):
                    return
                del self.buffers[i]
                self._reply(
                    rpc, "buffer_detached", buffer_id=i, generation=msg["generation"]
                )
            else:
                rid = msg["region_id"]
                if not any(
                    x.region_id == rid and x.region_gen == msg["region_gen"]
                    for x in self.bindings
                ):
                    raise ValueError("stale region")
                if self.state in (p.SessionState.ACTIVE, p.SessionState.PREPARED):
                    self.state = p.SessionState.DRAINING
                self._deactivate()
                if not self._release_mapping(rpc, self.engine.unbind_region, rid):
                    return
                self.bindings = [x for x in self.bindings if x.region_id != rid]
                self.state = p.SessionState.DRAINING
                self._reply(
                    rpc, "region_unbound", region_id=rid, region_gen=msg["region_gen"]
                )
            return
        if self.state != p.SessionState.SELECTED:
            raise ValueError("invalid session state")
        ownership = self.plan["backing"]["ownership"]
        if method == "bind_region" and ownership == "node_allocation":
            b = p.RegionBinding.from_dict(msg)
            self._validate_binding(b, fds)
            self.engine.bind_region(b, _take(fds))
            self.bindings.append(b)
            self._reply(
                rpc, "region_bound", region_id=b.region_id, region_gen=b.region_gen
            )
        elif method == "export_region" and ownership == "engine_export":
            if any(
                b.rank == msg["rank"]
                and (b.region_id == msg["region_id"] or b.kind == msg["kind"])
                for b in self.bindings
            ):
                raise ValueError("region already exported")
            b, out = self.engine.export_region(
                msg["region_id"], msg["region_gen"], msg["rank"], msg["kind"]
            )
            try:
                self._validate_binding(b, out)
                self.bindings.append(b)
                self._reply(rpc, "region_exported", _take(out), binding=b.to_dict())
            finally:
                close_fds(out)
        elif method == "attach_buffer":
            spec = p.AuxBufferAttach.from_dict(msg)
            if (
                len(fds) != 1
                or spec.buffer_id in self.buffers
                or spec.generation <= self.buffer_generations.get(spec.buffer_id, 0)
                or not spec.purpose
                or not spec.access.is_valid()
                or not spec.byte_len
            ):
                raise ValueError("invalid buffer")
            _check_host(fds[0], spec.byte_len, spec.access.write)
            self.engine.attach_buffer(spec, fds.pop())
            self.buffers[spec.buffer_id] = spec
            self.buffer_generations[spec.buffer_id] = spec.generation
            self._reply(
                rpc,
                "buffer_attached",
                buffer_id=spec.buffer_id,
                generation=spec.generation,
            )
        elif method == "prepare":
            self.preparing = (
                rpc,
                asyncio.create_task(asyncio.to_thread(self._prepare, msg)),
            )
        else:
            raise ValueError("unsupported transition")

    def _release_mapping(self, rpc, release, identifier):
        try:
            release(identifier)
        except Exception as exc:
            # A subset of TP ranks may already have dropped their mappings.
            self._error(
                rpc,
                exc,
                fatal=True,
                domain=p.FaultDomain.MEMORY,
                code=sc.FAULT_CODE_INTERNAL,
                mutation=p.MutationStatus.INDETERMINATE,
            )
            return False
        return True

    def _queue(self, msg):
        tag, data = c.encode_ring_message(msg)
        self._queue_raw(tag, data)

    def _queue_raw(self, tag, data):
        if len(data) > self.conn._evt_writer.max_payload:
            raise ValueError("oversized event")
        self.pending.append((tag, data))
        self.pending_bytes += len(data)

    def _wake_from_thread(self, _fut=None):
        if (signal := self._prefill_wake) is not None:
            signal.set()
            return
        loop, wake = self._loop, self._wake
        if loop is not None and wake is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(wake.set)

    def _watch_aux(self, fut):
        # The shared job may outlive both the ticket and its session.
        owner = weakref.ref(self)

        def wake(_):
            if (coordinator := owner()) is not None:
                coordinator._wake_from_thread()

        fut.add_done_callback(wake)

    def _engine_supports_persistent_pipe(self) -> bool:
        eng = self.engine
        eng_dict = getattr(eng, "__dict__", ())
        for name in (
            "submit_pipelined_steps_raw",
            "poll_pipelined_step_raw",
            "drain_pipelined_step_raw",
            "has_pending_step",
        ):
            if not (hasattr(type(eng), name) or name in eng_dict):
                return False
            if not callable(getattr(eng, name, None)):
                return False
        return True

    def _engine_has_pending(self) -> bool:
        if not self._engine_supports_persistent_pipe():
            return False
        fn = getattr(self.engine, "has_pending_step", None)
        return bool(fn()) if callable(fn) else False

    def _engine_pending_ready(self) -> bool:
        fn = getattr(self.engine, "is_pending_step_ready", None)
        return bool(fn()) if callable(fn) else True

    def _engine_pending_event(self) -> Any:
        eng = self.engine
        fn = getattr(eng, "pending_step_event", None)
        if callable(fn):
            ev = fn()
            if ev is not None:
                return ev
        for attr in ("_direct", "_rank0_engine"):
            sub = getattr(eng, attr, None)
            if sub is not None:
                sub_fn = getattr(sub, "pending_step_event", None)
                if callable(sub_fn):
                    ev = sub_fn()
                    if ev is not None:
                        return ev
        return None

    def _has_done_async_aux(self) -> bool:
        return any(f.done() for f in self._async_aux.values()) or any(
            f.done() for _, f in self._pending_tp_aux.values()
        )

    def _is_nonblocking_constraint_aux(self, cmd: c.AuxSubmit) -> bool:
        if cmd.flags or cmd.dependencies or cmd.input_slices or cmd.output_grants:
            return False
        engine = self.engine
        registry = getattr(engine, "registry", None)
        if registry is None:
            return False
        try:
            task_name = registry.lookup(cmd.task_schema_id, "aux")
        except Exception:
            return False
        if task_name not in (
            "std.constraint_compile",
            "std.constraint_prepare",
        ):
            return False
        if task_name == "std.constraint_compile" and callable(
            getattr(engine, "submit_compile_async", None)
        ):
            return True
        return callable(getattr(engine, "submit_aux_async", None)) or callable(
            getattr(getattr(engine, "_rank0_engine", None), "submit_aux_async", None)
        )

    def _local_engine(self):
        engine = self.engine
        return (
            getattr(engine, "_rank0_engine", None)
            or getattr(engine, "_direct", None)
            or engine
        )

    def _is_media_aux_cmd(self, cmd: c.AuxSubmit) -> bool:
        registry = getattr(self.engine, "registry", None)
        if registry is None:
            return False
        try:
            return (
                registry.lookup(cmd.task_schema_id, "aux")
                == "vendor.deepseek_v41.media"
            )
        except Exception:
            return False

    def _is_nonblocking_media_aux(self, cmd: c.AuxSubmit) -> bool:
        """Return True when ``cmd`` encodes media on its own Vision CUDA stream."""
        if (
            cmd.flags
            or cmd.dependencies
            or cmd.output_grants
            or not cmd.input_slices
            or not self._is_media_aux_cmd(cmd)
        ):
            return False
        local = self._local_engine()
        active_vision = getattr(local, "_active_vision", None)
        vis = active_vision() if callable(active_vision) else None
        return (
            vis is not None
            and getattr(vis, "_vision_stream", None) is not None
            and callable(getattr(vis, "start_prepare_batch", None))
            and callable(getattr(vis, "finish_prepare_batch", None))
        )

    def _run_aux_with_ticket(self, cmd, cancelled=False, *, kickoff=False):
        prev_ticket = self.active_ticket
        self.active_ticket = cmd.ticket
        res = (
            self.engine.run_aux(cmd, cancelled, kickoff=True)
            if kickoff
            else self.engine.run_aux(cmd, cancelled)
        )
        self.active_ticket = prev_ticket
        return res

    def _retire_async_aux_ticket(self, ticket: int) -> None:
        fut = self._async_aux.pop(ticket)
        if ticket in self._ordered_aux:
            self._ordered_aux -= {ticket}
        was_cancelled = ticket in self.cancelled
        self.cancelled.discard(ticket)
        res = fut.result()
        if not isinstance(res, c.AuxDone) or res.ticket != ticket:
            raise ValueError("unexpected async aux receipt")
        if was_cancelled:
            res = c.AuxDone(
                res.ticket,
                res.readers_released,
                [
                    c.AuxItemResult(
                        item.artifact_id,
                        p.AuxItemStatus.CANCELLED,
                        0,
                        0,
                        0,
                    )
                    for item in res.items
                ],
                res.ext,
            )
        self._queue(res)

    def _drain_pending_tp_aux(
        self,
        *,
        tickets: set[int] | None = None,
        media_artifact_ids: set[bytes] | None = None,
        all_media: bool = False,
    ) -> None:
        if not self._pending_tp_aux:
            return
        to_drain: list[int] = []
        for ticket, (pending_cmd, _) in self._pending_tp_aux.items():
            if (tickets is not None and ticket in tickets) or (
                self._is_media_aux_cmd(pending_cmd)
                and (
                    all_media
                    or (
                        media_artifact_ids is not None
                        and any(
                            k.artifact_id in media_artifact_ids
                            for k in pending_cmd.artifact_keys
                        )
                    )
                )
            ):
                to_drain.append(ticket)
        for ticket in to_drain:
            pending_cmd, fut = self._pending_tp_aux.pop(ticket)
            if fut is not None:
                fut.result()
            was_cancelled = ticket in self.cancelled
            self.cancelled.discard(ticket)
            self._queue(self._run_aux_with_ticket(pending_cmd, was_cancelled))

    def _drain_pending_aux_for_cmd(self, cmd: c.AuxSubmit) -> None:
        dep_tickets = sorted(set(cmd.dependencies)) if cmd.dependencies else []
        for dep in dep_tickets:
            if dep in self._async_aux:
                self._retire_async_aux_ticket(dep)
            elif dep in self._pending_tp_aux:
                self._drain_pending_tp_aux(tickets={dep})
            elif dep in self.tasks:
                dep_cmd = self.tasks.pop(dep)
                self._drain_pending_aux_for_cmd(dep_cmd)
                self._queue(
                    self._run_aux_with_ticket(dep_cmd, dep in self.cancelled)
                )
                self.cancelled.discard(dep)
        is_media = self._is_media_aux_cmd(cmd)
        if not is_media:
            return
        self._drain_pending_tp_aux(
            media_artifact_ids=(
                {k.artifact_id for k in cmd.artifact_keys}
                if cmd.input_slices
                else None
            ),
            all_media=not cmd.input_slices,
        )

    def _drain_async_aux(self, *, local_only=False) -> bool:
        progressed = False
        if self._async_aux:
            done_tickets = [
                t for t, f in self._async_aux.items()
                if (not local_only or t not in self._ordered_aux) and f.done()
            ]
            for t in done_tickets:
                self._retire_async_aux_ticket(t)
                progressed = True
        if not local_only and self._pending_tp_aux:
            done_tickets = [t for t, (_, f) in self._pending_tp_aux.items() if f.done()]
            for t in done_tickets:
                cmd, _ = self._pending_tp_aux.pop(t)
                was_cancelled = t in self.cancelled
                self.cancelled.discard(t)
                self._queue(self._run_aux_with_ticket(cmd, was_cancelled))
                progressed = True
        return progressed

    def _drain_pending(self) -> bool:
        writer = self.conn._evt_writer
        while self.pending:
            tag, data = self.pending[0]
            if not writer.try_push(tag, 0, data):
                return False
            self.pending.popleft()
            self.pending_bytes -= len(data)
        return True

    def _cancel_local_aux(self, ticket):
        receipt = self._async_aux.get(ticket)
        cancel = getattr(receipt, "cancel_aux", None)
        if callable(cancel):
            result = cancel()
            if result is not None:
                if not isinstance(result, c.AuxDone) or result.ticket != ticket:
                    raise ValueError("unexpected cancelled aux receipt")
                self._async_aux.pop(ticket)
                if ticket in self._ordered_aux:
                    self._ordered_aux -= {ticket}
                self._queue(result)
                return
        if ticket in self.tasks or receipt is not None:
            self.cancelled.add(ticket)

    def _track_aux(self, ticket, fut, ordered):
        if fut.done():
            result = fut.result()
            if not isinstance(result, c.AuxDone) or result.ticket != ticket:
                raise ValueError("unexpected async aux receipt")
            self._queue(result)
        else:
            if ordered:
                self._ordered_aux |= {ticket}
            self._async_aux[ticket] = fut
            self._watch_aux(fut)

    def _local_constraint_submit(self):
        engine = self.engine
        if hasattr(type(engine), "local_constraint_submit"):
            return engine.local_constraint_submit
        return getattr(engine, "submit_aux_async", None)

    def _submit_async_aux(self, cmd, local_submit=None, *, ordered=False):
        submit = local_submit or getattr(self.engine, "submit_aux_async", None)
        if submit is None:
            submit = getattr(self.engine, "submit_compile_async", None)
        fut = submit(cmd) if callable(submit) else None
        if fut is None:
            return False
        self._track_aux(cmd.ticket, fut, ordered)
        return True

    def _pump_prefill_aux(self, stop, wake, submit, active):
        # Only a contiguous prefix of independent commands may pass the GPU work.
        # Keep the first barrier in the FIFO for the engine thread.
        queue = self._deferred_records
        limit = self.plan["limits"].get("max_aux_tasks", 0)
        while True:
            wake.clear()
            if stop.is_set():
                return
            self._drain_async_aux(local_only=True)
            if not self._drain_pending():
                wake.wait(0.001)
                continue
            if submit is None:
                if not self._async_aux:
                    return
                wake.wait()
                continue
            if not queue:
                queue.extend(self.conn._cmd_reader.try_pop_many_raw(1))
                if not queue:
                    wake.wait(0.001)
                    continue
            tag, flags, raw = queue[0]
            if flags or tag not in (sc.RING_TAG_AUX_SUBMIT, sc.RING_TAG_AUX_CANCEL):
                submit = None
                continue
            cmd = c.decode_ring_message(tag, raw)
            if isinstance(cmd, c.AuxCancel):
                if (
                    cmd.ticket in self._pending_tp_aux
                    or cmd.ticket in self._ordered_aux
                    or cmd.ticket in self.tasks
                ):
                    submit = None
                    continue
                self._cancel_local_aux(cmd.ticket)
            elif not self._can_overlap_constraint(cmd, active):
                submit = None
                continue
            elif (
                len(self.tasks) + len(self._async_aux) + len(self._pending_tp_aux)
                >= limit
            ):
                if not self._async_aux:
                    return
                wake.wait()
                continue
            else:
                if cmd.ticket <= self.last_ticket:
                    raise ValueError("duplicate ticket")
                self.engine.registry.decode(cmd.ext, "aux")
                if not self._submit_async_aux(cmd, submit):
                    submit = None
                    continue
                self.last_ticket = cmd.ticket
            queue.popleft()

    def _can_overlap_constraint(self, cmd, active):
        if cmd.flags or cmd.dependencies or cmd.input_slices or cmd.output_grants:
            return False
        name = self.engine.registry.lookup(cmd.task_schema_id, "aux")
        if name == "std.constraint_compile":
            return True
        if (
            name != "std.constraint_prepare"
            or len(cmd.metadata) != 16
            or active is None
        ):
            return False
        # A prepare reads the slot cursor, including its generation.
        slot = struct.unpack_from("<I", cmd.metadata)[0]
        for raw in active:
            batch = c.decode_step_submit(raw)
            if any(op.slot_ref.slot == slot for op in batch.ops) or (
                batch.step and any(m.slot_ref.slot == slot for m in batch.step.members)
            ):
                return False
        return True

    def _prefill_call(self, fn, steps=(), *, read=True):
        # Lend both SPSC endpoints exclusively for the duration of the engine
        # call. CUDA, TP and control/teardown stay on the coordinator thread.
        submit = self._local_constraint_submit() if read else None
        if not callable(submit) and not self._async_aux:
            return fn(steps) if steps else fn()
        if self._prefill_pool is None:
            self._prefill_pool = ThreadPoolExecutor(1, thread_name_prefix="keel-aux")
        # A persistent Decode may retire inside the first Prefill launch.
        # Unknown predecessor slots permit only slot-independent work.
        if self._pending_prefill is not None:
            active = (self._pending_prefill, *steps)
        elif steps and self._engine_has_pending():
            active = (self._async_tail, *steps) if self._async_tail else None
        else:
            active = tuple(steps)
        stop = threading.Event()
        wake = self._prefill_wake = threading.Event()
        pump = self._prefill_pool.submit(
            self._pump_prefill_aux, stop, wake, submit, active
        )
        try:
            return fn(steps) if steps else fn()
        finally:
            stop.set()
            wake.set()
            self._prefill_wake = None
            pump.result()

    def _after_prefill(self, pending=None):
        self._async_tail = None
        self._pending_prefill = pending

    def _drain_steps(self, *, read=False):
        if self._pending_prefill is None:
            self._async_tail = None
            return self.engine.drain_pipelined_step_raw()
        done = self._prefill_call(self.engine.drain_pipelined_step_raw, read=read)
        self._after_prefill()
        return done

    def _data(self):
        reader = self.conn._cmd_reader
        limits = self.plan["limits"]
        engine = self.engine
        has_pipe = not self.request and self._engine_supports_persistent_pipe()
        registry = getattr(engine, "registry", None)
        aux_done_start = self._drain_async_aux()
        if self.request:
            if engine.error:
                raise engine.error
            while (
                not engine.events.empty()
                and self.pending_bytes < limits["max_unconsumed_bytes"]
            ):
                self._queue(engine.events.get_nowait())
            if engine.events.empty() and getattr(engine, "_cache_gap", False):
                self._queue(engine.cache_event())
                engine._cache_gap = False

        if aux_done_start and not self._drain_pending():
            return False
        polled_done = False
        if has_pipe and engine.has_pending_step():
            if self._pending_prefill is not None:
                done = self._prefill_call(engine.poll_pipelined_step_raw)
                self._after_prefill(
                    self._pending_prefill if engine.has_pending_step() else None
                )
            else:
                done = engine.poll_pipelined_step_raw()
            for raw_done in done:
                self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                polled_done = True

        if not self._drain_pending():
            return False
        max_pop = min(32, self.depth, limits["max_unretired_tickets"] or 1)
        if self._deferred_records:
            records = []
            while self._deferred_records and len(records) < max_pop:
                records.append(self._deferred_records.popleft())
            if len(records) < max_pop:
                extra = reader.try_pop_many_raw(max_pop - len(records))
                if extra:
                    records.extend(extra)
        else:
            records = reader.try_pop_many_raw(max_pop)
        if (
            not has_pipe
            and not self.request
            and records
            and len(records) < max_pop
            and not self._deferred_records
            and records[-1][0] == sc.RING_TAG_STEP_SUBMIT
            and records[-1][1] == 0
        ):
            last_mode = _peek_step_mode(records[-1][2])
            if (
                self.plan["execution"].get("device_cursor_resolution")
                and last_mode in (p.ExecMode.SPEC_DRAFT, p.ExecMode.SPEC_VERIFY)
            ) or (self.prefill_depth2 and is_prefill_pipeline_mode(last_mode)):
                # Non-persistent engines only overlap tickets popped in the same call.
                extra = reader.try_pop_many_raw(max_pop - len(records))
                if extra:
                    records.extend(extra)
        steps: list[bytes] = []
        prefill_info: _PrefillPipeInfo | None = None

        def flush(*, drain=False, drain_engine=False, prefill_end=None) -> bool:
            nonlocal prefill_info
            if steps:
                self.active_ticket = p.WIRE_U64.unpack_from(steps[0])[0]
                if prefill_info is not None or prefill_end is not None:
                    done = self._prefill_call(
                        engine.submit_pipelined_steps_raw
                        if has_pipe
                        else engine.run_batches_raw_pipelined,
                        steps,
                        read=prefill_end == len(records),
                    )
                    self._after_prefill(
                        steps[-1] if has_pipe and engine.has_pending_step() else None
                    )
                    for raw_done in done:
                        self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                elif has_pipe:
                    # Keep the immutable tail by reference. Inspect slots only
                    # if a prepare can race its retirement.
                    self._async_tail = steps[-1]
                    for raw_done in engine.submit_pipelined_steps_raw(steps):
                        self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                else:
                    for raw_done in engine.run_batches_raw_pipelined(steps):
                        self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                self.active_ticket = None
                steps.clear()
            if has_pipe and drain_engine and engine.has_pending_step():
                for raw_done in self._drain_steps(read=prefill_end == len(records)):
                    self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
            prefill_info = None
            return self._drain_pending() if drain else True

        def defer_from(start_idx: int) -> None:
            for item in reversed(records[start_idx:]):
                self._deferred_records.appendleft(item)

        for idx, (tag, flags, raw) in enumerate(records):
            if flags or not tag & 1:
                raise ValueError("invalid command record")
            if tag == sc.RING_TAG_STEP_SUBMIT and not self.request:
                mode, mcount = _peek_step_mode_and_members(raw)
                if mcount > 0:
                    self._last_step_members = mcount
                if is_async_pipeline_mode(mode):
                    if (
                        prefill_info is not None or self._pending_prefill is not None
                    ) and not flush(drain=True, drain_engine=True):
                        defer_from(idx)
                        return False
                    ticket = p.WIRE_U64.unpack_from(raw)[0]
                    if ticket <= self.last_ticket:
                        raise ValueError("duplicate ticket")
                    self.last_ticket = ticket
                    steps.append(raw)
                    continue
                # The pump must see already-popped commands before reading the ring.
                if (
                    mode is not None and idx + 1 < len(records)
                    and records[idx + 1][0] in (
                        sc.RING_TAG_AUX_SUBMIT, sc.RING_TAG_AUX_CANCEL
                    )
                ):
                    defer_from(idx + 1)
                    del records[idx + 1:]
                if self.prefill_depth2 and is_prefill_pipeline_mode(mode):
                    info = _peek_prefill_pipeline_info(raw, registry=registry)
                    if steps and prefill_info is None and not flush(
                        drain=True, drain_engine=True
                    ):
                        defer_from(idx)
                        return False
                    if prefill_info is not None:
                        if info is not None and _can_prefill_pipe_overlap(
                            prefill_info, info
                        ):
                            ticket = p.WIRE_U64.unpack_from(raw)[0]
                            if ticket <= self.last_ticket:
                                raise ValueError("duplicate ticket")
                            self.last_ticket = ticket
                            steps.append(raw)
                            if not flush(
                                drain=True, drain_engine=not has_pipe, prefill_end=idx + 1
                            ):
                                defer_from(idx + 1)
                                return False
                            if has_pipe:
                                prefill_info = info
                            continue
                        if not flush(drain=True, drain_engine=True):
                            defer_from(idx)
                            return False
                    ticket = p.WIRE_U64.unpack_from(raw)[0]
                    if ticket <= self.last_ticket:
                        raise ValueError("duplicate ticket")
                    self.last_ticket = ticket
                    steps.append(raw)
                    if info is not None and (has_pipe or idx + 1 < len(records)):
                        prefill_info = info
                    elif not flush(drain=True, drain_engine=True, prefill_end=idx + 1):
                        defer_from(idx + 1)
                        return False
                elif mode is None and self.prefill_depth2:
                    active_pf_info = prefill_info
                    if (
                        active_pf_info is None
                        and not steps
                        and has_pipe
                        and self._pending_prefill is not None
                        and engine.has_pending_step()
                    ):
                        active_pf_info = _peek_prefill_pipeline_info(
                            self._pending_prefill, registry=registry
                        )
                    ops_slots = (
                        _peek_ops_only_overlap_slots(raw)
                        if active_pf_info is not None
                        else None
                    )
                    if (
                        active_pf_info is not None
                        and ops_slots is not None
                        and ops_slots.isdisjoint(active_pf_info.all_slots)
                    ):
                        ticket = p.WIRE_U64.unpack_from(raw)[0]
                        if ticket <= self.last_ticket:
                            raise ValueError("duplicate ticket")
                        self.last_ticket = ticket
                        steps.append(raw)
                        if not flush(
                            drain=True, drain_engine=True, prefill_end=idx + 1
                        ):
                            defer_from(idx + 1)
                            return False
                        continue
                    if not flush(drain=True, drain_engine=True):
                        defer_from(idx)
                        return False
                    ticket = p.WIRE_U64.unpack_from(raw)[0]
                    if ticket <= self.last_ticket:
                        raise ValueError("duplicate ticket")
                    self.last_ticket = ticket
                    steps.append(raw)
                    if not flush(drain=True, drain_engine=True):
                        defer_from(idx + 1)
                        return False
                else:
                    # Synchronous tickets (MIXED, ops-only, or unnegotiated Prefill)
                    # must never bundle into a multi-ticket pipelined batch: drain any
                    # prior async step, then execute individually and immediately try
                    # to publish STEP_DONE. If the event ring is full, defer remaining
                    # popped records rather than executing another step behind it.
                    if not flush(drain=True, drain_engine=True):
                        defer_from(idx)
                        return False
                    ticket = p.WIRE_U64.unpack_from(raw)[0]
                    if ticket <= self.last_ticket:
                        raise ValueError("duplicate ticket")
                    self.last_ticket = ticket
                    steps.append(raw)
                    if not flush(
                        drain=True, drain_engine=True,
                        prefill_end=idx + 1 if mode is not None else None,
                    ):
                        defer_from(idx + 1)
                        return False
                continue
            cmd = c.decode_ring_message(tag, raw)
            if isinstance(cmd, c.AuxCancel):
                # Detached CPU work owns no borrowed slices. Retire it now so
                # slow schema compilation cannot hold the replica's aux credit.
                if cmd.ticket in self._pending_tp_aux:
                    pending_cmd, _ = self._pending_tp_aux.pop(cmd.ticket)
                    self._queue(self._run_aux_with_ticket(pending_cmd, True))
                    continue
                self._cancel_local_aux(cmd.ticket)
                continue
            constraint = isinstance(cmd, c.AuxSubmit) and (
                self._is_nonblocking_constraint_aux(cmd)
            )
            media_overlap = isinstance(cmd, c.AuxSubmit) and (
                not constraint and self._is_nonblocking_media_aux(cmd)
            )
            overlap = constraint or media_overlap
            if constraint:
                if steps and not flush(drain=True):
                    defer_from(idx)
                    return False
                active = ()
                if has_pipe and engine.has_pending_step():
                    tail = self._pending_prefill or self._async_tail
                    active = (tail,) if tail else None
                overlap = self._can_overlap_constraint(cmd, active)
            if (steps or not overlap) and not flush(drain=True, drain_engine=not overlap):
                defer_from(idx)
                return False
            if isinstance(cmd, (c.TransferCommand, c.AuxSubmit)):
                if cmd.ticket <= self.last_ticket:
                    raise ValueError("duplicate ticket")
                self.last_ticket = cmd.ticket
            if isinstance(cmd, c.TransferCommand):
                self._queue(
                    c.TransferResult(
                        cmd.ticket,
                        cmd.transfer_id,
                        cmd.op,
                        p.TransferStatus.DECLINED,
                        0,
                        cmd.manifest_digest,
                        0,
                    )
                )
            elif isinstance(cmd, c.AuxSubmit):
                in_flight_aux = (
                    len(self.tasks) + len(self._async_aux) + len(self._pending_tp_aux)
                )
                if in_flight_aux >= limits["max_aux_tasks"] or any(
                    x >= cmd.ticket for x in cmd.dependencies
                ):
                    self._queue(engine.run_aux(cmd, True))
                else:
                    registry.lookup(cmd.task_schema_id, "aux")
                    registry.decode(cmd.ext, "aux")
                    local_submit = (
                        self._local_constraint_submit()
                        if self._pending_prefill is not None else None
                    )
                    if (
                        cmd.dependencies
                        and not self.plan["aux"]["independent_execution"]
                    ):
                        self._drain_pending_aux_for_cmd(cmd)
                    has_pending_dep = bool(
                        cmd.dependencies
                        and (
                            set(cmd.dependencies)
                            & (
                                self._async_aux.keys()
                                | self._pending_tp_aux.keys()
                                | self.tasks.keys()
                            )
                        )
                    )
                    if has_pending_dep or not self._submit_async_aux(
                        cmd, local_submit, ordered=not constraint
                    ):
                        rank0 = getattr(engine, "_rank0_engine", None)
                        if constraint and not callable(
                            getattr(engine, "submit_aux_async", None)
                        ) and callable(getattr(rank0, "submit_aux_async", None)):
                            # Non-shared TP tasks must launch and retire on all ranks.
                            engine.run_aux(replace(cmd, flags=1))
                            fut = getattr(rank0, "_inflight_constraint_aux", {}).get(
                                cmd.ticket
                            )
                            if fut is None or fut.done():
                                self._queue(engine.run_aux(cmd))
                            else:
                                self._pending_tp_aux[cmd.ticket] = (cmd, fut)
                                self._watch_aux(fut)
                        elif constraint:
                            # A declined local submission is an ordered command.
                            if has_pipe and engine.has_pending_step():
                                for raw_done in self._drain_steps():
                                    self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                            self._queue(engine.run_aux(cmd))
                        elif media_overlap:
                            self._drain_pending_aux_for_cmd(cmd)
                            kickoff_done = self._run_aux_with_ticket(
                                cmd, False, kickoff=True
                            )
                            local = self._local_engine()
                            inflight = getattr(local, "_inflight_media_aux", None)
                            entry = (
                                inflight.get(cmd.ticket)
                                if inflight is not None
                                else None
                            )
                            if entry is None:
                                self._queue(kickoff_done)
                            elif (
                                entry.wait_future is None
                                or entry.wait_future.done()
                            ):
                                self._queue(self._run_aux_with_ticket(cmd, False))
                            else:
                                self._pending_tp_aux[cmd.ticket] = (
                                    cmd,
                                    entry.wait_future,
                                )
                                self._watch_aux(entry.wait_future)
                        elif self.plan["aux"]["independent_execution"]:
                            self.tasks[cmd.ticket] = cmd
                        else:
                            self._drain_pending_aux_for_cmd(cmd)
                            # Ordered operations must retire before reuse of artifacts.
                            self._queue(self._run_aux_with_ticket(cmd))
                if not self._drain_pending():
                    defer_from(idx + 1)
                    return False
            elif self.request:
                if self.close_rpc and isinstance(cmd, c.RequestStart):
                    self._queue(
                        c.RequestDecision(
                            cmd.stream_id,
                            False,
                            p.StructuredFailure(
                                p.FaultDomain.EXECUTION,
                                sc.FAULT_CODE_BUSY,
                                p.FaultScope.STREAM,
                                True,
                                p.MutationStatus.UNAPPLIED,
                                "draining",
                            ),
                        )
                    )
                    continue
                reply = engine.dispatch(cmd)
                if reply is not None:
                    self._queue(reply)
            elif isinstance(cmd, c.CacheSync):
                if cmd.op != p.CacheSyncOp.ACK_SEQUENCE:
                    self._queue(
                        c.CacheEvent(
                            cmd.feed_incarnation,
                            cmd.after_sequence + 1,
                            p.CacheEventKind.RESET,
                            p.CacheMedium.DEVICE,
                            True,
                            0,
                            0,
                            None,
                            cmd.scope,
                            "managed",
                        )
                    )
            else:
                raise ValueError("unexpected command family")
        if not flush(
            drain=True,
            prefill_end=len(records) if prefill_info is not None else None,
        ):
            return False
        if self.tasks:
            # Dependencies always refer to smaller tickets. The oldest pending
            # task is ready and may be bypassed by at most one independent task.
            if has_pipe and engine.has_pending_step():
                for raw_done in self._drain_steps(read=True):
                    self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
            oldest = next(iter(self.tasks))
            ticket = oldest
            if self.plan["aux"]["independent_execution"] and not self.serve_oldest_aux:
                pending_keys = (
                    self.tasks.keys()
                    | self._async_aux.keys()
                    | self._pending_tp_aux.keys()
                )
                ticket = next(
                    (
                        i
                        for i in reversed(self.tasks)
                        if not pending_keys & set(self.tasks[i].dependencies)
                    ),
                    oldest,
                )
            self.serve_oldest_aux = ticket != oldest
            task_cmd = self.tasks.pop(ticket)
            self._drain_pending_aux_for_cmd(task_cmd)
            self._queue(
                self._run_aux_with_ticket(task_cmd, ticket in self.cancelled)
            )
            self.cancelled.discard(ticket)
        aux_done = self._drain_async_aux() or aux_done_start
        self._drain_pending()
        return bool(
            records
            or polled_done
            or self._deferred_records
            or self.tasks
            or aux_done
            or self.pending
            or (self.request and not engine.events.empty())
        )

    def _drive_data(self):
        return self._run_engine_call(self._data)

    def _run_engine_call(self, fn):
        # A TP worker losing its socket is a failed engine step. Only an EOF
        # from the master control socket represents a normal client departure.
        try:
            return fn()
        except Exception as exc:
            # The parent can terminate this process as soon as the connection
            # closes. Record structured request-free diagnostics first.
            active_ticket = self.active_ticket
            self.active_ticket = None
            diag_ticket = (
                active_ticket if active_ticket is not None else self.last_ticket
            )
            payload = emit_failure_diagnostic(
                exc,
                event="engine.step_failure",
                ticket=diag_ticket,
                active_ticket=active_ticket,
                engine=self.engine,
            )
            frames = payload.get("frames") or []
            site = (
                f"{frames[-1][0]}:{frames[-1][1]}:{frames[-1][2]}"
                if frames
                else "unknown"
            )
            with contextlib.suppress(BaseException):
                print(
                    f"keel engine step failure pid={os.getpid()} "
                    f"ticket={diag_ticket} active_ticket={active_ticket} "
                    f"type={type(exc).__name__} site={site}",
                    file=sys.stderr,
                    flush=True,
                )
            with contextlib.suppress(BaseException):
                exc._keel_diag_emitted = True  # type: ignore[attr-defined]
            if isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                wrapped = RuntimeError("engine worker connection lost during step")
                with contextlib.suppress(BaseException):
                    wrapped._keel_diag_emitted = True  # type: ignore[attr-defined]
                raise wrapped from exc
            raise

    async def serve(self):
        from .worker_gc import FULL_INTERVAL_S

        loop = asyncio.get_running_loop()
        wake = asyncio.Event()
        self._loop = loop
        self._wake = wake
        conn = self.conn
        sock = conn._control
        ring_fd = None
        ring_fd_signaled = False
        partial = None
        last_pressure = time.monotonic()
        idle_since = None
        next_gc_check = 0.0
        busy_gc_due = getattr(self.engine, "busy_gc_due", None)
        # Engines without pressure telemetry get only a long safety interval.
        gc_period = 1.0 if busy_gc_due is not None else 10 * FULL_INTERVAL_S
        next_gc_boundary = time.monotonic() + gc_period
        collect_idle = getattr(self.engine, "collect_idle_gc", None)
        hot_iters = 0
        event_notifier: _PendingEventNotifier | None = None

        def _on_ring_fd() -> None:
            nonlocal ring_fd_signaled
            ring_fd_signaled = True
            wake.set()

        try:
            loop.add_reader(sock, wake.set)
            while self.state != p.SessionState.CLOSED:
                wake.clear()
                if event_notifier is not None:
                    event_notifier.check_error()
                if self.preparing and self.preparing[1].done():
                    rpc, job = self.preparing
                    self.preparing = None
                    try:
                        self.prepared = job.result()
                    except Exception as exc:
                        self._error(rpc, exc, fatal=True, domain=p.FaultDomain.MEMORY)
                        break
                    self.state = p.SessionState.PREPARED
                    self._reply(rpc, "prepared", **self.prepared)
                frame = self.reader.try_read_raw(sock)
                if frame:
                    hdr, body, fds = frame
                    partial = None
                    try:
                        if hdr.rpc_id <= self.last_rpc:
                            raise ValueError("non-monotone RPC")
                        self.last_rpc = hdr.rpc_id
                        msg = {}
                        try:
                            payload = json.loads(body)
                            if not isinstance(payload, dict):
                                raise ValueError("expected control object")
                            msg = payload
                            self._control(hdr.rpc_id, msg, fds)
                        except (
                            ValueError,
                            LookupError,
                            TypeError,
                            RuntimeError,
                            MemoryError,
                            OSError,
                            ExtCallError,
                        ) as exc:
                            self._error(
                                hdr.rpc_id,
                                exc,
                                mutation=(
                                    p.MutationStatus.INDETERMINATE
                                    if self._transition_failed or (
                                        getattr(exc, "code", None) == VmmQuarantineError.code
                                    )
                                    else p.MutationStatus.UNAPPLIED
                                ),
                                fatal=not self.preparing and (
                                    self._transition_failed
                                    or msg.get("method") in (
                                        "hello",
                                        "select",
                                        "attach_ring",
                                        "bind_region",
                                        "export_region",
                                        "attach_buffer",
                                        "prepare",
                                        "activate",
                                    )
                                ),
                            )
                    finally:
                        close_fds(fds)
                    if self.preparing and self.preparing[0] == hdr.rpc_id:
                        self.preparing[1].add_done_callback(lambda _: wake.set())
                    if self.state == p.SessionState.CLOSED:
                        break
                    # Service the rings once per control frame even under a
                    # sustained stream of independently correlated probes.
                    await asyncio.sleep(0)
                if self.reader.is_mid_frame:
                    partial = partial or time.monotonic()
                    if time.monotonic() - partial > self.timeout:
                        raise TimeoutError("partial control frame")
                if self.close_rpc and (
                    not self.drain or not conn.rings_attached or not self.plan
                ):
                    if self.drain:
                        self._shutdown(True)
                    self._reply(self.close_rpc, "shutdown_ack")
                    break
                if self.state in (p.SessionState.ACTIVE, p.SessionState.DRAINING):
                    if ring_fd is None:
                        ring_fd = conn._ring_fd
                        loop.add_reader(ring_fd, _on_ring_fd)
                        if self.request:
                            self.engine.wakeup = wake
                    if ring_fd_signaled:
                        ring_fd_signaled = False
                        conn.drain_cmd_signal()
                    if (
                        collect_idle is not None and not self.request
                        and not self.close_rpc and not self.preparing
                        and getattr(self.engine, "worker_gc_enabled", False)
                    ):
                        now = time.monotonic()
                        if now >= next_gc_boundary:
                            next_gc_boundary = now + gc_period
                            if busy_gc_due is None or self._run_engine_call(busy_gc_due):
                                # Only a pressured group interrupts live traffic.
                                if self._engine_has_pending():
                                    for raw_done in self._run_engine_call(
                                        self._drain_steps
                                    ):
                                        self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                                ready = self._run_engine_call(
                                    lambda: collect_idle(pressure_only=True)
                                )
                                if not ready:
                                    next_gc_boundary = now + 1.0
                                next_gc_check = now + 1.0
                    more = self._drive_data()
                    if more:
                        idle_since = None
                    if (
                        self.request
                        and not self.close_rpc
                        and time.monotonic() - last_pressure >= 1
                        and not self.pending
                    ):
                        self._queue(self.engine.pressure())
                        last_pressure = time.monotonic()
                        more = True
                    engine_pending = self._engine_has_pending()
                    if (
                        self.close_rpc
                        and engine_pending
                        and not self._deferred_records
                        and not conn._cmd_reader.has_data()
                    ):
                        for raw_done in self._run_engine_call(
                            self._drain_steps
                        ):
                            self._queue_raw(sc.RING_TAG_STEP_DONE, raw_done)
                        more = True
                        engine_pending = False
                    if more or (not self.pending and conn._cmd_reader.has_data()):
                        hot_iters += 1
                        if (
                            self.request
                            or self.preparing
                            or hot_iters >= self._hot_yield_every
                        ):
                            hot_iters = 0
                            await asyncio.sleep(0)
                        continue
                    hot_iters = 0
                    if (
                        self.close_rpc
                        and not self.pending
                        and not self._deferred_records
                        and not self._async_aux
                        and not self._pending_tp_aux
                        and not engine_pending
                        and not getattr(self.engine, "streams", {})
                        and (not self.request or self.engine.events.empty())
                    ):
                        self._shutdown(True)
                        self._reply(self.close_rpc, "shutdown_ack")
                        break
                    if not self.request and not self.pending:
                        has_aux = bool(self._async_aux or self._pending_tp_aux)
                        if engine_pending or (has_aux and self.spin > 0):
                            small_b = (
                                engine_pending
                                and self.spin > 0
                                and self._small_batch_max_b > 0
                                and 0 < self._last_step_members <= self._small_batch_max_b
                            )
                            base_spin = (
                                max(self.spin, self.small_batch_spin)
                                if small_b
                                else self.spin
                            )
                            budget_us = max(base_spin, 40) if engine_pending else self.spin
                            slice_us = min(budget_us, 40)
                            spun_us = 0
                            woke_fast = False
                            while spun_us < budget_us:
                                if has_aux and self._has_done_async_aux():
                                    woke_fast = True
                                    break
                                if engine_pending and self._engine_pending_ready():
                                    woke_fast = True
                                    break
                                if conn._cmd_reader.spin_wait_data(slice_us):
                                    woke_fast = True
                                    break
                                spun_us += slice_us
                            if woke_fast:
                                continue
                        elif self.spin > 0 and conn._cmd_reader.spin_wait_data(self.spin):
                            continue
                    if not self.pending and conn._cmd_reader.arm_data_wait():
                        idle_since = None
                        continue
                    if collect_idle is not None and not self.request:
                        if (
                            engine_pending or self.pending or self._deferred_records
                            or self.preparing or self.close_rpc or self.tasks
                            or self._async_aux or self._pending_tp_aux
                        ):
                            idle_since = None
                        else:
                            now = time.monotonic()
                            if idle_since is None:
                                idle_since = now
                            if now >= next_gc_check and not conn._cmd_reader.has_data():
                                next_gc_check = now + 1.0
                                self._run_engine_call(
                                    lambda: collect_idle(pressure_only=now - idle_since < 0.05)
                                )
                    if engine_pending:
                        pending_ev = self._engine_pending_event()
                        if pending_ev is not None:
                            if event_notifier is None:
                                event_notifier = _PendingEventNotifier(loop, wake)
                            if event_notifier.arm(pending_ev):
                                continue
                            sleep_timeout = min(self.interval, 0.005)
                        else:
                            sleep_timeout = 0.0005
                    else:
                        sleep_timeout = 0.001 if self.pending else self.interval
                else:
                    sleep_timeout = 0.001 if self.pending else self.interval
                try:
                    await asyncio.wait_for(wake.wait(), sleep_timeout)
                except TimeoutError:
                    pass
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if event_notifier is not None:
                event_notifier.close()
            try:
                loop.remove_reader(sock)
                if ring_fd is not None:
                    loop.remove_reader(ring_fd)
                conn.close()
                if self.preparing:
                    await asyncio.gather(self.preparing[1], return_exceptions=True)
                if self.request and getattr(self.engine, "streams", None):
                    await self.engine.stop_streams()
            finally:
                self.state = p.SessionState.CLOSED
                if not self.stopped:
                    self._shutdown(bool(self.close_rpc and self.drain))

    def serve_forever(self):
        asyncio.run(self.serve())
