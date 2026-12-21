# SPDX-License-Identifier: Apache-2.0
"""TP=1 direct runner and TP>1 multi-process local worker coordinator for Keel."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import mmap
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from copy import deepcopy
from multiprocessing.connection import Connection, Pipe
from typing import Any

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.codec import (
    StepBatch as StepBatch,
    StepSubmit as StepSubmit,
    _raw_step_done_requires_sync_confirm,
    _STEP_DONE_HDR,
)
from vllm.keel.ipc.cuda_vmm import VmmQuarantineError
from vllm.keel.ipc.protocol import (
    CTRL_KIND_REPLY,
    CTRL_KIND_REQUEST,
    ExecMode as ExecMode,
    close_fds,
    peer_closed,
)
from vllm.keel.ipc.shm_ring import (
    _align_up,
    _mmap_base_address,
    create_sealed_memfd,
    default_ipc_spin_us,
    get_atomic_lib,
    get_fast_ipc,
    verify_sealed_memfd,
)
from vllm.keel.runtime import elastic_ranks
from vllm.keel.runtime.compile_budget import compile_timeout, watch_compile
from vllm.keel.runtime.diagnostics import (
    emit_failure_diagnostic,
    safe_error_summary,
)
from vllm.keel.runtime.elastic import CONTROL, transaction_limit
from vllm.keel.runtime.elastic_wire import (
    EXTENT_ACTIONS,
    OPERATIONS,
    apply_extent,
    extent_request,
    standard_call,
)
from vllm.keel.runtime.engine_base import ExtCallError, KeelModelEngine
from vllm.keel.runtime.env import env_bool, env_int, env_str
from vllm.keel.runtime.portable import digest, encode as encode_portable
from vllm.keel.runtime.tracing import (
    _MODE_WIRE_NAMES as _MODE_WIRE_NAMES,
    _StepBubbleToken as _StepBubbleToken,
    _StepBubbleTracer as _StepBubbleTracer,
    _eager_count as _eager_count,
    _get_engine_cg_count as _get_engine_cg_count,
    _mode_name_from_step as _mode_name_from_step,
    current_step_trace as current_step_trace,
    resolve_bubble_trace_dir as resolve_bubble_trace_dir,
)

_TP_WORKER_FD_ENV = "KEEL_TP_WORKER_FD"
_TP_SHM_FD_ENV = "KEEL_TP_SHM_FD"
_TP_COMPILE_FD_ENV = "KEEL_TP_COMPILE_FD"

# SWMR SHM TP broadcast layout & protocol constants (must match _fast_ipc.c).
_TP_SHM_MAGIC = int.from_bytes(b"KEELTP01", "little")
_TP_SHM_HDR_STRUCT = struct.Struct("<QIIIIQQQQQ")
assert _TP_SHM_HDR_STRUCT.size == 64

_TP_REQ_BATCH = 1
_TP_REQ_UDS_CTRL = 2
_TP_REQ_PIPE_STEP = 3
_TP_REQ_PIPE_DRAIN = 4

_TP_STATUS_OK = 0
_TP_STATUS_FULL = 1
_TP_STATUS_DIGEST = 2
_TP_STATUS_ERR = 3
_TP_STATUS_SPILL = 4

_ALL_RANKS_MASK = 0xFFFF_FFFF_FFFF_FFFF
_DEFAULT_TP_SHM_REQ_CAP = 16 << 20
_DEFAULT_TP_SHM_REP_CAP = 8 << 20
_DEFAULT_TP_SHM_FAULT_CAP = 64 << 10
_DEFAULT_TP_SHM_SPIN_US = default_ipc_spin_us("KEEL_TP_SHM_SPIN_US", default=150)
_PIPE_TP_SHM_SPIN_US = default_ipc_spin_us("KEEL_TP_SHM_SPIN_US", default=400)


def _tp_verify_digest_enabled() -> bool:
    """When True (KEEL_TP_VERIFY_DIGEST=1), peers encode StepDone and cross-check SHA-256."""
    return env_bool("KEEL_TP_VERIFY_DIGEST")


def _tp_swmr_deferred_confirm_enabled() -> bool:
    """Defer non-terminal peer SWMR confirmation until the next publish_req."""
    return env_bool("KEEL_TP_SWMR_DEFERRED_CONFIRM")


class _TpSwmrChannel:
    """Single-Writer Multi-Reader SHM broadcast region for coordinator <-> TP workers."""

    __slots__ = (
        "_mm",
        "base_addr",
        "tp_size",
        "req_cap",
        "rep_cap",
        "fault_cap",
        "req_data_off",
        "rep0_data_off",
        "fault_data_off",
        "req_slot_stride",
        "rep_slot_stride",
        "_closed",
    )

    def __init__(
        self,
        mm: mmap.mmap,
        tp_size: int,
        req_cap: int,
        rep_cap: int,
        fault_cap: int,
        req_data_off: int,
        rep0_data_off: int,
        fault_data_off: int,
        req_slot_stride: int = 0,
        rep_slot_stride: int = 0,
    ) -> None:
        self._mm = mm
        self.base_addr = _mmap_base_address(mm)
        self.tp_size = tp_size
        self.req_cap = req_cap
        self.rep_cap = rep_cap
        self.fault_cap = fault_cap
        self.req_data_off = req_data_off
        self.rep0_data_off = rep0_data_off
        self.fault_data_off = fault_data_off
        self.req_slot_stride = req_slot_stride
        self.rep_slot_stride = rep_slot_stride
        self._closed = False

    @classmethod
    def create(
        cls,
        tp_size: int,
        req_cap: int | None = None,
        rep_cap: int | None = None,
        fault_cap: int = _DEFAULT_TP_SHM_FAULT_CAP,
    ) -> tuple[_TpSwmrChannel, int]:
        if req_cap is None:
            req_cap = env_int("KEEL_TP_SHM_REQ_CAP", _DEFAULT_TP_SHM_REQ_CAP)
        if rep_cap is None:
            rep_cap = env_int("KEEL_TP_SHM_REP_CAP", _DEFAULT_TP_SHM_REP_CAP)
        if type(tp_size) is not int or not 1 <= tp_size <= 64 or any(
            type(cap) is not int or not 0 < cap < 2**32
            for cap in (req_cap, rep_cap, fault_cap)
        ):
            raise ValueError("invalid SWMR geometry")
        req_slot_stride = _align_up(req_cap, 4096)
        rep_slot_stride = _align_up(rep_cap, 4096)
        req_data_off = _align_up(128 + 64 * tp_size, 4096)
        rep0_data_off = _align_up(req_data_off + 2 * req_slot_stride, 4096)
        fault_data_off = _align_up(rep0_data_off + 2 * rep_slot_stride, 4096)
        # One advisory pressure word per rank, outside both native SWMR lanes.
        total = _align_up(fault_data_off + 2 * tp_size * fault_cap, 8) + 8 * tp_size
        fd = create_sealed_memfd("keel-tp-swmr", total)
        mm = None
        try:
            mm = mmap.mmap(
                fd,
                total,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            _TP_SHM_HDR_STRUCT.pack_into(
                mm,
                0,
                _TP_SHM_MAGIC,
                tp_size,
                req_cap,
                rep_cap,
                fault_cap,
                req_data_off,
                rep0_data_off,
                fault_data_off,
                req_slot_stride,
                rep_slot_stride,
            )
            get_atomic_lib().fence_release()
            return (
                cls(
                    mm,
                    tp_size,
                    req_cap,
                    rep_cap,
                    fault_cap,
                    req_data_off,
                    rep0_data_off,
                    fault_data_off,
                    req_slot_stride,
                    rep_slot_stride,
                ),
                fd,
            )
        except BaseException:
            os.close(fd)
            if mm is not None:
                mm.close()
            raise

    @classmethod
    def attach(
        cls, fd: int, expected_tp_size: int, close_fd: bool = True
    ) -> _TpSwmrChannel:
        try:
            size = verify_sealed_memfd(fd, 128, exact=False)
            mm = mmap.mmap(
                fd,
                size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            if close_fd and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        get_atomic_lib().fence_acquire()
        (
            magic,
            tp_size,
            req_cap,
            rep_cap,
            fault_cap,
            req_data_off,
            rep0_data_off,
            fault_data_off,
            req_slot_stride,
            rep_slot_stride,
        ) = _TP_SHM_HDR_STRUCT.unpack_from(mm, 0)
        dual = bool(req_slot_stride)
        if (
            magic != _TP_SHM_MAGIC
            or tp_size != expected_tp_size
            or not 1 <= tp_size <= 64
            or req_data_off < 128 + 64 * tp_size
            or dual != bool(rep_slot_stride)
            or (dual and (req_slot_stride < req_cap or rep_slot_stride < rep_cap))
            or rep0_data_off < req_data_off + req_slot_stride + req_cap
            or fault_data_off < rep0_data_off + rep_slot_stride + rep_cap
            or size < fault_data_off + (2 if dual else 1) * tp_size * fault_cap
        ):
            mm.close()
            raise ValueError("invalid SWMR TP SHM header")
        return cls(
            mm,
            tp_size,
            req_cap,
            rep_cap,
            fault_cap,
            req_data_off,
            rep0_data_off,
            fault_data_off,
            req_slot_stride,
            rep_slot_stride,
        )

    def gc_word(self, rank: int) -> int | None:
        if self._closed or not 0 <= rank < self.tp_size:
            raise ValueError("invalid TP GC pressure rank or closed mapping")
        offset = _align_up(self.fault_data_off + 2 * self.tp_size * self.fault_cap, 8)
        if offset + 8 * self.tp_size > len(self._mm):
            return None
        return self.base_addr + offset + 8 * rank

    def req_bytes_view(self, length: int, seq: int = 0) -> memoryview:
        if self._closed or not 0 <= length <= self.req_cap:
            raise ValueError("invalid SWMR request span")
        # Caller must release or use transiently before close().
        slot_off = (seq & 1) * self.req_slot_stride if self.req_slot_stride else 0
        start = self.req_data_off + slot_off
        return memoryview(self._mm)[start : start + length]

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._mm.close()


def send_json(sock, kind, msg, fds=(), timeout_s=60):
    # The private UDS carries bulk messages outside the JSON header.
    key = "data" if kind == CTRL_KIND_REQUEST else "value"
    data = msg.get(key)
    if isinstance(data, bytes):
        header = dict(msg)
        header["binary_len"] = len(header.pop(key))
        p.send_frame(sock, kind, 1, header, fds or (), timeout_s)
        p._write_all(sock, data, time.monotonic() + timeout_s)
    else:
        p.send_frame(sock, kind, 1, msg, fds or (), timeout_s)


def recv_json(sock, kind, timeout_s=60):
    deadline = time.monotonic() + timeout_s
    _, header, fds = p.ControlFrameReader(kind).recv_frame(sock, timeout_s)
    if not isinstance(header, dict):
        close_fds(fds)
        raise ValueError("invalid TP control header")
    if "binary_len" in header:
        n = header.pop("binary_len")
        limit = 128 << 20
        if kind == CTRL_KIND_REQUEST and header.get("op") == "elastic":
            limit += elastic_ranks.METADATA + 4
        if type(n) is not int or not 0 < n <= limit or fds:
            close_fds(fds)
            raise ValueError("invalid TP data header")
        data = bytearray(n)
        offset = 0
        while offset < n:
            try:
                count = sock.recv_into(memoryview(data)[offset:])
            except BlockingIOError:
                p._wait_poll(sock, select.POLLIN, deadline)
                continue
            if not count:
                raise EOFError("truncated TP data")
            offset += count
        header["data" if kind == CTRL_KIND_REQUEST else "value"] = bytes(data)
    return header, fds


class _WorkerRendezvousChannel:
    """Worker-side reverse-RPC channel over the coordinator socketpair."""

    def __init__(
        self,
        sock: socket.socket,
        rank: int,
        tp_size: int,
        timeout_s: float = 300.0,
    ) -> None:
        self.sock = sock
        self.rank = rank
        self.tp_size = tp_size
        self.timeout_s = timeout_s

    def rendezvous_blobs(self, tag: str, local_blob: bytes) -> bytes:
        blob_bytes = bytes(local_blob)
        send_json(
            self.sock,
            CTRL_KIND_REPLY,
            {
                "status": "rendezvous_blobs",
                "tag": tag,
                "blob_b64": base64.b64encode(blob_bytes).decode("ascii"),
            },
            timeout_s=self.timeout_s,
        )
        reply, fds = recv_json(self.sock, CTRL_KIND_REQUEST, self.timeout_s)
        close_fds(fds)
        op = reply.get("op")
        if op == "rendezvous_error":
            raise ExtCallError(
                str(reply.get("code", "rendezvous_error")),
                str(reply.get("message", "TP rendezvous failed")),
            )
        if op != "rendezvous_blobs_reply" or reply.get("tag") != tag:
            raise ExtCallError(
                "rendezvous_protocol_error",
                f"unexpected rendezvous reply for tag {tag!r}: {reply!r}",
            )
        return base64.b64decode(str(reply["all_blobs_b64"]))


class _RendezvousDrained(ExtCallError):
    """The coordinator already consumed every peer's terminal RPC reply."""


class _InProcessRank0RendezvousChannel:
    """In-process rank-0 rendezvous channel that exchanges blobs with spawned ranks 1..TP-1."""

    def __init__(self, proxy: TpEngineProxy) -> None:
        self._proxy = proxy
        self.rank = 0
        self.tp_size = proxy.tp_size

    def rendezvous_blobs(self, tag: str, local_blob: bytes) -> bytes:
        return self._proxy._in_process_rank0_rendezvous(tag, bytes(local_blob))


_ACTIVE_WORKER_CHANNEL: (
    _WorkerRendezvousChannel | _InProcessRank0RendezvousChannel | None
) = None


def _find_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def tp_rendezvous_blobs(tag: str, local_blob: bytes) -> bytes:
    """Exchange fixed-order per-rank byte blobs across all local TP workers.

    In TP=1 direct mode (no active TP worker channel), returns `bytes(local_blob)`.
    In TP>1 worker processes, sends `local_blob` to the coordinator and returns the
    concatenated blobs ordered by rank `0 .. tp_size - 1`. If launched directly under
    `torch.distributed` without a coordinator channel, falls back to `all_gather_object`.
    """
    channel = _ACTIVE_WORKER_CHANNEL
    if channel is not None:
        return channel.rendezvous_blobs(tag, local_blob)
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        gathered: list[bytes | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, bytes(local_blob))
        return b"".join(bytes(b or b"") for b in gathered)
    return bytes(local_blob)


def tp_barrier(tag: str = "barrier") -> None:
    """Synchronize all local TP workers at a named barrier (no-op for TP=1)."""
    if _ACTIVE_WORKER_CHANNEL is not None:
        _ACTIVE_WORKER_CHANNEL.rendezvous_blobs(f"__barrier__:{tag}", b"")
        return
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()


def tp_worker_rank_info() -> tuple[int, int]:
    """Return `(rank, tp_size)` of the active TP worker, or `(0, 1)` in direct mode."""
    channel = _ACTIVE_WORKER_CHANNEL
    if channel is None:
        return 0, 1
    return channel.rank, channel.tp_size


class _GroupCompile(Future):
    """Retire an inline ticket separately from the shared compiler jobs."""

    def __init__(self, cmd, jobs):
        super().__init__()
        self._cmd = cmd
        remaining = len(jobs)
        lock = threading.Lock()
        flags = [None] * remaining

        def completed(index=0, job=None):
            nonlocal remaining
            failed = job is None or job.cancelled() or job.exception() is not None
            with lock:
                if not remaining:
                    return
                if not failed:
                    flags[index] = job.result()
                remaining = 0 if failed else remaining - 1
                if remaining:
                    return
            if not self.set_running_or_notify_cancel():
                return
            # Shared followers only link a Plan. Independent compilers
            # must agree with the owner's cursor and replay flags.
            if failed or flags[0] is None or any(f not in (None, flags[0]) for f in flags):
                done = self._result_for(
                    p.AuxItemStatus.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            else:
                done = self._result_for(p.AuxItemStatus.OK, flags=flags[0])
            self.set_result(done)

        for index, job in enumerate(jobs):
            job.add_done_callback(lambda done, i=index: completed(i, done))
        watch_compile(self, compile_timeout(), completed)

    def _result_for(self, status, fault=0, flags=0):
        key = self._cmd.artifact_keys[0]
        item = c.AuxItemResult(key.artifact_id, status, fault, 0, 0, flags)
        return c.AuxDone(self._cmd.ticket, True, [item])

    def cancel_aux(self):
        if self.cancel():
            return self._result_for(p.AuxItemStatus.CANCELLED)
        return None


class _ReplicaCompiler:
    """A CPU-only stream independent of the Step command and reply slots."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.pending = {}
        self.lock = threading.Lock()
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="keel-plan-send")
        self.seq = 0
        self.closed = False

    def submit(self, data, *, full=False):
        future = Future()
        with self.lock:
            if self.closed:
                raise BrokenPipeError("replica compiler unavailable")
            if len(self.pending) >= 1024:
                raise RuntimeError("replica compile queue full")
            if not self.seq:
                threading.Thread(target=self._receive, daemon=True).start()
            self.seq += 1
            self.pending[self.seq] = future
            self.writer.submit(self._send, self.seq, data, full)
        return future

    def _send(self, seq, data, full):
        try:
            self.pipe.send_bytes(struct.pack("<Q?", seq, full) + data)
        except OSError:
            self.close()

    def _receive(self):
        try:
            while True:
                seq, ok, flags = struct.unpack("<Q?h", self.pipe.recv_bytes(11))
                with self.lock:
                    if self.closed:
                        return
                    future = self.pending.pop(seq)
                if not future.set_running_or_notify_cancel():
                    continue
                if ok:
                    future.set_result(None if flags < 0 else flags)
                else:
                    future.set_exception(RuntimeError("replica compilation failed"))
        except (EOFError, OSError, KeyError, struct.error):
            self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            pending, self.pending = self.pending, {}
        self.writer.shutdown(wait=False, cancel_futures=True)
        with suppress(OSError), socket.fromfd(
            self.pipe.fileno(), socket.AF_UNIX, socket.SOCK_STREAM
        ) as sock:
            sock.shutdown(socket.SHUT_RDWR)
        self.pipe.close()
        for future in pending.values():
            if future.set_running_or_notify_cancel():
                future.set_exception(BrokenPipeError("replica compiler disconnected"))


def _serve_replica_compiles(engine, pipe):
    # Compile callbacks can finish out of order. Serialize frames, never jobs.
    lock = threading.Lock()

    def reply(seq, job, owner_flags):
        ok = job is None or (not job.cancelled() and job.exception() is None)
        flags = -1
        if ok and job is not None and isinstance(job.result(), c.AuxDone):
            items = job.result().items
            ok = len(items) == 1 and items[0].status == p.AuxItemStatus.OK
            if ok and owner_flags:
                flags = items[0].flags
        with lock, suppress(OSError):
            pipe.send_bytes(struct.pack("<Q?h", seq, ok, flags))

    try:
        while True:
            raw = pipe.recv_bytes()
            seq, full = struct.unpack_from("<Q?", raw)
            owner_flags = False
            try:
                if full:
                    cmd = c.decode_aux_submit(raw[9:])
                    owner_flags = not engine._is_shared_grammar_follower()
                    job = engine._start_constraint_compile(cmd)
                else:
                    job = engine.prefetch_replica(raw[9:])
            except Exception as exc:
                job = Future()
                job.set_exception(exc)
            if job is None:
                reply(seq, None, owner_flags)
            else:
                job.add_done_callback(
                    lambda done, seq=seq, flags=owner_flags: reply(seq, done, flags)
                )
    except (EOFError, OSError, struct.error):
        with lock:
            pipe.close()


def _reap_ranks(processes: list[subprocess.Popen], grace_s: float = 5.0) -> None:
    """Give the whole group one grace period, then fence every remaining rank."""
    deadline = time.monotonic() + grace_s
    pending = []
    for proc in processes:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pending.append(proc)

    # Driver teardown can stall even after SIGKILL. Signal every rank before
    # waiting for any one of them to release its CUDA resources.
    for proc in pending:
        proc.kill()
    deadline = time.monotonic() + 2.0
    failure = None
    for proc in pending:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            failure = failure or exc
    if failure is not None:
        raise failure


class _WorkerHandle:
    """Coordinator-side handle to one local TP worker subprocess over an AF_UNIX socketpair."""

    __slots__ = ("rank", "proc", "sock", "timeout_s", "_on_failure", "compiler")

    def __init__(
        self,
        rank: int,
        proc: subprocess.Popen[bytes],
        sock: socket.socket,
        on_failure,
        timeout_s: float = 60.0,
    ) -> None:
        self.rank = rank
        self.proc = proc
        self.sock = sock
        self.timeout_s = timeout_s
        self.compiler = None
        self._on_failure = on_failure

    def send(self, msg: dict[str, Any], fds: list[int] | None = None) -> None:
        try:
            send_json(self.sock, CTRL_KIND_REQUEST, msg, fds=fds, timeout_s=self.timeout_s)
        except Exception:
            self._on_failure()
            raise

    def recv_raw(self) -> tuple[dict[str, Any], list[int]]:
        try:
            return recv_json(self.sock, CTRL_KIND_REPLY, self.timeout_s)
        except Exception:
            self._on_failure()
            raise

    def recv(self) -> tuple[dict[str, Any], list[int]]:
        reply, fds = self.recv_raw()
        if reply.get("status") == "error":
            close_fds(fds)
            code = str(reply.get("code", "worker_error"))
            message = str(reply.get("message", "TP worker error"))
            raise ExtCallError(code, f"[rank {self.rank}] {message}")
        return reply, fds

    def call(
        self, msg: dict[str, Any], fds: list[int] | None = None
    ) -> tuple[dict[str, Any], list[int]]:
        self.send(msg, fds=fds)
        return self.recv()

    def close(self):
        if self.compiler is not None:
            self.compiler.close()
        self.sock.close()


def intersect_shapes(reports):
    if not reports or any(x is None for x in reports):
        return None
    valid = set(map(p.StepShape.from_dict, reports[0]))
    for report in reports[1:]:
        valid.intersection_update(map(p.StepShape.from_dict, report))
    return [x for x in reports[0] if p.StepShape.from_dict(x) in valid]


def _host_verify_width(execution):
    speculation = execution.get("speculation")
    if isinstance(speculation, dict) and "split_draft_verify" in speculation:
        split_width = speculation["split_draft_verify"]["max_width"]
        return execution.get("max_host_verify_width", split_width)
    if "max_host_verify_width" in execution:
        raise ValueError("host Verify requires split speculation")
    return None


def merge_offers(offers, world):
    if world <= 0 or len(offers) != world:
        raise ValueError("partial TP offer")
    result = deepcopy(offers[0])
    if result.get("generation", {}).get("exact_resume") and (
        result["identity"]["tp_size"] != world or result["identity"]["pp_size"] != 1
    ):
        raise ValueError("unsupported exact resume topology")
    for rank, offer in enumerate(offers):
        if offer["identity"]["world_size"] != world:
            raise ValueError("TP topology mismatch")
        if offer.keys() != result.keys():
            raise ValueError("incomplete TP offer")
        for key, val in offer.items():
            if (
                key not in ("limits", "execution_options", "memory", "kv_kinds")
                and result[key] != val
            ):
                raise ValueError(f"rank {rank} disagrees on {key}")
        for key, val in offer["limits"].items():
            result["limits"][key] = min(result["limits"][key], val)
        for common, ex in zip(
            result["execution_options"], offer["execution_options"], strict=True
        ):
            # Resolve the rank-local default before narrowing the split width.
            host_width = _host_verify_width(ex)
            if host_width is not None:
                current_host = _host_verify_width(common)
                if current_host is None:
                    raise ValueError("incompatible speculation")
                common["max_host_verify_width"] = min(current_host, host_width)
            for key, val in ex.items():
                if key == "max_host_verify_width":
                    continue
                if (
                    key == "speculation"
                    and isinstance(val, dict)
                    and isinstance(common[key], dict)
                    and common[key].keys() == val.keys()
                ):
                    for name, policy in val.items():
                        current = common[key][name]
                        if current.get("uniform_width") != policy.get("uniform_width"):
                            raise ValueError("incompatible speculation")
                        current["max_width"] = min(
                            current["max_width"], policy["max_width"]
                        )
                elif key.startswith("max_"):
                    common[key] = min(common[key], val)
                elif key == "shapes":
                    common[key] = intersect_shapes([common[key], val])
                elif common[key] != val:
                    raise ValueError(f"rank {rank} disagrees on execution")
        ranks = offer["memory"]["ranks"]
        if [x["rank"] for x in ranks] != [rank]:
            raise ValueError("missing rank memory")
        if rank:
            result["memory"]["ranks"].extend(ranks)
        for k, local in zip(result["kv_kinds"], offer["kv_kinds"], strict=True):
            # Only the stages storing this state contribute geometry. Every
            # rank still participates in memory accounting and preparation.
            rows = local["ranks"]
            if (
                k.keys() != local.keys()
                or any(k[name] != local[name] for name in k if name != "ranks")
                or len(rows) > 1
                or any(
                    row["rank"] != rank
                    or row.get("gpu_uuid") != ranks[0].get("gpu_uuid")
                    for row in rows
                )
            ):
                raise ValueError("inconsistent KV kind")
            if rank:
                k["ranks"].extend(deepcopy(rows))
    if any(not kind["ranks"] for kind in result["kv_kinds"]):
        raise ValueError("KV kind has no participating rank")
    for ex in result["execution_options"]:
        if (
            "max_host_verify_width" in ex
            and ex["max_host_verify_width"]
            == ex["speculation"]["split_draft_verify"]["max_width"]
        ):
            del ex["max_host_verify_width"]
    return result


def _batch_bytes(items):
    if isinstance(items, (list, tuple)) and len(items) == 1:
        item = items[0]
        return struct.pack("<I", len(item)) + item
    return b"".join(struct.pack("<I", len(item)) + item for item in items)


def _split_batches(data):
    off = 0
    while off < len(data):
        if len(data) - off < 4:
            raise ValueError("truncated TP batch header")
        (n,) = struct.unpack_from("<I", data, off)
        off += 4
        if off + n > len(data):
            raise ValueError("truncated TP batch")
        yield data[off : off + n]
        off += n


def _run_shared_batches(channel, n, run, seq: int = 0):
    """Release every exported slice before acknowledging the shared slot."""
    with channel.req_bytes_view(n, seq) as view:
        batches = list(_split_batches(view))
        try:
            return run(batches)
        finally:
            for batch in batches:
                batch.release()


def _invoke(engine, msg, fds):
    op = msg["op"]
    if op == "load_weights":
        return engine.load_weights()
    if op == "limit":
        return engine.set_output_limit(msg["size"])
    if op == "offer":
        return engine.offer(msg["session_id"])
    if op == "select":
        engine.select(msg["plan"])
        return callable(getattr(engine, "_start_constraint_compile", None))
    if op == "prepare":
        return engine.prepare_rank(p.PreparePurpose(msg["purpose"]))
    if op == "elastic":
        params = (elastic_ranks.local_params(msg["data"], engine.rank,
                                            check=msg["phase"] == "check")
                  if "data" in msg else msg["params"])
        return engine.elastic_phase(msg["phase"], params)
    if op == "ext":
        value, out = engine.ext_call(msg["name"], msg["params"], [])
        if out:
            close_fds(out)
            raise ValueError("unsupported TP export")
        return value
    if op == "health":
        return list(engine.health())
    if op == "session_active":
        return engine.on_session_active()
    if op == "session_inactive":
        return engine.on_session_inactive()
    if op == "bind":
        binding = p.RegionBinding.from_dict(msg["binding"])
        if binding.rank != engine.rank or len(fds) != binding.expected_fd_count():
            raise ValueError("invalid rank or FD count for binding")
        owned = fds[:]
        fds.clear()
        return engine.bind_region(binding, owned)
    if op == "kv_extent":
        return apply_extent(engine, msg["name"], msg["params"], fds)
    if op == "unbind":
        return engine.unbind_region(msg["region_id"])
    if op == "attach":
        return engine.attach_buffer(p.AuxBufferAttach.from_dict(msg["spec"]), fds.pop())
    if op == "detach":
        return engine.detach_buffer(msg["buffer_id"])
    if op == "raw":
        raw = list(_split_batches(msg["data"]))
        return _batch_bytes(engine.run_batches_raw_pipelined(raw))
    if op == "busy_gc_due":
        return engine.busy_gc_due()
    if op == "idle_gc_ready":
        return engine.idle_gc_ready()
    if op == "idle_gc":
        return engine.collect_idle_gc(pressure_only=msg["pressure_only"])
    if op == "pipe_drain":
        drain_fn = getattr(engine, "drain_pipelined_step_raw", None)
        return _batch_bytes(drain_fn() if callable(drain_fn) else [])
    if op == "aux":
        cmd = c.decode_aux_submit(msg["data"])
        if msg.get("kickoff"):
            return c.encode_aux_done(
                engine.run_aux(cmd, msg["cancelled"], kickoff=True)
            )
        return c.encode_aux_done(engine.run_aux(cmd, msg["cancelled"]))
    if op == "shutdown":
        return engine.shutdown(msg["drain"])
    raise ValueError("unknown worker operation")


def _default_in_process_rank0() -> bool:
    """Return True unless ``KEEL_TP_IN_PROCESS_RANK0`` explicitly disables Rank-0 folding."""
    return env_bool("KEEL_TP_IN_PROCESS_RANK0", True)


class TpEngineProxy(KeelModelEngine):
    """Coordinates TP=1 directly or TP>1 local workers behind one Slave IPC.

    By default (``in_process_rank0=True`` when ``tp_size > 1``), Rank 0's
    ``KeelModelEngine`` is instantiated directly inside the Coordinator process
    (eliminating the Rank-0 process hop and 2 SWMR wakeups per step) while Ranks
    ``1..tp_size-1`` are spawned as subprocesses driven over SWMR SHM. Set
    ``KEEL_TP_IN_PROCESS_RANK0=0`` (or pass ``in_process_rank0=False``) to spawn
    all TP ranks as separate subprocesses.
    """

    def __init__(
        self,
        model_impl: str,
        tp_size: int = 1,
        engine_kwargs: dict[str, Any] | None = None,
        direct_engine: KeelModelEngine | None = None,
        rpc_timeout_s: float = 1800.0,
        use_shm: bool | None = None,
        in_process_rank0: bool | None = None,
    ) -> None:
        if tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size}")
        self._model_impl = model_impl
        self._tp_size = tp_size
        self._engine_kwargs = dict(engine_kwargs or {})
        from vllm.keel.models.registry import find_engine

        desc = find_engine(model_impl)
        if direct_engine is not None:
            self.step_extensions = getattr(direct_engine, "step_extensions", ())
        elif desc is not None:
            self.step_extensions = desc.step_extensions
        self._idle_gc = bool(desc and desc.runtime.uses_worker_gc(self._engine_kwargs))
        self._rpc_timeout_s = rpc_timeout_s
        self._direct: KeelModelEngine | None = None
        self._rank0_engine: KeelModelEngine | None = None
        self._prev_worker_channel: Any = None
        self._owns_worker_channel: bool = False
        self._saved_master_env: dict[str, str | None] = {}
        self._transport_failed = False
        self._session_active = False
        self._workers: list[_WorkerHandle] = []
        self._worker_disconnects = select.poll()
        self._worker_by_rank: dict[int, _WorkerHandle] = {}
        self._pool_ranks: dict[int, set[int]] = {}
        self._closed = False
        self._swmr: _TpSwmrChannel | None = None
        self._swmr_seq = 0
        self._swmr_confirm_deadline = 0.0
        self._swmr_unconfirmed: deque[tuple[int, bool, list[bytes] | None]] = deque()
        self.last_ticket = 0
        self._pending_tickets: deque[int] = deque()
        self._remote_trace_tokens: deque[_StepBubbleToken] = deque()
        self._fast_ipc: Any = None
        self._swmr_spin_us = default_ipc_spin_us("KEEL_TP_SHM_SPIN_US", default=150)
        self._swmr_deferred_confirm = _tp_swmr_deferred_confirm_enabled()

        trace_dir = resolve_bubble_trace_dir()
        self._bubble_tracer: _StepBubbleTracer | None = (
            _StepBubbleTracer(trace_dir, rank=0) if trace_dir is not None else None
        )

        if use_shm is None:
            use_shm = env_bool("KEEL_TP_SHM", True)
        self._want_shm = bool(use_shm) and (1 < tp_size <= 64)

        if in_process_rank0 is None:
            in_process_rank0 = _default_in_process_rank0()
        self._in_process_rank0 = bool(in_process_rank0) and (tp_size > 1)
        self._swmr_start_rank = 1 if self._in_process_rank0 else 0
        self._remote_ranks_mask = (
            (((1 << tp_size) - 1) & ~1) if self._in_process_rank0 else _ALL_RANKS_MASK
        )

        if tp_size == 1:
            if direct_engine is not None:
                self._direct = direct_engine
            else:
                from vllm.keel.models.registry import create_engine

                self._direct = create_engine(model_impl, rank=0, **self._engine_kwargs)
            _apply_rank_cpuset(0)
        else:
            self._spawn_workers(
                direct_rank0_engine=direct_engine if self._in_process_rank0 else None
            )

    @property
    def tp_size(self) -> int:
        return self._tp_size

    @property
    def swmr_enabled(self) -> bool:
        return self._swmr is not None

    @property
    def in_process_rank0(self) -> bool:
        return self._in_process_rank0

    @property
    def bubble_tracer(self) -> _StepBubbleTracer | None:
        return self._bubble_tracer

    def flush_bubble_trace(self) -> int:
        """Non-blocking idle-gap flush for deferred step bubble telemetry."""
        if self._bubble_tracer is None:
            return 0
        return self._bubble_tracer.flush(force_unready=False)

    def _spawn_workers(
        self, direct_rank0_engine: KeelModelEngine | None = None
    ) -> None:
        cfg_json = json.dumps(self._engine_kwargs)
        # Preserve original MASTER_ADDR/MASTER_PORT so sequential proxies in one process
        # never leak stale ephemeral ports, while concurrent multi-replica processes on
        # one node stay isolated (honoring externally provided launcher values).
        if "MASTER_ADDR" not in os.environ:
            self._saved_master_env["MASTER_ADDR"] = None
            os.environ["MASTER_ADDR"] = "127.0.0.1"
        if "MASTER_PORT" not in os.environ:
            self._saved_master_env["MASTER_PORT"] = None
            os.environ["MASTER_PORT"] = str(_find_free_local_port())
        master_addr = os.environ["MASTER_ADDR"]
        master_port = os.environ["MASTER_PORT"]
        base_env = os.environ.copy()
        base_env.pop(_TP_COMPILE_FD_ENV, None)
        # sitecustomize can import Keel before python -m adds the working
        # directory. Peers must use the coordinator's SWMR protocol and DSO.
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
        search = base_env.get("PYTHONPATH")
        base_env["PYTHONPATH"] = root + os.pathsep + search if search else root
        base_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        base_env.setdefault("OMP_NUM_THREADS", "1")
        base_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        base_env.setdefault("MKL_NUM_THREADS", "1")
        base_env["MASTER_ADDR"] = master_addr
        base_env["MASTER_PORT"] = master_port

        shm_fd = -1
        if self._want_shm:
            fast = get_fast_ipc()
            if fast is not None:
                req_cap = max(
                    4 << 20,
                    env_int("KEEL_TP_SHM_REQ_CAP", _DEFAULT_TP_SHM_REQ_CAP),
                )
                rep_cap = max(
                    4 << 20,
                    env_int("KEEL_TP_SHM_REP_CAP", _DEFAULT_TP_SHM_REP_CAP),
                )
                self._swmr, shm_fd = _TpSwmrChannel.create(
                    self._tp_size, req_cap=req_cap, rep_cap=rep_cap
                )
                self._fast_ipc = fast

        start_rank = 1 if self._in_process_rank0 else 0
        try:
            for rank in range(start_rank, self._tp_size):
                parent_sock, child_sock = socket.socketpair(
                    socket.AF_UNIX, socket.SOCK_STREAM
                )
                parent_sock.setblocking(False)
                child_fd = child_sock.fileno()

                env = base_env.copy()
                env[_TP_WORKER_FD_ENV] = str(child_fd)
                pass_fds: tuple[int, ...]
                if shm_fd >= 0:
                    env[_TP_SHM_FD_ENV] = str(shm_fd)
                    pass_fds = (child_fd, shm_fd)
                else:
                    env.pop(_TP_SHM_FD_ENV, None)
                    pass_fds = (child_fd,)

                parent, child = Pipe()
                env[_TP_COMPILE_FD_ENV] = str(child.fileno())
                pass_fds += (child.fileno(),)
                cmd = [
                    sys.executable,
                    "-m",
                    "vllm.keel.runtime.tp_worker",
                    "--model-impl",
                    self._model_impl,
                    "--rank",
                    str(rank),
                    "--tp-size",
                    str(self._tp_size),
                    "--kwargs-json",
                    cfg_json,
                ]
                try:
                    proc = subprocess.Popen(cmd, pass_fds=pass_fds, env=env)
                except Exception:
                    parent.close()
                    child.close()
                    parent_sock.close()
                    child_sock.close()
                    self.shutdown(drain=False)
                    raise
                child_sock.close()
                handle = _WorkerHandle(
                    rank=rank,
                    proc=proc,
                    sock=parent_sock,
                    on_failure=self._abort_transport,
                    timeout_s=self._rpc_timeout_s,
                )
                child.close()
                handle.compiler = _ReplicaCompiler(parent)
                self._workers.append(handle)
                self._worker_disconnects.register(parent_sock, select.POLLHUP | select.POLLERR)
                self._worker_by_rank[rank] = handle
        finally:
            if shm_fd >= 0:
                try:
                    os.close(shm_fd)
                except OSError:
                    pass

        if self._in_process_rank0:
            # All remote worker subprocesses (ranks 1..TP-1) have already been
            # spawned via Popen+exec above BEFORE Rank 0 narrows its affinity or
            # initializes any CUDA context in this process.
            _apply_rank_cpuset(0)
            global _ACTIVE_WORKER_CHANNEL
            self._prev_worker_channel = _ACTIVE_WORKER_CHANNEL
            _ACTIVE_WORKER_CHANNEL = _InProcessRank0RendezvousChannel(self)
            self._owns_worker_channel = True
            try:
                if direct_rank0_engine is not None:
                    self._rank0_engine = direct_rank0_engine
                else:
                    from vllm.keel.models.registry import create_engine

                    r0_kwargs = dict(self._engine_kwargs)
                    r0_kwargs["rank"] = 0
                    r0_kwargs.setdefault("tp_size", self._tp_size)
                    self._rank0_engine = create_engine(self._model_impl, **r0_kwargs)
            except Exception:
                self.shutdown(drain=False)
                raise

    def _abort_transport(self) -> None:
        # Frames have no request IDs. After a partial exchange, all ranks
        # must stop before another request can reuse the shared slot.
        if not self._transport_failed:
            self._transport_failed = True
            for worker in self._workers:
                worker.close()
            local = self._rank0_engine or self._direct
            if local is not None and getattr(local, "_elastic_undo", None) is not None:
                try:
                    local.elastic_phase("abort", {})
                except Exception:
                    logging.getLogger(__name__).exception(
                        "Failed to roll back local continuation"
                    )
            abort = getattr(self._rank0_engine, "abort_tp_pipeline", None)
            if abort is not None:
                with suppress(Exception):
                    abort()
            if self._session_active:
                # Preserve the transport error. Shutdown also stops rank 0.
                with suppress(Exception):
                    self.on_session_inactive()

    def _check_transport(self) -> None:
        if self._transport_failed:
            raise BrokenPipeError("TP worker transport failed")

    def _check_worker_connections(self) -> None:
        # A rank can exit after acknowledging the preceding launch.
        if self._worker_disconnects.poll(0):
            self._abort_transport()
            raise BrokenPipeError("TP worker disconnected between launches")

    def _confirm_swmr_entry(
        self,
        seq: int,
        *,
        expect_full_r0: bool,
        raw_out: list[bytes] | None = None,
    ) -> list[bytes]:
        local = self._rank0_engine
        tracer = self._bubble_tracer
        if tracer is not None:
            started = time.perf_counter_ns()
        mode, values = self._wait_swmr_done(seq, expect_full_r0=expect_full_r0)
        if tracer is not None:
            tracer._swmr_wait_ns += time.perf_counter_ns() - started
        if mode == 0:
            if _tp_verify_digest_enabled() and self._tp_size > 1:
                raise RuntimeError("TP peer receipt missing digest")
            if local is not None:
                return raw_out if raw_out is not None else []
            return list(_split_batches(values)) if expect_full_r0 else []
        if len(values) != self._tp_size:
            raise RuntimeError("incomplete TP rank receipts")
        if local is not None:
            result = _batch_bytes(raw_out) if raw_out is not None else b""
        else:
            result = values[0][1]
        verify_digest = _tp_verify_digest_enabled()
        digest = hashlib.sha256(result).digest() if verify_digest else b""
        for rank, (status, body) in enumerate(values):
            if rank == 0:
                if status != (_TP_STATUS_OK if local else _TP_STATUS_FULL):
                    raise RuntimeError(f"TP failed on rank 0 (status={status})")
            elif verify_digest:
                if status != _TP_STATUS_DIGEST or body != digest:
                    raise RuntimeError(f"TP failed or divergent rank {rank}")
            elif status != _TP_STATUS_OK:
                msg = body.decode("utf-8", errors="replace") if body else f"status={status}"
                raise RuntimeError(f"TP failed on rank {rank}: {msg}")
        if local is not None:
            return raw_out if raw_out is not None else []
        return list(_split_batches(result)) if expect_full_r0 else []

    def _confirm_all_swmr(self) -> None:
        while self._swmr_unconfirmed:
            old_seq, exp_r0, old_raw = self._swmr_unconfirmed[0]
            try:
                self._confirm_swmr_entry(old_seq, expect_full_r0=exp_r0, raw_out=old_raw)
            except BaseException as exc:
                active_t = (
                    self._pending_tickets[0] if self._pending_tickets else None
                )
                emit_failure_diagnostic(
                    exc,
                    event="engine.tp_confirm_failure",
                    rank=0,
                    tp_size=self._tp_size,
                    active_ticket=active_t,
                    engine=self,
                )
                self._abort_transport()
                raise
            self._swmr_unconfirmed.popleft()
        self._swmr_confirm_deadline = 0.0

    def _poll_unconfirmed_swmr_nonblocking(self) -> None:
        """Retire already-completed peer SWMR acks or surface peer errors without blocking."""
        if not self._swmr_unconfirmed or self._swmr is None or self._fast_ipc is None:
            return
        if _tp_verify_digest_enabled():
            return
        try_fn = getattr(self._fast_ipc, "tp_shm_try_wait_all_done", None)
        if try_fn is None:
            return
        base_addr = self._swmr.base_addr
        tp_size = self._tp_size
        start_rank = self._swmr_start_rank
        local = self._rank0_engine
        while self._swmr_unconfirmed:
            old_seq, exp_r0, _old_raw = self._swmr_unconfirmed[0]
            try:
                res = try_fn(base_addr, tp_size, old_seq, exp_r0, start_rank)
            except BaseException:
                self._abort_transport()
                raise
            if res is None:
                self._check_worker_connections()
                for w in self._workers:
                    rc = w.proc.poll()
                    if rc is not None:
                        self._abort_transport()
                        raise ExtCallError(
                            "worker_exited",
                            f"[rank {w.rank}] TP worker exited unexpectedly with code {rc}",
                        )
                if time.monotonic() >= self._swmr_confirm_deadline:
                    self._abort_transport()
                    raise TimeoutError(
                        f"timed out waiting for TP workers on SWMR seq {old_seq}"
                    )
                return
            mode, values = res
            if mode == 0:
                self._swmr_unconfirmed.popleft()
                continue
            if len(values) != tp_size:
                self._abort_transport()
                raise RuntimeError("incomplete TP rank receipts")
            for rank, (status, body) in enumerate(values):
                if rank == 0:
                    if status != (_TP_STATUS_OK if local else _TP_STATUS_FULL):
                        self._abort_transport()
                        raise RuntimeError(f"TP failed on rank 0 (status={status})")
                elif status != _TP_STATUS_OK:
                    msg = (
                        body.decode("utf-8", errors="replace")
                        if body
                        else f"status={status}"
                    )
                    self._abort_transport()
                    raise RuntimeError(f"TP failed on rank {rank}: {msg}")
            self._swmr_unconfirmed.popleft()
        self._swmr_confirm_deadline = 0.0

    def _wake_workers_for_uds(self, target_mask: int) -> int:
        self._check_transport()
        assert self._swmr is not None and self._fast_ipc is not None
        self._confirm_all_swmr()
        self._swmr_seq += 1
        seq = self._swmr_seq
        self._fast_ipc.tp_shm_publish_req(
            self._swmr.base_addr, seq, _TP_REQ_UDS_CTRL, target_mask, b""
        )
        return seq

    def _wait_swmr_done(self, seq: int, *, expect_full_r0: bool) -> tuple[int, Any]:
        try:
            return self._collect_swmr(seq, expect_full_r0=expect_full_r0)
        except BaseException:
            self._abort_transport()
            raise

    def _wait_control_ack(self, seq: int) -> None:
        mode, _ = self._wait_swmr_done(seq, expect_full_r0=False)
        if mode != 0:
            self._abort_transport()
            raise RuntimeError(f"invalid TP control ACK on SWMR seq {seq}")

    def _collect_swmr(self, seq: int, *, expect_full_r0: bool) -> tuple[int, Any]:
        assert self._swmr is not None and self._fast_ipc is not None
        start_rank = self._swmr_start_rank
        if start_rank > 0:
            expect_full_r0 = False
        deadline = time.monotonic() + self._rpc_timeout_s
        if self._swmr_confirm_deadline and self._swmr_unconfirmed:
            deadline = min(deadline, self._swmr_confirm_deadline)
        base_addr = self._swmr.base_addr
        tp_size = self._tp_size
        spin_us = self._swmr_spin_us
        wait_fn = self._fast_ipc.tp_shm_wait_all_done
        probe = getattr(self._fast_ipc, "tp_shm_try_wait_all_done", None)
        # Surface faults on later ranks promptly if an earlier peer is still
        # inside a collective. Back off on genuinely long GPU launches.
        chunk_us = 2_000
        while True:
            remaining = max(1, int((deadline - time.monotonic()) * 1e6))
            wait_us = min(chunk_us, remaining)
            if start_rank > 0:
                res = wait_fn(
                    base_addr, tp_size, seq, spin_us, wait_us, False, start_rank
                )
            else:
                res = wait_fn(base_addr, tp_size, seq, spin_us, wait_us, expect_full_r0)
            if res is None and probe is not None:
                # A lower rank may be stuck in a collective. A partial probe
                # fabricates OK for missing ranks, so only consume actual errors.
                partial = probe(base_addr, tp_size, seq, expect_full_r0, start_rank)
                if partial is not None and partial[0]:
                    for rank, (status, body) in enumerate(partial[1]):
                        if status == _TP_STATUS_ERR or (
                            status == _TP_STATUS_DIGEST and not _tp_verify_digest_enabled()
                        ):
                            msg = body.decode("utf-8", errors="replace")
                            raise RuntimeError(f"TP failed on rank {rank}: {msg}")
            if res is not None:
                mode, values = res
                if mode:
                    for rank, (status, body) in enumerate(values):
                        if status == _TP_STATUS_ERR:
                            msg = body.decode("utf-8", errors="replace")
                            raise RuntimeError(f"TP failed on rank {rank}: {msg}")
                # Consume the full rank-zero receipt before checking peer digests.
                if mode and not start_rank and values[0][0] == _TP_STATUS_SPILL:
                    remaining_s = deadline - time.monotonic()
                    if remaining_s <= 0:
                        raise TimeoutError(f"timed out waiting for TP spill on seq {seq}")
                    reply, fds = recv_json(
                        self._workers[0].sock, CTRL_KIND_REPLY, remaining_s
                    )
                    close_fds(fds)
                    if fds or reply.get("status") != "spill" or not isinstance(
                        reply.get("value"), bytes
                    ):
                        raise ValueError("invalid TP spill frame")
                    values[0] = (_TP_STATUS_FULL, reply["value"])
                return res
            self._check_worker_connections()
            for w in self._workers:
                rc = w.proc.poll()
                if rc is not None:
                    raise ExtCallError(
                        "worker_exited",
                        f"[rank {w.rank}] TP worker exited unexpectedly with code {rc}",
                    )
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for TP workers on SWMR seq {seq}"
                )
            chunk_us = min(100_000, chunk_us * 4)
            spin_us = 0

    def _in_process_rank0_rendezvous(self, tag: str, local_blob: bytes) -> bytes:
        replies: list[dict[str, Any]] = []
        for w in self._workers:
            reply, fds = w.recv_raw()
            close_fds(fds)
            replies.append(reply)

        first_error: tuple[int, dict[str, Any]] | None = None
        for w, r in zip(self._workers, replies):
            if r.get("status") == "error":
                first_error = (w.rank, r)
                break
        if first_error is not None:
            err_rank, err_reply = first_error
            code = str(err_reply.get("code", "worker_error"))
            message = str(err_reply.get("message", "TP worker error"))
            for w, r in zip(self._workers, replies):
                if r.get("status") == "rendezvous_blobs":
                    try:
                        w.send(
                            {
                                "op": "rendezvous_error",
                                "code": code,
                                "message": f"[rank {err_rank}] {message}",
                            }
                        )
                        _drain, dfds = w.recv_raw()
                        close_fds(dfds)
                    except Exception:
                        pass
            raise _RendezvousDrained(code, f"[rank {err_rank}] {message}")

        statuses = {r.get("status") for r in replies}
        if statuses != {"rendezvous_blobs"}:
            err_msg = (
                "TP worker rendezvous desynchronized: rank 0 requested rendezvous "
                "while some peer ranks did not"
            )
            for w, r in zip(self._workers, replies):
                if r.get("status") == "rendezvous_blobs":
                    try:
                        w.send(
                            {
                                "op": "rendezvous_error",
                                "code": "rendezvous_desync",
                                "message": err_msg,
                            }
                        )
                        _drain, dfds = w.recv_raw()
                        close_fds(dfds)
                    except Exception:
                        pass
            raise _RendezvousDrained("rendezvous_desync", err_msg)

        tags = {tag} | {str(r.get("tag", "")) for r in replies}
        if len(tags) != 1:
            err_msg = f"TP workers disagreed on rendezvous tag: {sorted(tags)}"
            for w in self._workers:
                try:
                    w.send(
                        {
                            "op": "rendezvous_error",
                            "code": "rendezvous_mismatch",
                            "message": err_msg,
                        }
                    )
                    _drain, dfds = w.recv_raw()
                    close_fds(dfds)
                except Exception:
                    pass
            raise _RendezvousDrained("rendezvous_mismatch", err_msg)

        combined = b"".join(
            [local_blob] + [base64.b64decode(str(r["blob_b64"])) for r in replies]
        )
        combined_b64 = base64.b64encode(combined).decode("ascii")
        for w in self._workers:
            w.send(
                {
                    "op": "rendezvous_blobs_reply",
                    "tag": tag,
                    "all_blobs_b64": combined_b64,
                }
            )
        return combined

    @staticmethod
    def _rank_message(msg, rank):
        if msg.get("op") != "elastic" or "parts" not in msg:
            return msg
        return dict(op="elastic", phase=msg["phase"],
                    data=elastic_ranks.import_frame(msg["params"], msg["parts"], rank,
                                                    check=msg["phase"] == "check"))

    def _broadcast_with_rank0(
        self, msg: dict[str, Any], rank0_fn: Any
    ) -> tuple[Any, list[dict[str, Any]]]:
        assert self._in_process_rank0 and self._rank0_engine is not None
        is_shutdown = msg.get("op") == "shutdown"
        swmr_seq = (
            self._wake_workers_for_uds(self._remote_ranks_mask)
            if self._swmr is not None
            else 0
        )
        try:
            for w in self._workers:
                w.send(self._rank_message(msg, w.rank))
            try:
                r0_res = rank0_fn()
            except _RendezvousDrained:
                raise
            except Exception as exc:
                # Peers can be blocked in a collective rank zero never reached.
                # Poison the group before the SWMR finally block can await them.
                if msg["op"] in ("load_weights", "prepare", "raw", "aux"):
                    self._abort_transport()
                    raise
                # Unblock any remote worker waiting in rendezvous before re-raising.
                code = exc.code if isinstance(exc, ExtCallError) else "worker_error"
                message = safe_error_summary(exc)[:512]
                for w in self._workers:
                    try:
                        rep, fds = w.recv_raw()
                        close_fds(fds)
                        if rep.get("status") == "rendezvous_blobs":
                            w.send(
                                {
                                    "op": "rendezvous_error",
                                    "code": code,
                                    "message": f"[rank 0] {message}",
                                }
                            )
                            _drain, dfds = w.recv_raw()
                            close_fds(dfds)
                    except Exception:
                        pass
                raise

            replies: list[dict[str, Any]] = []
            for w in self._workers:
                reply, fds = w.recv_raw()
                close_fds(fds)
                replies.append(reply)

            for w, r in zip(self._workers, replies):
                if r.get("status") == "error":
                    code = str(r.get("code", "worker_error"))
                    message = str(r.get("message", "TP worker error"))
                    for w2, r2 in zip(self._workers, replies):
                        if r2.get("status") == "rendezvous_blobs":
                            try:
                                w2.send(
                                    {
                                        "op": "rendezvous_error",
                                        "code": code,
                                        "message": f"[rank {w.rank}] {message}",
                                    }
                                )
                                _drain, dfds = w2.recv_raw()
                                close_fds(dfds)
                            except Exception:
                                pass
                    raise ExtCallError(code, f"[rank {w.rank}] {message}")

            if any(r.get("status") == "rendezvous_blobs" for r in replies):
                err_msg = (
                    "TP worker rendezvous desynchronized: rank 0 finished "
                    "while peer ranks requested rendezvous"
                )
                for w, r in zip(self._workers, replies):
                    if r.get("status") == "rendezvous_blobs":
                        try:
                            w.send(
                                {
                                    "op": "rendezvous_error",
                                    "code": "rendezvous_desync",
                                    "message": err_msg,
                                }
                            )
                            _drain, dfds = w.recv_raw()
                            close_fds(dfds)
                        except Exception:
                            pass
                raise ExtCallError("rendezvous_desync", err_msg)

            return r0_res, replies
        finally:
            if swmr_seq > 0 and not is_shutdown and not self._transport_failed:
                self._wait_control_ack(swmr_seq)

    def _broadcast(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        is_shutdown = msg.get("op") == "shutdown"
        swmr_seq = (
            self._wake_workers_for_uds(_ALL_RANKS_MASK) if self._swmr is not None else 0
        )
        try:
            for w in self._workers:
                w.send(self._rank_message(msg, w.rank))
            while True:
                replies: list[dict[str, Any]] = []
                for w in self._workers:
                    reply, fds = w.recv_raw()
                    close_fds(fds)
                    replies.append(reply)

                # Check if any rank failed; unblock peers waiting in rendezvous before raising.
                first_error: tuple[int, dict[str, Any]] | None = None
                for idx, r in enumerate(replies):
                    if r.get("status") == "error":
                        first_error = (idx, r)
                        break
                if first_error is not None:
                    err_rank, err_reply = first_error
                    code = str(err_reply.get("code", "worker_error"))
                    message = str(err_reply.get("message", "TP worker error"))
                    for w, r in zip(self._workers, replies):
                        if r.get("status") == "rendezvous_blobs":
                            try:
                                w.send(
                                    {
                                        "op": "rendezvous_error",
                                        "code": code,
                                        "message": f"[rank {err_rank}] {message}",
                                    }
                                )
                                _drain, dfds = w.recv_raw()
                                close_fds(dfds)
                            except Exception:
                                pass
                    raise ExtCallError(code, f"[rank {err_rank}] {message}")

                statuses = {r.get("status") for r in replies}
                if statuses == {"rendezvous_blobs"}:
                    tags = {str(r.get("tag", "")) for r in replies}
                    if len(tags) != 1:
                        err_msg = (
                            f"TP workers disagreed on rendezvous tag: {sorted(tags)}"
                        )
                        for w in self._workers:
                            try:
                                w.send(
                                    {
                                        "op": "rendezvous_error",
                                        "code": "rendezvous_mismatch",
                                        "message": err_msg,
                                    }
                                )
                                _drain, dfds = w.recv_raw()
                                close_fds(dfds)
                            except Exception:
                                pass
                        raise ExtCallError("rendezvous_mismatch", err_msg)
                    tag = next(iter(tags))
                    combined = b"".join(
                        base64.b64decode(str(r["blob_b64"])) for r in replies
                    )
                    combined_b64 = base64.b64encode(combined).decode("ascii")
                    for w in self._workers:
                        w.send(
                            {
                                "op": "rendezvous_blobs_reply",
                                "tag": tag,
                                "all_blobs_b64": combined_b64,
                            }
                        )
                    continue

                if "rendezvous_blobs" in statuses:
                    err_msg = "TP worker rendezvous desynchronized: some ranks finished while others requested rendezvous"
                    for w, r in zip(self._workers, replies):
                        if r.get("status") == "rendezvous_blobs":
                            try:
                                w.send(
                                    {
                                        "op": "rendezvous_error",
                                        "code": "rendezvous_desync",
                                        "message": err_msg,
                                    }
                                )
                                _drain, dfds = w.recv_raw()
                                close_fds(dfds)
                            except Exception:
                                pass
                    raise ExtCallError("rendezvous_desync", err_msg)

                return replies
        finally:
            if swmr_seq > 0 and not is_shutdown and not self._transport_failed:
                self._wait_control_ack(swmr_seq)

    def load_weights(self) -> None:
        if self._direct is not None:
            self._direct.load_weights()
            return
        if self._in_process_rank0:
            assert self._rank0_engine is not None
            self._broadcast_with_rank0(
                {"op": "load_weights"}, self._rank0_engine.load_weights
            )
            return
        self._broadcast({"op": "load_weights"})

    def _all(self, op, **kw):
        self._check_transport()
        msg = dict(op=op, **kw)
        if self._direct:
            return [_invoke(self._direct, msg, [])]
        if self._rank0_engine:
            x, replies = self._broadcast_with_rank0(
                msg, lambda: _invoke(self._rank0_engine, self._rank_message(msg, 0), [])
            )
            return [x] + [r["value"] for r in replies]
        return [r["value"] for r in self._broadcast(msg)]

    def _one(self, rank, msg, fds):
        if rank < 0 or rank >= self.tp_size:
            close_fds(fds)
            raise ValueError("invalid rank")
        try:
            self._check_transport()
            if rank == 0 and (self._direct or self._rank0_engine):
                self._confirm_all_swmr()
                return _invoke(self._direct or self._rank0_engine, msg, fds), []
            seq = self._wake_workers_for_uds(1 << rank) if self._swmr else 0
            out = []
            try:
                try:
                    reply, out = self._worker_by_rank[rank].call(msg, fds)
                finally:
                    if seq and not self._transport_failed:
                        self._wait_control_ack(seq)
                if out and msg["op"] != "export":
                    raise ValueError("unexpected TP reply descriptors")
                return reply["value"], out
            except BaseException:
                close_fds(out)
                raise
        finally:
            close_fds(fds)

    def set_output_limit(self, size):
        self._all("limit", size=size)

    def offer(self, session_id):
        offers = self._all("offer", session_id=session_id)
        if self._direct:
            return offers[0]
        if offers[0]["execution_options"][0]["owner"] != "step":
            raise ValueError("native scheduler owns its TP group")
        return merge_offers(offers, self.tp_size)

    def select(self, plan):
        self._check_transport()
        self._confirm_all_swmr()
        if self.has_pending_step():
            raise RuntimeError("cannot select a plan with pending TP tickets")
        super().select(plan)
        compilers = self._all("select", plan=plan)
        self.submit_compile_async = (
            self._submit_group_compile if self._workers and all(compilers) else None
        )

    def bind_region(self, spec, fds):
        try:
            if len(fds) != spec.expected_fd_count():
                raise ValueError("invalid FD count for binding")
            msg = dict(op="bind", binding=spec.to_dict())
        except BaseException:
            close_fds(fds)
            raise
        self._one(spec.rank, msg, fds)
        self._pool_ranks.setdefault(spec.region_id, set()).add(spec.rank)

    def export_region(self, region_id, region_gen, rank, kind):
        self._check_transport()
        self._confirm_all_swmr()
        if not rank and (self._direct or self._rank0_engine):
            binding, fds = (self._direct or self._rank0_engine).export_region(
                region_id, region_gen, rank, kind
            )
        else:
            obj, fds = self._one(
                rank, dict(op="export", args=[region_id, region_gen, rank, kind]), []
            )
            try:
                binding = p.RegionBinding.from_dict(obj)
            except Exception:
                close_fds(fds)
                raise
        self._pool_ranks.setdefault(region_id, set()).add(rank)
        return binding, fds

    def unbind_region(self, region_id):
        self.drain_pipelined_step_raw()
        ranks = self._pool_ranks.get(region_id, set())
        for rank in list(ranks):
            self._one(rank, dict(op="unbind", region_id=region_id), [])
            ranks.remove(rank)
        self._pool_ranks.pop(region_id, None)

    def attach_buffer(self, spec, fd):
        try:
            for rank in range(self.tp_size):
                self._one(rank, dict(op="attach", spec=spec.to_dict()), [os.dup(fd)])
        finally:
            os.close(fd)

    def detach_buffer(self, buffer_id):
        self.drain_pipelined_step_raw()
        self._all("detach", buffer_id=buffer_id)

    def prepare_ranks(self, purpose):
        return self._all("prepare", purpose=purpose.value)

    def elastic_cut_support(self):
        return self.elastic_control(dict(version=1, op="support"))[0]

    def _slot_control(self, op, ref, **params):
        slot = dict(slot=ref.slot, generation=ref.generation)
        return self.elastic_control(dict(version=1, op=op, slot_ref=slot, **params))

    def freeze_slot(self, slot_ref, cut_meta):
        return self._slot_control("freeze_slot", slot_ref, cut_meta=cut_meta)

    def export_slot_state(self, slot_ref, cut_meta, *, grants):
        return self._slot_control(
            "export_slot_state", slot_ref, cut_meta=cut_meta, grants=grants
        )

    def import_slot_inactive(self, target_slot_ref, manifest, state_payload):
        return self._slot_control(
            "import_slot_inactive", target_slot_ref,
            manifests=manifest, states=state_payload,
        )

    def activate_slot(self, slot_ref, owner_epoch):
        return self._slot_control("activate_slot", slot_ref, owner_epoch=owner_epoch)

    def thaw_slot(self, slot_ref):
        return self._slot_control("thaw_slot", slot_ref)

    def migrate_batch(self, op, items):
        """Run one vendor check/apply/commit transaction across all selected slots."""
        return self.elastic_control(dict(version=1, op=op, items=items))

    def elastic_control(self, params):
        """All worker ACKs are drained before the next phase, including failures."""
        limit = transaction_limit(params)
        encode_portable(params, limit)
        self._check_transport()
        standard = (
            params.get("op") == "standard" and params["schema"] != "profile_activation"
        )
        action = params["action"] if standard else None
        source = action in ("freeze_slot", "export_slot_state", "thaw_slot")
        if standard and self._direct is not None:
            try:
                return self._direct.elastic_control(params)
            except BaseException:
                if self._direct._elastic_failed:
                    self._abort_transport()
                raise
        parts = {}
        if action == "import_slot_inactive":
            params, chunks = elastic_ranks.scatter(params, self.tp_size)
            parts["parts"] = chunks
        self._confirm_all_swmr()
        # Each source rank verifies its own touched slots. Import still
        # requires a fully retired target journal before publishing mappings.
        if not source and (self.has_pending_step() or self._pending_tickets):
            raise ValueError("pending TP tickets")

        def phase(name):
            if name == "commit" and self._rank0_engine is not None:
                # Keep the local journal until every peer and SWMR ACK retires.
                _, replies = self._broadcast_with_rank0(
                    dict(op="elastic", phase=name, params={}), lambda: None
                )
                if len(replies) != self.tp_size - 1 or any(
                    r != {"status": "ok", "value": None} for r in replies
                ):
                    raise RuntimeError("invalid TP commit acknowledgement")
                self._rank0_engine.elastic_phase(name, params)
                return
            if name in ("abort", "commit"):
                values = self._all("elastic", phase=name, params={})
            else:
                values = self._all("elastic", phase=name, params=params, **parts)
            if name in ("commit", "abort") and (
                len(values) != self.tp_size or any(v is not None for v in values)
            ):
                raise RuntimeError("invalid TP transaction acknowledgement")
            return values

        try:
            checks = phase("check")
            if len(checks) != self.tp_size or len(set(checks)) != 1:
                raise ValueError("TP operation or ticket disagreement")
            values = phase("apply")
            if len(values) != self.tp_size:
                raise ValueError("partial TP cut response")
            if action in ("freeze_slot", "export_slot_state"):
                values = [elastic_ranks.collect(action, values, params["body"]["slot"])]
            else:
                if len({v["agreement"] if "agreement" in v else digest(v)
                        for v in values}) != 1:
                    raise ValueError("TP cut disagreement")
                if action == "import_slot_inactive":
                    for value in values:
                        value.pop("agreement")
                    if any(v != values[0] for v in values):
                        raise ValueError("TP import disagreement")
                encode_portable(values, limit)
        except BaseException:
            if self._transport_failed:
                raise
            try:
                phase("abort")
            except BaseException:
                self._abort_transport()
                raise
            raise
        try:
            phase("commit")
        except BaseException:
            self._elastic_failed = True
            self._abort_transport()
            raise
        return values

    def ext_call(self, name, params, fds):
        key = name.removeprefix("std.")
        if key in EXTENT_ACTIONS:
            try:
                body = extent_request(key, params, fds)
                rank = body["rank"]
                if rank not in self._pool_ranks.get(body["region_id"], ()):
                    raise ValueError("unknown KV region on rank")
                if self.has_pending_step() or self._pending_tickets:
                    raise ValueError("pending TP tickets")
            except BaseException:
                close_fds(fds)
                raise
            try:
                return self._one(rank, dict(op="kv_extent", name=key, params=body), fds)
            except BaseException as exc:
                local = self._direct or self._rank0_engine
                if (getattr(local, "_elastic_failed", False)
                        or getattr(exc, "code", None) in (
                            "extent_indeterminate", VmmQuarantineError.code
                        )):
                    self._elastic_failed = True
                raise
        if fds:
            close_fds(fds)
            raise ValueError("unexpected TP descriptors")
        if name.removeprefix("std.") in OPERATIONS:
            return self.elastic_control(standard_call(name, params))[0], []
        if name == CONTROL:
            if not isinstance(params, dict) or params.get("op") == "standard":
                raise ValueError("invalid vendor continuation")
            return self.elastic_control(params), []
        values = self._all("ext", name=name, params=params)
        return values[0] if len(values) == 1 else values, []

    def health(self):
        if self._transport_failed:
            return False, "TP worker transport failed"
        states = self._all("health")
        return all(x[0] for x in states), str(states)

    def on_session_active(self):
        self._check_transport()
        if self._closed:
            raise RuntimeError("TP proxy closed")
        if self._session_active:
            return
        self._session_active = True
        try:
            self._all("session_active")
        except BaseException:
            try:
                self.on_session_inactive()
            except Exception:
                self._abort_transport()
            raise

    def abort_pending_steps(self) -> None:
        if self._workers and (self._swmr_unconfirmed or self.has_pending_step()):
            self._abort_transport()

    def on_session_inactive(self):
        if not self._session_active:
            return
        if self._transport_failed:
            self._session_active = False
            if self._rank0_engine is not None:
                self._rank0_engine.on_session_inactive()
            return
        try:
            self.drain_pipelined_step_raw()
            self._all("session_inactive")
            self._session_active = False
        except Exception:
            self._abort_transport()
            raise

    def _submit_shared_aux(self, cmd, cancelled=False):
        self._check_transport()
        return self._rank0_engine.submit_aux_async(
            cmd, cancelled, replica_submit=self._submit_replica_compiles
        )

    def _submit_replica_compiles(self, raw):
        return [w.compiler.submit(raw) for w in self._workers]

    def _submit_group_compile(self, cmd):
        if (
            cmd.flags or cmd.dependencies or cmd.input_slices or cmd.output_grants
            or cmd.ext or len(cmd.artifact_keys) != 1
            or self.registry.lookup(cmd.task_schema_id, "aux") != "std.constraint_compile"
        ):
            return None
        self._check_transport()
        jobs = []
        try:
            if self._rank0_engine is not None:
                local = Future()

                def deliver(done):
                    try:
                        item = done.result().items[0]
                        if item.status != p.AuxItemStatus.OK:
                            raise ValueError("local compilation failed")
                        local.set_result(item.flags)
                    except Exception as exc:
                        local.set_exception(exc)

                self._rank0_engine._start_constraint_compile(cmd).add_done_callback(deliver)
                jobs.append(local)
            raw = c.encode_aux_submit(cmd)
            jobs.extend(w.compiler.submit(raw, full=True) for w in self._workers)
        except Exception as exc:
            failed = Future()
            failed.set_exception(exc)
            jobs = [failed]
        return _GroupCompile(cmd, jobs)

    @property
    def local_constraint_submit(self):
        """Expose CPU work without accessing the shared TP command slot."""
        if self._direct is not None:
            return getattr(self._direct, "submit_aux_async", None)
        owner = getattr(self._rank0_engine, "_is_shared_grammar_owner", None)
        if callable(owner) and owner():
            if hasattr(self._rank0_engine, "prefetch_replica") and self._workers:
                return self._submit_shared_aux
            return getattr(self._rank0_engine, "submit_aux_async", None)
        return None

    @property
    def submit_aux_async(self):
        return self.local_constraint_submit

    def run_aux(self, cmd, cancelled=False, *, kickoff=False):
        raw = c.encode_aux_submit(cmd)
        try:
            values = (
                self._all("aux", data=raw, cancelled=cancelled, kickoff=True)
                if kickoff
                else self._all("aux", data=raw, cancelled=cancelled)
            )
            if len(set(values)) != 1:
                # A rank-local compile rejection invalidates only this admission.
                # No buffer or device state is published by an inline compile.
                if (
                    not cancelled and not cmd.flags and len(cmd.artifact_keys) == 1
                    and not cmd.input_slices and not cmd.output_grants and not cmd.ext
                    and self.registry.lookup(cmd.task_schema_id, "aux")
                    == "std.constraint_compile"
                ):
                    replies = [c.decode_aux_done(value) for value in values]
                    if all(
                        reply.ticket == cmd.ticket and reply.readers_released
                        and not reply.ext and len(reply.items) == 1
                        and reply.items[0].artifact_id == cmd.artifact_keys[0].artifact_id
                        and not reply.items[0].valid_offset and not reply.items[0].valid_bytes
                        and reply.items[0].status in (p.AuxItemStatus.OK, p.AuxItemStatus.FAILED)
                        for reply in replies
                    ):
                        for reply in replies:
                            if reply.items[0].status == p.AuxItemStatus.FAILED:
                                return reply
                raise RuntimeError("aux rank divergence")
            return c.decode_aux_done(values[0])
        except BaseException as exc:
            emit_failure_diagnostic(
                exc,
                event="engine.tp_submit_failure",
                rank=0,
                tp_size=self._tp_size,
                ticket=cmd.ticket,
                active_ticket=cmd.ticket,
                engine=self,
            )
            if self._workers:
                self._abort_transport()
            raise

    def run_batch(self, batch):
        self._check_transport()
        return c.decode_step_done(self.run_batch_raw(c.encode_step_submit(batch)))

    def run_batch_raw(self, raw):
        return self.run_batches_raw_pipelined([raw])[0]

    def has_pending_step(self) -> bool:
        if self._direct is not None:
            fn = getattr(self._direct, "has_pending_step", None)
            return bool(fn()) if callable(fn) else False
        if self._rank0_engine is not None:
            fn = getattr(self._rank0_engine, "has_pending_step", None)
            return bool(fn()) if callable(fn) else False
        return bool(self._pending_tickets)

    @property
    def worker_gc_enabled(self) -> bool:
        return bool(self._idle_gc)

    def busy_gc_due(self) -> bool:
        if self._direct is not None:
            return self._direct.busy_gc_due()
        if self._swmr is None:
            # UDS-only batches retire synchronously and have no live SWMR lane.
            return not self.has_pending_step() and any(self._all("busy_gc_due"))
        if self._rank0_engine is not None and self._rank0_engine.busy_gc_due():
            return True
        load = get_atomic_lib().load_u64
        for worker in self._workers:
            address = self._swmr.gc_word(worker.rank)
            if address is None:
                # A mapping without the optional tail can still exchange RPCs.
                return any(self._all("busy_gc_due"))
            if load(address):
                return True
        return False

    def collect_idle_gc(self, *, pressure_only: bool) -> bool:
        if not self._idle_gc or self.has_pending_step() or self._swmr_unconfirmed:
            return False
        # No rank can enqueue a successor while the coordinator owns the loop.
        return all(self._all("idle_gc_ready")) and all(
            self._all("idle_gc", pressure_only=pressure_only)
        )

    def restore_worker_gc(self) -> None:
        local = self._direct or self._rank0_engine
        if local is not None and hasattr(local, "restore_worker_gc"):
            local.restore_worker_gc()

    def is_pending_step_ready(self) -> bool:
        if self._direct is not None:
            fn = getattr(self._direct, "is_pending_step_ready", None)
            return bool(fn()) if callable(fn) else True
        if self._rank0_engine is not None:
            fn = getattr(self._rank0_engine, "is_pending_step_ready", None)
            return bool(fn()) if callable(fn) else True
        return bool(self._pending_tickets)

    def _validate_submit_order(self, submits):
        if self._closed:
            raise RuntimeError("TP proxy closed")
        last = self.last_ticket
        for raw in submits:
            ticket = p.WIRE_U64.unpack_from(raw)[0]
            if ticket <= last:
                raise ValueError(f"nonmonotone ticket {ticket}")
            last = ticket

    def _match_receipts(self, submits, receipts, *, drained=None):
        """Retire FIFO tickets, leaving at most one persistent GPU successor."""
        pending = self._pending_tickets
        try:
            for raw in submits:
                self.last_ticket = p.WIRE_U64.unpack_from(raw)[0]
                pending.append(self.last_ticket)
            for raw in receipts:
                ticket = _STEP_DONE_HDR.unpack_from(raw)[0]
                if not pending or ticket != pending[0]:
                    raise RuntimeError(f"unexpected TP receipt ticket {ticket}")
                pending.popleft()
            if len(pending) > (0 if drained else 1):
                raise RuntimeError(f"missing TP receipt ticket {pending[0]}")
            if drained is False and not pending:
                raise RuntimeError("pending TP step has no ticket")
        except BaseException:
            self._abort_transport()
            raise
        return receipts

    def _trace_remote_retirements(self, count: int) -> None:
        tracer = self._bubble_tracer
        if tracer is not None:
            for _ in range(count):
                tracer.end_step(
                    self._remote_trace_tokens.popleft(), pipelined=True,
                    swmr_wait_us=tracer.take_swmr_wait_us(),
                )

    def submit_pipelined_steps_raw(self, raw_submits):
        self._check_transport()
        if not raw_submits:
            return []
        self._validate_submit_order(raw_submits)
        if self._workers and len(raw_submits) > 1:
            # A peer may fault between tickets. Keep the GPU pipeline alive,
            # but give each launch its own all-rank confirmation boundary.
            done = []
            for raw in raw_submits:
                done.extend(self.submit_pipelined_steps_raw([raw]))
            return done
        local = self._direct or self._rank0_engine
        tracer = self._bubble_tracer
        inner_tracer = tracer if (tracer is not None and local is not None) else None
        try:
            if self._direct is not None:
                submit_fn = getattr(self._direct, "submit_pipelined_steps_raw", None)
                if callable(submit_fn):
                    receipts = (
                        submit_fn(raw_submits, tracer=inner_tracer)
                        if inner_tracer is not None
                        else submit_fn(raw_submits)
                    )
                    return self._match_receipts(
                        raw_submits, receipts, drained=not self.has_pending_step()
                    )
                return self.run_batches_raw_pipelined(raw_submits)

            if self._swmr_unconfirmed:
                self._poll_unconfirmed_swmr_nonblocking()
            data = _batch_bytes(raw_submits)
            if not self._swmr or len(data) > self._swmr.req_cap:
                pre_done = self.drain_pipelined_step_raw()
                return pre_done + self.run_batches_raw_pipelined(raw_submits)

            # Publication allows every peer to execute, including release ops
            # and collectives. Only immutable wire decoding can precede the ACK.
            prepared = None
            if self._swmr_unconfirmed:
                prepare = getattr(local, "prepare_pipeline_metadata", None)
                if callable(prepare) and callable(
                    getattr(local, "submit_pipelined_steps_raw", None)
                ):
                    prepared = prepare(raw_submits[0])
                self._confirm_all_swmr()
            self._check_worker_connections()
            next_seq = self._swmr_seq + 1
            self._swmr_seq = next_seq
            self._fast_ipc.tp_shm_publish_req(
                self._swmr.base_addr,
                next_seq,
                _TP_REQ_PIPE_STEP,
                self._remote_ranks_mask,
                data,
            )
            if local is not None:
                if inner_tracer is not None:
                    inner_tracer.begin_local_receipt()
                # A peer may discover an asynchronous failure only while
                # retiring the predecessor. An ordinary OK payload on rank
                # zero cannot certify such a receipt.
                needs_confirm = getattr(local, "pending_step_requires_tp_confirm", None)
                confirm_predecessor = callable(needs_confirm) and needs_confirm()
                submit_fn = getattr(local, "submit_pipelined_steps_raw", None)
                if prepared is not None:
                    raw_out = submit_fn(
                        raw_submits, tracer=inner_tracer, first_metadata=prepared
                    )
                elif callable(submit_fn):
                    raw_out = (
                        submit_fn(raw_submits, tracer=inner_tracer)
                        if inner_tracer is not None
                        else submit_fn(raw_submits)
                    )
                else:
                    raw_out = (
                        local.run_batches_raw_pipelined(raw_submits, tracer=inner_tracer)
                        if inner_tracer is not None
                        else local.run_batches_raw_pipelined(raw_submits)
                    )
                prior_count = len(self._pending_tickets)
                pending = self.has_pending_step()
                self._match_receipts(raw_submits, raw_out, drained=not pending)
                self._swmr_unconfirmed.append((next_seq, False, raw_out))
                # An empty retirement list is part of the rank agreement too.
                if (
                    _tp_verify_digest_enabled()
                    or confirm_predecessor
                    or not pending
                    or not self._swmr_deferred_confirm
                    or len(raw_out) > prior_count
                    or any(p.WIRE_U32.unpack_from(raw, c.STEP_OP_COUNT_OFFSET)[0] for raw in raw_submits)
                    or not hasattr(self._fast_ipc, "tp_shm_try_wait_all_done")
                    or any(_raw_step_done_requires_sync_confirm(b) for b in raw_out)
                ):
                    self._confirm_all_swmr()
                else:
                    # The previous lane is confirmed before every local launch.
                    # Idle polls must share one deadline even if CUDA never wakes.
                    self._swmr_confirm_deadline = time.monotonic() + self._rpc_timeout_s
                    self._poll_unconfirmed_swmr_nonblocking()
                return raw_out

            if tracer is not None:
                self._remote_trace_tokens.extend(
                    tracer.begin_step(raw_submit=raw) for raw in raw_submits
                )
            self._swmr_unconfirmed.append((next_seq, True, None))
            # Remote rank 0 must return its completed StepDone bytes from this seq.
            out_bytes: list[bytes] = []
            while self._swmr_unconfirmed:
                s, exp_r0, _ = self._swmr_unconfirmed[0]
                out_bytes.extend(self._confirm_swmr_entry(s, expect_full_r0=exp_r0))
                self._swmr_unconfirmed.popleft()
            self._match_receipts(raw_submits, out_bytes)
            self._trace_remote_retirements(len(out_bytes))
            return out_bytes
        except BaseException as exc:
            active_t = self._pending_tickets[0] if self._pending_tickets else None
            emit_failure_diagnostic(
                exc,
                event="engine.tp_submit_failure",
                rank=0,
                tp_size=self._tp_size,
                active_ticket=active_t,
                engine=self,
            )
            if self._workers:
                self._abort_transport()
            raise
        finally:
            if inner_tracer is not None:
                inner_tracer.finish_local_receipt()

    def poll_pipelined_step_raw(self):
        self._check_transport()
        if not self.has_pending_step():
            return []
        if self._direct is not None:
            poll_fn = getattr(self._direct, "poll_pipelined_step_raw", None)
            if not callable(poll_fn):
                return []
            tracer = self._bubble_tracer
            out = poll_fn(tracer=tracer) if tracer is not None else poll_fn()
            return self._match_receipts((), out, drained=not self.has_pending_step())
        if self._rank0_engine is not None:
            ready_fn = getattr(self._rank0_engine, "is_pending_step_ready", None)
            if callable(ready_fn) and not ready_fn():
                self._poll_unconfirmed_swmr_nonblocking()
                if not self._swmr_unconfirmed:
                    self._check_worker_connections()
                return []
        # A remote rank zero has no locally queryable CUDA event. Its pending
        # receipt must be collected even if no successor ever arrives.
        return self.drain_pipelined_step_raw()

    def drain_pipelined_step_raw(self):
        if self._direct is not None:
            drain_fn = getattr(self._direct, "drain_pipelined_step_raw", None)
            if not callable(drain_fn):
                return []
            tracer = self._bubble_tracer
            out = drain_fn(tracer=tracer) if tracer is not None else drain_fn()
            return self._match_receipts((), out, drained=True)
        if not self.has_pending_step() and not self._swmr_unconfirmed:
            return []
        self._check_transport()
        local = self._rank0_engine
        tracer = self._bubble_tracer
        inner_tracer = tracer if (tracer is not None and local is not None) else None
        try:
            self._confirm_all_swmr()
            if not self.has_pending_step():
                return []
            if not self._swmr:
                values = self._all("pipe_drain")
                if len(set(values)) != 1:
                    raise RuntimeError("TP pipe_drain divergence")
                return self._match_receipts((), list(_split_batches(values[0])), drained=True)
            self._check_worker_connections()
            next_seq = self._swmr_seq + 1
            self._swmr_seq = next_seq
            self._fast_ipc.tp_shm_publish_req(
                self._swmr.base_addr,
                next_seq,
                _TP_REQ_PIPE_DRAIN,
                self._remote_ranks_mask,
                b"",
            )
            if local is not None:
                drain_fn = getattr(local, "drain_pipelined_step_raw", None)
                if inner_tracer is not None:
                    inner_tracer.begin_local_receipt()
                raw_out = (
                    (drain_fn(tracer=inner_tracer) if inner_tracer is not None else drain_fn())
                    if callable(drain_fn)
                    else []
                )
                self._confirm_swmr_entry(next_seq, expect_full_r0=False, raw_out=raw_out)
                return self._match_receipts((), raw_out, drained=True)
            out = self._confirm_swmr_entry(next_seq, expect_full_r0=True)
            self._match_receipts((), out, drained=True)
            self._trace_remote_retirements(len(out))
            return out
        except BaseException as exc:
            active_t = self._pending_tickets[0] if self._pending_tickets else None
            emit_failure_diagnostic(
                exc,
                event="engine.tp_submit_failure",
                rank=0,
                tp_size=self._tp_size,
                active_ticket=active_t,
                engine=self,
            )
            if self._workers:
                self._abort_transport()
            raise
        finally:
            if inner_tracer is not None:
                inner_tracer.finish_local_receipt()

    def run_batches_raw_pipelined(self, raw_submits):
        self._check_transport()
        if not raw_submits:
            return []
        if self.has_pending_step() or self._swmr_unconfirmed:
            if self.has_pending_step():
                raise RuntimeError("cannot call run_batches_raw_pipelined with unretired pending step")
            self._confirm_all_swmr()
        self._validate_submit_order(raw_submits)
        if self._workers and len(raw_submits) > 1:
            done = self.submit_pipelined_steps_raw(raw_submits)
            done.extend(self.drain_pipelined_step_raw())
            return done
        local = self._direct or self._rank0_engine
        tracer = self._bubble_tracer
        outer_tokens = None
        inner_tracer = tracer if (tracer is not None and local is not None) else None
        if tracer is not None and inner_tracer is None:
            outer_tokens = [
                tracer.begin_step(raw_submit=raw, engine=local) for raw in raw_submits
            ]
        try:
            if self._direct:
                out = (
                    local.run_batches_raw_pipelined(raw_submits, tracer=inner_tracer)
                    if inner_tracer is not None
                    else local.run_batches_raw_pipelined(raw_submits)
                )
                return self._match_receipts(raw_submits, out, drained=True)
            data = _batch_bytes(raw_submits)
            if not self._swmr or len(data) > self._swmr.req_cap:
                if local is not None and inner_tracer is not None:
                    value, replies = self._broadcast_with_rank0(
                        {"op": "raw", "data": data},
                        lambda: _batch_bytes(
                            local.run_batches_raw_pipelined(raw_submits, tracer=inner_tracer)
                        ),
                    )
                    values = [value] + [reply["value"] for reply in replies]
                else:
                    values = self._all("raw", data=data)
                if len(set(values)) != 1:
                    raise RuntimeError("TP result divergence")
                return self._match_receipts(
                    raw_submits, list(_split_batches(values[0])), drained=True
                )
            self._check_worker_connections()
            self._swmr_seq += 1
            seq = self._swmr_seq
            self._fast_ipc.tp_shm_publish_req(
                self._swmr.base_addr, seq, _TP_REQ_BATCH, self._remote_ranks_mask, data
            )
            if local:
                if inner_tracer is not None:
                    inner_tracer.begin_local_receipt()
                raw_out = (
                    local.run_batches_raw_pipelined(raw_submits, tracer=inner_tracer)
                    if inner_tracer is not None
                    else local.run_batches_raw_pipelined(raw_submits)
                )
            else:
                raw_out = None
            out = self._confirm_swmr_entry(
                seq, expect_full_r0=not local, raw_out=raw_out
            )
            return self._match_receipts(raw_submits, out, drained=True)
        except BaseException:
            # A peer may have executed the batch or still be reading its slot.
            # Only a complete, consistent result permits another publication.
            if self._workers:
                self._abort_transport()
            raise
        finally:
            if inner_tracer is not None:
                inner_tracer.finish_local_receipt()
            if outer_tokens is not None and tracer is not None:
                for token in outer_tokens:
                    tracer.end_step(
                        token, engine=local, pipelined=len(raw_submits) > 1,
                        swmr_wait_us=tracer.take_swmr_wait_us(),
                    )

    def shutdown(self, drain: bool = True) -> None:
        if self._closed:
            return
        if not drain:
            self.abort_pending_steps()
        if not self._transport_failed:
            with suppress(Exception):
                self.drain_pipelined_step_raw()
        self._closed = True
        try:
            self.on_session_inactive()
        except Exception:
            self._abort_transport()
        self._remote_trace_tokens.clear()
        self._pending_tickets.clear()
        self._swmr_unconfirmed.clear()
        if self._bubble_tracer is not None:
            self._bubble_tracer.close()
        if self._direct is not None:
            self._direct.shutdown(drain=drain)
            return
        if self._in_process_rank0:
            try:
                if self._transport_failed:
                    if self._rank0_engine is not None:
                        self._rank0_engine.shutdown(drain=False)
                elif self._workers and self._rank0_engine is not None:
                    self._broadcast_with_rank0(
                        {"op": "shutdown", "drain": drain},
                        lambda: self._rank0_engine.shutdown(drain=drain),
                    )
                else:
                    if self._workers:
                        self._broadcast({"op": "shutdown", "drain": drain})
                    if self._rank0_engine is not None:
                        self._rank0_engine.shutdown(drain=drain)
            except Exception:
                try:
                    if self._rank0_engine is not None:
                        self._rank0_engine.shutdown(drain=False)
                except Exception:
                    pass
            finally:
                if self._owns_worker_channel:
                    global _ACTIVE_WORKER_CHANNEL
                    _ACTIVE_WORKER_CHANNEL = self._prev_worker_channel
                    self._owns_worker_channel = False
        elif not self._transport_failed:
            try:
                self._broadcast({"op": "shutdown", "drain": drain})
            except Exception:
                pass
        for w in self._workers:
            w.close()
        try:
            _reap_ranks([w.proc for w in self._workers])
        finally:
            self._workers.clear()
            self._worker_by_rank.clear()
            if self._swmr is not None:
                self._swmr.close()
                self._swmr = None
            for env_key, prev_val in self._saved_master_env.items():
                if prev_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = prev_val
            self._saved_master_env.clear()


def _parse_cpulist(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi >= lo:
                cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(tok))
    return cpus


def _apply_rank_cpuset(rank: int) -> None:
    """Pin this TP worker process to its per-rank slice from ``KEEL_RANK_CPUSETS`` if set."""
    raw = env_str("KEEL_RANK_CPUSETS")
    if not raw or rank < 0 or not hasattr(os, "sched_setaffinity"):
        return
    parts = [p.strip() for p in raw.split(";")]
    if rank >= len(parts) or not parts[rank]:
        return
    try:
        want = _parse_cpulist(parts[rank])
        if not want:
            return
        allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else want
        target = want & allowed
        if target:
            os.sched_setaffinity(0, target)
            # Keep PyTorch's intra-op thread pool bounded to this rank's pinned
            # CPU slice so >32K-element CPU copies never contend across host cores.
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and hasattr(torch_mod, "set_num_threads"):
                raw_omp = env_str("OMP_NUM_THREADS")
                want_threads = int(raw_omp) if raw_omp.isdigit() and int(raw_omp) > 0 else 1
                torch_mod.set_num_threads(max(1, min(want_threads, len(target))))
    except Exception:
        pass


def _run_worker_process(
    model_impl: str,
    rank: int,
    tp_size: int,
    engine_kwargs: dict[str, Any],
) -> None:
    """Entry point executed inside each spawned local TP worker process."""
    global _ACTIVE_WORKER_CHANNEL
    _apply_rank_cpuset(rank)
    raw_fd = os.environ.get(_TP_WORKER_FD_ENV)
    if raw_fd is None:
        raise RuntimeError(f"missing {_TP_WORKER_FD_ENV}")
    sock = socket.socket(fileno=int(raw_fd))
    sock.set_inheritable(False)
    sock.setblocking(False)
    _ACTIVE_WORKER_CHANNEL = _WorkerRendezvousChannel(
        sock=sock, rank=rank, tp_size=tp_size
    )

    swmr: _TpSwmrChannel | None = None
    fast_ipc: Any = None
    raw_shm_fd = os.environ.get(_TP_SHM_FD_ENV)
    if raw_shm_fd is not None:
        fast_ipc = get_fast_ipc()
        if fast_ipc is not None:
            swmr = _TpSwmrChannel.attach(int(raw_shm_fd), tp_size, close_fd=True)
        else:
            os.close(int(raw_shm_fd))
            raise RuntimeError("TP worker cannot attach the negotiated SWMR channel")

    from vllm.keel.models.registry import create_engine, engine_descriptor

    policy = engine_descriptor(model_impl).runtime
    kwargs = dict(engine_kwargs)
    kwargs["rank"] = rank
    kwargs.setdefault("tp_size", tp_size)
    engine = create_engine(model_impl, **kwargs)
    compile_fd = os.environ.pop(_TP_COMPILE_FD_ENV, None)
    compiler = None
    if compile_fd is not None:
        os.set_inheritable(int(compile_fd), False)
        compiler = threading.Thread(
            target=_serve_replica_compiles,
            args=(engine, Connection(int(compile_fd))),
            name="keel-plan-recv", daemon=True,
        )
        compiler.start()
    if rank == 0 and policy.trace_rank_zero:
        engine.enable_step_trace()
    stopped = False
    active = False
    seq = 0
    verify_digest = _tp_verify_digest_enabled()
    no_encode_fn = getattr(engine, "run_batches_raw_pipelined_no_encode", None)
    pipe_submit_fn = getattr(engine, "submit_pipelined_steps_raw", None)
    pipe_submit_no_encode_fn = getattr(
        engine, "submit_pipelined_steps_raw_no_encode", None
    )
    pipe_drain_fn = getattr(engine, "drain_pipelined_step_raw", None)
    pipe_drain_no_encode_fn = getattr(
        engine, "drain_pipelined_step_raw_no_encode", None
    )
    control = select.poll()
    control.register(sock, select.POLLIN)
    gc_word = (
        swmr.gc_word(rank)
        if swmr and policy.uses_worker_gc(kwargs)
        else None
    )
    next_gc_sample = 0.0
    spin_us = _DEFAULT_TP_SHM_SPIN_US
    try:
        while True:
            if swmr:
                if gc_word is not None and time.monotonic() >= next_gc_sample:
                    get_atomic_lib().store_u64(gc_word, int(engine.busy_gc_due()))
                    next_gc_sample = time.monotonic() + 1.0
                item = fast_ipc.tp_shm_wait_req(swmr.base_addr, seq, spin_us, 100000)
                spin_us = _DEFAULT_TP_SHM_SPIN_US
                if item is None:
                    if peer_closed(sock):
                        break
                    continue
                expected = seq + 1
                seq, kind, mask, n = item
                if seq != expected:
                    fast_ipc.tp_shm_publish_done(
                        swmr.base_addr, rank, seq, _TP_STATUS_ERR, b"SWMR sequence gap"
                    )
                    return
                if kind in (_TP_REQ_BATCH, _TP_REQ_PIPE_STEP, _TP_REQ_PIPE_DRAIN):
                    output = b""
                    try:
                        if kind == _TP_REQ_PIPE_DRAIN:
                            if rank and not verify_digest:
                                if callable(pipe_drain_no_encode_fn):
                                    pipe_drain_no_encode_fn()
                                elif callable(pipe_drain_fn):
                                    pipe_drain_fn()
                                status, body = _TP_STATUS_OK, b""
                            else:
                                drained = pipe_drain_fn() if callable(pipe_drain_fn) else []
                                output = _batch_bytes(drained)
                                status = _TP_STATUS_FULL if not rank else _TP_STATUS_DIGEST
                                body = output if not rank else hashlib.sha256(output).digest()
                                if len(body) > 128 << 20:
                                    raise ValueError("TP result exceeds frame limit")
                                if not rank and len(body) > swmr.rep_cap:
                                    status, body = _TP_STATUS_SPILL, b""
                        elif kind == _TP_REQ_PIPE_STEP:
                            # The coordinator still has to encode rank zero's
                            # receipt before publishing the dependent step.
                            spin_us = _PIPE_TP_SHM_SPIN_US
                            run_fn = (
                                (pipe_submit_no_encode_fn or pipe_submit_fn or no_encode_fn or engine.run_batches_raw_pipelined)
                                if (rank and not verify_digest)
                                else (pipe_submit_fn or engine.run_batches_raw_pipelined)
                            )
                            if rank and not verify_digest:
                                _run_shared_batches(swmr, n, run_fn, seq=seq)
                                status, body = _TP_STATUS_OK, b""
                            else:
                                output = _batch_bytes(
                                    _run_shared_batches(swmr, n, run_fn, seq=seq)
                                )
                                status = _TP_STATUS_FULL if not rank else _TP_STATUS_DIGEST
                                body = output if not rank else hashlib.sha256(output).digest()
                                if len(body) > 128 << 20:
                                    raise ValueError("TP result exceeds frame limit")
                                if not rank and len(body) > swmr.rep_cap:
                                    status, body = _TP_STATUS_SPILL, b""
                        elif rank and not verify_digest:
                            _run_shared_batches(
                                swmr, n, no_encode_fn or engine.run_batches_raw_pipelined, seq=seq
                            )
                            status, body = _TP_STATUS_OK, b""
                        else:
                            output = _batch_bytes(
                                _run_shared_batches(
                                    swmr, n, engine.run_batches_raw_pipelined, seq=seq
                                )
                            )
                            status = _TP_STATUS_FULL if not rank else _TP_STATUS_DIGEST
                            body = output if not rank else hashlib.sha256(output).digest()
                            if len(body) > 128 << 20:
                                raise ValueError("TP result exceeds frame limit")
                            if not rank and len(body) > swmr.rep_cap:
                                status, body = _TP_STATUS_SPILL, b""
                    except Exception as e:
                        emit_failure_diagnostic(
                            e,
                            event="engine.tp_worker_step_failure",
                            rank=rank,
                            tp_size=getattr(engine, "tp_size", None),
                            engine=engine,
                        )
                        summary = safe_error_summary(e).encode("utf-8")[:512]
                        status, body = _TP_STATUS_ERR, summary
                    fast_ipc.tp_shm_publish_done(
                        swmr.base_addr, rank, seq, status, body
                    )
                    if status == _TP_STATUS_ERR:
                        return
                    if status == _TP_STATUS_SPILL:
                        send_json(sock, CTRL_KIND_REPLY, dict(status="spill", value=output))
                    continue
                if not mask & (1 << rank):
                    fast_ipc.tp_shm_publish_done(
                        swmr.base_addr, rank, seq, _TP_STATUS_OK, b""
                    )
                    continue
            else:
                # An idle worker has no partial frame to time out.
                control.poll()
            msg, fds = recv_json(sock, CTRL_KIND_REQUEST, 3600)
            out = []
            try:
                try:
                    if msg["op"] == "export":
                        binding, out = engine.export_region(*msg["args"])
                        val = binding.to_dict()
                    else:
                        if msg["op"] == "session_active":
                            active = True
                        val = _invoke(engine, msg, fds)
                        if msg["op"] == "idle_gc" and gc_word is not None:
                            # Publish before the control ACK so the next poll sees the reset.
                            get_atomic_lib().store_u64(gc_word, int(engine.busy_gc_due()))
                            next_gc_sample = time.monotonic() + 1.0
                        if msg["op"] == "session_inactive":
                            active = False
                        stopped = msg["op"] == "shutdown"
                    reply = dict(status="ok", value=val)
                except Exception as e:
                    emit_failure_diagnostic(
                        e,
                        event="engine.tp_worker_control_failure",
                        rank=rank,
                        tp_size=getattr(engine, "tp_size", None),
                        engine=engine,
                    )
                    reply = dict(status="error", message=safe_error_summary(e)[:512])
                    if isinstance(e, (VmmQuarantineError, ExtCallError)):
                        reply["code"] = e.code
                    elif msg.get("op") == "kv_extent" and engine._elastic_failed:
                        reply["code"] = "extent_indeterminate"
                send_json(sock, CTRL_KIND_REPLY, reply, out)
            finally:
                close_fds(fds)
                close_fds(out)
            if swmr:
                fast_ipc.tp_shm_publish_done(
                    swmr.base_addr, rank, seq, _TP_STATUS_OK, b""
                )
            if msg["op"] == "shutdown":
                return
    except EOFError:
        pass
    finally:
        _ACTIVE_WORKER_CHANNEL = None
        try:
            if not stopped:
                try:
                    if getattr(engine, "_elastic_undo", None) is not None:
                        engine.elastic_phase("abort", {})
                    abort = getattr(engine, "abort_tp_pipeline", None)
                    if abort is not None:
                        abort()
                    if active:
                        engine.on_session_inactive()
                finally:
                    engine.shutdown(False)
        finally:
            try:
                restore = getattr(engine, "restore_worker_gc", None)
                if restore is not None:
                    restore()
            finally:
                sock.close()
                if swmr:
                    swmr.close()
                if compiler is not None:
                    # The coordinator closes the compile pipe after the final
                    # receipt. Drop the thread's engine reference before Python
                    # finalization can interrupt a CUDA tensor destructor.
                    compiler.join(timeout=2.0)


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Keel local TP worker subprocess")
    parser.add_argument("--model-impl", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--kwargs-json", default="{}")
    args = parser.parse_args()
    _run_worker_process(
        model_impl=args.model_impl,
        rank=args.rank,
        tp_size=args.tp_size,
        engine_kwargs=json.loads(args.kwargs_json),
    )


if __name__ == "__main__":
    # Delegate into the canonical imported module so module-level worker state
    # (such as the active rendezvous channel) is shared with engine imports.
    from vllm.keel.runtime.tp_worker import _main as _canonical_main

    _canonical_main()
