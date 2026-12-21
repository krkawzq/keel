# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Single-process Keel Slave IPC connection and coordinator event loop."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import json
import os
import socket
import stat
import struct
import time
from collections import deque
from pathlib import Path

from keel_engine.ipc import codec as c
from keel_engine.ipc import protocol as p
from keel_engine.ipc import schema_constants as sc
from keel_engine.ipc.cuda_vmm import VmmQuarantineError
from keel_engine.ipc.protocol import ENGINE_FD_ENV, close_fds
from keel_engine.ipc.shm_ring import (
    F_GET_SEALS,
    F_SEAL_GROW,
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    verify_sealed_memfd,
)

from .engine_base import ExtCallError, binding_digest, validate_offer, validate_plan
from .request_engine import failure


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
                    if probe.connect_ex(
                        path
                    ) == errno.ECONNREFUSED and os.path.samestat(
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


class EngineCoordinator:
    def __init__(self, engine, conn, control_timeout_s=30.0, poll_interval_s=0.05):
        self.engine = engine
        self.conn = conn
        self.timeout = control_timeout_s
        self.interval = poll_interval_s
        self.reader = p.ControlFrameReader(p.CTRL_KIND_REQUEST)
        self.state = p.SessionState.CONNECTED
        self.offer = None
        self.plan = None
        self.plan_id = None
        self.bindings = []
        self.buffers = {}
        self.buffer_generations = {}
        self.pending = deque()
        self.pending_bytes = 0
        self.preparing = None
        self.last_rpc = 0
        self.close_rpc = None
        self.request = False
        self.stopped = False
        self._session_active = False
        self._transition_failed = False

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

    def _deactivate(self):
        if self._session_active:
            self._session_active = False
            try:
                self.engine.on_session_inactive()
            except Exception as exc:
                self._transition_failed = True
                raise RuntimeError(str(exc)) from exc

    def _shutdown(self, drain):
        try:
            self._deactivate()
        finally:
            self.engine.shutdown(drain)
            self.stopped = True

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
        return dict(
            plan_id=self.plan_id,
            purpose=purpose.value,
            binding_digest=digest,
            preserved_kv=preserved,
            effective_limits=self.plan["limits"],
            captured_shapes=[],
            eager_fallback_shapes=[],
            rank_receipts=actual,
        )

    def _control(self, rpc, msg, fds):
        method = msg["method"]
        if method not in ("attach_ring", "attach_buffer", "ext_call") and fds:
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
            if not drain or self.request:
                self._deactivate()
            self.close_rpc = rpc
            self.drain = drain
            if self.request and self.drain:
                # The master waits for ACK and cannot issue another credit.
                for sid in list(self.engine.streams):
                    self.engine.dispatch(c.RequestCancel(sid, p.CancelReason.DRAIN))
            return
        if method == "hello" and self.offer is None:
            if (
                not p.wire_equal(msg["protocol_version"], p.PROTOCOL_VERSION)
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
                or len(msg["session_id"]) != 16
                or any(
                    type(n) is not int or not 0 <= n <= 255 for n in msg["session_id"]
                )
            ):
                raise ValueError("invalid nonce")
            offer = self.engine.offer(msg["session_id"])
            validate_offer(offer, msg["session_id"])
            for k, n in offer["limits"].items():
                requested = msg["limits"][k]
                if type(requested) is not int or not 0 <= requested < 1 << (
                    64 if k.startswith("max_unconsumed_") else 32
                ):
                    raise ValueError("invalid hello limit")
                offer["limits"][k] = min(n, requested)
            self.offer = offer
            self._reply(rpc, "offer", **self.offer)
            return
        if method == "select" and self.offer and self.plan is None:
            plan = msg["plan"]
            validate_plan(plan, self.offer)
            p.validate_plan_id(msg["plan_id"])
            if plan["execution"]["owner"] != "request":
                raise ValueError("request plan required")
            self.engine.select(plan)
            selected = dict(
                plan_id=msg["plan_id"],
                effective_limits=self.engine.plan["limits"],
                extension_table=self.engine.registry.table,
            )
            p.validate_selected(selected, msg["plan_id"], plan)
            self.plan = plan
            self.plan_id = msg["plan_id"]
            self.request = True
            self.state = p.SessionState.SELECTED
            self._reply(rpc, "selected", **selected)
            return
        if not self.plan or (
            method in ("prepare", "activate", "attach_ring")
            and not p.wire_equal(msg.get("plan_id"), self.plan_id)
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
            self.engine.registry.lookup(idx, "control")
            desc = self.engine.registry.table[idx - 1]["descriptor"]
            if (
                msg["mutating"] is not desc["control_mutating"]
                or len(fds) != desc["control_fd_arity"][0]
            ):
                raise ValueError("invalid control extension")
            result, out = self.engine.ext_call(
                desc["name"], msg["params"], _take(fds)
            )
            if len(out) != desc["control_fd_arity"][1]:
                close_fds(out)
                raise ValueError("invalid control reply FD count")
            self._reply(rpc, "ext_reply", out, schema_id=idx, result=result)
            return
        if method == "detach_buffer":
            if self.pending or self.conn._cmd_reader.has_data() or self.engine.streams:
                raise ValueError("drain required")
            i = msg["buffer_id"]
            if self.buffers[i].generation != msg["generation"]:
                raise ValueError("stale buffer")
            if not self._release_mapping(rpc, self.engine.detach_buffer, i):
                return
            del self.buffers[i]
            self._reply(
                rpc, "buffer_detached", buffer_id=i, generation=msg["generation"]
            )

            return
        if self.state != p.SessionState.SELECTED:
            raise ValueError("invalid session state")
        if method == "attach_buffer":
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

    def _data(self):
        reader = self.conn._cmd_reader
        writer = self.conn._evt_writer
        limits = self.plan["limits"]
        engine = self.engine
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

        def drain_pending() -> bool:
            while self.pending:
                tag, data = self.pending[0]
                if not writer.try_push(tag, 0, data):
                    return False
                self.pending.popleft()
                self.pending_bytes -= len(data)
            return True

        if not drain_pending():
            return False
        records = reader.try_pop_many_raw(32)
        for tag, flags, raw in records:
            if flags or tag not in (
                sc.RING_TAG_REQUEST_START,
                sc.RING_TAG_CREDIT,
                sc.RING_TAG_REQUEST_CANCEL,
                sc.RING_TAG_CACHE_SYNC,
            ):
                raise ValueError("invalid request command")
            cmd = c.decode_ring_message(tag, raw)
            if self.close_rpc and isinstance(cmd, c.RequestStart):
                self._queue(
                    c.RequestDecision(
                        cmd.stream_id, False, failure(sc.FAULT_CODE_BUSY, "draining")
                    )
                )
                continue
            reply = engine.dispatch(cmd)
            if reply is not None:
                self._queue(reply)
        return drain_pending() and (bool(records) or not engine.events.empty())

    async def serve(self):
        loop = asyncio.get_running_loop()
        wake = asyncio.Event()
        conn = self.conn
        sock = conn._control
        ring_fd = None
        ring_fd_signaled = False
        partial = None
        last_pressure = time.monotonic()

        def _on_ring_fd() -> None:
            nonlocal ring_fd_signaled
            ring_fd_signaled = True
            wake.set()

        try:
            loop.add_reader(sock, wake.set)
            while self.state != p.SessionState.CLOSED:
                wake.clear()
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
                                    if self._transition_failed
                                    or (
                                        getattr(exc, "code", None)
                                        == VmmQuarantineError.code
                                    )
                                    else p.MutationStatus.UNAPPLIED
                                ),
                                fatal=not self.preparing
                                and (
                                    self._transition_failed
                                    or msg.get("method")
                                    in (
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

                    more = self._data()
                    if (
                        not self.close_rpc
                        and not self.pending
                        and time.monotonic() - last_pressure >= 1
                    ):
                        self._queue(self.engine.pressure())
                        last_pressure = time.monotonic()
                        more = True
                    if more or (not self.pending and conn._cmd_reader.arm_data_wait()):
                        await asyncio.sleep(0)
                        continue
                    if (
                        self.close_rpc
                        and not self.pending
                        and not self.engine.streams
                        and self.engine.events.empty()
                    ):
                        self._shutdown(True)
                        self._reply(self.close_rpc, "shutdown_ack")
                        break
                sleep_timeout = 0.001 if self.pending else self.interval
                try:
                    await asyncio.wait_for(wake.wait(), sleep_timeout)
                except TimeoutError:
                    pass
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        finally:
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
