# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Lock-free shared-memory SPSC ring buffers and eventfd signals for Keel IPC v1."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import mmap
import os
import stat
import struct
import time
from dataclasses import dataclass
from functools import lru_cache, partial

from keel_engine.ipc.codec import (  # noqa: F401
    RING_TAG_PADDING,
    RING_TAG_STEP_DONE,
    RING_TAG_STEP_SUBMIT,
    StepDone,
    StepSubmit,
    decode_step_done,
    decode_step_submit,
    encode_step_done,
    encode_step_submit,
)
from keel_engine.ipc.schema_constants import (
    MAX_RING_CAPACITY,
    MIN_RING_CAPACITY,
    PROTOCOL_VERSION,
    RING_REC_HDR_BYTES,
    SHM_MAGIC,
)

REC_HEADER_SIZE = RING_REC_HDR_BYTES
TAG_PADDING = RING_TAG_PADDING
TAG_STEP_SUBMIT = RING_TAG_STEP_SUBMIT
TAG_STEP_DONE = RING_TAG_STEP_DONE

# Linux memfd / eventfd / fcntl seal constants (from <linux/memfd.h>, <sys/eventfd.h>, <linux/fcntl.h>).
MFD_CLOEXEC = getattr(os, "MFD_CLOEXEC", 0x0001)
MFD_ALLOW_SEALING = getattr(os, "MFD_ALLOW_SEALING", 0x0002)
EFD_CLOEXEC = getattr(os, "EFD_CLOEXEC", 0x80000)
EFD_NONBLOCK = getattr(os, "EFD_NONBLOCK", 0x800)

F_ADD_SEALS = 1033
F_GET_SEALS = 1034
F_SEAL_SEAL = 0x0001
F_SEAL_SHRINK = 0x0002
F_SEAL_GROW = 0x0004
F_SEAL_WRITE = 0x0008
_ALL_SEALS = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL

_LIBC: ctypes.CDLL | None = None


def _get_libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    return _LIBC


def memfd_create(name: str, flags: int = MFD_CLOEXEC | MFD_ALLOW_SEALING) -> int:
    """Create a Linux memfd, falling back to libc when CPython was built without os.memfd_create."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, flags)
    libc = _get_libc()
    fn = getattr(libc, "memfd_create", None)
    if fn is not None:
        fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        fd = int(fn(name.encode("utf-8"), flags))
    else:
        # Fallback to raw syscall (x86_64=319, aarch64=279).
        import platform

        arch = platform.machine()
        sys_nr = 279 if arch in ("aarch64", "arm64") else 319
        libc.syscall.restype = ctypes.c_long
        fd = int(
            libc.syscall(
                ctypes.c_long(sys_nr),
                ctypes.c_char_p(name.encode("utf-8")),
                ctypes.c_uint(flags),
            )
        )
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def eventfd_create(initval: int = 0, flags: int = EFD_NONBLOCK | EFD_CLOEXEC) -> int:
    """Create a Linux eventfd, falling back to libc when CPython lacks os.eventfd."""
    if hasattr(os, "eventfd"):
        return os.eventfd(initval, flags)
    libc = _get_libc()
    fn = libc.eventfd
    fn.argtypes = [ctypes.c_uint, ctypes.c_int]
    fn.restype = ctypes.c_int
    fd = int(fn(initval, flags))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


# keel_shm_hdr_t layout (576 bytes total):
#   0..48  : magic(u64), version(u32), reserved(u32),
#            cmd_offset(u64), cmd_capacity(u64), evt_offset(u64), evt_capacity(u64)
#   48..64 : _pad[16]
#   64..320: cmd RingCtl (head@0, tail@64, data_wait@128, space_wait@192)
#   320..576: evt RingCtl (head@0, tail@64, data_wait@128, space_wait@192)
_SHM_META_STRUCT = struct.Struct("<QIIQQQQ16x")
_RING_CTL_SIZE = 256
_SHM_HDR_SIZE = _SHM_META_STRUCT.size + 2 * _RING_CTL_SIZE
_CMD_CTL_OFFSET = 64
_EVT_CTL_OFFSET = 320
_CTL_HEAD = 0
_CTL_TAIL = 64
_CTL_DATA_WAIT = 128
_CTL_SPACE_WAIT = 192
_U64_STRUCT = struct.Struct("<Q")
_EVENTFD_ONE = b"\x01\x00\x00\x00\x00\x00\x00\x00"
_ZERO_PAD_8 = b"\x00" * 8

assert _SHM_META_STRUCT.size == 64
assert _SHM_HDR_SIZE == 576


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _pack_rec_header(total_bytes: int, tag: int, flags: int) -> int:
    return (
        (total_bytes & 0xFFFF_FFFF) | ((tag & 0xFFFF) << 32) | ((flags & 0xFFFF) << 48)
    )


def _unpack_rec_header(word: int) -> tuple[int, int, int]:
    total = word & 0xFFFF_FFFF
    tag = (word >> 32) & 0xFFFF
    flags = (word >> 48) & 0xFFFF
    return total, tag, flags


class _AtomicLib:
    """Use system libatomic for cross-process, sequentially consistent counters."""

    def __init__(self):
        lib = ctypes.CDLL("libatomic.so.1")
        ptr, u64, order = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int
        for op, args, result in (
            ("load", [ptr], u64),
            ("store", [ptr, u64], None),
            ("exchange", [ptr, u64], u64),
        ):
            func = getattr(lib, f"__atomic_{op}_8")
            func.argtypes = [*args, order]
            func.restype = result
            setattr(self, "_" + op, func)
        fence = lib.atomic_thread_fence
        fence.argtypes = [order]
        fence.restype = None
        self.fence_acquire = partial(fence, 2)
        self.fence_release = partial(fence, 3)

    def load_u64(self, addr):
        return self._load(addr, 5)

    def store_u64(self, addr, value):
        self._store(addr, value, 5)

    def exchange_u64(self, addr, value):
        return self._exchange(addr, value, 5)


@lru_cache(maxsize=1)
def get_atomic_lib():
    return _AtomicLib()


def default_ipc_spin_us(specific_env: str | None = None, default: int = 150) -> int:
    """Resolve adaptive busy-spin duration (µs) from specific env -> KEEL_IPC_SPIN_US -> default."""
    if specific_env:
        raw = os.environ.get(specific_env)
        if raw is not None and raw.strip() != "":
            return max(0, int(raw))
    raw_global = os.environ.get("KEEL_IPC_SPIN_US")
    if raw_global is not None and raw_global.strip() != "":
        return max(0, int(raw_global))
    return max(0, int(default))


def _mmap_base_address(mm: mmap.mmap) -> int:
    """Return the raw virtual address of an mmap without retaining a buffer export."""
    probe = ctypes.c_ubyte.from_buffer(mm)
    addr = ctypes.addressof(probe)
    del probe
    return addr


def verify_sealed_memfd(fd: int, min_len: int, exact: bool) -> int:
    """Verify that `fd` is a regular memfd sealed with F_SEAL_SHRINK and valid length."""
    try:
        seals = fcntl.fcntl(fd, F_GET_SEALS)
    except OSError as exc:
        raise ValueError(
            "shared memory descriptor does not support memfd seals"
        ) from exc
    if seals < 0 or (seals & F_SEAL_SHRINK) == 0:
        raise ValueError("shared memory descriptor lacks F_SEAL_SHRINK")
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("shared memory descriptor is not a regular file")
    size = st.st_size
    if size < min_len or (exact and size != min_len):
        raise ValueError(
            f"shared memory descriptor size mismatch: got {size}, expected "
            f"{'==' if exact else '>='} {min_len}"
        )
    return size


def create_sealed_memfd(name: str, length: int) -> int:
    """Create a sealed memfd of `length` bytes with SHRINK|GROW|SEAL applied."""
    if length <= 0:
        raise ValueError("shared memory length must be positive")
    fd = memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING)
    try:
        os.ftruncate(fd, length)
        fcntl.fcntl(fd, F_ADD_SEALS, _ALL_SEALS)
    except Exception:
        os.close(fd)
        raise
    return fd


def _validate_ring_capacity(cap: int) -> None:
    if cap < MIN_RING_CAPACITY or cap > MAX_RING_CAPACITY or (cap % 8) != 0:
        raise ValueError(
            f"ring capacity {cap} must be 8-byte aligned in "
            f"[{MIN_RING_CAPACITY}, {MAX_RING_CAPACITY}]"
        )


def _compute_ring_layout(cmd_capacity: int, evt_capacity: int) -> tuple[int, int, int]:
    _validate_ring_capacity(cmd_capacity)
    _validate_ring_capacity(evt_capacity)
    cmd_offset = _align_up(_SHM_HDR_SIZE, 64)
    evt_offset = _align_up(cmd_offset + cmd_capacity, 64)
    total = evt_offset + evt_capacity
    return cmd_offset, evt_offset, total


class EventFd:
    """Non-blocking Linux eventfd wrapper for cross-process ring wakeups."""

    def __init__(self, fd: int, owned: bool = True) -> None:
        self._fd = fd
        self._owned = owned
        self._closed = False
        os.set_blocking(fd, False)

    @classmethod
    def create(cls) -> EventFd:
        fd = eventfd_create(0, EFD_NONBLOCK | EFD_CLOEXEC)
        return cls(fd, owned=True)

    @property
    def fd(self) -> int:
        return self._fd

    def fileno(self) -> int:
        return self._fd

    def notify(self) -> None:
        if self._closed:
            return
        while True:
            try:
                os.write(self._fd, _EVENTFD_ONE)
                return
            except InterruptedError:
                continue
            except BlockingIOError:
                return
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return
                raise

    def drain(self) -> int:
        if self._closed:
            return 0
        while True:
            try:
                raw = os.read(self._fd, 8)
                return _U64_STRUCT.unpack(raw)[0] if len(raw) == 8 else 0
            except InterruptedError:
                continue
            except BlockingIOError:
                return 0
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return 0
                raise

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owned and self._fd >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass

    def __del__(self) -> None:
        self.close()


class SharedRings:
    """Mapped `keel_shm_hdr_t` + cmd_ring + evt_ring region backed by a sealed memfd."""

    def __init__(
        self,
        mm: mmap.mmap,
        cmd_offset: int,
        cmd_capacity: int,
        evt_offset: int,
        evt_capacity: int,
    ) -> None:
        self._mm = mm
        self._base_addr = _mmap_base_address(mm)
        self._atomic = get_atomic_lib()
        self.cmd_offset = cmd_offset
        self.cmd_capacity = cmd_capacity
        self.evt_offset = evt_offset
        self.evt_capacity = evt_capacity
        self._cmd_ctl_addr = self._base_addr + _CMD_CTL_OFFSET
        self._evt_ctl_addr = self._base_addr + _EVT_CTL_OFFSET
        self._cmd_ring_addr = self._base_addr + cmd_offset
        self._evt_ring_addr = self._base_addr + evt_offset
        self._closed = False

    @classmethod
    def create(cls, cmd_capacity: int, evt_capacity: int) -> tuple[SharedRings, int]:
        """Allocate and initialize a new sealed SHM ring memfd (Master-side helper)."""
        cmd_offset, evt_offset, total = _compute_ring_layout(cmd_capacity, evt_capacity)
        fd = create_sealed_memfd("keel-engine-rings", total)
        try:
            mm = mmap.mmap(
                fd,
                total,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        except Exception:
            os.close(fd)
            raise
        mm[0 : _SHM_META_STRUCT.size] = _SHM_META_STRUCT.pack(
            SHM_MAGIC,
            PROTOCOL_VERSION,
            0,
            cmd_offset,
            cmd_capacity,
            evt_offset,
            evt_capacity,
        )
        for base in (_CMD_CTL_OFFSET, _EVT_CTL_OFFSET):
            _U64_STRUCT.pack_into(mm, base + _CTL_DATA_WAIT, 1)
        get_atomic_lib().fence_release()
        return cls(mm, cmd_offset, cmd_capacity, evt_offset, evt_capacity), fd

    @classmethod
    def attach(
        cls,
        fd: int,
        expected_cmd_cap: int,
        expected_evt_cap: int,
        close_fd: bool = True,
    ) -> SharedRings:
        """Validate and mmap an existing sealed SHM ring memfd received from Master."""
        try:
            cmd_offset, evt_offset, total = _compute_ring_layout(
                expected_cmd_cap, expected_evt_cap
            )
            verify_sealed_memfd(fd, total, exact=True)
            mm = mmap.mmap(
                fd,
                total,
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
        magic, version, _res, c_off, c_cap, e_off, e_cap = _SHM_META_STRUCT.unpack_from(
            mm, 0
        )
        if (
            magic != SHM_MAGIC
            or version != PROTOCOL_VERSION
            or c_off != cmd_offset
            or c_cap != expected_cmd_cap
            or e_off != evt_offset
            or e_cap != expected_evt_cap
        ):
            mm.close()
            raise ValueError("invalid shared ring header")

        return cls(mm, cmd_offset, expected_cmd_cap, evt_offset, expected_evt_cap)

    def _ctl_base(self, commands: bool) -> int:
        return self._cmd_ctl_addr if commands else self._evt_ctl_addr

    def ring_region(self, commands: bool) -> tuple[int, int]:
        if commands:
            return self.cmd_offset, self.cmd_capacity
        return self.evt_offset, self.evt_capacity

    def ring_addrs(self, commands: bool) -> tuple[int, int, int]:
        if commands:
            return self._cmd_ctl_addr, self._cmd_ring_addr, self.cmd_capacity
        return self._evt_ctl_addr, self._evt_ring_addr, self.evt_capacity

    def load_ctl(self, commands: bool, field_offset: int) -> int:
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        return int(self._atomic.load_u64(self._ctl_base(commands) + field_offset))

    def store_ctl(self, commands: bool, field_offset: int, value: int) -> None:
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        self._atomic.store_u64(self._ctl_base(commands) + field_offset, value)

    def exchange_ctl(self, commands: bool, field_offset: int, value: int) -> int:
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        return int(
            self._atomic.exchange_u64(self._ctl_base(commands) + field_offset, value)
        )

    def clear_if_nonzero_ctl(self, commands: bool, field_offset: int) -> bool:
        """Dekker-safe wake check: load seq_cst first; only LOCK XCHG when non-zero."""
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        addr = self._ctl_base(commands) + field_offset
        if int(self._atomic.load_u64(addr)) == 0:
            return False
        return int(self._atomic.exchange_u64(addr, 0)) != 0

    def spin_wait_ctl_ne(
        self, commands: bool, field_offset: int, expected_eq: int, timeout_us: int
    ) -> int:
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        addr = self._ctl_base(commands) + field_offset
        deadline = time.monotonic_ns() + timeout_us * 1000
        while True:
            seen = self._atomic.load_u64(addr)
            if seen != expected_eq or time.monotonic_ns() >= deadline:
                return seen

    def write_u64(self, byte_offset: int, value: int) -> None:
        _U64_STRUCT.pack_into(self._mm, byte_offset, value)

    def read_u64(self, byte_offset: int) -> int:
        return _U64_STRUCT.unpack_from(self._mm, byte_offset)[0]

    def write_bytes(self, byte_offset: int, data: bytes | memoryview) -> None:
        self._mm[byte_offset : byte_offset + len(data)] = data

    def read_bytes(self, byte_offset: int, length: int) -> bytes:
        return bytes(self._mm[byte_offset : byte_offset + length])

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._mm.close()


@dataclass(frozen=True, slots=True)
class RingRecord:
    tag: int
    flags: int
    data: bytes


class RingWriter:
    """Single-producer writer for one directional SHM ring."""

    def __init__(self, rings: SharedRings, commands: bool, signal: EventFd) -> None:
        self._rings = rings
        self._commands = commands
        self._signal = signal
        self._base, self._cap = rings.ring_region(commands)
        self._tail = 0
        self._seen_head = 0
        self._published_tail = 0

    @property
    def max_payload(self) -> int:
        return self._cap - REC_HEADER_SIZE

    def _pos(self, cursor: int) -> int:
        return cursor % self._cap

    def _room(self) -> int:
        head = self._rings.load_ctl(self._commands, _CTL_HEAD)
        if (
            head < self._seen_head
            or head > self._published_tail
            or (head % REC_HEADER_SIZE) != 0
        ):
            raise ValueError("corrupted peer ring head")
        self._seen_head = head
        used = self._tail - head
        if used > self._cap:
            raise ValueError("peer ring head exceeds capacity")
        return self._cap - used

    def _has_space(self, needed: int) -> bool:
        if self._cap - (self._tail - self._seen_head) >= needed:
            return True
        if self._room() >= needed:
            return True
        self._rings.store_ctl(self._commands, _CTL_SPACE_WAIT, 1)
        return self._room() >= needed

    def spin_wait_space(self, timeout_us: int) -> bool:
        """Short adaptive spin waiting for consumer HEAD to advance from cached `_seen_head`."""
        if timeout_us <= 0 or self._rings._closed:
            return False
        observed = self._rings.spin_wait_ctl_ne(
            self._commands, _CTL_HEAD, self._seen_head, timeout_us
        )
        return observed != self._seen_head

    def push_buffered(self, tag: int, flags: int, data: bytes | memoryview) -> bool:
        if tag == TAG_PADDING or len(data) > self.max_payload:
            raise ValueError("invalid ring record tag or payload size")
        size = _align_up(REC_HEADER_SIZE + len(data), REC_HEADER_SIZE)
        pos = self._pos(self._tail)
        remaining = self._cap - pos
        padding = remaining if size > remaining else 0

        if padding != 0 and not self._has_space(padding + size):
            if self._has_space(padding):
                self._rings.write_u64(
                    self._base + pos, _pack_rec_header(padding, TAG_PADDING, 0)
                )
                self._tail += padding
            return False

        if padding != 0:
            self._rings.write_u64(
                self._base + pos, _pack_rec_header(padding, TAG_PADDING, 0)
            )
            pos = 0
        elif not self._has_space(size):
            return False

        self._rings.write_u64(self._base + pos, _pack_rec_header(size, tag, flags))
        if data:
            self._rings.write_bytes(self._base + pos + REC_HEADER_SIZE, data)
        pad_tail = size - REC_HEADER_SIZE - len(data)
        if pad_tail > 0:
            self._rings.write_bytes(
                self._base + pos + REC_HEADER_SIZE + len(data), _ZERO_PAD_8[:pad_tail]
            )
        self._tail += size + padding
        return True

    def flush(self) -> None:
        if self._tail == self._published_tail:
            return
        self._published_tail = self._tail
        self._rings.store_ctl(self._commands, _CTL_TAIL, self._tail)
        if self._rings.clear_if_nonzero_ctl(self._commands, _CTL_DATA_WAIT):
            self._signal.notify()

    def try_push(self, tag: int, flags: int, data: bytes | memoryview) -> bool:
        ok = self.push_buffered(tag, flags, data)
        self.flush()
        return ok

    def try_push_step_done(self, done: StepDone, *, flags: int = 0) -> bool:
        """Encode and push a `StepDone` directly into SHM ring."""
        return self.try_push(TAG_STEP_DONE, flags, encode_step_done(done))


class RingReader:
    """Single-consumer reader for one directional SHM ring."""

    def __init__(self, rings: SharedRings, commands: bool, signal: EventFd) -> None:
        self._rings = rings
        self._commands = commands
        self._signal = signal
        self._base, self._cap = rings.ring_region(commands)
        self._head = 0
        self._seen_tail = 0

    def _pos(self, cursor: int) -> int:
        return cursor % self._cap

    def _available(self) -> int:
        cached = self._seen_tail - self._head
        if cached >= REC_HEADER_SIZE:
            return cached
        tail = self._rings.load_ctl(self._commands, _CTL_TAIL)
        if tail < self._seen_tail or tail < self._head or (tail % REC_HEADER_SIZE) != 0:
            raise ValueError("corrupted peer ring tail")
        avail = tail - self._head
        if avail > self._cap:
            raise ValueError("peer ring tail exceeds capacity")
        self._seen_tail = tail
        return avail

    def _advance(self, n: int) -> None:
        self._head += n
        self._rings.store_ctl(self._commands, _CTL_HEAD, self._head)
        if self._rings.clear_if_nonzero_ctl(self._commands, _CTL_SPACE_WAIT):
            self._signal.notify()

    def spin_wait_data(self, timeout_us: int) -> bool:
        """Short adaptive spin waiting for producer TAIL to advance beyond `_head`."""
        if self._seen_tail - self._head >= REC_HEADER_SIZE:
            return True
        if timeout_us <= 0 or self._rings._closed:
            return False
        observed = self._rings.spin_wait_ctl_ne(
            self._commands, _CTL_TAIL, self._head, timeout_us
        )
        return observed != self._head

    def arm_data_wait(self) -> bool:
        """Arm DATA_WAIT=1 with Dekker seq_cst re-check; returns True if data is ready."""
        if self._seen_tail - self._head >= REC_HEADER_SIZE:
            return True
        self._rings.store_ctl(self._commands, _CTL_DATA_WAIT, 1)
        return self._available() >= REC_HEADER_SIZE

    def try_pop_raw(self, *, arm_wait: bool = True) -> tuple[int, int, bytes] | None:
        """Pop one record returning `(tag, flags, payload)` without RingRecord allocation."""
        while True:
            avail = self._available()
            if avail < REC_HEADER_SIZE:
                if arm_wait:
                    self._rings.store_ctl(self._commands, _CTL_DATA_WAIT, 1)
                    avail = self._available()
                if avail < REC_HEADER_SIZE:
                    return None
            pos = self._pos(self._head)
            hdr_word = self._rings.read_u64(self._base + pos)
            total, tag, flags = _unpack_rec_header(hdr_word)
            remaining = self._cap - pos
            if (
                total < REC_HEADER_SIZE
                or (total % REC_HEADER_SIZE) != 0
                or total > remaining
                or total > avail
            ):
                raise ValueError("corrupted ring record header")
            if tag == TAG_PADDING:
                self._advance(total)
                continue
            payload_len = total - REC_HEADER_SIZE
            payload = self._rings.read_bytes(
                self._base + pos + REC_HEADER_SIZE, payload_len
            )
            self._advance(total)
            return tag, flags, payload

    def has_data(self) -> bool:
        """Non-consuming check whether at least one record header is queued in the ring."""
        if self._seen_tail - self._head >= REC_HEADER_SIZE:
            return True
        if self._rings._closed:
            return False
        return self._available() >= REC_HEADER_SIZE

    def try_pop_raw_spin(
        self, *, spin_us: int = 0, arm_wait: bool = True
    ) -> tuple[int, int, bytes] | None:
        """Pop with bounded spin and optional wait notification."""
        rec = self.try_pop_raw(arm_wait=False)
        if rec is not None:
            return rec
        if spin_us > 0 and self.spin_wait_data(spin_us):
            rec = self.try_pop_raw(arm_wait=False)
            if rec is not None:
                return rec
        if arm_wait:
            return self.try_pop_raw(arm_wait=True)
        return None

    def try_pop_many_raw(self, max_items: int = 2) -> list[tuple[int, int, bytes]]:
        """Non-blocking batch pop of up to `max_items` queued records."""
        if max_items <= 0 or self._rings._closed:
            return []
        out: list[tuple[int, int, bytes]] = []
        for _ in range(max_items):
            rec = self.try_pop_raw(arm_wait=False)
            if rec is None:
                break
            out.append(rec)
        return out

    def try_pop(self, *, arm_wait: bool = True) -> RingRecord | None:
        raw = self.try_pop_raw(arm_wait=arm_wait)
        if raw is None:
            return None
        tag, flags, payload = raw
        return RingRecord(tag=tag, flags=flags, data=payload)
