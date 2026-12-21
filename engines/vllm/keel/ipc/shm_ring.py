# SPDX-License-Identifier: Apache-2.0
"""Lock-free shared-memory SPSC ring buffers and eventfd signals for Keel IPC v1."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import importlib.util
import mmap
import os
import shutil
import stat
import struct
import subprocess
import sysconfig
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.keel.ipc.codec import (  # noqa: F401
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
from vllm.keel.ipc.protocol import WIRE_U64 as _U64_STRUCT
from vllm.keel.ipc.schema_constants import (
    MAX_RING_CAPACITY,
    MIN_RING_CAPACITY,
    PROTOCOL_VERSION,
    RING_REC_HDR_BYTES,
    SHM_MAGIC,
)
from vllm.keel.runtime.env import env_bool, env_int, env_str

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
        fd = int(libc.syscall(ctypes.c_long(sys_nr), ctypes.c_char_p(name.encode("utf-8")), ctypes.c_uint(flags)))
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
_CMD_CTL_OFFSET = _SHM_META_STRUCT.size
_EVT_CTL_OFFSET = _CMD_CTL_OFFSET + _RING_CTL_SIZE
_CTL_HEAD = 0
_CTL_TAIL = 64
_CTL_DATA_WAIT = 128
_CTL_SPACE_WAIT = 192
_EVENTFD_ONE = _U64_STRUCT.pack(1)
_ZERO_PAD_8 = bytes(REC_HEADER_SIZE)

assert _SHM_META_STRUCT.size == 64
assert _SHM_HDR_SIZE == 576


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _pack_rec_header(total_bytes: int, tag: int, flags: int) -> int:
    return (total_bytes & 0xFFFF_FFFF) | ((tag & 0xFFFF) << 32) | ((flags & 0xFFFF) << 48)


def _unpack_rec_header(word: int) -> tuple[int, int, int]:
    total = word & 0xFFFF_FFFF
    tag = (word >> 32) & 0xFFFF
    flags = (word >> 48) & 0xFFFF
    return total, tag, flags


class _AtomicLib:
    """Thin ctypes wrapper around the compiled C11 seq_cst atomic helper."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

        self.load_u64 = lib.keel_atomic_load_u64
        self.load_u64.argtypes = [ctypes.c_void_p]
        self.load_u64.restype = ctypes.c_uint64

        self.store_u64 = lib.keel_atomic_store_u64
        self.store_u64.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.store_u64.restype = None

        self.exchange_u64 = lib.keel_atomic_exchange_u64
        self.exchange_u64.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.exchange_u64.restype = ctypes.c_uint64

        self.fence_acquire = lib.keel_atomic_fence_acquire
        self.fence_acquire.argtypes = []
        self.fence_acquire.restype = None

        self.fence_release = lib.keel_atomic_fence_release
        self.fence_release.argtypes = []
        self.fence_release.restype = None

        self.clear_if_nonzero_u64 = getattr(lib, "keel_atomic_clear_if_nonzero_u64", None)
        if self.clear_if_nonzero_u64 is not None:
            self.clear_if_nonzero_u64.argtypes = [ctypes.c_void_p]
            self.clear_if_nonzero_u64.restype = ctypes.c_uint64

        self.spin_wait_ne_u64 = getattr(lib, "keel_atomic_spin_wait_ne_u64", None)
        if self.spin_wait_ne_u64 is not None:
            self.spin_wait_ne_u64.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
            self.spin_wait_ne_u64.restype = ctypes.c_uint64

        self.spin_wait_ge_u64 = getattr(lib, "keel_atomic_spin_wait_ge_u64", None)
        if self.spin_wait_ge_u64 is not None:
            self.spin_wait_ge_u64.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
            self.spin_wait_ge_u64.restype = ctypes.c_uint64

        self.futex_wait_u32 = getattr(lib, "keel_futex_wait_u32", None)
        if self.futex_wait_u32 is not None:
            self.futex_wait_u32.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64]
            self.futex_wait_u32.restype = ctypes.c_int

        self.futex_wake_u32 = getattr(lib, "keel_futex_wake_u32", None)
        if self.futex_wake_u32 is not None:
            self.futex_wake_u32.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.futex_wake_u32.restype = ctypes.c_int


_ATOMIC_LIB: _AtomicLib | None = None
_ATOMIC_LOCK = threading.Lock()
_FAST_IPC_MOD: Any = False  # False = uninitialized, None = unavailable, module = loaded
_FAST_IPC_LOCK = threading.Lock()


def default_ipc_spin_us(specific_env: str | None = None, default: int = 150) -> int:
    """Resolve adaptive busy-spin duration (µs) from specific env -> KEEL_IPC_SPIN_US -> default."""
    name = specific_env if specific_env and env_str(specific_env) else "KEEL_IPC_SPIN_US"
    return max(0, env_int(name, default))


def _compile_atomic_lib(src_path: Path, target_so: Path) -> Path:
    cc = env_str("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (gcc/cc) found to build _atomic_shm.so")

    target_so.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = target_so.parent / f".{target_so.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    cmds = [
        [cc, "-O3", "-march=native", "-shared", "-fPIC", "-std=c11", str(src_path), "-o", str(tmp_so)],
        [cc, "-O3", "-shared", "-fPIC", "-std=c11", str(src_path), "-o", str(tmp_so)],
    ]
    last_exc: Exception | None = None
    for cmd in cmds:
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_so, target_so)
            return target_so
        except Exception as exc:
            last_exc = exc
            try:
                tmp_so.unlink(missing_ok=True)
            except OSError:
                pass
    assert last_exc is not None
    raise last_exc


def _compile_fast_ipc(src_path: Path, target_so: Path) -> Path:
    cc = env_str("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cc:
        raise RuntimeError("No C compiler (gcc/cc) found to build _fast_ipc")
    py_inc = sysconfig.get_path("include")
    if not py_inc or not Path(py_inc, "Python.h").is_file():
        raise RuntimeError(f"Python.h not found under {py_inc!r}")

    target_so.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = target_so.parent / f".{target_so.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    cmds = [
        [cc, "-O3", "-march=native", "-shared", "-fPIC", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{py_inc}", str(src_path), "-o", str(tmp_so)],
        [cc, "-O3", "-shared", "-fPIC", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{py_inc}", str(src_path), "-o", str(tmp_so)],
    ]
    last_exc: Exception | None = None
    for cmd in cmds:
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            os.replace(tmp_so, target_so)
            return target_so
        except Exception as exc:
            last_exc = exc
            try:
                tmp_so.unlink(missing_ok=True)
            except OSError:
                pass
    assert last_exc is not None
    raise last_exc


def _load_ext_module(mod_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_native(src: Path, local: Path, suffix: str, compile_lib) -> Path:
    """Keep installed libraries immutable across simultaneous worker starts."""
    installed = src.is_relative_to(Path(sysconfig.get_path("platlib")).resolve())
    # Wheel extraction order does not establish source freshness.
    if installed and local.is_file():
        return local
    modified = src.stat().st_mtime_ns
    if local.is_file() and local.stat().st_mtime_ns >= modified:
        return local
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache = Path(env_str("XDG_CACHE_HOME") or Path.home() / ".cache") / "keel"
    cached = cache / f"{src.stem}_{digest}{suffix}"
    if cached.is_file() and cached.stat().st_mtime_ns >= modified:
        return cached
    if not installed:
        try:
            return compile_lib(src, local)
        except (OSError, RuntimeError, subprocess.CalledProcessError):
            pass
    return compile_lib(src, cached)


def get_fast_ipc() -> Any | None:
    """Load (or compile and cache) the optional CPython `_fast_ipc` C extension."""
    global _FAST_IPC_MOD
    if env_bool("KEEL_DISABLE_FAST_IPC"):
        return None
    if _FAST_IPC_MOD is not False:
        return _FAST_IPC_MOD

    with _FAST_IPC_LOCK:
        if _FAST_IPC_MOD is not False:
            return _FAST_IPC_MOD

        src_path = Path(__file__).resolve().with_name("_fast_ipc.c")
        if not src_path.is_file():
            _FAST_IPC_MOD = None
            return None

        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        local_so = src_path.with_name(f"_fast_ipc{ext_suffix}")
        try:
            loaded_path = _resolve_native(
                src_path, local_so, ext_suffix, _compile_fast_ipc
            )
            module = _load_ext_module("vllm.keel.ipc._fast_ipc", loaded_path)
            if hasattr(module, "decode_aux_done"):
                _FAST_IPC_MOD = module
            else:
                _FAST_IPC_MOD = None
        except Exception:
            _FAST_IPC_MOD = None
        return _FAST_IPC_MOD


def get_atomic_lib() -> _AtomicLib:
    """Load (or compile and cache) the C11 seq_cst atomic helper shared library."""
    global _ATOMIC_LIB
    if _ATOMIC_LIB is not None:
        return _ATOMIC_LIB

    with _ATOMIC_LOCK:
        if _ATOMIC_LIB is not None:
            return _ATOMIC_LIB

        src_path = Path(__file__).resolve().with_name("_atomic_shm.c")
        local_so = src_path.with_suffix(".so")
        loaded_path = _resolve_native(src_path, local_so, ".so", _compile_atomic_lib)
        _ATOMIC_LIB = _AtomicLib(ctypes.CDLL(str(loaded_path)))
        return _ATOMIC_LIB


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
        raise ValueError("shared memory descriptor does not support memfd seals") from exc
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
        fast = get_fast_ipc()
        self._fast_spin_ne = getattr(fast, "spin_wait_ne_u64", None) if fast is not None else None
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
        magic, version, _res, c_off, c_cap, e_off, e_cap = _SHM_META_STRUCT.unpack_from(mm, 0)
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
        return int(self._atomic.exchange_u64(self._ctl_base(commands) + field_offset, value))

    def clear_if_nonzero_ctl(self, commands: bool, field_offset: int) -> bool:
        """Dekker-safe wake check: load seq_cst first; only LOCK XCHG when non-zero."""
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        addr = self._ctl_base(commands) + field_offset
        fn = self._atomic.clear_if_nonzero_u64
        if fn is not None:
            return int(fn(addr)) != 0
        if int(self._atomic.load_u64(addr)) == 0:
            return False
        return int(self._atomic.exchange_u64(addr, 0)) != 0

    def spin_wait_ctl_ne(
        self, commands: bool, field_offset: int, expected_eq: int, timeout_us: int
    ) -> int:
        if self._closed:
            raise RuntimeError("SharedRings is closed")
        addr = self._ctl_base(commands) + field_offset
        fast_spin = self._fast_spin_ne
        if fast_spin is not None:
            return int(fast_spin(addr, expected_eq, timeout_us))
        fn = self._atomic.spin_wait_ne_u64
        if fn is not None:
            return int(fn(addr, expected_eq, timeout_us))
        return int(self._atomic.load_u64(addr))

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
        self._ctl_addr, self._ring_addr, _ = rings.ring_addrs(commands)
        self._tail = 0
        self._seen_head = 0
        self._published_tail = 0
        fast = get_fast_ipc()
        self._fast_push = fast.ring_try_push if fast is not None else None
        self._fast_flush = fast.ring_flush if fast is not None else None
        self._fast_push_done = (
            getattr(fast, "ring_try_push_step_done", None) if fast is not None else None
        )
        self._fast_done_ready = False

    @property
    def max_payload(self) -> int:
        return self._cap - REC_HEADER_SIZE

    def _pos(self, cursor: int) -> int:
        return cursor % self._cap

    def _room(self) -> int:
        head = self._rings.load_ctl(self._commands, _CTL_HEAD)
        if head < self._seen_head or head > self._published_tail or (head % REC_HEADER_SIZE) != 0:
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
        fast_push = self._fast_push
        if fast_push is not None and not self._rings._closed:
            ok, self._tail, self._seen_head, self._published_tail, _ = fast_push(
                self._ctl_addr,
                self._ring_addr,
                self._cap,
                self._tail,
                self._seen_head,
                self._published_tail,
                tag,
                flags,
                data,
                False,
            )
            return bool(ok)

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
        fast_flush = self._fast_flush
        if fast_flush is not None and not self._rings._closed:
            self._published_tail, notify = fast_flush(
                self._ctl_addr, self._tail, self._published_tail
            )
            if notify:
                self._signal.notify()
            return

        self._published_tail = self._tail
        self._rings.store_ctl(self._commands, _CTL_TAIL, self._tail)
        if self._rings.clear_if_nonzero_ctl(self._commands, _CTL_DATA_WAIT):
            self._signal.notify()

    def try_push(self, tag: int, flags: int, data: bytes | memoryview) -> bool:
        fast_push = self._fast_push
        if fast_push is not None and not self._rings._closed:
            ok, self._tail, self._seen_head, self._published_tail, notify = fast_push(
                self._ctl_addr,
                self._ring_addr,
                self._cap,
                self._tail,
                self._seen_head,
                self._published_tail,
                tag,
                flags,
                data,
                True,
            )
            if notify:
                self._signal.notify()
            return bool(ok)

        ok = self.push_buffered(tag, flags, data)
        self.flush()
        return ok


    def try_push_step_done(self, done: StepDone, *, flags: int = 0) -> bool:
        """Encode and push a `StepDone` directly into SHM ring."""
        fast_push_done = self._fast_push_done
        if fast_push_done is not None and not self._rings._closed:
            if not self._fast_done_ready:
                from vllm.keel.ipc.codec import _get_fast_codec

                if _get_fast_codec() is None:
                    self._fast_push_done = None
                    fast_push_done = None
                else:
                    self._fast_done_ready = True
            if fast_push_done is not None:
                ok, self._tail, self._seen_head, self._published_tail, notify = fast_push_done(
                    self._ctl_addr,
                    self._ring_addr,
                    self._cap,
                    self._tail,
                    self._seen_head,
                    self._published_tail,
                    flags,
                    done,
                    True,
                )
                if notify:
                    self._signal.notify()
                return bool(ok)
        return self.try_push(TAG_STEP_DONE, flags, encode_step_done(done))


class RingReader:
    """Single-consumer reader for one directional SHM ring."""

    def __init__(self, rings: SharedRings, commands: bool, signal: EventFd) -> None:
        self._rings = rings
        self._commands = commands
        self._signal = signal
        self._base, self._cap = rings.ring_region(commands)
        self._ctl_addr, self._ring_addr, _ = rings.ring_addrs(commands)
        self._head = 0
        self._seen_tail = 0
        fast = get_fast_ipc()
        self._fast_pop = fast.ring_try_pop if fast is not None else None
        self._fast_pop_spin = getattr(fast, "ring_try_pop_spin", None) if fast is not None else None
        self._fast_pop_many = getattr(fast, "ring_try_pop_many", None) if fast is not None else None
        self._fast_has_data = getattr(fast, "ring_has_data", None) if fast is not None else None
        self._fast_arm = fast.ring_arm_data_wait if fast is not None else None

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
        """Short adaptive spin in C waiting for producer TAIL to advance beyond `_head`."""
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
        fast_arm = self._fast_arm
        if fast_arm is not None and not self._rings._closed:
            return bool(fast_arm(self._ctl_addr, self._head))
        self._rings.store_ctl(self._commands, _CTL_DATA_WAIT, 1)
        return self._available() >= REC_HEADER_SIZE

    def try_pop_raw(self, *, arm_wait: bool = True) -> tuple[int, int, bytes] | None:
        """Pop one record returning `(tag, flags, payload)` without RingRecord allocation."""
        fast_pop = self._fast_pop
        if fast_pop is not None and not self._rings._closed:
            found, self._head, self._seen_tail, notify, tag, flags, data = fast_pop(
                self._ctl_addr,
                self._ring_addr,
                self._cap,
                self._head,
                self._seen_tail,
                arm_wait,
            )
            if notify:
                self._signal.notify()
            if not found:
                return None
            return tag, flags, data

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
            payload = self._rings.read_bytes(self._base + pos + REC_HEADER_SIZE, payload_len)
            self._advance(total)
            return tag, flags, payload

    def has_data(self) -> bool:
        """Non-consuming check whether at least one record header is queued in the ring."""
        if self._seen_tail - self._head >= REC_HEADER_SIZE:
            return True
        if self._rings._closed:
            return False
        fast_has = self._fast_has_data
        if fast_has is not None:
            return bool(fast_has(self._ctl_addr, self._head, self._seen_tail))
        return self._available() >= REC_HEADER_SIZE

    def try_pop_raw_spin(
        self, *, spin_us: int = 0, arm_wait: bool = True
    ) -> tuple[int, int, bytes] | None:
        """Single-call C pop with GIL-free adaptive spin + optional Dekker arm_wait."""
        fast_pop_spin = self._fast_pop_spin
        if fast_pop_spin is not None and not self._rings._closed:
            found, self._head, self._seen_tail, notify, tag, flags, data = fast_pop_spin(
                self._ctl_addr,
                self._ring_addr,
                self._cap,
                self._head,
                self._seen_tail,
                max(0, int(spin_us)),
                arm_wait,
            )
            if notify:
                self._signal.notify()
            if not found:
                return None
            return tag, flags, data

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
        fast_many = self._fast_pop_many
        if fast_many is not None:
            items, self._head, self._seen_tail, notify = fast_many(
                self._ctl_addr,
                self._ring_addr,
                self._cap,
                self._head,
                self._seen_tail,
                int(max_items),
            )
            if notify:
                self._signal.notify()
            return items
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
