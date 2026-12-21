# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""KV pool zero-copy mapping: KIPC v1 IpcDesc, SharedHost memfd, and CUDA VMM/Legacy IPC."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from keel_engine.ipc.protocol import (
    KvLayout,
    PartPlacement,
    PlaneSpan,
    RegionBinding,
    SegmentedRegionSpec,
    close_fds,
)
from keel_engine.ipc.shm_ring import verify_sealed_memfd

if TYPE_CHECKING:
    import torch

KIPC_MAGIC = b"KIPC"
KIPC_VERSION = 1

_KIPC_PREFIX = struct.Struct("<4sBBIQ64sQQQB")
assert _KIPC_PREFIX.size == 107

_CUDA_SUCCESS = 0
_CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1


class IpcKind(IntEnum):
    LEGACY = 0
    VMM = 1


@dataclass(frozen=True)
class IpcDesc:
    """Binary descriptor matching `keel_cuda::IpcDesc` (KIPC v1)."""

    kind: IpcKind
    pid: int
    token: int
    handle: bytes
    alloc_len: int
    offset: int
    len: int
    pci_bus_id: str

    def __post_init__(self) -> None:
        if len(self.handle) != 64:
            raise ValueError(f"IpcDesc handle must be 64 bytes, got {len(self.handle)}")
        if self.offset < 0 or self.len < 0 or self.offset + self.len > self.alloc_len:
            raise ValueError("IpcDesc range outside alloc_len")

    def to_bytes(self) -> bytes:
        pci_bytes = self.pci_bus_id.encode("utf-8")
        if len(pci_bytes) > 255:
            raise ValueError("pci_bus_id exceeds 255 bytes")
        return (
            _KIPC_PREFIX.pack(
                KIPC_MAGIC,
                KIPC_VERSION,
                int(self.kind),
                self.pid,
                self.token,
                self.handle,
                self.alloc_len,
                self.offset,
                self.len,
                len(pci_bytes),
            )
            + pci_bytes
        )

    def to_hex(self) -> str:
        return self.to_bytes().hex()

    @classmethod
    def from_bytes(cls, data: bytes | memoryview) -> IpcDesc:
        raw = bytes(data)
        if len(raw) < _KIPC_PREFIX.size:
            raise ValueError("malformed IPC descriptor: truncated header")
        (
            magic,
            version,
            kind_raw,
            pid,
            token,
            handle,
            alloc_len,
            offset,
            length,
            pci_len,
        ) = _KIPC_PREFIX.unpack_from(raw, 0)
        if magic != KIPC_MAGIC or version != KIPC_VERSION:
            raise ValueError("malformed IPC descriptor: bad magic or version")
        try:
            kind = IpcKind(kind_raw)
        except ValueError as exc:
            raise ValueError(
                f"malformed IPC descriptor: invalid kind {kind_raw}"
            ) from exc

        expected_len = _KIPC_PREFIX.size + pci_len
        if len(raw) != expected_len:
            raise ValueError("malformed IPC descriptor: length mismatch")
        try:
            pci_bus_id = raw[_KIPC_PREFIX.size : expected_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "malformed IPC descriptor: invalid UTF-8 pci_bus_id"
            ) from exc
        if offset + length > alloc_len:
            raise ValueError("malformed IPC descriptor: range exceeds alloc_len")
        return cls(
            kind=kind,
            pid=pid,
            token=token,
            handle=handle,
            alloc_len=alloc_len,
            offset=offset,
            len=length,
            pci_bus_id=pci_bus_id,
        )

    @classmethod
    def from_hex(cls, desc_hex: str) -> IpcDesc:
        try:
            raw = bytes.fromhex(desc_hex)
        except ValueError as exc:
            raise ValueError("malformed IPC descriptor hex") from exc
        return cls.from_bytes(raw)


def _validate_placements(
    placements: list[PartPlacement],
    num_slots: int,
    backing_len: int,
) -> None:
    if not placements:
        raise ValueError("KV pool must declare at least one part placement")
    for idx, p in enumerate(placements):
        if p.base < 0 or p.stride < 0 or p.len <= 0:
            raise ValueError(f"invalid placement[{idx}]: {p}")
        if num_slots > 0:
            if p.stride < p.len and num_slots > 1:
                raise ValueError(
                    f"placement[{idx}] stride {p.stride} < len {p.len} with num_slots={num_slots}"
                )
            last_end = p.base + (num_slots - 1) * p.stride + p.len
            if last_end > backing_len:
                raise ValueError(
                    f"placement[{idx}] end {last_end} exceeds backing length {backing_len}"
                )


def _slice_part_tensors(
    backing_u8: torch.Tensor,
    placements: list[PartPlacement],
    num_slots: int,
) -> list[torch.Tensor]:
    """Build zero-copy `[num_slots, part.len]` uint8 views from a flat backing tensor."""
    views: list[torch.Tensor] = []
    for p in placements:
        if num_slots == 0:
            views.append(backing_u8[p.base : p.base].view(0, p.len))
        elif p.stride == p.len:
            # Contiguous LayerMajor slab: standard slice + view stays contiguous.
            total = num_slots * p.len
            views.append(backing_u8[p.base : p.base + total].view(num_slots, p.len))
        else:
            views.append(
                backing_u8.as_strided(
                    size=(num_slots, p.len),
                    stride=(p.stride, 1),
                    storage_offset=p.base,
                )
            )
    return views


class KvPoolMapping(ABC):
    """Base interface for an imported KV pool backing (Host memfd or CUDA device)."""

    def __init__(
        self,
        num_slots: int,
        layout: KvLayout,
        placements: list[PartPlacement],
        backing_len: int,
    ) -> None:
        _validate_placements(placements, num_slots, backing_len)
        self.num_slots = num_slots
        self.layout = layout
        self.placements = list(placements)
        self.backing_len = backing_len
        self._closed = False

    @property
    def is_device(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed

    @abstractmethod
    def part_tensors(self) -> list[torch.Tensor]:
        """Return zero-copy `[num_slots, part.len]` uint8 tensors per part."""

    @abstractmethod
    def close(self) -> None:
        """Unmap and release all backing resources."""


class AuxSharedBufferMapping:
    """Zero-copy mmap (and optional CUDA pinned host registration) for an attached memfd."""

    def __init__(
        self,
        fd: int,
        length: int,
        *,
        readonly: bool = True,
        pin_for_cuda: bool = False,
        close_fd: bool = True,
    ) -> None:
        prot = mmap.PROT_READ if readonly else (mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            verify_sealed_memfd(fd, length, exact=False)
            # Duplicate descriptors can register one backing under multiple IDs.
            stat = os.fstat(fd)
            self.backing_identity = (stat.st_dev, stat.st_ino)
            mm = mmap.mmap(fd, length, flags=mmap.MAP_SHARED, prot=prot)
        finally:
            if close_fd and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

        self._mm = mm
        self._length = length
        self._readonly = readonly
        self._closed = False
        self._tensor: torch.Tensor | None = None
        self._pinned_ptr: int | None = None

        if pin_for_cuda:
            self._try_cuda_host_register()

    @staticmethod
    def _clear_cuda_last_error(cudart: object = None) -> None:
        if cudart is not None and hasattr(cudart, "cudaGetLastError"):
            cudart.cudaGetLastError()
            return
        try:
            libcudart = ctypes.CDLL("libcudart.so")
            libcudart.cudaGetLastError.restype = ctypes.c_int
            libcudart.cudaGetLastError()
        except Exception:
            pass

    def _try_cuda_host_register(self) -> None:
        cudart = None
        try:
            import torch

            if not torch.cuda.is_available():
                return
            t = self.uint8_tensor()
            ptr = t.data_ptr()
            # `cudaHostRegisterReadOnly` (0x08) is required for `PROT_READ` mappings;
            # clear any sticky CUDA error on failure so subsequent kernels are not poisoned.
            flags = 0x08 if self._readonly else 0
            cudart = torch.cuda.cudart()
            res = cudart.cudaHostRegister(ptr, self._length, flags)
            if getattr(res, "value", res) == 0:
                self._pinned_ptr = ptr
            else:
                self._clear_cuda_last_error(cudart)
        except Exception:
            try:
                import torch

                if torch.cuda.is_available():
                    self._clear_cuda_last_error(cudart)
            except Exception:
                pass
            self._pinned_ptr = None

    @property
    def byte_len(self) -> int:
        return self._length

    @property
    def is_pinned(self) -> bool:
        return self._pinned_ptr is not None

    def uint8_tensor(self) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("AuxSharedBufferMapping is closed")
        if self._tensor is None:
            import torch

            # PyTorch has no read-only tensor type. Keep PROT_READ on input
            # mappings and use their zero-copy views solely as DMA sources.
            with warnings.catch_warnings():
                if self._readonly:
                    warnings.filterwarnings(
                        "ignore",
                        message="The given buffer is not writable",
                        category=UserWarning,
                    )
                self._tensor = torch.frombuffer(
                    self._mm, dtype=torch.uint8, count=self._length
                )
        return self._tensor

    def close(self) -> None:
        if self._closed:
            return
        if self._pinned_ptr is not None:
            import torch

            status = torch.cuda.cudart().cudaHostUnregister(self._pinned_ptr)
            if getattr(status, "value", status) != 0:
                raise RuntimeError(f"cudaHostUnregister failed: {status}")
            self._pinned_ptr = None
        self._tensor = None
        self._mm.close()
        self._closed = True


class SharedHostMapping(KvPoolMapping):
    """Zero-copy mmap of a sealed memfd host KV pool."""

    def __init__(
        self,
        fd: int,
        length: int,
        num_slots: int,
        layout: KvLayout,
        placements: list[PartPlacement],
        close_fd: bool = True,
    ) -> None:
        try:
            verify_sealed_memfd(fd, length, exact=False)
            mm = mmap.mmap(
                fd,
                length,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            if close_fd and fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

        try:
            super().__init__(
                num_slots=num_slots,
                layout=layout,
                placements=placements,
                backing_len=length,
            )
        except Exception:
            mm.close()
            raise

        self._mm = mm
        self._cuda_registration: tuple[int, int] | None = None
        self._backing_tensor: torch.Tensor | None = None
        self._part_tensor_cache: list[torch.Tensor] | None = None

    def full_memoryview(self) -> memoryview:
        if self._closed:
            raise RuntimeError("SharedHostMapping is closed")
        return memoryview(self._mm)

    def part_slab_memoryview(self, part_idx: int) -> memoryview:
        """Return a memoryview spanning `[base, base + num_slots * stride)` for `part_idx`."""
        if self._closed:
            raise RuntimeError("SharedHostMapping is closed")
        p = self.placements[part_idx]
        if self.num_slots == 0:
            end = p.base
        elif p.stride == p.len:
            end = p.base + self.num_slots * p.len
        else:
            end = p.base + (self.num_slots - 1) * p.stride + p.len
        return memoryview(self._mm)[p.base : end]

    def slot_part_memoryview(self, part_idx: int, slot: int) -> memoryview:
        """Return a memoryview over the exact `part.len` bytes for `(part_idx, slot)`."""
        if self._closed:
            raise RuntimeError("SharedHostMapping is closed")
        if not (0 <= slot < self.num_slots):
            raise IndexError(f"slot {slot} out of range [0, {self.num_slots})")
        p = self.placements[part_idx]
        start = p.base + slot * p.stride
        return memoryview(self._mm)[start : start + p.len]

    def part_tensors(self) -> list[torch.Tensor]:
        if self._closed:
            raise RuntimeError("SharedHostMapping is closed")
        if self._part_tensor_cache is None:
            import torch

            self._backing_tensor = torch.frombuffer(self._mm, dtype=torch.uint8)
            self._part_tensor_cache = _slice_part_tensors(
                self._backing_tensor, self.placements, self.num_slots
            )
        return self._part_tensor_cache

    def map_for_cuda(self, device_index: int) -> None:
        """Let kernels access the shared host pages directly through a device alias."""
        import torch
        from cuda.bindings import runtime as rt

        if (
            self._closed
            or self._cuda_registration
            or self._part_tensor_cache is not None
        ):
            raise RuntimeError("host mapping must be registered before creating views")
        ptr = ctypes.addressof(ctypes.c_ubyte.from_buffer(self._mm))
        size = len(self._mm)
        with torch.cuda.device(device_index):
            (status,) = rt.cudaHostRegister(ptr, size, rt.cudaHostRegisterMapped)
            if status:
                raise RuntimeError(f"cannot register shared host KV memory: {status}")
            self._cuda_registration = (device_index, ptr)
            status, alias = rt.cudaHostGetDevicePointer(ptr, 0)
            if status or not alias:
                raise RuntimeError(f"cannot map shared host KV memory: {status}")
            self._backing_tensor = uint8_tensor_from_ptr(int(alias), size, device_index)
            self._part_tensor_cache = _slice_part_tensors(
                self._backing_tensor, self.placements, self.num_slots
            )

    def release_tensor_views(self) -> None:
        """Drop cached torch buffer exports so mmap can close cleanly."""
        self._part_tensor_cache = None
        self._backing_tensor = None

    def close(self) -> None:
        if not self._closed:
            if self._cuda_registration is not None:
                import torch
                from cuda.bindings import runtime as rt

                device, ptr = self._cuda_registration
                with torch.cuda.device(device):
                    torch.cuda.synchronize(device)
                    self.release_tensor_views()
                    (status,) = rt.cudaHostUnregister(ptr)
                    if status:
                        raise RuntimeError(
                            f"cannot unregister shared host KV memory: {status}"
                        )
                    self._cuda_registration = None
            self.release_tensor_views()
            self._mm.close()
            self._closed = True

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            try:
                self.close()
            except Exception:
                pass


class _CuMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CuMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CuMemLocation), ("flags", ctypes.c_int)]


class _CuIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


class VmmQuarantineError(RuntimeError):
    """The imported handle may still own a reference after VA cleanup."""

    code = "vmm_quarantine"


class _SegmentedReservation:
    """Track successful CUDA mappings separately from the reserved address range."""

    def __init__(self, driver, va, size, planes, device_index):
        self.driver = driver
        self.va = va
        self.size = size
        self.device_index = device_index
        self.base = [(va + p.va_offset, p.base_len) for p in planes]
        self.ext = [(va + p.va_offset + p.base_len, p.ext_len) for p in planes]
        self.mapped_base_planes: set[int] = set()
        self.mapped_ext_planes: set[int] = set()
        self.rollback_pending = False
        self.uncertain_handle: int | None = None

    def _unmap(self, spans, mapped):
        for i in sorted(mapped, reverse=True):
            self.driver._check(self.driver._lib.cuMemUnmap(*spans[i]), "cuMemUnmap")
            mapped.remove(i)

    def unmap_ext(self):
        self._unmap(self.ext, self.mapped_ext_planes)
        self.rollback_pending = False

    def map_plane(self, i, fd, *, extension):
        if self.uncertain_handle is not None:
            raise VmmQuarantineError("cuMemRelease unresolved, quarantine required")
        if self.rollback_pending:
            raise RuntimeError("incomplete extension rollback")
        if extension:
            spans, mapped = self.ext, self.mapped_ext_planes
        else:
            spans, mapped = self.base, self.mapped_base_planes
        ptr, length = spans[i]
        lib = self.driver._lib
        check = self.driver._check
        handle = ctypes.c_ulonglong()
        access = _CuMemAccessDesc(
            _CuMemLocation(_CU_MEM_LOCATION_TYPE_DEVICE, self.device_index),
            _CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        )
        check(
            lib.cuMemImportFromShareableHandle(
                ctypes.byref(handle),
                ctypes.c_void_p(fd),
                _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            ),
            "cuMemImportFromShareableHandle",
        )
        try:
            try:
                check(lib.cuMemMap(ptr, length, 0, handle.value, 0), "cuMemMap")
                mapped.add(i)
                check(
                    lib.cuMemSetAccess(ptr, length, ctypes.byref(access), 1),
                    "cuMemSetAccess",
                )
            finally:
                try:
                    check(lib.cuMemRelease(handle), "cuMemRelease")
                except BaseException:
                    # Unmapping drops only the VA reference. Retrying release
                    # could double-release a handle already consumed by CUDA.
                    self.uncertain_handle = handle.value
                    raise
        except BaseException:
            try:
                if i in mapped:
                    self.rollback_pending = True
                    check(lib.cuMemUnmap(ptr, length), "cuMemUnmap")
                    mapped.remove(i)
                    self.rollback_pending = False
            finally:
                if self.uncertain_handle is not None:
                    raise VmmQuarantineError(
                        f"cuMemRelease uncertain for handle {self.uncertain_handle}, "
                        "quarantine required"
                    )
            raise

    def close(self):
        self.unmap_ext()
        self._unmap(self.base, self.mapped_base_planes)
        self.driver._check(
            self.driver._lib.cuMemAddressFree(self.va, self.size), "cuMemAddressFree"
        )


class _CudaIpcDriver:
    """Lazy ctypes bindings for CUDA VMM import and Legacy IPC handle APIs."""

    def __init__(self) -> None:
        lib = self._load_libcuda()
        self._lib = lib

        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int

        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorString.restype = ctypes.c_int

        lib.cuDeviceGetByPCIBusId.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
        ]
        lib.cuDeviceGetByPCIBusId.restype = ctypes.c_int

        lib.cuDevicePrimaryCtxRetain.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int

        lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        lib.cuCtxSetCurrent.restype = ctypes.c_int

        lib.cuMemImportFromShareableHandle.argtypes = [
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.cuMemImportFromShareableHandle.restype = ctypes.c_int

        lib.cuMemAddressReserve.argtypes = [
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        ]
        lib.cuMemAddressReserve.restype = ctypes.c_int

        lib.cuMemMap.argtypes = [
            ctypes.c_ulonglong,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_ulonglong,
            ctypes.c_ulonglong,
        ]
        lib.cuMemMap.restype = ctypes.c_int

        lib.cuMemSetAccess.argtypes = [
            ctypes.c_ulonglong,
            ctypes.c_size_t,
            ctypes.POINTER(_CuMemAccessDesc),
            ctypes.c_size_t,
        ]
        lib.cuMemSetAccess.restype = ctypes.c_int

        lib.cuMemRelease.argtypes = [ctypes.c_ulonglong]
        lib.cuMemRelease.restype = ctypes.c_int

        lib.cuMemUnmap.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
        lib.cuMemUnmap.restype = ctypes.c_int

        lib.cuMemAddressFree.argtypes = [ctypes.c_ulonglong, ctypes.c_size_t]
        lib.cuMemAddressFree.restype = ctypes.c_int

        lib.cuIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_ulonglong),
            _CuIpcMemHandle,
            ctypes.c_uint,
        ]
        lib.cuIpcOpenMemHandle.restype = ctypes.c_int

        lib.cuIpcCloseMemHandle.argtypes = [ctypes.c_ulonglong]
        lib.cuIpcCloseMemHandle.restype = ctypes.c_int

    @staticmethod
    def _load_libcuda() -> ctypes.CDLL:
        for name in ("libcuda.so.1", "libcuda.so"):
            try:
                return ctypes.CDLL(name)
            except OSError:
                continue
        raise RuntimeError("Could not load libcuda.so.1 for CUDA IPC KV pool mapping")

    def _check(self, code: int, op: str) -> None:
        if code == _CUDA_SUCCESS:
            return
        msg = ctypes.c_char_p()
        self._lib.cuGetErrorString(code, ctypes.byref(msg))
        err_text = (
            msg.value.decode("utf-8", errors="replace")
            if msg.value
            else "unknown error"
        )
        raise RuntimeError(f"{op} failed with CUDA error {code}: {err_text}")

    def ensure_device_context(self, pci_bus_id: str, fallback_ordinal: int) -> int:
        self._check(self._lib.cuInit(0), "cuInit")
        dev = ctypes.c_int(fallback_ordinal)
        if pci_bus_id:
            self._check(
                self._lib.cuDeviceGetByPCIBusId(
                    ctypes.byref(dev), pci_bus_id.encode("utf-8")
                ),
                "cuDeviceGetByPCIBusId",
            )
        device_index = dev.value
        pctx = ctypes.c_void_p()
        self._check(
            self._lib.cuDevicePrimaryCtxRetain(ctypes.byref(pctx), device_index),
            "cuDevicePrimaryCtxRetain",
        )
        try:
            self._check(self._lib.cuCtxSetCurrent(pctx), "cuCtxSetCurrent")
        except Exception:
            self.release_context(device_index)
            raise
        return device_index

    def release_context(self, device_index: int) -> None:
        self._check(
            self._lib.cuDevicePrimaryCtxRelease_v2(device_index),
            "cuDevicePrimaryCtxRelease",
        )

    def import_vmm(self, fd: int, alloc_len: int, device_index: int) -> int:
        handle = ctypes.c_ulonglong(0)
        self._check(
            self._lib.cuMemImportFromShareableHandle(
                ctypes.byref(handle),
                ctypes.c_void_p(fd),
                _CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            ),
            "cuMemImportFromShareableHandle",
        )
        base_ptr = ctypes.c_ulonglong(0)
        try:
            self._check(
                self._lib.cuMemAddressReserve(
                    ctypes.byref(base_ptr), alloc_len, 0, 0, 0
                ),
                "cuMemAddressReserve",
            )
        except Exception:
            self._lib.cuMemRelease(handle)
            raise

        try:
            self._check(
                self._lib.cuMemMap(base_ptr.value, alloc_len, 0, handle.value, 0),
                "cuMemMap",
            )
        except Exception:
            self._lib.cuMemAddressFree(base_ptr.value, alloc_len)
            self._lib.cuMemRelease(handle)
            raise

        access = _CuMemAccessDesc()
        access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device_index
        access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        try:
            # Only the mapping should retain the physical allocation.
            self._check(self._lib.cuMemRelease(handle), "cuMemRelease")
            self._check(
                self._lib.cuMemSetAccess(
                    base_ptr.value, alloc_len, ctypes.byref(access), 1
                ),
                "cuMemSetAccess",
            )
        except Exception:
            self.unmap_vmm(base_ptr.value, alloc_len)
            raise
        return int(base_ptr.value)

    def import_vmm_segmented(
        self,
        base_fds: list[int],
        ext_fds: list[int],
        total_va_len: int,
        planes: list[PlaneSpan],
        granularity: int,
        device_index: int,
    ) -> _SegmentedReservation:
        if len(base_fds) != len(planes) or (ext_fds and len(ext_fds) != len(planes)):
            raise ValueError("expected one FD per plane")
        va = ctypes.c_ulonglong()
        self._check(
            self._lib.cuMemAddressReserve(
                ctypes.byref(va), total_va_len, granularity, 0, 0
            ),
            "cuMemAddressReserve",
        )
        region = _SegmentedReservation(
            self, va.value, total_va_len, planes, device_index
        )
        try:
            for i, fd in enumerate(base_fds):
                region.map_plane(i, fd, extension=False)
            for i, fd in enumerate(ext_fds):
                region.map_plane(i, fd, extension=True)
        except BaseException:
            try:
                region.close()
            except BaseException as exc:
                if region.uncertain_handle is not None:
                    raise VmmQuarantineError(
                        f"cuMemRelease uncertain for handle {region.uncertain_handle}, "
                        "cleanup incomplete, quarantine required"
                    ) from exc
                raise
            raise
        return region

    def unmap_vmm(self, base_ptr: int, alloc_len: int) -> None:
        self._check(self._lib.cuMemUnmap(base_ptr, alloc_len), "cuMemUnmap")
        self._check(self._lib.cuMemAddressFree(base_ptr, alloc_len), "cuMemAddressFree")

    def open_legacy(self, handle_bytes: bytes) -> int:
        handle = _CuIpcMemHandle()
        ctypes.memmove(handle.reserved, handle_bytes, 64)
        base_ptr = ctypes.c_ulonglong(0)
        self._check(
            self._lib.cuIpcOpenMemHandle(
                ctypes.byref(base_ptr),
                handle,
                _CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
            ),
            "cuIpcOpenMemHandle",
        )
        return int(base_ptr.value)

    def close_legacy(self, base_ptr: int) -> None:
        self._check(self._lib.cuIpcCloseMemHandle(base_ptr), "cuIpcCloseMemHandle")


_CUDA_IPC_DRIVER: _CudaIpcDriver | None = None


def _get_cuda_ipc_driver() -> _CudaIpcDriver:
    global _CUDA_IPC_DRIVER
    if _CUDA_IPC_DRIVER is None:
        _CUDA_IPC_DRIVER = _CudaIpcDriver()
    return _CUDA_IPC_DRIVER


class CudaDeviceMapping(KvPoolMapping):
    """Zero-copy CUDA VMM or Legacy IPC device mapping exposed as torch.uint8 views."""

    def __init__(
        self,
        desc: IpcDesc,
        fd: int | list[int] | None,
        fallback_ordinal: int,
        num_slots: int,
        layout: KvLayout,
        placements: list[PartPlacement],
        close_fd: bool = True,
        *,
        segmented: SegmentedRegionSpec | None = None,
        total_va_len: int | None = None,
    ) -> None:
        self._closing = False
        self._reservation = None
        self.segmented = segmented
        self._planes = segmented.planes if segmented else []
        self._mapped_ext_planes: set[int] = set()
        self._partial_generation: int | None = None
        self._ext_mapped = False
        fds = fd if isinstance(fd, list) else ([] if fd is None else [fd])
        device_index = None
        try:
            if segmented is not None:
                n = len(self._planes)
                if (
                    desc.kind != IpcKind.VMM
                    or desc.offset
                    or num_slots != segmented.total_slots
                    or not n
                    or len(fds) != segmented.expected_fd_count()
                ):
                    raise ValueError("invalid segmented VMM descriptor")
                length = total_va_len if total_va_len is not None else desc.len
            else:
                length = desc.len
            driver = _get_cuda_ipc_driver()
            device_index = driver.ensure_device_context(
                desc.pci_bus_id, fallback_ordinal
            )
            if desc.kind == IpcKind.VMM:
                if not fds or any(f < 0 for f in fds):
                    raise ValueError(
                        "CUDA VMM import requires a valid POSIX file descriptor"
                    )
                if segmented is None:
                    (base_fd,) = fds
                    base_ptr = driver.import_vmm(base_fd, desc.alloc_len, device_index)
                else:
                    self._reservation = driver.import_vmm_segmented(
                        fds[:n],
                        fds[n:],
                        length,
                        segmented.planes,
                        segmented.granularity,
                        device_index,
                    )
                    base_ptr = self._reservation.va
                    self._mapped_ext_planes = self._reservation.mapped_ext_planes
                    self._ext_mapped = len(self._mapped_ext_planes) == n
            else:
                base_ptr = driver.open_legacy(desc.handle)
        except BaseException:
            if device_index is not None:
                driver.release_context(device_index)
            raise
        finally:
            if close_fd:
                close_fds(fds)

        try:
            super().__init__(
                num_slots=num_slots,
                layout=layout,
                placements=placements,
                backing_len=length,
            )
        except Exception:
            try:
                if self._reservation is not None:
                    self._reservation.close()
                elif desc.kind == IpcKind.VMM:
                    driver.unmap_vmm(base_ptr, desc.alloc_len)
                else:
                    driver.close_legacy(base_ptr)
            finally:
                driver.release_context(device_index)
            raise

        self._driver = driver
        self.desc = desc
        self.device_index = device_index
        self.base_ptr = base_ptr
        self.data_ptr = base_ptr + desc.offset
        self._backing_tensor: torch.Tensor | None = None
        self._part_tensor_cache: list[torch.Tensor] | None = None

    @property
    def is_device(self) -> bool:
        return True

    def part_tensors(self) -> list[torch.Tensor]:
        if self._closed:
            raise RuntimeError("CudaDeviceMapping is closed")
        if self._part_tensor_cache is None:
            self._backing_tensor = uint8_tensor_from_ptr(
                self.data_ptr, self.backing_len, self.device_index
            )
            self._part_tensor_cache = _slice_part_tensors(
                self._backing_tensor, self.placements, self.num_slots
            )
        return self._part_tensor_cache

    @property
    def ext_mapped(self) -> bool:
        return self._ext_mapped

    @property
    def quarantined(self) -> bool:
        region = self._reservation
        return region is not None and region.uncertain_handle is not None

    @property
    def active_slots(self) -> int:
        if self.segmented and not self.ext_mapped:
            return self.segmented.base_slots
        return self.num_slots

    def unmap_ext(self) -> None:
        import torch

        region = self._reservation
        if self.closed or region is None:
            raise ValueError("no segmented mapping")
        if self._mapped_ext_planes:
            torch.cuda.synchronize(self.device_index)
            self._ext_mapped = False
            region.unmap_ext()
        self._partial_generation = None

    def map_ext_plane(
        self,
        plane_index: int,
        ext_fd: int,
        ext_alloc_len: int,
        *,
        mapping_gen: int | None = None,
    ) -> None:
        """Borrow an extension FD for the duration of the import."""
        region = self._reservation
        if (
            self.closed
            or region is None
            or type(plane_index) is not int
            or not 0 <= plane_index < len(self._planes)
            or plane_index in self._mapped_ext_planes
            or ext_fd < 0
            or ext_alloc_len != self._planes[plane_index].ext_len
        ):
            raise ValueError("invalid extension mapping")
        if (
            self._mapped_ext_planes
            and not region.rollback_pending
            and mapping_gen != self._partial_generation
        ):
            raise ValueError("mixed KV extension generations")
        region.map_plane(plane_index, ext_fd, extension=True)
        self._ext_mapped = len(self._mapped_ext_planes) == len(self._planes)
        self._partial_generation = None if self._ext_mapped else mapping_gen

    def close(self) -> None:
        if self._closing or not self._closed:
            self._closed = True
            self._part_tensor_cache = None
            self._backing_tensor = None
            if self._reservation is not None:
                self._ext_mapped = False
                # Keep the context until all remaining spans and VA are freed.
                self._closing = True
                self._reservation.close()
                self._closing = False
                self._driver.release_context(self.device_index)
                return
            try:
                if self.desc.kind == IpcKind.VMM:
                    self._driver.unmap_vmm(self.base_ptr, self.desc.alloc_len)
                else:
                    self._driver.close_legacy(self.base_ptr)
            finally:
                self._driver.release_context(self.device_index)

    def __del__(self) -> None:
        if self._closing or not getattr(self, "_closed", True):
            try:
                self.close()
            except Exception:
                pass


def attach_region_mapping(binding: RegionBinding, fds: list[int]) -> KvPoolMapping:
    """Create a `KvPoolMapping` from a validated `RegionBinding` and its SCM_RIGHTS fds."""
    try:
        binding.validate()
    except Exception:
        close_fds(fds)
        raise

    expected_fds = binding.expected_fd_count()
    if len(fds) != expected_fds:
        close_fds(fds)
        raise ValueError(
            f"RegionBinding ({binding.handle_kind.value}) expected {expected_fds} fd(s), got {len(fds)}"
        )

    # Shift placements by binding.offset relative to the backing start.
    placements = [
        PartPlacement(base=binding.offset + p.base, stride=p.stride, len=p.len)
        for p in binding.placements
    ]
    layout = (
        KvLayout.LAYER_MAJOR
        if len(placements) > 1 and placements[0].stride == placements[0].len
        else KvLayout.SLOT_MAJOR
    )
    backing = binding.backing

    if backing.type == "shared_host_memfd":
        return SharedHostMapping(
            fd=fds[0],
            length=int(backing.len or binding.backing_extent),
            num_slots=binding.slot_count,
            layout=layout,
            placements=placements,
            close_fd=True,
        )

    if backing.type == "cuda_device":
        try:
            desc = IpcDesc.from_hex(backing.desc_hex or "")
        except Exception:
            close_fds(fds)
            raise
        return CudaDeviceMapping(
            desc=desc,
            fd=fds,
            fallback_ordinal=binding.rank,
            segmented=binding.segmented,
            total_va_len=binding.backing_extent,
            num_slots=binding.slot_count,
            layout=layout,
            placements=placements,
            close_fd=True,
        )

    close_fds(fds)
    raise ValueError(f"unsupported RegionBacking type {backing.type!r}")


def uint8_tensor_from_ptr(ptr: int, size: int, device_index: int):
    """Borrow a CUDA buffer. The caller keeps the mapping alive for all views."""
    import torch

    class DeviceBuffer:
        __cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }

    with torch.cuda.device(device_index):
        tensor = torch.as_tensor(DeviceBuffer(), device=f"cuda:{device_index}")
        if tensor.data_ptr() != ptr:
            raise RuntimeError("expected a zero-copy CUDA alias")
        return tensor
