# SPDX-License-Identifier: Apache-2.0
import ctypes
import os
from unittest.mock import Mock

import pytest
import torch

from tests.keel.helpers.coordinator import RW
from tests.keel.helpers.frontier import _tiny_cfg
from vllm.keel.ipc import cuda_vmm as vmm
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41 import workspace

VMM = p.RegionHandleKind.CUDA_VMM_FD
HOST = p.RegionHandleKind.SHARED_HOST_MEMFD


@pytest.fixture
def cuda(monkeypatch):
    lib = Mock()
    for name in (
        "cuInit",
        "cuDevicePrimaryCtxRetain",
        "cuDevicePrimaryCtxRelease_v2",
        "cuCtxSetCurrent",
        "cuMemMap",
        "cuMemSetAccess",
        "cuMemRelease",
        "cuMemUnmap",
        "cuMemAddressFree",
        "cuGetErrorString",
    ):
        getattr(lib, name).return_value = 0
    lib.imports = []
    sizes = []

    def reserve(out, size, alignment, hint, flags):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_ulonglong))[0] = 0x100000
        return 0

    def import_fd(out, fd, kind):
        stat = os.fstat(fd.value)
        lib.imports.append(stat.st_ino)
        sizes.append(stat.st_size)
        ctypes.cast(out, ctypes.POINTER(ctypes.c_ulonglong))[0] = len(lib.imports)
        return 0

    def map_handle(ptr, length, offset, handle, flags):
        return 0 if offset == 0 and length == sizes[handle - 1] else 801

    lib.cuMemMap.side_effect = map_handle
    lib.cuMemAddressReserve.side_effect = reserve
    lib.cuMemImportFromShareableHandle.side_effect = import_fd
    monkeypatch.setattr(vmm, "_CUDA_IPC_DRIVER", None)
    monkeypatch.setattr(vmm._CudaIpcDriver, "_load_libcuda", staticmethod(lambda: lib))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(
        "vllm.utils.extensible_tensor.uint8_tensor_from_ptr",
        lambda ptr, size, device: torch.empty(size, dtype=torch.uint8),
    )
    return lib


def binding(kind, initial=False):
    row = kind["ranks"][0]
    size = 8 * row["slot_bytes"]
    parts = [p.PartPlacement(8 * x["offset"], x["len"], x["len"]) for x in row["parts"]]
    seg = None
    handle = HOST
    backing = p.RegionBacking("shared_host_memfd", size)
    if kind["id"] == 1:
        handle = VMM
        planes = [p.PlaneSpan(x.base, x.len * 4, x.len * 4) for x in parts]
        plane0 = planes[0].base_len
        desc = vmm.IpcDesc(vmm.IpcKind.VMM, 1, 0, bytes(64), plane0, 0, plane0, "")
        backing = p.RegionBacking(
            "cuda_device", desc_hex=desc.to_hex(), handle_kind=VMM
        )
        seg = p.SegmentedRegionSpec(4, 8, 256, initial, planes, size // 2, size // 2)
    i = kind["id"]
    return p.RegionBinding(
        i + 1,
        1,
        i + 1,
        1,
        0,
        i,
        p.Coverage(kind["coverage"]),
        row["part_ids"],
        row["dtype"],
        row["packing"],
        8,
        size,
        0,
        parts,
        RW,
        kind["schema"]["align"],
        handle,
        backing,
        sharding=p.binding_sharding(kind["schema"]),
        segmented=seg,
    )


@pytest.fixture
def spec():
    return binding(workspace.build_kv_kind_specs(_tiny_cfg(), ranks=[{"rank": 0}])[1])


def binding_fds(spec):
    seg = spec.segmented
    if seg is None:
        return [create_sealed_memfd("kv", spec.backing_extent)]
    fds = [create_sealed_memfd("base", p.base_len) for p in seg.planes]
    if seg.ext_initially_mapped:
        fds.extend(create_sealed_memfd("ext", p.ext_len) for p in seg.planes)
    return fds
