# SPDX-License-Identifier: Apache-2.0
"""Unit tests for KIPC v1 IpcDesc parsing and SharedHost LayerMajor/SlotMajor KV views."""

from __future__ import annotations

import mmap
import os

import pytest
import torch

from vllm.keel.ipc.cuda_vmm import (
    IpcDesc,
    IpcKind,
    SharedHostMapping,
    attach_region_mapping,
)
from vllm.keel.ipc.protocol import (
    AccessRights,
    Coverage,
    PartPlacement,
    RegionBacking,
    RegionBinding,
    RegionHandleKind,
)
from vllm.keel.ipc.shm_ring import create_sealed_memfd


def _sample_desc(kind: IpcKind = IpcKind.VMM) -> IpcDesc:
    return IpcDesc(
        kind=kind,
        pid=1234,
        token=0xDEAD_BEEF_1234_5678,
        handle=bytes([7] * 64),
        alloc_len=2 << 20,
        offset=4096,
        len=8192,
        pci_bus_id="0000:19:00.0",
    )


def test_ipc_desc_vmm_and_legacy_round_trip():
    for kind in (IpcKind.VMM, IpcKind.LEGACY):
        desc = _sample_desc(kind)
        raw = desc.to_bytes()
        assert raw[:4] == b"KIPC"
        assert raw[4] == 1
        assert raw[5] == int(kind)
        assert len(raw) == 107 + len(desc.pci_bus_id.encode("utf-8"))
        assert IpcDesc.from_bytes(raw) == desc
        assert IpcDesc.from_hex(desc.to_hex()) == desc


def test_ipc_desc_rejects_malformed_inputs():
    raw = _sample_desc(IpcKind.VMM).to_bytes()
    for cut in (0, 4, 20, len(raw) - 1):
        with pytest.raises(ValueError):
            IpcDesc.from_bytes(raw[:cut])

    # Trailing byte rejected.
    with pytest.raises(ValueError):
        IpcDesc.from_bytes(raw + b"\x00")

    # Wrong magic rejected.
    with pytest.raises(ValueError):
        IpcDesc.from_bytes(b"NOPE" + raw[4:])

    # Wrong version rejected.
    with pytest.raises(ValueError):
        IpcDesc.from_bytes(raw[:4] + b"\x02" + raw[5:])

    # Invalid kind rejected.
    with pytest.raises(ValueError):
        IpcDesc.from_bytes(raw[:5] + b"\x09" + raw[6:])

    # Range exceeding alloc_len rejected.
    with pytest.raises(ValueError):
        IpcDesc(
            kind=IpcKind.VMM,
            pid=1,
            token=2,
            handle=bytes(64),
            alloc_len=4096,
            offset=4096,
            len=64,
            pci_bus_id="0000:00:00.0",
        )


def test_shared_host_layer_major_zero_copy_views():
    num_slots = 4
    part_len = 32
    total_bytes = num_slots * part_len * 2
    master_fd = create_sealed_memfd("kv-layer-major", total_bytes)
    peer_fd = os.dup(master_fd)
    master_mm = mmap.mmap(master_fd, total_bytes, flags=mmap.MAP_SHARED)
    try:
        spec = RegionBinding(
            region_id=1,
            region_gen=1,
            allocation_id=1,
            view_id=1,
            coverage=Coverage.EVERY_PAGE,
            part_ids=["a", "b"],
            dtype="u8",
            packing="raw",
            access=AccessRights(True, True),
            alignment=8,
            handle_kind=RegionHandleKind.SHARED_HOST_MEMFD,
            kind=0,
            rank=0,
            slot_count=num_slots,
            backing_extent=total_bytes,
            offset=0,
            placements=[
                PartPlacement(base=0, stride=part_len, len=part_len),
                PartPlacement(base=num_slots * part_len, stride=part_len, len=part_len),
            ],
            backing=RegionBacking(type="shared_host_memfd", len=total_bytes),
        )
        mapping = attach_region_mapping(spec, [peer_fd])
        assert isinstance(mapping, SharedHostMapping)
        assert not mapping.is_device

        tensors = mapping.part_tensors()
        assert len(tensors) == 2
        for t in tensors:
            assert t.shape == (num_slots, part_len)
            assert t.dtype == torch.uint8
            assert t.is_contiguous()

        # Write through tensor view and verify Master mmap observes exact LayerMajor bytes.
        tensors[0][2].fill_(0xAB)
        tensors[1][3].fill_(0xCD)
        assert master_mm[2 * part_len : 3 * part_len] == bytes([0xAB] * part_len)
        assert master_mm[
            num_slots * part_len + 3 * part_len : num_slots * part_len + 4 * part_len
        ] == bytes([0xCD] * part_len)

        # Verify slot_part_memoryview matches the same slice.
        mv = mapping.slot_part_memoryview(1, 3)
        assert bytes(mv) == bytes([0xCD] * part_len)
        mv.release()

        # Drop external references before close so mmap closes without BufferError.
        del tensors
        mapping.close()
        assert mapping.closed
    finally:
        master_mm.close()
        os.close(master_fd)


def test_shared_host_slot_major_strided_views():
    num_slots = 4
    part0_len = 16
    part1_len = 24
    slot_stride = 64
    base_offset = 128
    total_bytes = base_offset + num_slots * slot_stride
    master_fd = create_sealed_memfd("kv-slot-major", total_bytes)
    peer_fd = os.dup(master_fd)
    master_mm = mmap.mmap(master_fd, total_bytes, flags=mmap.MAP_SHARED)
    try:
        spec = RegionBinding(
            region_id=2,
            region_gen=1,
            allocation_id=1,
            view_id=1,
            coverage=Coverage.EVERY_PAGE,
            part_ids=["a", "b"],
            dtype="u8",
            packing="raw",
            access=AccessRights(True, True),
            alignment=8,
            handle_kind=RegionHandleKind.SHARED_HOST_MEMFD,
            kind=0,
            rank=0,
            slot_count=num_slots,
            backing_extent=total_bytes,
            offset=base_offset,
            placements=[
                PartPlacement(0, slot_stride, part0_len),
                PartPlacement(part0_len, slot_stride, part1_len),
            ],
            backing=RegionBacking(type="shared_host_memfd", len=total_bytes),
        )
        mapping = attach_region_mapping(spec, [peer_fd])
        assert isinstance(mapping, SharedHostMapping)

        tensors = mapping.part_tensors()
        assert tensors[0].shape == (num_slots, part0_len)
        assert tensors[0].stride() == (slot_stride, 1)
        assert tensors[1].shape == (num_slots, part1_len)
        assert tensors[1].stride() == (slot_stride, 1)

        tensors[0][1].fill_(0x33)
        tensors[1][1].fill_(0x77)

        slot1_base = base_offset + 1 * slot_stride
        assert master_mm[slot1_base : slot1_base + part0_len] == bytes(
            [0x33] * part0_len
        )
        assert master_mm[
            slot1_base + part0_len : slot1_base + part0_len + part1_len
        ] == bytes([0x77] * part1_len)

        del tensors
        mapping.close()
    finally:
        master_mm.close()
        os.close(master_fd)


def test_shared_host_rejects_out_of_bounds_placement():
    fd = create_sealed_memfd("kv-too-small", 256)
    spec = RegionBinding(
        region_id=9,
        region_gen=1,
        allocation_id=1,
        view_id=1,
        coverage=Coverage.EVERY_PAGE,
        part_ids=["a"],
        dtype="u8",
        packing="raw",
        access=AccessRights(True, True),
        alignment=8,
        handle_kind=RegionHandleKind.SHARED_HOST_MEMFD,
        kind=0,
        rank=0,
        slot_count=8,
        backing_extent=256,
        offset=0,
        placements=[PartPlacement(base=0, stride=64, len=64)],
        backing=RegionBacking(type="shared_host_memfd", len=256),
    )
    with pytest.raises(ValueError, match="last byte"):
        attach_region_mapping(spec, [fd])


@pytest.mark.parametrize("native", [False, True])
def test_mapped_host_exchange_slot_alias_and_release(monkeypatch, native):
    """The CPU shim exercises mapping lifetime. The CUDA case checks both directions."""
    import ctypes
    from contextlib import nullcontext

    from vllm.keel.ipc.protocol import KvLayout

    if native and not torch.cuda.is_available():
        pytest.skip("requires CUDA mapped host memory")
    rt = pytest.importorskip("cuda.bindings.runtime")
    registrations = []
    if not native:
        from vllm.utils import extensible_tensor

        def register(ptr, size, flags):
            registrations.append((ptr, size))
            return (0,)

        def unregister(ptr):
            assert registrations.pop() == (ptr, 8192)
            return (0,)

        monkeypatch.setattr(rt, "cudaHostRegister", register)
        monkeypatch.setattr(rt, "cudaHostGetDevicePointer", lambda ptr, flags: (0, ptr))
        monkeypatch.setattr(rt, "cudaHostUnregister", unregister)
        monkeypatch.setattr(torch.cuda, "device", lambda index: nullcontext())
        monkeypatch.setattr(torch.cuda, "synchronize", lambda index: None)
        monkeypatch.setattr(
            extensible_tensor, "uint8_tensor_from_ptr",
            lambda ptr, size, index: torch.frombuffer(
                (ctypes.c_ubyte * size).from_address(ptr), dtype=torch.uint8
            ),
        )

    fd = create_sealed_memfd("swa-host-exchange", 8192)
    mapping = SharedHostMapping(
        fd, 8192, 2, KvLayout.SLOT_MAJOR, [PartPlacement(0, 4096, 4096)]
    )
    try:
        mapping.map_for_cuda(0)
        with pytest.raises(RuntimeError):
            mapping.map_for_cuda(0)
        (slots,) = mapping.part_tensors()
        assert slots.is_cuda == native
        with mapping.slot_part_memoryview(0, 1) as host:
            host[0] = 11
            slots[1].add_(7)
            torch.cuda.synchronize(0)
            assert host[0] == 18 and host[-1] == 7
        del slots
    finally:
        mapping.close()
    assert not registrations
    assert mapping.closed


@pytest.mark.parametrize(
    "kind,release",
    [
        (IpcKind.VMM, "cuMemUnmap"),
        (IpcKind.VMM, "cuMemAddressFree"),
        (IpcKind.LEGACY, "cuIpcCloseMemHandle"),
    ],
)
def test_device_release_error_is_not_a_successful_unbind(monkeypatch, kind, release):
    import ctypes
    from unittest.mock import Mock

    from vllm.keel.ipc import cuda_vmm
    from vllm.keel.ipc.protocol import KvLayout

    lib = Mock()
    for name in (
        "cuInit",
        "cuDeviceGetByPCIBusId",
        "cuDevicePrimaryCtxRetain",
        "cuDevicePrimaryCtxRelease_v2",
        "cuCtxSetCurrent",
        "cuMemImportFromShareableHandle",
        "cuMemAddressReserve",
        "cuMemMap",
        "cuMemSetAccess",
        "cuMemRelease",
        "cuMemUnmap",
        "cuMemAddressFree",
        "cuIpcOpenMemHandle",
        "cuIpcCloseMemHandle",
    ):
        getattr(lib, name).return_value = 0
    getattr(lib, release).return_value = 201
    monkeypatch.setattr(ctypes, "CDLL", lambda name: lib)
    monkeypatch.setattr(cuda_vmm, "_CUDA_IPC_DRIVER", None)
    mapping = cuda_vmm.CudaDeviceMapping(
        _sample_desc(kind),
        1 if kind == IpcKind.VMM else None,
        0,
        1,
        KvLayout.SLOT_MAJOR,
        [PartPlacement(0, 8, 8)],
        close_fd=False,
    )
    with pytest.raises(RuntimeError, match=release):
        mapping.close()
    if release == "cuMemUnmap":
        lib.cuMemAddressFree.assert_not_called()
    with pytest.raises(RuntimeError, match="closed"):
        mapping.part_tensors()


def test_failed_host_unregister_keeps_mapping_live_until_release(monkeypatch):
    from unittest.mock import Mock

    from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping

    runtime = Mock()
    runtime.cudaHostRegister.return_value = 0
    runtime.cudaHostUnregister.side_effect = [201, 0]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    fd = create_sealed_memfd("aux-pin", 4096)
    mapping = AuxSharedBufferMapping(fd, 4096, pin_for_cuda=True)
    assert mapping.is_pinned
    with pytest.raises(RuntimeError, match="cudaHostUnregister"):
        mapping.close()
    assert mapping.is_pinned and mapping.uint8_tensor().numel() == 4096
    mapping.close()
    assert not mapping.is_pinned
    with pytest.raises(RuntimeError, match="closed"):
        mapping.uint8_tensor()
