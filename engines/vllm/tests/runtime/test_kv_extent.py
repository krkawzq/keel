# SPDX-License-Identifier: Apache-2.0
"""Exercise segmented KV imports with CPU storage and real SCM_RIGHTS."""

import hashlib
import os
import socket
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from tests.keel.helpers.coordinator import REF, RW, session
from tests.keel.helpers.frontier import _tiny_cfg
from tests.keel.helpers.regions import (
    HOST,
    VMM,
    binding,
    binding_fds,
)
from tests.keel.helpers.regions import (
    cuda as cuda,
)
from tests.keel.helpers.regions import (
    spec as spec,
)
from tests.keel.helpers.rpc import rpc
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import cuda_vmm as vmm
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41 import contract, workspace
from vllm.keel.models.deepseek_v41.engine import (
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
)
from vllm.keel.runtime import tp_worker as tp
from vllm.keel.runtime.engine_base import binding_digest, host_memory
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState


def test_binding_wire_and_geometry(spec):
    assert p.RegionBinding.from_dict(spec.to_dict()) == spec
    unsegmented = replace(spec, segmented=None)
    assert "segmented" not in unsegmented.to_dict()
    assert binding_digest([spec]) != binding_digest([unsegmented])
    for bad in (
        dict(base_slots=5),
        dict(granularity=0),
        dict(ext_alloc_len=1),
        dict(ext_initially_mapped=1),
        dict(planes=spec.segmented.planes[::-1][:1]),
    ):
        with pytest.raises(ValueError):
            replace(spec, segmented=replace(spec.segmented, **bad)).validate()
    n = len(spec.segmented.planes)
    assert n > 1
    for count in (0, 1, n + 1, 2 * n):
        fds = [create_sealed_memfd("kv", 4096) for _ in range(count)]
        with pytest.raises(ValueError, match="expected"):
            vmm.attach_region_mapping(spec, fds)
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)


@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize("close_mapped", [True, False])
def test_segmented_lifetime(cuda, spec, initial, close_mapped):
    seg = replace(spec.segmented, ext_initially_mapped=initial)
    spec = replace(spec, segmented=seg)
    fds = binding_fds(spec)
    assert spec.expected_fd_count() == len(seg.planes) * (1 + initial)
    inodes = [os.fstat(fd).st_ino for fd in fds]
    mapping = vmm.attach_region_mapping(spec, fds)
    assert cuda.imports == inodes
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert mapping.active_slots == (8 if initial else 4)
    parts = mapping.part_tensors()
    before = [(x.data_ptr(), x.stride()) for x in parts]
    assert [x.shape for x in parts] == [(8, p.len) for p in spec.placements]
    mapping.unmap_ext()
    mapping.unmap_ext()
    assert mapping.active_slots == 4
    assert cuda.cuMemUnmap.call_count == len(parts) * initial
    for i, plane in enumerate(seg.planes):
        fd = create_sealed_memfd("ext", plane.ext_len)
        try:
            with pytest.raises(ValueError):
                mapping.map_ext_plane(i, fd, seg.ext_alloc_len)
            mapping.map_ext_plane(i, fd, plane.ext_len)
            with pytest.raises(ValueError):
                mapping.map_ext_plane(i, fd, plane.ext_len)
            assert mapping.ext_mapped == (i == len(seg.planes) - 1)
            assert mapping.active_slots == (8 if mapping.ext_mapped else 4)
        finally:
            os.close(fd)
    assert mapping.active_slots == 8
    assert mapping.part_tensors() is parts
    assert before == [(x.data_ptr(), x.stride()) for x in parts]
    for group in range(2 + initial):
        for i, plane in enumerate(seg.planes):
            addr = 0x100000 + plane.va_offset + (plane.base_len if group else 0)
            length = plane.ext_len if group else plane.base_len
            index = group * len(parts) + i
            call = cuda.cuMemMap.call_args_list[index]
            assert call.args == (addr, length, 0, index + 1, 0)
    if not close_mapped:
        mapping.unmap_ext()
    cuda.cuMemUnmap.reset_mock()
    mapping.close()
    mapping.close()
    assert cuda.cuMemUnmap.call_count == len(parts) * (1 + close_mapped)
    assert cuda.cuMemAddressFree.call_args.args == (0x100000, spec.backing_extent)
    assert cuda.cuMemAddressFree.call_count == 1
    assert cuda.cuMemRelease.call_count == len(parts) * (2 + initial)


@pytest.mark.parametrize("unmap_error", [0, 201])
def test_failed_handle_release_requires_quarantine(cuda, spec, unmap_error):
    mapping = vmm.attach_region_mapping(spec, binding_fds(spec))
    length = spec.segmented.planes[0].ext_len
    fd = create_sealed_memfd("ext", length)
    try:
        cuda.cuMemRelease.return_value = 201
        cuda.cuMemUnmap.return_value = unmap_error
        with pytest.raises(RuntimeError, match="cuMemRelease.*quarantine"):
            mapping.map_ext_plane(0, fd, length)
        cuda.cuMemUnmap.return_value = 0
        cuda.cuMemRelease.return_value = 0
        mapping.unmap_ext()
        assert mapping.quarantined and not mapping.ext_mapped
        with pytest.raises(RuntimeError, match="quarantine"):
            mapping.map_ext_plane(0, fd, length)
    finally:
        cuda.cuMemUnmap.return_value = 0
        os.close(fd)
        mapping.close()
    assert cuda.cuMemRelease.call_count == len(spec.segmented.planes) + 1
    assert cuda.cuMemAddressFree.call_count == 1


def test_partial_map_rollback_and_retry(cuda, spec):
    mapping = vmm.attach_region_mapping(spec, binding_fds(spec))
    cuda.cuMemSetAccess.side_effect = [0, 201]
    planes = spec.segmented.planes
    fds = [create_sealed_memfd("ext", p.ext_len) for p in planes]
    try:
        mapping.map_ext_plane(0, fds[0], planes[0].ext_len)
        with pytest.raises(RuntimeError, match="cuMemSetAccess"):
            mapping.map_ext_plane(1, fds[1], planes[1].ext_len)
        assert not mapping.ext_mapped and mapping.active_slots == 4
        assert cuda.cuMemUnmap.call_count == 1
        mapping.unmap_ext()
        mapping.unmap_ext()
        assert [c.args for c in cuda.cuMemUnmap.call_args_list] == [
            (0x100000 + p.va_offset + p.base_len, p.ext_len)
            for p in reversed(spec.segmented.planes[:2])
        ]
        cuda.cuMemSetAccess.side_effect = None
        for i in reversed(range(len(planes))):
            mapping.map_ext_plane(i, fds[i], planes[i].ext_len)
        assert mapping.ext_mapped and mapping.active_slots == 8
    finally:
        p.close_fds(fds)
        mapping.close()


def test_failed_access_rollback_blocks_expansion_until_unmap(cuda, spec):
    mapping = vmm.attach_region_mapping(spec, binding_fds(spec))
    planes = spec.segmented.planes
    fds = [create_sealed_memfd("ext", p.ext_len) for p in planes]
    try:
        cuda.cuMemSetAccess.return_value = 201
        cuda.cuMemUnmap.return_value = 201
        with pytest.raises(RuntimeError, match="cuMemUnmap"):
            mapping.map_ext_plane(0, fds[0], planes[0].ext_len)
        cuda.cuMemSetAccess.return_value = cuda.cuMemUnmap.return_value = 0
        with pytest.raises(RuntimeError, match="rollback"):
            mapping.map_ext_plane(1, fds[1], planes[1].ext_len)
        assert not mapping.ext_mapped and mapping.active_slots == 4
        mapping.unmap_ext()
        for i, plane in enumerate(planes):
            mapping.map_ext_plane(i, fds[i], plane.ext_len)
        assert mapping.ext_mapped
    finally:
        p.close_fds(fds)
        mapping.close()


def test_close_during_partial_expansion(cuda, spec):
    mapping = vmm.attach_region_mapping(spec, binding_fds(spec))
    planes = spec.segmented.planes
    plane = planes[1]
    fd = create_sealed_memfd("ext", plane.ext_len)
    try:
        mapping.map_ext_plane(1, fd, plane.ext_len)
    finally:
        os.close(fd)
        mapping.close()
    assert [c.args for c in cuda.cuMemUnmap.call_args_list] == [
        (0x100000 + plane.va_offset + plane.base_len, plane.ext_len),
        *((0x100000 + p.va_offset, p.base_len) for p in reversed(planes)),
    ]
    assert cuda.cuMemAddressFree.call_count == 1


def test_initial_import_failure_releases_va_and_fds(cuda, spec):
    spec = replace(spec, segmented=replace(spec.segmented, ext_initially_mapped=True))
    cuda.cuMemMap.side_effect = [0] * (len(spec.placements) + 1) + [1]
    fds = binding_fds(spec)
    with pytest.raises(RuntimeError, match="cuMemMap"):
        vmm.attach_region_mapping(spec, fds)
    assert cuda.cuMemUnmap.call_count == len(spec.placements) + 1
    assert cuda.cuMemRelease.call_count == len(spec.placements) + 2
    assert cuda.cuMemAddressFree.call_count == 1
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    monkeypatch.setattr(
        contract,
        "host_memory",
        lambda rank: dict(
            host_memory(rank),
            alloc_granularity=256,
            handle_kinds=[HOST.value, VMM.value],
        ),
    )
    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=3, max_batch_tokens=64, dry_run=True, device="cpu"
    )

    class Proxy(tp.TpEngineProxy):
        busy = False

        def has_pending_step(self):
            return self.busy

        def poll_pipelined_step_raw(self):
            return []

        def drain_pipelined_step_raw(self):
            return []

    proxy = Proxy("deepseek_v41", direct_engine=engine)
    with session(proxy) as master:
        master.select()
        yield master, proxy, engine


@pytest.mark.parametrize("initial", [True, False])
def test_coordinator_rejects_missing_plane(coordinator, initial):
    master, _, _ = coordinator
    spec = binding(master.offer["kv_kinds"][1], initial)
    fds = binding_fds(spec)
    master.fds.extend(fds)
    error = master.call("bind_region", "error", fds[:-1], **spec.to_dict())
    assert "FD count" in error["detail"]


@pytest.mark.parametrize("during_bind", [True, False])
def test_uncertain_import_fences_session(cuda, coordinator, during_bind):
    master, _, engine = coordinator
    for kind in master.offer["kv_kinds"]:
        b = binding(kind)
        fds = binding_fds(b)
        master.fds.extend(fds)
        if during_bind and b.segmented:
            cuda.cuMemRelease.return_value = 201
            error = master.call("bind_region", "error", fds, **b.to_dict())
            break
        master.call("bind_region", "region_bound", fds, **b.to_dict())
        master.bound.append(b)
    else:
        master.activate()
        length = master.bound[1].segmented.planes[0].ext_len
        fd = create_sealed_memfd("ext", length)
        master.fds.append(fd)
        cuda.cuMemRelease.return_value = 201
        error = master.call(
            "ext_call", "error", [fd], mutating=True,
            schema_id=engine.registry.ids["control", "std.kv_extent_map"],
            params=dict(region_id=2, region_gen=1, rank=0, mapping_gen=7,
                        plane_index=0, ext_alloc_len=length),
        )
    assert error["mutation_status"] == "indeterminate"
    assert error["scope"] == "session"
    assert "quarantine" in error["detail"]


@pytest.mark.parametrize("initial", [True, False])
def test_coordinator_extent_lifecycle(cuda, coordinator, monkeypatch, initial):
    master, proxy, engine = coordinator
    for kind in master.offer["kv_kinds"]:
        b = binding(kind, initial)
        fds = binding_fds(b)
        master.fds.extend(fds)
        master.call("bind_region", "region_bound", fds, **b.to_dict())
        master.bound.append(b)
        if b.segmented:
            assert cuda.imports == [os.fstat(fd).st_ino for fd in fds]
    seg = master.bound[1].segmented
    ext_fds = [create_sealed_memfd("ext", p.ext_len) for p in seg.planes]
    master.fds.extend(ext_fds)
    request = dict(region_id=2, region_gen=1, rank=0, mapping_gen=7)

    def control(mapped, status="ext_reply", i=0, **changes):
        name = "kv_extent_map" if mapped else "kv_extent_unmap"
        idx = engine.registry.ids["control", "std." + name]
        desc = engine.registry.table[idx - 1]["descriptor"]
        assert (
            desc["schema_digest"]
            == hashlib.sha256(f"std.{name}:elastic-json-v1".encode()).hexdigest()
        )
        assert desc["control_fd_arity"] == [int(mapped), 0]
        params = dict(request)
        if mapped:
            params.update(ext_alloc_len=seg.planes[i].ext_len, plane_index=i)
        params.update(changes)
        return master.call(
            "ext_call",
            status,
            [ext_fds[i]] if mapped else [],
            schema_id=idx,
            mutating=True,
            params=params,
        )

    def imported_ext_fds():
        inodes = {os.fstat(fd).st_ino for fd in ext_fds}
        count = 0
        for fd in os.listdir("/proc/self/fd"):
            try:
                count += os.fstat(int(fd)).st_ino in inodes
            except OSError:
                continue
        return count

    assert "active Step" in control(True, "error")["detail"]
    master.activate()
    proxy.busy = True
    try:
        assert "retired tickets" in control(True, "error")["detail"]
    finally:
        proxy.busy = False
    stream = Mock()
    native_graph = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: native_graph)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda.graphs, "graph_pool_handle", lambda: (0, 1))
    runner = CudaGraphBucketRunner(torch.device("cuda:0"))
    engine.cuda_graph_runner = runner
    with runner.precapture_scope():
        runner.capture_bucket(p.ExecMode.DECODE, 1, lambda: None, warmup_iters=0)
    profile = rpc(master, "profile_activation", "ext_reply", profile={})["result"]
    ws = engine.workspace
    assert ws.active_num_pages == (8 if initial else 4)
    if not initial:
        assert engine._excluded_extents[2] == (4, 8, 0)
    lid = engine.cfg.kv_source_layer_ids[0]
    _, _, valid = ws.ensure_index_k_envelope(lid)
    valid.fill_(1)
    ref = c.MapPagesOp(REF, 1, 2, 1, 0, RW, p.StorageMode.FIXED_PAGES, [4])
    ack = control(False)["result"]
    assert ack == dict(
        ok=True,
        region_id=2,
        rank=0,
        mapping_gen=7,
        active_slots=4,
        ext_mapped=False,
    )
    assert ws.active_num_pages == 4
    assert valid.tolist() == [1] * 4 + [0] * 4
    with pytest.raises(ValueError, match="excluded"):
        engine.validate_ref(ref, False)
    engine.validate_ref(replace(ref, pages=[3]), False)
    assert (
        rpc(master, "profile_activation", "ext_reply", profile={})["result"] == profile
    )
    for bad in (
        dict(region_id=1),
        dict(region_gen=2),
        dict(rank=1),
        dict(ext_alloc_len=1),
        dict(plane_index=-1),
        dict(plane_index=len(seg.planes)),
        dict(plane_index=False),
        dict(plane_index=None),
        dict(mapping_gen=False),
    ):
        assert control(True, "error", **bad)["mutation_status"] == "unapplied"
    assert ws.active_num_pages == 4
    assert control(True, i=1)["result"] == dict(ack, plane_index=1)
    assert control(True, "error", i=1)["mutation_status"] == "unapplied"
    assert "mixed KV" in control(True, "error", i=0, mapping_gen=8)["detail"]
    assert ws.active_num_pages == 4
    assert control(False)["result"] == ack
    live = SlotState(REF.slot, SamplingParams(), 16, ref=REF, position=3, generated=1)
    engine.slots.install(live)
    engine.slots.set_page_table(REF.slot, ref.kind, ref.region_id, 0, [3])
    for i in reversed(range(len(seg.planes))):
        result = control(True, i=i)["result"]
        if i:
            assert result == dict(ack, plane_index=i)
            assert ws.active_num_pages == 4
            with pytest.raises(ValueError, match="excluded"):
                engine.validate_ref(ref, False)
        else:
            assert result == dict(ack, plane_index=0, active_slots=8, ext_mapped=True)
    assert ws.active_num_pages == 8
    engine.validate_ref(ref, False)
    assert engine.slots.require(REF) is live
    assert live.page_phys_tables[ref.kind] == [3]
    assert valid.tolist() == [1] * 4 + [0] * 4
    engine.slots.set_page_table(REF.slot, ref.kind, ref.region_id, 1, [4])
    assert "extent in use" in control(False, "error")["detail"]
    assert ws.active_num_pages == 8
    engine.slots.release(REF.slot)
    runner.replay(p.ExecMode.DECODE, 1)
    assert runner.captured_keys == [(p.ExecMode.DECODE, 1)]
    assert imported_ext_fds() == len(ext_fds)
    assert native_graph.replay.call_count == 1
    assert (
        rpc(master, "profile_activation", "ext_reply", profile={})["result"] == profile
    )


def test_envelope_scan_bounds(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class DeviceCache(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=3, max_batch_tokens=64, dry_run=True, device="cpu"
    )
    engine.load_weights()
    try:
        ws = engine.workspace
        ws.active_num_pages = 4
        ws._check_envelope_pages([3, 0])
        with pytest.raises(ValueError, match="active"):
            ws._check_envelope_pages([1, 4, 0])
        lid = engine.cfg.kv_source_layer_ids[0]
        ws.index_k_caches[lid] = torch.empty(8, 32, 68).as_subclass(DeviceCache)
        ws.ensure_index_k_envelope(lid)
        calls = []

        def rebuild(cache, rows, data, scales, valid, ids, only_invalid):
            calls.append([len(x) for x in (cache, data, scales, valid)])

        monkeypatch.setitem(
            workspace._KV_OP_CACHE, "indexer_rebuild_page_envelopes", rebuild
        )
        ws.rebuild_index_k_envelopes()
        ws.rebuild_index_k_envelopes(page_ids=torch.tensor([0, 3]))
        for bad in (-1, 4, 7):
            with pytest.raises(ValueError, match="active"):
                ws.rebuild_index_k_envelopes(page_ids=torch.tensor([bad]))
        assert calls == [[4] * 4] * 2
    finally:
        engine.shutdown()


@pytest.mark.parametrize("single", [False, True])
def test_rank_one_socket_relay(spec, cuda, single):
    from tests.keel.helpers.coordinator import NONCE, plan

    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(),
        max_seqs=3,
        max_batch_tokens=64,
        rank=1,
        tp_size=2,
        dry_run=True,
        device="cpu:1",
    )
    engine.load_weights()
    engine.select(plan(engine.offer(NONCE)))
    spec = replace(
        spec, rank=1, segmented=replace(spec.segmented, ext_initially_mapped=True)
    )
    if single:
        seg = spec.segmented
        stride = spec.backing_extent // spec.slot_count
        spec = replace(
            spec,
            placements=[
                p.PartPlacement(x.base // spec.slot_count, stride, x.len)
                for x in spec.placements
            ],
            segmented=replace(
                seg, planes=[p.PlaneSpan(0, seg.base_alloc_len, seg.ext_alloc_len)]
            ),
        )
    left, right = socket.socketpair()
    fds = binding_fds(spec)
    planes = spec.segmented.planes
    ext_fds = [create_sealed_memfd("rank1", x.ext_len) for x in planes]
    try:

        def relay(op, descriptors, **data):
            tp.send_json(left, p.CTRL_KIND_REQUEST, dict(op=op, **data), descriptors)
            msg, received = tp.recv_json(right, p.CTRL_KIND_REQUEST)
            try:
                return tp._invoke(engine, msg, received)
            finally:
                p.close_fds(received)

        with pytest.raises(ValueError, match="FD count"):
            relay("bind", fds[:-1], binding=spec.to_dict())
        relay("bind", fds, binding=spec.to_dict())
        params = dict(rank=1, region_id=2, region_gen=1, mapping_gen=3)
        result = relay("kv_extent", [], name="kv_extent_unmap", params=params)
        assert result["rank"] == 1 and result["active_slots"] == 4
        for i, fd in enumerate(ext_fds):
            params["ext_alloc_len"] = planes[i].ext_len
            if not single:
                if i == 0:
                    with pytest.raises(ValueError, match="plane_index"):
                        relay("kv_extent", [fd], name="kv_extent_map", params=params)
                params["plane_index"] = i
            result = relay("kv_extent", [fd], name="kv_extent_map", params=params)
            assert result["plane_index"] == i
            assert result["ext_mapped"] == (i == len(planes) - 1)
        assert result["rank"] == 1 and result["active_slots"] == 8
        assert cuda.imports == [os.fstat(fd).st_ino for fd in fds + ext_fds]
    finally:
        left.close()
        right.close()
        p.close_fds(fds)
        p.close_fds(ext_fds)
        engine.shutdown()


def test_batch_page_admission_is_atomic_at_active_limit():
    from vllm.keel.models.deepseek_v41.prefill import apply_set_page_table_batch

    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), max_seqs=3, max_batch_tokens=64, dry_run=True, device="cpu"
    )
    engine.load_weights()
    try:
        ws = engine.workspace
        ws.active_num_pages = 4
        ws.set_slot_pages(0, 0, 0, [3])
        for bad in (-1, 4, 2**32 + 1):
            with pytest.raises(ValueError, match="active"):
                apply_set_page_table_batch(ws, [(0, 0, 0, [1]), (1, 1, 0, [bad])])
            with pytest.raises(ValueError, match="active"):
                ws.set_slot_pages(1, 1, 0, [bad])
            assert ws.slot_page_table_mla[0, 0].item() == 3
            assert ws.slot_page_counts_idx[1].item() == 0
    finally:
        engine.shutdown()


def test_segmented_close_retries_unreleased_planes(cuda, spec):
    mapping = vmm.attach_region_mapping(spec, binding_fds(spec))
    cuda.cuMemUnmap.side_effect = [0, 201]
    with pytest.raises(RuntimeError, match="cuMemUnmap"):
        mapping.close()
    cuda.cuMemUnmap.side_effect = None
    mapping.close()
    assert cuda.cuMemUnmap.call_count == len(spec.segmented.planes) + 1
    assert cuda.cuMemAddressFree.call_count == 1
    assert cuda.cuDevicePrimaryCtxRelease_v2.call_count == 1


def test_unoffered_region_kind_is_rejected_before_import(coordinator):
    master, _, _ = coordinator
    spec = binding(master.offer["kv_kinds"][1])
    fds = binding_fds(spec)
    master.fds.extend(fds)
    invalid = replace(spec, kind=len(master.offer["kv_kinds"]))
    assert "invalid binding" in master.call(
        "bind_region", "error", fds, **invalid.to_dict()
    )["detail"]


def test_failed_index_pool_rebind_preserves_complete_views():
    cfg = _tiny_cfg()
    ws = workspace.DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    views = [
        torch.zeros((8, cfg.page_tokens // cfg.layer_compress_ratio(lid)
                     * cfg.index_k_bytes_per_token), dtype=torch.uint8)
        for lid in cfg.kv_source_layer_ids
    ]
    ws.bind_index_k_pool(views)
    before = {k: v.data_ptr() for k, v in ws.index_k_caches.items()}
    lid = cfg.kv_source_layer_ids[0]
    envelope = ws.ensure_index_k_envelope(lid)
    with pytest.raises(ValueError, match="part tensor"):
        ws.bind_index_k_pool([v.clone() for v in views[:-1]] + [torch.tensor(0)])
    assert before == {k: v.data_ptr() for k, v in ws.index_k_caches.items()}
    assert ws.ensure_index_k_envelope(lid) is envelope


def test_prefill_rejects_invalid_slot_and_inactive_tail_pages():
    from vllm.keel.models.deepseek_v41.prefill import PrefillMetadataPacker

    ws = workspace.DeepSeekV41Workspace(
        _tiny_cfg(), max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    ws.active_num_pages = 4
    packer = PrefillMetadataPacker("cpu")
    for slot in (-1, 2, 0):
        with pytest.raises(ValueError, match="slot|active"):
            packer.pack(
                member_slots=[slot], member_positions=[0], member_query_lens=[1],
                flat_tokens=[7], page_tables={(slot, 0): [4]}, workspace=ws,
            )
    for copy in (ws.copy_index_k_tail_page, ws.copy_mla_tail_page):
        with pytest.raises(ValueError, match="active"):
            copy(-1, 0, 1)
        with pytest.raises(ValueError, match="active"):
            copy(3, 4, 1)
