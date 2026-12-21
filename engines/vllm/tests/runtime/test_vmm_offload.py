# SPDX-License-Identifier: Apache-2.0
"""Exercise role transactions against a byte-addressable mock CUDA backend."""

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.keel.helpers.coordinator import NONCE, plan
from tests.keel.helpers.frontier import _tiny_cfg
from tests.keel.helpers.regions import binding_fds
from tests.keel.helpers.regions import cuda as cuda
from tests.keel.helpers.regions import spec as spec
from vllm.device_allocator import AllocationData
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.runtime.vmm_offload import OffloadableCudaGraph, RoleVmmManager


@pytest.fixture
def backend(request, monkeypatch):
    # This byte-addressable backend owns its copy capability independently
    # of CUDA availability on the test host.
    async_copy = getattr(request, "param", "sync") == "async"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: async_copy)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    alloc = SimpleNamespace(
        pointer_to_data={},
        current_tag="default",
        allocator_and_pools={},
        python_malloc_callback=None,
        python_free_callback=None,
    )
    rt = Mock()
    rt.cudaMemcpy.side_effect = ctypes.memmove
    if async_copy:
        rt.cudaMemcpy.side_effect = AssertionError("unexpected synchronous VMM copy")
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        stream = Mock(cuda_stream=17)
        pending = []

        def enqueue(dst, src, size, kind, handle):
            assert kind == 4 and handle.value == stream.cuda_stream
            pending.append((dst, src, size))
            return 0

        def drain():
            for args in pending:
                ctypes.memmove(*args)
            pending.clear()

        stream.synchronize.side_effect = drain
        monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: stream)
        rt.lib.cudaMemcpyAsync.side_effect = enqueue
    api = SimpleNamespace(
        CuMemAllocator=SimpleNamespace(get_instance=lambda: alloc),
        libcudart=rt,
        create_cpu_backup=lambda n: torch.empty(n, dtype=torch.uint8),
        release_cpu_backup=Mock(),
        create_and_map=Mock(),
        unmap_and_release=lambda h: ctypes.memset(h[2], 0, h[1]),
    )
    api.manager = RoleVmmManager(backend=api)
    storage = {}
    for tag in ("decode_graph", "decode_static", "vision_weights", "other"):
        buf = torch.arange(8, dtype=torch.uint8)
        storage[tag] = buf
        ptr = buf.data_ptr()
        label = api.manager.allocation_tag(tag) if tag != "other" else tag
        alloc.pointer_to_data[ptr] = AllocationData((0, 8, ptr, 0), label)
    return api, storage


def test_lazy_reload_environment_overrides_adapter_default(backend, monkeypatch):
    api, _ = backend
    monkeypatch.setenv("KEEL_LAZY_GRAPH_RELOAD", "off")
    assert not RoleVmmManager(backend=api).lazy_graph_reload
    monkeypatch.setenv("KEEL_LAZY_GRAPH_RELOAD", "1")
    manager = RoleVmmManager(backend=api, lazy_graph_reload_default=False)
    assert manager.lazy_graph_reload


def test_selective_backup_and_discard(backend):
    api, buffers = backend
    manager = api.manager
    sibling = RoleVmmManager(backend=api)
    assert sibling.sleep_tag("vision_weights") == 0
    assert sibling.tag_stats() == {}
    assert "other" not in manager.tag_stats()
    original = buffers["other"].clone()
    for _ in range(2):
        assert (
            manager.sleep_tag("vision_weights", offload=True, immutable_backup=True)
            == 8
        )
        assert manager.sleep_tag("vision_weights") == 0
        assert manager.is_tag_asleep("vision_weights")
        assert manager.sleep_tag("decode_graph") == 8
        assert manager.wake_tag("vision_weights") == 8
        assert manager.wake_tag("vision_weights") == 0
        assert manager.is_tag_asleep("decode_graph")
        assert manager.wake_tag("decode_graph") == 8
        assert torch.equal(buffers["vision_weights"], original)
        assert torch.equal(buffers["other"], original)
        assert not buffers["decode_graph"].any()
    assert api.libcudart.cudaMemcpy.call_count == 3
    for value in (2, 7):
        buffers["decode_static"].fill_(value)
        manager.sleep_tag("decode_static", offload=True)
        manager.wake_tag("decode_static")
        assert buffers["decode_static"].tolist() == [value] * 8
    manager.sleep_tag("decode_static")
    assert manager.tag_stats()["decode_static"] == dict(resident=0, asleep=8, host=0)
    assert api.release_cpu_backup.call_count == 1


def test_cuda_graph_reinstantiation(monkeypatch):
    stream = SimpleNamespace(cuda_stream=2**40)
    rt = Mock()
    for name in (
        "cudaStreamBeginCapture",
        "cudaStreamEndCapture",
        "cudaGraphUpload",
        "cudaGraphInstantiate",
        "cudaGraphLaunch",
        "cudaGraphExecDestroy",
        "cudaGraphDestroy",
    ):
        getattr(rt, name).return_value = 0
    graph = OffloadableCudaGraph(rt)
    graph.capture_begin(stream)
    graph.capture_end(stream)
    graph.replay(stream)
    graph.offload()
    graph.offload()
    assert graph.is_offloaded and rt.cudaGraphExecDestroy.call_count == 1
    with pytest.raises(RuntimeError, match="offloaded"):
        graph.replay(stream)
    rt.cudaGraphUpload.return_value = 2
    with pytest.raises(RuntimeError, match="cudaGraphUpload"):
        graph.reload(stream)
    assert graph.is_offloaded
    rt.cudaGraphUpload.return_value = 0
    graph.reload(stream)
    graph.reload(stream)
    graph.replay(stream)
    assert rt.cudaGraphLaunch.call_args.args[1].value == stream.cuda_stream
    current = SimpleNamespace(cuda_stream=2**42 + 9)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: current)
    graph.replay()
    assert rt.cudaGraphLaunch.call_args.args[1].value == current.cuda_stream
    assert rt.cudaStreamBeginCapture.call_count == 1
    assert rt.cudaGraphInstantiate.call_count == 3
    graph.destroy()
    graph.destroy()
    assert rt.cudaGraphExecDestroy.call_count == 3
    assert rt.cudaGraphDestroy.call_count == 1


def test_capture_end_failure_drains_only_an_active_capture():
    stream = SimpleNamespace(cuda_stream=2**40)
    rt = Mock()
    rt.cudaStreamBeginCapture.return_value = 0
    rt.cudaStreamEndCapture.side_effect = [901, 0, 901]
    states = iter([2, 0, 0])

    def status(handle, out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = next(states)
        return 0

    rt.cudaStreamIsCapturing.side_effect = status
    graph = OffloadableCudaGraph(rt)
    for attempts in (2, 3):
        graph.capture_begin(stream)
        with pytest.raises(RuntimeError, match="cudaStreamEndCapture"):
            graph.capture_end(stream)
        assert rt.cudaStreamEndCapture.call_count == attempts
        assert graph.graph_t is None and graph.exec_t is None


def test_uncertain_unmap_cannot_publish_a_successful_rollback(backend):
    api, _ = backend
    manager = api.manager
    api.unmap_and_release = Mock(side_effect=RuntimeError("driver release"))
    with pytest.raises(RuntimeError, match="driver release"):
        manager.sleep_tag("decode_static", offload=True)
    with pytest.raises(RuntimeError, match="uncertain"):
        manager.wake_tag("decode_static")


def test_restore_copy_failure_keeps_backup_for_retry(backend):
    api, buffers = backend
    manager = api.manager
    original = buffers["decode_static"].clone()
    manager.sleep_tag("decode_static", offload=True)
    api.libcudart.cudaMemcpy.side_effect = RuntimeError("copy failed")
    with pytest.raises(RuntimeError, match="copy failed"):
        manager.wake_tag("decode_static")
    assert manager.is_tag_asleep("decode_static")
    api.libcudart.cudaMemcpy.side_effect = ctypes.memmove
    assert manager.wake_tag("decode_static") == 8
    assert torch.equal(buffers["decode_static"], original)


@pytest.fixture
def replica(request, backend, monkeypatch):
    from tests.keel.helpers.elastic import bind_dsv_regions

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    api, _ = backend
    manager = api.manager
    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(),
        max_seqs=3,
        max_batch_tokens=32,
        dry_run=True,
        device="cpu",
        elastic_symmetric_vision=True,
        role_vmm=manager,
        prefill_max_rows=64,
        decode_max_members=2,
    )
    engine.load_weights()
    offer = engine.offer(NONCE)
    engine.select(dict(plan(offer), roles=[request.param]))
    bind_dsv_regions(engine, offer)
    try:
        engine.prepare()
        yield engine
    finally:
        engine.shutdown()


def control(engine, action="profile", **params):
    return engine.elastic_control(dict(version=1, op=action, **params))[0][
        "resident_profile"
    ]


@pytest.mark.parametrize("replica", ["consume"], indirect=True)
def test_wire_generation_and_vision_follow_physical_activation(replica):
    from vllm.keel.runtime.elastic_wire import standard_call

    def call(**body):
        request = standard_call("profile_activation", body)
        return replica.elastic_control(request)[0]

    initial = call(profile={})
    assert initial["profile_generation"] == 1
    assert initial["ready"] == ["decode"]
    assert initial["limits"]["members"] == 2
    params = dict(
        role="produce",
        profile_generation=1,
        mapping_generation=initial["mapping_generation"],
        max_rows=64,
        max_members=3,
        require_graph=False,
        required_aux_ids=["vision"],
    )
    active = call(reconfigure_profile=params)
    assert active["profile_generation"] == 2
    assert active["ready"] == ["text_prefill", "vision"]
    assert active["limits"]["rows"] == 64
    assert active["limits"]["members"] == 3
    assert not replica.vmm.is_tag_asleep("vision_weights")
    with pytest.raises(ValueError, match="stale"):
        call(reconfigure_profile=params)
    assert call(profile={}) == active


@pytest.mark.parametrize("backend", ["sync", "async"], indirect=True)
@pytest.mark.parametrize("replica", ["produce", "consume"], indirect=True)
def test_symmetric_activation_and_peer_abort(replica, backend):
    _, buffers = backend
    engine = replica
    resident = control(engine)
    initial = resident["roles"][0]
    assert engine.workspace.max_batch_tokens == 64
    for role in (initial, "consume" if initial == "produce" else "produce", initial):
        prompt = role == "produce"
        if resident["roles"] != [role]:
            args = dict(
                role=role,
                profile_generation=resident["profile_generation"],
                mapping_generation=resident["mapping_generation"],
                required_aux_ids=["vision"] if prompt else [],
            )
            stats = engine.vmm.tag_stats()
            preview = control(engine, "prepare_profile", **args)
            assert engine.vmm.tag_stats() == stats
            req = dict(version=1, op="reconfigure_profile", **args)
            engine.elastic_phase("check", req)
            engine.elastic_phase("apply", req)
            engine.elastic_phase("abort", {})
            assert control(engine) == resident
            assert engine.vmm.is_tag_asleep("vision_weights") == prompt
            restored = "decode_static" if prompt else "vision_weights"
            assert torch.equal(buffers[restored], buffers["other"])
            resident = control(engine, "reconfigure_profile", **args)
            assert resident == preview
        assert engine.vmm.is_tag_asleep("decode_graph") == prompt
        assert engine.vmm.is_tag_asleep("vision_weights") != prompt
        active = "vision_weights" if prompt else "decode_static"
        assert torch.equal(buffers[active], buffers["other"])
        assert resident["vision_ready"] == prompt
        assert resident["ready_capabilities"] == (
            ["text_prefill", "vision"] if prompt else ["decode"]
        )
        assert resident["max_rows"] == (64 if prompt else 32)
        assert resident["max_members"] == (3 if prompt else 2)


@pytest.mark.parametrize("replica", ["consume"], indirect=True)
def test_role_switch_keeps_partial_kv_hidden_until_rollback(replica, spec, cuda):
    replica.unbind_region(spec.region_id)
    replica.bind_region(spec, binding_fds(spec))
    replica.prepare()
    seg = spec.segmented
    plane = seg.planes[-1]
    params = dict(region_id=spec.region_id, region_gen=1, rank=0, mapping_gen=3)
    result, _ = replica.ext_call(
        "std.kv_extent_map",
        dict(params, plane_index=len(seg.planes) - 1, ext_alloc_len=plane.ext_len),
        [create_sealed_memfd("ext", plane.ext_len)],
    )
    assert not result["ext_mapped"]
    before = control(replica)
    control(
        replica,
        "reconfigure_profile",
        role="produce",
        profile_generation=before["profile_generation"],
        mapping_generation=before["mapping_generation"],
    )
    assert replica.vmm.is_tag_asleep("decode_graph")
    assert replica.workspace.active_num_pages == seg.base_slots
    result, _ = replica.ext_call("std.kv_extent_unmap", params, [])
    assert result["active_slots"] == seg.base_slots
    assert [call.args for call in cuda.cuMemUnmap.call_args_list] == [
        (0x100000 + plane.va_offset + plane.base_len, plane.ext_len)
    ]


@pytest.mark.parametrize("backend", ["sync", "async"], indirect=True)
@pytest.mark.parametrize("replica", ["produce"], indirect=True)
def test_failed_second_remap_restores_prompt(replica, backend):
    before = control(replica)
    api, buffers = backend
    api.create_and_map.side_effect = [None, RuntimeError("remap"), None]
    with pytest.raises(RuntimeError, match="remap"):
        control(
            replica,
            "reconfigure_profile",
            role="consume",
            profile_generation=0,
            mapping_generation=before["mapping_generation"],
        )
    assert control(replica) == before
    assert replica.vmm.is_tag_asleep("decode_static")
    assert replica.vmm.is_tag_asleep("decode_graph")
    assert torch.equal(buffers["other"], buffers["vision_weights"])


def test_role_reserve_uses_larger_graph_family(backend, monkeypatch):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    manager = RoleVmmManager(backend=backend[0])

    def reserve(vision, graphs):
        engine = DeepSeekV41KeelEngine(
            config=_tiny_cfg(),
            dry_run=True,
            device="cpu",
            role_vmm=manager,
            prefill_max_rows=64,
            decode_max_rows=32,
            enable_vision=vision,
            enable_cuda_graph=graphs,
            scratch_reserve_bytes=0,
        )
        return engine.private_reserve()

    assert reserve(True, True) == max(reserve(True, False), reserve(False, True))


def test_pool_reuse_restores_allocator_on_exception(backend, monkeypatch):
    from contextlib import nullcontext

    from vllm.device_allocator import alloc_conf

    api, _ = backend
    manager = RoleVmmManager(backend=api)
    original = "max_split_size_mb:64,expandable_segments:True"
    settings = [original]
    monkeypatch.setattr(alloc_conf, "current_alloc_conf", lambda: settings[-1])
    monkeypatch.setattr(alloc_conf, "set_alloc_conf", settings.append)
    api.get_pluggable_allocator = lambda *_: SimpleNamespace(_allocator=1)
    monkeypatch.setattr(torch.cuda.memory, "MemPool", lambda _: SimpleNamespace())
    monkeypatch.setattr(torch.cuda.memory, "use_mem_pool", lambda _: nullcontext())
    tag = "decode_graph"
    pool = manager.cudagraph_mem_pool(tag)
    with manager.capture_batch(), pytest.raises(ValueError), manager.use_pool(tag):
        assert settings[-1] == "max_split_size_mb:64,expandable_segments:False"
        assert manager.alloc.current_tag == manager.allocation_tag(tag)
        raise ValueError
    assert settings[-1] == original
    assert manager.alloc.current_tag == "default"
    assert manager.cudagraph_mem_pool(tag) is pool
    assert manager.cudagraph_mem_pool("prefill_graph") is not pool
    with manager.capture_batch(), manager.use_pool(tag):
        with manager.use_pool("decode_static"):
            assert manager.alloc.current_tag == manager.allocation_tag("decode_static")
        assert settings[-1] == "max_split_size_mb:64,expandable_segments:False"
        assert manager.alloc.current_tag == manager.allocation_tag(tag)
    assert settings[-1] == original


def test_disabled_manager_keeps_cpu_storage_untouched():
    manager = RoleVmmManager(enabled=False)
    with manager.use_pool("decode_graph"):
        data = torch.arange(4)
    assert manager.cudagraph_mem_pool("decode_graph") is None
    assert manager.sleep_tag("decode_graph") == manager.wake_tag("decode_graph") == 0
    assert data.tolist() == [0, 1, 2, 3]
    assert manager.tag_stats() == {}


def test_decode_reloads_without_running_capture_body_again(backend, monkeypatch):
    from contextlib import nullcontext

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner

    api, _ = backend
    manager = RoleVmmManager(backend=api)
    stream = SimpleNamespace(cuda_stream=19, wait_stream=lambda _: None)
    api.get_pluggable_allocator = lambda *_: SimpleNamespace(_allocator=1)
    rt = api.libcudart.lib
    for name in (
        "cudaStreamBeginCapture",
        "cudaStreamEndCapture",
        "cudaGraphUpload",
        "cudaGraphInstantiate",
        "cudaGraphLaunch",
        "cudaGraphExecDestroy",
        "cudaGraphDestroy",
    ):
        getattr(rt, name).return_value = 0
    captured_args = []

    class FakePyGraph:
        def __init__(self, keep_graph=False):
            self.keep_graph = keep_graph
            self.reset_calls = 0

        def raw_cuda_graph(self):
            return 0xCAFE

        def reset(self):
            self.reset_calls += 1

    def fake_graph_ctx(py_g, *, pool=None, stream=None):
        captured_args.append((py_g.keep_graph, pool, stream))
        return nullcontext()

    monkeypatch.setattr(
        torch.cuda.memory, "MemPool", lambda _: SimpleNamespace(id=(0, 77))
    )
    monkeypatch.setattr(torch.cuda.memory, "use_mem_pool", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakePyGraph)
    monkeypatch.setattr(torch.cuda, "graph", fake_graph_ctx)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    runner = CudaGraphBucketRunner(torch.device("cuda"), vmm=manager)
    tags = []
    with runner.precapture_scope():
        runner.capture_bucket(
            ExecMode.DECODE,
            1,
            lambda: tags.append(manager.alloc.current_tag),
            warmup_iters=0,
        )
    runner.offload_to_host()
    with pytest.raises(RuntimeError, match="offloaded"):
        runner.replay(ExecMode.DECODE, 1)
    runner.reload_from_host(stream)
    runner.replay(ExecMode.DECODE, 1)
    assert tags == [manager.allocation_tag("decode_graph")]
    assert captured_args == [(True, (0, 77), stream)]
    assert rt.cudaGraphInstantiate.call_count == 2
    assert rt.cudaGraphLaunch.call_count == 1


def test_deferred_graph_upload_and_trim(backend, monkeypatch):
    from contextlib import nullcontext

    from vllm.keel.runtime.vmm_offload import offloadable_cuda_graph

    api, _ = backend
    manager = RoleVmmManager("cuda:3", backend=api)
    stream = SimpleNamespace(cuda_stream=33)
    pool = SimpleNamespace(id=(0, 77), _keel_role=(manager, "decode_graph"))
    events = []
    rt = api.libcudart.lib
    rt.cudaDeviceGraphMemTrim.side_effect = lambda idx: events.append(("trim", idx))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda d: events.append(("sync", d)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    native = Mock()
    native.raw_cuda_graph.return_value = 47
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda **kw: native)
    for name in (
        "cudaGraphUpload",
        "cudaGraphInstantiate",
        "cudaGraphExecDestroy",
        "cudaGraphLaunch",
    ):
        getattr(rt, name).return_value = 0

    graph = manager.new_graph()
    with manager.defer_instantiate():
        with pytest.raises(RuntimeError), manager.defer_instantiate():
            raise RuntimeError("interrupted capture")
        with offloadable_cuda_graph(graph, stream=stream, mem_pool=pool):
            pass
    assert graph.graph_t.value == 47 and graph.is_offloaded and graph.exec_t is None
    assert rt.cudaGraphInstantiate.call_count == rt.cudaGraphUpload.call_count == 0
    manager.trim_graph_mem()
    assert events == [("sync", torch.device("cuda:3")), ("trim", 3), "empty"]
    graph.reload(stream)
    graph.replay(stream)
    assert not graph.is_offloaded and rt.cudaGraphInstantiate.call_count == 1
    graph.destroy()
    assert native.reset.call_count == 1
    active = manager.new_graph()
    with offloadable_cuda_graph(active, stream=stream, mem_pool=pool):
        pass
    assert active.exec_t is not None
    active.destroy()


def test_driver_ledger_counts_only_resident_vmm(backend):
    from vllm.keel.models.deepseek_v41.contract import _driver_graph_bytes

    manager = backend[0].manager
    manager.sleep_tag("decode_static", offload=True)
    assert _driver_graph_bytes(100, 50, 10, manager) == 24
    assert _driver_graph_bytes(100, 50, -10, manager) == 34
    assert _driver_graph_bytes(100, 90, 10, manager) == 0


@pytest.mark.parametrize("snapshot", [False, True])
def test_preallocated_slab_needs_a_completed_snapshot(backend, snapshot):
    api, storage = backend
    manager = api.manager
    tag = "vision_weights"
    manager.preallocate_host_backups(tag)
    storage[tag].fill_(73)
    if snapshot:
        manager.preallocate_host_backups(tag, snapshot=True, immutable_backup=True)
    manager.sleep_tag(tag, offload=True, immutable_backup=True)
    manager.wake_tag(tag)
    assert storage[tag].tolist() == [73] * 8
    assert api.libcudart.cudaMemcpy.call_count == 2


@pytest.mark.parametrize("restore", [False, True])
def test_partial_transfer_drains_before_cleanup(backend, monkeypatch, restore):
    api, storage = backend
    manager = api.manager
    tag = "decode_static"
    ptr = storage["other"].data_ptr()
    manager.alloc.pointer_to_data[ptr].tag = manager.allocation_tag(tag)
    if restore:
        manager.sleep_tag(tag, offload=True)
    events = []
    stream = Mock(cuda_stream=11)
    stream.synchronize.side_effect = lambda: events.append("sync")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    api.libcudart.lib.cudaMemcpyAsync.side_effect = [0, 2]
    api.release_cpu_backup.side_effect = lambda buf: events.append("release")
    api.unmap_and_release = lambda handle: events.append("unmap")
    with pytest.raises(RuntimeError, match="cudaMemcpyAsync"):
        if restore:
            manager.wake_tag(tag, defer_sync=True)
        else:
            manager.sleep_tag(tag, offload=True)
    assert events == ["sync"] + ["unmap" if restore else "release"] * 2
    assert manager.is_tag_asleep(tag) == restore
    if not restore:
        with manager._tag_scope(tag):
            assert manager.alloc.current_tag == manager.allocation_tag(tag)


@pytest.mark.parametrize("local_error", [False, True])
def test_reload_votes_before_collective_graph_launch(backend, monkeypatch, local_error):
    api, _ = backend
    manager = api.manager
    manager.tp_cpu_group = object()
    stream = Mock(cuda_stream=21)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    rt = api.libcudart.lib
    for name in (
        "cudaGraphInstantiate", "cudaGraphUpload", "cudaGraphExecDestroy",
        "cudaGraphLaunch", "cudaGraphDestroy", "cudaStreamBeginCapture",
        "cudaStreamEndCapture",
    ):
        getattr(rt, name).return_value = 0
    graph = manager.new_graph()
    graph.capture_begin(stream)
    graph.capture_end(stream)
    graph.offload()
    votes = []

    def vote(tensor, op, group):
        votes.append(tensor.item())
        if len(votes) == 1:
            tensor.zero_()

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    if local_error:
        rt.cudaGraphInstantiate.return_value = 2
    with pytest.raises(RuntimeError, match="Instantiate|TP peer"):
        manager.ensure_replay_ready(graph)
    assert graph.is_offloaded
    assert rt.cudaGraphLaunch.call_count == 0
    rt.cudaGraphInstantiate.return_value = 0
    manager.ensure_replay_ready(graph)
    manager.ensure_replay_ready(graph)
    graph.replay()
    assert votes[0] == int(not local_error) and votes[-1] == 1
    assert rt.cudaGraphLaunch.call_count == 1
    graph.destroy()


@pytest.mark.parametrize("replica", ["consume"], indirect=True)
def test_local_profile_rejection_rearms_vote_for_peer_rollback(replica, monkeypatch):
    manager = replica.vmm
    manager.tp_cpu_group = object()
    votes = []
    monkeypatch.setattr(
        torch.distributed, "all_reduce",
        lambda tensor, op, group: votes.append(tensor.item()),
    )
    stream = Mock(cuda_stream=7)
    rt = manager._backend.libcudart.lib
    for name in (
        "cudaGraphInstantiate", "cudaGraphUpload", "cudaGraphExecDestroy",
        "cudaGraphDestroy", "cudaStreamBeginCapture", "cudaStreamEndCapture",
    ):
        getattr(rt, name).return_value = 0
    graph = manager.new_graph()
    graph.capture_begin(stream)
    graph.capture_end(stream)
    manager.ensure_replay_ready(graph)
    with pytest.raises(ValueError):
        control(replica, "reconfigure_profile", role="produce",
                profile_generation=0, mapping_generation=0)
    manager.ensure_replay_ready(graph)
    manager.ensure_replay_ready(graph)
    assert votes == [1, 1]
    assert rt.cudaGraphInstantiate.call_count == 1
    graph.destroy()


def test_deferred_restore_sync_failure_keeps_image_for_retry(backend, monkeypatch):
    api, storage = backend
    manager = api.manager
    tag = "decode_static"
    original = storage[tag].clone()
    manager.sleep_tag(tag, offload=True)
    stream = Mock(cuda_stream=11)
    stream.synchronize.side_effect = [RuntimeError("restore failed"), None]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)

    def copy(dst, src, n, kind, handle):
        ctypes.memmove(dst, src, n)
        return 0

    api.libcudart.lib.cudaMemcpyAsync.side_effect = copy
    with pytest.raises(RuntimeError, match="restore failed"), manager.restoring(tag):
        pass
    assert manager.is_tag_asleep(tag)
    assert not storage[tag].any()
    manager.wake_tag(tag)
    assert torch.equal(storage[tag], original)


def test_shutdown_releases_only_owned_images_once(backend):
    api, _ = backend
    manager = api.manager
    manager.preallocate_host_backups("decode_static")
    manager.sleep_tag("vision_weights", offload=True, immutable_backup=True)
    manager.release_host_backups()
    manager.release_host_backups()
    assert api.release_cpu_backup.call_count == 2
    assert all(not row["host"] for row in manager.tag_stats().values())


def test_retiring_group_fences_once_and_does_not_leak_across_abort(backend, monkeypatch):
    api, _ = backend
    manager = api.manager
    barrier = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", barrier)
    with pytest.raises(RuntimeError, match="late failure"), manager.retiring_pools():
        manager.sleep_tag("decode_graph")
        with manager.retiring_pools():
            manager.sleep_tag("decode_static", offload=True)
        assert barrier.call_count == 1
        raise RuntimeError("late failure")
    manager.sleep_tag("vision_weights", offload=True)
    assert barrier.call_count == 2


@pytest.mark.parametrize("backend", ["async"], indirect=True)
@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("abort", [True, False])
def test_incoming_static_copies_retire_before_activation_or_rollback(
    backend, lazy, abort
):
    from contextlib import nullcontext

    api, storage = backend
    manager = api.manager
    manager._lazy_graph_reload = lazy
    tags = ("decode_static", "vision_weights")
    for tag in tags:
        manager.sleep_tag(tag, offload=True)
    stream = manager._copy_stream
    stream.synchronize.reset_mock()
    error = pytest.raises(RuntimeError, match="late failure") if abort else nullcontext()
    with error, manager.restore_pools():
        for i, tag in enumerate(tags, 1):
            with manager.restoring(tag):
                assert not storage[tag].any()
            assert stream.synchronize.call_count == (0 if lazy else i)
        if abort:
            raise RuntimeError("late failure")
    assert stream.synchronize.call_count == (1 if lazy else 2)
    assert not manager._pending_restores
    assert all(torch.equal(storage[tag], storage["other"]) for tag in tags)


@pytest.mark.parametrize("backend", ["async"], indirect=True)
def test_group_restore_error_rolls_back_each_pending_mapping(backend):
    api, storage = backend
    manager = api.manager
    manager._lazy_graph_reload = True
    tags = ("decode_static", "vision_weights")
    for tag in tags:
        manager.sleep_tag(tag, offload=True)
    stream = manager._copy_stream
    drain = stream.synchronize.side_effect

    def report_error():
        drain()
        raise RuntimeError("late copy error")

    stream.synchronize.side_effect = report_error
    with pytest.raises(RuntimeError, match="late copy error"), manager.restore_pools():
        for tag in tags:
            with manager.restoring(tag):
                pass
    assert not manager._pending_restores
    stream.synchronize.side_effect = drain
    for tag in tags:
        assert manager.is_tag_asleep(tag)
        assert not storage[tag].any()
        manager.wake_tag(tag)
        assert torch.equal(storage[tag], storage["other"])


def test_cuda_graph_error_and_cleanup_preservation(monkeypatch):
    """Structured CudaGraphError preserves primary failure when cleanup also raises."""
    import io
    import json

    from vllm.keel.runtime.diagnostics import emit_failure_diagnostic
    from vllm.keel.runtime.vmm_offload import CudaGraphError

    stream = SimpleNamespace(cuda_stream=2**40)
    rt = Mock()
    rt.cudaStreamBeginCapture.return_value = 0
    rt.cudaStreamEndCapture.return_value = 0
    rt.cudaGraphInstantiate.return_value = 0
    rt.cudaGraphUpload.return_value = 2
    rt.cudaGraphExecDestroy.return_value = 700
    rt.cudaGraphDestroy.return_value = 0

    graph = OffloadableCudaGraph(rt)
    graph.graph_t = ctypes.c_void_p(1234)
    with pytest.raises(CudaGraphError) as exc_info:
        graph.reload(stream)
    primary = exc_info.value
    assert primary.api == "cudaGraphUpload"
    assert primary.code == 2
    cleanup = getattr(primary, "_keel_cleanup_errors", [])
    assert len(cleanup) == 1
    assert cleanup[0]["cuda_api"] == "cudaGraphExecDestroy"
    assert cleanup[0]["cuda_code"] == 700

    buf = io.StringIO()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        Mock(side_effect=RuntimeError("SECRET_MEM_ERROR_TOKEN")),
    )
    payload = emit_failure_diagnostic(
        primary,
        event="engine.cuda_graph_failed",
        rank=0,
        tp_size=4,
        ticket=99,
        active_ticket=98,
        graph_context={
            "mode": "SPEC_VERIFY",
            "bucket_rows": 1,
            "graph_family": "verify",
            "was_offloaded": True,
            "exec_resident": False,
            "captured_graphs": 12,
            "instantiated_graphs": 3,
            "vmm_tag_stats": {"decode_graph": {"resident": 8, "asleep": 0, "host": 0}},
        },
        stream=buf,
    )
    rendered = buf.getvalue()
    parsed = json.loads(rendered)
    assert parsed == payload
    assert parsed["cuda_api"] == "cudaGraphUpload"
    assert parsed["cuda_code"] == 2
    assert parsed["ticket"] == 99
    assert parsed["active_ticket"] == 98
    assert parsed["mode"] == "SPEC_VERIFY"
    assert parsed["bucket_rows"] == 1
    assert parsed["graph_family"] == "verify"
    assert parsed["was_offloaded"] is True
    assert parsed["exec_resident"] is False
    assert parsed["captured_graphs"] == 12
    assert parsed["instantiated_graphs"] == 3
    assert parsed["cleanup_errors"][0]["cuda_api"] == "cudaGraphExecDestroy"
    assert parsed["frames"]
    assert all(len(f) == 3 for f in parsed["frames"])
    assert "SECRET_MEM_ERROR_TOKEN" not in rendered

    # Arbitrary exception messages containing request data must never leak.
    secret_buf = io.StringIO()
    secret_exc = RuntimeError("prompt=TOP_SECRET_USER_TEXT tokens=[1,2,3]")
    emit_failure_diagnostic(secret_exc, ticket=7, active_ticket=7, stream=secret_buf)
    assert "TOP_SECRET_USER_TEXT" not in secret_buf.getvalue()


def test_lazy_reload_oom_evicts_cold_lru_and_retries_tp(backend, monkeypatch):
    """Pre-launch reload OOM evicts completed cold executables across TP."""
    from vllm.keel.runtime.vmm_offload import CudaGraphError, GraphReloadOomError

    api, _ = backend
    manager = api.manager
    manager.tp_cpu_group = object()
    trim_mock = Mock()
    monkeypatch.setattr(manager, "trim_graph_mem", trim_mock)
    fake_stream = SimpleNamespace(cuda_stream=99, synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: fake_stream)
    monkeypatch.setattr(manager, "tp_min", lambda v: v)

    def _make_graph(inst_side_effect=None):
        rt = Mock()
        rt.cudaGraphInstantiate.side_effect = inst_side_effect or (lambda *a: 0)
        rt.cudaGraphUpload.return_value = 0
        rt.cudaGraphExecDestroy.return_value = 0
        rt.cudaGraphDestroy.return_value = 0
        g = OffloadableCudaGraph(rt)
        g.graph_t = ctypes.c_void_p(100)
        return g, rt

    cold_done, rt_cold = _make_graph()
    cold_done.exec_t = ctypes.c_void_p(201)
    cold_done.tp_ready = manager._replay_epoch
    manager.touch_graph(cold_done)

    inflight, rt_inflight = _make_graph()
    inflight.exec_t = ctypes.c_void_p(202)
    inflight.tp_ready = manager._replay_epoch
    inflight._replay_recorded = True
    inflight._replay_event = SimpleNamespace(query=lambda: False)
    manager.touch_graph(inflight)

    protected, rt_prot = _make_graph()
    protected.exec_t = ctypes.c_void_p(203)
    protected.tp_ready = manager._replay_epoch
    manager.touch_graph(protected)

    attempts = {"n": 0}

    def _oom_then_ok(out_ptr, *_args):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 2
        return 0

    target, _ = _make_graph(inst_side_effect=_oom_then_ok)
    manager.ensure_replay_ready(target, protected_graphs=(protected,))
    assert not target.is_offloaded
    assert cold_done.is_offloaded and rt_cold.cudaGraphExecDestroy.call_count == 1
    assert not inflight.is_offloaded
    assert rt_inflight.cudaGraphExecDestroy.call_count == 0
    assert not protected.is_offloaded
    assert rt_prot.cudaGraphExecDestroy.call_count == 0
    assert manager.lru_eviction_count == 1
    assert trim_mock.call_count == 0

    # Persistent pre-launch OOM with nothing evictable raises GraphReloadOomError.
    target2, _ = _make_graph(inst_side_effect=lambda *a: 2)
    with pytest.raises(GraphReloadOomError):
        manager.ensure_replay_ready(target2, protected_graphs=(protected, target))
    assert target2.is_offloaded

    # Non-OOM CUDA error is always fatal and never triggers eviction or fallback.
    target_fatal, _ = _make_graph(inst_side_effect=lambda *a: 700)
    with pytest.raises(CudaGraphError) as fatal_info:
        manager.ensure_replay_ready(target_fatal)
    assert fatal_info.value.code == 700
    assert not isinstance(fatal_info.value, GraphReloadOomError)

    # Uncertain VMM state makes even code=2 fatal.
    manager._uncertain.add("decode_graph")
    target_uncertain, _ = _make_graph(inst_side_effect=lambda *a: 2)
    with pytest.raises(CudaGraphError):
        manager.ensure_replay_ready(target_uncertain)


def test_non_vmm_tp_agreement_and_warmup_cross_stream_sync(monkeypatch):
    """Non-VMM TP votes on capture, handles plain graphs, and drains warmup streams."""
    import contextlib

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.runtime.vmm_offload import CaptureCleanupError

    vmm = RoleVmmManager(enabled=False)
    vmm.tp_cpu_group = object()
    votes: list[int] = []

    def _peer_fails(val: int) -> int:
        votes.append(val)
        return 0 if val >= 0 else val

    monkeypatch.setattr(vmm, "tp_min", _peer_fails)

    # Plain torch.cuda.CUDAGraph (no is_offloaded / tp_ready) works cleanly.
    plain_graph = SimpleNamespace(replay=Mock())
    vmm.ensure_replay_ready(plain_graph)

    runner = CudaGraphBucketRunner(torch.device("cuda:0"), rank=0, tp_size=2, vmm=vmm)
    runner._graphs[(ExecMode.DECODE, 1, 0)] = plain_graph
    assert runner.ensure_graph_ready(ExecMode.DECODE, 1, 0) is True
    runner.replay(ExecMode.DECODE, 1, 0)
    assert plain_graph.replay.call_count == 1

    # Warmup failure drains capture + aux streams BEFORE before_iter snapshot restore
    # and does NOT mark the regime as warmed.
    events: list[str] = []

    class _FakeStream:
        def __init__(self, name: str):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name}.wait({other.name})")

        def synchronize(self):
            events.append(f"{self.name}.sync")

    cur_s = _FakeStream("cur")
    cap_s = _FakeStream("cap")
    aux_s = _FakeStream("aux")
    runner._capture_stream = cap_s
    runner.register_aux_streams([aux_s])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: cur_s)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda dev=None: events.append("dev.sync")
    )
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda s: contextlib.nullcontext(),
    )
    monkeypatch.setattr(vmm, "tp_min", lambda v: v)

    restore_calls = 0

    def _before():
        nonlocal restore_calls
        restore_calls += 1
        events.append("before_iter")

    def _fail_body():
        events.append("body")
        raise ValueError("warmup op failed")

    with runner.precapture_scope():
        ok = runner.try_capture_bucket(
            ExecMode.DECODE,
            1,
            _fail_body,
            warmup_iters=1,
            before_iter=_before,
            variant=(0, False),
        )
        assert ok is False
        assert not runner._precapture_warmed_regimes

    # Verify cap + aux wait & sync ran strictly between body failure and restore.
    body_idx = events.index("body")
    after_body = events[body_idx + 1 :]
    assert after_body.index("cur.wait(cap)") < after_body.index("before_iter")
    assert after_body.index("cur.wait(aux)") < after_body.index("before_iter")
    assert after_body.index("cap.sync") < after_body.index("before_iter")
    assert after_body.index("aux.sync") < after_body.index("before_iter")

    # Snapshot restore failure during warmup cleanup raises CaptureCleanupError.
    def _bad_restore():
        if events and events[-1] == "aux.sync":
            raise RuntimeError("snapshot restore corrupted")

    runner._failed_keys.clear()
    with runner.precapture_scope(), pytest.raises(CaptureCleanupError):
        runner.try_capture_bucket(
            ExecMode.DECODE,
            1,
            _fail_body,
            warmup_iters=1,
            before_iter=_bad_restore,
            variant=(0, False),
        )


def test_record_replay_event_failure_blocks_eviction_until_completed(
    backend, monkeypatch
):
    """Failed replay event recording marks completion unknown and forbids eviction."""
    api, _ = backend
    manager = api.manager

    rt = Mock()
    rt.cudaGraphInstantiate.return_value = 0
    rt.cudaGraphUpload.return_value = 0
    rt.cudaGraphExecDestroy.return_value = 0
    rt.cudaGraphDestroy.return_value = 0

    g = OffloadableCudaGraph(rt)
    g.graph_t = ctypes.c_void_p(100)
    g.exec_t = ctypes.c_void_p(200)
    manager.touch_graph(g, key=("decode_runner", 1, 1, 0))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "Event",
        Mock(side_effect=RuntimeError("event alloc oom")),
    )
    g.record_replay_event(SimpleNamespace(cuda_stream=1))
    assert g.is_replay_complete() is False

    evicted, err = manager._evict_cold_execs(exclude=set())
    assert err is None and evicted == 0
    assert not g.is_offloaded

    # A subsequent proven event completion restores evictability.
    done_ev = SimpleNamespace(record=Mock(), query=lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: done_ev)
    g.record_replay_event(SimpleNamespace(cuda_stream=1))
    assert g.is_replay_complete() is True
    evicted, err = manager._evict_cold_execs(exclude=set())
    assert err is None and evicted == 1
    assert g.is_offloaded


def test_tp_lru_divergent_candidate_order_refuses_unilateral_eviction(
    backend, monkeypatch
):
    """Multi-rank LRU refuses eviction if candidate order diverges across ranks."""
    import threading

    from vllm.keel.runtime.vmm_offload import GraphReloadOomError

    api, _ = backend
    fake_stream = SimpleNamespace(cuda_stream=77, synchronize=Mock())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: fake_stream)

    def _make_tp_pair():
        m0 = RoleVmmManager(backend=api)
        m1 = RoleVmmManager(backend=api)
        m0.tp_cpu_group = object()
        m1.tp_cpu_group = object()
        barrier = threading.Barrier(2)
        box = [0, 0]

        def _make_vote(rank: int):
            def _vote(val: int) -> int:
                box[rank] = int(val)
                barrier.wait(timeout=5.0)
                res = min(box[0], box[1])
                barrier.wait(timeout=5.0)
                return res

            return _vote

        m0.tp_min = _make_vote(0)  # type: ignore[method-assign]
        m1.tp_min = _make_vote(1)  # type: ignore[method-assign]
        return m0, m1

    def _new_graph(inst_fn=None):
        rt = Mock()
        rt.cudaGraphInstantiate.side_effect = inst_fn or (lambda *a: 0)
        rt.cudaGraphUpload.return_value = 0
        rt.cudaGraphExecDestroy.return_value = 0
        rt.cudaGraphDestroy.return_value = 0
        g = OffloadableCudaGraph(rt)
        g.graph_t = ctypes.c_void_p(100)
        return g, rt

    # 1. Divergent LRU order ([A, B] vs [B, A]) -> refuse unilateral eviction.
    m0, m1 = _make_tp_pair()
    a0, rt_a0 = _new_graph()
    b0, rt_b0 = _new_graph()
    a1, rt_a1 = _new_graph()
    b1, rt_b1 = _new_graph()
    for g in (a0, b0):
        g.exec_t = ctypes.c_void_p(300)
        g.tp_ready = m0._replay_epoch
    for g in (a1, b1):
        g.exec_t = ctypes.c_void_p(300)
        g.tp_ready = m1._replay_epoch
    m0.touch_graph(a0, key=("k", "A"))
    m0.touch_graph(b0, key=("k", "B"))
    m1.touch_graph(b1, key=("k", "B"))
    m1.touch_graph(a1, key=("k", "A"))

    t0, _ = _new_graph(inst_fn=lambda *a: 2)
    t1, _ = _new_graph(inst_fn=lambda *a: 0)
    results: list[BaseException | None] = [None, None]

    def _run(idx: int, mgr: RoleVmmManager, target: OffloadableCudaGraph):
        try:
            mgr.ensure_replay_ready(target)
        except BaseException as exc:
            results[idx] = exc

    th0 = threading.Thread(target=_run, args=(0, m0, t0))
    th1 = threading.Thread(target=_run, args=(1, m1, t1))
    th0.start()
    th1.start()
    th0.join(timeout=5.0)
    th1.join(timeout=5.0)
    assert isinstance(results[0], GraphReloadOomError)
    assert isinstance(results[1], GraphReloadOomError)
    assert not a0.is_offloaded and not b0.is_offloaded
    assert not a1.is_offloaded and not b1.is_offloaded
    assert rt_a0.cudaGraphExecDestroy.call_count == 0
    assert rt_b1.cudaGraphExecDestroy.call_count == 0

    # 2. Matching LRU order ([A, B] on both ranks) -> evict A together and succeed.
    m0, m1 = _make_tp_pair()
    a0, _ = _new_graph()
    a1, _ = _new_graph()
    a0.exec_t = ctypes.c_void_p(400)
    a0.tp_ready = m0._replay_epoch
    a1.exec_t = ctypes.c_void_p(400)
    a1.tp_ready = m1._replay_epoch
    m0.touch_graph(a0, key=("k", "A"))
    m1.touch_graph(a1, key=("k", "A"))

    tries = {"n": 0}

    def _oom_once(*_args):
        tries["n"] += 1
        return 2 if tries["n"] == 1 else 0

    t0, _ = _new_graph(inst_fn=_oom_once)
    t1, _ = _new_graph(inst_fn=lambda *a: 0)
    results = [None, None]
    th0 = threading.Thread(target=_run, args=(0, m0, t0))
    th1 = threading.Thread(target=_run, args=(1, m1, t1))
    th0.start()
    th1.start()
    th0.join(timeout=5.0)
    th1.join(timeout=5.0)
    assert results == [None, None]
    assert a0.is_offloaded and a1.is_offloaded
    assert not t0.is_offloaded and not t1.is_offloaded


def test_lru_weakref_and_runner_clear_release_discarded_graphs(backend):
    """clear() and weakref cleanup prevent stale graphs from pinning memory."""
    import gc

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.stage2_graph import Stage2PrefillCudaGraphRunner

    api, _ = backend
    manager = api.manager

    def _dummy_graph():
        rt = Mock()
        rt.cudaGraphExecDestroy.return_value = 0
        rt.cudaGraphDestroy.return_value = 0
        g = OffloadableCudaGraph(rt)
        g.graph_t = ctypes.c_void_p(11)
        g.exec_t = ctypes.c_void_p(22)
        return g

    runner = CudaGraphBucketRunner(torch.device("cpu"), vmm=manager)
    g_dec = _dummy_graph()
    runner._graphs[(ExecMode.DECODE, 1, 0)] = g_dec
    manager.touch_graph(g_dec, key=("decode_runner", 1, 1, 0))
    assert id(g_dec) in manager._lru_execs
    runner.clear()
    assert id(g_dec) not in manager._lru_execs

    stage2 = Stage2PrefillCudaGraphRunner(SimpleNamespace(workspace=None), vmm=manager)
    g_s2 = _dummy_graph()
    stage2._graphs[("k",)] = g_s2
    manager.touch_graph(g_s2, key=("stage2_runner", ("k",)))
    assert id(g_s2) in manager._lru_execs
    stage2.clear()
    assert id(g_s2) not in manager._lru_execs

    # Weakref drops orphaned graphs automatically when no runner holds them.
    g_orphan = _dummy_graph()
    orphan_id = id(g_orphan)
    manager.touch_graph(g_orphan, key=("orphan",))
    assert orphan_id in manager._lru_execs
    del g_orphan
    gc.collect()
    assert orphan_id not in manager._lru_execs


def test_verify_to_draft_overlap_oom_raises_sync_error_and_stage2_falls_back(
    backend, monkeypatch
):
    """Overlapped Draft OOM triggers sync retry; Stage-2 OOM falls back to None."""
    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.spec_mtp import (
        MtpDraftExecutor,
        _DraftRequiresVerifySyncError,
    )
    from vllm.keel.models.deepseek_v41.stage2_graph import Stage2PrefillCudaGraphRunner
    from vllm.keel.runtime.vmm_offload import CudaGraphError, GraphReloadOomError

    api, _ = backend
    manager = api.manager

    # 1. Verify->Draft overlap reload OOM raises _DraftRequiresVerifySyncError.
    runner = CudaGraphBucketRunner(torch.device("cuda:0"), vmm=manager)
    variant = (False, 4, True)
    rt = Mock()
    rt.cudaGraphInstantiate.return_value = 2
    rt.cudaGraphExecDestroy.return_value = 0
    rt.cudaGraphDestroy.return_value = 0
    draft_g = OffloadableCudaGraph(rt)
    draft_g.graph_t = ctypes.c_void_p(101)
    runner._graphs[(ExecMode.SPEC_DRAFT, 1, variant)] = draft_g
    runner._buckets_by_mode[ExecMode.SPEC_DRAFT] = [1]

    ex = object.__new__(MtpDraftExecutor)
    ex.cfg = SimpleNamespace(vocab_size=256)
    ex.workspace = SimpleNamespace(max_seqs=4, _mtp_dependent_pos=True)
    ex.draft_model = SimpleNamespace(
        device=torch.device("cuda:0"),
        w1=torch.zeros((4, 4)),
        w2=torch.zeros((256, 4)),
        markov_w1_weight=lambda: torch.zeros((4, 4)),
        markov_w2_weight_shard=lambda r, tp: torch.zeros((256, 4)),
        forward=Mock(side_effect=AssertionError("eager Draft must not run")),
    )
    ex.device = torch.device("cuda:0")
    ex.rank = 0
    ex.tp_size = 1
    ex.hx_handle = -1
    ex.greedy_plan_handle = -1
    ex.stochastic_plan_handle = -1
    ex.cuda_graph_runner = runner
    ex._has_draft_lm_head = True
    ex._can_trim_draft_l2 = False
    ex._native_filt_avail = False
    ex._in_graph_scatter = False
    ex._draft_controls = lambda *a, **k: (None, None)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(_DraftRequiresVerifySyncError, match="reload OOM"):
        ex.execute(
            member_slots=[0],
            member_positions=[10],
            anchor_tokens=[0],
            spec_widths=[4],
            temperatures=[0.0],
            require_gpu_verify_cg=True,
        )
    assert ex.draft_model.forward.call_count == 0

    # 2. Stage-2 / Prefill reload OOM returns False cleanly; non-OOM re-raises.
    stage2 = Stage2PrefillCudaGraphRunner(SimpleNamespace(workspace=None), vmm=manager)
    s2_oom = OffloadableCudaGraph(rt)
    s2_oom.graph_t = ctypes.c_void_p(202)
    stage2._graphs[("k_oom",)] = s2_oom
    assert stage2._ensure_ready(s2_oom, ("k_oom",), "prefill_cg", 128) is False

    rt_fatal = Mock()
    rt_fatal.cudaGraphInstantiate.return_value = 700
    rt_fatal.cudaGraphExecDestroy.return_value = 0
    rt_fatal.cudaGraphDestroy.return_value = 0
    s2_fatal = OffloadableCudaGraph(rt_fatal)
    s2_fatal.graph_t = ctypes.c_void_p(203)
    with pytest.raises(CudaGraphError) as fatal_exc:
        stage2._ensure_ready(s2_fatal, ("k_fatal",), "stage2_cg", 128)
    assert fatal_exc.value.code == 700
    assert not isinstance(fatal_exc.value, GraphReloadOomError)


def test_diagnostics_whitelist_and_tag_stats_failure_resilience(backend):
    """Non-CudaGraphError api/code is ignored; tag_stats errors never break fallback."""
    import io
    import json

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.runtime.diagnostics import (
        emit_failure_diagnostic,
        find_cuda_graph_error,
    )

    class _SpoofedError(RuntimeError):
        api = "SECRET_PROMPT_LEAK"
        code = 2

    spoof = _SpoofedError("SECRET_TEXT")
    assert find_cuda_graph_error(spoof) == (None, None)
    buf = io.StringIO()
    emit_failure_diagnostic(spoof, stream=buf)
    raw = buf.getvalue()
    parsed = json.loads(raw)
    assert parsed["cuda_api"] is None and parsed["cuda_code"] is None
    assert "SECRET_PROMPT_LEAK" not in raw and "SECRET_TEXT" not in raw

    # Broken vmm.tag_stats() inside _graph_diag_context must not break OOM fallback.
    api, _ = backend
    manager = api.manager
    manager.tag_stats = Mock(side_effect=RuntimeError("tag_stats broken"))
    runner = CudaGraphBucketRunner(torch.device("cpu"), vmm=manager)
    rt = Mock()
    rt.cudaGraphInstantiate.return_value = 2
    rt.cudaGraphExecDestroy.return_value = 0
    rt.cudaGraphDestroy.return_value = 0
    g = OffloadableCudaGraph(rt)
    g.graph_t = ctypes.c_void_p(303)
    runner._graphs[(ExecMode.DECODE, 1, 0)] = g
    assert runner.ensure_graph_ready(ExecMode.DECODE, 1, 0) is False


def test_aux_stream_registration_and_flat_tp_capture_phases(backend, monkeypatch):
    """Aux rollout stream registers on runner; capture prep failure is single phase."""
    from contextlib import contextmanager

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor

    api, _ = backend
    runner = CudaGraphBucketRunner(torch.device("cuda:0"), vmm=api.manager)

    # SpecVerifyExecutor.set_cuda_graph_runner registers _rollout_stream.
    fake_stream = object()
    vx = object.__new__(SpecVerifyExecutor)
    vx._rollout_stream = fake_stream
    vx.set_cuda_graph_runner(runner)
    assert fake_stream in runner._aux_streams

    # capture_bucket prep failure must run only "decode capture prep" (no nesting).
    phases: list[str] = []
    orig_tp_phase = api.manager.tp_phase

    @contextmanager
    def _track_phase(name: str):
        phases.append(name)
        with orig_tp_phase(name):
            yield

    runner._precapturing = True
    monkeypatch.setattr(api.manager, "tp_phase", _track_phase)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_a, **_k: SimpleNamespace(wait_stream=lambda *_x, **_y: None),
    )
    monkeypatch.setattr(
        torch.cuda, "Stream", Mock(side_effect=RuntimeError("stream failed"))
    )
    ok = runner.try_capture_bucket(
        ExecMode.DECODE, 1, lambda: None, variant=None, warmup_iters=1
    )
    assert ok is False
    assert phases == ["decode capture prep"]


def test_fast_precapture_skip_warmup_and_tp_cleanup_vote(backend, monkeypatch):
    """Fast-skip reset stays inside tp_phase; cleanup errors propagate to all ranks."""
    import threading
    from contextlib import contextmanager

    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.runtime.vmm_offload import CaptureCleanupError

    api, _ = backend

    # 1. Fast-precapture skip-warmup failure stays inside "decode warmup" tp_phase.
    runner = CudaGraphBucketRunner(torch.device("cuda:0"), vmm=api.manager)
    runner._precapturing = True
    phases: list[str] = []
    orig_tp_phase = api.manager.tp_phase

    @contextmanager
    def _track_phase(name: str):
        phases.append(name)
        with orig_tp_phase(name):
            yield

    fake_stream = SimpleNamespace(
        wait_stream=lambda *_a, **_k: None,
        synchronize=lambda: None,
    )
    runner._capture_stream = fake_stream
    warmup_keys = runner._precapture_warmup_keys(ExecMode.DECODE, 1, 0)
    runner._precapture_warmed_regimes.update(warmup_keys)

    monkeypatch.setattr(api.manager, "tp_phase", _track_phase)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: fake_stream)
    monkeypatch.setattr(
        torch.cuda, "stream", lambda _s: contextmanager(lambda: (yield))()
    )
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "1")

    calls = {"n": 0}
    fn_mock = Mock()

    def _fail_fast_skip_reset():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("fast skip before_iter failed")

    ok = runner.try_capture_bucket(
        ExecMode.DECODE,
        1,
        fn_mock,
        before_iter=_fail_fast_skip_reset,
        variant=0,
        warmup_iters=1,
    )
    assert ok is False
    assert fn_mock.call_count == 0
    assert phases == ["decode capture prep", "decode warmup"]

    # 2. If rank 0 fails cleanup (CaptureCleanupError) while rank 1 succeeds,
    #    the TP cleanup vote forces BOTH ranks to raise CaptureCleanupError.
    barrier = threading.Barrier(2)
    shared = [0, 0]

    def _make_tp_min(rank: int):
        def _tp_min(val: int) -> int:
            shared[rank] = int(val)
            barrier.wait()
            res = min(shared)
            barrier.wait()
            return res

        return _tp_min

    outcomes: list[BaseException | bool | None] = [None, None]

    def _run_rank(rank: int) -> None:
        m = RoleVmmManager(enabled=True)
        m.tp_min = _make_tp_min(rank)
        r = CudaGraphBucketRunner(torch.device("cpu"), vmm=m)
        r._precapturing = True
        if rank == 0:
            r.capture_bucket = Mock(
                side_effect=CaptureCleanupError("rank 0 destroy failed")
            )
        else:
            r.capture_bucket = Mock(side_effect=RuntimeError("capture op failed"))
        try:
            outcomes[rank] = r.try_capture_bucket(
                ExecMode.DECODE, 1, lambda: None, variant=0, warmup_iters=1
            )
        except BaseException as exc:
            outcomes[rank] = exc

    t0 = threading.Thread(target=_run_rank, args=(0,))
    t1 = threading.Thread(target=_run_rank, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=5.0)
    t1.join(timeout=5.0)
    assert isinstance(outcomes[0], CaptureCleanupError)
    assert isinstance(outcomes[1], CaptureCleanupError)

    # 3. Single-rank failure in "decode capture prep" aligns both ranks on prep
    #    and cleanup votes without entering "decode warmup" on the healthy rank.
    prep_barrier = threading.Barrier(2)
    prep_shared = [0, 0]
    prep_votes: list[list[int]] = [[], []]
    prep_outcomes: list[BaseException | bool | None] = [None, None]
    rank_local = threading.local()

    def _make_prep_tp_min(rank: int):
        def _tp_min(val: int) -> int:
            prep_votes[rank].append(int(val))
            prep_shared[rank] = int(val)
            prep_barrier.wait()
            res = min(prep_shared)
            prep_barrier.wait()
            return res

        return _tp_min

    def _cur_stream_fail_r0(_dev):
        if getattr(rank_local, "fail_prep", False):
            rank_local.fail_prep = False
            raise RuntimeError("rank 0 current_stream failed in prep")
        return fake_stream

    monkeypatch.setattr(torch.cuda, "current_stream", _cur_stream_fail_r0)

    def _run_prep_rank(rank: int) -> None:
        rank_local.fail_prep = rank == 0
        m = RoleVmmManager(enabled=True)
        m.tp_cpu_group = object()
        m.tp_min = _make_prep_tp_min(rank)
        r = CudaGraphBucketRunner(torch.device("cuda:0"), vmm=m)
        r._precapturing = True
        r._capture_stream = fake_stream
        try:
            prep_outcomes[rank] = r.try_capture_bucket(
                ExecMode.DECODE, 1, lambda: None, variant=0, warmup_iters=1
            )
        except BaseException as exc:
            prep_outcomes[rank] = exc

    prep_t0 = threading.Thread(target=_run_prep_rank, args=(0,))
    prep_t1 = threading.Thread(target=_run_prep_rank, args=(1,))
    prep_t0.start()
    prep_t1.start()
    prep_t0.join(timeout=5.0)
    prep_t1.join(timeout=5.0)
    assert prep_outcomes == [False, False]
    assert prep_votes == [[0, 1], [1, 1]]
