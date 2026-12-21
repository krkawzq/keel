# SPDX-License-Identifier: Apache-2.0
"""C codec, ring and TP streaming under backpressure and slot conflicts."""

import json
import os
import socket
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from tests.keel.helpers.coordinator import (
    NONCE,
    REF,
    SPEC,
    acquire,
    batch,
    member,
    plan,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import (
    TAG_STEP_SUBMIT,
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    default_ipc_spin_us,
    get_fast_ipc,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.tp_worker import (
    _TP_REQ_BATCH,
    TpEngineProxy,
    _TpSwmrChannel,
    recv_json,
    resolve_bubble_trace_dir,
)


@pytest.mark.parametrize("header", [None, {"binary_len": "1"}])
def test_invalid_tp_header_closes_received_fds(header):
    tx, rx = socket.socketpair()
    with tx, rx, open("/dev/null", "rb") as source:
        before = set(os.listdir("/proc/self/fd"))
        p.send_frame(tx, p.CTRL_KIND_REPLY, 1, header, [source.fileno()])
        with pytest.raises(ValueError):
            recv_json(rx, p.CTRL_KIND_REPLY, 1)
        assert set(os.listdir("/proc/self/fd")) == before


def completed(ticket):
    return c.StepDone(
        ticket,
        results=[
            c.StepMemberResult(
                REF,
                1,
                0,
                p.FinishReason.STOP,
                p.MemberStatus.OK,
                0,
                [65537],
                [c.ScoreEntry(-1.0, [(65537, -1.0)])],
            )
        ],
    )


def test_c_decode_completion_parity_and_validation():
    done = completed(2**63 + 1)
    raw = c.encode_step_done(done, use_fast=False)
    assert c.encode_step_done(done, use_fast=True) == raw
    for fast in (True, False):
        assert c.decode_step_done(raw, use_fast=fast) == done
        with pytest.raises(ValueError):
            c.decode_step_done(raw[:-1], use_fast=fast)


def test_c_decode_submit_high_ids_and_prefill_8192_parity():
    m = member(length=8192)
    submit = c.StepSubmit(
        111,
        [acquire(spec=replace(SPEC, prompt_len=8192))],
        batch(m, tokens=list(range(65536, 65536 + 8192))),
    )
    raw = c.encode_step_submit(submit, use_fast=False)
    assert c.encode_step_submit(submit, use_fast=True) == raw
    assert c.decode_step_submit(raw, use_fast=True) == submit


def test_shm_ring_zero_copy_push_completion_and_pop_many_wraparound():
    shared, fd = SharedRings.create(4096, 4096)
    peer = SharedRings.attach(fd, 4096, 4096, close_fd=True)
    sig = EventFd.create()
    try:
        tx = RingWriter(shared, False, sig)
        rx = RingReader(peer, False, sig)
        sent = got = 0
        while got < 1024:
            while sent < 1024 and tx.try_push_step_done(completed(sent + 1)):
                sent += 1
            records = rx.try_pop_many_raw(16)
            assert records
            for tag, flags, data in records:
                got += 1
                assert not flags and tag == 2
                assert data == c.encode_step_done(completed(got), use_fast=False)
    finally:
        sig.close()
        peer.close()
        shared.close()


def test_shm_ring_try_pop_raw_spin_wakes_without_epoll() -> None:
    rings_m, memfd = SharedRings.create(16384, 16384)
    rings_s = SharedRings.attach(memfd, 16384, 16384, close_fd=True)
    sig = EventFd.create()
    try:
        writer = RingWriter(rings_m, commands=True, signal=sig)
        reader = RingReader(rings_s, commands=True, signal=sig)

        def _delayed_push() -> None:
            time.sleep(0.002)
            assert writer.try_push(TAG_STEP_SUBMIT, 0, b"hello-spin")

        t = threading.Thread(target=_delayed_push, daemon=True)
        t.start()
        rec = reader.try_pop_raw_spin(spin_us=50_000, arm_wait=True)
        t.join(timeout=5.0)
        assert rec is not None
        tag, _flags, data = rec
        assert tag == TAG_STEP_SUBMIT
        assert data[:10] == b"hello-spin"
    finally:
        sig.close()
        rings_m.close()
        rings_s.close()


def test_default_ipc_spin_us_env_precedence() -> None:
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("KEEL_IPC_SPIN_US", None)
        os.environ.pop("KEEL_COORDINATOR_SPIN_US", None)
        assert default_ipc_spin_us("KEEL_COORDINATOR_SPIN_US", default=150) == 150

    with mock.patch.dict(os.environ, {"KEEL_IPC_SPIN_US": "90"}, clear=False):
        os.environ.pop("KEEL_COORDINATOR_SPIN_US", None)
        assert default_ipc_spin_us("KEEL_COORDINATOR_SPIN_US", default=150) == 90

    with mock.patch.dict(
        os.environ,
        {"KEEL_IPC_SPIN_US": "90", "KEEL_COORDINATOR_SPIN_US": "45"},
        clear=False,
    ):
        assert default_ipc_spin_us("KEEL_COORDINATOR_SPIN_US", default=150) == 45

    with mock.patch.dict(os.environ, {"KEEL_IPC_SPIN_US": "0"}, clear=False):
        os.environ.pop("KEEL_COORDINATOR_SPIN_US", None)
        assert default_ipc_spin_us("KEEL_COORDINATOR_SPIN_US", default=150) == 0


# ---------------------------------------------------------------------------
def test_coordinator_depth2_async_overlap_and_conflict_drain():
    events = []

    class Trace(DummyModelEngine):
        def execute_members(self, *args):
            slot = args[2][0][2].slot
            events.append(("start", slot))

            def finish():
                events.append(("finish", slot))
                yield from super(Trace, self).execute_members(*args)

            return finish()

    e = Trace.from_kwargs(state_only=True)
    e.select(plan(e.offer(NONCE)))
    other = c.SlotRef(1, 2)
    items = [
        c.StepSubmit(1, [acquire()], batch(member())),
        c.StepSubmit(2, [acquire(other)], batch(member(ref=other))),
        c.StepSubmit(3, [c.ReleaseOp(other)]),
    ]
    done = [
        c.decode_step_done(x)
        for x in e.run_batches_raw_pipelined(list(map(c.encode_step_submit, items)))
    ]
    assert [x.ticket for x in done] == [1, 2, 3]
    assert events == [("start", 0), ("start", 1), ("finish", 0), ("finish", 1)]
    assert e.slots.active_slots() == [0]


@pytest.mark.parametrize("fold", [True, False])
def test_tp2_depth2_pipelined_and_swmr_large_batch(fold):
    e = TpEngineProxy(
        "dummy",
        2,
        dict(state_only=True, max_batch_tokens=16384, max_context=16384),
        in_process_rank0=fold,
        use_shm=True,
        rpc_timeout_s=15,
    )
    try:
        e.load_weights()
        assert e.swmr_enabled
        e.select(plan(e.offer(NONCE)))
        e.prepare_ranks(p.PreparePurpose.FRESH)
        m = member(length=8192)
        data = [
            c.encode_step_submit(
                c.StepSubmit(
                    1, [acquire(spec=replace(SPEC, prompt_len=8192))], batch(m)
                )
            ),
            c.encode_step_submit(c.StepSubmit(2, [c.ReleaseOp(REF)])),
        ]
        a, b = map(c.decode_step_done, e.run_batches_raw_pipelined(data))
        assert (
            a.results[0].committed_pos == 8192
            and b.op_statuses[0].status == p.OpStatusKind.OK
        )
    finally:
        e.shutdown()


def test_tp_shm_decode_req_and_publish_completion_direct():
    fast = get_fast_ipc()
    swmr, fd = _TpSwmrChannel.create(2, 65536, 65536)
    os.close(fd)
    try:
        sub = c.StepSubmit(55, [acquire()], batch(member()))
        raw = c.encode_step_submit(sub, use_fast=True)
        fast.tp_shm_publish_req(swmr.base_addr, 1, _TP_REQ_BATCH, 3, raw)
        assert fast.tp_shm_decode_req(swmr.base_addr, len(raw)) == sub
        other = c.StepSubmit(56, [acquire()], batch(member()))
        second = c.encode_step_submit(other, use_fast=True)
        fast.tp_shm_publish_req(swmr.base_addr, 2, _TP_REQ_BATCH, 3, second)
        assert fast.tp_shm_decode_req(swmr.base_addr, len(raw), 1) == sub
        assert fast.tp_shm_decode_req(swmr.base_addr, len(second)) == other
        with pytest.raises(ValueError, match="length mismatch"):
            fast.tp_shm_decode_req(swmr.base_addr, len(second) - 1, 2)
        with pytest.raises(ValueError, match="sequence"):
            fast.tp_shm_decode_req(swmr.base_addr, len(raw), 3)
        fast.tp_shm_publish_done(
            swmr.base_addr, 0, 1, 1, c.encode_step_done(completed(55))
        )
        fast.tp_shm_publish_done(swmr.base_addr, 1, 1, 0, b"")
        mode, result = fast.tp_shm_wait_all_done(
            swmr.base_addr, 2, 1, 100, 100000, True, 0
        )
        assert mode == 0 and c.decode_step_done(result) == completed(55)
    finally:
        swmr.close()


def test_step_bubble_telemetry_disabled_and_enabled(tmp_path, monkeypatch):
    monkeypatch.delenv("KEEL_STEP_BUBBLE_STATS", raising=False)
    monkeypatch.delenv("KEEL_STEP_BUBBLE_TRACE_DIR", raising=False)
    assert resolve_bubble_trace_dir() is None
    monkeypatch.setenv("KEEL_STEP_BUBBLE_TRACE_DIR", str(tmp_path))
    e = TpEngineProxy("dummy", engine_kwargs=dict(state_only=True))
    try:
        e.select(plan(e.offer(NONCE)))
        e.run_batches_raw_pipelined(
            [
                c.encode_step_submit(c.StepSubmit(1, [acquire()], batch(member()))),
                c.encode_step_submit(c.StepSubmit(2, [c.ReleaseOp(REF)])),
            ]
        )
        trace = Path(e.bubble_tracer.trace_path)
        summary = Path(e.bubble_tracer.summary_path)
    finally:
        e.shutdown()
    rows = [json.loads(x) for x in trace.read_text().splitlines()]
    assert [r["mode"] for r in rows] == ["PREFILL", "OPS_ONLY"]
    assert all(r["pipelined"] and r["gap_us"] >= 0 and r["host_us"] >= 0 for r in rows)
    assert json.loads(summary.read_text())["total_steps"] == 2


def test_bubble_trace_defers_replay_timing_until_cuda_ready(tmp_path, monkeypatch):
    import torch

    from vllm.keel.runtime.tp_worker import _StepBubbleTracer, current_step_trace

    ready = False

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            pass

        def query(self):
            return ready

        def elapsed_time(self, other):
            assert ready
            return 0.125

    class Graph:
        def replay(self):
            assert current_step_trace.get() is token

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    tracer = _StepBubbleTracer(str(tmp_path))
    try:
        token = tracer.begin_step(batch=c.StepSubmit(1, [], batch(member())))
        token.launch(token.replay, Graph())
        assert current_step_trace.get() is None
        tracer.end_step(token)
        assert tracer.flush() == 0
        ready = True
        assert tracer.flush() == 1
    finally:
        tracer.close()
    row = json.loads(Path(tracer.trace_path).read_text())
    assert row["gpu_replay_us"] == 125 and row["replay_count"] == 1
    assert row["cpu_submit_us"] > 0


def test_disable_fast_ipc_python_fallback_parity(monkeypatch):
    done = completed(1)
    raw = c.encode_step_done(done, use_fast=True)
    monkeypatch.setenv("KEEL_DISABLE_FAST_IPC", "1")
    assert get_fast_ipc() is None
    assert c.decode_step_done(raw, use_fast=False) == done
    assert c.encode_step_done(done, use_fast=False) == raw


@pytest.mark.parametrize("fail", [True, False])
def test_shared_batch_views_retire_before_channel_shutdown(fail):
    from vllm.keel.runtime.tp_worker import _batch_bytes, _run_shared_batches

    data = _batch_bytes([b"a", b"bc"])
    channel, fd = _TpSwmrChannel.create(2, 65536, 65536)
    retained = []

    def consume(batches):
        retained.extend(batches)
        assert list(map(bytes, batches)) == [b"a", b"bc"]
        if fail:
            raise ValueError("batch rejected")

    try:
        with channel.req_bytes_view(len(data)) as view:
            view[:] = data
        if fail:
            with pytest.raises(ValueError, match="batch rejected"):
                _run_shared_batches(channel, len(data), consume)
        else:
            _run_shared_batches(channel, len(data), consume)
    finally:
        channel.close()
        os.close(fd)
