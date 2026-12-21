# SPDX-License-Identifier: Apache-2.0
"""Exercise constraint retirement over the coordinator's real SPSC rings."""

import json
import socket
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

from tests.keel.helpers.coordinator import Master, batch, member, session
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.coordinator import EngineCoordinator, SlaveConn
from vllm.keel.runtime.extensions import (
    CONSTRAINT_COMPILE,
    CONSTRAINT_PREPARE,
    descriptor,
)
from vllm.keel.runtime.tracing import _StepBubbleTracer


def _prefill(ticket):
    return c.StepSubmit(ticket, [], batch(member()))


class _SlowPrefill(DummyModelEngine):
    def __init__(self, pool, delay=0.150, wait_in="submit"):
        super().__init__()
        self.pool = pool
        self.delay = delay
        self.started = threading.Event()
        self.finished = threading.Event()
        self.wait_in = wait_in
        self.inflight = None

    def offer(self, session_id):
        offer = super().offer(session_id)
        offer["extensions"] = [
            *offer["extensions"],
            CONSTRAINT_COMPILE,
            CONSTRAINT_PREPARE,
        ]
        offer["limits"]["max_aux_tasks"] = 8
        if self.wait_in == "poll":
            offer["extensions"].append(
                descriptor("vendor.keel.prefill_depth2", "step", 0, "v1")
            )
        return offer

    def constraint(self, ticket, kind="compile"):
        schema = self.registry.ids["aux", f"std.constraint_{kind}"]
        key = c.ArtifactKey(ticket.to_bytes(16), bytes(32), bytes(16), bytes(16))
        meta = struct.pack("<IIQ", 1, 1, 0) if kind == "prepare" else bytes(8)
        return c.AuxSubmit(ticket, schema, 0, [], [], [key], [], meta)

    def submit_aux_async(self, cmd):
        def compile_constraint():
            assert self.started.wait(2)
            time.sleep(0.005)
            item = c.AuxItemResult(
                cmd.artifact_keys[0].artifact_id, p.AuxItemStatus.OK, 0, 0, 0
            )
            return c.AuxDone(cmd.ticket, True, [item])

        return self.pool.submit(compile_constraint)

    def submit_pipelined_steps_raw(self, raw, *, tracer=None):
        self.inflight = list(raw)
        return self.drain_pipelined_step_raw() if self.wait_in == "submit" else []

    def has_pending_step(self):
        return self.inflight is not None

    def poll_pipelined_step_raw(self, *, tracer=None):
        return self.drain_pipelined_step_raw()

    def drain_pipelined_step_raw(self, *, tracer=None):
        if not self.inflight:
            return []
        raw, self.inflight = self.inflight, None
        self.start_time = time.monotonic()
        self.started.set()
        time.sleep(self.delay)
        self.finished.set()
        return [
            c.encode_step_done(c.StepDone(c.decode_step_submit(r).ticket)) for r in raw
        ]


@pytest.mark.parametrize(
    "arrival,wait_in",
    [
        ("before", "submit"),
        ("batched", "submit"),
        ("during", "submit"),
        ("during", "drain"),
        ("during", "poll"),
    ],
)
def test_constraint_reply_precedes_prefill_retirement(arrival, wait_in):
    with ThreadPoolExecutor(1) as pool:
        engine = _SlowPrefill(pool, wait_in=wait_in)
        with session(engine) as master:
            master.select()
            master.bind()
            master.activate()
            step = _prefill(2)
            aux = engine.constraint(1 if arrival == "before" else 3)
            if arrival == "before":
                master.submit(aux, step)
            elif arrival == "batched":
                master.submit(step, aux)
            else:
                master.submit(step)
            assert engine.started.wait(2)
            start = engine.start_time
            if arrival == "during":
                start = time.monotonic()
                master.submit(aux)
            replies = [master.pop()]
            elapsed = time.monotonic() - start
            assert elapsed < 0.030, (elapsed, replies)
            assert not engine.finished.is_set()
            replies.append(master.pop())
            assert [(type(r), r.ticket) for r in replies] == [
                (c.AuxDone, aux.ticket),
                (c.StepDone, 2),
            ]
            master.call("shutdown", "shutdown_ack", drain=True)


def test_constraint_and_step_replies_survive_ring_wrap():
    with ThreadPoolExecutor(4) as pool:
        engine = _SlowPrefill(pool, delay=0.005)
        with session(engine) as master:
            master.select(size=131072, evt_size=4096)
            master.bind()
            master.activate()
            commands = []
            for ticket in range(1, 385, 3):
                commands.extend(
                    [
                        _prefill(ticket),
                        engine.constraint(ticket + 1),
                        engine.constraint(ticket + 2, "prepare"),
                    ]
                )
            master.submit(*commands)
            assert engine.started.wait(2)
            replies = [master.pop() for _ in commands]
            master.call("shutdown", "shutdown_ack", drain=True)
            assert [r.ticket for r in replies if isinstance(r, c.StepDone)] == list(
                range(1, 385, 3)
            )
            assert sorted(r.ticket for r in replies) == list(range(1, 385))
            for r in replies:
                if isinstance(r, c.AuxDone):
                    assert r.readers_released
                    assert r.items == [
                        c.AuxItemResult(
                            r.ticket.to_bytes(16), p.AuxItemStatus.OK, 0, 0, 0
                        )
                    ]


def test_full_ring_preserves_cancelled_and_completed_replies():
    work = Future()
    accepted = threading.Event()
    writer = c.ExtWriter()
    writer.push(1, False, bytes(2100))
    ext = writer.to_bytes()

    class Controlled(_SlowPrefill):
        def submit_aux_async(self, cmd):
            if cmd.ticket == 2:
                return work
            result = Future()
            result.set_result(c.AuxDone(3, True, ext=ext))
            accepted.set()
            return result

    engine = Controlled(None)
    with session(engine) as master:
        master.select(evt_size=4096)
        master.bind()
        master.activate()
        master.submit(_prefill(1))
        assert engine.started.wait(2)
        master.submit(
            engine.constraint(2),
            c.AuxCancel(2, p.CancelReason.DRAIN),
            engine.constraint(3, "prepare"),
        )
        assert accepted.wait(2)
        item = c.AuxItemResult(bytes(16), p.AuxItemStatus.OK, 0, 0, 0)
        work.set_result(c.AuxDone(2, True, [item], ext))
        # The two receipts cannot fit together. Hold the head until GPU retirement.
        assert engine.finished.wait(2)
        first, second, step = master.pop(), master.pop(), master.pop()
        assert first == c.AuxDone(3, True, ext=ext)
        assert (
            second.ticket == 2 and second.items[0].status == p.AuxItemStatus.CANCELLED
        )
        assert step == c.StepDone(1)
        master.call("shutdown", "shutdown_ack", drain=True)


def test_duplicate_ticket_fails_session_before_late_callback():
    cancelled = threading.Event()

    class Detached(Future):
        def cancel_aux(self):
            cancelled.set()
            return c.AuxDone(2, True)

    work = Detached()

    class Controlled(_SlowPrefill):
        def submit_aux_async(self, cmd):
            return work

    engine = Controlled(None)
    engine.load_weights()
    client, server = socket.socketpair()
    master = Master(client)
    coordinator = EngineCoordinator(engine, SlaveConn(server))
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(coordinator.serve_forever)
        try:
            master.select()
            master.bind()
            master.activate()
            master.submit(_prefill(1), engine.constraint(2), engine.constraint(2))
            with pytest.raises(ValueError, match="duplicate ticket"):
                task.result(3)
            assert coordinator.stopped
            assert cancelled.is_set()
            assert not coordinator._async_aux and coordinator._prefill_pool is None
            work.set_result(c.AuxDone(2, True))
            assert not master.rx.has_data()
        finally:
            master.close()


def test_declined_local_constraint_retires_once_on_the_engine_thread():
    calls = []

    class Ordered(_SlowPrefill):
        def submit_aux_async(self, cmd):
            return None

        def run_aux(self, cmd, cancelled=False):
            calls.append((cmd.ticket, cmd.flags, self.finished.is_set()))
            return c.AuxDone(cmd.ticket, True)

    engine = Ordered(None)
    engine.load_weights()
    client, server = socket.socketpair()
    master = Master(client)
    coordinator = EngineCoordinator(engine, SlaveConn(server))
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(coordinator.serve_forever)
        try:
            master.select()
            master.bind()
            master.activate()
            master.submit(_prefill(1), engine.constraint(2))
            assert engine.finished.wait(2)
            master.call("shutdown", "shutdown_ack", drain=True)
            assert [master.pop().ticket, master.pop().ticket] == [1, 2]
            assert calls == [(2, 0, True)]
        finally:
            master.close()
            task.result(3)


@pytest.mark.parametrize("decode_slot", [1, 2])
def test_prepare_respects_decode_cursor_retiring_inside_prefill(decode_slot):
    order = []
    decode_ready = threading.Event()
    prepare_started = threading.Event()

    class Pipeline(_SlowPrefill):
        def poll_pipelined_step_raw(self, *, tracer=None):
            return []

        def submit_pipelined_steps_raw(self, raw, *, tracer=None):
            if not decode_ready.is_set():
                self.inflight = list(raw)
                decode_ready.set()
                return []
            if self.inflight:
                prepare_started.wait(0.2 if decode_slot == 1 else 2)
            done = self.drain_pipelined_step_raw()
            return done + [c.encode_step_done(c.StepDone(2))]

        def drain_pipelined_step_raw(self, *, tracer=None):
            if self.inflight is None:
                return []
            order.append("retire")
            self.inflight = None
            return [c.encode_step_done(c.StepDone(1))]

        def submit_aux_async(self, cmd):
            order.append("prepare")
            prepare_started.set()
            fut = Future()
            fut.set_result(c.AuxDone(cmd.ticket, True))
            return fut

    engine = Pipeline(None, wait_in="poll")
    with session(engine) as master:
        master.select()
        master.bind()
        master.activate()
        decode = member(p.StepAction.DECODE, ref=c.SlotRef(decode_slot, 1))
        master.submit(c.StepSubmit(1, [], batch(decode, p.ExecMode.DECODE)))
        assert decode_ready.wait(2)
        master.submit(_prefill(2), engine.constraint(3, "prepare"))
        assert sorted(master.pop().ticket for _ in range(3)) == [1, 2, 3]
        master.call("shutdown", "shutdown_ack", drain=True)
    expected = ["retire", "prepare"] if decode_slot == 1 else ["prepare", "retire"]
    assert order == expected


def test_local_constraint_submission_overlaps_engine_thread():
    published = []

    class SharedOwner(_SlowPrefill):
        def submit_pipelined_steps_raw(self, raw, *, tracer=None):
            self.owner_thread = threading.get_ident()
            return super().submit_pipelined_steps_raw(raw, tracer=tracer)

        def local_constraint_submit(self, cmd):
            assert threading.get_ident() != self.owner_thread
            assert not self.finished.is_set()
            published.append(cmd.metadata)
            return super().submit_aux_async(cmd)

    with ThreadPoolExecutor(1) as pool:
        engine = SharedOwner(pool)
        with session(engine) as master:
            master.select()
            master.bind()
            master.activate()
            master.submit(_prefill(1))
            assert engine.started.wait(2)
            cmd = engine.constraint(2)
            master.submit(cmd)
            assert master.pop().ticket == 2
            assert not engine.finished.is_set()
            assert master.pop().ticket == 1
            master.call("shutdown", "shutdown_ack", drain=True)
            assert published == [cmd.metadata]


def test_prefill_gpu_boundaries_exclude_delayed_retirement(tmp_path, monkeypatch):
    tick = 0

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            self.tick = tick

        def query(self):
            return True

        def elapsed_time(self, other):
            return (other.tick - self.tick) / 1000

    def forward():
        nonlocal tick
        tick += 100

    class Graph:
        def replay(self):
            nonlocal tick
            tick += 15

    def partial_graph():
        nonlocal tick
        tick += 10
        third.replay(Graph())
        tick += 25

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", object)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    tracer = _StepBubbleTracer(str(tmp_path), flush_watermark=1)
    try:
        first = tracer.begin_step(batch=_prefill(1))
        tick += 25
        first.launch(forward)
        tick += 55
        second = tracer.begin_step(
            batch=c.StepSubmit(2, [], batch(member(), p.ExecMode.CHUNKED_PREFILL))
        )
        second.launch(forward)
        tick += 200
        tracer.end_step(first)
        tracer.end_step(second)
        third = tracer.begin_step(
            batch=c.StepSubmit(3, [], batch(member(), p.ExecMode.MIXED))
        )
        third.launch(partial_graph)
        tracer.end_step(third)
        tick += 30
        fourth = tracer.begin_step(
            batch=c.StepSubmit(
                4, [], batch(member(p.StepAction.DECODE), p.ExecMode.DECODE)
            )
        )
        fourth.launch(fourth.replay, Graph())
        tracer.end_step(fourth)
    finally:
        tracer.close()
    rows = [json.loads(s) for s in Path(tracer.trace_path).read_text().splitlines()]
    assert [r["gpu_us"] for r in rows] == [100, 100, 50, 15]
    assert [r["gpu_bubble_us"] for r in rows] == [None, 55, 200, 30]
    assert [r["gpu_replay_us"] for r in rows] == [0, 0, 15, 15]
