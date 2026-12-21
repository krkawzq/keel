# SPDX-License-Identifier: Apache-2.0
import asyncio
import os
import socket
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from keel_engine import EngineCoordinator, SlaveConn
from keel_engine.adapters import SglangRequestAdapter
from keel_engine.ipc import codec as c
from keel_engine.ipc import protocol as p
from keel_engine.ipc.shm_ring import EventFd, RingReader, RingWriter, SharedRings
from keel_engine.runtime.engine_base import binding_digest, validate_plan


def plan_for(offer):
    plan = {
        key: offer[key]
        for key in ("identity", "limits", "roles", "extensions", "generation", "aux")
    }
    for k in ("execution", "cache", "backing", "movement"):
        plan[k] = offer[k + "_options"][0]
    plan["resources"] = dict(
        requires_kv_preservation=False,
        reserved_private_peak_bytes=0,
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
    )
    validate_plan(plan, offer)
    return plan


def start(
    sid=1, *, tenant="a", length=3, stop=(), eos=(), credits=10, budget=1000, ext=b""
):
    spec = c.GenerationSpec(2, 42, length, 0.5, 0.9, 5, list(eos), list(stop), ext)
    return c.RequestStart(
        sid,
        c.AttemptId(sid, 1, 1, 1, 1),
        p.ExecutionRole.GENERATE,
        "",
        tenant,
        [1, 2],
        None,
        [],
        spec,
        None,
        None,
        0,
        budget,
        credits,
        4096,
    )


def chunk(ids, reason=None, **meta):
    return dict(
        output_ids=ids, meta_info=dict(finish_reason=reason, cached_tokens=1) | meta
    )


class Manager:
    def __init__(self, *chunks):
        self.chunks = chunks
        self.requests = []
        self.aborted = []
        self.closed = 0
        self.released = 0

    async def generate_request(self, obj, request):
        assert request is None
        self.requests.append(obj)
        try:
            for data in self.chunks:
                if isinstance(data, Exception):
                    raise data
                yield data
        finally:
            self.released += 1

    def abort_request(self, rid):
        self.aborted.append(rid)

    def shutdown(self):
        self.closed += 1


def request_cls(**kwargs):
    return SimpleNamespace(**kwargs)


def make_engine(*chunks, manager=None, **kwargs):
    manager = manager or Manager(*chunks)
    engine = SglangRequestAdapter(
        SimpleNamespace(tokenizer_manager=manager, shutdown=manager.shutdown),
        cache_scope="cache",
        model_id="test",
        vocab_size=100,
        max_context=256,
        owns_engine=True,
        request_cls=kwargs.pop("request_cls", request_cls),
        **kwargs,
    )
    engine.select(plan_for(engine.offer([2] * 16)))
    return engine


async def receive(engine):
    msg = await asyncio.wait_for(engine.events.get(), 1)
    return c.decode_ring_message(*c.encode_ring_message(msg))


async def run(engine, cmd):
    engine.dispatch(c.decode_ring_message(*c.encode_ring_message(cmd)))
    assert (await receive(engine)).accepted
    events = []
    while True:
        event = await receive(engine)
        if isinstance(event, c.RequestEnd):
            assert event.final_count == len(events) == event.next_sequence
            return events, event
        assert event.sequence == event.first_index == len(events)
        events.append(event)


@pytest.mark.parametrize(
    "stop,eos,outcome",
    [
        ([4], [], p.RequestOutcome.STOP),
        ([], [4], p.RequestOutcome.EOS),
        ([], [], p.RequestOutcome.LENGTH),
    ],
)
def test_delta_and_terminal_tokens(stop, eos, outcome):
    engine = make_engine(chunk([3]), chunk([4, 5], {"type": "length"}))
    events, end = asyncio.run(run(engine, start(stop=stop, eos=eos)))
    assert end.outcome == outcome
    assert [x.tokens for x in events] == (
        [[3], [4], [5]] if not (stop or eos) else [[3], [4]]
    )
    assert end.usage.cached_tokens == 1
    assert bool(engine.manager.aborted) == bool(stop or eos)
    assert engine.manager.released == 1


def test_sampling_scores_and_tenants():
    engine = make_engine(
        chunk(
            [4],
            "stop",
            output_token_logprobs=[(-0.3, 4, None)],
            output_top_logprobs=[[(-2.0, 6, None), (-0.3, 4, None)]],
        )
    )
    ext = c.ExtWriter()
    for name, raw in [
        ("scores", struct.pack("<HBBI", 2, 1, 0, 0)),
        ("min_p", c.encode_std_min_p(0.125)),
        ("penalties", c.encode_std_penalties(1.25, 0.5, -0.25, 0)),
        ("token_filter", struct.pack("<IIIIIf", 1, 1, 7, 0, 8, 1.25)),
    ]:
        ext.push(engine.registry.ids["generation", "std." + name], True, raw)

    async def check():
        for i, tenant in enumerate(("a", "b", "a"), 1):
            events, end = await run(
                engine, start(i, tenant=tenant, stop=[4], eos=[5], ext=ext.to_bytes())
            )
            assert end.outcome == p.RequestOutcome.STOP
            assert events[0].scores[0].chosen_logprob == pytest.approx(-0.3)
            assert [x[0] for x in events[0].scores[0].top_scores] == [4, 6]

    asyncio.run(check())
    a, b, c_req = engine.manager.requests
    assert a.extra_key == c_req.extra_key != b.extra_key
    assert (
        a.stream
        and a.return_logprob
        and a.top_logprobs_num == 2
        and a.input_ids == [1, 2]
    )
    assert a.sampling_params == dict(
        temperature=0.5,
        top_p=pytest.approx(0.9),
        top_k=5,
        min_p=0.125,
        sampling_seed=42,
        frequency_penalty=-0.25,
        repetition_penalty=1.25,
        presence_penalty=0.5,
        ignore_eos=True,
        no_stop_trim=True,
        max_new_tokens=3,
        stop_token_ids=[5, 4],
        logit_bias={"7": -float("inf"), "8": 1.25},
    )


def test_old_manager_and_cumulative_output():
    class Legacy(Manager):
        async def generate_request(self, obj):
            self.requests.append(obj)
            yield chunk([3])
            yield chunk([3, 4, 5], "length")

    def legacy(
        input_ids,
        sampling_params,
        rid,
        stream,
        return_logprob,
        top_logprobs_num,
        cache_salt,
    ):
        return SimpleNamespace(cache_salt=cache_salt)

    engine = make_engine(manager=Legacy(), incremental=False, request_cls=legacy)
    events, end = asyncio.run(run(engine, start()))
    assert end.outcome == p.RequestOutcome.LENGTH
    assert [x.tokens for x in events] == [[3], [4], [5]]
    assert engine.manager.requests[0].cache_salt == "5:cache:a"
    with pytest.raises(ValueError, match="tenant"):
        make_engine(request_cls=lambda rid: None)


def test_credit_and_abort():
    async def check():
        engine = make_engine(chunk([3]), chunk([4]), chunk([5], "length"), max_active=1)
        engine.dispatch(start(credits=1))
        assert (await receive(engine)).accepted
        assert (await receive(engine)).tokens == [3]
        st = engine.streams[1]
        assert engine.pressure().active_requests == 1
        assert not engine.dispatch(start(2)).accepted
        engine.dispatch(c.Credit(1, 1, 8192))
        await asyncio.sleep(0)
        assert engine.events.empty()
        engine.dispatch(c.Credit(1, 2, 8192))
        assert (await receive(engine)).tokens == [4]
        engine.dispatch(c.RequestCancel(1, p.CancelReason.DRAIN))
        end = await receive(engine)
        assert end.outcome == p.RequestOutcome.CANCELLED and end.final_count == 2
        assert engine.manager.aborted == [st.native_id] and engine.manager.released == 1
        engine.dispatch(c.RequestCancel(1, p.CancelReason.DRAIN))
        assert not engine.streams
        assert engine.health()[0]
        engine.shutdown()
        engine.shutdown()
        assert engine.manager.closed == 1 and not engine.health()[0]
        with pytest.raises(RuntimeError):
            engine.pressure()

    asyncio.run(check())


def test_byte_credit_and_deadline():
    async def check():
        engine = make_engine(chunk([3, 4, 5], "length"))
        engine.dispatch(replace(start(budget=100), initial_credit_bytes=1))
        assert (await receive(engine)).accepted
        assert engine.events.empty()
        engine.dispatch(c.Credit(1, 1, 64))
        assert (await receive(engine)).tokens == [3]
        assert (await receive(engine)).outcome == p.RequestOutcome.CANCELLED
        assert len(engine.manager.aborted) == 1

    asyncio.run(check())


@pytest.mark.parametrize(
    "data",
    [
        chunk([1], "length"),
        chunk([5], "stop"),
        chunk([3], "abort"),
        chunk([101]),
        chunk([4], id="wrong"),
        chunk([4], cached_tokens=9),
        chunk([1, 2, 3, 4]),
        chunk([1]),
        RuntimeError("native failure"),
    ],
)
def test_native_failure_is_stream_scoped(data):
    engine = make_engine(data)
    _, end = asyncio.run(run(engine, start()))
    assert end.outcome == p.RequestOutcome.ERROR and end.failure
    assert len(engine.manager.aborted) == 1 and engine.error is None


def test_invalid_prompt():
    async def check():
        engine = make_engine()
        engine.dispatch(replace(start(), inline_tokens=[1, 100]))
        assert not (await receive(engine)).accepted
        assert not engine.manager.requests

    asyncio.run(check())


def test_control_and_shared_ring_roundtrip():
    async def check():
        engine = make_engine(chunk([3, 4, 5], "length"))
        master, slave = socket.socketpair()
        master.setblocking(False)
        coordinator = EngineCoordinator(engine, SlaveConn.from_socket(slave))
        task = asyncio.create_task(coordinator.serve())
        reader = p.ControlFrameReader(p.CTRL_KIND_REPLY)
        rpc = 0

        async def exchange(method, status, fds=(), **kwargs):
            nonlocal rpc
            rpc += 1
            p.send_frame(
                master, p.CTRL_KIND_REQUEST, rpc, dict(method=method, **kwargs), fds
            )
            reply, body, received = await asyncio.to_thread(
                reader.recv_frame, master, 2
            )
            assert reply == rpc and not received and body["status"] == status, body
            return body

        rings, fd = SharedRings.create(4096, 4096)
        cmd, evt = EventFd.create(), EventFd.create()
        try:
            offer = await exchange(
                "hello",
                "offer",
                session_id=[1] * 16,
                protocol_version=p.PROTOCOL_VERSION,
                core_schema_digest=p.CORE_SCHEMA_DIGEST,
                limits=engine.plan["limits"],
            )
            await exchange("select", "selected", plan_id=1, plan=plan_for(offer))
            await exchange(
                "attach_ring",
                "ring_attached",
                [fd, cmd.fd, evt.fd],
                cmd_capacity=4096,
                evt_capacity=4096,
                plan_id=1,
            )
            await exchange(
                "prepare",
                "prepared",
                plan_id=1,
                purpose="fresh",
                binding_digest=binding_digest([]),
            )
            await exchange("activate", "ready", plan_id=1)
            assert (await exchange("health", "health_ok"))["ready"]
            writer, events = RingWriter(rings, True, cmd), RingReader(rings, False, cmd)

            def send(msg):
                tag, data = c.encode_ring_message(msg)
                assert writer.try_push(tag, 0, data)

            async def read():
                async with asyncio.timeout(1):
                    while (rec := events.try_pop()) is None:
                        await asyncio.sleep(0.001)
                    return c.decode_ring_message(rec.tag, rec.data)

            send(start(credits=1))
            assert (await read()).accepted
            assert (await read()).tokens == [3]
            send(c.Credit(1, 3, 4096))
            assert (await read()).tokens == [4]
            assert (await read()).tokens == [5]
            assert (await read()).outcome == p.RequestOutcome.LENGTH
            send(start(2, credits=1))
            assert (await read()).accepted
            assert (await read()).tokens == [3]
            await exchange("shutdown", "shutdown_ack", drain=True)
            assert (await read()).outcome == p.RequestOutcome.CANCELLED
        finally:
            master.close()
            cmd.close()
            evt.close()
            rings.close()
            os.close(fd)
            await asyncio.wait_for(task, 2)
        assert engine.manager.closed == 1

    asyncio.run(check())


@pytest.mark.parametrize("name", ["sglang", "vllm"])
def test_cli_inherited_control_fd(monkeypatch, name):
    from keel_engine import cli

    engine = make_engine()
    master, slave = socket.socketpair()
    fd = slave.detach()
    monkeypatch.setenv(p.ENGINE_FD_ENV, str(fd))

    def launch(**kwargs):
        assert not os.get_inheritable(fd)
        assert kwargs == dict(
            model_path="checkpoint",
            model_id="model",
            max_seqs=4,
            cache_scope="scope",
            native_args={"dtype": "auto"},
        )
        return engine

    adapter = cli.SglangRequestAdapter if name == "sglang" else cli.VllmRequestAdapter
    monkeypatch.setattr(adapter, "from_kwargs", staticmethod(launch))
    with master:
        master.setblocking(False)
        p.send_frame(
            master, p.CTRL_KIND_REQUEST, 1, dict(method="shutdown", drain=True)
        )
        assert (
            cli.main(
                [
                    "--adapter",
                    name,
                    "--model-path",
                    "checkpoint",
                    "--model-id",
                    "model",
                    "--max-seqs",
                    "4",
                    "--config-json",
                    '{"cache_scope":"scope","native_args":{"dtype":"auto"}}',
                ]
            )
            == 0
        )
        assert p.ControlFrameReader(p.CTRL_KIND_REPLY).recv_frame(master, 1) == (
            1,
            {"status": "shutdown_ack"},
            [],
        )
    assert engine.manager.closed == 1


def test_sglang_launch_settings(monkeypatch):
    import sys

    from keel_engine.adapters.sglang import _launch

    launches = []

    def create(**kwargs):
        launches.append(kwargs)
        return Manager()

    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=create))
    opts = dict(
        tp_size=4,
        pp_size=2,
        ep_size=2,
        nnodes=2,
        node_rank=0,
        dist_init_addr="leader:5000",
        context_length=8192,
        mem_fraction_static=0.7,
        chunked_prefill_size=2048,
        disable_cuda_graph=True,
        kv_cache_dtype="auto",
        dtype="bfloat16",
    )
    _, incremental = _launch("checkpoint", 8, opts, member=False)
    assert incremental
    assert launches[0] == dict(
        **opts,
        model_path="checkpoint",
        max_running_requests=8,
        incremental_streaming_output=True,
        skip_tokenizer_init=True,
    )
    with pytest.raises(ValueError):
        _launch("checkpoint", 8, dict(opts, skip_tokenizer_init=False), member=False)
    with pytest.raises(ValueError):
        _launch("checkpoint", 8, dict(opts, node_rank=1), member=False)
    monkeypatch.delenv("SGLANG_BLOCK_NONZERO_RANK_CHILDREN", raising=False)
    SglangRequestAdapter.run_member(
        model_path="checkpoint", max_seqs=8, native_args=dict(opts, node_rank=1)
    )
    assert launches[1]["node_rank"] == 1


def test_cancel_during_native_wait_aborts_only_target():
    class Blocked(Manager):
        async def generate_request(self, obj, *, request):
            self.requests.append(obj)
            await asyncio.Event().wait()
            yield chunk([3])

        async def abort_request(self, rid):
            self.aborted.append(rid)

    async def check():
        engine = make_engine(manager=Blocked())
        engine.dispatch(start())
        engine.dispatch(start(10))
        assert (await receive(engine)).accepted
        assert (await receive(engine)).accepted
        first, second = engine.manager.requests
        assert not second.rid.startswith(first.rid)
        engine.dispatch(c.RequestCancel(1, p.CancelReason.CLIENT_DISCONNECTED))
        assert (await receive(engine)).outcome == p.RequestOutcome.CANCELLED
        assert engine.manager.aborted == [first.rid] and 10 in engine.streams
        await engine.stop_streams()
        assert engine.manager.aborted == [first.rid, second.rid]

    asyncio.run(check())


def test_invalid_score_and_penalty_history():
    async def check():
        engine = make_engine(chunk([3], output_token_logprobs=[(-0.1, 4, None)]))
        ext = c.ExtWriter()
        ext.push(
            engine.registry.ids["generation", "std.scores"],
            True,
            struct.pack("<HBBI", 0, 1, 0, 0),
        )
        events, end = await run(engine, start(ext=ext.to_bytes()))
        assert not events and end.outcome == p.RequestOutcome.ERROR
        ext = c.ExtWriter()
        ext.push(
            engine.registry.ids["generation", "std.penalties"],
            True,
            c.encode_std_penalties(1.25, 0, 0, 1),
        )
        engine.dispatch(start(2, ext=ext.to_bytes()))
        assert not (await receive(engine)).accepted

    asyncio.run(check())


def test_cli_named_control_socket(monkeypatch):
    import tempfile
    import threading
    from pathlib import Path

    from keel_engine import cli

    engine = make_engine()
    monkeypatch.delenv(p.ENGINE_FD_ENV, raising=False)
    monkeypatch.setattr(
        cli.SglangRequestAdapter, "from_kwargs", staticmethod(lambda **kwargs: engine)
    )
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
        monkeypatch.chdir(directory)
        replies = []

        def peer():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(2)
                sock.connect("engine.sock")
                p.send_frame(
                    sock, p.CTRL_KIND_REQUEST, 1, dict(method="shutdown", drain=False)
                )
                replies.append(
                    p.ControlFrameReader(p.CTRL_KIND_REPLY).recv_frame(sock, 1)
                )

        original = cli.SlaveListener.accept
        thread = threading.Thread(target=peer)

        def accept(listener):
            listener._sock.settimeout(2)
            thread.start()
            return original(listener)

        monkeypatch.setattr(cli.SlaveListener, "accept", accept)
        assert (
            cli.main(
                [
                    "--adapter",
                    "sglang",
                    "--model-path",
                    "checkpoint",
                    "--control-uds",
                    "engine.sock",
                ]
            )
            == 0
        )
        thread.join(3)
        assert replies == [(1, {"status": "shutdown_ack"}, [])]
        assert not Path("engine.sock").exists()
        assert engine.manager.closed == 1
