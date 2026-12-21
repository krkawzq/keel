# SPDX-License-Identifier: Apache-2.0
"""Exercise the real SamplingParams and result classes without loading a model."""

import asyncio
import struct
from dataclasses import replace

import pytest

from tests.keel.helpers.coordinator import NONCE, SPEC, plan, session, start
from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.runtime.vllm_request_adapter import VllmRequestAdapter
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import RequestOutputKind


class FakeAsyncLLM:
    def __init__(self):
        self.calls = []
        self.aborted = []

    async def generate(self, prompt, sampling_params, request_id, *, priority):
        self.calls.append((request_id, prompt, sampling_params))
        scores = [{9: Logprob(-1.0), 3: Logprob(-0.5)}, {5: Logprob(-0.25)}]
        out = CompletionOutput(
            0, "", [3, 5], None, scores, finish_reason="stop", stop_reason=5
        )
        yield RequestOutput(
            request_id, None, [10], None, [out], True, num_cached_tokens=1
        )

    async def abort(self, id):
        self.aborted.append(id)


def adapter():
    engine = VllmRequestAdapter(
        FakeAsyncLLM(),
        model_id="tiny",
        vocab_size=32,
        cache_scope="tenant",
        kv_events=True,
    )
    engine.select(plan(engine.offer(NONCE)))
    return engine


def spec(engine):
    w = c.ExtWriter()
    for name, payload in [
        ("scores", struct.pack("<HBBI", 2, 1, 1, 0)),
        ("min_p", c.encode_std_min_p(0.125)),
        ("penalties", c.encode_std_penalties(1.25, 0, 0, 1)),
        ("token_filter", struct.pack("<IIIIIf", 1, 1, 7, 0, 8, 2.0)),
    ]:
        w.push(engine.registry.ids["generation", "std." + name], True, payload)
    return replace(
        SPEC,
        temperature=0.5,
        top_p=0.75,
        top_k=4,
        eos_token_ids=[4],
        stop_token_ids=[5],
        ext=w.to_bytes(),
    )


@pytest.mark.asyncio
async def test_native_delta_and_cumulative_byte_credit():
    e = adapter()
    req = replace(start(1, 2, spec(e)), initial_credit_bytes=1)
    e.dispatch(req)
    assert (await asyncio.wait_for(e.events.get(), 2)).accepted
    assert e.events.empty()
    sid, prompt, params = e.llm.calls[0]
    assert prompt == dict(prompt_token_ids=[10], cache_salt="tenant")
    assert params.seed == 16 and params.n == 1 and not params.detokenize
    assert params.output_kind == RequestOutputKind.DELTA
    assert params.stop_token_ids == [4, 5] and params.ignore_eos
    assert params.min_p == 0.125 and params.repetition_penalty == 1.25
    assert params.logit_bias == {8: 2.0} and 7 not in params.allowed_token_ids
    first = c.RequestDelta(
        1, 0, 1, 0, [3], [c.ScoreEntry(-0.5, [(3, -0.5), (9, -1.0)])], 1
    )
    cost = len(c.encode_request_delta(first))
    e.dispatch(c.Credit(1, 2, cost))
    assert (await asyncio.wait_for(e.events.get(), 2)) == first
    e.dispatch(c.Credit(1, 2, cost))
    await asyncio.sleep(0)
    assert e.events.empty()
    e.dispatch(c.Credit(1, 2, 4096))
    last = await asyncio.wait_for(e.events.get(), 2)
    end = await asyncio.wait_for(e.events.get(), 2)
    assert last.tokens == [5] and last.first_index == 1 and last.sequence == 1
    assert (
        end.outcome == p.RequestOutcome.STOP
        and end.final_count == end.next_sequence == 2
    )
    assert end.usage == c.RequestUsage(1, 2, 1)
    e.dispatch(c.RequestCancel(1, p.CancelReason.DRAIN))
    assert not e.llm.aborted and e.events.empty()


@pytest.mark.asyncio
async def test_cancel_before_acceptance_after_delta_and_racing_finish():
    e = adapter()
    for sid in (1, 2, 3):
        e.dispatch(start(sid, 1, spec(e)))
        if sid > 1:
            assert (await asyncio.wait_for(e.events.get(), 2)).accepted
            assert (await asyncio.wait_for(e.events.get(), 2)).tokens == [3]
        for _ in range(2):
            e.dispatch(c.RequestCancel(sid, p.CancelReason.DRAIN))
        result = await asyncio.wait_for(e.events.get(), 2)
        if sid == 1:
            assert not result.accepted and not e.llm.calls
        else:
            assert (
                result.outcome == p.RequestOutcome.CANCELLED and result.final_count == 1
            )
    assert e.llm.aborted == [x[0] for x in e.llm.calls]
    assert len(set(e.llm.aborted)) == 2 and not e.streams and e.events.empty()


@pytest.mark.asyncio
async def test_required_constraint_and_scope_rejected_before_acceptance():
    e = adapter()
    w = c.ExtWriter()
    w.push(65535, True, struct.pack("<BBHI", 1, 0, 0, 0))
    for req in [
        start(1, spec=replace(SPEC, ext=w.to_bytes())),
        replace(start(2), cache_scope="other"),
    ]:
        e.dispatch(req)
        result = await asyncio.wait_for(e.events.get(), 2)
        assert not result.accepted and result.failure and not e.streams
    assert not e.llm.calls


def test_native_namespace_group_and_invalidation():
    e = adapter()
    x = e.cache_event(
        BlockStored(
            block_hashes=[1, 2],
            parent_block_hash=None,
            token_ids=[1, 2, 3, 4],
            block_size=2,
            lora_id=2,
            lora_name="A",
            medium="GPU",
            group_idx=3,
            locality="LOCAL",
            extra_keys=[("a",), ("b",)],
        )
    )
    assert x.kind == p.CacheEventKind.STORE and x.scope == "tenant" and x.group_id == 3
    assert x.key_space.startswith("vllm.native:") and '"lora_name":"A"' in x.key_space
    removed = e.cache_event(BlockRemoved(block_hashes=[2], medium="GPU", group_idx=3))
    assert (
        removed.kind == p.CacheEventKind.REMOVE
        and removed.block_keys == x.block_keys[-1:]
    )
    assert removed.key_space == x.key_space
    reset = e.cache_event(AllBlocksCleared())
    assert (
        reset.kind == p.CacheEventKind.RESET and reset.gap_reset and reset.sequence == 3
    )
    for msg in [x, removed, reset]:
        assert c.decode_ring_message(*c.encode_ring_message(msg)) == msg


def test_native_offer_and_ring_execution():
    e = adapter()
    with session(e) as m:
        m.select()
        assert (
            m.offer["roles"] == ["generate"] and m.plan["execution"]["resume"] == "none"
        )
        assert (
            m.plan["cache"]["authority"] == "private"
            and m.plan["backing"]["ownership"] == "internal"
        )
        assert m.plan["movement"]["kind"] == {"kind": "none"}
        assert all(x is None for x in e.connector_hooks(e.llm).values())
        m.activate()
        m.submit(start(1, 2, spec(e)))
        assert m.pop().accepted
        assert m.pop().tokens == [3] and m.pop().tokens == [5]
        assert m.pop().outcome == p.RequestOutcome.STOP
        m.call("shutdown", "shutdown_ack", drain=True)


def test_token_slice_is_generation_checked_before_native_admission():
    import os

    from vllm.keel.ipc.shm_ring import create_sealed_memfd

    e = adapter()
    with session(e) as m:
        m.select()
        fd = create_sealed_memfd("tokens", 8)
        try:
            os.pwrite(fd, struct.pack("<II", 1, 10), 0)
            m.call(
                "attach_buffer",
                "buffer_attached",
                [fd],
                buffer_id=8,
                generation=2,
                purpose="tokens",
                byte_len=8,
                access=dict(read=True, write=False),
            )
        finally:
            os.close(fd)
        m.activate()
        for gen in (1, 2):
            m.submit(
                replace(
                    start(gen, 2, spec(e)),
                    inline_tokens=None,
                    token_slice=c.BufferSlice(8, gen, 4, 4),
                )
            )
            decision = m.pop()
            assert decision.accepted == (gen == 2)
        assert m.pop().tokens == [3] and m.pop().tokens == [5]
        assert m.pop().outcome == p.RequestOutcome.STOP
        assert len(e.llm.calls) == 1 and e.llm.calls[0][1]["prompt_token_ids"] == [10]
        m.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.asyncio
async def test_request_end_waits_for_native_reader_cleanup():
    entered = asyncio.Event()
    release = asyncio.Event()

    class SlowReader(FakeAsyncLLM):
        async def generate(self, *args, **kwargs):
            try:
                async for item in super().generate(*args, **kwargs):
                    yield item
            finally:
                entered.set()
                await release.wait()

    engine = VllmRequestAdapter(
        SlowReader(), model_id="tiny", vocab_size=32, cache_scope="tenant"
    )
    engine.select(plan(engine.offer(NONCE)))
    engine.dispatch(start(1, 2, spec(engine)))
    try:
        assert (await asyncio.wait_for(engine.events.get(), 2)).accepted
        assert (await asyncio.wait_for(engine.events.get(), 2)).tokens == [3]
        assert (await asyncio.wait_for(engine.events.get(), 2)).tokens == [5]
        await asyncio.wait_for(entered.wait(), 2)
        assert engine.events.empty()
    finally:
        release.set()
    terminal = await asyncio.wait_for(engine.events.get(), 2)
    assert terminal.outcome == p.RequestOutcome.STOP
    assert not engine.streams


@pytest.mark.asyncio
async def test_private_requests_partition_native_cache_by_tenant():
    e = VllmRequestAdapter(
        FakeAsyncLLM(), model_id="tiny", vocab_size=32, cache_scope="svc"
    )
    e.select(plan(e.offer(NONCE)))
    for i, tenant in enumerate(("", "ab", "cd", "ab"), start=1):
        e.dispatch(replace(start(i, 2, spec(e)), cache_scope=tenant))
        assert (await asyncio.wait_for(e.events.get(), 2)).accepted
        while not isinstance(await asyncio.wait_for(e.events.get(), 2), c.RequestEnd):
            pass
    salts = [prompt["cache_salt"] for _, prompt, _ in e.llm.calls]
    assert len(set(salts)) == 3 and salts[1] == salts[3]


def test_headless_member_uses_shared_arguments_and_no_ipc(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.keel.cli import main
    from vllm.v1.executor import multiproc_executor

    events = []

    def config(args, *, headless):
        events.append(
            (headless, args.nnodes, args.node_rank, args.tensor_parallel_size)
        )
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                node_rank_within_dp=args.node_rank,
                data_parallel_size=1,
                distributed_executor_backend="mp",
            )
        )

    class Executor:
        def __init__(self, config, monitor_workers):
            assert not monitor_workers

        def start_worker_monitor(self, *, inline):
            assert inline
            events.append("monitor")

        def shutdown(self):
            events.append("closed")

    monkeypatch.setattr(AsyncEngineArgs, "create_engine_config", config)
    monkeypatch.setattr(multiproc_executor, "MultiprocExecutor", Executor)
    monkeypatch.delenv("KEEL_ENGINE_FD", raising=False)
    assert (
        main(
            [
                "--model-impl",
                "native_vllm",
                "--model-path",
                str(tmp_path),
                "--config-json",
                '{"cache_scope":"svc","native_args":{"nnodes":2,"node_rank":1,"tensor_parallel_size":8}}',
            ]
        )
        == 0
    )
    assert events == [(True, 2, 1, 8), "monitor", "closed"]


def test_idle_native_core_failure_stops_pressure_reporting():
    engine = adapter()
    engine.pressure()
    engine.llm.errored = True
    with pytest.raises(RuntimeError, match="native engine failed"):
        engine.pressure()


@pytest.mark.asyncio
async def test_closed_ipc_bounds_abort_even_when_egress_is_saturated():
    engine = adapter()
    started = asyncio.Event()

    async def stalled_abort(stream):
        started.set()
        await asyncio.Event().wait()

    engine.abort = stalled_abort
    engine.dispatch(start(1, 0, spec(engine)))
    assert (await asyncio.wait_for(engine.events.get(), 2)).accepted
    while not engine.events.full():
        engine.events.put_nowait(object())
    task = engine.streams[1].task
    with pytest.raises(TimeoutError, match="failed to retire"):
        await engine.stop_streams(timeout=0.1)
    assert started.is_set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)
    assert not engine.streams and engine.events.empty()
