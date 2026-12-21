# SPDX-License-Identifier: Apache-2.0
"""Exercise the standard slot protocol across real CPU TP subprocesses."""

from dataclasses import asdict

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
from tests.keel.helpers.elastic import TARGET
from tests.keel.helpers.rpc import freeze_request, manifest, sha
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime import elastic_ranks
from vllm.keel.runtime.tp_worker import TpEngineProxy


def test_standard_tp4_freeze_roundtrip_and_reject_corrupt_rank():
    options = dict(state_only=True, elastic_pd=True, forced_tokens=[13, 14, 15])

    class DivergingOwner(DummyModelEngine):
        disagree = True

        def save_state(self, st, op, *, cut_meta=None):
            state = super().save_state(st, op, cut_meta=cut_meta)
            if cut_meta is not None and self.disagree:
                state["counter"] += 1
            return state

    owner = DivergingOwner.from_kwargs(tp_size=4, **options)
    proxy = TpEngineProxy(
        "dummy",
        4,
        options,
        direct_engine=owner,
        in_process_rank0=True,
        use_shm=True,
        rpc_timeout_s=60,
    )

    def call(name, **args):
        return proxy.ext_call("std." + name, args, [])[0]

    try:
        proxy.select(plan(proxy.offer(NONCE)))
        proxy.set_output_limit(1 << 20)
        first = proxy.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
        assert first.results[0].tokens == [13]
        req = freeze_request(1, [13])
        # A successful check does not authorize a divergent sampling cursor.
        with pytest.raises(ValueError, match="TP cut disagreement"):
            call("slot_freeze", freeze_slot=req)
        assert not owner.slots.require(REF).frozen
        owner.disagree = False
        frozen = call("slot_freeze", freeze_slot=req)["frozen"]
        src = dict(slot=asdict(REF))
        raw = call("cut_receipt", export_slot_state=src)["exported"]["state"]
        assert sha(bytes(raw)) == frozen["receipt"]["cut"]["state_digest"]
        _, parts = elastic_ranks.unpack(bytes(raw), 4)
        assert len(set(parts)) == 4
        target = dict(slot=asdict(TARGET), owner_epoch=8)
        body = dict(
            **target,
            manifest=manifest(
                owner, frozen["receipt"], frozen["codec"], raw, SPEC, [13]
            ),
            state=raw,
            maps=[],
            spec=dict(asdict(SPEC), ext=list(SPEC.ext)),
        )
        damaged = bytes(raw[:-1]) + bytes([raw[-1] ^ 1])
        with pytest.raises(ValueError, match="corrupt rank"):
            call("resume_manifest", import_slot_inactive=dict(body, state=damaged))
        assert TARGET.slot not in owner.slots
        wrong_order = elastic_ranks.pack([parts[0], parts[2], parts[1], parts[3]])
        with pytest.raises(ValueError, match="checkpoint"):
            call("resume_manifest", import_slot_inactive=dict(body, state=wrong_order))
        assert TARGET.slot not in owner.slots
        assert call("resume_manifest", import_slot_inactive=body) == dict(
            applied=target
        )
        assert owner.slots.require(TARGET).staged_inactive
        assert call("slot_activate", activate_slot=target) == dict(applied=target)
        step = batch(
            member(p.StepAction.DECODE, pos=1, ref=TARGET), p.ExecMode.DECODE, [13]
        )
        done = proxy.run_batch(c.StepSubmit(2, [], step))
        assert done.results[0].tokens == [14]
        call("slot_thaw", thaw_slot=dict(**src, owner_epoch=7))
        assert not owner.slots.require(REF).frozen
    finally:
        proxy.shutdown(drain=False)


@pytest.mark.parametrize("fallback", [False, True])
def test_shared_tp_standard_cursor_is_restored_on_the_required_ranks(
    monkeypatch, fallback
):
    import json
    from dataclasses import replace

    from tests.keel.helpers.contracts import extension
    from tests.keel.helpers.grammar import constraint
    from tests.keel.runtime.elastic.test_grammar_resume import ToolEngine
    from vllm.keel.runtime.elastic_wire import standard_call
    from vllm.keel.runtime.grammar import HybridGrammarSlots, SharedGrammarArena

    owner = SharedGrammarArena.create_owner(2, 2, 384, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    engines = []
    try:
        for rank, arena in enumerate((owner, peer)):
            engine = ToolEngine(
                rank=rank,
                tp_size=2,
                json_schema=True,
                vocab_size=384,
                forced_tokens=(123,),
            )
            engines.append(engine)
            engine.slots = HybridGrammarSlots(64)
            engine.select(plan(engine.offer(NONCE)))
            engine.slots.bind_grammar_arena(arena)
            payload = b'{"type":"object"}'
            raw = constraint(
                fmt=2,
                payload=b"{" if fallback else payload,
                activation=0,
                trigger=(),
                fallback=2 if fallback else 0,
                backup=payload if fallback else b"",
            )
            ext = extension(engine.registry, "generation", "std.constraint", raw)
            spec = replace(SPEC, ext=ext)
            engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(member())))
        req = standard_call("slot_freeze", dict(freeze_slot=freeze_request(1, [123])))
        states = [e.elastic_control(req)[0] for e in engines]
        result = elastic_ranks.collect("freeze_slot", states, asdict(REF))["frozen"]
        req = standard_call(
            "cut_receipt", dict(export_slot_state=dict(slot=asdict(REF)))
        )
        parts = [e.elastic_control(req)[0] for e in engines]
        raw = elastic_ranks.collect("export_slot_state", parts, asdict(REF))[
            "exported"
        ]["state"]
        body = dict(
            slot=asdict(TARGET),
            owner_epoch=8,
            manifest=manifest(
                engines[0], result["receipt"], result["codec"], raw, spec, [123]
            ),
            state=raw,
            maps=[],
            spec=dict(asdict(spec), ext=list(spec.ext)),
        )
        records = [json.loads(chunk) for chunk in elastic_ranks.unpack(raw, 2)[1]]
        assert ["program" in row for row in records] == [True, False]
        assert records[0]["program"]["identity"]["fallback"] == fallback
        if fallback:
            assert "program_digest" not in records[1]
        else:
            assert records[0]["program_digest"] == records[1]["program_digest"]
        from tests.keel.helpers.rpc import compact

        m = body["manifest"]
        m["components"] = [
            dict(
                codec=dict(
                    name="std.constraint_cursor",
                    version=1,
                    schema_digest=sha(b"u8:host_cursor=1,in_self_loop=2"),
                    max_bytes=1,
                ),
                rebuild=False,
                digest=sha(b"\0"),
                bytes=[0],
            )
        ]
        sections = [
            m[key] for key in ("logical", "execution", "memory", "components", "output")
        ]
        sizes = [len(compact(section)) for section in sections]
        header = m["integrity"]
        header.update(
            id=[0] * 32, section_bytes=sizes, total_bytes=sum(sizes) + len(raw)
        )
        header["id"] = sha(compact([1, *sections, header]))

        def cold_compile(*args, **kwargs):
            pytest.fail("a follower cannot recompile a transferred device plan")

        req = standard_call("resume_manifest", dict(import_slot_inactive=body))
        req, chunks = elastic_ranks.scatter(req, 2)
        results = []
        for rank, engine in enumerate(engines):
            monkeypatch.setattr(engine.manager, "create_session", cold_compile)
            monkeypatch.setattr(engine.manager, "_compile", cold_compile)
            packet = elastic_ranks.import_frame(req, chunks, rank)
            local = elastic_ranks.local_params(packet, rank)
            results.append(engine.elastic_control(local)[0])
            restored = engine.slots.require(TARGET)
            assert restored.staged_inactive and restored.generated == 1
            if rank and fallback:
                assert restored.grammar_matcher is None
            else:
                assert restored.grammar_matcher is not None
                assert restored.grammar_matcher._shared_only == fallback
                assert restored.grammar_matcher._replica == bool(rank)
        assert results[0] == results[1]
    finally:
        for engine in engines:
            engine.close()
        peer.close()
        owner.close()


@pytest.mark.parametrize("bad_rank", [False, 0.0, 1])
def test_collect_requires_exact_rank_identity_before_publishing(bad_rank):
    frame = elastic_ranks.frame
    values = [
        frame(dict(slot=1, rank=bad_rank), b"abc"),
        frame(dict(slot=1, rank=1), b"x"),
    ]
    with pytest.raises(ValueError, match="disagreement"):
        elastic_ranks.collect("export_slot_state", values, 1)


def test_tp_media_shared_once_and_bound_to_all_rank_slices():
    from vllm.keel.runtime.portable import encode

    content = "abc" * 65536
    parts = [
        encode(dict(media=[dict(data=content) if rank == 0 else {}], rank=rank))
        for rank in range(4)
    ]
    raw = elastic_ranks.pack(parts)
    assert raw.count(content.encode()) == 1
    req = dict(
        op="standard",
        action="import_slot_inactive",
        body=dict(state=raw, media=[["0" * 32, 1]]),
    )
    req, slices = elastic_ranks.scatter(req, 4)
    for rank in range(4):
        packet = elastic_ranks.import_frame(req, slices, rank)
        local = elastic_ranks.local_params(packet, rank)["body"]["state"]
        assert local.raw == parts[rank]
        assert local.shared == ([content] if rank else [])
        with pytest.raises(ValueError, match="invalid TP import slice"):
            elastic_ranks.local_params(packet, (rank + 1) % 4)
        if rank:
            damaged = packet[:-1] + bytes([packet[-1] ^ 1])
            with pytest.raises(ValueError, match="corrupt shared attachments"):
                elastic_ranks.local_params(damaged, rank)


def test_standard_program_moves_with_cursor_without_waiting_on_peer_masks(monkeypatch):
    from concurrent.futures import Future

    from tests.keel.runtime.elastic.test_grammar_resume import ToolEngine, tool_spec

    class PeerMask(Future):
        def result(self, timeout=None):
            pytest.fail("another slot's pending mask cannot block the cut")

    def cold_compile(*args, **kwargs):
        pytest.fail("target must bind the imported program")

    src, dst = ToolEngine(forced_tokens=(10, 11)), ToolEngine(forced_tokens=(10, 11))
    peer = src.manager._track_mask_job(PeerMask())
    try:
        for engine in (src, dst):
            engine.select(plan(engine.offer(NONCE)))
        spec = tool_spec(src)
        src.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(member())))
        frozen, _ = src.ext_call(
            "std.slot_freeze", dict(freeze_slot=freeze_request(1, [10])), []
        )
        receipt = frozen["frozen"]
        exported, _ = src.ext_call(
            "std.cut_receipt", dict(export_slot_state=dict(slot=asdict(REF))), []
        )
        assert not peer.done()
        state = bytes(exported["exported"]["state"])
        target = dict(slot=asdict(TARGET), owner_epoch=8)
        body = dict(
            **target,
            manifest=manifest(
                dst, receipt["receipt"], receipt["codec"], state, spec, [10]
            ),
            state=state,
            maps=[],
            spec=dict(asdict(spec), ext=list(spec.ext)),
        )
        assert not dst.manager._cache
        monkeypatch.setattr(dst.manager, "create_session", cold_compile)
        monkeypatch.setattr(dst.manager, "_compile", cold_compile)
        dst.ext_call("std.resume_manifest", dict(import_slot_inactive=body), [])
        cursor = dst.slots.require(TARGET).grammar_matcher
        assert cursor.trigger_progress == 1
        dst.ext_call("std.slot_thaw", dict(abort_import=target), [])
        assert TARGET.slot not in dst.slots
        assert not dst.manager._leases
        src.ext_call(
            "std.slot_thaw", dict(thaw_slot=dict(slot=asdict(REF), owner_epoch=7)), []
        )
        assert not src.slots.require(REF).frozen
    finally:
        peer.cancel()
        src.close()
        dst.close()


def test_restore_xgrammar_without_running_the_compiler(monkeypatch):
    from tests.keel.helpers.constraints import byte_vocab
    from vllm.keel.runtime.grammar import GrammarManager, GrammarSession, _XCompiled
    from vllm.keel.runtime.grammar_codec import export_program

    src, dst = GrammarManager(byte_vocab()), GrammarManager(byte_vocab())
    try:
        session = src.create_session(dict(type="regex", payload="abc"))
        assert session.accept_token(ord("a"))
        state = session.export_portable([ord("a")])
        program = export_program(session)

        def cold_compile(*args, **kwargs):
            pytest.fail("XGrammar import may only deserialize the frozen program")

        monkeypatch.setattr(_XCompiled, "__init__", cold_compile)
        monkeypatch.setattr(dst, "create_session", cold_compile)
        restored = GrammarSession.import_portable(dst, state, program=program)
        assert restored.accept_token(ord("b"))
        assert restored.peek_forced_token() == ord("c")
        assert not dst._cache and not dst._leases
        with pytest.raises(ValueError, match="digest"):
            GrammarSession.import_portable(
                dst, state, program=dict(program, digest="0" * 64)
            )
        dst.close()
        with pytest.raises(RuntimeError, match="closed"):
            GrammarSession.import_portable(dst, state, program=program)
    finally:
        src.close()
        dst.close()


def test_bulk_checkpoint_bytes_and_limits_match_canonical_json():
    import json

    from vllm.keel.runtime import portable

    controls = "".join(map(chr, range(127)))
    record = {
        "model": {"planes": "Af/+" * 65536, "values": [None, False, 2**127, -7]},
        "score": [1e-7, 1e30, -0.0],
        "spec": {"marker": "测试", "tokens": list(range(2048))},
        "media": [{"data": controls}, {"data": "AA=="}],
        "program": {"nested": [{"text": "a\x7fπ", "value": 1e-30}]},
        "payload": {k: [k, controls] for k in ("a", "A", " ", "\r", '"', "\\")},
    }
    reference = json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    assert portable.encode(record, len(reference)) == reference
    assert portable.decode_checkpoint(memoryview(reference)) == record
    with pytest.raises(ValueError, match="too large"):
        portable.encode(record, len(reference) - 1)
    with pytest.raises(ValueError):
        portable.encode(dict(record, model=dict(extra=float("nan"))))
    sealed = portable.seal(record)
    received = portable.decode_checkpoint(portable.encode(sealed))
    portable.verify(received)
    received["model"]["planes"] += "AAAA"
    with pytest.raises(ValueError, match="digest"):
        portable.verify(received)
