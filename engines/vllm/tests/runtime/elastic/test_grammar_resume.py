# SPDX-License-Identifier: Apache-2.0
"""Committed Decode cuts, grammar handoff, and CPU migration behavior and timings."""

import json
import os
from dataclasses import asdict, replace
from time import perf_counter

import pytest
import torch

from tests.keel.helpers.constraints import NameManager, byte_vocab, names
from tests.keel.helpers.contracts import extension
from tests.keel.helpers.coordinator import (
    NONCE,
    REF,
    RW,
    SPEC,
    acquire,
    batch,
    member,
    plan,
)
from tests.keel.helpers.elastic import TARGET, ConstrainedDummy, _next, _policy
from tests.keel.helpers.elastic import dsv as dsv
from tests.keel.helpers.grammar import constraint
from tests.keel.helpers.rpc import call, freeze_request, manifest
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41.schema_plan import (
    CONSTRAINT_PLUGINS,
    TOOLS_CAPABILITY,
)
from vllm.keel.models.dummy import DummyEngineConfig, DummyModelEngine
from vllm.keel.runtime.engine_base import ExtCallError
from vllm.keel.runtime.grammar import GrammarManager, GrammarSession, SharedGrammarArena
from vllm.keel.runtime.tp_worker import TpEngineProxy


class ToolEngine(DummyModelEngine):
    constraint_plugins = CONSTRAINT_PLUGINS

    def __init__(self, size=64, *, json_schema=False, vocab_size=260, **kwargs):
        super().__init__(
            DummyEngineConfig(
                state_only=True,
                elastic_pd=True,
                max_seqs=size,
                max_context=131072,
                vocab_size=vocab_size if json_schema else 128,
                **kwargs,
            )
        )
        self.manager = GrammarManager(byte_vocab(vocab_size)) if json_schema else NameManager()

    def _ensure_grammar_manager(self):
        return self.manager

    def offer(self, session_id):
        from vllm.keel.runtime.extensions import CONSTRAINT

        offer = super().offer(session_id)
        offer["extensions"].append(CONSTRAINT)
        offer["generation"]["supports_constraints"] = [TOOLS_CAPABILITY, "json_schema"]
        return offer

    def close(self):
        self.manager.close()
        self.shutdown()


def tool_spec(engine, budget=8):
    raw = constraint(payload=names("abc", "abd")["payload"].encode(), trigger=(10, 11))
    return replace(
        SPEC,
        max_new_tokens=budget,
        ext=extension(engine.registry, "generation", "std.constraint", raw),
    )


def seed(engine, histories, *, json_schema=False):
    spec = tool_spec(engine, max(map(len, histories)) + 5)
    refs = [c.SlotRef(i, i + 1) for i in range(len(histories))]
    ops = [
        replace(
            acquire(ref, spec), attempt=replace(acquire(ref).attempt, request_id=i + 1)
        )
        for i, ref in enumerate(refs)
    ]
    if json_schema:
        schema = dict(
            type="object",
            properties={
                "x": dict(type="string"),
                **{f"field{i}": dict(type="integer") for i in range(12)},
            },
            required=["x"],
            additionalProperties=False,
        )
        raw = constraint(
            fmt=2, payload=json.dumps(schema).encode(), activation=0, trigger=()
        )
        fields = extension(engine.registry, "generation", "std.constraint", raw)
        fields += extension(
            engine.registry,
            "generation",
            "std.penalties",
            c.encode_std_penalties(1.1, 0.1, 0.2, 0),
        )
        for i in range(len(ops)):
            ops[i] = replace(ops[i], spec=replace(spec, ext=fields))
    engine.run_batch(c.StepSubmit(1, ops))
    for ref, history in zip(refs, histories, strict=True):
        st = engine.slots.require(ref)
        for token in history[1:]:
            st.record_generated_token(token)
            st.generated += 1
        st.position = st.generated
        st.last_sampled_token = history[-1]
        st.rng_state = st.generated
    return refs


def mask(session, size):
    result = torch.empty((1, (size + 31) // 32), dtype=torch.int32)
    session.fill_next_token_bitmask(result)
    return result


@pytest.mark.slow
def test_batch_latency_64():
    src, dst = ToolEngine(), ToolEngine()
    try:
        for engine in (src, dst):
            engine.select(plan(engine.offer(NONCE)))
        histories = [[7] + [32 + i] * (16384 - 4) + [10, 11, 97, 98] for i in range(64)]
        refs = seed(src, histories)
        start = perf_counter()
        for ref, history in zip(refs, histories, strict=True):
            meta = dict(history=history)
            receipt = src.freeze_slot(ref, meta)
            data = src.export_slot_state(ref, meta)
            dst.import_slot_inactive(
                ref,
                dict(
                    stream_id=ref.generation, role="generate", digest=receipt["digest"]
                ),
                data,
            )
            dst.activate_slot(ref, 1)
        elapsed = (perf_counter() - start) * 1000
        print(f"B=64 g=16384 freeze/export/import/activate {elapsed:.2f} ms")
        for ref in refs:
            restored = dst.slots.require(ref)
            assert restored.generated == restored.position == 16384
            assert restored.last_sampled_token == 98
            assert restored.grammar_tokens_accepted == 2
            assert mask(restored.grammar_matcher, 128).tolist() == [[0, 0, 0, 24]]
    finally:
        src.close()
        dst.close()


def test_swapped_journal_same_next_mask_is_rejected():
    engine = ToolEngine()
    try:
        engine.select(plan(engine.offer(NONCE)))
        refs = seed(engine, [[7, 2, 10], [7, 3, 10]])
        with pytest.raises(ValueError, match="journal"):
            engine.freeze_slot(refs[0], dict(history=[7, 3, 10]))
        assert not engine.slots.require(refs[0]).frozen
    finally:
        engine.close()


def test_standard_triggered_cut_and_abort():
    engine = ToolEngine(forced_tokens=(10, 11, 97, 98))
    try:
        engine.select(plan(engine.offer(NONCE)))
        spec = tool_spec(engine)
        engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(member())))
        req = freeze_request(1, [10])
        frozen = call(engine, "slot_freeze", freeze_slot=req)["frozen"]
        state = call(engine, "cut_receipt", export_slot_state=dict(slot=asdict(REF)))[
            "exported"
        ]["state"]
        target = dict(slot=asdict(TARGET), owner_epoch=8)
        body = dict(
            **target,
            manifest=manifest(
                engine, frozen["receipt"], frozen["codec"], state, spec, [10]
            ),
            state=state,
            maps=[],
            spec=dict(asdict(spec), ext=list(spec.ext)),
        )
        call(engine, "resume_manifest", import_slot_inactive=body)
        assert engine.slots.require(TARGET).grammar_matcher.trigger_progress == 1
        call(engine, "slot_thaw", abort_import=target)
        assert TARGET.slot not in engine.slots
        call(engine, "slot_thaw", thaw_slot=dict(slot=asdict(REF), owner_epoch=7))
        assert _next(engine, REF, 2).tokens == [11]
        assert engine.slots.require(REF).grammar_matcher.peek_forced_token() == 97
    finally:
        engine.close()


def test_wrong_pending_score_is_rejected():
    engine = ConstrainedDummy()
    try:
        engine.select(plan(engine.offer(NONCE)))
        spec = _policy(engine.registry)
        engine.run_batch(
            c.StepSubmit(
                1, [acquire(spec=spec)], batch(replace(member(), flags=0), tokens=[8])
            )
        )
        out = _next(engine, REF, 2)
        score = asdict(out.scores[-1])
        score["chosen_logprob"] -= 1
        with pytest.raises(ValueError, match="pending score"):
            engine.freeze_slot(REF, dict(history=[8, 9, 10], score=score))
    finally:
        engine.manager.close()
        engine.shutdown()


@pytest.mark.parametrize("kind", ["json_schema", "regex", "deepseek_v41_tools"])
def test_long_active_mask_rollback_and_second_tool(kind):
    vocab = byte_vocab()
    gm = GrammarManager(vocab)
    try:
        if kind == "json_schema":
            spec = dict(
                type=kind,
                payload=json.dumps(
                    dict(
                        type="object",
                        properties={"x": {"type": "string"}},
                        additionalProperties=False,
                        required=["x"],
                    )
                ),
            )
            prefix = [*b'{"x":"', *([97] * 65536)]
            suffix = list(b'b"}')
        elif kind == "regex":
            spec = dict(type=kind, payload="(abc|abd)")
            prefix, suffix = [97], [98, 100]
        else:
            tag = vocab.dsml_id
            spec = names(
                "abc", "abd", prefilled=False, activation=2, trigger_token_ids=[tag]
            )
            spec["payload"] = json.dumps(
                dict(json.loads(spec["payload"]), parallel=True)
            )
            prefix = [
                *([32] * 16384),
                tag,
                *b" calls>\n<",
                tag,
                *b' invoke name="abc">\n<',
                tag,
                *b' parameter name="input" string="false">1</',
                tag,
                *b" parameter>\n</",
                tag,
                *b" invoke>\n<",
                tag,
                *b' invoke name="ab',
            ]
            suffix = list(b'd">\n')
        session = gm.create_session(spec)
        assert session.accept_tokens(prefix) == len(prefix)
        preview = session.fork(preview=True)
        assert preview.accept_tokens(suffix) == len(suffix)
        assert session.accept_tokens(suffix) == len(suffix)
        session.rollback(len(suffix) - 1)
        checkpoint = session.export_portable(prefix + suffix[:1])
        restored = GrammarSession.import_portable(
            gm, json.loads(json.dumps(checkpoint))
        )
        for cursor in (session, restored):
            cursor.rollback(2)
        for token in [prefix[-1], *suffix]:
            assert torch.equal(mask(session, 260), mask(restored, 260))
            assert session.accept_token(token) and restored.accept_token(token)
        assert torch.equal(mask(preview, 260), mask(restored, 260))
        assert session.state_epoch == restored.state_epoch
    finally:
        gm.close()


def test_partial_verify_and_penalty_row_reuse():
    from vllm.keel.models.deepseek_v41.sampling import NativePreprocessWorkspace

    engine = ToolEngine(forced_tokens=(10, 11, 97, 98, 100), accept_width=1)
    try:
        engine.select(plan(engine.offer(NONCE)))
        spec = tool_spec(engine)
        spec = replace(
            spec,
            ext=spec.ext
            + extension(
                engine.registry,
                "generation",
                "std.penalties",
                c.encode_std_penalties(1.1, 0.25, 0.5, 0),
            ),
        )
        engine.run_batch(c.StepSubmit(1, [acquire(spec=spec)], batch(member())))
        draft = batch(
            member(p.StepAction.DRAFT, pos=1, k=3), p.ExecMode.SPEC_DRAFT, [10]
        )
        assert engine.run_batch(c.StepSubmit(2, [], draft)).results[0].tokens == [
            11,
            97,
            98,
        ]
        with pytest.raises(ValueError, match="draft"):
            engine.freeze_slot(REF, dict(history=[10, 10]))
        verify = batch(
            member(p.StepAction.VERIFY, pos=1, k=3, producer=2),
            p.ExecMode.SPEC_VERIFY,
            [],
        )
        out = engine.run_batch(c.StepSubmit(3, [], verify)).results[0]
        assert out.accepted_proposals == 1 and out.tokens == [11, 97]
        meta = dict(history=[10, 10, 11, 97])
        receipt = engine.freeze_slot(REF, meta)
        data = engine.export_slot_state(REF, meta)
        assert data["grammar"]["history"] == [10, 11, 97]
        engine.import_slot_inactive(
            TARGET,
            dict(
                digest=receipt["digest"],
                role="generate",
                stream_id=2,
            ),
            data,
        )
        engine.activate_slot(TARGET, 1)
        dst = engine.slots.require(TARGET)
        assert (dst.position, dst.generated, dst.last_sampled_token) == (3, 3, 97)
        assert not dst.draft_ticket and not dst.draft_tokens
        assert dst.grammar_matcher.peek_forced_token() == 98
        ws = NativePreprocessWorkspace(torch.device("cpu"), 128)
        ws._ensure_penalty_bufs(1, 128, True)
        ws._publish_penalties([dst], 0, 128)
        assert ws._gen_counts_dev[0].sum().item() == 3
        assert dst.generated_token_counts == {10: 1, 11: 1, 97: 1}
        assert _next(engine, TARGET, 4).tokens == [98]
        ref = c.SlotRef(0, 3)
        fresh = replace(
            SPEC,
            ext=extension(
                engine.registry,
                "generation",
                "std.penalties",
                c.encode_std_penalties(1.1, 0.25, 0.5, 0),
            ),
        )
        engine.run_batch(c.StepSubmit(5, [c.ReleaseOp(REF), acquire(ref, fresh)]))
        st = engine.slots.require(ref)
        assert not st.generated_tokens and st.grammar_matcher is None
        ws._publish_penalties([st], 0, 128)
        assert not ws._gen_counts_dev.any() and not ws._prompt_bm_dev.any()
    finally:
        engine.close()


def test_shared_plan_retry_after_import_keeps_owner_only_masks():
    from vllm.keel.runtime.grammar import HybridGrammarSlots

    owner = SharedGrammarArena.create_owner(2, 2, 384, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    engines = []
    try:
        for rank, arena in enumerate((owner, peer)):
            engine = ToolEngine(
                rank=rank, tp_size=2, json_schema=True, vocab_size=384, forced_tokens=(123,)
            )
            engines.append(engine)
            engine.slots = HybridGrammarSlots(64)
            engine.select(plan(engine.offer(NONCE)))
            engine.slots.bind_grammar_arena(arena)
            raw = constraint(fmt=2, payload=b'{"type":"object"}', activation=0, trigger=())
            fields = extension(engine.registry, "generation", "std.constraint", raw)
            op = acquire(spec=replace(SPEC, ext=fields))
            engine.run_batch(c.StepSubmit(1, [op], batch(member())))
            history = [10, 123]
            meta = dict(history=history)
            receipt = engine.freeze_slot(REF, meta)
            engine.import_slot_inactive(
                TARGET,
                dict(digest=receipt["digest"], role="generate", stream_id=2),
                engine.export_slot_state(REF, meta),
            )
            engine.activate_slot(TARGET, 1)
            slot = engine.slots.require(TARGET)
            retry = c.RestoreOp(
                TARGET, 1, 1, 0, 1, slot.max_new_tokens, 7, 1,
                pending_token=123, history_tokens=history,
            )
            engine.slots.restore(retry, engine)
        leader, follower = (e.slots.require(TARGET) for e in engines)
        assert follower.grammar_matcher is None
        assert leader.grammar_matcher.device_plan() is None
        assert leader.grammar_matcher.accept_token(ord("}"))
    finally:
        for engine in engines:
            engine.close()
        peer.close()
        owner.close()


def test_shared_tp4_import_mask_and_cursor():
    owner = SharedGrammarArena.create_owner(4, 2, 128)
    arenas = [owner]
    engines = []
    try:
        arenas.extend(
            SharedGrammarArena.attach_follower(owner.spec, r) for r in range(1, 4)
        )
        agreements = []
        for rank, arena in enumerate(arenas):
            engine = ToolEngine(rank=rank, tp_size=4)
            engines.append(engine)
            engine.select(plan(engine.offer(NONCE)))
            engine.slots.bind_grammar_arena(arena)
            history = [7, 10, 10, 11, 97]
            seed(engine, [history])
            meta = dict(history=history)
            receipt = engine.freeze_slot(REF, meta)
            data = engine.export_slot_state(REF, meta)
            assert (data["grammar"] is None) == bool(rank)
            result = engine.import_slot_inactive(
                TARGET,
                dict(
                    digest=receipt["digest"],
                    role="generate",
                    stream_id=2,
                ),
                data,
            )
            agreements.append((receipt["agreement"], result["agreement"]))
            engine.activate_slot(TARGET, 1)
        assert len(set(agreements)) == 1
        for seq, token in enumerate((98, 99), 1):
            batches = [e.slots.shared_grammar_batch(seq, [TARGET]) for e in engines]
            full = mask(engines[0].slots.require(TARGET).grammar_matcher, 128)
            assert [b.masks.item() for b in batches] == full[0].tolist()
            for engine, arena in zip(engines, arenas, strict=True):
                state = engine.slots.require(TARGET)
                assert state.is_constraint_active()
                state.record_generated_token(token)
                arena.release(seq)
    finally:
        for engine in engines:
            engine.close()
        for arena in reversed(arenas):
            arena.close()


def grant(i, size=8192):
    return dict(buffer_id=9, generation=1, offset=i * size, byte_len=size)


def test_swmr_peer_loss_before_apply_ack_discards_local_freeze(tmp_path, monkeypatch):
    (tmp_path / "sitecustomize.py").write_text(
        """
import os
from vllm.keel.models.deepseek_v41.schema_plan import (
    CONSTRAINT_PLUGINS,
    TOOLS_CAPABILITY,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import register_engine

class Peer(DummyModelEngine):
    def elastic_phase(self, phase, params):
        result = super().elastic_phase(phase, params)
        if phase == "apply":
            os._exit(17)
        return result

register_engine("cut_peer", Peer.from_kwargs)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    options = dict(state_only=True, elastic_pd=True, forced_tokens=[13])
    owner = DummyModelEngine.from_kwargs(tp_size=2, **options)
    proxy = TpEngineProxy(
        "cut_peer", 2, options, direct_engine=owner, in_process_rank0=True,
        use_shm=True, rpc_timeout_s=30,
    )
    fd = create_sealed_memfd("lost-peer", 16384)
    try:
        proxy.select(plan(proxy.offer(NONCE)))
        proxy.attach_buffer(
            p.AuxBufferAttach(9, 1, "elastic-state-v1", 16384, RW), os.dup(fd)
        )
        proxy.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
        item = dict(slot_ref=asdict(REF), cut_meta=dict(history=[10, 13]),
                    grants=[grant(0), grant(1)])
        with pytest.raises((EOFError, ConnectionError)):
            proxy.migrate_batch("freeze_export_slots", [item])
        assert not owner.slots.require(REF).frozen
        assert os.pread(fd, 16384, 0) == bytes(16384)
        assert not proxy.health()[0]
        with pytest.raises(BrokenPipeError):
            proxy.migrate_batch("freeze_export_slots", [item])
    finally:
        proxy.shutdown(drain=False)
        os.close(fd)


def test_tp4_batch_abort_retry_and_publish():
    proxy = TpEngineProxy(
        "dummy",
        4,
        dict(state_only=True, elastic_pd=True, forced_tokens=[13, 14]),
        use_shm=False,
        in_process_rank0=True,
    )
    try:
        proxy.select(plan(proxy.offer(NONCE)))
        size = 8 * 8192
        fd = create_sealed_memfd("batch-cuts", size)
        try:
            proxy.attach_buffer(
                p.AuxBufferAttach(9, 1, "elastic-state-v1", size, RW), os.dup(fd)
            )
            items = []
            for i in range(2):
                ref = c.SlotRef(i, i + 1)
                out = proxy.run_batch(
                    c.StepSubmit(i + 1, [acquire(ref)], batch(member(ref=ref)))
                )
                assert out.results[0].tokens == [13]
                items.append(
                    dict(
                        slot_ref=asdict(ref),
                        cut_meta=dict(history=[10, 13]),
                        grants=[grant(i * 4 + j) for j in range(4)],
                    )
                )
            items[-1]["grants"][-1]["byte_len"] = 1
            with pytest.raises(ExtCallError):
                proxy.migrate_batch("freeze_export_slots", items)
            assert os.pread(fd, size, 0) == bytes(size)
            items[-1]["grants"][-1] = grant(7)
            receipts = proxy.migrate_batch("freeze_export_slots", items)
            targets = []
            for i, item in enumerate(items):
                rows = [r["items"][i] for r in receipts]
                targets.append(
                    dict(
                        slot_ref=asdict(c.SlotRef(i + 2, 1)),
                        manifests=[
                            dict(stream_id=i + 3, digest=row["digest"], role="generate")
                            for row in rows
                        ],
                        states=[
                            dict(grant=g, length=row["length"])
                            for g, row in zip(item["grants"], rows, strict=True)
                        ],
                    )
                )
            last = targets[-1]["manifests"][-1]
            saved = last["digest"]
            last["digest"] = "bad"
            with pytest.raises(ExtCallError):
                proxy.migrate_batch("import_slots_inactive", targets)
            last["digest"] = saved
            assert len(proxy.migrate_batch("import_slots_inactive", targets)) == 4
            activation = [dict(slot_ref=t["slot_ref"], owner_epoch=1) for t in targets]
            proxy.migrate_batch("activate_slots", activation)
            for i in range(2):
                step = batch(
                    member(p.StepAction.DECODE, ref=c.SlotRef(i + 2, 1), pos=1),
                    p.ExecMode.DECODE,
                    [13],
                )
                assert proxy.run_batch(c.StepSubmit(i + 3, [], step)).results[
                    0
                ].tokens == [14]
        finally:
            os.close(fd)
    finally:
        proxy.shutdown(drain=False)


def test_dsv_packed_cuts_match_individual_planes(dsv):
    ws = dsv.workspace
    cuts = []
    for i, g in enumerate([2, 3]):
        ref = c.SlotRef(i, i + 1)
        ops = [acquire(ref)]
        for kind in (0, 1):
            ops.append(
                c.MapPagesOp(
                    ref, kind, kind + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, [i]
                )
            )
        dsv.run_batch(c.StepSubmit(i + 1, ops))
        history = [10, 31 + i, 43 + i, 55 + i][: g + 1]
        dsv.slots.restore(
            c.RestoreOp(
                ref,
                1,
                g,
                0,
                g,
                8,
                SPEC.seed,
                g,
                pending_token=history[-1],
                history_tokens=history,
            ),
            dsv,
        )
        st = dsv.slots.require(ref)
        ws.rng_seed[i], ws.rng_counter[i] = -17 - i, 42 + i
        ws.update_engram_lookback(i, history[:g])
        for group in ("early", "late", "draft"):
            ws.advance_swa_range(i, group, 0, g)
        for ring in ws.swa_rings:
            ring[i].fill_(11 + i)
        for layer in ws.c2_layer_ids:
            ws.c2_pending_pos[layer][i] = g - 1 if g % 2 else -1
            ws.c2_pending_gate[layer][i].fill_(i + 1)
        cuts.append((st, dict(history=history)))
    for (st, meta), (sample, record) in zip(
        cuts, dsv.prepare_cut_batch(cuts), strict=True
    ):
        assert sample == meta["history"][-1]
        assert record == dsv.save_state(st, None, cut_meta=meta)

    stride = 1 << 20
    fd = create_sealed_memfd("packed-cuts", 2 * stride)
    dsv.attach_buffer(p.AuxBufferAttach(9, 1, "elastic-state-v1", 2 * stride, RW), fd)
    items = [
        dict(slot_ref=asdict(st.ref), cut_meta=meta, grants=[grant(i, stride)])
        for i, (st, meta) in enumerate(cuts)
    ]
    exported = dsv.elastic_control(
        dict(version=1, op="freeze_export_slots", items=items)
    )[0]["items"]
    dsv.run_batch(c.StepSubmit(3, [c.ReleaseOp(st.ref) for st, _ in cuts]))
    imports = []
    for i, result in enumerate(exported):
        maps = [
            dict(
                kind=k,
                region_id=k + 1,
                region_gen=1,
                first_page=0,
                write=True,
                pages=[2 + i],
            )
            for k in (0, 1)
        ]
        imports.append(
            dict(
                slot_ref=asdict(c.SlotRef(i, 4)),
                states=[dict(grant=grant(i, stride), length=result["length"])],
                manifests=[
                    dict(
                        stream_id=i + 3,
                        role="generate",
                        mappings=maps,
                        digest=result["digest"],
                    )
                ],
            )
        )
    request = dict(version=1, op="import_slots_inactive", items=imports)
    ws.rng_counter[0] = 999
    imports[1]["manifests"][0]["mappings"][0]["pages"] = [2]
    with pytest.raises(ValueError, match="still owned"):
        dsv.elastic_control(request)
    assert not len(dsv.slots) and dsv.last_stream == 2
    assert int(ws.rng_counter[0]) == 999
    imports[1]["manifests"][0]["mappings"][0]["pages"] = [3]
    dsv.elastic_control(request)
    for i, (_, meta) in enumerate(cuts):
        st = dsv.slots.require(c.SlotRef(i, 4))
        assert st.staged_inactive and st.last_sampled_token == meta["history"][-1]
        assert st.rng_state == int(ws.rng_counter[i]) == 42 + i
        assert int(ws.rng_seed[i]) == -17 - i
        assert not ws.draft_tokens[i].any()
        for ring in ws.swa_rings:
            assert (ring[i, :512] == 11 + i).all()


@pytest.mark.parametrize("size", [1, 64, 128])
def test_grant_batch_exact_resume(size):
    active_json = size == 128
    src = ToolEngine(size, json_schema=active_json)
    dst = ToolEngine(size, json_schema=active_json)
    stride = (1 << 20) if size == 128 else (256 << 10)
    capacity = size * stride * 2
    fd = create_sealed_memfd("cut-journals", capacity)
    try:
        for engine in (src, dst):
            engine.select(plan(engine.offer(NONCE)))
            engine.attach_buffer(
                p.AuxBufferAttach(9, 1, "elastic-state-v1", capacity, RW), os.dup(fd)
            )
        n = 16384 if size == 64 else 128
        histories = [
            [7] + [32 + i % 64] * (n - 4) + [10, 11, 97, 98] for i in range(size)
        ]
        if active_json:
            for i in range(size):
                length = 65536 if i < 16 else n
                histories[i] = [7, *b'{"x":"'] + [97 + i % 3] * (length - 6)
        refs = seed(src, histories, json_schema=active_json)
        items = []
        for i, ref in enumerate(refs):
            raw = json.dumps(dict(history=histories[i])).encode()
            assert os.pwrite(fd, raw, i * stride) == len(raw)
            items.append(
                dict(
                    slot_ref=asdict(ref),
                    grants=[grant(size + i, stride)],
                    cut_meta=dict(grant=grant(i, stride), length=len(raw)),
                )
            )
        start = perf_counter()
        exported = src.elastic_control(
            dict(version=1, op="freeze_export_slots", items=items)
        )[0]["items"]
        frozen = perf_counter()
        imports = [
            dict(
                slot_ref=item["slot_ref"],
                states=[dict(grant=item["grants"][0], length=row["length"])],
                manifests=[
                    dict(stream_id=i + 1, digest=row["digest"], role="generate")
                ],
            )
            for i, (item, row) in enumerate(zip(items, exported, strict=True))
        ]
        dst.elastic_control(dict(version=1, op="import_slots_inactive", items=imports))
        imported = perf_counter()
        dst.elastic_control(
            dict(
                version=1,
                op="activate_slots",
                items=[dict(slot_ref=asdict(ref), owner_epoch=1) for ref in refs],
            )
        )
        elapsed = (perf_counter() - start) * 1000
        print(
            f"B={size} g={n}..{max(map(len, histories)) - 1} "
            f"grant batch {elapsed:.2f} ms "
            f"freeze+export {(frozen - start) * 1000:.2f} "
            f"import {(imported - frozen) * 1000:.2f}"
        )
        for i, ref in enumerate(refs):
            st = dst.slots.require(ref)
            assert st.generated_tokens == histories[i][1:]
            g = len(histories[i]) - 1
            assert (st.position, st.rng_state, st.last_sampled_token) == (
                g,
                g,
                histories[i][-1],
            )
            assert st.rng_stream == src.slots.require(ref).rng_stream
            if active_json:
                assert st.grammar_tokens_accepted == g
                assert st.generated_token_counts[histories[i][-1]] == g - 6
                assert st.grammar_matcher.accept_tokens(b'"}') == 2
                assert st.grammar_matcher.accept_token(259)
                assert st.grammar_matcher.is_terminated()
            else:
                assert st.grammar_tokens_accepted == 2
                assert mask(st.grammar_matcher, 128).tolist() == [[0, 0, 0, 24]]
    finally:
        os.close(fd)
        src.close()
        dst.close()


def test_plain_decode_drain_and_resume():
    engine = DummyModelEngine.from_kwargs(state_only=True, elastic_pd=True)
    try:
        engine.select(plan(engine.offer(NONCE)))
        first = engine.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
        history = [10, *first.results[0].tokens]
        for pos in range(1, 4):
            history.extend(_next(engine, REF, pos + 1).tokens)
        meta = dict(history=history)
        receipt = engine.freeze_slot(REF, meta)
        data = engine.export_slot_state(REF, meta)
        engine.import_slot_inactive(
            TARGET,
            dict(
                role="generate",
                stream_id=2,
                digest=receipt["digest"],
            ),
            data,
        )
        engine.activate_slot(TARGET, 1)
        engine.thaw_slot(REF)
        assert _next(engine, TARGET, 5) == replace(
            _next(engine, REF, 6), slot_ref=TARGET
        )
    finally:
        engine.shutdown()


def test_swmr_cut_cannot_overtake_delayed_decode(monkeypatch):
    class DelayedOwner(DummyModelEngine):
        waiting = None

        def has_pending_step(self):
            return self.waiting is not None

        def submit_pipelined_steps_raw(self, raw, *, tracer=None):
            previous = self.drain_pipelined_step_raw()
            self.waiting = raw
            return previous

        def drain_pipelined_step_raw(self, *, tracer=None):
            if self.waiting is None:
                return []
            raw, self.waiting = self.waiting, None
            return super().submit_pipelined_steps_raw(raw, tracer=tracer)

    monkeypatch.setenv("KEEL_TP_SWMR_DEFERRED_CONFIRM", "1")
    monkeypatch.setenv("KEEL_TP_VERIFY_DIGEST", "0")
    cfg = dict(state_only=True, elastic_pd=True, forced_tokens=[13, 14, 15])
    owner = DelayedOwner.from_kwargs(tp_size=4, **cfg)
    proxy = TpEngineProxy(
        "dummy",
        4,
        cfg,
        direct_engine=owner,
        use_shm=True,
        in_process_rank0=True,
        rpc_timeout_s=60,
    )
    try:
        assert proxy.swmr_enabled
        proxy.select(plan(proxy.offer(NONCE)))
        proxy.set_output_limit(1 << 20)
        first = proxy.run_batch(c.StepSubmit(1, [acquire()], batch(member())))
        assert first.results[0].tokens == [13]
        for pos in (1, 2):
            step = batch(
                member(p.StepAction.DECODE, pos=pos), p.ExecMode.DECODE, [12 + pos]
            )
            raw = c.encode_step_submit(c.StepSubmit(pos + 1, [], step))
            done = proxy.submit_pipelined_steps_raw([raw])
            assert [c.decode_step_done(d).ticket for d in done] == (
                [] if pos == 1 else [2]
            )
        with pytest.raises(ValueError, match="pending TP tickets"):
            proxy.freeze_slot(REF, dict(history=[10, 13, 14]))
        assert not owner.slots.require(REF).frozen
        done = proxy.drain_pipelined_step_raw()
        assert c.decode_step_done(done[0]).results[0].tokens == [15]
        receipts = proxy.freeze_slot(REF, dict(history=[10, 13, 14, 15]))
        assert len(receipts) == 4
        assert {(r["C"], r["g"], r["pending"]) for r in receipts} == {(3, 3, 15)}
    finally:
        proxy.shutdown(drain=False)
