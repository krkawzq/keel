# SPDX-License-Identifier: Apache-2.0
"""Exercise the prefill journal with CPU logits and CUDA event doubles."""

import struct
from dataclasses import replace

import pytest
import torch

from tests.keel.helpers.contracts import extension
from tests.keel.helpers.coordinator import acquire, batch, member
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepMember,
)
from vllm.keel.models.deepseek_v41.sampling import (
    compute_token_logprob,
    sample_from_logits,
)
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace
from vllm.keel.runtime.extensions import SamplingParams, descriptor
from vllm.keel.runtime.slot_table import SlotState


class Device:
    """The model returns CPU logits. Only event waits may retire submitted work."""

    def __init__(self):
        self.trace = []
        self.ticket = 0

    def forward_trunk(self, input_ids, *args, **kwargs):
        self.ticket = int(input_ids[-1])
        self.trace.append(("launch", self.ticket))
        return torch.nn.functional.one_hot(input_ids.long(), 16).float(), None

    def compute_sharded_logits(self, hidden):
        return hidden

    def record_event(self):
        ticket = self.ticket
        self.trace.append(("record", ticket))

        class Event:
            def synchronize(inner):
                self.trace.append(("wait", ticket))

        return Event()


@pytest.fixture
def engine(monkeypatch):
    device = Device()
    empty = torch.empty

    def host_empty(*args, **kw):
        kw.pop("pin_memory", None)
        return empty(*args, **kw)

    monkeypatch.setattr(torch, "empty", host_empty)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: device)
    cfg = DeepSeekV41Config.from_dict(
        dict(
            vocab_size=16,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=1,
            index_topk=4,
        )
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        device="cuda",
        max_seqs=8,
        enable_draft=False,
        max_batch_tokens=16384,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg,
        max_seqs=8,
        max_batch_tokens=16384,
        device=torch.device("cpu"),
        include_draft=False,
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = device
    eng.kinds = []
    eng.select(
        dict(
            extensions=[
                descriptor("std.artifact_span", "member"),
                descriptor("vendor.deepseek_v41.prefill", "member", 24),
            ],
            execution=dict(
                page_tokens=64,
                modes=["prefill", "chunked_prefill"],
                max_members=8,
                max_rows=16384,
                supports_masked_padding=True,
            ),
            resources=dict(strict_graph_capture=False),
            generation=dict(max_top_logprobs=4),
            identity=dict(vocab_size=16),
            limits=dict(
                max_context_tokens=32768, max_prompt_tokens=16384, max_active_requests=8
            ),
            roles=["generate"],
        )
    )
    for slot in range(5):
        eng.slots.install(
            SlotState(
                slot,
                SamplingParams(),
                1,
                ref=c.SlotRef(slot, 1),
                prompt_len=1,
                logprobs=2,
            )
        )
    return eng


def submit(ticket, slot, *, ops=(), mode=p.ExecMode.PREFILL, ext=b"", pos=0):
    m = member(ref=c.SlotRef(slot, 1), pos=pos)
    step = batch(replace(m, ext_len=len(ext)), mode=mode, tokens=[ticket])
    return c.encode_step_submit(c.StepSubmit(ticket, list(ops), replace(step, ext=ext)))


def test_rejected_successor_does_not_inherit_predecessor_readback(engine):
    assert engine.submit_pipelined_steps_raw([submit(1, 0)]) == []
    receipts = engine.submit_pipelined_steps_raw([submit(2, 1, pos=2)])
    done = [c.decode_step_done(raw) for raw in receipts]
    assert [s.ticket for s in done] == [1, 2]
    assert done[0].results[0].tokens == [1]
    assert done[1].results[0].status == p.MemberStatus.FAULT
    assert engine.slots.get(1).position == 0
    assert not engine.has_pending_step()


@pytest.mark.parametrize("encode", [True, False])
def test_disjoint_launch_precedes_wait_and_preserves_order(engine, encode):
    raw = [submit(1, 0), submit(2, 1, mode=p.ExecMode.CHUNKED_PREFILL), submit(3, 2)]
    if encode:
        results = engine.run_batches_raw_pipelined(raw)
        for ticket, data in enumerate(results, 1):
            done = c.decode_step_done(data)
            assert done.ticket == ticket
            (result,) = done.results
            assert result.slot_ref == c.SlotRef(ticket - 1, 1)
            assert result.tokens == [ticket]
            assert result.finish_reason == p.FinishReason.LENGTH
            logits = torch.nn.functional.one_hot(torch.tensor(ticket), 16).float()
            lp = compute_token_logprob(logits, ticket, 2)
            assert result.scores == [c.ScoreEntry(lp.logprob, lp.top_logprobs)]
    else:
        assert engine.run_batches_raw_pipelined_no_encode(raw) is None
    assert engine.model.trace == [
        ("launch", 1),
        ("record", 1),
        ("launch", 2),
        ("record", 2),
        ("wait", 1),
        ("launch", 3),
        ("record", 3),
        ("wait", 2),
        ("wait", 3),
    ]
    for slot in range(3):
        st = engine.slots.get(slot)
        assert (st.position, st.producer, st.last_sampled_token) == (
            1,
            slot + 1,
            slot + 1,
        )
        assert st.finished and st.generated == 1
        assert engine.workspace.last_sampled_tokens[slot] == slot + 1


@pytest.mark.parametrize(
    "fence", ["same", "save", "restore", "release", "reset", "vision",
              "save_active", "restore_active", "release_active", "reset_active"]
)
def test_prefill_overlap_respects_slot_ownership(engine, fence):
    conflict = fence.endswith("_active")
    fence = fence.removesuffix("_active")
    ref = c.SlotRef(0 if conflict else 4, 1)
    ops = []
    ext = b""
    if fence == "save":
        ops = [
            c.SaveOp(
                ref,
                0,
                False,
                [c.SaveTarget(2, p.StorageMode.FIXED_PAGES, 0, 3, 1, 0, 0)],
            )
        ]
    elif fence == "restore":
        ops = [c.RestoreOp(ref, 1, 0, 0, 0, 1, 42, 0)]
    elif fence == "release":
        ops = [c.ReleaseOp(ref)]
    elif fence == "reset":
        ops = [acquire(c.SlotRef(0, 2) if conflict else c.SlotRef(5, 1))]
    elif fence == "vision":
        ext = extension(
            engine.registry,
            "member",
            "std.artifact_span",
            c.encode_std_artifact_spans([c.ArtifactSpan(bytes(16), 0, 1, 0, 1)]),
        )
    if fence == "same":
        engine.slots.get(0).prompt_len = 2
        first = batch(
            replace(member(), flags=0), mode=p.ExecMode.CHUNKED_PREFILL, tokens=[1]
        )
        raw = [c.encode_step_submit(c.StepSubmit(1, [], first)), submit(2, 0, pos=1)]
    else:
        raw = [submit(1, 0), submit(2, 1, ops=ops, ext=ext)]
    done = [c.decode_step_done(data) for data in engine.run_batches_raw_pipelined(raw)]
    assert [d.ticket for d in done] == [1, 2]
    if conflict or fence == "vision":
        assert engine.model.trace[:3] == [("launch", 1), ("record", 1), ("wait", 1)]
    else:
        assert engine.model.trace.index(("launch", 2)) < engine.model.trace.index(
            ("wait", 1)
        )
    if fence == "same":
        assert done[0].results[0].tokens == []
        assert done[1].results[0].committed_pos == 2
        assert done[1].results[0].tokens == [2]
    elif fence == "vision":
        assert done[1].results[0].status == p.MemberStatus.FAULT
    else:
        assert done[1].results[0].tokens == [2]
        if fence == "save":
            assert done[1].op_statuses[0].status == p.OpStatusKind.FAILED
        if fence == "reset" and conflict:
            assert done[1].op_statuses[0].status == p.OpStatusKind.FAILED
        elif fence == "reset":
            assert engine.slots.get(5) is not None
        if fence == "release":
            assert engine.slots.get(ref.slot) is None


def test_readback_lanes_preserve_tokens_temps_and_seeded_scores(engine):
    first = engine._next_prefill_staging()
    second = engine._next_prefill_staging()
    for lane, value in [(first, 7), (second, 11)]:
        lane.tokens[0] = value
        lane.temps[0] = value / 2
    st = SlotState(0, SamplingParams(temperature=0.75, top_p=0.9), 8)
    logits = torch.tensor([0.25, -1.5, 1.0, 0.5])
    expected, rng = sample_from_logits(logits, st, st.rng_stream)
    first.stage_custom(1, logits, st, 3)
    assert st.rng_stream == rng
    second.stage_custom(1, -logits, st, 0)
    tokens, scores = {}, {}
    first.unpack([2, 0], tokens, scores)
    assert tokens == {2: 7, 0: expected}
    assert scores[0][1] == compute_token_logprob(logits, expected, 3)
    assert first.temps[0] == 3.5
    assert engine._next_prefill_staging() is first
    assert second.tokens[0] == 11 and second.temps[0] == 5.5


def test_failed_successor_drains_prior_result_and_propagates(engine):
    with pytest.raises(ValueError, match="nonmonotone ticket"):
        engine.run_batches_raw_pipelined([submit(1, 0), submit(1, 1)])
    assert engine.slots.get(0).producer == 1
    assert engine.slots.get(1).position == 0


def test_fast_sampler_keeps_both_pending_tokens(engine, monkeypatch):
    to = torch.Tensor.to
    empty = torch.empty

    def host_transfer(tensor, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            return tensor.clone()
        return to(tensor, *args, **kwargs)

    def host_alloc(*args, **kwargs):
        if str(kwargs.get("device")) == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", host_transfer)
    monkeypatch.setattr(torch, "empty", host_alloc)
    for slot in (0, 1):
        engine.slots.get(slot).logprobs = None
    raw = [submit(1, 0), submit(2, 1)]
    done = [c.decode_step_done(data) for data in engine.run_batches_raw_pipelined(raw)]
    assert [d.results[0].tokens for d in done] == [[1], [2]]
    assert engine.model.trace.index(("launch", 2)) < engine.model.trace.index(
        ("wait", 1)
    )


def test_prefill_boundaries_overlap_and_step_done_matches_serial(engine):
    ext = extension(
        engine.registry,
        "member",
        "vendor.deepseek_v41.prefill",
        struct.pack("<IIQQ", 1, 0, 0, 0),
    )
    raw = [submit(1, 0, ext=ext), submit(2, 1, ext=ext)]
    actual = engine.run_batches_raw_pipelined(raw)
    assert engine.model.trace.index(("launch", 2)) < engine.model.trace.index(
        ("wait", 1)
    )
    for slot, data in enumerate(actual):
        m = member(ref=c.SlotRef(slot + 2, 1))
        step = batch(replace(m, ext_len=len(ext)), tokens=[slot + 1])
        request = c.StepSubmit(slot + 3, [], replace(step, ext=ext))
        serial = engine.run_batches_raw_pipelined([c.encode_step_submit(request)])
        original = c.decode_step_done(data)
        other = c.decode_step_done(serial[0])
        # Normalize only the ticket and slot identities of the second run.
        assert original == replace(
            other,
            ticket=slot + 1,
            results=[replace(other.results[0], slot_ref=c.SlotRef(slot, 1))],
        )


def test_retained_direct_handle_owns_its_readback(engine):
    pending = []
    for i in range(3):
        m = StepMember(i, InputSource.TOKENS, 0, 0, p.MEMBER_FLAG_SAMPLE, 0, 1)
        pending.append(
            engine.submit_step_async(
                StepBatch(p.ExecMode.PREFILL, members=[m], tokens=[i + 1])
            )
        )
    assert [engine.complete_step_async(handle)[0].tokens for handle in pending] == [
        [1],
        [2],
        [3],
    ]


def test_malformed_successor_retires_previous_ticket(engine):
    with pytest.raises(ValueError):
        engine.run_batches_raw_pipelined([submit(1, 0), b""])
    assert engine.slots.get(0).producer == 1


def test_retirement_error_still_finishes_launched_successor(engine):
    class Tracer:
        def begin_step(self, *, batch, engine):
            return batch.ticket

        def end_step(self, token, **kwargs):
            if token == 1:
                raise RuntimeError("failed trace")

    with pytest.raises(RuntimeError, match="failed trace"):
        engine.run_batches_raw_pipelined([submit(1, 0), submit(2, 1)], tracer=Tracer())
    assert engine.slots.get(1).producer == 2
    assert engine.slots.get(1).last_sampled_token == 2


def test_direct_completion_is_ordered_and_cannot_replay_a_reused_lane(engine):
    handles = []
    for slot in range(3):
        m = StepMember(slot, InputSource.TOKENS, 0, 0, p.MEMBER_FLAG_SAMPLE, 0, 1)
        step = StepBatch(p.ExecMode.PREFILL, members=[m], tokens=[slot + 1])
        handles.append(engine.submit_step_async(step))
    assert engine.complete_step_async(handles[-1])[0].tokens == [3]
    assert [engine.slots.get(i).generated for i in range(3)] == [1, 1, 1]
    assert engine.complete_step_async(handles[0])[0].tokens == [1]
    assert engine.slots.get(0).generated == 1


def test_shutdown_drains_direct_prefill_before_slot_clear(engine, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    st = engine.slots.get(0)
    m = StepMember(0, InputSource.TOKENS, 0, 0, p.MEMBER_FLAG_SAMPLE, 0, 1)
    handle = engine.submit_step_async(StepBatch(p.ExecMode.PREFILL, members=[m], tokens=[1]))
    engine.shutdown(drain=False)
    assert st.generated == 1
    assert engine.complete_step_async(handle)[0].tokens == [1]
    assert st.generated == 1


def test_map_op_touching_previous_slot_fences_disjoint_member(engine):
    op = c.MapPagesOp(
        c.SlotRef(0, 1),
        0,
        1,
        1,
        0,
        p.AccessRights(True, True),
        p.StorageMode.FIXED_PAGES,
        [1],
    )
    raw = [submit(1, 0), submit(2, 1, ops=[op])]
    first, second = map(c.decode_step_done, engine.run_batches_raw_pipelined(raw))
    assert engine.model.trace.index(("wait", 1)) < engine.model.trace.index(
        ("launch", 2)
    )
    assert first.results[0].tokens == [1] and second.results[0].tokens == [2]
    assert second.op_statuses[0].status == p.OpStatusKind.FAILED


def test_8k_and_16k_prefill_metadata_and_lookback(engine):
    raw = []
    for slot, rows in enumerate((8192, 16384)):
        engine.slots.get(slot).prompt_len = rows
        m = member(ref=c.SlotRef(slot, 1), length=rows)
        step = batch(m, tokens=[slot + 1] * rows)
        step = replace(step, physical_row_budget=rows)
        raw.append(c.encode_step_submit(c.StepSubmit(slot + 1, [], step)))
    done = [c.decode_step_done(data) for data in engine.run_batches_raw_pipelined(raw)]
    assert engine.model.trace.index(("launch", 2)) < engine.model.trace.index(
        ("wait", 1)
    )
    for slot, rows in enumerate((8192, 16384)):
        result = done[slot].results[0]
        assert (result.committed_pos, result.tokens) == (rows, [slot + 1])
        assert engine.workspace.engram_lookback[slot].tolist() == [slot + 1] * 3


def test_ops_and_empty_tickets_use_ticket_scoped_event_instead_of_retire(
    engine, monkeypatch
):
    events: list[str] = []
    retire_calls = 0

    def fake_record():
        ev = f"ev-{len(events)}"
        events.append(f"record:{ev}")
        return ev

    def fake_sync(token):
        assert token is not None
        events.append(f"sync:{token}")

    def fail_retire():
        nonlocal retire_calls
        retire_calls += 1
        raise AssertionError("device-wide retire() must not be called")

    monkeypatch.setattr(engine, "record_save_ops", fake_record)
    monkeypatch.setattr(engine, "sync_save_ops", fake_sync)
    monkeypatch.setattr(engine, "retire", fail_retire)

    # Ops-only ticket and empty barrier launch must both use ticket-scoped events.
    rel_submit = c.encode_step_submit(
        c.StepSubmit(1, [c.ReleaseOp(c.SlotRef(4, 1))], None)
    )
    dones = [
        c.decode_step_done(b)
        for b in engine.run_batches_raw_pipelined([rel_submit])
    ]
    assert [d.ticket for d in dones] == [1]
    finish_empty = engine._launch(c.StepSubmit(2, [], None), build_done=True)
    empty_done = finish_empty()
    assert empty_done.ticket == 2
    assert retire_calls == 0
    assert events == ["record:ev-0", "sync:ev-0", "record:ev-2", "sync:ev-2"]


def test_disjoint_release_ops_overlap_behind_inflight_prefill(engine):
    rel_only = c.encode_step_submit(
        c.StepSubmit(2, [c.ReleaseOp(c.SlotRef(4, 1))], None)
    )
    raw = [submit(1, 0), rel_only]
    dones = [c.decode_step_done(b) for b in engine.run_batches_raw_pipelined(raw)]
    assert [d.ticket for d in dones] == [1, 2]
    assert dones[0].results[0].tokens == [1]
    assert dones[1].op_statuses[0].status == p.OpStatusKind.OK
    assert engine.slots.get(4) is None
    assert engine._last_zero_sync_overlaps == 1


def test_same_slot_continuation_rejects_map_overwrite_in_depth2(engine):
    engine.slots.get(0).prompt_len = 128
    engine.slots.get(0).page_phys_tables[0] = [10, 11]
    first = batch(
        replace(member(ref=c.SlotRef(0, 1), pos=0, length=64), flags=0),
        mode=p.ExecMode.CHUNKED_PREFILL,
        tokens=[1] * 64,
    )
    overwrite_op = c.MapPagesOp(
        c.SlotRef(0, 1),
        0,
        0,
        1,
        0,
        p.AccessRights(True, True),
        p.StorageMode.FIXED_PAGES,
        [12],
    )
    raw = [
        c.encode_step_submit(c.StepSubmit(1, [], first)),
        submit(2, 1, ops=[overwrite_op]),
    ]
    engine.run_batches_raw_pipelined(raw)
    # Overwriting mapped page 0 on an active continuation slot must fence.
    assert engine.model.trace.index(("wait", 1)) < engine.model.trace.index(
        ("launch", 2)
    )


def test_coordinator_prefill_overlaps_disjoint_ops_only_preserves_ack_order(
    engine, monkeypatch
):
    """Coordinator routes disjoint Release/MapPages behind Prefill without pre-drain."""
    from types import SimpleNamespace

    from tests.keel.helpers.coordinator import session

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", "1")
    engine.kinds = []
    engine._loaded = True
    orig_offer = engine.offer

    def offer_with_depth2(session_id):
        saved_dev = engine.device
        engine.device = torch.device("cpu")
        try:
            off = orig_offer(session_id)
        finally:
            engine.device = saved_dev
        off["kv_kinds"] = []
        if not any(
            d.get("name") == "prefill_depth2" for d in off["extensions"]
        ):
            off["extensions"] = [
                *off["extensions"],
                descriptor("vendor.keel.prefill_depth2", "step", 0, "v1"),
            ]
        return off

    def fake_prepare_ranks(_purpose):
        engine._prepared = True
        return [
            dict(
                rank=0,
                gpu_uuid=None,
                mapped_region_bytes=0,
                post_prepare_free_bytes=1 << 30,
                preserved_kv=True,
                captured_shapes=[],
            )
        ]

    monkeypatch.setattr(engine, "load_weights", lambda: None)
    monkeypatch.setattr(engine, "offer", offer_with_depth2)
    monkeypatch.setattr(engine, "prepare_ranks", fake_prepare_ranks)
    orig_select = engine.select

    def select_preserving_slots(plan):
        saved = {s: engine.slots.get(s) for s in range(5)}
        orig_select(plan)
        for s, st in saved.items():
            if st is not None and engine.slots.get(s) is None:
                engine.slots.install(st)
        engine._attached_pools[0] = SimpleNamespace(
            kind=0,
            close=lambda: None,
            spec=SimpleNamespace(
                region_gen=1,
                slot_count=64,
                access=p.AccessRights(True, True),
                storage=p.CacheStorage.FIXED,
                coverage=p.Coverage.EVERY_PAGE,
            ),
        )

    monkeypatch.setattr(engine, "select", select_preserving_slots)

    with session(engine) as master:
        master.select()
        master.bind()
        master.activate()

        # 1) Disjoint ReleaseOp behind Prefill overlaps inside EngineCoordinator.
        pf1 = c.StepSubmit(
            1, [], batch(member(ref=c.SlotRef(0, 1), pos=0), tokens=[1])
        )
        rel2 = c.StepSubmit(2, [c.ReleaseOp(c.SlotRef(4, 1))], None)
        master.submit(pf1, rel2)
        d1 = master.pop()
        d2 = master.pop()
        assert [d1.ticket, d2.ticket] == [1, 2]
        assert d1.results[0].tokens == [1]
        assert d2.op_statuses[0].status == p.OpStatusKind.OK
        assert engine.slots.get(4) is None
        assert engine._last_zero_sync_overlaps >= 1

        # 2) Disjoint MapPagesOp behind Prefill also overlaps.
        prev_overlaps = engine._last_zero_sync_overlaps
        pf3 = c.StepSubmit(
            3, [], batch(member(ref=c.SlotRef(1, 1), pos=0), tokens=[2])
        )
        map4 = c.StepSubmit(
            4,
            [
                c.MapPagesOp(
                    c.SlotRef(3, 1),
                    0,
                    0,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    [7],
                )
            ],
            None,
        )
        master.submit(pf3, map4)
        d3 = master.pop()
        d4 = master.pop()
        assert [d3.ticket, d4.ticket] == [3, 4]
        assert d4.op_statuses[0].status == p.OpStatusKind.OK
        assert engine._last_zero_sync_overlaps > prev_overlaps

        # 3) Conflicting ReleaseOp on active Prefill slot MUST drain before executing.
        prev_overlaps = engine._last_zero_sync_overlaps
        pf5 = c.StepSubmit(
            5, [], batch(member(ref=c.SlotRef(2, 1), pos=0), tokens=[3])
        )
        rel6 = c.StepSubmit(6, [c.ReleaseOp(c.SlotRef(2, 1))], None)
        master.submit(pf5, rel6)
        d5 = master.pop()
        d6 = master.pop()
        assert [d5.ticket, d6.ticket] == [5, 6]
        assert d6.op_statuses[0].status == p.OpStatusKind.OK
        assert engine.slots.get(2) is None
        assert engine._last_zero_sync_overlaps == prev_overlaps
