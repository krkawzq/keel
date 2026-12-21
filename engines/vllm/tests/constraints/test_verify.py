# SPDX-License-Identifier: Apache-2.0
"""Draft and Verify bindings on a small, two-shard vocabulary."""

import threading
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
import pytest
import torch

from tests.keel.helpers.constraints import byte_vocab, names
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41.constraint_device import (
    DevicePlanBatch,
)
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing, _sampling_spans
from vllm.keel.models.deepseek_v41.step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
)
from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
from vllm.keel.runtime.grammar import (
    RING_MASK,
    RING_SLOTS,
    GrammarManager,
    GrammarSession,
    SharedVerifyGrammarArena,
    is_device_plan_slot,
)
from vllm.keel.runtime.slot_table import SlotState

_HOPPER = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 DEEPSEEK_V41 native extension and graph capture required",
)


def test_sampler_prefix_bounds_leave_peer_rows_and_physical_spans_intact():
    # Slots exit before proposal zero, after two tokens, or never. Padding
    # must not read out of bounds or turn into an extra active request.
    spans = torch.tensor(
        [[0, 5, 9], [5, 5, 41], [10, 4, 80], [14, 1, 23], [15, 0, 0]],
        dtype=torch.int32,
    )
    hints = torch.tensor(
        [10, -2, -2, -2, -2, -1, -1, -1, -4, -4, -1, 7, -1, 55, -1],
        dtype=torch.int32,
    )
    sampled = _sampling_spans(spans, hints)
    assert sampled[:, 1].tolist() == [1, 3, 4, 1, 0]
    assert spans[:, 1].tolist() == [5, 5, 4, 1, 0]
    assert torch.equal(sampled[:, ::2], spans[:, ::2])


@pytest.mark.gpu
@_HOPPER
def test_filtered_verify_stops_at_valid_delimiter_and_keeps_full_peer():
    from vllm.keel.models.deepseek_v41.ops import verify_accept_filtered

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    # A greedy delimiter would be accepted if the tail leaked into sampling.
    # The two unproposed rows carry deliberately different high scores.
    spans = ints([[0, 5, 10], [5, 5, 20], [10, 5, 30]])
    hints = ints([-1, -2, -2, -2, -2, -1, -1, -1, -4, -4] + [-1] * 5)
    drafts = ints([[34, 2, 3, 4, 0], [65, 66, 34, 7, 0], [11, 12, 13, 14, 0]])
    logits = torch.zeros((15, 2048), device="cuda")
    targets = ints([34, 2, 3, 4, 5, 65, 66, 34, 7, 8, 11, 12, 13, 14, 15])
    logits.scatter_(1, targets.long()[:, None], 12.0)
    accepted = ints([-1] * 3)
    bonus = ints([-1] * 3)
    verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=logits,
        query_spans=_sampling_spans(spans, hints),
        draft_tokens=drafts,
        draft_includes_bonus=True,
        device_req_count=ints([3]),
        accepted_counts_out=accepted,
        next_tokens_out=bonus,
    )
    assert accepted.tolist() == [0, 2, 4]
    assert bonus.tolist() == [34, 34, 15]


def _program():
    # 37 pushes the object frame. State 1 with that frame selects row 3
    # (token 70), then the pop leaves state 1 accepting only EOS.
    return Plan(
        masks=np.asarray([[0, 32, 0, 0], [2, 0, 0, 0], [0, 0, 64, 0]], dtype=np.int32),
        mask_ids=np.asarray([0, 1, 1, 2], dtype=np.int32),
        offsets=np.asarray([0, 1, 1, 1, 2], dtype=np.int32),
        tokens=np.asarray([37, 70], dtype=np.int32),
        targets=np.asarray([1, 1], dtype=np.int32),
        defaults=np.full(4, -1, dtype=np.int32),
        effects=np.asarray([(2 << 16) | (1 << 8), 1], dtype=np.int32),
        contexts=np.asarray([0, 3, 0, 0], dtype=np.int32),
    )


def _slot(index, plan, *, pending=False):
    vocab = Vocab([bytes([i]) for i in range(128)])
    options = (
        dict(
            activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            trigger_token_ids=(37, 70),
            bound_token_id=15,
        )
        if pending
        else {}
    )
    return SlotState(
        index,
        SamplingParams(),
        16,
        grammar_matcher=GrammarSession(plan, vocab, **options),
    )


@pytest.mark.gpu
@_HOPPER
def test_draft_upload_tracks_active_prefix_and_hint_changes():
    from vllm.keel.models.deepseek_v41.constraint_device import _native_dso
    from vllm.keel.models.deepseek_v41.workspace import copy_host_mirror
    from vllm.keel.runtime.constraint_device import DevicePlanBatch as Bindings

    uploads = []

    def upload(dst, src):
        uploads.append(src.numel())
        copy_host_mirror(dst, src)

    batch = Bindings(
        4, torch.device("cuda"), hints=True,
        native_dso=_native_dso(), copy_host_mirror=upload,
    )
    plan = _program()
    active = _slot(0, plan)
    idle = [_slot(i, plan, pending=True) for i in range(1, 4)]
    assert batch.prepare([active, *idle])
    assert uploads == [12, 1]
    assert batch.forced_tables[0].item() != 0
    batch.retire()
    uploads.clear()
    assert batch.prepare([active])
    assert not uploads
    assert active.grammar_matcher.accept_token(37)
    assert batch.prepare([active])
    assert uploads == [12]
    assert batch.requests[0, 8].item() == 1
    active.banned_tokens = (1, 37, 70)
    assert batch.prepare([active])
    assert not batch.forced_tables.any()
    assert batch.prepare([*idle, active])
    assert batch.device_rows == {3}
    assert not batch.requests[:3].any()
    assert not batch.prepare(idle)
    assert not batch.requests.any()
    assert not batch.device_rows


@pytest.mark.gpu
@_HOPPER
def test_draft_bindings_detach_slots_and_select_plan_members():
    device = torch.device("cuda")
    bindings = DevicePlanBatch(3, device)
    plan = _program()
    ref = weakref.ref(plan)
    pending = _slot(2, plan, pending=True)
    active = _slot(1, plan)
    assert bindings.prepare([pending, active])
    masks = torch.empty((3, 2), dtype=torch.int32, device=device)
    flags = torch.ones(3, dtype=torch.uint8, device=device)
    spans = torch.tensor(
        [[0, 1, 0], [1, 1, 0], [2, 1, 0]], dtype=torch.int32, device=device
    )
    drafts = torch.zeros((3, 1), dtype=torch.int32, device=device)
    forced = torch.empty(3, dtype=torch.int32, device=device)

    def anchors(begin):
        flags.zero_()
        bindings.rollout(spans, drafts, masks, flags, forced, begin)
        bindings.retire()

    anchors(0)
    assert bindings.prepare([pending, active])
    anchors(0)
    assert flags.tolist() == [0, 1, 0]
    assert masks[1].tolist() == [0, 32]

    assert pending.grammar_matcher.accept_token(15)
    assert bindings.prepare([active, pending])
    assert bindings.has_host and bindings.device_rows == {0}
    assert active.grammar_matcher.accept_token(37)
    assert bindings.prepare([active])
    del pending, active, plan
    assert ref() is None
    anchors(64)
    assert not bindings.prepare([])
    assert flags.tolist() == [1, 0, 0]
    assert masks[0].tolist() == [64, 0]


@pytest.mark.gpu
@_HOPPER
@pytest.mark.parametrize("begin", [0, 64])
def test_ragged_verify_graph_rebinds_both_mask_sources(begin):
    device = torch.device("cuda")
    ring = VerifyMaskRing(3, 64)
    aux = torch.cuda.Stream()
    controls = FusedSamplingBuffers(device, 128, begin, 64, 4, 10, mask_ring=ring)
    spans = torch.tensor(
        [[0, 3, 50], [3, 1, 1], [4, 2, 4]], dtype=torch.int32, device=device
    )
    drafts = torch.tensor(
        [[37, 70, 0], [0, 0, 0], [12, 0, 0]], dtype=torch.int32, device=device
    )
    row_count = torch.tensor([6], dtype=torch.int32, device=device)

    def run():
        controls.start_verify_rollout(aux, spans, drafts, live_rows=row_count)
        controls.stage_verify(-1, 1, row_count, aux)

    plan = _program()
    first = _slot(1, plan)
    second = _slot(2, _program())
    pending = _slot(0, plan, pending=True)
    assert second.grammar_matcher.accept_token(37)
    shard = slice(begin // 32, begin // 32 + 2)
    try:
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        assert controls.prepare_device_verify([first, pending, second])
        graph.replay()
        controls.retire_device_verify()
        assert controls.grammar_active_dev[:6].tolist() == [1, 1, 1, 0, 1, 0]
        assert (
            controls.grammar_bitmask_dev[[0, 1, 2, 4]].tolist()
            == plan.masks[[0, 2, 1, 2], shard].tolist()
        )
        assert controls.any_grammar_active_dev.item() == 1

        assert controls.forced_tokens_dev[:6].tolist() == [37, 70, 1, -1, 70, -1]
        assert controls.any_unforced_row_dev.item() == 1
        # A bound trigger uses a host cursor while its neighbor stays on device.
        assert pending.grammar_matcher.accept_token(15)
        assert not controls.prepare_device_verify([first, pending])
        assert controls.device_rows == {0}
        ring.arm_verify_overlap(1, [pending], [1], begin, 64)
        seq = ring.stage([first, pending], [[12, 37, 70], [15]], controls.device_rows)
        assert seq == 1
        controls.prepare_stage(seq, 4)
        row_count.fill_(4)
        graph.replay()
        controls.retire_device_verify()
        assert controls.grammar_active_dev[:4].tolist() == [1, 1, 1, 1]
        assert (
            controls.grammar_bitmask_dev[:4].tolist()
            == plan.masks[[0, 2, 1, 0], shard].tolist()
        )
        assert controls.forced_tokens_dev[:4].tolist() == [37, 70, 1, 37]

        # A shortened Verify must clear vacated rows and use global hints.
        row_count.fill_(1)
        assert controls.prepare_device_verify([second])
        spans[0, 1] = 1
        graph.replay()
        controls.retire_device_verify()
        assert controls.grammar_active_dev[:6].tolist() == [1, 0, 0, 0, 0, 0]
        assert controls.grammar_bitmask_dev[0].tolist() == plan.masks[2, shard].tolist()

        assert controls.forced_tokens_dev[0].item() == 70
        assert controls.any_unforced_row_dev.item() == 0
        second.banned_tokens = (70,)
        assert controls.prepare_device_verify([second])
        graph.replay()
        controls.retire_device_verify()
        assert controls.forced_tokens_dev[0].item() == -1
        assert controls.any_unforced_row_dev.item() == 1
        assert not controls.prepare_device_verify([])
        controls.set_active(False)
        graph.replay()
        assert not controls.grammar_active_dev.any()
        assert controls.any_grammar_active_dev.item() == 0
    finally:
        ring.close()


def test_stack_window_checks_pop_budget_before_binding():
    from dataclasses import replace

    slot = _slot(0, replace(_program(), effects=np.array([6, 1], np.int32)))
    assert slot.grammar_matcher.device_plan(4) is not None
    assert slot.grammar_matcher.device_plan(5) is None


def test_overlap_keeps_full_stack_across_two_individually_safe_windows():
    from dataclasses import replace

    plan = replace(_program(), effects=np.array([(2 << 16) | 256, 4], np.int32))
    session = _slot(0, plan).grammar_matcher
    assert session.device_plan(10) is None
    assert session.overlap_plan(5, 5) == (plan, 0, 0)
    assert session.overlap_plan(8, 5) is None
    assert _slot(1, plan, pending=True).grammar_matcher.overlap_plan(5, 5) is None

    wide = replace(plan, effects=np.array([(2 << 16) | (4 << 8), 4], np.int32))
    assert _slot(0, wide).grammar_matcher.overlap_plan(5, 5) is None


def test_gate_switch_does_not_share_forced_validity():
    from vllm.keel.models.deepseek_v41.constraint_device import preview_bans
    from vllm.keel.runtime.grammar import OverlappedSoMaskRing

    program = _program()
    states = [_slot(i, program) for i in range(5)]
    gate = ControlGateSpec(0, (37, 70), (0, 2), ((0, 0, 1),))
    states[1].control_gate_spec = gate
    states[3].banned_tokens = (70,)
    assert states[1].dynamic_banned_tokens() == ()
    assert 70 in preview_bans(states[1])
    ring = OverlappedSoMaskRing(10, 4, 5, pin_memory=False)
    try:
        buf = ring.arm_verify_overlap(1, states, [2] * 5, 0, 128)
        buf.pinned_draft_in[:, 0] = 37
        buf.draft_ready_seq.fill_(1)
        buf.worker.result(timeout=3)
        assert buf.error is None
        assert buf.forced_tokens_pin[1::2].tolist() == [70, -1, 70, -1, 70]
        assert all(st.grammar_matcher.peek_forced_token() == 37 for st in states)
    finally:
        ring.close()


@pytest.mark.parametrize("temp", [0.0, 0.6])
def test_empty_support_is_per_member_and_stops_at_first_rejection(temp):
    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.sampling import (
        sample_from_logits,
        sample_from_logits_batch,
    )

    logits = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    params = SamplingParams(temperature=temp)
    slots = [
        SlotState(0, params, 8, banned_tokens=(0, 1, 2)),
        SlotState(1, params, 8, banned_tokens=(0, 1)),
    ]
    assert sample_from_logits(logits[0], slots[0], 42)[0] == -1
    assert sample_from_logits_batch(logits, slots, [42, 43])[0] == [-1, 2]
    accepted = torch.empty(2, dtype=torch.int32)
    tokens = torch.empty_like(accepted)
    ops.verify_accept_filtered(
        hx_handle=-1, tp=1, target_logits=logits.repeat(2, 1),
        query_spans=torch.tensor([[0, 2, 0], [2, 2, 0]], dtype=torch.int32),
        draft_tokens=torch.tensor([[0], [2]], dtype=torch.int32),
        temperatures=torch.full((2,), temp), draft_temperatures=torch.zeros(2),
        accepted_counts_out=accepted, next_tokens_out=tokens,
        grammar_bitmask=torch.tensor([[4], [0], [4], [0]], dtype=torch.int32),
        bitmask_per_row=True,
    )
    assert accepted.tolist() == [0, 1]
    assert tokens.tolist() == [2, -1]


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_compact_scores_across_empty_and_equal_shards(tp):
    from vllm.keel.models.deepseek_v41.sampling import _merge_scores, _score_shard

    gen = torch.Generator().manual_seed(1203)
    logits = torch.randn(17, 64 * tp, generator=gen)
    logits[0, :64] = -torch.inf
    logits[1, [2, 66]] = 9
    choices = torch.arange(17)[:, None] * 5
    expected = logits.log_softmax(1)
    for k in (1, 3, 20):
        parts = torch.stack([
            _score_shard(shard, choices, rank, k)
            for rank, shard in enumerate(logits.chunk(tp, dim=1))
        ], dim=1)
        scores = _merge_scores(parts, k)
        assert scores[1].top_logprobs[0][0] == 2
        for row, score in enumerate(scores):
            assert score.logprob == pytest.approx(
                float(expected[row, choices[row, 0]]), abs=2e-6
            )
            assert [v for _, v in score.top_logprobs] == pytest.approx(
                expected[row].topk(k).values.tolist(), abs=2e-6
            )
            for token, value in score.top_logprobs:
                assert value == pytest.approx(float(expected[row, token]), abs=2e-6)


def test_penalty_rows_rebind_and_restore():
    from vllm.keel.models.deepseek_v41.sampling import NativePreprocessWorkspace

    ws = NativePreprocessWorkspace(torch.device("cpu"), 128)
    params = SamplingParams(repetition_penalty=1.2, frequency_penalty=0.5)
    states = [SlotState(i, params, 32) for i in range(3)]

    def check(batch, begin=0):
        ws._ensure_penalty_bufs(len(batch), 64, True)
        ws._publish_penalties(batch, begin, 64)
        for row, state in enumerate(batch):
            assert ws._gen_counts_dev[row].tolist() == [
                state.generated_token_counts.get(t, 0) for t in range(begin, begin+64)
            ]
            bits = sum(1 << (i-begin) for i in state.prompt_token_ids if begin <= i < begin+64)
            assert int.from_bytes(ws._prompt_bm_dev[row].numpy().tobytes(), "little") == bits

    for i, state in enumerate(states):
        state.record_prompt_tokens([2+i, 40, 75], 3)
        state.record_generated_token(i)
    check(states)
    for _ in range(3):
        states[1].record_generated_token(9)
    check(states)
    check(states[:1])
    check(states[::-1])
    check(states, 64)
    states[1] = SlotState(1, params, 32)
    check(states)


@pytest.mark.gpu
@_HOPPER
def test_replay_pins_evicted_gate_tables_and_clears_shrunk_bindings():
    n = 12
    device = torch.device("cuda")
    masks = np.zeros((n, 4), dtype=np.int32)
    masks[:, 0] = 1 << np.arange(3, n + 3)
    program = Plan(
        masks, np.arange(n, dtype=np.int32), np.arange(n + 1, dtype=np.int32),
        np.arange(3, n + 3, dtype=np.int32), np.arange(1, n + 1, dtype=np.int32) % n,
        np.full(n, -1, dtype=np.int32),
    )
    states = [_slot(i, program) for i in range(n)]
    for i in range(n):
        states[i].banned_tokens = (3 + i,)
    bindings = DevicePlanBatch(n, device, hints=True)
    spans = torch.tensor([[i, 1, 0] for i in range(n)], dtype=torch.int32, device=device)
    drafts = torch.zeros((n, 1), dtype=torch.int32, device=device)
    out = torch.empty((n, 4), dtype=torch.int32, device=device)
    active = torch.zeros(n, dtype=torch.uint8, device=device)
    forced = torch.full((n,), -1, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        bindings.rollout(spans, drafts, out, active, forced, 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    ref = weakref.ref(program)
    with torch.cuda.stream(stream):
        assert bindings.prepare(states)
        graph.replay()
        bindings.retire()
        before = forced.clone()
        assert bindings.prepare(states[1:2])
        del states, program
        assert ref() is None
        active.zero_()
        graph.replay()
        bindings.retire()
        assert not bindings.prepare([])
        assert not bindings.requests.any() and not bindings.forced_tables.any()
        assert before.tolist() == [-1] + [3] * (n - 1)
        assert active.tolist() == [1] + [0] * (n - 1)
        assert forced[0].item() == 3


def test_shared_anchor_preserves_independent_draft_tails():
    from vllm.keel.runtime.grammar import OverlappedSoMaskRing

    plan = _program()
    states = [_slot(i, plan) for i in range(4)]
    ring = OverlappedSoMaskRing(12, 4, 4, pin_memory=False)
    try:
        buf = ring.arm_verify_overlap(1, states, [3] * 4, 0, 128)
        buf.pinned_draft_in[:, :2] = torch.tensor(
            [[37, 70], [38, 70], [37, 71], [37, 70]]
        )
        buf.draft_ready_seq.fill_(1)
        buf.worker.result(timeout=3)
        assert buf.error is None
        assert buf.forced_tokens_pin.tolist() == [
            37, 70, 1, 37, -1, -1, 37, 70, -1, 37, 70, 1
        ]
        assert all(st.grammar_matcher.peek_forced_token() == 37 for st in states)
    finally:
        ring.close()


def _verify_rings(stack, tp, capacity=2):
    width = 128 // tp
    arenas = [None]
    if tp > 1:
        owner = SharedVerifyGrammarArena.create_owner(
            tp, capacity, capacity * 6, 128, pin_memory=False
        )
        stack.callback(owner.close)
        arenas = [owner]
        for rank in range(1, tp):
            peer = SharedVerifyGrammarArena.attach_follower(
                owner.spec, rank, pin_memory=False
            )
            stack.callback(peer.close)
            arenas.append(peer)
    rings = []
    for arena in arenas:
        ring = VerifyMaskRing(capacity, width, pin_memory=False, shared_arena=arena)
        stack.callback(ring.close)
        rings.append(ring)
    return rings


def _draft_states(rank):
    plan = _program()
    return [
        SlotState(
            i,
            SamplingParams(),
            16,
            ref=c.SlotRef(i, 1),
            draft_ticket=42,
            constraint={"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE},
            grammar_matcher=None if rank else _slot(i, plan).grammar_matcher,
        )
        for i in range(2)
    ]


def test_draft_anchor_layout_reuses_indices_but_reads_current_masks():
    from vllm.keel.models.deepseek_v41.spec_mtp import _DraftGrammarBuffers

    with ExitStack() as stack:
        ring = _verify_rings(stack, 1)[0]
        grammar = _DraftGrammarBuffers(torch.device("cpu"), 2, 128, ring)
        for seq, widths in enumerate(([1, 2], [1, 2], [2, 1]), start=1):
            source = ring.slot_for(seq)
            source.row_mask_pin.zero_()
            source.row_mask_pin[1 + widths[0]] = 1
            source.bitmask_pin[1 + widths[0]].fill_(seq)
            grammar.prepare(source, widths, seq)
            assert (grammar.slot.item(), grammar.seq.item()) == (seq & RING_MASK, seq)
            assert grammar.active.tolist() == [0, 1]
            assert grammar.masks[1].tolist() == [seq] * 4
            grammar.prepare(None, widths, 0)
            assert (grammar.slot.item(), grammar.seq.item()) == (RING_SLOTS, 0)
            assert not grammar.active.any()


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "json_object"},
        {"type": "json_schema", "payload": '{"type":"object"}'},
        names("search", prefilled=False),
    ],
)
def test_plan_probe_matches_owner_and_keeps_trigger_cursors_independent(spec):
    with ExitStack() as stack:
        owner = GrammarManager(byte_vocab())
        peer = GrammarManager(byte_vocab())
        stack.callback(owner.close)
        stack.callback(peer.close)
        spec = dict(
            spec, activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            trigger_token_ids=(42, 43),
        )
        a = owner.create_session(spec)
        b = peer.try_create_device_plan_session(spec)
        other = peer.try_create_device_plan_session(spec)
        assert b is not None and other is not None
        assert is_device_plan_slot(SlotState(0, SamplingParams(), 8, grammar_matcher=b))
        for session in (a, b):
            assert session.device_plan() is None
            assert session.accept_tokens([42, 43]) == 2
            assert session.device_plan() is not None
        assert not other.is_constrained()
        assert torch.equal(owner.fill_batch([a]).masks, peer.fill_batch([b]).masks)
        regex = {"type": "regex", "payload": "["}
        assert peer.try_create_device_plan_session(regex) is None


def test_replica_warmup_links_both_tool_policies_without_host_cursors():
    gm = GrammarManager(byte_vocab())
    try:
        gm.warmup(replica_only=True)
        gm.finish_warmup()
        assert gm.has_cached_constraint({"type": "json_object"})
        for parallel in ("true", "false"):
            spec = names("read", "search")
            spec["payload"] = spec["payload"].replace(
                '"parallel": false', f'"parallel": {parallel}'
            )
            plan = gm.prefetch_device_plan(spec).result(timeout=5)
            session = gm.try_create_device_plan_session(spec)
            assert session.device_plan()[0] is plan
    finally:
        gm.close()


def test_shared_plan_bitmap_effect_changes_guarded_singleton_across_shards():
    from vllm.keel.models.deepseek_v41.constraint_plan import (
        BitmapPlanExt,
        encode_bitmap_effect,
    )

    bitmap = BitmapPlanExt(
        guards_m0=np.array([1, 0], np.uint64),
        guards_m1=np.array([0, 1], np.uint64),
        guards_a0=np.zeros(2, np.uint64),
        effects_clr=np.array([0, 1], np.uint64),
        effects_set=np.array([1, 0], np.uint64),
        edge_guards=np.array([0, 1], np.int32),
        g_offsets=np.array([0, 2], np.int32),
        g_words=np.array([1, 2], np.int32),
        g_bits=np.array([32, 64], np.uint32),
        g_guards=np.array([0, 1], np.int32),
    )
    plan = Plan(
        masks=np.zeros((1, 4), np.int32),
        mask_ids=np.zeros(1, np.int32),
        offsets=np.array([0, 2], np.int32),
        tokens=np.array([37, 70], np.int32),
        targets=np.zeros(2, np.int32),
        defaults=np.array([-1], np.int32),
        effects=np.array([encode_bitmap_effect(i) for i in range(2)], np.int32),
        bitmap=bitmap,
    )
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        shards = []
        for rank, ring in enumerate(rings):
            st = _draft_states(rank)[0]
            if not rank:
                st.set_grammar_matcher(_slot(0, plan).grammar_matcher)
            seq, masks, active, forced = ring.sync_fill_shared(
                [st], [[0, 37, 70, 70]], rank * 32, 32
            )
            assert active.tolist() == [1, 1, 1, 0]
            assert forced.tolist() == [37, 70, 37, -1]
            shards.append(masks[:3].clone())
            ring.acknowledge_retired(seq)
        assert torch.cat(shards, dim=1).tolist() == [
            plan.mask(0, seen).tolist() for seen in (0, 1, 0)
        ]


def test_anchor_cache_does_not_retain_reusable_scratch():
    session = _slot(0, _program()).grammar_matcher
    rows = torch.empty((2, 4), dtype=torch.int32)
    assert session.fill_anchor(rows, 0) == 37
    rows[0].zero_()
    assert session.fill_anchor(rows, 1) == 37
    assert rows[1].tolist() == [0, 32, 0, 0]
    assert session.accept_token(37)
    assert session.fill_anchor(rows, 1) == 70
    assert rows[1].tolist() == [0, 0, 64, 0]


def test_cached_anchor_shard_preserves_global_stats_and_untouched_rows():
    session = _slot(0, _program()).grammar_matcher
    assert session.prepare_next_mask()
    for begin, word in ((0, 0), (32, 32), (96, 0)):
        masks = torch.full((3, 1), -1, dtype=torch.int32)
        batch = GrammarSession.fill_batch(
            [session], masks, row_indices=[1], vocab_begin=begin, local_w=32
        )
        assert masks[:, 0].tolist() == [-1, word, -1]
        assert batch.popcount[1] == batch.active[1] == 1
        assert batch.forced[1] == 37
    assert session.accept_token(37)
    assert GrammarSession.fill_batch([session]).forced.tolist() == [70]


def test_singleton_mismatch_prunes_only_the_rejected_verify_tail():
    states = _draft_states(0)
    blocks = [[0, 36, 70], [0, 37, 70]]
    buffers = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 128, 2, 6)
    buffers.fill_masks(states, [blocks[1], blocks[1]])
    buffers.fill_masks(states, blocks)
    expected = [37, -1, -1, 37, 70, 1]
    assert buffers.forced_tokens_dev.tolist() == expected
    assert buffers.grammar_active_dev.tolist() == [1, 0, 0, 1, 1, 1]
    assert all(st.grammar_matcher.peek_forced_token() == 37 for st in states)
    buffers.fill_masks([states[0], SlotState(1, SamplingParams(), 8)])
    assert buffers.forced_tokens_dev[:2].tolist() == [37, -1]
    assert buffers.grammar_active_dev[:2].tolist() == [1, 0]
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            seq, _, active, forced = ring.sync_fill_shared(
                _draft_states(rank), blocks, rank * 32, 32
            )
            assert forced.tolist() == expected
            assert active.tolist() == [1, 0, 0, 1, 1, 1]
            ring.acknowledge_retired(seq)


def test_four_shard_sync_plan_rollout_matches_cursor_and_keeps_anchor():
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        states = [_draft_states(rank) for rank in range(4)]
        blocks = [[0, 37, 70, 1], [0, 37, 71, 1]]
        shards = []
        for rank, ring in enumerate(rings):
            seq, masks, active, forced = ring.sync_fill_shared(
                states[rank], blocks, rank * 32, 32
            )
            assert active.tolist() == [1, 1, 1, 0, 1, 1, 0, 0]
            assert forced.tolist() == [37, 70, 1, -1, 37, 70, -1, -1]
            shards.append(masks.clone())
            ring.acknowledge_retired(seq)
        actual = torch.cat(shards, dim=1)
        for i, block in enumerate(blocks):
            live = states[0][i].grammar_matcher
            preview = live.fork()
            expected = torch.empty((1, 4), dtype=torch.int32)
            for k, token in enumerate(block[1:]):
                assert preview.fill_next_token_bitmask(expected)
                assert torch.equal(actual[4 * i + k], expected[0])
                if not preview.accept_token(token):
                    break
            assert live.peek_forced_token() == 37


@pytest.mark.parametrize("mode", ["ban", "dynamic", "transition"])
def test_pruned_suffix_does_not_poison_identical_peer_cursor(mode):
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        gate = {
            "ban": None,
            "dynamic": ControlGateSpec(0, (37,), (1,), ()),
            "transition": ControlGateSpec(0, (37,), (0, 0), ((0, 0, 1),)),
        }[mode]
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            states[1] = SlotState(
                1, SamplingParams(), 16, ref=c.SlotRef(1, 1),
                constraint=states[0].constraint,
                grammar_matcher=states[1].grammar_matcher,
                banned_tokens=(37,) if mode == "ban" else (),
                control_gate_spec=gate,
            )
            assert ring.stage(
                states, [[0, 37, 70], [0, 37, 70]],
                input_source_flags=[INPUT_SRC_TOKENS] * 2,
                vocab_begin=rank * 32, local_w=32,
            ) == 1
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.source_active[12:18].tolist() == [1, 1, 1, 1, 0, 0]
            assert ring.forced.tolist()[:3] == [37, 70, 1]
            assert ring.forced.tolist()[4:] == [-1, -1]


@pytest.mark.parametrize("source", ["suffix", "early", "late"])
def test_shared_string_prefix_maps_only_complete_self_loops_to_anchor(source):
    from vllm.keel.models.deepseek_v41.schema_plan import SchemaProgram, _Compiler

    vocab = Vocab(
        [bytes([i]) for i in range(128)],
        eos_id=127, dsml_id=126, think_start_id=125, think_end_id=124,
    )
    rule = _Compiler({"type": "string"}).build()
    program = SchemaProgram(vocab, (("value", rule, False),), response=True)
    session = GrammarSession(program, vocab)
    assert session.accept_token(ord('"')) and session.is_in_self_loop()
    block = [0, ord("a"), ord("b"), ord('"')]
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            st = _draft_states(rank)[0]
            if not rank:
                st.set_grammar_matcher(session)
            if source != "suffix":
                buf = ring.arm_verify_overlap(1, [st], [4], rank * 32, 32)
                ring.bind_draft(42, [0], [3])
                if not rank:
                    buf.pinned_draft_in[0, :3] = torch.tensor(block[1:])
                    owner = buf
                    if source == "early":
                        buf.draft_ready_seq.fill_(1)
                        buf.worker.result(timeout=5)
            assert ring.stage(
                [st], [block],
                input_source_flags=[
                    INPUT_SRC_TOKENS if source == "suffix" else INPUT_SRC_DRAFT_BUFFER
                ],
                vocab_begin=rank * 32, local_w=32,
            ) == 1
        if source == "late":
            owner.draft_ready_seq.fill_(1)
        for ring in rings:
            ring.publication.result(timeout=5)
            if source == "late":
                assert ring.row_map[:4].tolist() == [12, 13, 14, 15]
                assert ring.source_active[12:16].tolist() == [1, 1, 1, 1]
                assert torch.equal(ring.source_masks[12], ring.source_masks[14])
            else:
                assert ring.row_map[:4].tolist() == [12, 12, 12, 15]
                assert ring.source_active[12:16].tolist() == [1, 0, 0, 1]
            assert ring.forced.tolist() == [-1, -1, -1, 127]


def test_suffix_anchor_failure_releases_all_ranks_after_metadata_only_fence():
    entered, resume = threading.Event(), threading.Event()

    class BlockedCursor:
        def session(self):
            return self

        def fork(self):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("anchor worker was not released")
            raise ValueError("anchor failed")

    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        stack.callback(resume.set)
        for rank, ring in enumerate(rings):
            st = _draft_states(rank)[0]
            if not rank:
                st.set_grammar_matcher(
                    GrammarSession(
                        BlockedCursor(), Vocab([bytes([i]) for i in range(128)])
                    )
                )
            assert ring.stage(
                [st], [[0]], input_source_flags=[INPUT_SRC_TOKENS],
                vocab_begin=rank * 32, local_w=32,
            ) == 1
            assert not ring.publication.done()
        assert entered.wait(5)
        resume.set()
        for rank, ring in enumerate(rings):
            with pytest.raises(ValueError if not rank else RuntimeError):
                ring.publication.result(timeout=5)
            assert ring.ready.item() == 1
            assert not ring.source_active.any()


def test_late_decision_reports_ticket_when_another_rank_already_aborted():
    with ExitStack() as stack:
        owner, peer = _verify_rings(stack, 2)
        owner._shared_arena.abort()
        with pytest.raises(RuntimeError, match="TP decision failed ticket=7 phase=draft"):
            peer._shared_arena.check_decision(7, "draft", (1, 2))


@pytest.mark.parametrize("diverge", [False, True])
def test_shared_decision_checks_every_rank_before_redraft(diverge):
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))

        def submit(rank):
            arena = rings[rank]._shared_arena
            for ticket in range(1, 9):
                arena.check_decision(ticket, "draft", (1, 2))
                retry = ticket == 8 and (not diverge or rank != 2)
                arena.check_decision(ticket, "redraft", retry)
            return retry

        jobs = [pool.submit(submit, rank) for rank in range(4)]
        for job in jobs:
            if diverge:
                with pytest.raises(RuntimeError, match="TP decision failed"):
                    job.result(timeout=10)
            else:
                assert job.result(timeout=10)


def test_cancelled_lease_releases_all_peers_without_another_submit():
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            ring.arm_verify_overlap(1, _draft_states(rank), [2, 2], rank * 32, 32)
        for ring in rings:
            ring.cancel_pending()
        rings[0]._shared_arena.wait_slot_free(5, timeout_s=2)


def test_nonblocking_ack_requires_both_publication_and_consumer_retirement():
    class ConsumerEvent:
        complete = False

        def record(self, stream):
            self.complete = False

        def query(self):
            return self.complete

        def synchronize(self):
            assert self.complete, "ACK must not synchronize an unfinished event"

    with ExitStack() as stack:
        arena = SharedVerifyGrammarArena.create_owner(2, 2, 12, 128, pin_memory=False)
        stack.callback(arena.close)
        peer = SharedVerifyGrammarArena.attach_follower(arena.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        ring = VerifyMaskRing(2, 64, pin_memory=False, shared_arena=peer)
        stack.callback(ring.close)
        event = ConsumerEvent()
        ring.slot_for(1).published = event
        event.complete = True
        arena.write_slot_meta(1, _draft_states(0), [1, 1])
        arena.publish_anchors(1)
        assert ring.stage(
            _draft_states(1), [[0], [0]],
            input_source_flags=[INPUT_SRC_TOKENS] * 2, vocab_begin=64, local_w=64,
        ) == 1
        ring.acknowledge_retired_nonblocking()
        with pytest.raises(TimeoutError):
            arena.wait_slot_free(5, timeout_s=0)
        ring.fence_staged_rows(None)
        arena.publish_tail(1)
        ring.publication.result(timeout=5)
        ring.slot_for(1).retired.result(timeout=5)
        with pytest.raises(TimeoutError):
            arena.wait_slot_free(5, timeout_s=0)
        event.complete = True
        arena.wait_slot_free(5, timeout_s=2)


@pytest.mark.parametrize("extra", [b"ab", b"abc", b"xyz"])
def test_literal_mask_preserves_alternatives_crossing_an_operation_boundary(extra):
    from vllm.keel.models.deepseek_v41.schema_plan import SchemaProgram

    vocab = Vocab([bytes([i]) for i in range(128)] + [extra])
    path = (b"ab", b"c")
    slow = GrammarSession(SchemaProgram(vocab, path, use_native=False), vocab)
    fast = GrammarSession(SchemaProgram(vocab, path), vocab)
    scratch = torch.empty((2, 5), dtype=torch.int32)
    for token in b"abc":
        assert fast.fill_anchor(scratch, 0) == slow.fill_anchor(scratch, 1)
        assert torch.equal(scratch[0], scratch[1])
        assert fast.accept_token(token) and slow.accept_token(token)


def test_parallel_schema_previews_keep_independent_literals_and_shards():
    from vllm.keel.models.deepseek_v41.schema_plan import SchemaProgram

    vocab = Vocab(
        [bytes([i]) for i in range(128)],
        eos_id=127, dsml_id=126, think_start_id=125, think_end_id=124,
    )
    words = [b"az", b"by", b"cx", b"dw", b"ev"]
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4, capacity=len(words))
        for rank, ring in enumerate(rings):
            states = [
                SlotState(
                    i, SamplingParams(), 8, ref=c.SlotRef(i, 1),
                    constraint={"activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE},
                    grammar_matcher=(
                        None if rank
                        else GrammarSession(SchemaProgram(vocab, (w,)), vocab)
                    ),
                )
                for i, w in enumerate(words)
            ]
            assert ring.stage(
                states, [[0, w[0]] for w in words],
                input_source_flags=[INPUT_SRC_TOKENS] * len(words),
                vocab_begin=rank * 32, local_w=32,
            ) == 1
        shards = []
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.forced.tolist() == list(b"".join(words))
            shards.append(ring.source_masks[ring.row_map[: 2 * len(words)].long()])
        bits = torch.cat(shards, dim=1).numpy().view(np.uint8)
        assert np.unpackbits(bits, axis=1, bitorder="little").nonzero()[1].tolist() == (
            list(b"".join(words))
        )


def test_mixed_host_and_device_rows_do_not_share_a_source():
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            states[0].set_grammar_matcher(_slot(0, _program()).grammar_matcher)
            assert ring.stage(
                states, [[0, 37], [0, 37]], {0},
                input_source_flags=[INPUT_SRC_TOKENS] * 2,
                vocab_begin=rank * 32, local_w=32,
            ) == 1
            assert ring.row_map[:4].tolist() == [-1, -1, 12, 13]
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.forced.tolist() == [-1, -1, 37, 70]


def test_hybrid_follower_replays_generated_tokens_without_replaying_prompt():
    from tests.keel.helpers.grammar import constraint, grammar_engine
    from vllm.keel.runtime.grammar import HybridGrammarSlots, SharedGrammarArena

    vocab = Vocab(
        [bytes([i]) for i in range(128)],
        eos_id=127, dsml_id=126, think_start_id=125, think_end_id=124,
    )
    raw = constraint(fmt=1, payload=b"", activation=0, trigger=())
    with ExitStack() as stack:
        owner = SharedGrammarArena.create_owner(4, 2, 128, pin_memory=False)
        stack.callback(owner.close)
        masks = []
        for rank in range(4):
            arena = owner
            if rank:
                arena = SharedGrammarArena.attach_follower(
                    owner.spec, rank, pin_memory=False
                )
                stack.callback(arena.close)
            manager = GrammarManager(vocab)
            stack.callback(manager.close)
            engine, initial = grammar_engine(manager, raw, arena=arena)
            table = HybridGrammarSlots(engine.slots.max_seqs)
            table.bind_grammar_arena(arena)
            engine.slots = table
            st = table.build(initial.custom_state["acquire"], engine)
            table.install(st)
            assert is_device_plan_slot(st)
            st.position = 1
            table.restore(
                c.RestoreOp(
                    st.ref, 1, 1, 0, 1, 8, 42, 0,
                    pending_token=ord("{"), history_tokens=[ord("!"), ord("{")],
                ),
                engine,
            )
            restored = table.require(st.ref)
            assert restored.grammar_tokens_accepted == 1
            assert restored.grammar_matcher.device_plan() is not None
            masks.append(manager.fill_batch([restored.grammar_matcher]).masks)
        assert all(torch.equal(mask, masks[0]) for mask in masks[1:])


def test_shared_decode_skips_pending_trigger_and_reactivates_on_both_ranks():
    from tests.keel.helpers.overlap import _tiny_cfg
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.grammar import SharedGrammarArena

    with ExitStack() as stack:
        owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
        stack.callback(owner.close)
        follower = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(follower.close)
        ranks = []
        for rank, arena in enumerate((owner, follower)):
            engine = DeepSeekV41KeelEngine(
                config=_tiny_cfg(vocab_size=128), device="cpu", dry_run=True,
                rank=rank, tp_size=2,
            )
            stack.callback(engine.shutdown)
            engine.slots.bind_grammar_arena(arena)
            buf = FusedSamplingBuffers(torch.device("cpu"), 128, rank * 64, 64, 1, 1)
            ranks.append((engine, buf))
        for generation in (1, 2):
            states = []
            for rank, (engine, buf) in enumerate(ranks):
                st = SlotState(
                    0, SamplingParams(), 8, ref=c.SlotRef(0, generation),
                    grammar_matcher=None if rank else _slot(
                        0, _program(), pending=True
                    ).grammar_matcher,
                    constraint=dict(
                        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                        trigger_token_ids=(37, 70), bound_token_id=15,
                    ),
                )
                engine.slots.install(st)
                engine._fill_decode_masks(buf, [st])
                assert engine._shared_grammar_seq == generation - 1
                assert buf.sample_args()["forced_tokens"].tolist() == [-1]
                assert not buf.any_grammar_active_dev.item()
                st.record_generated_token(15)
                states.append(st)
            for (engine, buf), st in zip(ranks, states, strict=True):
                engine._fill_decode_masks(buf, [st])
                assert engine._shared_grammar_seq == generation
                assert buf.forced_tokens_dev.tolist() == [37]
                assert buf.any_grammar_active_dev.item()
                engine.slots.release(0)


def test_shared_guard_skips_unreachable_draft_tails_but_keeps_trigger_guard():
    from vllm.keel.models.deepseek_v41.engine import _unify_draft_slot_states

    with ExitStack() as stack:
        rings = _verify_rings(stack, 2)
        for rank, ring in enumerate(rings):
            state = SlotState(
                0, SamplingParams(), 16, ref=c.SlotRef(0, 1),
                constraint=dict(
                    activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                    trigger_token_ids=(37, 70), bound_token_id=15,
                ),
                grammar_matcher=(
                    None if rank else _slot(0, _program(), pending=True).grammar_matcher
                ),
            )
            states = _unify_draft_slot_states([state], unified=False, shared_host=True)
            buf = ring.arm_verify_overlap(1, states, [2], rank * 64, 64)
            assert buf.bitmask_ready_seq.item() == 1
            assert not buf.row_mask_pin.any()
            controls = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 128, 1, 2)
            controls.prepare_controls(states, verify=True)
            assert controls.trigger_guard_dev[0] == 15
            ring.bind_draft(42, [0], [1])
            state.draft_ticket = 41
            ring.discard_verified_draft(states)
            assert ring.has_pending_row(state, 2, 42)
            state.draft_ticket = 42
            ring.discard_verified_draft(states)
            assert not ring.has_pending_row(state, 2, 42)
            state.record_generated_token(15)
            controls.prepare_controls(states, verify=True)
            assert not controls.has_guard and controls.trigger_guard_dev[0] == -1


@pytest.mark.parametrize("triggered", [False, True])
def test_mixed_suffix_uses_next_slot_only_on_activation(triggered):
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            states[1] = SlotState(
                1, SamplingParams(), 16, ref=c.SlotRef(1, 1),
                constraint=dict(
                    activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                    trigger_token_ids=(37, 70),
                    bound_token_id=15,
                ),
                grammar_matcher=(
                    None if rank else _slot(1, _program(), pending=True).grammar_matcher
                ),
            )
            buf = ring.arm_verify_overlap(1, states, [2, 2], rank * 32, 32)
            ring.bind_draft(42, [0, 1], [1, 1])
            if not rank:
                owner = buf
                owner.pinned_draft_in[0, 0] = 37
            block = [10, 37, 70] if triggered else [10, 11, 70]
            seq = ring.stage(
                states, [[0, 0], block],
                input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_TOKENS],
                member_positions=[0, 0], vocab_begin=rank * 32, local_w=32,
            )
            assert seq == (2 if triggered else 1)
            assert ring.row_map[:2].tolist() == [12, 13]
            assert ring.row_map[2:5].tolist() == (
                [24, 25, 26] if triggered else [-1, -1, -1]
            )
            # The owner worker is still waiting for Draft. The host proposal
            # and the cursor must already be detached from caller mutations.
            block[1:] = [11, 11]
            states[1].record_generated_token(15)
            assert not ring.publication.done()
        owner.draft_ready_seq.fill_(1)
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.forced.tolist() == [37, 70, -1, -1, 37 if triggered else -1]


@pytest.mark.parametrize("early", [True, False])
def test_failed_suffix_releases_peer_fence_and_fails_receipt(early):
    with ExitStack() as stack:
        owner = SharedVerifyGrammarArena.create_owner(2, 2, 12, 128, pin_memory=False)
        stack.callback(owner.close)
        peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        ring = VerifyMaskRing(2, 64, pin_memory=False, shared_arena=peer)
        stack.callback(ring.close)
        _, active, forced = owner.rank_views()
        for seq in range(1, RING_SLOTS + 3):
            owner.wait_slot_free(seq, timeout_s=1)
            owner.write_slot_meta(seq, _draft_states(0), [2, 2])
            start = (seq & RING_MASK) * 12
            active[start : start + 4].fill_(1)
            forced[start : start + 4].fill_(37)
            owner.publish_anchors(seq)
            if early:
                owner.publish_tail(seq, failed=seq == 1)
            assert ring.stage(
                _draft_states(1), [[10, 37], [10, 37]],
                input_source_flags=[INPUT_SRC_TOKENS, INPUT_SRC_TOKENS],
                vocab_begin=64, local_w=64,
            ) == seq
            if not early:
                owner.publish_tail(seq, failed=seq == 1)
            if seq == 1:
                with pytest.raises(RuntimeError, match="failed to publish"):
                    ring.publication.result(timeout=5)
                assert not active[12:16].any() and forced[12:16].eq(-1).all()
            else:
                ring.publication.result(timeout=5)
                assert ring.forced.tolist() == [37] * 4
            assert ring.ready.item() == seq
            ring.acknowledge_retired(seq)


def test_shared_suffix_hints_respect_distinct_large_bans_and_slot_reuse():
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for seq in range(1, RING_SLOTS + 3):
            for rank, ring in enumerate(rings):
                states = _draft_states(rank)
                states[seq % 2].banned_tokens = (*range(20), 70)
                assert ring.stage(
                    states, [[12, 37], [12, 37]],
                    input_source_flags=[INPUT_SRC_TOKENS, INPUT_SRC_TOKENS],
                    vocab_begin=rank * 32, local_w=32,
                ) == seq
            for ring in rings:
                ring.publication.result(timeout=5)
                assert ring.forced.tolist() == (
                    [37, 70, 37, -1] if seq % 2 else [37, -1, 37, 70]
                )
                ring.acknowledge_retired(seq)


@pytest.mark.parametrize("reasoning", [False, True])
def test_shared_suffix_activates_at_bound_or_reasoning_end_and_filters_gate(reasoning):
    rule = (
        dict(activation=sc.CONSTRAINT_ACTIVATION_AFTER_REASONING)
        if reasoning else dict(
            activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            trigger_token_ids=(37, 70), bound_token_id=15,
        )
    )
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            matcher = None
            if not rank:
                matcher = GrammarSession(
                    _program(), Vocab([bytes([i]) for i in range(128)]),
                    in_thinking=reasoning, thinking_end_token_id=14, **rule,
                )
            state = SlotState(
                0, SamplingParams(), 16, ref=c.SlotRef(0, 1), constraint=rule,
                grammar_matcher=matcher, in_thinking=reasoning,
                thinking_end_token_id=14,
                control_gate_spec=ControlGateSpec(0, (37, 70), (0, 2), ((0, 0, 1),)),
            )
            assert ring.stage(
                [state], [[12, 14 if reasoning else 15, 37]],
                input_source_flags=[INPUT_SRC_TOKENS],
                vocab_begin=rank * 32, local_w=32,
            ) == 1
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.forced.tolist() == [-1, 37, -1]
            assert ring.source_active[12:15].tolist() == [0, 1, 0]


@pytest.mark.parametrize("failure", [CancelledError, BaseException])
def test_mixed_owner_preview_failure_rejects_both_slots_on_all_ranks(failure):
    class FailingGrammar:
        def session(self):
            return self

        def fork(self):
            return self

        def mask(self):
            return np.array([0, 32, 0, 0], dtype=np.int32)

        def preview_tail(self, *args):
            raise failure("suffix failed")

    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            if not rank:
                states[1].set_grammar_matcher(
                    GrammarSession(
                        FailingGrammar(), Vocab([bytes([i]) for i in range(128)])
                    )
                )
            buf = ring.arm_verify_overlap(1, states, [2, 1], rank * 32, 32)
            if not rank:
                draft = buf
                draft.pinned_draft_in[0, 0] = 37
            ring.bind_draft(42, [0], [1])
            assert ring.stage(
                states, [[0, 0], [12, 37]],
                input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_TOKENS],
                vocab_begin=rank * 32, local_w=32,
            ) == 2
            assert not ring.publication.cancel()
            assert ring.ready.item() == 0
        draft.draft_ready_seq.fill_(1)
        for rank, ring in enumerate(rings):
            message = "failed to publish" if rank else "suffix failed"
            with pytest.raises(RuntimeError if rank else failure, match=message):
                ring.publication.result(timeout=5)
            assert ring.ready.item() == 2
            assert not ring.source_active.any()
            assert ring.source_forced.eq(-1).all()


def test_anchor_only_publication_cannot_release_an_older_suffix():
    with ExitStack() as stack:
        owner = SharedVerifyGrammarArena.create_owner(2, 2, 12, 128, pin_memory=False)
        stack.callback(owner.close)
        peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        ring = VerifyMaskRing(2, 64, pin_memory=False, shared_arena=peer)
        stack.callback(ring.close)
        for seq, block in enumerate(([10, 37], [10]), 1):
            owner.write_slot_meta(seq, _draft_states(0)[:1], [len(block)])
            owner.publish_anchors(seq)
            if seq == 2:
                owner.publish_tail(seq)
            assert ring.stage(
                _draft_states(1)[:1], [block],
                input_source_flags=[INPUT_SRC_TOKENS], vocab_begin=64, local_w=64,
            ) == seq
            if seq == 1:
                first = ring.publication
            assert ring.ready.item() == 0 and not ring.publication.done()
        owner.publish_tail(1)
        first.result(timeout=5)
        ring.publication.result(timeout=5)
        assert ring.ready.item() == 2


def test_follower_abort_disables_reads_while_owner_has_partial_rows():
    with ExitStack() as stack:
        owner = SharedVerifyGrammarArena.create_owner(2, 2, 12, 128, pin_memory=False)
        stack.callback(owner.close)
        peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        ring = VerifyMaskRing(2, 64, pin_memory=False, shared_arena=peer)
        stack.callback(ring.close)
        owner.write_slot_meta(1, _draft_states(0), [2, 2])
        _, active, forced = owner.rank_views()
        active[12:16].fill_(1)
        forced[12:16].fill_(37)
        owner.publish_anchors(1)
        assert ring.stage(
            _draft_states(1), [[10, 37], [10, 37]],
            input_source_flags=[INPUT_SRC_TOKENS, INPUT_SRC_TOKENS],
            vocab_begin=64, local_w=64,
        ) == 1
        ring.abort_publications()
        with pytest.raises((RuntimeError, CancelledError)):
            ring.publication.result(timeout=5)
        assert ring.ready.item() == 1
        assert active[12:16].all() and forced[12:16].eq(37).all()
        assert not ring.source_active.any() and ring.source_forced.eq(-1).all()


def test_mixed_draft_failure_after_validation_reaches_every_rank():
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            buf = ring.arm_verify_overlap(1, states, [2, 2], rank * 32, 32)
            if not rank:
                owner = buf
            ring.bind_draft(42, [0, 1], [1, 1])
            assert ring.stage(
                states, [[0, 0], [12, 37]],
                input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_TOKENS],
                vocab_begin=rank * 32, local_w=32,
            ) == 2
        owner.draft_ready_seq.fill_(3)
        for rank, ring in enumerate(rings):
            message = "failed to publish" if rank else "stale grammar sequence"
            with pytest.raises(RuntimeError, match=message):
                ring.publication.result(timeout=5)
            assert ring.ready.item() == 2 and not ring.source_active.any()
            assert ring.slot_for(1).row_mask_pin[0] == 1


@pytest.mark.parametrize("owner", [False, True])
@pytest.mark.parametrize("reasoning", [False, True])
def test_ordinary_verify_block_matches_token_commits_and_rollback(owner, reasoning):
    def state():
        rule = (
            dict(activation=sc.CONSTRAINT_ACTIVATION_AFTER_REASONING)
            if reasoning
            else dict(
                activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
                trigger_token_ids=(37, 70), bound_token_id=15,
            )
        )
        matcher = None
        if owner:
            matcher = GrammarSession(
                _program(), Vocab([bytes([i]) for i in range(128)]),
                in_thinking=True, thinking_end_token_id=14, **rule,
            )
        return SlotState(
            0, SamplingParams(eos_token=1), 16, position=7, constraint=rule,
            grammar_matcher=matcher, in_thinking=True, thinking_budget=3,
            thinking_end_token_id=14,
            control_gate_spec=ControlGateSpec(0, (8,), (0, 1), ((0, 0, 1),)),
        )

    batch, scalar = state(), state()
    tokens = [3, 4, 5, 6]
    assert batch.try_commit_verify_block(tokens)
    for token in tokens:
        scalar.generated += 1
        scalar.record_generated_token(token)
        assert scalar.check_finish_after_token(token) is None
    for st in (batch, scalar):
        assert st.generated == st.thinking_tokens_used == 4
        assert st.prompt_len == 7 and st.grammar_tokens_accepted == 0
        assert not st.fast_sampling_eligible and not st.is_constraint_active()
        st.record_generated_token(14)
        assert st.think_end_index == 4
        assert st.is_constraint_active() == reasoning
        assert st.is_constraint_active([37, 70])
    if owner:
        left, right = batch.grammar_matcher, scalar.grammar_matcher
        assert left.state_epoch == right.state_epoch
        for cursor in (left, right):
            cursor.rollback(5)
            assert not cursor.is_constrained()
            assert cursor.is_constrained([14] if reasoning else [15])


def test_verify_length_penalty_and_additional_eos_require_scalar_finish():
    spec = c.GenerationSpec(7, 123, 8, 0.5, 1.0, 0, eos_token_ids=[17])
    st = SlotState(0, SamplingParams(), 8, spec=spec)
    assert not st.try_commit_verify_block([2, 17, 3])
    assert not st.try_commit_verify_block([2] * 8)
    assert st.generated == 0
    penalized = SlotState(1, SamplingParams(repetition_penalty=1.1), 8)
    assert not penalized.try_commit_verify_block([3, 3])
    assert not penalized.generated_token_counts


@pytest.mark.parametrize("boundary", [-1, 1, 2, 8, 14, 15, 37, 128])
def test_verify_boundary_rejects_block_without_partial_commit(boundary):
    st = SlotState(
        0, SamplingParams(eos_token=1, stop_token_ids=(2,)), 16,
        grammar_matcher=_slot(0, _program(), pending=True).grammar_matcher,
        in_thinking=True, thinking_end_token_id=14,
        control_gate_spec=ControlGateSpec(0, (8,), (0, 1), ((0, 0, 1),)),
    )
    epoch = st.grammar_matcher.state_epoch
    assert not st.try_commit_verify_block([3, boundary, 4])
    assert st.generated == st.thinking_tokens_used == st.control_gate_state == 0
    assert st.grammar_matcher.state_epoch == epoch
    assert st.prompt_len is None
    st.record_generated_token(37)
    assert not st.try_commit_verify_block([70, 3])
    assert st.grammar_matcher.trigger_progress == 1


@pytest.mark.parametrize("tp", [1, 4])
def test_suffix_override_waits_for_draft_and_uses_independent_rows(tp):
    with ExitStack() as stack:
        rings = _verify_rings(stack, tp)
        width = 128 // tp
        for rank, ring in enumerate(rings):
            states = _draft_states(rank)
            buf = ring.arm_verify_overlap(1, states, [3, 3], rank * width, width)
            ring.bind_draft(42, [0, 1], [1, 1])
            if not rank:
                owner_buf = buf
                buf.pinned_draft_in[:, :2] = torch.tensor([[37, 70], [37, 70]])
            seq = ring.stage(
                states[::-1],
                [[12, 99], [0, 0]],
                input_source_flags=[INPUT_SRC_TOKENS, INPUT_SRC_DRAFT_BUFFER],
                member_positions=[0, 0],
                vocab_begin=rank * width,
                local_w=width,
            )
            assert seq == 2 and not ring.publication.done()
            assert ring.ready.item() == 0
        owner_buf.draft_ready_seq.fill_(1)
        shards = []
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.ready.item() == 2
            assert ring.forced.tolist() == [37, -1, 37, 70]
            rows = ring.row_map[:4].long()
            assert ring.source_active[rows].tolist() == [1, 0, 1, 1]
            shards.append(ring.source_masks[rows[[0, 2, 3]]])
        assert torch.cat(shards, dim=1).tolist() == _program().masks[[0, 0, 2]].tolist()


@pytest.mark.parametrize(
    "reject",
    ["epoch", "ticket", "restore", "cancel", "width", "generation", "position", "bans"],
)
def test_owner_rejects_invalid_draft_on_every_rank(reject):
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        for rank, ring in enumerate(rings):
            state = _draft_states(rank)[0]
            ring.arm_verify_overlap(1, [state], [3], rank * 32, 32)
            ring.bind_draft(42, [0], [2 if reject == "width" else 1])
            if rank == 0:
                if reject == "epoch":
                    assert state.grammar_matcher.accept_token(37)
                elif reject == "ticket":
                    state.draft_ticket += 1
                elif reject == "restore":
                    state.restore_epoch += 1
                elif reject == "generation":
                    state.ref = c.SlotRef(0, 2)
                elif reject == "position":
                    state.position += 1
                elif reject == "cancel":
                    ring.cancel_pending()
                elif reject == "bans":
                    state.banned_tokens = (37, 70)
            assert (
                ring.stage(
                    [state], [[0, 0]], input_source_flags=[INPUT_SRC_DRAFT_BUFFER]
                )
                == 0
            )
            assert not ring.has_pending_row(state, 2)


@pytest.mark.parametrize("mixed", [False, True])
def test_follower_cannot_change_the_verify_source_layout(mixed):
    with ExitStack() as stack:
        owner, peer = _verify_rings(stack, 2)
        states = [_draft_states(rank) for rank in range(2)]
        for rank, ring in enumerate((owner, peer)):
            ring.arm_verify_overlap(1, states[rank], [2, 2], rank * 64, 64)
            ring.bind_draft(42, [0, 1], [1, 1])
        source = INPUT_SRC_TOKENS if mixed else INPUT_SRC_DRAFT_BUFFER
        assert owner.stage(
            states[0], [[0, 0], [12, 37]],
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER, source],
            local_w=64,
        ) == 1 + int(mixed)
        with pytest.raises(RuntimeError, match="inconsistent"):
            peer.stage(
                states[1][::-1], [[0, 0], [0, 0]],
                input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_DRAFT_BUFFER],
                vocab_begin=64, local_w=64,
            )
        owner.abort_publications()
        with pytest.raises((RuntimeError, CancelledError)):
            owner.publication.result(timeout=5)
        assert owner.ready.item() == 1 + int(mixed)


def test_validation_is_single_use_and_timeout_aborts_the_arena():
    with ExitStack() as stack:
        owner = SharedVerifyGrammarArena.create_owner(2, 1, 6, 128, pin_memory=False)
        stack.callback(owner.close)
        peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        stack.callback(peer.close)
        state = _draft_states(0)[0]
        for seq in (1, 1 + RING_SLOTS):
            owner.wait_slot_free(seq, timeout_s=0)
            owner.write_slot_meta(seq, [state], [1])
            owner.publish_anchors(seq)
            peer.wait_anchors(seq, [state], [1], timeout_s=1)
            if seq == 1:
                assert owner.validate_cursors(seq, True, timeout_s=0)
                assert peer.validate_cursors(seq, True, timeout_s=0)
                with pytest.raises(ValueError, match="stale"):
                    owner.validate_cursors(seq, False, timeout_s=0)
                peer.ack_slot(seq)
        with pytest.raises(TimeoutError):
            peer.validate_cursors(1 + RING_SLOTS, True, timeout_s=0)
        with pytest.raises(RuntimeError, match="aborted"):
            owner.validate_cursors(1 + RING_SLOTS, True, timeout_s=0)


@pytest.mark.parametrize(
    "state,tools,expected",
    [(0, False, True), (1, False, False), (1, True, True), (2, True, False)],
)
def test_gate_overlap_depends_on_current_outgoing_transitions(state, tools, expected):
    edges = ((0, 0, 1), (1, 1, 2)) if tools else ((0, 0, 1),)
    gate = ControlGateSpec(state, (5, 6), (2, 1, 3), edges)
    slot = SlotState(0, SamplingParams(), 16, control_gate_spec=gate)
    assert slot.has_possible_gate_transition() is expected


def test_gate_overlap_rejects_unknown_thinking_and_partial_bound():
    slot = SlotState(0, SamplingParams(), 16)
    assert not slot.has_possible_gate_transition()
    slot.control_gate_spec = object()
    assert slot.has_possible_gate_transition()
    thinking = SlotState(1, SamplingParams(), 16, in_thinking=True)
    assert thinking.has_possible_gate_transition()
    pending = _slot(0, _program(), pending=True)
    assert pending.has_possible_gate_transition()
    pending.record_generated_token(15)
    assert pending.has_possible_gate_transition()
    pending.record_generated_token(37)
    pending.record_generated_token(70)
    assert not pending.has_possible_gate_transition()


@pytest.mark.parametrize("tail,expected", [([70], 37), ([15], 37), ([11], -1)])
def test_inactive_preview_uses_actual_suffix_without_mutating_cursor(tail, expected):
    state = _slot(0, _program(), pending=True)
    state.record_generated_token(37)
    assert state.needs_trigger_preview(1)
    block = [12, *tail]
    controls = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 128, 1, 2)
    controls.fill_masks([state], [block])
    assert controls.forced_tokens_dev[:2].tolist() == [-1, expected]
    with ExitStack() as stack:
        ring = _verify_rings(stack, 1)[0]
        seq = ring.stage(
            [state], [block], input_source_flags=[INPUT_SRC_TOKENS], local_w=128
        )
        assert bool(seq) == (expected >= 0)
        if seq:
            assert ring.forced.tolist() == [-1, expected]
    assert state.grammar_matcher.trigger_progress == 1
    assert not state.is_grammar_active()


def test_static_gate_bans_clear_on_bucket_reuse():
    controls = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 128, 2, 4)
    data = controls.dynamic_banned_dev
    ptr = data.data_ptr()
    gate = ControlGateSpec(0, (2, 3, 4, 5, 6), (31,), ())
    state = SlotState(0, SamplingParams(), 16, control_gate_spec=gate)
    assert controls.prepare_controls([state], verify=True)
    assert data[0].tolist() == [2, 3, 4, 5] and state.banned_tokens == (6,)
    assert not controls.prepare_controls(
        [SlotState(1, SamplingParams(), 16)], verify=True
    )
    assert controls.dynamic_banned_dev.data_ptr() == ptr
    assert data.eq(-1).all()


def test_owner_watcher_uses_submitted_trigger_progress():
    trigger = dict(
        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
        trigger_token_ids=(37, 70),
        bound_token_id=15,
    )
    with ExitStack() as stack:
        rings = _verify_rings(stack, 2)
        for rank, ring in enumerate(rings):
            state = SlotState(
                0,
                SamplingParams(),
                16,
                draft_ticket=42,
                constraint=trigger,
                grammar_matcher=None
                if rank
                else _slot(0, _program(), pending=True).grammar_matcher,
            )
            state.record_generated_token(37)
            buf = ring.arm_verify_overlap(1, [state], [2], rank * 64, 64)
            ring.bind_draft(42, [0], [1])
            assert (
                ring.stage(
                    [state], [[0, 0]], input_source_flags=[INPUT_SRC_DRAFT_BUFFER]
                )
                == 1
            )
            if not rank:
                owner_buf = buf
                live = state
        live.record_generated_token(11)
        owner_buf.pinned_draft_in[0, 0] = 70
        owner_buf.draft_ready_seq.fill_(1)
        for ring in rings:
            ring.publication.result(timeout=5)
            assert ring.forced.tolist() == [-1, 37]
        assert live.grammar_matcher.trigger_progress == 0
        assert not live.is_grammar_active()


def test_unsubmitted_mixed_verify_propagates_detached_watcher_error():
    with ExitStack() as stack:
        ring = _verify_rings(stack, 1)[0]
        states = _draft_states(0)
        buf = ring.arm_verify_overlap(1, states, [2, 2], 0, 128)
        ring.bind_draft(42, [0, 1], [1, 1])
        assert (
            ring.stage(
                states,
                [[0, 0], [12, 37]],
                input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_TOKENS],
                local_w=128,
            )
            == 2
        )
        buf.draft_ready_seq.fill_(3)
        with pytest.raises(RuntimeError, match="stale grammar sequence"):
            ring.retire_unsubmitted()
        assert ring.ready.item() == 2
        assert (
            ring.stage(
                states,
                [[12, 37], [12, 37]],
                input_source_flags=[INPUT_SRC_TOKENS, INPUT_SRC_TOKENS],
                local_w=128,
            )
            == 3
        )
        assert ring.forced.tolist() == [37, 70, 37, 70]


def test_owner_stage_failure_aborts_validation_before_followers_wait():
    with ExitStack() as stack:
        owner, peer = _verify_rings(stack, 2)
        states = [_draft_states(rank) for rank in range(2)]
        for rank, ring in enumerate((owner, peer)):
            ring.arm_verify_overlap(1, states[rank], [2, 2], rank * 64, 64)
        with pytest.raises(ValueError):
            owner.stage(states[0], [[0, 0]])
        with pytest.raises(RuntimeError, match="aborted"):
            peer.stage(states[1], [[0, 0], [0, 0]])


@pytest.mark.parametrize("phase,late", [("bindings", 2), ("redraft", 0)])
def test_tp_decision_skew_preserves_round_and_next_ticket(phase, late):
    """An elapsed wait interval cannot release early ranks or poison their arena."""
    with ExitStack() as stack:
        rings = _verify_rings(stack, 4)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
        entered = threading.Barrier(4, timeout=5)
        release = threading.Event()
        stack.callback(release.set)

        def run(rank):
            arena = rings[rank]._shared_arena
            if rank == late:
                assert release.wait(5)
            else:
                entered.wait()
            key = ([(0, 0)], []) if phase == "bindings" else (False, ())
            arena.check_decision(19, phase, key, timeout_s=0.01)
            arena.check_decision(20, "verify", (1, 2))

        jobs = [pool.submit(run, rank) for rank in range(4)]
        entered.wait()
        with pytest.raises(TimeoutError):
            jobs[(late + 1) % 4].result(timeout=0.15)
        release.set()
        for job in jobs:
            job.result(timeout=5)


def test_staggered_verify_publications_preserve_cursors_and_slot_ownership():
    from ctypes import addressof, c_uint64

    with ExitStack() as stack:
        owner, peer = (r._shared_arena for r in _verify_rings(stack, 2))
        state = _draft_states(0)[0]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

        def pending(fn, *args):
            job = pool.submit(fn, *args, timeout_s=0.01)
            with pytest.raises(TimeoutError):
                job.result(timeout=0.1)
            assert not job.done()
            return job

        anchors = pending(peer.wait_anchors, 1, [state], [1])
        owner.write_slot_meta(1, [state], [1])
        owner.publish_anchors(1)
        anchors.result(2)
        cancel = c_uint64()
        tail = pending(peer.wait_tail, 1, addressof(cancel))
        owner.publish_tail(1)
        assert tail.result(2)
        valid = pending(peer.validate_cursors, 1, True)
        assert owner.validate_cursors(1, True, timeout_s=1)
        assert valid.result(2)
        reuse = pending(owner.wait_slot_free, 1 + RING_SLOTS)
        peer.ack_slot(1)
        reuse.result(2)


@pytest.mark.parametrize("phase", ["decision", "tail"])
def test_live_but_stalled_peer_aborts_generation(monkeypatch, phase):
    from ctypes import addressof, c_uint64

    from vllm.keel.runtime import grammar

    monkeypatch.setattr(grammar, "TP_STALL_TIMEOUT_S", 0.1)
    with ExitStack() as stack:
        owner, peer = (r._shared_arena for r in _verify_rings(stack, 2))
        pool = stack.enter_context(ThreadPoolExecutor(1))
        stack.callback(owner.abort)
        if phase == "decision":
            job = pool.submit(owner.check_decision, 1, "bindings", (), timeout_s=0.01)
        else:
            state = _draft_states(0)[0]
            owner.write_slot_meta(1, [state], [1])
            owner.publish_anchors(1)
            peer.wait_anchors(1, [state], [1])
            cancel = c_uint64()
            job = pool.submit(peer.wait_tail, 1, addressof(cancel), timeout_s=0.01)
        error = job.exception(timeout=2)
        assert isinstance(error, RuntimeError)
        assert "stalled" in str(error.__cause__ or error)
        with pytest.raises(RuntimeError, match="aborted"):
            owner.wait_slot_free(2)
