# SPDX-License-Identifier: Apache-2.0
"""Constraint transitions and speculative draft verification."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41.constraint_device import (
    DevicePlanBatch,
    _native_advance_verify,
    _native_gather_draft,
    _native_rollout,
)
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.json_plan import compile_json_object
from vllm.keel.models.deepseek_v41.schema_plan import SchemaProgram, compile_schema
from vllm.keel.runtime.grammar import (
    GrammarManager,
    GrammarSession,
    SharedGrammarArena,
)
from vllm.keel.runtime.slot_table import SamplingParams, SlotState

_REAL_TOKENIZER = Path(os.getenv("KEEL_DEEPSEEK_V41_TOKENIZER_JSON", ""))


def _make_byte_vocab(extra: list[bytes] | None = None, align: int = 128) -> Vocab:
    toks = [bytes([i]) for i in range(256)]
    eos_id = 256
    dsml_id = 257
    think_s = 258
    think_e = 259
    toks += [b"<eos>", "｜DSML｜".encode(), b"<think>", b"</think>"]
    if extra:
        toks += list(extra)
    while len(toks) % align != 0:
        toks.append(f"<pad{len(toks)}>".encode())
    return Vocab(
        toks,
        eos_id=eos_id,
        dsml_id=dsml_id,
        think_start_id=think_s,
        think_end_id=think_e,
        default_banned_ids=[],
    )


def _greedy_encode(vocab: Vocab, data: bytes) -> list[int]:
    out: list[int] = []
    pos = 0
    while pos < len(data):
        best = None
        best_len = 0
        for tid, piece in enumerate(vocab.decoded_tokens):
            if tid in (vocab.eos_id, vocab.dsml_id) or not piece:
                continue
            if len(piece) > best_len and data.startswith(piece, pos):
                best = tid
                best_len = len(piece)
        assert best is not None, f"cannot encode byte at pos={pos}: {data[pos:pos+8]!r}"
        out.append(best)
        pos += best_len
    return out


def _host_cursor_schema() -> dict:
    # Recursive self-referential schema that stays on host-cursor SchemaProgram.
    return {
        "$defs": {
            "node": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "children": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/node"},
                    },
                },
                "required": ["title"],
                "additionalProperties": False,
            }
        },
        "$ref": "#/$defs/node",
    }


@pytest.fixture(scope="module")
def real_129k_vocab() -> Vocab:
    if not _REAL_TOKENIZER.is_file():
        pytest.skip("Set KEEL_DEEPSEEK_V41_TOKENIZER_JSON to a tokenizer file")
    return Vocab.from_tokenizer_json(_REAL_TOKENIZER, vocab_size=129280)


@pytest.mark.requires_checkpoint
def test_distinct_tool_layouts_preserve_per_tool_keys(real_129k_vocab):
    vocab = real_129k_vocab
    text = {"type": "string"}
    tools = [
        dict(
            name=f"get_{i}",
            custom=False,
            schema={
                "properties": {"path": text, f"id_{i}": text},
                "required": [f"id_{i}"],
                "additionalProperties": False,
            },
        )
        for i in range(100)
    ]
    spec = dict(
        type="deepseek_v41_tools",
        payload=json.dumps(dict(tools=tools, parallel=True, prefilled=False)),
    )
    gm = GrammarManager(vocab)
    try:
        gm.warmup()
        gm.finish_warmup()
        assert gm.prefetch_device_plan(spec).result(4) is None
        program = gm.prefetch_constraint_warm_status(spec).result(4)[0]
        mark = [vocab.dsml_id]
        prefix = _greedy_encode(vocab, b" calls>\n<") + mark
        prefix += _greedy_encode(vocab, b' invoke name="get_99">\n<') + mark
        for key, expected in (("id_99", True), ("id_98", False)):
            tokens = prefix + _greedy_encode(vocab, f' parameter name="{key}"'.encode())
            cursor = program.session()
            assert all(cursor.accept_token(t) for t in tokens) is expected
    finally:
        gm.close()


# ---------------------------------------------------------------------------
# Pillar 1: Host-Cursor self_loop detection, O(1) tail preview & aux wire flags
# ---------------------------------------------------------------------------


@pytest.mark.requires_checkpoint
def test_self_loop_flag_accuracy_json_and_raw_129k(real_129k_vocab: Vocab):
    vocab = real_129k_vocab
    prog = compile_schema(vocab, "json_schema", _host_cursor_schema())
    assert isinstance(prog, SchemaProgram)
    assert prog._native_prog is not None

    sess = GrammarSession(prog, vocab)
    assert sess.is_host_cursor
    assert not sess.is_in_self_loop()

    # Step up to opening quote of "title" value: {"title":"
    prefix_toks = _greedy_encode(vocab, b'{"title":"')
    for tok in prefix_toks[:-1]:
        assert sess.accept_token(tok)
        assert not sess.is_in_self_loop()
    assert sess.accept_token(prefix_toks[-1])
    assert sess.is_in_self_loop(), "inside JSON OP_STRING body must report in_self_loop=True"

    # Tokens inside string body keep self_loop=True.
    body_toks = _greedy_encode(vocab, b"hello world streaming string body")
    for tok in body_toks:
        assert sess.accept_token(tok)
        assert sess.is_in_self_loop()

    # Closing quote exits self_loop immediately.
    close_toks = _greedy_encode(vocab, b'",')
    assert sess.accept_token(close_toks[0])
    assert not sess.is_in_self_loop(), "closing quote must exit self_loop"


@pytest.mark.requires_checkpoint
def test_self_loop_preview_tail_parity_129k(real_129k_vocab: Vocab):
    """O(1) self_loop preview_tail must be 100% bit-exact across 129K vocab, including exit."""
    vocab = real_129k_vocab
    prog = compile_schema(vocab, "json_schema", _host_cursor_schema())
    assert isinstance(prog, SchemaProgram)
    assert prog._native_prog is not None

    sess = GrammarSession(prog, vocab)
    for tok in _greedy_encode(vocab, b'{"title":"'):
        assert sess.accept_token(tok)
    assert sess.is_in_self_loop()
    # Warm anchor mask (populates C++ LRU cache, matching live runtime).
    assert sess.prepare_next_mask()

    # Case A: All 4 draft tokens stay inside OP_STRING self_loop.
    stay_drafts = _greedy_encode(vocab, b"alpha beta gamma delta")[:4]
    assert len(stay_drafts) == 4
    # Case B: First 2 drafts stay in self_loop, 3rd exits with `",`, 4th starts `"items"`.
    exit_drafts = (
        _greedy_encode(vocab, b"foo bar")[:2]
        + _greedy_encode(vocab, b'","')[:2]
    )
    # Case C: Draft contains an invalid token (EOS mid-string) -> stops cleanly.
    bad_drafts = [stay_drafts[0], vocab.eos_id, stay_drafts[1], stay_drafts[2]]

    for shard_begin, local_w in ((0, vocab.vocab_size), (32320, 32320)):
        shard_words = (local_w + 31) // 32
        for drafts in (stay_drafts, exit_drafts, bad_drafts):
            k = len(drafts)
            out_masks = np.zeros((k, shard_words), dtype=np.int32)
            out_active = np.zeros((k,), dtype=np.uint8)
            out_forced = np.full((k,), -1, dtype=np.int32)
            done = sess._matcher.preview_tail(
                np.asarray(drafts, dtype=np.int32),
                k,
                shard_begin,
                local_w,
                out_masks,
                out_active,
                out_forced,
            )

            # Reference: step-by-step forked GrammarSession.
            ref = sess.fork(preview=True)
            ref_masks = np.zeros((k, shard_words), dtype=np.int32)
            ref_active = np.zeros((k,), dtype=np.uint8)
            ref_forced = np.full((k,), -1, dtype=np.int32)
            ref_done = 0
            for idx, dtok in enumerate(drafts):
                if not ref.accept_token(dtok):
                    break
                ref_done = idx + 1
                if ref.is_terminated():
                    break
                batch = GrammarSession.fill_batch(
                    [ref],
                    vocab_size=vocab.vocab_size,
                    vocab_begin=shard_begin,
                    local_w=local_w,
                )
                ref_masks[idx] = batch.masks.numpy()[0]
                ref_active[idx] = batch.active.numpy()[0]
                ref_forced[idx] = batch.forced.numpy()[0]

            assert done == ref_done
            np.testing.assert_array_equal(out_active, ref_active)
            np.testing.assert_array_equal(out_forced, ref_forced)
            np.testing.assert_array_equal(out_masks, ref_masks)


def test_contract_aux_flags_and_tp_shared_prepare_broadcast():
    """Verify FLAG_HOST_CURSOR / FLAG_IN_SELF_LOOP wire encoding and TP SharedGrammarArena aux broadcast."""
    vocab = _make_byte_vocab(align=128)
    gm = GrammarManager(vocab, compile_workers=1)
    try:
        plan_schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        }
        host_schema = _host_cursor_schema()

        # Compile Device Plan -> in_self_loop=False, Plan instance.
        compiled_plan, loop_plan = gm.prefetch_constraint_warm_status(
            {"type": "json_schema", "payload": json.dumps(plan_schema)}
        ).result()
        assert isinstance(compiled_plan, Plan)
        assert loop_plan is False

        # Compile Host Cursor without replay -> in_self_loop=False.
        compiled_host, loop_init = gm.prefetch_constraint_warm_status(
            {"type": "json_schema", "payload": json.dumps(host_schema)}
        ).result()
        assert isinstance(compiled_host, SchemaProgram)
        assert loop_init is False

        # Compile Host Cursor with replay tokens entering string body -> in_self_loop=True.
        replay = _greedy_encode(vocab, b'{"title":"')
        _, loop_after_replay = gm.prefetch_constraint_warm_status(
            {"type": "json_schema", "payload": json.dumps(host_schema)}, replay
        ).result()
        assert loop_after_replay is True

        # Verify SharedGrammarArena aux broadcast round-trip for prepare FLAG_IN_SELF_LOOP.
        owner = SharedGrammarArena.create_owner(2, 4, vocab.vocab_size, pin_memory=False)
        follower = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
        try:
            owner.publish_aux_result(
                42, int(p.AuxItemStatus.OK), 0, sc.CONSTRAINT_FLAGS_IN_SELF_LOOP
            )
            status_i, fault_i, valid_i = follower.wait_aux_result(42)
            assert status_i == int(p.AuxItemStatus.OK)
            assert fault_i == 0
            assert valid_i == sc.CONSTRAINT_FLAGS_IN_SELF_LOOP
        finally:
            follower.close()
            owner.close()
    finally:
        gm.close()


# ---------------------------------------------------------------------------
# Pillar 3: Pure Device Plan unlocks spec_depth2_draft (Verify(t) -> Draft(t+1))
# ---------------------------------------------------------------------------


def _require_overlap_kernels():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if _native_rollout() is None or _native_advance_verify() is None or _native_gather_draft() is None:
        pytest.skip("Native overlap constraint kernels not loaded in _C.so")


@pytest.mark.gpu
def test_gpu_advance_verify_and_gather_draft_state_parity():
    """Verify GPU advance_verify + gather_draft_state matches Python GrammarSession 100% across depth-stack & bitmap plans."""
    _require_overlap_kernels()
    device = torch.device("cuda")
    vocab = _make_byte_vocab(align=128)

    json_plan = compile_json_object(vocab)
    assert isinstance(json_plan, Plan)
    assert json_plan.uses_depth_stack

    bitmap_schema = {
        "type": "object",
        "properties": {
            "alpha": {"type": "string"},
            "beta": {"type": "integer"},
            "gamma": {"type": "boolean"},
        },
        "required": ["alpha", "beta"],
        "additionalProperties": False,
    }
    bitmap_plan = compile_schema(vocab, "json_schema", bitmap_schema)
    assert isinstance(bitmap_plan, Plan)
    assert bitmap_plan.bitmap is not None

    max_seqs = 8
    ws_states = torch.full((max_seqs,), -1, dtype=torch.int64, device=device)
    ws_stacks = torch.zeros((max_seqs,), dtype=torch.int64, device=device)

    # Slot 1: json_object (nested depth stack); Slot 3: bitmap schema; Slot 5: unconstrained.
    s_json = GrammarSession(json_plan, vocab)
    s_bmp = GrammarSession(bitmap_plan, vocab)
    st_json = SlotState(
        slot=1,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=128,
        ref=c.SlotRef(1, 1),
        constraint={"type": "json_object"},
        grammar_matcher=s_json,
    )
    st_bmp = SlotState(
        slot=3,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=128,
        ref=c.SlotRef(3, 1),
        constraint={"type": "json_schema"},
        grammar_matcher=s_bmp,
    )
    st_free = SlotState(
        slot=5,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=128,
        ref=c.SlotRef(5, 1),
    )
    states = [st_json, st_free, st_bmp]
    req_slot_ids = torch.tensor([1, 5, 3, 0], dtype=torch.int32, device=device)
    device_req_count = torch.tensor([3], dtype=torch.int32, device=device)

    json_seq = _greedy_encode(vocab, b'{"a":[1,{"b":"hi"}],"c":true}') + [vocab.eos_id]
    bmp_seq = _greedy_encode(vocab, b'{"beta":42,"alpha":"ok"}') + [vocab.eos_id]

    verify_plans = DevicePlanBatch(4, device, hints=True)
    draft_plans = DevicePlanBatch(4, device, hints=True)
    assert verify_plans.supports_verify_draft_overlap

    # Multi-step loop with varying accepted_counts (0, 1, 2, 3, 4) through EOS.
    j_pos = 0
    b_pos = 0
    step_idx = 0
    use_ws = torch.ones((1,), dtype=torch.int32, device=device)
    no_ws = torch.zeros((1,), dtype=torch.int32, device=device)

    while j_pos < len(json_seq) or b_pos < len(bmp_seq):
        assert verify_plans.prepare(states, steps=10)
        assert draft_plans.prepare(states, steps=10)

        a_j = min((step_idx % 4), max(0, len(json_seq) - j_pos - 1))
        a_b = min(((step_idx + 2) % 4), max(0, len(bmp_seq) - b_pos - 1))
        j_emitted = json_seq[j_pos : j_pos + a_j + 1] if j_pos < len(json_seq) else []
        b_emitted = bmp_seq[b_pos : b_pos + a_b + 1] if b_pos < len(bmp_seq) else []

        drafts = torch.zeros((4, 4), dtype=torch.int32, device=device)
        acc = torch.zeros((4,), dtype=torch.int32, device=device)
        nxt = torch.full((4,), -1, dtype=torch.int32, device=device)

        if j_emitted:
            acc[0] = len(j_emitted) - 1
            for k in range(len(j_emitted) - 1):
                drafts[0, k] = j_emitted[k]
            nxt[0] = j_emitted[-1]
        if b_emitted:
            acc[2] = len(b_emitted) - 1
            for k in range(len(b_emitted) - 1):
                drafts[2, k] = b_emitted[k]
            nxt[2] = b_emitted[-1]

        # 1. GPU Verify advances post-Verify (state, stack) into workspace.
        verify_plans.advance_verify(
            device_req_count=device_req_count,
            req_slot_ids=req_slot_ids,
            drafts=drafts,
            accepted_counts=acc,
            next_tokens=nxt,
            out_slot_states=ws_states,
            out_slot_stacks=ws_stacks,
            eos_token_id=vocab.eos_id,
        )

        # 2. GPU Draft(t+1) patches draft_plans.requests[:, 8:10] from workspace (no host sync!).
        draft_plans.invalidate_binding()
        draft_plans.gather_draft_state(
            device_req_count=device_req_count,
            req_slot_ids=req_slot_ids,
            use_workspace_flag=use_ws,
            slot_states=ws_states,
            slot_stacks=ws_stacks,
        )
        torch.cuda.synchronize()

        # 3. Advance Python host mirror and assert 100% exact parity!
        for tok in j_emitted:
            assert s_json.accept_token(tok)
        for tok in b_emitted:
            assert s_bmp.accept_token(tok)

        got_draft_req = draft_plans.requests.cpu().numpy()
        if j_emitted:
            if s_json.is_terminated():
                assert int(ws_states[1].item()) == -1
                assert int(got_draft_req[0, 8]) == -1
            else:
                assert int(ws_states[1].item()) == s_json._state
                assert int(ws_stacks[1].item()) == s_json._stack
                assert int(got_draft_req[0, 8]) == s_json._state
                assert int(got_draft_req[0, 9]) == s_json._stack
        if b_emitted:
            if s_bmp.is_terminated():
                assert int(ws_states[3].item()) == -1
                assert int(got_draft_req[2, 8]) == -1
            else:
                assert int(ws_states[3].item()) == s_bmp._state
                assert int(ws_stacks[3].item()) == s_bmp._stack
                assert int(got_draft_req[2, 8]) == s_bmp._state
                assert int(got_draft_req[2, 9]) == s_bmp._stack
        # Unconstrained slot 5 untouched (masks_ptr == 0).
        assert int(ws_states[5].item()) == -1
        assert int(got_draft_req[1, 0]) == 0

        # 4. Also verify use_workspace_flag=0 leaves host-populated requests untouched!
        if not s_json.is_terminated():
            assert draft_plans.prepare(states, steps=10)
            ws_states[1] = 999999  # sentinel
            draft_plans.gather_draft_state(
                device_req_count=device_req_count,
                req_slot_ids=req_slot_ids,
                use_workspace_flag=no_ws,
                slot_states=ws_states,
                slot_stacks=ws_stacks,
            )
            torch.cuda.synchronize()
            assert int(draft_plans.requests[0, 8].item()) == s_json._state
            ws_states[1] = s_json._state

        j_pos += len(j_emitted)
        b_pos += len(b_emitted)
        step_idx += 1

    assert s_json.is_terminated()
    assert s_bmp.is_terminated()


@pytest.mark.gpu
def test_can_overlap_verify_draft_strict_guards():
    """Allow replicated Plans and guarded activation while gating host cursors."""
    _require_overlap_kernels()
    vocab = _make_byte_vocab(align=128)
    plan = compile_json_object(vocab)
    host_prog = compile_schema(vocab, "json_schema", _host_cursor_schema())
    assert isinstance(plan, Plan)
    assert isinstance(host_prog, SchemaProgram)

    eng = DeepSeekV41KeelEngine.__new__(DeepSeekV41KeelEngine)
    eng.dry_run = False
    eng.device = torch.device("cuda")
    eng.enable_cuda_graph = True
    eng.workspace = SimpleNamespace(max_seqs=8)
    eng.enable_draft = True
    eng.cfg = SimpleNamespace(num_draft_layers=3)
    eng.max_seqs = 8
    eng._last_async_verify_count = 1
    eng._last_async_verify_constraint_plan_updated = True
    eng._slot_gpu_last_sampled = [True] * 8
    eng.verify_executor = SimpleNamespace(followerless_shared_grammar=False)
    eng.mtp_executor = SimpleNamespace(followerless_shared_grammar=False)
    eng.slots = {}

    ref = c.SlotRef(0, 1)
    v_sub = c.StepSubmit(
        ticket=10,
        ops=[],
        step=c.StepBatch(
            shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 5, 0, 4, 0),
            verify_width=None,
            physical_row_budget=5,
            members=[
                c.StepMember(
                    slot_ref=ref,
                    action=p.StepAction.VERIFY,
                    input_source=p.InputSource.CHAINED,
                    spec_width=4,
                    position=10,
                    protected_prefix_end=0,
                    flags=p.MEMBER_FLAG_SAMPLE,
                    max_output=5,
                    tokens_offset=0,
                    tokens_len=0,
                    chained=None,
                    ext_offset=0,
                    ext_len=0,
                )
            ],
            tokens=[],
            ext=b"",
            step_ext_bytes=0,
        ),
    )
    d_sub = c.StepSubmit(
        ticket=11,
        ops=[],
        step=c.StepBatch(
            shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, 4, 0, 4, 0),
            verify_width=None,
            physical_row_budget=4,
            members=[
                c.StepMember(
                    slot_ref=ref,
                    action=p.StepAction.DRAFT,
                    input_source=p.InputSource.CHAINED,
                    spec_width=4,
                    position=10,
                    protected_prefix_end=0,
                    flags=p.MEMBER_FLAG_DEPENDENT_POS,
                    max_output=4,
                    tokens_offset=0,
                    tokens_len=0,
                    chained=c.ChainedInput(
                        producer_slot_ref=ref,
                        producer_ticket=10,
                        result_kind=p.ChainResultKind.LAST_SAMPLED,
                    ),
                    ext_offset=0,
                    ext_len=0,
                )
            ],
            tokens=[],
            ext=b"",
            step_ext_bytes=0,
        ),
    )

    # 1. Pure active Device Plan -> ALLOWED!
    sess_plan = GrammarSession(plan, vocab)
    st_plan = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={"type": "json_object"},
        grammar_matcher=sess_plan,
    )
    eng.slots[0] = st_plan
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is True

    # 2. Missing gpu_constraint_plan_updated -> BLOCKED.
    eng._last_async_verify_constraint_plan_updated = False
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is False
    eng._last_async_verify_constraint_plan_updated = True

    # A shared arena can still carry a locally replicated Plan.
    eng.verify_executor.followerless_shared_grammar = True
    eng.mtp_executor.followerless_shared_grammar = True
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is True

    # 4. Host cursor -> BLOCKED.
    sess_host = GrammarSession(host_prog, vocab)
    eng.slots[0] = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={"type": "json_schema"},
        grammar_matcher=sess_host,
    )
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is False

    # A single pending guard can re-anchor the dependent Draft.
    sess_trig = GrammarSession(
        plan,
        vocab,
        activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED,
        trigger_token_ids=(vocab.dsml_id,),
    )
    eng.slots[0] = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={
            "type": "json_object",
            "activation": sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            "trigger_token_ids": (vocab.dsml_id,),
        },
        grammar_matcher=sess_trig,
    )
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is True

    # 6. Fallback constraint -> BLOCKED.
    eng.slots[0] = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={"type": "json_object", "fallback": {"type": "json_object"}},
        grammar_matcher=sess_plan,
    )
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is False

    # 7. control_gate_spec -> BLOCKED.
    st_gate = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={"type": "json_object"},
        grammar_matcher=sess_plan,
    )
    st_gate.control_gate_spec = SimpleNamespace(initial_state=0, bans=(frozenset(),))
    eng.slots[0] = st_gate
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is False

    # 8. Deep stack exceeding 64-bit depth margin over (verify + draft) steps -> BLOCKED.
    sess_deep = GrammarSession(plan, vocab)
    sess_deep._stack = (1 << 60) - 1  # 30 frames deep
    eng.slots[0] = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref,
        constraint={"type": "json_object"},
        grammar_matcher=sess_deep,
    )
    assert eng._can_overlap_verify_draft(v_sub, d_sub, {0}) is False


@pytest.mark.gpu
@pytest.mark.parametrize("merged_closes", [False, True])
def test_gpu_depth2_rollout_after_overlapped_advance_parity(merged_closes):
    """Verify rollout on GPU using gathered post-Verify Device Plan state produces bit-exact masks & forced hints."""
    _require_overlap_kernels()
    device = torch.device("cuda")
    vocab = _make_byte_vocab([b"]]]]"] if merged_closes else [], align=128)
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "flag": {"type": "boolean"},
        },
        "required": ["name", "flag"],
        "additionalProperties": False,
    }
    plan = (
        compile_json_object(vocab) if merged_closes
        else compile_schema(vocab, "json_schema", schema)
    )
    assert isinstance(plan, Plan)

    sess = GrammarSession(plan, vocab)
    st = SlotState(
        slot=2,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=c.SlotRef(2, 1),
        constraint={"type": "json_schema"},
        grammar_matcher=sess,
    )
    ws_states = torch.full((4,), -1, dtype=torch.int64, device=device)
    ws_stacks = torch.zeros((4,), dtype=torch.int64, device=device)
    req_slots = torch.tensor([2], dtype=torch.int32, device=device)
    dev_cnt = torch.tensor([1], dtype=torch.int32, device=device)
    use_ws = torch.ones((1,), dtype=torch.int32, device=device)

    verify_plans = DevicePlanBatch(1, device, hints=True)
    draft_plans = DevicePlanBatch(1, device, hints=True)
    if merged_closes:
        for token in _greedy_encode(vocab, b'{"a":[[[['):
            assert sess.accept_token(token)
        assert plan.max_pop == 4 and sess.device_plan(10) is None
        assert sess.overlap_plan(5, 5) is not None
    assert verify_plans.prepare([st], steps=5 if merged_closes else 10)
    assert draft_plans.prepare([st], steps=6 if merged_closes else 10)

    toks_v = _greedy_encode(vocab, b'0]]]]' if merged_closes else b'{"na')
    assert len(toks_v) >= 2
    drafts_v = torch.zeros((1, 4), dtype=torch.int32, device=device)
    for k in range(len(toks_v) - 1):
        drafts_v[0, k] = toks_v[k]
    acc_v = torch.tensor([len(toks_v) - 1], dtype=torch.int32, device=device)
    nxt_v = torch.tensor([toks_v[-1]], dtype=torch.int32, device=device)

    verify_plans.advance_verify(
        device_req_count=dev_cnt,
        req_slot_ids=req_slots,
        drafts=drafts_v,
        accepted_counts=acc_v,
        next_tokens=nxt_v,
        out_slot_states=ws_states,
        out_slot_stacks=ws_stacks,
        eos_token_id=vocab.eos_id,
    )

    draft_plans.invalidate_binding()
    draft_plans.gather_draft_state(
        device_req_count=dev_cnt,
        req_slot_ids=req_slots,
        use_workspace_flag=use_ws,
        slot_states=ws_states,
        slot_stacks=ws_stacks,
    )
    toks_d = _greedy_encode(vocab, b'}' if merged_closes else b'me":')[:3]
    spans = torch.tensor([[0, len(toks_d) + 1, 0]], dtype=torch.int32, device=device)
    draft_mat = torch.zeros((1, 4), dtype=torch.int32, device=device)
    for k, dt in enumerate(toks_d):
        draft_mat[0, k] = dt
    words = (vocab.vocab_size + 31) // 32
    out_masks = torch.zeros((len(toks_d) + 1, words), dtype=torch.int32, device=device)
    out_active = torch.zeros((len(toks_d) + 1,), dtype=torch.uint8, device=device)
    out_forced = torch.full((len(toks_d) + 1,), -1, dtype=torch.int32, device=device)
    draft_plans.rollout(spans, draft_mat, out_masks, out_active, out_forced, 0)
    torch.cuda.synchronize()

    # Reference CPU progression through toks_v then toks_d.
    for tok in toks_v:
        assert sess.accept_token(tok)
    for step_k in range(len(toks_d) + 1):
        ref_batch = GrammarSession.fill_batch([sess], vocab_size=vocab.vocab_size)
        np.testing.assert_array_equal(
            out_masks[step_k].cpu().numpy(), ref_batch.masks.numpy()[0]
        )
        assert int(out_active[step_k].item()) == int(ref_batch.active.numpy()[0])
        if step_k < len(toks_d):
            assert sess.accept_token(toks_d[step_k])


@pytest.mark.gpu
def test_gpu_pure_device_plan_depth2_multistep_accept_reject_eos_skipped():
    """End-to-end GPU Verify(t)->Draft(t+1) persistent depth-2 pipeline across accept, reject, EOS & SKIPPED."""
    _require_overlap_kernels()
    from vllm.keel.models.deepseek_v41.engine import (
        PendingStepHandle,
    )

    device = torch.device("cuda")
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {"k": {"type": "string"}, "n": {"type": "integer"}},
        "required": ["k", "n"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)

    # Full valid JSON sequence + EOS.
    target_toks = _greedy_encode(vocab, b'{"k":"hi","n":7}') + [vocab.eos_id]
    # Drive 4 Verify waves:
    # accept 1 + bonus (2 tokens) -> overlapped Draft(1)
    # accept 3 + bonus (4 tokens) -> overlapped Draft(2)
    # accept 0 + correction (1 token) -> overlapped Draft(3)
    # accept remaining + EOS -> overlapped Draft(4) must retire as SKIPPED!
    wave_plans = [
        (1, 2),
        (3, 4),
        (0, 1),
    ]
    consumed_so_far = sum(n for _, n in wave_plans)
    rem = len(target_toks) - consumed_so_far
    assert rem >= 1
    wave_plans.append((rem - 1, rem))

    sess = GrammarSession(plan, vocab)
    ref0 = c.SlotRef(0, 1)
    st0 = SlotState(
        slot=0,
        sampling=SamplingParams(eos_token=vocab.eos_id),
        max_new_tokens=64,
        ref=ref0,
        position=4,
        last_sampled_token=0,
        constraint={"type": "json_schema"},
        grammar_matcher=sess,
    )

    from tests.keel.helpers.frontier import _tiny_cfg

    eng = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), device=device, max_seqs=4,
        enable_cuda_graph=True, enable_draft=True,
    )
    eng.slots.install(st0)
    eng._slot_gpu_last_sampled[0] = True
    eng._slot_clean[0] = False
    eng.last_ticket = 0
    eng.verify_executor = SimpleNamespace(followerless_shared_grammar=False)
    eng.mtp_executor = SimpleNamespace(followerless_shared_grammar=False)
    eng.workspace = SimpleNamespace(
        max_seqs=4,
        slots_have_identical_mla_idx=lambda _s: True,
        constraint_plan_state=torch.full((4,), -1, dtype=torch.int64, device=device),
        constraint_plan_stack=torch.zeros((4,), dtype=torch.int64, device=device),
    )

    verify_plans = DevicePlanBatch(2, device, hints=True)
    draft_plans = DevicePlanBatch(2, device, hints=True)
    req_slots = torch.tensor([0], dtype=torch.int32, device=device)
    dev_cnt = torch.tensor([1], dtype=torch.int32, device=device)
    use_ws = torch.ones((1,), dtype=torch.int32, device=device)
    no_ws = torch.zeros((1,), dtype=torch.int32, device=device)

    cursor = [0]
    wave_idx = [0]
    overlapped_launches: list[int] = []
    gpu_draft_observed_states: list[tuple[int, int]] = []
    host_expected_states: list[tuple[int, int]] = []

    def _launch_step_submit(submit, *, build_done: bool = True):
        eng.last_ticket = submit.ticket
        step = submit.step
        m = step.members[0]
        if step.shape.mode == p.ExecMode.SPEC_DRAFT:
            is_ovl = bool(eng._draft_require_gpu_verify_cg)
            if is_ovl:
                overlapped_launches.append(submit.ticket)
            assert draft_plans.prepare([st0], steps=10)
            if is_ovl:
                draft_plans.invalidate_binding()
            draft_plans.gather_draft_state(
                device_req_count=dev_cnt,
                req_slot_ids=req_slots,
                use_workspace_flag=use_ws if is_ovl else no_ws,
                slot_states=eng.workspace.constraint_plan_state,
                slot_stacks=eng.workspace.constraint_plan_stack,
            )
            ev = torch.cuda.Event()
            ev.record()
            eng._last_async_draft_count = 1
            eng._slot_gpu_draft_valid[0] = True
            # Capture the GPU state that overlapped Draft(t+1) saw!
            obs_req = draft_plans.requests[0].clone()

            def _fin_draft():
                torch.cuda.synchronize()
                eng._overlapped_draft_slots.discard(0)
                inv = 0 in eng._verify_invalidated_draft_slots
                eng._verify_invalidated_draft_slots.discard(0)
                if inv or st0.finished:
                    st0.draft_tokens.clear()
                    eng._slot_gpu_draft_valid[0] = False
                    return c.StepDone(
                        ticket=submit.ticket,
                        results=[
                            c.StepMemberResult(
                                ref0, st0.position, 0, None, p.MemberStatus.SKIPPED, 0
                            )
                        ],
                    )
                gpu_draft_observed_states.append((int(obs_req[8].item()), int(obs_req[9].item())))
                host_expected_states.append((st0.grammar_matcher._state, st0.grammar_matcher._stack))
                st0.draft_tokens = [0] * m.spec_width
                return c.StepDone(
                    ticket=submit.ticket,
                    results=[
                        c.StepMemberResult(
                            ref0, st0.position, 0, None, p.MemberStatus.OK, 0, list(st0.draft_tokens)
                        )
                    ],
                )

            h = PendingStepHandle(
                step=step, active_slots=frozenset([0]), d2h_event=ev, finalize=_fin_draft
            )
            eng._last_pending_handle = h
            return _fin_draft

        assert step.shape.mode == p.ExecMode.SPEC_VERIFY
        wi = wave_idx[0]
        wave_idx[0] += 1
        acc_k, total_emit = wave_plans[wi]
        emitted_seq = target_toks[cursor[0] : cursor[0] + total_emit]
        cursor[0] += total_emit
        assert verify_plans.prepare([st0], steps=10)
        d_mat = torch.zeros((1, max(4, acc_k)), dtype=torch.int32, device=device)
        for j in range(acc_k):
            d_mat[0, j] = emitted_seq[j]
        acc_t = torch.tensor([acc_k], dtype=torch.int32, device=device)
        nxt_t = torch.tensor([emitted_seq[-1]], dtype=torch.int32, device=device)
        verify_plans.advance_verify(
            device_req_count=dev_cnt,
            req_slot_ids=req_slots,
            drafts=d_mat,
            accepted_counts=acc_t,
            next_tokens=nxt_t,
            out_slot_states=eng.workspace.constraint_plan_state,
            out_slot_stacks=eng.workspace.constraint_plan_stack,
            eos_token_id=vocab.eos_id,
        )
        ev = torch.cuda.Event()
        ev.record()
        eng._last_async_verify_count = 1
        eng._last_async_verify_constraint_plan_updated = True
        eng._slot_gpu_last_sampled[0] = True

        def _fin_verify():
            torch.cuda.synchronize()
            finish = None
            for tok in emitted_seq:
                st0.generated += 1
                assert st0.grammar_matcher.accept_token(tok)
                if tok == vocab.eos_id or st0.grammar_matcher.is_terminated():
                    finish = p.FinishReason.EOS
                    st0.finished = True
                    break
            st0.position += len(emitted_seq)
            st0.last_sampled_token = emitted_seq[-1]
            if finish is not None and 0 in eng._overlapped_draft_slots:
                eng._verify_invalidated_draft_slots.add(0)
            return c.StepDone(
                ticket=submit.ticket,
                results=[
                    c.StepMemberResult(
                        ref0, st0.position, acc_k, finish, p.MemberStatus.OK, 0, list(emitted_seq)
                    )
                ],
            )

        h = PendingStepHandle(
            step=step, active_slots=frozenset([0]), d2h_event=ev, finalize=_fin_verify
        )
        eng._last_pending_handle = h
        return _fin_verify

    eng._launch = _launch_step_submit
    eng._drain_prefills = lambda: None
    eng._abort_prefills = lambda: None
    eng._pipeline_prefill = lambda _s: False

    def _enc_draft(ticket: int, prod_ticket: int, pos: int, dep: bool, width: int = 4) -> bytes:
        return c.encode_step_submit(
            c.StepSubmit(
                ticket=ticket,
                ops=[],
                step=c.StepBatch(
                    shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, width, 0, width, 0),
                    verify_width=None,
                    physical_row_budget=width,
                    members=[
                        c.StepMember(
                            slot_ref=ref0,
                            action=p.StepAction.DRAFT,
                            input_source=p.InputSource.CHAINED,
                            spec_width=width,
                            position=pos,
                            protected_prefix_end=0,
                            flags=p.MEMBER_FLAG_DEPENDENT_POS if dep else 0,
                            max_output=width,
                            tokens_offset=0,
                            tokens_len=0,
                            chained=c.ChainedInput(
                                producer_slot_ref=ref0,
                                producer_ticket=prod_ticket,
                                result_kind=p.ChainResultKind.LAST_SAMPLED,
                            ),
                            ext_offset=0,
                            ext_len=0,
                        )
                    ],
                    tokens=[],
                    ext=b"",
                    step_ext_bytes=0,
                ),
            )
        )

    def _enc_verify(ticket: int, draft_ticket: int, pos: int, width: int = 4) -> bytes:
        return c.encode_step_submit(
            c.StepSubmit(
                ticket=ticket,
                ops=[],
                step=c.StepBatch(
                    shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, width + 1, 0, width, 0),
                    verify_width=None,
                    physical_row_budget=width + 1,
                    members=[
                        c.StepMember(
                            slot_ref=ref0,
                            action=p.StepAction.VERIFY,
                            input_source=p.InputSource.CHAINED,
                            spec_width=width,
                            position=pos,
                            protected_prefix_end=0,
                            flags=p.MEMBER_FLAG_SAMPLE,
                            max_output=width + 1,
                            tokens_offset=0,
                            tokens_len=0,
                            chained=c.ChainedInput(
                                producer_slot_ref=ref0,
                                producer_ticket=draft_ticket,
                                result_kind=p.ChainResultKind.DRAFT_PROPOSAL,
                            ),
                            ext_offset=0,
                            ext_len=0,
                        )
                    ],
                    tokens=[],
                    ext=b"",
                    step_ext_bytes=0,
                ),
            )
        )

    # Submit interleaved waves: Draft(2) -> Verify(3) -> Draft(4, overlapped!) -> Verify(5) ->
    # Draft(6, overlapped!) -> Verify(7) -> Draft(8, overlapped!) -> Verify(9, EOS!) -> Draft(10, overlapped -> SKIPPED!).
    raws = [
        _enc_draft(2, 1, 4, dep=False, width=4),
        _enc_verify(3, 2, 4, width=4),
        _enc_draft(4, 3, 4, dep=True, width=4),
        _enc_verify(5, 4, 6, width=4),
        _enc_draft(6, 5, 6, dep=True, width=4),
        _enc_verify(7, 6, 10, width=4),
        _enc_draft(8, 7, 10, dep=True, width=4),
        _enc_verify(9, 8, 11, width=max(4, rem - 1)),
        _enc_draft(10, 9, 11, dep=True, width=4),
    ]
    dones_raw = eng._submit_steps_persistent(raws, encode=True, drain_end=True)
    dones = [c.decode_step_done(b) for b in dones_raw]

    assert len(dones) == 9
    # All 4 dependent drafts (tickets 4, 6, 8, 10) MUST have launched overlapped behind Verify!
    assert overlapped_launches == [4, 6, 8, 10]
    # GPU-gathered post-Verify (state, stack) seen by overlapped Drafts (4, 6, 8) MUST match
    # host GrammarSession 100% bit-for-bit!
    assert len(gpu_draft_observed_states) == 4  # drafts 2, 4, 6, 8 (draft 10 was SKIPPED!)
    assert gpu_draft_observed_states == host_expected_states
    # Draft 10 (overlapped behind EOS Verify 9) MUST retire cleanly as SKIPPED!
    assert dones[7].results[0].finish_reason == p.FinishReason.EOS
    assert dones[8].results[0].status == p.MemberStatus.SKIPPED
    assert sess.is_terminated()
    assert int(eng.workspace.constraint_plan_state[0].item()) == -1
