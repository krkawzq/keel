# SPDX-License-Identifier: Apache-2.0
"""Multi-process TP4 CPU and 4-GPU SM90 CUDA Graph tests for SharedVerifyGrammarArena."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
from vllm.keel.models.deepseek_v41.schema_plan import _WS, SchemaProgram, _Compiler
from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.grammar import (
    RING_SLOTS,
    GrammarSession,
    SharedVerifyGrammarArena,
    VerifyGrammarArenaSpec,
    cuda_host_register_shm,
)
from vllm.keel.runtime.slot_table import SlotState

_HOPPER_4GPU = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 4
    or torch.cuda.get_device_capability()[0] != 9,
    reason="4x SM90 GPUs required for TP4 Verify CUDA Graph shared-arena test",
)


def _aligned_vocab(vocab_size: int = 1024) -> Vocab:
    pieces = [bytes([i]) for i in range(256)] + [b"<eos>"]
    pieces.extend([b'{"', b'":', b'",', b'"}', b"true", b"false", b"alpha", b"beta"])
    while len(pieces) < vocab_size:
        pieces.append(f"<t{len(pieces)}>".encode("ascii"))
    return Vocab(pieces, eos_id=256)


def _encode_tokens(vocab: Vocab, text: bytes) -> list[int]:
    by_b = {}
    for tid, tok in enumerate(vocab.decoded_tokens):
        if tid != vocab.eos_id and tok and tok not in by_b:
            by_b[tok] = tid
    max_l = max(len(k) for k in by_b)
    out = []
    pos = 0
    while pos < len(text):
        for ln in range(min(max_l, len(text) - pos), 0, -1):
            sub = text[pos : pos + ln]
            if sub in by_b:
                out.append(by_b[sub])
                pos += ln
                break
        else:
            raise AssertionError(f"cannot encode {text[pos:pos+1]!r}")
    return out


def _build_schema_and_tokens(vocab: Vocab):
    schema = {
        "type": "object",
        "properties": {
            "alpha": {"type": "integer"},
            "beta": {"type": "boolean"},
        },
        "required": ["alpha", "beta"],
        "additionalProperties": False,
    }
    rule = _Compiler(schema).build()
    prog = SchemaProgram(vocab, (_WS, ("value", rule, False), _WS), response=True, use_native=True)
    toks = _encode_tokens(vocab, b'{"alpha":42,"beta":true}')
    return prog, toks


def _simple_device_plan(vocab: Vocab) -> Plan:
    words = (vocab.vocab_size + 31) // 32
    masks = np.zeros((3, words), dtype=np.int32)
    masks[0, 37 >> 5] = 1 << (37 & 31)
    masks[1, vocab.eos_id >> 5] = 1 << (vocab.eos_id & 31)
    masks[2, 70 >> 5] = 1 << (70 & 31)
    return Plan(
        masks=masks,
        mask_ids=np.asarray([0, 1, 1, 2], dtype=np.int32),
        offsets=np.asarray([0, 1, 1, 1, 2], dtype=np.int32),
        tokens=np.asarray([37, 70], dtype=np.int32),
        targets=np.asarray([1, 1], dtype=np.int32),
        defaults=np.full(4, -1, dtype=np.int32),
        effects=np.asarray([(2 << 16) | (1 << 8), 1], dtype=np.int32),
        contexts=np.asarray([0, 3, 0, 0], dtype=np.int32),
    )


def _tp4_cpu_worker(rank: int, tp_size: int, spec: VerifyGrammarArenaSpec, barrier, out_q):
    """Spawned TP4 worker verifying bit-exact zero-copy follower masks across 6 ping-pong cycles."""
    vocab = _aligned_vocab(spec.vocab_size)
    prog, toks = _build_schema_and_tokens(vocab)
    local_w = spec.vocab_size // tp_size
    vocab_begin = rank * local_w

    arena = (
        SharedVerifyGrammarArena.attach_follower(spec, rank, pin_memory=False)
        if rank > 0
        else None
    )
    try:
        # Followers intentionally keep grammar_matcher=None (zero host grammar compute!).
        s0 = SlotState(
            0,
            SamplingParams(),
            64,
            ref=c.SlotRef(0, 1),
            grammar_matcher=GrammarSession(prog, vocab) if rank == 0 else None,
        )
        s1 = SlotState(
            1,
            SamplingParams(),
            64,
            ref=c.SlotRef(1, 1),
            grammar_matcher=None,  # unconstrained peer
        )
        # Reference local ring (only constructed on followers to validate bit-exactness).
        ref_s0 = SlotState(
            0,
            SamplingParams(),
            64,
            ref=c.SlotRef(0, 1),
            grammar_matcher=GrammarSession(prog, vocab),
        )
        ref_ring = VerifyMaskRing(spec.max_reqs, local_w, pin_memory=False)
        ring = VerifyMaskRing(
            spec.max_reqs,
            local_w,
            pin_memory=False,
            shared_arena=arena,
        ) if rank > 0 else None

        barrier.wait(timeout=20)
        cursor = 0
        for step_seq in range(1, 7):
            draft = toks[cursor : cursor + 3]
            if len(draft) < 3:
                draft = draft + [vocab.eos_id] * (3 - len(draft))
            qlen = [4, 2]
            if rank > 0:
                buf = ring.arm_verify_overlap(
                    step_seq, [s0, s1], qlen, vocab_begin, local_w
                )
                assert buf.worker is not None
                buf.worker.result()
                assert buf.error is None
                # Compare follower zero-copy view against local reference.
                ref_buf = ref_ring.arm_verify_overlap(
                    step_seq, [ref_s0, s1], qlen, vocab_begin, local_w
                )
                ref_buf.pinned_draft_in[0, :3] = torch.tensor(draft, dtype=torch.int32)
                ref_buf.pinned_draft_in[1, :1] = torch.tensor([10], dtype=torch.int32)
                ref_ring._store(ref_buf.draft_ready_seq.data_ptr(), step_seq, 3)
                assert ref_buf.worker is not None
                ref_buf.worker.result()

                nrows = sum(qlen)
                assert torch.equal(
                    buf.row_mask_pin[:nrows], ref_buf.row_mask_pin[:nrows]
                ), f"rank {rank} step {step_seq} active mismatch"
                assert torch.equal(
                    buf.forced_tokens_pin[:nrows], ref_buf.forced_tokens_pin[:nrows]
                ), f"rank {rank} step {step_seq} forced mismatch"
                for row_idx in range(nrows):
                    if int(buf.row_mask_pin[row_idx]):
                        assert torch.equal(
                            buf.bitmask_pin[row_idx], ref_buf.bitmask_pin[row_idx]
                        ), f"rank {rank} step {step_seq} row {row_idx} bitmask mismatch"

                ring.acknowledge_retired(step_seq)
                if cursor < len(toks):
                    assert ref_s0.grammar_matcher.accept_token(toks[cursor])
            barrier.wait(timeout=20)
            cursor = min(cursor + 1, len(toks))

        if ring is not None:
            ring.close()
        ref_ring.close()
        out_q.put((rank, "ok"))
    except BaseException as exc:
        out_q.put((rank, repr(exc)))
    finally:
        if arena is not None:
            arena.close()


def test_shared_verify_arena_tp4_multiprocess_bit_exact():
    """b: Rank 0 computes Verify anchors & tails once; 3 followers receive bit-exact zero-copy shards."""
    tp_size = 4
    max_reqs = 4
    max_rows = max_reqs * 6
    vocab_size = 1024
    local_w = vocab_size // tp_size

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(tp_size)
    out_q = ctx.Queue()

    arena0 = SharedVerifyGrammarArena.create_owner(
        tp_size, max_reqs, max_rows, vocab_size, pin_memory=False
    )
    procs = [
        ctx.Process(
            target=_tp4_cpu_worker,
            args=(r, tp_size, arena0.spec, barrier, out_q),
        )
        for r in range(1, tp_size)
    ]
    for proc in procs:
        proc.start()

    try:
        vocab = _aligned_vocab(vocab_size)
        prog, toks = _build_schema_and_tokens(vocab)
        s0 = SlotState(
            0,
            SamplingParams(),
            64,
            ref=c.SlotRef(0, 1),
            grammar_matcher=GrammarSession(prog, vocab),
        )
        s1 = SlotState(1, SamplingParams(), 64, ref=c.SlotRef(1, 1), grammar_matcher=None)
        ring0 = VerifyMaskRing(max_reqs, local_w, pin_memory=False, shared_arena=arena0)
        barrier.wait(timeout=20)

        cursor = 0
        for step_seq in range(1, 7):
            draft = toks[cursor : cursor + 3]
            if len(draft) < 3:
                draft = draft + [vocab.eos_id] * (3 - len(draft))
            qlen = [4, 2]
            buf = ring0.arm_verify_overlap(step_seq, [s0, s1], qlen, 0, local_w)
            buf.pinned_draft_in[0, :3] = torch.tensor(draft, dtype=torch.int32)
            buf.pinned_draft_in[1, :1] = torch.tensor([10], dtype=torch.int32)
            ring0._store(buf.draft_ready_seq.data_ptr(), step_seq, 3)
            assert buf.worker is not None
            buf.worker.result()
            assert buf.error is None
            if cursor < len(toks):
                assert s0.grammar_matcher.accept_token(toks[cursor])
            barrier.wait(timeout=20)
            cursor = min(cursor + 1, len(toks))

        ring0.close()
        for proc in procs:
            proc.join(timeout=20)
            assert proc.exitcode == 0
        results = dict(out_q.get(timeout=5) for _ in range(tp_size - 1))
        assert results == {1: "ok", 2: "ok", 3: "ok"}
    finally:
        arena0.close()
        while not out_q.empty():
            print("worker_msg:", out_q.get_nowait())
        for proc in procs:
            proc.join(timeout=5)


def _abort_follower_worker(spec: VerifyGrammarArenaSpec, started, ready_ev, out_q):
    started.set()
    arena = SharedVerifyGrammarArena.attach_follower(spec, 1, pin_memory=False)
    try:
        ready_ev.set()
        dummy_s = [SlotState(0, SamplingParams(), 16, ref=c.SlotRef(0, 1))]
        arena.wait_anchors(1, dummy_s, [1], timeout_s=5.0)
        out_q.put("unexpected_ok")
    except RuntimeError as exc:
        out_q.put(f"aborted:{exc}")
    finally:
        arena.close()


def test_shared_verify_arena_abort_propagates_without_hang():
    """b: Owner abort immediately wakes and fails waiting followers."""
    ctx = mp.get_context("spawn")
    started = ctx.Event()
    ready_ev = ctx.Event()
    out_q = ctx.Queue()
    arena0 = SharedVerifyGrammarArena.create_owner(2, 2, 12, 1024, pin_memory=False)
    proc = ctx.Process(
        target=_abort_follower_worker, args=(arena0.spec, started, ready_ev, out_q)
    )
    proc.start()
    try:
        # Keep interpreter startup and torch imports outside the IPC deadlines.
        assert started.wait(timeout=30)
        assert ready_ev.wait(timeout=10)
        arena0.abort()
        proc.join(timeout=10)
        assert proc.exitcode == 0
        msg = out_q.get(timeout=5)
        assert msg.startswith("aborted:"), msg
    finally:
        arena0.close()
        proc.join(timeout=10)


def _tp4_4gpu_graph_worker(
    rank: int, tp_size: int, spec: VerifyGrammarArenaSpec, barrier, out_q
):
    """Run one TP4 rank on its dedicated SM90 GPU with CUDA Graph replay over SharedVerifyGrammarArena."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    vocab = _aligned_vocab(spec.vocab_size)
    prog, toks = _build_schema_and_tokens(vocab)
    dev_plan = _simple_device_plan(vocab)
    local_w = spec.vocab_size // tp_size
    vocab_begin = rank * local_w
    shard_words = local_w // 32

    arena = (
        SharedVerifyGrammarArena.create_owner(
            tp_size,
            spec.max_reqs,
            spec.max_rows,
            spec.vocab_size,
            register=cuda_host_register_shm,
        )
        if rank == 0
        else None
    )
    # Rank 0 creates its own arena in parent; here all 4 ranks attach/use spec passed from parent.
    if arena is not None:
        arena.close()

    arena = (
        SharedVerifyGrammarArena.attach_follower(
            spec, rank, register=cuda_host_register_shm
        )
        if rank > 0
        else None
    )
    try:
        if rank == 0:
            raise AssertionError("parent runs rank 0")
        ring = VerifyMaskRing(
            spec.max_reqs,
            local_w,
            pin_memory=True,
            shared_arena=arena,
        )
        aux_stream = torch.cuda.Stream(device=device)
        controls = FusedSamplingBuffers(
            device, spec.vocab_size, vocab_begin, local_w, spec.max_reqs, 12, mask_ring=ring
        )
        # Slot 0: Device Plan (every rank has Plan on GPU); Slot 1: Host SchemaProgram (Follower has None!).
        dev_slot = SlotState(
            0, SamplingParams(), 64, ref=c.SlotRef(0, 1), grammar_matcher=GrammarSession(dev_plan, vocab)
        )
        host_slot = SlotState(
            1, SamplingParams(), 64, ref=c.SlotRef(1, 1), grammar_matcher=None
        )
        # Reference host session solely to verify GPU output bit-exactness on this rank's shard.
        ref_host = GrammarSession(prog, vocab)

        spans = torch.tensor([[0, 3, 50], [3, 3, 1]], dtype=torch.int32, device=device)
        drafts = torch.tensor([[37, 70, 0], [0, 0, 0]], dtype=torch.int32, device=device)
        row_count = torch.tensor([6], dtype=torch.int32, device=device)

        def run_graph():
            controls.start_verify_rollout(aux_stream, spans, drafts, live_rows=row_count)
            controls.stage_verify(-1, 1, row_count, aux_stream)

        run_graph()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_graph()
        torch.cuda.synchronize(device)

        barrier.wait(timeout=20)
        cursor = 0
        for step_seq in range(1, 5):
            d_toks = toks[cursor : cursor + 2]
            drafts[1, 0] = d_toks[0]
            drafts[1, 1] = d_toks[1]
            # On Follower ranks, host_slot has grammar_matcher=None (zero host compute),
            # so prepare_device_verify sees only dev_slot on device (device_rows == {0}).
            controls.prepare_device_verify([dev_slot, host_slot])
            assert controls.device_rows == {0}

            ring.arm_verify_overlap(step_seq, [host_slot], [3], vocab_begin, local_w)
            seq = ring.stage(
                [dev_slot, host_slot],
                [[12, 37, 70], [toks[cursor - 1] if cursor > 0 else 0, d_toks[0], d_toks[1]]],
                controls.device_rows,
            )
            assert seq == step_seq
            controls.prepare_stage(seq, 6)
            graph.replay()
            controls.retire_device_verify()
            torch.cuda.synchronize(device)
            ring.acknowledge_retired(step_seq)

            # Verify GPU bitmasks & flags on this rank's shard match CPU reference bit-for-bit!
            assert controls.grammar_active_dev[:6].tolist() == [1, 1, 1, 1, 1, 1]
            shard = slice(vocab_begin // 32, vocab_begin // 32 + shard_words)
            assert (
                controls.grammar_bitmask_dev[:3].cpu().tolist()
                == dev_plan.masks[[0, 2, 1], shard].tolist()
            )
            # Check host rows [3, 4, 5] against local CPU reference.
            prev_ref = ref_host.fork(preview=True)
            exp_masks = []
            for k in range(3):
                if k > 0:
                    assert prev_ref.accept_token(d_toks[k - 1])
                m = prev_ref._next_mask()
                assert m is not None
                exp_masks.append(m.numpy()[0, shard].tolist())
            assert controls.grammar_bitmask_dev[3:6].cpu().tolist() == exp_masks, (
                f"GPU rank {rank} step {step_seq} host mask mismatch"
            )
            assert ref_host.accept_token(d_toks[0])
            cursor += 1
            barrier.wait(timeout=20)

        ring.close()
        out_q.put((rank, "ok"))
    except BaseException as exc:
        out_q.put((rank, repr(exc)))
    finally:
        if arena is not None:
            arena.close()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@_HOPPER_4GPU
def test_shared_verify_arena_tp4_4gpu_cuda_graph():
    """Four-GPU SM90 replay of captured Verify CUDA Graphs over zero-copy POSIX SHM."""
    tp_size = 4
    max_reqs = 4
    max_rows = max_reqs * 6
    vocab_size = 1024
    local_w = vocab_size // tp_size
    shard_words = local_w // 32

    torch.cuda.set_device(0)
    device0 = torch.device("cuda:0")
    arena0 = SharedVerifyGrammarArena.create_owner(
        tp_size,
        max_reqs,
        max_rows,
        vocab_size,
        register=cuda_host_register_shm,
    )
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(tp_size)
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_tp4_4gpu_graph_worker,
            args=(r, tp_size, arena0.spec, barrier, out_q),
        )
        for r in range(1, tp_size)
    ]
    for proc in procs:
        proc.start()

    try:
        vocab = _aligned_vocab(vocab_size)
        prog, toks = _build_schema_and_tokens(vocab)
        dev_plan = _simple_device_plan(vocab)

        ring0 = VerifyMaskRing(max_reqs, local_w, pin_memory=True, shared_arena=arena0)
        aux_stream = torch.cuda.Stream(device=device0)
        controls = FusedSamplingBuffers(
            device0, vocab_size, 0, local_w, max_reqs, 12, mask_ring=ring0
        )
        dev_slot = SlotState(
            0, SamplingParams(), 64, ref=c.SlotRef(0, 1), grammar_matcher=GrammarSession(dev_plan, vocab)
        )
        host_slot = SlotState(
            1, SamplingParams(), 64, ref=c.SlotRef(1, 1), grammar_matcher=GrammarSession(prog, vocab)
        )

        spans = torch.tensor([[0, 3, 50], [3, 3, 1]], dtype=torch.int32, device=device0)
        drafts = torch.tensor([[37, 70, 0], [0, 0, 0]], dtype=torch.int32, device=device0)
        row_count = torch.tensor([6], dtype=torch.int32, device=device0)

        def run_graph():
            controls.start_verify_rollout(aux_stream, spans, drafts, live_rows=row_count)
            controls.stage_verify(-1, 1, row_count, aux_stream)

        run_graph()
        torch.cuda.synchronize(device0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_graph()
        torch.cuda.synchronize(device0)

        barrier.wait(timeout=20)
        cursor = 0
        for step_seq in range(1, 5):
            d_toks = toks[cursor : cursor + 2]
            drafts[1, 0] = d_toks[0]
            drafts[1, 1] = d_toks[1]
            assert not controls.prepare_device_verify([dev_slot, host_slot])
            assert controls.device_rows == {0}

            buf = ring0.arm_verify_overlap(step_seq, [host_slot], [3], 0, local_w)
            buf.pinned_draft_in[0, :2] = torch.tensor(d_toks, dtype=torch.int32)
            ring0._store(buf.draft_ready_seq.data_ptr(), step_seq, 3)

            seq = ring0.stage(
                [dev_slot, host_slot],
                [[12, 37, 70], [toks[cursor - 1] if cursor > 0 else 0, d_toks[0], d_toks[1]]],
                controls.device_rows,
            )
            assert seq == step_seq
            controls.prepare_stage(seq, 6)
            graph.replay()
            controls.retire_device_verify()
            torch.cuda.synchronize(device0)

            assert controls.grammar_active_dev[:6].tolist() == [1, 1, 1, 1, 1, 1]
            shard = slice(0, shard_words)
            assert (
                controls.grammar_bitmask_dev[:3].cpu().tolist()
                == dev_plan.masks[[0, 2, 1], shard].tolist()
            )
            assert host_slot.grammar_matcher.accept_token(d_toks[0])
            cursor += 1
            barrier.wait(timeout=20)

        ring0.close()
        for proc in procs:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        results = dict(out_q.get(timeout=5) for _ in range(tp_size - 1))
        assert results == {1: "ok", 2: "ok", 3: "ok"}
    finally:
        arena0.close()
        while not out_q.empty():
            print("gpu_worker_msg:", out_q.get_nowait())
        for proc in procs:
            proc.join(timeout=5)


def test_shared_anchors_only_write_active_shards():
    vocab = _aligned_vocab()
    program = _simple_device_plan(vocab)
    owner = SharedVerifyGrammarArena.create_owner(2, 64, 384, 1024, pin_memory=False)
    peer = SharedVerifyGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    ring = VerifyMaskRing(64, 512, pin_memory=False, shared_arena=owner)
    try:
        states = [SlotState(i, SamplingParams(), 32) for i in range(64)]
        states[31].set_grammar_matcher(GrammarSession(program, vocab))
        states[40].set_grammar_matcher(
            GrammarSession(program, vocab, activation=2, trigger_token_ids=(12,))
        )
        for rank in (owner, peer):
            rank.rank_views()[0].fill_(19)
        _, _, active, forced = ring.sync_fill_shared(states, [[0]] * 64, 0, 512)
        assert active.nonzero().flatten().tolist() == [31]
        assert forced[31] == 37 and forced[40] == -1
        for rank in (owner, peer):
            rows = rank.rank_views()[0][384:448]
            assert rows[:31].eq(19).all() and rows[32:].eq(19).all()
        assert owner.rank_views()[0][384 + 31, 1] == 1 << 5
        assert peer.rank_views()[0][384 + 31].eq(0).all()
        peer.ack_slot(1)
        states[31].set_grammar_matcher(None)
        for seq in range(2, 2 + RING_SLOTS):
            ring.sync_fill_shared(states, [[0]] * 64, 0, 512)
            peer.ack_slot(seq)
            if seq <= RING_SLOTS:
                assert owner.rank_views()[0][384 + 31, 1] == 1 << 5
                assert peer.rank_views()[0][384 + 31].eq(0).all()
        for rank in (owner, peer):
            masks, flags, hints = rank.rank_views()
            assert masks[384 + 31].eq(-1).all()
            assert flags[384 + 31] == 0 and hints[384 + 31] == -1
    finally:
        ring.close()
        peer.close()
        owner.close()


@pytest.mark.parametrize("owner", [True, False])
def test_inactive_verify_guard_is_rank_uniform(owner):
    vocab = _aligned_vocab()
    trigger = dict(activation=2, trigger_token_ids=(12,))
    matcher = (
        GrammarSession(_simple_device_plan(vocab), vocab, **trigger) if owner else None
    )
    state = SlotState(
        0, SamplingParams(eos_token=256), 32,
        constraint=trigger, grammar_matcher=matcher,
    )
    assert state.inactive_for_verify(2, [8, 10])
    assert state.constraint_trigger_guard_token() == 12
    assert not state.inactive_for_verify(2, None)
    assert not state.inactive_for_verify(2, [8, 12])
    assert not state.inactive_for_verify(2, [256, 10])
    assert not state.inactive_for_verify(2, [8])
    state.record_generated_token(12)
    assert not state.inactive_for_verify(2, [8, 10])
    assert not state.inactive_for_verify(2, None)


def test_unknown_drafts_cannot_skip_a_reachable_trigger():
    state = SlotState(
        0, SamplingParams(), 32,
        constraint=dict(activation=2, trigger_token_ids=(4, 4, 5), bound_token_id=5),
    )
    state.record_generated_token(4)
    assert not state.inactive_for_verify(2, [4, 5])
    assert not state.inactive_for_verify(2, None)


def test_native_k5_shared_tail_stops_at_eos_and_first_rejection():
    vocab = _aligned_vocab()
    rule = _Compiler({"type": "string"}).build()
    program = SchemaProgram(
        vocab, (_WS, ("value", rule, False), _WS), response=True, use_native=True
    )
    states = [
        SlotState(
            i, SamplingParams(), 32, grammar_matcher=GrammarSession(program, vocab)
        )
        for i in range(4)
    ]
    drafts = [
        [34, 97, 34, vocab.eos_id, 97],
        [34, 97, 98, 99, 100],
        [34, 97, 0, 98, 99],
        [34, 97, 34, vocab.eos_id, 97],
    ]
    owner = SharedVerifyGrammarArena.create_owner(4, 4, 24, 1024, pin_memory=False)
    followers = [
        SharedVerifyGrammarArena.attach_follower(owner.spec, i, pin_memory=False)
        for i in range(1, 4)
    ]
    ring = VerifyMaskRing(4, 256, pin_memory=False, shared_arena=owner)
    try:
        buf = ring.arm_verify_overlap(1, states, [6] * 4, 0, 256)
        buf.pinned_draft_in.copy_(torch.tensor(drafts, dtype=torch.int32))
        ring._store(buf.draft_ready_seq.data_ptr(), 1, 3)
        buf.worker.result(timeout=5)
        assert buf.error is None
        masks = torch.cat([a.rank_views()[0][24:] for a in [owner, *followers]], dim=1)
        for i, draft in enumerate(drafts):
            session = GrammarSession(program, vocab)
            live = True
            for j, token in enumerate(draft, 1):
                row = 6 * i + j
                live = (
                    live and session.accept_token(token) and not session.is_terminated()
                )
                assert bool(buf.row_mask_pin[row]) == live
                if live:
                    expected = torch.empty_like(masks[row : row + 1])
                    assert session.fill_next_token_bitmask(expected)
                    assert torch.equal(masks[row], expected[0])
                else:
                    assert buf.forced_tokens_pin[row].item() == -1
    finally:
        ring.close()
        for follower in followers:
            follower.close()
        owner.close()
