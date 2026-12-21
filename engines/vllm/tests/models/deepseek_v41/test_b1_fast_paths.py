# SPDX-License-Identifier: Apache-2.0
"""Unit tests for single-request (B=1) Verify/Engram/sampling fast paths."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.graph_buffers import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.sampling import (
    FusedSamplingBuffers,
    can_fuse_masked_greedy,
)
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor


def _make_slot_state(
    *,
    slot: int = 0,
    generation: int = 1,
    position: int = 32,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    banned_tokens: tuple[int, ...] = (),
    dynamic_bans: tuple[int, ...] = (),
    guard_token: int = -1,
    control_gate_spec: Any = None,
    control_gate_state: int = 0,
) -> Any:
    sampling = SimpleNamespace(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
    )
    st = SimpleNamespace(
        slot=slot,
        ref=SimpleNamespace(generation=generation),
        position=position,
        finished=False,
        in_thinking=False,
        thinking_budget=None,
        thinking_end_token_id=None,
        thinking_tokens_used=0,
        logprobs=None,
        prompt_logprobs=None,
        sampling=sampling,
        min_p=min_p,
        banned_tokens=banned_tokens,
        grammar_matcher=None,
        constraint=None,
        control_gate_spec=control_gate_spec,
        control_gate_state=control_gate_state,
        _constraint_tracker=None,
        dynamic_banned_tokens=lambda extra_generated=(): dynamic_bans,
        constraint_trigger_guard_token=lambda: guard_token,
        effective_verify_guard_token=lambda: guard_token,
        is_constraint_active=lambda: False,
        needs_trigger_preview=lambda _steps=0: False,
    )
    return st


def test_can_fuse_masked_greedy_large_and_duplicate_banned_tuples() -> None:
    st_large = _make_slot_state(banned_tokens=tuple(range(10, 1282)))
    assert can_fuse_masked_greedy([st_large], verify=True, tp_size=8) is False

    # Duplicates with <= 4 distinct tokens must remain eligible.
    st_dups = _make_slot_state(banned_tokens=(7, 7, 7, 7, 9))
    assert can_fuse_masked_greedy([st_dups], verify=True, tp_size=8) is True

    st_small = _make_slot_state(banned_tokens=(1, 2, 3, 4))
    assert can_fuse_masked_greedy([st_small], verify=True, tp_size=8) is True

    st_guard = _make_slot_state(banned_tokens=(1, 2), guard_token=42)
    assert can_fuse_masked_greedy([st_guard], verify=True, tp_size=8) is False


def test_prepare_controls_b1_fast_path_parity_cpu() -> None:
    buf = FusedSamplingBuffers(
        torch.device("cpu"),
        vocab_size=256,
        vocab_begin=0,
        local_width=256,
        req_cap=1,
        row_cap=6,
    )

    large_bans = tuple(range(10, 40))
    st_gate = _make_slot_state(
        banned_tokens=large_bans,
        dynamic_bans=(3, 5),
        guard_token=17,
        temperature=0.6,
        top_k=20,
        top_p=0.95,
        min_p=0.05,
    )

    # First call populates the upload buffer and sets _control_key.
    overflow1 = buf.prepare_controls([st_gate], verify=True, include_filters=True)
    assert overflow1 is True
    assert buf.has_guard is True
    assert buf._control_key == ([(3, 5)], [17], [(20, 0.95, 0.05)])

    # Non-filtered verify must still zero trigger_fired_dev when guard >= 0.
    buf.trigger_fired_dev.fill_(1)
    overflow2 = buf.prepare_controls(
        [st_gate], verify=True, include_filters=True, filtered_verify=False
    )
    assert overflow2 is True
    assert buf.has_guard is True
    assert int(buf.trigger_fired_dev[0].item()) == 0

    # Changing guard token invalidates the fast path and updates _control_key.
    st_gate_after = _make_slot_state(
        banned_tokens=large_bans,
        dynamic_bans=(3, 5),
        guard_token=-1,
        temperature=0.6,
        top_k=20,
        top_p=0.95,
        min_p=0.05,
    )
    overflow3 = buf.prepare_controls([st_gate_after], verify=True, include_filters=True)
    assert overflow3 is True
    assert buf.has_guard is False
    assert buf._control_key == ([(3, 5)], [-1], [(20, 0.95, 0.05)])


def test_gather_workspace_state_skips_dead_adaptive_plan_for_non_ragged_small_b(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", raising=False)

    calls: list[str] = []

    def _make_buf(*, bucket_reqs: int, ragged_verify: bool) -> StaticGraphStepBuffers:
        b = StaticGraphStepBuffers.__new__(StaticGraphStepBuffers)
        b.mode = "verify"
        b.bucket_reqs = bucket_reqs
        b.ragged_verify = ragged_verify
        b._use_gpu_gather = True
        b._gather_op = lambda *args: calls.append("gather")
        b._adaptive_plan_op = lambda *args: calls.append("adaptive")
        b._adaptive_plan_supports_mass = False
        b._adaptive_plan_supports_draft_end = False
        b._gather_supports_causal_limits = True
        b._gather_supports_separate_idx = True
        b._gather_supports_dependent_pos = False
        b._gather_supports_lengths = False
        b.ctx_regime = 0
        b.stochastic = False
        b.row_causal_limits_by_cr = {}
        b.comp_seq_lens_by_cr = {}
        b.adaptive_row_budget = torch.zeros(1, dtype=torch.int32)
        b.adaptive_min_survival = torch.zeros(1, dtype=torch.float32)
        b.adaptive_engram_row_map = None
        b.adaptive_selected_k = None
        b.sentinel_req = 1
        b.req_slot_ids = None
        b.device_requests = None
        b.gather_flags = None
        b.committed_tokens = None
        b.query_spans = None
        b.row_requests = None
        b.positions_i32 = None
        b.device_rows = None
        b.seq_lens = None
        b.new_ends = None
        b.query_start_loc = None
        b.input_source_flags = None
        b.safe_slot_idx = None
        b.positions = None
        b.input_ids = None
        b.anchors = None
        b.draft_mat = None
        b.swa_early_valid_begin = None
        b.swa_early_valid_end = None
        b.swa_late_valid_begin = None
        b.swa_late_valid_end = None
        b.swa_draft_valid_begin = None
        b.swa_draft_valid_end = None
        b.rng_seed = None
        b.rng_counter = None
        b.q_stats = None
        b.page_table = None
        b.page_counts = None
        b._idx_map_1 = None
        b._cr1 = 1
        b._idx_map_2 = None
        b._cr2 = 2
        b.cfg = SimpleNamespace(page_tokens=64, vocab_size=256)
        b.page_table_idx = None
        b.page_counts_idx = None
        b.anchor_positions = None
        b.workspace = SimpleNamespace(
            draft_confidence_probs=torch.zeros(1),
            swa_early_valid_begin=None,
            swa_early_valid_end=None,
            swa_late_valid_begin=None,
            swa_late_valid_end=None,
            swa_draft_valid_begin=None,
            swa_draft_valid_end=None,
            rng_seed=None,
            rng_counter=None,
            draft_q_stats=None,
            last_sampled_tokens=None,
            draft_tokens=None,
        )
        return b

    # Non-ragged B=1 skips the no-op adaptive plan kernel.
    calls.clear()
    b_skip = _make_buf(bucket_reqs=1, ragged_verify=False)
    b_skip.gather_workspace_state()
    assert calls == ["gather"]
    assert b_skip.has_adaptive_plan is False

    # Ragged B=1 or B >= 5 still invokes the adaptive plan kernel.
    calls.clear()
    b_rag = _make_buf(bucket_reqs=1, ragged_verify=True)
    b_rag.gather_workspace_state()
    assert calls == ["adaptive", "gather"]
    assert b_rag.has_adaptive_plan is True

    calls.clear()
    b_b5 = _make_buf(bucket_reqs=5, ragged_verify=False)
    b_b5.gather_workspace_state()
    assert calls == ["adaptive", "gather"]
    assert b_b5.has_adaptive_plan is True

    # Explicit env override lowering min_b to 1 re-enables adaptive plan for B=1.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "1")
    calls.clear()
    b_env = _make_buf(bucket_reqs=1, ragged_verify=False)
    b_env.gather_workspace_state()
    assert calls == ["adaptive", "gather"]
    assert b_env.has_adaptive_plan is True


def test_check_spec_schedule_control_gate_hash_sensitivity() -> None:
    recorded: list[int] = []

    class _Arena:
        def check_decision_digest(self, ticket, phase, digest, local_desc=None):
            recorded.append(int(digest))

    eng = DeepSeekV41KeelEngine.__new__(DeepSeekV41KeelEngine)
    eng._mask_ring = SimpleNamespace(
        _shared_arena=_Arena(),
        _pending=None,
        sequence=7,
    )
    eng.verify_executor = SimpleNamespace(constraint_eos_id=2)
    eng._draft_require_gpu_verify_cg = False
    eng._verify_require_gpu_draft_cg = True
    eng._slot_gpu_last_sampled = [False] * 4
    eng._slot_gpu_draft_valid = [True] * 4

    gate = object()
    batch = SimpleNamespace(shape=SimpleNamespace(mode=ExecMode.SPEC_VERIFY))
    member = SimpleNamespace(spec_width=5)

    st_s0 = _make_slot_state(
        control_gate_spec=gate, control_gate_state=0, guard_token=99
    )
    st_s1 = _make_slot_state(
        control_gate_spec=gate, control_gate_state=1, guard_token=-1
    )
    st_g2 = _make_slot_state(
        control_gate_spec=gate, control_gate_state=0, guard_token=42
    )

    eng._check_spec_schedule(101, batch, [(0, member, st_s0, None)])
    eng._check_spec_schedule(101, batch, [(0, member, st_s1, None)])
    eng._check_spec_schedule(101, batch, [(0, member, st_g2, None)])

    assert len(recorded) == 3
    # Domain bit 0 must remain 0 on the fast integer hash path.
    assert all((d & 1) == 0 for d in recorded)
    assert len(set(recorded)) == 3


def test_check_spec_schedule_adaptive_verify_and_plan_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.kernel_types import StepBucket

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", raising=False)

    def _make_engine(has_plan: bool) -> tuple[DeepSeekV41KeelEngine, list[int]]:
        recorded: list[int] = []

        class _Arena:
            def check_decision_digest(self, ticket, phase, digest, local_desc=None):
                recorded.append(int(digest))

        runner = CudaGraphBucketRunner(torch.device("cpu"), rank=0, tp_size=2)
        runner.register_buckets(
            [StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1], contexts=[1024])]
        )
        buf = StaticGraphStepBuffers.__new__(StaticGraphStepBuffers)
        buf.has_adaptive_plan = has_plan
        buf.ragged_verify = False
        key = (ExecMode.SPEC_VERIFY, 1, ("verify_v", 5))
        runner._static_buffers[key] = buf
        runner._graphs[key] = object()  # type: ignore[assignment]

        eng = DeepSeekV41KeelEngine.__new__(DeepSeekV41KeelEngine)
        eng._mask_ring = SimpleNamespace(
            _shared_arena=_Arena(),
            _pending=None,
            sequence=3,
        )
        eng.verify_executor = SimpleNamespace(constraint_eos_id=2)
        eng.cuda_graph_runner = runner
        eng.model = SimpleNamespace(draft=None)
        eng.mtp_executor = SimpleNamespace(confidence_slots={0})
        eng._draft_require_gpu_verify_cg = False
        eng._verify_require_gpu_draft_cg = True
        eng._slot_gpu_last_sampled = [False] * 4
        eng._slot_gpu_draft_valid = [True] * 4
        return eng, recorded

    batch = SimpleNamespace(shape=SimpleNamespace(mode=ExecMode.SPEC_VERIFY))
    member = SimpleNamespace(spec_width=5)
    st = _make_slot_state()

    # Matching ranks produce identical digests.
    eng0, rec0 = _make_engine(has_plan=False)
    eng1, rec1 = _make_engine(has_plan=False)
    eng0._check_spec_schedule(201, batch, [(0, member, st, None)])
    eng1._check_spec_schedule(201, batch, [(0, member, st, None)])
    assert rec0[-1] == rec1[-1]

    # Single-rank has_adaptive_plan mismatch diverges on both fast and full paths.
    eng_plan, rec_plan = _make_engine(has_plan=True)
    eng_plan._check_spec_schedule(201, batch, [(0, member, st, None)])
    assert rec_plan[-1] != rec0[-1]

    eng0._mask_ring._pending = object()
    eng_plan._mask_ring._pending = object()
    eng0._check_spec_schedule(202, batch, [(0, member, st, None)])
    eng_plan._check_spec_schedule(202, batch, [(0, member, st, None)])
    assert (rec0[-1] & 1) == 1 and (rec_plan[-1] & 1) == 1
    assert rec_plan[-1] != rec0[-1]

    # Single-rank threshold / confidence-mode override diverges immediately.
    eng0._mask_ring._pending = None
    eng1._mask_ring._pending = None
    eng0._check_spec_schedule(203, batch, [(0, member, st, None)])
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "1")
    eng1._check_spec_schedule(203, batch, [(0, member, st, None)])
    assert rec1[-1] != rec0[-1]

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "1")
    eng1._check_spec_schedule(203, batch, [(0, member, st, None)])
    assert rec1[-1] != rec0[-1]

    # Budget-ratio encoding must be lossless (0.69687 vs 0.69688 must not collide).
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", "0.69687")
    eng0._check_spec_schedule(204, batch, [(0, member, st, None)])
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", "0.69688")
    eng1._check_spec_schedule(204, batch, [(0, member, st, None)])
    assert rec0[-1] != rec1[-1]

    # Full-width adv_min_b encoding must not collide modulo 2^16 (1 vs 65537).
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "1")
    eng0._check_spec_schedule(205, batch, [(0, member, st, None)])
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "65537")
    eng1._check_spec_schedule(205, batch, [(0, member, st, None)])
    assert rec0[-1] != rec1[-1]


def test_static_greedy_banned_bitmask_pointer_identity_fast_path() -> None:
    ex = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    ex.cfg = SimpleNamespace(vocab_size=128)
    ex.device = torch.device("cpu")
    ex._greedy_banned_bm_static = None
    ex._greedy_banned_bm_last_key = None
    ex._greedy_banned_bm_last_ref = None

    bans = (3, 35, 100)
    bm1 = ex._get_static_greedy_banned_bitmask(bans)
    bm2 = ex._get_static_greedy_banned_bitmask(bans)
    assert bm1 is bm2
    assert bool((int(bm1[0].item()) >> 3) & 1)
    assert bool((int(bm1[1].item()) >> 3) & 1)
    assert bool((int(bm1[3].item()) >> 4) & 1)

    bans2 = (5,)
    bm3 = ex._get_static_greedy_banned_bitmask(bans2)
    assert bm3 is bm1
    assert not bool((int(bm3[0].item()) >> 3) & 1)
    assert bool((int(bm3[0].item()) >> 5) & 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("req_cap", [1, 4])
@pytest.mark.parametrize("block_size", [5, 8])
@pytest.mark.parametrize("src_flag", [INPUT_SRC_TOKENS, INPUT_SRC_DRAFT_BUFFER])
def test_pack_verify_b1_and_copy_parity_and_guards(
    stochastic: bool, req_cap: int, block_size: int, src_flag: int
) -> None:
    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "pack_verify_b1_and_copy"):
        pytest.skip("pack_verify_b1_and_copy native op unavailable")

    dev = torch.device("cuda:0")
    row_cap = req_cap * (block_size + 1)
    unique_crs = [1, 2]
    n_crs = len(unique_crs)
    mode_extra = req_cap * block_size
    base_i32 = (
        row_cap * 3
        + req_cap * 5
        + req_cap * 3
        + (req_cap + 1)
        + 3
        + req_cap
        + mode_extra
        + n_crs * req_cap
    )
    i32_total = base_i32 + req_cap  # includes anchors slice
    f32_total = req_cap * 2
    meta_total = i32_total + f32_total + 2

    pin_ref = torch.full((meta_total,), -77, dtype=torch.int32, pin_memory=True)
    pin_b1 = torch.full((meta_total,), -77, dtype=torch.int32, pin_memory=True)
    dst_b1 = torch.zeros((meta_total,), dtype=torch.int32, device=dev)

    pin_ref_i32 = pin_ref[:i32_total]
    pin_b1_i32 = pin_b1[:i32_total]
    pin_ref_f32 = (
        pin_ref[i32_total : i32_total + f32_total].view(torch.float32)
        if stochastic
        else None
    )
    pin_b1_f32 = (
        pin_b1[i32_total : i32_total + f32_total].view(torch.float32)
        if stochastic
        else None
    )

    tokens = [11 + i * 11 for i in range(block_size + 1)]
    flat_tokens = [] if src_flag == INPUT_SRC_DRAFT_BUFFER else tokens
    temp = 0.6 if stochastic else 0.0
    dtemp = 1e-8 if stochastic else -1.0
    gather_flags = 7
    row_budget = row_cap
    min_surv = 0.25 if stochastic else 0.0

    ns.pack_verify_pinned(
        pin_ref_i32,
        pin_ref_f32,
        [2],
        [123],
        flat_tokens,
        [len(tokens)],
        [temp],
        [dtemp],
        [src_flag],
        unique_crs,
        block_size,
        req_cap,
        row_cap,
        req_cap,
        gather_flags,
        [9],
        stochastic,
    )
    pin_ref[-2] = row_budget
    pin_ref[-1:].view(torch.float32).fill_(min_surv)

    ev = torch.cuda.Event(enable_timing=False)
    ev.record(torch.cuda.current_stream(dev))
    ev_ptr = int(ev.cuda_event)

    ns.pack_verify_b1_and_copy(
        dst_b1,
        pin_b1,
        pin_b1_i32,
        pin_b1_f32,
        ev_ptr,
        2,
        123,
        len(tokens),
        temp,
        dtemp,
        src_flag,
        flat_tokens,
        unique_crs,
        block_size,
        req_cap,
        row_cap,
        req_cap,
        gather_flags,
        9,
        stochastic,
        row_budget,
        min_surv,
    )
    torch.cuda.synchronize(dev)

    assert torch.equal(pin_b1, pin_ref)
    assert torch.equal(dst_b1.cpu(), pin_ref)

    # Independent pin_i32 not aliasing src_meta_pin must be rejected.
    indep_i32 = torch.zeros((i32_total,), dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError, match="src_meta_pin"):
        ns.pack_verify_b1_and_copy(
            dst_b1,
            pin_b1,
            indep_i32,
            pin_b1_f32,
            ev_ptr,
            2,
            123,
            len(tokens),
            temp,
            dtemp,
            src_flag,
            flat_tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            gather_flags,
            9,
            stochastic,
            row_budget,
            min_surv,
        )

    # Shifted pin_i32 slice inside src_meta_pin must be rejected.
    shifted_i32 = pin_b1[1 : 1 + i32_total]
    with pytest.raises(RuntimeError, match="src_meta_pin"):
        ns.pack_verify_b1_and_copy(
            dst_b1,
            pin_b1,
            shifted_i32,
            pin_b1_f32,
            ev_ptr,
            2,
            123,
            len(tokens),
            temp,
            dtemp,
            src_flag,
            flat_tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            gather_flags,
            9,
            stochastic,
            row_budget,
            min_surv,
        )

    if stochastic:
        # Missing pin_f32 when pack_f32=True must be rejected.
        with pytest.raises(RuntimeError, match="pin_f32"):
            ns.pack_verify_b1_and_copy(
                dst_b1,
                pin_b1,
                pin_b1_i32,
                None,
                ev_ptr,
                2,
                123,
                len(tokens),
                temp,
                dtemp,
                src_flag,
                flat_tokens,
                unique_crs,
                block_size,
                req_cap,
                row_cap,
                req_cap,
                gather_flags,
                9,
                True,
                row_budget,
                min_surv,
            )

        # Independent pin_f32 outside src_meta_pin must be rejected.
        indep_f32 = torch.zeros((f32_total,), dtype=torch.float32, pin_memory=True)
        with pytest.raises(RuntimeError, match="pin_f32"):
            ns.pack_verify_b1_and_copy(
                dst_b1,
                pin_b1,
                pin_b1_i32,
                indep_f32,
                ev_ptr,
                2,
                123,
                len(tokens),
                temp,
                dtemp,
                src_flag,
                flat_tokens,
                unique_crs,
                block_size,
                req_cap,
                row_cap,
                req_cap,
                gather_flags,
                9,
                True,
                row_budget,
                min_surv,
            )

        # pin_f32 overlapping pin_i32 or the trailing 2 words must be rejected.
        overlap_f32 = pin_b1[i32_total - 1 : i32_total - 1 + f32_total].view(
            torch.float32
        )
        with pytest.raises(RuntimeError, match="pin_f32"):
            ns.pack_verify_b1_and_copy(
                dst_b1,
                pin_b1,
                pin_b1_i32,
                overlap_f32,
                ev_ptr,
                2,
                123,
                len(tokens),
                temp,
                dtemp,
                src_flag,
                flat_tokens,
                unique_crs,
                block_size,
                req_cap,
                row_cap,
                req_cap,
                gather_flags,
                9,
                True,
                row_budget,
                min_surv,
            )

    # Non-pinned staging tensor must be rejected.
    non_pinned = torch.zeros((meta_total,), dtype=torch.int32)
    with pytest.raises(RuntimeError, match="pinned"):
        ns.pack_verify_b1_and_copy(
            dst_b1,
            non_pinned,
            non_pinned[:i32_total],
            non_pinned[i32_total : i32_total + f32_total].view(torch.float32)
            if stochastic
            else None,
            ev_ptr,
            2,
            123,
            len(tokens),
            temp,
            dtemp,
            src_flag,
            flat_tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            gather_flags,
            9,
            stochastic,
            row_budget,
            min_surv,
        )

    # Non-zero h2d_event_ptr must be rejected during active CUDA graph capture.
    cap_stream = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="capture"),
        torch.cuda.graph(g, stream=cap_stream),
    ):
        ns.pack_verify_b1_and_copy(
            dst_b1,
            pin_b1,
            pin_b1_i32,
            pin_b1_f32,
            ev_ptr,
            2,
            123,
            len(tokens),
            temp,
            dtemp,
            src_flag,
            flat_tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            gather_flags,
            9,
            stochastic,
            row_budget,
            min_surv,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_record272_submit_b1_async_parity_and_guards() -> None:
    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "engram_record272_submit_b1_async"):
        pytest.skip("engram_record272_submit_b1_async native op unavailable")

    import numpy as np

    from vllm.keel.models.deepseek_v41.engram import (
        ENGRAM_RECORD272_HEAD_DIM,
        ENGRAM_RECORD272_PACKED_BYTES,
        ENGRAM_RECORD272_SCALE_COLS,
        Record272Hasher,
        Record272LayoutConfig,
        Record272ShmLookup,
        packed_record272_bytes,
        record272_offset,
    )

    num_emb = 16384
    token_map = [(i * 7 + 3) % 256 for i in range(512)]
    cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(num_emb, num_emb),
        max_ngram_size=4,
        n_heads=8,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=256,
        compressed_vocab_size=256,
        pad_token_id=2,
        token_map=tuple(token_map),
        dead_token_ids=(99,),
    )
    hasher = Record272Hasher(cfg)
    byte_len = packed_record272_bytes(num_emb)
    bufs: list[np.ndarray] = []
    for lid in cfg.layer_ids:
        raw = np.zeros((byte_len,), dtype=np.uint8)
        rng = np.random.default_rng(2000 + lid)
        w_all = rng.integers(
            0x20, 0x40, size=(num_emb, ENGRAM_RECORD272_HEAD_DIM), dtype=np.uint8
        )
        s_all = rng.integers(
            125, 130, size=(num_emb, ENGRAM_RECORD272_SCALE_COLS), dtype=np.uint8
        )
        for row in range(num_emb):
            off = record272_offset(row)
            raw[off : off + 256] = w_all[row]
            raw[off + 256 : off + 264] = s_all[row]
        bufs.append(raw)

    lookup = Record272ShmLookup(hasher, bufs, use_native=True, num_threads=2)
    dev = torch.device("cuda:0")
    try:
        assert lookup.has_native_cpp
        handle = int(lookup._native_handle)
        width = 6
        pos0 = 25
        lb = [12, 34, 56]
        toks = [17, 23, 99, 41, 55, 67]

        ref_rows, ref_mask = lookup.gather_packed_fp8(
            np.array([0, width], dtype=np.int64),
            np.arange(pos0, pos0 + width, dtype=np.int64),
            np.array(lb, dtype=np.int64),
            np.array(toks, dtype=np.int64),
        )

        out_rows = torch.zeros(
            (2, width + 2, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES),
            dtype=torch.uint8,
            pin_memory=True,
        )
        out_mask = torch.zeros((width + 2,), dtype=torch.bool, pin_memory=True)
        ready_flags = torch.zeros((2,), dtype=torch.int32, pin_memory=True)
        target_seq_pin = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        num_active_pin = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        tokens_d2h_pin = torch.zeros((2, width), dtype=torch.int32, pin_memory=True)

        # 1. Host-token path parity.
        jid1 = int(
            ns.engram_record272_submit_b1_async(
                handle,
                pos0,
                width,
                width,
                toks[0],
                lb,
                None,
                -1,
                toks,
                tokens_d2h_pin,
                0,
                0,
                0,
                out_rows,
                out_mask,
                ready_flags,
                target_seq_pin,
                num_active_pin,
                1,
                0,
            )
        )
        ns.engram_record272_wait_async(handle, jid1)
        assert np.array_equal(out_rows[:, :width].numpy(), ref_rows)
        assert np.array_equal(out_mask[:width].numpy(), ref_mask)
        assert int(target_seq_pin[0].item()) == 1
        assert int(num_active_pin[0].item()) == width
        assert int(ready_flags[0].item()) == 1 and int(ready_flags[1].item()) == 1

        # 2. GPU draft-buffer D2H path parity with prev_job_id chaining & events.
        draft_ws = torch.zeros((4, width - 1), dtype=torch.int32, device=dev)
        draft_ws[2].copy_(torch.tensor(toks[1:], dtype=torch.int32, device=dev))
        d2h_ev = torch.cuda.Event(enable_timing=False)
        rd_ev = torch.cuda.Event(enable_timing=False)
        d2h_ev.record(torch.cuda.current_stream(dev))
        rd_ev.record(torch.cuda.current_stream(dev))
        out_rows.zero_()
        out_mask.zero_()

        jid2 = int(
            ns.engram_record272_submit_b1_async(
                handle,
                pos0,
                width,
                width,
                toks[0],
                lb,
                draft_ws,
                2,
                [],
                tokens_d2h_pin,
                1,
                int(d2h_ev.cuda_event),
                int(rd_ev.cuda_event),
                out_rows,
                out_mask,
                ready_flags,
                target_seq_pin,
                num_active_pin,
                2,
                jid1,
            )
        )
        ns.engram_record272_wait_async(handle, jid2)
        assert np.array_equal(out_rows[:, :width].numpy(), ref_rows)
        assert np.array_equal(out_mask[:width].numpy(), ref_mask)
        assert int(target_seq_pin[0].item()) == 2
        assert int(ready_flags[0].item()) == 2 and int(ready_flags[1].item()) == 2

        # 3. Non-pinned tokens_d2h_pin must be rejected on GPU draft path.
        non_pinned_d2h = torch.zeros((2, width), dtype=torch.int32)
        with pytest.raises(RuntimeError, match="pinned"):
            ns.engram_record272_submit_b1_async(
                handle,
                pos0,
                width,
                width,
                toks[0],
                lb,
                draft_ws,
                2,
                [],
                non_pinned_d2h,
                0,
                int(d2h_ev.cuda_event),
                0,
                out_rows,
                out_mask,
                ready_flags,
                target_seq_pin,
                num_active_pin,
                3,
                jid2,
            )

        # 4. Capture-mode guard must reject draft D2H during active CUDA graph capture.
        cap_stream = torch.cuda.Stream(device=dev)
        g = torch.cuda.CUDAGraph()
        with (
            pytest.raises(RuntimeError, match="capture"),
            torch.cuda.graph(g, stream=cap_stream),
        ):
            ns.engram_record272_submit_b1_async(
                handle,
                pos0,
                width,
                width,
                toks[0],
                lb,
                draft_ws,
                2,
                [],
                tokens_d2h_pin,
                0,
                int(d2h_ev.cuda_event),
                0,
                out_rows,
                out_mask,
                ready_flags,
                target_seq_pin,
                num_active_pin,
                4,
                jid2,
            )
    finally:
        lookup.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_b1_failed_submit_retains_prior_job_ownership() -> None:
    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "engram_record272_submit_b1_async"):
        pytest.skip("engram_record272_submit_b1_async native op unavailable")

    import numpy as np

    from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
    from vllm.keel.models.deepseek_v41.engram import (
        ENGRAM_RECORD272_HEAD_DIM,
        ENGRAM_RECORD272_SCALE_COLS,
        KeelEngramController,
        Record272Hasher,
        Record272LayoutConfig,
        Record272ShmLookup,
        packed_record272_bytes,
        record272_offset,
    )

    dev = torch.device("cuda:0")
    m_cfg = DeepSeekV41Config(
        vocab_size=512,
        hidden_size=64,
        num_hidden_layers=16,
        num_attention_heads=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1,) * 16,
        kv_source_layer_ids=tuple(range(16)),
        index_source_layer_ids=tuple(range(16)),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=0,
        candidate_topk_blocks=16,
        candidate_block_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=(1, 14),
        engram_raw_config={
            "engram_head_dim": ENGRAM_RECORD272_HEAD_DIM,
            "engram_n_heads": 8,
            "engram_max_ngram_size": 4,
        },
        num_draft_layers=1,
        dspark_target_layer_ids=(0, 1),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=4,
    )
    num_emb = 16384
    r_cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(num_emb, num_emb),
        max_ngram_size=4,
        n_heads=8,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=256,
        compressed_vocab_size=256,
        pad_token_id=2,
        token_map=tuple((i * 7 + 3) % 256 for i in range(512)),
        dead_token_ids=(99,),
    )
    hasher = Record272Hasher(r_cfg)
    byte_len = packed_record272_bytes(num_emb)
    raws: list[np.ndarray] = []
    for lid in r_cfg.layer_ids:
        raw = np.zeros((byte_len,), dtype=np.uint8)
        rng = np.random.default_rng(3000 + lid)
        w_all = rng.integers(
            0x20, 0x40, size=(num_emb, ENGRAM_RECORD272_HEAD_DIM), dtype=np.uint8
        )
        s_all = rng.integers(
            125, 130, size=(num_emb, ENGRAM_RECORD272_SCALE_COLS), dtype=np.uint8
        )
        for row in range(num_emb):
            off = record272_offset(row)
            raw[off : off + 256] = w_all[row]
            raw[off + 256 : off + 264] = s_all[row]
        raws.append(raw)

    lookup = Record272ShmLookup(hasher, raws, use_native=True, num_threads=2)
    ctrl = KeelEngramController(m_cfg, None, max_batch_tokens=16, device=dev)
    try:
        ctrl.attach_record272_lookup(lookup)
        draft_ws = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.int32, device=dev)

        # Warm up pinned staging and events on both lanes via standard async submit.
        gather_op = torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_to_pinned
        slots_dev = torch.tensor([0], dtype=torch.int32, device=dev)
        for warm_i in range(2):
            jid_w = ctrl.begin_async_record272_step(
                [0, 6],
                list(range(10 + warm_i * 6, 16 + warm_i * 6)),
                [1, 2, 3],
                [5],
                num_reqs=6,
                draft_gather=(gather_op, draft_ws, slots_dev, 6),
                draft_slot_b1=0,
            )
            assert jid_w > 0
            ctrl.wait_async_record272_step()
            ctrl.record272_reads_submitted()

        # Delay GPU D2H completion for job1 so it stays in-flight when job2 fails.
        torch.cuda._sleep(80_000_000)
        jid1 = ctrl.begin_async_record272_step_b1(
            pos0=22,
            width=6,
            n_active=6,
            anchor_token=7,
            lookback_tokens=[2, 3, 4],
            draft_tokens_ws=draft_ws,
            draft_slot=0,
        )
        assert jid1 is not None and jid1 > 0
        seq1 = int(ctrl._rec272_seq)

        # Empty lookback_tokens fails validation before retiring jid1.
        with pytest.raises(RuntimeError, match="lookback_tokens"):
            ctrl.begin_async_record272_step_b1(
                pos0=28,
                width=6,
                n_active=6,
                anchor_token=9,
                lookback_tokens=[],
                draft_tokens_ws=draft_ws,
                draft_slot=0,
            )

        # Prior in-flight job ownership must remain intact.
        assert ctrl.pending_record272_job == jid1
        assert ctrl._rec272_job_owner is lookup

        # Waiting on the controller must drain jid1 completely.
        ctrl.wait_async_record272_step()
        assert ctrl.pending_record272_job == 0
        assert ctrl._rec272_job_owner is None
        assert ctrl._rec272_ready_flags_pin is not None
        assert ctrl._rec272_ready_flags_pin.tolist() == [seq1, seq1]
    finally:
        ctrl.wait_async_record272_step()
        lookup.close()


def _build_b1_adaptive_verify_fixture(device: torch.device):
    from tests.keel.helpers.ragged import (
        _GpuRaggedVerifyTestModel,
        _mini_gpu_cfg,
    )
    from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import (
        KIND_INDEX_K,
        KIND_MLA_LATENT,
        DeepSeekV41Workspace,
    )
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    torch.manual_seed(777)
    cfg = _mini_gpu_cfg(vocab_size=256)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=device)
    model = _GpuRaggedVerifyTestModel(cfg, ws, device=device)
    ws.bind_mla_latent_pool(
        [
            torch.zeros(
                (8, (cfg.page_tokens // cfg.compress_ratios[lid]) * 288),
                dtype=torch.uint8,
                device=device,
            )
            for lid in cfg.kv_source_layer_ids
        ]
    )
    pos0 = 10
    anchor = 11
    drafts = [13, 17, 19, 23]
    ws.reset_slot(0, valid_start=0)
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, [0, 1])
    ws.set_slot_pages(0, KIND_INDEX_K, 0, [0, 1])
    hist_pos = torch.arange(pos0, dtype=torch.int64, device=device)
    hist_toks = torch.full((pos0,), 5, dtype=torch.long, device=device)
    hist_kv = model.tok_kv.index_select(0, hist_toks)
    ops.swa_rope_quant_insert(
        kv=hist_kv,
        q=None,
        positions=hist_pos,
        cos_sin_cache=model.rope,
        swa_rings=ws.swa_rings[0],
        req_slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        row_requests=torch.zeros((pos0,), dtype=torch.int32, device=device),
        ring_cap=ws.swa_ring_cap,
        ring_stride_bytes=ws.swa_ring_stride_bytes,
    )
    ws.swa_early_valid_end[0] = pos0
    ws.swa_late_valid_end[0] = pos0
    ws.swa_draft_valid_end[0] = pos0
    ws.last_sampled_tokens[0] = anchor
    ws.draft_tokens[0, :4] = torch.tensor(drafts, dtype=torch.int32, device=device)
    ws.draft_confidence_probs[0, :4] = torch.tensor(
        [0.90, 0.85, 0.10, 0.10], device=device
    )
    ws.rng_seed[0] = 10001
    ws.rng_counter[0] = 7
    ws.ensure_draft_q_logits(cfg.vocab_size)

    runner = CudaGraphBucketRunner(device, rank=0, tp_size=1)
    runner.register_buckets(
        [StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1], contexts=[1024])]
    )
    executor = SpecVerifyExecutor(
        cfg,
        ws,
        model,
        DeepSeekV41StepMetadataBuilder(cfg, ws),
        rank=0,
        tp_size=1,
        cuda_graph_runner=runner,
    )
    state = SlotState(
        slot=0,
        position=pos0,
        max_new_tokens=128,
        sampling=SamplingParams(temperature=0.6, top_k=0, top_p=0.95),
    )
    return cfg, ws, runner, executor, state, pos0, anchor, drafts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_b1_verify_cache_respects_confidence_adaptive_verify_enable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops.has_native_ops()
    if not hasattr(torch.ops.keel_deepseek_v41, "compute_adaptive_verify_plan"):
        pytest.skip("compute_adaptive_verify_plan native op unavailable")

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")

    device = torch.device("cuda:0")
    _, ws, runner, executor, state, pos0, anchor, drafts = (
        _build_b1_adaptive_verify_fixture(device)
    )
    full_tokens = [[anchor, *drafts]]

    # Precapture both ragged width=3 and standard width=5 graphs.
    runner._precapturing = True
    for cap_toks in ([[anchor, drafts[0], drafts[1]]], full_tokens):
        snap = ws.snapshot_slots_for_capture([0])
        executor.execute(
            member_slots=[0],
            member_positions=[pos0],
            member_tokens=cap_toks,
            temperatures=[0.6],
            draft_temperatures=[0.0],
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
            slot_states=[state],
            update_engram_lookback=False,
        )
        ws.restore_slots_from_capture(snap)
    runner._precapturing = False

    base_snap = ws.snapshot_slots_for_capture([0])

    # Warm path: host width-5 step followed by GPU draft adaptive width-3 step.
    executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_TOKENS],
        slot_states=[state],
        update_engram_lookback=False,
    )
    ws.restore_slots_from_capture(base_snap)
    out_warm = executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        confidence_slots={0},
        target_verify_width=3,
        slot_states=[state],
        update_engram_lookback=False,
    )

    # Cold path: clear cache and repeat from identical workspace snapshot.
    executor._b1_verify_cache = None
    ws.restore_slots_from_capture(base_snap)
    out_cold = executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        confidence_slots={0},
        target_verify_width=3,
        slot_states=[state],
        update_engram_lookback=False,
    )

    assert out_warm.adaptive_verify_used is True
    assert out_cold.adaptive_verify_used is True
    assert out_warm.adaptive_selected_k_cpu is not None
    assert out_warm.adaptive_selected_k_cpu == out_cold.adaptive_selected_k_cpu
    assert out_warm.confidence_mass_words is not None
    assert out_warm.confidence_mass_words == out_cold.confidence_mass_words

    # Consecutive width-5 GPU draft requests must preserve confidence mass telemetry.
    ws.restore_slots_from_capture(base_snap)
    out_w5_a = executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        confidence_slots={0},
        target_verify_width=5,
        slot_states=[state],
        update_engram_lookback=False,
    )
    ws.restore_slots_from_capture(base_snap)
    out_w5_b = executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        confidence_slots={0},
        target_verify_width=5,
        slot_states=[state],
        update_engram_lookback=False,
    )
    assert out_w5_a.confidence_mass_words is not None
    assert out_w5_b.confidence_mass_words == out_w5_a.confidence_mass_words


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_verify_graph_without_adaptive_plan_rejected_when_mass_required(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ops.has_native_ops()
    if not hasattr(torch.ops.keel_deepseek_v41, "compute_adaptive_verify_plan"):
        pytest.skip("compute_adaptive_verify_plan native op unavailable")

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "auto")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")

    device = torch.device("cuda:0")
    _, ws, runner, executor, state, pos0, anchor, drafts = (
        _build_b1_adaptive_verify_fixture(device)
    )
    full_tokens = [[anchor, *drafts]]

    # Precapture non-ragged B=1 width-5 graph under default auto (plan omitted).
    runner._precapturing = True
    snap = ws.snapshot_slots_for_capture([0])
    executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        slot_states=[state],
        update_engram_lookback=False,
    )
    ws.restore_slots_from_capture(snap)
    runner._precapturing = False

    assert len(runner._static_buffers) == 1
    captured_buf = next(iter(runner._static_buffers.values()))
    assert captured_buf.has_adaptive_plan is False
    assert captured_buf.confidence_mass_out is not None
    with torch.inference_mode():
        captured_buf.confidence_mass_out.fill_(101)

    # Dynamically lowering the threshold after capture must reject the plan-less graph
    # and never publish stale unproduced confidence_mass_out values.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "1")
    executor._b1_verify_cache = None
    caplog.clear()
    out = executor.execute(
        member_slots=[0],
        member_positions=[pos0],
        member_tokens=full_tokens,
        temperatures=[0.6],
        draft_temperatures=[0.0],
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER],
        confidence_slots={0},
        target_verify_width=5,
        slot_states=[state],
        track_graph_fallback=True,
        update_engram_lookback=False,
    )
    assert out.confidence_mass_words is None
    assert "verify_missing_adaptive_plan" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_verify_b1_and_copy_rejects_truncated_i32_and_bad_slab_layout() -> None:
    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "pack_verify_b1_and_copy"):
        pytest.skip("pack_verify_b1_and_copy native op unavailable")

    dev = torch.device("cuda:0")
    # Production vw=8 layout: req_cap=2, row_cap=8, block_size=8, unique_crs=[1, 2]
    # base_i32 = 68, anchors = [68, 70), f32 = [70, 74), tail = [74, 76), total = 76.
    req_cap = 2
    row_cap = 8
    block_size = 8
    unique_crs = [1, 2]
    tokens = [11, 22, 33, 44, 55, 66, 77, 88]

    slab = torch.full((76,), -55, dtype=torch.int32, pin_memory=True)
    dst = torch.zeros((76,), dtype=torch.int32, device=dev)
    ev = torch.cuda.Event(enable_timing=False)
    ev.record(torch.cuda.current_stream(dev))
    ev_ptr = int(ev.cuda_event)

    # Truncating pin_i32 to base_i32=68 (omitting anchors) and placing pin_f32 at 68:72
    # must be rejected rather than overwriting anchors.
    with pytest.raises(RuntimeError, match="pin_i32"):
        ns.pack_verify_b1_and_copy(
            dst,
            slab,
            slab[:68],
            slab[68:72].view(torch.float32),
            ev_ptr,
            0,
            10,
            8,
            0.6,
            0.0,
            INPUT_SRC_TOKENS,
            tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            0,
            1,
            True,
            row_cap,
            0.0,
        )

    # Shifted pin_f32 starting inside anchors ([69:73]) must be rejected.
    with pytest.raises(RuntimeError, match="pin_f32"):
        ns.pack_verify_b1_and_copy(
            dst,
            slab,
            slab[:70],
            slab[69:73].view(torch.float32),
            ev_ptr,
            0,
            10,
            8,
            0.6,
            0.0,
            INPUT_SRC_TOKENS,
            tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            0,
            1,
            True,
            row_cap,
            0.0,
        )

    # Wrong total slab length (74 instead of 76) must be rejected.
    short_slab = torch.zeros((74,), dtype=torch.int32, pin_memory=True)
    short_dst = torch.zeros((74,), dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="src_meta_pin"):
        ns.pack_verify_b1_and_copy(
            short_dst,
            short_slab,
            short_slab[:70],
            None,
            ev_ptr,
            0,
            10,
            8,
            0.0,
            -1.0,
            INPUT_SRC_TOKENS,
            tokens,
            unique_crs,
            block_size,
            req_cap,
            row_cap,
            req_cap,
            0,
            1,
            False,
            row_cap,
            0.0,
        )

    # Exact production layout succeeds and writes anchors [68, 70) and f32 [70, 74).
    ns.pack_verify_b1_and_copy(
        dst,
        slab,
        slab[:70],
        slab[70:74].view(torch.float32),
        ev_ptr,
        0,
        10,
        8,
        0.6,
        0.2,
        INPUT_SRC_TOKENS,
        tokens,
        unique_crs,
        block_size,
        req_cap,
        row_cap,
        req_cap,
        0,
        1,
        True,
        row_cap,
        0.25,
    )
    torch.cuda.synchronize(dev)
    assert int(slab[68].item()) == 11
    assert int(slab[69].item()) == 0
    f32_out = slab[70:74].view(torch.float32)
    assert abs(float(f32_out[0].item()) - 0.6) < 1e-6
    assert abs(float(f32_out[2].item()) - 0.2) < 1e-6
    assert torch.equal(dst.cpu(), slab)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engram_b1_enqueue_failure_restores_header_and_drains_d2h() -> None:
    import threading
    import time

    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "engram_record272_submit_b1_async"):
        pytest.skip("engram_record272_submit_b1_async native op unavailable")

    import numpy as np

    from vllm.keel.models.deepseek_v41.engram import (
        ENGRAM_RECORD272_HEAD_DIM,
        ENGRAM_RECORD272_PACKED_BYTES,
        Record272Hasher,
        Record272LayoutConfig,
        Record272ShmLookup,
        packed_record272_bytes,
    )

    num_emb = 16384
    r_cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(num_emb, num_emb),
        max_ngram_size=4,
        n_heads=8,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=256,
        compressed_vocab_size=256,
        pad_token_id=2,
        token_map=tuple((i * 7 + 3) % 256 for i in range(512)),
        dead_token_ids=(99,),
    )
    hasher = Record272Hasher(r_cfg)
    byte_len = packed_record272_bytes(num_emb)
    raws = [np.zeros((byte_len,), dtype=np.uint8) for _ in r_cfg.layer_ids]
    lookup = Record272ShmLookup(hasher, raws, use_native=True, num_threads=2)
    dev = torch.device("cuda:0")
    handle = int(lookup._native_handle)
    width = 6

    out_rows = torch.zeros(
        (2, width + 2, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES),
        dtype=torch.uint8,
        pin_memory=True,
    )
    out_mask = torch.zeros((width + 2,), dtype=torch.bool, pin_memory=True)
    ready_flags = torch.zeros((2,), dtype=torch.int32, pin_memory=True)
    target_seq_pin = torch.tensor([10], dtype=torch.int32, pin_memory=True)
    num_active_pin = torch.tensor([4], dtype=torch.int32, pin_memory=True)
    tokens_d2h_pin = torch.zeros((2, width), dtype=torch.int32, pin_memory=True)
    draft_ws = torch.tensor([[21, 22, 23, 24, 25]], dtype=torch.int32, device=dev)

    d2h_ev = torch.cuda.Event(enable_timing=False)
    d2h_ev.record(torch.cuda.current_stream(dev))
    rd_stream = torch.cuda.Stream(device=dev)
    rd_ev = torch.cuda.Event(enable_timing=False)
    with torch.cuda.stream(rd_stream):
        torch.cuda._sleep(80_000_000)
        rd_ev.record(rd_stream)

    # Close the store while submit is blocked on reads_done_event so store->enqueue
    # throws after D2H submission and header mutation.
    closer_done = threading.Event()

    def _close_midflight() -> None:
        time.sleep(0.01)
        ns.engram_record272_close(handle)
        closer_done.set()

    t = threading.Thread(target=_close_midflight)
    t.start()
    try:
        with pytest.raises(RuntimeError, match="closing"):
            ns.engram_record272_submit_b1_async(
                handle,
                20,
                width,
                6,
                19,
                [1, 2, 3],
                draft_ws,
                0,
                [],
                tokens_d2h_pin,
                0,
                int(d2h_ev.cuda_event),
                int(rd_ev.cuda_event),
                out_rows,
                out_mask,
                ready_flags,
                target_seq_pin,
                num_active_pin,
                11,
                0,
            )
    finally:
        t.join(timeout=5.0)
        lookup._native_handle = -1

    assert closer_done.is_set()
    # Prior header values must be restored rather than zeroed, and D2H must be drained.
    assert int(target_seq_pin[0].item()) == 10
    assert int(num_active_pin[0].item()) == 4
    assert d2h_ev.query() is True
    assert tokens_d2h_pin[0].tolist() == [19, 21, 22, 23, 24, 25]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Multi-GPU CUDA required for cross-device event fault injection",
)
@pytest.mark.parametrize("use_default_stream", [False, True])
def test_native_async_dma_raii_guard_syncs_stream_on_post_dma_error(
    use_default_stream: bool,
) -> None:
    ops.has_native_ops()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if (
        ns is None
        or not hasattr(ns, "pack_verify_b1_and_copy")
        or not hasattr(ns, "engram_record272_submit_b1_async")
    ):
        pytest.skip("native B=1 async ops unavailable")

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")

    # A completed event created on cuda:1 passes cudaEventQuery on cuda:0
    # but fails cudaEventRecord on cuda:0's stream after cudaMemcpyAsync succeeds.
    with torch.cuda.device(dev1):
        foreign_ev = torch.cuda.Event(enable_timing=False)
        foreign_ev.record(torch.cuda.current_stream(dev1))
        foreign_ev.synchronize()
    foreign_ev_ptr = int(foreign_ev.cuda_event)

    # 1. Verify pack_verify_b1_and_copy RAII guard drains delayed H2D stream on error.
    req_cap, row_cap, block_size = 1, 6, 5
    unique_crs = [1, 2]
    i32_total = (
        row_cap * 3
        + req_cap * (10 + len(unique_crs))
        + req_cap * block_size
        + 4
        + req_cap
    )
    meta_total = i32_total + 2 * req_cap + 2
    pin = torch.zeros((meta_total,), dtype=torch.int32, pin_memory=True)
    dst = torch.zeros((meta_total,), dtype=torch.int32, device=dev0)
    s0 = (
        torch.cuda.default_stream(dev0)
        if use_default_stream
        else torch.cuda.Stream(device=dev0)
    )
    if use_default_stream:
        assert int(s0.cuda_stream) == 0
    with torch.cuda.stream(s0):
        torch.cuda._sleep(80_000_000)
        with pytest.raises(RuntimeError, match="cudaEventRecord"):
            ns.pack_verify_b1_and_copy(
                dst,
                pin,
                pin[:i32_total],
                None,
                foreign_ev_ptr,
                0,
                15,
                6,
                0.0,
                -1.0,
                INPUT_SRC_TOKENS,
                [1, 2, 3, 4, 5, 6],
                unique_crs,
                block_size,
                req_cap,
                row_cap,
                req_cap,
                0,
                1,
                False,
                row_cap,
                0.0,
            )
        assert s0.query() is True
    assert torch.equal(dst.cpu(), pin)

    # 2. Verify engram_record272_submit_b1_async RAII guard drains delayed D2H stream.
    import numpy as np

    from vllm.keel.models.deepseek_v41.engram import (
        ENGRAM_RECORD272_HEAD_DIM,
        ENGRAM_RECORD272_PACKED_BYTES,
        Record272Hasher,
        Record272LayoutConfig,
        Record272ShmLookup,
        packed_record272_bytes,
    )

    num_emb = 16384
    r_cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(num_emb, num_emb),
        max_ngram_size=4,
        n_heads=8,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=256,
        compressed_vocab_size=256,
        pad_token_id=2,
        token_map=tuple((i * 7 + 3) % 256 for i in range(512)),
        dead_token_ids=(99,),
    )
    hasher = Record272Hasher(r_cfg)
    byte_len = packed_record272_bytes(num_emb)
    raws = [np.zeros((byte_len,), dtype=np.uint8) for _ in r_cfg.layer_ids]
    lookup = Record272ShmLookup(hasher, raws, use_native=True, num_threads=2)
    try:
        width = 6
        out_rows = torch.zeros(
            (2, width + 2, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES),
            dtype=torch.uint8,
            pin_memory=True,
        )
        out_mask = torch.zeros((width + 2,), dtype=torch.bool, pin_memory=True)
        ready_flags = torch.zeros((2,), dtype=torch.int32, pin_memory=True)
        target_seq_pin = torch.tensor([7], dtype=torch.int32, pin_memory=True)
        num_active_pin = torch.tensor([3], dtype=torch.int32, pin_memory=True)
        tokens_d2h_pin = torch.zeros((2, width), dtype=torch.int32, pin_memory=True)
        draft_ws = torch.tensor([[31, 32, 33, 34, 35]], dtype=torch.int32, device=dev0)

        with torch.cuda.stream(s0):
            torch.cuda._sleep(80_000_000)
            with pytest.raises(RuntimeError, match="cudaEventRecord"):
                ns.engram_record272_submit_b1_async(
                    int(lookup._native_handle),
                    20,
                    width,
                    width,
                    30,
                    [1, 2, 3],
                    draft_ws,
                    0,
                    [],
                    tokens_d2h_pin,
                    0,
                    foreign_ev_ptr,
                    0,
                    out_rows,
                    out_mask,
                    ready_flags,
                    target_seq_pin,
                    num_active_pin,
                    8,
                    0,
                )
            assert s0.query() is True
        assert tokens_d2h_pin[0].tolist() == [30, 31, 32, 33, 34, 35]
        assert int(target_seq_pin[0].item()) == 7
        assert int(num_active_pin[0].item()) == 3
    finally:
        lookup.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_static_greedy_banned_bitmask_vmm_decode_static_offload_reload() -> None:
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.sampling import _LOCAL_BANNED_BITMASK_CACHE
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    dev = torch.device("cuda:0")
    vmm = RoleVmmManager(dev, enabled=True)
    if not vmm.enabled:
        pytest.skip("VMM allocator unavailable")

    runner = CudaGraphBucketRunner(dev, rank=0, tp_size=1, vmm=vmm)
    ex = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    ex.cfg = SimpleNamespace(vocab_size=256)
    ex.device = dev
    ex.cuda_graph_runner = runner
    ex._greedy_banned_bm_static = None
    ex._greedy_banned_bm_last_key = None
    ex._greedy_banned_bm_last_ref = None

    bans_a = (3, 35, 100)
    bm = ex._get_static_greedy_banned_bitmask(bans_a, runner=runner)
    bm_addr = bm.data_ptr()

    # Static bitmask must live in decode_static VMM; global cache must hold no GPU data.
    pool_entries = list(vmm._entries("decode_static"))
    assert any(ptr <= bm_addr < ptr + data.handle[1] for ptr, data in pool_entries)
    assert all(t.device.type == "cpu" for t in _LOCAL_BANNED_BITMASK_CACHE.values())

    # Capture a graph directly referencing the static bitmask address.
    with vmm.use_pool("decode_static"):
        out_buf = torch.zeros_like(bm)
    g = torch.cuda.CUDAGraph()
    cap_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(cap_stream):
        out_buf.copy_(bm)
    cap_stream.synchronize()
    with torch.cuda.graph(g, stream=cap_stream):
        out_buf.copy_(bm)
    g.replay()
    torch.cuda.synchronize(dev)
    expected_a = bm.cpu().clone()
    assert torch.equal(out_buf.cpu(), expected_a)

    # Offload decode_static: accessing the static bitmask while offloaded must fail.
    runner.offload_to_host()
    with pytest.raises(RuntimeError, match="offloaded"):
        ex._get_static_greedy_banned_bitmask(bans_a, runner=runner)

    # Reload decode_static: same banned set preserves address and restored contents.
    runner.reload_from_host()
    bm_same = ex._get_static_greedy_banned_bitmask(bans_a, runner=runner)
    assert bm_same.data_ptr() == bm_addr
    out_buf.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_buf.cpu(), expected_a)

    # Different banned set after reload updates in-place at the same graph address.
    bans_b = (5, 70)
    bm_diff = ex._get_static_greedy_banned_bitmask(bans_b, runner=runner)
    assert bm_diff.data_ptr() == bm_addr
    g.replay()
    torch.cuda.synchronize(dev)
    got_b = out_buf.cpu()
    assert not bool((int(got_b[0].item()) >> 3) & 1)
    assert bool((int(got_b[0].item()) >> 5) & 1)
    assert bool((int(got_b[2].item()) >> 6) & 1)
