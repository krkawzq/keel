# SPDX-License-Identifier: Apache-2.0
"""GPU correctness, TP, CUDA Graph, and latency tests for native Plan Markov draft."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.constraint_plan import Plan

pytestmark = pytest.mark.gpu


def _has_native_op(name: str) -> bool:
    return ops.has_native_ops() and hasattr(torch.ops.keel_deepseek_v41, name)


VOCAB = 129280
RANK = 256
STEPS = 5
GLOBAL_WORDS = (VOCAB + 31) // 32  # 4040
REQ_STRIDE = 12

CUDA_OK = torch.cuda.is_available() and _has_native_op("markov_draft_step")


def _encode_effect(pop: int, push: int, pushed_bits: int) -> np.int32:
    val = (pop & 0xFF) | ((push & 0xFF) << 8) | ((pushed_bits & 0xFFFF) << 16)
    return np.int32(np.uint32(val).view(np.int32))


def _make_mask_row(
    allowed_tokens: list[int] | np.ndarray, words: int = GLOBAL_WORDS
) -> np.ndarray:
    row = np.zeros((words,), dtype=np.uint32)
    for tok in allowed_tokens:
        w = int(tok) >> 5
        b = int(tok) & 31
        if 0 <= w < words:
            row[w] |= np.uint32(1 << b)
    return row.view(np.int32)


def _upload_plan(plan: Plan, device: torch.device) -> dict[str, Any]:
    tensors: dict[str, torch.Tensor | None] = {
        "masks": torch.from_numpy(plan.masks)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "mask_ids": torch.from_numpy(plan.mask_ids)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "offsets": torch.from_numpy(plan.offsets)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "tokens": torch.from_numpy(plan.tokens)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "targets": torch.from_numpy(plan.targets)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "defaults": torch.from_numpy(plan.defaults)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
        "effects": (
            torch.from_numpy(plan.effects)
            .to(device=device, dtype=torch.int32)
            .contiguous()
            if plan.effects is not None
            else None
        ),
        "contexts": (
            torch.from_numpy(plan.contexts)
            .to(device=device, dtype=torch.int32)
            .contiguous()
            if plan.contexts is not None
            else None
        ),
        "forced": torch.from_numpy(plan.forced)
        .to(device=device, dtype=torch.int32)
        .contiguous(),
    }
    return {
        "plan": plan,
        "tensors": tensors,
        "total_states": int(plan.mask_ids.shape[0]),
        "global_words": int(plan.masks.shape[1]),
    }


def _pack_forced_ptr(gpu_plan: dict[str, Any] | None, *, enabled: bool = True) -> int:
    if gpu_plan is None or not enabled:
        return 0
    return int(gpu_plan["tensors"]["forced"].data_ptr())


def _pack_request_row(
    gpu_plan: dict[str, Any] | None,
    initial_state: int = 0,
    initial_stack: int = 0,
) -> list[int]:
    if gpu_plan is None:
        return [0] * REQ_STRIDE
    t = gpu_plan["tensors"]
    # Preserve unsigned 64-bit bit-pattern in signed int64.
    u64_stack = initial_stack & ((1 << 64) - 1)
    i64_stack = u64_stack - (1 << 64) if u64_stack >= (1 << 63) else u64_stack
    return [
        int(t["masks"].data_ptr()),
        int(t["mask_ids"].data_ptr()),
        int(t["offsets"].data_ptr()),
        int(t["tokens"].data_ptr()) if t["tokens"].numel() > 0 else 0,
        int(t["targets"].data_ptr()) if t["targets"].numel() > 0 else 0,
        int(t["defaults"].data_ptr()),
        int(t["effects"].data_ptr()) if t["effects"] is not None else 0,
        int(t["contexts"].data_ptr()) if t["contexts"] is not None else 0,
        int(initial_state),
        int(i64_stack),
        int(gpu_plan["total_states"]),
        int(gpu_plan["global_words"]),
    ]


def _call_markov_op(
    plan_handle: int,
    hx_handle: int,
    base_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    anchors: torch.Tensor,
    draft_tokens_out: torch.Tensor,
    *,
    device_req_count: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
    draft_temperatures: torch.Tensor | None = None,
    rng_seed: torch.Tensor | None = None,
    rng_counter: torch.Tensor | None = None,
    anchor_positions: torch.Tensor | None = None,
    skip_last_proposal: bool = False,
    q_stats_out: torch.Tensor | None = None,
    q_logits_out: torch.Tensor | None = None,
    q_workspace: torch.Tensor | None = None,
    active_steps: int = 0,
    q_logits_slot_ids: torch.Tensor | None = None,
    dynamic_banned_tokens: torch.Tensor | None = None,
    forced_draft_tokens: torch.Tensor | None = None,
    pinned_draft_out: torch.Tensor | None = None,
    pinned_draft_ready_seq: torch.Tensor | None = None,
    draft_step_seq_dev: torch.Tensor | None = None,
    step0_grammar_bitmask: torch.Tensor | None = None,
    step0_bitmask_is_sharded: bool = True,
    step0_grammar_active: torch.Tensor | None = None,
    grammar_bitmask_steps: int = 1,
    pinned_draft_ring_slot_idx_dev: torch.Tensor | None = None,
    pinned_draft_ring_slots: int = 1,
    pinned_draft_ring_max_reqs: int = 0,
    pinned_draft_ready_seq_slot_stride: int = 1,
    constraint_requests: torch.Tensor | None = None,
    constraint_forced: torch.Tensor | None = None,
) -> None:
    args: list[Any] = [
        plan_handle,
        hx_handle,
        base_logits,
        w1,
        w2,
        anchors,
        device_req_count,
        temperatures,
        draft_temperatures,
        rng_seed,
        rng_counter,
        anchor_positions,
        skip_last_proposal,
        draft_tokens_out,
        q_stats_out,
        q_logits_out,
        q_workspace,
        active_steps,
        q_logits_slot_ids,
        dynamic_banned_tokens,
        forced_draft_tokens,
        pinned_draft_out,
        pinned_draft_ready_seq,
        draft_step_seq_dev,
        step0_grammar_bitmask,
        step0_bitmask_is_sharded,
        step0_grammar_active,
        grammar_bitmask_steps,
        pinned_draft_ring_slot_idx_dev,
        pinned_draft_ring_slots,
        pinned_draft_ring_max_reqs,
        pinned_draft_ready_seq_slot_stride,
        constraint_requests,
    ]
    if constraint_forced is not None:
        args.append(constraint_forced)
    torch.ops.keel_deepseek_v41.markov_draft_step(*args)


def _allowed_set_from_plan(
    plan: Plan, state: int, stack: int, vocab_limit: int
) -> set[int] | None:
    if state < 0 or state >= len(plan.mask_ids):
        return None
    row = plan.row(state, stack)
    if row < 0 or row >= len(plan.mask_ids):
        return None
    mid = int(plan.mask_ids[row])
    if mid < 0:
        return None
    mask_u32 = plan.masks[mid].view(np.uint32)
    bits = np.unpackbits(mask_u32.view(np.uint8), bitorder="little")[:vocab_limit]
    return set(np.flatnonzero(bits).tolist())


def _plan_allows_token(plan: Plan, state: int, stack: int, tok: int) -> bool:
    if state < 0 or state >= len(plan.mask_ids) or tok < 0:
        return False
    row = plan.row(state, stack)
    if row < 0 or row >= len(plan.mask_ids):
        return False
    mid = int(plan.mask_ids[row])
    if mid < 0:
        return True
    w = tok >> 5
    if w >= plan.masks.shape[1]:
        return False
    return bool((int(plan.masks[mid, w]) >> (tok & 31)) & 1)


def _plan_singleton_token(plan: Plan, state: int, stack: int) -> int:
    if state < 0 or state >= len(plan.mask_ids):
        return -1
    row = plan.row(state, stack)
    if row < 0 or row >= len(plan.mask_ids):
        return -1
    mid = int(plan.mask_ids[row])
    if mid < 0:
        return -1
    return int(plan.forced[mid])


def _unbanned_fallback_token(prev_tok: int, banned_set: set[int]) -> int:
    if 0 <= prev_tok < VOCAB and prev_tok not in banned_set:
        return prev_tok
    for cand in range(5):
        if cand not in banned_set:
            return cand
    return 0


def _ref_markov_greedy_with_plans(
    base_full: torch.Tensor,
    w1: torch.Tensor,
    w2_full: torch.Tensor,
    anchors: torch.Tensor,
    req_plans: list[tuple[Plan | None, int, int]],
    *,
    active_steps: int = 5,
    dynamic_banned: np.ndarray | None = None,
    forced_draft: np.ndarray | None = None,
    step0_masks: np.ndarray | None = None,
    step0_active: np.ndarray | None = None,
    constraint_forced_enabled: list[bool] | None = None,
) -> tuple[np.ndarray, list[list[tuple[int, int]]]]:
    """FP32 reference for multi-step greedy Markov draft with Plan, bans, and forced."""
    B = len(req_plans)
    W = int(w2_full.shape[0])
    w1_f = w1.float()
    w2_f = w2_full.float()
    prev = anchors.cpu().numpy().astype(np.int32).copy()
    out = np.zeros((B, STEPS), dtype=np.int32)
    states = [st for _, st, _ in req_plans]
    stacks = [stk & ((1 << 64) - 1) for _, _, stk in req_plans]
    trace: list[list[tuple[int, int]]] = [[] for _ in range(B)]

    for step in range(active_steps):
        prev_t = torch.from_numpy(prev).to(w1.device, dtype=torch.long)
        emb = w1_f[prev_t]  # [B, 256]
        logits = base_full[:B, step, :W].float() + emb @ w2_f.t()  # [B, W]
        logits_np = logits.cpu().numpy()

        for b in range(B):
            plan = req_plans[b][0]
            trace[b].append((states[b], stacks[b]))
            banned_set = (
                {int(bt) for bt in dynamic_banned[b] if int(bt) >= 0}
                if dynamic_banned is not None
                else set()
            )
            eff_forced = -1
            if forced_draft is not None:
                raw_f = int(forced_draft[b, step])
                if (
                    0 <= raw_f < VOCAB
                    and raw_f not in banned_set
                    and (
                        plan is None
                        or states[b] < 0
                        or _plan_allows_token(plan, states[b], stacks[b], raw_f)
                    )
                ):
                    eff_forced = raw_f
            if (
                eff_forced < 0
                and constraint_forced_enabled is not None
                and constraint_forced_enabled[b]
                and plan is not None
                and states[b] >= 0
            ):
                hint = _plan_singleton_token(plan, states[b], stacks[b])
                if (
                    0 <= hint < VOCAB
                    and hint not in banned_set
                    and _plan_allows_token(plan, states[b], stacks[b], hint)
                ):
                    eff_forced = hint

            if eff_forced >= 0:
                chosen = eff_forced
            else:
                row_logits = logits_np[b].copy()
                if plan is not None:
                    allowed = _allowed_set_from_plan(plan, states[b], stacks[b], W)
                    if allowed is not None:
                        mask = np.zeros((W,), dtype=bool)
                        if allowed:
                            mask[list(allowed)] = True
                        row_logits[~mask] = -np.inf
                elif (
                    step == 0
                    and step0_masks is not None
                    and (step0_active is None or int(step0_active[b]) != 0)
                ):
                    m_u32 = step0_masks[b].view(np.uint32)
                    bits = np.unpackbits(m_u32.view(np.uint8), bitorder="little")[:W]
                    row_logits[bits == 0] = -np.inf

                for bt in banned_set:
                    if 0 <= bt < W:
                        row_logits[bt] = -np.inf

                if np.all(np.isneginf(row_logits)):
                    chosen = _unbanned_fallback_token(int(prev[b]), banned_set)
                else:
                    chosen = int(np.argmax(row_logits))

            out[b, step] = chosen
            prev[b] = chosen
            if plan is not None and states[b] >= 0:
                if not _plan_allows_token(plan, states[b], stacks[b], chosen):
                    states[b] = -1
                else:
                    nxt, nstk = plan.step(states[b], stacks[b], chosen)
                    states[b] = nxt if 0 <= nxt < len(plan.mask_ids) else -1
                    stacks[b] = nstk & ((1 << 64) - 1)

    for b in range(B):
        for s in range(active_steps, STEPS):
            out[b, s] = int(anchors[b].item())
    return out, trace


def _build_recursive_json_plan() -> Plan:
    """Multi-state Plan exercising CSR degrees, stack push/pop, contexts, and EOS->-1.

    States (S=9):
      0: open container ('['=91 push array=1; '{'=123 push object=2) -> state 1,
         default -> -1
      1: base context-sensitive dispatch state with contexts[1] = 3 (top 1 frame):
         - eff_row 1 (top=0 empty sentinel): EOS-only terminal row (token 1 -> -1)
         - eff_row 2 (top=1 array): allows ']' (93, pop 1), '[' (91, push 1),
           '{' (123, push 2), comma tokens [500..519] (20 edges -> state 5),
           or default stay in state 1 (wildcard value token in mask)
         - eff_row 3 (top=2 object): allows '}' (125, pop 1), '},{' (900, pop1/push2),
           '}]' (901, pop 2), high-bit push (902, pop0/push8 bits=0xAAAA -> state 5),
           or tokens across all 4 TP shards [1000, 33000, 66000, 100000] -> state 1
      4: unused padding row (so state 5 is outside 1..4)
      5: context-sensitive state with contexts[5] = 3 (top 1 frame -> rows 5..7):
         - eff_row 5 (top=0): EOS-only (token 1 -> -1)
         - eff_row 6 (top=1 array): allows [200, 34000, 67000, 101000] -> state 1
         - eff_row 7 (top=2 object): allows [300, 35000, 68000, 102000] -> state 1
      8: terminal fallback row (mask_id = 0)
    """
    S = 9
    # Masks:
    # 0: open container {91, 123, 33091, 66123, 100091}
    # 1: EOS only {1}
    # 2: array items {91, 93, 123, 500..519, 40000, 70000, 110000}
    # 3: object items {125, 900, 901, 902, 1000, 33000, 66000, 100000}
    # 4: post-comma array {200, 34000, 67000, 101000}
    # 5: post-comma object {300, 35000, 68000, 102000}
    m0 = _make_mask_row([91, 123, 33091, 66123, 100091])
    m1 = _make_mask_row([1])
    m2 = _make_mask_row([91, 93, 123, *range(500, 520), 40000, 70000, 110000])
    m3 = _make_mask_row([125, 900, 901, 902, 1000, 33000, 66000, 100000])
    m4 = _make_mask_row([200, 34000, 67000, 101000])
    m5 = _make_mask_row([300, 35000, 68000, 102000])
    masks = np.stack([m0, m1, m2, m3, m4, m5], axis=0)

    mask_ids = np.array([0, 1, 2, 3, 1, 1, 4, 5, 0], dtype=np.int32)
    contexts = np.array([0, 3, 0, 0, 0, 3, 0, 0, 0], dtype=np.int32)
    defaults = np.array([-1, -1, 1, 1, -1, -1, 1, 1, -1], dtype=np.int32)

    rows_edges: list[list[tuple[int, int, np.int32]]] = [[] for _ in range(S)]
    # Row 0 (deg=5 -> binary search): open '[' or '{' across multiple shards
    rows_edges[0] = [
        (91, 1, _encode_effect(0, 1, 1)),
        (123, 1, _encode_effect(0, 1, 2)),
        (33091, 1, _encode_effect(0, 1, 1)),
        (66123, 1, _encode_effect(0, 1, 2)),
        (100091, 1, _encode_effect(0, 1, 1)),
    ]
    # Row 1 (deg=1): EOS -> -1
    rows_edges[1] = [(1, -1, np.int32(0))]
    # Row 2 (deg=23 -> binary search): array push/pop + 20 comma edges
    rows_edges[2] = [
        (91, 1, _encode_effect(0, 1, 1)),
        (93, 1, _encode_effect(1, 0, 0)),
        (123, 1, _encode_effect(0, 1, 2)),
        *[(tok, 5, np.int32(0)) for tok in range(500, 520)],
    ]
    # Row 3 (deg=4 -> linear cutoff): object pop / pop+push / double-pop / high-bit push
    rows_edges[3] = [
        (125, 1, _encode_effect(1, 0, 0)),
        (900, 1, _encode_effect(1, 1, 2)),
        (901, 1, _encode_effect(2, 0, 0)),
        (902, 5, _encode_effect(0, 8, 0xAAAA)),  # bit 31 set -> negative int32!
    ]
    # Row 4: deg=0
    # Row 5: deg=1 (EOS -> -1)
    rows_edges[5] = [(1, -1, np.int32(0))]
    # Row 6, 7: deg=0 (pure default -> state 1)
    # Row 8: deg=0

    offsets = [0]
    tokens: list[int] = []
    targets: list[int] = []
    effects: list[np.int32] = []
    for edges in rows_edges:
        edges.sort(key=lambda x: x[0])
        for tok, tgt, eff in edges:
            tokens.append(tok)
            targets.append(tgt)
            effects.append(eff)
        offsets.append(len(tokens))

    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=np.array(offsets, dtype=np.int32),
        tokens=np.array(tokens, dtype=np.int32),
        targets=np.array(targets, dtype=np.int32),
        defaults=defaults,
        effects=np.array(effects, dtype=np.int32),
        contexts=contexts,
        initial=0,
    )


def _build_simple_no_stack_plan() -> Plan:
    """Plan with effects=None and contexts=None, ending in EOS->-1 at step 2."""
    m0 = _make_mask_row([10, 32330, 64650, 96970])
    m1 = _make_mask_row([20, 32340, 64660, 96980])
    m2 = _make_mask_row([1])  # EOS only
    masks = np.stack([m0, m1, m2], axis=0)
    mask_ids = np.array([0, 1, 2], dtype=np.int32)
    offsets = np.array([0, 0, 0, 1], dtype=np.int32)
    tokens = np.array([1], dtype=np.int32)
    targets = np.array([-1], dtype=np.int32)
    defaults = np.array([1, 2, -1], dtype=np.int32)
    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=offsets,
        tokens=tokens,
        targets=targets,
        defaults=defaults,
        effects=None,
        contexts=None,
        initial=0,
    )


def _build_deep_context_plan() -> Plan:
    """Plan using contexts[0] = 255 (top 4 frames = 8 bits -> 256 effective rows)."""
    S = 256
    # Mask 0: default; Masks 1..2: disjoint sets keyed by top-4-frame pattern.
    m_def = _make_mask_row([17, 18, 19])
    m_a = _make_mask_row([1111, 33333, 66666, 99999])
    m_b = _make_mask_row([2222, 44444, 77777, 111111])
    masks = np.stack([m_def, m_a, m_b], axis=0)
    mask_ids = np.zeros((S,), dtype=np.int32)
    # Pattern A: top 4 frames = [2, 1, 2, 1] -> bits 0b01_10_01_10 = 0x66 = 102
    # Pattern B: after pop 1 (2) + push 1 (1): [1, 1, 2, 1] -> 0b01_10_01_01 = 0x65
    mask_ids[0x66] = 1
    mask_ids[0x65] = 2
    contexts = np.zeros((S,), dtype=np.int32)
    contexts[0] = 255
    defaults = np.zeros((S,), dtype=np.int32)

    rows_edges: list[list[tuple[int, int, np.int32]]] = [[] for _ in range(S)]
    # From row 0x66, any m_a token pops 1 and pushes 1 -> low 8 bits become 0x65.
    for tok in (1111, 33333, 66666, 99999):
        rows_edges[0x66].append((tok, 0, _encode_effect(1, 1, 1)))
    # From row 0x65, any m_b token pops 4 frames and transitions to -1.
    for tok in (2222, 44444, 77777, 111111):
        rows_edges[0x65].append((tok, -1, _encode_effect(4, 0, 0)))

    offsets = [0]
    tokens: list[int] = []
    targets: list[int] = []
    effects: list[np.int32] = []
    for edges in rows_edges:
        edges.sort(key=lambda x: x[0])
        for tok, tgt, eff in edges:
            tokens.append(tok)
            targets.append(tgt)
            effects.append(eff)
        offsets.append(len(tokens))

    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=np.array(offsets, dtype=np.int32),
        tokens=np.array(tokens, dtype=np.int32),
        targets=np.array(targets, dtype=np.int32),
        defaults=defaults,
        effects=np.array(effects, dtype=np.int32),
        contexts=contexts,
        initial=0,
    )


def _create_hx_group(tp: int, row_capacity: int) -> list[int]:
    handles: list[int] = []
    for r in range(tp):
        with torch.cuda.device(r):
            handles.append(
                int(torch.ops.keel_deepseek_v41.hx_create(r, tp, row_capacity, False))
            )
    blobs = [torch.ops.keel_deepseek_v41.hx_export_blob(h) for h in handles]
    all_blobs = torch.cat(blobs, dim=0).contiguous()
    for h in handles:
        torch.ops.keel_deepseek_v41.hx_import_blobs(h, all_blobs)
    for h in handles:
        torch.ops.keel_deepseek_v41.hx_prepare(h)
    return handles


def _close_hx_group(handles: list[int]) -> None:
    for h in handles:
        torch.ops.keel_deepseek_v41.hx_close(h)


# ---------------------------------------------------------------------------
# 1. Schema & Argument Validation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
def test_markov_op_schema_and_validation() -> None:
    schema = str(torch.ops.keel_deepseek_v41.markov_draft_step.default._schema)
    assert "constraint_requests" in schema
    assert "constraint_forced" in schema
    assert "fsm_init_states" not in schema
    assert "fsm_state_bitmasks" not in schema
    assert schema.endswith(
        "Tensor? constraint_requests=None, Tensor? constraint_forced=None) -> ()"
    )

    dev = torch.device("cuda:0")
    B = 2
    base = torch.randn((B, STEPS, VOCAB), dtype=torch.float32, device=dev)
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.tensor([5, 7], dtype=torch.int32, device=dev)
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(1, False))

    # Wrong column count
    with pytest.raises(RuntimeError, match="constraint_requests"):
        bad_cols = torch.zeros((B, 11), dtype=torch.int64, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_requests=bad_cols
        )

    # Wrong dtype
    with pytest.raises(RuntimeError, match="constraint_requests"):
        bad_dtype = torch.zeros((B, 12), dtype=torch.int32, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_requests=bad_dtype
        )

    # Too few rows
    with pytest.raises(RuntimeError, match="constraint_requests"):
        bad_rows = torch.zeros((B - 1, 12), dtype=torch.int64, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_requests=bad_rows
        )

    # constraint_forced validation
    with pytest.raises(RuntimeError, match="constraint_forced"):
        bad_cf_dtype = torch.zeros((B,), dtype=torch.int32, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_forced=bad_cf_dtype
        )

    with pytest.raises(RuntimeError, match="constraint_forced"):
        bad_cf_dim = torch.zeros((B, 1), dtype=torch.int64, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_forced=bad_cf_dim
        )

    with pytest.raises(RuntimeError, match="constraint_forced"):
        bad_cf_len = torch.zeros((B - 1,), dtype=torch.int64, device=dev)
        _call_markov_op(
            plan_h, -1, base, w1, w2, anchors, out, constraint_forced=bad_cf_len
        )


# ---------------------------------------------------------------------------
# 2. Multi-Step Greedy Parity (TP=1/2/4/8 local + TP=2/4 real cross-rank HX)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("active_steps", [4, 5])
def test_greedy_multistep_plan_parity_local_all_tp(tp: int, active_steps: int) -> None:
    """Bit-exact greedy parity across TP1/TP2 (streaming) and TP4/TP8 (resident)."""
    dev = torch.device("cuda:0")
    W = VOCAB // tp
    B = 8
    torch.manual_seed(1000 + tp * 17 + active_steps)

    base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.5
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    plan_deep = _build_deep_context_plan()
    gpu_json = _upload_plan(plan_json, dev)
    gpu_simple = _upload_plan(plan_simple, dev)
    gpu_deep = _upload_plan(plan_deep, dev)

    # Build a diverse mixed batch covering stack push/pop, bit-31 effect, bit-63 stack,
    # 4-frame context (255), EOS->-1, null effects/contexts, and unconstrained rows.
    # Bias tokens so branches trigger deterministically inside shard [0, W).
    base[0, 0, 91] = 20.0  # '[' push array=1 -> state 1
    base[0, 1, 507] = 20.0  # comma edge -> state 5 (array context -> mask 4)
    base[0, 2, 200] = 20.0  # -> state 1 (array)
    base[0, 3, 93] = 20.0  # ']' pop -> stack=0 -> state 1 (EOS-only!)
    base[0, 4, 1] = 20.0  # EOS -> -1

    base[1, 0, 123] = 20.0  # '{' push object=2 -> state 1
    base[1, 1, 902] = (
        20.0  # high-bit push effect (bit 31 set: 0xAAAA, push 8 -> top frame=2)
    )
    base[1, 2, 300] = 20.0  # object post-comma -> state 1
    base[1, 3, 901] = 20.0  # '}]' pop 2 frames

    base[2, 0, 900] = 20.0  # pop 1 push 2
    base[2, 1, 125] = 20.0  # pop -> top=1 (array)
    base[2, 2, 93] = 20.0  # pop -> stack=0 -> EOS-only
    base[2, 3, 1] = 20.0  # EOS -> -1; step 4 MUST be unmasked!
    base[2, 4, 777] = 25.0  # unmasked token at step 4

    # High bit 63 set in initial_stack (tests uint64 shift without sign extension!)
    stk_bit63 = (1 << 63) | (1 << 2) | 2  # top=object(2), below=array(1), bit63=1
    stk_deep = (1 << 63) | 0x66  # top 4 frames = 0x66

    req_specs: list[tuple[Plan | None, dict[str, Any] | None, int, int]] = [
        (plan_json, gpu_json, 0, 0),  # req 0: full push->comma->pop->EOS
        (plan_json, gpu_json, 0, 0),  # req 1: bit-31 effect & double-pop
        (
            plan_json,
            gpu_json,
            1,
            stk_bit63,
        ),  # req 2: bit-63 stack -> EOS -> unmasked step 4
        (
            plan_simple,
            gpu_simple,
            0,
            0,
        ),  # req 3: effects=None, contexts=None, EOS at step 2 -> unmasked 3,4
        (
            plan_deep,
            gpu_deep,
            0,
            stk_deep,
        ),  # req 4: contexts=255 (4-frame), pop/push 0x66->0x65->-1
        (None, None, 0, 0),  # req 5: unconstrained (masks_ptr=0)
        (
            plan_json,
            gpu_json,
            -1,
            0,
        ),  # req 6: plan-managed but initial_state=-1 (unmasked)
        (
            plan_simple,
            gpu_simple,
            2,
            0,
        ),  # req 7: starts at EOS-only state -> EOS at step 0, unmasked 1..4
    ]

    cap = B + 4
    cr_rows = [_pack_request_row(gp, st, stk) for _, gp, st, stk in req_specs]
    # Non-zero garbage in padded rows [B..cap) checks padded rows are never read.
    for _ in range(cap - B):
        cr_rows.append([0x5555555555555555] * REQ_STRIDE)
    cr_t = torch.tensor(cr_rows, dtype=torch.int64, device=dev)

    base_pad = torch.zeros((cap, STEPS, W), dtype=torch.float32, device=dev)
    base_pad[:B].copy_(base)
    anchors_pad = torch.zeros((cap,), dtype=torch.int32, device=dev)
    anchors_pad[:B].copy_(anchors)
    req_count = torch.tensor([B], dtype=torch.int32, device=dev)
    out = torch.empty((cap, STEPS), dtype=torch.int32, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, False))
    _call_markov_op(
        plan_h,
        -1,
        base_pad,
        w1,
        w2,
        anchors_pad,
        out,
        device_req_count=req_count,
        active_steps=active_steps,
        constraint_requests=cr_t,
    )
    torch.cuda.synchronize(dev)

    ref, _ = _ref_markov_greedy_with_plans(
        base,
        w1,
        w2,
        anchors,
        [(p, st, stk) for p, _, st, stk in req_specs],
        active_steps=active_steps,
    )
    got = out[:B].cpu().numpy()
    np.testing.assert_array_equal(got, ref)
    # Explicit sanity checks on key transitions:
    assert got[0, :active_steps].tolist() == [91, 507, 200, 93, 1][:active_steps]
    assert got[1, :4].tolist() == [123, 902, 300, 901]
    assert got[2, :4].tolist() == [900, 125, 93, 1]
    if active_steps == 5:
        assert int(got[2, 4]) == 777  # unmasked after EOS->-1!
    assert int(got[3, 2]) == 1  # simple plan EOS at step 2
    assert int(got[7, 0]) == 1  # starts at EOS-only state


# ---------------------------------------------------------------------------
# 3. Real Multi-GPU Cross-Rank TP=2 & TP=4 Parity (Greedy + Stochastic + Q)
# ---------------------------------------------------------------------------


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 4),
    reason="4 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("stochastic", [False, True])
def test_cross_rank_tp_plan_parity_and_q_consistency(tp: int, stochastic: bool) -> None:
    """Multi-GPU NVLink HX TP=2/TP=4 parity with global Plan masks across shards."""
    B = 6
    W = VOCAB // tp
    torch.manual_seed(4200 + tp * 31 + int(stochastic))

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.4
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    anchors_cpu = torch.randint(0, VOCAB, (B,), dtype=torch.int32)

    # Bias tokens on different shards across steps to stress cross-rank alignment.
    # TP4 shards: [0..32320), [32320..64640), [64640..96960), [96960..129280)
    base_cpu[0, 0, 100091] = 15.0  # shard 3 -> '[' push array
    base_cpu[0, 1, 70000] = 15.0  # shard 2 -> default stay array
    base_cpu[0, 2, 512] = 15.0  # shard 0 -> comma edge -> state 5
    base_cpu[0, 3, 34000] = 15.0  # shard 1 -> post-comma array -> state 1
    base_cpu[0, 4, 93] = 15.0  # shard 0 -> ']' pop

    base_cpu[1, 0, 66123] = 15.0  # shard 2 -> '{' push object
    base_cpu[1, 1, 100000] = 15.0  # shard 3 -> object default stay
    base_cpu[1, 2, 125] = 15.0  # shard 0 -> '}' pop -> EOS-only
    base_cpu[1, 3, 1] = 15.0  # shard 0 -> EOS -> -1
    base_cpu[1, 4, 120000] = 20.0  # shard 3 -> unmasked after terminal!

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    plan_deep = _build_deep_context_plan()

    req_meta: list[tuple[Plan | None, int, int]] = [
        (plan_json, 0, 0),
        (plan_json, 0, 0),
        (plan_simple, 0, 0),
        (plan_deep, 0, 0x66),
        (None, 0, 0),  # unconstrained
        (plan_simple, 0, 0),
    ]

    temps_cpu = torch.tensor(
        [0.7, 0.0, 0.8, 0.6, 0.9, 0.7] if stochastic else [0.0] * B,
        dtype=torch.float32,
    )
    seeds_cpu = torch.arange(500, 500 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 32, dtype=torch.int32)

    # Also test dynamic bans and forced tokens across ranks:
    # Req 5: forced step 0 (shard 1: 32330), dynamic ban step 1 (shard 2: 64660).
    forced_cpu = torch.full((B, STEPS), -1, dtype=torch.int32)
    forced_cpu[5, 0] = 32330
    dyn_ban_cpu = torch.full((B, 4), -1, dtype=torch.int32)
    dyn_ban_cpu[5, 0] = 64660
    base_cpu[5, 1, 64660] = 30.0  # banned! must NOT be chosen
    base_cpu[5, 1, 96980] = 15.0  # shard 3 allowed & unbanned

    hx_handles = _create_hx_group(tp, B * 16)
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        plan_handles: list[int] = []
        per_rank_keepalive: list[Any] = []

        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_handles.append(
                    int(torch.ops.keel_deepseek_v41.markov_prepare(tp, stochastic))
                )
                gp_json = _upload_plan(plan_json, dev)
                gp_simple = _upload_plan(plan_simple, dev)
                gp_deep = _upload_plan(plan_deep, dev)
                per_rank_keepalive.extend([gp_json, gp_simple, gp_deep])
                gp_map = {
                    plan_json: gp_json,
                    plan_simple: gp_simple,
                    plan_deep: gp_deep,
                }

                cr_rows = [
                    _pack_request_row(gp_map[p] if p is not None else None, st, stk)
                    for p, st, stk in req_meta
                ]
                cr_dev = torch.tensor(cr_rows, dtype=torch.int64, device=dev)
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = (
                    torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                ql_r = (
                    torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                qws_r = (
                    torch.zeros(
                        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                        dtype=torch.uint8,
                        device=dev,
                    )
                    if stochastic
                    else None
                )
                per_rank_keepalive.extend(
                    [cr_dev, base_r, w1_r, w2_r, anc_r, rc_r, out_r, qs_r, ql_r, qws_r]
                )

                _call_markov_op(
                    plan_handles[r],
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev) if stochastic else None,
                    draft_temperatures=temps_cpu.to(dev) if stochastic else None,
                    rng_seed=seeds_cpu.to(dev) if stochastic else None,
                    rng_counter=ctrs_cpu.to(dev) if stochastic else None,
                    anchor_positions=apos_cpu.to(dev) if stochastic else None,
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    dynamic_banned_tokens=dyn_ban_cpu.to(dev),
                    forced_draft_tokens=forced_cpu.to(dev),
                    constraint_requests=cr_dev,
                )
                draft_outs.append(out_r)
                if stochastic:
                    assert qs_r is not None and ql_r is not None
                    q_stats_outs.append(qs_r)
                    q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        # 1) All TP ranks must reach bit-exact global consensus on draft_tokens!
        d0 = draft_outs[0].cpu().numpy()
        for r in range(1, tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy(), d0)

        if not stochastic:
            # 2) Greedy bit-exact match against full-vocab reference!
            ref, _ = _ref_markov_greedy_with_plans(
                base_cpu.cuda(0),
                w1_cpu.cuda(0),
                w2_cpu.cuda(0),
                anchors_cpu.cuda(0),
                req_meta,
                dynamic_banned=dyn_ban_cpu.numpy(),
                forced_draft=forced_cpu.numpy(),
            )
            np.testing.assert_array_equal(d0, ref)
            assert int(d0[5, 0]) == 32330
            assert int(d0[5, 1]) != 64660
            assert (
                int(d0[5, 2]) == 1
            )  # EOS at step 2 after forced step 0 + sampled step 1
        else:
            # 3) Stochastic: verify drafted tokens, q_logits masks, and TP-merged
            #    q_stats vs logsumexp(q_logits / T) across all steps 0..4.
            ql_full = torch.cat(
                [t.cpu() for t in q_logits_outs], dim=2
            )  # [B, 5, VOCAB]
            qs_ranks = [t.cpu().numpy() for t in q_stats_outs]  # tp x [B, 5, 3]
            w1_f = w1_cpu.float()
            w2_f = w2_cpu.float()

            for b, (plan, init_st, init_stk) in enumerate(req_meta):
                st, stk = init_st, init_stk
                temp = float(temps_cpu[b].item())
                prev_tok = int(anchors_cpu[b].item())
                for step in range(STEPS):
                    chosen = int(d0[b, step])
                    ftok = int(forced_cpu[b, step].item())
                    allowed = (
                        _allowed_set_from_plan(plan, st, stk, VOCAB)
                        if plan is not None
                        else None
                    )
                    banned_set = {
                        int(x) for x in dyn_ban_cpu[b].tolist() if int(x) >= 0
                    }

                    if ftok >= 0:
                        assert chosen == ftok
                    else:
                        assert chosen not in banned_set
                        if allowed is not None:
                            assert chosen in allowed, (
                                f"req={b} step={step} chosen={chosen} "
                                f"disallowed (st={st}, stk={stk})"
                            )

                    if temp > 0.0:
                        ql_row = ql_full[b, step].numpy()
                        if ftok >= 0:
                            # Dirac delta q_logits: 0.0 at ftok, -inf everywhere else
                            assert ql_row[ftok] == 0.0
                            finite_idx = np.flatnonzero(np.isfinite(ql_row))
                            assert finite_idx.tolist() == [ftok]
                        else:
                            # Exact expected finite support in q_logits
                            if allowed is not None:
                                expected_finite = allowed - banned_set
                                finite_idx = set(
                                    np.flatnonzero(np.isfinite(ql_row)).tolist()
                                )
                                assert finite_idx == expected_finite, (
                                    f"req={b} step={step}: q_logits support mismatch"
                                )
                            else:
                                # Unconstrained/post-terminal: only banned=-inf.
                                neg_inf_idx = set(
                                    np.flatnonzero(np.isneginf(ql_row)).tolist()
                                )
                                assert neg_inf_idx == banned_set

                            # Check chosen logit matches exact unscaled logit
                            expected_chosen_logit = float(
                                base_cpu[b, step, chosen]
                                + torch.dot(w1_f[prev_tok], w2_f[chosen])
                            )
                            assert (
                                abs(float(ql_row[chosen]) - expected_chosen_logit)
                                < 1e-2
                            )

                        # Merge q_stats across TP ranks vs logsumexp(q_logits/T).
                        if ftok >= 0:
                            owning = ftok // W
                            for r in range(tp):
                                m_r, se_r, sel_r = qs_ranks[r][b, step]
                                if r == owning:
                                    assert m_r == 0.0 and se_r == 1.0 and sel_r == 0.0
                                else:
                                    assert (
                                        np.isneginf(m_r)
                                        and se_r == 0.0
                                        and np.isneginf(sel_r)
                                    )
                        else:
                            # Merge shard LSEs
                            finite_m = [
                                float(qs_ranks[r][b, step, 0])
                                for r in range(tp)
                                if float(qs_ranks[r][b, step, 1]) > 0.0
                            ]
                            gmax = max(finite_m)
                            gsum = sum(
                                float(qs_ranks[r][b, step, 1])
                                * math.exp(float(qs_ranks[r][b, step, 0]) - gmax)
                                for r in range(tp)
                                if float(qs_ranks[r][b, step, 1]) > 0.0
                            )
                            gsel = max(
                                float(qs_ranks[r][b, step, 2]) for r in range(tp)
                            )
                            gpu_lse = gmax + math.log(gsum)

                            scaled = ql_row / temp
                            ref_max = float(np.max(scaled))
                            ref_lse = ref_max + math.log(
                                float(
                                    np.sum(
                                        np.exp(scaled[np.isfinite(scaled)] - ref_max)
                                    )
                                )
                            )
                            assert abs(gpu_lse - ref_lse) < 1e-2, (
                                f"req={b} step={step}: "
                                f"gpu_lse={gpu_lse} vs ref_lse={ref_lse}"
                            )
                            assert abs(gsel - float(scaled[chosen])) < 1e-3

                    prev_tok = chosen
                    if plan is not None and st >= 0:
                        st, stk = plan.step(st, stk, chosen)
                        stk &= (1 << 64) - 1
    finally:
        _close_hx_group(hx_handles)


# ---------------------------------------------------------------------------
# 4. Mixed Edge Cases: step0 fallback, all-forced step-0 advancing plan,
#    all-masked fallback consensus, small global_mask_words, B > 64 multi-chunk
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
def test_mixed_step0_fallback_all_forced_and_all_masked() -> None:
    """Verify step0 fallback, terminated plan isolation, all-forced, and all-masked."""
    dev = torch.device("cuda:0")
    B = 4
    torch.manual_seed(777)

    base = torch.randn((B, STEPS, VOCAB), dtype=torch.float32, device=dev) * 0.2
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.tensor([100, 200, 300, 400], dtype=torch.int32, device=dev)

    plan_simple = _build_simple_no_stack_plan()
    gpu_simple = _upload_plan(plan_simple, dev)

    # Singleton mask [777] with small global_mask_words=100 (>=3200 masked out).
    m_single = _make_mask_row([777], words=100)
    plan_single = Plan(
        masks=m_single[None, :],
        mask_ids=np.array([0], dtype=np.int32),
        offsets=np.array([0, 0], dtype=np.int32),
        tokens=np.zeros((0,), dtype=np.int32),
        targets=np.zeros((0,), dtype=np.int32),
        defaults=np.array([-1], dtype=np.int32),
        effects=None,
        contexts=None,
        initial=0,
    )
    gpu_single = _upload_plan(plan_single, dev)

    # step0_grammar_bitmask allows ONLY token 555 for every request
    step0_bm = np.stack([_make_mask_row([555]) for _ in range(B)], axis=0)
    step0_bm_dev = torch.from_numpy(step0_bm).to(dev)
    step0_act_dev = torch.ones((B,), dtype=torch.uint8, device=dev)

    # Req 0: masks_ptr=0 -> falls back to step0_grammar_bitmask (picks 555 step 0)
    # Req 1: masks_ptr!=0, initial_state=-1 -> stays unmasked (picks 888, not 555)
    # Req 2: plan_single (777) + dynamic_banned(777) -> all-masked fallback (300)
    # Req 3: plan_simple (step 0 -> step 1 -> step 2 EOS)
    base[1, 0, 888] = 25.0
    base[2, 0, 777] = 25.0
    base[2, 0, 50000] = (
        30.0  # > 100*32=3200 -> out of global_mask_words -> MUST be masked!
    )
    base[2, 1, 999] = (
        25.0  # after step 0 default -> -1, step 1 MUST be unmasked -> 999!
    )

    dyn_ban = torch.full((B, 4), -1, dtype=torch.int32, device=dev)
    dyn_ban[2, 0] = 777  # bans the ONLY allowed token for req 2!

    cr_t = torch.tensor(
        [
            _pack_request_row(None, 0, 0),
            _pack_request_row(gpu_simple, -1, 0),
            _pack_request_row(gpu_single, 0, 0),
            _pack_request_row(gpu_simple, 0, 0),
        ],
        dtype=torch.int64,
        device=dev,
    )

    # Stochastic Temperature=True + q_stats + q_logits checks all-masked Dirac Q.
    temps = torch.full((B,), 0.7, dtype=torch.float32, device=dev)
    seeds = torch.arange(10, 10 + B, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    apos = torch.full((B,), 8, dtype=torch.int32, device=dev)
    q_ws = torch.zeros(
        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
        dtype=torch.uint8,
        device=dev,
    )
    q_stats = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
    q_logits = torch.empty((B, STEPS, VOCAB), dtype=torch.float32, device=dev)
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(1, True))
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        out,
        temperatures=temps,
        draft_temperatures=temps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=apos,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        q_workspace=q_ws,
        dynamic_banned_tokens=dyn_ban,
        step0_grammar_bitmask=step0_bm_dev,
        step0_bitmask_is_sharded=True,
        step0_grammar_active=step0_act_dev,
        grammar_bitmask_steps=1,
        constraint_requests=cr_t,
    )
    torch.cuda.synchronize(dev)

    got = out.cpu().numpy()
    assert int(got[0, 0]) == 555  # step0 fallback
    assert int(got[1, 0]) == 888  # terminated plan stayed unmasked (did NOT pick 555!)
    assert int(got[2, 0]) == 300  # all-masked deterministic fallback to anchor=300
    assert int(got[2, 1]) == 999  # step 1 unmasked after default->-1
    assert int(got[3, 0]) in {10, 32330, 64650, 96970}
    assert int(got[3, 1]) in {20, 32340, 64660, 96980}
    assert int(got[3, 2]) == 1

    # Verify all-masked Dirac-delta q_stats & q_logits for req 2 step 0:
    qs2 = q_stats[2, 0].cpu().tolist()
    assert qs2 == [0.0, 1.0, 0.0]
    ql2 = q_logits[2, 0].cpu().numpy()
    assert ql2[300] == 0.0
    assert np.flatnonzero(np.isfinite(ql2)).tolist() == [300]

    # Verify whole-step all-forced fast path on step 0 still advances Plan state.
    forced_step0 = torch.full((B, STEPS), -1, dtype=torch.int32, device=dev)
    forced_step0[:, 0] = torch.tensor([10, 10, 10, 10], dtype=torch.int32, device=dev)
    cr_all_simple = torch.tensor(
        [_pack_request_row(gpu_simple, 0, 0) for _ in range(B)],
        dtype=torch.int64,
        device=dev,
    )
    out2 = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
    plan_g = int(torch.ops.keel_deepseek_v41.markov_prepare(1, False))
    _call_markov_op(
        plan_g,
        -1,
        base,
        w1,
        w2,
        anchors,
        out2,
        forced_draft_tokens=forced_step0,
        constraint_requests=cr_all_simple,
    )
    torch.cuda.synchronize(dev)
    got2 = out2.cpu().numpy()
    for b in range(B):
        assert int(got2[b, 0]) == 10
        # Step 0 forced token advanced state 0->1: step 1 in m1, step 2 is EOS=1.
        assert int(got2[b, 1]) in {20, 32340, 64660, 96980}
        assert int(got2[b, 2]) == 1


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("tp", [1, 4])
def test_large_batch_multichunk_plan_parity(tp: int) -> None:
    """Verify B=80 (>64 multi-chunk: chunk0=64 + chunk1=16) bit-exact parity."""
    dev = torch.device("cuda:0")
    W = VOCAB // tp
    B = 80
    torch.manual_seed(9000 + tp)

    base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.4
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    gpu_json = _upload_plan(plan_json, dev)
    gpu_simple = _upload_plan(plan_simple, dev)

    req_meta: list[tuple[Plan | None, int, int]] = []
    cr_rows: list[list[int]] = []
    for b in range(B):
        mod = b % 3
        if mod == 0:
            req_meta.append((plan_json, 0, 0))
            cr_rows.append(_pack_request_row(gpu_json, 0, 0))
        elif mod == 1:
            req_meta.append((plan_simple, 0, 0))
            cr_rows.append(_pack_request_row(gpu_simple, 0, 0))
        else:
            req_meta.append((None, 0, 0))
            cr_rows.append(_pack_request_row(None, 0, 0))

    cr_t = torch.tensor(cr_rows, dtype=torch.int64, device=dev)
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, False))
    _call_markov_op(plan_h, -1, base, w1, w2, anchors, out, constraint_requests=cr_t)
    torch.cuda.synchronize(dev)

    ref, _ = _ref_markov_greedy_with_plans(base, w1, w2, anchors, req_meta)
    np.testing.assert_array_equal(out.cpu().numpy(), ref)


# ---------------------------------------------------------------------------
# 5. Static CUDA Graph Capture & Dynamic Switching (Zero-Re-capture)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
def test_cuda_graph_dynamic_switch_inactive_and_active() -> None:
    """Static CUDA Graph bound to constraint_requests switches modes in-place."""
    dev = torch.device("cuda:0")
    tp = 4
    W = VOCAB // tp
    B = 4
    torch.manual_seed(31415)

    base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.4
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)
    req_count = torch.tensor([B], dtype=torch.int32, device=dev)
    cr_buf = torch.zeros((B, REQ_STRIDE), dtype=torch.int64, device=dev)
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    gpu_json = _upload_plan(plan_json, dev)
    gpu_simple = _upload_plan(plan_simple, dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, False))
    # Warmup before capture
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        out,
        device_req_count=req_count,
        constraint_requests=cr_buf,
    )
    torch.cuda.synchronize(dev)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _call_markov_op(
            plan_h,
            -1,
            base,
            w1,
            w2,
            anchors,
            out,
            device_req_count=req_count,
            constraint_requests=cr_buf,
        )
    torch.cuda.synchronize(dev)

    # Replay 1: all zeros (unconstrained fast path)
    cr_buf.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    ref_unconstrained, _ = _ref_markov_greedy_with_plans(
        base, w1, w2, anchors, [(None, 0, 0)] * B
    )
    np.testing.assert_array_equal(out.cpu().numpy(), ref_unconstrained)

    # Replay 2: switch in-place to Plan A (JSON) + Plan B (simple) mixed!
    rows_mix = [
        _pack_request_row(gpu_json, 0, 0),
        _pack_request_row(gpu_simple, 0, 0),
        _pack_request_row(None, 0, 0),
        _pack_request_row(gpu_json, 1, 2),  # object on stack
    ]
    cr_buf.copy_(torch.tensor(rows_mix, dtype=torch.int64, device=dev))
    g.replay()
    torch.cuda.synchronize(dev)
    ref_mix, _ = _ref_markov_greedy_with_plans(
        base,
        w1,
        w2,
        anchors,
        [(plan_json, 0, 0), (plan_simple, 0, 0), (None, 0, 0), (plan_json, 1, 2)],
    )
    np.testing.assert_array_equal(out.cpu().numpy(), ref_mix)

    # Replay 3: back to all zeros (unconstrained)
    cr_buf.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    np.testing.assert_array_equal(out.cpu().numpy(), ref_unconstrained)


# ---------------------------------------------------------------------------
# 6. End-to-End Verify Correction Integration Check (Stochastic Q + Filtered Verify)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (CUDA_OK and _has_native_op("verify_accept_filtered_step")),
    reason="CUDA + native markov_draft_step + verify_accept_filtered_step required",
)
def test_stochastic_markov_plan_to_verify_correction() -> None:
    """Verify stochastic Markov Plan q_stats/q_logits with filtered Verify."""
    dev = torch.device("cuda:0")
    B = 4
    K = 4
    torch.manual_seed(2026)

    base = torch.randn((B, STEPS, VOCAB), dtype=torch.float32, device=dev) * 0.4
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, VOCAB, (B,), dtype=torch.int32, device=dev)

    plan_json = _build_recursive_json_plan()
    gpu_json = _upload_plan(plan_json, dev)
    cr_t = torch.tensor(
        [_pack_request_row(gpu_json, 0, 0) for _ in range(B)],
        dtype=torch.int64,
        device=dev,
    )

    temps = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
    seeds = torch.arange(100, 100 + B, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    apos = torch.full((B,), 12, dtype=torch.int32, device=dev)
    q_ws = torch.zeros(
        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
        dtype=torch.uint8,
        device=dev,
    )
    q_stats = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
    q_logits = torch.empty((B, STEPS, VOCAB), dtype=torch.float32, device=dev)
    drafts = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(1, True))
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        drafts,
        temperatures=temps,
        draft_temperatures=temps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=apos,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        q_workspace=q_ws,
        active_steps=K,
        constraint_requests=cr_t,
    )
    torch.cuda.synchronize(dev)

    # Roll out exact target verify masks for rows 0..K per request.
    drafts_np = drafts.cpu().numpy()
    total_rows = B * (K + 1)
    verify_masks = np.zeros((total_rows, GLOBAL_WORDS), dtype=np.int32)
    verify_active = np.zeros((total_rows,), dtype=np.uint8)
    expected_allowed_per_row: list[set[int] | None] = []
    for b in range(B):
        st, stk = 0, 0
        for step in range(K + 1):
            row_idx = b * (K + 1) + step
            allowed = _allowed_set_from_plan(plan_json, st, stk, VOCAB)
            expected_allowed_per_row.append(allowed)
            if allowed is not None:
                mid = int(plan_json.mask_ids[plan_json.row(st, stk)])
                verify_masks[row_idx] = plan_json.masks[mid]
                verify_active[row_idx] = 1
            if step < K and st >= 0:
                st, stk = plan_json.step(st, stk, int(drafts_np[b, step]))
                stk &= (1 << 64) - 1

    # Random target logits exercise both draft acceptance and residual correction.
    target_logits = (
        torch.randn((total_rows, VOCAB), dtype=torch.float32, device=dev) * 0.5
    )
    spans = torch.tensor(
        [[b * (K + 1), K + 1, 13] for b in range(B)], dtype=torch.int32, device=dev
    )
    top_k = torch.zeros((B,), dtype=torch.int32, device=dev)
    top_p = torch.ones((B,), dtype=torch.float32, device=dev)
    min_p = torch.zeros((B,), dtype=torch.float32, device=dev)
    accepted_out = torch.empty((B,), dtype=torch.int32, device=dev)
    next_tok_out = torch.empty((B,), dtype=torch.int32, device=dev)
    ctrs_v = ctrs.clone()

    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
        -1,
        1,
        target_logits,
        spans,
        drafts,
        torch.tensor([B], dtype=torch.int32, device=dev),
        temps,
        temps,
        top_k,
        top_p,
        min_p,
        seeds,
        ctrs_v,
        q_stats,
        q_logits,
        accepted_out,
        next_tok_out,
        None,
        False,
        torch.from_numpy(verify_masks).to(dev),
        True,
        True,
        torch.from_numpy(verify_active).to(dev),
    )
    torch.cuda.synchronize(dev)

    acc_list = accepted_out.cpu().tolist()
    nxt_list = next_tok_out.cpu().tolist()
    for b in range(B):
        a = acc_list[b]
        assert 0 <= a <= K
        nxt = nxt_list[b]
        assert 0 <= nxt < VOCAB
        allowed = expected_allowed_per_row[b * (K + 1) + a]
        if allowed is not None:
            assert nxt in allowed, (
                f"req={b} acc={a}: corrected/bonus tok {nxt} outside Plan mask!"
            )


# ---------------------------------------------------------------------------
# 7. Slab q_logits_slot_ids + Pinned Draft Publish with Native Plan
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
def test_slab_q_logits_and_pinned_publish_with_plan() -> None:
    """Verify non-identity q_logits_slot_ids slab and pinned publish with Plan."""
    dev = torch.device("cuda:0")
    tp = 4
    W = VOCAB // tp
    B = 4
    slab_cap = 12
    torch.manual_seed(5555)

    base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.4
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    gpu_json = _upload_plan(plan_json, dev)
    gpu_simple = _upload_plan(plan_simple, dev)

    req_meta: list[tuple[Plan | None, int, int]] = [
        (plan_json, 0, 0),
        (plan_simple, 0, 0),
        (None, 0, 0),
        (plan_simple, 2, 0),
    ]
    cr_t = torch.tensor(
        [
            _pack_request_row(gpu_json, 0, 0),
            _pack_request_row(gpu_simple, 0, 0),
            _pack_request_row(None, 0, 0),
            _pack_request_row(gpu_simple, 2, 0),
        ],
        dtype=torch.int64,
        device=dev,
    )

    slot_ids = torch.tensor([7, 2, 9, 0], dtype=torch.int32, device=dev)
    temps = torch.full((B,), 0.75, dtype=torch.float32, device=dev)
    seeds = torch.arange(300, 300 + B, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    apos = torch.full((B,), 20, dtype=torch.int32, device=dev)
    q_ws = torch.zeros(
        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
        dtype=torch.uint8,
        device=dev,
    )
    q_stats = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
    q_logits_slab = torch.full(
        (slab_cap, STEPS, W), 42.0, dtype=torch.float32, device=dev
    )
    drafts = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    pinned_out = torch.zeros((B, STEPS), dtype=torch.int32, pin_memory=True)
    pinned_seq = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
    step_seq_dev = torch.tensor([98765], dtype=torch.int64, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, True))
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        drafts,
        temperatures=temps,
        draft_temperatures=temps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=apos,
        q_stats_out=q_stats,
        q_logits_out=q_logits_slab,
        q_workspace=q_ws,
        q_logits_slot_ids=slot_ids,
        pinned_draft_out=pinned_out,
        pinned_draft_ready_seq=pinned_seq,
        draft_step_seq_dev=step_seq_dev,
        constraint_requests=cr_t,
    )
    torch.cuda.synchronize(dev)

    assert int(pinned_seq.item()) == 98765
    np.testing.assert_array_equal(pinned_out.numpy(), drafts.cpu().numpy())

    # Unused slab slots must remain untouched (sentinel 42.0)
    used_slots = set(slot_ids.cpu().tolist())
    for s in range(slab_cap):
        if s not in used_slots:
            assert torch.all(q_logits_slab[s] == 42.0)

    # Used slab slots must have exact Plan support at every step!
    drafts_np = drafts.cpu().numpy()
    for b, (plan, init_st, init_stk) in enumerate(req_meta):
        slot = int(slot_ids[b].item())
        st, stk = init_st, init_stk
        for step in range(STEPS):
            ql_row = q_logits_slab[slot, step].cpu().numpy()
            allowed = (
                _allowed_set_from_plan(plan, st, stk, W) if plan is not None else None
            )
            chosen = int(drafts_np[b, step])
            if allowed is not None:
                assert chosen in allowed
                assert set(np.flatnonzero(np.isfinite(ql_row)).tolist()) == allowed
            else:
                assert np.all(np.isfinite(ql_row))
            if plan is not None and st >= 0:
                st, stk = plan.step(st, stk, chosen)
                stk &= (1 << 64) - 1


# ---------------------------------------------------------------------------
# 8. Latency Benchmark (CUDA Graph: None vs Bound-Inactive vs Active Plan)
# ---------------------------------------------------------------------------


def _bench_markov_cg(
    plan_h: int,
    base: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    anchors: torch.Tensor,
    out: torch.Tensor,
    *,
    rc: torch.Tensor,
    temps: torch.Tensor | None,
    seeds: torch.Tensor | None,
    ctrs: torch.Tensor | None,
    apos: torch.Tensor | None,
    qs: torch.Tensor | None,
    ql: torch.Tensor | None,
    qws: torch.Tensor | None,
    cr: torch.Tensor | None,
    warmup: int,
    iters: int,
    dev: torch.device,
) -> float:
    for _ in range(warmup):
        _call_markov_op(
            plan_h,
            -1,
            base,
            w1,
            w2,
            anchors,
            out,
            device_req_count=rc,
            temperatures=temps,
            draft_temperatures=temps,
            rng_seed=seeds,
            rng_counter=ctrs,
            anchor_positions=apos,
            q_stats_out=qs,
            q_logits_out=ql,
            q_workspace=qws,
            active_steps=4,
            constraint_requests=cr,
        )
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            _call_markov_op(
                plan_h,
                -1,
                base,
                w1,
                w2,
                anchors,
                out,
                device_req_count=rc,
                temperatures=temps,
                draft_temperatures=temps,
                rng_seed=seeds,
                rng_counter=ctrs,
                anchor_positions=apos,
                q_stats_out=qs,
                q_logits_out=ql,
                q_workspace=qws,
                active_steps=4,
                constraint_requests=cr,
            )
    torch.cuda.synchronize(dev)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    g.replay()
    ev1.record()
    torch.cuda.synchronize(dev)
    return ev0.elapsed_time(ev1) * 1000.0 / iters


@pytest.mark.slow
@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("tp", [8, 4, 1])
@pytest.mark.parametrize("stochastic", [False, True])
def test_sm90_latency_zero_overhead_and_active_plan(tp: int, stochastic: bool) -> None:
    """Measure CUDA-Graph latency: None vs bound-inactive vs active Plan."""
    dev = torch.device("cuda:0")
    W = VOCAB // tp
    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, stochastic))
    plan_json = _build_recursive_json_plan()
    gpu_json = _upload_plan(plan_json, dev)

    iters = 200
    warmup = 30
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05

    for B in (1, 8, 64):
        base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.4
        anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)
        rc = torch.tensor([B], dtype=torch.int32, device=dev)
        out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
        temps = (
            torch.full((B,), 0.7, dtype=torch.float32, device=dev)
            if stochastic
            else None
        )
        seeds = (
            torch.arange(1, 1 + B, dtype=torch.int64, device=dev)
            if stochastic
            else None
        )
        ctrs = torch.zeros((B,), dtype=torch.int64, device=dev) if stochastic else None
        apos = (
            torch.full((B,), 16, dtype=torch.int32, device=dev) if stochastic else None
        )
        qs = (
            torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
            if stochastic
            else None
        )
        ql = (
            torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
            if stochastic
            else None
        )
        qws = (
            torch.zeros(
                (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                dtype=torch.uint8,
                device=dev,
            )
            if stochastic
            else None
        )

        cr_zero = torch.zeros((B, REQ_STRIDE), dtype=torch.int64, device=dev)
        cr_active = torch.tensor(
            [_pack_request_row(gpu_json, 0, 0) for _ in range(B)],
            dtype=torch.int64,
            device=dev,
        )

        common = dict(
            rc=rc,
            temps=temps,
            seeds=seeds,
            ctrs=ctrs,
            apos=apos,
            qs=qs,
            ql=ql,
            qws=qws,
            warmup=warmup,
            iters=iters,
            dev=dev,
        )
        t_none = _bench_markov_cg(plan_h, base, w1, w2, anchors, out, cr=None, **common)
        t_zero = _bench_markov_cg(
            plan_h, base, w1, w2, anchors, out, cr=cr_zero, **common
        )
        t_active = _bench_markov_cg(
            plan_h, base, w1, w2, anchors, out, cr=cr_active, **common
        )
        print(
            f"\n[Markov Plan TP={tp} stoch={int(stochastic)} B={B:2d} K=4] "
            f"none={t_none:.2f} us | bound_inactive={t_zero:.2f} us "
            f"({t_zero - t_none:+.2f} us) | active_plan={t_active:.2f} us "
            f"({t_active - t_none:+.2f} us)"
        )


# ---------------------------------------------------------------------------
# 9. Hardened Invariants: Ban Hard Mask, Disallowed Invalidation, All-Masked Q,
#    Forced-vs-Plan Conflict, Device Singletons, High-Degree Warp Search,
#    TP=4 K=2/3 Multi-Chunk (>128 Dedup Cache), and TP=8 Cross-Rank Parity
# ---------------------------------------------------------------------------


def _build_singleton_chain_plan() -> Plan:
    """Plan with 3 singleton steps -> multi-token choice -> singleton EOS -> -1."""
    m0 = _make_mask_row([91])  # singleton '['
    m1 = _make_mask_row([200])  # singleton
    m2 = _make_mask_row([300])  # singleton
    m3 = _make_mask_row([400, 500, 34000, 67000, 101000])  # multi-token
    m4 = _make_mask_row([1])  # singleton EOS
    masks = np.stack([m0, m1, m2, m3, m4], axis=0)
    mask_ids = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    offsets = np.array([0, 0, 0, 0, 0, 1], dtype=np.int32)
    tokens = np.array([1], dtype=np.int32)
    targets = np.array([-1], dtype=np.int32)
    defaults = np.array([1, 2, 3, 4, -1], dtype=np.int32)
    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=offsets,
        tokens=tokens,
        targets=targets,
        defaults=defaults,
        effects=None,
        contexts=None,
        initial=0,
    )


def _build_self_loop_singleton_plan(allowed_tok: int = 777) -> Plan:
    """Plan whose state 0 allows only `allowed_tok` with self-loop default=0."""
    m0 = _make_mask_row([allowed_tok])
    return Plan(
        masks=m0[None, :],
        mask_ids=np.array([0], dtype=np.int32),
        offsets=np.array([0, 0], dtype=np.int32),
        tokens=np.zeros((0,), dtype=np.int32),
        targets=np.zeros((0,), dtype=np.int32),
        defaults=np.array([0], dtype=np.int32),
        effects=None,
        contexts=None,
        initial=0,
    )


def _build_high_degree_plan(deg: int = 512) -> Plan:
    """Plan with a high-degree CSR state to exercise warp 32-ary & binary search."""
    edge_tokens = [100 + i * 7 for i in range(deg)]
    m0 = _make_mask_row(edge_tokens)
    m1 = _make_mask_row([11, 22, 33])
    m2 = _make_mask_row([44, 55, 66])
    masks = np.stack([m0, m1, m2], axis=0)
    mask_ids = np.array([0, 1, 2], dtype=np.int32)
    offsets = np.array([0, deg, deg, deg], dtype=np.int32)
    tokens = np.array(edge_tokens, dtype=np.int32)
    targets = np.array([1 if (i % 2 == 0) else 2 for i in range(deg)], dtype=np.int32)
    defaults = np.array([-1, 1, 2], dtype=np.int32)
    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=offsets,
        tokens=tokens,
        targets=targets,
        defaults=defaults,
        effects=None,
        contexts=None,
        initial=0,
    )


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("stochastic", [False, True])
def test_ban_hard_mask_invalidation_and_all_masked_q(stochastic: bool) -> None:
    """Verify ban hard mask, disallowed invalidation, and all-masked Q consistency."""
    dev = torch.device("cuda:0")
    B = 5
    torch.manual_seed(20261216 + int(stochastic))

    base = torch.randn((B, STEPS, VOCAB), dtype=torch.float32, device=dev) * 0.2
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.tensor([300, 1, 400, 500, 600], dtype=torch.int32, device=dev)

    plan_simple = _build_simple_no_stack_plan()
    plan_loop = _build_self_loop_singleton_plan(777)
    gpu_simple = _upload_plan(plan_simple, dev)
    gpu_loop = _upload_plan(plan_loop, dev)

    # Req 0: forced_draft_tokens[0, 0] = 10 is dynamically banned -> MUST reject forced,
    #        sample another allowed token in plan_simple m0 ({32330, 64650, 96970}).
    base[0, 0, 32330] = 25.0
    # Req 1: plan_loop ({777}, defaults[0]=0) + ban [777, 1, 0, 2]:
    #        step 0 all-masked; anchor=1, 0, 2 are ALL banned -> fallback MUST pick 3!
    #        Because 3 is outside {777}, Plan MUST be invalidated despite defaults[0]=0!
    #        Step 1 must be unmasked -> picks 12345.
    base[1, 1, 12345] = 25.0
    # Req 2: plan_loop ({777}, defaults[0]=0) + constraint_forced enabled + ban [777]:
    #        singleton hint 777 is dynamically banned -> MUST reject hint -> all-masked
    #        fallback picks anchor=400 -> invalidates Plan -> step 1 picks 23456.
    base[2, 1, 23456] = 25.0
    # Req 3: unconstrained, ALL base_logits on step 0 are -inf -> triggers all-masked
    #        fallback to anchor=500 with exact Dirac-delta q_stats & q_logits!
    base[3, 0, :] = float("-inf")
    base[3, 1, 34567] = 25.0
    # Req 4: plan_simple + forced_draft_tokens[4, 0] = 9999 (NOT in m0!) -> forced vs
    #        plan conflict: MUST reject 9999 and sample valid token 64650 from m0!
    base[4, 0, 64650] = 25.0

    dyn_ban = torch.full((B, 4), -1, dtype=torch.int32, device=dev)
    dyn_ban[0, 0] = 10
    dyn_ban[1] = torch.tensor([777, 1, 0, 2], dtype=torch.int32, device=dev)
    dyn_ban[2, 0] = 777

    forced = torch.full((B, STEPS), -1, dtype=torch.int32, device=dev)
    forced[0, 0] = 10  # banned!
    forced[4, 0] = 9999  # conflicts with plan_simple m0!

    cr_t = torch.tensor(
        [
            _pack_request_row(gpu_simple, 0, 0),
            _pack_request_row(gpu_loop, 0, 0),
            _pack_request_row(gpu_loop, 0, 0),
            _pack_request_row(None, 0, 0),
            _pack_request_row(gpu_simple, 0, 0),
        ],
        dtype=torch.int64,
        device=dev,
    )
    cf_t = torch.tensor(
        [
            0,
            0,
            _pack_forced_ptr(gpu_loop, enabled=True),
            0,
            0,
        ],
        dtype=torch.int64,
        device=dev,
    )

    temps = (
        torch.tensor([0.7, 0.7, 0.7, 0.7, 0.0], dtype=torch.float32, device=dev)
        if stochastic
        else None
    )
    seeds = (
        torch.arange(70, 70 + B, dtype=torch.int64, device=dev) if stochastic else None
    )
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev) if stochastic else None
    apos = torch.full((B,), 4, dtype=torch.int32, device=dev) if stochastic else None
    q_ws = (
        torch.zeros(
            (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
            dtype=torch.uint8,
            device=dev,
        )
        if stochastic
        else None
    )
    q_stats = (
        torch.full((B, STEPS, 3), -999.0, dtype=torch.float32, device=dev)
        if stochastic
        else None
    )
    q_logits = (
        torch.full((B, STEPS, VOCAB), -999.0, dtype=torch.float32, device=dev)
        if stochastic
        else None
    )
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(1, stochastic))
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        out,
        temperatures=temps,
        draft_temperatures=temps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=apos,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        q_workspace=q_ws,
        dynamic_banned_tokens=dyn_ban,
        forced_draft_tokens=forced,
        constraint_requests=cr_t,
        constraint_forced=cf_t,
    )
    torch.cuda.synchronize(dev)
    got = out.cpu().numpy()

    assert int(got[0, 0]) in {32330, 64650, 96970}
    assert int(got[1, 0]) == 3  # anchor=1 and 0, 2 banned -> picks 3
    assert int(got[2, 0]) == 400  # banned singleton -> fallback to anchor=400
    assert int(got[3, 0]) == 500  # all -inf logits -> fallback to anchor=500
    assert int(got[4, 0]) == 64650  # conflicting forced=9999 rejected, Plan mask kept!

    if not stochastic:
        ref, _ = _ref_markov_greedy_with_plans(
            base,
            w1,
            w2,
            anchors,
            [
                (plan_simple, 0, 0),
                (plan_loop, 0, 0),
                (plan_loop, 0, 0),
                (None, 0, 0),
                (plan_simple, 0, 0),
            ],
            dynamic_banned=dyn_ban.cpu().numpy(),
            forced_draft=forced.cpu().numpy(),
            constraint_forced_enabled=[False, False, True, False, False],
        )
        np.testing.assert_array_equal(got, ref)
        assert int(got[1, 1]) == 12345  # Plan invalidated after step 0 fallback!
        assert int(got[2, 1]) == 23456  # Plan invalidated after step 0 fallback!
        assert int(got[3, 1]) == 34567
    else:
        assert q_stats is not None and q_logits is not None
        # Req 1, 2, 3 step 0 MUST all have exact Dirac-delta Q consistent with fallback!
        for b_idx, expected_tok in ((1, 3), (2, 400), (3, 500)):
            assert q_stats[b_idx, 0].cpu().tolist() == [0.0, 1.0, 0.0]
            ql_row = q_logits[b_idx, 0].cpu().numpy()
            assert ql_row[expected_tok] == 0.0
            assert np.flatnonzero(np.isfinite(ql_row)).tolist() == [expected_tok]
        # Req 1, 2 step 1 MUST be unmasked (only dynamic bans are -inf)!
        for b_idx in (1, 2):
            ql1 = q_logits[b_idx, 1].cpu().numpy()
            banned_b = {int(x) for x in dyn_ban[b_idx].cpu().tolist() if int(x) >= 0}
            assert set(np.flatnonzero(np.isneginf(ql1)).tolist()) == banned_b
        # Req 0 step 0: banned forced=10 rejected -> finite support {32330,64650,96970}
        ql0 = q_logits[0, 0].cpu().numpy()
        assert set(np.flatnonzero(np.isfinite(ql0)).tolist()) == {32330, 64650, 96970}


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("stochastic", [False, True])
def test_device_singletons_all_forced_and_mixed_conflict(stochastic: bool) -> None:
    """Verify constraint_forced device singletons (whole-step fast path + mixed)."""
    dev = torch.device("cuda:0")
    B = 4
    torch.manual_seed(8181 + int(stochastic))

    base = torch.randn((B, STEPS, VOCAB), dtype=torch.float32, device=dev) * 0.3
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.tensor([11, 22, 33, 44], dtype=torch.int32, device=dev)

    plan_chain = _build_singleton_chain_plan()
    gpu_chain = _upload_plan(plan_chain, dev)

    # All 4 reqs use plan_chain with constraint_forced enabled:
    # steps 0, 1, 2 are ALL-FORCED via device singletons (91, 200, 300),
    # step 3 samples from {400, 500, 34000, 67000, 101000},
    # step 4 is ALL-FORCED EOS=1 via device singleton!
    # Also inject a conflicting forced_draft_tokens on step 1 for req 2 -> must be
    # rejected and fall back to the valid device singleton 200!
    forced_conflict = torch.full((B, STEPS), -1, dtype=torch.int32, device=dev)
    forced_conflict[2, 1] = 8888  # not allowed in m1={200}!

    cr_t = torch.tensor(
        [_pack_request_row(gpu_chain, 0, 0) for _ in range(B)],
        dtype=torch.int64,
        device=dev,
    )
    cf_t = torch.tensor(
        [_pack_forced_ptr(gpu_chain, enabled=True) for _ in range(B)],
        dtype=torch.int64,
        device=dev,
    )

    temps = (
        torch.full((B,), 0.7, dtype=torch.float32, device=dev) if stochastic else None
    )
    seeds = (
        torch.arange(1, 1 + B, dtype=torch.int64, device=dev) if stochastic else None
    )
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev) if stochastic else None
    apos = torch.full((B,), 16, dtype=torch.int32, device=dev) if stochastic else None
    q_ws = (
        torch.zeros(
            (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
            dtype=torch.uint8,
            device=dev,
        )
        if stochastic
        else None
    )
    q_stats = (
        torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
        if stochastic
        else None
    )
    q_logits = (
        torch.empty((B, STEPS, VOCAB), dtype=torch.float32, device=dev)
        if stochastic
        else None
    )
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)

    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(1, stochastic))
    if stochastic:
        backing = torch.empty(q_logits.numel() + 1, dtype=torch.float32, device=dev)
        with pytest.raises(RuntimeError, match="q_logits_out must be 16-byte aligned"):
            _call_markov_op(
                plan_h,
                -1,
                base,
                w1,
                w2,
                anchors,
                out,
                temperatures=temps,
                draft_temperatures=temps,
                rng_seed=seeds,
                rng_counter=ctrs,
                anchor_positions=apos,
                q_stats_out=q_stats,
                q_logits_out=backing[1:].view_as(q_logits),
                q_workspace=q_ws,
            )
    _call_markov_op(
        plan_h,
        -1,
        base,
        w1,
        w2,
        anchors,
        out,
        temperatures=temps,
        draft_temperatures=temps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=apos,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        q_workspace=q_ws,
        forced_draft_tokens=forced_conflict,
        constraint_requests=cr_t,
        constraint_forced=cf_t,
    )
    torch.cuda.synchronize(dev)
    got = out.cpu().numpy()

    for b in range(B):
        assert got[b, 0] == 91
        assert got[b, 1] == 200
        assert got[b, 2] == 300
        assert int(got[b, 3]) in {400, 500, 34000, 67000, 101000}
        assert got[b, 4] == 1

    if not stochastic:
        ref, _ = _ref_markov_greedy_with_plans(
            base,
            w1,
            w2,
            anchors,
            [(plan_chain, 0, 0) for _ in range(B)],
            forced_draft=forced_conflict.cpu().numpy(),
            constraint_forced_enabled=[True] * B,
        )
        np.testing.assert_array_equal(got, ref)
    else:
        assert q_stats is not None and q_logits is not None
        for b in range(B):
            for s, tok in ((0, 91), (1, 200), (2, 300), (4, 1)):
                assert q_stats[b, s].cpu().tolist() == [0.0, 1.0, 0.0]
                ql_s = q_logits[b, s].cpu().numpy()
                assert ql_s[tok] == 0.0
                assert np.flatnonzero(np.isfinite(ql_s)).tolist() == [tok]
            ql3 = q_logits[b, 3].cpu().numpy()
            assert set(np.flatnonzero(np.isfinite(ql3)).tolist()) == {
                400,
                500,
                34000,
                67000,
                101000,
            }


@pytest.mark.skipif(not CUDA_OK, reason="CUDA + native markov_draft_step required")
@pytest.mark.parametrize("B", [8, 80])
def test_high_degree_warp_and_thread_search_parity(B: int) -> None:
    """Exercise 512-edge CSR lookup via warp 32-ary search (B<=16) and thread search."""
    dev = torch.device("cuda:0")
    W = VOCAB // 4
    torch.manual_seed(6000 + B)
    base = torch.randn((B, STEPS, W), dtype=torch.float32, device=dev) * 0.3
    w1 = torch.randn((VOCAB, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((W, RANK), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, W, (B,), dtype=torch.int32, device=dev)

    plan_hi = _build_high_degree_plan(512)
    gpu_hi = _upload_plan(plan_hi, dev)
    cr_t = torch.tensor(
        [_pack_request_row(gpu_hi, 0, 0) for _ in range(B)],
        dtype=torch.int64,
        device=dev,
    )
    out = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
    plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(4, False))
    _call_markov_op(plan_h, -1, base, w1, w2, anchors, out, constraint_requests=cr_t)
    torch.cuda.synchronize(dev)

    ref, _ = _ref_markov_greedy_with_plans(
        base, w1, w2, anchors, [(plan_hi, 0, 0) for _ in range(B)]
    )
    np.testing.assert_array_equal(out.cpu().numpy(), ref)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 4),
    reason="4 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("active_steps", [2, 3])
@pytest.mark.parametrize("stochastic", [False, True])
def test_tp4_k2_k3_multichunk_and_dedup_cache(
    active_steps: int, stochastic: bool
) -> None:
    """Real 4-GPU HX TP=4 K=2/3 multi-chunk (B=160 > 128 dedup cache) parity + Q."""
    tp = 4
    B = 160
    W = VOCAB // tp
    torch.manual_seed(7000 + active_steps * 13 + int(stochastic))

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.35
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    anchors_cpu = torch.randint(0, VOCAB, (B,), dtype=torch.int32)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    plan_chain = _build_singleton_chain_plan()
    plan_loop = _build_self_loop_singleton_plan(777)

    req_meta: list[tuple[Plan | None, int, int]] = []
    cf_enabled: list[bool] = []
    dyn_ban_cpu = torch.full((B, 4), -1, dtype=torch.int32)
    forced_cpu = torch.full((B, STEPS), -1, dtype=torch.int32)

    for b in range(B):
        mod = b % 5
        if mod == 0:
            req_meta.append((plan_json, 0, 0))
            cf_enabled.append(True)
        elif mod == 1:
            req_meta.append((plan_simple, 0, 0))
            cf_enabled.append(False)
        elif mod == 2:
            req_meta.append((plan_chain, 0, 0))
            cf_enabled.append(True)
            if b % 10 == 2:
                forced_cpu[b, 0] = 5555  # conflicts with m0={91}
        elif mod == 3:
            req_meta.append((plan_loop, 0, 0))
            cf_enabled.append(True)
            dyn_ban_cpu[b, 0] = 777  # bans singleton -> all-masked + invalidate!
            if b == 3:
                # Also ban anchor on req 3 to test cross-rank unbanned fallback!
                dyn_ban_cpu[b, 1] = int(anchors_cpu[b].item())
        else:
            req_meta.append((None, 0, 0))
            cf_enabled.append(False)

    # Mix greedy (T=0) and random (T>0) inside stochastic mode!
    temps_cpu = torch.tensor(
        [0.0 if (b % 4 == 0) else 0.75 for b in range(B)] if stochastic else [0.0] * B,
        dtype=torch.float32,
    )
    seeds_cpu = torch.arange(1000, 1000 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 16, dtype=torch.int32)

    hx_handles = _create_hx_group(tp, B * 16)
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        keepalive: list[Any] = []

        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, stochastic))
                gp_map = {
                    plan_json: _upload_plan(plan_json, dev),
                    plan_simple: _upload_plan(plan_simple, dev),
                    plan_chain: _upload_plan(plan_chain, dev),
                    plan_loop: _upload_plan(plan_loop, dev),
                }
                cr_dev = torch.tensor(
                    [
                        _pack_request_row(gp_map[p] if p is not None else None, st, stk)
                        for p, st, stk in req_meta
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                cf_dev = torch.tensor(
                    [
                        _pack_forced_ptr(
                            gp_map[p] if p is not None else None, enabled=en
                        )
                        for (p, _, _), en in zip(req_meta, cf_enabled)
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = (
                    torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                ql_r = (
                    torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                qws_r = (
                    torch.zeros(
                        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                        dtype=torch.uint8,
                        device=dev,
                    )
                    if stochastic
                    else None
                )
                keepalive.extend(
                    [
                        gp_map,
                        cr_dev,
                        cf_dev,
                        base_r,
                        w1_r,
                        w2_r,
                        anc_r,
                        rc_r,
                        out_r,
                        qs_r,
                        ql_r,
                        qws_r,
                    ]
                )
                _call_markov_op(
                    plan_h,
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev) if stochastic else None,
                    draft_temperatures=temps_cpu.to(dev) if stochastic else None,
                    rng_seed=seeds_cpu.to(dev) if stochastic else None,
                    rng_counter=ctrs_cpu.to(dev) if stochastic else None,
                    anchor_positions=apos_cpu.to(dev) if stochastic else None,
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    active_steps=active_steps,
                    dynamic_banned_tokens=dyn_ban_cpu.to(dev),
                    forced_draft_tokens=forced_cpu.to(dev),
                    constraint_requests=cr_dev,
                    constraint_forced=cf_dev,
                )
                draft_outs.append(out_r)
                if stochastic:
                    assert qs_r is not None and ql_r is not None
                    q_stats_outs.append(qs_r)
                    q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        d0 = draft_outs[0].cpu().numpy()
        for r in range(1, tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy(), d0)

        if not stochastic:
            ref, _ = _ref_markov_greedy_with_plans(
                base_cpu.cuda(0),
                w1_cpu.cuda(0),
                w2_cpu.cuda(0),
                anchors_cpu.cuda(0),
                req_meta,
                active_steps=active_steps,
                dynamic_banned=dyn_ban_cpu.numpy(),
                forced_draft=forced_cpu.numpy(),
                constraint_forced_enabled=cf_enabled,
            )
            np.testing.assert_array_equal(d0, ref)
        else:
            ql_full = torch.cat([t.cpu() for t in q_logits_outs], dim=2)
            qs_ranks = [t.cpu().numpy() for t in q_stats_outs]
            # Spot-check every category across first 20 + last 15 (chunk 2, B>128).
            check_reqs = list(range(20)) + list(range(145, 160))
            for b in check_reqs:
                plan, st, stk = req_meta[b]
                temp = float(temps_cpu[b].item())
                banned_set = {int(x) for x in dyn_ban_cpu[b].tolist() if int(x) >= 0}
                for step in range(active_steps):
                    chosen = int(d0[b, step])
                    assert chosen not in banned_set
                    if temp > 0.0:
                        ql_row = ql_full[b, step].numpy()
                        finite_m = [
                            float(qs_ranks[r][b, step, 0])
                            for r in range(tp)
                            if float(qs_ranks[r][b, step, 1]) > 0.0
                        ]
                        assert len(finite_m) >= 1, f"req={b} step={step}: zero Q mass!"
                        gmax = max(finite_m)
                        gsum = sum(
                            float(qs_ranks[r][b, step, 1])
                            * math.exp(float(qs_ranks[r][b, step, 0]) - gmax)
                            for r in range(tp)
                            if float(qs_ranks[r][b, step, 1]) > 0.0
                        )
                        gsel = max(float(qs_ranks[r][b, step, 2]) for r in range(tp))
                        gpu_lse = gmax + math.log(gsum)

                        # Check Dirac delta vs normal LSE
                        is_dirac = (
                            np.flatnonzero(np.isfinite(ql_row)).tolist() == [chosen]
                            and ql_row[chosen] == 0.0
                        )
                        if is_dirac:
                            assert abs(gpu_lse - 0.0) < 1e-5
                            assert abs(gsel - 0.0) < 1e-5
                        else:
                            scaled = ql_row / temp
                            ref_max = float(np.max(scaled))
                            ref_lse = ref_max + math.log(
                                float(
                                    np.sum(
                                        np.exp(scaled[np.isfinite(scaled)] - ref_max)
                                    )
                                )
                            )
                            assert abs(gpu_lse - ref_lse) < 1e-2
                            assert abs(gsel - float(scaled[chosen])) < 1e-3
                    if plan is not None and st >= 0:
                        if not _plan_allows_token(plan, st, stk, chosen):
                            st = -1
                        else:
                            st, stk = plan.step(st, stk, chosen)
                            stk &= (1 << 64) - 1
    finally:
        _close_hx_group(hx_handles)


@pytest.mark.tp8
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 8),
    reason="8 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("stochastic", [False, True])
def test_cross_rank_tp8_plan_parity_and_q_consistency(stochastic: bool) -> None:
    """Real 8-GPU NVLink HX TP=8 parity with Plans, singletons, bans, and fallback Q."""
    tp = 8
    B = 8
    W = VOCAB // tp
    torch.manual_seed(8800 + int(stochastic))

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.4
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.05
    anchors_cpu = torch.randint(0, VOCAB, (B,), dtype=torch.int32)

    plan_json = _build_recursive_json_plan()
    plan_simple = _build_simple_no_stack_plan()
    plan_chain = _build_singleton_chain_plan()
    plan_loop = _build_self_loop_singleton_plan(777)

    req_meta: list[tuple[Plan | None, int, int]] = [
        (plan_json, 0, 0),
        (plan_simple, 0, 0),
        (plan_chain, 0, 0),
        (plan_loop, 0, 0),
        (plan_json, 1, 2),
        (plan_simple, 2, 0),
        (None, 0, 0),
        (plan_chain, 0, 0),
    ]
    cf_enabled = [True, False, True, True, True, True, False, True]
    dyn_ban_cpu = torch.full((B, 4), -1, dtype=torch.int32)
    dyn_ban_cpu[3, 0] = 777  # all-masked + invalidate!
    dyn_ban_cpu[3, 1] = int(anchors_cpu[3].item())  # force unbanned fallback to 0..4!
    forced_cpu = torch.full((B, STEPS), -1, dtype=torch.int32)
    forced_cpu[2, 0] = 12345  # conflicts with m0={91} -> rejected -> singleton 91!

    temps_cpu = torch.tensor(
        [0.7, 0.0, 0.8, 0.7, 0.6, 0.7, 0.9, 0.7] if stochastic else [0.0] * B,
        dtype=torch.float32,
    )
    seeds_cpu = torch.arange(800, 800 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 24, dtype=torch.int32)

    hx_handles = _create_hx_group(tp, B * 16)
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        keepalive: list[Any] = []

        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, stochastic))
                gp_map = {
                    plan_json: _upload_plan(plan_json, dev),
                    plan_simple: _upload_plan(plan_simple, dev),
                    plan_chain: _upload_plan(plan_chain, dev),
                    plan_loop: _upload_plan(plan_loop, dev),
                }
                cr_dev = torch.tensor(
                    [
                        _pack_request_row(gp_map[p] if p is not None else None, st, stk)
                        for p, st, stk in req_meta
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                cf_dev = torch.tensor(
                    [
                        _pack_forced_ptr(
                            gp_map[p] if p is not None else None, enabled=en
                        )
                        for (p, _, _), en in zip(req_meta, cf_enabled)
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = (
                    torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                ql_r = (
                    torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
                    if stochastic
                    else None
                )
                qws_r = (
                    torch.zeros(
                        (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                        dtype=torch.uint8,
                        device=dev,
                    )
                    if stochastic
                    else None
                )
                keepalive.extend(
                    [
                        gp_map,
                        cr_dev,
                        cf_dev,
                        base_r,
                        w1_r,
                        w2_r,
                        anc_r,
                        rc_r,
                        out_r,
                        qs_r,
                        ql_r,
                        qws_r,
                    ]
                )
                _call_markov_op(
                    plan_h,
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev) if stochastic else None,
                    draft_temperatures=temps_cpu.to(dev) if stochastic else None,
                    rng_seed=seeds_cpu.to(dev) if stochastic else None,
                    rng_counter=ctrs_cpu.to(dev) if stochastic else None,
                    anchor_positions=apos_cpu.to(dev) if stochastic else None,
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    dynamic_banned_tokens=dyn_ban_cpu.to(dev),
                    forced_draft_tokens=forced_cpu.to(dev),
                    constraint_requests=cr_dev,
                    constraint_forced=cf_dev,
                )
                draft_outs.append(out_r)
                if stochastic:
                    assert qs_r is not None and ql_r is not None
                    q_stats_outs.append(qs_r)
                    q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        d0 = draft_outs[0].cpu().numpy()
        for r in range(1, tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy(), d0)

        if not stochastic:
            ref, _ = _ref_markov_greedy_with_plans(
                base_cpu.cuda(0),
                w1_cpu.cuda(0),
                w2_cpu.cuda(0),
                anchors_cpu.cuda(0),
                req_meta,
                dynamic_banned=dyn_ban_cpu.numpy(),
                forced_draft=forced_cpu.numpy(),
                constraint_forced_enabled=cf_enabled,
            )
            np.testing.assert_array_equal(d0, ref)
        else:
            ql_full = torch.cat([t.cpu() for t in q_logits_outs], dim=2)
            qs_ranks = [t.cpu().numpy() for t in q_stats_outs]
            for b in range(B):
                temp = float(temps_cpu[b].item())
                banned_set = {int(x) for x in dyn_ban_cpu[b].tolist() if int(x) >= 0}
                for step in range(STEPS):
                    chosen = int(d0[b, step])
                    assert chosen not in banned_set
                    if temp > 0.0:
                        ql_row = ql_full[b, step].numpy()
                        finite_m = [
                            float(qs_ranks[r][b, step, 0])
                            for r in range(tp)
                            if float(qs_ranks[r][b, step, 1]) > 0.0
                        ]
                        assert len(finite_m) >= 1
                        gmax = max(finite_m)
                        gsum = sum(
                            float(qs_ranks[r][b, step, 1])
                            * math.exp(float(qs_ranks[r][b, step, 0]) - gmax)
                            for r in range(tp)
                            if float(qs_ranks[r][b, step, 1]) > 0.0
                        )
                        gsel = max(float(qs_ranks[r][b, step, 2]) for r in range(tp))
                        gpu_lse = gmax + math.log(gsum)
                        if (
                            np.flatnonzero(np.isfinite(ql_row)).tolist() == [chosen]
                            and ql_row[chosen] == 0.0
                        ):
                            assert abs(gpu_lse) < 1e-5 and abs(gsel) < 1e-5
                        else:
                            scaled = ql_row / temp
                            ref_max = float(np.max(scaled))
                            ref_lse = ref_max + math.log(
                                float(
                                    np.sum(
                                        np.exp(scaled[np.isfinite(scaled)] - ref_max)
                                    )
                                )
                            )
                            assert abs(gpu_lse - ref_lse) < 1e-2
                            assert abs(gsel - float(scaled[chosen])) < 1e-3
    finally:
        _close_hx_group(hx_handles)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 4),
    reason="4 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("tp", [1, 4])
def test_branchless_lse_extreme_logits_and_nonfinite_parity(tp: int) -> None:
    """Verify exact Q and fallback behavior on -inf, +inf, -1e4 gap, and masked NaN."""
    B = 5
    K = 2
    W = VOCAB // tp
    torch.manual_seed(9100 + tp)

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.3
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.02
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.02
    anchors_cpu = torch.tensor([11, 22, 33, 44, 55], dtype=torch.int32)

    # Row 0: all -inf logits -> unbanned anchor fallback with Dirac-delta Q.
    base_cpu[0, :, :] = float("-inf")
    # Row 1: massive gap (-1e4) across allowed tokens -> exact underflow without NaN.
    base_cpu[1, :, :] = -1.0e4
    base_cpu[1, :, 17] = 1.25
    base_cpu[1, :, W + 19 if tp > 1 else 19] = 0.75
    # Row 2: single +inf logit dominates cleanly without inf-inf NaN.
    base_cpu[2, :, 2049] = float("inf")
    # Row 3: NaN on disallowed tokens, finite on allowed tokens (Plan masks NaN out).
    base_cpu[3, :, :] = float("nan")
    allowed_r3 = [5, 37, 1024, (W * (tp - 1)) + 13]
    for tok in allowed_r3:
        base_cpu[3, :, tok] = 0.5
    # Row 4: mixed finite + -inf across ranks.
    base_cpu[4, :, ::2] = float("-inf")

    mask_r3 = _make_mask_row(allowed_r3)
    plan_r3 = Plan(
        masks=np.stack([mask_r3], axis=0),
        mask_ids=np.array([0], dtype=np.int32),
        offsets=np.array([0, 0], dtype=np.int32),
        tokens=np.zeros((0,), dtype=np.int32),
        targets=np.zeros((0,), dtype=np.int32),
        defaults=np.array([0], dtype=np.int32),
        effects=None,
        contexts=None,
    )

    temps_cpu = torch.tensor([0.7, 0.8, 0.9, 0.6, 0.75], dtype=torch.float32)
    seeds_cpu = torch.arange(9200, 9200 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 7, dtype=torch.int32)
    dyn_ban_cpu = torch.full((B, 4), -1, dtype=torch.int32)
    dyn_ban_cpu[0, 0] = 11  # ban anchor of row 0 so fallback picks token 0

    hx_handles = _create_hx_group(tp, B * 16) if tp > 1 else [-1]
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        keepalive: list[Any] = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, True))
                gp_r3 = _upload_plan(plan_r3, dev)
                cr_dev = torch.tensor(
                    [
                        _pack_request_row(gp_r3 if i == 3 else None, 0, 0)
                        for i in range(B)
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                ql_r = torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
                qws_r = torch.zeros(
                    (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                    dtype=torch.uint8,
                    device=dev,
                )
                keepalive.extend(
                    [
                        gp_r3,
                        cr_dev,
                        base_r,
                        w1_r,
                        w2_r,
                        anc_r,
                        rc_r,
                        out_r,
                        qs_r,
                        ql_r,
                        qws_r,
                    ]
                )
                _call_markov_op(
                    plan_h,
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev),
                    draft_temperatures=temps_cpu.to(dev),
                    rng_seed=seeds_cpu.to(dev),
                    rng_counter=ctrs_cpu.to(dev),
                    anchor_positions=apos_cpu.to(dev),
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    active_steps=K,
                    dynamic_banned_tokens=dyn_ban_cpu.to(dev),
                    constraint_requests=cr_dev,
                )
                draft_outs.append(out_r)
                q_stats_outs.append(qs_r)
                q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        d0 = draft_outs[0].cpu().numpy()
        for r in range(1, tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy()[:, :K], d0[:, :K])

        ql_full = torch.cat([t.cpu() for t in q_logits_outs], dim=2).numpy()
        qs_ranks = [t.cpu().numpy() for t in q_stats_outs]

        for step in range(K):
            # Row 0: all -inf + banned anchor(11) -> fallback token 0 + Dirac Q.
            assert int(d0[0, step]) == 0
            assert np.flatnonzero(np.isfinite(ql_full[0, step])).tolist() == [0]
            assert ql_full[0, step, 0] == 0.0
            assert abs(float(qs_ranks[0][0, step, 0])) < 1e-5
            assert abs(float(qs_ranks[0][0, step, 1]) - 1.0) < 1e-5

            # Row 2: +inf dominates without NaN in q_stats.
            assert int(d0[2, step]) == 2049
            for r in range(tp):
                assert not np.any(np.isnan(qs_ranks[r][2, step]))

            # Row 3: NaN masked out cleanly; chosen in allowed_r3; no NaN in Q.
            assert int(d0[3, step]) in allowed_r3
            assert not np.any(np.isnan(ql_full[3, step]))
            for r in range(tp):
                assert not np.any(np.isnan(qs_ranks[r][3, step]))

            # Rows 1, 3, 4: exact LSE parity vs FP64 reference over q_logits.
            for b in (1, 3, 4):
                temp = float(temps_cpu[b].item())
                scaled = ql_full[b, step].astype(np.float64) / temp
                finite = scaled[np.isfinite(scaled)]
                ref_max = float(np.max(finite))
                ref_lse = ref_max + math.log(float(np.sum(np.exp(finite - ref_max))))

                finite_m = [
                    float(qs_ranks[r][b, step, 0])
                    for r in range(tp)
                    if float(qs_ranks[r][b, step, 1]) > 0.0
                ]
                assert len(finite_m) >= 1
                gmax = max(finite_m)
                # The extreme negative tail triggers a cross-rank raw-max shift.
                # Verify uses negative zero to distinguish these statistics from
                # unshifted Q logits and rescan in the same coordinate system.
                shift = 0.0
                if b == 1:
                    assert gmax == 0.0 and np.signbit(gmax)
                    shift = ref_max
                gsum = sum(
                    float(qs_ranks[r][b, step, 1])
                    * math.exp(float(qs_ranks[r][b, step, 0]) - gmax)
                    for r in range(tp)
                    if float(qs_ranks[r][b, step, 1]) > 0.0
                )
                gpu_lse = gmax + math.log(gsum) + shift
                chosen = int(d0[b, step])
                selected = [float(stats[b, step, 2]) for stats in qs_ranks]
                assert all(
                    score == -math.inf
                    for rank, score in enumerate(selected)
                    if rank != chosen // W
                )
                gsel = max(selected) + shift
                assert abs(gpu_lse - ref_lse) < 1e-2, (b, step, gpu_lse, ref_lse)
                assert abs(gsel - float(scaled[chosen])) < 1e-3
                assert abs(
                    math.exp(gsel - gpu_lse) - math.exp(scaled[chosen] - ref_lse)
                ) < 1e-3
    finally:
        if tp > 1:
            _close_hx_group(hx_handles)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 4),
    reason="4 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("tp", [1, 4])
def test_multitile_ban_and_mixed_chunk_tp1_tp4_parity(tp: int) -> None:
    """B=160 multi-chunk mixed plain/JSON/singleton/ban parity on TP1 & TP4."""
    B = 160
    K = 2
    W = VOCAB // tp
    torch.manual_seed(9300 + tp)

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.35
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.03
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.03
    anchors_cpu = torch.randint(0, VOCAB, (B,), dtype=torch.int32)

    plan_json = _build_recursive_json_plan()
    plan_chain = _build_singleton_chain_plan()

    req_meta: list[tuple[Plan | None, int, int]] = []
    cf_enabled: list[bool] = []
    temps_list: list[float] = []
    dyn_ban_cpu = torch.full((B, 4), -1, dtype=torch.int32)
    for b in range(B):
        kind = b % 4
        if kind == 0:
            req_meta.append((None, 0, 0))
            cf_enabled.append(False)
            # Ban tokens spanning distinct 16-token tiles within the same CTA.
            t0 = (b * 13) % W
            dyn_ban_cpu[b, 0] = t0
            dyn_ban_cpu[b, 1] = (t0 + 17) % W
            dyn_ban_cpu[b, 2] = (t0 + 35) % W
            dyn_ban_cpu[b, 3] = (t0 + 67) % W
            for slot in range(4):
                base_cpu[b, :, int(dyn_ban_cpu[b, slot].item())] = 50.0
        elif kind == 1:
            req_meta.append((plan_json, 0, 0))
            cf_enabled.append(True)
        elif kind == 2:
            req_meta.append((plan_chain, 0, 0))
            cf_enabled.append(True)
        else:
            req_meta.append((None, 0, 0))
            cf_enabled.append(False)
        temps_list.append(0.0 if (b % 5 == 0) else 0.75)

    temps_cpu = torch.tensor(temps_list, dtype=torch.float32)
    seeds_cpu = torch.arange(9400, 9400 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 16, dtype=torch.int32)

    hx_handles = _create_hx_group(tp, B * 16) if tp > 1 else [-1]
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        keepalive: list[Any] = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, True))
                gp_json = _upload_plan(plan_json, dev)
                gp_chain = _upload_plan(plan_chain, dev)
                gp_map = {plan_json: gp_json, plan_chain: gp_chain}
                cr_dev = torch.tensor(
                    [
                        _pack_request_row(gp_map[p] if p is not None else None, st, stk)
                        for p, st, stk in req_meta
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                cf_dev = torch.tensor(
                    [
                        _pack_forced_ptr(
                            gp_map[p] if p is not None else None, enabled=en
                        )
                        for (p, _, _), en in zip(req_meta, cf_enabled)
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                ql_r = torch.empty((B, STEPS, W), dtype=torch.float32, device=dev)
                qws_r = torch.zeros(
                    (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                    dtype=torch.uint8,
                    device=dev,
                )
                keepalive.extend(
                    [
                        gp_json,
                        gp_chain,
                        cr_dev,
                        cf_dev,
                        base_r,
                        w1_r,
                        w2_r,
                        anc_r,
                        rc_r,
                        out_r,
                        qs_r,
                        ql_r,
                        qws_r,
                    ]
                )
                _call_markov_op(
                    plan_h,
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev),
                    draft_temperatures=temps_cpu.to(dev),
                    rng_seed=seeds_cpu.to(dev),
                    rng_counter=ctrs_cpu.to(dev),
                    anchor_positions=apos_cpu.to(dev),
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    active_steps=K,
                    dynamic_banned_tokens=dyn_ban_cpu.to(dev),
                    constraint_requests=cr_dev,
                    constraint_forced=cf_dev,
                )
                draft_outs.append(out_r)
                q_stats_outs.append(qs_r)
                q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        d0 = draft_outs[0].cpu().numpy()
        for r in range(1, tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy()[:, :K], d0[:, :K])

        ql_full = torch.cat([t.cpu() for t in q_logits_outs], dim=2).numpy()
        qs_ranks = [t.cpu().numpy() for t in q_stats_outs]

        for b in range(B):
            plan, st, stk = req_meta[b]
            temp = float(temps_cpu[b].item())
            banned = {int(x) for x in dyn_ban_cpu[b].tolist() if int(x) >= 0}
            for step in range(K):
                chosen = int(d0[b, step])
                assert chosen not in banned, (b, step, chosen, banned)
                if plan is not None and st >= 0:
                    assert _plan_allows_token(plan, st, stk, chosen), (b, step, chosen)
                if temp > 0.0:
                    ql_row = ql_full[b, step]
                    finite_m = [
                        float(qs_ranks[r][b, step, 0])
                        for r in range(tp)
                        if float(qs_ranks[r][b, step, 1]) > 0.0
                    ]
                    assert len(finite_m) >= 1
                    gmax = max(finite_m)
                    gsum = sum(
                        float(qs_ranks[r][b, step, 1])
                        * math.exp(float(qs_ranks[r][b, step, 0]) - gmax)
                        for r in range(tp)
                        if float(qs_ranks[r][b, step, 1]) > 0.0
                    )
                    gpu_lse = gmax + math.log(gsum)
                    if (
                        np.flatnonzero(np.isfinite(ql_row)).tolist() == [chosen]
                        and ql_row[chosen] == 0.0
                    ):
                        assert abs(gpu_lse) < 1e-5
                    else:
                        scaled = ql_row.astype(np.float64) / temp
                        fin = scaled[np.isfinite(scaled)]
                        rmax = float(np.max(fin))
                        rlse = rmax + math.log(float(np.sum(np.exp(fin - rmax))))
                        assert abs(gpu_lse - rlse) < 1e-2, (b, step, gpu_lse, rlse)
                if plan is not None and st >= 0:
                    st, stk = plan.step(st, stk, chosen)
                    stk &= (1 << 64) - 1
    finally:
        if tp > 1:
            _close_hx_group(hx_handles)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_OK and torch.cuda.device_count() >= 4),
    reason="4 CUDA GPUs + native markov_draft_step required",
)
@pytest.mark.parametrize("use_permuted_slab", [False, True])
def test_vectorized_all_forced_slab_q_logits_parity(use_permuted_slab: bool) -> None:
    """Verify vectorized all-forced q_logits fill at B=73 on identity/permuted slabs."""
    tp = 4
    B = 73
    K = 2
    W = VOCAB // tp
    slab_cap = 96 if use_permuted_slab else B
    torch.manual_seed(9500 + int(use_permuted_slab))

    base_cpu = torch.randn((B, STEPS, VOCAB), dtype=torch.float32) * 0.2
    w1_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.02
    w2_cpu = torch.randn((VOCAB, RANK), dtype=torch.bfloat16) * 0.02
    anchors_cpu = torch.randint(0, VOCAB, (B,), dtype=torch.int32)
    forced_cpu = torch.empty((B, STEPS), dtype=torch.int32)
    for b in range(B):
        for s in range(STEPS):
            # Spread forced tokens across all 4 TP ranks.
            forced_cpu[b, s] = ((b + s) % tp) * W + ((b * 29 + s * 13) % W)

    slot_ids_cpu = (
        torch.randperm(slab_cap, dtype=torch.int32)[:B] if use_permuted_slab else None
    )

    temps_cpu = torch.full((B,), 0.8, dtype=torch.float32)
    seeds_cpu = torch.arange(9600, 9600 + B, dtype=torch.int64)
    ctrs_cpu = torch.zeros((B,), dtype=torch.int64)
    apos_cpu = torch.full((B,), 5, dtype=torch.int32)

    hx_handles = _create_hx_group(tp, B * 16)
    try:
        draft_outs: list[torch.Tensor] = []
        q_stats_outs: list[torch.Tensor] = []
        q_logits_outs: list[torch.Tensor] = []
        keepalive: list[Any] = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                plan_h = int(torch.ops.keel_deepseek_v41.markov_prepare(tp, True))
                base_r = base_cpu[:, :, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.empty((B, STEPS), dtype=torch.int32, device=dev)
                qs_r = torch.empty((B, STEPS, 3), dtype=torch.float32, device=dev)
                ql_r = torch.full(
                    (slab_cap, STEPS, W), 42.0, dtype=torch.float32, device=dev
                )
                qws_r = torch.zeros(
                    (int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)),),
                    dtype=torch.uint8,
                    device=dev,
                )
                sl_r = slot_ids_cpu.to(dev) if slot_ids_cpu is not None else None
                keepalive.extend(
                    [base_r, w1_r, w2_r, anc_r, rc_r, out_r, qs_r, ql_r, qws_r, sl_r]
                )
                _call_markov_op(
                    plan_h,
                    hx_handles[r],
                    base_r,
                    w1_r,
                    w2_r,
                    anc_r,
                    out_r,
                    device_req_count=rc_r,
                    temperatures=temps_cpu.to(dev),
                    draft_temperatures=temps_cpu.to(dev),
                    rng_seed=seeds_cpu.to(dev),
                    rng_counter=ctrs_cpu.to(dev),
                    anchor_positions=apos_cpu.to(dev),
                    q_stats_out=qs_r,
                    q_logits_out=ql_r,
                    q_workspace=qws_r,
                    active_steps=K,
                    q_logits_slot_ids=sl_r,
                    forced_draft_tokens=forced_cpu.to(dev),
                )
                draft_outs.append(out_r)
                q_stats_outs.append(qs_r)
                q_logits_outs.append(ql_r)

        for r in range(tp):
            torch.cuda.synchronize(r)

        d0 = draft_outs[0].cpu().numpy()
        for r in range(tp):
            np.testing.assert_array_equal(
                draft_outs[r].cpu().numpy()[:, :K], forced_cpu.numpy()[:, :K]
            )

        ql_ranks = [t.cpu().numpy() for t in q_logits_outs]
        qs_ranks = [t.cpu().numpy() for t in q_stats_outs]
        used_slots = set(
            slot_ids_cpu.tolist() if slot_ids_cpu is not None else range(B)
        )

        for b in range(B):
            slot = int(slot_ids_cpu[b].item()) if slot_ids_cpu is not None else b
            for step in range(K):
                tok = int(d0[b, step])
                owner = tok // W
                local_tok = tok % W
                for r in range(tp):
                    row = ql_ranks[r][slot, step]
                    if r == owner:
                        assert row[local_tok] == 0.0
                        assert np.count_nonzero(np.isfinite(row)) == 1
                        assert np.all(np.isneginf(np.delete(row, local_tok)))
                        assert abs(float(qs_ranks[r][b, step, 0])) < 1e-6
                        assert abs(float(qs_ranks[r][b, step, 1]) - 1.0) < 1e-6
                        assert abs(float(qs_ranks[r][b, step, 2])) < 1e-6
                    else:
                        assert np.all(np.isneginf(row))
                        assert np.isneginf(float(qs_ranks[r][b, step, 0]))
                        assert float(qs_ranks[r][b, step, 1]) == 0.0
                        assert np.isneginf(float(qs_ranks[r][b, step, 2]))

        # Unmapped slab slots must remain untouched at sentinel 42.0.
        for s in range(slab_cap):
            if s not in used_slots:
                for r in range(tp):
                    assert np.all(ql_ranks[r][s, :K] == 42.0)
    finally:
        _close_hx_group(hx_handles)


@pytest.mark.skipif(not CUDA_OK, reason="SM90a native markov_draft_step required")
@pytest.mark.parametrize("tp", [1, 4])
@pytest.mark.parametrize("stochastic", [False, True])
def test_bitmap_plan_16field_markov_draft_and_cuda_graph(tp, stochastic):
    """16-field bitmap Plan works natively inside markov_draft_step across TP1/TP4 + CUDA Graph."""
    if tp > torch.cuda.device_count():
        pytest.skip(f"need {tp} GPUs, found {torch.cuda.device_count()}")

    from vllm.keel.models.deepseek_v41.constraint_device import _Tables
    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab
    from vllm.keel.models.deepseek_v41.schema_plan import (
        _WS,
        SchemaProgram,
        _Compiler,
        compile_schema,
    )

    # Full 129,280 vocab with byte tokens 0..255 + multi-byte JSON tokens.
    pieces: list[bytes] = [bytes([i]) for i in range(256)]
    pieces.extend([b"<eos>", "｜DSML｜".encode(), b"<think>", b"</think>"])
    pieces.extend(
        [
            b'{"',
            b'":',
            b'",',
            b'"}',
            b"true",
            b"false",
            b"null",
            b"field_",
            b"nested",
            b"\\uD83D\\uDE00",
        ]
    )
    while len(pieces) < VOCAB:
        pieces.append(f"<x{len(pieces)}>".encode("ascii"))
    vocab = Vocab(pieces, eos_id=256, dsml_id=257, think_start_id=258, think_end_id=259)

    props = {f"field_{i}": {"type": "boolean" if i % 2 == 0 else "integer"} for i in range(16)}
    schema = {
        "type": "object",
        "properties": props,
        "required": ["field_0", "field_15"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan) and plan.bitmap is not None
    ref_prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )

    B = 4
    K = 5
    W = VOCAB // tp
    rng = np.random.default_rng(20261218 + tp * 17 + int(stochastic))
    base_full = torch.from_numpy(rng.normal(0.0, 2.0, (B * K, VOCAB)).astype(np.float32))
    w1_cpu = torch.from_numpy(rng.normal(0.0, 0.05, (VOCAB, RANK)).astype(np.float32)).to(torch.bfloat16)
    w2_full = torch.from_numpy(rng.normal(0.0, 0.05, (VOCAB, RANK)).astype(np.float32)).to(torch.bfloat16)
    anchors_cpu = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    temps_cpu = torch.full((B,), 0.8 if stochastic else 0.0, dtype=torch.float32)
    seeds_cpu = torch.tensor([111, 222, 333, 444], dtype=torch.int64)
    ctrs_cpu = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    apos_cpu = torch.tensor([16, 32, 48, 64], dtype=torch.int32)

    # Start each request at a different prefix (initial, mid-object after 1 field, after 2 fields, near close)
    prefixes = [
        list(b'{"field_0":true,'),
        list(b'{"field_1":42,"field_2":false,'),
        list(b'{"field_0":false,"field_15":7'),
        list(b"{"),
    ]
    init_states: list[tuple[int, int]] = []
    cursors = []
    for pfx in prefixes:
        st, stk = plan.initial, 0
        cur = ref_prog.session()
        for t in pfx:
            assert cur.accept_token(t)
            st, stk = plan.step(st, stk, t)
            assert st >= 0
        init_states.append((st, stk))
        cursors.append(cur)

    hx_handles = _create_hx_group(tp, B * 16) if tp > 1 else [-1]
    try:
        plan_handles = []
        for r in range(tp):
            with torch.cuda.device(r):
                plan_handles.append(int(torch.ops.keel_deepseek_v41.markov_prepare(tp, stochastic)))
        tables_per_rank = [_Tables(plan, torch.device(f"cuda:{r}")) for r in range(tp)]
        draft_outs = []
        keepalive = []
        graphs = []
        streams = [torch.cuda.Stream(device=r) for r in range(tp)]

        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                tbl = tables_per_rank[r]
                gw_packed = (int(tbl.ext_offset_i32) << 32) | int(plan.masks.shape[1])
                req_rows = []
                for st, stk in init_states:
                    u64 = stk & ((1 << 64) - 1)
                    i64 = u64 - (1 << 64) if u64 >= (1 << 63) else u64
                    req_rows.append(
                        [*tbl.pointers, int(st), int(i64), int(plan.mask_ids.shape[0]), int(gw_packed)]
                    )
                creq_r = torch.tensor(req_rows, dtype=torch.int64, device=dev)
                cfor_r = torch.full((B,), int(tbl.forced.data_ptr()), dtype=torch.int64, device=dev)
                base_r = base_full[:, r * W : (r + 1) * W].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_full[r * W : (r + 1) * W].contiguous().to(dev)
                anc_r = anchors_cpu.to(dev)
                rc_r = torch.tensor([B], dtype=torch.int32, device=dev)
                out_r = torch.full((B, K), -1, dtype=torch.int32, device=dev)
                qs_r = torch.zeros((B, K, 3), dtype=torch.float32, device=dev) if stochastic else None
                qws_r = torch.zeros((64 * 1024,), dtype=torch.uint8, device=dev) if stochastic else None
                t_r = temps_cpu.to(dev) if stochastic else None
                sd_r = seeds_cpu.to(dev) if stochastic else None
                ct_r = ctrs_cpu.to(dev) if stochastic else None
                ap_r = apos_cpu.to(dev) if stochastic else None
                keepalive.extend(
                    [tbl, creq_r, cfor_r, base_r, w1_r, w2_r, anc_r, rc_r, out_r, qs_r, qws_r, t_r, sd_r, ct_r, ap_r]
                )
                draft_outs.append(out_r)

                def _launch(
                    r=r,
                    base_r=base_r,
                    w1_r=w1_r,
                    w2_r=w2_r,
                    anc_r=anc_r,
                    out_r=out_r,
                    rc_r=rc_r,
                    t_r=t_r,
                    sd_r=sd_r,
                    ct_r=ct_r,
                    ap_r=ap_r,
                    qs_r=qs_r,
                    qws_r=qws_r,
                    creq_r=creq_r,
                    cfor_r=cfor_r,
                ):
                    _call_markov_op(
                        plan_handles[r],
                        hx_handles[r],
                        base_r,
                        w1_r,
                        w2_r,
                        anc_r,
                        out_r,
                        device_req_count=rc_r,
                        temperatures=t_r,
                        draft_temperatures=t_r,
                        rng_seed=sd_r,
                        rng_counter=ct_r,
                        anchor_positions=ap_r,
                        q_stats_out=qs_r,
                        q_workspace=qws_r,
                        active_steps=K,
                        constraint_requests=creq_r,
                        constraint_forced=cfor_r,
                    )

                graphs.append(_launch)

        # Warmup eager run
        for r in range(tp):
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                graphs[r]()
        for r in range(tp):
            streams[r].synchronize()

        eager_drafts = [d.cpu().numpy().copy() for d in draft_outs]
        # All TP ranks must agree identically on every drafted token.
        for r in range(1, tp):
            np.testing.assert_array_equal(eager_drafts[0], eager_drafts[r])

        # Every drafted token across all 5 steps must be valid under SchemaProgram!
        for b in range(B):
            cur = cursors[b].fork()
            st, stk = init_states[b]
            for s in range(K):
                tok = int(eager_drafts[0][b, s])
                assert 0 <= tok < VOCAB
                if not cur.is_terminated():
                    assert cur.accept_token(tok), (
                        f"req={b} step={s} drafted invalid token {tok} ({vocab.decoded_tokens[tok]!r})"
                    )
                    st, stk = plan.step(st, stk, tok)
                    if not cur.is_terminated():
                        assert st >= 0

        # Capture and replay inside CUDA Graphs across all TP ranks!
        cg_objs = [torch.cuda.CUDAGraph() for _ in range(tp)]
        for r in range(tp):
            with torch.cuda.device(r), torch.cuda.graph(cg_objs[r], stream=streams[r]):
                graphs[r]()
        for r in range(tp):
            streams[r].synchronize()
        for r in range(tp):
            with torch.cuda.device(r):
                draft_outs[r].fill_(-1)
        for r in range(tp):
            with torch.cuda.device(r), torch.cuda.stream(streams[r]):
                cg_objs[r].replay()
        for r in range(tp):
            streams[r].synchronize()
        for r in range(tp):
            np.testing.assert_array_equal(draft_outs[r].cpu().numpy(), eager_drafts[0])
    finally:
        if tp > 1:
            _close_hx_group(hx_handles)
