# SPDX-License-Identifier: Apache-2.0
"""Losslessness and wide Host-Suffix verification tests for filtered Markov drafting."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.graph_planner import (
    DEFAULT_ADAPTIVE_SPEC_TIERS,
    reachable_verify_block_sizes_for_bucket,
)
from vllm.keel.models.deepseek_v41.sampling import verify_accept_filtered_step

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_4_GPUS = CUDA_AVAILABLE and torch.cuda.device_count() >= 4

VOCAB_FULL = ops.VOCAB_SIZE
MARKOV_RANK = ops.MARKOV_RANK
DRAFT_BLOCK = ops.DRAFT_BLOCK_SIZE


def _create_hx_group(tp: int, rows: int) -> list[int]:
    if tp <= 1:
        return [-1]
    handles: list[int] = []
    blobs: list[torch.Tensor] = []
    cap = max(rows, 256)
    for r in range(tp):
        with torch.cuda.device(r):
            h = ops.hx_create(r, tp, cap, use_ipc=False)
            handles.append(h)
            blobs.append(ops.hx_export_blob(h).cpu())
    all_blobs = torch.cat(blobs, dim=0)
    for r in range(tp):
        with torch.cuda.device(r):
            ops.hx_import_blobs(handles[r], all_blobs)
            ops.hx_prepare(handles[r])
    return handles


def _close_hx_group(handles: list[int]) -> None:
    for r, h in enumerate(handles):
        if h >= 0:
            with torch.cuda.device(r):
                ops.hx_close(h)


def _ref_filtered_probs_fp64(
    logits_1d: torch.Tensor,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
) -> torch.Tensor:
    x = logits_1d.double()
    vocab = x.numel()
    if not bool(torch.isfinite(x).any().item()):
        return torch.zeros((vocab,), dtype=torch.float64)
    if temperature <= 0.0 or top_k == 1:
        out = torch.zeros((vocab,), dtype=torch.float64)
        out[int(torch.argmax(x).item())] = 1.0
        return out
    scaled = x / float(temperature)
    if 0 < top_k < vocab:
        top_vals, _ = torch.topk(scaled, int(top_k))
        cutoff = top_vals[-1]
        scaled = torch.where(scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < min_p < 1.0:
        p_max = probs.max()
        keep = probs >= (p_max * float(min_p))
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, stable=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = (cum - sorted_probs) > float(top_p)
        remove[0] = False
        sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum()
        out = torch.zeros_like(probs)
        out.scatter_(0, sorted_idx, sorted_probs)
        return out
    return probs / probs.sum()


def test_wide_host_verify_config_and_planner_cpu(monkeypatch):
    """Verify default K_host=5, opt-in K_host=7 ring sizing, and low-batch vw=8 planning."""
    raw = {
        "vocab_size": VOCAB_FULL,
        "hidden_size": 5120,
        "num_hidden_layers": 4,
        "num_attention_heads": 64,
        "compress_ratios": [0, 0, 2, 0],
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
    }
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", raising=False)
    cfg_default = DeepSeekV41Config.from_dict(raw)
    assert cfg_default.max_spec_tokens == 5
    assert cfg_default.max_host_verify_tokens == 5
    assert cfg_default.max_verify_spec_tokens == 5

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", "7")
    cfg = DeepSeekV41Config.from_dict(raw)
    assert cfg.max_spec_tokens == 5
    assert cfg.max_host_verify_tokens == 7
    assert cfg.max_verify_spec_tokens == 7
    assert cfg.compressor_ring_capacity == 16

    vws_b1 = reachable_verify_block_sizes_for_bucket(
        1,
        prev_bucket=0,
        max_seqs=128,
        max_batch_tokens=8192,
        max_spec_tokens=5,
        tiers=DEFAULT_ADAPTIVE_SPEC_TIERS,
        max_host_verify_tokens=7,
    )
    assert ops.MAX_VERIFY_WIDTH in vws_b1

    vws_b32 = reachable_verify_block_sizes_for_bucket(
        32,
        prev_bucket=16,
        max_seqs=128,
        max_batch_tokens=8192,
        max_spec_tokens=5,
        tiers=DEFAULT_ADAPTIVE_SPEC_TIERS,
        max_host_verify_tokens=7,
    )
    assert ops.MAX_VERIFY_WIDTH not in vws_b32


def test_extract_slot_draft_filters_reads_slot_min_p_cpu():
    """SlotState stores min_p on the slot itself while top_k/top_p live on sampling."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41.spec_mtp import _extract_slot_draft_filters

    st_min_p_only = SimpleNamespace(
        sampling=SimpleNamespace(top_k=-1, top_p=1.0),
        min_p=0.05,
    )
    st_unfilt = SimpleNamespace(
        sampling=SimpleNamespace(top_k=-1, top_p=1.0),
        min_p=0.0,
    )
    tks, tps, mps = _extract_slot_draft_filters([st_min_p_only, st_unfilt], 2, VOCAB_FULL)
    assert tks == [-1, -1]
    assert tps == [1.0, 1.0]
    assert mps == [0.05, 0.0]

    assert _extract_slot_draft_filters([st_unfilt], 1, VOCAB_FULL) == (None, None, None)


def test_shadow_mla_excludes_wide_verify_spans_cpu(monkeypatch):
    """Wide Verify spans (>6 rows/req) must never select the max-6 shadow MLA path."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

    runner = object.__new__(Sm90NativeSparseMlaBackend)
    runner.tp_size = 4
    for env_val in ("auto", "1"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", env_val)
        for batch_b, vw in ((1, 8), (2, 8), (4, 7), (4, 8)):
            num_requests = batch_b + 1  # Static graph sentinel slot
            num_rows = batch_b * vw
            swa_meta = SimpleNamespace(
                query_start_loc_cpu=torch.zeros((num_requests + 1,), dtype=torch.int32),
                ragged_verify=False,
                max_verify_qlen=vw,
            )
            plan_reqs, max_span = runner._resolve_decode_shadow_req_shape(
                mode=ops.MLA_MODE_VERIFY,
                num_rows=num_rows,
                num_requests=num_requests,
                swa_metadata=swa_meta,
            )
            assert plan_reqs == batch_b
            assert max_span == vw
            plan = runner._select_decode_shadow_plan(
                mode=ops.MLA_MODE_VERIFY,
                num_rows=num_rows,
                num_requests=plan_reqs,
                ragged_verify=False,
                max_span_rows=max_span,
            )
            assert plan is None, (
                f"Shadow MLA must be excluded for env={env_val} B={batch_b} vw={vw}, got {plan}"
            )


def test_verify_mask_ring_wide_host_suffix_guards_cpu():
    """Shared grammar mask ring accepts 7/8-row host suffixes while capping neural drafts at 6."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41.verify_mask_ring import VerifyMaskRing
    from vllm.keel.runtime.grammar import SharedVerifyGrammarArena

    vocab = 256
    max_reqs = 4
    max_rows = max_reqs * ops.MAX_VERIFY_WIDTH
    owner_arena = SharedVerifyGrammarArena.create_owner(
        tp_size=2,
        max_reqs=max_reqs,
        max_rows=max_rows,
        vocab_size=vocab,
        pin_memory=False,
    )
    follower_arena = None
    owner_ring = None
    follower_ring = None
    try:
        follower_arena = SharedVerifyGrammarArena.attach_follower(
            owner_arena.spec, rank=1, pin_memory=False
        )
        shard_w = vocab // 2
        owner_ring = VerifyMaskRing(
            max_reqs=max_reqs,
            local_width=shard_w,
            pin_memory=False,
            shared_arena=owner_arena,
            owns_shared_arena=False,
        )
        follower_ring = VerifyMaskRing(
            max_reqs=max_reqs,
            local_width=shard_w,
            pin_memory=False,
            shared_arena=follower_arena,
            owns_shared_arena=False,
        )

        def _make_slot(slot_id: int):
            return SimpleNamespace(
                slot=slot_id,
                ref=SimpleNamespace(slot=slot_id, generation=1),
                position=10,
                grammar_matcher=None,
                constraint=None,
                banned_tokens=(),
                control_gate_spec=None,
                control_gate_state=0,
                _static_bans=(),
                dynamic_banned_tokens=lambda: (),
                is_constraint_active=lambda *a, **k: False,
                is_grammar_active=lambda *a, **k: False,
                needs_trigger_preview=lambda *a, **k: False,
            )

        slots = [_make_slot(0), _make_slot(1)]
        # Neural draft paths must still reject widths > 6 (anchor + 5 drafts).
        with pytest.raises(ValueError, match="at most 5 drafts"):
            owner_ring._arm_shared_owner(1, [slots[0]], [7], 0, shard_w)
        with pytest.raises(ValueError, match="at most 5 drafts"):
            follower_ring._arm_shared_follower(1, [slots[0]], [7], shard_w, shard_w)

        # Host suffix sync_fill_shared must accept 7- and 8-row mixed widths cleanly.
        from concurrent.futures import ThreadPoolExecutor

        member_tokens = [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7, 8]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            fo = pool.submit(owner_ring.sync_fill_shared, slots, member_tokens, 0, shard_w)
            ff = pool.submit(
                follower_ring.sync_fill_shared, slots, member_tokens, shard_w, shard_w
            )
            seq_o, bm_o, rm_o, ft_o = fo.result(timeout=10.0)
            seq_f, bm_f, rm_f, ft_f = ff.result(timeout=10.0)
        assert seq_o == seq_f
        assert bm_o.shape[0] == 15 and bm_f.shape[0] == 15
        assert rm_o.shape[0] == 15 and ft_o.shape[0] == 15

        # Over-wide (>8 rows) host suffix must abort and raise.
        with pytest.raises(ValueError, match="invalid shared Verify geometry"):
            owner_ring.sync_fill_shared(
                [slots[0]], [[1] * (ops.MAX_VERIFY_WIDTH + 1)], 0, shard_w
            )
    finally:
        if follower_ring is not None:
            follower_ring.close()
        if owner_ring is not None:
            owner_ring.close()
        if follower_arena is not None:
            follower_arena.close()
        owner_arena.close()


def test_ipc_per_source_host_verify_width_and_reserve_cpu(monkeypatch):
    """IPC validator permits K_host up to max_host_verify_tokens while capping neural drafts at 5."""
    from types import SimpleNamespace

    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.contract import DeepSeekContract

    raw = {
        "vocab_size": VOCAB_FULL,
        "hidden_size": 5120,
        "num_hidden_layers": 4,
        "num_attention_heads": 64,
        "compress_ratios": [0, 0, 2, 0],
        "kv_source_layer_ids": [2],
        "index_source_layer_ids": [2],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
    }
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", "7")
    cfg7 = DeepSeekV41Config.from_dict(raw)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", "5")
    cfg5 = DeepSeekV41Config.from_dict(raw)

    eng = object.__new__(DeepSeekContract)
    eng.cfg = cfg7
    eng.enable_draft = True
    eng.enable_vision = False
    eng.enable_cuda_graph = False
    eng.scratch_reserve_bytes = 256 << 20
    eng.dry_run = True
    eng.tp_size = 4
    eng.max_seqs = 16
    eng.max_batch_tokens = 256
    eng.vmm = SimpleNamespace(enabled=False)
    eng._role_limits = {}
    eng.page_tokens = 64
    eng._spec_enabled = True
    eng._spec_max_width = 5
    eng._spec_fused = False
    eng._fused_spec_fast = False
    eng._max_chain_depth = 4
    eng._device_cursor_resolution = True
    eng._spec_budget_truncation = True
    eng._host_verify = True
    eng._max_context_tokens = 4096
    eng._vocab_size = VOCAB_FULL
    eng._page_kinds_tuple = ()

    # Private reserve scales with max_verify_spec_tokens when wide host verify is enabled.
    res7 = eng.private_reserve()
    eng.cfg = cfg5
    res5 = eng.private_reserve()
    eng.cfg = cfg7
    assert res7 > res5

    ref = c.SlotRef(slot=0, generation=1)
    st = SimpleNamespace(
        ref=ref,
        finished=False,
        staged_inactive=False,
        frozen=False,
        position=64,
        prompt_len=64,
        protected_r=0,
        generated=1,
        last_sampled_token=7,
        max_new_tokens=256,
        draft_width=5,
        draft_ticket=10,
        producer=9,
        _fast_rw_pages=4,
    )
    eng.slots = SimpleNamespace(
        require=lambda r: st if r == ref else (_ for _ in ()).throw(KeyError(r)),
    )

    def _validate_host(k: int):
        shape = p.StepShape(p.ExecMode.SPEC_VERIFY, 1, k + 1, 0, k, 0)
        member = c.StepMember(
            ref, p.StepAction.VERIFY, p.InputSource.TOKENS, None, k,
            k + 1, 64, 64, 0, 0, k + 1, 0, 0,
        )
        batch = SimpleNamespace(
            shape=shape,
            verify_width=k + 1,
            members=(member,),
            tokens=tuple([7] + [8] * k),
            ext=b"",
        )
        return eng._validate_member_core(member, batch, replace_pos=False)

    execution = {"speculation": {"split_draft_verify": {"max_width": 5}}}
    eng._sync_execution_scalars(execution)
    with pytest.raises(ValueError, match="invalid width"):
        _validate_host(6)
    eng._sync_execution_scalars(dict(execution, max_host_verify_width=7, max_chain_depth=4))
    assert _validate_host(6)[0].spec_width == 6
    assert _validate_host(7)[0].spec_width == 7

    # Neural draft K=6 must still be rejected.
    draft_shape = p.StepShape(p.ExecMode.SPEC_DRAFT, 1, 6, 0, 6, 0)
    draft_member = c.StepMember(
        ref, p.StepAction.DRAFT, p.InputSource.CHAINED,
        c.ChainedInput(ref, 9, p.ChainResultKind.LAST_SAMPLED),
        6, 6, 64, 64, 0, 0, 0, 0, 0,
    )
    draft_batch = SimpleNamespace(shape=draft_shape, verify_width=None, members=(draft_member,))
    with pytest.raises(ValueError, match="invalid width"):
        eng._validate_member_core(draft_member, draft_batch, replace_pos=False)

    # Chained neural verify K=6 must also be rejected.
    nver_shape = p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 7, 0, 6, 0)
    nver_member = c.StepMember(
        ref, p.StepAction.VERIFY, p.InputSource.CHAINED,
        c.ChainedInput(ref, 10, p.ChainResultKind.DRAFT_PROPOSAL),
        6, 7, 64, 64, 0, 0, 0, 0, 0,
    )
    nver_batch = SimpleNamespace(shape=nver_shape, verify_width=7, members=(nver_member,))
    with pytest.raises(ValueError, match="invalid width"):
        eng._validate_member_core(nver_member, nver_batch, replace_pos=False)


def test_markov_filtered_support_python_fallback_cpu():
    """Verify Python fallback prunes q_logits and updates q_stats consistently."""
    vocab = 128
    rank = 16
    B = 2
    base = torch.full((B, DRAFT_BLOCK, vocab), -10.0, dtype=torch.float32)
    base[0, :, 3] = 5.0
    base[0, :, 7] = 4.6
    base[0, :, 11] = 2.0
    base[1, :, 5] = 6.0
    base[1, :, 9] = 5.5
    base[1, :, 13] = 1.0
    w1 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    w2 = torch.zeros((vocab, rank), dtype=torch.bfloat16)
    anchors = torch.zeros((B,), dtype=torch.int32)
    temps = torch.full((B,), 1.0, dtype=torch.float32)
    dtemps = torch.full((B,), 1.0, dtype=torch.float32)
    seeds = torch.tensor([11, 22], dtype=torch.int64)
    ctrs = torch.tensor([0, 0], dtype=torch.int64)
    pos = torch.tensor([5, 5], dtype=torch.int32)
    top_k = torch.tensor([2, 0], dtype=torch.int32)
    top_p = torch.tensor([1.0, 0.70], dtype=torch.float32)
    min_p = torch.tensor([0.0, 0.25], dtype=torch.float32)
    draft_out = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32)
    q_stats = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32)
    q_logits = torch.empty((B * DRAFT_BLOCK, vocab), dtype=torch.float32)

    ops.markov_draft_step(
        plan_handle=-1,
        hx_handle=-1,
        base_logits=base,
        w1=w1,
        w2=w2,
        anchors=anchors,
        temperatures=temps,
        draft_temperatures=dtemps,
        rng_seed=seeds,
        rng_counter=ctrs,
        anchor_positions=pos,
        draft_tokens_out=draft_out,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        active_steps=2,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
    )
    for b in range(B):
        for s in range(2):
            row = q_logits[b * DRAFT_BLOCK + s]
            tok = int(draft_out[b, s].item())
            assert math.isfinite(float(row[tok].item())), "chosen token must survive filter"
            # Pruned far tail must be -inf.
            assert row[100].item() == float("-inf")
            kept = row[torch.isfinite(row)]
            expected_lse = float(torch.logsumexp(kept, dim=-1).item())
            got_lse = float(q_stats[b, s, 0].item() + math.log(q_stats[b, s, 1].item()))
            assert abs(got_lse - expected_lse) < 1e-4
            assert abs(float(q_stats[b, s, 2].item()) - float(row[tok].item())) < 1e-5


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize(
    "case_name,temp,tk,tp_val,mp_val",
    [
        ("top_p_080", 0.9, 0, 0.80, 0.0),
        ("min_p_008", 0.8, 0, 1.0, 0.08),
        ("top_k_4", 0.85, 4, 1.0, 0.0),
        ("combo_mp05_tp85", 0.8, 0, 0.85, 0.05),
    ],
)
def test_filtered_markov_draft_verify_lossless_and_higher_accept_gpu(
    case_name: str,
    temp: float,
    tk: int,
    tp_val: float,
    mp_val: float,
):
    """Prove filtered Markov draft + Verify is strictly lossless and improves acceptance."""
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("native markov_draft_step unavailable")

    dev = torch.device("cuda:0")
    plan = ops.markov_prepare(1, True)
    w1 = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16, device=dev)

    # Construct realistic draft & target logits: 7 head tokens + 64 mid-tail distractors
    # + low-probability background so target filtering removes mid-tail mass while draft
    # has heavier mid-tail entropy (matching real MTP DSpark behavior).
    head_toks = [13, 1024, 32319, 32321, 64645, 96963, 129270]
    p_vals = [10.0, 9.6, 9.2, 8.7, 8.0, 7.2, 6.4]
    q_vals = [9.8, 9.7, 9.1, 8.6, 8.1, 7.6, 7.1]

    p_row = torch.full((VOCAB_FULL,), -6.0, dtype=torch.float32, device=dev)
    q_row = torch.full((VOCAB_FULL,), -6.0, dtype=torch.float32, device=dev)
    # 64 mid-tail distractors spanning all 4 TP shards.
    for i in range(64):
        dtok = 200 + i * 1999
        p_row[dtok] = 5.4 - 0.02 * i
        q_row[dtok] = 6.9 - 0.015 * i
    for tok, pv, qv in zip(head_toks, p_vals, q_vals):
        p_row[tok] = pv
        q_row[tok] = qv

    ref_p = _ref_filtered_probs_fp64(
        p_row.cpu(), temperature=temp, top_k=tk, top_p=tp_val, min_p=mp_val
    )

    B = 256
    trials = 48  # 12,288 independent draws
    base_b = q_row.view(1, 1, VOCAB_FULL).expand(B, 1, VOCAB_FULL).contiguous()
    # Verify spans: 2 rows per req (anchor + 1 draft proposal -> pos 0 evaluated against p_row).
    target_logits = p_row.view(1, VOCAB_FULL).expand(B * 2, VOCAB_FULL).contiguous()
    query_spans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    query_spans[:, 0] = torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev)
    query_spans[:, 1] = 2
    query_spans[:, 2] = 10

    anchors = torch.zeros((B,), dtype=torch.int32, device=dev)
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    temps = torch.full((B,), temp, dtype=torch.float32, device=dev)
    dtemps = torch.full((B,), temp, dtype=torch.float32, device=dev)
    tk_t = torch.full((B,), tk, dtype=torch.int32, device=dev)
    tp_t = torch.full((B,), tp_val, dtype=torch.float32, device=dev)
    mp_t = torch.full((B,), mp_val, dtype=torch.float32, device=dev)
    pos = torch.full((B,), 10, dtype=torch.int32, device=dev)
    draft_out = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
    q_stats = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
    q_logits = torch.empty((B, DRAFT_BLOCK, VOCAB_FULL), dtype=torch.float32, device=dev)
    q_ws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)
    acc_out = torch.empty((B,), dtype=torch.int32, device=dev)
    next_out = torch.empty((B,), dtype=torch.int32, device=dev)

    def _run_mode(use_filter: bool) -> tuple[torch.Tensor, float]:
        counts = torch.zeros((VOCAB_FULL,), dtype=torch.float64)
        total_acc = 0
        total_n = 0
        for t in range(trials):
            seeds = torch.arange(t * B + 101, (t + 1) * B + 101, dtype=torch.int64, device=dev)
            ctrs = torch.full((B,), t, dtype=torch.int64, device=dev)
            ops.markov_draft_step(
                plan_handle=plan,
                hx_handle=-1,
                base_logits=base_b,
                w1=w1,
                w2=w2,
                anchors=anchors,
                device_req_count=dev_b,
                temperatures=temps,
                draft_temperatures=dtemps,
                rng_seed=seeds,
                rng_counter=ctrs,
                anchor_positions=pos,
                draft_tokens_out=draft_out,
                q_stats_out=q_stats,
                q_logits_out=q_logits,
                q_workspace=q_ws,
                active_steps=1,
                top_k=tk_t if use_filter else None,
                top_p=tp_t if use_filter else None,
                min_p=mp_t if use_filter else None,
            )
            # First verify emission is draft_out[:, 0] if accepted == 1 else next_out.
            v_ctrs = ctrs.clone()
            verify_accept_filtered_step(
                hx_handle=-1,
                tp=1,
                target_logits=target_logits,
                query_spans=query_spans,
                draft_tokens=draft_out,
                device_req_count=dev_b,
                temperatures=temps,
                draft_temperatures=dtemps,
                top_k=tk_t,
                top_p=tp_t,
                min_p=mp_t,
                rng_seed=seeds,
                rng_counter=v_ctrs,
                q_stats=q_stats,
                q_logits=q_logits,
                accepted_counts_out=acc_out,
                next_tokens_out=next_out,
            )
            acc_cpu = acc_out.cpu()
            emitted = torch.where(acc_cpu > 0, draft_out[:, 0].cpu(), next_out.cpu())
            for tok in emitted.tolist():
                counts[tok] += 1.0
            total_acc += int(acc_cpu.sum().item())
            total_n += B
        return counts / counts.sum(), total_acc / total_n

    emp_unfilt, acc_unfilt = _run_mode(use_filter=False)
    emp_filt, acc_filt = _run_mode(use_filter=True)

    tv_filt = 0.5 * float((emp_filt - ref_p).abs().sum().item())
    max_err_filt = float((emp_filt - ref_p).abs().max().item())
    assert tv_filt < 0.02, f"{case_name}: filtered draft Verify TV={tv_filt:.4f} exceeds lossless tolerance"
    assert max_err_filt < 0.015, f"{case_name}: filtered draft Verify max_err={max_err_filt:.4f}"
    # Out-of-support probability mass must be exactly 0.
    zero_mask = ref_p == 0.0
    assert float(emp_filt[zero_mask].sum().item()) == 0.0, f"{case_name}: leaked mass outside target support"
    # Filtered draft must strictly beat unfiltered draft acceptance rate.
    assert acc_filt > acc_unfilt + 0.05, (
        f"{case_name}: expected filtered accept ({acc_filt:.3f}) > unfiltered ({acc_unfilt:.3f})"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_4_GPUS, reason="4 GPUs required for TP4 test")
def test_filtered_markov_and_wide_verify_vw8_tp4():
    """Verify TP4 filtered Markov draft (bulk_inbox 64-bin merge) and wide verify_width=8."""
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("native markov_draft_step unavailable")

    tp = 4
    shard_w = VOCAB_FULL // tp
    B = 8
    hx_handles = _create_hx_group(tp, max(512, B * 16))
    try:
        plans = []
        for r in range(tp):
            with torch.cuda.device(r):
                plans.append(ops.markov_prepare(tp, True))

        # 1) TP4 filtered Markov draft cross-rank agreement (with top_k, top_p, min_p).
        torch.manual_seed(123)
        full_base = torch.randn((B, DRAFT_BLOCK, VOCAB_FULL), dtype=torch.float32) * 1.2
        full_base[:, :, [17, 32325, 64650, 96970]] += 9.5
        w1_cpu = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16)
        w2_cpu = torch.zeros((VOCAB_FULL, MARKOV_RANK), dtype=torch.bfloat16)

        draft_outs = []
        q_stats_outs = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(r):
                base_r = full_base[:, :, r * shard_w : (r + 1) * shard_w].contiguous().to(dev)
                w1_r = w1_cpu.to(dev)
                w2_r = w2_cpu[r * shard_w : (r + 1) * shard_w].contiguous().to(dev)
                anchors_r = torch.arange(B, dtype=torch.int32, device=dev)
                dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
                temps = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
                dtemps = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
                tk = torch.tensor([0, 20, 0, 10, 0, 1, 40, 0], dtype=torch.int32, device=dev)
                tp_t = torch.tensor([1.0, 0.90, 0.85, 1.0, 0.95, 1.0, 0.80, 1.0], dtype=torch.float32, device=dev)
                mp_t = torch.tensor([0.0, 0.0, 0.05, 0.0, 0.10, 0.0, 0.05, 0.0], dtype=torch.float32, device=dev)
                seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
                ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
                pos = torch.full((B,), 32, dtype=torch.int32, device=dev)
                d_out = torch.empty((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
                qs_out = torch.empty((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
                ql_out = torch.empty((B, DRAFT_BLOCK, shard_w), dtype=torch.float32, device=dev)
                q_ws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)
                ops.markov_draft_step(
                    plan_handle=plans[r],
                    hx_handle=hx_handles[r],
                    base_logits=base_r,
                    w1=w1_r,
                    w2=w2_r,
                    anchors=anchors_r,
                    device_req_count=dev_b,
                    temperatures=temps,
                    draft_temperatures=dtemps,
                    rng_seed=seeds,
                    rng_counter=ctrs,
                    anchor_positions=pos,
                    draft_tokens_out=d_out,
                    q_stats_out=qs_out,
                    q_logits_out=ql_out,
                    q_workspace=q_ws,
                    active_steps=4,
                    top_k=tk,
                    top_p=tp_t,
                    min_p=mp_t,
                )
                draft_outs.append(d_out)
                q_stats_outs.append(qs_out)
        for r in range(tp):
            torch.cuda.synchronize(r)
        ref_d = draft_outs[0].cpu()
        for r in range(1, tp):
            assert torch.equal(draft_outs[r].cpu(), ref_d), f"TP4 rank {r} draft_tokens mismatch"

        # 2) TP4 wide Host Suffix Verify (verify_width = 8, K_host = 7).
        vw = ops.MAX_VERIFY_WIDTH  # 8
        max_k = ops.MAX_VERIFY_SPEC_TOKENS  # 7
        Bv = 4
        target_full = torch.full((Bv * vw, VOCAB_FULL), -5.0, dtype=torch.float32)
        draft_host = torch.zeros((Bv, max_k), dtype=torch.int32)
        expected_acc = [7, 5, 0, 7]
        expected_next = [129271, 64649, 32322, 96966]
        for b in range(Bv):
            for j in range(max_k):
                tok = (j * 17000 + b * 101 + 7) % VOCAB_FULL
                draft_host[b, j] = tok
                if j < expected_acc[b]:
                    target_full[b * vw + j, tok] = 12.0
                elif j == expected_acc[b]:
                    target_full[b * vw + j, expected_next[b]] = 12.0
                else:
                    target_full[b * vw + j, 5] = 12.0
            if expected_acc[b] == max_k:
                target_full[b * vw + max_k, expected_next[b]] = 12.0

        acc_ranks = []
        next_ranks = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(r):
                t_r = target_full[:, r * shard_w : (r + 1) * shard_w].contiguous().to(dev)
                spans = torch.zeros((Bv, 3), dtype=torch.int32, device=dev)
                spans[:, 0] = torch.arange(0, Bv * vw, vw, dtype=torch.int32, device=dev)
                spans[:, 1] = vw
                spans[:, 2] = 64
                d_r = draft_host.to(dev)
                dev_b = torch.tensor([Bv], dtype=torch.int32, device=dev)
                temps = torch.zeros((Bv,), dtype=torch.float32, device=dev)
                dtemps = torch.zeros((Bv,), dtype=torch.float32, device=dev)
                seeds = torch.arange(1, Bv + 1, dtype=torch.int64, device=dev)
                ctrs = torch.zeros((Bv,), dtype=torch.int64, device=dev)
                acc_r = torch.empty((Bv,), dtype=torch.int32, device=dev)
                nxt_r = torch.empty((Bv,), dtype=torch.int32, device=dev)
                verify_accept_filtered_step(
                    hx_handle=hx_handles[r],
                    tp=tp,
                    target_logits=t_r,
                    query_spans=spans,
                    draft_tokens=d_r,
                    device_req_count=dev_b,
                    temperatures=temps,
                    draft_temperatures=dtemps,
                    rng_seed=seeds,
                    rng_counter=ctrs,
                    accepted_counts_out=acc_r,
                    next_tokens_out=nxt_r,
                )
                acc_ranks.append(acc_r)
                next_ranks.append(nxt_r)
        for r in range(tp):
            torch.cuda.synchronize(r)
        for r in range(tp):
            assert acc_ranks[r].cpu().tolist() == expected_acc
            assert next_ranks[r].cpu().tolist() == expected_next
    finally:
        _close_hx_group(hx_handles)


@pytest.mark.gpu
def test_filtered_draft_mixed_slot_map_unbiased_and_min_p_precision_gpu():
    """Verify mixed q_logits_slot_ids ([0, -1, 2, 3]) masks valid slots and preserves unbiased rejection."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("Native Markov/Verify ops not built")

    dev = torch.device("cuda:0")
    B = 4
    rank = 256
    w1 = torch.zeros((VOCAB_FULL, rank), dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros((VOCAB_FULL, rank), dtype=torch.bfloat16, device=dev)
    plan = ops.markov_prepare(1, True)
    q_ws = torch.zeros((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    anchors = torch.full((B,), 3, dtype=torch.int32, device=dev)
    pos = torch.full((B,), 20, dtype=torch.int32, device=dev)

    # 1) Mixed q_logits_slot_ids = [0, -1, 2, 3]: valid slot 0 must mask excluded tokens to -inf
    #    so downstream rejection sampling over equal-mass target {18, 20} stays unbiased (~2048/2048).
    base = torch.full((B, 1, VOCAB_FULL), -20.0, dtype=torch.float32, device=dev)
    base[:, :, 7] = 8.0
    base[:, :, 18] = 7.65
    base[:, :, 20] = 6.85
    temps = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
    mp = torch.full((B,), 0.9999, dtype=torch.float32, device=dev)
    slot_map = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device=dev)
    draft_out = torch.zeros((B, DRAFT_BLOCK), dtype=torch.int32, device=dev)
    q_stats = torch.zeros((B, DRAFT_BLOCK, 3), dtype=torch.float32, device=dev)
    q_logits = torch.zeros((B, DRAFT_BLOCK, VOCAB_FULL), dtype=torch.float32, device=dev)

    p_logits = torch.full((B * 2, VOCAB_FULL), float("-inf"), dtype=torch.float32, device=dev)
    p_logits[:, 18] = 0.0
    p_logits[:, 20] = 0.0
    spans = torch.full((B, 3), 2, dtype=torch.int32, device=dev)
    spans[:, 0] = torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev)
    spans[:, 2] = 20
    acc_out = torch.empty((B,), dtype=torch.int32, device=dev)
    nxt_out = torch.empty((B,), dtype=torch.int32, device=dev)

    c18 = 0
    c20 = 0
    n_trials = 4096
    for seed_val in range(1, n_trials + 1):
        seeds = torch.full((B,), seed_val, dtype=torch.int64, device=dev)
        ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
        ops.markov_draft_step(
            plan_handle=plan,
            hx_handle=-1,
            base_logits=base,
            w1=w1,
            w2=w2,
            anchors=anchors,
            device_req_count=dev_b,
            temperatures=temps,
            draft_temperatures=temps,
            rng_seed=seeds,
            rng_counter=ctrs,
            anchor_positions=pos,
            draft_tokens_out=draft_out,
            q_stats_out=q_stats,
            q_logits_out=q_logits,
            q_logits_slot_ids=slot_map,
            active_steps=1,
            q_workspace=q_ws,
            min_p=mp,
        )
        if seed_val == 1:
            assert int(draft_out[0, 0].item()) == 7
            assert math.isinf(float(q_logits[0, 0, 18].item())) and q_logits[0, 0, 18].item() < 0
            assert math.isinf(float(q_logits[0, 0, 20].item())) and q_logits[0, 0, 20].item() < 0
            assert float(q_logits[0, 0, 7].item()) == pytest.approx(8.0, abs=1e-5)
        verify_accept_filtered_step(
            hx_handle=-1,
            tp=1,
            target_logits=p_logits,
            query_spans=spans,
            draft_tokens=draft_out,
            device_req_count=dev_b,
            temperatures=temps,
            draft_temperatures=temps,
            min_p=mp,
            rng_seed=seeds,
            rng_counter=ctrs.clone(),
            q_stats=q_stats,
            q_logits=q_logits,
            accepted_counts_out=acc_out,
            next_tokens_out=nxt_out,
        )
        out_tok = int(draft_out[0, 0].item() if int(acc_out[0].item()) > 0 else nxt_out[0].item())
        if out_tok == 18:
            c18 += 1
        elif out_tok == 20:
            c20 += 1

    assert c18 + c20 == n_trials
    assert abs(c18 - c20) < 200, f"Biased rejection with mixed slot_map: c18={c18}, c20={c20}"

    # 2) Exact min_p boundary precision: large raw_max (177.45747375) must NEVER drop the true max
    #    and min_p=0.999999 must exclude 7.999995 when max is 8.0 (gap 5e-6 > -ln(0.999999)).
    base_edge = torch.full((B, 1, VOCAB_FULL), -50.0, dtype=torch.float32, device=dev)
    base_edge[0, 0, 7] = 177.4574737548828
    base_edge[1, 0, 7] = 8.0
    base_edge[1, 0, 18] = 7.999995
    base_edge[2, 0, 7] = 10.0
    base_edge[3, 0, 7] = 10.0
    temps1 = torch.ones((B,), dtype=torch.float32, device=dev)
    mp_tight = torch.full((B,), 0.999999, dtype=torch.float32, device=dev)
    seeds1 = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs1 = torch.zeros((B,), dtype=torch.int64, device=dev)
    ops.markov_draft_step(
        plan_handle=plan,
        hx_handle=-1,
        base_logits=base_edge,
        w1=w1,
        w2=w2,
        anchors=anchors,
        device_req_count=dev_b,
        temperatures=temps1,
        draft_temperatures=temps1,
        rng_seed=seeds1,
        rng_counter=ctrs1,
        anchor_positions=pos,
        draft_tokens_out=draft_out,
        q_stats_out=q_stats,
        q_logits_out=q_logits,
        active_steps=1,
        q_workspace=q_ws,
        min_p=mp_tight,
    )
    torch.cuda.synchronize(dev)
    assert int(draft_out[0, 0].item()) == 7, "Large raw_max must never be pruned by min_p"
    assert int(torch.isfinite(q_logits[0, 0]).sum().item()) == 1
    assert int(draft_out[1, 0].item()) == 7
    assert int(torch.isfinite(q_logits[1, 0]).sum().item()) == 1, (
        "min_p=0.999999 must prune 7.999995 against max 8.0"
    )


def _make_wide_plan_vocab() -> object:
    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab

    toks = [bytes([i]) for i in range(256)]
    eos_id = 256
    dsml_id = 257
    think_s = 258
    think_e = 259
    toks += [b"<eos>", "｜DSML｜".encode(), b"<think>", b"</think>"]
    while len(toks) % 128 != 0:
        toks.append(f"<pad{len(toks)}>".encode())
    return Vocab(
        toks,
        eos_id=eos_id,
        dsml_id=dsml_id,
        think_start_id=think_s,
        think_end_id=think_e,
        default_banned_ids=[],
    )


def test_non_shared_verify_mask_ring_supports_7_col_host_suffix_cpu():
    """Non-shared VerifyMaskRing handles K_host=6,7 with active grammar."""
    import numpy as np

    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import schema_constants as sc
    from vllm.keel.models.deepseek_v41.constraint_plan import Plan
    from vllm.keel.models.deepseek_v41.schema_plan import compile_schema
    from vllm.keel.models.deepseek_v41.step_context import INPUT_SRC_TOKENS
    from vllm.keel.models.deepseek_v41.verify_mask_ring import VerifyMaskRing
    from vllm.keel.runtime.grammar import GrammarSession
    from vllm.keel.runtime.slot_table import SamplingParams, SlotState

    vocab = _make_wide_plan_vocab()
    schema = {
        "type": "object",
        "properties": {"abcdef": {"type": "integer"}},
        "required": ["abcdef"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)

    ring = VerifyMaskRing(max_reqs=4, local_width=vocab.vocab_size, pin_memory=False)
    try:
        # MTP neural draft buffer retains fixed 5-column layout.
        assert ring.slots[0].pinned_draft_in.shape == (4, ops.DRAFT_BLOCK_SIZE)

        # K_host=6 (7 tokens) and K_host=7 (8 tokens) active grammar suffix preview.
        prefix_6 = [ord(ch) for ch in '{"abcd']
        prefix_7 = [ord(ch) for ch in '{"abcde']
        for k_host, suffix in ((6, prefix_6), (7, prefix_7)):
            sess = GrammarSession(plan, vocab)
            st = SlotState(
                slot=0,
                sampling=SamplingParams(eos_token=vocab.eos_id),
                max_new_tokens=64,
                ref=c.SlotRef(0, 1),
                constraint={
                    "type": "json_schema",
                    "activation": sc.CONSTRAINT_ACTIVATION_IMMEDIATE,
                },
                grammar_matcher=sess,
            )
            block = [0, *suffix]
            assert len(block) == k_host + 1
            seq = ring.stage(
                [st],
                [block],
                input_source_flags=[INPUT_SRC_TOKENS],
                member_positions=[0],
                vocab_begin=0,
                local_w=vocab.vocab_size,
            )
            assert seq > 0
            buf = ring.slot_for(seq)
            active = buf.row_mask_pin[: len(block)].numpy()
            masks = buf.bitmask_pin[: len(block)].numpy()
            assert np.all(active == 1)
            # Compare every speculative row bitmask against GrammarSession reference.
            ref = GrammarSession(plan, vocab)
            for row_idx in range(len(block)):
                ref_mask = ref._next_mask().numpy()[0]
                assert np.array_equal(masks[row_idx], ref_mask)
                if row_idx < k_host:
                    assert ref.accept_token(block[row_idx + 1])
            ring.retire_unsubmitted()
    finally:
        ring.close()


def test_native_plan_preview_supports_k6_k7_and_fallback_beyond_limit_cpu():
    """SharedVerifyGrammarArena native Plan preview supports n=6,7 and falls back."""
    import numpy as np

    from vllm.keel.models.deepseek_v41.constraint_plan import Plan
    from vllm.keel.models.deepseek_v41.schema_plan import compile_schema
    from vllm.keel.runtime.grammar import GrammarSession, SharedVerifyGrammarArena

    vocab = _make_wide_plan_vocab()
    schema = {
        "type": "object",
        "properties": {"abcdef": {"type": "integer"}},
        "required": ["abcdef"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)

    tp_size = 2
    max_reqs = 2
    max_rows = max_reqs * ops.MAX_VERIFY_WIDTH
    owner = SharedVerifyGrammarArena.create_owner(
        tp_size=tp_size,
        max_reqs=max_reqs,
        max_rows=max_rows,
        vocab_size=vocab.vocab_size,
        pin_memory=False,
    )
    follower = None
    try:
        follower = SharedVerifyGrammarArena.attach_follower(
            owner.spec, rank=1, pin_memory=False
        )
        for n, text in (
            (6, '{"abcd'),
            (7, '{"abcde'),
        ):
            sess = GrammarSession(plan, vocab)
            draft = np.array([ord(ch) for ch in text], dtype=np.int32)
            flags = np.zeros(n, dtype=np.uint8)
            forced = np.full(n, -1, dtype=np.int32)
            ok = owner.preview_plan(
                sess, draft, slot=0, first=1, flags=flags, forced=forced
            )
            assert ok is True
            assert np.all(flags == 1)
            # Reconstruct full bitmask from TP shards and compare against reference.
            owner_masks = owner.rank_views()[0]
            follower_masks = follower.rank_views()[0]
            ref = GrammarSession(plan, vocab)
            for k in range(n):
                assert ref.accept_token(int(draft[k]))
                ref_mask = ref._next_mask().numpy()[0]
                got_mask = np.concatenate(
                    [owner_masks[1 + k].numpy(), follower_masks[1 + k].numpy()]
                )
                assert np.array_equal(got_mask, ref_mask)
                assert int(forced[k]) == int(ref._anchor[3])

        # n > 7 must gracefully return False to trigger Python fallback.
        sess8 = GrammarSession(plan, vocab)
        draft8 = np.array([ord(ch) for ch in '{"abcdef'], dtype=np.int32)
        flags8 = np.zeros(8, dtype=np.uint8)
        forced8 = np.full(8, -1, dtype=np.int32)
        assert (
            owner.preview_plan(
                sess8, draft8, slot=0, first=1, flags=flags8, forced=forced8
            )
            is False
        )
    finally:
        if follower is not None:
            follower.close()
        owner.close()


def test_cpu_filtered_verify_negative_q_slot_and_wide_2d_stride():
    """CPU reference treats negative/OOB q_logits_slot_ids as Dirac matching CUDA."""
    vocab = 128
    # Target puts all mass on token 5 for step 0, and token 9 for step 1.
    target = torch.full((4, vocab), -40.0, dtype=torch.float32)
    target[0, 5] = 10.0
    target[1, 9] = 10.0
    target[2, 5] = 10.0
    target[3, 9] = 10.0

    # Q slab has slot 0 putting mass on token 5 and slot 1 putting mass on token 7.
    # For req 1 (draft=7, target=5), slot -1 Dirac has q[7]=1.0 -> reject -> token 5;
    # for 2D q_logits with slot=1, q[7]~1.0 -> reject -> token 5 as well.
    q_slab = torch.full((2, ops.DRAFT_BLOCK_SIZE, vocab), -40.0, dtype=torch.float32)
    q_slab[0, 0, 5] = 10.0
    q_slab[1, 0, 7] = 10.0

    query_spans = torch.tensor([[0, 2, 10], [2, 2, 10]], dtype=torch.int32)
    # Wide 7-column draft matrix (host verify width) paired with 5-step Q slab.
    drafts = torch.zeros((2, ops.MAX_VERIFY_SPEC_TOKENS), dtype=torch.int32)
    drafts[0, 0] = 5  # Host req q_slot=-1: Dirac q[5]=1, p[5]~1 -> accept
    drafts[1, 0] = 7  # Slot -1 Dirac q[7]=1, p[7]~0 -> reject -> token 5
    q_slots = torch.tensor([-1, -1], dtype=torch.int32)
    temps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    dtemps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    seeds = torch.tensor([123, 456], dtype=torch.int64)
    ctrs = torch.zeros((2,), dtype=torch.int64)
    acc = torch.full((2,), -1, dtype=torch.int32)
    nxt = torch.full((2,), -1, dtype=torch.int32)

    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=target,
        query_spans=query_spans,
        draft_tokens=drafts,
        accepted_counts_out=acc,
        next_tokens_out=nxt,
        temperatures=temps,
        draft_temperatures=dtemps,
        rng_seed=seeds,
        rng_counter=ctrs,
        q_logits=q_slab,
        q_logits_slot_ids=q_slots,
    )
    assert acc.tolist() == [1, 0]
    assert nxt.tolist() == [9, 5]

    # 2D q_logits with 7-column draft matrix uses stride 7 (rows >= B * 7 = 14).
    q_2d = torch.full((2 * drafts.shape[1], vocab), -40.0, dtype=torch.float32)
    q_2d[0] = q_slab[0, 0]
    q_2d[drafts.shape[1]] = q_slab[1, 0]
    acc2 = torch.full((2,), -1, dtype=torch.int32)
    nxt2 = torch.full((2,), -1, dtype=torch.int32)
    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=target,
        query_spans=query_spans,
        draft_tokens=drafts,
        accepted_counts_out=acc2,
        next_tokens_out=nxt2,
        temperatures=temps,
        draft_temperatures=dtemps,
        rng_seed=seeds,
        rng_counter=torch.zeros((2,), dtype=torch.int64),
        q_logits=q_2d,
        q_logits_slot_ids=None,
    )
    # Req 0 uses slot 0 (accept -> bonus 9); Req 1 uses slot 1 (reject -> token 5).
    assert acc2.tolist() == [1, 0]
    assert nxt2.tolist() == [9, 5]

    if CUDA_AVAILABLE and ops.has_native_op("verify_accept_filtered_step"):
        dev = torch.device("cuda:0")
        t_gpu = torch.full((4, VOCAB_FULL), -40.0, dtype=torch.float32, device=dev)
        t_gpu[0, 5] = 10.0
        t_gpu[1, 9] = 10.0
        t_gpu[2, 5] = 10.0
        t_gpu[3, 9] = 10.0
        q_gpu = torch.full(
            (2, ops.DRAFT_BLOCK_SIZE, VOCAB_FULL),
            -40.0,
            dtype=torch.float32,
            device=dev,
        )
        q_gpu[0, 0, 5] = 10.0
        q_gpu[1, 0, 3] = 10.0
        acc_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        nxt_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        verify_accept_filtered_step(
            hx_handle=-1,
            tp=1,
            target_logits=t_gpu,
            query_spans=query_spans.to(dev),
            draft_tokens=drafts.to(dev),
            device_req_count=torch.tensor([2], dtype=torch.int32, device=dev),
            temperatures=temps.to(dev),
            draft_temperatures=dtemps.to(dev),
            rng_seed=seeds.to(dev),
            rng_counter=torch.zeros((2,), dtype=torch.int64, device=dev),
            q_logits=q_gpu,
            q_logits_slot_ids=q_slots.to(dev),
            accepted_counts_out=acc_g,
            next_tokens_out=nxt_g,
        )
        torch.cuda.synchronize(dev)
        assert acc_g.cpu().tolist() == acc.tolist()
        assert nxt_g.cpu().tolist() == nxt.tolist()


def test_cpu_cuda_filtered_verify_2d_q_excess_capacity_parity():
    """2D q_logits with redundant capacity (B=2, draft_w=5, Q_rows=12) uses stride 5."""
    vocab = 128
    # Two requests with draft_w=5; 2D q_logits has 12 rows (> 2 * 5 = 10).
    # CUDA binding uses stride max_spec=5 so req 1 starts at row 5 (NOT row 6).
    q_2d = torch.full((12, vocab), -40.0, dtype=torch.float32)
    q_2d[0, 5] = 10.0  # req 0 step 0 -> token 5
    q_2d[5, 7] = 10.0  # req 1 step 0 at stride=5 -> token 7 (high q[7] -> reject)
    q_2d[6, 3] = 10.0  # row 6 (wrong stride=6) -> token 3 (low q[7] -> would accept!)

    target = torch.full((4, vocab), -40.0, dtype=torch.float32)
    target[0, 5] = 10.0
    target[1, 9] = 10.0
    target[2, 5] = 10.0
    target[3, 9] = 10.0

    query_spans = torch.tensor([[0, 2, 10], [2, 2, 10]], dtype=torch.int32)
    drafts = torch.zeros((2, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32)
    drafts[0, 0] = 5
    drafts[1, 0] = 7
    temps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    dtemps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    seeds = torch.tensor([111, 222], dtype=torch.int64)
    acc = torch.full((2,), -1, dtype=torch.int32)
    nxt = torch.full((2,), -1, dtype=torch.int32)

    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=target,
        query_spans=query_spans,
        draft_tokens=drafts,
        accepted_counts_out=acc,
        next_tokens_out=nxt,
        temperatures=temps,
        draft_temperatures=dtemps,
        rng_seed=seeds,
        rng_counter=torch.zeros((2,), dtype=torch.int64),
        q_logits=q_2d,
        q_logits_slot_ids=None,
    )
    # Req 1 reads row 5 (q[7]~1, p[7]~0 -> reject -> token 5), proving stride == 5.
    assert acc.tolist() == [1, 0]
    assert nxt.tolist() == [9, 5]

    if CUDA_AVAILABLE and ops.has_native_op("verify_accept_filtered_step"):
        dev = torch.device("cuda:0")
        t_gpu = torch.full((4, VOCAB_FULL), -40.0, dtype=torch.float32, device=dev)
        t_gpu[:, :vocab] = target.to(dev)
        q_gpu = torch.full((12, VOCAB_FULL), -40.0, dtype=torch.float32, device=dev)
        q_gpu[:, :vocab] = q_2d.to(dev)
        acc_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        nxt_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        verify_accept_filtered_step(
            hx_handle=-1,
            tp=1,
            target_logits=t_gpu,
            query_spans=query_spans.to(dev),
            draft_tokens=drafts.to(dev),
            device_req_count=torch.tensor([2], dtype=torch.int32, device=dev),
            temperatures=temps.to(dev),
            draft_temperatures=dtemps.to(dev),
            rng_seed=seeds.to(dev),
            rng_counter=torch.zeros((2,), dtype=torch.int64, device=dev),
            q_logits=q_gpu,
            q_logits_slot_ids=None,
            accepted_counts_out=acc_g,
            next_tokens_out=nxt_g,
        )
        torch.cuda.synchronize(dev)
        assert acc_g.cpu().tolist() == acc.tolist()
        assert nxt_g.cpu().tolist() == nxt.tolist()


def test_cpu_cuda_filtered_verify_2d_q_bonus_stride_and_capacity_check():
    """2D q_logits uses physical draft_tokens.shape[1] stride even with bonus col."""
    vocab = 128
    # B=2, draft_w=6 with draft_includes_bonus=True, Q_rows=12 (exact 2 * 6).
    # Physical stride must be 6 (NOT 6 - 1 = 5), so req 1 starts at row 6.
    q_2d = torch.full((12, vocab), -40.0, dtype=torch.float32)
    q_2d[0, 5] = 10.0  # req 0 step 0 -> token 5
    q_2d[5, 3] = 10.0  # row 5 (wrong stride=5) -> token 3 (low q[7] -> would accept!)
    q_2d[6, 7] = 10.0  # row 6 (true stride=6) -> token 7 (high q[7] -> reject)

    target = torch.full((4, vocab), -40.0, dtype=torch.float32)
    target[0, 5] = 10.0
    target[1, 9] = 10.0
    target[2, 5] = 10.0
    target[3, 9] = 10.0

    query_spans = torch.tensor([[0, 2, 10], [2, 2, 10]], dtype=torch.int32)
    drafts = torch.zeros((2, 6), dtype=torch.int32)
    drafts[0, 0] = 5
    drafts[1, 0] = 7
    temps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    dtemps = torch.tensor([1.0, 1.0], dtype=torch.float32)
    seeds = torch.tensor([111, 222], dtype=torch.int64)
    acc = torch.full((2,), -1, dtype=torch.int32)
    nxt = torch.full((2,), -1, dtype=torch.int32)

    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=target,
        query_spans=query_spans,
        draft_tokens=drafts,
        accepted_counts_out=acc,
        next_tokens_out=nxt,
        temperatures=temps,
        draft_temperatures=dtemps,
        rng_seed=seeds,
        rng_counter=torch.zeros((2,), dtype=torch.int64),
        q_logits=q_2d,
        q_logits_slot_ids=None,
        draft_includes_bonus=True,
    )
    assert acc.tolist() == [1, 0]
    assert nxt.tolist() == [9, 5]

    # Insufficient 2D rows (< B * draft_tokens.shape[1] = 12) must raise ValueError.
    with pytest.raises(ValueError, match="q_logits 2D rows"):
        ops.verify_accept_filtered(
            hx_handle=-1,
            tp=1,
            target_logits=target,
            query_spans=query_spans,
            draft_tokens=drafts,
            accepted_counts_out=acc.clone(),
            next_tokens_out=nxt.clone(),
            temperatures=temps,
            draft_temperatures=dtemps,
            rng_seed=seeds,
            rng_counter=torch.zeros((2,), dtype=torch.int64),
            q_logits=q_2d[:10],
            q_logits_slot_ids=None,
            draft_includes_bonus=True,
        )

    if CUDA_AVAILABLE and ops.has_native_op("verify_accept_filtered_step"):
        dev = torch.device("cuda:0")
        t_gpu = torch.full((4, VOCAB_FULL), -40.0, dtype=torch.float32, device=dev)
        t_gpu[:, :vocab] = target.to(dev)
        q_gpu = torch.full((12, VOCAB_FULL), -40.0, dtype=torch.float32, device=dev)
        q_gpu[:, :vocab] = q_2d.to(dev)
        acc_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        nxt_g = torch.full((2,), -1, dtype=torch.int32, device=dev)
        verify_accept_filtered_step(
            hx_handle=-1,
            tp=1,
            target_logits=t_gpu,
            query_spans=query_spans.to(dev),
            draft_tokens=drafts.to(dev),
            device_req_count=torch.tensor([2], dtype=torch.int32, device=dev),
            temperatures=temps.to(dev),
            draft_temperatures=dtemps.to(dev),
            rng_seed=seeds.to(dev),
            rng_counter=torch.zeros((2,), dtype=torch.int64, device=dev),
            q_logits=q_gpu,
            q_logits_slot_ids=None,
            accepted_counts_out=acc_g,
            next_tokens_out=nxt_g,
            draft_includes_bonus=True,
        )
        torch.cuda.synchronize(dev)
        assert acc_g.cpu().tolist() == acc.tolist()
        assert nxt_g.cpu().tolist() == nxt.tolist()
