# SPDX-License-Identifier: Apache-2.0
"""Numerical limits, buffer bounds and concurrent stream isolation on SM90a."""

from __future__ import annotations

import math
import threading

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.mla import _ref_mla_row, requires_sm90
from tests.keel.helpers.paged_mla import _build_realkv_div_case
from tests.keel.helpers.reference import (
    SWIGLU_LIMIT,
    H,
    _dequant_mxfp4_2d,
    _err_stats,
    _quant_fp8_k128_ref,
)
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


def _build_ragged_mla_case(
    long_kv: int,
    spans_list: list[int],
    ctx: int,
    tp_size: int,
    device: torch.device,
    seed: int,
):
    """Build a genuine ragged-span MLA Verify case using _build_realkv_div_case buffers."""
    B = len(spans_list)
    R_max = max(spans_list)
    kwargs, _, ref_meta = _build_realkv_div_case(
        long_kv=long_kv,
        B=B,
        R=R_max,
        ctx=ctx,
        tp_size=tp_size,
        device=device,
        overlap=0.65,
        seed=seed,
    )
    # Compact rows according to ragged spans_list while keeping per-row q/topk/spans intact.
    keep_rows = []
    spans_t = torch.zeros((B, 3), dtype=torch.int32, device=device)
    row_reqs = []
    cur_off = 0
    src_spans = kwargs["swa_metadata"].query_spans
    for req_i, r_len in enumerate(spans_list):
        base = req_i * R_max
        for loc in range(r_len):
            keep_rows.append(base + loc)
            row_reqs.append(req_i)
        spans_t[req_i, 0] = cur_off
        spans_t[req_i, 1] = r_len
        spans_t[req_i, 2] = src_spans[req_i, 2]
        cur_off += r_len
    keep_idx = torch.tensor(keep_rows, dtype=torch.long, device=device)
    T = len(keep_rows)

    rag_kwargs = dict(kwargs)
    rag_kwargs["q"] = kwargs["q"].index_select(0, keep_idx).contiguous()
    if kwargs.get("topk_positions") is not None:
        rag_kwargs["topk_positions"] = kwargs["topk_positions"].index_select(0, keep_idx).contiguous()
    if kwargs.get("topk_counts") is not None:
        rag_kwargs["topk_counts"] = kwargs["topk_counts"].index_select(0, keep_idx).contiguous()
    swa_meta = kwargs["swa_metadata"]
    swa_meta.query_spans = spans_t
    swa_meta.row_requests = torch.tensor(row_reqs, dtype=torch.int32, device=device)
    swa_meta.ragged_verify = True
    swa_meta.query_start_loc_cpu = None
    swa_meta.max_verify_qlen = 6
    out = torch.full((T, kwargs["q"].shape[1], 512), float("nan"), dtype=torch.bfloat16, device=device)
    rag_kwargs["output"] = out
    qsl = [0]
    for r_len in spans_list:
        qsl.append(qsl[-1] + r_len)
    return rag_kwargs, out, ref_meta, qsl


# ============================================================================
# Ragged 6-row Verify on SWA / Long-KV / Decode Shadow
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_ragged_6row_verify_swa_and_longkv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact counterexample: TP4 SWA B=27, T=135 with spans [6, 4, 5*25] must compute all 6 rows of req 0."""
    dev = torch.device("cuda:0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    spans = [6, 4] + [5] * 25  # B=27, T=135 (T // B == 5, but req 0 has 6 rows!)

    # Case A: TP4 SWA must process row 5 of request 0
    rag_kw, out, ref_meta, qsl = _build_ragged_mla_case(
        long_kv=ops.LONG_KV_NONE, spans_list=spans, ctx=4096, tp_size=4, device=dev, seed=22010
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    # swa_metadata.query_start_loc_cpu is None (static graph) with ragged_verify=True
    backend._dispatch(**rag_kw)
    torch.cuda.synchronize()

    assert torch.isfinite(out.float()).all(), "Ragged 6-row SWA produced non-finite output!"
    for loc_r in range(6):
        ref_row = _ref_mla_row(ref_meta, 0, loc_r)
        cos, _, rel = _err_stats(out[loc_r], ref_row)
        assert cos > 0.999 and rel < 0.04, f"SWA req0 row {loc_r} mismatch: cos={cos} rel={rel}"
    # Also check req 1 (4 rows) and req 26 (5 rows)
    for req_i, loc_r in [(1, 3), (26, 4)]:
        row = qsl[req_i] + loc_r
        ref_row = _ref_mla_row(ref_meta, req_i, loc_r)
        cos, _, rel = _err_stats(out[row], ref_row)
        assert cos > 0.999 and rel < 0.04, f"SWA req{req_i} row {loc_r} mismatch: cos={cos} rel={rel}"

    # Case B: TP8 Long-KV C2 ragged 6-row (B=10, T=50, spans=[6, 4, 5*8])
    spans8 = [6, 4] + [5] * 8
    rag_kw8, out8, ref_meta8, qsl8 = _build_ragged_mla_case(
        long_kv=ops.LONG_KV_C2, spans_list=spans8, ctx=16384, tp_size=8, device=dev, seed=22011
    )
    backend8 = Sm90NativeSparseMlaBackend(tp_size=8)
    backend8._dispatch(**rag_kw8)
    torch.cuda.synchronize()
    assert torch.isfinite(out8.float()).all()
    for loc_r in (0, 4, 5):
        ref_row = _ref_mla_row(ref_meta8, 0, loc_r)
        cos, _, rel = _err_stats(out8[loc_r], ref_row)
        assert cos > 0.999 and rel < 0.04, f"TP8 C2 req0 row {loc_r} mismatch: cos={cos} rel={rel}"


@pytest.mark.gpu
@requires_sm90
def test_decode_shadow_ragged_6row_and_static_graph_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode shadow on ragged Verify without qsl_cpu must force max_r >= 6 (HG2-6row), never HG1-5row."""
    dev = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)

    # Static-graph helper check: ragged_verify=True with qsl_cpu=None and T/B=5 must report max_r >= 6
    class _StubMeta:
        query_start_loc_cpu = None
        ragged_verify = True
        max_verify_qlen = 6

    b_eff, max_r = backend._resolve_decode_shadow_req_shape(
        mode=ops.MLA_MODE_VERIFY,
        num_rows=135,
        num_requests=27,
        swa_metadata=_StubMeta(),
    )
    assert b_eff == 27 and max_r >= 6, f"Expected max_r>=6 for ragged static graph, got {(b_eff, max_r)}"

    # End-to-end GPU check with decode shadow enabled and ragged [6, 4, 5*25]
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "1")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_HG", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_SPLITS", raising=False)
    spans = [6, 4] + [5] * 25
    rag_kw, out, ref_meta, _ = _build_ragged_mla_case(
        long_kv=ops.LONG_KV_C2, spans_list=spans, ctx=16384, tp_size=4, device=dev, seed=22012
    )
    rag_kw["topk_generation"] = 1
    backend._dispatch(**rag_kw)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    for loc_r in range(6):
        ref_row = _ref_mla_row(ref_meta, 0, loc_r)
        cos, _, rel = _err_stats(out[loc_r], ref_row)
        assert cos > 0.999 and rel < 0.04, f"Shadow ragged req0 row {loc_r}: cos={cos} rel={rel}"


# ============================================================================
# step_state_ops CTA reduction broadcast slot race
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_adaptive_verify_plan_cta_reduction() -> None:
    """Exact counterexample: B=8, K=5, 40 identical survivals=1.0, draft_budget=36 across many budgets."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, K = 8, 5
    max_rows = B * (K + 1)
    req_slot_ids = torch.arange(B, dtype=torch.int32, device=dev)
    device_requests = torch.tensor([B], dtype=torch.int32, device=dev)
    # Enable both kGatherFlagAdaptiveVerify (1<<5) and kGatherFlagComputeConfMass (1<<6)
    gather_flags = torch.tensor([(1 << 5) | (1 << 6)], dtype=torch.int32, device=dev)
    committed_tokens = torch.full((B,), 100, dtype=torch.int32, device=dev)
    min_survival_dev = torch.tensor([0.0], dtype=torch.float32, device=dev)

    query_spans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    row_requests = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
    positions_i32 = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
    device_rows = torch.zeros((1,), dtype=torch.int32, device=dev)
    seq_lens = torch.zeros((B,), dtype=torch.int32, device=dev)
    new_ends = torch.zeros((B,), dtype=torch.int32, device=dev)
    query_start_loc = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
    out_selected_k = torch.zeros((B,), dtype=torch.int32, device=dev)
    out_conf_mass = torch.zeros((2,), dtype=torch.int32, device=dev)

    # Identical survival=1.0 (every draft step tied at 1.0) with row_budget = B + draft_budget
    ws_conf_ones = torch.ones((B, K), dtype=torch.float32, device=dev)
    init_spans = torch.zeros((B, 3), dtype=torch.int32, device=dev)
    init_spans[:, 0] = torch.arange(B, dtype=torch.int32, device=dev) * (K + 1)
    init_spans[:, 1] = K + 1
    init_spans[:, 2] = 100
    for draft_budget in (0, 1, 8, 17, 35, 36, 40):
        row_budget_dev = torch.tensor([B + draft_budget], dtype=torch.int32, device=dev)
        for _ in range(10):
            query_spans.copy_(init_spans)
            ns.compute_adaptive_verify_plan(
                req_slot_ids, device_requests, gather_flags, ws_conf_ones, committed_tokens,
                row_budget_dev, min_survival_dev, query_spans, row_requests, positions_i32,
                device_rows, seq_lens, new_ends, query_start_loc,
                None, None, None, out_selected_k, -1, None, out_conf_mass, None,
            )
            torch.cuda.synchronize()
            sel = out_selected_k.cpu().tolist()
            tot_k = sum(sel)
            exp_k = min(draft_budget, B * K)
            assert tot_k == exp_k, f"budget={draft_budget}: expected total_k={exp_k}, got {tot_k} ({sel})"
            assert int(device_rows.item()) == B + exp_k
            assert int(query_start_loc[B].item()) == B + exp_k
            cm0 = int(out_conf_mass[0].item()) & 0xFFFFFFFF
            cm1 = int(out_conf_mass[1].item()) & 0xFFFFFFFF
            # m3 = top-(2*B) mass/B = 2.0, m4 = 3.0, m5 = 4.0, s5 = 1.0 (ten-thousandths)
            assert (cm0 & 0xFFFF) == 20000 and ((cm0 >> 16) & 0xFFFF) == 30000
            assert (cm1 & 0xFFFF) == 40000 and ((cm1 >> 16) & 0xFFFF) == 10000

    # Also test all-zero confidences with min_survival > 0 (exercises zero-mass branch)
    ws_conf_zero = torch.zeros((B, K), dtype=torch.float32, device=dev)
    min_surv_pos = torch.tensor([0.5], dtype=torch.float32, device=dev)
    row_budget_dev = torch.tensor([B + 36], dtype=torch.int32, device=dev)
    query_spans.copy_(init_spans)
    ns.compute_adaptive_verify_plan(
        req_slot_ids, device_requests, gather_flags, ws_conf_zero, committed_tokens,
        row_budget_dev, min_surv_pos, query_spans, row_requests, positions_i32,
        device_rows, seq_lens, new_ends, query_start_loc,
        None, None, None, out_selected_k, -1, None, out_conf_mass, None,
    )
    torch.cuda.synchronize()
    assert out_selected_k.sum().item() == 0
    assert int(device_rows.item()) == B


# ============================================================================
# Non-power-of-two rows_per_page cleanly rejected
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_non_pow2_rows_per_page_rejected() -> None:
    """MLA bindings must reject non-power-of-two rows_per_page (e.g. tokens_per_page=96 for C1)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    kwargs, out, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C1, B=1, R=2, ctx=1024, tp_size=4, device=dev, seed=22030
    )
    meta = kwargs["swa_metadata"]
    meta.tokens_per_page = 96  # C1 -> rpp = 96 (non-power-of-two!)
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    with pytest.raises(RuntimeError, match="power of two"):
        backend._dispatch(**kwargs)

    # Also check mla_build_fp8_shadow_kv and mla_gather_topk_union_shadow_kv directly
    lat_stride = kwargs["mla_cache"].stride(0)
    fp8_shadow = torch.empty((4, 96, 512), dtype=torch.uint8, device=dev)
    sc_shadow = torch.empty((4, 96, 16), dtype=torch.uint8, device=dev)
    req_offs = torch.empty((1,), dtype=torch.int32, device=dev)
    req_lens = torch.empty((1,), dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="power of two"):
        ns.mla_build_fp8_shadow_kv(
            kwargs["mla_cache"], lat_stride, meta.page_table, meta.page_counts,
            meta.committed_tokens, meta.query_spans, 96, 1,
            fp8_shadow, sc_shadow, req_offs, req_lens,
        )
    union_fp16 = torch.empty((1, 512, 512), dtype=torch.float16, device=dev)
    union_cnt = torch.empty((1,), dtype=torch.int32, device=dev)
    union_masks = torch.empty((1, 512), dtype=torch.uint8, device=dev)
    with pytest.raises(RuntimeError, match="power of two"):
        ns.mla_gather_topk_union_shadow_kv(
            kwargs["mla_cache"], lat_stride, meta.page_table, meta.page_counts,
            meta.committed_tokens, meta.query_spans, kwargs["topk_positions"], kwargs["topk_counts"],
            96, 1, 512, union_fp16, union_cnt, union_masks,
        )


# ============================================================================
# RoPE table upper-bound 0 <= pos < L guard
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_rope_upper_bound_guard() -> None:
    """pos == L and pos == -1 must never read past cos_sin_cache[L-1] or clamp active pos to row 0."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    L = 64
    torch.manual_seed(22040)
    ang = torch.randn((L, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()

    # 1. swa_rope_quant_insert: 3 rows -> [valid=5, invalid=L, invalid=-1]
    kv = torch.randn((3, 512), dtype=torch.bfloat16, device=dev)
    pos = torch.tensor([5, L, -1], dtype=torch.int32, device=dev)
    ring_cap = 32
    stride = ring_cap * 528
    rings = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    row_reqs = torch.tensor([0, 1, 1], dtype=torch.int32, device=dev)
    ns.swa_rope_quant_insert(kv, None, pos, cos_sin, rings, req_slots, row_reqs, ring_cap, stride, None)
    torch.cuda.synchronize()
    assert rings[0].any().item(), "Valid row 0 should write into ring 0"
    assert not rings[1].any().item(), "Out-of-bounds pos (L and -1) must skip ring 1 writes cleanly"

    # 2. draft_seed_norm_rope_quant_insert: [valid=3, invalid=L, invalid=-1]
    all_kv = torch.randn((3, 3, 512), dtype=torch.bfloat16, device=dev)
    nw = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    r0 = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    r1 = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    r2 = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    ns.draft_seed_norm_rope_quant_insert(
        all_kv, nw, nw, nw, 1e-6, pos, cos_sin, r0, r1, r2, req_slots, row_reqs, None, ring_cap, stride
    )
    torch.cuda.synchronize()
    assert r0[0].any().item() and not r0[1].any().item()

    # 3. attn_wqb_rope across all T regimes: T=1 (GEMV), T=8 (MMA), T=16 (WGMMA), T=64 (WGMMA/WS)
    q_rank, n_wqb, hd, nd = 1280, 8192, 512, 448
    wqb_raw = (torch.randn((n_wqb, q_rank), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sqb_raw = torch.randint(124, 128, (n_wqb // 32, q_rank // 32), dtype=torch.uint8, device=dev)
    wqb, sqb = ns.attn_prealign_e8m0_k128(wqb_raw, sqb_raw)
    for T in (1, 8, 16, 64):
        qr = torch.randn((T, q_rank), dtype=torch.bfloat16, device=dev) * 0.25
        p_t = torch.full((T,), 5, dtype=torch.int32, device=dev)
        p_t[0] = L  # out-of-bounds upper
        if T > 1:
            p_t[-1] = -1  # out-of-bounds negative
        q_out = ops.attn_wqb_rope(qr, wqb, sqb, p_t, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)
        torch.cuda.synchronize()
        assert torch.isfinite(q_out.float()).all()
        # Out-of-bounds rows must have RoPE channels zeroed (never clamped to row 0 or OOB garbage!)
        assert q_out[0, :, nd:].abs().max().item() == 0.0, f"T={T} pos=L RoPE tail must be zeroed"
        if T > 1:
            assert q_out[-1, :, nd:].abs().max().item() == 0.0, f"T={T} pos=-1 RoPE tail must be zeroed"
        if T > 2:
            # Valid row must have non-zero RoPE output
            assert q_out[1, :, nd:].abs().max().item() > 0.0

    # 4. indexer_q_rope_mxfp4_quant & indexer_k_norm_rope_mxfp4_store
    q_idx = torch.randn((3, 32, 128), dtype=torch.bfloat16, device=dev)
    w_idx = torch.ones((3, 32), dtype=torch.bfloat16, device=dev)
    q_u8, q_s, _ = ns.indexer_q_rope_mxfp4_quant(pos, q_idx, cos_sin, w_idx, 1.0, 1.0)
    torch.cuda.synchronize()
    # Invalid rows (1 and 2) have their RoPE channels (last 64 dims -> bytes 32..64) zeroed!
    assert q_u8[1, :, 32:].sum().item() == 0
    assert q_u8[2, :, 32:].sum().item() == 0
    assert q_u8[0, :, 32:].sum().item() > 0

    k_in = torch.randn((3, 128), dtype=torch.bfloat16, device=dev)
    knw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    k_cache = torch.zeros((2, 64, 68), dtype=torch.uint8, device=dev)
    slot_map = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    ns.indexer_k_norm_rope_mxfp4_store(k_in, pos, cos_sin, knw, 1e-6, k_cache, slot_map, 1, None)
    torch.cuda.synchronize()
    # Only slot 0 (valid pos=5) written; slots 1 and 2 (pos=L and pos=-1) untouched zero!
    k_data = k_cache.view(2, -1)[:, : 64 * 64].view(2, 64, 64)
    assert k_data[0, 0].any().item()
    assert not k_data[0, 1].any().item()
    assert not k_data[0, 2].any().item()


# ============================================================================
# Draft TP8 T=256 unprepared High-T activations + prepped guard
# ============================================================================


@pytest.mark.gpu
@requires_sm90
@pytest.mark.tp8
@pytest.mark.parametrize("T", [255, 256, 257])
def test_draft_tp8_t256_and_prepped_guard(T: int) -> None:
    """Draft MoE TP8 at T=255, 256, 257 (split router_prep + routed_prepped) must match FP32 ref."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22050 + T)
    E, K, TP, I = 128, 3, 8, 288
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.randint(123, 127, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(123, 127, (E, H, I // 32), dtype=torch.uint8, device=dev)
    b1_w13, b1_w2 = ns.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, TP)
    ns.moe_fp4_prepare(TP, max(T, 512), True)

    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.15
    gate_w = torch.randn((E, H), dtype=torch.bfloat16, device=dev) * 0.05

    # Split path without external prequantization at TP8.
    tw, tids = ns.moe_fp4_router_prep(x, gate_w, None, K, True, 1.5, "sqrtsoftplus")
    y_no_pq = ns.moe_fp4_routed_prepped(x, tw, tids, b1_w13, b1_w2, TP, E, None, None, None, True, False, 0, None, None, False)

    # Split path WITH external per-token FP8 prequant [T, H] + [T] scale (tests x_already_prepped guard!)
    xf = x.float()
    sc_pt = (xf.abs().amax(dim=-1).clamp(min=1e-10) / 448.0).contiguous()
    x_fp8_pt = (xf / sc_pt.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    tw2, tids2 = ns.moe_fp4_router_prep(
        x, gate_w, None, K, True, 1.5, "sqrtsoftplus", None, None, None, x_fp8_pt, sc_pt
    )
    y_pq = ns.moe_fp4_routed_prepped(
        x, tw2, tids2, b1_w13, b1_w2, TP, E, None, None, None, True, False, 0, x_fp8_pt, sc_pt, False
    )
    torch.cuda.synchronize()

    # Exact FP32 reference on 12 sampled rows
    sample_idx = torch.linspace(0, T - 1, steps=12, device=dev).long().unique()
    ref = torch.zeros((sample_idx.numel(), H), dtype=torch.float32, device=dev)
    x_s = x.index_select(0, sample_idx).float()
    ids_s = tids.index_select(0, sample_idx)
    tw_s = tw.index_select(0, sample_idx)
    for e in torch.unique(ids_s).tolist():
        ti, ki = torch.nonzero(ids_s == e, as_tuple=True)
        w13_e = _dequant_mxfp4_2d(w13[e], w13_s[e])
        w2_e = _dequant_mxfp4_2d(w2[e], w2_s[e])
        gu = x_s[ti] @ w13_e.t()
        g = gu[:, :I].clamp(max=SWIGLU_LIMIT)
        u = gu[:, I:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u * tw_s[ti, ki].unsqueeze(-1)
        ref.index_add_(0, ti, h @ w2_e.t())

    cos_no_pq, _, rel_no_pq = _err_stats(y_no_pq.index_select(0, sample_idx), ref)
    cos_pq, _, rel_pq = _err_stats(y_pq.index_select(0, sample_idx), ref)
    assert cos_no_pq > 0.99 and rel_no_pq < 0.18, f"Draft TP8 T={T} no_pq cos={cos_no_pq} rel={rel_no_pq}"
    assert cos_pq > 0.99 and rel_pq < 0.18, f"Draft TP8 T={T} pq cos={cos_pq} rel={rel_pq}"


# ============================================================================
# Verify bonus row 5th draft token penalty + span width validation
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_verify_bonus_row_5th_draft_penalty_and_span_validation() -> None:
    """Bonus row (offset=5) must apply presence penalty to draft token at j=4 (5th draft token)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 1024
    # B=1, K=5 -> 6 verify rows (0..5), token x=42 appears ONLY at draft index 4 (5th draft token)
    logits = torch.full((6, W), -10.0, dtype=torch.float32, device=dev)
    logits[5, 42] = 1.0
    logits[5, 43] = 0.5
    row_reqs = torch.zeros((6,), dtype=torch.int32, device=dev)
    query_spans = torch.tensor([[0, 6, 100]], dtype=torch.int32, device=dev)
    draft_tokens = torch.tensor([[10, 11, 12, 13, 42]], dtype=torch.int32, device=dev)
    presence = torch.tensor([1.0], dtype=torch.float32, device=dev)
    rep = torch.tensor([1.0], dtype=torch.float32, device=dev)
    freq = torch.tensor([0.0], dtype=torch.float32, device=dev)

    ns.apply_logits_mask_penalties_sharded(
        logits, 0, None, row_reqs, query_spans, draft_tokens, None,
        float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
    )
    torch.cuda.synchronize()
    assert abs(float(logits[5, 42].item()) - 0.0) < 1e-5, f"5th draft token was not penalized: {logits[5, 42].item()}"
    assert abs(float(logits[5, 43].item()) - 0.5) < 1e-5
    assert int(logits[5].argmax().item()) == 43

    # Inconsistent draft_tokens width (width=2 -> max 3 rows/req, but row_cap=4 for B=1) must be rejected
    bad_logits = torch.zeros((4, W), dtype=torch.float32, device=dev)
    bad_dt = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    bad_qs = torch.tensor([[0, 4, 100]], dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError):
        ns.apply_logits_mask_penalties_sharded(
            bad_logits, 0, None, torch.zeros((4,), dtype=torch.int32, device=dev), bad_qs, bad_dt, None,
            float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
        )


# ============================================================================
# Concurrent two-stream scratch / Stream-K isolation & WQB nullptr guard
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_concurrent_stream_scratch_isolation() -> None:
    """Concurrent multi-stream launches must never corrupt scratch/Stream-K partials or alias default stream."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22070)
    s_default = torch.cuda.default_stream(dev)
    s_side = torch.cuda.Stream(device=dev)

    # 1. WQB+RoPE on default stream (0) + side stream concurrently (exercises primary_stream_bound path)
    T = 24
    q_dim, n_wqb, hd, nd = 1280, 8192, 512, 448
    wqb, sqb = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_wqb, q_dim), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_wqb // 32, q_dim // 32), dtype=torch.uint8, device=dev),
    )
    ang = torch.randn((64, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    pos = torch.arange(T, dtype=torch.int32, device=dev)
    qr_a = torch.randn((T, q_dim), dtype=torch.bfloat16, device=dev) * 0.25
    qr_b = torch.randn((T, q_dim), dtype=torch.bfloat16, device=dev) * 0.25

    ref_a = ops.attn_wqb_rope(qr_a, wqb, sqb, pos, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)
    ref_b = ops.attn_wqb_rope(qr_b, wqb, sqb, pos, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)
    torch.cuda.synchronize()
    for _ in range(5):
        with torch.cuda.stream(s_default):
            out_a = ops.attn_wqb_rope(qr_a, wqb, sqb, pos, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)
        with torch.cuda.stream(s_side):
            out_b = ops.attn_wqb_rope(qr_b, wqb, sqb, pos, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)
        torch.cuda.synchronize()
        assert torch.equal(out_a, ref_a), "WQB default-stream corrupted under concurrent side stream"
        assert torch.equal(out_b, ref_b), "WQB side-stream corrupted under concurrent default stream"

    # 2. K5 Stream-K (T=24) & WO_AB Stream-K (T=160) on two concurrent streams
    n_k5, kv_dim = 1792, 512
    wk5, sk5 = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)
    x_a = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    x_b = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    k5_ref_a = ops.attn_k5_small_t(x_a, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
    k5_ref_b = ops.attn_k5_small_t(x_b, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
    torch.cuda.synchronize()
    for _ in range(5):
        with torch.cuda.stream(s_default):
            qa, kva = ops.attn_k5_small_t(x_a, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
        with torch.cuda.stream(s_side):
            qb, kvb = ops.attn_k5_small_t(x_b, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
        torch.cuda.synchronize()
        assert torch.equal(qa, k5_ref_a[0]) and torch.equal(kva, k5_ref_a[1])
        assert torch.equal(qb, k5_ref_b[0]) and torch.equal(kvb, k5_ref_b[1])

    # WO_AB Stream-K T=160
    T_wo = 160
    wa, sa = ns.attn_prealign_e8m0_k128(
        (torch.randn((2048, 4096), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (64, 128), dtype=torch.uint8, device=dev),
    )
    wb, sb = ns.attn_prealign_e8m0_k128(
        (torch.randn((H, 2048), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (H // 32, 64), dtype=torch.uint8, device=dev),
    )
    xw_a = torch.randn((T_wo, 16, 512), dtype=torch.bfloat16, device=dev) * 0.25
    xw_b = torch.randn((T_wo, 16, 512), dtype=torch.bfloat16, device=dev) * 0.25
    wo_ref_a = ops.attn_wo_ab_small_t(xw_a, wa, sa, wb, sb, out_fp32=False, act_blk128=True)
    wo_ref_b = ops.attn_wo_ab_small_t(xw_b, wa, sa, wb, sb, out_fp32=False, act_blk128=True)
    torch.cuda.synchronize()
    for _ in range(4):
        with torch.cuda.stream(s_default):
            wo_a = ops.attn_wo_ab_small_t(xw_a, wa, sa, wb, sb, out_fp32=False, act_blk128=True)
        with torch.cuda.stream(s_side):
            wo_b = ops.attn_wo_ab_small_t(xw_b, wa, sa, wb, sb, out_fp32=False, act_blk128=True)
        torch.cuda.synchronize()
        assert torch.equal(wo_a, wo_ref_a) and torch.equal(wo_b, wo_ref_b)

    # 3. SharedMLP prequant K128 on two concurrent streams
    T_mlp, I_mlp = 224, 576
    wgu, sgu = ns.attn_prealign_e8m0_k128(
        (torch.randn((2 * I_mlp, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (2 * I_mlp // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    wdn, sdn = ns.attn_prealign_e8m0_k128(
        (torch.randn((H, I_mlp), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (H // 32, I_mlp // 32), dtype=torch.uint8, device=dev),
    )
    xm_a_f8, xm_a_s = _quant_fp8_k128_ref(torch.randn((T_mlp, H), dtype=torch.bfloat16, device=dev) * 0.25)
    xm_b_f8, xm_b_s = _quant_fp8_k128_ref(torch.randn((T_mlp, H), dtype=torch.bfloat16, device=dev) * 0.25)
    mlp_ref_a = ns.moe_shared_mlp_prequant_k128(xm_a_f8, xm_a_s.view(torch.float32), wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False)
    mlp_ref_b = ns.moe_shared_mlp_prequant_k128(xm_b_f8, xm_b_s.view(torch.float32), wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False)
    torch.cuda.synchronize()
    for _ in range(4):
        with torch.cuda.stream(s_default):
            ma = ns.moe_shared_mlp_prequant_k128(xm_a_f8, xm_a_s.view(torch.float32), wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False)
        with torch.cuda.stream(s_side):
            mb = ns.moe_shared_mlp_prequant_k128(xm_b_f8, xm_b_s.view(torch.float32), wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False)
        torch.cuda.synchronize()
        assert torch.equal(ma, mlp_ref_a) and torch.equal(mb, mlp_ref_b)

    # 4. LM Head: CUDA graph capture on an unwarmed stream claims dedicated slot (never aliases slot 0),
    # and >8 concurrent distinct streams use isolated overflow slots cleanly.
    W_lm, T_lm = 16160, 16
    w_lm = torch.randn((W_lm, H), dtype=torch.bfloat16, device=dev) * 0.1
    nw_lm = torch.ones((H,), dtype=torch.bfloat16, device=dev)
    xs = [torch.randn((T_lm, H), dtype=torch.bfloat16, device=dev) * 0.2 for _ in range(10)]
    refs = [ns.rmsnorm_lm_head(xi, nw_lm, 1e-6, w_lm) for xi in xs]
    torch.cuda.synchronize()

    # Unwarmed stream capturing CUDA Graph claims reserved capture slot cleanly
    s_cap = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_cap):
        out_cg = ns.rmsnorm_lm_head(xs[0], nw_lm, 1e-6, w_lm)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, refs[0])

    # >8 concurrent distinct streams use isolated overflow slots cleanly
    streams = [torch.cuda.Stream(device=dev) for _ in range(10)]
    outs = [None] * 10
    for idx, (st, xi) in enumerate(zip(streams, xs)):
        with torch.cuda.stream(st):
            outs[idx] = ns.rmsnorm_lm_head(xi, nw_lm, 1e-6, w_lm)
    torch.cuda.synchronize()
    for idx in range(10):
        assert torch.equal(outs[idx], refs[idx]), f"LM head stream {idx} mismatch under >8 concurrent streams"

    # Even after >8 streams are active, another unwarmed capture stream gets isolated graph-pool scratch cleanly
    s_cap2 = torch.cuda.Stream(device=dev)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2, stream=s_cap2):
        out_cg2 = ns.rmsnorm_lm_head(xs[1], nw_lm, 1e-6, w_lm)
    g2.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg2, refs[1])


# ============================================================================
# TP2 W=65536 16-bit counter wrap & 131072 vocab validation
# ============================================================================


def _tp2_vocab65536_worker(rank: int, port: int, out_q) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank)
    ns = _native_ns()
    try:
        hx = int(ns.hx_create(rank, 2, 16, True))
        blob = ns.hx_export_blob(hx).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(2)]
        dist.all_gather(gathered, blob)
        ns.hx_import_blobs(hx, torch.cat(gathered, dim=0).cpu().contiguous())
        ns.hx_prepare(hx)
        dist.barrier()

        W = 65536  # V = 131072, exact 16-bit counter wrap point!
        # Counterexample: shard 0 all 0.0 (65536 ties), shard 1 all -10.0, top_k=129 (forces find_filtered_support)
        logits = torch.full((2, W), 0.0 if rank == 0 else -10.0, dtype=torch.float32, device=dev)
        # Row 1 puts a clear winner at token 131071 (rank 1 last token) to verify decode_exchange_token_strict
        if rank == 1:
            logits[1, W - 1] = 20.0
        temps = torch.tensor([1.0, 0.0], dtype=torch.float32, device=dev)
        top_k = torch.tensor([129, 0], dtype=torch.int32, device=dev)
        top_p = torch.tensor([1.0, 1.0], dtype=torch.float32, device=dev)
        min_p = torch.tensor([0.0, 0.0], dtype=torch.float32, device=dev)
        seeds = torch.tensor([42, 42], dtype=torch.int64, device=dev)
        ctrs = torch.zeros((2,), dtype=torch.int64, device=dev)
        pos = torch.zeros((2,), dtype=torch.int32, device=dev)
        toks_out = torch.full((2,), -99, dtype=torch.int32, device=dev)
        probs_out = torch.zeros((2, W), dtype=torch.float32, device=dev)

        ns.sample_decode_filtered_step(
            hx, 2, logits, None, None, temps, top_k, top_p, min_p,
            seeds, ctrs, pos, toks_out, probs_out,
        )
        torch.cuda.synchronize()
        nz = int((probs_out[0] > 0.0).sum().item())
        psum = float(probs_out[0].sum().item())
        out_q.put((rank, int(toks_out[0].item()), int(toks_out[1].item()), nz, psum))
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@requires_sm90
def test_vocab_131072_and_tp2_65536_counter_wrap() -> None:
    """TP1 V=131072 accepts 131071 and rejects V=131076; TP2 W=65536 handles 65536-tie shard without wrap."""
    ns = _native_ns()
    dev = torch.device("cuda:0")

    # TP1 V=131072 accepts token 131071
    logits = torch.full((1, 131072), -10.0, dtype=torch.float32, device=dev)
    logits[0, 131071] = 5.0
    toks = torch.full((1,), -99, dtype=torch.int32, device=dev)
    ns.sample_decode_filtered_step(
        -1, 1, logits, None, None, torch.tensor([0.0], device=dev), None, None, None, None, None, None, toks,
    )
    torch.cuda.synchronize()
    assert int(toks[0].item()) == 131071

    # V=131076 (> 2^17 exchange limit) cleanly rejected
    bad_logits = torch.zeros((1, 131076), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError):
        ns.sample_decode_filtered_step(
            -1, 1, bad_logits, None, None, torch.tensor([0.0], device=dev), None, None, None, None, None, None, toks,
        )

    if torch.cuda.device_count() >= 2:
        port = free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_tp2_vocab65536_worker, args=(port, q), nprocs=2, join=True)
        res = dict()
        for _ in range(2):
            r, t0, t1, nz, psum = q.get(timeout=60)
            res[r] = (t0, t1, nz, psum)
        # Shard 0 has 65536 ties at 0.0 and shard 1 has -10.0; top_k=129 keeps ALL 65536 ties at cutoff 0.0
        # without wrapping the 16-bit count and dropping shard 0.
        assert 0 <= res[0][0] < 65536, f"TP2 W=65536 counter wrap selected wrong token {res[0][0]}"
        assert res[0][0] == res[1][0]
        assert res[0][1] == 131071 and res[1][1] == 131071
        assert res[0][2] == 65536 and res[1][2] == 0, f"Expected 65536 nonzero on rank0 & 0 on rank1, got {res}"
        assert abs(res[0][3] - 1.0) < 1e-3 and abs(res[1][3]) < 1e-6


# ============================================================================
# Versionless inference-tensor QR in-place mutation no stale FP8 cache
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_inference_mode_qr_inplace_mutation_no_stale_cache() -> None:
    """Under torch.inference_mode(), qr.zero_() after K5 must produce zero WQB output (no stale FP8 handoff)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22090)
    T, q_dim, kv_dim, n_k5, n_wqb = 12, 1280, 512, 1792, 8192
    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    wk5, sk5 = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    wqb, sqb = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_wqb, q_dim), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_wqb // 32, q_dim // 32), dtype=torch.uint8, device=dev),
    )
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)
    pos = torch.arange(T, dtype=torch.int32, device=dev)
    ang = torch.randn((64, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()

    with torch.inference_mode():
        qr, _ = ops.attn_k5_small_t(x, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
        assert qr.abs().max().item() > 0.1
        qr.zero_()
        q_out = ops.attn_wqb_rope(qr, wqb, sqb, pos, cos_sin, head_dim=512, nope_dim=448, act_blk128=True)
        torch.cuda.synchronize()
        assert q_out.abs().max().item() == 0.0, f"Stale FP8 cache leaked in inference_mode: max={q_out.abs().max().item()}"


# ============================================================================
# Vectorized 16B/8B alignment checks & unaligned SWA ring fallback
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_vectorized_alignment_checks() -> None:
    """Misaligned BF16 views cleanly rejected; misaligned SWA ring stride / ragged offset works cleanly."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22100)
    T, q_dim, kv_dim, n_k5 = 12, 1280, 512, 1792
    wk5, sk5 = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)

    # Misaligned hidden_states (offset by 1 BF16 element = 2 bytes, NOT 16B aligned)
    buf = torch.randn((T * H + 1,), dtype=torch.bfloat16, device=dev)
    x_misaligned = buf[1:].view(T, H)
    assert (x_misaligned.data_ptr() % 16) != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ops.attn_k5_small_t(x_misaligned, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)

    # Misaligned SWA ring_stride_bytes = 33800 (% 16 == 8) on swa_rope_quant_insert -> exact vs aligned stride
    ring_cap = 64
    aligned_stride = ring_cap * 528       # 33792 (16B aligned)
    misaligned_stride = aligned_stride + 8  # 33800 (% 16 == 8)
    kv = torch.randn((4, 512), dtype=torch.bfloat16, device=dev)
    pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=dev)
    ang = torch.randn((16, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    row_reqs = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)

    rings_ok = torch.zeros((2, aligned_stride), dtype=torch.uint8, device=dev)
    rings_mis = torch.zeros((2, misaligned_stride), dtype=torch.uint8, device=dev)
    ns.swa_rope_quant_insert(kv, None, pos, cos_sin, rings_ok, req_slots, row_reqs, ring_cap, aligned_stride, None)
    ns.swa_rope_quant_insert(kv, None, pos, cos_sin, rings_mis, req_slots, row_reqs, ring_cap, misaligned_stride, None)
    torch.cuda.synchronize()
    assert torch.equal(rings_mis[:, :aligned_stride], rings_ok)

    # Misaligned ragged req_ring_byte_offsets (% 8 == 4) on mhc_attn_k5_small_t_swa -> exact vs aligned
    x_ok = torch.randn((4, H), dtype=torch.bfloat16, device=dev) * 0.25
    flat_ok = torch.zeros((2 * aligned_stride + 64,), dtype=torch.uint8, device=dev)
    flat_mis = torch.zeros((2 * aligned_stride + 64,), dtype=torch.uint8, device=dev)
    off_ok = torch.tensor([0, aligned_stride], dtype=torch.int64, device=dev)
    off_mis = torch.tensor([4, aligned_stride + 4], dtype=torch.int64, device=dev)
    caps = torch.tensor([ring_cap, ring_cap], dtype=torch.int32, device=dev)
    ns.mhc_attn_k5_small_t_swa(
        x_ok, wk5, sk5, qw, kvw, 1e-6, True, pos, cos_sin, flat_ok, req_slots, row_reqs,
        ring_cap, aligned_stride, None, off_ok, caps,
    )
    ns.mhc_attn_k5_small_t_swa(
        x_ok, wk5, sk5, qw, kvw, 1e-6, True, pos, cos_sin, flat_mis, req_slots, row_reqs,
        ring_cap, aligned_stride, None, off_mis, caps,
    )
    torch.cuda.synchronize()
    assert torch.equal(flat_mis[4 : 4 + aligned_stride], flat_ok[0:aligned_stride])
    assert torch.equal(flat_mis[aligned_stride + 4 : 2 * aligned_stride + 4], flat_ok[aligned_stride : 2 * aligned_stride])


# ============================================================================
# quantize_grouped_bf16_to_fp8 tail block wrong warp mask
# ============================================================================


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("D", [96, 160, 224])
def test_grouped_fp8_quant_tail_block_mask(D: int) -> None:
    """block_k=32 with num_blocks not a multiple of 4 (D=96->3, 160->5, 224->7) must match PyTorch ref."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22110 + D)
    T, G = 17, 2
    x = torch.randn((T, G, D), dtype=torch.bfloat16, device=dev) * 3.0
    # Put a large outlier specifically in the final partial tail block so a wrong mask leaks it to other lanes!
    x[:, :, -32:] *= 50.0
    fp8_q, sc_f32 = ns.quantize_grouped_bf16_to_fp8(x, 32, False)
    torch.cuda.synchronize()

    xf = x.float().view(T, G, D // 32, 32)
    deq = fp8_q.float().view(T, G, D // 32, 32) * sc_f32.unsqueeze(-1)
    # Check both regular blocks and the final tail block separately
    assert cosine_similarity(deq[:, :, :-1, :], xf[:, :, :-1, :]) > 0.995
    assert cosine_similarity(deq[:, :, -1, :], xf[:, :, -1, :]) > 0.995

    # Also verify tma_aligned_scales=True (packed UE8M0) on partial tail blocks
    fp8_q2, sc_tma = ns.quantize_grouped_bf16_to_fp8(x, 32, True)
    torch.cuda.synchronize()
    assert torch.equal(fp8_q2.view(torch.uint8), fp8_q.view(torch.uint8))


# ============================================================================
# MLA RowsS16 FMA Inf + Empty-mask sink=-inf / -FLT_MAX
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_mla_rows_s16_fma_inf_counterexample(monkeypatch: pytest.MonkeyPatch) -> None:
    """Single visible SWA key with Q=28672, K=16384 must stay finite (no FMA rounding +Inf)."""
    dev = torch.device("cuda:0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    kwargs, out, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_NONE, B=2, R=4, ctx=64, tp_size=4, device=dev, seed=22120
    )
    # Place huge Q=28672 and K=16384 in row 0 so Q*K * scale2 hits exact FMA rounding diff > 0
    kwargs["q"].fill_(28672.0)
    # SWA ring stores BF16-quantized FP8+UE8M0; fill with max representable positive FP8 (448 * 2^5 = 14336..16384)
    # E4M3 0x7E = 448.0, UE8M0 132 = 2^5 -> 448 * 32 = 14336; UE8M0 133 = 2^6 -> 448 * 64 = 28672
    rings = kwargs["swa_cache"]
    cap = kwargs["swa_metadata"].swa_ring_cap
    # Each ring entry is 512 FP8 bytes + 16 UE8M0 bytes (planar: [cap*512] data + [cap*16] scales)
    rings[:, : cap * 512].fill_(0x7E)
    rings[:, cap * 512 : cap * 528].fill_(133)
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), f"RowsS16 FMA produced Inf/NaN! finite={torch.isfinite(out.float()).float().mean()}"


@pytest.mark.gpu
@requires_sm90
def test_mla_empty_mask_sink_neg_inf_no_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty mask (0 visible keys) with sink=-inf and sink=-FLT_MAX must produce exact zeros, never NaN."""
    dev = torch.device("cuda:0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    for sink_val in (float("-inf"), -3.4028234663852886e38):
        for B, R in [(2, 4), (1, 1)]:  # (2,4)->RowsS16, (1,1)->SwapS16 split-reduce
            kwargs, out, _ = _build_realkv_div_case(
                long_kv=ops.LONG_KV_NONE, B=B, R=R, ctx=64, tp_size=4, device=dev, seed=22130 + B
            )
            kwargs["attn_sink"].fill_(sink_val)
            # Setting req_slot_ids=-1 produces empty SWA history & current rings (0 visible keys, m_run == -INF).
            kwargs["swa_metadata"].req_slot_ids.fill_(-1)
            out.fill_(1.0)
            backend = Sm90NativeSparseMlaBackend(tp_size=4)
            backend._dispatch(**kwargs)
            torch.cuda.synchronize()
            assert torch.isfinite(out.float()).all(), f"NaN/Inf on empty mask sink={sink_val} B={B} R={R}"
            assert out.abs().max().item() == 0.0, f"Expected exact zero on empty mask, got {out.abs().max().item()}"


# ============================================================================
# Sampling low-temp shift + Local top-k Verify boundary ties
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_sampling_low_temp_shift_no_collapse_or_inf_drop() -> None:
    """Tied max logits 24576 at temp=2^-16 must sample both ties; 1e35 at temp=1e-5 must not drop max."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 4096

    # Counterexample A: tied 24576.0 at IDs 10 and 20 with temp=2^-16 across 64 seeds
    for tk_val in (0, 2):  # 0 = unfiltered stochastic, 2 = filtered top_k=2
        logits = torch.full((64, W), -10.0, dtype=torch.float32, device=dev)
        logits[:, 10] = 24576.0
        logits[:, 20] = 24576.0
        temps = torch.full((64,), 2.0 ** -16, dtype=torch.float32, device=dev)
        top_k = torch.full((64,), tk_val, dtype=torch.int32, device=dev)
        top_p = torch.ones((64,), dtype=torch.float32, device=dev)
        min_p = torch.zeros((64,), dtype=torch.float32, device=dev)
        seeds = torch.arange(1, 65, dtype=torch.int64, device=dev)
        ctrs = torch.zeros((64,), dtype=torch.int64, device=dev)
        pos = torch.zeros((64,), dtype=torch.int32, device=dev)
        toks = torch.full((64,), -1, dtype=torch.int32, device=dev)
        ns.sample_decode_filtered_step(
            -1, 1, logits, None, None, temps, top_k, top_p, min_p, seeds, ctrs, pos, toks,
        )
        torch.cuda.synchronize()
        vals = toks.cpu().tolist()
        assert set(vals) == {10, 20}, f"tk={tk_val}: low-temp tie collapsed to {set(vals)}"

    # Counterexample B: logit 1e35 at token 7 with temp=1e-5 (1e35 / 1e-5 == +Inf without raw_max shift!)
    for tk_val in (0, 2, 200):  # unfiltered, fast top-k, and fallback find_filtered_support
        logits = torch.full((4, W), 0.0, dtype=torch.float32, device=dev)
        logits[:, 7] = 1e35
        temps = torch.full((4,), 1e-5, dtype=torch.float32, device=dev)
        top_k = torch.full((4,), tk_val, dtype=torch.int32, device=dev)
        top_p = torch.ones((4,), dtype=torch.float32, device=dev)
        min_p = torch.zeros((4,), dtype=torch.float32, device=dev)
        seeds = torch.arange(10, 14, dtype=torch.int64, device=dev)
        ctrs = torch.zeros((4,), dtype=torch.int64, device=dev)
        pos = torch.zeros((4,), dtype=torch.int32, device=dev)
        toks = torch.full((4,), -1, dtype=torch.int32, device=dev)
        ns.sample_decode_filtered_step(
            -1, 1, logits, None, None, temps, top_k, top_p, min_p, seeds, ctrs, pos, toks,
        )
        torch.cuda.synchronize()
        assert all(t == 7 for t in toks.cpu().tolist()), f"tk={tk_val}: extreme 1e35 logit dropped -> {toks.cpu().tolist()}"


@pytest.mark.gpu
@requires_sm90
def test_local_topk_verify_boundary_tie_and_low_temp() -> None:
    """verify_accept_from_local_topk preserves 3-way tie at top_k=2 AND handles low-temp 24576 tie."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, local_k = 120, 8

    # 1. top_k=2, top_p=1.0, temp=1.0, 3 tied max tokens {10, 20, 30} -> all 3 must be sampled!
    local_vals = torch.full((B, local_k), -5.0, dtype=torch.float32, device=dev)
    local_ids = torch.arange(local_k, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1).contiguous()
    local_vals[:, 0] = 5.0
    local_vals[:, 1] = 5.0
    local_vals[:, 2] = 5.0
    local_ids[:, 0] = 10
    local_ids[:, 1] = 20
    local_ids[:, 2] = 30
    query_spans = torch.stack([torch.arange(B, dtype=torch.int32, device=dev),
                               torch.ones((B,), dtype=torch.int32, device=dev),
                               torch.zeros((B,), dtype=torch.int32, device=dev)], dim=-1).contiguous()
    draft_tokens = torch.zeros((B, 1), dtype=torch.int32, device=dev)
    temps = torch.ones((B,), dtype=torch.float32, device=dev)
    top_k = torch.full((B,), 2, dtype=torch.int32, device=dev)
    top_p = torch.ones((B,), dtype=torch.float32, device=dev)
    min_p = torch.zeros((B,), dtype=torch.float32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc_out = torch.zeros((B,), dtype=torch.int32, device=dev)
    tok_out = torch.full((B,), -1, dtype=torch.int32, device=dev)

    ns.verify_accept_from_local_topk(
        -1, 1, local_vals, local_ids, query_spans, draft_tokens, None,
        temps, top_k, top_p, min_p, seeds, ctrs, acc_out, tok_out,
    )
    torch.cuda.synchronize()
    sampled = set(tok_out.cpu().tolist())
    assert sampled == {10, 20, 30}, f"Boundary tie at top_k=2 truncated: sampled={sampled}"

    # 2. verify_accept_from_local_topk: tied 24576 at temp=2^-16 + extreme 1e35 at temp=1e-5
    local_vals_lt = torch.full((B, local_k), -5.0, dtype=torch.float32, device=dev)
    local_vals_lt[:, 0] = 24576.0
    local_vals_lt[:, 1] = 24576.0
    temps_lt = torch.full((B,), 2.0 ** -16, dtype=torch.float32, device=dev)
    ctrs.zero_()
    ns.verify_accept_from_local_topk(
        -1, 1, local_vals_lt, local_ids, query_spans, draft_tokens, None,
        temps_lt, top_k, top_p, min_p, seeds, ctrs, acc_out, tok_out,
    )
    torch.cuda.synchronize()
    assert set(tok_out.cpu().tolist()) == {10, 20}


# ============================================================================
# Indexer FoldTable exp-diff 9..12 E4M3FN subnormal preservation
# ============================================================================


@pytest.mark.gpu
@requires_sm90
def test_indexer_exp_diff_9_to_12_subnormals() -> None:
    """MXFP4 K groups with scale diff 9..12 must contribute non-zero E4M3FN subnormals (not flushed at 9)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    rpp = 64
    num_pages = 16  # 1024 positions (> 512 so topk=512 selects only top half!)
    k_cache = torch.zeros((num_pages, rpp * 68), dtype=torch.uint8, device=dev)
    k_data = k_cache[:, : rpp * 64].view(num_pages, rpp, 64)
    k_scales = k_cache[:, rpp * 64 :].view(num_pages, rpp, 4)

    # All keys start with zero data except 4 test keys at positions 1000..1003 with:
    # - group 0: scale=127 (emax), nibble=0.0 (zero data -> forces emax=127 without adding dot product)
    # - group 1: scale=127-diff (diff=9, 10, 11, 12), nibbles=+6.0 (0x77)
    # Query has group 0 = 0, group 1 = +6.0 (0x77), scale = 127.
    # For diff in {9, 10, 11, 12}, 6 * 2^-diff rounds to non-zero E4M3FN subnormal ({6, 3, 2, 1} * 2^-9),
    # so these 4 positions must have strictly positive score and beat all zero-score keys!
    test_positions = [(1000, 9), (1001, 10), (1002, 11), (1003, 12)]
    for pos_i, diff in test_positions:
        pg, off = pos_i // rpp, pos_i % rpp
        k_scales[pg, off, 0] = 127
        k_scales[pg, off, 1] = 127 - diff
        k_data[pg, off, 0:16] = 0x00     # group 0 = 0.0
        k_data[pg, off, 16:32] = 0x77    # group 1 = +6.0
    k_cache = k_cache.contiguous()

    q_u8 = torch.zeros((1, 32, 64), dtype=torch.uint8, device=dev)
    q_u8[:, :, 16:32] = 0x77
    q_s = torch.full((1, 32, 4), 127, dtype=torch.uint8, device=dev)
    w_f = torch.ones((1, 32), dtype=torch.float32, device=dev)
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    rr = torch.zeros((1,), dtype=torch.int32, device=dev)
    rl = torch.tensor([num_pages * rpp], dtype=torch.int32, device=dev)
    tk = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ws = torch.empty((16 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    ns.indexer_full_scan(
        q_u8, q_s, w_f, k_cache, pt, rr, rl, tk, None, rpp, 8, num_pages * rpp, ws, None, None, False, 1,
    )
    torch.cuda.synchronize()
    found = set(tk[0].tolist())
    for pos_i, diff in test_positions:
        assert pos_i in found, f"Indexer flushed exp-diff={diff} subnormal key {pos_i} to zero!"




@pytest.mark.gpu
@requires_sm90
def test_static_graph_ragged_width4_5row_req0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce ragged spans: StaticGraphStepBuffers verify_width=4, ragged_verify=True,
    B=128, [5, 3, 4*126] on TP8 SWA and TP4 Long-KV Decode Shadow auto (must compute row 4 of req 0!)."""
    from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
    from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers

    dev = torch.device("cuda:0")
    cfg = DeepSeekV41Config.from_dict({
        "vocab_size": 129280,
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "compress_ratios": [0, 0, 1, 2],
        "kv_source_layer_ids": [2, 3],
        "index_source_layer_ids": [2, 3],
        "max_position_embeddings": 4096,
    })

    class _MinWorkspace:
        device = dev
        max_seqs = 256
        max_pages_cap = 64
        swa_ring_cap = 128
        swa_ring_stride_bytes = ops.align_up(128 * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
        _slot_pt_version = 0

    bufs = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=128,
        cfg=cfg,
        workspace=_MinWorkspace(),
        ctx_regime=0,
        stochastic=False,
        verify_width=4,
        ragged_verify=True,
    )
    assert bufs.verify_width == 4
    assert bufs.ragged_verify is True
    assert bufs.step_meta.swa_metadata.max_verify_qlen == ops.DRAFT_BLOCK_SIZE + 1, (
        f"Static ragged Verify must report DRAFT_BLOCK_SIZE+1, got {bufs.step_meta.swa_metadata.max_verify_qlen}"
    )

    spans = [5, 3] + [4] * 126  # B=128, T=512, sentinel req 128 -> B_cap=129, ceil(512/129)=4

    # Case A: TP8 SWA with StaticGraph-like metadata (all-zero query_start_loc_cpu, max_verify_qlen=4 forced!)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    rag_kw, out, ref_meta, qsl = _build_ragged_mla_case(
        long_kv=ops.LONG_KV_NONE, spans_list=spans, ctx=256, tp_size=8, device=dev, seed=22201
    )
    swa_meta = rag_kw["swa_metadata"]
    # Add sentinel request row (129 total requests, matching StaticGraphStepBuffers req_cap=B+1)
    swa_meta.query_spans = torch.cat(
        [swa_meta.query_spans, torch.zeros((1, 3), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta.req_slot_ids = torch.cat(
        [swa_meta.req_slot_ids, torch.tensor([-1], dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta.swa_early_valid_begin = torch.cat(
        [swa_meta.swa_early_valid_begin, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta.swa_early_valid_end = torch.cat(
        [swa_meta.swa_early_valid_end, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta.query_start_loc_cpu = torch.zeros((130,), dtype=torch.int32)
    swa_meta.ragged_verify = True
    swa_meta.max_verify_qlen = 4  # Even if caller passes bucket width 4, mla_kernels must clamp up!
    backend8 = Sm90NativeSparseMlaBackend(tp_size=8)
    backend8._dispatch(**rag_kw)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), "TP8 static ragged width=4 skipped req0 row 4!"
    for loc_r in range(5):
        ref_row = _ref_mla_row(ref_meta, 0, loc_r)
        cos, _, rel = _err_stats(out[loc_r], ref_row)
        assert cos > 0.999 and rel < 0.04, f"TP8 SWA width=4 req0 row {loc_r}: cos={cos} rel={rel}"

    # Case B: TP4 Long-KV C2 with Decode Shadow auto (must not select 4-row HG1!)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "auto")
    rag_kw4, out4, ref_meta4, _ = _build_ragged_mla_case(
        long_kv=ops.LONG_KV_C2, spans_list=spans, ctx=2048, tp_size=4, device=dev, seed=22202
    )
    swa_meta4 = rag_kw4["swa_metadata"]
    swa_meta4.query_spans = torch.cat(
        [swa_meta4.query_spans, torch.zeros((1, 3), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.req_slot_ids = torch.cat(
        [swa_meta4.req_slot_ids, torch.tensor([-1], dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.page_table = torch.cat(
        [swa_meta4.page_table, torch.full((1, swa_meta4.page_table.shape[1]), -1, dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.page_counts = torch.cat(
        [swa_meta4.page_counts, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.committed_tokens = torch.cat(
        [swa_meta4.committed_tokens, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.swa_early_valid_begin = torch.cat(
        [swa_meta4.swa_early_valid_begin, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.swa_early_valid_end = torch.cat(
        [swa_meta4.swa_early_valid_end, torch.zeros((1,), dtype=torch.int32, device=dev)], dim=0
    ).contiguous()
    swa_meta4.query_start_loc_cpu = torch.zeros((130,), dtype=torch.int32)
    swa_meta4.ragged_verify = True
    swa_meta4.max_verify_qlen = 4
    rag_kw4["topk_generation"] = 1
    backend4 = Sm90NativeSparseMlaBackend(tp_size=4)
    backend4._dispatch(**rag_kw4)
    torch.cuda.synchronize()
    assert torch.isfinite(out4.float()).all(), "TP4 shadow auto width=4 skipped req0 row 4!"
    for loc_r in range(5):
        ref_row = _ref_mla_row(ref_meta4, 0, loc_r)
        cos, _, rel = _err_stats(out4[loc_r], ref_row)
        assert cos > 0.999 and rel < 0.04, f"TP4 C2 shadow width=4 req0 row {loc_r}: cos={cos} rel={rel}"


@pytest.mark.gpu
@requires_sm90
def test_direct_launch_page_param_validation() -> None:
    """Invalid compress_ratio=3 or non-pow2 rpp=96 must be rejected across prefill & shadow entries."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    kwargs, _, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C1, B=1, R=2, ctx=1024, tp_size=4, device=dev, seed=22203
    )
    meta = kwargs["swa_metadata"]
    lat_stride = kwargs["mla_cache"].stride(0)
    union_fp16 = torch.empty((512, 512), dtype=torch.float16, device=dev)
    union_cnt = torch.empty((1,), dtype=torch.int32, device=dev)
    union_masks = torch.empty((512,), dtype=torch.uint8, device=dev)
    # compress_ratio=3 (non-1/2) must be rejected cleanly
    with pytest.raises(RuntimeError, match="compress_ratio"):
        ns.mla_gather_topk_union_shadow_kv(
            kwargs["mla_cache"], lat_stride, meta.page_table, meta.page_counts,
            meta.committed_tokens, meta.query_spans, kwargs["topk_positions"], kwargs["topk_counts"],
            64, 3, 512, union_fp16, union_cnt, union_masks,
        )
    fp8_shadow = torch.empty((4, 64, 512), dtype=torch.uint8, device=dev)
    sc_shadow = torch.empty((4, 64, 16), dtype=torch.uint8, device=dev)
    req_offs = torch.empty((1,), dtype=torch.int32, device=dev)
    req_lens = torch.empty((1,), dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="compress_ratio"):
        ns.mla_build_fp8_shadow_kv(
            kwargs["mla_cache"], lat_stride, meta.page_table, meta.page_counts,
            meta.committed_tokens, meta.query_spans, 64, 3,
            fp8_shadow, sc_shadow, req_offs, req_lens,
        )
    # Prefill with C1 tokens_per_page=96 (non-power-of-two) must be rejected
    meta.tokens_per_page = 96
    kwargs["mode"] = ops.MLA_MODE_PREFILL
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    with pytest.raises(RuntimeError, match="power of two"):
        backend._dispatch(**kwargs)


def _philox4x32_10_u0(c0: int, c1: int, c2: int, c3: int, seed: int) -> float:
    """Exact mirror of sample_contract.h philox4x32_10 + uniform_from_word(v[0])."""
    mask32 = 0xFFFFFFFF
    k0 = seed & mask32
    k1 = (seed >> 32) & mask32
    c0 &= mask32
    c1 &= mask32
    c2 &= mask32
    c3 &= mask32
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        hi0, lo0 = (p0 >> 32) & mask32, p0 & mask32
        hi1, lo1 = (p1 >> 32) & mask32, p1 & mask32
        c0 = (hi1 ^ c1 ^ k0) & mask32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & mask32
        c3 = lo0
        k0 = (k0 + 0x9E3779B9) & mask32
        k1 = (k1 + 0xBB67AE85) & mask32
    return ((c0 >> 9) + 0.5) * (2.0 ** -23)


def _trap_worker(mode: str, with_dev_rc: bool, result_q) -> None:
    """Isolated CUDA process verifying valid replay succeeds and device __trap() fires on illegal span."""
    phase = "init"
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        W = 1024
        logits = torch.zeros((6, W), dtype=torch.float32, device=dev)
        logits[2, 11] = 2.0
        logits[5, 13] = 2.0
        row_reqs = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device=dev)
        query_spans = torch.tensor([[0, 3, 100], [3, 3, 100]], dtype=torch.int32, device=dev)
        draft_tokens = torch.tensor([[10, 11], [12, 13]], dtype=torch.int32, device=dev)
        rep = torch.ones((2,), dtype=torch.float32, device=dev)
        presence = torch.ones((2,), dtype=torch.float32, device=dev)
        freq = torch.zeros((2,), dtype=torch.float32, device=dev)
        dev_rc = torch.tensor([6], dtype=torch.int32, device=dev) if with_dev_rc else None

        if mode == "eager":
            phase = "eager_illegal"
            row_reqs.copy_(torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32, device=dev))
            query_spans.copy_(torch.tensor([[0, 4, 100], [4, 2, 100]], dtype=torch.int32, device=dev))
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, dev_rc, row_reqs, query_spans, draft_tokens, None,
                float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
            return

        # CUDA Graph capture on valid [3, 3], verify a valid replay first, then mutate to illegal [4, 2].
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        phase = "warmup"
        with torch.cuda.stream(s):
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, dev_rc, row_reqs, query_spans, draft_tokens, None,
                float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
            )
        s.synchronize()
        phase = "capture"
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, dev_rc, row_reqs, query_spans, draft_tokens, None,
                float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
            )
        s.synchronize()

        phase = "valid_replay"
        with torch.cuda.stream(s):
            logits.zero_()
            logits[2, 11] = 2.0
            logits[5, 13] = 2.0
            g.replay()
        s.synchronize()
        if abs(float(logits[2, 11].item()) - 1.0) >= 1e-5 or abs(float(logits[5, 13].item()) - 1.0) >= 1e-5:
            result_q.put(("bad_valid_replay", phase, f"got {logits[2, 11].item()}, {logits[5, 13].item()}"))
            return

        phase = "illegal_replay"
        with torch.cuda.stream(s):
            row_reqs.copy_(torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int32, device=dev))
            query_spans.copy_(torch.tensor([[0, 4, 100], [4, 2, 100]], dtype=torch.int32, device=dev))
            g.replay()
        s.synchronize()
        result_q.put(("ok", phase, ""))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", phase, repr(exc)))


@pytest.mark.gpu
@requires_sm90
def test_per_request_span_width_rejection() -> None:
    """Per-request span > 1 + min(5, draft_width) must trap on device in both eager and CUDA Graph replay
    (with and without device_row_count), after verifying valid replay succeeds."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 1024
    logits = torch.zeros((6, W), dtype=torch.float32, device=dev)
    logits[2, 11] = 2.0
    logits[5, 13] = 2.0
    row_reqs = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device=dev)
    query_spans = torch.tensor([[0, 3, 100], [3, 3, 100]], dtype=torch.int32, device=dev)
    draft_tokens = torch.tensor([[10, 11], [12, 13]], dtype=torch.int32, device=dev)
    rep = torch.ones((2,), dtype=torch.float32, device=dev)
    presence = torch.ones((2,), dtype=torch.float32, device=dev)
    freq = torch.zeros((2,), dtype=torch.float32, device=dev)
    dev_rc = torch.tensor([6], dtype=torch.int32, device=dev)
    for rc_arg in (None, dev_rc):
        l_copy = logits.clone()
        ns.apply_logits_mask_penalties_sharded(
            l_copy, 0, rc_arg, row_reqs, query_spans, draft_tokens, None,
            float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
        )
        torch.cuda.synchronize()
        assert abs(float(l_copy[2, 11].item()) - 1.0) < 1e-5
        assert abs(float(l_copy[5, 13].item()) - 1.0) < 1e-5

    ctx = mp.get_context("spawn")
    for mode, expected_phase in (("eager", "eager_illegal"), ("graph_replay", "illegal_replay")):
        for with_dev_rc in (False, True):
            q = ctx.Queue()
            p = ctx.Process(target=_trap_worker, args=(mode, with_dev_rc, q))
            p.start()
            p.join(timeout=60)
            assert p.exitcode is not None, f"Trap worker timed out for mode={mode}, dev_rc={with_dev_rc}"
            assert not q.empty(), (
                f"Trap worker produced no phase result (exitcode={p.exitcode}, mode={mode}, dev_rc={with_dev_rc})"
            )
            status, phase, msg = q.get_nowait()
            assert status == "err" and phase == expected_phase, (
                f"Unexpected trap result mode={mode} dev_rc={with_dev_rc}: status={status} phase={phase} msg={msg}"
            )
            assert any(
                k in msg.lower()
                for k in (
                    "illegal instruction",
                    "trap",
                    "device-side assert",
                    "unspecified launch failure",
                    "cuda_error_launch_failed",
                )
            ), f"Expected device trap error (mode={mode}, dev_rc={with_dev_rc}), got: {msg}"


@pytest.mark.gpu
@requires_sm90
def test_concurrent_multi_graph_replay_and_eager_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same-stream capture + UNSYNCHRONIZED concurrent multi-stream replay across K5, WQB, WO_AB GEMV,
    SharedMLP, LM Head; plus eager cross-template K5, TP1 filtered Verify, and shadow dedup_union."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22207)

    s_cap = torch.cuda.Stream(device=dev)
    s_a = torch.cuda.Stream(device=dev)
    s_b = torch.cuda.Stream(device=dev)

    # 1. Capture two independent graphs on the SAME stream s_cap (different pools), replay concurrently on s_a & s_b!
    T = 24
    q_dim, kv_dim, n_k5, n_wqb = 1280, 512, 1792, 8192
    wk5, sk5 = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    wqb, sqb = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_wqb, q_dim), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_wqb // 32, q_dim // 32), dtype=torch.uint8, device=dev),
    )
    wa, sa = ns.attn_prealign_e8m0_k128(
        (torch.randn((2048, 4096), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (64, 128), dtype=torch.uint8, device=dev),
    )
    wb, sb = ns.attn_prealign_e8m0_k128(
        (torch.randn((H, 2048), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (H // 32, 64), dtype=torch.uint8, device=dev),
    )
    I_mlp = 576
    wgu, sgu = ns.attn_prealign_e8m0_k128(
        (torch.randn((2 * I_mlp, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (2 * I_mlp // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    wdn, sdn = ns.attn_prealign_e8m0_k128(
        (torch.randn((H, I_mlp), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (H // 32, I_mlp // 32), dtype=torch.uint8, device=dev),
    )
    w_lm = torch.randn((16160, H), dtype=torch.bfloat16, device=dev) * 0.1
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)
    nw_lm = torch.ones((H,), dtype=torch.bfloat16, device=dev)
    ang = torch.randn((64, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    pos = torch.arange(T, dtype=torch.int32, device=dev)

    x_a = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    x_b = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    # The TP4 WO weights project two groups of eight heads per token.
    wo_a_in = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=dev) * 0.25
    wo_b_in = torch.randn((2, 16, 512), dtype=torch.bfloat16, device=dev) * 0.25
    mlp_a_in = torch.randn((8, H), dtype=torch.bfloat16, device=dev) * 0.25
    mlp_b_in = torch.randn((8, H), dtype=torch.bfloat16, device=dev) * 0.25
    lm_a_in = torch.randn((16, H), dtype=torch.bfloat16, device=dev) * 0.2
    lm_b_in = torch.randn((16, H), dtype=torch.bfloat16, device=dev) * 0.2

    def _run_bundle(x_in, wo_in, mlp_in, lm_in):
        qr, kv = ops.attn_k5_small_t(x_in, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
        q = ops.attn_wqb_rope(qr, wqb, sqb, pos, cos_sin, head_dim=512, nope_dim=448, act_blk128=True)
        wo = ops.attn_wo_ab_small_t(wo_in, wa, sa, wb, sb, out_fp32=False, act_blk128=True)
        mlp = ns.moe_shared_mlp_small_t(mlp_in, wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False)
        lm = ns.rmsnorm_lm_head(lm_in, nw_lm, 1e-6, w_lm)
        return qr, kv, q, wo, mlp, lm

    # Warm up on the capture stream after the input producers finish.
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        ref_a = _run_bundle(x_a, wo_a_in, mlp_a_in, lm_a_in)
        ref_b = _run_bundle(x_b, wo_b_in, mlp_b_in, lm_b_in)
    torch.cuda.synchronize()
    assert torch.isfinite(ref_a[3]).all() and torch.isfinite(ref_b[3]).all()

    g1 = torch.cuda.CUDAGraph()
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, stream=s_cap):
        cg_a = _run_bundle(x_a, wo_a_in, mlp_a_in, lm_a_in)
    with torch.cuda.graph(g2, stream=s_cap):
        cg_b = _run_bundle(x_b, wo_b_in, mlp_b_in, lm_b_in)
    torch.cuda.synchronize()

    # Concurrent replay on two independent streams s_a and s_b WITHOUT any sync between them!
    for _ in range(10):
        with torch.cuda.stream(s_a):
            g1.replay()
        with torch.cuda.stream(s_b):
            g2.replay()
        torch.cuda.synchronize()
        for idx, (oa, ra, ob, rb) in enumerate(zip(cg_a, ref_a, cg_b, ref_b)):
            assert torch.equal(oa, ra), f"Concurrent graph replay corrupted graph A output[{idx}]"
            assert torch.equal(ob, rb), f"Concurrent graph replay corrupted graph B output[{idx}]"

    # 2. Pure eager K5 cross-template race: T=64 E8M0 vs FP32 scales concurrently on two streams
    x64_a = torch.randn((64, H), dtype=torch.bfloat16, device=dev) * 0.25
    x64_b = torch.randn((64, H), dtype=torch.bfloat16, device=dev) * 0.25
    wk5_raw = (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sk5_e8 = torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev)
    k5_e8_ref = ops.attn_k5_small_t(x64_a, wk5_raw, sk5_e8, qw, kvw, rms_eps=1e-6, act_blk128=True)
    k5_f32_ref = ops.attn_k5_small_t(x64_b, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
    torch.cuda.synchronize()
    for _ in range(5):
        with torch.cuda.stream(s_a):
            oa_q, oa_kv = ops.attn_k5_small_t(x64_a, wk5_raw, sk5_e8, qw, kvw, rms_eps=1e-6, act_blk128=True)
        with torch.cuda.stream(s_b):
            ob_q, ob_kv = ops.attn_k5_small_t(x64_b, wk5, sk5, qw, kvw, rms_eps=1e-6, act_blk128=True)
        torch.cuda.synchronize()
        assert torch.equal(oa_q, k5_e8_ref[0]) and torch.equal(oa_kv, k5_e8_ref[1])
        assert torch.equal(ob_q, k5_f32_ref[0]) and torch.equal(ob_kv, k5_f32_ref[1])

    # 3. Eager two-stream TP1 filtered Verify (bindings/spec.cpp verify_filt_ws isolation)
    W_v = 1024
    la = torch.full((6, W_v), -10.0, dtype=torch.float32, device=dev)
    lb = torch.full((6, W_v), -10.0, dtype=torch.float32, device=dev)
    la[:, 10] = 10.0
    lb[:, 20] = 10.0
    qs_v = torch.tensor([[0, 6, 0]], dtype=torch.int32, device=dev)
    dt_a = torch.full((1, 5), 10, dtype=torch.int32, device=dev)
    dt_b = torch.full((1, 5), 20, dtype=torch.int32, device=dev)
    t_v = torch.tensor([1.0], dtype=torch.float32, device=dev)
    tk_v = torch.tensor([4], dtype=torch.int32, device=dev)
    tp_v = torch.tensor([0.9], dtype=torch.float32, device=dev)
    mp_v = torch.tensor([0.0], dtype=torch.float32, device=dev)
    sd_v = torch.tensor([7], dtype=torch.int64, device=dev)
    for _ in range(10):
        ca = torch.zeros((1,), dtype=torch.int64, device=dev)
        cb = torch.zeros((1,), dtype=torch.int64, device=dev)
        acc_a = torch.full((1,), -1, dtype=torch.int32, device=dev)
        tok_a = torch.full((1,), -1, dtype=torch.int32, device=dev)
        acc_b = torch.full((1,), -1, dtype=torch.int32, device=dev)
        tok_b = torch.full((1,), -1, dtype=torch.int32, device=dev)
        s_a.wait_stream(torch.cuda.current_stream(dev))
        s_b.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_a):
            ns.verify_accept_filtered_step(
                -1, 1, la, qs_v, dt_a, None, t_v, None, tk_v, tp_v, mp_v, sd_v, ca, None, None, acc_a, tok_a,
            )
        with torch.cuda.stream(s_b):
            ns.verify_accept_filtered_step(
                -1, 1, lb, qs_v, dt_b, None, t_v, None, tk_v, tp_v, mp_v, sd_v, cb, None, None, acc_b, tok_b,
            )
        torch.cuda.synchronize()
        assert int(acc_a.item()) == 5 and int(tok_a.item()) == 10
        assert int(acc_b.item()) == 5 and int(tok_b.item()) == 20

    # 4. Eager & CUDA-graph two-stream KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_DEDUP_UNION=1 isolation
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW_DEDUP_UNION", "1")
    kw1, _, _ = _build_realkv_div_case(long_kv=ops.LONG_KV_C2, B=16, R=2, ctx=2048, tp_size=4, device=dev, seed=22208)
    kw2, _, _ = _build_realkv_div_case(long_kv=ops.LONG_KV_C2, B=16, R=2, ctx=2048, tp_size=4, device=dev, seed=22209)
    m1, m2 = kw1["swa_metadata"], kw2["swa_metadata"]
    max_u = 1024
    u1_kv_ref = torch.empty((16 * max_u, 512), dtype=torch.float16, device=dev)
    u1_cnt_ref = torch.empty((16,), dtype=torch.int32, device=dev)
    u1_msk_ref = torch.empty((16 * max_u,), dtype=torch.uint8, device=dev)
    u2_kv_ref = torch.empty((16 * max_u, 512), dtype=torch.float16, device=dev)
    u2_cnt_ref = torch.empty((16,), dtype=torch.int32, device=dev)
    u2_msk_ref = torch.empty((16 * max_u,), dtype=torch.uint8, device=dev)
    ns.mla_gather_topk_union_shadow_kv(
        kw1["mla_cache"], kw1["mla_cache"].stride(0), m1.page_table, m1.page_counts,
        m1.committed_tokens, m1.query_spans, kw1["topk_positions"], kw1["topk_counts"],
        m1.tokens_per_page, 2, max_u, u1_kv_ref, u1_cnt_ref, u1_msk_ref,
    )
    ns.mla_gather_topk_union_shadow_kv(
        kw2["mla_cache"], kw2["mla_cache"].stride(0), m2.page_table, m2.page_counts,
        m2.committed_tokens, m2.query_spans, kw2["topk_positions"], kw2["topk_counts"],
        m2.tokens_per_page, 2, max_u, u2_kv_ref, u2_cnt_ref, u2_msk_ref,
    )
    torch.cuda.synchronize()
    assert (u1_cnt_ref > 0).all() and (u2_cnt_ref > 0).all()
    u1_kv = torch.empty_like(u1_kv_ref)
    u1_cnt = torch.empty_like(u1_cnt_ref)
    u1_msk = torch.empty_like(u1_msk_ref)
    u2_kv = torch.empty_like(u2_kv_ref)
    u2_cnt = torch.empty_like(u2_cnt_ref)
    u2_msk = torch.empty_like(u2_msk_ref)
    for _ in range(5):
        with torch.cuda.stream(s_a):
            ns.mla_gather_topk_union_shadow_kv(
                kw1["mla_cache"], kw1["mla_cache"].stride(0), m1.page_table, m1.page_counts,
                m1.committed_tokens, m1.query_spans, kw1["topk_positions"], kw1["topk_counts"],
                m1.tokens_per_page, 2, max_u, u1_kv, u1_cnt, u1_msk,
            )
        with torch.cuda.stream(s_b):
            ns.mla_gather_topk_union_shadow_kv(
                kw2["mla_cache"], kw2["mla_cache"].stride(0), m2.page_table, m2.page_counts,
                m2.committed_tokens, m2.query_spans, kw2["topk_positions"], kw2["topk_counts"],
                m2.tokens_per_page, 2, max_u, u2_kv, u2_cnt, u2_msk,
            )
        torch.cuda.synchronize()
        assert torch.equal(u1_cnt, u1_cnt_ref) and torch.equal(u2_cnt, u2_cnt_ref)
        u1_kv_3d, u1_ref_3d = u1_kv.view(16, max_u, 512), u1_kv_ref.view(16, max_u, 512)
        u2_kv_3d, u2_ref_3d = u2_kv.view(16, max_u, 512), u2_kv_ref.view(16, max_u, 512)
        for req_i in range(16):
            n1 = int(u1_cnt[req_i].item())
            n2 = int(u2_cnt[req_i].item())
            assert n1 > 0 and n2 > 0
            assert torch.equal(u1_kv_3d[req_i, :n1], u1_ref_3d[req_i, :n1])
            assert torch.equal(u2_kv_3d[req_i, :n2], u2_ref_3d[req_i, :n2])
    # Also verify graph-captured dedup union replays concurrently without symbol aliasing
    g_u1 = torch.cuda.CUDAGraph()
    g_u2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_u1, stream=s_cap):
        ns.mla_gather_topk_union_shadow_kv(
            kw1["mla_cache"], kw1["mla_cache"].stride(0), m1.page_table, m1.page_counts,
            m1.committed_tokens, m1.query_spans, kw1["topk_positions"], kw1["topk_counts"],
            m1.tokens_per_page, 2, max_u, u1_kv, u1_cnt, u1_msk,
        )
    with torch.cuda.graph(g_u2, stream=s_cap):
        ns.mla_gather_topk_union_shadow_kv(
            kw2["mla_cache"], kw2["mla_cache"].stride(0), m2.page_table, m2.page_counts,
            m2.committed_tokens, m2.query_spans, kw2["topk_positions"], kw2["topk_counts"],
            m2.tokens_per_page, 2, max_u, u2_kv, u2_cnt, u2_msk,
        )
    torch.cuda.synchronize()
    for _ in range(5):
        with torch.cuda.stream(s_a):
            g_u1.replay()
        with torch.cuda.stream(s_b):
            g_u2.replay()
        torch.cuda.synchronize()
        assert torch.equal(u1_cnt, u1_cnt_ref) and torch.equal(u2_cnt, u2_cnt_ref)
        for req_i in range(16):
            n1 = int(u1_cnt[req_i].item())
            n2 = int(u2_cnt[req_i].item())
            assert torch.equal(u1_kv_3d[req_i, :n1], u1_ref_3d[req_i, :n1])
            assert torch.equal(u2_kv_3d[req_i, :n2], u2_ref_3d[req_i, :n2])


@pytest.mark.gpu
@requires_sm90
def test_remaining_alignment_checks() -> None:
    """Verify every remaining alignment boundary (K5 split, mHC FP8, FP8 weight,
    SWA RoPE/KV/Q, commit/snapshot, compress_norm_b1_insert, C2 commit, ragged overflow)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22210)
    T, q_dim, kv_dim, n_k5 = 12, 1280, 512, 1792

    # 1. attn_dual_rmsnorm_split rejects 1-BF16 offset qr_kv & norm weights
    buf = torch.randn((T * n_k5 + 1,), dtype=torch.bfloat16, device=dev)
    qr_kv_mis = buf[1:].view(T, n_k5)
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)
    qw_mis = torch.ones((q_dim + 1,), dtype=torch.bfloat16, device=dev)[1:]
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.attn_dual_rmsnorm_split(qr_kv_mis, qw, kvw, 1e-6)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.attn_dual_rmsnorm_split(torch.randn((T, n_k5), dtype=torch.bfloat16, device=dev), qw_mis, kvw, 1e-6)

    # 2. mhc_attn_k5_from_fp8 (non-SWA) rejects 1-BF16 offset q_norm_weight
    x_fp8, x_sc = _quant_fp8_k128_ref(torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25)
    wk5, sk5 = ns.attn_prealign_e8m0_k128(
        (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev),
    )
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, qw_mis, kvw, 1e-6)

    # 3. attn_prealign_e8m0_k128 rejects 1-byte offset FP8 weight
    w_mis = torch.empty((n_k5 * H + 1,), dtype=torch.uint8, device=dev)[1:].view(n_k5, H).view(torch.float8_e4m3fn)
    sc_e8 = torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.attn_prealign_e8m0_k128(w_mis, sc_e8)

    # 4. swa_rope_quant_insert with FP32 RoPE stride=(65,1) pos=1 + 1-BF16 offset kv & q
    ang = torch.randn((2, 32), dtype=torch.float32, device=dev)
    cs_ok = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    cs_pad = torch.zeros((2, 65), dtype=torch.float32, device=dev)
    cs_pad[:, :64] = cs_ok
    cs_strided = cs_pad[:, :64]  # stride=(65, 1) -> row 1 is 4B-aligned only!
    kv_ok = torch.randn((2, 512), dtype=torch.bfloat16, device=dev)
    kv_mis = torch.empty((2 * 512 + 1,), dtype=torch.bfloat16, device=dev)[1:].view(2, 512)
    kv_mis.copy_(kv_ok)
    q_ok = torch.randn((2, 8, 512), dtype=torch.bfloat16, device=dev)
    q_mis = torch.empty((2 * 8 * 512 + 1,), dtype=torch.bfloat16, device=dev)[1:].view(2, 8, 512)
    q_mis.copy_(q_ok)
    pos = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    ring_cap = 64
    stride = ring_cap * 528  # 33792
    r_ok = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    r_mis = torch.zeros((2, stride), dtype=torch.uint8, device=dev)
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    row_reqs = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    ns.swa_rope_quant_insert(kv_ok, q_ok, pos, cs_ok, r_ok, req_slots, row_reqs, ring_cap, stride, None)
    ns.swa_rope_quant_insert(kv_mis, q_mis, pos, cs_strided, r_mis, req_slots, row_reqs, ring_cap, stride, None)
    torch.cuda.synchronize()
    assert torch.equal(r_mis, r_ok) and torch.equal(q_mis, q_ok)

    # 5. swa_prefill_commit & swa_snapshot_pack/unpack with 8B-offset ring base
    stg_raw = torch.zeros((stride + 16,), dtype=torch.uint8, device=dev)
    stg_mis = stg_raw[8 : 8 + stride].view(1, stride)
    stg_mis[0].copy_(r_ok[0])
    dst_raw = torch.zeros((stride + 16,), dtype=torch.uint8, device=dev)
    dst_mis = dst_raw[8 : 8 + stride].view(1, stride)
    dst_ok = torch.zeros((1, stride), dtype=torch.uint8, device=dev)
    qs_c = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
    ns.swa_prefill_commit(r_ok[:1], dst_ok, torch.tensor([0], dtype=torch.int32, device=dev), qs_c, ring_cap, stride, ring_cap, stride)
    ns.swa_prefill_commit(stg_mis, dst_mis, torch.tensor([0], dtype=torch.int32, device=dev), qs_c, ring_cap, stride, ring_cap, stride)
    torch.cuda.synchronize()
    assert torch.equal(dst_mis, dst_ok)

    snap_ok = torch.zeros((1, stride), dtype=torch.uint8, device=dev)
    snap_raw = torch.zeros((stride + 16,), dtype=torch.uint8, device=dev)
    snap_mis = snap_raw[8 : 8 + stride].view(1, stride)
    ptrs_ok = torch.tensor([dst_ok.data_ptr()], dtype=torch.int64, device=dev)
    ptrs_mis = torch.tensor([dst_mis.data_ptr()], dtype=torch.int64, device=dev)
    vb = torch.tensor([0], dtype=torch.int32, device=dev)
    ve = torch.tensor([2], dtype=torch.int32, device=dev)
    ns.swa_snapshot_pack(ptrs_ok, vb, ve, 0, ring_cap, stride, snap_ok, ring_cap, stride)
    ns.swa_snapshot_pack(ptrs_mis, vb, ve, 0, ring_cap, stride, snap_mis, ring_cap, stride)
    torch.cuda.synchronize()
    assert torch.equal(snap_mis, snap_ok)

    # 6. commit_c2_pending & commit_verify_c2_pending with 1-float-offset FP32 [T, 512]
    sl_ok = torch.randn((2, 512), dtype=torch.float32, device=dev)
    sg_ok = torch.randn((2, 512), dtype=torch.float32, device=dev)
    sl_mis = torch.empty((2 * 512 + 1,), dtype=torch.float32, device=dev)[1:].view(2, 512)
    sg_mis = torch.empty((2 * 512 + 1,), dtype=torch.float32, device=dev)[1:].view(2, 512)
    sl_mis.copy_(sl_ok)
    sg_mis.copy_(sg_ok)
    dl_ok = torch.zeros((2, 512), dtype=torch.float32, device=dev)
    dg_ok = torch.zeros((2, 512), dtype=torch.float32, device=dev)
    dl_mis = torch.zeros((2 * 512 + 1,), dtype=torch.float32, device=dev)[1:].view(2, 512)
    dg_mis = torch.zeros((2 * 512 + 1,), dtype=torch.float32, device=dev)[1:].view(2, 512)
    sp_pos = torch.tensor([4, 6], dtype=torch.int32, device=dev)
    dp_ok = torch.full((2,), -1, dtype=torch.int32, device=dev)
    dp_mis = torch.full((2,), -1, dtype=torch.int32, device=dev)
    ns.commit_c2_pending(req_slots, sl_ok, sg_ok, sp_pos, dl_ok, dg_ok, dp_ok)
    ns.commit_c2_pending(req_slots, sl_mis, sg_mis, sp_pos, dl_mis, dg_mis, dp_mis)
    torch.cuda.synchronize()
    assert torch.equal(dl_mis, dl_ok) and torch.equal(dg_mis, dg_ok) and torch.equal(dp_mis, dp_ok)

    # 7. compress_norm_b1_insert C1 with 1-float-offset FP32 [T, 512] + 1-BF16-offset norm_weight
    kv_f32_ok = torch.randn((2, 512), dtype=torch.float32, device=dev)
    kv_f32_mis = torch.empty((2 * 512 + 1,), dtype=torch.float32, device=dev)[1:].view(2, 512)
    kv_f32_mis.copy_(kv_f32_ok)
    nw512_ok = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    nw512_mis = torch.ones((513,), dtype=torch.bfloat16, device=dev)[1:]
    pt_c1 = torch.tensor([[0], [1]], dtype=torch.int32, device=dev)
    lat_stride = 64 * (256 + 32)
    lat_ok = torch.zeros((2, lat_stride), dtype=torch.uint8, device=dev)
    lat_mis = torch.zeros((2, lat_stride), dtype=torch.uint8, device=dev)
    out_bf_ok = torch.zeros((2, 512), dtype=torch.bfloat16, device=dev)
    out_bf_mis = torch.zeros((2 * 512 + 1,), dtype=torch.bfloat16, device=dev)[1:].view(2, 512)
    empty_qs = torch.empty((0, 3), dtype=torch.int32, device=dev)
    ns.compress_norm_b1_insert(
        1, kv_f32_ok, nw512_ok, 1e-6, pos, cs_ok, empty_qs, row_reqs, req_slots, pt_c1, 64,
        lat_ok, lat_stride, None, None, None, None, None, None, None, None, None, out_bf_ok,
    )
    ns.compress_norm_b1_insert(
        1, kv_f32_mis, nw512_mis, 1e-6, pos, cs_strided, empty_qs, row_reqs, req_slots, pt_c1, 64,
        lat_mis, lat_stride, None, None, None, None, None, None, None, None, None, out_bf_mis,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_bf_mis, out_bf_ok) and torch.equal(lat_mis, lat_ok)


@pytest.mark.gpu
@requires_sm90
def test_mla_rows_r5_row5_fma_inf_counterexample(monkeypatch: pytest.MonkeyPatch) -> None:
    """Boundary case: TP4 Verify SWA B=128, R=5 -> Row 5 (loc_r=4) with Q=28672, K=16384 stays finite."""
    dev = torch.device("cuda:0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    kwargs, out, _ = _build_realkv_div_case(
        long_kv=ops.LONG_KV_NONE, B=128, R=5, ctx=64, tp_size=4, device=dev, seed=22212
    )
    kwargs["q"].fill_(28672.0)
    rings = kwargs["swa_cache"]
    cap = kwargs["swa_metadata"].swa_ring_cap
    # E4M3 0x78 = 256.0, UE8M0 133 = 2^6 -> 256 * 64 = 16384 exact!
    rings[:, : cap * 512].fill_(0x78)
    rings[:, cap * 512 : cap * 528].fill_(133)
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all(), "RowsR5 row 5 FMA produced Inf/NaN!"


@pytest.mark.gpu
@requires_sm90
def test_all_three_low_temp_counterexamples() -> None:
    """All 3 low-temperature counterexamples:
    1) Normal sample_decode_step & verify_accept_step: W=129280, ID 10/20=24576, rest 0, temp=2^-16
    2) Filtered TP1 W=4096, 2 ties=120, rest -inf, temp=2^-16: top_p=0.8 keeps both; Verify top_p=1 accept ~0.5
    3) Filtered k=2, top_p=0.75, temp=3*2^-17, 384 vs 384-2^-15: p0=0.791 > 0.75 -> keeps ONLY token 0!"""
    ns = _native_ns()
    dev = torch.device("cuda:0")

    # CE1: Normal sample_decode_step (W=129280, ID 10/20=24576, rest 0, temp=2^-16)
    B1 = 64
    logits1 = torch.zeros((B1, 129280), dtype=torch.float32, device=dev)
    logits1[:, 10] = 24576.0
    logits1[:, 20] = 24576.0
    temps1 = torch.full((B1,), 2.0 ** -16, dtype=torch.float32, device=dev)
    seeds1 = torch.arange(1, B1 + 1, dtype=torch.int64, device=dev)
    ctrs1 = torch.zeros((B1,), dtype=torch.int64, device=dev)
    pos1 = torch.zeros((B1,), dtype=torch.int32, device=dev)
    toks1 = torch.full((B1,), -1, dtype=torch.int32, device=dev)
    ns.sample_decode_step(-1, 1, logits1, None, temps1, seeds1, ctrs1, pos1, toks1)
    torch.cuda.synchronize()
    assert set(toks1.cpu().tolist()) == {10, 20}, f"CE1 normal sample_decode_step collapsed: {set(toks1.cpu().tolist())}"

    # CE1b: Normal verify_accept_step bonus row with same logits
    qs1 = torch.stack([torch.arange(B1, dtype=torch.int32, device=dev),
                       torch.ones((B1,), dtype=torch.int32, device=dev),
                       torch.zeros((B1,), dtype=torch.int32, device=dev)], dim=-1).contiguous()
    dt1 = torch.zeros((B1, 1), dtype=torch.int32, device=dev)
    acc1 = torch.zeros((B1,), dtype=torch.int32, device=dev)
    tok1_v = torch.full((B1,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_step(
        -1, 1, logits1, qs1, dt1, None, temps1, torch.zeros_like(temps1), seeds1, ctrs1.clone(), None, None, acc1, tok1_v,
    )
    torch.cuda.synchronize()
    assert set(tok1_v.cpu().tolist()) == {10, 20}, f"CE1 normal verify bonus collapsed: {set(tok1_v.cpu().tolist())}"

    # CE2a: Filtered TP1 W=4096, 2 finite tokens = 120, temp=2^-16, top_p=0.8 -> must sample BOTH tokens
    W = 4096
    B2 = 64
    logits2 = torch.full((B2, W), float("-inf"), dtype=torch.float32, device=dev)
    logits2[:, 5] = 120.0
    logits2[:, 15] = 120.0
    temps2 = torch.full((B2,), 2.0 ** -16, dtype=torch.float32, device=dev)
    tk0 = torch.zeros((B2,), dtype=torch.int32, device=dev)
    tp08 = torch.full((B2,), 0.8, dtype=torch.float32, device=dev)
    mp0 = torch.zeros((B2,), dtype=torch.float32, device=dev)
    seeds2 = torch.arange(100, 100 + B2, dtype=torch.int64, device=dev)
    ctrs2 = torch.zeros((B2,), dtype=torch.int64, device=dev)
    pos2 = torch.zeros((B2,), dtype=torch.int32, device=dev)
    toks2 = torch.full((B2,), -1, dtype=torch.int32, device=dev)
    ns.sample_decode_filtered_step(-1, 1, logits2, None, None, temps2, tk0, tp08, mp0, seeds2, ctrs2, pos2, toks2)
    torch.cuda.synchronize()
    assert set(toks2.cpu().tolist()) == {5, 15}, f"CE2a top_p=0.8 collapsed to {set(toks2.cpu().tolist())}"

    # CE2b: Filtered Verify 2 rows, top_p=1.0, greedy draft=5 -> acceptance rate must be ~0.5 (not 0.8244!)
    BV = 400
    logits2v = torch.full((BV * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    logits2v[:, 5] = 120.0
    logits2v[:, 15] = 120.0
    qs2v = torch.stack([torch.arange(0, BV * 2, 2, dtype=torch.int32, device=dev),
                        torch.full((BV,), 2, dtype=torch.int32, device=dev),
                        torch.zeros((BV,), dtype=torch.int32, device=dev)], dim=-1).contiguous()
    dt2v = torch.full((BV, 1), 5, dtype=torch.int32, device=dev)
    t2v = torch.full((BV,), 2.0 ** -16, dtype=torch.float32, device=dev)
    dt_zero = torch.zeros((BV,), dtype=torch.float32, device=dev)
    tk0v = torch.zeros((BV,), dtype=torch.int32, device=dev)
    tp1v = torch.ones((BV,), dtype=torch.float32, device=dev)
    mp0v = torch.zeros((BV,), dtype=torch.float32, device=dev)
    seeds2v = torch.arange(1, BV + 1, dtype=torch.int64, device=dev)
    ctrs2v = torch.zeros((BV,), dtype=torch.int64, device=dev)
    acc2v = torch.zeros((BV,), dtype=torch.int32, device=dev)
    tok2v = torch.full((BV,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_filtered_step(
        -1, 1, logits2v, qs2v, dt2v, None, t2v, dt_zero, tk0v, tp1v, mp0v, seeds2v, ctrs2v, None, None, acc2v, tok2v,
    )
    torch.cuda.synchronize()
    acc_rate = float(acc2v.float().mean().item())
    assert 0.40 <= acc_rate <= 0.60, f"CE2b Verify accept rate drifted from 0.5: got {acc_rate:.4f}"

    # CE3: k=2, top_p=0.75, temp=3*2^-17, scores 384 and 384 - 2^-15 -> p0=0.791 > 0.75 -> MUST pick token 0 only!
    B3 = 64
    logits3 = torch.full((B3, W), float("-inf"), dtype=torch.float32, device=dev)
    logits3[:, 3] = 384.0
    logits3[:, 9] = 384.0 - (2.0 ** -15)
    temps3 = torch.full((B3,), 3.0 * (2.0 ** -17), dtype=torch.float32, device=dev)
    tk2 = torch.full((B3,), 2, dtype=torch.int32, device=dev)
    tp75 = torch.full((B3,), 0.75, dtype=torch.float32, device=dev)
    mp0_3 = torch.zeros((B3,), dtype=torch.float32, device=dev)
    seeds3 = torch.arange(200, 200 + B3, dtype=torch.int64, device=dev)
    ctrs3 = torch.zeros((B3,), dtype=torch.int64, device=dev)
    pos3 = torch.zeros((B3,), dtype=torch.int32, device=dev)
    toks3 = torch.full((B3,), -1, dtype=torch.int32, device=dev)
    ns.sample_decode_filtered_step(-1, 1, logits3, None, None, temps3, tk2, tp75, mp0_3, seeds3, ctrs3, pos3, toks3)
    torch.cuda.synchronize()
    vals3 = set(toks3.cpu().tolist())
    assert vals3 == {3}, f"CE3 k=2 top_p=0.75 failed to prune token 9 (ULP loss): sampled {vals3}"


@pytest.mark.gpu
@requires_sm90
def test_local_topk_fast_path_3way_tie_fallback() -> None:
    """Boundary case: k=2, 3-way tie on one shard with fetch_k=k+1=3 triggers fallback_flags
    and falls back to full-logits verify so ALL 3 tied tokens get ~1/3 probability; non-tied k=2 has 0 fallback."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, W = 180, 4096
    # Construct x_norm [B, 5120] and w_head [W, 5120] so tokens 10, 20, 30 are EXACTLY tied at +8.0, rest 0.0!
    x_norm = torch.zeros((B, H), dtype=torch.bfloat16, device=dev)
    x_norm[:, 0] = 1.0
    w_head = torch.zeros((W, H), dtype=torch.bfloat16, device=dev)
    w_head[10, 0] = 8.0
    w_head[20, 0] = 8.0
    w_head[30, 0] = 8.0

    fetch_k = 3  # k + 1 for k=2
    tk_vals, tk_ids, _, _ = ns.lm_head_local_topk_lse(x_norm, w_head, fetch_k, 0)
    qspans = torch.stack([torch.arange(B, dtype=torch.int32, device=dev),
                          torch.ones((B,), dtype=torch.int32, device=dev),
                          torch.zeros((B,), dtype=torch.int32, device=dev)], dim=-1).contiguous()
    dt = torch.zeros((B, 1), dtype=torch.int32, device=dev)
    temps = torch.ones((B,), dtype=torch.float32, device=dev)
    top_k = torch.full((B,), 2, dtype=torch.int32, device=dev)
    top_p = torch.ones((B,), dtype=torch.float32, device=dev)
    min_p = torch.zeros((B,), dtype=torch.float32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc = torch.zeros((B,), dtype=torch.int32, device=dev)
    tok = torch.full((B,), -1, dtype=torch.int32, device=dev)
    fb_flags = torch.zeros((B + 1,), dtype=torch.int32, device=dev)

    ns.verify_accept_from_local_topk(
        -1, 1, tk_vals, tk_ids, qspans, dt, None, temps, top_k, top_p, min_p, seeds, ctrs, acc, tok, fb_flags,
    )
    torch.cuda.synchronize()
    assert int(fb_flags[B].item()) == B, f"Expected all {B} 3-way tied requests flagged, got {fb_flags[B].item()}"
    assert int(ctrs.sum().item()) == 0, "Flagged requests must not advance rng_counter before fallback!"

    # GPU-conditional full-logits fallback (identical to spec_verify.py!)
    fb_any = fb_flags[B : B + 1]
    fb_logits = ns.lm_head_forward(x_norm, w_head, None, 0, 0, None, fb_any)
    ns.verify_accept_filtered_step(
        -1, 1, fb_logits, qspans, dt, None, temps, torch.zeros_like(temps),
        top_k, top_p, min_p, seeds, ctrs, None, None, acc, tok,
        None, True, None, True, True, None, None, None, None, 0, None, None, None, None, None, fb_flags,
    )
    torch.cuda.synchronize()
    counts = {t: int((tok == t).sum().item()) for t in (10, 20, 30)}
    assert sum(counts.values()) == B, f"Unexpected tokens outside {{10,20,30}}: {set(tok.cpu().tolist())}"
    for t, c in counts.items():
        assert c >= 30, f"Token {t} starved in 3-way tie fallback: {counts}"

    # Non-tied case: distinct top-3 scores (10, 8, 2) with k=2, fetch_k=3 must have ZERO fallback!
    w_head[10, 0] = 10.0
    w_head[20, 0] = 8.0
    w_head[30, 0] = 2.0
    tk_vals2, tk_ids2, _, _ = ns.lm_head_local_topk_lse(x_norm, w_head, fetch_k, 0)
    fb_flags2 = torch.zeros((B + 1,), dtype=torch.int32, device=dev)
    ns.verify_accept_from_local_topk(
        -1, 1, tk_vals2, tk_ids2, qspans, dt, None, temps, top_k, top_p, min_p, seeds, ctrs.clone(), acc, tok, fb_flags2,
    )
    torch.cuda.synchronize()
    assert int(fb_flags2[B].item()) == 0, f"Non-tied k=2 unexpectedly triggered fallback: {fb_flags2[B].item()}"


@pytest.mark.gpu
@requires_sm90
def test_indexer_strict_page_envelope_pruning_parity() -> None:
    """Boundary case: strict page envelope pruning with visible=131072, rpp=64,
    old page K has grp0 scale=127 val=0, grp1 scale=118 code=+6 -> true score 0.375 vs rest 0.25.
    Strict envelope pruning must NOT prune the 0.375 page!"""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    rpp = 64
    num_pages = 2048  # 2048 * 64 = 131072 visible rows!
    k_cache = torch.zeros((num_pages, rpp * 68), dtype=torch.uint8, device=dev)
    k_data = k_cache[:, : rpp * 64].view(num_pages, rpp, 64)
    k_scales = k_cache[:, rpp * 64 :].view(num_pages, rpp, 4)

    # All pages: group 1 = +4.0 (nibble 6 -> 0x66), scale = 118 (2^-9) -> score = 32 * 4 * 2^-9 = 0.25
    k_scales[:, :, 1] = 118
    k_data[:, :, 16:32] = 0x66

    # Old non-retained page 10 (far outside local_keep_pages=8):
    # group 0 scale=127 val=0, group 1 scale=118 (diff=9!) code=+6.0 (0x77) -> true score = 32 * 6 * 2^-9 = 0.375!
    k_scales[10, :, 0] = 127
    k_scales[10, :, 1] = 118
    k_data[10, :, 0:16] = 0x00
    k_data[10, :, 16:32] = 0x77
    k_cache = k_cache.contiguous()

    # Build strict page envelopes
    env_data = torch.zeros((num_pages, 256), dtype=torch.uint8, device=dev)
    env_scales = torch.zeros((num_pages, 2), dtype=torch.float32, device=dev)
    env_valid = torch.zeros((num_pages,), dtype=torch.uint8, device=dev)
    ns.indexer_rebuild_page_envelopes(k_cache, rpp, env_data, env_scales, env_valid, None, False)

    # Q: single head weight=1.0, group 1 = +1.0 (e2m1 code 2 -> 0x22), scale=127; rest 0
    q_u8 = torch.zeros((1, 32, 64), dtype=torch.uint8, device=dev)
    q_u8[:, 0, 16:32] = 0x22
    q_s = torch.full((1, 32, 4), 127, dtype=torch.uint8, device=dev)
    w_f = torch.zeros((1, 32), dtype=torch.float32, device=dev)
    w_f[:, 0] = 1.0
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    rr = torch.zeros((1,), dtype=torch.int32, device=dev)
    rl = torch.tensor([num_pages * rpp], dtype=torch.int32, device=dev)
    tk_strict = torch.empty((1, 512), dtype=torch.int32, device=dev)
    ws = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    ns.indexer_full_scan(
        q_u8, q_s, w_f, k_cache, pt, rr, rl, tk_strict, None, rpp, 8, num_pages * rpp, ws,
        None, None, False, 1, None, env_data, env_scales, env_valid,
        1,       # env_mode = 1 (strict lossless!)
        131072,  # env_min_visible
        0.2, 1.0, 256, 8,
    )
    torch.cuda.synchronize()
    found = set(tk_strict[0].tolist())
    page10_positions = set(range(10 * rpp, 11 * rpp))
    missing = page10_positions - found
    assert not missing, (
        f"Strict page envelope pruning wrongly pruned valid page 10 (score 0.375 vs 0.25)! "
        f"Missing {len(missing)}/64 positions"
    )




@pytest.mark.gpu
@requires_sm90
def test_lm_head_row_max_cache_graph_capture_no_stale_pointer() -> None:
    """eager warmup on static logits -> CUDA Graph capture on SAME static logits
    -> mutate inputs (max=50 -> max=0 and max=120) -> replay must match fresh eager verify_accept_filtered_step
    bit-for-bit, and persistent row_max_cache must be invalidated during capture."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, W = 32, 4096
    T = B * 2
    torch.manual_seed(22301)

    with torch.no_grad():
        norm_w = torch.ones((H,), dtype=torch.bfloat16, device=dev)
        w_head = torch.zeros((W, H), dtype=torch.bfloat16, device=dev)
        # Map distinct hidden dims to distinct logits so we can control row max cleanly.
        w_head[10, 0] = 1.0
        w_head[11, 1] = 1.0
        w_head[12, 2] = 1.0
        w_head[13, 3] = 1.0
        x_buf = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        # Warmup input produces large positive logits ~50.0.
        x_buf[:, 0] = 50.0
        x_buf[:, 1] = 49.5
        x_buf[:, 2] = 49.0
        logits = torch.empty((T, W), dtype=torch.float32, device=dev)

        qs = torch.stack(
            [
                torch.arange(0, T, 2, dtype=torch.int32, device=dev),
                torch.full((B,), 2, dtype=torch.int32, device=dev),
                torch.zeros((B,), dtype=torch.int32, device=dev),
            ],
            dim=-1,
        ).contiguous()
        dt = torch.full((B, 1), 10, dtype=torch.int32, device=dev)
        temps = torch.ones((B,), dtype=torch.float32, device=dev)
        dt_zero = torch.zeros((B,), dtype=torch.float32, device=dev)
        tk = torch.zeros((B,), dtype=torch.int32, device=dev)
        tp = torch.full((B,), 0.9, dtype=torch.float32, device=dev)
        mp = torch.zeros((B,), dtype=torch.float32, device=dev)
        seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
        ctrs_cg = torch.zeros((B,), dtype=torch.int64, device=dev)
        acc_cg = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_cg = torch.full((B,), -1, dtype=torch.int32, device=dev)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            # 1. Eager warmup populates dev.slots[0].row_max_cache for static `logits`.
            ns.rmsnorm_lm_head(x_buf, norm_w, 1e-6, w_head, logits, 0, 0, None, None)
            warm_cached = ns.lm_head_lookup_row_max_ord(logits)
            assert warm_cached.numel() == T, "Expected eager warmup to populate row_max_cache"
            ns.verify_accept_filtered_step(
                -1, 1, logits, qs, dt, None, temps, dt_zero, tk, tp, mp,
                seeds, ctrs_cg.clone(), None, None, acc_cg, tok_cg,
            )
        s.synchronize()

        # 2. Capture CUDA Graph on the SAME stream and SAME static `logits`.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ns.rmsnorm_lm_head(x_buf, norm_w, 1e-6, w_head, logits, 0, 0, None, None)
            ns.verify_accept_filtered_step(
                -1, 1, logits, qs, dt, None, temps, dt_zero, tk, tp, mp,
                seeds, ctrs_cg, None, None, acc_cg, tok_cg,
            )
        s.synchronize()

        # Persistent cache for `logits` must have been invalidated during capture!
        with torch.cuda.stream(s):
            post_cap_cached = ns.lm_head_lookup_row_max_ord(logits)
            assert post_cap_cached.numel() == 0, "Stale persistent row_max_cache survived CUDA Graph capture!"

        # 3. Mutate inputs on stream `s` so true row max diverges across replays.
        for scale_case, vals in (("low_max", (-2.0, -0.1, -0.2, 0.0)), ("high_max", (120.0, 119.8, 119.5, 119.0))):
            with torch.cuda.stream(s):
                x_buf.zero_()
                x_buf[:, 0] = vals[0]
                x_buf[:, 1] = vals[1]
                x_buf[:, 2] = vals[2]
                x_buf[:, 3] = vals[3]
                ctrs_cg.zero_()
                acc_cg.zero_()
                tok_cg.fill_(-1)
                g.replay()
            s.synchronize()

            with torch.cuda.stream(s):
                ref_logits = torch.empty((T, W), dtype=torch.float32, device=dev)
                ctrs_ref = torch.zeros((B,), dtype=torch.int64, device=dev)
                acc_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
                tok_ref = torch.full((B,), -1, dtype=torch.int32, device=dev)
                ns.rmsnorm_lm_head(x_buf, norm_w, 1e-6, w_head, ref_logits, 0, 0, None, None)
                ns.verify_accept_filtered_step(
                    -1, 1, ref_logits, qs, dt, None, temps, dt_zero, tk, tp, mp,
                    seeds, ctrs_ref, None, None, acc_ref, tok_ref,
                )
            s.synchronize()
            assert torch.allclose(logits, ref_logits, atol=1e-5, rtol=1e-5)
            assert torch.equal(acc_cg, acc_ref), f"{scale_case}: acc mismatch CG={acc_cg.tolist()} vs ref={acc_ref.tolist()}"
            assert torch.equal(tok_cg, tok_ref), f"{scale_case}: tok mismatch CG={tok_cg.tolist()} vs ref={tok_ref.tolist()}"


@pytest.mark.gpu
@requires_sm90
def test_spec_verify_ragged_graph_cache_key_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """warm non-ragged width-4 graph (MIN_B=129) -> lower MIN_B=128 -> ragged [5,3,4x126]
    must NEVER reuse the cached non-ragged width-4 graph; ragged width-4 graph uses distinct key."""
    from tests.keel.helpers.ragged import _GpuRaggedVerifyTestModel, _mini_gpu_cfg
    from vllm.keel.ipc.protocol import ExecMode
    from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
    from vllm.keel.models.deepseek_v41.step_context import (
        INPUT_SRC_DRAFT_BUFFER,
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import (
        KIND_INDEX_K,
        KIND_MLA_LATENT,
        DeepSeekV41Workspace,
    )
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "auto")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_WIDTH", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "129")

    torch.manual_seed(22302)
    device = torch.device("cuda:0")
    cfg = _mini_gpu_cfg(vocab_size=ops.VOCAB_SIZE)
    B = 128
    ws = DeepSeekV41Workspace(cfg, max_seqs=136, max_batch_tokens=B * 6, device=device)
    model = _GpuRaggedVerifyTestModel(cfg, ws, device=device)
    ws.bind_mla_latent_pool(
        [
            torch.zeros(
                (136, (cfg.page_tokens // cfg.compress_ratios[lid]) * 288),
                dtype=torch.uint8,
                device=device,
            )
            for lid in cfg.kv_source_layer_ids
        ]
    )
    for b in range(B):
        ws.reset_slot(b, valid_start=0)
        ws.set_slot_pages(b, KIND_MLA_LATENT, 0, [b])
        ws.set_slot_pages(b, KIND_INDEX_K, 0, [b])
        ws.swa_early_valid_end[b] = 4
        ws.swa_late_valid_end[b] = 4
        ws.last_sampled_tokens[b] = 5
        ws.draft_tokens[b, :4] = torch.tensor([6, 7, 8, 9], dtype=torch.int32, device=device)
        ws.draft_confidence_probs[b, :4].fill_(1.0)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0")
    runner = CudaGraphBucketRunner(device, rank=0, tp_size=1)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[B], contexts=[1024])])
    exec_v = SpecVerifyExecutor(
        cfg, ws, model, DeepSeekV41StepMetadataBuilder(cfg, ws),
        rank=0, tp_size=1, cuda_graph_runner=runner,
    )
    slots = list(range(B))
    states = [
        SlotState(slot=b, position=4, max_new_tokens=128, sampling=SamplingParams(temperature=0.0))
        for b in range(B)
    ]

    # 1. Precapture non-ragged width-4 graph while MIN_B=129 (> B=128).
    runner._precapturing = True
    snap = ws.snapshot_slots_for_capture(slots)
    exec_v.execute(
        member_slots=slots,
        member_positions=[4] * B,
        member_tokens=[[5, 6, 7, 8] for _ in range(B)],
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
    )
    ws.restore_slots_from_capture(snap)
    runner._precapturing = False

    non_ragged_keys = [k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY]
    assert len(non_ragged_keys) == 1
    nr_key = non_ragged_keys[0]
    assert "ragged" not in nr_key[2], f"Expected non-ragged key at MIN_B=129, got {nr_key}"
    assert getattr(runner._static_buffers[nr_key], "ragged_verify", False) is False

    # 2. Lower MIN_B=128 and execute ragged [5, 3, 4x126] with target_verify_width=4, budget=512.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "128")
    replayed_variants: list[object] = []
    orig_replay = runner.replay

    def _spy_replay(mode, bucket_rows, variant=None):
        replayed_variants.append((mode, bucket_rows, variant))
        return orig_replay(mode, bucket_rows, variant=variant)

    monkeypatch.setattr(runner, "replay", _spy_replay)
    ragged_toks = [[5, 6, 7, 8, 9], [5, 6, 7]] + [[5, 6, 7, 8] for _ in range(B - 2)]
    exec_v.execute(
        member_slots=slots,
        member_positions=[4] * B,
        member_tokens=ragged_toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        target_verify_width=4,
        adaptive_row_budget=512,
        update_engram_lookback=False,
    )
    assert nr_key not in replayed_variants, (
        f"Non-ragged width-4 graph {nr_key} was FALSELY reused for ragged adaptive verify!"
    )

    # 3. Precapture genuine ragged width-4 graph at MIN_B=128 -> distinct key with "ragged" tag & ragged_verify=True.
    runner._precapturing = True
    snap2 = ws.snapshot_slots_for_capture(slots)
    exec_v.execute(
        member_slots=slots,
        member_positions=[4] * B,
        member_tokens=[[5, 6, 7, 8] for _ in range(B)],
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
    )
    ws.restore_slots_from_capture(snap2)
    runner._precapturing = False

    ragged_keys = [k for k in runner._graphs if k[0] == ExecMode.SPEC_VERIFY and "ragged" in k[2]]
    assert len(ragged_keys) == 1, f"Expected separate ragged width-4 graph key, got {list(runner._graphs.keys())}"
    r_key = ragged_keys[0]
    assert getattr(runner._static_buffers[r_key], "ragged_verify", False) is True

    replayed_variants.clear()
    exec_v.execute(
        member_slots=slots,
        member_positions=[4] * B,
        member_tokens=ragged_toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        target_verify_width=4,
        adaptive_row_budget=512,
        update_engram_lookback=False,
    )
    assert replayed_variants == [r_key], f"Expected replay of ragged key {r_key}, got {replayed_variants}"


@pytest.mark.gpu
@requires_sm90
def test_inf_only_row_no_shift_collision_valid_token() -> None:
    """all-+Inf/-Inf rows must NOT collide with kShiftNeededScore or emit 131071 (> kVocab=129280)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, W = 16, 129280
    logits = torch.full((B, W), float("-inf"), dtype=torch.float32, device=dev)
    # Row 0..7: pure +Inf at token 5 (no finite logit anywhere!)
    logits[:8, 5] = float("inf")
    # Row 8..15: +Inf at token 7 AND huge finite 1e35 at token 9 (triggers shift rescan; +Inf token 7 must still win!)
    logits[8:, 7] = float("inf")
    logits[8:, 9] = 1e35

    temps = torch.full((B,), 1.0, dtype=torch.float32, device=dev)
    temps[8:] = 2.0 ** -16
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    pos = torch.zeros((B,), dtype=torch.int32, device=dev)
    toks = torch.full((B,), -1, dtype=torch.int32, device=dev)

    ns.sample_decode_step(-1, 1, logits, None, temps, seeds, ctrs, pos, toks)
    torch.cuda.synchronize()
    got = toks.cpu().tolist()
    assert all(0 <= t < W for t in got), f"Out-of-vocab token emitted on +Inf/-Inf row: {got}"
    assert got[:8] == [5] * 8, f"Pure +Inf/-Inf row failed in sample_decode_step: {got[:8]}"
    assert got[8:] == [7] * 8, f"Mixed +Inf + overflow finite row failed in sample_decode_step: {got[8:]}"

    # Verify bonus row in verify_accept_step with identical +Inf/-Inf logits
    qs = torch.stack(
        [
            torch.arange(B, dtype=torch.int32, device=dev),
            torch.ones((B,), dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    dt = torch.zeros((B, 1), dtype=torch.int32, device=dev)
    acc = torch.zeros((B,), dtype=torch.int32, device=dev)
    tok_v = torch.full((B,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_step(
        -1, 1, logits, qs, dt, None, temps, torch.zeros_like(temps), seeds, ctrs.clone(), None, None, acc, tok_v,
    )
    torch.cuda.synchronize()
    got_v = tok_v.cpu().tolist()
    assert all(0 <= t < W for t in got_v), f"Out-of-vocab token in verify bonus: {got_v}"
    assert got_v[:8] == [5] * 8, f"Pure +Inf/-Inf row failed in verify_accept_step bonus: {got_v[:8]}"
    assert got_v[8:] == [7] * 8, f"Mixed +Inf + overflow finite row failed in verify_accept_step bonus: {got_v[8:]}"


@pytest.mark.gpu
@requires_sm90
def test_stochastic_verify_q_logits_raw_max_shift() -> None:
    """Stochastic Verify with t_draft > 0 and large q_logits must apply raw_max shift
    to q_logits for BOTH ULP-collapse (384 vs 384-2^-15 at t=3*2^-17) AND +Inf overflow (1e35 vs 1e34
    at t_draft=1e-5), matching exact acceptance prob and residual distribution."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, W = 400, 129280

    qs = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    dt = torch.full((B, 1), 5, dtype=torch.int32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    tk = torch.zeros((B,), dtype=torch.int32, device=dev)
    tp = torch.ones((B,), dtype=torch.float32, device=dev)
    mp = torch.zeros((B,), dtype=torch.float32, device=dev)

    # Case A (ULP loss): 384.0 vs 384.0 - 2^-15 (distinct in FP32) at t = 3 * 2^-17.
    # Unshifted FP32 rounds to 16777216 vs 16777215 (diff 1.0, q(5)~=0.7311 -> accept prob ~= 0.6839).
    # Shifted: s(5)=0, s(15)=-4/3 -> q(5)=1/(1+exp(-4/3))~=0.7914 -> accept prob = 0.5/0.7914 ~= 0.6318.
    t_ulp = 3.0 * (2.0 ** -17)
    p_a = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_a[:, 5] = 384.0
    p_a[:, 15] = 384.0
    q_a = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_a[:, 0, 5] = 384.0
    q_a[:, 0, 15] = 384.0 - (2.0 ** -15)
    assert float(q_a[0, 0, 5].item()) > float(q_a[0, 0, 15].item())
    temps_a = torch.full((B,), t_ulp, dtype=torch.float32, device=dev)

    # Case B (+Inf overflow): q=[1e35, 1e34], t_draft=1e-5 -> unshifted both overflow to +Inf -> q(5)=0.5 -> accept 1.0!
    # Shifted: q(5)=1.0, q(15)=0.0, p(5)=p(15)=0.5 -> exact accept prob 0.500!
    p_b = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_b[:, 5] = 0.0
    p_b[:, 15] = 0.0
    q_b = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_b[:, 0, 5] = 1e35
    q_b[:, 0, 15] = 1e34
    temps_b = torch.ones((B,), dtype=torch.float32, device=dev)
    dtemps_b = torch.full((B,), 1e-5, dtype=torch.float32, device=dev)

    q5_ulp = 1.0 / (1.0 + math.exp(-4.0 / 3.0))
    coins = [_philox4x32_10_u0(0, 1, 2, 0, s_i) for s_i in range(1, B + 1)]
    expected_acc_a = [1 if (u * q5_ulp < 0.5) else 0 for u in coins]
    expected_acc_b = [1 if (u * 1.0 < 0.5) else 0 for u in coins]
    assert expected_acc_a[31] == 0, "seed=32 must reject under exact shifted Q (distinguishes unshifted diff=1.0)"

    for tag, p_lg, q_lg, t_req_t, t_dr_t, exp_acc in (
        ("ulp_collapse", p_a, q_a, temps_a, temps_a, expected_acc_a),
        ("inf_overflow", p_b, q_b, temps_b, dtemps_b, expected_acc_b),
    ):
        # 1. verify_accept_step (sample_kernels.cu)
        acc1 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok1 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_lg, qs, dt, None, t_req_t, t_dr_t, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, q_lg, acc1, tok1,
        )
        torch.cuda.synchronize()
        assert acc1.cpu().tolist() == exp_acc, f"{tag} verify_accept_step per-seed mismatch"
        rej1 = tok1[acc1 == 0].cpu().tolist()
        assert len(rej1) > 0 and set(rej1) == {15}, f"{tag} verify_accept_step residual wrong: {set(rej1)}"

        # 2. verify_accept_filtered_step (sample_filtered.cu Phase 1 + Phase 2)
        acc2 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_filtered_step(
            -1, 1, p_lg, qs, dt, None, t_req_t, t_dr_t, tk, tp, mp, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, q_lg, acc2, tok2,
        )
        torch.cuda.synchronize()
        assert acc2.cpu().tolist() == exp_acc, f"{tag} verify_accept_filtered_step per-seed mismatch"
        rej2 = tok2[acc2 == 0].cpu().tolist()
        assert len(rej2) > 0 and set(rej2) == {15}, f"{tag} verify_accept_filtered_step residual wrong: {set(rej2)}"


@pytest.mark.gpu
@requires_sm90
def test_fork_join_two_stream_single_capture_and_atomic_limits() -> None:
    """
    1) Fork-join two-stream single CUDA Graph capture executing independent WQB (T=24, K=1280, N=8192)
       and WO_A on s0 and s1 concurrently under the SAME cap_id must NEVER alias FP8 scratch buffers.
    2) Multi-threaded concurrent launch of verify_accept_filtered_step (atomic cached_limits).
    3) inference_mode() bf16_written=True WO_A handoff must NOT read stale FP8 after in-place BF16 edit."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22307)

    # 1. Fork-join 2-stream single CUDA Graph capture for WQB (T=24, K=1280, N=8192) & WO_AB (T=24, K=4096)
    T, K_wqb, N_wqb = 24, 1280, 8192
    w_wqb, s_wqb = ns.attn_prealign_e8m0_k128(
        (torch.randn((N_wqb, K_wqb), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (N_wqb // 32, K_wqb // 32), dtype=torch.uint8, device=dev),
    )
    w_woa, s_woa = ns.attn_prealign_e8m0_k128(
        (torch.randn((2048, 4096), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (64, 128), dtype=torch.uint8, device=dev),
    )
    w_wob, s_wob = ns.attn_prealign_e8m0_k128(
        (torch.randn((H, 2048), device=dev) * 0.25).to(torch.float8_e4m3fn),
        torch.randint(124, 128, (H // 32, 64), dtype=torch.uint8, device=dev),
    )
    ang = torch.randn((64, 32), dtype=torch.float32, device=dev)
    cs = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()
    pos = torch.arange(T, dtype=torch.int32, device=dev)

    x_wqb_0 = torch.randn((T, K_wqb), dtype=torch.bfloat16, device=dev) * 0.25
    x_wqb_1 = torch.randn((T, K_wqb), dtype=torch.bfloat16, device=dev) * -0.5
    x_wo_0 = torch.randn((T, 8, 512), dtype=torch.bfloat16, device=dev) * 0.25
    x_wo_1 = torch.randn((T, 8, 512), dtype=torch.bfloat16, device=dev) * -0.5

    # Eager references
    ref_wqb_0 = ops.attn_wqb_rope(x_wqb_0, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
    ref_wqb_1 = ops.attn_wqb_rope(x_wqb_1, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
    ref_wo_0 = ops.attn_wo_ab_small_t(x_wo_0, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
    ref_wo_1 = ops.attn_wo_ab_small_t(x_wo_1, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
    torch.cuda.synchronize()

    s0 = torch.cuda.Stream(device=dev)
    s1 = torch.cuda.Stream(device=dev)
    ev_fork = torch.cuda.Event()
    ev_join = torch.cuda.Event()

    # Warmup both streams before capture
    with torch.cuda.stream(s0):
        _ = ops.attn_wqb_rope(x_wqb_0, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
        _ = ops.attn_wo_ab_small_t(x_wo_0, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
    with torch.cuda.stream(s1):
        _ = ops.attn_wqb_rope(x_wqb_1, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
        _ = ops.attn_wo_ab_small_t(x_wo_1, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
    torch.cuda.synchronize()

    # Single fork-join CUDA Graph capture (s0 forks to s1 -> SAME cap_id, DIFFERENT streams!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s0):
        ev_fork.record(s0)
        s1.wait_event(ev_fork)
        with torch.cuda.stream(s0):
            out_wqb_0 = ops.attn_wqb_rope(x_wqb_0, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
            out_wo_0 = ops.attn_wo_ab_small_t(x_wo_0, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
        with torch.cuda.stream(s1):
            out_wqb_1 = ops.attn_wqb_rope(x_wqb_1, w_wqb, s_wqb, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
            out_wo_1 = ops.attn_wo_ab_small_t(x_wo_1, w_woa, s_woa, w_wob, s_wob, out_fp32=False, act_blk128=True)
            ev_join.record(s1)
        s0.wait_event(ev_join)
    torch.cuda.synchronize()

    for it in range(20):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_wqb_0, ref_wqb_0), f"Fork-join WQB branch 0 corrupted at replay {it}"
        assert torch.equal(out_wqb_1, ref_wqb_1), f"Fork-join WQB branch 1 corrupted at replay {it}"
        assert torch.equal(out_wo_0, ref_wo_0), f"Fork-join WO branch 0 corrupted at replay {it}"
        assert torch.equal(out_wo_1, ref_wo_1), f"Fork-join WO branch 1 corrupted at replay {it}"

    # 2. Multi-threaded concurrent host calls to verify_accept_filtered_step (atomic cached_limits)
    errs: list[Exception] = []
    barrier = threading.Barrier(4)

    def _mt_verify(tid: int) -> None:
        try:
            st = torch.cuda.Stream(device=dev)
            B_mt, W_mt = 8, 4096
            with torch.cuda.stream(st):
                lg = torch.randn((B_mt * 2, W_mt), dtype=torch.float32, device=dev)
                qs_mt = torch.stack(
                    [
                        torch.arange(0, B_mt * 2, 2, dtype=torch.int32, device=dev),
                        torch.full((B_mt,), 2, dtype=torch.int32, device=dev),
                        torch.zeros((B_mt,), dtype=torch.int32, device=dev),
                    ],
                    dim=-1,
                ).contiguous()
                dt_mt = torch.zeros((B_mt, 1), dtype=torch.int32, device=dev)
                tm_mt = torch.ones((B_mt,), dtype=torch.float32, device=dev)
                dz_mt = torch.zeros((B_mt,), dtype=torch.float32, device=dev)
                tk_mt = torch.full((B_mt,), 16, dtype=torch.int32, device=dev)
                tp_mt = torch.full((B_mt,), 0.9, dtype=torch.float32, device=dev)
                mp_mt = torch.zeros((B_mt,), dtype=torch.float32, device=dev)
                sd_mt = torch.arange(tid * 100 + 1, tid * 100 + B_mt + 1, dtype=torch.int64, device=dev)
                ct_mt = torch.zeros((B_mt,), dtype=torch.int64, device=dev)
                ac_mt = torch.zeros((B_mt,), dtype=torch.int32, device=dev)
                tk_out = torch.full((B_mt,), -1, dtype=torch.int32, device=dev)
            st.synchronize()
            barrier.wait()
            with torch.cuda.stream(st):
                ns.verify_accept_filtered_step(
                    -1, 1, lg, qs_mt, dt_mt, None, tm_mt, dz_mt, tk_mt, tp_mt, mp_mt,
                    sd_mt, ct_mt, None, None, ac_mt, tk_out,
                )
            st.synchronize()
            assert (tk_out >= 0).all()
        except Exception as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_mt_verify, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs, f"Multi-thread verify_accept_filtered_step errors: {errs}"

    # 3. inference_mode() bf16_written=True WO_A handoff must NOT read stale FP8 after in-place BF16 edit.
    from tests.keel.helpers.attention import (
        HIDDEN_SIZE,
        O_LORA_RANK,
        _build_sparse_mla_case,
        _make_e8m0_blk32,
    )
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

    tp_mla = 4
    g_loc = 8 // tp_mla
    gen_mla = torch.Generator(device=dev).manual_seed(22406)
    wa_raw, sa_raw, _ = _make_e8m0_blk32(g_loc * O_LORA_RANK, 4096, dev, gen_mla)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_loc * O_LORA_RANK, dev, gen_mla)
    wa_al, sa_al = ns.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_al, sb_al = ns.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa_al_3d = wa_al.view(g_loc, O_LORA_RANK, 4096)

    with torch.inference_mode():
        kwargs_inf, out_inf, _ = _build_sparse_mla_case(
            device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
            num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22407,
        )
        backend_both = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=True, fp8_only=False)
        out_inf.zero_()
        backend_both._dispatch(**kwargs_inf)
        # In-place mutation under inference_mode() does not advance version counter.
        out_inf.zero_()
        y_zero = ns.attn_wo_ab_small_t(out_inf, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        torch.cuda.synchronize()
        assert float(y_zero.float().abs().max().item()) == 0.0, (
            f"inference_mode() WO_A read stale FP8 handoff after BF16 zeroing! max={y_zero.float().abs().max().item()}"
        )

    # 4. Interleaved 2-stream single-capture SparseMLA (fp8_only) -> WO_A handoff isolation.
    kwargs_a, out_a, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22408,
    )
    kwargs_b, out_b, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22409,
    )
    backend_fp8_a = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=True, fp8_only=True)
    backend_fp8_b = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=True, fp8_only=True)

    # Eager references (sentinel BF16 values prove BF16 buffer is never read).
    out_a.fill_(99.0)
    backend_fp8_a._dispatch(**kwargs_a)
    ref_mla_a = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    out_b.fill_(-77.0)
    backend_fp8_b._dispatch(**kwargs_b)
    ref_mla_b = ns.attn_wo_ab_small_t(out_b, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    torch.cuda.synchronize()
    assert not torch.allclose(ref_mla_a.float(), ref_mla_b.float(), atol=1e-2)

    # Warmup both streams before single fork-join capture.
    with torch.cuda.stream(s0):
        backend_fp8_a._dispatch(**kwargs_a)
        _ = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    with torch.cuda.stream(s1):
        backend_fp8_b._dispatch(**kwargs_b)
        _ = ns.attn_wo_ab_small_t(out_b, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    torch.cuda.synchronize()

    # Exact interleaved host submission order inside ONE CUDA Graph capture:
    # s0: SparseMLA A -> s1: SparseMLA B -> s0: WO_A A -> s1: WO_A B
    g_mla = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mla, stream=s0):
        ev_fork.record(s0)
        s1.wait_event(ev_fork)
        with torch.cuda.stream(s0):
            backend_fp8_a._dispatch(**kwargs_a)
        with torch.cuda.stream(s1):
            backend_fp8_b._dispatch(**kwargs_b)
        with torch.cuda.stream(s0):
            y_mla_a = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        with torch.cuda.stream(s1):
            y_mla_b = ns.attn_wo_ab_small_t(out_b, wa_al_3d, sa_al, wb_al, sb_al, False, True)
            ev_join.record(s1)
        s0.wait_event(ev_join)
    torch.cuda.synchronize()

    for it in range(10):
        g_mla.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_mla_a, ref_mla_a), f"Interleaved SparseMLA->WO_A s0 corrupted at replay {it}"
        assert torch.equal(y_mla_b, ref_mla_b), f"Interleaved SparseMLA->WO_A s1 corrupted at replay {it}"

    # Missing handoff on FP8-only contiguous BF16 key (wrong stream) must refuse BF16 fallback.
    with torch.cuda.stream(s0):
        backend_fp8_a._dispatch(**kwargs_a)
    s0.synchronize()
    with pytest.raises(RuntimeError, match="unwritten BF16"):
        with torch.cuda.stream(s1):
            ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    # Consume pending handoff cleanly so subsequent tests start with a clean slot.
    with torch.cuda.stream(s0):
        _ = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    s0.synchronize()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
def test_all_negative_finite_underflow_q_and_p_shift() -> None:
    """Finite negative logits that all overflow to -Inf after /temp must trigger finite raw_max shift
    across both Q and unfiltered P paths (C=8 and C=1), while all--Inf rows keep non-finite semantics."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 129280

    for B in (16, 200):  # B=16 -> C=8 clustered; B=200 -> C=1
        qs = torch.stack(
            [
                torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
                torch.full((B,), 2, dtype=torch.int32, device=dev),
                torch.zeros((B,), dtype=torch.int32, device=dev),
            ],
            dim=-1,
        ).contiguous()
        seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
        tk = torch.zeros((B,), dtype=torch.int32, device=dev)
        tp = torch.ones((B,), dtype=torch.float32, device=dev)
        mp = torch.zeros((B,), dtype=torch.float32, device=dev)

        # 1. Q all-negative finite overflow to -Inf: q[5]=-1e34, q[15]=-1e35, t_draft=1e-5; p(5)=p(15)=0.5.
        p_lg = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
        p_lg[:, 5] = 0.0
        p_lg[:, 15] = 0.0
        q_lg = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
        q_lg[:, 0, 5] = -1e34
        q_lg[:, 0, 15] = -1e35
        dt = torch.full((B, 1), 5, dtype=torch.int32, device=dev)
        t_req = torch.ones((B,), dtype=torch.float32, device=dev)
        t_dr = torch.full((B,), 1e-5, dtype=torch.float32, device=dev)
        coins = [_philox4x32_10_u0(0, 1, 2, 0, s_i) for s_i in range(1, B + 1)]
        exp_acc = [1 if (u * 1.0 < 0.5) else 0 for u in coins]

        acc1 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok1 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_lg, qs, dt, None, t_req, t_dr, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, q_lg, acc1, tok1,
        )
        torch.cuda.synchronize()
        assert acc1.cpu().tolist() == exp_acc, f"B={B} verify_accept_step negative-overflow Q mismatch"
        assert set(tok1[acc1 == 0].cpu().tolist()) == {15}

        acc2 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_filtered_step(
            -1, 1, p_lg, qs, dt, None, t_req, t_dr, tk, tp, mp, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, q_lg, acc2, tok2,
        )
        torch.cuda.synchronize()
        assert acc2.cpu().tolist() == exp_acc, f"B={B} verify_accept_filtered_step negative-overflow Q mismatch"
        assert set(tok2[acc2 == 0].cpu().tolist()) == {15}

        # 2. P all-negative finite overflow to -Inf: p[5]=-1e34, p[15]=-1e35, t_req=1e-5, draft=15, t_draft=0.
        # True shifted p(5)=1.0, p(15)=0.0 -> 0% accept, 100% correction to token 5.
        p_neg = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
        p_neg[:, 5] = -1e34
        p_neg[:, 15] = -1e35
        dt15 = torch.full((B, 1), 15, dtype=torch.int32, device=dev)
        t_req_sm = torch.full((B,), 1e-5, dtype=torch.float32, device=dev)
        t_dr_zero = torch.zeros((B,), dtype=torch.float32, device=dev)

        acc_p1 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_p1 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_neg, qs, dt15, None, t_req_sm, t_dr_zero, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_p1, tok_p1,
        )
        torch.cuda.synchronize()
        assert (acc_p1 == 0).all() and (tok_p1 == 5).all(), f"B={B} verify_accept_step negative-overflow P failed"

        acc_p2 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_p2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_filtered_step(
            -1, 1, p_neg, qs, dt15, None, t_req_sm, t_dr_zero, tk, tp, mp, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_p2, tok_p2,
        )
        torch.cuda.synchronize()
        assert (acc_p2 == 0).all() and (tok_p2 == 5).all(), f"B={B} verify_accept_filtered_step negative-overflow P failed"

    # 3. Truly all--Inf Q row (no finite logits) preserves non-finite semantics (q(5)=0 -> accept).
    B0 = 8
    qs0 = torch.stack(
        [
            torch.arange(0, B0 * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B0,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B0,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    p0 = torch.full((B0 * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p0[:, 5] = 0.0
    q0 = torch.full((B0, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    dt0 = torch.full((B0, 1), 5, dtype=torch.int32, device=dev)
    acc0 = torch.zeros((B0,), dtype=torch.int32, device=dev)
    tok0 = torch.full((B0,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_step(
        -1, 1, p0, qs0, dt0, None,
        torch.ones((B0,), dtype=torch.float32, device=dev),
        torch.ones((B0,), dtype=torch.float32, device=dev),
        torch.arange(1, B0 + 1, dtype=torch.int64, device=dev),
        torch.zeros((B0,), dtype=torch.int64, device=dev),
        None, q0, acc0, tok0,
    )
    torch.cuda.synchronize()
    assert (acc0 == 1).all() and (tok0 == 5).all()


@pytest.mark.gpu
@requires_sm90
def test_q_stats_and_q_logits_unified_shift_and_markov_pinf() -> None:
    """When both q_stats and q_logits are passed, out-of-range/overflow/non-finite/zero-sumexp q_stats
    must bypass the q_stats fast path and recompute shifted Q from q_logits across all Verify kernels.
    Also verifies Markov base-2 LSE merging of two +Inf scaled logits produces finite sumexp (no NaN)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, W = 64, 129280
    qs = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    dt = torch.full((B, 1), 5, dtype=torch.int32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    coins = [_philox4x32_10_u0(0, 1, 2, 0, s_i) for s_i in range(1, B + 1)]
    q5_ulp = 1.0 / (1.0 + math.exp(-4.0 / 3.0))
    exp_ulp = [1 if (u * q5_ulp < 0.5) else 0 for u in coins]
    exp_half = [1 if (u * 1.0 < 0.5) else 0 for u in coins]

    t_ulp = 3.0 * (2.0 ** -17)
    p_ulp = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_ulp[:, 5] = 384.0
    p_ulp[:, 15] = 384.0
    q_ulp = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_ulp[:, 0, 5] = 384.0
    q_ulp[:, 0, 15] = 384.0 - (2.0 ** -15)
    q_stats_ulp = torch.tensor([16777216.0, 2.0, 16777216.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(B, 1, 3).contiguous()

    p_std = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_std[:, 5] = 0.0
    p_std[:, 15] = 0.0
    q_pos = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_pos[:, 0, 5] = 1e35
    q_pos[:, 0, 15] = 1e34
    q_stats_pinf = torch.tensor([float("inf"), 2.0, float("inf")], dtype=torch.float32, device=dev).view(1, 1, 3).expand(B, 1, 3).contiguous()

    q_neg = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_neg[:, 0, 5] = -1e34
    q_neg[:, 0, 15] = -1e35
    q_stats_ninf = torch.tensor([float("-inf"), 0.0, float("-inf")], dtype=torch.float32, device=dev).view(1, 1, 3).expand(B, 1, 3).contiguous()

    cases = (
        ("ulp_qstats", p_ulp, q_ulp, q_stats_ulp, torch.full((B,), t_ulp, device=dev), torch.full((B,), t_ulp, device=dev), exp_ulp),
        ("pinf_qstats", p_std, q_pos, q_stats_pinf, torch.ones((B,), device=dev), torch.full((B,), 1e-5, device=dev), exp_half),
        ("ninf_qstats", p_std, q_neg, q_stats_ninf, torch.ones((B,), device=dev), torch.full((B,), 1e-5, device=dev), exp_half),
    )

    for tag, p_lg, q_lg, q_st, t_req_t, t_dr_t, exp_acc in cases:
        # 1. Unfiltered verify_accept_step
        acc1 = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok1 = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_lg, qs, dt, None, t_req_t, t_dr_t, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), q_st, q_lg, acc1, tok1,
        )
        torch.cuda.synchronize()
        assert acc1.cpu().tolist() == exp_acc, f"{tag} verify_accept_step mismatch"
        assert set(tok1[acc1 == 0].cpu().tolist()) == {15}

        # 2. Filtered verify_accept_filtered_step (both unfiltered fast path and top_k=16 fast path!)
        for tk_val in (0, 16):
            acc2 = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok2 = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, p_lg, qs, dt, None, t_req_t, t_dr_t,
                torch.full((B,), tk_val, dtype=torch.int32, device=dev),
                torch.ones((B,), dtype=torch.float32, device=dev),
                torch.zeros((B,), dtype=torch.float32, device=dev),
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev),
                q_st, q_lg, acc2, tok2,
            )
            torch.cuda.synchronize()
            assert acc2.cpu().tolist() == exp_acc, f"{tag} verify_accept_filtered_step(tk={tk_val}) mismatch"
            assert set(tok2[acc2 == 0].cpu().tolist()) == {15}

    # 3. Markov base-2 LSE merging of two literal +Inf logits must NOT produce NaN in q_stats.
    # Cover both same-pair (col0=5, col1=13 -> accumulate_lse_pair_base2) and cross-element (5, 15 -> fast_merge_lse_pair_base2).
    if ops.has_native_op("markov_draft_step"):
        B_m = 4
        plan = ops.markov_prepare(1, True)
        w1 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
        w2 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
        anchors = torch.zeros((B_m,), dtype=torch.int32, device=dev)
        dev_b = torch.tensor([B_m], dtype=torch.int32, device=dev)
        temps_m = torch.full((B_m,), 1e-5, dtype=torch.float32, device=dev)
        seeds_m = torch.arange(1, B_m + 1, dtype=torch.int64, device=dev)
        ctrs_m = torch.zeros((B_m,), dtype=torch.int64, device=dev)
        pos_m = torch.zeros((B_m,), dtype=torch.int32, device=dev)
        draft_out = torch.empty((B_m, 5), dtype=torch.int32, device=dev)
        q_stats_m = torch.empty((B_m, 5, 3), dtype=torch.float32, device=dev)
        q_logits_m = torch.empty((B_m, 5, W), dtype=torch.float32, device=dev)
        q_ws = torch.empty((ops.markov_q_workspace_bytes(B_m),), dtype=torch.uint8, device=dev)
        for tok_a, tok_b in ((5, 13), (5, 15)):
            base_m = torch.full((B_m, 1, W), float("-inf"), dtype=torch.float32, device=dev)
            base_m[:, 0, tok_a] = float("inf")
            base_m[:, 0, tok_b] = float("inf")
            ns.markov_draft_step(
                plan, -1, base_m, w1, w2, anchors, dev_b, temps_m, temps_m, seeds_m, ctrs_m, pos_m,
                True, draft_out, q_stats_m, q_logits_m, q_ws, 1, None,
            )
            torch.cuda.synchronize()
            qs0 = q_stats_m[:, 0, :].cpu()
            assert not torch.isnan(qs0).any(), f"Markov +Inf pair ({tok_a},{tok_b}) produced NaN: {qs0}"
            assert torch.isfinite(qs0[:, 1]).all(), f"Expected finite sumexp for ({tok_a},{tok_b}), got {qs0[:, 1]}"
            assert (qs0[:, 1] == 2.0).all(), f"Expected exact sumexp == 2.0 for ({tok_a},{tok_b}), got {qs0[:, 1]}"


def _req_oob_worker(case: str, result_q) -> None:
    phase = "init"
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        W = 1024
        logits = torch.zeros((6, W), dtype=torch.float32, device=dev)
        row_reqs = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32, device=dev)
        query_spans = torch.tensor([[0, 3, 100], [3, 3, 100]], dtype=torch.int32, device=dev)
        draft_tokens = torch.tensor([[10, 11], [12, 13]], dtype=torch.int32, device=dev)
        rep = torch.ones((2,), dtype=torch.float32, device=dev)
        presence = torch.ones((2,), dtype=torch.float32, device=dev)
        freq = torch.zeros((2,), dtype=torch.float32, device=dev)
        banned = torch.tensor([[10, -1, -1, -1], [12, -1, -1, -1]], dtype=torch.int32, device=dev)

        if case == "preprocess_eager":
            phase = "illegal_call"
            row_reqs[5] = 2
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, None, row_reqs, query_spans, draft_tokens, None,
                float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "banned_only_eager":
            phase = "illegal_call"
            row_reqs[5] = 2
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, None, row_reqs, None, None, banned,
                float("-inf"), None, True, False, None, None, None, None, None, True, None, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        else:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            phase = "capture"
            with torch.cuda.stream(s):
                ns.apply_logits_mask_penalties_sharded(
                    logits, 0, None, row_reqs, query_spans, draft_tokens, None,
                    float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
                )
            s.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                ns.apply_logits_mask_penalties_sharded(
                    logits, 0, None, row_reqs, query_spans, draft_tokens, None,
                    float("-inf"), None, True, False, None, rep, presence, freq, None, True, None, None,
                )
            s.synchronize()
            phase = "valid_replay"
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            phase = "illegal_replay"
            with torch.cuda.stream(s):
                row_reqs[5] = 2
                g.replay()
            s.synchronize()
            result_q.put(("ok", phase, ""))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", phase, repr(exc)))


@pytest.mark.gpu
@requires_sm90
def test_out_of_bounds_req_trap_and_empty_spans_reject() -> None:
    """Out-of-bounds req >= capacity must __trap() before any request-indexed access; empty query_spans
    must be rejected at binding time; negative padding sentinel (-1) is safely skipped."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 1024
    logits = torch.zeros((6, W), dtype=torch.float32, device=dev)

    # 1. Empty query_spans [0, 3] rejected at binding layer.
    with pytest.raises(RuntimeError, match="query_spans"):
        ns.apply_logits_mask_penalties_sharded(
            logits, 0, None,
            torch.zeros((6,), dtype=torch.int32, device=dev),
            torch.empty((0, 3), dtype=torch.int32, device=dev),
            torch.empty((0, 2), dtype=torch.int32, device=dev),
            None, float("-inf"), None, True, False, None,
            torch.ones((2,), dtype=torch.float32, device=dev),
            torch.ones((2,), dtype=torch.float32, device=dev),
            torch.zeros((2,), dtype=torch.float32, device=dev),
            None, True, None, None,
        )

    # 2. Valid padding sentinel -1 in row_requests is skipped cleanly without trap or mutation.
    logits_pad = torch.full((6, W), 3.0, dtype=torch.float32, device=dev)
    row_reqs_pad = torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int32, device=dev)
    query_spans = torch.tensor([[0, 3, 100], [3, 2, 100]], dtype=torch.int32, device=dev)
    draft_tokens = torch.tensor([[10, 11], [12, 13]], dtype=torch.int32, device=dev)
    ns.apply_logits_mask_penalties_sharded(
        logits_pad, 0, None, row_reqs_pad, query_spans, draft_tokens, None,
        float("-inf"), None, True, False, None,
        torch.ones((2,), dtype=torch.float32, device=dev),
        torch.ones((2,), dtype=torch.float32, device=dev),
        torch.zeros((2,), dtype=torch.float32, device=dev),
        None, True, None, None,
    )
    torch.cuda.synchronize()
    assert torch.equal(logits_pad[5], torch.full((W,), 3.0, dtype=torch.float32, device=dev))

    # 3. OOB req=2 with capacity=2 must trap in eager preprocess, banned-only, and graph replay.
    ctx = mp.get_context("spawn")
    for case, expected_phase in (
        ("preprocess_eager", "illegal_call"),
        ("banned_only_eager", "illegal_call"),
        ("preprocess_graph", "illegal_replay"),
    ):
        q = ctx.Queue()
        p = ctx.Process(target=_req_oob_worker, args=(case, q))
        p.start()
        p.join(timeout=60)
        assert p.exitcode is not None and not q.empty(), f"Worker {case} failed silently (exitcode={p.exitcode})"
        status, phase, msg = q.get_nowait()
        assert status == "err" and phase == expected_phase, f"{case}: {status} {phase} {msg}"
        assert any(
            k in msg.lower()
            for k in (
                "illegal instruction",
                "trap",
                "device-side assert",
                "unspecified launch failure",
                "cuda_error_launch_failed",
            )
        ), f"{case}: {msg}"


def _q_steps_trap_worker(kernel_kind: str, mode: str, result_q) -> None:
    phase = "init"
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        W = 129280
        p_lg = torch.zeros((3, W), dtype=torch.float32, device=dev)
        p_lg[:, 5] = 10.0
        qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
        dt = torch.tensor([[5, 5]], dtype=torch.int32, device=dev)
        q_lg = torch.zeros((1, 1, W), dtype=torch.float32, device=dev)
        q_lg[:, 0, 5] = 10.0
        temps = torch.ones((1,), dtype=torch.float32, device=dev)
        seeds = torch.tensor([1], dtype=torch.int64, device=dev)
        ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
        acc = torch.zeros((1,), dtype=torch.int32, device=dev)
        tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
        tk = torch.zeros((1,), dtype=torch.int32, device=dev)
        tp = torch.ones((1,), dtype=torch.float32, device=dev)
        mp = torch.zeros((1,), dtype=torch.float32, device=dev)

        def _run() -> None:
            if kernel_kind == "unfiltered":
                ns.verify_accept_step(
                    -1, 1, p_lg, qs, dt, None, temps, temps, seeds, ctrs, None, q_lg, acc, tok,
                )
            else:
                ns.verify_accept_filtered_step(
                    -1, 1, p_lg, qs, dt, None, temps, temps, tk, tp, mp, seeds, ctrs, None, q_lg, acc, tok,
                )

        if mode == "eager":
            phase = "illegal_call"
            qs[0, 1] = 3  # m=2 draft steps > q_steps=1
            _run()
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        else:
            s = torch.cuda.Stream(device=dev)
            s.wait_stream(torch.cuda.current_stream(dev))
            phase = "warmup"
            with torch.cuda.stream(s):
                _run()
            s.synchronize()
            phase = "capture"
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                _run()
            s.synchronize()
            phase = "valid_replay"
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            phase = "illegal_replay"
            with torch.cuda.stream(s):
                qs[0, 1] = 3  # mutate span to m=2 > q_steps=1
                g.replay()
            s.synchronize()
            result_q.put(("ok", phase, ""))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", phase, repr(exc)))


@pytest.mark.gpu
@requires_sm90
def test_q_tensor_bounds_alignment_and_tight_q() -> None:
    """Host rejects invalid q_logits width, non-16B aligned q_logits, and q_stats last dim != 3;
    valid tight q_logits [1, 1, W] passes for m=1 and traps on device when m=2 > q_steps=1."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 129280
    p_lg = torch.full((3, W), float("-inf"), dtype=torch.float32, device=dev)
    p_lg[:, 5] = 10.0
    qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
    dt = torch.tensor([[5, 5]], dtype=torch.int32, device=dev)
    temps = torch.ones((1,), dtype=torch.float32, device=dev)
    seeds = torch.tensor([1], dtype=torch.int64, device=dev)
    ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
    acc = torch.zeros((1,), dtype=torch.int32, device=dev)
    tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
    tk = torch.zeros((1,), dtype=torch.int32, device=dev)
    tp = torch.ones((1,), dtype=torch.float32, device=dev)
    mp_t = torch.zeros((1,), dtype=torch.float32, device=dev)

    # 1. Valid tight q_logits [1, 1, W] with draft_tokens [1, 2] and span row_count=2 (m=1 <= 1) succeeds.
    q_tight = torch.full((1, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_tight[:, 0, 5] = 10.0
    ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, temps, temps, seeds, ctrs.clone(), None, q_tight, acc, tok)
    ns.verify_accept_filtered_step(
        -1, 1, p_lg, qs, dt, None, temps, temps, tk, tp, mp_t, seeds, ctrs.clone(), None, q_tight, acc, tok,
    )
    torch.cuda.synchronize()
    assert int(tok[0].item()) == 5

    # 2. Wrong q_logits vocab width rejected on host.
    q_bad_w = torch.zeros((1, 1, W - 4), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="q_logits"):
        ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, temps, temps, seeds, ctrs.clone(), None, q_bad_w, acc, tok)
    with pytest.raises(RuntimeError, match="q_logits"):
        ns.verify_accept_filtered_step(
            -1, 1, p_lg, qs, dt, None, temps, temps, tk, tp, mp_t, seeds, ctrs.clone(), None, q_bad_w, acc, tok,
        )

    # 3. Non-16B aligned contiguous storage-offset view rejected on host.
    raw_unaligned = torch.zeros((W + 4,), dtype=torch.float32, device=dev)
    q_unaligned = raw_unaligned[1 : 1 + W].view(1, 1, W)
    assert q_unaligned.is_contiguous() and (q_unaligned.data_ptr() & 15) != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, temps, temps, seeds, ctrs.clone(), None, q_unaligned, acc, tok)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ns.verify_accept_filtered_step(
            -1, 1, p_lg, qs, dt, None, temps, temps, tk, tp, mp_t, seeds, ctrs.clone(), None, q_unaligned, acc, tok,
        )

    # 4. q_stats last dim != 3 rejected on host.
    q_stats_bad = torch.zeros((1, 1, 2), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="q_stats"):
        ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, temps, temps, seeds, ctrs.clone(), q_stats_bad, q_tight, acc, tok)
    with pytest.raises(RuntimeError, match="q_stats"):
        ns.verify_accept_filtered_step(
            -1, 1, p_lg, qs, dt, None, temps, temps, tk, tp, mp_t, seeds, ctrs.clone(), q_stats_bad, q_tight, acc, tok,
        )

    # 5. Active span requiring m=2 > q_steps=1 traps on device (both eager and graph replay).
    ctx = mp.get_context("spawn")
    for kernel_kind in ("unfiltered", "filtered"):
        for mode, expected_phase in (("eager", "illegal_call"), ("graph_replay", "illegal_replay")):
            q = ctx.Queue()
            p = ctx.Process(target=_q_steps_trap_worker, args=(kernel_kind, mode, q))
            p.start()
            p.join(timeout=60)
            assert p.exitcode is not None and not q.empty(), f"{kernel_kind}/{mode} exited without result"
            status, phase, msg = q.get_nowait()
            assert status == "err" and phase == expected_phase, f"{kernel_kind}/{mode}: {status} {phase} {msg}"
            assert any(
                k in msg.lower()
                for k in (
                    "illegal instruction",
                    "trap",
                    "device-side assert",
                    "unspecified launch failure",
                    "cuda_error_launch_failed",
                )
            ), msg


@pytest.mark.gpu
@requires_sm90
def test_lm_head_row_max_cache_cross_stream_slice_and_capture_refill() -> None:
    """LM Head row_max_cache must invalidate across streams, invalidate overlapping row slices,
    and block eager cache re-population on storages written during CUDA Graph capture."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, T, W = 16, 32, 32320
    torch.manual_seed(22405)

    with torch.no_grad():
        w_head = torch.zeros((W, H), dtype=torch.bfloat16, device=dev)
        w_head[10, 0] = 60.0
        w_head[11, 1] = 60.0
        w_head[20, 2] = 0.5
        w_head[21, 3] = 0.5
        norm_w = torch.ones((H,), dtype=torch.bfloat16, device=dev)
        x_high = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        x_high[:, 0] = 50.0
        x_high[:, 1] = 49.0
        x_low = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        x_low[:, 2] = 1.0
        x_low[:, 3] = 0.8

        qs = torch.stack(
            [
                torch.arange(0, T, 2, dtype=torch.int32, device=dev),
                torch.full((B,), 2, dtype=torch.int32, device=dev),
                torch.zeros((B,), dtype=torch.int32, device=dev),
            ],
            dim=-1,
        ).contiguous()
        dt = torch.full((B, 1), 10, dtype=torch.int32, device=dev)
        temps = torch.ones((B,), dtype=torch.float32, device=dev)
        dt_zero = torch.zeros((B,), dtype=torch.float32, device=dev)
        tk = torch.zeros((B,), dtype=torch.int32, device=dev)
        tp = torch.full((B,), 0.9, dtype=torch.float32, device=dev)
        mp = torch.zeros((B,), dtype=torch.float32, device=dev)
        seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)

        s0 = torch.cuda.Stream(device=dev)
        s1 = torch.cuda.Stream(device=dev)
        s0.wait_stream(torch.cuda.current_stream(dev))
        s1.wait_stream(torch.cuda.current_stream(dev))

        # (a) Cross-stream eager overwrite invalidates s0's cache.
        logits_xs = torch.empty((T, W), dtype=torch.float32, device=dev)
        with torch.cuda.stream(s0):
            ns.rmsnorm_lm_head(x_high, norm_w, 1e-6, w_head, logits_xs, 0, 0, None, None)
            assert ns.lm_head_lookup_row_max_ord(logits_xs).numel() == T
        s0.synchronize()
        with torch.cuda.stream(s1):
            ns.rmsnorm_lm_head(x_low, norm_w, 1e-6, w_head, logits_xs, 0, 0, None, None)
        s1.synchronize()
        with torch.cuda.stream(s0):
            assert ns.lm_head_lookup_row_max_ord(logits_xs).numel() == 0, (
                "Cross-stream eager overwrite failed to invalidate s0 row_max_cache!"
            )
            acc_xs = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_xs = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, logits_xs, qs, dt, None, temps, dt_zero, tk, tp, mp,
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_xs, tok_xs,
            )
        s0.synchronize()

        ref_low = torch.empty((T, W), dtype=torch.float32, device=dev)
        acc_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_ref = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.rmsnorm_lm_head(x_low, norm_w, 1e-6, w_head, ref_low, 0, 0, None, None)
        ns.verify_accept_filtered_step(
            -1, 1, ref_low, qs, dt, None, temps, dt_zero, tk, tp, mp,
            seeds, torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_ref, tok_ref,
        )
        torch.cuda.synchronize()
        assert torch.equal(acc_xs, acc_ref) and torch.equal(tok_xs, tok_ref)

        # (b) Row-slice in-place preprocess invalidates full logits row_max_cache.
        with torch.cuda.stream(s0):
            logits_sl = torch.empty((T, W), dtype=torch.float32, device=dev)
            ns.rmsnorm_lm_head(x_high, norm_w, 1e-6, w_head, logits_sl, 0, 0, None, None)
            assert ns.lm_head_lookup_row_max_ord(logits_sl).numel() == T
            banned_sub = torch.full((16, 4), 10, dtype=torch.int32, device=dev)
            ns.apply_logits_mask_penalties_sharded(
                logits_sl[16:32], 0, None, None, None, None, banned_sub,
                float("-inf"), None, True, False, None, None, None, None, None, True, None, None,
            )
            assert ns.lm_head_lookup_row_max_ord(logits_sl).numel() == 0, (
                "Row-slice mutation failed to invalidate parent logits row_max_cache!"
            )
        s0.synchronize()

        # (c) 4-step capture -> eager refill -> replay -> eager verify must never hit stale cache.
        with torch.cuda.stream(s0):
            x_cap = x_low.clone()
            logits_cap = torch.empty((T, W), dtype=torch.float32, device=dev)
            ns.rmsnorm_lm_head(x_cap, norm_w, 1e-6, w_head, logits_cap, 0, 0, None, None)
        s0.synchronize()

        # Step 1: Capture graph writing static out=logits_cap.
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s0):
            ns.rmsnorm_lm_head(x_cap, norm_w, 1e-6, w_head, logits_cap, 0, 0, None, None)
        s0.synchronize()

        # Step 2: Same-stream eager LM Head into same logits_cap must NOT establish persistent cache.
        with torch.cuda.stream(s0):
            ns.rmsnorm_lm_head(x_high, norm_w, 1e-6, w_head, logits_cap, 0, 0, None, None)
            assert ns.lm_head_lookup_row_max_ord(logits_cap).numel() == 0, (
                "Captured output storage was allowed to re-establish persistent row_max_cache!"
            )
        s0.synchronize()

        # Step 3: Replay graph (overwrites logits_cap with x_low without bumping version counter).
        with torch.cuda.stream(s0):
            x_cap.copy_(x_low)
            g.replay()
        s0.synchronize()

        # Step 4: Eager Verify on logits_cap must match fresh eager reference for x_low.
        with torch.cuda.stream(s0):
            acc_4 = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_4 = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, logits_cap, qs, dt, None, temps, dt_zero, tk, tp, mp,
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_4, tok_4,
            )
        s0.synchronize()
        assert torch.equal(acc_4, acc_ref) and torch.equal(tok_4, tok_ref)


def _mt_stoch_worker(result_q) -> None:
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        B, W = 16, 129280
        errs: list[str] = []
        barrier = threading.Barrier(4)

        def _worker(tid: int) -> None:
            try:
                st = torch.cuda.Stream(device=dev)
                with torch.cuda.stream(st):
                    lg = torch.full((B * 2, W), -10.0, dtype=torch.float32, device=dev)
                    lg[:, 5 + tid] = 10.0
                    qs = torch.stack(
                        [
                            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
                            torch.full((B,), 2, dtype=torch.int32, device=dev),
                            torch.zeros((B,), dtype=torch.int32, device=dev),
                        ],
                        dim=-1,
                    ).contiguous()
                    dt = torch.full((B, 1), 5 + tid, dtype=torch.int32, device=dev)
                    tm = torch.full((B,), 0.5, dtype=torch.float32, device=dev)
                    dz = torch.zeros((B,), dtype=torch.float32, device=dev)
                    sd = torch.arange(tid * 100 + 1, tid * 100 + B + 1, dtype=torch.int64, device=dev)
                    ct = torch.zeros((B,), dtype=torch.int64, device=dev)
                    ac = torch.zeros((B,), dtype=torch.int32, device=dev)
                    tk_out = torch.full((B,), -1, dtype=torch.int32, device=dev)
                st.synchronize()
                barrier.wait()
                with torch.cuda.stream(st):
                    ns.verify_accept_step(-1, 1, lg, qs, dt, None, tm, dz, sd, ct, None, None, ac, tk_out)
                st.synchronize()
                if not ((ac == 1).all() and (tk_out == (5 + tid)).all()):
                    errs.append(f"tid={tid} unexpected output")
            except Exception as exc:  # noqa: BLE001
                errs.append(f"tid={tid}: {exc!r}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        result_q.put(("ok" if not errs else "err", "; ".join(errs)))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", repr(exc)))


@pytest.mark.gpu
@pytest.mark.slow
@requires_sm90
def test_verify_accept_step_multithread_atomic_cache() -> None:
    """First-call concurrent multi-threaded verify_accept_step (stochastic) in a fresh process
    exercises atomic verify_stochastic_limit_cache initialization cleanly."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_mt_stoch_worker, args=(q,))
    p.start()
    p.join(timeout=60)
    assert p.exitcode == 0 and not q.empty(), f"MT verify worker failed: exitcode={p.exitcode}"
    status, msg = q.get_nowait()
    assert status == "ok", f"MT verify_accept_step failed: {msg}"


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
def test_markov_overflow_and_underflow_e2e_verify() -> None:
    """End-to-end markov_draft_step -> verify_accept_step / verify_accept_filtered_step under
    both positive scaling overflow (with swapped token ordering) and all-negative finite underflow."""
    ns = _native_ns()
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("markov_draft_step not available")
    dev = torch.device("cuda:0")
    B, W = 64, 129280
    plan = ops.markov_prepare(1, True)
    w1 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    anchors = torch.full((B,), 99, dtype=torch.int32, device=dev)
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    t_draft = 2e-5
    t_draft_t = torch.full((B,), t_draft, dtype=torch.float32, device=dev)
    t_req_t = torch.ones((B,), dtype=torch.float32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs0 = torch.zeros((B,), dtype=torch.int64, device=dev)
    pos0 = torch.zeros((B,), dtype=torch.int32, device=dev)
    q_ws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)

    # Target distribution: p(5) = p(15) = 0.5
    p_lg = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_lg[:, 5] = 0.0
    p_lg[:, 15] = 0.0
    qs = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    exp_acc_half = [1 if _philox4x32_10_u0(0, 1, 2, 0, s) < 0.5 else 0 for s in range(1, B + 1)]

    cases = [
        ("pos_ovf_tok15_wins", 1e34, 1e35, 15, 5),
        ("pos_ovf_tok5_wins", 1e35, 1e34, 5, 15),
        ("neg_underflow_tok5_wins", -1e34, -1e35, 5, 15),
        ("neg_underflow_tok15_wins", -1e35, -1e34, 15, 5),
    ]
    for tag, v5, v15, expected_draft, expected_corr in cases:
        base_m = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
        base_m[:, 0, 5] = v5
        base_m[:, 0, 15] = v15
        draft_out = torch.full((B, 5), -1, dtype=torch.int32, device=dev)
        q_stats_m = torch.empty((B, 5, 3), dtype=torch.float32, device=dev)
        q_logits_m = torch.empty((B, 5, W), dtype=torch.float32, device=dev)
        ns.markov_draft_step(
            plan, -1, base_m, w1, w2, anchors, dev_b, t_draft_t, t_draft_t, seeds, ctrs0, pos0,
            True, draft_out, q_stats_m, q_logits_m, q_ws, 1, None,
        )
        torch.cuda.synchronize()
        got_drafts = draft_out[:, 0].cpu().tolist()
        assert all(d == expected_draft for d in got_drafts), (
            f"{tag}: Markov picked {set(got_drafts)} instead of shifted winner {expected_draft}"
        )
        qs_step0 = q_stats_m[:, 0, :].cpu()
        assert torch.isfinite(qs_step0).all(), f"{tag}: non-finite shifted q_stats: {qs_step0[:4]}"

        dt_in = draft_out[:, :1].contiguous()
        # Verify with (a) q_stats + q_logits, (b) q_stats only, (c) q_logits only.
        for mode_tag, pass_qs, pass_ql in (
            ("both", q_stats_m, q_logits_m),
            ("stats_only", q_stats_m, None),
            ("logits_only", None, q_logits_m),
        ):
            acc_u = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_u = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_step(
                -1, 1, p_lg, qs, dt_in, None, t_req_t, t_draft_t, seeds,
                torch.zeros((B,), dtype=torch.int64, device=dev), pass_qs, pass_ql, acc_u, tok_u,
            )
            torch.cuda.synchronize()
            assert acc_u.cpu().tolist() == exp_acc_half, f"{tag}/{mode_tag}: unfiltered accept mismatch"
            assert set(tok_u[acc_u == 0].cpu().tolist()) == {expected_corr}, (
                f"{tag}/{mode_tag}: rejected correction token mismatch"
            )

        # Filtered Verify (both unfiltered fast path and top_k=16 fast path) with q_stats + q_logits.
        for tk_val in (0, 16):
            acc_f = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_f = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, p_lg, qs, dt_in, None, t_req_t, t_draft_t,
                torch.full((B,), tk_val, dtype=torch.int32, device=dev),
                torch.ones((B,), dtype=torch.float32, device=dev),
                torch.zeros((B,), dtype=torch.float32, device=dev),
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev),
                q_stats_m, q_logits_m, acc_f, tok_f,
            )
            torch.cuda.synchronize()
            assert acc_f.cpu().tolist() == exp_acc_half, f"{tag}/filt(tk={tk_val}): accept mismatch"
            assert set(tok_f[acc_f == 0].cpu().tolist()) == {expected_corr}

    # Truly all-masked row (all -Inf) still falls back to anchor (previous token 99).
    base_empty = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    draft_empty = torch.full((B, 5), -1, dtype=torch.int32, device=dev)
    q_stats_empty = torch.empty((B, 5, 3), dtype=torch.float32, device=dev)
    ns.markov_draft_step(
        plan, -1, base_empty, w1, w2, anchors, dev_b, t_draft_t, t_draft_t, seeds, ctrs0, pos0,
        True, draft_empty, q_stats_empty, None, q_ws, 1, None,
    )
    torch.cuda.synchronize()
    assert (draft_empty[:, 0].cpu() == 99).all()


@pytest.mark.gpu
@requires_sm90
def test_graph_draft_temperature_min_boundary_parity() -> None:
    """Python Graph Q-buffer preparation, slab matching, host_pack, and CUDA effective_temperature
    must agree on 0 < draft_temperature <= 1e-5 and negative inherit-target temperatures."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41.graph_buffers import StaticGraphStepBuffers
    from vllm.keel.models.deepseek_v41.spec_verify import _q_logits_match_slab

    assert ops.effective_temperature(1.0, 1e-5) == pytest.approx(1e-5)
    assert ops.effective_temperature(1.0, 5e-6) == pytest.approx(1e-5)
    assert ops.effective_temperature(1.0, -1.0) == pytest.approx(1.0)
    assert ops.effective_temperature(0.0, -1.0) == 0.0
    assert ops.effective_temperature(1.0, 0.0) == 0.0

    dev = torch.device("cuda:0")
    W = 64
    q_src = torch.arange(1, 1 + 2 * W, dtype=torch.float32, device=dev).view(2, W)

    # 1. StaticGraphStepBuffers._copy_verify_logits must copy Q for draft_temperature in {1e-5, 5e-6, -1.0}
    # and zero Q only when effective draft temperature == 0.0.
    buf = object.__new__(StaticGraphStepBuffers)
    buf.q_logits_3d = torch.zeros((4, 2, W), dtype=torch.float32, device=dev)
    buf._copy_verify_logits(
        slots=[0, 1, 2, 3],
        by_slot={0: q_src, 1: q_src, 2: q_src, 3: q_src},
        qlens=[3, 3, 3, 3],
        draft_temperatures=[1e-5, 5e-6, -1.0, 0.0],
        temperatures=[1.0, 1.0, 1.0, 1.0],
    )
    torch.cuda.synchronize()
    assert torch.equal(buf.q_logits_3d[0], q_src), "draft_temperature=1e-5 was erroneously zeroed!"
    assert torch.equal(buf.q_logits_3d[1], q_src), "draft_temperature=5e-6 was erroneously zeroed!"
    assert torch.equal(buf.q_logits_3d[2], q_src), "draft_temperature=-1.0 (inherit 1.0) was erroneously zeroed!"
    assert float(buf.q_logits_3d[3].abs().max().item()) == 0.0, "draft_temperature=0.0 should be zeroed"

    # 2. _q_logits_match_slab must NOT allow missing Q entry when effective draft_temperature > 0.
    slab = torch.zeros((4, 2, W), dtype=torch.float32, device=dev)
    ws = SimpleNamespace(_draft_q_logits_slab=slab)
    by_slot_partial = {0: slab[0]}
    _, ok_1e5 = _q_logits_match_slab(
        ws, [0, 1], by_slot_partial, draft_temperatures=[1.0, 1e-5], temperatures=[1.0, 1.0]
    )
    assert not ok_1e5, "Missing Q slot with draft_temperature=1e-5 must NOT match direct slab!"
    _, ok_neg = _q_logits_match_slab(
        ws, [0, 1], by_slot_partial, draft_temperatures=[1.0, -1.0], temperatures=[1.0, 1.0]
    )
    assert not ok_neg, "Missing Q slot with draft_temperature=-1.0 (inherit 1.0) must NOT match direct slab!"
    matched_slab, ok_zero = _q_logits_match_slab(
        ws, [0, 1], by_slot_partial, draft_temperatures=[1.0, 0.0], temperatures=[1.0, 1.0]
    )
    assert ok_zero and matched_slab is slab

    # 3. Native pack_verify_pinned clamps tiny positive temperatures to MIN_TEMPERATURE without zeroing.
    ns = _native_ns()
    if hasattr(ns, "pack_verify_pinned"):
        req_cap, row_cap, draft_stride = 4, 8, 2
        pin_i32 = torch.zeros((1024,), dtype=torch.int32)
        pin_f32 = torch.zeros((2 * req_cap,), dtype=torch.float32)
        ns.pack_verify_pinned(
            pin_i32, pin_f32, [0, 1, 2, 3], [0, 0, 0, 0],
            [1, 2, 1, 2, 1, 2, 1, 2], [2, 2, 2, 2],
            [1.0, 1e-5, 1e-50, 0.0], [1e-5, 1e-50, -1e-50, 0.0],
            [0, 0, 0, 0], [1], draft_stride, req_cap, row_cap, 3, 0, [0, 0, 0, 0], True,
        )
        assert pin_f32[0].item() == pytest.approx(1.0)
        assert pin_f32[1].item() == pytest.approx(1e-5)
        assert pin_f32[2].item() == pytest.approx(1e-5)
        assert pin_f32[3].item() == 0.0
        assert pin_f32[req_cap + 0].item() == pytest.approx(1e-5)
        assert pin_f32[req_cap + 1].item() == pytest.approx(1e-5)
        assert pin_f32[req_cap + 2].item() == pytest.approx(-1.0)
        assert pin_f32[req_cap + 3].item() == 0.0


@pytest.mark.gpu
@requires_sm90
def test_unfiltered_verify_q_stats_only_residual_deducts_qx() -> None:
    """When q_stats is supplied without q_logits, unfiltered verify_accept_step must deduct the
    selected q_x from token draft_token in Round 2 residual resampling (matching Python fallback)."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 129280
    B = 32
    p_lg = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_lg[:, 5] = 0.0
    p_lg[:, 15] = 0.0
    qs = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    dt = torch.full((B, 1), 5, dtype=torch.int32, device=dev)
    t_ones = torch.ones((B,), dtype=torch.float32, device=dev)
    # Dirac Q on draft token 5: lse = {0.0, 1.0}, selected = 0.0 => q(5) = 1.0.
    q_stats = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(B, 1, 3).contiguous()
    # Include seed=2 explicitly (counterexample: u=0.9011 rejects; residual must select token 15, never 5).
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    acc = torch.zeros((B,), dtype=torch.int32, device=dev)
    tok = torch.full((B,), -1, dtype=torch.int32, device=dev)

    ns.verify_accept_step(
        -1, 1, p_lg, qs, dt, None, t_ones, t_ones, seeds, ctrs, q_stats, None, acc, tok,
    )
    torch.cuda.synchronize()
    acc_cpu = acc.cpu().tolist()
    tok_cpu = tok.cpu().tolist()
    # seed=2 is index 1: must reject and pick token 15.
    assert acc_cpu[1] == 0 and tok_cpu[1] == 15, f"seed=2 got acc={acc_cpu[1]}, tok={tok_cpu[1]}"
    rejected_toks = [t for a, t in zip(acc_cpu, tok_cpu) if a == 0]
    assert len(rejected_toks) > 0 and set(rejected_toks) == {15}, (
        f"q_stats-only residual leaked draft token 5: {set(rejected_toks)}"
    )


def _dynamic_bounds_trap_worker(case: str, result_q) -> None:
    phase = "init"
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        W = 129280
        if case == "greedy_eager_span_width":
            p_lg = torch.zeros((3, W), dtype=torch.float32, device=dev)
            p_lg[:, 5] = 10.0
            qs = torch.tensor([[0, 3, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, None, None, None, None, None, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "greedy_graph_span_width_replay":
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                p_lg = torch.zeros((3, W), dtype=torch.float32, device=dev)
                p_lg[:, 5] = 10.0
                qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
                dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
                acc = torch.zeros((1,), dtype=torch.int32, device=dev)
                tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
                ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, None, None, None, None, None, None, acc, tok)
            s.synchronize()
            phase = "capture"
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, None, None, None, None, None, None, acc, tok)
            s.synchronize()
            phase = "valid_replay"
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert int(acc[0].item()) == 1
            phase = "illegal_replay"
            with torch.cuda.stream(s):
                qs[0, 1] = 3
                g.replay()
            s.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "greedy_row_oob":
            p_lg = torch.zeros((2, W), dtype=torch.float32, device=dev)
            p_lg[:, 5] = 10.0
            qs = torch.tensor([[1, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, None, None, None, None, None, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "stoch_req_count_oob":
            p_lg = torch.zeros((4, W), dtype=torch.float32, device=dev)
            qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            rc = torch.tensor([2], dtype=torch.int32, device=dev)
            temps = torch.ones((1,), dtype=torch.float32, device=dev)
            dtemps = torch.zeros((1,), dtype=torch.float32, device=dev)
            seeds = torch.tensor([1], dtype=torch.int64, device=dev)
            ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_step(-1, 1, p_lg, qs, dt, rc, temps, dtemps, seeds, ctrs, None, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "stoch_row_oob":
            p_lg = torch.zeros((2, W), dtype=torch.float32, device=dev)
            p_lg[:, 5] = 10.0
            qs = torch.tensor([[1, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            temps = torch.ones((1,), dtype=torch.float32, device=dev)
            dtemps = torch.ones((1,), dtype=torch.float32, device=dev)
            seeds = torch.tensor([1], dtype=torch.int64, device=dev)
            ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
            q_lg = torch.zeros((1, 1, W), dtype=torch.float32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_step(-1, 1, p_lg, qs, dt, None, temps, dtemps, seeds, ctrs, None, q_lg, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "filtered_pretrunc_span_oob":
            p_lg = torch.zeros((3, W), dtype=torch.float32, device=dev)
            p_lg[:, 5] = 10.0
            qs = torch.tensor([[0, 3, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            temps = torch.ones((1,), dtype=torch.float32, device=dev)
            dtemps = torch.ones((1,), dtype=torch.float32, device=dev)
            tk = torch.zeros((1,), dtype=torch.int32, device=dev)
            tp = torch.ones((1,), dtype=torch.float32, device=dev)
            mp_t = torch.zeros((1,), dtype=torch.float32, device=dev)
            seeds = torch.tensor([1], dtype=torch.int64, device=dev)
            ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
            q_lg = torch.zeros((1, 1, W), dtype=torch.float32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_filtered_step(
                -1, 1, p_lg, qs, dt, None, temps, dtemps, tk, tp, mp_t, seeds, ctrs, None, q_lg, acc, tok,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        else:
            p_lg = torch.zeros((4, W), dtype=torch.float32, device=dev)
            qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[5]], dtype=torch.int32, device=dev)
            rc = torch.tensor([2], dtype=torch.int32, device=dev)
            temps = torch.ones((1,), dtype=torch.float32, device=dev)
            dtemps = torch.zeros((1,), dtype=torch.float32, device=dev)
            tk = torch.zeros((1,), dtype=torch.int32, device=dev)
            tp = torch.ones((1,), dtype=torch.float32, device=dev)
            mp_t = torch.zeros((1,), dtype=torch.float32, device=dev)
            seeds = torch.tensor([1], dtype=torch.int64, device=dev)
            ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_filtered_step(
                -1, 1, p_lg, qs, dt, rc, temps, dtemps, tk, tp, mp_t, seeds, ctrs, None, None, acc, tok,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", phase, repr(exc)))


@pytest.mark.gpu
@requires_sm90
def test_verify_dynamic_bounds_and_pretrunc_traps() -> None:
    """Pure greedy Verify, unfiltered stochastic Verify, and filtered Phase 1 must trap on
    out-of-bounds dynamic request_count, target row_capacity, draft_tokens width, and pre-truncation spans."""
    ctx = mp.get_context("spawn")
    cases = (
        ("greedy_eager_span_width", "illegal_call"),
        ("greedy_graph_span_width_replay", "illegal_replay"),
        ("greedy_row_oob", "illegal_call"),
        ("stoch_req_count_oob", "illegal_call"),
        ("stoch_row_oob", "illegal_call"),
        ("filtered_pretrunc_span_oob", "illegal_call"),
        ("filtered_req_count_oob", "illegal_call"),
    )
    for case, expected_phase in cases:
        q = ctx.Queue()
        p = ctx.Process(target=_dynamic_bounds_trap_worker, args=(case, q))
        p.start()
        p.join(timeout=60)
        assert p.exitcode is not None and not q.empty(), f"{case}: silent exit {p.exitcode}"
        status, phase, msg = q.get_nowait()
        assert status == "err" and phase == expected_phase, f"{case}: got ({status}, {phase}, {msg})"
        assert any(
            k in msg.lower()
            for k in (
                "illegal instruction",
                "trap",
                "device-side assert",
                "unspecified launch failure",
                "cuda_error_launch_failed",
            )
        ), f"{case}: unexpected error {msg}"


@pytest.mark.gpu
@requires_sm90
def test_preprocess_only_capture_and_sparse_vocab_lm_head_invalidation() -> None:
    """Capturing only apply_logits_mask_penalties_sharded must register the storage as capture-written
    so later eager LM Head refills cannot establish a stale row_max_cache across graph replays.
    Sparse-vocab LM Head writes must also invalidate overlapping row_max_cache entries."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    B, T, W = 8, 16, 32320
    with torch.no_grad():
        s0 = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s0):
            w_head = torch.zeros((W, H), dtype=torch.bfloat16, device=dev)
            w_head[10, 0] = 60.0
            w_head[11, 1] = 1.0
            norm_w = torch.ones((H,), dtype=torch.bfloat16, device=dev)
            x_in = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
            x_in[:, 0] = 50.0
            x_in[:, 1] = 1.0
            logits = torch.empty((T, W), dtype=torch.float32, device=dev)
            banned = torch.full((T, 4), 10, dtype=torch.int32, device=dev)

            # Warmup preprocess before capture.
            logits.zero_()
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, None, None, None, None, banned,
                float("-inf"), None, True, False, None, None, None, None, None, True, None, None,
            )
        s0.synchronize()

        # Step 1: Capture a graph that ONLY runs apply_logits_mask_penalties_sharded(logits, ...).
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s0):
            ns.apply_logits_mask_penalties_sharded(
                logits, 0, None, None, None, None, banned,
                float("-inf"), None, True, False, None, None, None, None, None, True, None, None,
            )
        s0.synchronize()

        # Step 2: Eager LM Head writes into the same version-enabled `logits` -> must NOT cache.
        with torch.cuda.stream(s0):
            ns.rmsnorm_lm_head(x_in, norm_w, 1e-6, w_head, logits, 0, 0, None, None)
            assert ns.lm_head_lookup_row_max_ord(logits).numel() == 0, (
                "Preprocess-captured storage was allowed to establish row_max_cache!"
            )
            # Step 3: Replay preprocess graph (masks token 10 without bumping version counter).
            g.replay()
            # Step 4: Eager Verify on `logits` must see token 11 as max, matching fresh reference.
            qs = torch.stack(
                [
                    torch.arange(0, T, 2, dtype=torch.int32, device=dev),
                    torch.full((B,), 2, dtype=torch.int32, device=dev),
                    torch.zeros((B,), dtype=torch.int32, device=dev),
                ],
                dim=-1,
            ).contiguous()
            dt = torch.full((B, 1), 11, dtype=torch.int32, device=dev)
            temps = torch.ones((B,), dtype=torch.float32, device=dev)
            dt_zero = torch.zeros((B,), dtype=torch.float32, device=dev)
            tk = torch.zeros((B,), dtype=torch.int32, device=dev)
            tp = torch.full((B,), 0.9, dtype=torch.float32, device=dev)
            mp_t = torch.zeros((B,), dtype=torch.float32, device=dev)
            seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
            acc_got = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_got = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, logits, qs, dt, None, temps, dt_zero, tk, tp, mp_t,
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_got, tok_got,
            )

            ref_logits = torch.empty((T, W), dtype=torch.float32, device=dev)
            ns.rmsnorm_lm_head(x_in, norm_w, 1e-6, w_head, ref_logits, 0, 0, None, None)
            ns.apply_logits_mask_penalties_sharded(
                ref_logits, 0, None, None, None, None, banned,
                float("-inf"), None, True, False, None, None, None, None, None, True, None, None,
            )
            acc_ref = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_ref = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, ref_logits, qs, dt, None, temps, dt_zero, tk, tp, mp_t,
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev), None, None, acc_ref, tok_ref,
            )
        s0.synchronize()
        assert torch.equal(acc_got, acc_ref) and torch.equal(tok_got, tok_ref)

        # Sparse-vocab LM Head writing into an overlapping logits buffer must also invalidate row_max_cache.
        if hasattr(ns, "lm_head_sparse_vocab"):
            with torch.cuda.stream(s0):
                logits_sp = torch.empty((T, W), dtype=torch.float32, device=dev)
                ns.rmsnorm_lm_head(x_in, norm_w, 1e-6, w_head, logits_sp, 0, 0, None, None)
                assert ns.lm_head_lookup_row_max_ord(logits_sp).numel() == T
                allowed = torch.arange(16, dtype=torch.int32, device=dev)
                sp_alias = logits_sp.view(-1)[: T * 16].view(T, 16)
                ns.lm_head_sparse_vocab(x_in, w_head, allowed, None, sp_alias, 0, 0)
                assert ns.lm_head_lookup_row_max_ord(logits_sp).numel() == 0, (
                    "lm_head_sparse_vocab overwrite failed to invalidate overlapping row_max_cache!"
                )
            s0.synchronize()


@pytest.mark.gpu
@requires_sm90
def test_wo_a_fp8_only_overwrite_tombstone_and_table_full_reject() -> None:
    """Overwriting a same-stream FP8-only SparseMLA handoff with another BF16 key must preserve
    an unwritten-BF16 guard on the first key so WO_A(first_key) refuses BF16 fallback, while
    WO_A(second_key) succeeds; filling all 64 handoff slots with unconsumed FP8-only records
    must reject silent eviction with RuntimeError."""
    import gc

    from tests.keel.helpers.attention import (
        HIDDEN_SIZE,
        O_LORA_RANK,
        _build_sparse_mla_case,
        _make_e8m0_blk32,
    )
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

    ns = _native_ns()
    dev = torch.device("cuda:0")
    tp_mla = 4
    g_loc = 8 // tp_mla
    gen = torch.Generator(device=dev).manual_seed(22508)
    wa_raw, sa_raw, _ = _make_e8m0_blk32(g_loc * O_LORA_RANK, 4096, dev, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_loc * O_LORA_RANK, dev, gen)
    wa_al, sa_al = ns.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_al, sb_al = ns.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa_al_3d = wa_al.view(g_loc, O_LORA_RANK, 4096)

    kwargs_a, out_a, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22509,
    )
    kwargs_b, out_b, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22510,
    )
    backend_fp8 = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=True, fp8_only=True)
    backend_bf16 = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=False, fp8_only=False)

    # 1. Exact counterexample on same stream: SparseMLA(fp8_only, A) -> SparseMLA(fp8_only, B) -> WO_A(A)
    out_a.fill_(99.0)
    out_b.fill_(-77.0)
    backend_fp8._dispatch(**kwargs_a)
    backend_fp8._dispatch(**kwargs_b)
    with pytest.raises(RuntimeError, match="unwritten BF16"):
        ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)

    # B's active FP8 handoff is still valid and consumable.
    y_b = ns.attn_wo_ab_small_t(out_b, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    torch.cuda.synchronize()
    assert torch.isfinite(y_b.float()).all()

    # Writing real BF16 to A and B clears their unwritten tombstones before filling all 64 fresh slots.
    backend_bf16._dispatch(**kwargs_a)
    backend_bf16._dispatch(**kwargs_b)
    y_a = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    torch.cuda.synchronize()
    assert torch.isfinite(y_a.float()).all()

    # 2. Filling all 64 slots with live unconsumed FP8-only keys must refuse silent eviction.
    kept_outs: list[torch.Tensor] = []
    try:
        for _ in range(64):
            buf_i = torch.empty_like(out_a)
            kept_outs.append(buf_i)
            kw_i = dict(kwargs_a)
            kw_i["output"] = buf_i
            backend_fp8._dispatch(**kw_i)
        buf_65 = torch.empty_like(out_a)
        kw_65 = dict(kwargs_a)
        kw_65["output"] = buf_65
        with pytest.raises(RuntimeError, match="refusing silent eviction"):
            backend_fp8._dispatch(**kw_65)
    finally:
        kept_outs.clear()
        gc.collect()
        # Trigger expired-slot pruning cleanly so subsequent tests start with an empty table.
        backend_bf16._dispatch(**kwargs_a)
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
def test_markov_shifted_grammar_and_equal_finite_rescan() -> None:
    """Markov shifted rescan must preserve grammar masking and WGMMA bias, and emit -0.0f
    on equal large finite logits (1e35, 1e35) / (-1e35, -1e35) so Verify rescans q_logits
    for non-degenerate multi-token distributions."""
    ns = _native_ns()
    if not ops.has_native_op("markov_draft_step"):
        pytest.skip("markov_draft_step not available")
    dev = torch.device("cuda:0")
    B, W = 64, 129280
    plan = ops.markov_prepare(1, True)
    w1 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    w2 = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    anchors = torch.full((B,), 99, dtype=torch.int32, device=dev)
    dev_b = torch.tensor([B], dtype=torch.int32, device=dev)
    t_draft_t = torch.full((B,), 2e-5, dtype=torch.float32, device=dev)
    t_req_t = torch.ones((B,), dtype=torch.float32, device=dev)
    seeds = torch.arange(1, B + 1, dtype=torch.int64, device=dev)
    ctrs0 = torch.zeros((B,), dtype=torch.int64, device=dev)
    pos0 = torch.zeros((B,), dtype=torch.int32, device=dev)
    q_ws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=dev)
    qs = torch.stack(
        [
            torch.arange(0, B * 2, 2, dtype=torch.int32, device=dev),
            torch.full((B,), 2, dtype=torch.int32, device=dev),
            torch.zeros((B,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()

    # 1. Equal large finite logits: shifted Q = [0.5, 0.5] on {5, 15} with -0.0f rescan tag.
    p_eq = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_eq[:, 5] = 0.0
    p_eq[:, 15] = 0.0
    p_skew = torch.full((B * 2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_skew[:, 5] = 0.0
    p_skew[:, 15] = math.log(3.0)  # P = [0.25, 0.75]

    for tag, val in (("pos_equal_1e35", 1e35), ("neg_equal_1e35", -1e35)):
        base_m = torch.full((B, 1, W), float("-inf"), dtype=torch.float32, device=dev)
        base_m[:, 0, 5] = val
        base_m[:, 0, 15] = val
        draft_out = torch.full((B, 5), -1, dtype=torch.int32, device=dev)
        q_stats_m = torch.empty((B, 5, 3), dtype=torch.float32, device=dev)
        q_logits_m = torch.empty((B, 5, W), dtype=torch.float32, device=dev)
        ns.markov_draft_step(
            plan, -1, base_m, w1, w2, anchors, dev_b, t_draft_t, t_draft_t, seeds, ctrs0, pos0,
            True, draft_out, q_stats_m, q_logits_m, q_ws, 1, None,
        )
        torch.cuda.synchronize()
        got_drafts = set(draft_out[:, 0].cpu().tolist())
        assert got_drafts == {5, 15}, f"{tag}: expected non-degenerate draws in {{5, 15}}, got {got_drafts}"
        # Shifted q_stats peak must carry the -0.0f (0x80000000) rescan sentinel.
        peak_bits = q_stats_m[:, 0, 0].view(torch.int32).cpu().tolist()
        assert all((b & 0xFFFFFFFF) == 0x80000000 for b in peak_bits), f"{tag}: missing -0.0f sentinel"

        dt_in = draft_out[:, :1].contiguous()
        # When P == Q == [0.5, 0.5], Verify rescans q_logits and accepts 100% of drafts.
        acc_eq = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_eq = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_eq, qs, dt_in, None, t_req_t, t_draft_t, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), q_stats_m, q_logits_m, acc_eq, tok_eq,
        )
        torch.cuda.synchronize()
        assert (acc_eq.cpu() == 1).all(), f"{tag}: P==Q should accept all 64 drafts"

        # When P = [0.25, 0.75] != Q = [0.5, 0.5], q_stats+q_logits matches q_logits-only bit-exact
        # across both unfiltered and filtered Verify, and every rejection picks token 15.
        acc_both = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_both = torch.full((B,), -1, dtype=torch.int32, device=dev)
        acc_ql = torch.zeros((B,), dtype=torch.int32, device=dev)
        tok_ql = torch.full((B,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_skew, qs, dt_in, None, t_req_t, t_draft_t, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), q_stats_m, q_logits_m, acc_both, tok_both,
        )
        ns.verify_accept_step(
            -1, 1, p_skew, qs, dt_in, None, t_req_t, t_draft_t, seeds,
            torch.zeros((B,), dtype=torch.int64, device=dev), None, q_logits_m, acc_ql, tok_ql,
        )
        torch.cuda.synchronize()
        assert torch.equal(acc_both, acc_ql) and torch.equal(tok_both, tok_ql)
        rej_mask = acc_both.cpu() == 0
        assert bool(rej_mask.any().item()) and set(tok_both.cpu()[rej_mask].tolist()) == {15}

        for tk_val in (0, 16):
            acc_f = torch.zeros((B,), dtype=torch.int32, device=dev)
            tok_f = torch.full((B,), -1, dtype=torch.int32, device=dev)
            ns.verify_accept_filtered_step(
                -1, 1, p_skew, qs, dt_in, None, t_req_t, t_draft_t,
                torch.full((B,), tk_val, dtype=torch.int32, device=dev),
                torch.ones((B,), dtype=torch.float32, device=dev),
                torch.zeros((B,), dtype=torch.float32, device=dev),
                seeds, torch.zeros((B,), dtype=torch.int64, device=dev),
                q_stats_m, q_logits_m, acc_f, tok_f,
            )
            torch.cuda.synchronize()
            assert torch.equal(acc_f, acc_ql) and torch.equal(tok_f, tok_ql)

    # 2. Shifted rescan with step0_grammar_bitmask + step0_grammar_active + non-zero WGMMA weights.
    B_g = 2
    dev_bg = torch.tensor([B_g], dtype=torch.int32, device=dev)
    w1_nz = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    w2_nz = torch.zeros((W, 256), dtype=torch.bfloat16, device=dev)
    w1_nz[99, 0] = 1.0
    w2_nz[5, 0] = 0.5
    w2_nz[15, 0] = 0.5
    base_g = torch.full((B_g, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    base_g[:, 0, 5] = 1e34
    base_g[:, 0, 15] = 1e35  # higher than token 5; masked out for req 0 only
    bm_words = (W + 31) // 32
    gram_bm = torch.zeros((B_g, 1, bm_words), dtype=torch.int32, device=dev)
    gram_bm[0, 0, 0] = 1 << 5  # req 0 allows only token 5
    gram_bm[1, 0, 0] = 1 << 5  # req 1 has grammar_active=0 so bitmask is ignored
    gram_act = torch.tensor([[1], [0]], dtype=torch.uint8, device=dev)
    draft_g = torch.full((B_g, 5), -1, dtype=torch.int32, device=dev)
    q_stats_g = torch.empty((B_g, 5, 3), dtype=torch.float32, device=dev)
    q_ws_g = torch.empty((ops.markov_q_workspace_bytes(B_g),), dtype=torch.uint8, device=dev)
    ns.markov_draft_step(
        plan, -1, base_g, w1_nz, w2_nz, anchors[:B_g], dev_bg,
        t_draft_t[:B_g], t_draft_t[:B_g], seeds[:B_g], ctrs0[:B_g], pos0[:B_g],
        True, draft_g, q_stats_g, None, q_ws_g, 1, None,
        step0_grammar_bitmask=gram_bm,
        step0_bitmask_is_sharded=True,
        step0_grammar_active=gram_act,
        grammar_bitmask_steps=1,
    )
    torch.cuda.synchronize()
    assert int(draft_g[0, 0].item()) == 5, "grammar-active req 0 should mask token 15 during shifted rescan"
    assert int(draft_g[1, 0].item()) == 15, "grammar-inactive req 1 should select shifted winner 15"


@pytest.mark.gpu
@requires_sm90
def test_temperature_contract_python_probs_eager_and_slab() -> None:
    """Python sampling probabilities, eager tensor packing, native pack_*_pinned, and
    _q_logits_match_slab must all honor MIN_TEMPERATURE = 1e-5 consistently."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41 import sampling as deepseek_v41_sampling
    from vllm.keel.models.deepseek_v41.spec_verify import _q_logits_match_slab
    from vllm.keel.runtime.extensions import SamplingParams

    dev = torch.device("cuda:0")
    logits = torch.tensor([0.0, 1e-5], dtype=torch.float32, device=dev)
    # Expected softmax([0.0, 1e-5] / 1e-5) = softmax([0.0, 1.0]) -> p1 = sigmoid(1.0) = 0.73105858.
    expected_p1 = 1.0 / (1.0 + math.exp(-1.0))

    for temp_val in (1e-5, 5e-6, 1e-50):
        sp = SamplingParams(temperature=temp_val, top_k=-1, top_p=1.0)
        p_single = deepseek_v41_sampling.compute_sampling_probs(logits, sp)
        p_batch = deepseek_v41_sampling.compute_sampling_probs_batch(logits.unsqueeze(0), [sp])
        assert float(p_single[1].item()) == pytest.approx(expected_p1, abs=1e-6), (
            f"single probs at temp={temp_val} diverged from MIN_TEMPERATURE=1e-5"
        )
        assert float(p_batch[0, 1].item()) == pytest.approx(expected_p1, abs=1e-6), (
            f"batch probs at temp={temp_val} diverged from MIN_TEMPERATURE=1e-5"
        )

    # Eager temperature tensor construction preserves tiny positive temps (1e-50 -> 1e-5, never 0.0).
    raw_t = [1.0, 5e-6, 1e-50, 0.0]
    raw_dt = [5e-6, 1e-50, -1.0, 0.0]
    eff_t = torch.tensor([ops.effective_temperature(t) for t in raw_t], dtype=torch.float32, device=dev)
    eff_dt = torch.tensor(
        [ops.effective_temperature(t, dt) for t, dt in zip(raw_t, raw_dt, strict=True)],
        dtype=torch.float32,
        device=dev,
    )
    assert eff_t.cpu().tolist() == pytest.approx([1.0, 1e-5, 1e-5, 0.0])
    assert eff_dt.cpu().tolist() == pytest.approx([1e-5, 1e-5, 1e-5, 0.0])

    # Native pack_decode_pinned and pack_mtp_pinned clamp tiny positive temps without float32 underflow.
    ns = _native_ns()
    if hasattr(ns, "pack_decode_pinned"):
        pin_i32 = torch.zeros((256,), dtype=torch.int32)
        pin_f32 = torch.zeros((4,), dtype=torch.float32)
        ns.pack_decode_pinned(
            pin_i32, pin_f32, [0, 1, 2, 3], [0, 0, 0, 0], [1, 2, 3, 4],
            [1.0, 5e-6, 1e-50, 0.0], [0, 0, 0, 0], [1], 4, 4, 3, 0, [0, 0, 0, 0],
        )
        assert pin_f32.tolist() == pytest.approx([1.0, 1e-5, 1e-5, 0.0])
    if hasattr(ns, "pack_mtp_pinned"):
        pin_i32 = torch.zeros((256,), dtype=torch.int32)
        pin_f32 = torch.zeros((8,), dtype=torch.float32)
        ns.pack_mtp_pinned(
            pin_i32, pin_f32, [0, 1, 2, 3], [0, 0, 0, 0], [1, 2, 3, 4], [1, 2, 3, 4],
            [1.0, 5e-6, 1e-50, 0.0], [5e-6, 1e-50, -1e-50, 0.0], [0, 0, 0, 0], 0, 1, 4, 4, 3, True,
        )
        assert pin_f32[:4].tolist() == pytest.approx([1.0, 1e-5, 1e-5, 0.0])
        assert pin_f32[4:8].tolist() == pytest.approx([1e-5, 1e-5, -1.0, 0.0])

    # _q_logits_match_slab with draft_temperature=-1.0 and positive target temperature must reject missing Q.
    slab = torch.zeros((2, 2, 64), dtype=torch.float32, device=dev)
    ws = SimpleNamespace(_draft_q_logits_slab=slab)
    _, ok_inherit = _q_logits_match_slab(
        ws, [0, 1], {0: slab[0]}, draft_temperatures=[-1.0, -1.0], temperatures=[1.0, 1e-50]
    )
    assert not ok_inherit, "Missing Q slot with draft_temperature=-1.0 inheriting 1e-50 must not match slab"


@pytest.mark.gpu
@requires_sm90
def test_three_token_counterexample_exact_unbiased_verify() -> None:
    """3-token non-Dirac counterexample (P=[0.25, 0.25, 0.5], Q=[0.5, 0.5, 0], seed=25):
    - With full q_logits: exact acceptance (0.5) and residual picks token 25 at seed=25.
    - Without q_logits (q_logits=None + q_stats): degrades uniformly to Dirac proposal at
      the realized draft token across CUDA unfiltered, CUDA filtered, and Python fallback,
      preserving the exact target marginal distribution P=[0.25, 0.25, 0.50] with zero bias."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    W = 129280

    # Part A: Single seed=25 exact check with full q_logits vs q_logits=None.
    p_one = torch.full((2, W), float("-inf"), dtype=torch.float32, device=dev)
    p_one[:, 5] = 0.0
    p_one[:, 15] = 0.0
    p_one[:, 25] = math.log(2.0)  # P = [0.25, 0.25, 0.5]
    q_one = torch.full((1, 1, W), float("-inf"), dtype=torch.float32, device=dev)
    q_one[:, 0, 5] = 0.0
    q_one[:, 0, 15] = 0.0  # Q = [0.5, 0.5, 0.0]
    q_stats_one = torch.tensor([[[0.0, 2.0, 0.0]]], dtype=torch.float32, device=dev)
    qs_one = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
    dt_one = torch.tensor([[5]], dtype=torch.int32, device=dev)
    t_one = torch.ones((1,), dtype=torch.float32, device=dev)
    seed_25 = torch.tensor([25], dtype=torch.int64, device=dev)
    tk0 = torch.zeros((1,), dtype=torch.int32, device=dev)
    tp1 = torch.ones((1,), dtype=torch.float32, device=dev)
    mp0 = torch.zeros((1,), dtype=torch.float32, device=dev)

    # With full q_logits: seed=25 rejects draft=5 and MUST pick token 25.
    for pass_qs in (q_stats_one, None):
        acc_u = torch.zeros((1,), dtype=torch.int32, device=dev)
        tok_u = torch.full((1,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_step(
            -1, 1, p_one, qs_one, dt_one, None, t_one, t_one, seed_25,
            torch.zeros((1,), dtype=torch.int64, device=dev), pass_qs, q_one, acc_u, tok_u,
        )
        acc_f = torch.zeros((1,), dtype=torch.int32, device=dev)
        tok_f = torch.full((1,), -1, dtype=torch.int32, device=dev)
        ns.verify_accept_filtered_step(
            -1, 1, p_one, qs_one, dt_one, None, t_one, t_one, tk0, tp1, mp0, seed_25,
            torch.zeros((1,), dtype=torch.int64, device=dev), pass_qs, q_one, acc_f, tok_f,
        )
        torch.cuda.synchronize()
        assert int(acc_u[0].item()) == 0 and int(tok_u[0].item()) == 25
        assert int(acc_f[0].item()) == 0 and int(tok_f[0].item()) == 25

    # Without q_logits (q_stats only): CUDA unfiltered, CUDA filtered, and CPU fallback agree bit-exact.
    acc_u_nq = torch.zeros((1,), dtype=torch.int32, device=dev)
    tok_u_nq = torch.full((1,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_step(
        -1, 1, p_one, qs_one, dt_one, None, t_one, t_one, seed_25,
        torch.zeros((1,), dtype=torch.int64, device=dev), q_stats_one, None, acc_u_nq, tok_u_nq,
    )
    acc_f_nq = torch.zeros((1,), dtype=torch.int32, device=dev)
    tok_f_nq = torch.full((1,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_filtered_step(
        -1, 1, p_one, qs_one, dt_one, None, t_one, t_one, tk0, tp1, mp0, seed_25,
        torch.zeros((1,), dtype=torch.int64, device=dev), q_stats_one, None, acc_f_nq, tok_f_nq,
    )
    torch.cuda.synchronize()
    acc_py = torch.zeros((1,), dtype=torch.int32)
    tok_py = torch.full((1,), -1, dtype=torch.int32)
    ops.verify_accept_step(
        hx_handle=-1, tp=1, target_logits=p_one.cpu(), query_spans=qs_one.cpu(),
        draft_tokens=dt_one.cpu(), device_req_count=None, temperatures=t_one.cpu(),
        draft_temperatures=t_one.cpu(), rng_seed=seed_25.cpu(),
        rng_counter=torch.zeros((1,), dtype=torch.int64),
        q_stats=q_stats_one.cpu(), q_logits=None, accepted_counts_out=acc_py, next_tokens_out=tok_py,
    )
    assert int(acc_u_nq[0].item()) == int(acc_f_nq[0].item()) == int(acc_py[0].item()) == 0
    assert int(tok_u_nq[0].item()) == int(tok_f_nq[0].item()) == int(tok_py[0].item())

    # Part B: Large-sample unbiasedness verification (N=4096, X ~ Q = [0.5, 0.5, 0] on {5, 15}).
    N = 4096
    p_batch = p_one.unsqueeze(0).expand(N, 2, W).reshape(N * 2, W).contiguous()
    qs_batch = torch.stack(
        [
            torch.arange(0, N * 2, 2, dtype=torch.int32, device=dev),
            torch.full((N,), 2, dtype=torch.int32, device=dev),
            torch.zeros((N,), dtype=torch.int32, device=dev),
        ],
        dim=-1,
    ).contiguous()
    # Half draft=5, half draft=15 (exact Q=[0.5, 0.5, 0]).
    dt_batch = torch.cat(
        [torch.full((N // 2, 1), 5, dtype=torch.int32, device=dev),
         torch.full((N // 2, 1), 15, dtype=torch.int32, device=dev)],
        dim=0,
    ).contiguous()
    q_stats_b = q_stats_one.expand(N, 1, 3).contiguous()
    t_b = torch.ones((N,), dtype=torch.float32, device=dev)
    seeds_b = torch.arange(1, N + 1, dtype=torch.int64, device=dev)
    acc_b = torch.zeros((N,), dtype=torch.int32, device=dev)
    tok_b = torch.full((N,), -1, dtype=torch.int32, device=dev)
    ns.verify_accept_step(
        -1, 1, p_batch, qs_batch, dt_batch, None, t_b, t_b, seeds_b,
        torch.zeros((N,), dtype=torch.int64, device=dev), q_stats_b, None, acc_b, tok_b,
    )
    torch.cuda.synchronize()
    acc_c = acc_b.cpu()
    tok_c = tok_b.cpu()
    dt_c = dt_batch[:, 0].cpu()
    emitted = torch.where(acc_c == 1, dt_c, tok_c)
    emp_acc = float((acc_c == 1).float().mean().item())
    emp_p5 = float((emitted == 5).float().mean().item())
    emp_p15 = float((emitted == 15).float().mean().item())
    emp_p25 = float((emitted == 25).float().mean().item())
    assert abs(emp_acc - 0.25) < 0.025, f"Expected Dirac accept rate ~0.25, got {emp_acc:.4f}"
    assert abs(emp_p5 - 0.25) < 0.025, f"Biased P(5): got {emp_p5:.4f} vs 0.25"
    assert abs(emp_p15 - 0.25) < 0.025, f"Biased P(15): got {emp_p15:.4f} vs 0.25"
    assert abs(emp_p25 - 0.50) < 0.025, f"Biased P(25): got {emp_p25:.4f} vs 0.50"


@pytest.mark.gpu
@requires_sm90
def test_wo_a_double_consume_and_capture_tombstone_isolation() -> None:
    """1) Consuming an FP8-only handoff must demote it to an unwritten-BF16 tombstone so a second
    WO_A(A) refuses BF16 fallback; 2) capturing SparseMLA(bf16_only, out=A) without replaying must
    NOT clear A's eager tombstone, while capture { SparseMLA(bf16_only, out=A); WO_A(A) } succeeds."""
    from tests.keel.helpers.attention import (
        HIDDEN_SIZE,
        O_LORA_RANK,
        _build_sparse_mla_case,
        _make_e8m0_blk32,
    )
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

    ns = _native_ns()
    dev = torch.device("cuda:0")
    tp_mla = 4
    g_loc = 8 // tp_mla
    gen = torch.Generator(device=dev).manual_seed(22604)
    wa_raw, sa_raw, _ = _make_e8m0_blk32(g_loc * O_LORA_RANK, 4096, dev, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_loc * O_LORA_RANK, dev, gen)
    wa_al, sa_al = ns.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_al, sb_al = ns.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa_al_3d = wa_al.view(g_loc, O_LORA_RANK, 4096)

    kwargs_a, out_a, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22605,
    )
    kwargs_b, out_b, _ = _build_sparse_mla_case(
        device=dev, tp_size=tp_mla, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=22606,
    )
    backend_fp8 = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=True, fp8_only=True)
    backend_bf16 = Sm90NativeSparseMlaBackend(tp_size=tp_mla, fp8_wo_handoff=False, fp8_only=False)

    try:
        # 1. Double WO_A(A) after single SparseMLA(fp8_only, A): 1st succeeds, 2nd fails!
        out_a.fill_(99.0)
        backend_fp8._dispatch(**kwargs_a)
        y1 = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        torch.cuda.synchronize()
        assert torch.isfinite(y1.float()).all()
        with pytest.raises(RuntimeError, match="unwritten BF16"):
            ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)

        # Metadata updates bump the version without materializing BF16.
        out_a.transpose_(1, 2).transpose_(1, 2)
        with pytest.raises(RuntimeError, match="unwritten BF16"):
            ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)

        # 2. Capture { SparseMLA(bf16_only, out=A) } (NOT replayed) must NOT clear eager tombstone.
        out_a.fill_(99.0)
        out_b.fill_(-77.0)
        backend_fp8._dispatch(**kwargs_a)
        backend_fp8._dispatch(**kwargs_b)
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        # Warmup BF16 path on out_b (not out_a!) so allocator/plans are ready without writing out_a.
        with torch.cuda.stream(s):
            backend_bf16._dispatch(**kwargs_b)
            _ = ns.attn_wo_ab_small_t(out_b, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        s.synchronize()

        g_write_only = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_write_only, stream=s):
            backend_bf16._dispatch(**kwargs_a)
        s.synchronize()
        # Graph was NOT replayed -> eager WO_A(A) must STILL be rejected!
        with pytest.raises(RuntimeError, match="unwritten BF16"):
            ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)

        # 3. Capture { SparseMLA(bf16_only, out=A); WO_A(A) } succeeds within the same capture,
        # while eager WO_A(A) before replay STILL sees the eager tombstone and fails!
        g_write_and_wo = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_write_and_wo, stream=s):
            backend_bf16._dispatch(**kwargs_a)
            y_cap = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        s.synchronize()
        with pytest.raises(RuntimeError, match="unwritten BF16"):
            ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)

        # Replay g_write_and_wo runs cleanly on GPU.
        with torch.cuda.stream(s):
            g_write_and_wo.replay()
        s.synchronize()
        assert torch.isfinite(y_cap.float()).all()

        # 4. Eager BF16 write clears the eager tombstone and allows eager WO_A(A).
        backend_bf16._dispatch(**kwargs_a)
        y_eager = ns.attn_wo_ab_small_t(out_a, wa_al_3d, sa_al, wb_al, sb_al, False, True)
        torch.cuda.synchronize()
        assert torch.isfinite(y_eager.float()).all()
    finally:
        backend_bf16._dispatch(**kwargs_a)
        backend_bf16._dispatch(**kwargs_b)
        torch.cuda.synchronize()


def _argmax_and_topk_trap_worker(case: str, result_q) -> None:
    phase = "init"
    try:
        ns = _native_ns()
        dev = torch.device("cuda:0")
        if case == "argmax_eager_span_width":
            lv = torch.tensor([5.0, 5.0, 5.0], dtype=torch.float32, device=dev)
            li = torch.tensor([10, 11, 12], dtype=torch.int32, device=dev)
            qs = torch.tensor([[0, 3, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)  # stride=1 < m=2
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_greedy_from_argmax(-1, 1, lv, li, qs, dt, None, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "argmax_graph_span_width_replay":
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                lv = torch.tensor([5.0, 5.0, 5.0], dtype=torch.float32, device=dev)
                li = torch.tensor([10, 11, 12], dtype=torch.int32, device=dev)
                qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
                dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
                acc = torch.zeros((1,), dtype=torch.int32, device=dev)
                tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
                ns.verify_greedy_from_argmax(-1, 1, lv, li, qs, dt, None, None, acc, tok)
            s.synchronize()
            phase = "capture"
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                ns.verify_greedy_from_argmax(-1, 1, lv, li, qs, dt, None, None, acc, tok)
            s.synchronize()
            phase = "valid_replay"
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert int(acc[0].item()) == 1 and int(tok[0].item()) == 11
            phase = "illegal_replay"
            with torch.cuda.stream(s):
                qs[0, 1] = 3
                g.replay()
            s.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "argmax_req_count_oob":
            lv = torch.tensor([5.0, 5.0], dtype=torch.float32, device=dev)
            li = torch.tensor([10, 11], dtype=torch.int32, device=dev)
            qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
            rc = torch.tensor([2], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_greedy_from_argmax(-1, 1, lv, li, qs, dt, rc, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "argmax_row_oob":
            lv = torch.tensor([5.0, 5.0], dtype=torch.float32, device=dev)
            li = torch.tensor([10, 11], dtype=torch.int32, device=dev)
            qs = torch.tensor([[1, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_greedy_from_argmax(-1, 1, lv, li, qs, dt, None, None, acc, tok)
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "local_topk_eager_span_width_greedy":
            lv = torch.tensor([[5.0, 1.0], [5.0, 1.0], [5.0, 1.0]], dtype=torch.float32, device=dev)
            li = torch.tensor([[10, 20], [11, 21], [12, 22]], dtype=torch.int32, device=dev)
            qs = torch.tensor([[0, 3, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_from_local_topk(
                -1, 1, lv, li, qs, dt, None, None, None, None, None, None, None, acc, tok, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "local_topk_eager_span_width_stoch":
            lv = torch.tensor([[10.0, -10.0], [10.0, -10.0], [10.0, -10.0]], dtype=torch.float32, device=dev)
            li = torch.tensor([[10, 20], [11, 21], [12, 22]], dtype=torch.int32, device=dev)
            qs = torch.tensor([[0, 3, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
            temps = torch.ones((1,), dtype=torch.float32, device=dev)
            tk = torch.tensor([2], dtype=torch.int32, device=dev)
            tp = torch.ones((1,), dtype=torch.float32, device=dev)
            mp_t = torch.zeros((1,), dtype=torch.float32, device=dev)
            seeds = torch.tensor([1], dtype=torch.int64, device=dev)
            ctrs = torch.zeros((1,), dtype=torch.int64, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_from_local_topk(
                -1, 1, lv, li, qs, dt, None, temps, tk, tp, mp_t, seeds, ctrs, acc, tok, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
        elif case == "local_topk_graph_span_width_replay":
            s = torch.cuda.Stream(device=dev)
            with torch.cuda.stream(s):
                lv = torch.tensor([[5.0, 1.0], [5.0, 1.0], [5.0, 1.0]], dtype=torch.float32, device=dev)
                li = torch.tensor([[10, 20], [11, 21], [12, 22]], dtype=torch.int32, device=dev)
                qs = torch.tensor([[0, 2, 0]], dtype=torch.int32, device=dev)
                dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
                acc = torch.zeros((1,), dtype=torch.int32, device=dev)
                tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
                ns.verify_accept_from_local_topk(
                    -1, 1, lv, li, qs, dt, None, None, None, None, None, None, None, acc, tok, None,
                )
            s.synchronize()
            phase = "capture"
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                ns.verify_accept_from_local_topk(
                    -1, 1, lv, li, qs, dt, None, None, None, None, None, None, None, acc, tok, None,
                )
            s.synchronize()
            phase = "valid_replay"
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert int(acc[0].item()) == 1 and int(tok[0].item()) == 11
            phase = "illegal_replay"
            with torch.cuda.stream(s):
                qs[0, 1] = 3
                g.replay()
            s.synchronize()
            result_q.put(("ok", phase, ""))
        else:
            lv = torch.tensor([[5.0, 1.0], [5.0, 1.0]], dtype=torch.float32, device=dev)
            li = torch.tensor([[10, 20], [11, 21]], dtype=torch.int32, device=dev)
            qs = torch.tensor([[1, 2, 0]], dtype=torch.int32, device=dev)
            dt = torch.tensor([[10]], dtype=torch.int32, device=dev)
            acc = torch.zeros((1,), dtype=torch.int32, device=dev)
            tok = torch.full((1,), -1, dtype=torch.int32, device=dev)
            phase = "illegal_call"
            ns.verify_accept_from_local_topk(
                -1, 1, lv, li, qs, dt, None, None, None, None, None, None, None, acc, tok, None,
            )
            torch.cuda.synchronize()
            result_q.put(("ok", phase, ""))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("err", phase, repr(exc)))


@pytest.mark.gpu
@requires_sm90
def test_argmax_and_local_topk_verify_bounds_traps() -> None:
    """verify_greedy_from_argmax and verify_accept_from_local_topk must trap before any OOB read
    on illegal request_count, row_capacity, or draft_tokens.row_stride (eager & Graph replay)."""
    ctx = mp.get_context("spawn")
    cases = (
        ("argmax_eager_span_width", "illegal_call"),
        ("argmax_graph_span_width_replay", "illegal_replay"),
        ("argmax_req_count_oob", "illegal_call"),
        ("argmax_row_oob", "illegal_call"),
        ("local_topk_eager_span_width_greedy", "illegal_call"),
        ("local_topk_eager_span_width_stoch", "illegal_call"),
        ("local_topk_graph_span_width_replay", "illegal_replay"),
        ("local_topk_row_oob", "illegal_call"),
    )
    for case, expected_phase in cases:
        q = ctx.Queue()
        p = ctx.Process(target=_argmax_and_topk_trap_worker, args=(case, q))
        p.start()
        p.join(timeout=60)
        assert p.exitcode is not None and not q.empty(), f"{case}: silent exit {p.exitcode}"
        status, phase, msg = q.get_nowait()
        assert status == "err" and phase == expected_phase, f"{case}: got ({status}, {phase}, {msg})"
        assert any(
            k in msg.lower()
            for k in (
                "illegal instruction",
                "trap",
                "device-side assert",
                "unspecified launch failure",
                "cuda_error_launch_failed",
            )
        ), f"{case}: unexpected error {msg}"


@pytest.mark.parametrize("sign", [1, -1])
def test_verify_large_finite_ties_preserve_both_tokens(sign):
    from vllm.keel.models.deepseek_v41 import sampling
    from vllm.keel.models.deepseek_v41.spec_verify import _verify_custom_request
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    params = SamplingParams(temperature=2e-5, top_k=-1, top_p=1.0)
    logits = torch.full((2, 2), sign * 1e35)
    expected = torch.full_like(logits, 0.5)
    assert torch.equal(sampling.compute_sampling_probs(logits[0], params), expected[0])
    assert torch.equal(
        sampling.compute_sampling_probs_batch(logits, [params] * 2), expected
    )
    for token in (0, 1):
        st = SlotState(slot=0, sampling=params, max_new_tokens=8)
        accepted, _ = _verify_custom_request(st, logits, [token], -1.0, logits)
        assert accepted == 1
        for verify in (ops.verify_accept_step, ops.verify_accept_filtered):
            counts = torch.empty(1, dtype=torch.int32)
            verify(
                hx_handle=-1, tp=1, target_logits=logits,
                query_spans=torch.tensor([[0, 2, 0]]),
                draft_tokens=torch.tensor([[token]]), device_req_count=None,
                temperatures=torch.tensor([2e-5]), draft_temperatures=None,
                rng_seed=torch.tensor([7]), rng_counter=None, q_stats=None,
                q_logits=logits.unsqueeze(0), accepted_counts_out=counts,
                next_tokens_out=torch.empty_like(counts),
            )
            assert counts.item() == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_sm90)])
def test_dense_verify_only_full_proposals_inherit_temperature(device):
    from tests.keel.helpers.pipeline import _mini_cfg
    from vllm.keel.models.deepseek_v41.graph_buffers import StaticGraphStepBuffers
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=32, device=torch.device(device)
    )
    buf = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=3, cfg=cfg, workspace=ws,
        stochastic=True, local_vocab_width=64, verify_width=3,
    )
    q = torch.ones((2, 64), device=device)
    dtemps = [-1e-50, -1.0, 0.75]
    for by_slot in ({2: q, 1: q, 0: q}, {2: q, 0: q[:1]}):
        assert buf.populate_verify(
            member_slots=[2, 1, 0], member_positions=[0] * 3,
            member_tokens=[[1, 2, 3]] * 3, temperatures=[1.0] * 3,
            draft_temperatures=dtemps, q_logits_by_slot=by_slot,
        )
        assert buf.draft_temperatures[:3].tolist() == (
            [-1.0, -1.0, 0.75] if 1 in by_slot else [-1.0, 0.0, 0.0]
        )
    assert torch.equal(buf.q_logits_3d[0, :2], q)
    assert not buf.q_logits_3d[1:].any()
    assert dtemps == [-1e-50, -1.0, 0.75]


@pytest.mark.parametrize("custom", [False, True])
def test_missing_or_short_q_matches_explicit_dirac_in_mixed_verify(custom):
    from tests.keel.helpers.draft import (
        _FakeDraftModel,
        _FakeTargetModelForVerify,
        _mini_cfg,
    )
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    cfg = _mini_cfg(vocab_size=32, hidden_size=32)
    q = torch.zeros((2, 32))

    def run(temps):
        ws = DeepSeekV41Workspace(
            cfg, max_seqs=3, max_batch_tokens=32, device=torch.device("cpu")
        )
        ws.bind_mla_latent_pool([
            torch.zeros((3, rows * 288), dtype=torch.uint8) for rows in (32, 64)
        ])
        model = _FakeTargetModelForVerify(
            cfg, ws, _FakeDraftModel(cfg, ws), [5, 6, 7] * 3
        )
        verifier = SpecVerifyExecutor(
            cfg, ws, model, DeepSeekV41StepMetadataBuilder(cfg, ws), rank=0, tp_size=1
        )
        states = [
            SlotState(
                slot=i, sampling=SamplingParams(temperature=1000.0),
                max_new_tokens=8, banned_tokens=(31,) if custom else (),
            )
            for i in range(3)
        ]
        return verifier.execute(
            member_slots=[0, 1, 2], member_positions=[0] * 3,
            member_tokens=[[4, 5, 6]] * 3, temperatures=[1000.0] * 3,
            draft_temperatures=temps, q_logits_by_slot={0: q, 2: q[:1]},
            page_tables={(s, k): [s] for s in range(3) for k in (0, 1)},
            slot_states=states, rng_seeds=[7] * 3,
        )

    actual = run([-1.0] * 3)
    expected = run([-1.0, 0.0, 0.0])
    assert expected.accepted_counts == [2, 0, 0]
    assert actual.emitted_tokens_per_req == expected.emitted_tokens_per_req


@pytest.mark.gpu
@requires_sm90
def test_capture_handoff_capacity_protects_live_storage_across_capture_ids():
    from tests.keel.helpers.attention import _build_sparse_mla_case

    dev = torch.device("cuda:0")
    kwargs, out, _ = _build_sparse_mla_case(
        device=dev, tp_size=4, mode=ops.MLA_MODE_DECODE, long_kv=ops.LONG_KV_C1,
        num_requests=72, rows_per_req=1, ctx_len=2048, populate_data=True, seed=1901,
    )
    fp8 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=True)
    bf16 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
    stream = torch.cuda.Stream(device=dev)
    buffers = [torch.empty_like(out) for _ in range(64)]
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        fp8._dispatch(**kwargs)
        bf16._dispatch(**kwargs)
    stream.synchronize()
    first = torch.cuda.CUDAGraph()
    with torch.cuda.graph(first, stream=stream):
        fp8._dispatch(**dict(kwargs, output=buffers[0].view_as(out)))
    second = torch.cuda.CUDAGraph()
    with torch.cuda.graph(second, stream=stream):
        for buf in buffers[1:]:
            fp8._dispatch(**dict(kwargs, output=buf))
        with pytest.raises(RuntimeError, match="table full"):
            bf16._dispatch(**kwargs)
        with pytest.raises(RuntimeError, match="table full"):
            fp8._dispatch(**kwargs)
        bf16._dispatch(**dict(kwargs, output=buffers[1]))
        fp8._dispatch(**kwargs)
    stream.synchronize()
