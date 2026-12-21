# SPDX-License-Identifier: Apache-2.0
"""Kernel parity at dispatch boundaries and long context lengths."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.long_context import _make_clustered_mxfp4_index_data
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

pytestmark = pytest.mark.gpu


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


def _dequant_ue8m0_blk32(w_fp8: torch.Tensor, exp_u8: torch.Tensor) -> torch.Tensor:
    wf = w_fp8.to(torch.float32)
    N, K = wf.shape
    s = torch.ldexp(torch.ones_like(exp_u8, dtype=torch.float32), exp_u8.to(torch.int32) - 127)
    return (wf.view(N // 32, 32, K // 32, 32) * s.view(N // 32, 1, K // 32, 1)).reshape(N, K)


def _dequant_prealigned_k128(w_fp8: torch.Tensor, sc_t: torch.Tensor) -> torch.Tensor:
    wf = w_fp8.to(torch.float32)
    N, K = wf.shape
    n_blk = N // 32
    k_blk = (K + 127) // 128
    assert sc_t.shape == (k_blk, n_blk)
    s = sc_t.t().contiguous()  # [N/32, ceil(K/128)]
    s_n = s.repeat_interleave(32, dim=0)
    s_full = s_n.repeat_interleave(128, dim=1)[:, :K]
    return wf * s_full


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms) * w.float()


def _apply_rope_interleaved_ref(
    q: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, nope_dim: int
) -> torch.Tensor:
    out = q.float().clone()
    cs = cos_sin[positions.long()]  # [T, 64]
    cos = cs[:, :32].unsqueeze(1)
    sin = cs[:, 32:64].unsqueeze(1)
    qr = out[:, :, nope_dim:].clone()
    x0 = qr[..., 0::2]
    x1 = qr[..., 1::2]
    out[:, :, nope_dim::2] = x0 * cos - x1 * sin
    out[:, :, nope_dim + 1 :: 2] = x0 * sin + x1 * cos
    return out


# ============================================================================
# 1. Prealigned K5 + SWA K5 + WQB+RoPE (T=1..512, incl. T=9..32 & T=257..384)
# ============================================================================


@requires_sm90
@pytest.mark.parametrize(
    "T", [1, 2, 7, 8, 9, 10, 12, 16, 17, 20, 24, 32, 48, 64, 128, 256, 280, 320, 336, 384, 448]
)
def test_k5_wqb_chained_and_standalone_parity(T: int) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22000 + T)
    q_dim, kv_dim, n_k5 = 1280, 512, 1792
    n_wqb, hd, nd = 8192, 512, 448
    eps = 1e-6

    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    wk5_raw = (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sk5_raw = torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev)
    wk5, sk5 = ns.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)

    wqb_raw = (torch.randn((n_wqb, q_dim), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sqb_raw = torch.randint(124, 128, (n_wqb // 32, q_dim // 32), dtype=torch.uint8, device=dev)
    wqb, sqb = ns.attn_prealign_e8m0_k128(wqb_raw, sqb_raw)

    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev) + 0.1 * torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev) + 0.1 * torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)

    positions = torch.arange(T, dtype=torch.int32, device=dev)
    ang = torch.randn((max(T + 16, 1024), 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()

    # Chained K5 -> WQB+RoPE (exercises K5 QR K128 FP8 handoff at T > 8!)
    qr, kv = ops.attn_k5_small_t(x, wk5, sk5, qw, kvw, rms_eps=eps, act_blk128=True)
    q_out = ops.attn_wqb_rope(qr, wqb, sqb, positions, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)

    # Standalone WQB+RoPE without handoff (fresh tensor invalidates handoff)
    qr_copy = qr.clone()
    q_standalone = ops.attn_wqb_rope(qr_copy, wqb, sqb, positions, cos_sin, head_dim=hd, nope_dim=nd, act_blk128=True)

    # FP32 references
    wk5_ref = _dequant_prealigned_k128(wk5, sk5)
    raw_k5 = x.float() @ wk5_ref.t()
    qr_ref = _rmsnorm_ref(raw_k5[:, :q_dim], qw, eps)
    kv_ref = _rmsnorm_ref(raw_k5[:, q_dim:], kvw, eps)
    wqb_ref = _dequant_prealigned_k128(wqb, sqb)
    q_pre_ref = (qr_ref.to(torch.bfloat16).float() @ wqb_ref.t()).view(T, n_wqb // hd, hd)
    q_ref = _apply_rope_interleaved_ref(q_pre_ref, positions, cos_sin, nd)

    cos_qr, _, rel_qr = _err_stats(qr, qr_ref)
    cos_kv, _, rel_kv = _err_stats(kv, kv_ref)
    cos_q, _, rel_q = _err_stats(q_out, q_ref)
    cos_qs, _, _ = _err_stats(q_standalone, q_ref)
    assert cos_qr > 0.996 and rel_qr < 0.08, f"T={T} K5 qr cos={cos_qr} rel={rel_qr}"
    assert cos_kv > 0.996 and rel_kv < 0.08, f"T={T} K5 kv cos={cos_kv} rel={rel_kv}"
    assert cos_q > 0.995 and rel_q < 0.10, f"T={T} WQB chained cos={cos_q} rel={rel_q}"
    assert cos_qs > 0.995, f"T={T} WQB standalone cos={cos_qs}"
    # Chained handoff and standalone quant on same qr must match closely
    assert cosine_similarity(q_out, q_standalone) > 0.9999

    # Also test attn_wqb_rope_from_fp8 directly (especially T=280..384 128x128 path)
    if T in (9, 16, 32, 256, 280, 320, 384):
        qr_fp8, qr_sc = _quant_fp8_k128_ref(qr)
        q_from_fp8 = ns.attn_wqb_rope_from_fp8(qr_fp8, qr_sc, wqb, sqb, positions, cos_sin, hd, nd)
        assert cosine_similarity(q_from_fp8, q_ref) > 0.995


@requires_sm90
@pytest.mark.parametrize("T", [8, 9, 16, 17, 20, 24, 32])
def test_mhc_k5_small_t_swa_prealigned_parity(T: int) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22100 + T)
    q_dim, kv_dim, n_k5 = 1280, 512, 1792
    eps = 1e-6

    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    wk5_raw = (torch.randn((n_k5, H), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sk5_raw = torch.randint(124, 128, (n_k5 // 32, H // 32), dtype=torch.uint8, device=dev)
    wk5, sk5 = ns.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)
    qw = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev)
    kvw = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev)

    positions = torch.arange(T, dtype=torch.int32, device=dev)
    ang = torch.randn((max(T + 16, 256), 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()

    ring_cap = 256
    ring_stride = ring_cap * 528
    swa_rings = torch.zeros((T * ring_stride,), dtype=torch.uint8, device=dev)
    req_slot_ids = torch.arange(T, dtype=torch.int32, device=dev)
    row_requests = torch.arange(T, dtype=torch.int32, device=dev)

    qr, kv = ns.mhc_attn_k5_small_t_swa(
        x, wk5, sk5, qw, kvw, eps, True,
        positions, cos_sin, swa_rings, req_slot_ids, row_requests,
        ring_cap, ring_stride, None, None, None,
    )

    wk5_ref = _dequant_prealigned_k128(wk5, sk5)
    raw = x.float() @ wk5_ref.t()
    qr_ref = _rmsnorm_ref(raw[:, :q_dim], qw, eps)
    kv_ref = _rmsnorm_ref(raw[:, q_dim:], kvw, eps)
    assert cosine_similarity(qr, qr_ref) > 0.996
    assert cosine_similarity(kv, kv_ref) > 0.996

    # Verify CUDA Graph capture & replay bit-exactness on T=20 (prealigned FP8 WGMMA path)
    if T == 20:
        swa_rings_cg = torch.zeros_like(swa_rings)
        # Warmup
        ns.mhc_attn_k5_small_t_swa(
            x, wk5, sk5, qw, kvw, eps, True,
            positions, cos_sin, swa_rings_cg, req_slot_ids, row_requests,
            ring_cap, ring_stride, None, None, None,
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        swa_rings_cg.zero_()
        with torch.cuda.graph(g):
            qr_g, kv_g = ns.mhc_attn_k5_small_t_swa(
                x, wk5, sk5, qw, kvw, eps, True,
                positions, cos_sin, swa_rings_cg, req_slot_ids, row_requests,
                ring_cap, ring_stride, None, None, None,
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(qr_g, qr)
        assert torch.equal(kv_g, kv)
        assert torch.equal(swa_rings_cg, swa_rings)


# ============================================================================
# 2. WO_AB Stream-K T=129..256 + WO_B 128x128 T=129..192 (small_t & from_fp8)
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("T", [1, 8, 16, 64, 128, 129, 144, 160, 180, 192, 193, 200, 224, 240, 256, 280, 384])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_wo_ab_prealigned_parity(T: int, out_fp32: bool) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22200 + T + (1000 if out_fp32 else 0))
    h_local, hd, g_local, o_rank = 16, 512, 2, 1024
    k_group = 4096
    n_a = g_local * o_rank

    x = torch.randn((T, h_local, hd), dtype=torch.bfloat16, device=dev) * 0.25
    wa_raw = (torch.randn((n_a, k_group), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sa_raw = torch.randint(124, 128, (n_a // 32, k_group // 32), dtype=torch.uint8, device=dev)
    wa, sa = ns.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_raw = (torch.randn((H, n_a), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sb_raw = torch.randint(124, 128, (H // 32, n_a // 32), dtype=torch.uint8, device=dev)
    wb, sb = ns.attn_prealign_e8m0_k128(wb_raw, sb_raw)

    y = ops.attn_wo_ab_small_t(x, wa, sa, wb, sb, out_fp32=out_fp32, act_blk128=True)

    wa_ref = _dequant_prealigned_k128(wa, sa).view(g_local, o_rank, k_group)
    wb_ref = _dequant_prealigned_k128(wb, sb)
    mid_ref = torch.einsum("tgk,grk->tgr", x.float().view(T, g_local, k_group), wa_ref).reshape(T, n_a)
    ref_out = mid_ref @ wb_ref.t()

    cos, _, rel = _err_stats(y, ref_out)
    assert cos > 0.995 and rel < 0.12, f"WO_AB T={T} fp32={out_fp32} cos={cos} rel={rel}"

    # Also test attn_wo_ab_from_fp8 + CUDA Graph replay bit-exactness on key Stream-K points
    if T in (144, 192, 200, 256) and not out_fp32:
        x_fp8, x_sc = _quant_fp8_k128_ref(x.reshape(T, g_local * k_group))
        y_f8 = ns.attn_wo_ab_from_fp8(x_fp8, x_sc, wa, sa, wb, sb, False)
        assert cosine_similarity(y_f8, ref_out) > 0.995

        # CUDA Graph determinism (Stream-K must be 100% bit-exact across replays)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_cg = ns.attn_wo_ab_from_fp8(x_fp8, x_sc, wa, sa, wb, sb, False)
        g.replay()
        torch.cuda.synchronize()
        y_cg_1 = y_cg.clone()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(y_cg, y_cg_1)
        assert torch.equal(y_cg, y_f8)


# ============================================================================
# 3. SharedMLP Prequant K128 (T=193..255 BN=128 DownProj, T=385..511 H_BLK=128)
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("T", [16, 32, 64, 128, 192, 193, 200, 224, 240, 255, 256, 384, 385, 400, 448, 480, 511, 512])
def test_shared_mlp_prequant_k128_parity(T: int) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22300 + T)
    I = 576  # TP4 shared intermediate
    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
    wgu_raw = (torch.randn((2 * I, H), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sgu_raw = torch.randint(124, 128, (2 * I // 32, H // 32), dtype=torch.uint8, device=dev)
    wgu, sgu = ns.attn_prealign_e8m0_k128(wgu_raw, sgu_raw)
    wdn_raw = (torch.randn((H, I), device=dev) * 0.25).to(torch.float8_e4m3fn)
    sdn_raw = torch.randint(124, 128, (H // 32, I // 32), dtype=torch.uint8, device=dev)
    wdn, sdn = ns.attn_prealign_e8m0_k128(wdn_raw, sdn_raw)

    x_fp8, x_sc = _quant_fp8_k128_ref(x)
    y = ns.moe_shared_mlp_prequant_k128(
        x_fp8, x_sc.view(torch.float32), wgu, sgu, wdn, sdn, SWIGLU_LIMIT, None, False
    )

    wgu_ref = _dequant_prealigned_k128(wgu, sgu)
    wdn_ref = _dequant_prealigned_k128(wdn, sdn)
    gu = x.float() @ wgu_ref.t()
    gate = gu[:, :I].clamp(max=SWIGLU_LIMIT)
    up = gu[:, I:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    ref = (F.silu(gate) * up) @ wdn_ref.t()

    cos, _, rel = _err_stats(y, ref)
    assert cos > 0.995 and rel < 0.12, f"SharedMLP T={T} cos={cos} rel={rel}"


# ============================================================================
# 4. FP4 MoE Main (g8_max_t=256, bm824@384) & Draft (g8->bm82@257) Parity
# ============================================================================


@requires_sm90
@pytest.mark.parametrize(
    "E,K,T",
    [
        (384, 6, 160),
        (384, 6, 192),
        (384, 6, 256),
        (384, 6, 257),
        (384, 6, 280),
        (384, 6, 384),
        (384, 6, 448),
        (128, 3, 240),
        (128, 3, 256),
        (128, 3, 257),
        (128, 3, 320),
    ],
)
def test_fp4_moe_main_and_draft_parity(E: int, K: int, T: int) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22400 + E + T)
    I = 576
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w13_s = torch.randint(123, 127, (E, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(123, 127, (E, H, I // 32), dtype=torch.uint8, device=dev)
    b1_w13, b1_w2 = ns.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
    ns.moe_fp4_prepare(4, max(T, 512), True)

    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.15
    # Deterministic unique top-K expert IDs per token
    scores = torch.randn((T, E), dtype=torch.float32, device=dev)
    tids = scores.topk(K, dim=-1).indices.to(torch.int32).contiguous()
    tw = torch.softmax(torch.randn((T, K), dtype=torch.float32, device=dev), dim=-1).contiguous()

    slots = ns.moe_fp4_routed(x, tw, tids, b1_w13, b1_w2, 4, E)
    y = ns.moe_combine_slots(slots, tids, None, None, False)

    # Verify against FP32 reference on 12 sampled rows spanning start/mid/end
    sample_idx = torch.linspace(0, T - 1, steps=min(12, T), device=dev).long().unique()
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

    cos, _, rel = _err_stats(y.index_select(0, sample_idx), ref)
    assert cos > 0.992 and rel < 0.15, f"MoE E={E} K={K} T={T} cos={cos} rel={rel}"


# ============================================================================
# 5. LM Head Fused Argmax Normal-AB Parity (T=129..160 & T=257..320)
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("W", [32320, 16160])
@pytest.mark.parametrize("T", [128, 129, 144, 160, 180, 256, 257, 280, 320, 336, 384])
def test_lm_head_argmax_and_logits_parity(W: int, T: int) -> None:
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22500 + W + T)
    eps = 1e-6

    x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.3
    nw = torch.ones((H,), dtype=torch.bfloat16, device=dev) + 0.05 * torch.randn((H,), dtype=torch.bfloat16, device=dev)
    w = torch.randn((W, H), dtype=torch.bfloat16, device=dev) * 0.15
    # Inject a distinct clear winner per row so BF16/FP32 argmax is unambiguous
    winners = torch.randint(0, W, (T,), device=dev)
    x_norm = _rmsnorm_ref(x, nw, eps)
    logits_ref = x_norm.to(torch.bfloat16).float() @ w.float().t()
    # Boost winner row weights slightly for deterministic argmax check across T rows
    w_boosted = w.clone()
    for t in range(min(T, 32)):
        w_boosted[winners[t]] = (x_norm[t] / (x_norm[t].norm() + 1e-6) * 5.0).to(torch.bfloat16)
    logits_ref = _rmsnorm_ref(x, nw, eps).to(torch.bfloat16).float() @ w_boosted.float().t()

    max_vals, max_ids = ns.rmsnorm_lm_head_local_argmax(
        x, nw, eps, w_boosted, 0
    )
    logits_full = ns.rmsnorm_lm_head(x, nw, eps, w_boosted)

    ref_vals, ref_ids = logits_ref.max(dim=-1)
    assert torch.equal(max_ids[:32], ref_ids[:32]), f"W={W} T={T} argmax mismatch on boosted rows"
    cos_v, max_abs_v, _ = _err_stats(max_vals, ref_vals)
    cos_l, _, _ = _err_stats(logits_full, logits_ref)
    assert cos_v > 0.9995 and max_abs_v < 0.25, f"W={W} T={T} max_vals cos={cos_v} max_abs={max_abs_v}"
    assert cos_l > 0.9995, f"W={W} T={T} full logits cos={cos_l}"


# ============================================================================
# 6. SparseMLA TP4 Verify R=6 (B=56..64, T=336..384) & 256K Long-Context Parity
# ============================================================================


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_C2, ops.LONG_KV_C1, ops.LONG_KV_NONE])
@pytest.mark.parametrize("B,R", [(8, 6), (48, 6), (56, 6), (64, 6), (64, 5)])
def test_sparse_mla_verify_r6_parity(
    monkeypatch: pytest.MonkeyPatch, long_kv: int, B: int, R: int
) -> None:
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    dev = torch.device("cuda:0")
    ctx = 32768 if long_kv != ops.LONG_KV_NONE else 4096
    kwargs, out, ref_meta = _build_realkv_div_case(
        long_kv=long_kv, B=B, R=R, ctx=ctx, tp_size=4, device=dev,
        overlap=0.65, seed=22600 + long_kv * 100 + B * 7 + R,
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()

    # Verify first, middle, and last requests against exact FP32 reference
    for req_i in sorted({0, B // 2, B - 1}):
        for loc_r in (0, R - 1):
            row = req_i * R + loc_r
            ref_row = _ref_mla_row(ref_meta, req_i, loc_r)
            cos, max_abs, rel = _err_stats(out[row], ref_row)
            assert cos > 0.9995 and rel < 0.03, (
                f"SparseMLA long_kv={long_kv} B={B} R={R} row={row}: cos={cos} max_abs={max_abs} rel={rel}"
            )


@requires_sm90
def test_sparse_mla_256k_long_context_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stress 262,144-token context (C2=131,072 slots, C1=262,144 slots) for zero int32 overflow."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DECODE_MLA_SHADOW", "0")
    dev = torch.device("cuda:0")
    for long_kv in (ops.LONG_KV_C2, ops.LONG_KV_C1):
        kwargs, out, ref_meta = _build_realkv_div_case(
            long_kv=long_kv, B=2, R=6, ctx=262144, tp_size=4, device=dev,
            overlap=0.65, seed=22700 + long_kv,
        )
        backend = Sm90NativeSparseMlaBackend(tp_size=4)
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        for req_i in (0, 1):
            for loc_r in (0, 5):
                row = req_i * 6 + loc_r
                ref_row = _ref_mla_row(ref_meta, req_i, loc_r)
                cos, max_abs, rel = _err_stats(out[row], ref_row)
                assert cos > 0.9995 and rel < 0.03, (
                    f"SparseMLA 256K long_kv={long_kv} row={row}: cos={cos} max_abs={max_abs} rel={rel}"
                )


# ============================================================================
# 7. Indexer FullScan 4K/256K TP1==TP4 Parity & 1M-Position Overflow Stress
# ============================================================================


def _tp4_indexer_parity_worker(rank: int, port: int, cases: list[tuple[int, int, int, int]], out_q) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=4,
        rank=rank,
    )
    ns = _native_ns()
    try:
        handle = int(ns.indexer_tp_create(rank, 4, 4096))
        blob = ns.indexer_tp_export_blob(handle).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(4)]
        dist.all_gather(gathered, blob)
        ns.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())
        dist.barrier()
        ws = torch.empty((96 * 1024 * 1024,), dtype=torch.uint8, device=dev)
        rpp = 64

        results = []
        for ctx_len, B, R, is_source in cases:
            T = B * R
            num_pages_req = ctx_len // rpp
            q_u8, q_s, w_f, k_cache, _ = _make_clustered_mxfp4_index_data(
                num_tokens_q=T, num_kv_rows=ctx_len, rows_per_page=rpp,
                device=dev, seed=22800 + ctx_len + B * 13 + R * 3 + is_source,
            )
            pt = torch.arange(num_pages_req, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1).contiguous()
            rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R)
            rl = torch.full((T,), ctx_len, dtype=torch.int32, device=dev)
            tk_tp4 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cb_tp4 = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_source else None

            ns.indexer_full_scan_tp_sharded(
                handle, q_u8, q_s, w_f, k_cache, pt, rr, rl,
                tk_tp4, cb_tp4, rpp, 8, ctx_len, ws, None, None, False, R,
            )
            torch.cuda.synchronize()

            if rank == 0:
                tk_tp1 = torch.empty_like(tk_tp4)
                cb_tp1 = torch.empty_like(cb_tp4) if is_source else None
                ns.indexer_full_scan(
                    q_u8, q_s, w_f, k_cache, pt, rr, rl,
                    tk_tp1, cb_tp1, rpp, 8, ctx_len, ws, None, None, False, R,
                )
                torch.cuda.synchronize()
                recalls = []
                for t in range(T):
                    s1 = set(tk_tp1[t].tolist())
                    s4 = set(tk_tp4[t].tolist())
                    recalls.append(len(s1 & s4) / max(1, len(s1)))
                results.append((ctx_len, B, R, is_source, min(recalls)))
        if rank == 0:
            out_q.put(results)
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_sm90
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires >= 4 SM90 GPUs for TP4 Indexer test")
def test_indexer_tp4_short_and_256k_parity() -> None:
    port = free_port()
    cases = [
        # (ctx_len, B, R, is_source)
        # Short-ctx 4K Verify at B=7..12
        (4096, 6, 5, 0),
        (4096, 7, 5, 0),
        (4096, 8, 5, 0),
        (4096, 12, 5, 0),
        # 256K small-B Verify at B=1..6
        (262144, 1, 5, 0),
        (262144, 2, 5, 0),
        (262144, 4, 5, 0),
        (262144, 6, 5, 0),
        (262144, 8, 5, 0),
        (262144, 1, 5, 1),
        (262144, 4, 5, 1),
        (262144, 8, 5, 1),
    ]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(_tp4_indexer_parity_worker, args=(port, cases, q), nprocs=4, join=True)
    results = q.get(timeout=120)
    for ctx_len, B, R, is_source, min_recall in results:
        # 4K B=6..12 and 256K B=1..6 use FP32 R1 Split-K on both TP1 & TP4 (exact recall >= 0.999);
        # 256K B>=8 uses FP16 L2-MR5 scores on TP4 vs FP32 on TP1 (boundary ties allow >= 0.990).
        min_req = 0.990 if (ctx_len >= 262144 and B * R >= 32) else 0.999
        assert min_recall >= min_req, (
            f"Indexer TP4 vs TP1 recall={min_recall:.6f} < {min_req} at ctx={ctx_len} B={B} R={R} src={is_source}"
        )


@pytest.mark.slow
@requires_sm90
def test_indexer_1m_position_overflow_stress() -> None:
    """Stress Indexer FullScan with 1,048,576-position virtual context (16,384 pages x 64 rows)
    mapped onto 16,384 distinct physical pages to guarantee zero int32 byte-offset or position overflow."""
    ns = _native_ns()
    dev = torch.device("cuda:0")
    torch.manual_seed(22900)
    B, R = 2, 5
    T = B * R
    rpp = 64
    num_pages = 16384  # 16,384 * 64 = 1,048,576 positions!
    # Planar MXFP4 index_k_cache: [num_pages, rpp * 68] uint8 = [data (rpp*64), scales (rpp*4)]
    k_cache = torch.zeros((num_pages, rpp * 68), dtype=torch.uint8, device=dev)
    k_data = k_cache[:, : rpp * 64].view(num_pages, rpp, 64)
    k_scales = k_cache[:, rpp * 64 :].view(num_pages, rpp, 4)
    k_data.copy_(torch.randint(0, 256, (num_pages, rpp, 64), dtype=torch.uint8, device=dev))
    k_scales.fill_(64)  # tiny 2^-63 scale
    planted_pos = [1048570, 1048000, 1000000, 524288, 64]
    for p in planted_pos:
        pg = p // rpp
        off = p % rpp
        k_data[pg, off, :] = 0x77    # +6.0 nibbles
        k_scales[pg, off, :] = 132   # 2^+5 scale
    k_cache = k_cache.contiguous()

    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1).contiguous()
    rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R)
    rl = torch.full((T,), 1048576, dtype=torch.int32, device=dev)
    q_u8 = torch.full((T, 32, 64), 0x77, dtype=torch.uint8, device=dev)
    q_s = torch.full((T, 32, 4), 127, dtype=torch.uint8, device=dev)
    w_f = torch.ones((T, 32), dtype=torch.float32, device=dev)
    tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
    ws = torch.empty((96 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    ns.indexer_full_scan(
        q_u8, q_s, w_f, k_cache, pt, rr, rl,
        tk, None, rpp, 8, 1048576, ws, None, None, False, R,
    )
    torch.cuda.synchronize()
    for t in range(T):
        found = set(tk[t].tolist())
        for p in planted_pos:
            assert p in found, f"Planted 1M position {p} missing from row {t} top-k!"
