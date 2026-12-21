# SPDX-License-Identifier: Apache-2.0
"""Attention projection, expert routing and TP4 mHC parity."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import MhcPingPongBuffers

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 9
            and ops.has_native_attn_proj()
            and ops.has_native_fp4_moe()
        ),
        reason="Requires SM90a CUDA GPU with native attn_proj, FP4 MoE, and mHC kernels",
    ),
]

H = 5120
E_MAIN = 384
K_MAIN = 6
E_DRAFT = 128
K_DRAFT = 3
D_TP4 = 576
SWIGLU_LIMIT = 10.0

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _dequant_ue8m0_blk32(w_fp8: torch.Tensor, exp_u8: torch.Tensor) -> torch.Tensor:
    wf = w_fp8.to(torch.float32)
    N, K = wf.shape
    s = torch.ldexp(torch.ones_like(exp_u8, dtype=torch.float32), exp_u8.to(torch.int32) - 127)
    return (wf.view(N // 32, 32, K // 32, 32) * s.view(N // 32, 1, K // 32, 1)).reshape(N, K)


def _dequant_mxfp4_2d(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], -1)
    sc = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def _moe_fp32_ref_rows(
    x_bf16: torch.Tensor,
    wts: torch.Tensor,
    ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    sample_rows: torch.Tensor,
) -> torch.Tensor:
    x_f32 = x_bf16.index_select(0, sample_rows).float()
    wts_s = wts.index_select(0, sample_rows)
    ids_s = ids.index_select(0, sample_rows)
    out = torch.zeros((sample_rows.numel(), H), device=x_bf16.device, dtype=torch.float32)
    for e in torch.unique(ids_s).tolist():
        tok_idx, k_idx = torch.nonzero(ids_s == e, as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        w13_e = _dequant_mxfp4_2d(w13_u8[e], w13_s[e])
        w2_e = _dequant_mxfp4_2d(w2_u8[e], w2_s[e])
        d_inter = w2_e.shape[1]
        gu = x_f32[tok_idx] @ w13_e.t()
        g = gu[:, :d_inter].clamp(max=SWIGLU_LIMIT)
        u = gu[:, d_inter:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u * wts_s[tok_idx, k_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, h @ w2_e.t())
    return out


# ---------------------------------------------------------------------------
# Attention Projections (WO_A, WO_B, WQB+RoPE, K5) across T=20..640
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [20, 40, 64, 80, 128, 256, 320, 384, 400, 480, 640])
def test_wo_ab_parity(T: int) -> None:
    torch.manual_seed(1900 + T)
    dev = torch.device("cuda")
    h_local, head_dim, g_local, o_rank = 16, 512, 2, 1024
    k_group = (h_local // g_local) * head_dim  # 4096
    n_a = g_local * o_rank  # 2048
    x = torch.randn(T, h_local, head_dim, dtype=torch.bfloat16, device=dev) * 0.25
    wa = (torch.randn(n_a, k_group, device=dev) * 0.25).to(torch.float8_e4m3fn)
    sa = torch.randint(123, 128, (n_a // 32, k_group // 32), dtype=torch.uint8, device=dev)
    wb = (torch.randn(H, n_a, device=dev) * 0.25).to(torch.float8_e4m3fn)
    sb = torch.randint(123, 128, (H // 32, n_a // 32), dtype=torch.uint8, device=dev)

    wa_3d = wa.view(g_local, o_rank, k_group).contiguous()
    sa_3d = sa.view(g_local, o_rank // 32, k_group // 32).contiguous()
    y_native = ops.attn_wo_ab_small_t(x, wa_3d, sa_3d, wb, sb, act_blk128=True)
    wa_ref = _dequant_ue8m0_blk32(wa, sa).view(g_local, o_rank, k_group)
    wb_ref = _dequant_ue8m0_blk32(wb, sb)
    ref_mid = torch.einsum("tgk,grk->tgr", x.float().view(T, g_local, k_group), wa_ref).to(torch.bfloat16).reshape(T, n_a)
    ref_out = ref_mid.float() @ wb_ref.t()
    assert cosine_similarity(y_native, ref_out) > 0.995


@pytest.mark.parametrize("T", [20, 40, 64, 80, 256, 320, 384, 512])
def test_wqb_rope_parity(T: int) -> None:
    torch.manual_seed(1910 + T)
    dev = torch.device("cuda")
    q_rank, h_local, head_dim, nope_dim = 1280, 16, 512, 448
    n_out = h_local * head_dim  # 8192
    qr = torch.randn(T, q_rank, dtype=torch.bfloat16, device=dev) * 0.25
    wb = (torch.randn(n_out, q_rank, device=dev) * 0.25).to(torch.float8_e4m3fn)
    sb = torch.randint(123, 128, (n_out // 32, q_rank // 32), dtype=torch.uint8, device=dev)
    positions = torch.arange(T, dtype=torch.int64, device=dev)
    rope_dim = head_dim - nope_dim
    angles = torch.randn(T + 16, rope_dim // 2, dtype=torch.float32, device=dev)
    cos_sin = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    q_out = ops.attn_wqb_rope(qr, wb, sb, positions, cos_sin, head_dim=head_dim, nope_dim=nope_dim, act_blk128=True)
    ref_q = (qr.float() @ _dequant_ue8m0_blk32(wb, sb).t()).view(T, h_local, head_dim)
    assert cosine_similarity(q_out[..., :nope_dim], ref_q[..., :nope_dim]) > 0.995
    assert cosine_similarity(q_out[..., nope_dim:].float().norm(dim=-1), ref_q[..., nope_dim:].norm(dim=-1)) > 0.995


@pytest.mark.parametrize("T", [40, 80, 128, 320, 384, 512, 640])
def test_k5_parity(T: int) -> None:
    torch.manual_seed(1920 + T)
    dev = torch.device("cuda")
    q_rank, kv_dim = 1280, 512
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    w = (torch.randn(q_rank + kv_dim, H, device=dev) * 0.25).to(torch.float8_e4m3fn)
    s = torch.randint(123, 128, ((q_rank + kv_dim) // 32, H // 32), dtype=torch.uint8, device=dev)
    qn = torch.ones(q_rank, dtype=torch.bfloat16, device=dev)
    kvn = torch.ones(kv_dim, dtype=torch.bfloat16, device=dev)

    qr, kv = ops.attn_k5_small_t(x, w, s, qn, kvn, rms_eps=1e-6, act_blk128=True)
    ref = x.float() @ _dequant_ue8m0_blk32(w, s).t()
    ref_q, ref_kv = ref.split([q_rank, kv_dim], dim=-1)
    ref_q = ref_q * torch.rsqrt(ref_q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    ref_kv = ref_kv * torch.rsqrt(ref_kv.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert cosine_similarity(qr, ref_q) > 0.995
    assert cosine_similarity(kv, ref_kv) > 0.995


# ---------------------------------------------------------------------------
# mHC Mixes T=320, QuadTrim, MoE Hybrid32/Ck40, SortSmall T<=320,
#         Router+Prep T=64, Router FP8, combine_flags|=8 BF16 slots
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [80, 192, 256, 320, 384, 480])
def test_mhc_mixes_low_contention_parity(T: int) -> None:
    torch.manual_seed(1930 + T)
    dev = torch.device("cuda")
    op = torch.ops.keel_deepseek_v41
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.25
    pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
    pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=dev) * 0.01
    hc_sc = torch.ones(3, dtype=torch.float32, device=dev) * 0.01
    hc_bs = torch.zeros(24, dtype=torch.float32, device=dev)
    nw = torch.ones(H, dtype=torch.bfloat16, device=dev)

    # Synchronous (low_contention=False) vs side-stream split_mixes (low_contention=True)
    r_sync, pm_sync, rm_sync, n_sync, pre_sync, _ = op.mhc_fused_post_pre(
        x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
        None, None, False, False,
    )
    r_sp, pm_sp, rm_sp, n_sp, pre_sp, _ = op.mhc_fused_post_pre(
        x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
        None, None, True, False,
    )
    op.mhc_sync_mixes()
    assert torch.equal(r_sync, r_sp)
    assert torch.equal(n_sync, n_sp)
    assert (pm_sync - pm_sp).abs().max().item() < 1e-4
    assert (rm_sync - rm_sp).abs().max().item() < 1e-4
    assert (pre_sync - pre_sp).abs().max().item() < 1e-4


@pytest.mark.parametrize("B,active", [(8, 4), (32, 4), (80, 4), (96, 3)])
def test_mhc_trim_block_rows_quad(B: int, active: int) -> None:
    torch.manual_seed(1940 + B)
    dev = torch.device("cuda")
    bs = 5
    res = torch.randn(B * bs, 4, H, dtype=torch.bfloat16, device=dev)
    pre = torch.randn(B * bs, 4, dtype=torch.float32, device=dev)
    post = torch.randn(B * bs, 4, dtype=torch.float32, device=dev)
    rmix = torch.randn(B * bs, 4, 4, dtype=torch.float32, device=dev)

    got = torch.ops.keel_deepseek_v41.mhc_trim_block_rows_quad(res, pre, post, rmix, B, bs, active)
    ref = (
        res.view(B, bs, 4, H)[:, :active].reshape(B * active, 4, H).contiguous(),
        pre.view(B, bs, 4)[:, :active].reshape(B * active, 4).contiguous(),
        post.view(B, bs, 4)[:, :active].reshape(B * active, 4).contiguous(),
        rmix.view(B, bs, 4, 4)[:, :active].reshape(B * active, 4, 4).contiguous(),
    )
    for g, r in zip(got, ref):
        assert torch.equal(g, r)


@pytest.mark.parametrize("E,K,T", [
    (E_MAIN, K_MAIN, 64),
    (E_MAIN, K_MAIN, 160),
    (E_MAIN, K_MAIN, 240),
    (E_MAIN, K_MAIN, 320),
    (E_MAIN, K_MAIN, 512),
    (E_DRAFT, K_DRAFT, 240),
    (E_DRAFT, K_DRAFT, 320),
])
def test_moe_hybrid32_and_prepped_bf16_slots(E: int, K: int, T: int) -> None:
    torch.manual_seed(1950 + E + T)
    dev = torch.device("cuda")
    op = torch.ops.keel_deepseek_v41
    w13 = torch.randint(0, 256, (E, 2 * D_TP4, H // 2), dtype=torch.uint8, device=dev)
    s13 = torch.randint(123, 128, (E, 2 * D_TP4, H // 32), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, D_TP4 // 2), dtype=torch.uint8, device=dev)
    s2 = torch.randint(123, 128, (E, H, D_TP4 // 32), dtype=torch.uint8, device=dev)
    b1_w13, b1_w2 = op.moe_fp4_pack_weights(w13, s13, w2, s2, 4)
    op.moe_fp4_prepare(4, max(T, 512), True)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.25
    gate_w = torch.randn(E, H, dtype=torch.bfloat16, device=dev) * 0.05
    bias = torch.randn(E, dtype=torch.float32, device=dev) * 0.02
    x_sc = (x.abs().amax(dim=-1).float().clamp(min=1e-6) / 448.0).contiguous()
    x_fp8 = (x.float() / x_sc.unsqueeze(1)).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()

    # Verify router_prep + routed_prepped with fused_combine=False, bf16_slots=True (including T=64 high_t_bm==0!)
    tw, ti = op.moe_fp4_router_prep(
        x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", None, None, None, x_fp8, x_sc
    )
    slots_bf16 = op.moe_fp4_routed_prepped(
        x, tw, ti, b1_w13, b1_w2, 4, E, None, None, None, False, False, 0, x_fp8, x_sc, True
    )
    assert slots_bf16.dtype == torch.bfloat16
    assert slots_bf16.shape == (T * K, H)
    out = op.moe_combine_slots(slots_bf16, ti, None, None, False)

    # Check numerical parity against FP32 dequantized MXFP4 reference on sampled rows
    sample_rows = torch.linspace(0, T - 1, steps=min(16, T), device=dev).long()
    ref = _moe_fp32_ref_rows(x, tw, ti, w13, s13, w2, s2, sample_rows)
    assert cosine_similarity(out.index_select(0, sample_rows), ref) > 0.992


@pytest.mark.parametrize("T", [160, 320, 512])
def test_router_topk_fp8_and_skip_bf16_normed(T: int) -> None:
    torch.manual_seed(1960 + T)
    dev = torch.device("cuda")
    op = torch.ops.keel_deepseek_v41
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.5
    res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.5
    pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
    pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=dev) * 0.01
    hc_sc = torch.ones(3, dtype=torch.float32, device=dev) * 0.01
    hc_bs = torch.zeros(24, dtype=torch.float32, device=dev)
    nw = torch.ones(H, dtype=torch.bfloat16, device=dev)

    fp8_tok = torch.empty(T, H, dtype=torch.uint8, device=dev)
    fp8_sc = torch.empty(T, dtype=torch.float32, device=dev)
    res_o = torch.empty_like(res)
    norm_sentinel = torch.full((T, H), 1.25, dtype=torch.bfloat16, device=dev)
    pm_o = torch.empty_like(pm)
    rm_o = torch.empty_like(rm)
    pre_o = torch.empty_like(pre)

    # skip_bf16_normed=True with fp8_tok_out alone must succeed and leave norm_sentinel untouched
    op.mhc_fused_post_pre(
        x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
        None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
        None, None, True, False, res_o, norm_sentinel, pm_o, rm_o, pre_o,
        True, None, None, True, fp8_tok, fp8_sc,
    )
    op.mhc_sync_mixes()
    assert torch.all(norm_sentinel == 1.25)

    w_gate = torch.randn(E_MAIN, H, dtype=torch.bfloat16, device=dev) * 0.05
    bias = torch.randn(E_MAIN, dtype=torch.float32, device=dev) * 0.02
    w_fp8, i_fp8 = op.moe_router_topk_fp8(fp8_tok, fp8_sc, w_gate, bias, K_MAIN, True, 1.5, "sqrtsoftplus")
    x_deq = (fp8_tok.view(torch.float8_e4m3fn).float() * fp8_sc.unsqueeze(1)).to(torch.bfloat16)
    w_ref, i_ref = op.moe_router_topk(x_deq, w_gate, bias, K_MAIN, True, 1.5, "sqrtsoftplus")
    # Exact match against BF16 router on dequantized FP8 activations (tolerance for FP32 reduction order)
    assert (i_fp8 == i_ref).float().mean().item() > 0.98
    assert (w_fp8 - w_ref).abs().max().item() < 0.02


def test_ping_pong_fp8_tok_alloc_threshold() -> None:
    dev = torch.device("cuda")
    pp159 = MhcPingPongBuffers(159, dev)
    pp160 = MhcPingPongBuffers(160, dev)
    assert pp159.fp8_tok_buffers() is None
    assert pp160.fp8_tok_buffers() is not None
    fp8, sc = pp160.fp8_tok_buffers()
    assert fp8.shape == (160, H) and sc.shape == (160,)


# ---------------------------------------------------------------------------
# 4-GPU TP4 Oneshot (epoch + F32 inbox clear) & Auto threshold parity
# ---------------------------------------------------------------------------


def _tp4_mhc_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    op = torch.ops.keel_deepseek_v41
    handle = int(op.mhc_comm_create(rank, world, 512, True, True))
    for kind in (0, 1):
        while True:
            blob = op.mhc_comm_export_blob(handle, kind)
            blobs = [None] * world
            dist.all_gather_object(blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
            if int(op.mhc_comm_import_blobs(handle, kind, packed)) == 0:
                break
    dist.barrier()

    torch.manual_seed(1970)
    hc_fn = torch.randn(24, 4 * H, dtype=torch.float32, device=dev) * 0.01
    hc_sc = torch.ones(3, dtype=torch.float32, device=dev) * 0.01
    hc_bs = torch.zeros(24, dtype=torch.float32, device=dev)
    nw = torch.ones(H, dtype=torch.bfloat16, device=dev)

    # Test Oneshot BF16, FP32, Combine, and Auto (T=40, 80, 96, 112, 128, 320) across multiple epochs
    for T, dtype in [(40, torch.bfloat16), (48, torch.float32), (80, torch.bfloat16), (96, torch.bfloat16), (112, torch.bfloat16), (320, torch.bfloat16)]:
        torch.manual_seed(2000 + T + rank)
        x = torch.randn(T, H, dtype=dtype, device=dev) * 0.2
        torch.manual_seed(3000 + T)
        res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.2
        pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
        rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
        pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25

        # Run 3 iterations to stress epoch parity flip & deferred s.epoch + inbox clear
        for _ in range(3):
            r_auto, _, _, n_auto, _, _ = op.mhc_junction_tp_step(
                handle, x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                0, None, None, True, None, None, None, None, None, True,
            )
            r_p2p, _, _, n_p2p, _, _ = op.mhc_junction_tp_step(
                handle, x, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                2, None, None, True, None, None, None, None, None, True,
            )
            op.mhc_sync_mixes()
            torch.cuda.synchronize()
            assert (n_auto.float() - n_p2p.float()).abs().max().item() <= 1e-2
            assert (r_auto.float() - r_p2p.float()).abs().max().item() <= 1e-2

    # Test Oneshot Combine (T=80, 112) vs P2P Combine
    for T in (80, 112):
        torch.manual_seed(4000 + T + rank)
        slots = torch.randn(T * K_MAIN, H, dtype=torch.bfloat16, device=dev) * 0.1
        torch.manual_seed(5000 + T)
        ids = torch.randint(0, E_MAIN, (T, K_MAIN), dtype=torch.int32, device=dev)
        sh = torch.randn(T, H, dtype=torch.bfloat16, device=dev) * 0.1
        res = torch.randn(T, 4, H, dtype=torch.bfloat16, device=dev) * 0.2
        pm = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
        rm = torch.eye(4, dtype=torch.float32, device=dev).unsqueeze(0).expand(T, 4, 4).contiguous()
        pre = torch.ones(T, 4, dtype=torch.float32, device=dev) * 0.25
        for _ in range(3):
            r_os, _, _, n_os, _, _ = op.mhc_junction_tp_step_combine(
                handle, slots, ids, sh, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                1, None, None, True, None, None, None, None, None, True,
            )
            r_p2p, _, _, n_p2p, _, _ = op.mhc_junction_tp_step_combine(
                handle, slots, ids, sh, res, pm, rm, pre, hc_fn, hc_sc, hc_bs, nw,
                None, None, None, None, False, 1e-6, 1e-6, 1.0, 20, 1e-6, 1e-6,
                2, None, None, True, None, None, None, None, None, True,
            )
            op.mhc_sync_mixes()
            torch.cuda.synchronize()
            assert torch.equal(n_os, n_p2p)
            assert torch.equal(r_os, r_p2p)

    op.mhc_comm_close(handle)
    dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 CUDA GPUs for TP4 test")
def test_tp4_mhc_oneshot_and_auto_parity() -> None:
    mp.spawn(_tp4_mhc_worker, args=(4, free_port()), nprocs=4, join=True)


def test_router_retains_bf16_for_combined_fallback(monkeypatch):
    from vllm.keel.models.deepseek_v41 import moe

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ROUTER_FP8", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "0")
    monkeypatch.setattr(moe, "has_native_moe_router_topk_fp8", lambda: True)
    monkeypatch.setattr(moe, "_OP_FP4_ROUTED_SUPPORTS_PREQUANT", True)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", "256")

    def skip(rows, *, uncombined=True, draft=False):
        return moe.can_skip_router_bf16(
            uncombined=uncombined, rows=rows, tp_size=4, is_draft=draft
        )

    assert not skip(160)
    assert not skip(256)
    assert skip(257)
    assert not skip(257, uncombined=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", "300")
    assert not skip(300)
    assert skip(301)
    assert skip(257, draft=True)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM", "0")
    assert not skip(301)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "1")
    assert not skip(301)
