# SPDX-License-Identifier: Apache-2.0
"""MoE Dyn128 (TP4 & TP8, 4-bucket BM, 3-seg h_fp8, C2/Ovl)
and Prefill Indexer/Compressor FP8 & sharded full-scan thresholds."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import (
    KeelCompressor,
    KeelDeepSeekV41Attention,
    KeelIndexer,
    _use_sharded_full_scan,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability()[0] >= 9
            and ops.has_native_fp4_moe()
            and ops.has_native_indexer()
        ),
        reason="Requires SM90a CUDA GPU with native FP4 MoE and Indexer kernels",
    ),
]

E_MAIN = 384
K_MAIN = 6
H_MAIN = 5120
SWIGLU_LIMIT = 10.0

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm() / (bf.norm() + 1e-12))


def _dequant_mxfp4_2d(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], -1)
    sc = torch.ldexp(torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127)
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def _dequant_mxfp4_q(q_u8: torch.Tensor, s_i32: torch.Tensor) -> torch.Tensor:
    s_u8 = s_i32.contiguous().view(torch.uint8).reshape(*s_i32.shape, 4)
    return _dequant_mxfp4_2d(q_u8, s_u8)


def _moe_fp32_ref_sample(
    x_bf16: torch.Tensor,
    wts: torch.Tensor,
    ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    sample_rows: torch.Tensor,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    x_f32 = x_bf16.index_select(0, sample_rows).float()
    wts_s = wts.index_select(0, sample_rows)
    ids_s = ids.index_select(0, sample_rows)
    out = torch.zeros((sample_rows.numel(), H_MAIN), device=x_bf16.device, dtype=torch.float32)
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
    if shared_out is not None:
        out = out + shared_out.index_select(0, sample_rows).float()
    return out


def _make_boundary_routing(T: int = 4096, seed: int = 1801) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    probs = torch.ones(E_MAIN, device="cuda", dtype=torch.float32) / E_MAIN
    ids = torch.multinomial(probs.expand(T, E_MAIN), K_MAIN, replacement=False, generator=g).to(torch.int32)
    wts = torch.softmax(torch.randn((T, K_MAIN), device="cuda", dtype=torch.float32, generator=g), dim=-1)

    boundary_counts = [1, 31, 32, 33, 64, 65, 96, 97, 127, 128, 129, 257]
    ids_cpu = ids.cpu()
    mask_reserved = ids_cpu < len(boundary_counts)
    ids_cpu[mask_reserved] = 100 + (ids_cpu[mask_reserved] % 200)
    for row in range(T):
        seen = set()
        for k in range(K_MAIN):
            e = int(ids_cpu[row, k])
            while e in seen or e < len(boundary_counts):
                e = (e + 1) % E_MAIN
            seen.add(e)
            ids_cpu[row, k] = e
    cursor = 0
    probe_rows = []
    for e_idx, cnt in enumerate(boundary_counts):
        for r in range(cursor, cursor + cnt):
            ids_cpu[r, 0] = e_idx
        probe_rows.extend([cursor, cursor + cnt - 1])
        cursor += cnt
    return (
        ids_cpu.to(device="cuda", dtype=torch.int32).contiguous(),
        wts.contiguous(),
        torch.tensor(sorted(set(probe_rows)), device="cuda", dtype=torch.long),
    )


def _build_moe_weights(tp: int, seed: int = 1800):
    D = 2304 // tp
    torch.manual_seed(seed + tp)
    ops.moe_fp4_prepare(tp, 4096, alloc_scratch=True)
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D, H_MAIN // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D, H_MAIN // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E_MAIN, H_MAIN, D // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H_MAIN, D // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), device="cuda", dtype=torch.uint8)
    return w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch


@pytest.mark.parametrize("tp", [4, 8])
def test_moe_dyn128_4bucket_boundary_and_direct_reduce(monkeypatch, tp: int) -> None:
    """Verify 4-bucket Dyn128 (BM in {32, 64, 96, 128}) across TP4 and TP8,
    covering default, Ck40, Ovl, C2/3segH, OutMode 0/1/2."""
    w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch = _build_moe_weights(tp)
    ns = torch.ops.keel_deepseek_v41
    T = 4096
    gen = torch.Generator(device="cuda").manual_seed(1810 + tp)
    x = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    shared = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.25).to(torch.bfloat16)
    ids, wts, sample = _make_boundary_routing(T, seed=1820 + tp)
    ref_sample = _moe_fp32_ref_sample(x, wts, ids, w13, w13_s, w2, w2_s, sample, shared_out=shared)

    # Baseline fixed BM=128
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "0")
    sl_fixed = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, True)
    out_fixed = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    ns.moe_combine_slots(sl_fixed, ids, shared, out_fixed, False)

    configs = [
        ("default", {"KEEL_DEEPSEEK_V41_MOE_DYN128": "1", "KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK": "80", "KEEL_DEEPSEEK_V41_MOE_H_FP8": "0"}, True),
        ("ck40_noovl", {"KEEL_DEEPSEEK_V41_MOE_DYN128": "1", "KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK": "40", "KEEL_DEEPSEEK_V41_MOE_H_FP8": "0"}, True),
        ("ovl_ck80", {"KEEL_DEEPSEEK_V41_MOE_DYN128": "1", "KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL": "1", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK": "80", "KEEL_DEEPSEEK_V41_MOE_H_FP8": "0"}, True),
        ("3segh", {"KEEL_DEEPSEEK_V41_MOE_DYN128": "1", "KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER": "1" if tp == 4 else "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL": "0", "KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK": "80", "KEEL_DEEPSEEK_V41_MOE_H_FP8": "1"}, False),
    ]
    for label, em, expect_exact in configs:
        for k, v in em.items():
            monkeypatch.setenv(k, v)
        for bf16_slots in (True, False):
            out = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
            sl = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, bf16_slots)
            ns.moe_combine_slots(sl, ids, shared, out, False)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all(), f"tp={tp} {label} slots={bf16_slots}: non-finite"
            cos_ref = cosine_similarity(out.index_select(0, sample), ref_sample)
            rel_ref = _rel_l2(out.index_select(0, sample), ref_sample)
            assert cos_ref > 0.995, f"tp={tp} {label} slots={bf16_slots}: cos_ref={cos_ref:.6f}"
            assert rel_ref < 0.08, f"tp={tp} {label} slots={bf16_slots}: rel_ref={rel_ref:.5f}"
            cos_fix = cosine_similarity(out, out_fixed)
            min_cos = 0.9999 if (expect_exact and bf16_slots) else 0.997
            assert cos_fix > min_cos, f"tp={tp} {label} slots={bf16_slots}: cos_fix={cos_fix:.6f}"

    # Verify Direct-Reduce BF16 (OutMode=2) on both h_bf16 and 3segH
    gate_w = (torch.randn((E_MAIN, H_MAIN), device="cuda", generator=gen) * 0.05).to(torch.bfloat16)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK", "80")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE", "1")
    for h_fp8 in ("0", "1"):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", h_fp8)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER", "1" if (tp == 4 and h_fp8 == "1") else "0")
        tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K_MAIN, True, 1.5, "sqrtsoftplus", scratch)
        ref_sl = ns.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, False)
        ref_dr = ns.moe_combine_slots(ref_sl, ti, shared, None, False)
        tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K_MAIN, True, 1.5, "sqrtsoftplus", scratch)
        dr_out = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, tp, E_MAIN, scratch, shared, None, True, False, 0)
        torch.cuda.synchronize()
        assert torch.isfinite(dr_out).all()
        assert cosine_similarity(dr_out, ref_dr) > 0.9995


@pytest.mark.parametrize("tp", [4, 8])
def test_moe_dyn128_3seg_h_fp8_zero_segment_edge_case(monkeypatch, tp: int) -> None:
    """Verify Horner 3-segment rescale handles zero segments and extreme scale ratios cleanly."""
    D = 2304 // tp
    torch.manual_seed(1830 + tp)
    ops.moe_fp4_prepare(tp, 4096, alloc_scratch=True)
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D, H_MAIN // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D, H_MAIN // 32), device="cuda", dtype=torch.uint8)
    # Zero out segment 0 on expert 0, segment 1 on expert 1, segment 2 on expert 2, and all on expert 3
    seg_d = D // 3
    w13[0, :seg_d] = 0
    w13[1, seg_d : 2 * seg_d] = 0
    w13[2, 2 * seg_d : D] = 0
    w13[3, :] = 0
    w2 = torch.randint(0, 256, (E_MAIN, H_MAIN, D // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H_MAIN, D // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), device="cuda", dtype=torch.uint8)

    T = 4096
    x = (torch.randn((T, H_MAIN), device="cuda") * 0.5).to(torch.bfloat16)
    ids, wts, _ = _make_boundary_routing(T, seed=1840 + tp)

    ns = torch.ops.keel_deepseek_v41
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK", "80")

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER", "0")
    sl_bf16 = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, True)
    out_bf16 = ns.moe_combine_slots(sl_bf16, ids, None, None, False)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER", "1" if tp == 4 else "0")
    sl_fp8 = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, True)
    out_fp8 = ns.moe_combine_slots(sl_fp8, ids, None, None, False)
    torch.cuda.synchronize()

    assert torch.isfinite(out_fp8).all()
    assert cosine_similarity(out_fp8, out_bf16) > 0.997


@pytest.mark.slow
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("h_fp8", ["0", "1"])
def test_moe_dyn128_cudagraph_replay_determinism(monkeypatch, tp: int, h_fp8: str) -> None:
    _, _, _, _, b1_w13, b1_w2, scratch = _build_moe_weights(tp, seed=1850)
    ns = torch.ops.keel_deepseek_v41
    T = 4096
    gen = torch.Generator(device="cuda").manual_seed(1860 + tp)
    x = (torch.randn((T, H_MAIN), device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    ranks = torch.arange(1, E_MAIN + 1, device="cuda", dtype=torch.float32)
    probs = ranks.pow(-1.05)
    probs = probs / probs.sum()
    ids = torch.multinomial(probs.expand(T, E_MAIN), K_MAIN, replacement=False, generator=gen).to(torch.int32).contiguous()
    wts = torch.softmax(torch.randn((T, K_MAIN), device="cuda", dtype=torch.float32, generator=gen), dim=-1).contiguous()

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_OVL", "0")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_W2_CK", "80")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_H_FP8", h_fp8)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_DYN128_CLUSTER", "1" if (tp == 4 and h_fp8 == "1") else "0")

    out_eager = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    sl_e = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, True)
    ns.moe_combine_slots(sl_e, ids, None, out_eager, False)
    torch.cuda.synchronize()

    out_graph = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sl_g = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, tp, E_MAIN, scratch, 0, None, None, True)
        ns.moe_combine_slots(sl_g, ids, None, out_graph, False)
    torch.cuda.synchronize()

    for _ in range(3):
        out_graph.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_graph, out_eager)


@pytest.mark.parametrize("T", [16, 17, 128, 1024, 4096])
def test_indexer_wq_b_hight_fused_parity(T: int) -> None:
    """Verify fused High-T indexer.wq_b + RoPE + MXFP4 parity for fp32 blk128 and e8m0 blk32."""
    ns = torch.ops.keel_deepseek_v41
    torch.manual_seed(1870 + T)
    N, K = 4096, 1280
    qr = (torch.randn((T, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w_bf16 = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    pos = torch.arange(T, device="cuda", dtype=torch.int32)
    angles = torch.arange(max(T, 64), device="cuda", dtype=torch.float32)[:, None] * (
        10000.0 ** (-torch.arange(0, 32, device="cuda", dtype=torch.float32)[None, :] / 32.0)
    )
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    wts = torch.randn((T, 32), device="cuda", dtype=torch.float32).contiguous()
    sm_scale = 128.0**-0.5
    hd_scale = 32.0**-0.5

    q_ref_in = F.linear(qr, w_bf16).view(T, 32, 128)
    q0, s0, w0 = ns.indexer_q_rope_mxfp4_quant(pos, q_ref_in, cos_sin, wts, sm_scale, hd_scale)
    dq0 = _dequant_mxfp4_q(q0, s0)

    # 1. FP32 block-128 scales
    w_blk = w_bf16.float().view(N // 128, 128, K // 128, 128)
    w_sc128 = (w_blk.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-6).contiguous()
    w_fp8_128 = (w_blk / w_sc128[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(N, K).contiguous()
    q1, s1, w1 = ns.indexer_wq_b_rope_mxfp4_quant(qr, w_fp8_128, w_sc128, pos, cos_sin, wts, sm_scale, hd_scale)
    dq1 = _dequant_mxfp4_q(q1, s1)
    assert torch.isfinite(dq1).all() and torch.isfinite(w1).all()
    assert cosine_similarity(dq1, dq0) > 0.992
    assert float((w1 - w0).abs().max().item()) < 1e-5

    # 2. E8M0 block-32 scales
    w_blk32 = w_bf16.float().view(N // 32, 32, K // 32, 32)
    w_sc32_raw = (w_blk32.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)
    w_sc_e8m0_32 = (torch.ceil(torch.log2(w_sc32_raw)).to(torch.int32) + 127).clamp(1, 254).to(torch.uint8).contiguous()
    w_sc_pow2 = torch.ldexp(torch.ones_like(w_sc32_raw), w_sc_e8m0_32.to(torch.int32) - 127)
    w_fp8_32 = (w_blk32 / w_sc_pow2[:, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(N, K).contiguous()
    q2, s2, w2 = ns.indexer_wq_b_rope_mxfp4_quant(qr, w_fp8_32, w_sc_e8m0_32, pos, cos_sin, wts, sm_scale, hd_scale)
    dq2 = _dequant_mxfp4_q(q2, s2)
    assert torch.isfinite(dq2).all() and torch.isfinite(w2).all()
    assert cosine_similarity(dq2, dq0) > 0.990
    assert float((w2 - w0).abs().max().item()) < 1e-5


@pytest.mark.parametrize("N,block_n,out_fp32", [(512, 32, True), (1024, 32, True), (32, 1, False)])
@pytest.mark.parametrize("T", [17, 129, 4096])
def test_indexer_fp8_linear_compressor_and_weights_proj(N: int, block_n: int, out_fp32: bool, T: int) -> None:
    """Verify FP8 prequant linear matches BF16 reference for C1/C2 compressor and weights_proj."""
    ns = torch.ops.keel_deepseek_v41
    torch.manual_seed(1880 + N + T)
    K = 5120
    x = (torch.randn((T, K), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    w = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    ref = F.linear(x, w).float()

    w_fp8, w_sc = ns.indexer_quant_bf16_weight_fp8_k128(w, block_n)

    # Quantize x along K=128 blocks in both FP32 and E8M0 (int32) scale layouts
    t_pad = ((T + 127) // 128) * 128
    x_blk = x.float().view(T, K // 128, 128)
    x_amax = x_blk.abs().amax(dim=-1)
    x_sc_f32_raw = (x_amax / 448.0).clamp(min=1e-12)
    x_fp8_f32 = (x_blk / x_sc_f32_raw.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(T, K).contiguous()
    x_sc_f32 = torch.zeros((K // 128, t_pad), device="cuda", dtype=torch.float32)
    x_sc_f32[:, :T] = x_sc_f32_raw.t()
    out_f32sc = ns.indexer_fp8_linear_from_prequant(x_fp8_f32, x_sc_f32, w_fp8, w_sc, out_fp32)
    assert out_f32sc.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert torch.isfinite(out_f32sc).all()
    assert cosine_similarity(out_f32sc, ref) > 0.998
    assert _rel_l2(out_f32sc, ref) < 0.06

    # E8M0 power-of-two IEEE float32 bits stored as int32 (matches mhc.attn_entry prequant FP8 output)
    e8 = (torch.ceil(torch.log2(x_sc_f32_raw)).to(torch.int32) + 127).clamp(1, 254)
    sc_pow2 = torch.ldexp(torch.ones_like(x_sc_f32_raw), e8 - 127)
    x_fp8_e8 = (x_blk / sc_pow2.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).reshape(T, K).contiguous()
    x_sc_i32 = torch.zeros((K // 128, t_pad), device="cuda", dtype=torch.int32)
    x_sc_i32[:, :T] = sc_pow2.view(torch.int32).t()
    out_i32sc = ns.indexer_fp8_linear_from_prequant(x_fp8_e8, x_sc_i32, w_fp8, w_sc, out_fp32)
    assert out_i32sc.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert torch.isfinite(out_i32sc).all()
    assert cosine_similarity(out_i32sc, ref) > 0.998
    assert _rel_l2(out_i32sc, ref) < 0.06


def test_use_sharded_full_scan_thresholds() -> None:
    """Verify _use_sharded_full_scan enables TP-sharded full scan for 2x4K/4x2K prefill
    while keeping short decode unsharded."""
    fn = _use_sharded_full_scan
    # (tp_size, candidate_source, num_tokens, max_visible)
    # 2x4K C2 (T=8192, max_vis=2048) & 4x2K C2 (T=8192, max_vis=1024) & 1x2K C2 (T=2048, max_vis=1024)
    assert fn(4, False, 8192, 2048) is True
    assert fn(4, False, 8192, 1024) is True
    assert fn(4, False, 2048, 1024) is True
    # Large context decode still uses TP-sharded
    assert fn(4, False, 16, 4096) is True
    # Short decode & tiny context stay unsharded
    assert fn(4, False, 32, 1024) is False
    assert fn(4, False, 8192, 512) is False
    assert fn(1, False, 8192, 4096) is False


def test_can_use_fp8_aux_projs_enables_skip_bf16_attn_normed(monkeypatch) -> None:
    """Verify KeelCompressor/KeelIndexer prequant FP8 readiness lets L2/8/14 skip BF16 attn_in."""
    dummy_comp = types.SimpleNamespace(
        fused_wkv_wgate=types.SimpleNamespace(
            weight=torch.randn((1024, 5120), device="cuda", dtype=torch.bfloat16)
        ),
        _fp8_wkv_cache=None,
    )
    dummy_idx = types.SimpleNamespace(
        weights_proj=types.SimpleNamespace(
            weight=torch.randn((32, 5120), device="cuda", dtype=torch.bfloat16)
        ),
        _fp8_weights_proj_cache=None,
    )
    dummy_comp._get_fp8_wkv_pair = types.MethodType(KeelCompressor._get_fp8_wkv_pair, dummy_comp)
    dummy_idx._get_fp8_weights_proj_pair = types.MethodType(KeelIndexer._get_fp8_weights_proj_pair, dummy_idx)
    dummy_attn = types.SimpleNamespace(compressor=dummy_comp, indexer=dummy_idx, use_native_sm90=True)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_COMP_FP8", "1")
    assert KeelDeepSeekV41Attention._can_use_fp8_aux_projs(dummy_attn, 4096) is True
    assert KeelDeepSeekV41Attention._can_use_fp8_aux_projs(dummy_attn, 32) is False
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_COMP_FP8", "0")
    assert KeelDeepSeekV41Attention._can_use_fp8_aux_projs(dummy_attn, 4096) is False
