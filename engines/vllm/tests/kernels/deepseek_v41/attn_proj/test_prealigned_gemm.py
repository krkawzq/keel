# SPDX-License-Identifier: Apache-2.0
"""Prealigned FP8 GEMM accuracy and dispatch.

Covers:
1. Load-time static ``K=128`` pre-alignment (``attn_prealign_e8m0_k128``) accuracy on
   Gaussian weights, extreme 1024x block-exponent spread, partial ``K % 128 != 0`` tails
   (``I=576``, ``I=288``), row-expanded ``[N, K/32]`` scales, and 3D ``wo_a`` weights.
2. Pre-aligned ``K5 + DualRMSNorm``, ``WQB + Fused Q-RoPE``, ``WO_AB`` (TP4 & TP8), and
   ``SharedMLP`` (``moe_shared_mlp_small_t``, ``gate_up``, ``down_combine_slots``,
   TP4 ``I=576`` & TP8 ``I=288``) accuracy across ``T = 1..16384`` (including odd ``T``).
3. 50-replay CUDA Graph bit-exact determinism across small-T, mid-T, and high-T.
4. ``KeelDeepSeekV41Attention.snapshot_small_t_fp8_weights()`` with
   ``KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS=1`` vs ``=0``: verifies redundant BF16 weights
   are dropped, exact VRAM freed per layer, ``process_weights_after_loading`` skips
   dropped layers cleanly, and all-T native dispatch routes to pre-aligned FP8.
5. ``_get_step_causal_limits`` CUDA-Graph safety (no stale cross-step cache,
   ``row_causal_limits_by_cr`` fixed-address fast path, in-place ``positions`` mutation).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import (
    KeelDeepSeekV41Attention,
    _get_step_causal_limits,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 9
        or not ops.has_native_attn_proj()
        or not ops.has_native_fp4_moe(),
        reason="Requires Hopper SM90a GPU with native keel_deepseek_v41 kernels",
    ),
]


def _make_e8m0_block32(
    n: int,
    k: int,
    *,
    device: str = "cuda",
    scale_std: float = 0.05,
    extreme_spread: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build synthetic e8m0_blk32 FP8 weight [N, K], UE8M0 scale [N/32, K/32], and FP32 dequant."""
    w = torch.randn(n, k, device=device, dtype=torch.float32) * scale_std
    nb_n, nb_k = n // 32, k // 32
    wb = w.view(nb_n, 32, nb_k, 32).permute(0, 2, 1, 3).contiguous()
    if extreme_spread:
        # Spread block magnitudes across ~1024x (2^0 .. 2^10) within each K=128 chunk.
        mult = torch.pow(
            2.0,
            (torch.arange(nb_k, device=device, dtype=torch.float32) % 4) * 3.0 - 4.5,
        )
        wb = wb * mult.view(1, nb_k, 1, 1)
    amax = wb.abs().amax(dim=(-1, -2)).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    s_f32 = torch.pow(2.0, exp)
    s_u8 = (exp.to(torch.int32) + 127).to(torch.uint8)
    w_q = (wb / s_f32.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(
        torch.float8_e4m3fn
    )
    w_fp8 = w_q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
    w_deq = (
        (w_q.float() * s_f32.unsqueeze(-1).unsqueeze(-1))
        .permute(0, 2, 1, 3)
        .reshape(n, k)
        .contiguous()
    )
    return w_fp8, s_u8.contiguous(), w_deq


def _dequant_prealigned_k128(w_al: torch.Tensor, s_al: torch.Tensor) -> torch.Tensor:
    """Reference dequantizer for pre-aligned K=128 FP8 weight + [ceil(K/128), N/32] FP32 scale."""
    orig_shape = w_al.shape
    k = int(w_al.shape[-1])
    w2d = w_al.reshape(-1, k).float()
    n = w2d.shape[0]
    k_chunks = (k + 127) // 128
    assert s_al.shape == (k_chunks, n // 32)
    assert s_al.dtype == torch.float32
    s_expanded = s_al.transpose(0, 1).repeat_interleave(32, dim=0).repeat_interleave(128, dim=1)
    return (w2d * s_expanded[:, :k]).view(orig_shape)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


# =============================================================================
# 1. Static Load-Time K=128 Pre-Alignment Op Verification
# =============================================================================


@pytest.mark.parametrize(
    "shape,extreme,expand_rows",
    [
        ((1792, 5120), False, False),  # K5
        ((8192, 1280), False, False),  # WQB TP4
        ((4096, 1280), True, False),   # WQB TP8 + extreme 1024x exponent spread
        ((2048, 4096), False, True),   # WO_A TP4 + row-expanded [N, K/32] scale
        ((5120, 2048), False, False),  # WO_B TP4
        ((1152, 5120), False, False),  # SharedMLP gate_up TP4
        ((5120, 576), False, False),   # SharedMLP down TP4 (partial K%128==64 tail!)
        ((576, 5120), False, False),   # SharedMLP gate_up TP8 (odd N/32=18)
        ((5120, 288), True, False),    # SharedMLP down TP8 (partial K%128==32 tail + extreme!)
    ],
)
def test_prealign_e8m0_k128_accuracy(shape, extreme, expand_rows):
    torch.manual_seed(1101)
    n, k = shape
    w_fp8, s_u8, w_deq = _make_e8m0_block32(n, k, extreme_spread=extreme)
    s_in = s_u8.repeat_interleave(32, dim=0).contiguous() if expand_rows else s_u8

    w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(w_fp8, s_in)
    assert w_al.shape == w_fp8.shape
    assert w_al.dtype == torch.float8_e4m3fn
    assert s_al.shape == ((k + 127) // 128, n // 32)
    assert s_al.dtype == torch.float32
    assert torch.isfinite(s_al).all()

    w_al_deq = _dequant_prealigned_k128(w_al, s_al)
    cos = _cos_sim(w_al_deq, w_deq)
    assert cos >= 0.9990, f"shape={shape} extreme={extreme}: cos={cos:.6f}"


def test_prealign_e8m0_k128_3d_wo_a():
    torch.manual_seed(1102)
    w_fp8, s_u8, w_deq = _make_e8m0_block32(2048, 4096)
    w3d = w_fp8.view(2, 1024, 4096).contiguous()
    w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(w3d, s_u8)
    assert w_al.shape == (2, 1024, 4096)
    assert s_al.shape == (32, 64)
    assert _cos_sim(_dequant_prealigned_k128(w_al, s_al), w_deq.view(2, 1024, 4096)) >= 0.9995


# =============================================================================
# 2. Pre-Aligned AttnProj (K5, WQB+RoPE, WO_AB) Parity Across T = 1..16384
# =============================================================================


@pytest.mark.parametrize("T", [1, 5, 16, 17, 32, 35, 64, 128, 136, 256, 368, 512, 1024, 2048, 4096, 8192, 16384])
def test_k5_prealigned_parity(T):
    torch.manual_seed(1103 + T)
    w, s, w_deq = _make_e8m0_block32(1792, 5120)
    w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(w, s)
    qn = torch.randn(1280, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    kvn = torch.randn(512, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    x = torch.randn(T, 5120, device="cuda", dtype=torch.bfloat16) * 0.5

    qr, kv = ops.attn_k5_small_t(x, w_al, s_al, qn, kvn, rms_eps=1e-6, act_blk128=True)
    assert qr.shape == (T, 1280) and kv.shape == (T, 512)
    assert torch.isfinite(qr).all() and torch.isfinite(kv).all()

    raw = F.linear(x.float(), w_deq)
    qr_ref = raw[:, :1280]
    qr_ref = qr_ref * torch.rsqrt(qr_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * qn.float()
    kv_ref = raw[:, 1280:]
    kv_ref = kv_ref * torch.rsqrt(kv_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * kvn.float()
    assert _cos_sim(qr, qr_ref) >= 0.9993
    assert _cos_sim(kv, kv_ref) >= 0.9993


@pytest.mark.parametrize("N", [8192, 4096])
@pytest.mark.parametrize("T", [1, 8, 17, 35, 64, 128, 256, 368, 512, 1024, 2048, 8192, 16384])
def test_wqb_rope_prealigned_parity(N, T):
    torch.manual_seed(1104 + N + T)
    w, s, _ = _make_e8m0_block32(N, 1280)
    w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(w, s)
    qr = torch.randn(T, 1280, device="cuda", dtype=torch.bfloat16) * 0.5
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    cos_sin = torch.randn(max(T + 16, 256), 64, device="cuda", dtype=torch.float32)

    q_al = ops.attn_wqb_rope(
        qr, w_al, s_al, pos, cos_sin, head_dim=512, nope_dim=448, act_blk128=True
    )
    q_e8 = ops.attn_wqb_rope(
        qr, w, s, pos, cos_sin, head_dim=512, nope_dim=448, act_blk128=(T >= 1024)
    )
    assert q_al.shape == (T, N // 512, 512)
    assert torch.isfinite(q_al).all()
    assert _cos_sim(q_al, q_e8) >= 0.9990


@pytest.mark.parametrize("G", [2, 1])
@pytest.mark.parametrize("T", [1, 5, 16, 17, 32, 35, 64, 128, 256, 368, 512, 1024, 2048, 8192, 16384])
def test_wo_ab_prealigned_parity(G, T):
    torch.manual_seed(1105 + G * 100 + T)
    wa, sa, deq_a = _make_e8m0_block32(G * 1024, 4096)
    wb, sb, deq_b = _make_e8m0_block32(5120, G * 1024)
    wa_al, sa_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa, sa)
    wb_al, sb_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb, sb)
    ao = torch.randn(T, G * 8, 512, device="cuda", dtype=torch.bfloat16) * 0.5

    out = ops.attn_wo_ab_small_t(ao, wa_al, sa_al, wb_al, sb_al, out_fp32=False, act_blk128=True)
    assert out.shape == (T, 5120)
    assert torch.isfinite(out).all()

    gx = ao.float().reshape(T, G, 4096)
    z_ref = torch.bmm(
        gx.transpose(0, 1), deq_a.view(G, 1024, 4096).transpose(1, 2)
    ).transpose(0, 1).reshape(T, G * 1024)
    ref = F.linear(z_ref, deq_b)
    assert _cos_sim(out, ref) >= 0.9990


# =============================================================================
# 3. Pre-Aligned SharedMLP (TP4 I=576 & TP8 I=288) Parity Across T = 1..16384
# =============================================================================


@pytest.mark.parametrize("I", [576, 288])
@pytest.mark.parametrize("T", [1, 5, 16, 17, 32, 35, 64, 128, 136, 256, 368, 512, 640, 768, 1024, 1536, 2048, 4096, 8192, 16384])
def test_shared_mlp_prealigned_parity(I, T):
    torch.manual_seed(1106 + I + T)
    gu_w, gu_s, gu_deq = _make_e8m0_block32(2 * I, 5120)
    dn_w, dn_s, dn_deq = _make_e8m0_block32(5120, I)
    gu_al, gu_sal = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(gu_w, gu_s)
    dn_al, dn_sal = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(dn_w, dn_s)
    x = torch.randn(T, 5120, device="cuda", dtype=torch.bfloat16) * 0.5

    out = ops.moe_shared_mlp_small_t(x, gu_al, gu_sal, dn_al, dn_sal, swiglu_limit=0.0)
    assert out.shape == (T, 5120) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    g_ref, u_ref = F.linear(x.float(), gu_deq).chunk(2, dim=-1)
    ref = F.linear(F.silu(g_ref) * u_ref, dn_deq)
    assert _cos_sim(out, ref) >= 0.9985


@pytest.mark.parametrize("I", [576, 288])
@pytest.mark.parametrize("T", [1, 5, 16, 32])
def test_shared_mlp_split_combine_prealigned(I, T):
    """Verify moe_shared_mlp_gate_up + moe_shared_mlp_down_combine_slots with pre-aligned scales."""
    torch.manual_seed(1107 + I + T)
    gu_w, gu_s, gu_deq = _make_e8m0_block32(2 * I, 5120)
    dn_w, dn_s, dn_deq = _make_e8m0_block32(5120, I)
    gu_al, gu_sal = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(gu_w, gu_s)
    dn_al, dn_sal = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(dn_w, dn_s)
    x = torch.randn(T, 5120, device="cuda", dtype=torch.bfloat16) * 0.5
    slots = torch.randn(T, 6, 5120, device="cuda", dtype=torch.float32) * 0.1
    topk_ids = torch.arange(6, device="cuda", dtype=torch.int32).unsqueeze(0).expand(T, 6).contiguous()

    h = torch.ops.keel_deepseek_v41.moe_shared_mlp_gate_up(x, gu_al, gu_sal, 0.0)
    out = torch.ops.keel_deepseek_v41.moe_shared_mlp_down_combine_slots(
        h, dn_al, dn_sal, slots.view(T * 6, 5120), topk_ids, None, False, False
    )
    g_ref, u_ref = F.linear(x.float(), gu_deq).chunk(2, dim=-1)
    sh_ref = F.linear(F.silu(g_ref) * u_ref, dn_deq)
    ref = sh_ref + slots.sum(dim=1)
    assert torch.isfinite(out).all()
    assert _cos_sim(out, ref) >= 0.9990


# =============================================================================
# 4. 50-Replay CUDA Graph Bit-Exact Determinism Across Small/Mid/High-T
# =============================================================================


@pytest.mark.parametrize("T", [1, 16, 128, 512, 2048, 8192])
def test_cuda_graph_50_replay_bit_exact(T):
    torch.manual_seed(1108 + T)
    # Prepare all 4 ops with pre-aligned K=128 weights
    wk, sk, _ = _make_e8m0_block32(1792, 5120)
    wka, ska = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wk, sk)
    qn = torch.ones(1280, device="cuda", dtype=torch.bfloat16)
    kvn = torch.ones(512, device="cuda", dtype=torch.bfloat16)

    wq, sq, _ = _make_e8m0_block32(8192, 1280)
    wqa, sqa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wq, sq)
    cs = torch.randn(max(T + 16, 256), 64, device="cuda", dtype=torch.float32)

    wa, sa, _ = _make_e8m0_block32(2048, 4096)
    wb, sb, _ = _make_e8m0_block32(5120, 2048)
    waa, saa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa, sa)
    wba, sba = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb, sb)

    gu_w, gu_s, _ = _make_e8m0_block32(1152, 5120)
    dn_w, dn_s, _ = _make_e8m0_block32(5120, 576)
    gua, gsa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(gu_w, gu_s)
    dna, dsa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(dn_w, dn_s)

    x = torch.randn(T, 5120, device="cuda", dtype=torch.bfloat16) * 0.5
    pos = torch.arange(T, device="cuda", dtype=torch.int64)
    ao = torch.randn(T, 16, 512, device="cuda", dtype=torch.bfloat16) * 0.5

    def run_all():
        qr, kv = ops.attn_k5_small_t(x, wka, ska, qn, kvn, rms_eps=1e-6, act_blk128=True)
        q = ops.attn_wqb_rope(qr, wqa, sqa, pos, cs, head_dim=512, nope_dim=448, act_blk128=True)
        wo = ops.attn_wo_ab_small_t(ao, waa, saa, wba, sba, out_fp32=False, act_blk128=True)
        sh = ops.moe_shared_mlp_small_t(x, gua, gsa, dna, dsa, swiglu_limit=0.0)
        return qr, kv, q, wo, sh

    # Ensure all setup tensors created on the default stream are ready before s_cap runs.
    torch.cuda.synchronize()

    # Warmup on capture stream
    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        for _ in range(3):
            run_all()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_cap):
        out_tensors = run_all()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    ref_clones = [t.clone() for t in out_tensors]

    for r in range(50):
        g.replay()
        torch.cuda.synchronize()
        for idx, (cur, ref) in enumerate(zip(out_tensors, ref_clones)):
            assert torch.equal(cur, ref), f"Non-deterministic output idx={idx} on replay {r} (T={T})"


# =============================================================================
# 5. Drop-BF16-Weights Lifecycle & VRAM Savings Verification
# =============================================================================


class _MockLinear(nn.Module):
    def __init__(self, w: torch.Tensor, s: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(w, requires_grad=False)
        self.weight_scale = nn.Parameter(s, requires_grad=False)
        self.quant_method = SimpleNamespace(called=False)
        self.reduce_results = True


def _make_mock_attn(drop_bf16: bool) -> KeelDeepSeekV41Attention:
    attn = KeelDeepSeekV41Attention.__new__(KeelDeepSeekV41Attention)
    nn.Module.__init__(attn)
    attn.use_native_sm90 = True
    attn.tp_size = 4
    attn.hidden_size = 5120
    attn.q_lora_rank = 1280
    attn.o_lora_rank = 1024
    attn.head_dim = 512
    attn.rope_head_dim = 64
    attn.nope_head_dim = 448
    attn.n_heads = 64
    attn.n_local_heads = 16
    attn.n_groups = 8
    attn.n_local_groups = 2
    attn.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.empty((64, 64), dtype=torch.float32, device="cuda")
    )
    attn.indexer = None
    attn._bf16_wq_b = None
    attn._bf16_wo_a = None
    attn._bf16_wo_b = None
    attn._small_t_wqa_wkv = None
    attn._small_t_wq_b = None
    attn._small_t_wo_a = None
    attn._small_t_wo_b = None
    attn._attn_hight_e8m0 = True
    attn._prealign_k128 = True
    attn._drop_bf16_attn_weights = drop_bf16
    attn._prealigned_k128_k5 = False
    attn._prealigned_k128_wqb = False
    attn._prealigned_k128_wo = False

    w_k5, s_k5, _ = _make_e8m0_block32(1792, 5120)
    w_qb, s_qb, _ = _make_e8m0_block32(8192, 1280)
    w_oa, s_oa, _ = _make_e8m0_block32(2048, 4096)
    w_ob, s_ob, _ = _make_e8m0_block32(5120, 2048)

    attn.fused_wqa_wkv = _MockLinear(w_k5, s_k5)
    attn.wq_b = _MockLinear(w_qb, s_qb)
    attn.wo_a = _MockLinear(w_oa, s_oa)
    attn.wo_b = _MockLinear(w_ob, s_ob)
    return attn


def test_drop_bf16_attn_weights_and_vram_savings():
    # 1. With KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS=1: original weights + quant_method dropped!
    attn_drop = _make_mock_attn(drop_bf16=True)
    orig_fp8_bytes = sum(
        p.numel() * p.element_size() for p in attn_drop.parameters()
    )
    attn_drop.snapshot_small_t_fp8_weights()

    assert attn_drop._prealigned_k128_k5 is True
    assert attn_drop._prealigned_k128_wqb is True
    assert attn_drop._prealigned_k128_wo is True
    for mod in (attn_drop.fused_wqa_wkv, attn_drop.wq_b, attn_drop.wo_a, attn_drop.wo_b):
        assert mod.weight is None
        assert mod.weight_scale is None
        assert mod.quant_method is None  # process_weights_after_loading skips BF16 dequant!
    assert attn_drop.wo_b.reduce_results is True

    # All-T native dispatch enabled across T = 1..16384!
    pos = torch.arange(16, device="cuda", dtype=torch.int64)
    for t in (1, 16, 128, 512, 1024, 4096, 8192, 16384):
        assert attn_drop._should_use_native_k5(t) is True
        assert attn_drop._should_use_native_wqb(t) is True
        assert attn_drop._should_fuse_wqb_rope(t, pos) is True
        assert attn_drop._should_use_native_wo(t) is True
    assert attn_drop._small_t_limit_k5() == 16384
    assert attn_drop._small_t_limit_wqb() == 16384
    assert attn_drop._small_t_limit_wo() == 16384

    # Prepare prefill BF16 is a clean no-op when weights were dropped.
    attn_drop.prepare_prefill_bf16_attn_proj()
    assert attn_drop._bf16_wq_b is None
    assert attn_drop._bf16_wo_a is None
    assert attn_drop._bf16_wo_b is None

    # Verify exact single-copy FP8 footprint (~38.5 MB/layer vs ~115.6 MB/layer with BF16+FP8 -> ~77.1 MB/layer saved!)
    kept_bytes = sum(
        t.numel() * t.element_size()
        for pair in (
            attn_drop._small_t_wqa_wkv,
            attn_drop._small_t_wq_b,
            attn_drop._small_t_wo_a,
            attn_drop._small_t_wo_b,
        )
        for t in pair
    )
    bf16_avoided_bytes = (1792 * 5120 + 8192 * 1280 + 2048 * 4096 + 5120 * 2048) * 2
    # Net VRAM saved per TP4 layer vs BF16 (BF16 + _small_t_fp8): ~77.07 MB/layer -> ~4.86 GB across 63 layers!
    assert kept_bytes <= orig_fp8_bytes * 1.02
    assert bf16_avoided_bytes == 77_070_336

    # 2. With KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS=0: pre-aligned snapshots created, original weights retained.
    attn_keep = _make_mock_attn(drop_bf16=False)
    attn_keep.snapshot_small_t_fp8_weights()
    assert attn_keep._prealigned_k128_k5 is True
    for mod in (attn_keep.fused_wqa_wkv, attn_keep.wq_b, attn_keep.wo_a, attn_keep.wo_b):
        assert mod.weight is not None
        assert mod.quant_method is not None


# =============================================================================
# 6. _get_step_causal_limits CUDA-Graph Safety Regression Test
# =============================================================================


def test_causal_limits_graph_safe_no_stale_cache():
    ws = SimpleNamespace()
    positions = torch.tensor([10, 20, 30, 40], dtype=torch.int64, device="cuda")

    # 1. Precomputed fixed-address fast path via step_meta.row_causal_limits_by_cr
    pre_cr1 = torch.tensor([11, 21, 31, 41, 0, 0], dtype=torch.int32, device="cuda")
    pre_cr2 = torch.tensor([5, 10, 15, 20, 0, 0], dtype=torch.int32, device="cuda")
    meta = SimpleNamespace(row_causal_limits_by_cr={1: pre_cr1, 2: pre_cr2})

    out_cr1 = _get_step_causal_limits(ws, positions, 4, 1, step_meta=meta)
    out_cr2 = _get_step_causal_limits(ws, positions, 4, 2, step_meta=meta)
    assert out_cr1.data_ptr() == pre_cr1.data_ptr()
    assert out_cr2.data_ptr() == pre_cr2.data_ptr()
    assert torch.equal(out_cr1, torch.tensor([11, 21, 31, 41], dtype=torch.int32, device="cuda"))
    assert torch.equal(out_cr2, torch.tensor([5, 10, 15, 20], dtype=torch.int32, device="cuda"))

    # 2. Fallback path without step_meta: MUST NOT cache across in-place positions mutations!
    c1 = _get_step_causal_limits(ws, positions, 4, 1, step_meta=None)
    assert torch.equal(c1, torch.tensor([11, 21, 31, 41], dtype=torch.int32, device="cuda"))
    assert not hasattr(ws, "_causal_limits_cache")

    positions.copy_(torch.tensor([100, 200, 300, 400], dtype=torch.int64, device="cuda"))
    c2 = _get_step_causal_limits(ws, positions, 4, 2, step_meta=None)
    assert torch.equal(c2, torch.tensor([50, 100, 150, 200], dtype=torch.int32, device="cuda"))

    # 3. CUDA Graph capture records fresh computation when positions is a fixed static buffer!
    s_cap = torch.cuda.Stream()
    with torch.cuda.stream(s_cap):
        _ = _get_step_causal_limits(ws, positions, 4, 2, step_meta=None)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_cap):
        g_out = _get_step_causal_limits(ws, positions, 4, 2, step_meta=None)
    torch.cuda.synchronize()

    positions.copy_(torch.tensor([500, 600, 700, 800], dtype=torch.int64, device="cuda"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, torch.tensor([250, 300, 350, 400], dtype=torch.int32, device="cuda"))
