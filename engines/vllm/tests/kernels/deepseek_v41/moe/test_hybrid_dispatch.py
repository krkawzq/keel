# SPDX-License-Identifier: Apache-2.0
"""Hybrid32 (M8/16x2 + CK40), bf16_slots, and W2 Direct-Reduce."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_fp4_moe(),
        reason="Requires SM90a CUDA GPU with native FP4 MoE kernels",
    ),
]

E_MAIN = 384
K_MAIN = 6
H_MAIN = 5120
D_TP4 = 576
SWIGLU_LIMIT = 10.0

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _dequant_mxfp4_expert(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize one expert MXFP4 weight [N, K//2] + UE8M0 scale [N, K//32] -> FP32 [N, K]."""
    lut = torch.tensor(_FP4_E2M1_LUT, device=w_u8.device, dtype=torch.float32)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    # UE8M0 scale: 2^(e - 127)
    sc = torch.ldexp(
        torch.ones_like(s_u8, dtype=torch.float32),
        s_u8.to(torch.int32) - 127,
    )
    sc = sc.repeat_interleave(32, dim=-1)
    return vals * sc


def _pytorch_fp32_moe_ref(
    x_bf16: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 MoE computation on dequantized MXFP4 weights for active experts."""
    T, H = x_bf16.shape
    x_f32 = x_bf16.float()
    out = torch.zeros((T, H), device=x_bf16.device, dtype=torch.float32)
    active = torch.unique(topk_ids).tolist()
    for e in active:
        mask = topk_ids == e
        tok_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        w13_e = _dequant_mxfp4_expert(w13_u8[e], w13_s[e])  # [2D, H]
        w2_e = _dequant_mxfp4_expert(w2_u8[e], w2_s[e])     # [H, D]
        D = w2_e.shape[1]
        xe = x_f32[tok_idx]                                  # [n, H]
        gu = xe @ w13_e.t()                                  # [n, 2D]
        # Packed gate/up layout: interleaved pairs or split? Let's match native pack convention:
        # w13_weight is [E, 2*D, H//2] with gate = [0:D], up = [D:2D].
        g = gu[:, :D].clamp(max=SWIGLU_LIMIT)
        u = gu[:, D:].clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
        h = F.silu(g) * u
        h = h * topk_weights[tok_idx, k_idx].unsqueeze(-1)
        y = h @ w2_e.t()                                     # [n, H]
        out.index_add_(0, tok_idx, y)
    if shared_out is not None:
        out = out + shared_out.float()
    return out


def _make_routing(
    T: int,
    dist: str,
    *,
    seed: int = 1234,
    hot_target: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate uniform or Zipf-skewed routing ids [T, K] and weights [T, K]."""
    g = torch.Generator(device="cuda").manual_seed(seed + T)
    if dist == "uniform":
        probs = torch.ones(E_MAIN, device="cuda", dtype=torch.float32) / E_MAIN
        ids = torch.multinomial(
            probs.expand(T, E_MAIN), K_MAIN, replacement=False, generator=g
        ).to(torch.int32)
    else:
        ranks = torch.arange(1, E_MAIN + 1, device="cuda", dtype=torch.float32)
        probs = ranks.pow(-1.25)
        probs = probs / probs.sum()
        ids = torch.multinomial(
            probs.expand(T, E_MAIN), K_MAIN, replacement=False, generator=g
        ).to(torch.int32)
        # Ensure hot experts hit 40..100+ tokens when T is large enough
        if hot_target > 0 and T >= hot_target:
            ids[:hot_target, 0] = 0
            # Avoid duplicate expert 0 within the same token row
            dup = (ids[:hot_target, 1:] == 0)
            if dup.any():
                ids[:hot_target, 1:][dup] = E_MAIN - 1
    wts = torch.softmax(
        torch.randn((T, K_MAIN), device="cuda", dtype=torch.float32, generator=g),
        dim=-1,
    )
    return ids.contiguous(), wts.contiguous()


@pytest.fixture(scope="module")
def packed_tp4_weights():
    torch.manual_seed(2026)
    ops.moe_fp4_prepare(4, 1024, alloc_scratch=True)
    # Well-scaled MXFP4 weights (UE8M0 scales 123..126 -> 2^-4..2^-1) so FP32 ref vs FP8/FP4 has clean SNR
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D_TP4, H_MAIN // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D_TP4, H_MAIN // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E_MAIN, H_MAIN, D_TP4 // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H_MAIN, D_TP4 // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(1024), device="cuda", dtype=torch.uint8)
    return w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch


@pytest.mark.parametrize("T", [1, 8, 16, 40, 80, 128, 160, 256, 257, 320, 512, 640])
@pytest.mark.parametrize("dist", ["uniform", "zipf"])
def test_fp4_moe_accuracy_vs_fp32_ref_and_bf16_slots(
    packed_tp4_weights, T: int, dist: str, monkeypatch
):
    """Verify FP32 ref accuracy (cos >= 0.999) and bf16_slots=True exactness for all T & distributions."""
    # Select Hybrid32 across its dispatch range, including 160 and 256.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", "159")
    w13, w13_s, w2, w2_s, b1_w13, b1_w2, scratch = packed_tp4_weights
    ns = torch.ops.keel_deepseek_v41

    g = torch.Generator(device="cuda").manual_seed(7000 + T + (0 if dist == "uniform" else 999))
    # Realistic bounded activations & shared-expert scale (DeepSeek-V4.1 shared D=2048 vs 6*576 routed)
    x = (torch.randn((T, H_MAIN), device="cuda", dtype=torch.float32, generator=g).clamp(-2.5, 2.5) * 0.08).to(
        torch.bfloat16
    )
    shared = torch.randn((T, H_MAIN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.25
    hot_target = min(T, 96) if (dist == "zipf" and T >= 40) else 0
    ids, wts = _make_routing(T, dist, seed=3000 + T, hot_target=hot_target)

    # 1. FP32 slots + combine (clone before calling bf16_slots=True, which reuses the scratch buffer)
    slots_f32 = ns.moe_fp4_routed(
        x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, False
    ).clone()
    assert slots_f32.dtype == torch.float32
    assert slots_f32.shape == (T * K_MAIN, H_MAIN)
    comb_routed = ns.moe_combine_slots(slots_f32, ids, None, None, False)
    comb_f32 = ns.moe_combine_slots(slots_f32, ids, shared, None, False)

    # 2. PyTorch FP32 reference check (routed-only AND routed+shared)
    ref_routed = _pytorch_fp32_moe_ref(x, wts, ids, w13, w13_s, w2, w2_s, shared_out=None)
    ref_f32 = ref_routed + shared.float()
    cos_routed = F.cosine_similarity(ref_routed.flatten(), comb_routed.float().flatten(), dim=0).item()
    routed_thresh = 0.999 if T >= 160 else 0.9985
    assert cos_routed >= routed_thresh, (
        f"T={T} {dist}: routed-only cos_sim vs FP32 ref too low: {cos_routed:.6f}"
    )
    cos_ref = F.cosine_similarity(ref_f32.flatten(), comb_f32.float().flatten(), dim=0).item()
    max_abs_diff = (ref_f32 - comb_f32.float()).abs().max().item()
    assert cos_ref >= 0.999, f"T={T} {dist}: cos_sim vs FP32 ref too low: {cos_ref:.6f} (max_abs_diff={max_abs_diff:.4g})"
    assert torch.isfinite(comb_f32).all()

    # 3. bf16_slots=True exactness vs slots_f32.to(bfloat16)
    slots_bf16 = ns.moe_fp4_routed(
        x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, True
    )
    assert slots_bf16.dtype == torch.bfloat16
    assert slots_bf16.shape == (T * K_MAIN, H_MAIN)
    # W2 BF16 epilogue rounds each slot value with __float2bfloat16_rn -> exact match to slots_f32.bfloat16()!
    assert torch.equal(slots_bf16, slots_f32.to(torch.bfloat16)), (
        f"T={T} {dist}: bf16_slots mismatch vs slots_f32.to(bfloat16), "
        f"max_diff={(slots_bf16.float() - slots_f32.to(torch.bfloat16).float()).abs().max().item()}"
    )
    comb_bf16 = ns.moe_combine_slots(slots_bf16, ids, shared, None, False)
    cos_bf16 = F.cosine_similarity(comb_f32.float().flatten(), comb_bf16.float().flatten(), dim=0).item()
    assert cos_bf16 >= 0.99999, f"T={T} {dist}: bf16_slots combine cos={cos_bf16:.7f}"
    masked = ids.clone()
    masked[:, -1] = -1
    slots_bf16.view(T, K_MAIN, H_MAIN)[:, -1].fill_(float("nan"))
    actual = ns.moe_combine_slots(slots_bf16, masked, shared)
    slots_bf16.view(T, K_MAIN, H_MAIN)[:, -1].zero_()
    expected = ns.moe_combine_slots(slots_bf16, ids, shared)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("T", [8, 80, 160, 320, 512, 640])
@pytest.mark.parametrize("dist", ["uniform", "zipf"])
@pytest.mark.parametrize("bf16_slots", [False, True])
def test_cuda_graph_capture_and_replay(packed_tp4_weights, T: int, dist: str, bf16_slots: bool):
    """Verify CUDA Graph capture and deterministic replay for both FP32 and BF16 slots."""
    _, _, _, _, b1_w13, b1_w2, scratch = packed_tp4_weights
    ns = torch.ops.keel_deepseek_v41

    g = torch.Generator(device="cuda").manual_seed(9000 + T)
    x = torch.randn((T, H_MAIN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.25
    shared = torch.randn((T, H_MAIN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    hot_target = min(T, 96) if (dist == "zipf" and T >= 80) else 0
    ids, wts = _make_routing(T, dist, seed=5000 + T, hot_target=hot_target)

    out_eager = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    sl_eager = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, bf16_slots)
    ns.moe_combine_slots(sl_eager, ids, shared, out_eager, False)
    torch.cuda.synchronize()

    out_cg = torch.empty((T, H_MAIN), device="cuda", dtype=torch.bfloat16)
    # Warmup before capture
    sl = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, bf16_slots)
    ns.moe_combine_slots(sl, ids, shared, out_cg, False)
    torch.cuda.synchronize()

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        sl_g = ns.moe_fp4_routed(x, wts, ids, b1_w13, b1_w2, 4, E_MAIN, scratch, 0, None, None, bf16_slots)
        ns.moe_combine_slots(sl_g, ids, shared, out_cg, False)

    out_cg.zero_()
    cg.replay()
    torch.cuda.synchronize()
    first = out_cg.clone()
    assert torch.equal(first, out_eager), f"CG mismatch vs eager at T={T} {dist} bf16={bf16_slots}"

    for _ in range(5):
        cg.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_cg, first), f"Non-deterministic CG replay at T={T} {dist} bf16={bf16_slots}"


def test_hybrid32_bit_exact_vs_bm16_and_m8x4(tmp_path):
    """Verify BM=82 (Hybrid32 CK20) and BM=824 (Hybrid32 CK40) are bit-exact vs BM=16 & BM=84 under Zipf."""
    sub_code = r"""
import os, torch
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
torch.manual_seed(42)
T, E, K, H, D = 512, 384, 6, 5120, 576
x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.25
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), device="cuda", dtype=torch.uint8)
w13_s = torch.randint(123, 127, (E, 2 * D, H // 32), device="cuda", dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, D // 2), device="cuda", dtype=torch.uint8)
w2_s = torch.randint(123, 127, (E, H, D // 32), device="cuda", dtype=torch.uint8)
b13, b2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
ranks = torch.arange(1, E + 1, device="cuda", dtype=torch.float32)
probs = ranks.pow(-1.2); probs /= probs.sum()
ids = torch.multinomial(probs.expand(T, E), K, replacement=False).to(torch.int32)
ids[:100, 0] = 0
dup = ids[:100, 1:] == 0
if dup.any():
    ids[:100, 1:][dup] = E - 1
wts = torch.softmax(torch.randn(T, K, device="cuda"), dim=-1).to(torch.float32)
slots = ops.moe_fp4_routed(x, wts, ids, b13, b2, tp_size=4, num_experts=E)
torch.save(slots.cpu(), os.environ["OUT_FILE"])
"""
    results = {}
    for bm in ("16", "84", "82", "824"):
        out_f = str(tmp_path / f"hybrid_bm{bm}.pt")
        env = os.environ.copy()
        env["KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM"] = bm
        env["OUT_FILE"] = out_f
        subprocess.check_call([sys.executable, "-c", sub_code], env=env)
        results[bm] = torch.load(out_f, weights_only=True)
        os.remove(out_f)

    ref = results["16"]
    for bm in ("84", "82", "824"):
        assert torch.equal(ref, results[bm]), (
            f"BM={bm} not bit-exact vs BM=16: max_diff={(ref - results[bm]).abs().max().item()}"
        )


def test_w2_direct_reduce_bf16_accuracy_and_cudagraph():
    """Verify opt-in KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE=1 (BF16x2 red.global.add) accuracy & CG."""
    sub_code = r"""
import torch, torch.nn.functional as F
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
ns = torch.ops.keel_deepseek_v41
torch.manual_seed(77)
E, K, H, D = 384, 6, 5120, 576
ops.moe_fp4_prepare(4, 1024, alloc_scratch=True)
scratch = torch.empty(ops.moe_fp4_scratch_bytes(1024), device="cuda", dtype=torch.uint8)
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), device="cuda", dtype=torch.uint8)
w13_s = torch.randint(123, 127, (E, 2 * D, H // 32), device="cuda", dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, D // 2), device="cuda", dtype=torch.uint8)
w2_s = torch.randint(123, 127, (E, H, D // 32), device="cuda", dtype=torch.uint8)
b13, b2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
gate_w = torch.randn(E, H, device="cuda", dtype=torch.bfloat16) * 0.05

for T, with_shared in (
    (160, True), (320, True), (512, True), (640, True), (160, False), (512, False)
):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.25
    shared = (
        torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 0.05
        if with_shared else None
    )
    tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K, True, 1.5, "sqrtsoftplus", scratch)
    ref_sl = ns.moe_fp4_routed(x, tw, ti, b13, b2, 4, E, scratch, 0, None, None, False)
    ref_out = ns.moe_combine_slots(ref_sl, ti, shared, None, False)

    # Re-run router_prep so scratch sort matches before routed_prepped
    tw, ti = ns.moe_fp4_router_prep(x, gate_w, None, K, True, 1.5, "sqrtsoftplus", scratch)
    dr_out = ns.moe_fp4_routed_prepped(x, tw, ti, b13, b2, 4, E, scratch, shared, None, True, False, 0)
    torch.cuda.synchronize()
    assert dr_out.dtype == torch.bfloat16 and dr_out.shape == (T, H)
    assert torch.isfinite(dr_out).all()
    cos = F.cosine_similarity(ref_out.float().flatten(), dr_out.float().flatten(), dim=0).item()
    assert cos >= 0.9999, f"DR-BF16 T={T}: cos={cos:.6f} < 0.9999"

    # Verify CUDA Graph capture & replay
    out_cg = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        tw_g, ti_g = ns.moe_fp4_router_prep(x, gate_w, None, K, True, 1.5, "sqrtsoftplus", scratch)
        ns.moe_fp4_routed_prepped(x, tw_g, ti_g, b13, b2, 4, E, scratch, shared, out_cg, True, False, 0)
    out_cg.zero_()
    cg.replay()
    torch.cuda.synchronize()
    cos_cg = F.cosine_similarity(ref_out.float().flatten(), out_cg.float().flatten(), dim=0).item()
    assert cos_cg >= 0.9999, f"DR-BF16 CG T={T}: cos={cos_cg:.6f} < 0.9999"
"""
    env = os.environ.copy()
    env["KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE"] = "1"
    subprocess.check_call([sys.executable, "-c", sub_code], env=env)


def test_moe_module_forward_uncombined_bf16_slots_default_and_optin(packed_tp4_weights):
    """Verify KeelDeepSeekV41MoE.forward_uncombined keeps fp32 default and supports bf16_slots=True."""
    from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

    _, _, _, _, b1_w13, b1_w2, _ = packed_tp4_weights
    cfg = SimpleNamespace(
        hidden_size=H_MAIN,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
    )
    moe = object.__new__(KeelDeepSeekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.cfg = cfg
    moe.tp_size = 4
    moe.tp_rank = 0
    moe.n_routed_experts = E_MAIN
    moe.n_activated_experts = K_MAIN
    moe.is_draft = False
    moe.reduce_results = False
    moe.shared_experts = None
    moe._workspace = None
    moe._b1_w13 = b1_w13
    moe._b1_w2 = b1_w2
    moe._ev_start = None
    moe._ev_done = None
    moe._shared_stream = None

    class _DummyGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(E_MAIN, H_MAIN, device="cuda", dtype=torch.bfloat16) * 0.05,
                requires_grad=False,
            )
            self.e_score_correction_bias = None
            self.bias_vl = None
            self._bias_vl_loaded = False

    moe.gate = _DummyGate()

    for T in (8, 80, 160, 512):
        x = torch.randn(T, H_MAIN, device="cuda", dtype=torch.bfloat16) * 0.25
        # Default must remain FP32 slots (clone since scratch is reused across calls)
        res_f32 = moe.forward_uncombined(x)
        assert res_f32 is not None
        sl_f32, ids_f32, sh_f32 = res_f32
        assert sl_f32.dtype == torch.float32
        assert sh_f32 is None
        sl_f32_saved = sl_f32.clone()
        ids_f32_saved = ids_f32.clone()

        # Opt-in bf16_slots=True must return BF16 slots matching sl_f32.to(bfloat16)
        res_bf16 = moe.forward_uncombined(x, bf16_slots=True)
        assert res_bf16 is not None
        sl_bf16, ids_bf16, sh_bf16 = res_bf16
        assert sl_bf16.dtype == torch.bfloat16
        assert torch.equal(ids_f32_saved, ids_bf16)
        assert torch.equal(sl_bf16, sl_f32_saved.to(torch.bfloat16))
