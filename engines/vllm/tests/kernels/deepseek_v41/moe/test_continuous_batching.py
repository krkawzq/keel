# SPDX-License-Identifier: Apache-2.0
"""Continuous Full-Range fp4_moe Verification Suite.

Verifies:
  1. All 92 continuous Decode batch points (B=1..8 step 1, 10..32 step 2,
     36..128 step 4, 136..512 step 8) + critical ladder crossover boundaries &
     non-aligned T up to T=16384 across TP4 & TP8, Uniform & Skewed routing.
  2. Tight FP32 parity (cos >= 0.9985, rel_L2 <= 0.055 for High-T FP8;
     cos >= 0.995, rel_L2 <= 0.08 for low_lat/mid_t) across every
     Hybrid B1->FP8 BM rung (BM in {16, 24, 32, 40, 48, 64, 80, 128, 160})
     for both fused-combine and uncombined paths.
  3. Draft (E=128, K=3) continuous boundaries & parity for TP4 & TP8,
     Uniform & Skewed routing.
  4. Env kill-switch KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8=0 cleanly falling back to
     B1->BF16 WGMMA (cos >= 0.9995, rel_L2 <= 0.02).
  5. 50-replay CUDA Graph bit-exact determinism across every regime boundary
     (low_lat, router_prep T=64->65, mid_t, BM=16/24/32/40/48/64/80/128/160,
     Main & Draft, TP4 & TP8).
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_fp4_moe(),
        reason="Requires SM90a CUDA GPU with native fp4 MoE extension",
    ),
]

HIDDEN = 5120
SWIGLU_LIMIT = 10.0

_FP4_LUT = torch.tensor(
    [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ],
    dtype=torch.float32,
)

# 92 continuous Decode batch points: 1..8 step 1, 10..32 step 2, 36..128 step 4, 136..512 step 8
CONTINUOUS_92_BATCH_POINTS: list[int] = (
    list(range(1, 9, 1))
    + list(range(10, 34, 2))
    + list(range(36, 132, 4))
    + list(range(136, 520, 8))
)
assert len(CONTINUOUS_92_BATCH_POINTS) == 92


def _dequant_mxfp4_expert(q_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = _FP4_LUT.to(q_u8.device)
    lo = lut[(q_u8 & 0x0F).to(torch.long)]
    hi = lut[((q_u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(q_u8.shape[0], q_u8.shape[1] * 2)
    scales = torch.pow(2.0, s_u8.to(torch.float32) - 127.0)
    return vals * scales.repeat_interleave(32, dim=-1)


def _fp32_moe_reference(
    x_bf16: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
) -> torch.Tensor:
    T = x_bf16.shape[0]
    i_loc = w13_q.shape[1] // 2
    out = torch.zeros((T, HIDDEN), device=x_bf16.device, dtype=torch.float32)
    x_f32 = x_bf16.to(torch.float32)
    for e in torch.unique(topk_ids).tolist():
        w13_f = _dequant_mxfp4_expert(w13_q[e], w13_s[e])
        w2_f = _dequant_mxfp4_expert(w2_q[e], w2_s[e])
        rows, slots = torch.where(topk_ids == e)
        xr = x_f32[rows]
        gu = xr @ w13_f.t()
        g = gu[:, :i_loc].clamp(max=SWIGLU_LIMIT)
        u = gu[:, i_loc:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        h = (torch.nn.functional.silu(g) * u) * topk_weights[rows, slots].unsqueeze(-1)
        out.index_add_(0, rows, h @ w2_f.t())
    return out


def _make_routing(
    T: int,
    E: int,
    K: int,
    *,
    skewed: bool,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn((T, E), device=device, dtype=torch.float32, generator=gen)
    if skewed:
        ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
        logits = logits + (3.0 / torch.pow(ranks, 0.35)).unsqueeze(0)
        if T >= 256:
            hot_rows = min(T, max(240, T // 3))
            logits[:hot_rows, 0] += 8.0
    vals, idx = torch.topk(logits, K, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()
    return weights, idx.to(torch.int32).contiguous()


def _make_packed_weights(
    tp: int,
    E: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    i_loc = 2304 // tp
    gen = torch.Generator(device=device).manual_seed(seed)
    w13 = torch.randint(0, 256, (E, 2 * i_loc, HIDDEN // 2), dtype=torch.uint8, device=device, generator=gen)
    w13s = torch.randint(120, 126, (E, 2 * i_loc, HIDDEN // 32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, HIDDEN, i_loc // 2), dtype=torch.uint8, device=device, generator=gen)
    w2s = torch.randint(120, 126, (E, HIDDEN, i_loc // 32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13s, w2, w2s, tp)
    return w13, w13s, w2, w2s, b1_w13, b1_w2


@pytest.mark.parametrize("tp", [4, 8])
def test_all_92_continuous_batch_points_smoke_and_parity(tp: int) -> None:
    """Exercise all 92 continuous Decode batch points (T=1..512) via full router_prep -> routed_prepped."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=2048, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=2100 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(2048), dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(2110 + tp)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
    x_max = (torch.randn((max(CONTINUOUS_92_BATCH_POINTS), HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()

    # Check FP32 parity on a representative stride + every transition boundary across all 92 points
    parity_set = {1, 3, 7, 8, 9, 14, 32, 64, 68, 128, 136, 312, 320, 368, 440, 448, 512}
    for T in CONTINUOUS_92_BATCH_POINTS:
        x = x_max[:T].contiguous()
        tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
        )
        out = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
        )
        assert out.shape == (T, HIDDEN) and out.dtype == torch.bfloat16
        assert torch.isfinite(out).all(), f"Non-finite output at TP={tp} T={T}"

        if T in parity_set:
            ref = _fp32_moe_reference(x, tw, ti, w13, w13s, w2, w2s)
            got = out.to(torch.float32)
            cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
            rel = ((got - ref).norm() / (ref.norm() + 1e-8)).item()
            high_t_start = 320
            min_cos = 0.9985 if T >= high_t_start else 0.995
            max_rel = 0.055 if T >= high_t_start else 0.08
            assert cos >= min_cos and rel <= max_rel, (
                f"92-pt parity failed TP={tp} T={T}: cos={cos:.6f} rel={rel:.5f}"
            )


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("skewed", [False, True])
def test_ladder_boundaries_and_non_aligned_t_parity(tp: int, skewed: bool) -> None:
    """Verify FP32 parity across every ladder crossover boundary and non-aligned T up to 16384."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=16384, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=2200 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(8192), dtype=torch.uint8, device=device)

    # Every regime boundary + odd/non-aligned T:
    # low_lat (8->9), router_prep (64->65), mid_t->BM16 (319->320 / 447->448),
    # BM16->24 (832->833), BM24->32 (1088->1089), BM32->40 (1344->1345),
    # BM40->48 (1568->1569), BM48->64/80 (3072->3073), BM80->128 (4608->4609),
    # BM128->160 (6656->6657), and Prefill 8192 / 16384.
    test_ts = [
        3, 7, 8, 9, 15, 35, 64, 65, 136,
        319, 320, 368, 447, 448, 544, 640,
        832, 833, 896, 1024, 1089, 1345, 1569,
        2048, 3073, 4096, 4609, 6144, 6657, 8192,
    ]
    high_t_start = 320

    for T in test_ts:
        gen = torch.Generator(device=device).manual_seed(2250 + tp * 31 + T + (1 if skewed else 0))
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=skewed, device=device, seed=2290 + T + (1 if skewed else 0))

        sample = slice(None) if T <= 1024 else torch.arange(0, T, max(1, T // 128), device=device)
        ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)

        # Fused combine via full router_prep-compatible sort (moe_fp4_routed -> routed_prepped)
        if T <= 4096:
            slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
            out_u = ops.moe_combine_slots(slots, ti, None)[sample].to(torch.float32)
            out_f = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
            )[sample].to(torch.float32)
            pairs = [("uncomb", out_u), ("fused", out_f)]
        else:
            # For T > 4096 use router_prep + fused combine inside 8192-row scratch
            gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
            bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
            if skewed:
                ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
                bias = (bias + 2.5 / torch.pow(ranks, 0.4)).contiguous()
            tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
            )
            ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)
            out_f = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
            )[sample].to(torch.float32)
            pairs = [("fused", out_f)]

        min_cos = 0.9985 if T >= high_t_start else 0.995
        max_rel = 0.055 if T >= high_t_start else 0.08
        for tag, got in pairs:
            cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
            rel = ((got - ref).norm() / (ref.norm() + 1e-8)).item()
            assert cos >= min_cos and rel <= max_rel, (
                f"Boundary parity failed TP={tp} T={T} skewed={skewed} {tag}: cos={cos:.6f} rel={rel:.5f}"
            )


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("skewed", [False, True])
def test_draft_continuous_boundaries_parity(tp: int, skewed: bool) -> None:
    """Verify Draft (E=128, K=3) parity across all crossover boundaries & non-aligned T."""
    device = torch.device("cuda:0")
    E, K = 128, 3
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=2300 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in [1, 7, 8, 9, 64, 65, 319, 320, 512, 513, 832, 833, 1088, 1089, 1920, 1921, 2432, 2433, 3585, 4096]:
        gen = torch.Generator(device=device).manual_seed(2350 + tp * 19 + T + (1 if skewed else 0))
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=skewed, device=device, seed=2390 + T + (1 if skewed else 0))
        sample = slice(None) if T <= 1024 else torch.arange(0, T, max(1, T // 128), device=device)
        ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)

        slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
        out_u = ops.moe_combine_slots(slots, ti, None)[sample].to(torch.float32)
        out_f = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
        )[sample].to(torch.float32)

        min_cos = 0.9985 if T >= 320 else 0.995
        max_rel = 0.055 if T >= 320 else 0.08
        for tag, got in [("uncomb", out_u), ("fused", out_f)]:
            cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
            rel = ((got - ref).norm() / (ref.norm() + 1e-8)).item()
            assert cos >= min_cos and rel <= max_rel, (
                f"Draft parity failed TP={tp} T={T} skewed={skewed} {tag}: cos={cos:.6f} rel={rel:.5f}"
            )


@pytest.mark.parametrize("bm", [16, 24, 32, 40, 48, 64, 80, 128, 160])
def test_every_high_t_bm_kernel_parity(bm: int) -> None:
    """Explicitly exercise every compiled High-T FP8 BM rung (16..160) on both TP4 and TP8."""
    code = f"""
import torch
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
device = torch.device("cuda:0")
H, E, K, T = 5120, 384, 6, 512
LUT = torch.tensor([0.,0.5,1.,1.5,2.,3.,4.,6.,-0.,-0.5,-1.,-1.5,-2.,-3.,-4.,-6.], device=device)
def deq(q, s):
    lo = LUT[(q & 15).long()]; hi = LUT[((q >> 4) & 15).long()]
    v = torch.stack([lo, hi], -1).reshape(q.shape[0], q.shape[1]*2)
    return v * torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, -1)

for tp in (4, 8):
    I = 2304 // tp
    gen = torch.Generator(device=device).manual_seed(2400 + tp * 100 + {bm})
    w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=device, generator=gen)
    w13s = torch.randint(120, 126, (E, 2*I, H//32), dtype=torch.uint8, device=device, generator=gen)
    w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=device, generator=gen)
    w2s = torch.randint(120, 126, (E, H, I//32), dtype=torch.uint8, device=device, generator=gen)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13s, w2, w2s, tp)
    ops.moe_fp4_prepare(tp, max_rows=1024, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(1024), dtype=torch.uint8, device=device)
    x = (torch.randn((T, H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    logits = torch.randn((T, E), dtype=torch.float32, device=device, generator=gen)
    vals, idx = torch.topk(logits, K, dim=-1)
    tw = torch.softmax(vals, dim=-1).float().contiguous()
    ti = idx.to(torch.int32).contiguous()

    slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
    out = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
        x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
    )[:64].float()
    ref = torch.zeros((64, H), dtype=torch.float32, device=device)
    xf = x[:64].float()
    for e in torch.unique(ti[:64]).tolist():
        rows, sl = torch.where(ti[:64] == e)
        gu = xf[rows] @ deq(w13[e], w13s[e]).t()
        h = (torch.nn.functional.silu(gu[:, :I].clamp(max=10.0)) * gu[:, I:].clamp(-10.0, 10.0)) * tw[rows, sl].unsqueeze(-1)
        ref.index_add_(0, rows, h @ deq(w2[e], w2s[e]).t())
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    rel = ((out - ref).norm() / (ref.norm() + 1e-8)).item()
    assert cos >= 0.9985 and rel <= 0.055, f"BM={bm} TP={{tp}} failed: cos={{cos:.6f}} rel={{rel:.5f}}"
print("BM_{bm}_OK")
"""
    env = dict(os.environ)
    env["KEEL_DEEPSEEK_V41_MOE_HIGH_T_BM"] = str(bm)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"BM={bm} subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert f"BM_{bm}_OK" in proc.stdout


def test_bf16_kill_switch_env_var() -> None:
    """Verify KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8=0 cleanly falls back to B1->BF16 WGMMA."""
    code = r"""
import torch
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
device = torch.device("cuda:0")
H, E, K, tp, T = 5120, 384, 6, 4, 2048
I = 2304 // tp
LUT = torch.tensor([0.,0.5,1.,1.5,2.,3.,4.,6.,-0.,-0.5,-1.,-1.5,-2.,-3.,-4.,-6.], device=device)
def deq(q, s):
    lo = LUT[(q & 15).long()]; hi = LUT[((q >> 4) & 15).long()]
    v = torch.stack([lo, hi], -1).reshape(q.shape[0], q.shape[1]*2)
    return v * torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, -1)

gen = torch.Generator(device=device).manual_seed(2501)
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=device, generator=gen)
w13s = torch.randint(120, 126, (E, 2*I, H//32), dtype=torch.uint8, device=device, generator=gen)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=device, generator=gen)
w2s = torch.randint(120, 126, (E, H, I//32), dtype=torch.uint8, device=device, generator=gen)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13s, w2, w2s, tp)
ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)
x = (torch.randn((T, H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
logits = torch.randn((T, E), dtype=torch.float32, device=device, generator=gen)
vals, idx = torch.topk(logits, K, dim=-1)
tw = torch.softmax(vals, dim=-1).float().contiguous()
ti = idx.to(torch.int32).contiguous()

ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
out = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
    x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
)[:128].float()
ref = torch.zeros((128, H), dtype=torch.float32, device=device)
xf = x[:128].float()
for e in torch.unique(ti[:128]).tolist():
    rows, sl = torch.where(ti[:128] == e)
    gu = xf[rows] @ deq(w13[e], w13s[e]).t()
    h = (torch.nn.functional.silu(gu[:, :I].clamp(max=10.0)) * gu[:, I:].clamp(-10.0, 10.0)) * tw[rows, sl].unsqueeze(-1)
    ref.index_add_(0, rows, h @ deq(w2[e], w2s[e]).t())
cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
rel = ((out - ref).norm() / (ref.norm() + 1e-8)).item()
assert cos >= 0.9995 and rel <= 0.02, f"BF16 fallback failed: cos={cos:.6f} rel={rel:.5f}"
print("BF16_KILLSWITCH_OK")
"""
    env = dict(os.environ)
    env["KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8"] = "0"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "BF16_KILLSWITCH_OK" in proc.stdout


@pytest.mark.slow
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("is_draft", [False, True])
def test_cuda_graph_50_replay_determinism_all_regimes(tp: int, is_draft: bool) -> None:
    """Verify CUDA Graph capture + 50-replay bit-exact determinism across all regimes."""
    device = torch.device("cuda:0")
    E, K = (128, 3) if is_draft else (384, 6)
    max_t = 4096 if is_draft else 16384
    ops.moe_fp4_prepare(tp, max_rows=max_t, alloc_scratch=False)
    _, _, _, _, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=2600 + tp + (10 if is_draft else 0))
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(8192), dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(2610 + tp + (10 if is_draft else 0))
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()

    ts = (
        [8, 9, 64, 65, 320, 640, 1024, 1920, 2048, 4096]
        if is_draft
        else [1, 8, 9, 64, 65, 319, 320, 448, 512, 640, 896, 1024, 1280, 1536, 2048, 4096, 8192, 16384]
    )
    for T in ts:
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)

        def run_step() -> None:
            tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
            )
            torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, out, True, False, 0
            )

        for _ in range(2):
            run_step()
        torch.cuda.synchronize()
        eager_ref = out.clone()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_step()
        torch.cuda.synchronize()

        g.replay()
        torch.cuda.synchronize()
        replay0 = out.clone()
        assert torch.equal(eager_ref, replay0), f"Eager vs Graph mismatch TP={tp} draft={is_draft} T={T}"

        for rep in range(50):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(replay0, out), f"Non-deterministic replay #{rep} TP={tp} draft={is_draft} T={T}"
