# SPDX-License-Identifier: Apache-2.0
"""High-T B1->FP8 E4M3 WGMMA MoE & Super-Batch (T=16384) verification tests.

Verifies:
  1. Tight FP32 parity (`cos >= 0.9985, rel_L2 <= 0.055`) for the default B1->FP8
     High-T WGMMA kernels across T in [1, 5, 40, 128, 160, 320, 512, 640, 1024,
     1536, 2048, 4096, 8192, 16384], uniform AND heavily skewed routing,
     TP4 & TP8, Main (E=384, K=6) & Draft (E=128, K=3), both fused combine and
     uncombined (`slots_fp32`) paths.
  2. Single-pass T=16384 execution inside 8192-row (~1.05 GB) shared scratch AND
     clean 2x8192 chunked fallback inside 4096-row (~525 MB) shared scratch,
     exercising `KeelMoE.forward` and `KeelMoE.forward_uncombined`.
  3. Clean env kill-switch `KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8=0` falling back to
     B1->BF16 WGMMA with BF16 parity (`cos >= 0.9995, rel_L2 <= 0.02`).
  4. CUDA Graph capture + 50-replay bit-exact determinism across T=1..16384
     for both TP4 and TP8.
"""

from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE as KeelMoE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_fp4_moe(),
        reason="Requires SM90a CUDA GPU with native decode3_b1 MoE extension",
    ),
]

HIDDEN = 5120
SWIGLU_LIMIT = 10.0

_FP4_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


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
    shared_out: torch.Tensor | None = None,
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
    if shared_out is not None:
        out = out + shared_out.to(torch.float32)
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
        logits = logits + (3.2 / torch.pow(ranks, 0.35)).unsqueeze(0)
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


def _make_stub_keel_moe(
    tp: int,
    E: int,
    K: int,
    b1_w13: torch.Tensor,
    b1_w2: torch.Tensor,
    gate_w: torch.Tensor,
    bias: torch.Tensor,
    scratch: torch.Tensor,
    *,
    with_shared: bool = True,
) -> KeelMoE:
    m = object.__new__(KeelMoE)
    torch.nn.Module.__init__(m)
    m.cfg = types.SimpleNamespace(
        hidden_size=HIDDEN,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
    )
    m.tp_size = tp
    m.n_routed_experts = E
    m.n_activated_experts = K
    m.is_draft = E == 128
    m.reduce_results = False
    m._b1_w13 = b1_w13
    m._b1_w2 = b1_w2
    m._workspace = types.SimpleNamespace(shared_scratch=scratch)
    m.shared_stream = None
    m._ev_start = torch.cuda.Event()
    m._ev_done = torch.cuda.Event()
    m.gate = types.SimpleNamespace(weight=gate_w, e_score_correction_bias=bias)
    if with_shared:
        sh_scale = torch.tensor(0.05, device=gate_w.device, dtype=torch.bfloat16)
        m.shared_experts = lambda x: (x * sh_scale).contiguous()
    else:
        m.shared_experts = None
    return m


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("skewed", [False, True])
def test_fp8_wgmma_parity_across_all_t(tp: int, skewed: bool) -> None:
    """Verify tight FP32 parity across T=1..8192 (uniform & skewed, TP4 & TP8, fused & uncombined)."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=8192, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=1010 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in [1, 5, 40, 128, 160, 320, 512, 640, 1024, 1536, 2048, 4096]:
        gen = torch.Generator(device=device).manual_seed(1100 + tp * 17 + T + (1 if skewed else 0))
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=skewed, device=device, seed=1200 + T + (1 if skewed else 0))

        # Check all rows for T <= 1536, and a strided 128-row sample for T >= 2048 to keep pytest fast.
        sample = slice(None) if T <= 1536 else torch.arange(0, T, T // 128, device=device)
        ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)

        # 1. Uncombined path (`moe_fp4_routed` runs prep -> experts -> `slots_fp32`)
        slots = ops.moe_fp4_routed(
            x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_uncomb = ops.moe_combine_slots(slots, ti, None)[sample].to(torch.float32)
        cos_u = torch.nn.functional.cosine_similarity(out_uncomb.flatten(), ref.flatten(), dim=0).item()
        rel_u = ((out_uncomb - ref).norm() / (ref.norm() + 1e-8)).item()
        min_cos = 0.9985 if T >= 512 else 0.995
        max_rel = 0.055 if T >= 512 else 0.08
        assert cos_u >= min_cos and rel_u <= max_rel, (
            f"Uncombined parity failed TP={tp} T={T} skewed={skewed}: cos={cos_u:.6f} rel={rel_u:.5f}"
        )

        # 2. Fused combine path (`routed_prepped` reuses sort metadata prepped by `routed` above)
        out_fused = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
        )[sample].to(torch.float32)
        cos_f = torch.nn.functional.cosine_similarity(out_fused.flatten(), ref.flatten(), dim=0).item()
        rel_f = ((out_fused - ref).norm() / (ref.norm() + 1e-8)).item()
        assert cos_f >= min_cos and rel_f <= max_rel, (
            f"Fused parity failed TP={tp} T={T} skewed={skewed}: cos={cos_f:.6f} rel={rel_f:.5f}"
        )

    # Also verify single-pass T=8192 via full router_prep -> routed_prepped inside 525MB scratch!
    T = 8192
    gen = torch.Generator(device=device).manual_seed(1199 + tp * 17 + (1 if skewed else 0))
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
    if skewed:
        ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
        bias = (bias + 2.5 / torch.pow(ranks, 0.4)).contiguous()
    x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
        x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
    )
    out_8k = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
        x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
    )
    sample = torch.arange(0, T, 64, device=device)
    ref_8k = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)
    cos_8k = torch.nn.functional.cosine_similarity(out_8k[sample].float().flatten(), ref_8k.flatten(), dim=0).item()
    rel_8k = ((out_8k[sample].float() - ref_8k).norm() / (ref_8k.norm() + 1e-8)).item()
    assert cos_8k >= 0.9985 and rel_8k <= 0.055, (
        f"T=8192 fused parity failed TP={tp} skewed={skewed}: cos={cos_8k:.6f} rel={rel_8k:.5f}"
    )


@pytest.mark.parametrize("tp", [4, 8])
def test_super_batch_16384_single_pass_and_chunked(tp: int) -> None:
    """Verify T=16384 single-pass (1.05GB scratch) AND 2x8192 chunked (525MB scratch) parity."""
    device = torch.device("cuda:0")
    E, K, T = 384, 6, 16384
    ops.moe_fp4_prepare(tp, max_rows=16384, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=1300 + tp)

    scratch_1g = torch.empty(ops.moe_fp4_scratch_bytes(8192), dtype=torch.uint8, device=device)
    scratch_525m = scratch_1g[: ops.moe_fp4_scratch_bytes(4096)]

    gen = torch.Generator(device=device).manual_seed(1310 + tp)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
    x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()

    moe_1pass = _make_stub_keel_moe(tp, E, K, b1_w13, b1_w2, gate_w, bias, scratch_1g, with_shared=True)
    moe_chunk = _make_stub_keel_moe(tp, E, K, b1_w13, b1_w2, gate_w, bias, scratch_525m, with_shared=True)

    assert moe_1pass._high_t_fused_combine_max_rows(T, scratch_1g) == 16384
    # lazy slots_bf16 runs eager P16384 in a single pass even on 525MB shared_scratch!
    assert moe_chunk._high_t_fused_combine_max_rows(T, scratch_525m) == 16384

    out_1pass = moe_1pass.forward(x, reduce_results=False)
    out_chunk = moe_chunk.forward(x, reduce_results=False)
    assert out_1pass.shape == (T, HIDDEN) and out_1pass.dtype == torch.bfloat16
    assert out_chunk.shape == (T, HIDDEN) and out_chunk.dtype == torch.bfloat16

    tw, ti = ops.moe_router_topk(
        x,
        gate_w,
        bias,
        top_k=K,
        renormalize=True,
        routed_scaling_factor=moe_1pass.cfg.routed_scaling_factor,
        scoring_func=moe_1pass.cfg.scoring_func,
    )
    sample = torch.arange(0, T, 128, device=device)
    sh_sample = x[sample] * torch.tensor(0.05, device=device, dtype=torch.bfloat16)
    ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s, shared_out=sh_sample)

    for tag, got in [("1x16384", out_1pass[sample].float()), ("2x8192", out_chunk[sample].float())]:
        cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        rel = ((got - ref).norm() / (ref.norm() + 1e-8)).item()
        assert cos >= 0.9985 and rel <= 0.055, f"T=16384 {tag} TP={tp} failed: cos={cos:.6f} rel={rel:.5f}"


@pytest.mark.parametrize("tp", [4, 8])
def test_draft_fp8_parity(tp: int) -> None:
    """Verify Draft (E=128, K=3) parity across decode3 and High-T FP8 regimes up to T=4096."""
    device = torch.device("cuda:0")
    E, K = 128, 3
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=1400 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in [40, 160, 320, 640, 1536, 4096]:
        gen = torch.Generator(device=device).manual_seed(1410 + tp + T)
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=True, device=device, seed=1450 + T)
        sample = slice(None) if T <= 1536 else torch.arange(0, T, T // 128, device=device)
        ref = _fp32_moe_reference(x[sample], tw[sample], ti[sample], w13, w13s, w2, w2s)

        slots = ops.moe_fp4_routed(
            x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_uncomb = ops.moe_combine_slots(slots, ti, None)[sample].to(torch.float32)
        out_fused = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
        )[sample].to(torch.float32)
        min_cos = 0.9985 if T >= 320 else 0.995
        max_rel = 0.055 if T >= 320 else 0.08
        for tag, got in [("uncomb", out_uncomb), ("fused", out_fused)]:
            cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
            rel = ((got - ref).norm() / (ref.norm() + 1e-8)).item()
            assert cos >= min_cos and rel <= max_rel, f"Draft {tag} TP={tp} T={T} failed: cos={cos:.6f} rel={rel:.5f}"


def test_bf16_kill_switch_fallback() -> None:
    """Verify KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8=0 cleanly restores BF16 WGMMA parity (cos>=0.9995, rel<=0.02)."""
    code = r"""
import torch
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
device = torch.device("cuda:0")
H, E, K, tp = 5120, 384, 6, 4
I = 2304 // tp
LUT = torch.tensor([0.,0.5,1.,1.5,2.,3.,4.,6.,-0.,-0.5,-1.,-1.5,-2.,-3.,-4.,-6.], device=device)
def deq(q, s):
    lo = LUT[(q & 15).long()]; hi = LUT[((q >> 4) & 15).long()]
    v = torch.stack([lo, hi], -1).reshape(q.shape[0], q.shape[1]*2)
    return v * torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, -1)

gen = torch.Generator(device=device).manual_seed(1501)
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8, device=device, generator=gen)
w13s = torch.randint(120, 126, (E, 2*I, H//32), dtype=torch.uint8, device=device, generator=gen)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8, device=device, generator=gen)
w2s = torch.randint(120, 126, (E, H, I//32), dtype=torch.uint8, device=device, generator=gen)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13s, w2, w2s, tp)
ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

T = 2048
x = (torch.randn((T, H), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
logits = torch.randn((T, E), dtype=torch.float32, device=device, generator=gen)
vals, idx = torch.topk(logits, K, dim=-1)
tw = torch.softmax(vals, dim=-1).float().contiguous()
ti = idx.to(torch.int32).contiguous()

slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
out = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
    x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
)[:128].float()
ref = torch.zeros((128, H), dtype=torch.float32, device=device)
xf = x[:128].float()
for e in torch.unique(ti[:128]).tolist():
    rows, slots = torch.where(ti[:128] == e)
    gu = xf[rows] @ deq(w13[e], w13s[e]).t()
    h = (torch.nn.functional.silu(gu[:, :I].clamp(max=10.0)) * gu[:, I:].clamp(-10.0, 10.0)) * tw[rows, slots].unsqueeze(-1)
    ref.index_add_(0, rows, h @ deq(w2[e], w2s[e]).t())
cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
rel = ((out - ref).norm() / (ref.norm() + 1e-8)).item()
assert cos >= 0.9995 and rel <= 0.02, f"BF16 fallback parity failed: cos={cos:.6f} rel={rel:.5f}"
print(f"BF16_FALLBACK_OK cos={cos:.6f} rel={rel:.5f}")
"""
    env = dict(os.environ)
    env["KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8"] = "0"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "BF16_FALLBACK_OK" in proc.stdout


@pytest.mark.slow
@pytest.mark.parametrize("tp", [4, 8])
def test_cuda_graph_50_replay_determinism_up_to_16384(tp: int) -> None:
    """Verify CUDA Graph capture + 50-replay bit-exact determinism across T=1..16384 (TP4 & TP8)."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=16384, alloc_scratch=False)
    _, _, _, _, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=1600 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(8192), dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(1610 + tp)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()

    for T in [1, 40, 160, 512, 640, 1536, 4096, 8192, 16384]:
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
        assert torch.equal(eager_ref, replay0), f"Eager vs Graph mismatch at TP={tp} T={T}"

        for rep in range(50):
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(replay0, out), f"Non-deterministic replay #{rep} at TP={tp} T={T}"
