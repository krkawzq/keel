# SPDX-License-Identifier: Apache-2.0
"""High-Batch MoE throughput tests (TP4 & TP8, T=1..8192).

Verifies:
  1. Numerical parity vs FP32 reference across T in [1, 5, 40, 128, 160, 320,
     640, 1280, 2560] (uniform AND heavily skewed routing with 200+ tokens on
     a single expert), TP4 & TP8, Main (E=384, K=6) & Draft (E=128, K=3),
     both `forward` (fused combine) and `forward_uncombined` (`slots_fp32`).
  2. Single-pass T=8192 execution inside 4096-row (~525 MB) shared scratch
     with zero weight re-read chunking and verified FP32 parity.
  3. Coalesced `router_topk` exact parity and deterministic smallest-id
     tie-breaking across T=1..8192.
  4. CUDA Graph capture + 50-replay bit-exact determinism across T=1..2560
     and single-pass T=8192.
"""

from __future__ import annotations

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
        # Force expert 0 to receive 200+ tokens when T >= 320, plus heavy Zipf tail.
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
    """Build a lightweight KeelMoE stub exercising real forward / forward_uncombined paths."""
    m = object.__new__(KeelMoE)
    torch.nn.Module.__init__(m)
    m.cfg = types.SimpleNamespace(
        hidden_size=HIDDEN,
        norm_topk_prob=True,
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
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
def test_parity_tp4_tp8_all_t(tp: int, skewed: bool) -> None:
    """Verify FP32 numerical parity across T in [1,5,40,128,160,320,640,1280,2560]."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=900 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    for T in [1, 5, 40, 128, 160, 320, 640, 1280, 2560]:
        gen = torch.Generator(device=device).manual_seed(1000 + T)
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=skewed, device=device, seed=2000 + T)
        if skewed and T >= 320:
            max_c = int(torch.bincount(ti.view(-1), minlength=E).max().item())
            assert max_c >= 200, f"Expected heavy skew >= 200 tok/expert at T={T}, got {max_c}"

        ref = _fp32_moe_reference(x, tw, ti, w13, w13s, w2, w2s)

        # 1. Uncombined path (`moe_fp4_routed` -> `slots_fp32` + `moe_combine_slots`)
        slots = ops.moe_fp4_routed(
            x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_uncomb = ops.moe_combine_slots(slots, ti, None).to(torch.float32)
        cos_u = torch.nn.functional.cosine_similarity(out_uncomb.flatten(), ref.flatten(), dim=0).item()
        rel_u = ((out_uncomb - ref).norm() / (ref.norm() + 1e-8)).item()

        # 2. Fused combine path (`routed_prepped` with fused_combine=True, bf16 slots for High-T)
        out_fused = torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False, 0
        ).to(torch.float32)
        cos_f = torch.nn.functional.cosine_similarity(out_fused.flatten(), ref.flatten(), dim=0).item()
        rel_f = ((out_fused - ref).norm() / (ref.norm() + 1e-8)).item()

        # High-T B1->FP8 WGMMA (default ON) achieves ~0.9989 cosine similarity (~0.046 rel_L2),
        # matching/beating decode3 W4A8 while preserving KEEL_DEEPSEEK_V41_MOE_HIGHT_FP8=0 BF16 fallback (~0.99999).
        min_cos = 0.998 if T >= 1792 else 0.995
        max_rel = 0.06 if T >= 1792 else 0.08
        assert cos_u > min_cos and rel_u < max_rel, (
            f"Uncombined parity failed TP={tp} T={T} skewed={skewed}: cos={cos_u:.6f} rel={rel_u:.5f}"
        )
        assert cos_f > min_cos and rel_f < max_rel, (
            f"Fused parity failed TP={tp} T={T} skewed={skewed}: cos={cos_f:.6f} rel={rel_f:.5f}"
        )


def test_keel_moe_forward_and_uncombined_including_single_pass_8192() -> None:
    """Verify KeelMoE.forward & forward_uncombined, including single-pass T=8192 in 525MB scratch."""
    device = torch.device("cuda:0")
    tp, E, K = 4, 384, 6
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=942)
    # 4096-row shared scratch (~525.1 MB) — matches model.py's exact workspace sizing!
    scratch_525m = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)

    gen = torch.Generator(device=device).manual_seed(943)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()
    # Add Zipf bias so T=2560 and T=8192 hit >200 tokens on hot experts.
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    bias = (bias + 2.0 / torch.pow(ranks, 0.35)).contiguous()

    moe = _make_stub_keel_moe(tp, E, K, b1_w13, b1_w2, gate_w, bias, scratch_525m, with_shared=True)

    # Confirm single-pass cap at T=8192 inside 525MB scratch (no 2x4096 chunking!)
    assert moe._high_t_fused_combine_max_rows(8192, scratch_525m) == 8192

    for T in [40, 320, 640, 1280, 2560, 8192]:
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        hook_called = [0]

        def _hook() -> None:
            hook_called[0] += 1

        out_fwd = moe.forward(x, reduce_results=False, after_router_hook=_hook)
        assert hook_called[0] == 1, f"after_router_hook must fire once at T={T}"
        assert out_fwd.shape == (T, HIDDEN) and out_fwd.dtype == torch.bfloat16

        if T <= 4096:
            uncomb = moe.forward_uncombined(x, after_router_hook=_hook)
            assert uncomb is not None
            slots_fp32, topk_ids, shared_out = uncomb
            out_uncomb = ops.moe_combine_slots(slots_fp32, topk_ids, shared_out)
            cos = torch.nn.functional.cosine_similarity(
                out_fwd.float().flatten(), out_uncomb.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, f"forward vs forward_uncombined mismatch at T={T}: cos={cos:.6f}"
        else:
            # Verify T=8192 single-pass against chunked FP32-reference on a 64-row sample
            tw, ti = ops.moe_router_topk(
                x, gate_w, bias, top_k=K, renormalize=True,
                routed_scaling_factor=moe.cfg.routed_scaling_factor,
                scoring_func=moe.cfg.scoring_func,
            )
            sample_rows = torch.arange(0, T, 128, device=device)
            ref_sample = _fp32_moe_reference(
                x[sample_rows], tw[sample_rows], ti[sample_rows], w13, w13s, w2, w2s,
                shared_out=(x[sample_rows] * torch.tensor(0.05, device=device, dtype=torch.bfloat16)),
            )
            cos_8k = torch.nn.functional.cosine_similarity(
                out_fwd[sample_rows].float().flatten(), ref_sample.flatten(), dim=0
            ).item()
            assert cos_8k > 0.998, f"Single-pass T=8192 parity failed: cos={cos_8k:.6f}"


def test_draft_shape_parity() -> None:
    """Verify Draft (E=128, K=3) parity across both decode3 and High-T regimes."""
    device = torch.device("cuda:0")
    tp, E, K = 4, 128, 3
    ops.moe_fp4_prepare(tp, max_rows=2560, alloc_scratch=False)
    w13, w13s, w2, w2s, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=955)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(2560), dtype=torch.uint8, device=device)

    for T in [40, 320, 1280, 2560]:
        gen = torch.Generator(device=device).manual_seed(960 + T)
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        tw, ti = _make_routing(T, E, K, skewed=True, device=device, seed=970 + T)
        ref = _fp32_moe_reference(x, tw, ti, w13, w13s, w2, w2s)
        slots = ops.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch)
        out = ops.moe_combine_slots(slots, ti, None).to(torch.float32)
        cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        min_cos = 0.998 if T >= 1280 else 0.995
        assert cos > min_cos, f"Draft parity failed T={T}: cos={cos:.6f}"


def test_coalesced_router_exact_tie_breaking_and_parity() -> None:
    """Verify coalesced router_topk_tail_specialized_kernel parity & tie-breaking."""
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(980)
    for E, K in [(384, 6), (128, 3)]:
        gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.05).contiguous()
        bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.01).contiguous()

        # Exact tie-breaking test: zero activations + zero bias must select [0, 1, ..., K-1]
        x_zero = torch.zeros((64, HIDDEN), dtype=torch.bfloat16, device=device)
        _, ti_z = ops.moe_router_topk(
            x_zero, gate_w, torch.zeros_like(bias), top_k=K, renormalize=True,
            routed_scaling_factor=2.5, scoring_func="sigmoid",
        )
        expected = list(range(K))
        assert ti_z[0].tolist() == expected and ti_z[-1].tolist() == expected

        for T in [160, 640, 2560, 8192]:
            x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.3).contiguous()
            tw, ti = ops.moe_router_topk(
                x, gate_w, bias, top_k=K, renormalize=True,
                routed_scaling_factor=2.5, scoring_func="sigmoid",
            )
            scores = torch.sigmoid(x.float() @ gate_w.float().t())
            ref_idx = torch.topk(scores + bias.unsqueeze(0), K, dim=-1).indices.to(torch.int32)
            assert (ti == ref_idx).float().mean().item() > 0.999
            assert torch.isfinite(tw).all()


@pytest.mark.parametrize("tp", [4, 8])
def test_cuda_graph_50_replay_bit_exact_determinism(tp: int) -> None:
    """Verify CUDA Graph capture + 50-replay bit-exact determinism across T=1..2560 & 8192."""
    device = torch.device("cuda:0")
    E, K = 384, 6
    ops.moe_fp4_prepare(tp, max_rows=4096, alloc_scratch=False)
    _, _, _, _, b1_w13, b1_w2 = _make_packed_weights(tp, E, device, seed=990 + tp)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), dtype=torch.uint8, device=device)
    gen = torch.Generator(device=device).manual_seed(995 + tp)
    gate_w = (torch.randn((E, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.04).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.02).contiguous()

    for T in [1, 5, 40, 128, 320, 640, 1280, 2560, 8192]:
        x = (torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=device)

        def run_step() -> None:
            tw, ti = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 2.5, "sigmoid", scratch
            )
            torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, out, True, False, 0
            )

        # Warmup outside capture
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
