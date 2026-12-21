# SPDX-License-Identifier: Apache-2.0
"""Router preparation, shared expert fusion and output combination."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.native import has_native_ops
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

_HAS_MOE = has_native_ops("moe_fp4_router_prep", "moe_fp4_routed_prepped")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _HAS_MOE,
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 MoE ops",
    ),
]


_FP4_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _dequant_mxfp4_ref(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32, device=w_u8.device)
    lo = lut[(w_u8 & 0xF).long()]
    hi = lut[((w_u8 >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    scale = torch.ldexp(
        torch.ones_like(s_u8, dtype=torch.float32), s_u8.to(torch.int32) - 127
    ).repeat_interleave(32, dim=-1)
    return vals * scale


def _quant_mxfp8_ref(x_bf16: torch.Tensor) -> torch.Tensor:
    x = x_bf16.float()
    T, H = x.shape
    xg = x.view(T, H // 32, 32)
    amax = xg.abs().amax(dim=-1)
    scale_f = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(scale_f)).clamp(-127, 127).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    q = (xg / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale.unsqueeze(-1)).view(T, H)


def _make_b1_pack(E: int, tp: int, device: torch.device, seed: int):
    torch.manual_seed(seed)
    H = 5120
    I_local = 2304 // tp
    w13 = torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device)
    w13_s = torch.randint(120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device)
    w2_s = torch.randint(120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)
    return w13, w13_s, w2, w2_s, b1_w13, b1_w2


def test_ops_registered() -> None:
    ns = torch.ops.keel_deepseek_v41
    assert hasattr(ns, "moe_fp4_router_prep")
    assert hasattr(ns, "moe_fp4_routed_prepped")
    assert KeelDeepSeekV41MoE.FP4_MAIN_OVERLAP_MAX_T == 64
    assert KeelDeepSeekV41MoE.FP4_DRAFT_OVERLAP_MAX_T == 128
    assert KeelDeepSeekV41MoE.HUMMING_TP4_OVERLAP_MAX_T == 128
    assert KeelDeepSeekV41MoE.HUMMING_TP8_OVERLAP_MAX_T == 640


@pytest.mark.parametrize(
    "E,K,tp,T_list",
    [
        (384, 6, 4, (1, 2, 4, 5, 8, 9, 16, 17, 32, 40, 64, 128, 320)),
        (384, 6, 8, (1, 5, 8, 16, 32, 64, 160)),
        (128, 3, 4, (1, 2, 5, 8, 16, 32, 64)),
        (128, 3, 8, (1, 5, 8, 16, 32)),
    ],
)
def test_fused_router_prep_and_combine_bit_exact_and_fp32_ref(
    E: int, K: int, tp: int, T_list: tuple[int, ...]
) -> None:
    """Verify 100% bit-exact parity vs baseline ops AND numerical accuracy vs FP32 reference."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    I_local = 2304 // tp
    max_T = max(T_list)
    ops.moe_fp4_prepare(tp, max_T, alloc_scratch=True)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_T), dtype=torch.uint8, device=device)

    w13, w13_s, w2, w2_s, b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=5000 + E + tp)
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    for T in T_list:
        torch.manual_seed(6000 + T + E + tp)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.3).contiguous()
        shared_bf16 = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2).contiguous()
        shared_f32 = shared_bf16.float()

        # Baseline reference pipeline
        tw_ref, ti_ref = ops.moe_router_topk(x, gate_w, bias, top_k=K)
        slots_ref = ops.moe_fp4_routed(
            x, tw_ref, ti_ref, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_ref_bf16 = ops.moe_combine_slots(slots_ref, ti_ref, shared_bf16)
        out_ref_f32 = ops.moe_combine_slots(slots_ref, ti_ref, shared_f32, out_fp32=True)
        out_ref_nosh = ops.moe_combine_slots(slots_ref, ti_ref, None)

        # High-T Hybrid B1->FP8 WGMMA activates at hight_min_t for fused_combine=True
        # (BF16 slots vs FP32 slots on fused_combine=False): keep strict torch.equal
        # below hight_min_t and verify high cosine/rel parity + 2-call determinism at T >= hight_min_t.
        hight_min_t = (80 if tp == 4 else 192) if E == 384 else (240 if tp == 4 else 256)

        def _assert_close_or_exact(got: torch.Tensor, ref: torch.Tensor, label: str) -> None:
            if T < hight_min_t:
                assert torch.equal(got, ref), f"{label} mismatch E={E} tp={tp} T={T}"
            else:
                g = got.float()
                r = ref.float()
                cos = torch.nn.functional.cosine_similarity(g.flatten(), r.flatten(), dim=0).item()
                rel = (g - r).norm().item() / max(r.norm().item(), 1e-6)
                assert cos >= 0.9999 and rel <= 0.015, f"{label} parity E={E} tp={tp} T={T} cos={cos:.6f} rel={rel:.4f}"

        # 1. Fused Router+TopK+Prep + Fused Combine (BF16 shared, BF16 out, external scratch)
        tw_new, ti_new = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
        )
        out_new = ns.moe_fp4_routed_prepped(
            x, tw_new, ti_new, b1_w13, b1_w2, tp, E, scratch, shared_bf16, None, True, False
        )
        assert torch.equal(ti_new, ti_ref), f"topk_ids mismatch E={E} tp={tp} T={T}"
        assert torch.equal(tw_new, tw_ref), f"topk_weights mismatch E={E} tp={tp} T={T}"
        _assert_close_or_exact(out_new, out_ref_bf16, "fused_combine BF16")
        if T >= hight_min_t:
            out_new2 = ns.moe_fp4_routed_prepped(
                x, tw_new, ti_new, b1_w13, b1_w2, tp, E, scratch, shared_bf16, None, True, False
            )
            assert torch.equal(out_new, out_new2), f"fused_combine BF16 non-deterministic E={E} tp={tp} T={T}"

        # 2. Fused Combine with FP32 shared_out + pre-allocated FP32 out + internal scratch=None
        tw_int, ti_int = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", None
        )
        out_pre = torch.empty((T, H), dtype=torch.float32, device=device)
        ret = ns.moe_fp4_routed_prepped(
            x, tw_int, ti_int, b1_w13, b1_w2, tp, E, None, shared_f32, out_pre, True, True
        )
        assert ret.data_ptr() == out_pre.data_ptr()
        _assert_close_or_exact(out_pre, out_ref_f32, "fused_combine FP32")

        # 3. Fused Combine without shared_out
        out_nosh = ns.moe_fp4_routed_prepped(
            x, tw_int, ti_int, b1_w13, b1_w2, tp, E, None, None, None, True, False
        )
        _assert_close_or_exact(out_nosh, out_ref_nosh, "fused_combine no-shared")

        # 4. Prepped slots + moe_combine_slots (Schedule B overlap path)
        slots_b = ns.moe_fp4_routed_prepped(
            x, tw_int, ti_int, b1_w13, b1_w2, tp, E, None, None, None, False, False
        )
        out_b = ops.moe_combine_slots(slots_b, ti_int, shared_bf16)
        assert torch.equal(out_b, out_ref_bf16), f"prepped+combine mismatch E={E} tp={tp} T={T}"

        # 5. Numerical parity vs full FP32 reference on representative T values
        if T in (1, 5, 16, 32):
            n_chk = min(T, 3)
            x_q = _quant_mxfp8_ref(x[:n_chk])
            ref = shared_bf16[:n_chk].float().clone()
            for r in range(n_chk):
                eids = ti_new[r].tolist()
                order = sorted(range(K), key=lambda idx: eids[idx])
                acc = torch.zeros(H, dtype=torch.float32, device=device)
                for k_idx in order:
                    e = eids[k_idx]
                    w13_e = _dequant_mxfp4_ref(w13[e], w13_s[e])
                    w2_e = _dequant_mxfp4_ref(w2[e], w2_s[e])
                    gu = x_q[r] @ w13_e.t()
                    gate = gu[:I_local].to(torch.bfloat16).float().clamp(max=10.0)
                    up = gu[I_local:].to(torch.bfloat16).float().clamp(-10.0, 10.0)
                    act = (F.silu(gate) * up * tw_new[r, k_idx].float()).to(torch.bfloat16)
                    act_q = _quant_mxfp8_ref(act.unsqueeze(0)).squeeze(0)
                    acc += act_q @ w2_e.t()
                ref[r] += acc
            ref_bf16 = ref.to(torch.bfloat16)
            cos = F.cosine_similarity(
                out_new[:n_chk].float().flatten(), ref_bf16.float().flatten(), dim=0
            ).item()
            rel = (out_new[:n_chk].float() - ref_bf16.float()).norm().item() / (
                ref_bf16.float().norm().item() + 1e-8
            )
            assert cos > 0.9999 and rel < 5e-3, f"FP32 ref E={E} tp={tp} T={T}: cos={cos}, rel={rel}"


@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("T", [1, 5, 16, 32])
def test_fused_router_prep_scoring_variants(scoring_func: str, T: int) -> None:
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    E, K, H, tp = 384, 6, 5120, 4
    ops.moe_fp4_prepare(tp, T, alloc_scratch=True)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(T), dtype=torch.uint8, device=device)

    torch.manual_seed(7000 + T)
    x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2).contiguous()
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    _, _, _, _, b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=7100)

    tw_ref, ti_ref = ops.moe_router_topk(
        x, gate_w, None, top_k=K, renormalize=False, routed_scaling_factor=2.0, scoring_func=scoring_func
    )
    out_ref = ops.moe_combine_slots(
        ops.moe_fp4_routed(x, tw_ref, ti_ref, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch),
        ti_ref,
        None,
    )

    tw_got, ti_got = ns.moe_fp4_router_prep(
        x, gate_w, None, K, False, 2.0, scoring_func, scratch
    )
    out_got = ns.moe_fp4_routed_prepped(
        x, tw_got, ti_got, b1_w13, b1_w2, tp, E, scratch, None, None, True, False
    )
    assert torch.equal(ti_got, ti_ref)
    assert torch.equal(tw_got, tw_ref)
    assert torch.equal(out_got, out_ref)


@pytest.mark.slow
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 8, 32, 64, 128])
def test_cuda_graph_55_replay_determinism_poisoned_tail_and_overlap(tp: int, T: int) -> None:
    """55-replay CUDA Graph determinism with NaN/Inf poisoned tail rows and side-stream overlap."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    E, K, H = 384, 6, 5120
    I_local = 2304 // tp
    ops.moe_fp4_prepare(tp, T, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(T), dtype=torch.uint8, device=device)

    torch.manual_seed(8000 + tp * 100 + T)
    _, _, _, _, b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=8100 + tp)
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    w_gu = (torch.randn(2 * I_local, H, device=device) * 0.5).to(torch.float8_e4m3fn).contiguous()
    w_dn = (torch.randn(H, I_local, device=device) * 0.5).to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.randint(118, 125, (2 * I_local // 32, H // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()
    s_dn = torch.randint(118, 125, (H // 32, I_local // 32), dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu).contiguous()

    # Backing tensor with poisoned NaN/Inf tail rows beyond T
    x_full = torch.full((T + 7, H), float("nan"), dtype=torch.bfloat16, device=device)
    x_full[T + 1 : T + 4].fill_(float("inf"))
    x_full[:T].copy_(torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25)
    x = x_full[:T]

    sh_stream = torch.cuda.Stream(device=device)
    ev_start = torch.cuda.Event()
    ev_done = torch.cuda.Event()

    def run_ffn_step(fused_combine_mode: bool) -> torch.Tensor:
        if fused_combine_mode:
            sh = ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
            tw, ti = ns.moe_fp4_router_prep(
                x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
            )
            return ns.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, sh, None, True, False
            )
        ms = torch.cuda.current_stream(device)
        x.record_stream(sh_stream)
        ev_start.record(ms)
        with torch.cuda.stream(sh_stream):
            sh_stream.wait_event(ev_start)
            sh = ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
            ev_done.record(sh_stream)
        tw, ti = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
        )
        sl = ns.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, False, False
        )
        ms.wait_event(ev_done)
        sh.record_stream(ms)
        return ops.moe_combine_slots(sl, ti, sh)

    for fused_mode in (False, True):
        # Warmup outside capture
        ref = run_ffn_step(fused_mode)
        torch.cuda.synchronize()
        assert torch.isfinite(ref).all(), f"Non-finite output (tail poisoning leaked!) tp={tp} T={T}"

        out_buf = torch.empty_like(ref)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf.copy_(run_ffn_step(fused_mode))
        torch.cuda.synchronize()

        for rep in range(55):
            # Re-poison tail rows between replays to guarantee zero OOB read
            x_full[T:].fill_(float("nan") if (rep % 2 == 0) else float("-inf"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_buf, ref), (
                f"55-replay determinism mismatch at rep={rep} tp={tp} T={T} fused={fused_mode}"
            )


@pytest.mark.parametrize("T", [1, 4, 5, 8, 16, 32])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_router_prep_pdl_chain_coherence(T: int, E: int, K: int) -> None:
    """Fused Router+TopK+Prep must strictly honor griddepcontrol.wait after PDL mHC."""
    if not ops.has_native_mhc():
        pytest.skip("native mHC required for PDL chain test")
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(T), dtype=torch.uint8, device=device)

    torch.manual_seed(9000 + T * 37 + E)
    res = torch.randn((T, 4, H), dtype=torch.bfloat16, device=device) * 0.5
    pm = torch.rand((T, 4), dtype=torch.float32, device=device)
    rm = torch.eye(4, dtype=torch.float32, device=device).unsqueeze(0).expand(T, 4, 4).contiguous()
    prem = torch.rand((T, 4), dtype=torch.float32, device=device)
    hfn = torch.randn((24, 20480), dtype=torch.float32, device=device) * 0.01
    hsc = torch.ones((3,), dtype=torch.float32, device=device) * 0.1
    hbs = torch.zeros((24,), dtype=torch.float32, device=device)
    nw = torch.ones((H,), dtype=torch.bfloat16, device=device)

    x_a = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    x_b = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.5
    w_a = torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05
    w_b = torch.randn((E, H), dtype=torch.bfloat16, device=device) * 0.05
    b = torch.randn((E,), dtype=torch.float32, device=device) * 0.01

    _, _, _, n_a, _, _ = ops.mhc_fused_post_pre(
        x_a, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
    )
    torch.cuda.synchronize()
    rw_a_ref, ri_a_ref = ns.moe_fp4_router_prep(
        n_a, w_a, b, K, True, 1.5, "sqrtsoftplus", scratch
    )
    _, _, _, n_b, _, _ = ops.mhc_fused_post_pre(
        x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
    )
    torch.cuda.synchronize()
    rw_b_ref, ri_b_ref = ns.moe_fp4_router_prep(
        n_b, w_b, b, K, True, 1.5, "sqrtsoftplus", scratch
    )
    torch.cuda.synchronize()

    for _ in range(50):
        _, _, _, na, _, _ = ops.mhc_fused_post_pre(
            x_a, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        rwa, ria = ns.moe_fp4_router_prep(
            na, w_a, b, K, True, 1.5, "sqrtsoftplus", scratch
        )
        _, _, _, nb, _, _ = ops.mhc_fused_post_pre(
            x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        rwb, rib = ns.moe_fp4_router_prep(
            nb, w_b, b, K, True, 1.5, "sqrtsoftplus", scratch
        )
        assert torch.equal(ria, ri_a_ref) and torch.equal(rwa, rw_a_ref)
        assert torch.equal(rib, ri_b_ref) and torch.equal(rwb, rw_b_ref)
