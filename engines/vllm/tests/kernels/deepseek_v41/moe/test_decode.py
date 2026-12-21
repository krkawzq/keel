# SPDX-License-Identifier: Apache-2.0
"""Expert routing and small-batch decode dispatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not ops.has_native_fp4_moe(),
        reason="Requires Hopper CUDA + native DeepSeek V4.1 MoE decode3_b1 ops",
    ),
]


def _dequant_fp8_block32(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    wf = w.float().view(n // 32, 32, k // 32, 32)
    if scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        raw = scale.view(torch.uint8).to(torch.int32)
        sf = torch.where(
            raw == 0,
            torch.full_like(raw, 0x00400000),
            raw << 23,
        ).view(torch.float32)
    else:
        sf = scale.float()
    return (wf * sf[:, None, :, None]).view(n, k)


def _ref_shared_mlp_fp32(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    s_gu: torch.Tensor,
    w_dn: torch.Tensor,
    s_dn: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    xf = x.float()
    wf_gu = _dequant_fp8_block32(w_gu, s_gu)
    wf_dn = _dequant_fp8_block32(w_dn, s_dn)
    i_local = wf_dn.shape[1]
    gu = xf @ wf_gu.t()
    gate = gu[:, :i_local].to(torch.bfloat16).float()
    up = gu[:, i_local:].to(torch.bfloat16).float()
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(-swiglu_limit, swiglu_limit)
    h = (F.silu(gate) * up).to(torch.bfloat16).float()
    return h @ wf_dn.t()


def _make_b1_pack(E: int, tp: int, device: torch.device, seed: int):
    torch.manual_seed(seed)
    H = 5120
    I_local = 2304 // tp
    w13 = torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device)
    w13_s = torch.randint(120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device)
    w2_s = torch.randint(120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device)
    return ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)


def _make_shared_weights(tp: int, device: torch.device, use_e8m0: bool, seed: int):
    torch.manual_seed(seed)
    H = 5120
    I_local = 2304 // tp
    w_gu = (torch.randn(2 * I_local, H, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    w_dn = (torch.randn(H, I_local, device=device) * 0.4).to(torch.float8_e4m3fn).contiguous()
    if use_e8m0:
        s_gu = (
            torch.randint(120, 126, (2 * I_local // 32, H // 32), dtype=torch.uint8, device=device)
            .view(torch.float8_e8m0fnu)
            .contiguous()
        )
        s_dn = (
            torch.randint(120, 126, (H // 32, I_local // 32), dtype=torch.uint8, device=device)
            .view(torch.float8_e8m0fnu)
            .contiguous()
        )
    else:
        s_gu = (torch.rand(2 * I_local // 32, H // 32, dtype=torch.float32, device=device) * 0.08 + 0.02).contiguous()
        s_dn = (torch.rand(H // 32, I_local // 32, dtype=torch.float32, device=device) * 0.08 + 0.02).contiguous()
    return w_gu, s_gu, w_dn, s_dn


def test_ops_and_constants() -> None:
    ns = torch.ops.keel_deepseek_v41
    assert hasattr(ns, "moe_shared_mlp_gate_up")
    assert hasattr(ns, "moe_shared_mlp_down_combine_slots")
    assert hasattr(ns, "moe_fp4_router_prep")
    assert hasattr(ns, "moe_fp4_routed_prepped")
    # Preserve class-level constants
    assert KeelDeepSeekV41MoE.FP4_MAIN_OVERLAP_MAX_T == 64
    assert KeelDeepSeekV41MoE.FP4_DRAFT_OVERLAP_MAX_T == 128
    assert KeelDeepSeekV41MoE.HUMMING_TP4_OVERLAP_MAX_T == 128
    assert KeelDeepSeekV41MoE.HUMMING_TP8_OVERLAP_MAX_T == 640


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("use_e8m0", [True, False])
def test_split_shared_down_combine_parity(
    tp: int, E: int, K: int, use_e8m0: bool
) -> None:
    """Verify Schedule C1 & C2 (gate_up + down_combine_slots) across T=1..64, BF16 & FP32 out."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    t_list = (1, 2, 5, 8, 16, 32, 40, 64)
    max_t = max(t_list)

    ops.moe_fp4_prepare(tp, max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=8100 + tp * 10 + E)
    w_gu, s_gu, w_dn, s_dn = _make_shared_weights(tp, device, use_e8m0, seed=8200 + tp * 10 + int(use_e8m0))
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    sh_stream = torch.cuda.Stream(device=device)
    ev1, ev2 = torch.cuda.Event(), torch.cuda.Event()

    for T in t_list:
        torch.manual_seed(8300 + T + tp)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()

        # Reference: moe_shared_mlp_small_t + decode3 + moe_combine_slots
        sh_ref = ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        tw_ref, ti_ref = ops.moe_router_topk(x, gate_w, bias, top_k=K)
        slots_ref = ops.moe_fp4_routed(
            x, tw_ref, ti_ref, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_ref_bf16 = ops.moe_combine_slots(slots_ref, ti_ref, sh_ref, out_fp32=False)
        out_ref_f32 = ops.moe_combine_slots(slots_ref, ti_ref, sh_ref, out_fp32=True)

        # Direct gate_up -> down_combine_slots (h_ready_prewait=False) BF16 & FP32
        h_dir = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
        out_dir_bf16 = ns.moe_shared_mlp_down_combine_slots(h_dir, w_dn, s_dn, slots_ref, ti_ref, None, False, False)
        out_dir_f32 = ns.moe_shared_mlp_down_combine_slots(h_dir, w_dn, s_dn, slots_ref, ti_ref, None, True, False)

        # Schedule C1: gate_up on sh_stream || (router_prep -> decode3) -> wait -> down_combine(prewait=False)
        ms = torch.cuda.current_stream(device)
        ev1.record(ms)
        with torch.cuda.stream(sh_stream):
            sh_stream.wait_event(ev1)
            h_c1 = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
            ev2.record(sh_stream)
        tw1, ti1 = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
        sl1 = ns.moe_fp4_routed_prepped(x, tw1, ti1, b1_w13, b1_w2, tp, E, scratch, None, None, False, False)
        ms.wait_event(ev2)
        h_c1.record_stream(ms)
        out_c1 = ns.moe_shared_mlp_down_combine_slots(h_c1, w_dn, s_dn, sl1, ti1, None, False, False)

        # Schedule C2: gate_up on sh_stream || router_prep -> wait -> decode3 -> down_combine(prewait=True)
        ev1.record(ms)
        with torch.cuda.stream(sh_stream):
            sh_stream.wait_event(ev1)
            h_c2 = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
            ev2.record(sh_stream)
        tw2, ti2 = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
        ms.wait_event(ev2)
        h_c2.record_stream(ms)
        sl2 = ns.moe_fp4_routed_prepped(x, tw2, ti2, b1_w13, b1_w2, tp, E, scratch, None, None, False, False)
        out_c2 = ns.moe_shared_mlp_down_combine_slots(h_c2, w_dn, s_dn, sl2, ti2, None, False, True)
        torch.cuda.synchronize()

        # Bit-exact parity between direct, C1, and C2 (all use identical SMEM-MMA math!)
        assert torch.equal(out_c1, out_dir_bf16), f"C1 != direct TP{tp} E={E} T={T}"
        assert torch.equal(out_c2, out_dir_bf16), f"C2 != direct TP{tp} E={E} T={T}"

        cos_bf16 = F.cosine_similarity(out_ref_bf16.float().flatten(), out_c2.float().flatten(), dim=0).item()
        cos_f32 = F.cosine_similarity(out_ref_f32.float().flatten(), out_dir_f32.float().flatten(), dim=0).item()
        assert cos_bf16 > 0.9999, f"BF16 cos={cos_bf16:.6f} TP{tp} E={E} T={T} e8m0={use_e8m0}"
        assert cos_f32 > 0.9999, f"FP32 cos={cos_f32:.6f} TP{tp} E={E} T={T} e8m0={use_e8m0}"
        assert torch.isfinite(out_c1).all() and torch.isfinite(out_dir_f32).all()


def test_split_shared_poisoned_tail_and_cg_determinism() -> None:
    """Verify NaN/Inf tail-row isolation and 55-replay CUDA Graph determinism for Schedule C1 & C2."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    E, K, tp, H = 384, 6, 4, 5120
    ops.moe_fp4_prepare(tp, 64, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(64), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=8400)
    w_gu, s_gu, w_dn, s_dn = _make_shared_weights(tp, device, True, seed=8401)
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    # 1. Poisoned tail rows (non-multiple of 8: T=5, T=40 -> tail padded to 48/64 inside MMA)
    for T in (5, 37, 40):
        buf = torch.full((T + 8, H), float("nan"), dtype=torch.bfloat16, device=device)
        torch.manual_seed(8410 + T)
        buf[:T] = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25)
        x = buf[:T]
        tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
        sl = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, False, False)
        h = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
        out = ns.moe_shared_mlp_down_combine_slots(h, w_dn, s_dn, sl, ti, None, False, False)
        assert torch.isfinite(out).all(), f"NaN/Inf leaked into valid rows for T={T}"

    # 2. 55-replay CUDA Graph determinism for both Schedule C2 (T=40) and Schedule C1 (T=64)
    sh_stream = torch.cuda.Stream(device=device)
    ev1, ev2 = torch.cuda.Event(), torch.cuda.Event()
    for T, wait_before in ((40, True), (64, False)):
        torch.manual_seed(8450 + T)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        out_buf = torch.empty_like(x)

        def step() -> None:
            ms = torch.cuda.current_stream(device)
            ev1.record(ms)
            with torch.cuda.stream(sh_stream):
                sh_stream.wait_event(ev1)
                h_t = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
                ev2.record(sh_stream)
            tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
            if wait_before:
                ms.wait_event(ev2)
                h_t.record_stream(ms)
            sl = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, False, False)
            if not wait_before:
                ms.wait_event(ev2)
                h_t.record_stream(ms)
            ns.moe_shared_mlp_down_combine_slots(h_t, w_dn, s_dn, sl, ti, out_buf, False, wait_before)

        step()
        torch.cuda.synchronize()
        ref = out_buf.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()
        for r in range(55):
            out_buf.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_buf, ref), f"CG nondeterminism T={T} wait_before={wait_before} replay={r}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("use_e8m0", [True, False])
def test_tma_evict_shared_mlp_fp32_parity(tp: int, use_e8m0: bool) -> None:
    """Verify TMA L2::evict_first SMEM-MMA & QGMMA Shared MLP against FP32 reference across T=1..320."""
    device = torch.device("cuda")
    H = 5120
    w_gu, s_gu, w_dn, s_dn = _make_shared_weights(tp, device, use_e8m0, seed=8500 + tp * 10 + int(use_e8m0))
    for T in (1, 2, 5, 8, 16, 32, 40, 64, 128, 160, 320):
        torch.manual_seed(8550 + T)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        ref = _ref_shared_mlp_fp32(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        out = ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        cos = F.cosine_similarity(ref.flatten(), out.float().flatten(), dim=0).item()
        min_cos = 0.997 if (T >= 33 and (tp == 4 or T >= 65)) else 0.9998
        assert cos >= min_cos, f"Shared MLP TP{tp} e8m0={use_e8m0} T={T} cos={cos:.6f} < {min_cos}"


@pytest.mark.parametrize("E,K,t_list", [
    (384, 6, (1, 2, 5, 8, 16, 32, 40, 64)),
    (128, 3, (1, 2, 5, 8, 16, 32)),
])
@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("with_bias", [True, False])
def test_router_bit_exact_all_regimes(
    E: int, K: int, t_list: tuple[int, ...], scoring_func: str, with_bias: bool
) -> None:
    """Verify bit-exact parity of register-only warp_topk_tree, Draft SplitK (T=2..8),
    Main FusedPrep (T=33..64), and T=1 single-pass prep across all scoring functions."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    max_t = max(t_list)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)
    torch.manual_seed(8600 + E + len(scoring_func))
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous() if with_bias else None

    for T in t_list:
        buf = torch.full((T + 4, H), float("nan"), dtype=torch.bfloat16, device=device)
        torch.manual_seed(8650 + T)
        buf[:T] = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.3
        x = buf[:T]

        tw_ref, ti_ref = ops.moe_router_topk(
            x, gate_w, bias, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func=scoring_func
        )
        tw_new, ti_new = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, scoring_func, scratch
        )
        assert torch.isfinite(tw_new).all(), f"NaN in router weights E={E} T={T}"
        assert torch.equal(ti_new, ti_ref), f"topk_ids mismatch E={E} T={T} sf={scoring_func} bias={with_bias}"
        assert torch.equal(tw_new, tw_ref), f"topk_weights mismatch E={E} T={T} sf={scoring_func} bias={with_bias}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_decode3_v0_ck3_and_hierarchical_fused_combine(tp: int, E: int, K: int) -> None:
    """Verify decode3_lat Phase-2 v0 + TP8 kCkCap=3 + CTA-hierarchical partial-spin FusedCombine
    bit-exactness and 55-replay CUDA Graph determinism across T=1..640."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    t_list = (1, 5, 8, 16, 40, 64, 128, 320, 640)
    max_t = max(t_list)

    ops.moe_fp4_prepare(tp, max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=8700 + tp * 10 + E)
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = (torch.randn(E, dtype=torch.float32, device=device) * 0.05).contiguous()

    for T in t_list:
        torch.manual_seed(8750 + T)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        shared = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2).contiguous()

        tw_ref, ti_ref = ops.moe_router_topk(x, gate_w, bias, top_k=K)
        slots_ref = ops.moe_fp4_routed(
            x, tw_ref, ti_ref, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        )
        out_ref_bf16 = ops.moe_combine_slots(slots_ref, ti_ref, shared, out_fp32=False)
        out_ref_nosh = ops.moe_combine_slots(slots_ref, ti_ref, None, out_fp32=False)

        tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
        out_fc = ns.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, shared, None, True, False
        )
        out_fc_nosh = ns.moe_fp4_routed_prepped(
            x, tw, ti, b1_w13, b1_w2, tp, E, scratch, None, None, True, False
        )
        hight_min_t = (80 if tp == 4 else 192) if E == 384 else (240 if tp == 4 else 256)
        if T < hight_min_t:
            assert torch.equal(out_fc, out_ref_bf16), f"FusedCombine mismatch TP{tp} E={E} T={T}"
            assert torch.equal(out_fc_nosh, out_ref_nosh), f"FusedCombine(no shared) mismatch TP{tp} E={E} T={T}"
        else:
            for tag, got_t, ref_t in (("shared", out_fc, out_ref_bf16), ("no_shared", out_fc_nosh, out_ref_nosh)):
                g32, r32 = got_t.float(), ref_t.float()
                cos = torch.nn.functional.cosine_similarity(g32.flatten(), r32.flatten(), dim=0).item()
                rel = (g32 - r32).norm().item() / max(r32.norm().item(), 1e-6)
                assert cos >= 0.99995 and rel <= 0.005, (
                    f"High-T FusedCombine({tag}) mismatch TP{tp} E={E} T={T}: cos={cos:.6f} rel={rel:.6f}"
                )

    # 55-replay CUDA Graph determinism on T=5 (decode3_lat) and T=40 (decode3)
    for T in (5, 40):
        torch.manual_seed(8800 + T)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        shared = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.2).contiguous()
        out_buf = torch.empty_like(x)

        def step() -> None:
            tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
            ns.moe_fp4_routed_prepped(
                x, tw, ti, b1_w13, b1_w2, tp, E, scratch, shared, out_buf, True, False
            )

        step()
        torch.cuda.synchronize()
        ref = out_buf.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()
        for r in range(55):
            out_buf.zero_()
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out_buf, ref), f"decode3 CG nondeterminism TP{tp} E={E} T={T} replay={r}"
