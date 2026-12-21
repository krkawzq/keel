# SPDX-License-Identifier: Apache-2.0
"""Router parity, shared experts and decode dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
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


def _ref_router_fp32(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    scoring_func: str,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = x.float() @ gate_w.float().t()
    if scoring_func == "sqrtsoftplus":
        scores = F.softplus(logits, beta=1.0, threshold=20.0).sqrt()
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif scoring_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    else:
        raise ValueError(scoring_func)
    sel_scores = scores + bias.float().unsqueeze(0) if bias is not None else scores
    _, topk_ids = torch.topk(sel_scores, k=top_k, dim=-1, largest=True, sorted=True)
    topk_w = torch.gather(scores, dim=-1, index=topk_ids)
    if renormalize:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * routed_scaling_factor
    return topk_w, topk_ids.to(torch.int32)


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


def _make_skewed_bias(E: int, device: torch.device, seed: int, strength: float = 0.45) -> torch.Tensor:
    torch.manual_seed(seed)
    ranks = torch.arange(1, E + 1, device=device, dtype=torch.float32)
    perm = torch.randperm(E, device=device)
    vals = strength * (1.0 / torch.pow(ranks, 0.35))
    bias = torch.empty(E, device=device, dtype=torch.float32)
    bias[perm] = vals
    return bias.contiguous()


class _HarnessSharedMLP(nn.Module):
    def __init__(self, tp: int, device: torch.device, seed: int):
        super().__init__()
        self.w_gu, self.s_gu, self.w_dn, self.s_dn = _make_shared_weights(tp, device, True, seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.moe_shared_mlp_small_t(
            x, self.w_gu, self.s_gu, self.w_dn, self.s_dn, swiglu_limit=10.0
        )


def _make_harness_moe(
    *,
    tp: int,
    E: int,
    K: int,
    device: torch.device,
    with_shared: bool = True,
    with_decode3: bool = True,
    seed: int = 9100,
) -> KeelDeepSeekV41MoE:
    """Construct a standalone single-GPU KeelDeepSeekV41MoE without TP process group init."""
    mod = object.__new__(KeelDeepSeekV41MoE)
    nn.Module.__init__(mod)
    H = 5120
    torch.manual_seed(seed)
    mod.cfg = SimpleNamespace(
        hidden_size=H,
        moe_intermediate_size=2304,
        n_shared_experts=1 if with_shared else 0,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
    )
    mod.layer_id = 0
    mod.prefix = "test.moe"
    mod._workspace = None
    mod.reduce_results = False
    mod.n_routed_experts = E
    mod.n_activated_experts = K
    mod.tp_size = tp
    mod.is_draft = E == 128
    mod.moe_expert_backend = "native_fp4" if with_decode3 else "humming"
    mod.shared_stream = torch.cuda.Stream(device=device)
    mod._ev_start = torch.cuda.Event()
    mod._ev_done = torch.cuda.Event()

    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = _make_skewed_bias(E, device, seed + 1)
    mod.gate = SimpleNamespace(weight=gate_w, e_score_correction_bias=bias)
    mod.shared_experts = _HarnessSharedMLP(tp, device, seed + 2) if with_shared else None

    if with_decode3:
        ops.moe_fp4_prepare(tp, 64, alloc_scratch=True)
        mod._b1_w13, mod._b1_w2 = _make_b1_pack(E, tp, device, seed + 3)
    else:
        mod._b1_w13 = None
        mod._b1_w2 = None
    return mod


@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("with_bias", [True, False])
def test_router_and_prep_bitexact_and_ref_parity(
    E: int, K: int, scoring_func: str, with_bias: bool
) -> None:
    """Verify zero-spill fullk / 64-CTA Draft / bank-padded splitk across T=1..640."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    t_list = (1, 2, 3, 5, 8, 9, 16, 17, 32, 40, 64, 128, 320, 640)
    max_t = max(t_list)

    ops.moe_fp4_prepare(4, max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)

    torch.manual_seed(6100 + E + (100 if with_bias else 0))
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.04).contiguous()
    bias = _make_skewed_bias(E, device, 6200 + E) if with_bias else None

    for T in t_list:
        torch.manual_seed(6300 + T + E)
        # Poison tail rows after T to catch any OOB reads in padded MMA tiles.
        x_pad = torch.full((T + 8, H), float("nan"), dtype=torch.bfloat16, device=device)
        x_pad[:T] = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.35).contiguous()
        x = x_pad[:T]

        tw_sep, ti_sep = ops.moe_router_topk(
            x,
            gate_w,
            bias,
            top_k=K,
            renormalize=True,
            routed_scaling_factor=1.5,
            scoring_func=scoring_func,
        )
        tw_fused, ti_fused = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, scoring_func, scratch
        )

        # 100% bit-exact parity between standalone router and fused router+prep!
        assert torch.equal(ti_fused, ti_sep), f"ti mismatch E={E} {scoring_func} bias={with_bias} T={T}"
        assert torch.equal(tw_fused, tw_sep), f"tw mismatch E={E} {scoring_func} bias={with_bias} T={T}"
        assert torch.isfinite(tw_fused).all()
        assert (ti_fused >= 0).all() and (ti_fused < E).all()

        # Verify against FP32 reference on representative T values (exact top-k weights).
        if T in (1, 2, 5, 8, 16, 17, 32, 64, 320):
            tw_ref, ti_ref = _ref_router_fp32(
                x, gate_w, bias, top_k=K, scoring_func=scoring_func, renormalize=True, routed_scaling_factor=1.5
            )
            # Every chosen expert weight should closely match FP32 reference.
            matches = (ti_fused == ti_ref).float().mean().item()
            assert matches >= 0.96, f"top-k id agreement {matches:.4f} too low at E={E} T={T} {scoring_func}"
            w_diff = (tw_fused - tw_ref).abs().max().item()
            if matches == 1.0:
                assert w_diff < 5e-3, f"weight max diff {w_diff} at E={E} T={T} {scoring_func}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("use_e8m0", [True, False])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_shared_mlp_ch4_and_prefetch_accuracy(
    tp: int, use_e8m0: bool, out_fp32: bool
) -> None:
    """Verify Zero-Split-K TP8 ch4 and TP4 x-prefetch SharedMLP vs FP32 reference across T=1..640."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    w_gu, s_gu, w_dn, s_dn = _make_shared_weights(tp, device, use_e8m0, seed=6400 + tp * 10 + int(use_e8m0))

    for T in (1, 2, 3, 5, 8, 9, 16, 32, 40, 64, 128, 320, 640):
        torch.manual_seed(6500 + T + tp)
        x_pad = torch.full((T + 8, H), float("nan"), dtype=torch.bfloat16, device=device)
        x_pad[:T] = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        x = x_pad[:T]

        out = ops.moe_shared_mlp_small_t(
            x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0, out_fp32=out_fp32
        )
        assert out.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
        assert out.shape == (T, H)
        assert torch.isfinite(out).all(), f"NaN/Inf in SharedMLP tp={tp} T={T}"

        ref = _ref_shared_mlp_fp32(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)
        cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        min_cos = 0.9985 if T <= 32 else 0.997
        assert cos > min_cos, f"SharedMLP cosine={cos:.6f} < {min_cos} at tp={tp} T={T} e8m0={use_e8m0}"

        # Also check split gate_up path (ch4 on TP8 T<=16, ch8 on TP4)
        if T <= 16 and not out_fp32:
            h_split = ns.moe_shared_mlp_gate_up(x, w_gu, s_gu, 10.0)
            assert torch.isfinite(h_split).all()
            wf_dn = _dequant_fp8_block32(w_dn, s_dn)
            out_split_ref = h_split.float() @ wf_dn.t()
            cos_s = F.cosine_similarity(out_split_ref.flatten(), ref.flatten(), dim=0).item()
            assert cos_s > 0.9985, f"gate_up split cosine={cos_s:.6f} at tp={tp} T={T}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("skewed", [True, False])
def test_decode3_lat_lean_routing_v0_and_pdl_coherence(
    tp: int, E: int, K: int, skewed: bool
) -> None:
    """Verify Lean Routing + parallel active load + fixed v0 + PDL coherence."""
    device = torch.device("cuda")
    ns = torch.ops.keel_deepseek_v41
    H = 5120
    t_list = (1, 2, 3, 5, 8, 16, 32, 40, 64, 128, 320, 640)
    max_t = max(t_list)

    ops.moe_fp4_prepare(tp, max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = _make_b1_pack(E, tp, device, seed=6600 + tp * 10 + E)
    gate_w = (torch.randn(E, H, dtype=torch.bfloat16, device=device) * 0.02).contiguous()
    bias = _make_skewed_bias(E, device, 6700 + E) if skewed else torch.zeros(E, dtype=torch.float32, device=device)

    for T in t_list:
        torch.manual_seed(6800 + T + tp + E)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
        sh_out = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.1).contiguous()

        # Unfused baseline: moe_router_topk + moe_fp4_routed + moe_combine_slots
        tw_ref, ti_ref = ops.moe_router_topk(
            x,
            gate_w,
            bias,
            top_k=K,
            renormalize=True,
            routed_scaling_factor=1.5,
            scoring_func="sqrtsoftplus",
        )
        slots_ref = ops.moe_fp4_routed(
            x, tw_ref, ti_ref, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
        ).clone()
        comb_ref = ops.moe_combine_slots(slots_ref, ti_ref, sh_out)

        # Fused PDL chain: router_prep -> routed_prepped -> combine_slots
        tw_f, ti_f = ns.moe_fp4_router_prep(
            x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch
        )
        slots_f = ns.moe_fp4_routed_prepped(
            x, tw_f, ti_f, b1_w13, b1_w2, tp, E, scratch, None, None, False, False
        )
        comb_f = ops.moe_combine_slots(slots_f, ti_f, sh_out)

        assert torch.equal(slots_f, slots_ref), f"slots mismatch tp={tp} E={E} skew={skewed} T={T}"
        assert torch.equal(comb_f, comb_ref), f"comb mismatch tp={tp} E={E} skew={skewed} T={T}"

        # Also verify FusedCombine mode on decode3_lat (T <= 8)
        if T <= 8:
            comb_in = torch.empty_like(x)
            ns.moe_fp4_routed_prepped(
                x, tw_f, ti_f, b1_w13, b1_w2, tp, E, scratch, sh_out, comb_in, True, False
            )
            assert torch.equal(comb_in, comb_ref), f"FusedCombine mismatch tp={tp} E={E} skew={skewed} T={T}"


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("with_shared", [True, False])
def test_forward_uncombined_contract_and_parity(
    tp: int, E: int, K: int, with_shared: bool
) -> None:
    """Verify KeelDeepSeekV41MoE.forward_uncombined exact parity with forward() and None fallbacks."""
    device = torch.device("cuda")
    H = 5120
    moe = _make_harness_moe(tp=tp, E=E, K=K, device=device, with_shared=with_shared, seed=7100 + tp * 10 + E)

    for T in (1, 2, 5, 8, 16, 32, 64):
        torch.manual_seed(7200 + T + tp)
        x = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()

        ref = moe.forward(x, reduce_results=False)
        res = moe.forward_uncombined(x)
        assert res is not None, f"forward_uncombined unexpectedly returned None at T={T}"
        slots_fp32, topk_ids, shared_out = res

        assert slots_fp32.dtype == torch.float32
        assert slots_fp32.shape == (T * K, H)
        assert topk_ids.dtype == torch.int32
        assert topk_ids.shape == (T, K)
        if with_shared:
            assert shared_out is not None
            assert shared_out.dtype == torch.bfloat16
            assert shared_out.shape == (T, H)
            assert torch.isfinite(shared_out).all()
        else:
            assert shared_out is None

        combined = ops.moe_combine_slots(slots_fp32, topk_ids, shared_out)
        assert torch.equal(combined, ref), f"forward_uncombined != forward at tp={tp} E={E} shared={with_shared} T={T}"

    # Fallback 1: num_tokens == 0 -> None
    empty_x = torch.empty((0, H), dtype=torch.bfloat16, device=device)
    assert moe.forward_uncombined(empty_x) is None

    # Fallback 2: num_tokens > chunk_rows -> None
    _, chunk_rows = moe._resolve_fp4_scratch_and_chunk_rows(1)
    too_big_x = torch.empty((chunk_rows + 1, H), dtype=torch.bfloat16, device=device)
    assert moe.forward_uncombined(too_big_x) is None

    # Fallback 3: is_decode3 == False -> None
    moe_no_d3 = _make_harness_moe(tp=tp, E=E, K=K, device=device, with_shared=with_shared, with_decode3=False, seed=7300)
    x5 = torch.randn(5, H, dtype=torch.bfloat16, device=device)
    assert moe_no_d3.forward_uncombined(x5) is None


@pytest.mark.slow
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 8, 16])
def test_cuda_graph_50_replay_determinism(tp: int, T: int) -> None:
    """Verify 50-replay CUDA Graph determinism of forward_uncombined + moe_combine_slots."""
    device = torch.device("cuda")
    H, E, K = 5120, 384, 6
    moe = _make_harness_moe(tp=tp, E=E, K=K, device=device, with_shared=True, seed=7500 + tp * 10 + T)

    torch.manual_seed(7600 + T + tp)
    x_static = (torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25).contiguous()
    out_static = torch.empty_like(x_static)

    # Eager reference
    eager_ref = moe.forward(x_static, reduce_results=False).clone()

    # Warmup before capture
    for _ in range(3):
        res = moe.forward_uncombined(x_static)
        assert res is not None
        ops.moe_combine_slots(res[0], res[1], res[2], out=out_static)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = moe.forward_uncombined(x_static)
        assert res is not None
        ops.moe_combine_slots(res[0], res[1], res[2], out=out_static)
    torch.cuda.synchronize()

    first_replay = None
    for i in range(50):
        out_static.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        if first_replay is None:
            first_replay = out_static.clone()
            assert torch.equal(first_replay, eager_ref), f"Graph replay 0 != eager at tp={tp} T={T}"
        else:
            assert torch.equal(out_static, first_replay), f"Graph replay {i} non-deterministic at tp={tp} T={T}"
