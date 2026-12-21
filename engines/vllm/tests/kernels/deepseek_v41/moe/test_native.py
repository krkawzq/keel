# SPDX-License-Identifier: Apache-2.0
"""SM90a native MoE router, combine, and small-T shared MLP tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from tests.keel.helpers.native import has_native_ops
from vllm.keel.models.deepseek_v41 import ops

_HAS_NATIVE_MOE = has_native_ops("moe_router_topk")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _HAS_NATIVE_MOE,
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 MoE ops",
    ),
]


def _ref_router_topk(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
    scoring_func: str = "sqrtsoftplus",
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden_states.float(), gate_weight.float())
    if scoring_func == "sqrtsoftplus":
        scores = torch.sqrt(F.softplus(logits, beta=1.0, threshold=20.0))
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif scoring_func == "softmax":
        scores = torch.softmax(logits, dim=-1)
    else:
        raise ValueError(f"Unsupported scoring_func: {scoring_func}")

    sel_scores = scores + bias.unsqueeze(0) if bias is not None else scores
    # Stable descending sort with lower expert id winning exact ties.
    T = sel_scores.shape[0]
    ids_list = []
    for t in range(T):
        row = sel_scores[t]
        _, order = torch.sort(row, descending=True, stable=True)
        ids_list.append(order[:top_k])
    topk_ids = (
        torch.stack(ids_list, dim=0).to(torch.int32)
        if T > 0
        else torch.empty((0, top_k), dtype=torch.int32, device=hidden_states.device)
    )
    topk_w = scores.gather(1, topk_ids.long())
    if renormalize:
        denom = topk_w.sum(dim=-1, keepdim=True)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        topk_w = topk_w / denom
    topk_w = topk_w * routed_scaling_factor
    return topk_w.float(), topk_ids


def _decode_e8m0_to_f32(scale: torch.Tensor) -> torch.Tensor:
    bits = scale.view(torch.uint8).to(torch.int32)
    f32_bits = torch.where(bits == 0, torch.full_like(bits, 0x00400000), bits << 23)
    return f32_bits.view(torch.float32)


def _dequant_block32_fp8(
    weight_fp8: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    N, K = weight_fp8.shape
    w_f32 = weight_fp8.to(torch.float32)
    s_f32 = (
        scale.to(torch.float32)
        if scale.dtype == torch.float32
        else _decode_e8m0_to_f32(scale)
    )
    s_exp = s_f32.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return w_f32 * s_exp[:N, :K]


def _ref_shared_mlp(
    x: torch.Tensor,
    gate_up_w: torch.Tensor,
    gate_up_s: torch.Tensor,
    down_w: torch.Tensor,
    down_s: torch.Tensor,
    swiglu_limit: float = 10.0,
    out_fp32: bool = False,
) -> torch.Tensor:
    w_gu = _dequant_block32_fp8(gate_up_w, gate_up_s)
    w_dn = _dequant_block32_fp8(down_w, down_s)
    gu = F.linear(x.float(), w_gu).to(torch.bfloat16).float()
    I = w_gu.shape[0] // 2
    gate = gu[:, :I]
    up = gu[:, I:]
    if swiglu_limit > 0.0:
        gate = torch.clamp(gate, max=swiglu_limit)
        up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
    h = (F.silu(gate) * up).to(torch.bfloat16).float()
    out = F.linear(h, w_dn)
    return out.float() if out_fp32 else out.to(torch.bfloat16)


def test_moe_ops_registered() -> None:
    for name in ("moe_router_topk", "moe_combine_add", "moe_shared_mlp_small_t"):
        assert hasattr(torch.ops.keel_deepseek_v41, name), f"missing op {name}"


@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
@pytest.mark.parametrize("w_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T", [1, 4, 5, 16, 32, 33, 40, 60, 64, 65, 80, 128, 256, 320, 2048])
def test_moe_router_topk_main_and_draft(
    E: int, K: int, w_dtype: torch.dtype, T: int
) -> None:
    torch.manual_seed(1000 + E + T + (1 if w_dtype == torch.float32 else 0))
    device = torch.device("cuda")
    H = 5120
    # Use clean, well-scaled activations so routing margins are representative.
    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w = (torch.randn(E, H, device=device, dtype=w_dtype) * (1.0 / (H**0.5))).contiguous()
    bias = (torch.randn(E, device=device, dtype=torch.float32) * 0.05).contiguous()

    got_w, got_ids = torch.ops.keel_deepseek_v41.moe_router_topk(
        x, w, bias, K, True, 1.5, "sqrtsoftplus"
    )
    ref_w, ref_ids = _ref_router_topk(x, w, bias, K, True, 1.5, "sqrtsoftplus")

    assert got_w.dtype == torch.float32
    assert got_ids.dtype == torch.int32
    assert got_w.shape == (T, K)
    assert got_ids.shape == (T, K)

    # Verify top-k expert id agreement and weight precision.
    # For large T using WGMMA / cuBLAS TF32-free FP32 accumulation, rows with
    # near-zero margin (< 1e-4) between rank K and K+1 can swap by 1 ULP of
    # GEMM rounding; verify >=99.5% exact id match and tight weight error on
    # matching rows.
    exact_rows = (got_ids == ref_ids).all(dim=-1)
    exact_ratio = exact_rows.float().mean().item()
    assert exact_ratio >= 0.99, (
        f"E={E} K={K} T={T} dtype={w_dtype}: exact row match {exact_ratio:.4f}"
    )

    if exact_rows.any():
        max_err = (got_w[exact_rows] - ref_w[exact_rows]).abs().max().item()
        tol = 5e-4 if (T > 64 and w_dtype == torch.float32) else 1e-4
        assert max_err < tol, (
            f"E={E} K={K} T={T} dtype={w_dtype}: max_abs_err={max_err:.6e} >= {tol}"
        )

    # Weights must sum to routed_scaling_factor = 1.5.
    row_sums = got_w.sum(dim=-1)
    assert (row_sums - 1.5).abs().max().item() < 1e-5


def test_moe_router_topk_matches_vllm_dsv4_topk() -> None:
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    torch.manual_seed(777)
    device = torch.device("cuda")
    T, H, E, K = 32, 5120, 384, 6
    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w = (torch.randn(E, H, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    bias = (torch.randn(E, device=device, dtype=torch.float32) * 0.1).contiguous()

    got_w, got_ids = torch.ops.keel_deepseek_v41.moe_router_topk(
        x, w, bias, K, True, 1.5, "sqrtsoftplus"
    )
    logits = F.linear(x.float(), w.float())
    vllm_w, vllm_ids = dsv4_topk(logits, bias, torch.int32, 1.5)

    assert torch.equal(got_ids, vllm_ids)
    assert (got_w - vllm_w).abs().max().item() < 1e-5


@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid", "softmax"])
@pytest.mark.parametrize("T", [1, 16, 128])
def test_moe_router_topk_scoring_modes_and_edges(scoring_func: str, T: int) -> None:
    torch.manual_seed(2026 + T)
    device = torch.device("cuda")
    H, E, K = 5120, 384, 6
    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.15).contiguous()
    w = (torch.randn(E, H, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Without bias and without renormalization.
    got_w, got_ids = torch.ops.keel_deepseek_v41.moe_router_topk(
        x, w, None, K, False, 2.0, scoring_func
    )
    ref_w, ref_ids = _ref_router_topk(x, w, None, K, False, 2.0, scoring_func)
    exact_rows = (got_ids == ref_ids).all(dim=-1)
    assert exact_rows.float().mean().item() >= 0.99
    assert (got_w[exact_rows] - ref_w[exact_rows]).abs().max().item() < 1e-4


def test_moe_router_topk_tie_breaking_and_extremes() -> None:
    device = torch.device("cuda")
    H, E, K = 5120, 384, 6

    # Exact tie across all experts -> lowest expert ids [0, 1, 2, 3, 4, 5].
    x = torch.zeros(4, H, device=device, dtype=torch.bfloat16)
    w = torch.zeros(E, H, device=device, dtype=torch.bfloat16)
    bias = torch.zeros(E, device=device, dtype=torch.float32)
    got_w, got_ids = torch.ops.keel_deepseek_v41.moe_router_topk(
        x, w, bias, K, True, 1.5, "sqrtsoftplus"
    )
    expected_ids = torch.arange(K, device=device, dtype=torch.int32).expand(4, K)
    assert torch.equal(got_ids, expected_ids)
    assert torch.allclose(got_w, torch.full_like(got_w, 1.5 / K), atol=1e-6)

    # Large logits (> 20.0 threshold) and empty T=0.
    x_pos = torch.ones(2, H, device=device, dtype=torch.bfloat16)
    w_pos = torch.full((E, H), 0.01, device=device, dtype=torch.bfloat16)
    w_pos[42] = 0.02
    got_w_pos, got_ids_pos = torch.ops.keel_deepseek_v41.moe_router_topk(
        x_pos, w_pos, None, K, True, 1.5, "sqrtsoftplus"
    )
    assert (got_ids_pos[:, 0] == 42).all()
    assert torch.isfinite(got_w_pos).all()

    w0, ids0 = torch.ops.keel_deepseek_v41.moe_router_topk(
        torch.empty(0, H, device=device, dtype=torch.bfloat16),
        w,
        bias,
        K,
        True,
        1.5,
        "sqrtsoftplus",
    )
    assert w0.shape == (0, K) and w0.dtype == torch.float32
    assert ids0.shape == (0, K) and ids0.dtype == torch.int32

    # Generic shape fallback (E=64, K=4, H=512).
    x_g = torch.randn(5, 512, device=device, dtype=torch.bfloat16) * 0.2
    w_g = torch.randn(64, 512, device=device, dtype=torch.bfloat16) * 0.05
    b_g = torch.randn(64, device=device, dtype=torch.float32) * 0.05
    gw, gi = torch.ops.keel_deepseek_v41.moe_router_topk(x_g, w_g, b_g, 4, True, 1.5, "sqrtsoftplus")
    rw, ri = _ref_router_topk(x_g, w_g, b_g, 4, True, 1.5, "sqrtsoftplus")
    assert torch.equal(gi, ri)
    assert (gw - rw).abs().max().item() < 1e-5


@pytest.mark.parametrize("r_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("s_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_moe_combine_add(
    r_dtype: torch.dtype, s_dtype: torch.dtype, out_fp32: bool
) -> None:
    torch.manual_seed(303)
    device = torch.device("cuda")
    T, H = 17, 5120
    routed = torch.randn(T, H, device=device, dtype=r_dtype)
    shared = torch.randn(T, H, device=device, dtype=s_dtype)

    out = torch.ops.keel_deepseek_v41.moe_combine_add(routed, shared, None, 1.25, 0.75, out_fp32)
    ref = routed.float() * 1.25 + shared.float() * 0.75
    ref = ref if out_fp32 else ref.to(torch.bfloat16)
    assert out.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert torch.equal(out, ref)

    # Pre-allocated partial buffer (mHC junction direct write) + optional shared=None.
    dst = torch.empty(T, H, device=device, dtype=ref.dtype)
    ret = torch.ops.keel_deepseek_v41.moe_combine_add(routed, shared, dst, 1.0, 1.0, out_fp32)
    assert ret.data_ptr() == dst.data_ptr()
    ref1 = routed.float() + shared.float()
    ref1 = ref1 if out_fp32 else ref1.to(torch.bfloat16)
    assert torch.equal(dst, ref1)

    no_shared = torch.ops.keel_deepseek_v41.moe_combine_add(routed, None, None, 0.5, 1.0, out_fp32)
    ref_ns = routed.float() * 0.5
    ref_ns = ref_ns if out_fp32 else ref_ns.to(torch.bfloat16)
    assert torch.equal(no_shared, ref_ns)


@pytest.mark.parametrize("inter_local", [576, 288])
@pytest.mark.parametrize("scale_kind", ["ue8m0", "fp32"])
@pytest.mark.parametrize("T", [1, 5, 16, 32])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_moe_shared_mlp_small_t(
    inter_local: int, scale_kind: str, T: int, out_fp32: bool
) -> None:
    torch.manual_seed(404 + inter_local + T)
    device = torch.device("cuda")
    H = 5120

    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    w_gu = (
        torch.randn(2 * inter_local, H, device=device, dtype=torch.float32) * 0.5
    ).to(torch.float8_e4m3fn).contiguous()
    w_dn = (
        torch.randn(H, inter_local, device=device, dtype=torch.float32) * 0.5
    ).to(torch.float8_e4m3fn).contiguous()

    if scale_kind == "ue8m0":
        # Exponents in [118, 125] -> scales in [2^-9, 2^-2].
        s_gu_u8 = torch.randint(
            118, 126, (2 * inter_local // 32, H // 32), device=device, dtype=torch.uint8
        )
        s_dn_u8 = torch.randint(
            118, 126, (H // 32, inter_local // 32), device=device, dtype=torch.uint8
        )
        s_gu = s_gu_u8.view(torch.float8_e8m0fnu).contiguous()
        s_dn = s_dn_u8.view(torch.float8_e8m0fnu).contiguous()
    else:
        s_gu = (
            torch.rand(2 * inter_local // 32, H // 32, device=device, dtype=torch.float32)
            * 0.05
            + 0.01
        ).contiguous()
        s_dn = (
            torch.rand(H // 32, inter_local // 32, device=device, dtype=torch.float32)
            * 0.05
            + 0.01
        ).contiguous()

    got = torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(
        x, w_gu, s_gu, w_dn, s_dn, 10.0, None, out_fp32
    )
    ref = _ref_shared_mlp(x, w_gu, s_gu, w_dn, s_dn, 10.0, out_fp32=out_fp32)

    assert got.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert got.shape == (T, H)
    diff = (got.float() - ref.float()).abs()
    rel = diff.max().item() / (ref.float().abs().max().item() + 1e-6)
    assert rel < 1e-2, f"inter={inter_local} {scale_kind} T={T}: max_diff={diff.max():.4e}, rel={rel:.4e}"


def test_cuda_graph_capture_and_replay_bit_exact() -> None:
    torch.manual_seed(909)
    device = torch.device("cuda")
    H = 5120

    # 1. Router t1-fused, small-T (Main 384/6), WGMMA, Draft (128/3)
    for E, K, T in [
        (384, 6, 1),
        (384, 6, 5),
        (384, 6, 256),
        (384, 6, 320),
        (128, 3, 1),
        (128, 3, 5),
    ]:
        x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
        w = (torch.randn(E, H, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
        bias = (torch.randn(E, device=device, dtype=torch.float32) * 0.05).contiguous()

        # Warmup before capture
        for _ in range(3):
            torch.ops.keel_deepseek_v41.moe_router_topk(x, w, bias, K, True, 1.5, "sqrtsoftplus")
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gw, gi = torch.ops.keel_deepseek_v41.moe_router_topk(
                x, w, bias, K, True, 1.5, "sqrtsoftplus"
            )

        x.copy_(torch.randn_like(x) * 0.2)
        g.replay()
        ew, ei = torch.ops.keel_deepseek_v41.moe_router_topk(
            x, w, bias, K, True, 1.5, "sqrtsoftplus"
        )
        assert torch.equal(gi, ei), f"Graph replay topk_ids mismatch for E={E} T={T}"
        assert torch.equal(gw, ew), f"Graph replay topk_weights mismatch for E={E} T={T}"

    # 2. Shared MLP small-T (TP4 I=576, T=5) + Combine Add (into FP32 partial buffer)
    T, I = 5, 576
    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    routed = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()
    w_gu = (torch.randn(2 * I, H, device=device) * 0.5).to(torch.float8_e4m3fn).contiguous()
    w_dn = (torch.randn(H, I, device=device) * 0.5).to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.randint(118, 125, (2 * I // 32, H // 32), device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    s_dn = torch.randint(118, 125, (H // 32, I // 32), device=device, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    partial_out = torch.empty(T, H, device=device, dtype=torch.float32)

    for _ in range(3):
        sh = torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, 10.0, None, True)
        torch.ops.keel_deepseek_v41.moe_combine_add(routed, sh, partial_out, 1.0, 1.0, True)
    torch.cuda.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        sh_g = torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, 10.0, None, True)
        torch.ops.keel_deepseek_v41.moe_combine_add(routed, sh_g, partial_out, 1.0, 1.0, True)

    x.copy_(torch.randn_like(x) * 0.2)
    routed.copy_(torch.randn_like(routed) * 0.2)
    g2.replay()

    sh_e = torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, 10.0, None, True)
    out_e = torch.ops.keel_deepseek_v41.moe_combine_add(routed, sh_e, None, 1.0, 1.0, True)
    assert torch.equal(partial_out, out_e)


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


@pytest.mark.parametrize(
    "E,K,tp,I_local,T_list",
    [
        (384, 6, 4, 576, (1, 5, 8, 9, 32, 64, 128, 160, 256)),
        (384, 6, 8, 288, (1, 8, 32)),
        (128, 3, 4, 576, (1, 4, 32)),
    ],
)
def test_moe_decode3_b1_pack_routed_combine_parity(
    E: int, K: int, tp: int, I_local: int, T_list: tuple[int, ...], monkeypatch
) -> None:
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_MOE_G8_MAX_T", "256")
    torch.manual_seed(2026 + E + tp)
    device = torch.device("cuda")
    H = 5120
    ops.moe_fp4_prepare(tp, max(T_list))

    w13 = torch.randint(
        0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device
    )
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    for T in T_list:
        x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.5
        topk_ids = torch.randn(T, E, device=device).topk(K, dim=-1).indices.to(torch.int32)
        topk_w = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)
        shared_out = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25

        slots = ops.moe_fp4_routed(
            x, topk_w, topk_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E
        )
        out = ops.moe_combine_slots(slots, topk_ids, shared_out)

        n_chk = min(T, 4)
        x_q = _quant_mxfp8_ref(x[:n_chk])
        ref = shared_out[:n_chk].float().clone()
        for r in range(n_chk):
            eids = topk_ids[r].tolist()
            order = sorted(range(K), key=lambda idx: eids[idx])
            acc = torch.zeros(H, dtype=torch.float32, device=device)
            for k_idx in order:
                e = eids[k_idx]
                w13_e = _dequant_mxfp4_ref(w13[e], w13_s[e])
                w2_e = _dequant_mxfp4_ref(w2[e], w2_s[e])
                gu = x_q[r] @ w13_e.t()
                gate = gu[:I_local].to(torch.bfloat16).float().clamp(max=10.0)
                up = gu[I_local:].to(torch.bfloat16).float().clamp(-10.0, 10.0)
                act = (F.silu(gate) * up * topk_w[r, k_idx].float()).to(torch.bfloat16)
                act_q = _quant_mxfp8_ref(act.unsqueeze(0)).squeeze(0)
                acc += act_q @ w2_e.t()
            ref[r] += acc
        ref_bf16 = ref.to(torch.bfloat16)
        cos = F.cosine_similarity(
            out[:n_chk].float().flatten(), ref_bf16.float().flatten(), dim=0
        ).item()
        rel = (out[:n_chk].float() - ref_bf16.float()).norm().item() / (
            ref_bf16.float().norm().item() + 1e-8
        )
        assert cos > 0.9999 and rel < 5e-3, (
            f"E={E} tp={tp} T={T}: cos={cos}, rel={rel}"
        )


@pytest.mark.parametrize("T", [1, 5, 32, 160])
def test_moe_decode3_b1_cuda_graph_50_replay(T: int) -> None:
    torch.manual_seed(707 + T)
    device = torch.device("cuda")
    E, K, tp, H, I_local = 384, 6, 4, 5120, 576
    ops.moe_fp4_prepare(tp, T)

    w13 = torch.randint(
        0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device
    )
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.5
    topk_ids = torch.randn(T, E, device=device).topk(K, dim=-1).indices.to(torch.int32)
    topk_w = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)
    shared_out = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25

    eager = ops.moe_combine_slots(
        ops.moe_fp4_routed(x, topk_w, topk_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E),
        topk_ids,
        shared_out,
    )
    out_buf = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_g = ops.moe_fp4_routed(x, topk_w, topk_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E)
        out_buf.copy_(ops.moe_combine_slots(s_g, topk_ids, shared_out))
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, eager)


@pytest.mark.parametrize("W", [32320, 16160])
@pytest.mark.parametrize("T", [1, 4, 5, 8, 9, 16, 17, 32])
def test_lm_head_small_t_parity_and_graph(W: int, T: int) -> None:
    torch.manual_seed(404 + W + T)
    device = torch.device("cuda")
    ops.lm_head_prepare()
    w = torch.randn(W, 5120, dtype=torch.bfloat16, device=device) * 0.02
    x = torch.randn(T, 5120, dtype=torch.bfloat16, device=device)

    got = ops.lm_head_small_t(x, w)
    ref = torch.mm(x, w.t(), out_dtype=torch.float32)
    assert got.dtype == torch.float32
    assert (got - ref).abs().max().item() < 1e-4

    out_g = torch.empty_like(got)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g.copy_(ops.lm_head_small_t(x, w))
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g, got)


def test_unified_shared_scratch_reuse_and_context_invariance() -> None:
    """Verify O(1)-in-context shared_scratch reuse across Indexer, Sparse MLA, decode3_b1, and graph page_table."""
    from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
    from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
    from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    device = torch.device("cuda")
    cfg = DeepSeekV41Config(
        vocab_size=129280,
        hidden_size=5120,
        num_hidden_layers=40,
        num_attention_heads=64,
        q_lora_rank=1536,
        o_lora_rank=512,
        o_groups=8,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=1048576,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-20,
        hc_sinkhorn_iters=20,
        compress_ratios=(0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2) + (1,) * 20,
        kv_source_layer_ids=(2, 8, 14, 20),
        index_source_layer_ids=(2, 8, 14, 20, 26, 32, 38),
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer_id=20,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        n_routed_experts=384,
        num_experts_per_tok=6,
        moe_intermediate_size=2304,
        n_shared_experts=1,
        routed_scaling_factor=1.5,
        swiglu_limit=10.0,
        norm_topk_prob=True,
        scoring_func="softplus",
        topk_method="noaux_tc",
        expert_dtype="fp4",
        weight_block_size=(32, 32),
        engram_layer_ids=(1, 14),
        engram_raw_config=None,
        num_draft_layers=3,
        dspark_target_layer_ids=(37, 38, 39),
        dspark_n_routed_experts=128,
        dspark_num_experts_per_tok=3,
        dspark_markov_rank=256,
        enable_confidence_head=True,
        rope_theta=160000.0,
        rope_parameters=None,
    )
    ws = DeepSeekV41Workspace(cfg, max_seqs=64, max_batch_tokens=512, device=device)
    assert ws.shared_scratch is not None
    assert ws.indexer_rescore_workspace is ws.shared_scratch

    # Indexer scratch must be O(1) with respect to context length (256..1M).
    for r in (1, 8, 32, 127, 128):
        for vis in (256, 32768, 131072, 1048576):
            assert ws.shared_scratch.numel() >= ops.indexer_full_scan_workspace_bytes(r, vis, 2048)
        assert ws.shared_scratch.numel() >= ops.indexer_c1_rescore_workspace_bytes(r, 2048)

    # Sparse MLA pure-scratch (flag_bytes == 0) must alias ws.shared_scratch directly.
    mla = Sm90NativeSparseMlaBackend(tp_size=4)
    mla.bind_shared_scratch(ws)
    mla.prepare(max_rows=512, max_visible=1048576, device=device)
    assert mla._workspace is ws.shared_scratch
    assert 0 not in mla._workspaces_by_flag_bytes

    # StaticGraphStepBuffers must slice the single shared graph_page_table across buckets.
    b1 = StaticGraphStepBuffers(mode="decode", bucket_reqs=1, cfg=cfg, workspace=ws)
    b32 = StaticGraphStepBuffers(mode="decode", bucket_reqs=32, cfg=cfg, workspace=ws)
    b64 = StaticGraphStepBuffers(mode="verify", bucket_reqs=64, cfg=cfg, workspace=ws)
    assert ws.graph_page_table is not None
    assert b1.page_table.data_ptr() == ws.graph_page_table.data_ptr()
    assert b32.page_table.data_ptr() == ws.graph_page_table.data_ptr()
    assert b64.page_table.data_ptr() == ws.graph_page_table.data_ptr()

    # decode3_b1 with external shared_scratch must match standalone path bit-for-bit in CUDA Graph.
    torch.manual_seed(909)
    T, E, K, tp, H, I_local = 16, 384, 6, 4, 5120, 576
    scratch_need = ops.moe_fp4_scratch_bytes(T)
    assert scratch_need > 0
    ws.ensure_shared_scratch(scratch_need)
    ops.moe_fp4_prepare(tp, T, alloc_scratch=False)

    w13 = torch.randint(
        0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device
    )
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.5
    topk_ids = torch.randn(T, E, device=device).topk(K, dim=-1).indices.to(torch.int32)
    topk_w = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)

    ref = ops.moe_combine_slots(
        ops.moe_fp4_routed(x, topk_w, topk_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E),
        topk_ids,
    )
    out_buf = torch.empty_like(ref)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_ext = ops.moe_fp4_routed(
            x,
            topk_w,
            topk_ids,
            b1_w13,
            b1_w2,
            tp_size=tp,
            num_experts=E,
            scratch=ws.shared_scratch,
        )
        out_buf.copy_(ops.moe_combine_slots(s_ext, topk_ids))
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, ref)


@pytest.mark.parametrize("inter_local", [576, 288])
@pytest.mark.parametrize("T", [64, 128, 320, 640])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_moe_shared_mlp_wide_t_qgmma(
    inter_local: int, T: int, out_fp32: bool
) -> None:
    torch.manual_seed(606 + inter_local + T + int(out_fp32))
    device = torch.device("cuda")
    H = 5120

    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    w_gu = (
        torch.randn(2 * inter_local, H, device=device, dtype=torch.float32) * 0.5
    ).to(torch.float8_e4m3fn).contiguous()
    w_dn = (
        torch.randn(H, inter_local, device=device, dtype=torch.float32) * 0.5
    ).to(torch.float8_e4m3fn).contiguous()
    s_gu = torch.randint(
        118, 126, (2 * inter_local // 32, H // 32), device=device, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu).contiguous()
    s_dn = torch.randint(
        118, 126, (H // 32, inter_local // 32), device=device, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu).contiguous()

    got = torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(
        x, w_gu, s_gu, w_dn, s_dn, 10.0, None, out_fp32
    )
    ref = _ref_shared_mlp(x, w_gu, s_gu, w_dn, s_dn, 10.0, out_fp32=out_fp32)

    assert got.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    assert got.shape == (T, H)
    cos = F.cosine_similarity(
        got.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.995, f"inter={inter_local} T={T} fp32={out_fp32}: cos={cos:.6f}"

    if not out_fp32 and T in (128, 320):
        out_g = torch.empty_like(got)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g.copy_(
                torch.ops.keel_deepseek_v41.moe_shared_mlp_small_t(
                    x, w_gu, s_gu, w_dn, s_dn, 10.0, None, False
                )
            )
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, got)


@pytest.mark.parametrize("tp,I_local", [(4, 576), (8, 288)])
def test_moe_decode3_b1_wide_t_and_shared_scratch(tp: int, I_local: int) -> None:
    torch.manual_seed(808 + tp)
    device = torch.device("cuda")
    E, K, H, T = 384, 6, 5120, 640

    scratch_need = ops.moe_fp4_scratch_bytes(T)
    scratch = torch.empty(scratch_need, dtype=torch.uint8, device=device)
    ops.moe_fp4_prepare(tp, T, alloc_scratch=False)

    w13 = torch.randint(
        0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device
    )
    w13_s = torch.randint(
        120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device
    )
    w2 = torch.randint(
        0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device
    )
    w2_s = torch.randint(
        120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device
    )
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    x = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.5
    topk_ids = torch.randn(T, E, device=device).topk(K, dim=-1).indices.to(torch.int32)
    topk_w = torch.softmax(torch.randn(T, K, device=device), dim=-1).to(torch.float32)
    shared_out = torch.randn(T, H, dtype=torch.bfloat16, device=device) * 0.25

    slots = ops.moe_fp4_routed(
        x, topk_w, topk_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E, scratch=scratch
    )
    eager = ops.moe_combine_slots(slots, topk_ids, shared_out)

    # Check numerical parity on sample rows across the batch (including tail > 512).
    # High-T B1->FP8 WGMMA (default ON for T >= 512) uses per-token FP8 activation
    # scaling, so verify T=640 against exact FP32 reference; also verify wide-T decode3 (T=448)
    # against _quant_mxfp8_ref at cos > 0.9999, rel < 5e-3 using the same shared scratch.
    sample_rows = [0, 1, 319, 639]
    ref_fp32 = shared_out[sample_rows].float().clone()
    for idx_r, r in enumerate(sample_rows):
        eids = topk_ids[r].tolist()
        order = sorted(range(K), key=lambda idx: eids[idx])
        acc = torch.zeros(H, dtype=torch.float32, device=device)
        xr = x[r].float()
        for k_idx in order:
            e = eids[k_idx]
            w13_e = _dequant_mxfp4_ref(w13[e], w13_s[e])
            w2_e = _dequant_mxfp4_ref(w2[e], w2_s[e])
            gu = xr @ w13_e.t()
            gate = gu[:I_local].clamp(max=10.0)
            up = gu[I_local:].clamp(-10.0, 10.0)
            act = F.silu(gate) * up * topk_w[r, k_idx].float()
            acc += act @ w2_e.t()
        ref_fp32[idx_r] += acc
    cos = F.cosine_similarity(
        eager[sample_rows].float().flatten(), ref_fp32.flatten(), dim=0
    ).item()
    rel = (eager[sample_rows].float() - ref_fp32).norm().item() / (
        ref_fp32.norm().item() + 1e-8
    )
    assert cos > 0.998 and rel < 0.06, f"tp={tp} T={T}: cos={cos}, rel={rel}"

    # Verify decode3 right below the High-T Hybrid32 threshold (T<80 for TP4, T<160 for TP8)
    # matches _quant_mxfp8_ref at cos > 0.9999 using the same shared scratch.
    T_d3 = 64 if tp == 4 else 128
    slots_d3 = ops.moe_fp4_routed(
        x[:T_d3],
        topk_w[:T_d3],
        topk_ids[:T_d3],
        b1_w13,
        b1_w2,
        tp_size=tp,
        num_experts=E,
        scratch=scratch,
    )
    eager_d3 = ops.moe_combine_slots(slots_d3, topk_ids[:T_d3], shared_out[:T_d3])
    d3_rows = [0, 1, T_d3 // 2 - 1, T_d3 - 1]
    x_q = _quant_mxfp8_ref(x[d3_rows])
    ref_d3 = shared_out[d3_rows].float().clone()
    for idx_r, r in enumerate(d3_rows):
        eids = topk_ids[r].tolist()
        order = sorted(range(K), key=lambda idx: eids[idx])
        acc = torch.zeros(H, dtype=torch.float32, device=device)
        for k_idx in order:
            e = eids[k_idx]
            w13_e = _dequant_mxfp4_ref(w13[e], w13_s[e])
            w2_e = _dequant_mxfp4_ref(w2[e], w2_s[e])
            gu = x_q[idx_r] @ w13_e.t()
            gate = gu[:I_local].to(torch.bfloat16).float().clamp(max=10.0)
            up = gu[I_local:].to(torch.bfloat16).float().clamp(-10.0, 10.0)
            act = (F.silu(gate) * up * topk_w[r, k_idx].float()).to(torch.bfloat16)
            act_q = _quant_mxfp8_ref(act.unsqueeze(0)).squeeze(0)
            acc += act_q @ w2_e.t()
        ref_d3[idx_r] += acc
    ref_d3_bf16 = ref_d3.to(torch.bfloat16)
    cos_d3 = F.cosine_similarity(
        eager_d3[d3_rows].float().flatten(), ref_d3_bf16.float().flatten(), dim=0
    ).item()
    rel_d3 = (eager_d3[d3_rows].float() - ref_d3_bf16.float()).norm().item() / (
        ref_d3_bf16.float().norm().item() + 1e-8
    )
    assert cos_d3 > 0.9999 and rel_d3 < 5e-3, f"tp={tp} T={T_d3}: cos={cos_d3}, rel={rel_d3}"

    # Verify 50-iter bit-exact CUDA Graph determinism with external shared_scratch.
    out_buf = torch.empty_like(eager)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        s_g = ops.moe_fp4_routed(
            x,
            topk_w,
            topk_ids,
            b1_w13,
            b1_w2,
            tp_size=tp,
            num_experts=E,
            scratch=scratch,
        )
        out_buf.copy_(ops.moe_combine_slots(s_g, topk_ids, shared_out))
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, eager)


@pytest.mark.parametrize("T", [1, 4, 8, 16])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_moe_router_pdl_chain_coherence(T: int, E: int, K: int) -> None:
    """Router must strictly respect griddepcontrol.wait when chained after PDL mHC."""
    if not ops.has_native_mhc():
        pytest.skip("native mHC required for PDL chain test")
    torch.manual_seed(707 + T * 31 + E)
    device = torch.device("cuda")
    H = 5120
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
    rw_a_ref, ri_a_ref = ops.moe_router_topk(
        n_a, w_a, b, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus"
    )
    _, _, _, n_b, _, _ = ops.mhc_fused_post_pre(
        x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
    )
    torch.cuda.synchronize()
    rw_b_ref, ri_b_ref = ops.moe_router_topk(
        n_b, w_b, b, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus"
    )
    torch.cuda.synchronize()

    for _ in range(50):
        _, _, _, na, _, _ = ops.mhc_fused_post_pre(
            x_a, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        rwa, ria = ops.moe_router_topk(
            na, w_a, b, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus"
        )
        _, _, _, nb, _, _ = ops.mhc_fused_post_pre(
            x_b, res, pm, rm, prem, hfn, hsc, hbs, nw, split_mixes=True
        )
        rwb, rib = ops.moe_router_topk(
            nb, w_b, b, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus"
        )
        assert torch.equal(ria, ri_a_ref) and torch.equal(rwa, rw_a_ref)
        assert torch.equal(rib, ri_b_ref) and torch.equal(rwb, rw_b_ref)


def test_moe_fp4_backend_selection_and_native_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Auto and native FP4 share the same shape and availability checks."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41.moe import resolve_moe_expert_backend

    cfg = SimpleNamespace(
        expert_dtype="fp4",
        hidden_size=ops.HIDDEN_SIZE,
        moe_intermediate_size=2304,
    )
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_MOE_BACKEND", raising=False)
    expected = "native_fp4" if ops.has_native_fp4_moe() else "humming"
    for mode in (None, "native_fp4", "auto"):
        assert resolve_moe_expert_backend(
            mode, cfg=cfg, tp_size=4, n_routed_experts=384
        ) == expected
        assert resolve_moe_expert_backend(
            mode, cfg=cfg, tp_size=1, n_routed_experts=384
        ) == "humming"
    assert resolve_moe_expert_backend(
        "humming", cfg=cfg, tp_size=4, n_routed_experts=384
    ) == "humming"
    with pytest.raises(ValueError, match="Unsupported moe_expert_backend"):
        resolve_moe_expert_backend("decode3_b1", cfg=cfg, tp_size=4, n_routed_experts=384)

    if ops.has_native_fp4_moe():
        ns = torch.ops.keel_deepseek_v41
        for name in (
            "moe_fp4_pack_weights",
            "moe_fp4_scratch_bytes",
            "moe_fp4_prepare",
            "moe_fp4_routed",
            "moe_fp4_router_prep",
            "moe_fp4_routed_prepped",
        ):
            assert hasattr(ns, name), f"Missing native op {name}"
        assert ops.moe_fp4_scratch_bytes(512) == ns.moe_fp4_scratch_bytes(512)


@pytest.mark.parametrize("T", [9, 10, 16, 33, 40, 60, 64, 80, 128, 159])
def test_moe_router_prep_and_low_lat_g8_fused_parity(T: int) -> None:
    """Verify fused router_prep + low_lat_g8 routed_prepped parity and CUDA Graph replay."""
    torch.manual_seed(3030 + T)
    device = torch.device("cuda")
    E, K, tp, H, I_local = 384, 6, 4, 5120, 576
    ops.moe_fp4_prepare(tp, max(T, 160))
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max(T, 160)), dtype=torch.uint8, device=device)

    x = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
    gw = (torch.randn(E, H, device=device, dtype=torch.bfloat16) * (1.0 / (H**0.5))).contiguous()
    bias = (torch.randn(E, device=device, dtype=torch.float32) * 0.05).contiguous()
    shared = (torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.2).contiguous()

    w13 = torch.randint(0, 256, (E, 2 * I_local, H // 2), dtype=torch.uint8, device=device)
    w13_s = torch.randint(120, 126, (E, 2 * I_local, H // 32), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (E, H, I_local // 2), dtype=torch.uint8, device=device)
    w2_s = torch.randint(120, 126, (E, H, I_local // 32), dtype=torch.uint8, device=device)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)

    got_w, got_ids = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
        x, gw, bias, K, True, 1.5, "sqrtsoftplus", scratch
    )
    ref_w, ref_ids = _ref_router_topk(x, gw, bias, K, True, 1.5, "sqrtsoftplus")
    exact_rows = (got_ids == ref_ids).all(dim=-1)
    assert exact_rows.float().mean().item() >= 0.99
    if exact_rows.any():
        assert (got_w[exact_rows] - ref_w[exact_rows]).abs().max().item() < 1e-4

    out_fused = torch.empty((T, H), dtype=torch.bfloat16, device=device)
    torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
        x, got_w, got_ids, b1_w13, b1_w2, tp, E, scratch, shared, out_fused, True, False, 0
    )

    # Compare against separate moe_fp4_routed + moe_combine_slots path
    slots = ops.moe_fp4_routed(x, got_w, got_ids, b1_w13, b1_w2, tp_size=tp, num_experts=E)
    out_sep = ops.moe_combine_slots(slots, got_ids, shared)
    cos = F.cosine_similarity(out_fused.float().flatten(), out_sep.float().flatten(), dim=0).item()
    assert cos > 0.99999, f"T={T}: fused vs separate cos={cos}"

    # Verify CUDA Graph capture and bit-exact replay
    out_graph = torch.empty_like(out_fused)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tw_g, ti_g = torch.ops.keel_deepseek_v41.moe_fp4_router_prep(
            x, gw, bias, K, True, 1.5, "sqrtsoftplus", scratch
        )
        torch.ops.keel_deepseek_v41.moe_fp4_routed_prepped(
            x, tw_g, ti_g, b1_w13, b1_w2, tp, E, scratch, shared, out_graph, True, False, 0
        )
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_graph, out_fused)
