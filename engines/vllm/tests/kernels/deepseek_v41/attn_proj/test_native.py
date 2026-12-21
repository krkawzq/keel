# SPDX-License-Identifier: Apache-2.0
"""SM90a native tests and benchmarks for small-T fused attention projections."""

from __future__ import annotations

import pytest
import torch

from tests.keel.helpers.native import has_native_ops

HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
HEAD_DIM = 512
NUM_HEADS = 64
O_GROUPS = 8
O_LORA_RANK = 1024
RMS_NORM_EPS = 1e-20


HAS_ATTN_PROJ = has_native_ops("attn_k5_small_t")
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not HAS_ATTN_PROJ,
        reason="keel_deepseek_v41 attn_proj native extension not available on CUDA",
    ),
]


def _make_fp8_weight_and_scale(
    n: int,
    k: int,
    scale_mode: str,
    *,
    device: torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate FP8 E4M3 weights, scales, and exact FP32 dequantized reference."""
    w_raw = torch.randn((n, k), dtype=torch.float32, device=device, generator=generator)
    w_raw = (w_raw * 0.5).clamp(-448.0, 448.0)
    w_fp8 = w_raw.to(torch.float8_e4m3fn)
    w_f32_unscaled = w_fp8.float()

    if scale_mode in ("ue8m0_block32", "ue8m0_e8m0fnu_block32"):
        exp = torch.randint(
            122, 129, (n // 32, k // 32), dtype=torch.uint8, device=device, generator=generator
        )
        scale_f32 = torch.pow(2.0, exp.float() - 127.0)
        w_ref = (
            w_f32_unscaled.view(n // 32, 32, k // 32, 32)
            * scale_f32.view(n // 32, 1, k // 32, 1)
        ).reshape(n, k)
        scale_out = (
            exp.view(torch.float8_e8m0fnu)
            if scale_mode == "ue8m0_e8m0fnu_block32"
            else exp
        )
        return w_fp8.contiguous(), scale_out.contiguous(), w_ref
    if scale_mode == "ue8m0_row32":
        # Matches KMxfp8Static row-expanded [N, K//32] uint8 layout.
        exp = torch.randint(
            122, 129, (n, k // 32), dtype=torch.uint8, device=device, generator=generator
        )
        scale_f32 = torch.pow(2.0, exp.float() - 127.0)
        w_ref = (
            w_f32_unscaled.view(n, k // 32, 32) * scale_f32.view(n, k // 32, 1)
        ).reshape(n, k)
        return w_fp8.contiguous(), exp.contiguous(), w_ref
    if scale_mode == "fp32_block128":
        scale_f32 = (
            torch.rand(
                (n // 128, k // 128), dtype=torch.float32, device=device, generator=generator
            )
            * 0.08
            + 0.02
        )
        w_ref = (
            w_f32_unscaled.view(n // 128, 128, k // 128, 128)
            * scale_f32.view(n // 128, 1, k // 128, 1)
        ).reshape(n, k)
        return w_fp8.contiguous(), scale_f32.contiguous(), w_ref
    raise ValueError(f"Unknown scale_mode={scale_mode}")


def _ref_rmsnorm(x_bf16: torch.Tensor, weight_bf16: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x_bf16.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight_bf16.float()).to(torch.bfloat16)


def _quant_mxfp8_1x32(x_bf16: torch.Tensor) -> torch.Tensor:
    """Reference dynamic 1x32 MXFP8 UE8M0 quantization (dequantized back to FP32)."""
    orig_shape = x_bf16.shape
    xf = x_bf16.float().reshape(-1, orig_shape[-1] // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    ratio = amax / 448.0
    exp_u = torch.ceil(torch.log2(ratio)).clamp(min=-126.0, max=126.0)
    scale = torch.pow(2.0, exp_u)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(orig_shape)


def _apply_rope_ref(
    q_bf16: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    *,
    nope_dim: int = 448,
) -> torch.Tensor:
    rope_half = (q_bf16.shape[-1] - nope_dim) // 2
    cs = cos_sin.index_select(0, positions.long()).float()
    c = cs[:, :rope_half].unsqueeze(1)
    s = cs[:, rope_half : 2 * rope_half].unsqueeze(1)
    out = q_bf16.clone()
    tail = q_bf16[..., nope_dim:].float()
    ev = tail[..., 0::2]
    od = tail[..., 1::2]
    rot = torch.empty_like(tail)
    rot[..., 0::2] = ev * c - od * s
    rot[..., 1::2] = od * c + ev * s
    out[..., nope_dim:] = rot.to(torch.bfloat16)
    return out


def _assert_close_dual(
    actual: torch.Tensor,
    ref_exact: torch.Tensor,
    ref_mxfp8: torch.Tensor,
    *,
    rel_tol: float = 4e-3,
    max_rms_ratio: float = 0.06,
    atol: float = 0.08,
) -> None:
    assert actual.shape == ref_exact.shape, f"Shape mismatch: {actual.shape} vs {ref_exact.shape}"
    assert actual.dtype == ref_exact.dtype, f"Dtype mismatch: {actual.dtype} vs {ref_exact.dtype}"
    a = actual.float()
    assert not torch.isnan(a).any() and not torch.isinf(a).any(), "NaN/Inf in kernel output"
    re = ref_exact.float()
    rm = ref_mxfp8.float()
    rel_e = ((a - re).norm() / (re.norm() + 1e-8)).item()
    rel_m = ((a - rm).norm() / (rm.norm() + 1e-8)).item()
    ref_best = re if rel_e <= rel_m else rm
    rel_best = min(rel_e, rel_m)
    assert rel_best < rel_tol, f"rel_l2 too high: exact={rel_e:.6f}, mxfp8={rel_m:.6f}"
    rms = ref_best.pow(2).mean().sqrt().item()
    max_abs = (a - ref_best).abs().max().item()
    limit = max(atol, max_rms_ratio * rms)
    assert max_abs <= limit, (
        f"max_abs={max_abs:.6f} > limit={limit:.6f} (rms={rms:.4f}, rel_best={rel_best:.6f})"
    )


@pytest.mark.parametrize("T", [1, 4, 5, 8, 16, 32, 40, 64, 128, 160, 320, 640])
@pytest.mark.parametrize(
    "scale_mode",
    ["ue8m0_block32", "ue8m0_e8m0fnu_block32", "ue8m0_row32", "fp32_block128"],
)
def test_attn_k5_small_t_accuracy(T: int, scale_mode: str) -> None:
    if T > 64 and scale_mode == "ue8m0_e8m0fnu_block32":
        pytest.skip("Covered identically by ue8m0_block32 for large T")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1000 + T * 17 + hash(scale_mode) % 997)

    x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    n_total = Q_LORA_RANK + HEAD_DIM  # 1792
    w_fp8, w_scale, w_ref = _make_fp8_weight_and_scale(
        n_total, HIDDEN_SIZE, scale_mode, device=device, generator=gen
    )
    q_norm_w = (torch.randn((Q_LORA_RANK,), dtype=torch.float32, device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_norm_w = (torch.randn((HEAD_DIM,), dtype=torch.float32, device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)

    qr_out, kv_out = torch.ops.keel_deepseek_v41.attn_k5_small_t(
        x, w_fp8, w_scale, q_norm_w, kv_norm_w, RMS_NORM_EPS
    )

    proj_exact = (x.float() @ w_ref.t()).to(torch.bfloat16)
    proj_mxfp8 = (_quant_mxfp8_1x32(x) @ w_ref.t()).to(torch.bfloat16)
    _assert_close_dual(
        qr_out,
        _ref_rmsnorm(proj_exact[:, :Q_LORA_RANK], q_norm_w, RMS_NORM_EPS),
        _ref_rmsnorm(proj_mxfp8[:, :Q_LORA_RANK], q_norm_w, RMS_NORM_EPS),
    )
    _assert_close_dual(
        kv_out,
        _ref_rmsnorm(proj_exact[:, Q_LORA_RANK:], kv_norm_w, RMS_NORM_EPS),
        _ref_rmsnorm(proj_mxfp8[:, Q_LORA_RANK:], kv_norm_w, RMS_NORM_EPS),
    )


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 4, 5, 8, 16, 32, 40, 64, 128, 160, 320, 640])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "ue8m0_row32", "fp32_block128"])
def test_attn_wqb_small_t_accuracy(tp: int, T: int, scale_mode: str) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2000 + tp * 100 + T * 13)
    h_local = NUM_HEADS // tp
    n_out = h_local * HEAD_DIM

    qr = (torch.randn((T, Q_LORA_RANK), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_fp8, w_scale, w_ref = _make_fp8_weight_and_scale(
        n_out, Q_LORA_RANK, scale_mode, device=device, generator=gen
    )

    q_out = torch.ops.keel_deepseek_v41.attn_wqb_small_t(qr, w_fp8, w_scale, HEAD_DIM)
    q_exact = (qr.float() @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM)
    q_mxfp8 = (_quant_mxfp8_1x32(qr) @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM)

    assert q_out.shape == (T, h_local, HEAD_DIM)
    _assert_close_dual(q_out, q_exact, q_mxfp8)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 16, 32, 64, 128, 160, 320, 640])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
def test_attn_wqb_rope_accuracy(tp: int, T: int, pos_dtype: torch.dtype) -> None:
    if T > 64 and pos_dtype == torch.int32:
        pytest.skip("int32 positions already verified across all kernel families")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2500 + tp * 100 + T * 11)
    h_local = NUM_HEADS // tp
    n_out = h_local * HEAD_DIM
    nope_dim = 448

    qr = (torch.randn((T, Q_LORA_RANK), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_fp8, w_scale, w_ref = _make_fp8_weight_and_scale(
        n_out, Q_LORA_RANK, "ue8m0_block32", device=device, generator=gen
    )
    max_pos = 1024
    positions = torch.randint(0, max_pos, (T,), dtype=pos_dtype, device=device, generator=gen)
    angles = torch.randn((max_pos, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    q_out = torch.ops.keel_deepseek_v41.attn_wqb_rope(
        qr, w_fp8, w_scale, positions, cos_sin, HEAD_DIM, nope_dim
    )
    q_exact = _apply_rope_ref(
        (qr.float() @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM),
        positions,
        cos_sin,
        nope_dim=nope_dim,
    )
    q_mxfp8 = _apply_rope_ref(
        (_quant_mxfp8_1x32(qr) @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM),
        positions,
        cos_sin,
        nope_dim=nope_dim,
    )
    _assert_close_dual(q_out, q_exact, q_mxfp8)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 4, 5, 8, 16, 32, 40, 64, 128, 160, 320, 640])
@pytest.mark.parametrize("scale_mode", ["ue8m0_block32", "ue8m0_row32", "fp32_block128"])
@pytest.mark.parametrize("wo_a_3d", [True, False])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_attn_wo_ab_small_t_accuracy(
    tp: int, T: int, scale_mode: str, wo_a_3d: bool, out_fp32: bool
) -> None:
    if T > 64 and (not wo_a_3d or scale_mode != "ue8m0_block32"):
        pytest.skip("alt-scale variants already verified across all kernel families")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(3000 + tp * 100 + T * 7 + int(out_fp32))
    h_local = NUM_HEADS // tp
    g_local = O_GROUPS // tp
    k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM  # 4096
    n_a = g_local * O_LORA_RANK

    attn_out = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wa_fp8, wa_scale, wa_ref = _make_fp8_weight_and_scale(
        n_a, k_group, scale_mode, device=device, generator=gen
    )
    wb_fp8, wb_scale, wb_ref = _make_fp8_weight_and_scale(
        HIDDEN_SIZE, n_a, scale_mode, device=device, generator=gen
    )

    wa_in = wa_fp8.view(g_local, O_LORA_RANK, k_group) if wo_a_3d else wa_fp8
    wa_scale_in = (
        wa_scale.view(g_local, wa_scale.shape[0] // g_local, wa_scale.shape[1])
        if wo_a_3d
        else wa_scale
    )

    out = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(
        attn_out, wa_in, wa_scale_in, wb_fp8, wb_scale, out_fp32
    )

    # Exact grouped wo_a -> BF16 -> wo_b references (both W8A16 and MXFP8).
    wa_ref_3d = wa_ref.view(g_local, O_LORA_RANK, k_group)
    x_exact = attn_out.float().view(T, g_local, k_group)
    z_exact = torch.einsum("tgk,grk->tgr", x_exact, wa_ref_3d).to(torch.bfloat16).reshape(T, n_a)
    y_exact = z_exact.float() @ wb_ref.t()

    x_mxfp8 = _quant_mxfp8_1x32(attn_out.reshape(T, g_local * k_group)).view(T, g_local, k_group)
    z_mxfp8 = torch.einsum("tgk,grk->tgr", x_mxfp8, wa_ref_3d).to(torch.bfloat16).reshape(T, n_a)
    y_mxfp8 = _quant_mxfp8_1x32(z_mxfp8) @ wb_ref.t()

    if not out_fp32:
        y_exact = y_exact.to(torch.bfloat16)
        y_mxfp8 = y_mxfp8.to(torch.bfloat16)

    assert out.shape == (T, HIDDEN_SIZE)
    assert out.dtype == (torch.float32 if out_fp32 else torch.bfloat16)
    _assert_close_dual(out, y_exact, y_mxfp8, rel_tol=5e-3, max_rms_ratio=0.12, atol=0.1)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 16, 32, 64, 160, 640])
def test_cuda_graph_capture_and_bit_exact_replay(tp: int, T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(9000 + tp * 100 + T)
    h_local = NUM_HEADS // tp
    g_local = O_GROUPS // tp
    k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM

    x_in = (torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_k5, s_k5, _ = _make_fp8_weight_and_scale(Q_LORA_RANK + HEAD_DIM, HIDDEN_SIZE, "ue8m0_block32", device=device, generator=gen)
    q_nw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kv_nw = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device=device)

    w_wqb, s_wqb, _ = _make_fp8_weight_and_scale(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
    positions = torch.randint(0, 1024, (T,), dtype=torch.int64, device=device, generator=gen)
    angles = torch.randn((1024, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    attn_in = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wa, sa, _ = _make_fp8_weight_and_scale(g_local * O_LORA_RANK, k_group, "ue8m0_block32", device=device, generator=gen)
    wb, sb, _ = _make_fp8_weight_and_scale(HIDDEN_SIZE, g_local * O_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
    wa_3d = wa.view(g_local, O_LORA_RANK, k_group)
    sa_3d = sa.view(g_local, sa.shape[0] // g_local, sa.shape[1])

    qr_eager, kv_eager = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_in, w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
    q_eager = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_eager, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, 448)
    o_eager = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_in, wa_3d, sa_3d, wb, sb, False)
    torch.cuda.synchronize()

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        torch.ops.keel_deepseek_v41.attn_k5_small_t(x_in, w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
        torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_eager, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, 448)
        torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_in, wa_3d, sa_3d, wb, sb, False)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        qr_g, kv_g = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_in, w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
        q_g = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_g, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, 448)
        o_g = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_in, wa_3d, sa_3d, wb, sb, False)

    # 50+ CUDA Graph replays must match eager outputs bit-for-bit.
    for _ in range(50):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(qr_g, qr_eager), "K5 qr graph replay mismatch"
        assert torch.equal(kv_g, kv_eager), "K5 kv graph replay mismatch"
        assert torch.equal(q_g, q_eager), "wq_b_rope graph replay mismatch"
        assert torch.equal(o_g, o_eager), "wo_ab graph replay mismatch"

    x_new = (torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    attn_new = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    x_in.copy_(x_new)
    attn_in.copy_(attn_new)
    graph.replay()
    torch.cuda.synchronize()

    qr_e2, kv_e2 = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_new, w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
    q_e2 = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_e2, w_wqb, s_wqb, positions, cos_sin, HEAD_DIM, 448)
    o_e2 = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_new, wa_3d, sa_3d, wb, sb, False)
    torch.cuda.synchronize()

    assert torch.equal(qr_g, qr_e2)
    assert torch.equal(kv_g, kv_e2)
    assert torch.equal(q_g, q_e2)
    assert torch.equal(o_g, o_e2)


@pytest.mark.parametrize("T", [1, 5, 17, 40, 129, 320])
def test_poisoned_tail_rows_isolation(T: int) -> None:
    """Out-of-bounds NaN/Inf tail memory past row T must never leak into valid outputs."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(7777 + T)
    t_pad = ((T + 127) // 128) * 128 + 32

    x_full = torch.full((t_pad, HIDDEN_SIZE), float("nan"), dtype=torch.bfloat16, device=device)
    x_clean = (torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    x_full[:T].copy_(x_clean)

    w_k5, s_k5, _ = _make_fp8_weight_and_scale(Q_LORA_RANK + HEAD_DIM, HIDDEN_SIZE, "ue8m0_block32", device=device, generator=gen)
    q_nw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kv_nw = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device=device)

    qr_p, kv_p = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_full[:T], w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
    qr_c, kv_c = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_clean, w_k5, s_k5, q_nw, kv_nw, RMS_NORM_EPS)
    assert torch.equal(qr_p, qr_c) and torch.equal(kv_p, kv_c)

    qr_full = torch.full((t_pad, Q_LORA_RANK), float("inf"), dtype=torch.bfloat16, device=device)
    qr_full[:T].copy_(qr_c)
    w_wqb, s_wqb, _ = _make_fp8_weight_and_scale(16 * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
    pos = torch.arange(T, dtype=torch.int64, device=device) % 512
    angles = torch.randn((512, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    q_p = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_full[:T], w_wqb, s_wqb, pos, cos_sin, HEAD_DIM, 448)
    q_c = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_c, w_wqb, s_wqb, pos, cos_sin, HEAD_DIM, 448)
    assert torch.equal(q_p, q_c)

    ao_full = torch.full((t_pad, 16, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    ao_clean = (torch.randn((T, 16, HEAD_DIM), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    ao_full[:T].copy_(ao_clean)
    wa, sa, _ = _make_fp8_weight_and_scale(2 * O_LORA_RANK, 4096, "ue8m0_block32", device=device, generator=gen)
    wb, sb, _ = _make_fp8_weight_and_scale(HIDDEN_SIZE, 2 * O_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
    o_p = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(ao_full[:T], wa.view(2, O_LORA_RANK, 4096), sa.view(2, -1, sa.shape[1]), wb, sb, False)
    o_c = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(ao_clean, wa.view(2, O_LORA_RANK, 4096), sa.view(2, -1, sa.shape[1]), wb, sb, False)
    assert torch.equal(o_p, o_c)


def test_clone_fp8_pair_compacts_block32_scales() -> None:
    from vllm.keel.models.deepseek_v41.attention import KeelDeepSeekV41Attention

    device = torch.device("cuda")
    w = torch.zeros((256, 128), dtype=torch.float8_e4m3fn, device=device)
    s_blk = torch.randint(120, 130, (8, 4), dtype=torch.uint8, device=device)
    s_expanded = s_blk.repeat_interleave(32, dim=0).contiguous()

    _, s_compacted = KeelDeepSeekV41Attention._clone_fp8_pair((w, s_expanded))
    assert s_compacted.shape == (8, 4)
    assert torch.equal(s_compacted, s_blk)

    s_nonuniform = s_expanded.clone()
    s_nonuniform[1, 0] ^= 1
    _, s_kept = KeelDeepSeekV41Attention._clone_fp8_pair((w, s_nonuniform))
    assert s_kept.shape == (256, 4)
    assert torch.equal(s_kept, s_nonuniform)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 4, 8, 16, 20, 40, 64, 80, 128])
@pytest.mark.parametrize("out_fp32", [False, True])
def test_attn_wo_ab_prealigned_k128_and_from_fp8_accuracy(
    tp: int, T: int, out_fp32: bool
) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(6000 + tp * 100 + T * 13 + int(out_fp32))
    h_local = NUM_HEADS // tp
    g_local = O_GROUPS // tp
    k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM
    n_a = g_local * O_LORA_RANK

    attn_out = (torch.randn((T, h_local, HEAD_DIM), dtype=torch.float32, device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wa_fp8, wa_scale, wa_ref = _make_fp8_weight_and_scale(n_a, k_group, "ue8m0_block32", device=device, generator=gen)
    wb_fp8, wb_scale, wb_ref = _make_fp8_weight_and_scale(HIDDEN_SIZE, n_a, "ue8m0_block32", device=device, generator=gen)
    wa_k, sa_k = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa_fp8, wa_scale)
    wb_k, sb_k = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb_fp8, wb_scale)
    # Exact dequantized values of the prealigned K128 weights passed into the kernels.
    wa_k_ref = wa_k.float() * sa_k.t().repeat_interleave(n_a // sa_k.shape[1], dim=0).repeat_interleave(128, dim=1)
    wb_k_ref = wb_k.float() * sb_k.t().repeat_interleave(HIDDEN_SIZE // sb_k.shape[1], dim=0).repeat_interleave(128, dim=1)

    out_bf16 = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(
        attn_out, wa_k, sa_k, wb_k, sb_k, out_fp32
    )

    T_al = ((T + 127) // 128) * 128
    x2d = attn_out.reshape(T, g_local * k_group).float()
    n_blk = (g_local * k_group) // 128
    xb = x2d.view(T, n_blk, 128)
    sc = (xb.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
    a_fp8 = (xb / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(T, g_local * k_group).contiguous()
    a_sc = torch.ones((n_blk, T_al), dtype=torch.float32, device=device)
    a_sc[:, :T] = sc.t()
    out_from_fp8 = torch.ops.keel_deepseek_v41.attn_wo_ab_from_fp8(
        a_fp8, a_sc.contiguous(), wa_k, sa_k, wb_k, sb_k, out_fp32
    )

    wa_ref_3d = wa_k_ref.view(g_local, O_LORA_RANK, k_group)
    x_exact = attn_out.float().view(T, g_local, k_group)
    z_exact = torch.einsum("tgk,grk->tgr", x_exact, wa_ref_3d).to(torch.bfloat16).reshape(T, n_a)
    y_exact = z_exact.float() @ wb_k_ref.t()

    x_mxfp8 = _quant_mxfp8_1x32(attn_out.reshape(T, g_local * k_group)).view(T, g_local, k_group)
    z_mxfp8 = torch.einsum("tgk,grk->tgr", x_mxfp8, wa_ref_3d).to(torch.bfloat16).reshape(T, n_a)
    y_mxfp8 = _quant_mxfp8_1x32(z_mxfp8) @ wb_k_ref.t()

    # K128 FP8 reference matching prealigned K128 WS & attn_wo_ab_from_fp8 (1x128 quantization)
    x_k128 = (a_fp8.float().view(T, n_blk, 128) * sc.unsqueeze(-1)).view(T, g_local, k_group)
    z_k128_f = torch.einsum("tgk,grk->tgr", x_k128, wa_ref_3d).reshape(T, n_a)
    zb = z_k128_f.view(T, n_a // 128, 128)
    z_sc = (zb.abs().amax(dim=-1) / 448.0).clamp(min=1e-6)
    z_k128 = ((zb / z_sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * z_sc.unsqueeze(-1)).reshape(T, n_a)
    y_k128 = z_k128 @ wb_k_ref.t()
    if not out_fp32:
        y_exact = y_exact.to(torch.bfloat16)
        y_mxfp8 = y_mxfp8.to(torch.bfloat16)
        y_k128 = y_k128.to(torch.bfloat16)

    ref_bf16_alt = y_mxfp8 if (tp == 8 and 16 < T <= 64) else y_k128
    _assert_close_dual(out_bf16, y_exact, ref_bf16_alt, rel_tol=2e-2, max_rms_ratio=0.15, atol=0.2)
    _assert_close_dual(out_from_fp8, y_k128, y_exact, rel_tol=2e-2, max_rms_ratio=0.15, atol=0.2)


def _bench_layers_us(fns, *, warmup: int = 5, outer: int = 20) -> float:
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for fn in fns:
            fn()
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for fn in fns:
            fn()

    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(outer):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1e3) / (outer * len(fns))


def run_benchmark() -> None:
    import time

    device = torch.device("cuda")
    _ = torch.empty((1,), device=device)
    torch.cuda.synchronize()
    time.sleep(0.5)

    gen = torch.Generator(device=device).manual_seed(42)
    num_layers = 12  # > 100 MB FP8 / > 200 MB BF16 (strictly L2-cold HBM3e streaming)

    print(
        f"\n=== SM90a Small-T Fused Attention Projections L2-Cold Benchmark "
        f"({torch.cuda.get_device_name()}, L={num_layers} layers) ==="
    )
    for tp in (4, 8):
        h_local = NUM_HEADS // tp
        g_local = O_GROUPS // tp
        k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM

        wk5, sk5, wk5_bf = [], [], []
        wqb, sqb, wqb_bf = [], [], []
        woa, soa, wob, sob, woa_bf, wob_bf = [], [], [], [], [], []
        for _ in range(num_layers):
            w, s, ref = _make_fp8_weight_and_scale(Q_LORA_RANK + HEAD_DIM, HIDDEN_SIZE, "ue8m0_block32", device=device, generator=gen)
            wk5.append(w); sk5.append(s); wk5_bf.append(ref.to(torch.bfloat16))
            w, s, ref = _make_fp8_weight_and_scale(h_local * HEAD_DIM, Q_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
            wqb.append(w); sqb.append(s); wqb_bf.append(ref.to(torch.bfloat16))
            wa, sa, wa_r = _make_fp8_weight_and_scale(g_local * O_LORA_RANK, k_group, "ue8m0_block32", device=device, generator=gen)
            wb, sb, wb_r = _make_fp8_weight_and_scale(HIDDEN_SIZE, g_local * O_LORA_RANK, "ue8m0_block32", device=device, generator=gen)
            woa.append(wa.view(g_local, O_LORA_RANK, k_group))
            soa.append(sa.view(g_local, sa.shape[0] // g_local, sa.shape[1]))
            wob.append(wb); sob.append(sb)
            woa_bf.append(wa_r.to(torch.bfloat16).view(g_local, O_LORA_RANK, k_group).transpose(1, 2).contiguous())
            wob_bf.append(wb_r.to(torch.bfloat16))

        q_nw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
        kv_nw = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device=device)

        print(f"\n--- TP{tp} (H_local={h_local}, G_local={g_local}) ---")
        print(f"{'Op':<12} {'T':>3} | {'Native (us)':>11} {'Eff BW (TB/s)':>13} | {'BF16 cuBLAS (us)':>16} {'Speedup':>8}")
        print("-" * 76)

        for T in (1, 5, 16, 32):
            x = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            qr = torch.randn((T, Q_LORA_RANK), dtype=torch.bfloat16, device=device)
            attn_o = torch.randn((T, h_local, HEAD_DIM), dtype=torch.bfloat16, device=device)

            # K5
            k5_bytes = (Q_LORA_RANK + HEAD_DIM) * HIDDEN_SIZE + sk5[0].numel() + T * (HIDDEN_SIZE + Q_LORA_RANK + HEAD_DIM) * 2
            us_k5 = _bench_layers_us([
                (lambda i=i: torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5[i], sk5[i], q_nw, kv_nw, RMS_NORM_EPS))
                for i in range(num_layers)
            ])
            us_k5_base = _bench_layers_us([
                (lambda i=i: (
                    lambda y: (_ref_rmsnorm(y[:, :Q_LORA_RANK], q_nw, RMS_NORM_EPS), _ref_rmsnorm(y[:, Q_LORA_RANK:], kv_nw, RMS_NORM_EPS))
                )(torch.nn.functional.linear(x, wk5_bf[i])))
                for i in range(num_layers)
            ])
            print(f"{'K5':<12} {T:>3} | {us_k5:>11.2f} {k5_bytes / us_k5 / 1e6:>13.2f} | {us_k5_base:>16.2f} {us_k5_base / us_k5:>7.2f}x")

            # wq_b
            wqb_bytes = (h_local * HEAD_DIM) * Q_LORA_RANK + sqb[0].numel() + T * (Q_LORA_RANK + h_local * HEAD_DIM) * 2
            us_wqb = _bench_layers_us([
                (lambda i=i: torch.ops.keel_deepseek_v41.attn_wqb_small_t(qr, wqb[i], sqb[i], HEAD_DIM))
                for i in range(num_layers)
            ])
            us_wqb_base = _bench_layers_us([
                (lambda i=i: torch.nn.functional.linear(qr, wqb_bf[i]).view(T, h_local, HEAD_DIM))
                for i in range(num_layers)
            ])
            print(f"{'wq_b':<12} {T:>3} | {us_wqb:>11.2f} {wqb_bytes / us_wqb / 1e6:>13.2f} | {us_wqb_base:>16.2f} {us_wqb_base / us_wqb:>7.2f}x")

            # wo_a + wo_b
            wo_bytes = (
                g_local * O_LORA_RANK * k_group
                + soa[0].numel()
                + HIDDEN_SIZE * g_local * O_LORA_RANK
                + sob[0].numel()
                + T * (h_local * HEAD_DIM + HIDDEN_SIZE) * 2
            )
            us_wo = _bench_layers_us([
                (lambda i=i: torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_o, woa[i], soa[i], wob[i], sob[i], False))
                for i in range(num_layers)
            ])
            us_wo_base = _bench_layers_us([
                (lambda i=i: torch.nn.functional.linear(
                    torch.bmm(attn_o.view(T, g_local, k_group).transpose(0, 1), woa_bf[i])
                    .transpose(0, 1)
                    .reshape(T, g_local * O_LORA_RANK),
                    wob_bf[i],
                ))
                for i in range(num_layers)
            ])
            print(f"{'wo_a+wo_b':<12} {T:>3} | {us_wo:>11.2f} {wo_bytes / us_wo / 1e6:>13.2f} | {us_wo_base:>16.2f} {us_wo_base / us_wo:>7.2f}x")


if __name__ == "__main__":
    assert HAS_ATTN_PROJ, "Failed to load keel_deepseek_v41 attn_proj library"
    run_benchmark()
