# SPDX-License-Identifier: Apache-2.0
"""FP8 handoff, indexer limits and Engram dispatch."""

from __future__ import annotations

import inspect
import types

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.attention import _build_sparse_mla_case
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import (
    KeelDeepSeekV41Attention,
    KeelIndexer,
)
from vllm.keel.models.deepseek_v41.engram import _engram_l1_max_ctas
from vllm.keel.models.deepseek_v41.mla_kernels import (
    CTX_FP8_BLK128,
    Sm90NativeSparseMlaBackend,
)

H_MODEL = 5120
Q_LORA = 1280
KV_LORA = 512
HEAD_DIM = 192
NOPE_DIM = 128
RMS_EPS = 1e-6


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


requires_sm90 = pytest.mark.skipif(not _is_sm90(), reason="Requires SM90 (Hopper) GPU")
requires_4gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 4),
    reason="Requires >=4 SM90 GPUs for TP4 Indexer conditional CUDA Graph test",
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _quant_fp8_k128(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x_bf16.shape
    T_al = ((T + 127) // 128) * 128
    xf = x_bf16.float().view(T, K // 128, 128)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-10)
    scale = amax / 448.0  # [T, K//128]
    x_fp8 = (xf / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(T, K).view(torch.uint8).contiguous()
    x_sc = torch.zeros((K // 128, T_al), dtype=torch.float32, device=x_bf16.device)
    x_sc[:, :T] = scale.transpose(0, 1)
    return x_fp8, x_sc.view(torch.int32).contiguous()


def _make_cos_sin(device: torch.device, max_pos: int = 4096) -> torch.Tensor:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# mhc_k5_prequant.cuh -> attn_wqb_rope FP8 handoff + CG safety
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("use_e8m0", [True, False], ids=["prealign_e8m0", "fp32_blk128"])
@pytest.mark.parametrize("T", [17, 32, 80, 160, 320, 512])
def test_mhc_k5_from_fp8_wqb_handoff_parity_and_invalidation(T: int, use_e8m0: bool) -> None:
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15040 + T + (1000 if use_e8m0 else 0))

    x_bf16 = (torch.randn((T, H_MODEL), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    x_fp8, x_sc = _quant_fp8_k128(x_bf16)

    wk5 = (torch.randn((Q_LORA + KV_LORA, H_MODEL), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    wwqb = (torch.randn((32 * HEAD_DIM, Q_LORA), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    if use_e8m0:
        sk5_raw = torch.randint(122, 130, (Q_LORA + KV_LORA, H_MODEL // 32), dtype=torch.uint8, device=dev, generator=gen)
        wk5, sk5 = kops.attn_prealign_e8m0_k128(wk5, sk5_raw)
        swqb_raw = torch.randint(122, 130, (32 * HEAD_DIM, Q_LORA // 32), dtype=torch.uint8, device=dev, generator=gen)
        wwqb, swqb = kops.attn_prealign_e8m0_k128(wwqb, swqb_raw)
    else:
        sk5 = (torch.rand(((Q_LORA + KV_LORA) // 128, H_MODEL // 128), dtype=torch.float32, device=dev, generator=gen) * 0.05 + 0.01).contiguous()
        swqb = (torch.rand(((32 * HEAD_DIM) // 128, Q_LORA // 128), dtype=torch.float32, device=dev, generator=gen) * 0.05 + 0.01).contiguous()

    q_nw = (torch.randn((Q_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((KV_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    pos = torch.arange(T, device=dev, dtype=torch.int64)
    cos_sin = _make_cos_sin(dev)

    # Fused path: mhc_attn_k5_from_fp8 publishes qr K128 FP8 handoff -> attn_wqb_rope consumes it!
    qr_fused, _ = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS)
    q_fused = kops.attn_wqb_rope(qr_fused, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)

    # Unfused reference: clone() creates a distinct TensorImpl so WQB quantizes qr_ref from BF16.
    qr_ref = qr_fused.clone()
    q_ref = kops.attn_wqb_rope(qr_ref, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    torch.cuda.synchronize(dev)

    assert torch.equal(q_fused, q_ref), (
        f"mhc_k5 -> WQB handoff mismatch (T={T}, e8m0={use_e8m0}): "
        f"max_diff={(q_fused.float() - q_ref.float()).abs().max().item():.4e}"
    )

    # In-place mutation safety: modifying qr_fused in place must invalidate handoff via version counter.
    qr_mut, _ = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS)
    qr_mut.mul_(1.25)
    q_after_mut = kops.attn_wqb_rope(qr_mut, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    q_fresh = kops.attn_wqb_rope(qr_mut.clone(), wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    torch.cuda.synchronize(dev)
    assert torch.equal(q_after_mut, q_fresh), f"In-place mutation did not invalidate handoff (T={T})"


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [80, 320, 512])
def test_mhc_k5_wqb_handoff_cuda_graph_50_replays(T: int) -> None:
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15049 + T)

    x_bf16 = (torch.randn((T, H_MODEL), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    x_fp8, x_sc = _quant_fp8_k128(x_bf16)
    wk5 = (torch.randn((Q_LORA + KV_LORA, H_MODEL), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sk5_raw = torch.randint(122, 130, (Q_LORA + KV_LORA, H_MODEL // 32), dtype=torch.uint8, device=dev, generator=gen)
    wk5, sk5 = kops.attn_prealign_e8m0_k128(wk5, sk5_raw)
    wwqb = (torch.randn((32 * HEAD_DIM, Q_LORA), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    swqb_raw = torch.randint(122, 130, (32 * HEAD_DIM, Q_LORA // 32), dtype=torch.uint8, device=dev, generator=gen)
    wwqb, swqb = kops.attn_prealign_e8m0_k128(wwqb, swqb_raw)
    q_nw = (torch.randn((Q_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((KV_LORA,), device=dev, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    pos = torch.arange(T, device=dev, dtype=torch.int64)
    cos_sin = _make_cos_sin(dev)

    # Eager warmup on default stream (also verifies qr_static_streams doesn't poison cap_stream!)
    for _ in range(3):
        qr_e, _ = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS)
        q_e = kops.attn_wqb_rope(qr_e, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    torch.cuda.synchronize(dev)
    q_ref = q_e.clone()

    cap_stream = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=cap_stream):
        qr_g, _ = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, wk5, sk5, q_nw, kv_nw, RMS_EPS)
        q_g = kops.attn_wqb_rope(qr_g, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    cap_stream.synchronize()

    g.replay()
    torch.cuda.synchronize(dev)
    q_first = q_g.clone()
    assert torch.equal(q_first, q_ref), f"CG mismatch vs eager (T={T})"

    for _ in range(50):
        g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(q_g, q_first), f"CG 50-replay drift (T={T})"


# ---------------------------------------------------------------------------
# SparseMLA fp8_only=True and zero-memset tail zeroing
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize(
    "mode,long_kv,B,r",
    [
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 17, 1),
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 40, 1),
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C2, 80, 1),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 16, 5),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 32, 5),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 64, 5),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 32, 5),
        (ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 10, 16),
    ],
)
def test_sparse_mla_zero_memset_tail_scales_and_fp8_only_kwarg(
    mode: int, long_kv: int, B: int, r: int
) -> None:
    """Verify CTA-(0,0,0) zeroes padded K128 tail scales without cudaMemset2DAsync and per-call fp8_only works."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    dev = torch.device("cuda:0")
    T = B * r
    T_al = ((T + 127) // 128) * 128
    g_local = 2  # TP4: 8 groups / 4 = 2 local groups, 64 local heads * 128 = 8192
    o_lora_rank = 1024
    row_width = g_local * 4096
    k_chunks = row_width // 128

    kwargs, out_bf16, _ = _build_sparse_mla_case(
        device=dev,
        tp_size=4,
        mode=mode,
        long_kv=long_kv,
        num_requests=B,
        rows_per_req=r,
        ctx_len=4096,
        populate_data=True,
        seed=15050 + T + mode * 17 + long_kv * 7,
    )

    # 1. Explicit out_fp8_scales poisoned with NaN (0x7fc00000) before dispatch -> tail [T, T_al) MUST be 0!
    out_fp8 = torch.empty((T, row_width), dtype=torch.uint8, device=dev)
    out_scales = torch.full((k_chunks, T_al), 0x7FC00000, dtype=torch.int32, device=dev)
    backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)
    assert backend.supports_fp8_only_kwarg is True
    assert backend.fp8_only is False

    # Direct ops call with explicit poisoned scale buffer to test CTA (0,0,0) tail zeroing
    swa_meta = kwargs["swa_metadata"]
    ws = torch.zeros((16 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    # Run via backend._dispatch(fp8_only=True) -> WO_AB handoff vs backend._dispatch(fp8_only=False) -> BF16 WO_AB!
    out_raw = torch.empty_like(out_bf16)
    out_fp8_key = torch.full_like(out_bf16, 123.0)  # sentinel: fp8_only must NOT overwrite out_bf16!

    kw_raw = dict(kwargs, output=out_raw)
    kw_fp8 = dict(kwargs, output=out_fp8_key)

    backend_raw = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
    backend_raw._dispatch(**kw_raw)

    gen = torch.Generator(device=dev).manual_seed(15051 + T)
    wa = (torch.randn((g_local * o_lora_rank, 4096), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sa_raw = torch.randint(122, 130, (g_local * o_lora_rank, 4096 // 32), dtype=torch.uint8, device=dev, generator=gen)
    wa, sa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa, sa_raw)
    wa3 = wa.view(g_local, o_lora_rank, 4096)
    wb = (torch.randn((H_MODEL, g_local * o_lora_rank), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sb_raw = torch.randint(122, 130, (H_MODEL, (g_local * o_lora_rank) // 32), dtype=torch.uint8, device=dev, generator=gen)
    wb, sb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb, sb_raw)

    y_ref = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out_raw, wa3, sa, wb, sb, False, True)
    backend._dispatch(**kw_fp8, fp8_only=True)
    y_fp8 = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out_fp8_key, wa3, sa, wb, sb, False, True)
    torch.cuda.synchronize(dev)

    # Sentinel proves CTX_FP8_BLK128 skipped BF16 stores!
    assert torch.all(out_fp8_key == 123.0), f"fp8_only=True unexpectedly wrote BF16 output (T={T})"
    assert _cos_sim(y_fp8, y_ref) >= 0.9995, (
        f"fp8_only WO_AB parity too low (mode={mode}, lk={long_kv}, T={T}): cos={_cos_sim(y_fp8, y_ref):.6f}"
    )

    # Also explicitly verify poisoned tail scales [T, T_al) become 0 via sparse_mla_forward!
    if T % 128 != 0:
        out_scales.fill_(0x7FC00000)
        packed_pos = kwargs.get("topk_positions")
        packed_cnt = kwargs.get("topk_counts")
        if packed_pos is None and kwargs.get("topk_indices") is not None:
            packed_pos, packed_cnt = backend._pack_topk(kwargs["topk_indices"], T)
        hist_begin, hist_end = backend._resolve_valid_range(swa_meta, kwargs["layer_group"])
        mla_cache = kwargs["mla_cache"]
        latent_stride = (
            int(mla_cache.stride(0))
            if (mla_cache is not None and mla_cache.ndim == 2)
            else (int(mla_cache.shape[1] * mla_cache.shape[2]) if mla_cache is not None else 0)
        )
        ops.sparse_mla_forward(
            mode=mode,
            long_kv=long_kv,
            tp=4,
            ctx_form=CTX_FP8_BLK128,
            max_rows=T,
            max_visible=2048,
            q=kwargs["q"],
            sink=kwargs["attn_sink"],
            rope=kwargs["rope"],
            query_spans=swa_meta.query_spans,
            row_requests=swa_meta.row_requests,
            swa_hist_rings=kwargs["swa_cache"],
            swa_hist_slot_ids=swa_meta.req_slot_ids,
            swa_hist_valid_begin=hist_begin,
            swa_hist_valid_end=hist_end,
            swa_curr_rings=kwargs["swa_cache"],
            swa_curr_slot_ids=swa_meta.req_slot_ids,
            swa_hist_cap=int(swa_meta.swa_ring_cap),
            swa_curr_cap=int(swa_meta.swa_ring_cap),
            swa_hist_stride_bytes=int(swa_meta.swa_ring_stride_bytes),
            swa_curr_stride_bytes=int(swa_meta.swa_ring_stride_bytes),
            page_table=swa_meta.page_table,
            page_counts=swa_meta.page_counts,
            committed_tokens=swa_meta.committed_tokens,
            tokens_per_page=64 if long_kv == ops.LONG_KV_C1 else 32,
            latent_cache=mla_cache,
            latent_page_stride_bytes=latent_stride,
            topk_positions=packed_pos,
            topk_counts=packed_cnt,
            query_tiles=swa_meta.query_tiles if mode == ops.MLA_MODE_PREFILL else None,
            device_rows=swa_meta.device_rows,
            device_requests=swa_meta.device_requests,
            workspace=ws,
            out_bf16=out_bf16,
            out_fp8=out_fp8,
            out_fp8_scales=out_scales,
        )
        torch.cuda.synchronize(dev)
        assert torch.all(out_scales[:, T:] == 0), (
            f"CTA-(0,0,0) tail-scale zeroing left non-zero tail for mode={mode}, lk={long_kv}, T={T}"
        )


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [1, 4, 16, 17, 20, 32])
def test_small_t_handoff_parity(T: int) -> None:
    """Check BF16 output on both sides of the TP4 dual-output threshold."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    dev = torch.device("cuda:0")
    kwargs, out_dual, _ = _build_sparse_mla_case(
        device=dev,
        tp_size=4,
        mode=ops.MLA_MODE_DECODE,
        long_kv=ops.LONG_KV_C1,
        num_requests=T,
        rows_per_req=1,
        ctx_len=4096,
        populate_data=True,
        seed=15059 + T,
    )
    out_raw = torch.empty_like(out_dual)
    be_raw = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
    be_dual = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=False)

    be_raw._dispatch(**dict(kwargs, output=out_raw))
    be_dual._dispatch(**dict(kwargs, output=out_dual))
    torch.cuda.synchronize(dev)

    if T <= 16:
        assert torch.equal(out_dual, out_raw)
    assert _cos_sim(out_dual, out_raw) >= 0.99999


def test_attention_policy_guards() -> None:
    """Verify _can_use_mla_fp8_only guard, C2 TP4 threshold 4096, and can_overlap_indexer <= 512."""
    idx_src = inspect.getsource(KeelIndexer)
    attn_src = inspect.getsource(KeelDeepSeekV41Attention)
    assert "4096" in idx_src
    assert "<= 512" in attn_src

    # Test _can_use_mla_fp8_only boundary conditions using a minimal stub object.
    dummy = types.SimpleNamespace(
        use_native_sm90=True,
        mla_backend=types.SimpleNamespace(supports_fp8_only_kwarg=True),
        tp_size=4,
        padded_heads=32,
        n_local_heads=32,
        n_heads=128,
        head_dim=128,
        n_groups=4,
        n_local_groups=1,
        o_lora_rank=2048,
        _small_t_wo_a=(object(), object()),
        _small_t_wo_b=(object(), object()),
        wo_a=object(),
        wo_b=object(),
        _prealigned_k128_wo=True,
        _should_use_native_wo=lambda n: True,
        _row_major_fp8_pair=lambda m, k: (object(), object()),
    )
    if torch.cuda.is_available() and ops.has_native_attn_proj():
        t_ok = torch.empty((32, 4096), dtype=torch.bfloat16, device="cuda:0")
        assert KeelDeepSeekV41Attention._can_use_mla_fp8_only(dummy, 32, t_ok) is True
        assert KeelDeepSeekV41Attention._can_use_mla_fp8_only(dummy, 16, t_ok[:16]) is False
        # Sliced non-zero storage_offset (mixed batch) must return False!
        assert KeelDeepSeekV41Attention._can_use_mla_fp8_only(dummy, 20, t_ok[4:24]) is False
        dummy.tp_size = 2
        assert KeelDeepSeekV41Attention._can_use_mla_fp8_only(dummy, 32, t_ok) is False


# ---------------------------------------------------------------------------
# Indexer max_rows_per_req bounds + TP4 1M-CG conditional waves + WQB/WO cliffs
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("B", [65, 80, 100, 120])
def test_indexer_k3_divisible_by_5_max_rows_per_req(B: int) -> None:
    """Verify K=3 (r=4) batches with T % 5 == 0 no longer misclassify as HasRow4=true."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    r = 4
    T = B * r
    assert T % 5 == 0
    rows_per_page = 64
    num_pages = 256
    L_vis = 8192

    gen = torch.Generator(device=dev).manual_seed(15090 + B)
    q_quant = (torch.randn((T, 32, 64), device=dev, generator=gen, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    q_scale = torch.full((T, 32), 0x3F800000, dtype=torch.int32, device=dev)
    weights = torch.rand((T, 32), dtype=torch.float32, device=dev, generator=gen) * 0.05
    k_cache = torch.empty((num_pages, rows_per_page, 68), dtype=torch.uint8, device=dev)
    k_cache[:, :, :64] = (torch.randn((num_pages, rows_per_page, 64), device=dev, generator=gen, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    k_cache[:, :, 64:68] = torch.full((num_pages, rows_per_page, 1), 0x3F800000, dtype=torch.int32, device=dev).view(torch.uint8)
    pt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, num_pages).contiguous()
    row_req = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(r).contiguous()
    limits = torch.full((T,), L_vis, dtype=torch.int32, device=dev)
    ws = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    # Explicit max_rows_per_req=4 vs auto fallback max_rows_per_req=0 vs r=5 vs single-row reference (B_ref=T, r=1)
    topk_exp = torch.empty((T, 512), dtype=torch.int32, device=dev)
    topk_auto = torch.empty((T, 512), dtype=torch.int32, device=dev)
    topk_r5 = torch.empty((T, 512), dtype=torch.int32, device=dev)
    topk_r1 = torch.empty((T, 512), dtype=torch.int32, device=dev)

    kops.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, pt, row_req, limits,
        topk_exp, None, rows_per_page, 8, L_vis, ws, None, None, False, 4,
    )
    kops.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, pt, row_req, limits,
        topk_auto, None, rows_per_page, 8, L_vis, ws, None, None, False, 0,
    )
    kops.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, pt, row_req, limits,
        topk_r5, None, rows_per_page, 8, L_vis, ws, None, None, False, 5,
    )
    pt_r1 = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(T, num_pages).contiguous()
    row_req_r1 = torch.arange(T, dtype=torch.int32, device=dev)
    kops.indexer_full_scan(
        q_quant, q_scale, weights, k_cache, pt_r1, row_req_r1, limits,
        topk_r1, None, rows_per_page, 8, L_vis, ws, None, None, False, 1,
    )
    torch.cuda.synchronize(dev)

    assert torch.equal(topk_exp, topk_auto), f"Auto max_rows_per_req=0 mismatch at B={B} (T={T})"
    assert torch.equal(topk_exp, topk_r5), f"r=4 vs r=5 mr5 mismatch at B={B} (T={T})"
    overlaps = [len(set(topk_exp[i].tolist()) & set(topk_r1[i].tolist())) / 512.0 for i in range(T)]
    assert min(overlaps) >= 0.995, f"r=4 vs r=1 set overlap too low at B={B}: min={min(overlaps):.4f}"


def _tp4_cond_wave_worker(rank: int, tp_size: int, q_in: mp.Queue, q_out: mp.Queue) -> None:
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    kops = torch.ops.keel_deepseek_v41
    h = kops.indexer_tp_create(rank, tp_size, 2048)
    blob = kops.indexer_tp_export_blob(h)
    q_out.put((rank, blob.numpy().tobytes()))
    all_blobs = torch.frombuffer(bytearray(q_in.get()), dtype=torch.uint8).clone()
    kops.indexer_tp_import_blobs(h, all_blobs)
    try:
        for is_source, rows_per_page in ((False, 32), (True, 64)):
            B, r = (64, 5) if is_source else (80, 4)
            T = B * r
            num_phys_pages = 8192
            max_pages_1m = 16384
            gen = torch.Generator(device=dev).manual_seed(15095 + T + (100 if is_source else 0))
            q_quant = torch.randint(0, 255, (T, 32, 64), dtype=torch.uint8, device=dev, generator=gen)
            q_scale = torch.full((T, 32), 0x7F7F7F7F, dtype=torch.int32, device=dev)
            weights = torch.rand((T, 32), dtype=torch.float32, device=dev, generator=gen) * 0.05
            k_cache = torch.randint(0, 255, (num_phys_pages, rows_per_page, 68), dtype=torch.uint8, device=dev, generator=gen)
            pt = torch.full((B + 1, max_pages_1m), -1, dtype=torch.int32, device=dev)
            pt[:B, :num_phys_pages] = torch.arange(num_phys_pages, dtype=torch.int32, device=dev).unsqueeze(0)
            row_req = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(r)
            limits = torch.full((T,), 16384 // (1 if is_source else 2), dtype=torch.int32, device=dev)
            topk_out = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cand_out = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_source else None
            pos_out = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cnt_out = torch.empty((T,), dtype=torch.int32, device=dev)
            ws = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device=dev)
            max_vis_hint = max_pages_1m * rows_per_page

            for _ in range(2):
                kops.indexer_full_scan_tp_sharded(
                    h, q_quant, q_scale, weights, k_cache, pt, row_req, limits,
                    topk_out, cand_out, rows_per_page, 8, max_vis_hint, ws, pos_out, cnt_out, False, r,
                )
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                kops.indexer_full_scan_tp_sharded(
                    h, q_quant, q_scale, weights, k_cache, pt, row_req, limits,
                    topk_out, cand_out, rows_per_page, 8, max_vis_hint, ws, pos_out, cnt_out, False, r,
                )
            torch.cuda.synchronize()

            for L_tok in (12288, 16384, 65536, 131072, 262144, 524288, 16384):
                L_vis = L_tok // (1 if is_source else 2)
                limits.fill_(L_vis)
                topk_ref = torch.empty_like(topk_out)
                cand_ref = torch.empty_like(cand_out) if is_source else None
                kops.indexer_full_scan_tp_sharded(
                    h, q_quant, q_scale, weights, k_cache, pt, row_req, limits,
                    topk_ref, cand_ref, rows_per_page, 8, max_vis_hint, ws, None, None, False, r,
                )
                torch.cuda.synchronize()
                topk_out.fill_(-99)
                if is_source:
                    cand_out.fill_(-99)
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(topk_out, topk_ref), f"Rank {rank} topk mismatch src={is_source} L={L_tok}"
                if is_source:
                    assert torch.equal(cand_out, cand_ref), f"Rank {rank} cand mismatch src={is_source} L={L_tok}"
    finally:
        kops.indexer_tp_close(h)


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_indexer_tp4_1m_cg_conditional_waves_up_to_512k() -> None:
    ctx = mp.get_context("spawn")
    tp_size = 4
    qs_in = [ctx.Queue() for _ in range(tp_size)]
    q_out = ctx.Queue()
    procs = [ctx.Process(target=_tp4_cond_wave_worker, args=(r, tp_size, qs_in[r], q_out)) for r in range(tp_size)]
    for p in procs:
        p.start()
    blobs = [None] * tp_size
    for _ in range(tp_size):
        r, b = q_out.get()
        blobs[r] = b
    all_b = b"".join(blobs)
    for r in range(tp_size):
        qs_in[r].put(all_b)
    for p in procs:
        p.join()
        assert p.exitcode == 0


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [260, 320, 384])
def test_wqb_128x128_boundary_parity_and_cg(T: int) -> None:
    """Verify WQB T=257..384 128x128 tile parity vs FP32 reference and CUDA Graph determinism."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15091 + T)
    qr = (torch.randn((T, Q_LORA), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    wwqb_f = (torch.randn((32 * HEAD_DIM, Q_LORA), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    swqb = (torch.rand(((32 * HEAD_DIM) // 128, Q_LORA // 128), dtype=torch.float32, device=dev, generator=gen) * 0.05 + 0.01).contiguous()
    pos = torch.zeros((T,), device=dev, dtype=torch.int64)
    cos_sin = _make_cos_sin(dev)

    # Reference at pos=0 (RoPE is identity at pos=0: cos=1, sin=0)
    w_deq = (wwqb_f.float().view(48, 128, Q_LORA // 128, 128) * swqb.view(48, 1, Q_LORA // 128, 1)).reshape(32 * HEAD_DIM, Q_LORA)
    q_ref = (qr.float() @ w_deq.t()).view(T, 32, HEAD_DIM)

    q_got = kops.attn_wqb_rope(qr, wwqb_f, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    torch.cuda.synchronize(dev)
    assert _cos_sim(q_got, q_ref) >= 0.999

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        q_cg = kops.attn_wqb_rope(qr, wwqb_f, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(q_cg, q_got)


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize("T", [17, 20, 32, 40, 64])
def test_wo_a_streamk_64cta_boundary_parity_and_cg(T: int) -> None:
    """Verify WO_A T=17..64 64-CTA Stream-K parity vs FP32 reference and CUDA Graph determinism."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15092 + T)
    attn_out_2d = (torch.randn((T, 4096), device=dev, generator=gen) * 0.2).to(torch.bfloat16)
    attn_out = attn_out_2d.view(T, 32, 128).contiguous()
    wa = (torch.randn((2048, 4096), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sa = (torch.rand((16, 32), dtype=torch.float32, device=dev, generator=gen) * 0.05 + 0.01).contiguous()
    wa3 = wa.unsqueeze(0).contiguous()
    sa3 = sa.unsqueeze(0).contiguous()
    wb = (torch.randn((H_MODEL, 2048), device=dev, generator=gen) * 0.1).to(torch.float8_e4m3fn)
    sb = (torch.rand((H_MODEL // 128, 16), dtype=torch.float32, device=dev, generator=gen) * 0.05 + 0.01).contiguous()

    wa_deq = (wa.float().view(16, 128, 32, 128) * sa.view(16, 1, 32, 1)).reshape(2048, 4096)
    wb_deq = (wb.float().view(H_MODEL // 128, 128, 16, 128) * sb.view(H_MODEL // 128, 1, 16, 1)).reshape(H_MODEL, 2048)
    y_ref = (attn_out_2d.float() @ wa_deq.t()) @ wb_deq.t()

    y_got = kops.attn_wo_ab_small_t(attn_out, wa3, sa3, wb, sb, False, True)
    torch.cuda.synchronize(dev)
    assert _cos_sim(y_got, y_ref) >= 0.9985, f"WO_AB T={T} cos={_cos_sim(y_got, y_ref):.6f}"

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cg = kops.attn_wo_ab_small_t(attn_out, wa3, sa3, wb, sb, False, True)
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(y_cg, y_got)


# ---------------------------------------------------------------------------
# Engram Static CUDA Graph Direct-FP8 + Layer-1 max_ctas throttling
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize(
    "T,n_active",
    [(1, 1), (5, 3), (16, 15), (80, 80), (80, 37), (160, 160), (320, 211), (512, 512)],
)
def test_engram_direct_fp8_pinned_dynamic_parity_and_cg(T: int, n_active: int) -> None:
    """Verify engram_wait_and_packed_to_fp8_k128_pinned + prequant wkv bit-exact parity & dynamic CG."""
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

    kops = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    C, HD, BPH = 8, 256, 264
    K, N = C * HD, 2048
    T_cap = 512
    T_al = ((T + 127) // 128) * 128

    torch.manual_seed(15080 + T + n_active)
    packed_pin = torch.empty((2, T_cap, C, BPH), dtype=torch.uint8, pin_memory=True)
    packed_pin[:, :, :, :256] = (torch.randn((2, T_cap, C, HD), dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    packed_pin[:, :, :, 256:264] = torch.randint(120, 128, (2, T_cap, C, 8), dtype=torch.uint8)
    mask_pin = torch.randint(0, 2, (T_cap,), dtype=torch.uint8, pin_memory=True)
    ready_pin = torch.tensor([1, 1], dtype=torch.int32, pin_memory=True)
    target_seq = torch.tensor([1], dtype=torch.int32, device=dev)
    num_active_dev = torch.tensor([n_active], dtype=torch.int32, device=dev)

    w_fp8 = (torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn)
    w_scale = torch.ones((N // 128, K // 128), device=dev, dtype=torch.float32) * 0.05

    # Reference BF16 path
    out_bf16 = torch.empty((T, K), device=dev, dtype=torch.bfloat16)
    out_mask_ref = torch.full((T,), 7, device=dev, dtype=torch.uint8)
    out_kv_ref = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
    kops.engram_wait_and_dequant_pinned(
        packed_pin, mask_pin, ready_pin, target_seq, num_active_dev, out_bf16, out_mask_ref, HD, 1
    )
    kops.engram_wkv_fp8_linear(out_bf16, w_fp8, w_scale, out_kv_ref, 48)

    # New Direct-FP8 path (with poisoned scales tail to verify CTA-0 zeroing!)
    x_fp8 = torch.empty((T, K), device=dev, dtype=torch.float8_e4m3fn)
    x_sc = torch.full((K // 128, T_al), float("nan"), device=dev, dtype=torch.float32)
    out_mask_new = torch.full((T,), 9, device=dev, dtype=torch.uint8)
    out_kv_new = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
    kops.engram_wait_and_packed_to_fp8_k128_pinned(
        packed_pin, mask_pin, ready_pin, target_seq, num_active_dev, x_fp8, x_sc, out_mask_new, HD, 1
    )
    kops.engram_wkv_fp8_linear_prequant(x_fp8, x_sc, w_fp8, w_scale, out_kv_new, 48)
    torch.cuda.synchronize(dev)

    assert torch.equal(out_mask_new, out_mask_ref), f"Engram mask mismatch (T={T}, n_active={n_active})"
    assert torch.all(out_mask_new[n_active:] == 0)
    if T < T_al:
        assert torch.all(x_sc[:, T:] == 0.0), f"Engram tail scales not zeroed (T={T}, T_al={T_al})"
    assert torch.equal(out_kv_new, out_kv_ref), (
        f"Engram Direct-FP8 mismatch (T={T}, n_active={n_active}): "
        f"max_diff={(out_kv_new.float() - out_kv_ref.float()).abs().max().item():.4e}"
    )

    # Capture CUDA Graph and replay with a dynamically changed num_active_dev!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kops.engram_wait_and_packed_to_fp8_k128_pinned(
            packed_pin, mask_pin, ready_pin, target_seq, num_active_dev, x_fp8, x_sc, out_mask_new, HD, 1
        )
        kops.engram_wkv_fp8_linear_prequant(x_fp8, x_sc, w_fp8, w_scale, out_kv_new, 48)

    new_active = max(1, n_active // 2)
    num_active_dev.fill_(new_active)
    g.replay()
    kops.engram_wait_and_dequant_pinned(
        packed_pin, mask_pin, ready_pin, target_seq, num_active_dev, out_bf16, out_mask_ref, HD, 1
    )
    kops.engram_wkv_fp8_linear(out_bf16, w_fp8, w_scale, out_kv_ref, 48)
    torch.cuda.synchronize(dev)
    assert torch.equal(out_mask_new, out_mask_ref)
    assert torch.equal(out_kv_new, out_kv_ref)


def test_engram_l1_max_ctas_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", raising=False)
    assert _engram_l1_max_ctas(0) == 0
    assert _engram_l1_max_ctas(1) == 64
    assert _engram_l1_max_ctas(15) == 64
    assert _engram_l1_max_ctas(16) == 48
    assert _engram_l1_max_ctas(32) == 48
    assert _engram_l1_max_ctas(63) == 48
    assert _engram_l1_max_ctas(64) == 48
    assert _engram_l1_max_ctas(320) == 48
    assert _engram_l1_max_ctas(512) == 48

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", "32")
    assert _engram_l1_max_ctas(16) == 32
    assert _engram_l1_max_ctas(320) == 32

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_L1_MAX_CTAS", "0")
    assert _engram_l1_max_ctas(320) == 0
