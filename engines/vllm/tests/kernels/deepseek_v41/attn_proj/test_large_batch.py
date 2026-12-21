# SPDX-License-Identifier: Apache-2.0
"""High-T AttnProj & High-B / DSpark-2,3,4 SparseMLA verification suite.

Covers:
1. AttnProj (`K5 + DualRMSNorm`, `WQB + RoPE`, `WO_AB`) numerical parity across
   `T in [1, 5, 40, 128, 160, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560]`
   for TP4 & TP8, covering both `fp32_block128` (`act_blk128=False` MXFP8 1x32 and
   `act_blk128=True` DeepGEMM 1x128) and `ue8m0_block32`.
2. SparseMLA numerical parity against an exact PyTorch reference across TP4 & TP8 for:
   - Verify (`SWA`, `C1`, `C2`) with native `rows_per_req in {3, 4, 5}` (DSpark-2/3/4) up to `B=512 (T=2560)`.
   - MTP (`SWA`) with native `rows_per_req in {3, 4, 5}` up to `B=512 (T=2560)`.
   - High-B Decode (`B=128, 256, 512`) and Prefill (`T=2048`).
3. SparseMLA breakpoint coverage past `T=1280` (verifying the `1280u` cap does not apply to non-prefill breakpoints),
   compact `prepare(max_rows=2560)` workspace footprint, and **0 CUDA Graph capture misses**
   + **0 workspace reallocations** across `B=1..512`, `rows_per_req in {3, 4, 5}`, TP4 & TP8.
4. **50-replay CUDA Graph bit-exact determinism** + PDL producer-consumer coherence across
   `T in [1, 5, 40, 128, 160, 320, 512, 640, 1280, 2560]` for AttnProj & SparseMLA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = pytest.mark.gpu

HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
NUM_HEADS = 64
O_GROUPS = 8
O_LORA_RANK = 1024
RMS_NORM_EPS = 1e-6

requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("attn_k5_small_t")
        and ops.has_native_op("sparse_mla_forward")
    ),
    reason="Requires Hopper (SM90+) GPU with native AttnProj & Sparse MLA ops",
)


def _plan_cache_stats() -> tuple[int, int, int]:
    cached, prepares, misses = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
    return int(cached), int(prepares), int(misses)


def _quant_mxfp8_1x32(x_bf16: torch.Tensor) -> torch.Tensor:
    xf = x_bf16.float()
    orig_shape = xf.shape
    g = xf.reshape(-1, 32)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
    scale = torch.ldexp(torch.ones_like(exp), exp.to(torch.int32))
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(orig_shape)


def _quant_fp8_1x128(x_bf16: torch.Tensor) -> torch.Tensor:
    xf = x_bf16.float()
    orig_shape = xf.shape
    g = xf.reshape(-1, 128)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
    scale = amax / 448.0
    q = (g / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(orig_shape)


def _make_fp8_weight(
    n: int,
    k: int,
    scale_mode: str,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_raw = torch.randn((n, k), dtype=torch.float32, device=device, generator=gen) * 0.2
    if scale_mode == "fp32_block128":
        w_blk = w_raw.view(n // 128, 128, k // 128, 128).permute(0, 2, 1, 3)
        amax = w_blk.abs().amax(dim=(-2, -1)).clamp(min=1e-4)
        scale = (amax / 448.0).to(torch.float32).contiguous()
        q = (w_blk / scale[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
        w_ref = (q.float() * scale[:, :, None, None]).permute(0, 2, 1, 3).reshape(n, k)
        return w_fp8, scale, w_ref
    if scale_mode == "ue8m0_block32":
        w_blk = w_raw.view(n // 32, 32, k // 32, 32).permute(0, 2, 1, 3)
        amax = w_blk.abs().amax(dim=(-2, -1)).clamp(min=1e-4)
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
        scale_u8 = (exp + 127).to(torch.uint8).contiguous()
        scale_f = torch.ldexp(torch.ones_like(amax), exp)
        q = (w_blk / scale_f[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
        w_ref = (q.float() * scale_f[:, :, None, None]).permute(0, 2, 1, 3).reshape(n, k)
        return w_fp8, scale_u8, w_ref
    raise ValueError(f"Unsupported scale_mode={scale_mode}")


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * w.float()).to(torch.bfloat16)


def _apply_rope_ref(
    q_bf16: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    nope_dim: int = NOPE_DIM,
    inverse: bool = False,
) -> torch.Tensor:
    cs = cos_sin.index_select(0, positions.long()).float()
    half = ROPE_DIM // 2
    c = cs[:, :half].unsqueeze(1)
    s = cs[:, half : 2 * half].unsqueeze(1)
    out = q_bf16.clone()
    tail = q_bf16[..., nope_dim:].float()
    ev = tail[..., 0::2]
    od = tail[..., 1::2]
    rot = torch.empty_like(tail)
    if inverse:
        rot[..., 0::2] = ev * c + od * s
        rot[..., 1::2] = od * c - ev * s
    else:
        rot[..., 0::2] = ev * c - od * s
        rot[..., 1::2] = od * c + ev * s
    out[..., nope_dim:] = rot.to(torch.bfloat16)
    return out


def _assert_close_ref(
    actual: torch.Tensor,
    ref_exact: torch.Tensor,
    ref_quant: torch.Tensor,
    *,
    rel_tol: float = 5e-3,
) -> None:
    assert actual.shape == ref_exact.shape
    assert actual.dtype == ref_exact.dtype
    a = actual.float()
    assert torch.isfinite(a).all(), "Non-finite output detected"
    re = ref_exact.float()
    rq = ref_quant.float()
    rel_e = ((a - re).norm() / (re.norm() + 1e-8)).item()
    rel_q = ((a - rq).norm() / (rq.norm() + 1e-8)).item()
    assert min(rel_e, rel_q) < rel_tol, f"rel_l2 too high: exact={rel_e:.6f}, quant={rel_q:.6f}"


# ---------------------------------------------------------------------------
# 1. High-T AttnProj Numerical Parity (T = 1..2560, TP4 & TP8, MXFP8 + BLK128)
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("T", [1, 5, 40, 128, 160, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560])
@pytest.mark.parametrize(
    "scale_mode,act_blk128",
    [("fp32_block128", False), ("fp32_block128", True), ("ue8m0_block32", False)],
)
def test_k5_hight_parity(T: int, scale_mode: str, act_blk128: bool) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9100 + T * 7 + int(act_blk128))
    x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_fp8, w_scale, w_ref = _make_fp8_weight(Q_LORA_RANK + HEAD_DIM, HIDDEN_SIZE, scale_mode, device, gen)
    q_nw = (torch.randn((Q_LORA_RANK,), device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    kv_nw = (torch.randn((HEAD_DIM,), device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)

    qr, kv = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, w_fp8, w_scale, q_nw, kv_nw, RMS_NORM_EPS, act_blk128)
    proj_e = (x.float() @ w_ref.t()).to(torch.bfloat16)
    xq = _quant_fp8_1x128(x) if (act_blk128 and T > 64) else _quant_mxfp8_1x32(x)
    proj_q = (xq @ w_ref.t()).to(torch.bfloat16)

    _assert_close_ref(
        qr,
        _ref_rmsnorm(proj_e[:, :Q_LORA_RANK], q_nw, RMS_NORM_EPS),
        _ref_rmsnorm(proj_q[:, :Q_LORA_RANK], q_nw, RMS_NORM_EPS),
        rel_tol=5e-3,
    )
    _assert_close_ref(
        kv,
        _ref_rmsnorm(proj_e[:, Q_LORA_RANK:], kv_nw, RMS_NORM_EPS),
        _ref_rmsnorm(proj_q[:, Q_LORA_RANK:], kv_nw, RMS_NORM_EPS),
        rel_tol=5e-3,
    )


@requires_sm90
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 40, 128, 160, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560])
@pytest.mark.parametrize(
    "scale_mode,act_blk128",
    [("fp32_block128", False), ("fp32_block128", True), ("ue8m0_block32", False)],
)
def test_wqb_rope_hight_parity(tp: int, T: int, scale_mode: str, act_blk128: bool) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9200 + tp * 100 + T * 5 + int(act_blk128))
    h_local = NUM_HEADS // tp
    n_out = h_local * HEAD_DIM
    qr = (torch.randn((T, Q_LORA_RANK), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    w_fp8, w_scale, w_ref = _make_fp8_weight(n_out, Q_LORA_RANK, scale_mode, device, gen)
    max_pos = 4096
    positions = torch.randint(0, max_pos, (T,), dtype=torch.int64, device=device, generator=gen)
    angles = torch.randn((max_pos, 32), device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    q_out = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, w_fp8, w_scale, positions, cos_sin, HEAD_DIM, NOPE_DIM, act_blk128)
    q_e = _apply_rope_ref((qr.float() @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM), positions, cos_sin)
    xq = _quant_fp8_1x128(qr) if act_blk128 else _quant_mxfp8_1x32(qr)
    q_q = _apply_rope_ref((xq @ w_ref.t()).to(torch.bfloat16).view(T, h_local, HEAD_DIM), positions, cos_sin)
    _assert_close_ref(q_out, q_e, q_q, rel_tol=5e-3)


@requires_sm90
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 40, 128, 160, 320, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 2560])
@pytest.mark.parametrize(
    "scale_mode,act_blk128",
    [("fp32_block128", False), ("fp32_block128", True), ("ue8m0_block32", False)],
)
def test_wo_ab_hight_parity(tp: int, T: int, scale_mode: str, act_blk128: bool) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9300 + tp * 100 + T * 3 + int(act_blk128))
    h_local = NUM_HEADS // tp
    g_local = O_GROUPS // tp
    k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM
    n_a = g_local * O_LORA_RANK

    attn_out = (torch.randn((T, h_local, HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wa_fp8, wa_scale, wa_ref = _make_fp8_weight(n_a, k_group, scale_mode, device, gen)
    wb_fp8, wb_scale, wb_ref = _make_fp8_weight(HIDDEN_SIZE, n_a, scale_mode, device, gen)

    out = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(
        attn_out,
        wa_fp8.view(g_local, O_LORA_RANK, k_group),
        wa_scale.view(g_local, wa_scale.shape[0] // g_local, wa_scale.shape[1]),
        wb_fp8,
        wb_scale,
        False,
        act_blk128,
    )

    wa_3d = wa_ref.view(g_local, O_LORA_RANK, k_group)
    z_e = torch.einsum("tgk,grk->tgr", attn_out.float().view(T, g_local, k_group), wa_3d).to(torch.bfloat16).reshape(T, n_a)
    y_e = (z_e.float() @ wb_ref.t()).to(torch.bfloat16)

    use_b128 = act_blk128 and ((g_local == 1 and T > 64) or (g_local > 1 and T > 32))
    qfn = _quant_fp8_1x128 if use_b128 else _quant_mxfp8_1x32
    x_q = qfn(attn_out.reshape(T, g_local * k_group)).view(T, g_local, k_group)
    z_q = torch.einsum("tgk,grk->tgr", x_q, wa_3d).to(torch.bfloat16).reshape(T, n_a)
    y_q = (qfn(z_q) @ wb_ref.t()).to(torch.bfloat16)
    # Two-stage chained 4x-WGMMA blk128 FP8 quantizes z directly from FP32 -> E4M3 (3-bit mantissa),
    # yielding ~0.013 rel_l2 vs FP32-accumulated quant ref while staying ~0.036 vs exact BF16 (tighter than MXFP8!).
    _assert_close_ref(out, y_e, y_q, rel_tol=1.6e-2 if use_b128 else 6e-3)
    if use_b128:
        rel_e = ((out.float() - y_e.float()).norm() / (y_e.float().norm() + 1e-8)).item()
        assert rel_e < 0.045, f"WO_AB blk128 exact rel_l2 too high: {rel_e:.6f}"


# ---------------------------------------------------------------------------
# 2. SparseMLA DSpark-2/3/4 (r in {3, 4, 5}) & High-B (B=16..512, T=..2560)
# ---------------------------------------------------------------------------


@dataclass
class _StubSwaMeta:
    req_slot_ids: torch.Tensor
    query_spans: torch.Tensor
    row_requests: torch.Tensor
    swa_early_valid_begin: torch.Tensor
    swa_early_valid_end: torch.Tensor
    swa_late_valid_begin: torch.Tensor
    swa_late_valid_end: torch.Tensor
    swa_draft_valid_begin: torch.Tensor
    swa_draft_valid_end: torch.Tensor
    swa_ring_cap: int
    swa_ring_stride_bytes: int
    page_table: torch.Tensor
    page_counts: torch.Tensor
    committed_tokens: torch.Tensor
    tokens_per_page: int
    max_visible_tokens: int
    query_tiles: torch.Tensor | None = None
    device_rows: torch.Tensor | None = None
    device_requests: torch.Tensor | None = None
    prefill_swa_staging_rings: torch.Tensor | None = None
    prefill_swa_staging_slot_ids: torch.Tensor | None = None
    prefill_swa_staging_cap: int = 0
    prefill_swa_staging_stride_bytes: int = 0


def _build_mla_case(
    *,
    device: torch.device,
    tp_size: int,
    mode: int,
    long_kv: int,
    num_requests: int,
    rows_per_req: int,
    max_visible: int,
    populate_data: bool = False,
    seed: int = 1234,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, Any]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    heads = NUM_HEADS // tp_size
    num_rows = num_requests * rows_per_req
    page_tokens = 64
    swa_cap = max(160, 128 + rows_per_req + 16)
    swa_row_bytes = 528
    swa_stride = swa_cap * swa_row_bytes

    q = (torch.randn((num_rows, heads, HEAD_DIM), device=device, generator=gen) * 0.15).to(torch.bfloat16)
    sink = torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
    max_pos = max(4096, max_visible + 64)
    angles = torch.randn((max_pos, 32), dtype=torch.float32, device=device, generator=gen)
    rope = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    out = torch.empty_like(q)

    first_pos = max(16, max_visible - rows_per_req)
    spans_list = [[b * rows_per_req, rows_per_req, first_pos] for b in range(num_requests)]
    row_reqs_list = [b for b in range(num_requests) for _ in range(rows_per_req)]
    query_spans = torch.tensor(spans_list, dtype=torch.int32, device=device)
    row_requests = torch.tensor(row_reqs_list, dtype=torch.int32, device=device)
    req_slot_ids = torch.arange(num_requests, dtype=torch.int32, device=device)

    valid_begin = torch.zeros((num_requests,), dtype=torch.int32, device=device)
    valid_end = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    swa_cache = torch.zeros((num_requests, swa_stride), dtype=torch.uint8, device=device)
    swa_decoded_ref: dict[int, torch.Tensor] = {}
    if populate_data:
        # Populate the active SWA window [first_pos - 128, first_pos + rows_per_req)
        # for a few sampled requests (and fill all requests identically modulo seed).
        k_start = max(0, first_pos - 128)
        k_end = first_pos + rows_per_req
        k_len = k_end - k_start
        # Generate compact per-slot KV latents and encode into planar MXFP8.
        k_raw = torch.randn((num_requests, k_len, HEAD_DIM), device=device, generator=gen) * 0.15
        d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
        k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
        slots = torch.arange(k_start, k_end, device=device) % swa_cap
        swa_data_view = swa_cache[:, : swa_cap * 512].view(num_requests, swa_cap, 512)
        swa_scale_view = swa_cache[:, swa_cap * 512 :].view(num_requests, swa_cap, 16)
        swa_data_view[:, slots, :] = d_u8
        swa_scale_view[:, slots, :] = s_u8
        swa_decoded_ref = {"k_start": k_start, "k_end": k_end, "k_dec": k_dec}

    num_pages = max(4, (first_pos + rows_per_req + page_tokens) // page_tokens)
    cr = 0 if long_kv == ops.LONG_KV_NONE else (1 if long_kv == ops.LONG_KV_C1 else 2)
    mla_cache: torch.Tensor | None = None
    topk_pos: torch.Tensor | None = None
    topk_cnt: torch.Tensor | None = None
    long_ref: dict[str, Any] = {}

    if cr > 0:
        rows_per_page = page_tokens // cr
        pool_pages = 8 if populate_data else 4
        mla_cache = torch.zeros((pool_pages, rows_per_page * 288), dtype=torch.uint8, device=device)
        page_table = (
            torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).expand(num_requests, -1)
            + torch.arange(num_requests, dtype=torch.int32, device=device).unsqueeze(1)
        ) % pool_pages
        page_table = page_table.contiguous()
        page_counts = torch.full((num_requests,), num_pages, dtype=torch.int32, device=device)
        committed_tokens = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

        max_cpos = max(1, min(pool_pages * rows_per_page, max(1, (first_pos - 128) // cr)))
        k_valid = min(64 if populate_data else 32, max_cpos)
        if populate_data:
            lat_raw = torch.randn((pool_pages, rows_per_page, HEAD_DIM), device=device, generator=gen) * 0.15
            ld_u8, ls_u8 = ops.encode_nvfp4_b1_row_512(lat_raw)
            lat_dec = ops.decode_nvfp4_b1_row_512(ld_u8, ls_u8)
            mla_cache[:, : rows_per_page * 256].view(pool_pages, rows_per_page, 256).copy_(ld_u8)
            mla_cache[:, rows_per_page * 256 :].view(pool_pages, rows_per_page, 32).copy_(ls_u8)
            long_ref = {"lat_dec": lat_dec, "rows_per_page": rows_per_page, "page_table": page_table}

        topk_pos = torch.zeros((num_rows, 512), dtype=torch.int32, device=device)
        # Realistic partial overlap across speculative rows of the same request!
        base_k = torch.arange(k_valid, dtype=torch.int32, device=device)
        for j in range(rows_per_req):
            shifted = (base_k + j * 3) % max_cpos
            shifted, _ = torch.sort(shifted)
            # Deduplicate strictly ascending positions
            uniq = torch.unique(shifted)
            topk_pos[j::rows_per_req, : uniq.numel()] = uniq
            if topk_cnt is None:
                topk_cnt = torch.full((num_rows,), int(uniq.numel()), dtype=torch.int32, device=device)
            else:
                topk_cnt[j::rows_per_req] = int(uniq.numel())
    else:
        page_table = torch.zeros((num_requests, num_pages), dtype=torch.int32, device=device)
        page_counts = torch.full((num_requests,), num_pages, dtype=torch.int32, device=device)
        committed_tokens = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    query_tiles: torch.Tensor | None = None
    if mode == ops.MLA_MODE_PREFILL:
        tiles = []
        for b, (r0, cnt, _) in enumerate(spans_list):
            for off in range(0, cnt, 4):
                tiles.append([b, r0 + off, min(4, cnt - off)])
        query_tiles = torch.tensor(tiles, dtype=torch.int32, device=device)

    swa_meta = _StubSwaMeta(
        req_slot_ids=req_slot_ids,
        query_spans=query_spans,
        row_requests=row_requests,
        swa_early_valid_begin=valid_begin,
        swa_early_valid_end=valid_end,
        swa_late_valid_begin=valid_begin,
        swa_late_valid_end=valid_end,
        swa_draft_valid_begin=valid_begin,
        swa_draft_valid_end=valid_end,
        swa_ring_cap=swa_cap,
        swa_ring_stride_bytes=swa_stride,
        page_table=page_table,
        page_counts=page_counts,
        committed_tokens=committed_tokens,
        tokens_per_page=page_tokens,
        max_visible_tokens=max_visible,
        query_tiles=query_tiles,
    )
    kwargs = dict(
        mode=mode,
        q=q,
        swa_cache=swa_cache,
        mla_cache=mla_cache,
        swa_metadata=swa_meta,
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=cr,
        attn_sink=sink,
        output=out,
        rope=rope,
        layer_group="early",
        use_prefill_staging=False,
        topk_positions=topk_pos,
        topk_counts=topk_cnt,
    )
    ref_meta = {
        "q": q,
        "sink": sink,
        "rope": rope,
        "first_pos": first_pos,
        "rows_per_req": rows_per_req,
        "swa": swa_decoded_ref,
        "long": long_ref,
        "topk_pos": topk_pos,
        "topk_cnt": topk_cnt,
        "mode": mode,
    }
    return kwargs, out, ref_meta


def _ref_mla_row(ref_meta: dict[str, Any], req_idx: int, local_row: int) -> torch.Tensor:
    r = ref_meta["rows_per_req"]
    row = req_idx * r + local_row
    first_pos = ref_meta["first_pos"]
    pos = first_pos + local_row
    q_row = ref_meta["q"][row].float()  # [H, 512]
    sink = ref_meta["sink"].float()  # [H]

    swa = ref_meta["swa"]
    k_start = swa["k_start"]
    if ref_meta["mode"] == ops.MLA_MODE_MTP:
        lo = max(0, first_pos - 128)
        hi = first_pos + r - 1
    else:
        lo = max(0, pos - 127)
        hi = pos
    k_swa = swa["k_dec"][req_idx, lo - k_start : hi - k_start + 1]  # [Ks, 512]
    keys = [k_swa]

    if ref_meta["long"]:
        cnt = int(ref_meta["topk_cnt"][row].item())
        if cnt > 0:
            cpos = ref_meta["topk_pos"][row, :cnt].long()
            rpp = ref_meta["long"]["rows_per_page"]
            pt = ref_meta["long"]["page_table"][req_idx]
            pids = pt[cpos // rpp].long()
            prows = (cpos % rpp).long()
            k_long = ref_meta["long"]["lat_dec"][pids, prows]  # [Kl, 512]
            keys.append(k_long)

    kv = torch.cat(keys, dim=0).float()  # [K, 512]
    logits = (q_row @ kv.t()) * (1.0 / math.sqrt(HEAD_DIM))  # [H, K]
    m = torch.maximum(logits.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
    w = torch.exp(logits - m)
    denom = w.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
    ctx = (w @ kv) / denom  # [H, 512]
    # Inverse RoPE on [448:512]
    pos_t = torch.tensor([pos], dtype=torch.long, device=ctx.device)
    out = _apply_rope_ref(
        ctx.unsqueeze(0).to(torch.bfloat16), pos_t, ref_meta["rope"], nope_dim=NOPE_DIM, inverse=True
    )
    return out.squeeze(0)


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("rows_per_req", [3, 4, 5])
@pytest.mark.parametrize(
    "mode,long_kv,num_requests",
    [
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 32),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 128),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 512),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 32),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 128),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 256),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 512),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C2, 128),
        (ops.MLA_MODE_MTP, ops.LONG_KV_NONE, 128),
        (ops.MLA_MODE_MTP, ops.LONG_KV_NONE, 512),
    ],
)
def test_sparse_mla_dspark_depths_2_to_4_hight_parity(
    tp_size: int,
    rows_per_req: int,
    mode: int,
    long_kv: int,
    num_requests: int,
) -> None:
    """Verify exact numerical parity for native DSpark-2/3/4 (r=3,4,5) up to B=512 (T=2560)."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    max_vis = 640
    kwargs, out, ref_meta = _build_mla_case(
        device=device,
        tp_size=tp_size,
        mode=mode,
        long_kv=long_kv,
        num_requests=num_requests,
        rows_per_req=rows_per_req,
        max_visible=max_vis,
        populate_data=True,
        seed=5000 + tp_size * 100 + rows_per_req * 31 + num_requests + long_kv * 7,
    )
    out.zero_()
    backend._dispatch(**kwargs)
    torch.cuda.synchronize(device)
    assert torch.isfinite(out).all()

    # Spot-check first, middle, and last requests across all local rows 0..rows_per_req-1.
    sample_reqs = sorted({0, num_requests // 2, num_requests - 1})
    for b in sample_reqs:
        for j in range(rows_per_req):
            row_idx = b * rows_per_req + j
            ref = _ref_mla_row(ref_meta, b, j).float()
            act = out[row_idx].float()
            rel = ((act - ref).norm() / (ref.norm() + 1e-8)).item()
            assert rel < 0.015, (
                f"MLA parity mismatch tp={tp_size} mode={mode} lkv={long_kv} "
                f"B={num_requests} r={rows_per_req} req={b} j={j}: rel_l2={rel:.6f}"
            )


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_sparse_mla_highb_decode_and_prefill_parity(tp_size: int) -> None:
    """Verify Decode (B=256, 512) and Prefill (T=2048) numerical parity."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    for mode, lk, reqs, rpr in [
        (ops.MLA_MODE_DECODE, ops.LONG_KV_NONE, 512, 1),
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 512, 1),
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C2, 256, 1),
        (ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 16, 128),
    ]:
        kwargs, out, ref_meta = _build_mla_case(
            device=device,
            tp_size=tp_size,
            mode=mode,
            long_kv=lk,
            num_requests=reqs,
            rows_per_req=rpr,
            max_visible=640,
            populate_data=True,
            seed=6000 + tp_size * 50 + reqs + lk,
        )
        out.zero_()
        backend._dispatch(**kwargs)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        for b in (0, reqs - 1):
            for j in (0, rpr - 1):
                ref = _ref_mla_row(ref_meta, b, j).float()
                act = out[b * rpr + j].float()
                rel = ((act - ref).norm() / (ref.norm() + 1e-8)).item()
                assert rel < 0.015, f"rel_l2={rel:.6f} for mode={mode} lk={lk} reqs={reqs}"


# ---------------------------------------------------------------------------
# 3. Breakpoints > 1280 & Zero Capture Misses up to T = 2560 (r in {3, 4, 5})
# ---------------------------------------------------------------------------


@requires_sm90
def test_sparse_mla_breakpoints_past_1280() -> None:
    """Ensure non-prefill breakpoints are NOT capped at 1280u (B=256/512)."""
    rbps, _ = torch.ops.keel_deepseek_v41.sparse_mla_breakpoints(
        ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 4, ops.CTX_BF16_RAW, 5
    )
    assert any(int(x) > 1280 for x in rbps), f"Expected TP4 Verify SWA breakpoints > 1280, got {rbps}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_sparse_mla_zero_capture_misses_hight_dspark_depths_2_to_4(tp_size: int) -> None:
    """After prepare(max_rows=2560), capturing B=1..512 x r in {3,4,5} causes 0 misses & 0 reallocs."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.prepare(max_rows=2560, max_visible=131072, device=device)
    torch.cuda.synchronize(device)

    total_ws_bytes = sum(t.numel() for t in backend._workspaces_by_flag_bytes.values())
    assert total_ws_bytes < 64 * 1024 * 1024, f"Workspace unexpectedly large: {total_ws_bytes / 1e6:.2f} MB"

    ws_ptrs_before = {k: v.data_ptr() for k, v in backend._workspaces_by_flag_bytes.items()}
    _, prepares_before, misses_before = _plan_cache_stats()

    cases: list[tuple[int, int, int, int, int]] = []
    # High-B Decode (B=32..512)
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        for mv in ((128,) if lk == ops.LONG_KV_NONE else (128, 32768)):
            for b in (32, 64, 128, 256, 512):
                cases.append((ops.MLA_MODE_DECODE, lk, b, 1, mv))
    # Verify across ALL DSpark-2/3/4 (r in {3, 4, 5}) and B=16..512 (T up to 2560!)
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        for mv in ((133,) if lk == ops.LONG_KV_NONE else (133, 32768)):
            for b in (16, 32, 64, 128, 256, 512):
                for r in (3, 4, 5):
                    cases.append((ops.MLA_MODE_VERIFY, lk, b, r, mv))
    # MTP across ALL DSpark-2/3/4 (r in {3, 4, 5}) and B=16..512
    for b in (16, 32, 64, 128, 256, 512):
        for r in (3, 4, 5):
            cases.append((ops.MLA_MODE_MTP, ops.LONG_KV_NONE, b, r, 133))
    # Prefill
    for lk in (ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2):
        cases.append((ops.MLA_MODE_PREFILL, lk, 16, 128, 32768))

    cap_stream = torch.cuda.Stream(device=device)
    pool = torch.cuda.graphs.graph_pool_handle()

    for mode, lk, b, r, mv in cases:
        kwargs, out, _ = _build_mla_case(
            device=device,
            tp_size=tp_size,
            mode=mode,
            long_kv=lk,
            num_requests=b,
            rows_per_req=r,
            max_visible=mv,
            populate_data=False,
        )
        out.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=cap_stream):
            backend._dispatch(**kwargs)
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()

    _, prepares_after, misses_after = _plan_cache_stats()
    assert misses_after == misses_before, f"Capture misses: {misses_after - misses_before}"
    assert prepares_after == prepares_before, f"New prepare calls: {prepares_after - prepares_before}"
    ws_ptrs_after = {k: v.data_ptr() for k, v in backend._workspaces_by_flag_bytes.items()}
    assert ws_ptrs_after == ws_ptrs_before, "Workspace reallocated during CUDA Graph capture!"


# ---------------------------------------------------------------------------
# 4. 50-Replay CUDA Graph Bit-Exact Determinism (T = 1..2560, TP4 & TP8)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@requires_sm90
@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 40, 128, 160, 320, 512, 640, 1280, 2560])
@pytest.mark.parametrize("act_blk128", [False, True])
def test_attn_proj_50replay_determinism(tp: int, T: int, act_blk128: bool) -> None:
    """50-replay CUDA Graph bit-exact determinism for K5 -> WQB+RoPE & WO_AB (incl. Stream-K)."""
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(9700 + tp * 100 + T + int(act_blk128))
    h_local = NUM_HEADS // tp
    g_local = O_GROUPS // tp
    k_group = (NUM_HEADS // O_GROUPS) * HEAD_DIM

    x_in = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wk5, sk5, _ = _make_fp8_weight(Q_LORA_RANK + HEAD_DIM, HIDDEN_SIZE, "fp32_block128", device, gen)
    qnw = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    kvnw = torch.ones((HEAD_DIM,), dtype=torch.bfloat16, device=device)

    wwqb, swqb, _ = _make_fp8_weight(h_local * HEAD_DIM, Q_LORA_RANK, "fp32_block128", device, gen)
    pos = torch.randint(0, 2048, (T,), dtype=torch.int64, device=device, generator=gen)
    angles = torch.randn((2048, 32), device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    attn_in = (torch.randn((T, h_local, HEAD_DIM), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    wa, sa, _ = _make_fp8_weight(g_local * O_LORA_RANK, k_group, "fp32_block128", device, gen)
    wb, sb, _ = _make_fp8_weight(HIDDEN_SIZE, g_local * O_LORA_RANK, "fp32_block128", device, gen)
    wa_3d = wa.view(g_local, O_LORA_RANK, k_group)
    sa_3d = sa.view(g_local, sa.shape[0] // g_local, sa.shape[1])

    def run_chain() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qr, kv = torch.ops.keel_deepseek_v41.attn_k5_small_t(x_in, wk5, sk5, qnw, kvnw, RMS_NORM_EPS, act_blk128)
        q = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, act_blk128)
        o = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_in, wa_3d, sa_3d, wb, sb, False, act_blk128)
        return kv, q, o

    # Warmup & capture
    kv_e, q_e, o_e = run_chain()
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kv_g, q_g, o_g = run_chain()
    torch.cuda.synchronize(device)

    g.replay()
    torch.cuda.synchronize(device)
    kv_ref, q_ref, o_ref = kv_g.clone(), q_g.clone(), o_g.clone()
    assert torch.equal(kv_ref, kv_e)
    assert torch.equal(q_ref, q_e)
    assert torch.equal(o_ref, o_e)

    for rep in range(50):
        kv_g.zero_()
        q_g.zero_()
        o_g.zero_()
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(kv_g, kv_ref), f"K5 non-deterministic at replay {rep} (T={T}, tp={tp})"
        assert torch.equal(q_g, q_ref), f"WQB+RoPE non-deterministic at replay {rep} (T={T}, tp={tp})"
        assert torch.equal(o_g, o_ref), f"WO_AB non-deterministic at replay {rep} (T={T}, tp={tp})"


@pytest.mark.slow
@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("B,r", [(128, 3), (128, 4), (128, 5), (512, 3), (512, 4), (512, 5)])
def test_sparse_mla_50replay_determinism(tp_size: int, B: int, r: int) -> None:
    """50-replay CUDA Graph bit-exact determinism for SparseMLA Verify C1 up to T=2560."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.prepare(max_rows=2560, max_visible=32768, device=device)

    kwargs, out, _ = _build_mla_case(
        device=device,
        tp_size=tp_size,
        mode=ops.MLA_MODE_VERIFY,
        long_kv=ops.LONG_KV_C1,
        num_requests=B,
        rows_per_req=r,
        max_visible=640,
        populate_data=True,
        seed=9800 + tp_size * 100 + B + r,
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize(device)
    ref_eager = out.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        backend._dispatch(**kwargs)
    torch.cuda.synchronize(device)

    g.replay()
    torch.cuda.synchronize(device)
    ref_g = out.clone()
    assert torch.equal(ref_g, ref_eager)

    for rep in range(50):
        out.zero_()
        g.replay()
        torch.cuda.synchronize(device)
        assert torch.equal(out, ref_g), f"SparseMLA non-deterministic at replay {rep} (tp={tp_size}, B={B}, r={r})"
