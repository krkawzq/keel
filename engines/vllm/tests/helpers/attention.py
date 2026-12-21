# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from vllm.keel.models.deepseek_v41 import ops

HIDDEN_SIZE = 5120
Q_LORA_RANK = 1280
HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
NUM_HEADS = 64
O_LORA_RANK = 1024
RMS_NORM_EPS = 1e-6


def _make_e8m0_blk32(
    n: int,
    k: int,
    device: torch.device,
    gen: torch.Generator,
    extreme_exp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if extreme_exp:
        w_fp8 = (
            (
                torch.randn((n, k), dtype=torch.float32, device=device, generator=gen)
                * 100.0
            )
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        scale_u8 = torch.randint(
            120,
            130,
            (n // 32, k // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        ).contiguous()
        scale_f = (scale_u8.to(torch.int32) << 23).view(torch.float32)
        w_ref = (
            w_fp8.float().view(n // 32, 32, k // 32, 32) * scale_f[:, None, :, None]
        ).reshape(n, k)
        return w_fp8, scale_u8, w_ref

    w_raw = (
        torch.randn((n, k), dtype=torch.float32, device=device, generator=gen) * 0.05
    )
    w_blk = w_raw.view(n // 32, 32, k // 32, 32).permute(0, 2, 1, 3)
    amax = w_blk.abs().amax(dim=(-2, -1)).clamp(min=1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
    scale_u8 = (exp + 127).to(torch.uint8).contiguous()
    scale_f = torch.ldexp(torch.ones_like(amax), exp)
    q = (w_blk / scale_f[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_fp8 = q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
    w_ref = (q.float() * scale_f[:, :, None, None]).permute(0, 2, 1, 3).reshape(n, k)
    return w_fp8, scale_u8, w_ref


def _make_fp32_blk128(
    n: int,
    k: int,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w_raw = (
        torch.randn((n, k), dtype=torch.float32, device=device, generator=gen) * 0.05
    )
    w_blk = w_raw.view(n // 128, 128, k // 128, 128).permute(0, 2, 1, 3)
    amax = w_blk.abs().amax(dim=(-2, -1)).clamp(min=1e-4)
    scale = (amax / 448.0).to(torch.float32).contiguous()
    q = (w_blk / scale[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_fp8 = q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
    w_ref = (q.float() * scale[:, :, None, None]).permute(0, 2, 1, 3).reshape(n, k)
    return w_fp8, scale, w_ref


def _ref_rmsnorm(
    x: torch.Tensor, w: torch.Tensor, eps: float = RMS_NORM_EPS
) -> torch.Tensor:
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


def _build_sparse_mla_case(
    *,
    device: torch.device,
    tp_size: int,
    mode: int,
    long_kv: int,
    num_requests: int,
    rows_per_req: int,
    ctx_len: int,
    populate_data: bool = True,
    seed: int = 0,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, Any]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    num_rows = num_requests * rows_per_req
    heads = NUM_HEADS // tp_size
    page_tokens = 64
    swa_cap = (
        160
        if mode != ops.MLA_MODE_PREFILL
        else max(160, ((rows_per_req + 127) // 128) * 128)
    )
    swa_stride = swa_cap * 528

    q = (
        torch.randn((num_rows, heads, HEAD_DIM), device=device, generator=gen) * 0.15
    ).to(torch.bfloat16)
    sink = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
    )
    max_pos = ctx_len + rows_per_req + 256
    angles = torch.randn(
        (max_pos, 32), dtype=torch.float32, device=device, generator=gen
    )
    rope = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    out = torch.empty_like(q)

    first_pos = ctx_len
    spans = torch.empty((num_requests, 3), dtype=torch.int32, device=device)
    spans[:, 0] = (
        torch.arange(num_requests, dtype=torch.int32, device=device) * rows_per_req
    )
    spans[:, 1] = rows_per_req
    spans[:, 2] = first_pos
    row_requests = torch.arange(
        num_requests, dtype=torch.int32, device=device
    ).repeat_interleave(rows_per_req)
    req_slot_ids = torch.arange(num_requests, dtype=torch.int32, device=device)
    valid_begin = torch.full(
        (num_requests,), max(0, first_pos - 128), dtype=torch.int32, device=device
    )
    valid_end = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    swa_cache = torch.zeros(
        (num_requests, swa_stride), dtype=torch.uint8, device=device
    )
    swa_decoded_ref: dict[str, Any] = {}
    if populate_data:
        if mode == ops.MLA_MODE_PREFILL:
            # Fill entire swa_cap ring with deterministic patterns so every slot is populated and verifiable.
            k_raw = (
                torch.randn(
                    (num_requests, swa_cap, HEAD_DIM), device=device, generator=gen
                )
                * 0.15
            )
            d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
            k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
            swa_cache[:, : swa_cap * 512].view(num_requests, swa_cap, 512).copy_(d_u8)
            swa_cache[:, swa_cap * 512 :].view(num_requests, swa_cap, 16).copy_(s_u8)
            swa_decoded_ref = {"ring_dec": k_dec, "swa_cap": swa_cap}
        else:
            k_start = max(0, first_pos - 128)
            k_end = first_pos + rows_per_req
            k_len = k_end - k_start
            k_raw = (
                torch.randn(
                    (num_requests, k_len, HEAD_DIM), device=device, generator=gen
                )
                * 0.15
            )
            d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
            k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
            slots = torch.arange(k_start, k_end, device=device) % swa_cap
            swa_cache[:, : swa_cap * 512].view(num_requests, swa_cap, 512)[
                :, slots, :
            ] = d_u8
            swa_cache[:, swa_cap * 512 :].view(num_requests, swa_cap, 16)[
                :, slots, :
            ] = s_u8
            swa_decoded_ref = {"k_start": k_start, "k_end": k_end, "k_dec": k_dec}

    num_pages = max(4, (first_pos + rows_per_req + page_tokens) // page_tokens)
    cr = 0 if long_kv == ops.LONG_KV_NONE else (1 if long_kv == ops.LONG_KV_C1 else 2)
    mla_cache: torch.Tensor | None = None
    topk_pos: torch.Tensor | None = None
    topk_cnt: torch.Tensor | None = None
    long_ref: dict[str, Any] = {}

    if cr > 0:
        rows_per_page = page_tokens // cr
        pool_pages = 8
        mla_cache = torch.zeros(
            (pool_pages, rows_per_page * 288), dtype=torch.uint8, device=device
        )
        page_table = (
            torch.arange(num_pages, dtype=torch.int32, device=device)
            .unsqueeze(0)
            .expand(num_requests, -1)
            + torch.arange(num_requests, dtype=torch.int32, device=device).unsqueeze(1)
        ) % pool_pages
        page_table = page_table.contiguous()
        page_counts = torch.full(
            (num_requests,), num_pages, dtype=torch.int32, device=device
        )
        committed_tokens = torch.full(
            (num_requests,), first_pos, dtype=torch.int32, device=device
        )

        if populate_data:
            lat_raw = (
                torch.randn(
                    (pool_pages, rows_per_page, HEAD_DIM), device=device, generator=gen
                )
                * 0.15
            )
            ld_u8, ls_u8 = ops.encode_nvfp4_b1_row_512(lat_raw)
            lat_dec = ops.decode_nvfp4_b1_row_512(ld_u8, ls_u8)
            mla_cache[:, : rows_per_page * 256].view(
                pool_pages, rows_per_page, 256
            ).copy_(ld_u8)
            mla_cache[:, rows_per_page * 256 :].view(
                pool_pages, rows_per_page, 32
            ).copy_(ls_u8)
            long_ref = {
                "lat_dec": lat_dec,
                "rows_per_page": rows_per_page,
                "page_table": page_table,
            }

        max_cpos = max(512, first_pos // cr)
        k_valid = min(512, max_cpos)
        base = torch.linspace(0, max_cpos - 1, k_valid, device=device).to(torch.int32)
        base = torch.unique(base)
        k_valid = int(base.numel())
        topk_pos = torch.zeros((num_rows, 512), dtype=torch.int32, device=device)
        topk_cnt = torch.full((num_rows,), k_valid, dtype=torch.int32, device=device)
        # Create partial overlap across rows in each 4-row group so build_union exercises both hits and misses.
        row_mod = torch.arange(num_rows, dtype=torch.int32, device=device) % 4
        for j in range(4):
            mask_j = row_mod == j
            if not mask_j.any():
                continue
            p = base.clone()
            n_diff = min(64, k_valid // 4)
            if j > 0 and n_diff > 0:
                p[-n_diff:] = (base[-n_diff:] + j * 13 + 1) % max_cpos
                p = torch.unique(p)
            topk_pos[mask_j, : p.numel()] = p
            topk_cnt[mask_j] = int(p.numel())
    else:
        page_table = torch.zeros(
            (num_requests, num_pages), dtype=torch.int32, device=device
        )
        page_counts = torch.full(
            (num_requests,), num_pages, dtype=torch.int32, device=device
        )
        committed_tokens = torch.full(
            (num_requests,), first_pos, dtype=torch.int32, device=device
        )

    swa_meta = _StubSwaMeta(
        req_slot_ids=req_slot_ids,
        query_spans=spans,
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
        max_visible_tokens=first_pos + rows_per_req,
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
