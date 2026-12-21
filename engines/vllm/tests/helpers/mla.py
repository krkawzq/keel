# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops

HEAD_DIM = 512
NOPE_DIM = 448
ROPE_DIM = 64
NUM_HEADS = 64


requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("sparse_mla_forward")
        and ops.has_native_op("indexer_full_scan")
    ),
    reason="Requires Hopper (SM90+) GPU with native ops",
)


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


def _build_mla_case(
    mode: int,
    long_kv: int,
    num_requests: int,
    rows_per_req: int,
    first_pos: int,
    tp_size: int,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, Any]]:
    gen = torch.Generator(device=device).manual_seed(seed)
    num_rows = num_requests * rows_per_req
    n_heads = NUM_HEADS // tp_size
    page_tokens = 128

    q = (
        torch.randn((num_rows, n_heads, HEAD_DIM), device=device, generator=gen) * 0.2
    ).to(torch.bfloat16)
    sink = (
        torch.randn((n_heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
        - 1.0
    )
    out = torch.empty(
        (num_rows, n_heads, HEAD_DIM), dtype=torch.bfloat16, device=device
    )

    max_pos = first_pos + rows_per_req + 16
    angles = torch.randn(
        (max_pos, ROPE_DIM // 2), dtype=torch.float32, device=device, generator=gen
    )
    rope = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    swa_cap = (
        256 if mode != ops.MLA_MODE_PREFILL else max(256, min(rows_per_req + 128, 2048))
    )
    swa_stride = swa_cap * 528

    req_slot_ids = torch.arange(num_requests, dtype=torch.int32, device=device)
    spans = torch.zeros((num_requests, 3), dtype=torch.int32, device=device)
    spans[:, 0] = (
        torch.arange(num_requests, dtype=torch.int32, device=device) * rows_per_req
    )
    spans[:, 1] = rows_per_req
    spans[:, 2] = first_pos
    row_requests = torch.arange(
        num_requests, dtype=torch.int32, device=device
    ).repeat_interleave(rows_per_req)
    valid_begin = torch.full(
        (num_requests,), max(0, first_pos - 128), dtype=torch.int32, device=device
    )
    valid_end = torch.full((num_requests,), first_pos, dtype=torch.int32, device=device)

    swa_cache = torch.zeros(
        (num_requests, swa_stride), dtype=torch.uint8, device=device
    )
    if mode == ops.MLA_MODE_PREFILL:
        k_raw = (
            torch.randn((num_requests, swa_cap, HEAD_DIM), device=device, generator=gen)
            * 0.15
        )
        d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
        k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
        swa_cache[:, : swa_cap * 512].view(num_requests, swa_cap, 512).copy_(d_u8)
        swa_cache[:, swa_cap * 512 :].view(num_requests, swa_cap, 16).copy_(s_u8)
        swa_decoded_ref: dict[str, Any] = {"ring_dec": k_dec, "swa_cap": swa_cap}
    else:
        k_start = max(0, first_pos - 128)
        k_end = first_pos + rows_per_req
        k_len = k_end - k_start
        k_raw = (
            torch.randn((num_requests, k_len, HEAD_DIM), device=device, generator=gen)
            * 0.15
        )
        d_u8, s_u8 = ops.encode_mxfp8_row_512(k_raw)
        k_dec = ops.decode_mxfp8_row_512(d_u8, s_u8)
        slots = torch.arange(k_start, k_end, device=device) % swa_cap
        swa_cache[:, : swa_cap * 512].view(num_requests, swa_cap, 512)[:, slots, :] = (
            d_u8
        )
        swa_cache[:, swa_cap * 512 :].view(num_requests, swa_cap, 16)[:, slots, :] = (
            s_u8
        )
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

        lat_raw = (
            torch.randn(
                (pool_pages, rows_per_page, HEAD_DIM), device=device, generator=gen
            )
            * 0.15
        )
        ld_u8, ls_u8 = ops.encode_nvfp4_b1_row_512(lat_raw)
        lat_dec = ops.decode_nvfp4_b1_row_512(ld_u8, ls_u8)
        mla_cache[:, : rows_per_page * 256].view(pool_pages, rows_per_page, 256).copy_(
            ld_u8
        )
        mla_cache[:, rows_per_page * 256 :].view(pool_pages, rows_per_page, 32).copy_(
            ls_u8
        )
        long_ref = {
            "lat_dec": lat_dec,
            "rows_per_page": rows_per_page,
            "page_table": page_table,
        }

        max_cpos = max(1, first_pos // cr) if first_pos > 0 else 0
        topk_pos = torch.zeros((num_rows, 512), dtype=torch.int32, device=device)
        if max_cpos == 0:
            topk_cnt = torch.zeros((num_rows,), dtype=torch.int32, device=device)
        else:
            k_valid = min(512, max_cpos)
            base = torch.unique(
                torch.linspace(0, max_cpos - 1, k_valid, device=device).to(torch.int32)
            )
            k_valid = int(base.numel())
            topk_cnt = torch.full(
                (num_rows,), k_valid, dtype=torch.int32, device=device
            )
            row_mod = torch.arange(num_rows, dtype=torch.int32, device=device) % 5
            for j in range(5):
                mask_j = row_mod == j
                if not mask_j.any():
                    continue
                p = base.clone()
                n_diff = min(48, k_valid // 4)
                if j > 0 and n_diff > 0:
                    p[-n_diff:] = (base[-n_diff:] + j * 11 + 1) % max_cpos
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
    }
    return kwargs, out, ref_meta


def _ref_mla_row(
    ref_meta: dict[str, Any], req_idx: int, local_row: int
) -> torch.Tensor:
    r = ref_meta["rows_per_req"]
    row = req_idx * r + local_row
    first_pos = ref_meta["first_pos"]
    pos = first_pos + local_row
    q_row = ref_meta["q"][row].float()
    sink = ref_meta["sink"].float()

    swa = ref_meta["swa"]
    lo = max(0, pos - 127)
    hi = pos
    if "ring_dec" in swa:
        slots = torch.arange(lo, hi + 1, device=q_row.device) % swa["swa_cap"]
        k_swa = swa["ring_dec"][req_idx, slots]
    else:
        k_start = swa["k_start"]
        k_swa = swa["k_dec"][req_idx, lo - k_start : hi - k_start + 1]
    keys = [k_swa]

    if ref_meta["long"]:
        cnt = int(ref_meta["topk_cnt"][row].item())
        if cnt > 0:
            cpos = ref_meta["topk_pos"][row, :cnt].long()
            rpp = ref_meta["long"]["rows_per_page"]
            pt = ref_meta["long"]["page_table"][req_idx]
            pids = pt[cpos // rpp].long()
            prows = (cpos % rpp).long()
            keys.append(ref_meta["long"]["lat_dec"][pids, prows])

    kv = torch.cat(keys, dim=0).float()
    logits = (q_row @ kv.t()) * (1.0 / math.sqrt(HEAD_DIM))
    m = torch.maximum(logits.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
    w = torch.exp(logits - m)
    denom = w.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
    ctx = (w @ kv) / denom
    pos_t = torch.tensor([pos], dtype=torch.long, device=ctx.device)
    out = _apply_rope_ref(
        ctx.unsqueeze(0).to(torch.bfloat16),
        pos_t,
        ref_meta["rope"],
        nope_dim=NOPE_DIM,
        inverse=True,
    )
    return out.squeeze(0)
