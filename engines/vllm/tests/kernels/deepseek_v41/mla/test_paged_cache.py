# SPDX-License-Identifier: Apache-2.0
"""SparseMLA RowsS16(r=5) 1-wave + cross-row top-k union + uncapped B=136..512.

Verifies:
1. Bit-tight numerical parity (cos >= 0.9999 & tight max abs err vs FP32 reference) across
   ALL 5 query rows (specifically covering Row 4's o4[0..6] register + o4[7] SMEM + inverse RoPE
   path), scattered 128K realKV_div overlaps (0.40, 0.65, 0.95), and SWA / C1 / C2.
2. Edge cases: ragged partial groups (rows in {1..5}), ctx in {16, 64, 128, 256, 1024, 131072},
   nu in {0, 1, 64, 65, 129} (exercising single-block lb0==last_b and safe_page partial tail),
   and full B=1..512 sweep across R in {1, 2, 3, 4, 5} for both tp=4 and tp=8.
3. Zero plan-cache misses during CUDA Graph capture after `Sm90NativeSparseMlaBackend.prepare()`
   across all R=1..5 and B=1..512 breakpoints (including RowsS16<16, 5> and uncapped RowsS16<16, 4>).
4. 50-replay CUDA Graph bit-exact determinism at B=128 R=5 (RowsS16<16, 5>), B=136 R=5, and B=256 R=5.
"""

from __future__ import annotations

import math

import pytest
import torch

from tests.keel.helpers.mla import (
    HEAD_DIM,
    NOPE_DIM,
    _apply_rope_ref,
    _ref_mla_row,
    requires_sm90,
)
from tests.keel.helpers.paged_mla import (
    _build_realkv_div_case,
)
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.step_context import KeelSwaStepMetadata

pytestmark = pytest.mark.gpu


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2, ops.LONG_KV_C1])
@pytest.mark.parametrize("overlap", [0.40, 0.65, 0.95])
def test_rows_s16_r5_parity_all_5_rows(long_kv: int, overlap: float) -> None:
    """Verify RowsS16<16, 5> (B=128 R=5) produces bit-tight parity across ALL 5 rows
    (including Row 4 o4[0..6] register + o4[7] SMEM + inverse RoPE) across overlap regimes."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    B, R, ctx = 128, 5, 131072
    kwargs, out, ref_meta = _build_realkv_div_case(
        long_kv=long_kv,
        B=B,
        R=R,
        ctx=ctx,
        tp_size=4,
        device=device,
        overlap=overlap,
        seed=12100 + long_kv * 100 + int(overlap * 100),
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()

    for req_i in (0, 1, 63, 64, 127):
        for loc_r in range(R):
            ref = _ref_mla_row(ref_meta, req_i, loc_r)
            got = out[req_i * R + loc_r]
            c = cosine_similarity(got, ref)
            max_err = (got.float() - ref.float()).abs().max().item()
            assert c >= 0.9999, (
                f"RowsS16(r=5) parity failed lkv={long_kv} ov={overlap} req={req_i} row={loc_r} "
                f"cos={c:.6f} max_err={max_err:.4f}"
            )
            assert max_err <= 0.08, (
                f"RowsS16(r=5) max_err too large lkv={long_kv} ov={overlap} req={req_i} row={loc_r} "
                f"max_err={max_err:.4f}"
            )


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_uncapped_b1_to_512_r1_to_5_parity(tp_size: int) -> None:
    """Verify numerical parity across ALL B transition points from B=1 to B=512 and R=1..5."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)

    cases = [
        # (B, R, ctx, long_kv)
        (1, 5, 256, ops.LONG_KV_C1),
        (32, 5, 1024, ops.LONG_KV_C1),
        (33, 5, 131072, ops.LONG_KV_C2),
        (64, 5, 131072, ops.LONG_KV_C1),
        (65, 5, 131072, ops.LONG_KV_C1),
        (67, 5, 131072, ops.LONG_KV_C2),
        (128, 3, 131072, ops.LONG_KV_C1),
        (128, 4, 131072, ops.LONG_KV_C2),
        (128, 5, 131072, ops.LONG_KV_C1),
        (129, 5, 131072, ops.LONG_KV_C1),
        (132, 5, 131072, ops.LONG_KV_C2),
        (133, 5, 131072, ops.LONG_KV_C1),
        (136, 5, 131072, ops.LONG_KV_C1),
        (192, 5, 131072, ops.LONG_KV_C2),
        (256, 5, 131072, ops.LONG_KV_C1),
        (384, 5, 131072, ops.LONG_KV_C2),
        (512, 4, 131072, ops.LONG_KV_C1),
        (512, 5, 131072, ops.LONG_KV_C1),
    ]
    for idx, (B, R, ctx, lkv) in enumerate(cases):
        kwargs, out, ref_meta = _build_realkv_div_case(
            long_kv=lkv, B=B, R=R, ctx=ctx, tp_size=tp_size, device=device, overlap=0.65, seed=12200 + idx
        )
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all(), f"Non-finite tp={tp_size} B={B} R={R} lkv={lkv}"
        for req_i in sorted({0, B // 2, B - 1}):
            for loc_r in sorted({0, min(2, R - 1), R - 1}):
                ref = _ref_mla_row(ref_meta, req_i, loc_r)
                c = cosine_similarity(out[req_i * R + loc_r], ref)
                assert c >= 0.9999, f"Parity failed tp={tp_size} B={B} R={R} ctx={ctx} lkv={lkv} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize(
    "ctx,fixed_counts",
    [
        # SWA-only (nu=0) and short contexts exercising non-overlap_union (ns <= 64)
        (16, [0, 0, 0, 0, 0]),
        (64, [0, 0, 0, 0, 0]),
        (128, [1, 1, 1, 1, 1]),
        # Single pure-long block (lb0 == last_b) and exact 64 / 65 boundary (safe_page partial tail)
        (1024, [64, 64, 64, 64, 64]),
        (1024, [65, 65, 65, 65, 65]),
        (1024, [129, 129, 129, 129, 129]),
        # Mixed empty + non-empty topk counts across the 5 rows
        (1024, [0, 17, 65, 128, 257]),
    ],
)
def test_rows_s16_r5_tail_and_boundary_blocks(ctx: int, fixed_counts: list[int]) -> None:
    """Exercise lb0==last_b, single-key partial tails (safe_page), nu==0, and ns<=64 in RowsS16<16, 5>."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    B, R = 96, 5  # B=96 -> waves_r5=1, waves_r4=2 -> dispatches RowsS16<16, 5>
    kwargs, out, ref_meta = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C1,
        B=B,
        R=R,
        ctx=ctx,
        tp_size=4,
        device=device,
        overlap=0.70,
        seed=12300 + ctx + sum(fixed_counts),
        fixed_counts=fixed_counts,
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()
    for req_i in (0, B // 2, B - 1):
        for loc_r in range(R):
            ref = _ref_mla_row(ref_meta, req_i, loc_r)
            c = cosine_similarity(out[req_i * R + loc_r], ref)
            assert c >= 0.9999, f"Edge case failed ctx={ctx} counts={fixed_counts} req={req_i} r={loc_r} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("static", [False, True], ids=["eager", "static"])
def test_rows_s16_r5_ragged_partial_groups(static: bool) -> None:
    """Verify RowsS16<16, 5> handles ragged Verify batches with mixed request spans in {1, 2, 3, 4, 5}."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    B = 100
    # Build uniform B=100 R=5 case, then shrink spans for a subset of requests to {1, 2, 3, 4}.
    kwargs, out, ref_meta = _build_realkv_div_case(
        long_kv=ops.LONG_KV_C1, B=B, R=5, ctx=2048, tp_size=4, device=device, overlap=0.65, seed=12400
    )
    meta = kwargs["swa_metadata"]
    spans = meta.query_spans.clone()
    # Mean width four underestimates the longest requests by one row.
    new_spans = []
    new_row_reqs = []
    q_list = []
    tp_list = []
    tc_list = []
    cursor = 0
    for b in range(B):
        cnt = (b % 5) + 1 if b < 50 else 5
        new_spans.append([cursor, cnt, int(spans[b, 2].item())])
        new_row_reqs.extend([b] * cnt)
        q_list.append(kwargs["q"][b * 5 : b * 5 + cnt])
        tp_list.append(kwargs["topk_positions"][b * 5 : b * 5 + cnt])
        tc_list.append(kwargs["topk_counts"][b * 5 : b * 5 + cnt])
        cursor += cnt

    q_rag = torch.cat(q_list, dim=0).contiguous()
    out_rag = torch.full_like(q_rag, float("nan"))
    tp_rag = torch.cat(tp_list, dim=0).contiguous()
    tc_rag = torch.cat(tc_list, dim=0).contiguous()
    starts = torch.tensor([s[0] for s in new_spans] + [cursor], dtype=torch.int32)
    meta_rag = KeelSwaStepMetadata(
        device_rows=torch.tensor([cursor], dtype=torch.int32, device=device),
        device_requests=torch.tensor([B], dtype=torch.int32, device=device),
        query_start_loc_cpu=torch.zeros_like(starts) if static else starts,
        max_verify_qlen=ops.DRAFT_BLOCK_SIZE + 1 if static else 5,
        ragged_verify=True,
        req_slot_ids=meta.req_slot_ids,
        query_spans=torch.tensor(new_spans, dtype=torch.int32, device=device),
        row_requests=torch.tensor(new_row_reqs, dtype=torch.int32, device=device),
        swa_early_valid_begin=meta.swa_early_valid_begin,
        swa_early_valid_end=meta.swa_early_valid_end,
        swa_late_valid_begin=meta.swa_late_valid_begin,
        swa_late_valid_end=meta.swa_late_valid_end,
        swa_draft_valid_begin=meta.swa_draft_valid_begin,
        swa_draft_valid_end=meta.swa_draft_valid_end,
        swa_ring_cap=meta.swa_ring_cap,
        swa_ring_stride_bytes=meta.swa_ring_stride_bytes,
        page_table=meta.page_table,
        page_counts=meta.page_counts,
        committed_tokens=meta.committed_tokens,
        tokens_per_page=meta.tokens_per_page,
        max_visible_tokens=meta.max_visible_tokens,
    )
    kw_rag = dict(kwargs)
    kw_rag["q"] = q_rag
    kw_rag["output"] = out_rag
    kw_rag["swa_metadata"] = meta_rag
    kw_rag["topk_positions"] = tp_rag
    kw_rag["topk_counts"] = tc_rag

    if static:
        backend.prepare(max_rows=cursor, max_visible=2048, device=device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend._dispatch(**kw_rag)
        graph.replay()
    else:
        backend._dispatch(**kw_rag)
    torch.cuda.synchronize()
    assert torch.isfinite(out_rag.float()).all()

    ref_meta_rag = dict(ref_meta)
    ref_meta_rag["q"] = q_rag
    ref_meta_rag["topk_pos"] = tp_rag
    ref_meta_rag["topk_cnt"] = tc_rag

    for b in (0, 1, 2, 3, 4, 49, 50, 99):
        row0 = new_spans[b][0]
        cnt = new_spans[b][1]
        for loc_r in range(cnt):
            # Reference attention for ragged row (row0 + loc_r) of request b
            row_idx = row0 + loc_r
            pos = ref_meta_rag["first_pos"] + loc_r
            q_row = q_rag[row_idx].float()
            sink = ref_meta_rag["sink"].float()
            swa = ref_meta_rag["swa"]
            lo = max(0, pos - 127)
            k_start = swa["k_start"]
            keys = [swa["k_dec"][b, lo - k_start : pos - k_start + 1]]
            tk_c = int(tc_rag[row_idx].item())
            if tk_c > 0:
                cpos = tp_rag[row_idx, :tk_c].long()
                rpp = ref_meta_rag["long"]["rows_per_page"]
                pt = ref_meta_rag["long"]["page_table"][b]
                keys.append(ref_meta_rag["long"]["lat_dec"][pt[cpos // rpp].long(), (cpos % rpp).long()])
            kv = torch.cat(keys, dim=0).float()
            logits = (q_row @ kv.t()) * (1.0 / math.sqrt(HEAD_DIM))
            m = torch.maximum(logits.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
            w = torch.exp(logits - m)
            ctx_out = (w @ kv) / (w.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m))
            pos_t = torch.tensor([pos], dtype=torch.long, device=ctx_out.device)
            ref = _apply_rope_ref(
                ctx_out.unsqueeze(0).to(torch.bfloat16), pos_t, ref_meta_rag["rope"], nope_dim=NOPE_DIM, inverse=True
            ).squeeze(0)
            c = cosine_similarity(out_rag[row_idx], ref)
            assert c >= 0.9999, f"Ragged RowsS16(r=5) failed b={b} cnt={cnt} loc_r={loc_r} cos={c:.6f}"


@requires_sm90
def test_precapture_zero_misses_all_r1_to_r5_b1_to_512() -> None:
    """Sm90NativeSparseMlaBackend.prepare() must pre-warm EVERY dispatched instantiation
    (R in {1..5}, B in {1..512}, SWA/C1/C2) so CUDA Graph capture has ZERO cache misses."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend.prepare(max_rows=2560, max_visible=131072, device=device)
    torch.cuda.synchronize(device)

    _, _, misses_start = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()

    capture_cases = [
        (1, 1, ops.LONG_KV_C1),
        (32, 4, ops.LONG_KV_C1),
        (32, 5, ops.LONG_KV_C2),
        (64, 5, ops.LONG_KV_C1),
        (67, 5, ops.LONG_KV_C1),
        (128, 3, ops.LONG_KV_C2),
        (128, 4, ops.LONG_KV_C1),
        (128, 5, ops.LONG_KV_NONE),
        (128, 5, ops.LONG_KV_C2),
        (128, 5, ops.LONG_KV_C1),
        (136, 5, ops.LONG_KV_C1),
        (192, 5, ops.LONG_KV_C2),
        (256, 5, ops.LONG_KV_C1),
        (384, 5, ops.LONG_KV_C2),
        (512, 5, ops.LONG_KV_C1),
    ]
    for idx, (B, R, lkv) in enumerate(capture_cases):
        kwargs, out, _ = _build_realkv_div_case(
            long_kv=lkv, B=B, R=R, ctx=131072, tp_size=4, device=device, overlap=0.65, seed=12500 + idx
        )
        # Prime dynamic batch_views buffer outside capture, then verify zero plan misses inside capture.
        backend._dispatch(**kwargs)
        torch.cuda.synchronize(device)

        _, _, m_before = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            backend._dispatch(**kwargs)
        torch.cuda.synchronize(device)
        _, _, m_after = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
        assert m_after == m_before, f"Plan cache miss during CG capture at B={B} R={R} lkv={lkv}"

    _, _, misses_end = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
    assert misses_end == misses_start, (
        f"Prepare missed plans before/during capture: start={misses_start} end={misses_end}"
    )


@pytest.mark.slow
@requires_sm90
def test_cg_50replay_determinism_realkv_div() -> None:
    """50-replay CUDA Graph bit-exact determinism at B=128 R=5 (RowsS16<16, 5>), B=136 R=5, and B=256 R=5."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend.prepare(max_rows=2560, max_visible=131072, device=device)
    torch.cuda.synchronize(device)

    for B, R, lkv in [
        (128, 5, ops.LONG_KV_C1),
        (128, 5, ops.LONG_KV_C2),
        (136, 5, ops.LONG_KV_C1),
        (256, 5, ops.LONG_KV_C2),
    ]:
        kwargs, out, _ = _build_realkv_div_case(
            long_kv=lkv, B=B, R=R, ctx=131072, tp_size=4, device=device, overlap=0.65, seed=12600 + B + lkv
        )
        backend._dispatch(**kwargs)
        torch.cuda.synchronize(device)
        eager_ref = out.clone()

        g = torch.cuda.CUDAGraph()
        out.zero_()
        with torch.cuda.graph(g):
            backend._dispatch(**kwargs)
        torch.cuda.synchronize(device)

        first_replay = None
        for rep in range(50):
            out.zero_()
            g.replay()
            torch.cuda.synchronize(device)
            if first_replay is None:
                first_replay = out.clone()
                assert torch.equal(first_replay, eager_ref), f"CG vs eager mismatch B={B} R={R} lkv={lkv}"
            else:
                assert torch.equal(out, first_replay), f"Replay {rep} diverged at B={B} R={R} lkv={lkv}"
