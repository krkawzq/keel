# SPDX-License-Identifier: Apache-2.0
"""Medium-batch SparseMLA + Indexer optimization & padded dummy-row fast-skip.

Verifies:
1. SparseMLA medium-batch Verify parity (`cos >= 0.9999`, `max_err <= 0.08`) across all
   dispatch regimes:
   - `B=32 R=5`, `B=48 R=4`, `B=64 R=4` -> 1-wave `RowsS16<16, 2>`
   - `B=48 R=5` -> 2-wave `SwapS16(s=1)`
   - `B=64 R=5`, `B=96 R=5 @ 128K` -> 1..1.5-wave `RowsS16<16, 4>`
   - `B=96 R=5 @ ctx=256`, `B=128 R=5` -> 1-wave `RowsS16<16, 5>`
   across `long_kv in {NONE, C2, C1}`, `overlap in {0.40, 0.65, 0.90}`, and `ctx in {256, 131072}`.
2. SparseMLA O(1) padded dummy-row fast-skip safety (required for Padded CUDA Graph Buckets):
   - Mixed live + padded dummy requests with poisoned out-of-range page tables and stale `topk_counts`
     across ALL SparseMLA families (`SwapS16`, `RowsS16 r=2/4/5`, `SwapMrLong`).
   - Covers Pattern A (`span.row_count == 0`, `slot == -1`), Pattern B (`span.row_count == R`,
     `slot == -1`, `page_count == 0`), and Pattern C (`row_requests == -1`).
   - Asserts zero illegal memory accesses, zero NaNs/Infs, finite `0.0` dummy outputs,
     bit-exact parity on live rows, and CUDA Graph capture + replay determinism.
3. Indexer collapsed single-wave MR5 Prefill G32, L2 MR5 medium-batch (`T >= 32`),
   and padded dummy-row fast-skip safety (TP1 + live 4-GPU NVLink TP4):
   - Mixed live + padded dummy requests (`row_causal_limits <= 0`, `row_requests == -1`,
     poisoned page tables) across C2 full-scan, L20 source full-scan, and C1 rescore.
   - Asserts zero OOB faults, clean `-1 / 0 / 0` outputs on dummy rows, and bit-exact TP4 == TP1
     parity on live rows (including `P=2048` single-request Prefill G32).
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.indexer import (
    _make_realkv_pool,
    requires_4gpu_sm90,
)
from tests.keel.helpers.mla import (
    _ref_mla_row,
    requires_sm90,
)
from tests.keel.helpers.paged_mla import _build_realkv_div_case
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = pytest.mark.gpu


@requires_sm90
@pytest.mark.parametrize(
    "B,R,ctx,long_kv",
    [
        (32, 5, 131072, ops.LONG_KV_C1),   # 1-wave RowsS16<16, 2>
        (32, 5, 256, ops.LONG_KV_C2),
        (48, 4, 131072, ops.LONG_KV_C1),   # 1-wave RowsS16<16, 2>
        (48, 5, 131072, ops.LONG_KV_C1),   # 2-wave SwapS16(s=1)
        (48, 5, 256, ops.LONG_KV_C2),
        (64, 4, 131072, ops.LONG_KV_C1),   # 1-wave RowsS16<16, 2>
        (64, 5, 131072, ops.LONG_KV_C1),   # 1-wave RowsS16<16, 4>
        (96, 5, 131072, ops.LONG_KV_C1),   # 1.5-wave RowsS16<16, 4> (full long-KV)
        (96, 5, 131072, ops.LONG_KV_C2),
        (96, 5, 256, ops.LONG_KV_C1),      # 1-wave RowsS16<16, 5> (short ctx < 1024)
        (96, 5, 131072, ops.LONG_KV_NONE),
        (128, 5, 131072, ops.LONG_KV_C1),  # 1-wave RowsS16<16, 5>
        (128, 5, 256, ops.LONG_KV_C1),
    ],
)
def test_medium_batch_mla_parity(B: int, R: int, ctx: int, long_kv: int) -> None:
    """Verify exact numerical parity across all medium-batch SparseMLA plans."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    backend.prepare(max_rows=max(640, B * R), max_visible=max(256, ctx), device=device)

    for ov in (0.40, 0.90):
        kwargs, out, ref_meta = _build_realkv_div_case(
            long_kv=long_kv,
            B=B,
            R=R,
            ctx=ctx,
            tp_size=4,
            device=device,
            overlap=ov,
            seed=13000 + B * 17 + R * 3 + long_kv * 100 + int(ov * 100),
        )
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()

        check_reqs = sorted({0, 1, B // 2, B - 1})
        for req_i in check_reqs:
            for loc_r in range(R):
                ref = _ref_mla_row(ref_meta, req_i, loc_r)
                got = out[req_i * R + loc_r]
                c = cosine_similarity(got, ref)
                max_err = (got.float() - ref.float()).abs().max().item()
                assert c >= 0.9999, (
                    f"MLA parity failed B={B} R={R} ctx={ctx} lkv={long_kv} ov={ov} "
                    f"req={req_i} row={loc_r}: cos={c:.6f} max_err={max_err:.4f}"
                )
                assert max_err <= 0.08, (
                    f"MLA max_err failed B={B} R={R} ctx={ctx} lkv={long_kv} ov={ov} "
                    f"req={req_i} row={loc_r}: max_err={max_err:.4f}"
                )


@requires_sm90
@pytest.mark.parametrize(
    "tp_size,B_bucket,B_live,R,long_kv,pattern",
    [
        # SwapS16 (rows <= 132)
        (4, 16, 10, 4, ops.LONG_KV_C1, "zero_span"),
        (4, 16, 10, 5, ops.LONG_KV_C1, "null_slot"),
        (4, 16, 10, 5, ops.LONG_KV_C2, "neg_req"),
        # RowsS16<16, 2>
        (4, 32, 20, 5, ops.LONG_KV_C1, "null_slot"),
        (4, 64, 40, 4, ops.LONG_KV_C1, "zero_span"),
        # 2-wave SwapS16(s=1)
        (4, 48, 30, 5, ops.LONG_KV_C1, "null_slot"),
        (4, 48, 30, 5, ops.LONG_KV_C1, "neg_req"),
        # RowsS16<16, 4> (1-wave & 1.5-wave)
        (4, 64, 42, 5, ops.LONG_KV_C1, "null_slot"),
        (4, 96, 68, 5, ops.LONG_KV_C1, "zero_span"),
        (4, 96, 68, 5, ops.LONG_KV_C1, "null_slot"),
        # RowsS16<16, 5>
        (4, 96, 68, 5, ops.LONG_KV_NONE, "null_slot"),
        (4, 128, 90, 5, ops.LONG_KV_C1, "null_slot"),
        (4, 128, 90, 5, ops.LONG_KV_C1, "zero_span"),
        # SwapMrLong (TP8)
        (8, 32, 20, 5, ops.LONG_KV_C1, "null_slot"),
        (8, 32, 20, 5, ops.LONG_KV_C1, "zero_span"),
    ],
)
def test_mla_padded_dummy_row_fast_skip(
    tp_size: int,
    B_bucket: int,
    B_live: int,
    R: int,
    long_kv: int,
    pattern: str,
) -> None:
    """Verify O(1) padded dummy-row fast-skip with poisoned page tables & stale top-k counts."""
    device = torch.device("cuda:0")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.prepare(max_rows=B_bucket * R, max_visible=131072, device=device)

    # 1. Build baseline bucket batch and compute reference outputs on live requests.
    kwargs, out_ref, ref_meta = _build_realkv_div_case(
        long_kv=long_kv,
        B=B_bucket,
        R=R,
        ctx=131072,
        tp_size=tp_size,
        device=device,
        overlap=0.65,
        seed=13500 + tp_size * 10 + B_bucket + R,
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    live_ref = out_ref[: B_live * R].clone()

    # 2. Poison dummy slots [B_live .. B_bucket) according to pattern.
    out_pad = torch.full_like(out_ref, float("nan"))
    kwargs["output"] = out_pad
    meta = kwargs["swa_metadata"]

    dummy_rows = slice(B_live * R, B_bucket * R)
    meta.req_slot_ids[B_live:] = -1
    meta.swa_early_valid_begin[B_live:] = -1
    meta.swa_early_valid_end[B_live:] = -1
    meta.swa_late_valid_begin[B_live:] = -1
    meta.swa_late_valid_end[B_live:] = -1
    meta.page_counts[B_live:] = 0
    meta.committed_tokens[B_live:] = 0
    # Poison page_table & topk_positions/counts on dummy slots — any read would crash!
    meta.page_table[B_live:] = 0x7FFFFFFF
    if kwargs.get("topk_positions") is not None:
        kwargs["topk_positions"][dummy_rows] = 9_999_999
        kwargs["topk_counts"][dummy_rows] = 512

    if pattern == "zero_span":
        meta.query_spans[B_live:, 1] = 0
        # Zero out dummy slice beforehand (zero_span CTAs exit before writing out)
        out_pad[dummy_rows] = 0.0
    elif pattern == "null_slot":
        # Keep span.row_count == R (bucket-aligned dummy rows) with slot == -1 & page_count == 0
        pass
    elif pattern == "neg_req":
        meta.row_requests[dummy_rows] = -1
        meta.query_spans[B_live:, 1] = 0

    # Capture + replay inside a CUDA Graph to verify padded bucket capture safety.
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()

    out_cg = torch.full_like(out_ref, 0.0 if pattern == "zero_span" else float("nan"))
    kwargs["output"] = out_cg
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        backend._dispatch(**kwargs)
    g.replay()
    torch.cuda.synchronize()

    for label, got_full in (("eager", out_pad), ("cudagraph", out_cg)):
        assert torch.isfinite(got_full.float()).all(), (
            f"Non-finite output in {label} ({pattern}, tp={tp_size}, B={B_bucket}/{B_live}, R={R})"
        )
        assert torch.equal(got_full[: B_live * R], live_ref), (
            f"Live rows perturbed by dummy padding in {label} ({pattern}, tp={tp_size}, B={B_bucket}/{B_live}, R={R})"
        )
        if pattern in ("null_slot", "neg_req"):
            assert (got_full[dummy_rows] == 0).all(), (
                f"Dummy rows not cleanly zero-filled in {label} ({pattern})"
            )


def _tp4_indexer_worker(rank: int, world: int, port: int, err_q: Any) -> None:
    try:
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world)

        dev = f"cuda:{rank}"
        op = torch.ops.keel_deepseek_v41
        handle = int(op.indexer_tp_create(rank, world, 2560))
        blob = op.indexer_tp_export_blob(handle).to(device=dev)
        blobs = [torch.empty_like(blob) for _ in range(world)]
        dist.all_gather(blobs, blob)
        op.indexer_tp_import_blobs(handle, torch.cat(blobs, dim=0).cpu())
        dist.barrier()

        # Test 1: Mixed live + padded dummy rows on C2 (is_source=False) & L20 (is_source=True) + Rescore
        # B_bucket=32 (T=160, MR5 L2 path), B_live=20, 12 padded dummy requests with poisoned page tables!
        ctx = 131072
        for B_bucket, B_live, R in ((8, 6, 5), (32, 20, 5)):
            T = B_bucket * R
            for is_source, rpp in ((False, 32), (True, 64)):
                eff_ctx = ctx if is_source else (ctx // 2)
                pages_per_req = (eff_ctx + rpp - 1) // rpp
                pool = _make_realkv_pool(4, pages_per_req, rpp, dev, seed=13900 + B_bucket + int(is_source))
                pt = torch.full((B_bucket, pages_per_req), 0x7FFFFFFF, dtype=torch.int32, device=dev)
                for b in range(B_live):
                    bank = b % 4
                    pt[b] = torch.arange(bank * pages_per_req, (bank + 1) * pages_per_req, dtype=torch.int32, device=dev)

                gen = torch.Generator(device=dev).manual_seed(13950 + B_bucket + int(is_source))
                q_packed = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=gen)
                q_scales = torch.randint(124, 131, (T, 32, 4), dtype=torch.uint8, device=dev, generator=gen)
                weights = torch.randn((T, 32), dtype=torch.float32, device=dev, generator=gen) * 0.5
                row_reqs = torch.arange(B_bucket, dtype=torch.int32, device=dev).repeat_interleave(R)
                row_lims = torch.full((T,), eff_ctx, dtype=torch.int32, device=dev)
                # Mix both dummy styles: first half lim=0, second half req=-1 (with stale lim > 0!)
                mid_dummy = B_live + (B_bucket - B_live) // 2
                row_lims[B_live * R : mid_dummy * R] = 0
                row_reqs[mid_dummy * R :] = -1

                cand_w = 2048 if is_source else 0
                ws_b = max(int(op.indexer_full_scan_workspace_bytes(T, eff_ctx, cand_w)), 64 << 20)
                ws = torch.empty((ws_b,), dtype=torch.uint8, device=dev)

                topk_tp4 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                pos_tp4 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                cnt_tp4 = torch.full((T,), -99, dtype=torch.int32, device=dev)
                cand_tp4 = torch.full((T, 2048), -99, dtype=torch.int32, device=dev) if is_source else None

                dist.barrier()
                op.indexer_full_scan_tp_sharded(
                    handle, q_packed, q_scales, weights, pool, pt, row_reqs, row_lims,
                    topk_tp4, cand_tp4, rpp, 8, eff_ctx, ws, pos_tp4, cnt_tp4, False,
                )
                torch.cuda.synchronize()
                dist.barrier()

                if rank == 0:
                    topk_tp1 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                    pos_tp1 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                    cnt_tp1 = torch.full((T,), -99, dtype=torch.int32, device=dev)
                    cand_tp1 = torch.full((T, 2048), -99, dtype=torch.int32, device=dev) if is_source else None
                    op.indexer_full_scan(
                        q_packed, q_scales, weights, pool, pt, row_reqs, row_lims,
                        topk_tp1, cand_tp1, rpp, 8, eff_ctx, ws, pos_tp1, cnt_tp1, False,
                    )
                    torch.cuda.synchronize()

                    assert torch.equal(topk_tp4, topk_tp1), f"B={B_bucket} TP4!=TP1 topk mismatch is_source={is_source}"
                    assert torch.equal(pos_tp4, pos_tp1), f"B={B_bucket} TP4!=TP1 pos mismatch is_source={is_source}"
                    assert torch.equal(cnt_tp4, cnt_tp1), f"B={B_bucket} TP4!=TP1 cnt mismatch is_source={is_source}"
                    assert (topk_tp4[B_live * R :] == -1).all(), "Dummy rows must output -1 topk_indices"
                    assert (pos_tp4[B_live * R :] == 0).all(), "Dummy rows must output 0 topk_positions"
                    assert (cnt_tp4[B_live * R :] == 0).all(), "Dummy rows must output 0 topk_counts"
                    if is_source:
                        assert cand_tp4 is not None and cand_tp1 is not None
                        assert torch.equal(cand_tp4, cand_tp1), f"B={B_bucket} TP4!=TP1 cand_blocks mismatch"
                        assert (cand_tp4[B_live * R :] == -1).all(), "Dummy rows must output -1 cand_blocks"

                if is_source:
                    # Test C1 rescore with mixed live + dummy rows (using cand_tp4 & poisoned page_table!)
                    r_topk_tp4 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                    r_pos_tp4 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                    r_cnt_tp4 = torch.full((T,), -99, dtype=torch.int32, device=dev)
                    dist.barrier()
                    op.indexer_c1_rescore_tp_sharded(
                        handle, q_packed, q_scales, weights, pool, pt, row_reqs, row_lims,
                        cand_tp4, r_topk_tp4, 64, 8, ws, r_pos_tp4, r_cnt_tp4,
                    )
                    torch.cuda.synchronize()
                    dist.barrier()
                    if rank == 0:
                        r_topk_tp1 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                        r_pos_tp1 = torch.full((T, 512), -99, dtype=torch.int32, device=dev)
                        r_cnt_tp1 = torch.full((T,), -99, dtype=torch.int32, device=dev)
                        op.indexer_c1_rescore(
                            q_packed, q_scales, weights, pool, pt, row_reqs, row_lims,
                            cand_tp4, r_topk_tp1, 64, 8, ws, r_pos_tp1, r_cnt_tp1,
                        )
                        torch.cuda.synchronize()
                        assert torch.equal(r_topk_tp4, r_topk_tp1), "Rescore TP4!=TP1 topk mismatch"
                        assert torch.equal(r_cnt_tp4, r_cnt_tp1), "Rescore TP4!=TP1 cnt mismatch"
                        assert (r_topk_tp4[B_live * R :] == -1).all(), "Rescore dummy rows must output -1"
                        assert (r_cnt_tp4[B_live * R :] == 0).all(), "Rescore dummy rows must output 0 cnt"

        # Test 2: Single-request Prefill P=2048 G32 (exercises collapsed num_mr5_waves=1!)
        T_pf = 2048
        rpp_pf = 64
        pages_pf = ctx // rpp_pf
        pool_pf = _make_realkv_pool(1, pages_pf, rpp_pf, dev, seed=13999)
        pt_pf = torch.arange(pages_pf, dtype=torch.int32, device=dev).unsqueeze(0)
        gen_pf = torch.Generator(device=dev).manual_seed(14000)
        q_pf = torch.randint(0, 256, (T_pf, 32, 64), dtype=torch.uint8, device=dev, generator=gen_pf)
        qs_pf = torch.randint(124, 131, (T_pf, 32, 4), dtype=torch.uint8, device=dev, generator=gen_pf)
        w_pf = torch.randn((T_pf, 32), dtype=torch.float32, device=dev, generator=gen_pf) * 0.5
        rr_pf = torch.zeros((T_pf,), dtype=torch.int32, device=dev)
        rl_pf = torch.arange(ctx - T_pf + 1, ctx + 1, dtype=torch.int32, device=dev)
        ws_pf = torch.empty((128 << 20,), dtype=torch.uint8, device=dev)

        tk_tp4 = torch.empty((T_pf, 512), dtype=torch.int32, device=dev)
        cd_tp4 = torch.empty((T_pf, 2048), dtype=torch.int32, device=dev)
        ps_tp4 = torch.empty((T_pf, 512), dtype=torch.int32, device=dev)
        cn_tp4 = torch.empty((T_pf,), dtype=torch.int32, device=dev)
        dist.barrier()
        op.indexer_full_scan_tp_sharded(
            handle, q_pf, qs_pf, w_pf, pool_pf, pt_pf, rr_pf, rl_pf,
            tk_tp4, cd_tp4, rpp_pf, 8, ctx, ws_pf, ps_tp4, cn_tp4, True,
        )
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            tk_tp1 = torch.empty((T_pf, 512), dtype=torch.int32, device=dev)
            cd_tp1 = torch.empty((T_pf, 2048), dtype=torch.int32, device=dev)
            ps_tp1 = torch.empty((T_pf, 512), dtype=torch.int32, device=dev)
            cn_tp1 = torch.empty((T_pf,), dtype=torch.int32, device=dev)
            op.indexer_full_scan(
                q_pf, qs_pf, w_pf, pool_pf, pt_pf, rr_pf, rl_pf,
                tk_tp1, cd_tp1, rpp_pf, 8, ctx, ws_pf, ps_tp1, cn_tp1, True,
            )
            torch.cuda.synchronize()
            assert torch.equal(tk_tp4, tk_tp1), "Prefill P2048 G32 TP4!=TP1 topk mismatch"
            assert torch.equal(cd_tp4, cd_tp1), "Prefill P2048 G32 TP4!=TP1 cand mismatch"
            assert torch.equal(cn_tp4, cn_tp1), "Prefill P2048 G32 TP4!=TP1 cnt mismatch"

        dist.barrier()
        if hasattr(op, "indexer_tp_destroy"):
            op.indexer_tp_destroy(handle)
        dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        import traceback
        err_q.put(f"rank={rank}: {exc}\n{traceback.format_exc()}")


@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_indexer_tp4_dummy_fast_skip_and_prefill_g32() -> None:
    """Verify live 4-GPU NVLink TP4 Indexer dummy-row fast-skip, L2 MR5 (T>=32), and Prefill G32."""
    ctx = mp.get_context("spawn")
    err_q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_indexer_worker, args=(4, port, err_q), nprocs=4, join=True)
    if not err_q.empty():
        pytest.fail(err_q.get())
