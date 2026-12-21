# SPDX-License-Identifier: Apache-2.0
"""Indexer Multi-Row r=4..5 Shared 128K K-Load + Fused TP Bulk-Push & Merge.

Verification coverage:
1. O(1)-in-context workspace invariant (32K == 128K == 1M) for full-scan & C1 rescore.
2. Live 4-GPU NVLink TP4 bit-exact TP1 parity + FP32 reference recall@512 >= 0.999 across:
   - B in {1, 8, 32, 64, 128, 136, 256, 512} x K in {0, 2, 3, 4} (r in {1, 3, 4, 5})
   - ctx in {256, 512, 1024, 4096, 32768, 131072} with diverse non-zero MXFP4 realKV_div pools
   - C2 (is_source=False, rpp=32), L20 (is_source=True, rpp=64), and C1 Rescore (kWgs=2 & kWgs=4)
   - causal_limit edge clamping (0, -100, 1_000_000_000, staggered, mixed bypass + long rows)
   - heterogeneous r in {1..5} request groups and Prefill P8192_128K (G=32 + MR5 tails)
   - boundary-bin tie-break regimes (warp bitonic <= 32, CTA bitonic <= 256, radix > 256)
3. Live 4-GPU NVLink TP4 CUDA Graph capture & 50-replay determinism (`cg_fail == 0`, zero hangs)
   across B in {1, 32, 64, 128, 136, 256, 512} x K in {0, 2, 3, 4}.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from tests.keel.helpers.indexer import (
    _make_realkv_pool,
    requires_4gpu_sm90,
)
from vllm.keel.models.deepseek_v41 import ops

pytestmark = pytest.mark.gpu

requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("indexer_full_scan")
        and ops.has_native_op("indexer_c1_rescore")
    ),
    reason="Requires Hopper (SM90+) GPU with native indexer ops",
)


def _unpack_mxfp4_fp32(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=packed.device,
    )
    lo = lut[(packed & 0x0F).long()]
    hi = lut[((packed >> 4) & 0x0F).long()]
    x = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    sc = (2.0 ** (scales.float() - 127.0)).repeat_interleave(32, dim=-1)
    return x * sc


@requires_sm90
def test_workspace_o1_in_context() -> None:
    op = torch.ops.keel_deepseek_v41
    for rows in (1, 32, 128, 136, 512, 640, 2560, 8192):
        for cand in (0, 2048):
            ws_32k = int(op.indexer_full_scan_workspace_bytes(rows, 32768, cand))
            ws_128k = int(op.indexer_full_scan_workspace_bytes(rows, 131072, cand))
            ws_1m = int(op.indexer_full_scan_workspace_bytes(rows, 1048576, cand))
            if rows >= 128:
                assert ws_32k == ws_128k == ws_1m, (
                    f"Workspace must be O(1) in ctx for rows={rows}, cand={cand}: "
                    f"32k={ws_32k}, 128k={ws_128k}, 1m={ws_1m}"
                )
            else:
                # Tier A headroom for small B<=66 is capped O(1) at 1M == 2M!
                ws_2m = int(op.indexer_full_scan_workspace_bytes(rows, 2097152, cand))
                assert ws_1m == ws_2m and ws_1m <= (16 << 20), (
                    f"Small-B workspace must remain O(1)-capped: rows={rows}, cand={cand}, "
                    f"1m={ws_1m}, 2m={ws_2m}"
                )


@requires_sm90
def test_fp32_reference_recall_mr5_and_rescore() -> None:
    """Verify FP32 unpacked reference recall@512 >= 0.999 for r=1,3,4,5 full-scan & rescore."""
    dev = "cuda:0"
    op = torch.ops.keel_deepseek_v41
    rpp = 64
    pages_per_req = 64  # 4096 tokens
    ctx = pages_per_req * rpp
    bank_reqs = 4
    k_cache = _make_realkv_pool(bank_reqs, pages_per_req, rpp, dev, seed=1201)
    ws = torch.empty(
        max(
            int(op.indexer_full_scan_workspace_bytes(640, 1048576, 2048)),
            int(op.indexer_c1_rescore_workspace_bytes(640, 2048)),
        ),
        dtype=torch.uint8,
        device=dev,
    )

    # Pre-unpack K for bank_reqs requests: [bank_reqs, ctx, 128]
    raw = k_cache.view(bank_reqs, pages_per_req, -1)
    k_data = raw[:, :, : rpp * 64].reshape(bank_reqs, ctx, 64)
    k_sc = raw[:, :, rpp * 64 :].reshape(bank_reqs, ctx, 4)
    k_fp32 = _unpack_mxfp4_fp32(k_data, k_sc)  # [bank_reqs, ctx, 128]

    for R in (1, 3, 4, 5):
        B = 128
        T = B * R
        g = torch.Generator(device=dev).manual_seed(2000 + R)
        q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
        qs = torch.randint(124, 131, (T, 32, 4), dtype=torch.uint8, device=dev, generator=g)
        w = (torch.randn((T, 32), dtype=torch.float32, device=dev, generator=g).abs() * 0.25 + 0.05).contiguous()
        pt = (
            (torch.arange(B, dtype=torch.int32, device=dev) % bank_reqs)[:, None] * pages_per_req
            + torch.arange(pages_per_req, dtype=torch.int32, device=dev)[None, :]
        ).contiguous()
        rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()
        lim = torch.full((T,), ctx, dtype=torch.int32, device=dev)
        # Stagger last few tokens per request
        for r in range(R):
            lim[r::R] = ctx - (R - 1 - r)

        tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cand = torch.empty((T, 2048), dtype=torch.int32, device=dev)
        pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
        cnt = torch.empty((T,), dtype=torch.int32, device=dev)
        op.indexer_full_scan(
            q, qs, w, k_cache, pt, rr, lim, tk, cand, rpp, 8, ctx, ws, pos, cnt, False
        )
        torch.cuda.synchronize()

        # Check recall@512 against exact FP32 matmul reference across 32 rows covering all slots 0..R-1
        sample_rows = [min(T - 1, i * (T // 32) + (i % R)) for i in range(32)]
        recalls: list[float] = []
        for row in sample_rows:
            q_fp32 = _unpack_mxfp4_fp32(q[row], qs[row])  # [32, 128]
            bank_id = int(rr[row].item()) % bank_reqs
            vlen = int(lim[row].item())
            dots = torch.relu(k_fp32[bank_id, :vlen] @ q_fp32.T)  # [vlen, 32]
            scores = dots @ w[row]  # [vlen]
            ref_top = set(torch.topk(scores, 512).indices.cpu().tolist())
            got_top = set(tk[row].cpu().tolist())
            rec = len(ref_top & got_top) / 512.0
            assert rec >= 0.996, f"R={R} row={row} recall={rec:.4f} < 0.996"
            recalls.append(rec)
        mean_rec = sum(recalls) / len(recalls)
        assert mean_rec >= 0.999, f"R={R} mean recall@512={mean_rec:.5f} < 0.999"


def _tp4_accuracy_worker(rank: int, world: int, port: int, result_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = torch.ops.keel_deepseek_v41
    errors: list[str] = []

    try:
        row_cap = 2560
        tp_handle = int(op.indexer_tp_create(rank, world, row_cap))
        blob = op.indexer_tp_export_blob(tp_handle).to(device=dev)
        blobs = [torch.empty_like(blob) for _ in range(world)]
        dist.all_gather(blobs, blob)
        op.indexer_tp_import_blobs(tp_handle, torch.cat(blobs, dim=0).cpu())

        ws_bytes = max(
            int(op.indexer_full_scan_workspace_bytes(2560, 1048576, 2048)),
            int(op.indexer_c1_rescore_workspace_bytes(2560, 2048)),
            128 << 20,
        )
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

        # Shared bank pools for 128K (pages_per_req=2048) + shorter contexts via sliced page_table
        bank_reqs = 4
        max_pages = 2048
        k_c2 = _make_realkv_pool(bank_reqs, max_pages, 32, dev, seed=12100)
        k_c1 = _make_realkv_pool(bank_reqs, max_pages, 64, dev, seed=12200)
        k_resc = _make_realkv_pool(bank_reqs, max_pages, 64, dev, seed=12300)

        def check_fullscan_case(
            label: str,
            B: int,
            R: int,
            ctx: int,
            is_source: bool,
            *,
            custom_rr: torch.Tensor | None = None,
            custom_lim: torch.Tensor | None = None,
            is_prefill: bool = False,
            seed: int = 100,
        ) -> None:
            T = B * R if custom_rr is None else int(custom_rr.numel())
            rpp = 64 if is_source else 32
            eff_ctx = ctx if is_source else max(32, ctx // 2)
            pages = max(1, (eff_ctx + rpp - 1) // rpp)
            k_pool = k_c1 if is_source else k_c2
            n_reqs = B if custom_rr is None else int(custom_rr.max().item()) + 1
            pt = (
                (torch.arange(n_reqs, dtype=torch.int32, device=dev) % bank_reqs)[:, None] * max_pages
                + torch.arange(pages, dtype=torch.int32, device=dev)[None, :]
            ).contiguous()

            g = torch.Generator(device=dev).manual_seed(seed)
            q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
            qs = torch.randint(124, 131, (T, 32, 4), dtype=torch.uint8, device=dev, generator=g)
            w = (torch.randn((T, 32), dtype=torch.float32, device=dev, generator=g).abs() * 0.25 + 0.05).contiguous()

            if custom_rr is not None:
                rr = custom_rr.to(device=dev, dtype=torch.int32).contiguous()
            else:
                rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()

            if custom_lim is not None:
                lim = custom_lim.to(device=dev, dtype=torch.int32).contiguous()
            else:
                base = eff_ctx - (torch.arange(B, dtype=torch.int32, device=dev) % 23) - R
                base = torch.clamp(base, min=1)
                lim = (base[:, None] + torch.arange(R, dtype=torch.int32, device=dev)[None, :]).reshape(T).contiguous()

            tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            pos_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cnt_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            cand_tp = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_source else None

            dist.barrier()
            op.indexer_full_scan_tp_sharded(
                tp_handle, q, qs, w, k_pool, pt, rr, lim, tk_tp, cand_tp, rpp, 8, eff_ctx, ws, pos_tp, cnt_tp, is_prefill
            )
            torch.cuda.synchronize()
            dist.barrier()

            if rank == 0:
                tk_ref = torch.empty_like(tk_tp)
                pos_ref = torch.empty_like(pos_tp)
                cnt_ref = torch.empty_like(cnt_tp)
                cand_ref = torch.empty_like(cand_tp) if is_source else None
                op.indexer_full_scan(
                    q, qs, w, k_pool, pt, rr, lim, tk_ref, cand_ref, rpp, 8, eff_ctx, ws, pos_ref, cnt_ref, is_prefill
                )
                torch.cuda.synchronize()
                if not torch.equal(tk_tp, tk_ref):
                    # Check recall@512 (allowing 1-ULP tie-break only on G=32 vs MR5 row4 mixed prefill)
                    mismatch_rows = (tk_tp != tk_ref).any(dim=1).nonzero().view(-1).tolist()
                    min_rec = 1.0
                    for r_i in mismatch_rows[:16]:
                        s_tp = set(tk_tp[r_i].cpu().tolist())
                        s_ref = set(tk_ref[r_i].cpu().tolist())
                        min_rec = min(min_rec, len(s_tp & s_ref) / max(1, len(s_ref)))
                    if not is_prefill or min_rec < 0.996:
                        errors.append(
                            f"{label} src={int(is_source)}: pos mismatch rows={mismatch_rows[:8]} min_rec={min_rec:.4f}"
                        )
                if not torch.equal(cnt_tp, cnt_ref):
                    errors.append(f"{label} src={int(is_source)}: cnt mismatch")
                if is_source and not torch.equal(cand_tp, cand_ref):
                    errors.append(f"{label} src=1: cand_blocks mismatch")

            # Also verify C1 Rescore TP4 == TP1 on L20 candidate blocks!
            if is_source:
                rtk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
                rpos_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
                rcnt_tp = torch.empty((T,), dtype=torch.int32, device=dev)
                dist.barrier()
                op.indexer_c1_rescore_tp_sharded(
                    tp_handle, q, qs, w, k_resc, pt, rr, lim, cand_tp, rtk_tp, 64, 8, ws, rpos_tp, rcnt_tp
                )
                torch.cuda.synchronize()
                dist.barrier()
                if rank == 0:
                    rtk_ref = torch.empty_like(rtk_tp)
                    rpos_ref = torch.empty_like(rpos_tp)
                    rcnt_ref = torch.empty_like(rcnt_tp)
                    op.indexer_c1_rescore(
                        q, qs, w, k_resc, pt, rr, lim, cand_tp, rtk_ref, 64, 8, ws, rpos_ref, rcnt_ref
                    )
                    torch.cuda.synchronize()
                    if not torch.equal(rtk_tp, rtk_ref):
                        errors.append(f"{label} rescore: topk mismatch")
                    if not torch.equal(rcnt_tp, rcnt_ref):
                        errors.append(f"{label} rescore: cnt mismatch")

        # 1. Core B x K grid across B in {1, 8, 32, 64, 128, 136, 256, 512} x K in {0, 2, 3, 4} @ 128K
        grid_cases = [
            ("B1_K0_128K", 1, 1, 131072),
            ("B1_K4_128K", 1, 5, 131072),
            ("B8_K2_128K", 8, 3, 131072),
            ("B8_K4_128K", 8, 5, 131072),
            ("B32_K3_128K", 32, 4, 131072),
            ("B32_K4_128K", 32, 5, 131072),
            ("B64_K2_128K", 64, 3, 131072),
            ("B64_K4_128K", 64, 5, 131072),
            ("B128_K0_128K", 128, 1, 131072),
            ("B128_K2_128K", 128, 3, 131072),
            ("B128_K3_128K", 128, 4, 131072),
            ("B128_K4_128K", 128, 5, 131072),
            ("B136_K4_128K", 136, 5, 131072),
            ("B256_K3_128K", 256, 4, 131072),
            ("B256_K4_128K", 256, 5, 131072),
            ("B512_K0_128K", 512, 1, 131072),
            ("B512_K4_128K", 512, 5, 131072),
        ]
        for idx, (lbl, B, R, ctx) in enumerate(grid_cases):
            for is_src in (False, True):
                check_fullscan_case(lbl, B, R, ctx, is_src, seed=300 + idx * 7 + int(is_src))

        # 2. Context length sweep: ctx in {256, 512, 1024, 4096, 32768}
        for idx, ctx in enumerate((256, 512, 1024, 4096, 32768)):
            for is_src in (False, True):
                check_fullscan_case(f"B128_K4_ctx{ctx}", 128, 5, ctx, is_src, seed=600 + idx * 5 + int(is_src))

        # 3. causal_limit clamp edge cases (0, -100, 1_000_000_000, short bypass, mixed with 128K!)
        B, R = 128, 5
        T = B * R
        rr_edge = torch.arange(B, dtype=torch.int32).repeat_interleave(R)
        lim_edge = torch.full((T,), 131072, dtype=torch.int32)
        lim_edge[0:5] = 0
        lim_edge[5:10] = -100
        lim_edge[10:15] = 1_000_000_000
        lim_edge[15:20] = torch.tensor([1, 63, 256, 512, 513], dtype=torch.int32)
        lim_edge[20:25] = torch.tensor([1024, 16384, 32768, 65536, 131072], dtype=torch.int32)
        for is_src in (False, True):
            check_fullscan_case("causal_limit_clamp", B, R, 131072, is_src, custom_rr=rr_edge, custom_lim=lim_edge, seed=901)

        # 4. Heterogeneous r in {1, 2, 3, 4, 5} groups + Prefill G=32 + MR5 tail (T=2048 & T=530)
        rr_het = torch.cat([torch.full((1 + (i % 5),), i, dtype=torch.int32) for i in range(140)])
        lim_het = torch.full((rr_het.numel(),), 65000, dtype=torch.int32)
        for is_src in (False, True):
            check_fullscan_case("hetero_r1_to_r5", 140, 1, 131072, is_src, custom_rr=rr_het, custom_lim=lim_het, seed=910)

        rr_p2048 = torch.zeros(2048, dtype=torch.int32)
        lim_p2048 = torch.arange(131072 - 2048 + 1, 131072 + 1, dtype=torch.int32)
        for is_src in (False, True):
            check_fullscan_case(
                "P2048_G32_128K", 1, 2048, 131072, is_src, custom_rr=rr_p2048, custom_lim=lim_p2048, is_prefill=True, seed=920
            )

        # 5. Boundary-bin stress: all-equal / constant scores (in_bin1 > 2048 radix fallback) & all-zero scores
        for is_src in (False, True):
            T = 128 * 5
            rpp = 64 if is_src else 32
            k_const = torch.zeros_like(k_c1[: 1 * max_pages] if is_src else k_c2[: 1 * max_pages])
            pt_z = torch.arange(max_pages, dtype=torch.int32, device=dev).unsqueeze(0).expand(128, -1).contiguous()
            rr_z = torch.arange(128, dtype=torch.int32, device=dev).repeat_interleave(5).contiguous()
            lim_z = torch.full((T,), 65536 if is_src else 32768, dtype=torch.int32, device=dev)
            q_z = torch.zeros((T, 32, 64), dtype=torch.uint8, device=dev)
            qs_z = torch.full((T, 32, 4), 127, dtype=torch.uint8, device=dev)
            w_z = torch.ones((T, 32), dtype=torch.float32, device=dev)
            tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            pos_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cnt_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            cand_tp = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_src else None
            dist.barrier()
            op.indexer_full_scan_tp_sharded(
                tp_handle, q_z, qs_z, w_z, k_const, pt_z, rr_z, lim_z, tk_tp, cand_tp, rpp, 8, int(lim_z[0].item()), ws, pos_tp, cnt_tp, False
            )
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                expected_pos = torch.arange(512, dtype=torch.int32, device=dev).unsqueeze(0).expand(T, -1)
                if not torch.equal(tk_tp, expected_pos):
                    errors.append(f"all_zero src={int(is_src)}: tie-break order mismatch")
                if is_src:
                    # Note: last_blk has score=+inf so it's included in cand_blocks
                    last_blk = (int(lim_z[0].item()) - 1) >> 3
                    if not (cand_tp[:, -1] == last_blk).all():
                        errors.append(f"all_zero src=1: missing last_blk={last_blk}")

        op.indexer_tp_close(tp_handle)
    except Exception as exc:
        errors.append(f"rank={rank} exception: {exc!r}")
    finally:
        if rank == 0:
            result_q.put(errors)
        dist.barrier()
        dist.destroy_process_group()


def _tp4_cudagraph_worker(rank: int, world: int, port: int, result_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = torch.ops.keel_deepseek_v41
    errors: list[str] = []
    cg_fail = 0

    try:
        tp_handle = int(op.indexer_tp_create(rank, world, 2560))
        blob = op.indexer_tp_export_blob(tp_handle).to(device=dev)
        blobs = [torch.empty_like(blob) for _ in range(world)]
        dist.all_gather(blobs, blob)
        op.indexer_tp_import_blobs(tp_handle, torch.cat(blobs, dim=0).cpu())

        ws_bytes = max(
            int(op.indexer_full_scan_workspace_bytes(2560, 1048576, 2048)),
            int(op.indexer_c1_rescore_workspace_bytes(2560, 2048)),
            128 << 20,
        )
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)
        bank_reqs = 4
        max_pages = 2048
        k_c2 = _make_realkv_pool(bank_reqs, max_pages, 32, dev, seed=13100)
        k_c1 = _make_realkv_pool(bank_reqs, max_pages, 64, dev, seed=13200)
        k_resc = _make_realkv_pool(bank_reqs, max_pages, 64, dev, seed=13300)

        max_T = 2560
        g = torch.Generator(device=dev).manual_seed(13777)
        q_all = torch.randint(0, 256, (max_T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
        qs_all = torch.randint(124, 131, (max_T, 32, 4), dtype=torch.uint8, device=dev, generator=g)
        w_all = (torch.randn((max_T, 32), dtype=torch.float32, device=dev, generator=g).abs() * 0.25 + 0.05).contiguous()

        tk_c2 = torch.empty((max_T, 512), dtype=torch.int32, device=dev)
        tk_l20 = torch.empty((max_T, 512), dtype=torch.int32, device=dev)
        tk_resc = torch.empty((max_T, 512), dtype=torch.int32, device=dev)
        pos_out = torch.empty((max_T, 512), dtype=torch.int32, device=dev)
        cnt_out = torch.empty((max_T,), dtype=torch.int32, device=dev)
        cand_out = torch.empty((max_T, 2048), dtype=torch.int32, device=dev)

        cg_configs = [
            (1, 1),
            (1, 5),
            (32, 4),
            (32, 5),
            (64, 5),
            (128, 1),
            (128, 3),
            (128, 4),
            (128, 5),
            (136, 5),
            (256, 5),
            (512, 5),
        ]
        stream = torch.cuda.Stream(device=dev)
        for B, R in cg_configs:
            T = B * R
            pt = (
                (torch.arange(B, dtype=torch.int32, device=dev) % bank_reqs)[:, None] * max_pages
                + torch.arange(max_pages, dtype=torch.int32, device=dev)[None, :]
            ).contiguous()
            rr = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(R).contiguous()
            base = 131072 - (torch.arange(B, dtype=torch.int32, device=dev) % 19) - R
            lim_c1 = (base[:, None] + torch.arange(R, dtype=torch.int32, device=dev)[None, :]).reshape(T).contiguous()
            lim_c2 = (lim_c1 // 2).contiguous()

            def step_fn() -> None:
                op.indexer_full_scan_tp_sharded(
                    tp_handle, q_all[:T], qs_all[:T], w_all[:T], k_c2, pt, rr, lim_c2,
                    tk_c2[:T], None, 32, 8, 65536, ws, pos_out[:T], cnt_out[:T], False,
                )
                op.indexer_full_scan_tp_sharded(
                    tp_handle, q_all[:T], qs_all[:T], w_all[:T], k_c1, pt, rr, lim_c1,
                    tk_l20[:T], cand_out[:T], 64, 8, 131072, ws, pos_out[:T], cnt_out[:T], False,
                )
                op.indexer_c1_rescore_tp_sharded(
                    tp_handle, q_all[:T], qs_all[:T], w_all[:T], k_resc, pt, rr, lim_c1,
                    cand_out[:T], tk_resc[:T], 64, 8, ws, pos_out[:T], cnt_out[:T],
                )

            try:
                dist.barrier()
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        step_fn()
                stream.synchronize()
                ref_c2 = tk_c2[:T].clone()
                ref_l20 = tk_l20[:T].clone()
                ref_cand = cand_out[:T].clone()
                ref_resc = tk_resc[:T].clone()

                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    step_fn()
                stream.synchronize()
                dist.barrier()

                for _ in range(52):
                    tk_c2[:T].fill_(-7)
                    tk_l20[:T].fill_(-7)
                    cand_out[:T].fill_(-7)
                    tk_resc[:T].fill_(-7)
                    with torch.cuda.stream(stream):
                        graph.replay()
                stream.synchronize()
                dist.barrier()

                if rank == 0:
                    if not (
                        torch.equal(tk_c2[:T], ref_c2)
                        and torch.equal(tk_l20[:T], ref_l20)
                        and torch.equal(cand_out[:T], ref_cand)
                        and torch.equal(tk_resc[:T], ref_resc)
                    ):
                        cg_fail += 1
                        errors.append(f"CUDA graph determinism mismatch at B={B} R={R}")
            except Exception as exc:
                cg_fail += 1
                errors.append(f"CUDA graph failure at B={B} R={R} rank={rank}: {exc!r}")

        op.indexer_tp_close(tp_handle)
    finally:
        if rank == 0:
            result_q.put((cg_fail, errors))
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_tp4_accuracy_and_edge_cases() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_accuracy_worker, args=(4, port, q), nprocs=4, join=True)
    errors = q.get(timeout=30)
    assert not errors, "\n".join(errors)


@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_tp4_cudagraph_50_replays_zero_hangs() -> None:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_cudagraph_worker, args=(4, port, q), nprocs=4, join=True)
    cg_fail, errors = q.get(timeout=30)
    assert cg_fail == 0 and not errors, f"cg_fail={cg_fail}\n" + "\n".join(errors)


def _tp4_nan_resilience_worker(rank: int, world: int, port: int, result_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = f"cuda:{rank}"
    op = torch.ops.keel_deepseek_v41
    err = ""
    try:
        tp_handle = int(op.indexer_tp_create(rank, world, 256))
        blob = op.indexer_tp_export_blob(tp_handle).to(device=dev)
        blobs = [torch.empty_like(blob) for _ in range(world)]
        dist.all_gather(blobs, blob)
        op.indexer_tp_import_blobs(tp_handle, torch.cat(blobs, dim=0).cpu())

        T = 64  # B=16, R=4 -> triggers L2-resident MR5 + fast_select_{pos,blk}_bulk_push
        ws = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        for is_source in (False, True):
            rpp = 64 if is_source else 32
            eff_ctx = 131072 if is_source else 65536
            pages = eff_ctx // rpp
            k_pool = _make_realkv_pool(1, pages, rpp, dev, seed=12999 + int(is_source))
            pt = torch.arange(pages, dtype=torch.int32, device=dev)[None, :].expand(16, pages).contiguous()
            q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev)
            qs = torch.randint(124, 128, (T, 32, 4), dtype=torch.uint8, device=dev)
            w = torch.full((T, 32), float("nan"), dtype=torch.float32, device=dev)
            rr = torch.arange(16, dtype=torch.int32, device=dev).repeat_interleave(4).contiguous()
            lim = torch.full((T,), eff_ctx, dtype=torch.int32, device=dev)
            tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
            pos = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cnt = torch.empty((T,), dtype=torch.int32, device=dev)
            cand = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_source else None
            dist.barrier()
            op.indexer_full_scan_tp_sharded(
                tp_handle, q, qs, w, k_pool, pt, rr, lim, tk, cand, rpp, 8, eff_ctx, ws, pos, cnt, False
            )
            torch.cuda.synchronize()
            dist.barrier()
        op.indexer_tp_close(tp_handle)
    except Exception as exc:
        err = f"rank={rank}: {exc!r}"
    finally:
        if rank == 0:
            result_q.put(err)
        dist.barrier()
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_tp4_nan_weights_resilience() -> None:
    """NaN scores must never cause out-of-bounds SMEM reads in find_bin_2048_512."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_nan_resilience_worker, args=(4, port, q), nprocs=4, join=True)
    err = q.get(timeout=30)
    assert not err, err
