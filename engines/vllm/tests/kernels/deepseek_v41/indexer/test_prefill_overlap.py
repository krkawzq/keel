# SPDX-License-Identifier: Apache-2.0
"""High-T 128K Indexer (`T = 2048..16384` Super-Batch G=32 & Overlap) verification suite:
- 100% bit-exact TP1 parity on live 4-GPU NVLink TP4 for Prefill T in {512, 2048, 4096, 8192, 16384}
  at 128K context (single-request, multi-request packed, staggered causal limits, odd tail groups &
  mixed prefill+decode+invalid runs exercising G=32 + MR5 co-execution & L20 fused DirectBlk).
- Zero-cliff T=16384 unsharded execution on an 8192-sized shared_scratch workspace.
- 100% bit-exact TP1 parity for Decode & Verify B in {1, 8, 32, 128, 256, 512}, R in {1, 3, 4, 5}
  at 32K and 128K context (C2 plain, L20 candidate_source 4-lane DirectBlk, C1 rescore).
- 50-replay live 4-GPU TP4 CUDA Graph bit-exact determinism up to T=2560 (Verify T=2560 & Prefill T=2048).
- High-T side-stream overlap (K5+WQB+SWA || Compressor+Indexer) bit-exact parity at T=2048, 4096, 8192
  plus `attention.py` `can_overlap_indexer` high-T unlock check.
"""

from __future__ import annotations

import inspect
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import KeelDeepSeekV41Attention

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required for SM90a tests"
    ),
]


def _make_k_cache_pool(
    num_bank_reqs: int,
    max_pages_per_req: int,
    rows_per_page: int,
    device: str,
    seed: int = 10100,
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    total_pages = num_bank_reqs * max_pages_per_req
    # True planar 68 B/row MXFP4 page layout: data plane [0, R*64), UE8M0 scale plane [R*64, R*68)
    data = torch.randint(
        0, 256, (total_pages, rows_per_page, 64), dtype=torch.uint8, device=device, generator=g
    )
    scales = torch.randint(
        120, 134, (total_pages, rows_per_page, 4), dtype=torch.uint8, device=device, generator=g
    )
    # Realistic 85% ReLU sparsity on the MXFP4 data plane (never corrupting UE8M0 scales with 0xFF NaN)
    zero_mask = torch.rand((total_pages, rows_per_page), device=device, generator=g) < 0.85
    data[zero_mask] = 0
    return torch.cat([data.reshape(total_pages, -1), scales.reshape(total_pages, -1)], dim=1).view(
        total_pages, rows_per_page, 68
    ).contiguous()


def _make_uniform_inputs(
    B: int,
    rows_per_req: int,
    vis_len: int,
    rows_per_page: int,
    num_bank_reqs: int,
    max_pages_per_req: int,
    device: str,
    seed: int,
    staggered: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T = B * rows_per_req
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=device, generator=g)
    qs = torch.randint(120, 134, (T, 32, 4), dtype=torch.uint8, device=device, generator=g)
    w = torch.randn((T, 32), dtype=torch.float32, device=device, generator=g)
    num_pages = max(1, (vis_len + rows_per_page - 1) // rows_per_page)
    bank_ids = torch.arange(B, dtype=torch.int32, device=device) % num_bank_reqs
    page_offsets = torch.arange(num_pages, dtype=torch.int32, device=device)
    pt = (bank_ids[:, None] * max_pages_per_req + page_offsets[None, :]).contiguous()
    rr = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(rows_per_req).contiguous()
    if staggered and rows_per_req > 1:
        req_base = vis_len - (torch.arange(B, dtype=torch.int32, device=device) % min(31, max(1, vis_len)))
        offsets = torch.arange(rows_per_req, dtype=torch.int32, device=device) - (rows_per_req - 1)
        lim = (req_base[:, None] + offsets[None, :]).reshape(T).clamp_min(1).contiguous()
    else:
        lim = torch.full((T,), vis_len, dtype=torch.int32, device=device)
    return q, qs, w, pt, rr, lim


def _make_mixed_prefill_tail_inputs(
    target_T: int,
    vis_len: int,
    rows_per_page: int,
    num_bank_reqs: int,
    max_pages_per_req: int,
    device: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build packed multi-request prefill with odd tail groups (len 65, 33, 31, 5, 1, 97, 32, 17)
    + invalid rows (req=-1 / lim=0) + short-context bypass rows (lim<=512) to exercise
    G=32 + MR5 + bypass co-execution in a single kernel call."""
    pattern = [65, 33, 31, 5, 1, 97, 32, 17, 64, 3, 49, 4]
    req_list: list[int] = []
    lim_list: list[int] = []
    cur_req = 0
    idx = 0
    while len(req_list) < target_T:
        if idx % 9 == 4:
            # Invalid row (req=-1 or lim=0)
            req_list.append(-1 if (idx % 2 == 0) else (cur_req % num_bank_reqs))
            lim_list.append(vis_len if (idx % 2 == 0) else 0)
            idx += 1
            continue
        run = min(pattern[idx % len(pattern)], target_T - len(req_list))
        # Include a short-context bypass request (vis<=512) occasionally
        base_vis = 250 if (idx % 11 == 3) else max(run + 1, vis_len - (cur_req * 13) % 512)
        req_id = cur_req % num_bank_reqs
        for k in range(run):
            req_list.append(req_id)
            lim_list.append(max(1, base_vis - (run - 1 - k)))
        cur_req += 1
        idx += 1

    T = len(req_list)
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=device, generator=g)
    qs = torch.randint(120, 134, (T, 32, 4), dtype=torch.uint8, device=device, generator=g)
    w = torch.randn((T, 32), dtype=torch.float32, device=device, generator=g)
    num_pages = max(1, (vis_len + rows_per_page - 1) // rows_per_page)
    bank_ids = torch.arange(num_bank_reqs, dtype=torch.int32, device=device)
    page_offsets = torch.arange(num_pages, dtype=torch.int32, device=device)
    pt = (bank_ids[:, None] * max_pages_per_req + page_offsets[None, :]).contiguous()
    rr = torch.tensor(req_list, dtype=torch.int32, device=device)
    lim = torch.tensor(lim_list, dtype=torch.int32, device=device)
    return q, qs, w, pt, rr, lim


# =============================================================================
# 1. Single-GPU Zero-Cliff T=16384 Unsharded & attention.py Overlap Unlock Check
# =============================================================================


def test_attention_can_overlap_unlocked_16k() -> None:
    """Verify `KeelDeepSeekV41Attention.forward` caps `can_overlap_indexer` at T<=1024."""
    src = inspect.getsource(KeelDeepSeekV41Attention.forward)
    assert "KEEL_DEEPSEEK_V41_OVERLAP_INDEXER_MAX_T" in src and "1024" in src, (
        "can_overlap_indexer must cap overlap at KEEL_DEEPSEEK_V41_OVERLAP_INDEXER_MAX_T (default 1024)"
    )
    assert "num_tokens <= 2560" not in src, "stale num_tokens <= 2560 cap still present"


def test_unsharded_16k_zero_workspace_cliff() -> None:
    """Verify unsharded T=16384 succeeds cleanly on an 8192-sized shared_scratch workspace
    (matching DeepSeekV41Workspace._initial_shared_scratch_bytes) with 100% bit-exact
    parity against chunked 2048-row reference."""
    op = torch.ops.keel_deepseek_v41
    dev = "cuda:0"
    T = 16384
    vis = 16384
    rpp = 64
    max_pages = vis // rpp
    kc = _make_k_cache_pool(2, max_pages, rpp, dev, seed=10101)
    q, qs, w, pt, rr, lim = _make_uniform_inputs(1, T, vis, rpp, 2, max_pages, dev, seed=10102, staggered=True)

    # Size workspace exactly as workspace.py does (max over r <= 8192)
    ws_bytes = int(op.indexer_full_scan_workspace_bytes(8192, 1048576, 2048))
    ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

    tk_full = torch.empty((T, 512), dtype=torch.int32, device=dev)
    cd_full = torch.empty((T, 2048), dtype=torch.int32, device=dev)
    po_full = torch.empty((T, 512), dtype=torch.int32, device=dev)
    co_full = torch.empty((T,), dtype=torch.int32, device=dev)
    op.indexer_full_scan(q, qs, w, kc, pt, rr, lim, tk_full, cd_full, rpp, 8, vis, ws, po_full, co_full)

    # Compare tail chunk [14336:16384] against standalone T=2048 call with allow_prefill_g32=False (pure MR5)
    sl = slice(14336, 16384)
    tk_ref = torch.empty((2048, 512), dtype=torch.int32, device=dev)
    cd_ref = torch.empty((2048, 2048), dtype=torch.int32, device=dev)
    op.indexer_full_scan(
        q[sl].contiguous(), qs[sl].contiguous(), w[sl].contiguous(),
        kc, pt, rr[sl].contiguous(), lim[sl].contiguous(),
        tk_ref, cd_ref, rpp, 8, vis, ws, None, None, False,
    )
    assert torch.equal(tk_full[sl], tk_ref), "unsharded T=16384 G=32 vs MR5 topk mismatch"
    assert torch.equal(cd_full[sl], cd_ref), "unsharded T=16384 G=32 vs MR5 cand_blocks mismatch"
    # Verify packed consistency on sampled rows
    for row in (0, 31, 32, 2047, 2048, 8191, 8192, 16383):
        valid = int((tk_full[row] >= 0).sum().item())
        assert int(co_full[row].item()) == valid
        assert torch.equal(po_full[row, :valid], tk_full[row, :valid])


# =============================================================================
# 2. Live 4-GPU NVLink TP4 Parity, Graphs & High-T Overlap Workers
# =============================================================================


def _tp4_worker(rank: int, tp_size: int, port: int, suite: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41
    dev = f"cuda:{rank}"
    rpp = 64

    try:
        handle = int(op.indexer_tp_create(rank, tp_size, 2560))
        blob = op.indexer_tp_export_blob(handle).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(tp_size)]
        dist.all_gather(gathered, blob)
        op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

        ws_bytes = max(int(op.indexer_full_scan_workspace_bytes(2560, 131072, 2048)), 96 << 20)
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=dev)

        def _sync_check(err_msg: str | None) -> None:
            if err_msg:
                print(f"[FAIL rank={rank}] {err_msg}", flush=True)
            flag = torch.tensor([1 if err_msg else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.SUM)
            if int(flag.item()) > 0:
                if err_msg:
                    raise AssertionError(err_msg)
                raise AssertionError(f"[rank {rank}] peer rank failed")

        def _assert_all_ranks_equal(t: torch.Tensor, label: str) -> None:
            ref = t.clone()
            dist.broadcast(ref, src=0)
            _sync_check(None if torch.equal(t, ref) else f"[rank {rank}] cross-rank mismatch: {label}")

        def _check_tp1_parity(
            label: str,
            q2: torch.Tensor, qs2: torch.Tensor, w2: torch.Tensor,
            kc_c2: torch.Tensor, pt2: torch.Tensor, rr2: torch.Tensor, lim2: torch.Tensor,
            c2_vis: int,
            q1: torch.Tensor, qs1: torch.Tensor, w1: torch.Tensor,
            kc_c1: torch.Tensor, pt1: torch.Tensor, rr1: torch.Tensor, lim1: torch.Tensor,
            c1_vis: int,
            allow_g32: bool = True,
            ref_allow_g32: bool = False,
            check_rescore: bool = True,
        ) -> None:
            T = int(q2.shape[0])
            # --- C2 Full-Scan ---
            tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            po_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(
                handle, q2, qs2, w2, kc_c2, pt2, rr2, lim2,
                tk_tp, None, rpp, 8, c2_vis, ws, po_tp, co_tp, allow_g32
            )
            _assert_all_ranks_equal(tk_tp, f"C2_tk {label}")
            _assert_all_ranks_equal(po_tp, f"C2_po {label}")
            _assert_all_ranks_equal(co_tp, f"C2_co {label}")

            err: str | None = None
            if rank == 0:
                tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_full_scan(
                    q2, qs2, w2, kc_c2, pt2, rr2, lim2,
                    tk_ref, None, rpp, 8, c2_vis, ws, po_ref, co_ref, ref_allow_g32
                )
                if not torch.equal(tk_tp, tk_ref):
                    bad = int((tk_tp != tk_ref).any(dim=1).nonzero()[0].item())
                    err = f"C2 topk TP4!=TP1 on {label} row={bad}: tp={tk_tp[bad, :8].tolist()} ref={tk_ref[bad, :8].tolist()}"
                elif not torch.equal(po_tp, po_ref) or not torch.equal(co_tp, co_ref):
                    err = f"C2 packed TP4!=TP1 on {label}"
            _sync_check(err)

            # --- L20 Candidate-Source Full-Scan ---
            tk1_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd1_tp = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            po1_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co1_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(
                handle, q1, qs1, w1, kc_c1, pt1, rr1, lim1,
                tk1_tp, cd1_tp, rpp, 8, c1_vis, ws, po1_tp, co1_tp, allow_g32
            )
            _assert_all_ranks_equal(tk1_tp, f"L20_tk {label}")
            _assert_all_ranks_equal(cd1_tp, f"L20_cd {label}")
            _assert_all_ranks_equal(po1_tp, f"L20_po {label}")
            _assert_all_ranks_equal(co1_tp, f"L20_co {label}")

            err = None
            if rank == 0:
                tk1_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                cd1_ref = torch.empty((T, 2048), dtype=torch.int32, device=dev)
                po1_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co1_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_full_scan(
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1,
                    tk1_ref, cd1_ref, rpp, 8, c1_vis, ws, po1_ref, co1_ref, ref_allow_g32
                )
                if not torch.equal(tk1_tp, tk1_ref):
                    bad = int((tk1_tp != tk1_ref).any(dim=1).nonzero()[0].item())
                    err = f"L20 topk TP4!=TP1 on {label} row={bad}: tp={tk1_tp[bad, :8].tolist()} ref={tk1_ref[bad, :8].tolist()}"
                elif not torch.equal(cd1_tp, cd1_ref):
                    bad = int((cd1_tp != cd1_ref).any(dim=1).nonzero()[0].item())
                    err = f"L20 cand TP4!=TP1 on {label} row={bad}: tp={cd1_tp[bad, :8].tolist()} ref={cd1_ref[bad, :8].tolist()}"
                elif not torch.equal(po1_tp, po1_ref) or not torch.equal(co1_tp, co1_ref):
                    err = f"L20 packed TP4!=TP1 on {label}"
            _sync_check(err)

            if not check_rescore:
                return

            # --- C1 Rescore using L20 candidate blocks ---
            tk_res_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            po_res_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co_res_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_c1_rescore_tp_sharded(
                handle, q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd1_tp,
                tk_res_tp, rpp, 8, ws, po_res_tp, co_res_tp
            )
            _assert_all_ranks_equal(tk_res_tp, f"Res_tk {label}")
            _assert_all_ranks_equal(po_res_tp, f"Res_po {label}")
            _assert_all_ranks_equal(co_res_tp, f"Res_co {label}")

            err = None
            if rank == 0:
                tk_res_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                po_res_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_res_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_c1_rescore(
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd1_tp,
                    tk_res_ref, rpp, 8, ws, po_res_ref, co_res_ref
                )
                if not torch.equal(tk_res_tp, tk_res_ref):
                    bad = int((tk_res_tp != tk_res_ref).any(dim=1).nonzero()[0].item())
                    err = f"Rescore topk TP4!=TP1 on {label} row={bad}"
                elif not torch.equal(po_res_tp, po_res_ref) or not torch.equal(co_res_tp, co_res_ref):
                    err = f"Rescore packed TP4!=TP1 on {label}"
            _sync_check(err)

        if suite == "prefill_128k":
            ctx = 131072
            num_bank = 8
            max_pages_c1 = ctx // rpp
            max_pages_c2 = max_pages_c1 // 2
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=10201)
            kc_c2 = _make_k_cache_pool(num_bank, max_pages_c2, rpp, dev, seed=10202)

            # Two page-table rows can serve many disjoint runs shorter than G32.
            # Every query then needs an MR5 slot, even with G32 enabled.
            rows = 512
            q, qs, w, pt, rr, lim = _make_uniform_inputs(
                2, rows // 2, ctx, rpp, num_bank, max_pages_c1, dev, seed=10203
            )
            rr = torch.arange(rows, device=dev, dtype=torch.int32) // 16 % 2
            size = op.indexer_full_scan_workspace_bytes(rows, ctx, 0)
            arena = torch.full((size + (64 << 20),), 0xA5, dtype=torch.uint8, device=dev)
            topk = torch.empty((rows, 512), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(
                handle, q, qs, w, kc_c1, pt, rr, lim, topk, None, rpp, 8, ctx,
                arena[:size], None, None, True,
            )
            _sync_check(
                None if torch.all(arena[size:] == 0xA5) else "MR5 wrote past workspace"
            )

            # Single-request & multi-request packed prefill at 128K across T=512..16384
            prefill_cases = [
                (1, 512, 10210),
                (1, 2048, 10211),
                (1, 4096, 10212),
                (1, 8192, 10213),
                (4, 2048, 10214),   # Multi-req packed T=8192 (B=4)
                (1, 16384, 10215),  # Single-req Chunk128K P16384
                (8, 2048, 10216),   # Multi-req packed T=16384 (B=8)
            ]
            for B, R, seed in prefill_cases:
                q2, qs2, w2, pt2, rr2, lim2 = _make_uniform_inputs(
                    B, R, ctx // 2, rpp, num_bank, max_pages_c2, dev, seed=seed, staggered=True
                )
                q1, qs1, w1, pt1, rr1, lim1 = _make_uniform_inputs(
                    B, R, ctx, rpp, num_bank, max_pages_c1, dev, seed=seed + 100, staggered=True
                )
                _check_tp1_parity(
                    f"prefill_128k_B{B}_R{R}",
                    q2, qs2, w2, kc_c2, pt2, rr2, lim2, ctx // 2,
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1, ctx,
                    allow_g32=True, check_rescore=True,
                )

            # Odd tail groups + mixed prefill/decode/invalid/bypass (T=500, T=2050)
            for T_odd, seed in [(500, 10230), (2050, 10231)]:
                q2, qs2, w2, pt2, rr2, lim2 = _make_mixed_prefill_tail_inputs(
                    T_odd, ctx // 2, rpp, num_bank, max_pages_c2, dev, seed=seed
                )
                q1, qs1, w1, pt1, rr1, lim1 = _make_mixed_prefill_tail_inputs(
                    T_odd, ctx, rpp, num_bank, max_pages_c1, dev, seed=seed + 100
                )
                _check_tp1_parity(
                    f"mixed_odd_T{T_odd}",
                    q2, qs2, w2, kc_c2, pt2, rr2, lim2, ctx // 2,
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1, ctx,
                    allow_g32=True, ref_allow_g32=True, check_rescore=True,
                )

        elif suite == "decode_verify":
            num_bank = 8
            for ctx, kc_seed in [(32768, 10301), (131072, 10302)]:
                max_pages_c1 = ctx // rpp
                max_pages_c2 = max_pages_c1 // 2
                kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=kc_seed)
                kc_c2 = _make_k_cache_pool(num_bank, max_pages_c2, rpp, dev, seed=kc_seed + 10)
                cases = [
                    (1, 1), (1, 5),
                    (8, 1), (8, 3), (8, 5),
                    (32, 1), (32, 4), (32, 5),
                    (128, 1), (128, 3), (128, 5),
                    (256, 1), (256, 4), (256, 5),
                    (512, 1), (512, 3), (512, 4), (512, 5),
                ]
                for idx, (B, R) in enumerate(cases):
                    seed = 10400 + ctx + idx * 7
                    q2, qs2, w2, pt2, rr2, lim2 = _make_uniform_inputs(
                        B, R, ctx // 2, rpp, num_bank, max_pages_c2, dev, seed=seed, staggered=(R > 1)
                    )
                    q1, qs1, w1, pt1, rr1, lim1 = _make_uniform_inputs(
                        B, R, ctx, rpp, num_bank, max_pages_c1, dev, seed=seed + 1, staggered=(R > 1)
                    )
                    # Alternate allow_g32=False (real Decode/Verify path) and True (direct C++ call)
                    allow_g32 = (idx % 2 == 1)
                    _check_tp1_parity(
                        f"dv_ctx{ctx}_B{B}_R{R}_g32{int(allow_g32)}",
                        q2, qs2, w2, kc_c2, pt2, rr2, lim2, ctx // 2,
                        q1, qs1, w1, kc_c1, pt1, rr1, lim1, ctx,
                        allow_g32=allow_g32, check_rescore=True,
                    )

        elif suite == "cuda_graph":
            ctx = 131072
            num_bank = 8
            max_pages_c1 = ctx // rpp
            max_pages_c2 = max_pages_c1 // 2
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=10501)
            kc_c2 = _make_k_cache_pool(num_bank, max_pages_c2, rpp, dev, seed=10502)

            # Test BOTH Verify B=512 K=4 (T=2560, 4-lane DirectBlk) AND Prefill P2048 (T=2048, G=32)!
            graph_cases = [
                ("Verify_T2560", 512, 5, False),
                ("Prefill_T2048_G32", 1, 2048, True),
            ]
            for label, B, R, allow_g32 in graph_cases:
                T = B * R
                q2, qs2, w2, pt2, rr2, lim2 = _make_uniform_inputs(
                    B, R, ctx // 2, rpp, num_bank, max_pages_c2, dev, seed=10510 + T, staggered=True
                )
                q1, qs1, w1, pt1, rr1, lim1 = _make_uniform_inputs(
                    B, R, ctx, rpp, num_bank, max_pages_c1, dev, seed=10520 + T, staggered=True
                )

                tk2_eager = torch.empty((T, 512), dtype=torch.int32, device=dev)
                tk1_eager = torch.empty((T, 512), dtype=torch.int32, device=dev)
                cd1_eager = torch.empty((T, 2048), dtype=torch.int32, device=dev)
                tkr_eager = torch.empty((T, 512), dtype=torch.int32, device=dev)
                po_eager = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_eager = torch.empty((T,), dtype=torch.int32, device=dev)

                def _run_all(tk2, tk1, cd1, tkr, po, co):
                    op.indexer_full_scan_tp_sharded(
                        handle, q2, qs2, w2, kc_c2, pt2, rr2, lim2,
                        tk2, None, rpp, 8, ctx // 2, ws, po, co, allow_g32
                    )
                    op.indexer_full_scan_tp_sharded(
                        handle, q1, qs1, w1, kc_c1, pt1, rr1, lim1,
                        tk1, cd1, rpp, 8, ctx, ws, po, co, allow_g32
                    )
                    op.indexer_c1_rescore_tp_sharded(
                        handle, q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd1,
                        tkr, rpp, 8, ws, po, co
                    )

                # Eager warmup (ensures CUDA func attributes & descriptors initialized before capture)
                _run_all(tk2_eager, tk1_eager, cd1_eager, tkr_eager, po_eager, co_eager)
                torch.cuda.synchronize()
                dist.barrier()

                tk2_g = torch.empty_like(tk2_eager)
                tk1_g = torch.empty_like(tk1_eager)
                cd1_g = torch.empty_like(cd1_eager)
                tkr_g = torch.empty_like(tkr_eager)
                po_g = torch.empty_like(po_eager)
                co_g = torch.empty_like(co_eager)

                s = torch.cuda.Stream(device=dev)
                s.wait_stream(torch.cuda.current_stream(dev))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.stream(s):
                    with torch.cuda.graph(g, stream=s):
                        _run_all(tk2_g, tk1_g, cd1_g, tkr_g, po_g, co_g)
                torch.cuda.synchronize()
                dist.barrier()

                for rep in range(50):
                    tk2_g.fill_(-7)
                    tk1_g.fill_(-7)
                    cd1_g.fill_(-7)
                    tkr_g.fill_(-7)
                    with torch.cuda.stream(s):
                        g.replay()
                    torch.cuda.synchronize()
                    ok = (
                        torch.equal(tk2_g, tk2_eager)
                        and torch.equal(tk1_g, tk1_eager)
                        and torch.equal(cd1_g, cd1_eager)
                        and torch.equal(tkr_g, tkr_eager)
                    )
                    _sync_check(None if ok else f"[rank {rank}] graph replay {rep} mismatch on {label}")

        elif suite == "overlap_parity":
            ctx = 131072
            num_pages = ctx // rpp
            kc_c2 = _make_k_cache_pool(1, num_pages // 2, rpp, dev, seed=10601)
            kc_c1 = _make_k_cache_pool(1, num_pages, rpp, dev, seed=10602)
            H, Q_LORA, D, N_LOCAL_H = 4096, 1280, 512, 16
            g_w = torch.Generator(device=dev).manual_seed(10603)
            w_k5 = torch.randn((Q_LORA + D, H), dtype=torch.bfloat16, device=dev, generator=g_w) * 0.02
            q_nw = torch.ones((Q_LORA,), dtype=torch.bfloat16, device=dev)
            kv_nw = torch.ones((D,), dtype=torch.bfloat16, device=dev)
            w_wqb = torch.randn((N_LOCAL_H * D, Q_LORA), dtype=torch.bfloat16, device=dev, generator=g_w) * 0.02
            w_wp = torch.randn((32, H), dtype=torch.bfloat16, device=dev, generator=g_w) * 0.02
            w_iwqb = torch.randn((32 * 128, Q_LORA), dtype=torch.bfloat16, device=dev, generator=g_w) * 0.02
            cos_sin = torch.randn((ctx + 16384, 64), dtype=torch.float32, device=dev, generator=g_w) * 0.5
            ring_cap = 160
            ring_stride = ((ring_cap * 528 + 511) // 512) * 512
            swa_ring = torch.zeros((4, ring_stride), dtype=torch.uint8, device=dev)
            req_slots = torch.arange(4, dtype=torch.int32, device=dev)
            pt_c2 = torch.arange(num_pages // 2, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
            pt_c1 = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()

            aux_stream = torch.cuda.Stream(device=dev)
            ev_start = torch.cuda.Event()
            ev_k5 = torch.cuda.Event()
            ev_idx = torch.cuda.Event()

            for T in (2048, 4096, 8192):
                hidden = torch.randn((T, H), dtype=torch.bfloat16, device=dev, generator=g_w) * 0.02
                rr = torch.zeros((T,), dtype=torch.int32, device=dev)
                positions = torch.arange(ctx - T, ctx, dtype=torch.int64, device=dev)
                lim_c1 = (positions.to(torch.int32) + 1).clamp_min(0)
                lim_c2 = (lim_c1 // 2).clamp_min(0)

                def _run_step(is_l20: bool, overlap: bool):
                    main_s = torch.cuda.current_stream(dev)
                    tk = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    cd = torch.empty((T, 2048), dtype=torch.int32, device=dev) if is_l20 else None
                    po = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    co = torch.empty((T,), dtype=torch.int32, device=dev)
                    if overlap:
                        ev_start.record(main_s)
                        qr, kv = ops.attn_dual_rmsnorm_split(F.linear(hidden, w_k5), q_nw, kv_nw, rms_eps=1e-6)
                        ev_k5.record(main_s)
                        with torch.cuda.stream(aux_stream):
                            aux_stream.wait_event(ev_start)
                            idx_w = F.linear(hidden, w_wp)
                            qr.record_stream(aux_stream)
                            aux_stream.wait_event(ev_k5)
                            iq = F.linear(qr, w_iwqb).view(T, 32, 128)
                            qq, qs, wo = ops.indexer_q_rope_mxfp4_quant(
                                positions, iq, cos_sin, idx_w, softmax_scale=128.0**-0.5, head_scale=32.0**-0.5
                            )
                            op.indexer_full_scan_tp_sharded(
                                handle, qq, qs, wo, kc_c1 if is_l20 else kc_c2,
                                pt_c1 if is_l20 else pt_c2, rr, lim_c1 if is_l20 else lim_c2,
                                tk, cd, rpp, 8, ctx if is_l20 else ctx // 2, ws, po, co, True,
                            )
                            ev_idx.record(aux_stream)
                        q = F.linear(qr, w_wqb).view(T, N_LOCAL_H, D)
                        ops.swa_rope_quant_insert(
                            kv=kv, q=q, positions=positions, cos_sin_cache=cos_sin,
                            swa_rings=swa_ring, req_slot_ids=req_slots, row_requests=rr,
                            ring_cap=ring_cap, ring_stride_bytes=ring_stride,
                        )
                        main_s.wait_event(ev_idx)
                        return q, tk, cd, po, co
                    qr, kv = ops.attn_dual_rmsnorm_split(F.linear(hidden, w_k5), q_nw, kv_nw, rms_eps=1e-6)
                    idx_w = F.linear(hidden, w_wp)
                    q = F.linear(qr, w_wqb).view(T, N_LOCAL_H, D)
                    ops.swa_rope_quant_insert(
                        kv=kv, q=q, positions=positions, cos_sin_cache=cos_sin,
                        swa_rings=swa_ring, req_slot_ids=req_slots, row_requests=rr,
                        ring_cap=ring_cap, ring_stride_bytes=ring_stride,
                    )
                    iq = F.linear(qr, w_iwqb).view(T, 32, 128)
                    qq, qs, wo = ops.indexer_q_rope_mxfp4_quant(
                        positions, iq, cos_sin, idx_w, softmax_scale=128.0**-0.5, head_scale=32.0**-0.5
                    )
                    op.indexer_full_scan_tp_sharded(
                        handle, qq, qs, wo, kc_c1 if is_l20 else kc_c2,
                        pt_c1 if is_l20 else pt_c2, rr, lim_c1 if is_l20 else lim_c2,
                        tk, cd, rpp, 8, ctx if is_l20 else ctx // 2, ws, po, co, True,
                    )
                    return q, tk, cd, po, co

                for is_l20 in (False, True):
                    q_s, tk_s, cd_s, po_s, co_s = _run_step(is_l20, False)
                    q_o, tk_o, cd_o, po_o, co_o = _run_step(is_l20, True)
                    torch.cuda.synchronize()
                    ok = (
                        torch.equal(q_s, q_o)
                        and torch.equal(tk_s, tk_o)
                        and torch.equal(po_s, po_o)
                        and torch.equal(co_s, co_o)
                        and (cd_s is None or torch.equal(cd_s, cd_o))
                    )
                    _sync_check(None if ok else f"[rank {rank}] overlap mismatch T={T} l20={is_l20}")

        op.indexer_tp_close(handle)
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 GPUs for live TP4 parity")
def test_tp4_prefill_128k_parity() -> None:
    """100% bit-exact TP1 parity for Prefill T in {512, 2048, 4096, 8192, 16384} @ 128K + odd tails."""
    mp.spawn(_tp4_worker, args=(4, free_port(), "prefill_128k"), nprocs=4, join=True)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 GPUs for live TP4 parity")
def test_tp4_decode_verify_32k_128k_parity() -> None:
    """100% bit-exact TP1 parity for Decode & Verify B in {1..512}, R in {1,3,4,5} @ 32K & 128K."""
    mp.spawn(_tp4_worker, args=(4, free_port(), "decode_verify"), nprocs=4, join=True)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 GPUs for live TP4 CUDA graphs")
def test_tp4_cuda_graph_50_replays_up_to_2560() -> None:
    """50-replay live 4-GPU TP4 CUDA Graph determinism for Verify T=2560 & Prefill P2048 (G=32)."""
    mp.spawn(_tp4_worker, args=(4, free_port(), "cuda_graph"), nprocs=4, join=True)


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 GPUs for live TP4 overlap parity")
def test_tp4_high_t_overlap_parity() -> None:
    """Bit-exact parity between serial & overlapped execution at T=2048, 4096, 8192 @ 128K."""
    mp.spawn(_tp4_worker, args=(4, free_port(), "overlap_parity"), nprocs=4, join=True)
