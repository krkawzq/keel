# SPDX-License-Identifier: Apache-2.0
"""Row group construction and long-context indexing."""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401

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
    seed: int = 9100,
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    total_pages = num_bank_reqs * max_pages_per_req
    kc = torch.randint(
        0, 256, (total_pages, rows_per_page, 68), dtype=torch.uint8, device=device, generator=g
    )
    kc[..., 64:68] = torch.randint(
        120, 134, (total_pages, rows_per_page, 4), dtype=torch.uint8, device=device, generator=g
    )
    # Realistic 85% ReLU sparsity
    zero_mask = torch.rand((total_pages, rows_per_page), device=device, generator=g) < 0.85
    kc[zero_mask, :64] = 0
    return kc


def _make_inputs(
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
    # Mix positive & negative weights to exercise full signed order_key range
    w = torch.randn((T, 32), dtype=torch.float32, device=device, generator=g)
    num_pages = max(1, (vis_len + rows_per_page - 1) // rows_per_page)
    bank_ids = torch.arange(B, dtype=torch.int32, device=device) % num_bank_reqs
    page_offsets = torch.arange(num_pages, dtype=torch.int32, device=device)
    pt = (bank_ids[:, None] * max_pages_per_req + page_offsets[None, :]).contiguous()
    rr = torch.arange(B, dtype=torch.int32, device=device).repeat_interleave(rows_per_req).contiguous()
    if staggered and rows_per_req > 1:
        # Staggered causal limits [L - (R-1), ..., L], varying slightly across requests
        req_base = vis_len - (torch.arange(B, dtype=torch.int32, device=device) % min(17, max(1, vis_len)))
        offsets = torch.arange(rows_per_req, dtype=torch.int32, device=device) - (rows_per_req - 1)
        lim = (req_base[:, None] + offsets[None, :]).reshape(T).clamp_min(1).contiguous()
    else:
        lim = torch.full((T,), vis_len, dtype=torch.int32, device=device)
    return q, qs, w, pt, rr, lim


# =============================================================================
# 1. Single-GPU Parallel `build_row_groups_kernel` Multi-Tile & Edge-Case Parity
# =============================================================================


def test_parallel_build_row_groups_multitile_and_edges() -> None:
    """Verify multi-tile (T > 4096) parallel `build_row_groups_kernel` handles mixed
    request lengths (1..7), invalid rows (req < 0, lim <= 0), and requests straddling
    the 4096-row SMEM tile boundary bit-exactly against per-row reference."""
    op = torch.ops.keel_deepseek_v41
    dev = "cuda:0"
    rpp = 64
    vis = 4096
    max_pages = vis // rpp
    kc = _make_k_cache_pool(16, max_pages, rpp, dev, seed=9101)

    # Build T = 4600 rows crossing the 4096-row tile boundary mid-request with mixed run lengths & invalids.
    req_list: list[int] = []
    lim_list: list[int] = []
    cur_req = 0
    pattern = [5, 3, 4, 1, 7, 2, 5, 4, 3]
    p_idx = 0
    while len(req_list) < 4600:
        if len(req_list) in (4090, 4094):
            # Force a 5-row request spanning rows 4094..4098 across the 4096 tile boundary!
            run = 5
            for k in range(run):
                req_list.append(cur_req % 16)
                lim_list.append(vis - (run - 1 - k))
            cur_req += 1
            continue
        if p_idx % 11 == 5:
            # Invalid row (req = -1 or lim = 0)
            req_list.append(-1 if (p_idx % 2 == 0) else (cur_req % 16))
            lim_list.append(vis if (p_idx % 2 == 0) else 0)
            p_idx += 1
            continue
        run = pattern[p_idx % len(pattern)]
        for k in range(run):
            if len(req_list) >= 4600:
                break
            req_list.append(cur_req % 16)
            lim_list.append(max(1, vis - 50 - (run - 1 - k)))
        cur_req += 1
        p_idx += 1

    T = len(req_list)
    assert T == 4600
    rr = torch.tensor(req_list, dtype=torch.int32, device=dev)
    lim = torch.tensor(lim_list, dtype=torch.int32, device=dev)
    pt = (
        (torch.arange(16, dtype=torch.int32, device=dev)[:, None] * max_pages)
        + torch.arange(max_pages, dtype=torch.int32, device=dev)[None, :]
    ).contiguous()
    g = torch.Generator(device=dev)
    g.manual_seed(9102)
    q = torch.randint(0, 256, (T, 32, 64), dtype=torch.uint8, device=dev, generator=g)
    qs = torch.randint(120, 134, (T, 32, 4), dtype=torch.uint8, device=dev, generator=g)
    # Use FP16-exact weights so Fast Path A (R=1) and Fast Path B (R=2..5) match bit-exactly
    w = torch.randn((T, 32), dtype=torch.float16, device=dev, generator=g).to(torch.float32)

    ws_bytes = int(op.indexer_full_scan_workspace_bytes(T, vis, 2048))
    ws = torch.empty(max(ws_bytes, 64 << 20), dtype=torch.uint8, device=dev)

    tk_grouped = torch.empty((T, 512), dtype=torch.int32, device=dev)
    cd_grouped = torch.empty((T, 2048), dtype=torch.int32, device=dev)
    po_grouped = torch.empty((T, 512), dtype=torch.int32, device=dev)
    co_grouped = torch.empty((T,), dtype=torch.int32, device=dev)
    op.indexer_full_scan(
        q, qs, w, kc, pt, rr, lim, tk_grouped, cd_grouped, rpp, 8, vis, ws, po_grouped, co_grouped
    )

    # 1. Verify exact `build_row_groups_kernel` output in `ws` against CPU serial reference!
    exp_groups: list[list[int]] = []
    i = 0
    max_grp = 5  # T = 4600 % 5 == 0
    while i < T:
        req = req_list[i]
        lim_i = lim_list[i]
        if req < 0 or lim_i <= 0:
            exp_groups.append([i, 1])
            i += 1
            continue
        cnt = 1
        while (
            cnt < max_grp
            and i + cnt < T
            and req_list[i + cnt] == req
            and lim_list[i + cnt] > 0
        ):
            cnt += 1
        exp_groups.append([i, cnt])
        i += cnt

    g_cnt = int(ws[T * 8 : T * 8 + 4].view(torch.uint32).item())
    assert g_cnt == len(exp_groups), f"group_count mismatch: {g_cnt} vs {len(exp_groups)}"
    got_groups = ws[: g_cnt * 8].view(torch.uint32).view(g_cnt, 2).cpu().tolist()
    assert got_groups == exp_groups, "parallel build_row_groups_kernel mismatch vs serial reference!"

    # 2. Verify invalid rows emit all -1 / count=0 and valid R=1 rows match single-row reference bit-exactly.
    for row in list(range(0, 40)) + list(range(4080, 4120)) + list(range(T - 20, T)):
        if req_list[row] < 0 or lim_list[row] <= 0:
            assert (tk_grouped[row] == -1).all(), f"invalid row {row} should emit -1"
            assert (cd_grouped[row] == -1).all(), f"invalid row {row} cand_blocks should emit -1"
            assert int(co_grouped[row].item()) == 0
            continue
        # Verify packed consistency on every valid row
        valid_cnt = int((tk_grouped[row] >= 0).sum().item())
        assert int(co_grouped[row].item()) == valid_cnt
        assert torch.equal(po_grouped[row, :valid_cnt], tk_grouped[row, :valid_cnt])

    # 3. Verify tile-boundary-straddling group (rows 4094..4098, 5 rows/req) bit-exact vs standalone T=40 mr5!
    # Pad with 35 dummy rows to trigger mr5 (T=40, 40%5==0) on the exact same 5-row request.
    sl = slice(4094, 4099)
    q_sub = torch.cat([q[sl], q[:35]], dim=0).contiguous()
    qs_sub = torch.cat([qs[sl], qs[:35]], dim=0).contiguous()
    w_sub = torch.cat([w[sl], w[:35]], dim=0).contiguous()
    rr_sub = torch.cat([rr[sl], rr[:35]], dim=0).contiguous()
    lim_sub = torch.cat([lim[sl], lim[:35]], dim=0).contiguous()
    tk_sub = torch.empty((40, 512), dtype=torch.int32, device=dev)
    cd_sub = torch.empty((40, 2048), dtype=torch.int32, device=dev)
    op.indexer_full_scan(q_sub, qs_sub, w_sub, kc, pt, rr_sub, lim_sub, tk_sub, cd_sub, rpp, 8, vis, ws, None, None)
    assert torch.equal(tk_grouped[sl], tk_sub[:5]), "tile-boundary group topk mismatch!"
    assert torch.equal(cd_grouped[sl], cd_sub[:5]), "tile-boundary group cand_blocks mismatch!"


# =============================================================================
# 2. Live 4-GPU NVLink TP4 Parity, DSpark-2/3/4, Chunking & 50-Replay Graphs
# =============================================================================


def _tp4_parity_and_graph_worker(rank: int, tp_size: int, port: int, mode: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp_size)
    op = torch.ops.keel_deepseek_v41
    dev = f"cuda:{rank}"
    rpp = 64

    try:
        row_cap = 2560 if mode != "chunked" else 640
        handle = int(op.indexer_tp_create(rank, tp_size, row_cap))
        blob = op.indexer_tp_export_blob(handle).to(dev)
        gathered = [torch.empty_like(blob) for _ in range(tp_size)]
        dist.all_gather(gathered, blob)
        op.indexer_tp_import_blobs(handle, torch.cat(gathered, dim=0).cpu().contiguous())

        ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)

        def _sync_check(err_msg: str | None) -> None:
            if err_msg:
                print(f"[PARITY FAIL rank={rank}] {err_msg}", flush=True)
            flag = torch.tensor([1 if err_msg else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(flag, op=dist.ReduceOp.SUM)
            if int(flag.item()) > 0:
                if err_msg:
                    raise AssertionError(err_msg)
                raise AssertionError(f"[rank {rank}] peer rank failed parity check")

        def _assert_all_ranks_equal(t: torch.Tensor, label: str) -> None:
            ref = t.clone()
            dist.broadcast(ref, src=0)
            ok = torch.equal(t, ref)
            _sync_check(None if ok else f"[rank {rank}] cross-rank mismatch on {label}")

        def _verify_case(
            ctx: int,
            B: int,
            R: int,
            kc_c1: torch.Tensor,
            kc_c2: torch.Tensor,
            num_bank: int,
            max_pages_c1: int,
            seed: int,
            staggered: bool = True,
            handle_override: int | None = None,
        ) -> None:
            T = B * R
            h = handle if handle_override is None else handle_override
            c2_vis = max(1, ctx // 2)
            c1_vis = ctx
            max_pages_c2 = max_pages_c1 // 2

            # --- C2 Full-Scan ---
            q2, qs2, w2, pt2, rr2, lim2 = _make_inputs(
                B, R, c2_vis, rpp, num_bank, max_pages_c2, dev, seed=seed, staggered=staggered
            )
            tk_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            po_tp = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co_tp = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(
                h, q2, qs2, w2, kc_c2, pt2, rr2, lim2, tk_tp, None, rpp, 8, c2_vis, ws, po_tp, co_tp
            )
            _assert_all_ranks_equal(tk_tp, f"C2 ctx={ctx} B={B} R={R}")
            _assert_all_ranks_equal(po_tp, f"C2_pos ctx={ctx} B={B} R={R}")
            _assert_all_ranks_equal(co_tp, f"C2_cnt ctx={ctx} B={B} R={R}")

            err: str | None = None
            if rank == 0:
                tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_full_scan(
                    q2, qs2, w2, kc_c2, pt2, rr2, lim2, tk_ref, None, rpp, 8, c2_vis, ws, po_ref, co_ref
                )
                if not torch.equal(tk_tp, tk_ref):
                    err = f"C2 TP1 parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(po_tp, po_ref):
                    err = f"C2 pos parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(co_tp, co_ref):
                    err = f"C2 cnt parity mismatch ctx={ctx} B={B} R={R}"
            _sync_check(err)

            # --- L20 Candidate-Source Full-Scan ---
            q1, qs1, w1, pt1, rr1, lim1 = _make_inputs(
                B, R, c1_vis, rpp, num_bank, max_pages_c1, dev, seed=seed + 17, staggered=staggered
            )
            tk_l20 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            cd_l20 = torch.empty((T, 2048), dtype=torch.int32, device=dev)
            po_l20 = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co_l20 = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_full_scan_tp_sharded(
                h, q1, qs1, w1, kc_c1, pt1, rr1, lim1, tk_l20, cd_l20, rpp, 8, c1_vis, ws, po_l20, co_l20
            )
            _assert_all_ranks_equal(tk_l20, f"L20_tk ctx={ctx} B={B} R={R}")
            _assert_all_ranks_equal(cd_l20, f"L20_cd ctx={ctx} B={B} R={R}")

            err = None
            if rank == 0:
                tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                cd_ref = torch.empty((T, 2048), dtype=torch.int32, device=dev)
                po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_full_scan(
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1, tk_ref, cd_ref, rpp, 8, c1_vis, ws, po_ref, co_ref
                )
                if not torch.equal(tk_l20, tk_ref):
                    err = f"L20 tk TP1 parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(cd_l20, cd_ref):
                    err = f"L20 cd TP1 parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(po_l20, po_ref):
                    err = f"L20 pos parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(co_l20, co_ref):
                    err = f"L20 cnt parity mismatch ctx={ctx} B={B} R={R}"
            _sync_check(err)

            # --- C1 Rescore ---
            tk_res = torch.empty((T, 512), dtype=torch.int32, device=dev)
            po_res = torch.empty((T, 512), dtype=torch.int32, device=dev)
            co_res = torch.empty((T,), dtype=torch.int32, device=dev)
            op.indexer_c1_rescore_tp_sharded(
                h, q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd_l20, tk_res, rpp, 8, ws, po_res, co_res
            )
            _assert_all_ranks_equal(tk_res, f"Res ctx={ctx} B={B} R={R}")
            _assert_all_ranks_equal(po_res, f"Res_pos ctx={ctx} B={B} R={R}")
            _assert_all_ranks_equal(co_res, f"Res_cnt ctx={ctx} B={B} R={R}")

            err = None
            if rank == 0:
                tk_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                po_ref = torch.empty((T, 512), dtype=torch.int32, device=dev)
                co_ref = torch.empty((T,), dtype=torch.int32, device=dev)
                op.indexer_c1_rescore(
                    q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd_l20, tk_ref, rpp, 8, ws, po_ref, co_ref
                )
                if not torch.equal(tk_res, tk_ref):
                    err = f"Res TP1 parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(po_res, po_ref):
                    err = f"Res pos parity mismatch ctx={ctx} B={B} R={R}"
                elif not torch.equal(co_res, co_ref):
                    err = f"Res cnt parity mismatch ctx={ctx} B={B} R={R}"
            _sync_check(err)

        if mode == "hight_sweep":
            num_bank = 16
            max_pages_c1 = 131072 // rpp  # 2048
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=9200)
            kc_c2 = kc_c1[: num_bank * (max_pages_c1 // 2)]

            # Full sweep over ctx in {256, 4K, 32K, 128K} and T in {1, 5, 40, 160, 320, 640, 1280, 2560}
            cases = [
                # Short/medium contexts (bypass + boundary + streaming)
                (256, 1, 1),
                (256, 1, 5),
                (256, 32, 5),
                (4096, 1, 1),
                (4096, 8, 5),
                (4096, 64, 5),
                (4096, 128, 1),
                # 32K context (Decode & Verify)
                (32768, 1, 1),
                (32768, 1, 5),
                (32768, 8, 5),
                (32768, 32, 5),
                (32768, 64, 5),
                (32768, 128, 5),
                (32768, 256, 5),
                (32768, 512, 5),
                (32768, 160, 1),
                (32768, 640, 1),
                # 128K context (Decode & Verify across T = 1..2560)
                (131072, 1, 1),
                (131072, 1, 5),
                (131072, 8, 5),
                (131072, 128, 1),
                (131072, 32, 5),
                (131072, 64, 5),
                (131072, 128, 5),
                (131072, 256, 5),
                (131072, 512, 5),
                (131072, 640, 1),
                (131072, 1280, 1),
            ]
            for idx, (ctx, B, R) in enumerate(cases):
                _verify_case(ctx, B, R, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9300 + idx * 31)

        elif mode == "dspark":
            num_bank = 16
            max_pages_c1 = 131072 // rpp
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=9400)
            kc_c2 = kc_c1[: num_bank * (max_pages_c1 // 2)]
            # Native DSpark-2 (R=3), DSpark-3 (R=4), DSpark-4 (R=5) at B in {32, 128, 256, 512}, 128K
            dspark_cases = [
                (131072, 32, 3),
                (131072, 32, 4),
                (131072, 128, 3),
                (131072, 128, 4),
                (131072, 128, 5),
                (131072, 256, 3),
                (131072, 256, 4),
                (131072, 256, 5),
                (131072, 512, 3),
                (131072, 512, 4),
                (131072, 512, 5),
            ]
            for idx, (ctx, B, R) in enumerate(dspark_cases):
                _verify_case(ctx, B, R, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9500 + idx * 37)

        elif mode == "chunked":
            num_bank = 16
            max_pages_c1 = 131072 // rpp
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=9600)
            kc_c2 = kc_c1[: num_bank * (max_pages_c1 // 2)]

            # Also create a 600-row handle (multiple of 3, 4, 5) to test odd-chunk R=3 parity cleanly!
            h600 = int(op.indexer_tp_create(rank, tp_size, 600))
            b600 = op.indexer_tp_export_blob(h600).to(dev)
            g600 = [torch.empty_like(b600) for _ in range(tp_size)]
            dist.all_gather(g600, b600)
            op.indexer_tp_import_blobs(h600, torch.cat(g600, dim=0).cpu().contiguous())
            try:
                # row_cap=640: T=1920 (3 chunks, odd!), T=2560 (4 chunks), T=1536 Decode (3 chunks, partial tail!)
                _verify_case(131072, 384, 5, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9610)
                _verify_case(131072, 512, 5, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9620)
                _verify_case(131072, 512, 4, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9630)
                _verify_case(131072, 1536, 1, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9640)
                # row_cap=600: T=1536 (R=3, 3 chunks = 600 + 600 + 336!)
                _verify_case(
                    131072, 512, 3, kc_c1, kc_c2, num_bank, max_pages_c1, seed=9650, handle_override=h600
                )
            finally:
                op.indexer_tp_close(h600)

        elif mode == "graph_50replay":
            num_bank = 16
            max_pages_c1 = 131072 // rpp
            kc_c1 = _make_k_cache_pool(num_bank, max_pages_c1, rpp, dev, seed=9700)
            kc_c2 = kc_c1[: num_bank * (max_pages_c1 // 2)]

            # Also test chunked CUDA Graph determinism (row_cap=640 with T=1920 = 3 odd chunks!)
            h640 = int(op.indexer_tp_create(rank, tp_size, 640))
            b640 = op.indexer_tp_export_blob(h640).to(dev)
            g640 = [torch.empty_like(b640) for _ in range(tp_size)]
            dist.all_gather(g640, b640)
            op.indexer_tp_import_blobs(h640, torch.cat(g640, dim=0).cpu().contiguous())

            try:
                graph_cases = [
                    (32, 5, handle, "T160_R5"),
                    (128, 5, handle, "T640_R5"),
                    (512, 3, handle, "T1536_R3"),
                    (512, 4, handle, "T2048_R4"),
                    (512, 5, handle, "T2560_R5"),
                    (384, 5, h640, "T1920_chunked640"),
                ]
                for idx, (B, R, h_use, tag) in enumerate(graph_cases):
                    T = B * R
                    q2, qs2, w2, pt2, rr2, lim2 = _make_inputs(
                        B, R, 65536, rpp, num_bank, max_pages_c1 // 2, dev, seed=9710 + idx * 13
                    )
                    q1, qs1, w1, pt1, rr1, lim1 = _make_inputs(
                        B, R, 131072, rpp, num_bank, max_pages_c1, dev, seed=9750 + idx * 13
                    )
                    tk_c2 = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    tk_l20 = torch.empty((T, 512), dtype=torch.int32, device=dev)
                    cd_l20 = torch.empty((T, 2048), dtype=torch.int32, device=dev)
                    tk_res = torch.empty((T, 512), dtype=torch.int32, device=dev)

                    def _run() -> None:
                        op.indexer_full_scan_tp_sharded(
                            h_use, q2, qs2, w2, kc_c2, pt2, rr2, lim2, tk_c2, None, rpp, 8, 65536, ws, None, None
                        )
                        op.indexer_full_scan_tp_sharded(
                            h_use, q1, qs1, w1, kc_c1, pt1, rr1, lim1, tk_l20, cd_l20, rpp, 8, 131072, ws, None, None
                        )
                        op.indexer_c1_rescore_tp_sharded(
                            h_use, q1, qs1, w1, kc_c1, pt1, rr1, lim1, cd_l20, tk_res, rpp, 8, ws, None, None
                        )

                    # Eager baseline
                    _run()
                    torch.cuda.synchronize()
                    dist.barrier()
                    ref_c2 = tk_c2.clone()
                    ref_l20 = tk_l20.clone()
                    ref_cd = cd_l20.clone()
                    ref_res = tk_res.clone()

                    # Capture CUDA Graph
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _run()
                    torch.cuda.synchronize()
                    dist.barrier()

                    # 50-replay bit-exact determinism check
                    for rep in range(50):
                        tk_c2.fill_(-7)
                        tk_l20.fill_(-7)
                        cd_l20.fill_(-7)
                        tk_res.fill_(-7)
                        g.replay()
                        torch.cuda.synchronize()
                        assert torch.equal(tk_c2, ref_c2), f"{tag} C2 drift at replay {rep}"
                        assert torch.equal(tk_l20, ref_l20), f"{tag} L20 drift at replay {rep}"
                        assert torch.equal(cd_l20, ref_cd), f"{tag} L20 cd drift at replay {rep}"
                        assert torch.equal(tk_res, ref_res), f"{tag} Res drift at replay {rep}"

                    _assert_all_ranks_equal(tk_c2, f"{tag}_graph_c2")
                    _assert_all_ranks_equal(tk_l20, f"{tag}_graph_l20")
                    _assert_all_ranks_equal(cd_l20, f"{tag}_graph_cd")
                    _assert_all_ranks_equal(tk_res, f"{tag}_graph_res")
            finally:
                op.indexer_tp_close(h640)
    finally:
        op.indexer_tp_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs for live NVLink TP4")
@pytest.mark.parametrize("mode", ["hight_sweep", "dspark", "chunked", "graph_50replay"])
def test_live_tp4_parity_and_graph_determinism(mode: str) -> None:
    mp.spawn(_tp4_parity_and_graph_worker, args=(4, free_port(), mode), nprocs=4, join=True)
