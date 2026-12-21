"""Multi-GPU tests for zero-SM Copy Engine P2P DMA AllGather (TP4/TP2)."""

from __future__ import annotations

import os
import socket
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_p2p_dma(rank: int, world: int, chunk_bytes: int):
    from vllm.keel.models.deepseek_v41 import ops

    assert ops.has_native_p2p_dma(), "p2p_dma_allgather native op not available"
    h = ops.p2p_dma_create(rank, world, chunk_bytes)
    assert h >= 0
    blob = ops.p2p_dma_export_blob(h).cpu().contiguous()
    gathered = [torch.empty_like(blob) for _ in range(world)]
    dist.all_gather_object(gathered, blob)
    blobs_2d = torch.stack(gathered, dim=0).contiguous()
    rc = ops.p2p_dma_import_blobs(h, blobs_2d)
    assert rc == 0, f"rank {rank}: p2p_dma_import_blobs rc={rc}"
    assert ops.p2p_dma_ready(h)
    dist.barrier()
    return h


def _worker_parity_and_stress(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    from vllm.keel.models.deepseek_v41 import ops

    h = _init_p2p_dma(rank, world, chunk_bytes=8 << 20)
    try:
        # 1. Exact parity across tiny, non-aligned, Vision (~10 MiB), and Engram (200 MiB) shapes.
        shapes = [
            (0, 5120),
            (1, 5120),
            (137, 5120),
            (1024, 5120),   # 10 MiB/rank (> 8 MiB chunk -> 2 chunks)
            (2048, 5120),   # 20 MiB/rank (3 chunks)
            (4096, 25600),  # 200 MiB/rank (25 chunks, 16K Engram size)
        ]
        for idx, (rows, cols) in enumerate(shapes):
            send = torch.full(
                (rows, cols),
                float(rank + 1 + 0.125 * idx),
                dtype=torch.bfloat16,
                device=device,
            )
            if rows > 0:
                send[0, 0] = float(rank * 17 + idx)
                send[-1, -1] = float(rank * 31 + idx + 1)
            recv = torch.empty((world * rows, cols), dtype=torch.bfloat16, device=device)
            ref = torch.empty_like(recv)
            if rows > 0:
                dist.all_gather_into_tensor(ref, send)
            ops.p2p_dma_allgather(h, send, recv)
            torch.cuda.synchronize(device)
            if rows > 0:
                assert torch.equal(recv, ref), f"rank {rank} mismatch on shape {(rows, cols)}"

        # 2. Rapid 150-iteration wraparound stress on Vision-sized buffers.
        send_v = torch.empty((1024, 5120), dtype=torch.bfloat16, device=device)
        recv_v = torch.empty((world * 1024, 5120), dtype=torch.bfloat16, device=device)
        for it in range(150):
            val = float((it % 64) + 1 + rank * 100)
            send_v.fill_(val)
            ops.p2p_dma_allgather(h, send_v, recv_v)
            if it % 25 == 24:
                torch.cuda.synchronize(device)
                for p in range(world):
                    exp = torch.tensor(float((it % 64) + 1 + p * 100), dtype=torch.bfloat16).item()
                    got0 = recv_v[p * 1024, 0].item()
                    got1 = recv_v[(p + 1) * 1024 - 1, -1].item()
                    assert got0 == exp and got1 == exp, f"iter {it} peer {p}: {got0}/{got1} != {exp}"

        # 3. Concurrent asymmetric SM-saturation + main-stream NCCL vs side-stream P2P DMA.
        # This exact pattern deadlocks when side-stream uses NCCL instead of zero-SM DMA.
        side = torch.cuda.Stream(device=device)
        main = torch.cuda.current_stream(device)
        a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
        b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
        ar_buf = torch.ones((4096,), dtype=torch.float32, device=device) * float(rank + 1)
        side_sends = [
            torch.full((1024, 5120), float(rank * 10 + i), dtype=torch.bfloat16, device=device)
            for i in range(4)
        ]
        side_recvs = [
            torch.empty((world * 1024, 5120), dtype=torch.bfloat16, device=device)
            for _ in range(4)
        ]
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for it in range(60):
            slot = it & 3
            with torch.cuda.stream(side):
                # Asymmetric local compute on side stream before P2P DMA
                if rank in (0, 2):
                    _ = torch.mm(a[:1024], b[:, :1024])
                ops.p2p_dma_allgather(h, side_sends[slot], side_recvs[slot])
            # Deliberate asymmetric SM saturation on main stream + main-stream collective
            reps = 3 if (rank + it) % 2 == 0 else 1
            for _ in range(reps):
                _ = torch.mm(a, b)
            dist.all_reduce(ar_buf)
        main.synchronize()
        side.synchronize()
        elapsed = time.perf_counter() - t0
        assert elapsed < 30.0, f"concurrent stress took too long: {elapsed:.2f}s"
        for slot in range(4):
            for p in range(world):
                exp = float(p * 10 + slot)
                assert side_recvs[slot][p * 1024, 0].item() == exp
                assert side_recvs[slot][(p + 1) * 1024 - 1, -1].item() == exp

        dist.barrier()
    finally:
        ops.p2p_dma_close(h)
        dist.destroy_process_group()


def _worker_engram_and_mhc_concurrent(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)

    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.engram import KeelEngramController

    h_eng = _init_p2p_dma(rank, world, chunk_bytes=8 << 20)
    h_vis = _init_p2p_dma(rank, world, chunk_bytes=4 << 20)

    # Also create a real mHC NVLink P2P exchange comm bundle on all 4 ranks!
    ops.mhc_prepare()
    mhc_h = ops.mhc_comm_create(rank, world, 2048, enable_oneshot=True, enable_exchange=True)
    assert mhc_h >= 0
    for kind in (0, 1):
        for _ in range(16):
            blob = ops.mhc_comm_export_blob(mhc_h, kind).cpu().contiguous()
            gathered = [torch.empty_like(blob) for _ in range(world)]
            dist.all_gather_object(gathered, blob)
            rc = ops.mhc_comm_import_blobs(mhc_h, kind, torch.stack(gathered, dim=0).contiguous())
            if rc == 0:
                break
            assert rc > 0, f"mhc_comm_import_blobs kind={kind} failed rc={rc}"
    dist.barrier()

    try:
        # 1. Verify KeelEngramController overlaps AllGather on wkv_stream when p2p_dma_handle is set.
        ctrl = KeelEngramController.__new__(KeelEngramController)
        ctrl.device = device
        ctrl.layer_ids = (1,)
        ctrl.layer_index = {1: 0}
        ctrl._h2d_stream = torch.cuda.Stream(device=device)
        ctrl._wkv_l14_stream = None
        ctrl._wkv_fork = {1: torch.cuda.Event()}
        ctrl._wkv_done = {1: torch.cuda.Event()}
        ctrl._wkv_outputs = {}
        ctrl._wkv_allgathered = set()
        ctrl._h2d_trace = []
        ctrl._deferred_layer_state = None
        ctrl._layer_h2d_enqueued = set()
        ctrl._layer_h2d_waited = set()
        ctrl._layer_h2d_done = {}
        ctrl._layers_consumed = set()
        ctrl._active_rows = torch.zeros((1, 512, 2048), dtype=torch.bfloat16, device=device)
        ctrl._active_mask = None
        ctrl._active_fp8_rows = {}
        ctrl._direct_fp8_active = False
        ctrl._static_async_rec272 = False
        ctrl._rec272_waited_layers = set()
        ctrl._h2d_done = None
        ctrl._main_h2d_waited = True
        ctrl._h2d_waited = True
        ctrl._static_h2d_pending = False
        ctrl._tp_shard_state = {
            "tp_pg": None,
            "tp_rank": rank,
            "tp_size": world,
            "total_t": 2048,
            "chunk": 512,
            "t_start": rank * 512,
            "t_end": (rank + 1) * 512,
            "local_t": 512,
        }
        ctrl.set_p2p_dma_handle(h_eng)

        class _FakeMod:
            q_weight = None
            k_weight = None
            qk_weight_f32 = None

        local_kv = torch.full((512, 25600), float(rank + 1), dtype=torch.bfloat16, device=device)
        ctrl.layers = {1: _FakeMod()}
        ctrl._compute_layer_wkv = lambda mod, l_idx, max_ctas=0: local_kv.clone()

        ctrl.launch_wkv_async(1)
        assert 1 in ctrl._wkv_allgathered, "Expected side-stream P2P DMA AllGather to run on wkv_stream"
        kv_async, _, _, _, _ = ctrl.layer_fused_inputs(1)
        assert 1 not in ctrl._wkv_allgathered
        kv_ref = torch.empty((2048, 25600), dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(kv_ref, local_kv)
        torch.cuda.synchronize(device)
        assert torch.equal(kv_async, kv_ref), f"rank {rank}: Engram P2P DMA AllGather mismatch"

        # 2. Concurrent real mHC NVLink P2P exchange on main_stream vs P2P DMA on side_stream!
        side = torch.cuda.Stream(device=device)
        main = torch.cuda.current_stream(device)
        t_rows = 1024
        x_partial = torch.randn((t_rows, 5120), dtype=torch.bfloat16, device=device) * 0.05
        residual = torch.randn((t_rows, 4, 5120), dtype=torch.bfloat16, device=device) * 0.1
        post_mix = torch.full((t_rows, 4), 0.25, dtype=torch.float32, device=device)
        res_mix = torch.full((t_rows, 4, 4), 0.25, dtype=torch.float32, device=device)
        pre_mix = torch.full((t_rows, 4), 0.25, dtype=torch.float32, device=device)
        hc_fn = torch.randn((24, 20480), dtype=torch.float32, device=device) * 0.01
        hc_scale = torch.ones((3,), dtype=torch.float32, device=device) * 0.01
        hc_base = torch.zeros((24,), dtype=torch.float32, device=device)
        norm_w = torch.ones((5120,), dtype=torch.bfloat16, device=device)
        a_skew = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
        b_skew = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device)
        vis_send = torch.full((1024, 5120), float(rank + 2), dtype=torch.bfloat16, device=device)
        vis_recv = torch.empty((world * 1024, 5120), dtype=torch.bfloat16, device=device)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for it in range(80):
            with torch.cuda.stream(side):
                if (rank + it) % 3 == 0:
                    _ = torch.mm(a_skew[:1024], b_skew[:, :1024])
                ops.p2p_dma_allgather(h_vis, vis_send, vis_recv)
            # Asymmetric SM load on main stream right before real mHC P2P collective!
            if (rank + it) % 2 == 0:
                _ = torch.mm(a_skew, b_skew)
                _ = torch.mm(a_skew, b_skew)
            ops.mhc_junction_tp_step(
                mhc_h,
                x_partial,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                hc_fn,
                hc_scale,
                hc_base,
                norm_w,
                comm_mode=0,
            )
        main.synchronize()
        side.synchronize()
        elapsed = time.perf_counter() - t0
        assert elapsed < 30.0, f"mHC + P2P DMA concurrent stress too slow: {elapsed:.2f}s"
        for p in range(world):
            assert vis_recv[p * 1024, 0].item() == float(p + 2)
            assert vis_recv[(p + 1) * 1024 - 1, -1].item() == float(p + 2)
        dist.barrier()
    finally:
        ops.mhc_comm_close(mhc_h)
        ops.p2p_dma_close(h_vis)
        ops.p2p_dma_close(h_eng)
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="Requires 4 GPUs")
def test_p2p_dma_allgather_tp4_parity_and_concurrent_stress() -> None:
    port = _free_port()
    mp.spawn(_worker_parity_and_stress, args=(4, port), nprocs=4, join=True)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 4, reason="Requires 4 GPUs")
def test_engram_p2p_dma_and_real_mhc_concurrent_tp4() -> None:
    port = _free_port()
    mp.spawn(_worker_engram_and_mhc_concurrent, args=(4, port), nprocs=4, join=True)
