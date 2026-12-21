# SPDX-License-Identifier: Apache-2.0
"""Non-Cluster/Hybrid mHC Oneshot, End-Cap tp_step,
mHC Ping-Pong Buffer Reuse, In-Process Rank 0 Coordinator, and Small-T LM Head/DSpark."""

from __future__ import annotations

import gc
import os
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.coordinator import (
    REF,
    acquire,
    batch,
    member,
    pages,
    session,
)
from tests.keel.helpers.distributed import free_port
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.protocol import (
    ExecMode,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    has_native_mhc_expand_pre_tp_step,
)
from vllm.keel.runtime.tp_worker import TpEngineProxy

HIDDEN_SIZE = 5120
HC_MULT = 4
MIX_HC = 24
HC_DIM = HC_MULT * HIDDEN_SIZE


def _ensure_native() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")
    if not ops.has_native_ops():
        pytest.skip("keel_deepseek_v41 native _C.so not available")
    return torch.ops.keel_deepseek_v41


# ---------------------------------------------------------------------------
# FP32 references
# ---------------------------------------------------------------------------


def _ref_sinkhorn_and_mixes(
    flat_r: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = flat_r.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
    mixes = torch.matmul(xf, hc_fn.float().t()) * r
    next_pre = torch.sigmoid(mixes[:, :4] * hc_scale[0] + hc_base[:4]) + hc_eps
    next_post = hc_post_alpha * torch.sigmoid(mixes[:, 4:8] * hc_scale[1] + hc_base[4:8])
    c = (mixes[:, 8:] * hc_scale[2] + hc_base[8:]).view(-1, 4, 4)
    c = torch.softmax(c, dim=-1) + hc_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(hc_sinkhorn_iters - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    return next_post, c, next_pre


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.bfloat16).float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(torch.bfloat16)


def _ref_expand_pre(
    x_reduced: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = x_reduced.unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
    act = x_reduced if hc_fn.shape[1] == HIDDEN_SIZE else residual.reshape(-1, HC_DIM)
    post_mix, res_mix, next_pre = _ref_sinkhorn_and_mixes(act, hc_fn, hc_scale, hc_base)
    normed = _ref_rmsnorm(x_reduced, norm_weight, 1e-20)
    return residual, post_mix, res_mix, normed, next_pre


def _ref_post_pre(
    x_reduced: torch.Tensor,
    residual_in: torch.Tensor,
    post_mix_in: torch.Tensor,
    res_mix_in: torch.Tensor,
    pre_mix_in: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    y = x_reduced.float()
    r = residual_in.float()
    # next[j] = post[j] * y + sum_k res_mix[j, k] * r[k]
    mixed = torch.einsum("tjk,tkh->tjh", res_mix_in.float(), r)
    next_r = (mixed + post_mix_in.float().unsqueeze(-1) * y.unsqueeze(1)).to(torch.bfloat16)
    x_col = torch.einsum("tj,tjh->th", pre_mix_in.float(), next_r.float()).to(torch.bfloat16)
    normed = _ref_rmsnorm(x_col, norm_weight, 1e-20)
    post_out, res_out, pre_out = _ref_sinkhorn_and_mixes(
        next_r.reshape(-1, HC_DIM), hc_fn, hc_scale, hc_base
    )
    return next_r, post_out, res_out, normed, pre_out


# ---------------------------------------------------------------------------
# 1 & 2. TP4 Worker: Non-Cluster/Hybrid mhc_oneshot + End-Cap expand_pre_tp_step
#        + 55-replay CUDA Graph determinism
# ---------------------------------------------------------------------------


def _tp4_mhc_worker(rank: int, tp: int, port: int, err_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=tp)
    try:
        assert ops.has_native_ops()
        assert has_native_mhc_expand_pre_tp_step()
        ns = torch.ops.keel_deepseek_v41
        ns.mhc_prepare()
        h = ns.mhc_comm_create(rank, tp, 320, True, True)
        for kind in (0, 1):
            while True:
                blob = ns.mhc_comm_export_blob(h, kind)
                gathered = [None] * tp
                dist.all_gather_object(gathered, blob.numpy().tobytes())
                packed = torch.frombuffer(bytearray(b"".join(gathered)), dtype=torch.uint8)
                if ns.mhc_comm_import_blobs(h, kind, packed) == 0:
                    break
        dist.barrier()

        dev = torch.device(f"cuda:{rank}")
        g_shared = torch.Generator(device=dev).manual_seed(1234)
        g_local = torch.Generator(device=dev).manual_seed(5678 + rank)

        hc_fn_flat = torch.randn((MIX_HC, HC_DIM), generator=g_shared, dtype=torch.float32, device=dev) * 0.02
        hc_fn_bcast = torch.randn((MIX_HC, HIDDEN_SIZE), generator=g_shared, dtype=torch.float32, device=dev) * 0.02
        hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_base = torch.linspace(-0.2, 0.2, MIX_HC, dtype=torch.float32, device=dev)
        norm_w_bf16 = (1.0 + 0.1 * torch.randn((HIDDEN_SIZE,), generator=g_shared, dtype=torch.float32, device=dev)).to(
            torch.bfloat16
        )
        norm_w_f32 = norm_w_bf16.float()

        mhc_l0 = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=True).to(dev)
        mhc_l0.hc_attn_fn.data.copy_(hc_fn_flat)
        mhc_l0.hc_attn_scale.data.copy_(hc_scale)
        mhc_l0.hc_attn_base.data.copy_(hc_base)
        mhc_l0.hc_ffn_fn.data.copy_(hc_fn_flat)
        mhc_l0.hc_ffn_scale.data.copy_(hc_scale)
        mhc_l0.hc_ffn_base.data.copy_(hc_base)
        mhc_l0.hc_attn_fn_broadcast = hc_fn_bcast

        # (A) End-cap mhc_expand_pre_tp_step parity across Oneshot (T=1,5,16,32,40,64)
        #     and Exchange (T=128,320), split_mixes True/False, broadcast_fn True/False,
        #     BF16 & FP32 norm_weight, and ping-pong buffers!
        for t in (1, 5, 16, 32, 40, 64, 128, 320):
            x_part = torch.randn((t, HIDDEN_SIZE), generator=g_local, dtype=torch.bfloat16, device=dev) * 0.25
            x_sum = x_part.float().clone()
            dist.all_reduce(x_sum)
            x_ref_in = x_sum.to(torch.bfloat16)

            for split_mixes in (True, False):
                for bcast in (True, False):
                    mhc_l0.hc_attn_fn_broadcast = hc_fn_bcast if bcast else hc_fn_flat
                    fn_w = mhc_l0.hc_attn_fn_broadcast
                    nw = norm_w_f32 if (t == 5 and bcast) else norm_w_bf16
                    ref_r, ref_po, ref_rm, ref_n, ref_pr = _ref_expand_pre(
                        x_ref_in, fn_w, hc_scale, hc_base, nw
                    )
                    pp = MhcPingPongBuffers(t, dev) if (t in (5, 40, 128) and split_mixes) else None
                    got_r, got_po, got_rm, got_n, got_pr, _ = mhc_l0.attn_entry(
                        x_part,
                        None,
                        None,
                        None,
                        None,
                        nw,
                        1e-20,
                        split_mixes=split_mixes,
                        reduce_results=True,
                        mhc_comm_handle=h,
                        out_buffers=pp.next_slot() if pp is not None else None,
                    )
                    ns.mhc_sync_mixes()
                    torch.cuda.synchronize()
                    if pp is not None:
                        assert got_r.data_ptr() == pp._res[0].data_ptr()
                        assert got_n.data_ptr() == pp._normed[0].data_ptr()
                    assert (got_r.float() - ref_r.float()).abs().max().item() < 2e-2, f"expand res T={t}"
                    assert (got_n.float() - ref_n.float()).abs().max().item() < 3e-2, f"expand norm T={t}"
                    assert (got_po - ref_po).abs().max().item() < 5e-3, f"expand post T={t}"
                    assert (got_rm - ref_rm).abs().max().item() < 5e-3, f"expand res_mix T={t}"
                    assert (got_pr - ref_pr).abs().max().item() < 5e-3, f"expand pre T={t}"

        mhc_l0.hc_attn_fn_broadcast = hc_fn_bcast

        # (B) Hybrid Cluster (T<=32) & Non-Cluster Single-CTA (T=40,64) & Exchange (T=128)
        #     mhc_junction_tp_step numerical parity!
        for t in (1, 5, 16, 32, 40, 64, 128):
            x_part = torch.randn((t, HIDDEN_SIZE), generator=g_local, dtype=torch.bfloat16, device=dev) * 0.25
            res_in = torch.randn((t, HC_MULT, HIDDEN_SIZE), generator=g_shared, dtype=torch.bfloat16, device=dev) * 0.5
            po_in = torch.rand((t, HC_MULT), generator=g_shared, dtype=torch.float32, device=dev)
            rm_in = torch.full((t, HC_MULT, HC_MULT), 0.25, dtype=torch.float32, device=dev)
            pr_in = torch.full((t, HC_MULT), 0.25, dtype=torch.float32, device=dev)

            x_sum = x_part.float().clone()
            dist.all_reduce(x_sum)
            ref_r, ref_po, ref_rm, ref_n, ref_pr = _ref_post_pre(
                x_sum.to(torch.bfloat16), res_in, po_in, rm_in, pr_in,
                hc_fn_flat, hc_scale, hc_base, norm_w_bf16,
            )

            pp = MhcPingPongBuffers(t, dev)
            got_r, got_po, got_rm, got_n, got_pr = mhc_l0.ffn_entry(
                x_part,
                res_in,
                pr_in,
                po_in,
                rm_in,
                norm_w_bf16,
                1e-20,
                split_mixes=True,
                reduce_results=True,
                mhc_comm_handle=h,
                out_buffers=pp.next_slot(res_in),
            )
            ns.mhc_sync_mixes()
            torch.cuda.synchronize()
            assert (got_r.float() - ref_r.float()).abs().max().item() < 3e-2, f"junc res T={t}"
            assert (got_n.float() - ref_n.float()).abs().max().item() < 4e-2, f"junc norm T={t}"
            assert (got_po - ref_po).abs().max().item() < 5e-3, f"junc post T={t}"
            assert (got_rm - ref_rm).abs().max().item() < 5e-3, f"junc res_mix T={t}"
            assert (got_pr - ref_pr).abs().max().item() < 5e-3, f"junc pre T={t}"

        # (C) 55-replay CUDA Graph determinism on TP4 covering:
        #     mhc_expand_pre_tp_step + 80x mhc_junction_tp_step (with ping-pong!) + mhc_final_collapse_tp_step
        #     tested at both T=5 (Cluster=5) and T=40 (Non-Cluster single-CTA 640)!
        for t in (5, 40):
            x_in = torch.randn((t, HIDDEN_SIZE), generator=g_local, dtype=torch.bfloat16, device=dev) * 0.1
            pp = MhcPingPongBuffers(t, dev)
            out_collapsed = torch.empty((t, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev)

            def run_full_chain() -> None:
                res, po, rm, normed, pr, _ = mhc_l0.attn_entry(
                    x_in,
                    None,
                    None,
                    None,
                    None,
                    norm_w_bf16,
                    1e-20,
                    split_mixes=True,
                    reduce_results=True,
                    mhc_comm_handle=h,
                    out_buffers=pp.next_slot(),
                )
                for _ in range(80):
                    res, po, rm, normed, pr = mhc_l0.ffn_entry(
                        normed,
                        res,
                        pr,
                        po,
                        rm,
                        norm_w_bf16,
                        1e-20,
                        split_mixes=True,
                        reduce_results=True,
                        mhc_comm_handle=h,
                        out_buffers=pp.next_slot(res),
                    )
                ns.mhc_sync_mixes()
                col, _ = ns.mhc_final_collapse_tp_step(h, normed, res, po, rm, pr, False, 0, None)
                out_collapsed.copy_(col)

            dist.barrier()
            for _ in range(3):
                run_full_chain()
            torch.cuda.synchronize()
            dist.barrier()

            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                run_full_chain()
            torch.cuda.synchronize()
            dist.barrier()

            gr.replay()
            torch.cuda.synchronize()
            first = out_collapsed.clone()
            assert torch.isfinite(first).all().item()
            for replay_idx in range(54):
                gr.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_collapsed, first), f"Non-deterministic replay {replay_idx} at T={t}"
            del gr

        gc.collect()
        torch.cuda.synchronize()
        dist.barrier()
        ns.mhc_comm_close(h)
        dist.barrier()
        if rank == 0:
            err_q.put(None)
    except BaseException as exc:
        err_q.put(f"rank {rank}: {exc!r}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4,
    reason="Requires 4 CUDA GPUs for TP4 mHC tests",
)
def test_tp4_hybrid_oneshot_expand_pre_and_55_replay_determinism() -> None:
    _ensure_native()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=_tp4_mhc_worker, args=(r, 4, port, q)) for r in range(4)]
    for process in procs:
        process.start()
    try:
        res = q.get(timeout=240)
        for process in procs:
            process.join(timeout=30)
            assert process.exitcode == 0, f"worker exited with {process.exitcode}"
        assert res is None, res
    finally:
        for process in procs:
            if process.is_alive():
                process.terminate()


# ---------------------------------------------------------------------------
# 3. Local mHC Ping-Pong Buffer Reuse & Non-Aliasing Safety
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_mhc_ping_pong_local_exactness_and_non_aliasing() -> None:
    ns = _ensure_native()
    ns.mhc_prepare()
    dev = torch.device("cuda:0")
    t = 16
    x = torch.randn((t, HIDDEN_SIZE), dtype=torch.bfloat16, device=dev) * 0.2
    hc_fn_bcast = torch.randn((MIX_HC, HIDDEN_SIZE), dtype=torch.float32, device=dev) * 0.02
    hc_fn_flat = torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=dev) * 0.02
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    hc_base = torch.zeros((MIX_HC,), dtype=torch.float32, device=dev)
    nw = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=dev)

    mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=True).to(dev)
    mhc.hc_attn_fn.data.copy_(hc_fn_flat)
    mhc.hc_attn_scale.data.copy_(hc_scale)
    mhc.hc_attn_base.data.copy_(hc_base)
    mhc.hc_ffn_fn.data.copy_(hc_fn_flat)
    mhc.hc_ffn_scale.data.copy_(hc_scale)
    mhc.hc_ffn_base.data.copy_(hc_base)
    mhc.hc_attn_fn_broadcast = hc_fn_bcast

    # Fresh allocations baseline
    r_ref, po_ref, rm_ref, n_ref, pr_ref, _ = mhc.attn_entry(
        x, None, None, None, None, nw, 1e-20, split_mixes=True
    )
    for _ in range(6):
        r_ref, po_ref, rm_ref, n_ref, pr_ref = mhc.ffn_entry(
            n_ref, r_ref, pr_ref, po_ref, rm_ref, nw, 1e-20, split_mixes=True
        )
    ns.mhc_sync_mixes()

    # Ping-pong reuse
    pp = MhcPingPongBuffers(t, dev)
    r_pp, po_pp, rm_pp, n_pp, pr_pp, _ = mhc.attn_entry(
        x, None, None, None, None, nw, 1e-20, split_mixes=True, out_buffers=pp.next_slot()
    )
    seen_res_ptrs = {r_pp.data_ptr()}
    for _ in range(6):
        r_pp, po_pp, rm_pp, n_pp, pr_pp = mhc.ffn_entry(
            n_pp, r_pp, pr_pp, po_pp, rm_pp, nw, 1e-20, split_mixes=True, out_buffers=pp.next_slot(r_pp)
        )
        seen_res_ptrs.add(r_pp.data_ptr())
    ns.mhc_sync_mixes()
    torch.cuda.synchronize()

    assert len(seen_res_ptrs) == 2  # Strictly ping-pongs between 2 buffers
    assert torch.equal(r_pp, r_ref)
    assert torch.equal(n_pp, n_ref)
    assert torch.equal(po_pp, po_ref)
    assert torch.equal(rm_pp, rm_ref)
    assert torch.equal(pr_pp, pr_ref)

    # Non-aliasing guard in C++ must reject residual_out == residual_in
    with pytest.raises(RuntimeError, match="must not alias"):
        ns.mhc_fused_post_pre(
            n_pp, r_pp, po_pp, rm_pp, pr_pp, hc_fn_flat, hc_scale, hc_base, nw,
            None, None, None, None, False, 1e-20, 1e-6, 2.0, 20, 1e-20, 1e-6,
            None, None, True, False, r_pp,
        )


# ---------------------------------------------------------------------------
# 4. In-Process Rank 0 Coordinator + TpEngineProxy(in_process_rank0=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp_size", [2, 4])
def test_coordinator_in_process_rank0_end_to_end(tp_size):
    proxy = TpEngineProxy("dummy", tp_size, in_process_rank0=True, use_shm=True)
    with session(proxy) as m:
        m.select()
        m.bind()
        assert {b.rank for b in m.bound} == set(range(tp_size))
        m.activate()
        m.submit(
            c.StepSubmit(1, [acquire(), pages()], batch(member())),
            c.StepSubmit(
                2,
                [],
                batch(member(p.StepAction.DECODE, pos=1, producer=1), ExecMode.DECODE),
            ),
        )
        one, two = m.pop(), m.pop()
        assert (one.ticket, two.ticket) == (1, 2)
        assert [x.results[0].committed_pos for x in [one, two]] == [1, 2]
        m.submit(c.StepSubmit(3, [c.ReleaseOp(REF)]))
        assert m.pop().op_statuses[0].status == p.OpStatusKind.OK
        m.call("shutdown", "shutdown_ack", drain=True)


# ---------------------------------------------------------------------------
# 5. Small-T LM Head & DSpark Numerical Parity + CUDA Graph Determinism
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("W", [32320, 16160])
@pytest.mark.parametrize("T", [1, 2, 4, 5, 8, 16, 32, 64])
def test_lm_head_small_t_and_wgmma32_parity(W: int, T: int) -> None:
    ns = _ensure_native()
    ns.lm_head_prepare()
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1000 + W + T)
    x = torch.randn((T, HIDDEN_SIZE), generator=g, dtype=torch.bfloat16, device=dev)
    nw = (1.0 + 0.1 * torch.randn((HIDDEN_SIZE,), generator=g, dtype=torch.float32, device=dev)).to(torch.bfloat16)
    w_head = torch.randn((W, HIDDEN_SIZE), generator=g, dtype=torch.bfloat16, device=dev) * 0.02

    ref_xn = _ref_rmsnorm(x, nw, 1e-6)
    ref_logits = ref_xn.float() @ w_head.float().t()
    ref_vals, ref_ids = ref_logits.max(dim=-1)

    got_logits = ns.rmsnorm_lm_head(x, nw, 1e-6, w_head, None)
    got_vals, got_ids = ns.rmsnorm_lm_head_local_argmax(x, nw, 1e-6, w_head, 13, None, None)
    got_fwd = ns.lm_head_forward(ref_xn, w_head, None)
    got_fvals, got_fids = ns.lm_head_local_argmax(ref_xn, w_head, 13, None, None)
    torch.cuda.synchronize()

    assert (got_logits - ref_logits).abs().max().item() < 0.05
    assert (got_fwd - ref_logits).abs().max().item() < 0.05
    assert (got_vals - ref_vals).abs().max().item() < 0.05
    assert (got_fvals - ref_vals).abs().max().item() < 0.05
    assert torch.equal(got_ids, ref_ids.int() + 13)
    assert torch.equal(got_fids, ref_ids.int() + 13)


@pytest.mark.gpu
def test_lm_head_strided_and_dspark_fp8_linear_parity() -> None:
    ns = _ensure_native()
    ns.lm_head_prepare()
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(2026)

    # Strided LM Head (B=4, block_size=5, active_steps=4 -> T_out=16) on W=16160
    x = torch.randn((20, HIDDEN_SIZE), generator=g, dtype=torch.bfloat16, device=dev)
    nw = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=dev)
    w_head = torch.randn((16160, HIDDEN_SIZE), generator=g, dtype=torch.bfloat16, device=dev) * 0.02
    x_sel = x.view(4, 5, HIDDEN_SIZE)[:, :4, :].reshape(16, HIDDEN_SIZE)
    ref_l = _ref_rmsnorm(x_sel, nw, 1e-6).float() @ w_head.float().t()
    got_l = ns.rmsnorm_lm_head(x, nw, 1e-6, w_head, None, 5, 4)
    got_v, got_i = ns.rmsnorm_lm_head_local_argmax(x, nw, 1e-6, w_head, 0, None, None, 5, 4)
    torch.cuda.synchronize()
    assert (got_l - ref_l).abs().max().item() < 0.05
    ref_v, ref_i = ref_l.max(dim=-1)
    assert (got_v - ref_v).abs().max().item() < 0.05
    assert torch.equal(got_i, ref_i.int())

    # dspark_fp8_linear parity for context_wkv (N=1536, K=5120) and main_proj+norm (N=5120, K=15360)
    for N, K, use_norm in [(1536, 5120, False), (5120, 15360, True)]:
        w_bf16 = torch.randn((N, K), generator=g, dtype=torch.bfloat16, device=dev) * 0.05
        w_fp8 = w_bf16.to(torch.float8_e4m3fn)
        w_sc = torch.full((N // 32, K // 32), 127, dtype=torch.uint8, device=dev)
        for T in (1, 4, 5, 16):
            xt = torch.randn((T, K), generator=g, dtype=torch.bfloat16, device=dev) * 0.2
            got = ns.dspark_fp8_linear(xt, w_fp8, w_sc, nw if use_norm else None, 1e-6)
            ref = (xt.float() @ w_fp8.float().t()).to(torch.bfloat16)
            if use_norm:
                ref = _ref_rmsnorm(ref, nw, 1e-6)
            torch.cuda.synchronize()
            rel = (got.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
            assert rel.item() < 0.05, f"dspark_fp8_linear rel={rel.item()} N={N} K={K} T={T}"
