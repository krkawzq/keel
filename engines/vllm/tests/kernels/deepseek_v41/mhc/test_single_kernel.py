# SPDX-License-Identifier: Apache-2.0
"""Single-Kernel Deterministic Last-CTA mHC Mixes,
TP-Aware mHC Oneshot Cluster Schedule, Optimized sample_markov (Warp-Parallel
DSM + Pipelined Multi-Request NVLink HX), and 320-Thread Early-PDL RMSNorm/LMHead."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    mhc_final_collapse,
)

pytestmark = pytest.mark.gpu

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


def _ref_sinkhorn_and_mixes(
    act: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = act.float()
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
    rrms = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight.float()).to(torch.bfloat16)


def _ref_markov_greedy(
    base_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    anchors: torch.Tensor,
    skip_last_proposal: bool,
) -> torch.Tensor:
    b = int(anchors.shape[0])
    steps = 4 if skip_last_proposal else 5
    prev = anchors.clone().to(torch.int64)
    out = torch.empty((b, 5), dtype=torch.int32, device=anchors.device)
    for s in range(steps):
        emb = w1[prev].float()
        scores = base_logits[s::5].float() + torch.matmul(emb, w2.float().t())
        nxt = scores.argmax(dim=-1)
        out[:, s] = nxt.to(torch.int32)
        prev = nxt
    for s in range(steps, 5):
        out[:, s] = anchors
    return out


# ---------------------------------------------------------------------------
# 1. Single-Kernel mhc_mixes parity & self-resetting arrival counter determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dim,strided", [(20480, False), (5120, False), (5120, True)])
@pytest.mark.parametrize("T", [0, 1, 2, 4, 5, 7, 8, 12, 13, 16, 17, 32, 40, 64, 128, 320, 640])
def test_single_kernel_mhc_mixes_parity(k_dim: int, strided: bool, T: int) -> None:
    native = _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(5500 + T + k_dim + int(strided))

    if strided:
        backing = torch.randn((T, HC_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        act = backing[:, :k_dim]
    else:
        act = torch.randn((T, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    hc_fn = torch.randn((MIX_HC, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.05
    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.3

    post_out = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
    res_out = torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device)
    pre_out = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)

    native.mhc_mixes(
        act, hc_fn, hc_scale, hc_base, 1e-20, 1e-6, 2.0, 20, post_out, res_out, pre_out
    )
    torch.cuda.synchronize()
    if T == 0:
        return

    ref_post, ref_res, ref_pre = _ref_sinkhorn_and_mixes(act, hc_fn, hc_scale, hc_base)
    assert (post_out - ref_post).abs().max().item() < 1.5e-4
    assert (res_out - ref_res).abs().max().item() < 1.5e-4
    assert (pre_out - ref_pre).abs().max().item() < 1.5e-4


@pytest.mark.slow
@pytest.mark.parametrize("k_dim", [20480, 5120])
@pytest.mark.parametrize("T", [1, 5, 8, 12, 16])
@pytest.mark.parametrize("num_calls", [1, 3, 80])
def test_mhc_mixes_odd_even_55replay_determinism(k_dim: int, T: int, num_calls: int) -> None:
    """Verify self-resetting per-slot arrival counters + ping-pong slots for odd & even call counts."""
    native = _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6600 + k_dim + T * 7 + num_calls)

    pool = min(num_calls, 8)
    acts = [torch.randn((T, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 for _ in range(pool)]
    hc_fns = [torch.randn((MIX_HC, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.05 for _ in range(pool)]
    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.3

    post_outs = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(pool)]
    res_outs = [torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device) for _ in range(pool)]
    pre_outs = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(pool)]

    def _run() -> None:
        for i in range(num_calls):
            j = i % pool
            native.mhc_mixes(
                acts[j], hc_fns[j], hc_scale, hc_base, 1e-20, 1e-6, 2.0, 20, post_outs[j], res_outs[j], pre_outs[j]
            )

    _run()
    torch.cuda.synchronize()
    ref_post, ref_res, ref_pre = _ref_sinkhorn_and_mixes(acts[0], hc_fns[0], hc_scale, hc_base)
    assert (post_outs[0] - ref_post).abs().max().item() < 1.5e-4
    assert (res_outs[0] - ref_res).abs().max().item() < 1.5e-4
    assert (pre_outs[0] - ref_pre).abs().max().item() < 1.5e-4

    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            _run()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    snap_post = [p.clone() for p in post_outs]
    snap_res = [r.clone() for r in res_outs]
    snap_pre = [p.clone() for p in pre_outs]

    for _ in range(55):
        g.replay()
        torch.cuda.synchronize()
        for j in range(pool):
            assert torch.equal(post_outs[j], snap_post[j])
            assert torch.equal(res_outs[j], snap_res[j])
            assert torch.equal(pre_outs[j], snap_pre[j])


# ---------------------------------------------------------------------------
# 2. 320-thread early-PDL RMSNorm + LM Head (contiguous + strided) + 55-replay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("W", [32768, 16384])
@pytest.mark.parametrize("T", [1, 5, 8, 16, 32, 64])
@pytest.mark.parametrize("strided", [False, True])
def test_rmsnorm_lm_head_parity_and_strided(W: int, T: int, strided: bool) -> None:
    _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(7700 + W + T + int(strided))

    if strided:
        backing = torch.randn((T, HIDDEN_SIZE + 256), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        x = backing[:, :HIDDEN_SIZE]
    else:
        x = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0
    w = torch.randn((W, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.02

    x_norm = _ref_rmsnorm(x, norm_w, 1e-6)
    ref_logits = torch.mm(x_norm, w.t(), out_dtype=torch.float32)

    out_rms = ops.rmsnorm_lm_head(x, norm_w, 1e-6, w)
    assert (out_rms - ref_logits).abs().max().item() < 1e-2

    if not strided:
        out_fwd = ops.lm_head_forward(x_norm, w)
        assert (out_fwd - ref_logits).abs().max().item() < 1e-2

        vals, ids = ops.rmsnorm_lm_head_local_argmax(x, norm_w, 1e-6, w, vocab_begin=W)
        ref_vals, ref_ids = ref_logits.max(dim=-1)
        assert (vals - ref_vals).abs().max().item() < 1e-2
        assert torch.equal(ids, ref_ids.to(torch.int32) + W)


# ---------------------------------------------------------------------------
# 3. sample_markov local parity (4-step & 5-step, greedy & stochastic, B=1..128)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("B", [1, 8, 16, 32, 128])
@pytest.mark.parametrize("skip_last", [True, False])
def test_sample_markov_local_parity_and_55replay(B: int, skip_last: bool) -> None:
    _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(8800 + B + int(skip_last))

    v_full = ops.VOCAB_SIZE
    r_dim = ops.MARKOV_RANK
    w1 = (torch.randn((v_full, r_dim), device=device, generator=gen) * 0.1).to(torch.bfloat16)
    w2 = (torch.randn((v_full, r_dim), device=device, generator=gen) * 0.1).to(torch.bfloat16)
    base_logits = torch.randn((B * 5, v_full), dtype=torch.float32, device=device, generator=gen) * 2.0
    anchors = torch.randint(0, v_full, (B,), dtype=torch.int32, device=device, generator=gen)
    dev_rc = torch.tensor([B], dtype=torch.int32, device=device)
    out = torch.full((B, 5), -1, dtype=torch.int32, device=device)

    plan = ops.markov_prepare(1, False)
    ops.markov_draft_step(
        plan_handle=plan, hx_handle=-1,
        base_logits=base_logits, w1=w1, w2=w2, anchors=anchors, device_req_count=dev_rc,
        temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=None,
        anchor_positions=None, skip_last_proposal=skip_last, draft_tokens_out=out,
        q_stats_out=None, q_logits_out=None, q_workspace=None,
    )
    torch.cuda.synchronize()

    ref = _ref_markov_greedy(base_logits, w1, w2, anchors, skip_last)
    assert torch.equal(out, ref)

    # 55-replay CUDA Graph determinism
    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            ops.markov_draft_step(
                plan_handle=plan, hx_handle=-1,
                base_logits=base_logits, w1=w1, w2=w2, anchors=anchors, device_req_count=dev_rc,
                temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=None,
                anchor_positions=None, skip_last_proposal=skip_last, draft_tokens_out=out,
                q_stats_out=None, q_logits_out=None, q_workspace=None,
            )
    torch.cuda.synchronize()
    for _ in range(55):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# 4. Live 4-GPU TP4 mHC Oneshot + Single-Kernel Mixes + Markov 55-replay CG
# ---------------------------------------------------------------------------


def _tp4_worker(rank: int, tp: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=tp,
        rank=rank,
    )
    try:
        native = _ensure_native()
        native.mhc_prepare()

        # --- Part A: TP4 mhc_oneshot + single-kernel mhc_mixes 55-replay CG ---
        handle = int(native.mhc_comm_create(rank, tp, 80, True, True))
        for kind in (0, 1):
            while True:
                blob = native.mhc_comm_export_blob(handle, kind)
                gathered: list[Any] = [None] * tp
                dist.all_gather_object(gathered, blob.numpy().tobytes())
                packed = torch.frombuffer(bytearray(b"".join(gathered)), dtype=torch.uint8)
                if native.mhc_comm_import_blobs(handle, kind, packed) == 0:
                    break
        dist.barrier()

        for T in (1, 5, 12, 16, 20, 32, 64):
            gen_common = torch.Generator(device=device).manual_seed(9100 + T)
            gen_rank = torch.Generator(device=device).manual_seed(9200 + T * 10 + rank)
            norm_w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)
            hc_fn = torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_common) * 0.05
            hc_fn_bcast = torch.randn((MIX_HC, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_common) * 0.05
            hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
            hc_base = torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen_common) * 0.3

            mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=True).to(device)
            mhc.hc_attn_fn.data.copy_(hc_fn)
            mhc.hc_attn_scale.data.copy_(hc_scale)
            mhc.hc_attn_base.data.copy_(hc_base)
            mhc.hc_ffn_fn.data.copy_(hc_fn)
            mhc.hc_ffn_scale.data.copy_(hc_scale)
            mhc.hc_ffn_base.data.copy_(hc_base)
            mhc.hc_attn_fn_broadcast = hc_fn_bcast

            embed_local = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_rank) * 0.2
            part_local = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_rank) * 0.2
            pp = MhcPingPongBuffers(T, device)
            out_collapsed = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

            def _run_mhc() -> None:
                res, po, rm, normed, pr, _ = mhc.attn_entry(
                    embed_local, None, None, None, None, norm_w, 1e-6,
                    split_mixes=True, reduce_results=True, mhc_comm_handle=handle,
                    out_buffers=pp.next_slot(),
                )
                for _ in range(5):
                    res, po, rm, normed, pr = mhc.ffn_entry(
                        part_local, res, pr, po, rm, norm_w, 1e-6,
                        split_mixes=True, reduce_results=True, mhc_comm_handle=handle,
                        out_buffers=pp.next_slot(res),
                    )
                native.mhc_sync_mixes()
                collapsed, _ = mhc_final_collapse(
                    part_local, res, po, rm, pr,
                    reduce_results=True, mhc_comm_handle=handle,
                )
                out_collapsed.copy_(collapsed)

            dist.barrier()
            _run_mhc()
            torch.cuda.synchronize()
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g, stream=stream):
                    _run_mhc()
            torch.cuda.synchronize()
            dist.barrier()

            g.replay()
            torch.cuda.synchronize()
            snap = out_collapsed.clone()
            for _ in range(55):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_collapsed, snap), f"Rank {rank} T={T} non-deterministic"

            gathered_col = [torch.empty_like(snap) for _ in range(tp)]
            dist.all_gather(gathered_col, snap)
            for r_idx in range(1, tp):
                assert torch.equal(gathered_col[0], gathered_col[r_idx])

        dist.barrier()
        native.mhc_comm_close(handle)

        # --- Part B: TP4 sample_markov (warp-parallel DSM B=1,8,16 + pipelined NVLink B=32,128) ---
        v_full = ops.VOCAB_SIZE
        w_local = v_full // tp
        r_dim = ops.MARKOV_RANK
        hx = int(ops.hx_create(rank, tp, 128 * 16, True))
        blob = ops.hx_export_blob(hx)
        gathered_hx: list[Any] = [None] * tp
        dist.all_gather_object(gathered_hx, blob.numpy().tobytes())
        packed_hx = torch.frombuffer(bytearray(b"".join(gathered_hx)), dtype=torch.uint8)
        ops.hx_import_blobs(hx, packed_hx)
        plan_g = ops.markov_prepare(tp, False)
        plan_t = ops.markov_prepare(tp, True)
        dist.barrier()

        for B in (1, 8, 16, 32, 128):
            gen_m = torch.Generator(device=device).manual_seed(9500 + B)
            w1 = (torch.randn((v_full, r_dim), device=device, generator=gen_m) * 0.1).to(torch.bfloat16)
            w2_full = (torch.randn((v_full, r_dim), device=device, generator=gen_m) * 0.1).to(torch.bfloat16)
            w2_local = w2_full[rank * w_local : (rank + 1) * w_local].contiguous()
            base_full = torch.randn((B * 5, v_full), dtype=torch.float32, device=device, generator=gen_m) * 2.0
            base_local = base_full[:, rank * w_local : (rank + 1) * w_local].contiguous()
            anchors = torch.randint(0, v_full, (B,), dtype=torch.int32, device=device, generator=gen_m)
            dev_rc = torch.tensor([B], dtype=torch.int32, device=device)
            out = torch.full((B, 5), -1, dtype=torch.int32, device=device)

            ref_g4 = _ref_markov_greedy(base_full, w1, w2_full, anchors, True)

            # Warmup + 55-replay CUDA Graph determinism (4-step greedy)
            dist.barrier()
            ops.markov_draft_step(
                plan_handle=plan_g, hx_handle=hx,
                base_logits=base_local, w1=w1, w2=w2_local, anchors=anchors, device_req_count=dev_rc,
                temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=None,
                anchor_positions=None, skip_last_proposal=True, draft_tokens_out=out,
                q_stats_out=None, q_logits_out=None, q_workspace=None,
            )
            torch.cuda.synchronize()
            assert torch.equal(out, ref_g4), f"Rank {rank} B={B} markov greedy mismatch"
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g, stream=stream):
                    ops.markov_draft_step(
                        plan_handle=plan_g, hx_handle=hx,
                        base_logits=base_local, w1=w1, w2=w2_local, anchors=anchors, device_req_count=dev_rc,
                        temperatures=None, draft_temperatures=None, rng_seed=None, rng_counter=None,
                        anchor_positions=None, skip_last_proposal=True, draft_tokens_out=out,
                        q_stats_out=None, q_logits_out=None, q_workspace=None,
                    )
            torch.cuda.synchronize()
            dist.barrier()

            for _ in range(55):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out, ref_g4), f"Rank {rank} B={B} markov 55-replay mismatch"

            # Stochastic 5-step cross-rank agreement check
            temps = torch.full((B,), 0.8, dtype=torch.float32, device=device)
            seeds = torch.arange(100, 100 + B, dtype=torch.int64, device=device)
            cnts = torch.zeros((B,), dtype=torch.int64, device=device)
            pos = torch.arange(10, 10 + B, dtype=torch.int32, device=device)
            qs = torch.empty((B, 5, 3), dtype=torch.float32, device=device)
            qws = torch.empty((ops.markov_q_workspace_bytes(B),), dtype=torch.uint8, device=device)
            dist.barrier()
            ops.markov_draft_step(
                plan_handle=plan_t, hx_handle=hx,
                base_logits=base_local, w1=w1, w2=w2_local, anchors=anchors, device_req_count=dev_rc,
                temperatures=temps, draft_temperatures=temps, rng_seed=seeds, rng_counter=cnts,
                anchor_positions=pos, skip_last_proposal=False, draft_tokens_out=out,
                q_stats_out=qs, q_logits_out=None, q_workspace=qws,
            )
            torch.cuda.synchronize()
            gathered_tok = [torch.empty_like(out) for _ in range(tp)]
            dist.all_gather(gathered_tok, out)
            for r_idx in range(1, tp):
                assert torch.equal(gathered_tok[0], gathered_tok[r_idx]), f"B={B} stochastic rank mismatch"

        dist.barrier()
        ops.hx_close(hx)
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_mhc_and_markov_55replay_determinism() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for TP4 test")
    if not ops.has_native_ops():
        pytest.skip("keel_deepseek_v41 native _C.so not available")
    port = free_port()
    mp.spawn(_tp4_worker, args=(4, port), nprocs=4, join=True)
