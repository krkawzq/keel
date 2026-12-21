# SPDX-License-Identifier: Apache-2.0
"""Fused MoE slot combine into mHC Oneshot/Exchange/FinalCollapse,
compact low-contention FP16/FP32 single-kernel mHC mixes (K=5120 & K=20480),
PDL coherence, 50-replay TP4 CUDA Graph determinism, and model.py forward_uncombined contract."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    has_native_mhc_final_collapse_tp_step_combine,
    has_native_mhc_junction_tp_step_combine,
    mhc_final_collapse,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41DecoderLayer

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


def _ref_combine_slots_masked(
    slots_fp32: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> torch.Tensor:
    t_rows, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    if t_rows == 0:
        return torch.empty((0, HIDDEN_SIZE), dtype=torch.bfloat16, device=slots_fp32.device)
    slots_3d = slots_fp32.view(t_rows, k_slots, HIDDEN_SIZE)
    masked_ids = torch.where(topk_ids >= 0, topk_ids, torch.full_like(topk_ids, 0x7FFFFFFF))
    order = torch.argsort(masked_ids, dim=-1, stable=True)
    ordered_slots = torch.gather(
        slots_3d, 1, order.unsqueeze(-1).expand(-1, -1, HIDDEN_SIZE)
    )
    ordered_valid = torch.gather(topk_ids >= 0, 1, order).unsqueeze(-1)
    acc = torch.zeros((t_rows, HIDDEN_SIZE), dtype=torch.float32, device=slots_fp32.device)
    for i in range(k_slots):
        acc = acc + torch.where(ordered_valid[:, i], ordered_slots[:, i], torch.zeros_like(acc))
    if shared_out is not None:
        acc = acc + shared_out.float()
    return acc.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# 1. Single-Kernel K=5120 & K=20480 FP32 + FP16 mhc_mixes parity & 55-replay CG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dim,strided", [(20480, False), (5120, False), (5120, True)])
@pytest.mark.parametrize("fn_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("T", [0, 1, 2, 5, 8, 12, 16, 32, 40, 64, 128, 160, 320, 640])
def test_mhc_mixes_f32_and_f16_parity(
    k_dim: int, strided: bool, fn_dtype: torch.dtype, T: int
) -> None:
    native = _ensure_native()
    native.mhc_prepare()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6100 + T + k_dim + int(strided) + (1 if fn_dtype == torch.float16 else 0))

    if strided:
        backing = torch.randn((T, HC_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        act = backing[:, :k_dim]
    else:
        act = torch.randn((T, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    hc_fn_f32 = torch.randn((MIX_HC, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.05
    hc_fn = hc_fn_f32.to(fn_dtype).contiguous()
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

    ref_post, ref_res, ref_pre = _ref_sinkhorn_and_mixes(act, hc_fn_f32, hc_scale, hc_base)
    tol = 1.5e-4 if fn_dtype == torch.float32 else 1.0e-3
    assert (post_out - ref_post).abs().max().item() < tol
    assert (res_out - ref_res).abs().max().item() < tol
    assert (pre_out - ref_pre).abs().max().item() < tol


@pytest.mark.parametrize("k_dim", [20480, 5120])
@pytest.mark.parametrize("fn_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("T", [1, 5, 16])
def test_mhc_mixes_55replay_cg_determinism(
    k_dim: int, fn_dtype: torch.dtype, T: int
) -> None:
    native = _ensure_native()
    native.mhc_prepare()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(6200 + k_dim + T)

    acts = [torch.randn((T, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5 for _ in range(5)]
    fns = [(torch.randn((MIX_HC, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.05).to(fn_dtype) for _ in range(5)]
    sc = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    bs = torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.3
    po = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(5)]
    ro = [torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device) for _ in range(5)]
    pr = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(5)]

    def _run() -> None:
        for i in range(5):
            native.mhc_mixes(acts[i], fns[i], sc, bs, 1e-20, 1e-6, 2.0, 20, po[i], ro[i], pr[i])

    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _run()
        with torch.cuda.graph(g, stream=stream):
            _run()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    snap = [(p.clone(), r.clone(), q.clone()) for p, r, q in zip(po, ro, pr, strict=True)]
    for _ in range(55):
        g.replay()
        torch.cuda.synchronize()
        for i, (sp, sr, sq) in enumerate(snap):
            assert torch.equal(po[i], sp)
            assert torch.equal(ro[i], sr)
            assert torch.equal(pr[i], sq)


# ---------------------------------------------------------------------------
# 2. Live 4-GPU TP4 Fused Combine Tests: K=6/K=3, negative topk_ids,
#    shared_out=None/BF16/FP32, Engram, Aux, T=0..640, PDL coherence, 50-replay CG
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
        assert has_native_mhc_junction_tp_step_combine()
        assert has_native_mhc_final_collapse_tp_step_combine()
        native.mhc_prepare()

        handle = int(native.mhc_comm_create(rank, tp, 640, True, True))
        for kind in (0, 1):
            while True:
                blob = native.mhc_comm_export_blob(handle, kind)
                gathered: list[Any] = [None] * tp
                dist.all_gather_object(gathered, blob.numpy().tobytes())
                packed = torch.frombuffer(bytearray(b"".join(gathered)), dtype=torch.uint8)
                if native.mhc_comm_import_blobs(handle, kind, packed) == 0:
                    break
        dist.barrier()

        # --- Part A: Broad-batch T=0..640, K=6 & K=3, shared=BF16/None/FP32, negative topk_ids ---
        test_cases = [
            # (T, K, shared_kind, use_neg_ids, use_3d_slots, with_engram, with_aux, use_f16_fn)
            (0, 6, "bf16", False, False, False, False, False),
            (1, 6, "bf16", False, False, False, False, False),
            (1, 3, "none", True, True, False, True, False),
            (2, 6, "bf16", True, False, True, True, False),
            (5, 6, "bf16", False, False, False, False, True),
            (5, 3, "bf16", True, False, False, True, True),
            (5, 6, "none", True, True, True, False, False),
            (5, 6, "fp32", True, False, False, False, False),
            (8, 6, "bf16", False, False, True, True, False),
            (16, 3, "bf16", True, False, False, False, False),
            (32, 6, "bf16", False, False, False, True, False),
            (40, 6, "none", True, False, False, False, False),
            (64, 6, "bf16", True, False, True, False, True),
            (128, 6, "bf16", True, False, False, True, True),
            (160, 3, "bf16", False, False, False, False, False),
            (320, 6, "none", True, False, False, False, False),
            (640, 6, "bf16", False, False, False, False, False),
        ]

        for (
            T,
            K,
            shared_kind,
            use_neg_ids,
            use_3d_slots,
            with_engram,
            with_aux,
            use_f16_fn,
        ) in test_cases:
            gen_common = torch.Generator(device=device).manual_seed(7000 + T * 13 + K)
            gen_rank = torch.Generator(device=device).manual_seed(8000 + T * 13 + K * 100 + rank)

            slots = torch.randn((T, K, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_rank) * 0.1
            topk_ids = torch.randint(0, 384, (T, K), dtype=torch.int32, device=device, generator=gen_rank)
            if use_neg_ids and T > 0:
                # Mask out specific slots and poison them with NaN to prove kernel never reads masked slots!
                for r in range(T):
                    if r % 3 == 0:
                        topk_ids[r, 0] = -1
                        slots[r, 0, :] = float("nan")
                    elif r % 3 == 1 and K >= 3:
                        topk_ids[r, :] = -1
                        slots[r, :, :] = float("nan")
            slots_arg = slots if use_3d_slots else slots.view(T * K, HIDDEN_SIZE)

            if shared_kind == "bf16":
                shared_out = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_rank) * 0.1
            elif shared_kind == "fp32":
                shared_out = torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_rank) * 0.1
            else:
                shared_out = None

            residual = torch.randn((T, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2
            post_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_common) * 1.5
            res_mix = torch.softmax(
                torch.randn((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=gen_common), dim=-1
            )
            pre_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_common)
            norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2 + 1.0

            mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
            mhc.hc_attn_fn.data.copy_(
                torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_common) * 0.03
            )
            mhc.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            mhc.hc_attn_base.data.copy_(
                torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen_common) * 0.2
            )
            if use_f16_fn:
                mhc.prepare_packed_weights()

            engram_fused = None
            if with_engram and T > 0:
                eg_kv = torch.randn((T, (HC_MULT + 1) * HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.1
                eg_q = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.1
                eg_k = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.1
                eg_mask = (torch.arange(T, device=device) % 2 == 0).to(torch.uint8)
                eg_w = (eg_q.float() * eg_k.float()).contiguous()
                engram_fused = (eg_kv, eg_q, eg_k, eg_mask, eg_w)

            # Reference: combine_slots_masked -> regular mhc_junction_tp_step / mhc_final_collapse_tp_step
            x_ref = _ref_combine_slots_masked(slots, topk_ids, shared_out)
            pp_ref = MhcPingPongBuffers(T, device) if T > 0 else None
            pp_fus = MhcPingPongBuffers(T, device) if T > 0 else None
            aux_ref = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None
            aux_fus = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None

            res_ref, po_ref, rm_ref, norm_ref, pr_ref, _ = mhc.attn_entry(
                x_ref,
                residual,
                pre_mix,
                post_mix,
                res_mix,
                norm_w,
                1e-6,
                engram_fused=engram_fused,
                capture_previous_aux=with_aux,
                aux_out=aux_ref,
                reduce_results=True,
                mhc_comm_handle=handle,
                split_mixes=True,
                out_buffers=pp_ref.next_slot(residual) if pp_ref is not None else None,
            )
            native.mhc_sync_mixes()

            res_fus, po_fus, rm_fus, norm_fus, pr_fus, _ = mhc.attn_entry(
                None,
                residual,
                pre_mix,
                post_mix,
                res_mix,
                norm_w,
                1e-6,
                engram_fused=engram_fused,
                capture_previous_aux=with_aux,
                aux_out=aux_fus,
                reduce_results=True,
                mhc_comm_handle=handle,
                split_mixes=True,
                out_buffers=pp_fus.next_slot(residual) if pp_fus is not None else None,
                combine_inputs=(slots_arg, topk_ids, shared_out),
            )
            native.mhc_sync_mixes()
            torch.cuda.synchronize()

            if T > 0:
                assert torch.equal(res_fus, res_ref), f"residual mismatch T={T} K={K} sh={shared_kind}"
                assert torch.equal(norm_fus, norm_ref), f"normed mismatch T={T} K={K} sh={shared_kind}"
                assert torch.equal(po_fus, po_ref)
                assert torch.equal(rm_fus, rm_ref)
                assert torch.equal(pr_fus, pr_ref)
                if with_aux:
                    assert aux_ref is not None and aux_fus is not None
                    assert torch.equal(aux_fus, aux_ref)

            # Final collapse combine vs reference
            fc_aux_ref = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None
            fc_aux_fus = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None
            col_ref, _ = mhc_final_collapse(
                x_ref,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                capture_aux=with_aux,
                aux_out=fc_aux_ref,
                reduce_results=True,
                mhc_comm_handle=handle,
            )
            col_fus, _ = mhc_final_collapse(
                None,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                capture_aux=with_aux,
                aux_out=fc_aux_fus,
                reduce_results=True,
                mhc_comm_handle=handle,
                combine_inputs=(slots_arg, topk_ids, shared_out),
            )
            torch.cuda.synchronize()
            if T > 0:
                assert torch.equal(col_fus, col_ref), f"final_collapse mismatch T={T} K={K}"
                if with_aux:
                    assert fc_aux_ref is not None and fc_aux_fus is not None
                    assert torch.equal(fc_aux_fus, fc_aux_ref)

        dist.barrier()

        # --- Part B: PDL Coherence + 50-replay CUDA Graph determinism on TP4 ---
        for T, K in ((5, 6), (5, 3), (32, 6), (128, 6)):
            gen_c = torch.Generator(device=device).manual_seed(9500 + T + K)
            gen_r = torch.Generator(device=device).manual_seed(9600 + T + K * 10 + rank)
            raw_slots = torch.randn((T * K, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_r) * 0.1
            slots_buf = torch.empty_like(raw_slots)
            topk_ids = torch.randint(0, 128, (T, K), dtype=torch.int32, device=device, generator=gen_r)
            # Predecessor kernel with PDL trigger writes shared_buf & slots_buf right before fused mHC!
            sh_src = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.1
            sh_buf = torch.empty_like(sh_src)
            residual = torch.randn((T, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.2
            post_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_c)
            res_mix = torch.softmax(
                torch.randn((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=gen_c), dim=-1
            )
            pre_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_c)
            norm_w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)

            mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
            mhc.hc_attn_fn.data.copy_(
                torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_c) * 0.03
            )
            mhc.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            mhc.hc_attn_base.data.copy_(torch.zeros((MIX_HC,), dtype=torch.float32, device=device))
            mhc.prepare_packed_weights()

            pp = MhcPingPongBuffers(T, device)
            res_out_holder: list[torch.Tensor] = []
            norm_out_holder: list[torch.Tensor] = []
            col_out_holder: list[torch.Tensor] = []

            def _graph_body() -> None:
                # Overwrite slots_buf and sh_buf with PDL-enabled kernels (moe_combine_add triggers PDL!)
                native.moe_combine_add(raw_slots, None, slots_buf, 1.0, 0.0, True)
                native.moe_combine_add(sh_src, None, sh_buf, 1.0, 0.0, True)
                r1, po1, rm1, n1, pr1, _ = mhc.attn_entry(
                    None,
                    residual,
                    pre_mix,
                    post_mix,
                    res_mix,
                    norm_w,
                    1e-6,
                    reduce_results=True,
                    mhc_comm_handle=handle,
                    split_mixes=True,
                    out_buffers=pp.next_slot(residual),
                    combine_inputs=(slots_buf, topk_ids, sh_buf),
                )
                c1, _ = mhc_final_collapse(
                    None,
                    r1,
                    po1,
                    rm1,
                    pr1,
                    reduce_results=True,
                    mhc_comm_handle=handle,
                    combine_inputs=(slots_buf, topk_ids, sh_buf),
                )
                native.mhc_sync_mixes()
                res_out_holder.clear()
                norm_out_holder.clear()
                col_out_holder.clear()
                res_out_holder.append(r1)
                norm_out_holder.append(n1)
                col_out_holder.append(c1)

            stream = torch.cuda.Stream(device=device)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                _graph_body()
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g, stream=stream):
                    _graph_body()
            torch.cuda.synchronize()
            dist.barrier()

            g.replay()
            torch.cuda.synchronize()
            snap_r = res_out_holder[0].clone()
            snap_n = norm_out_holder[0].clone()
            snap_c = col_out_holder[0].clone()

            # Verify exact parity against eager reference (proving PDL wait coherence!)
            x_ref = _ref_combine_slots_masked(raw_slots, topk_ids, sh_src)
            r_ref, po_ref, rm_ref, n_ref, pr_ref, _ = mhc.attn_entry(
                x_ref, residual, pre_mix, post_mix, res_mix, norm_w, 1e-6,
                reduce_results=True, mhc_comm_handle=handle, split_mixes=True,
            )
            c_ref, _ = mhc_final_collapse(
                x_ref, r_ref, po_ref, rm_ref, pr_ref, reduce_results=True, mhc_comm_handle=handle
            )
            native.mhc_sync_mixes()
            torch.cuda.synchronize()
            assert torch.equal(snap_r, r_ref)
            assert torch.equal(snap_n, n_ref)
            assert torch.equal(snap_c, c_ref)

            for _ in range(50):
                # Corrupt buffers before replay to guarantee PDL predecessor rewrite is strictly observed!
                slots_buf.fill_(float("nan"))
                sh_buf.fill_(0.0)
                torch.cuda.synchronize()
                dist.barrier()
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(res_out_holder[0], snap_r)
                assert torch.equal(norm_out_holder[0], snap_n)
                assert torch.equal(col_out_holder[0], snap_c)

        # --- Part C: DecoderLayer forward_uncombined 2-sided contract on live TP4 ---
        class _DummyAttn(nn.Module):
            def forward(self, positions, x, step_meta, skip_long_kv_write=False):
                return x * 0.5

        class _DummyNorm(nn.Module):
            def __init__(self, dev):
                super().__init__()
                self.weight = nn.Parameter(torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=dev), requires_grad=False)
                self.variance_epsilon = 1e-6

        class _MockMoE(nn.Module):
            def __init__(self, slots, topk_ids, shared, *, mode: str):
                super().__init__()
                self.reduce_results = False
                self._slots = slots
                self._topk_ids = topk_ids
                self._shared = shared
                self._mode = mode
                self.uncombined_calls = 0
                self.regular_calls = 0

            def forward(self, x, reduce_results=None):
                self.regular_calls += 1
                return _ref_combine_slots_masked(self._slots, self._topk_ids, self._shared)

        class _MockMoEWithUncomb(_MockMoE):
            def forward_uncombined(self, x):
                self.uncombined_calls += 1
                if self._mode == "return_none":
                    return None
                return (self._slots, self._topk_ids, self._shared)

        T = 5
        K = 6
        gen_c = torch.Generator(device=device).manual_seed(9900)
        gen_r = torch.Generator(device=device).manual_seed(9950 + rank)
        slots = torch.randn((T * K, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_r) * 0.1
        topk_ids = torch.randint(0, 384, (T, K), dtype=torch.int32, device=device, generator=gen_r)
        shared = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.1
        x0 = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.2

        def _make_layer(is_first: bool, moe_mod: nn.Module) -> KeelDeepSeekV41DecoderLayer:
            layer = object.__new__(KeelDeepSeekV41DecoderLayer)
            nn.Module.__init__(layer)
            layer.layer_id = 0 if is_first else 1
            layer.attn = _DummyAttn()
            layer.ffn = moe_mod
            layer.attn_norm = _DummyNorm(device)
            layer.ffn_norm = _DummyNorm(device)
            layer.mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=is_first).to(device)
            gen_w = torch.Generator(device=device).manual_seed(1234 + (0 if is_first else 1))
            layer.mhc.hc_attn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_w) * 0.02)
            layer.mhc.hc_ffn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_w) * 0.02)
            layer.mhc.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            layer.mhc.hc_ffn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            layer.mhc.hc_attn_base.data.zero_()
            layer.mhc.hc_ffn_base.data.zero_()
            if is_first:
                layer.mhc.finalize_broadcast_weights()
            layer.mhc.prepare_packed_weights()
            layer.mhc_comm_handle = handle
            layer.mhc_reduce_attn_entry = True
            layer.mhc_reduce_ffn_entry = True
            return layer

        pos = torch.arange(T, dtype=torch.int32, device=device)

        # Case 1: MoE WITHOUT forward_uncombined (clean fallback)
        m0_no = _MockMoE(slots, topk_ids, shared, mode="none")
        m1_no = _MockMoE(slots, topk_ids, shared, mode="none")
        l0_no = _make_layer(True, m0_no)
        l1_no = _make_layer(False, m1_no)
        out0, res, po, rm, pr, _ = l0_no(x0, pos, None, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out0, torch.Tensor) and m0_no.regular_calls == 1
        out1, res, po, rm, pr, _ = l1_no(out0, pos, None, pre_mix=pr, post_mix=po, res_mix=rm, residual=res, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out1, torch.Tensor) and m1_no.regular_calls == 1
        col_no, _ = mhc_final_collapse(out1, res, po, rm, pr, reduce_results=True, mhc_comm_handle=handle)
        native.mhc_sync_mixes()

        # Case 2: MoE WITH forward_uncombined returning None (clean fallback)
        m0_none = _MockMoEWithUncomb(slots, topk_ids, shared, mode="return_none")
        m1_none = _MockMoEWithUncomb(slots, topk_ids, shared, mode="return_none")
        l0_none = _make_layer(True, m0_none)
        l1_none = _make_layer(False, m1_none)
        out0, res, po, rm, pr, _ = l0_none(x0, pos, None, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out0, torch.Tensor) and m0_none.uncombined_calls == 1 and m0_none.regular_calls == 1
        out1, res, po, rm, pr, _ = l1_none(out0, pos, None, pre_mix=pr, post_mix=po, res_mix=rm, residual=res, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out1, torch.Tensor) and m1_none.uncombined_calls == 1 and m1_none.regular_calls == 1
        col_none, _ = mhc_final_collapse(out1, res, po, rm, pr, reduce_results=True, mhc_comm_handle=handle)
        native.mhc_sync_mixes()
        assert torch.equal(col_none, col_no)

        # Case 3: MoE WITH forward_uncombined returning (slots, topk_ids, shared) -> fused junction + fused final collapse!
        m0_ok = _MockMoEWithUncomb(slots, topk_ids, shared, mode="fused")
        m1_ok = _MockMoEWithUncomb(slots, topk_ids, shared, mode="fused")
        l0_ok = _make_layer(True, m0_ok)
        l1_ok = _make_layer(False, m1_ok)
        out0, res, po, rm, pr, _ = l0_ok(x0, pos, None, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out0, tuple) and len(out0) == 3 and m0_ok.uncombined_calls == 1 and m0_ok.regular_calls == 0
        out1, res, po, rm, pr, _ = l1_ok(
            None, pos, None, pre_mix=pr, post_mix=po, res_mix=rm, residual=res,
            split_mixes=True, combine_inputs=out0, allow_uncombined_ffn=True,
        )
        assert isinstance(out1, tuple) and len(out1) == 3 and m1_ok.uncombined_calls == 1 and m1_ok.regular_calls == 0
        col_ok, _ = mhc_final_collapse(
            None, res, po, rm, pr, reduce_results=True, mhc_comm_handle=handle, combine_inputs=out1
        )
        native.mhc_sync_mixes()
        torch.cuda.synchronize()
        assert torch.equal(col_ok, col_no), "Fused forward_uncombined 2-layer+final_collapse mismatch!"

        # Case 4: allow_uncombined_ffn=False (e.g. sub-graph / cut-layer boundary) must NEVER emit tuple
        m0_blk = _MockMoEWithUncomb(slots, topk_ids, shared, mode="fused")
        l0_blk = _make_layer(True, m0_blk)
        out_blk, _, _, _, _, _ = l0_blk(x0, pos, None, split_mixes=True, allow_uncombined_ffn=False)
        native.mhc_sync_mixes()
        assert isinstance(out_blk, torch.Tensor) and m0_blk.uncombined_calls == 0 and m0_blk.regular_calls == 1

        native.mhc_comm_close(handle)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_fused_combine_and_contract() -> None:
    _ensure_native()
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires >= 4 CUDA GPUs for live TP4 NVLink test")
    port = free_port()
    mp.spawn(_tp4_worker, args=(4, port), nprocs=4, join=True)
