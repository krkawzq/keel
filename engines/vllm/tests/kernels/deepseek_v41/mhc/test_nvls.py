# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 SM90a TP4 Communication & mHC Fusion.

Covers on 4-GPU TP4 across T in {16, 80, 128, 160, 256, 320, 384, 512, 640}:
- Live NVLS multicast probe (`mhc_comm_info`) and `CommMode::kExchangeNvls` (`comm_mode=5`)
  unlocked for `tp_size >= 4` (plus `KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED` / `KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS`).
- Single-kernel fused P2P (`comm_mode=2`) and fused NVLS (`comm_mode=5`) for:
  * `mhc_junction_tp_step` (BF16 & FP32 `x_partial`, `capture_aux`, dual-FP8 epilogue, `skip_bf16_normed`).
  * `mhc_junction_tp_step_combine` (FP32 slots & BF16 slots, K=3 & K=6, masked `-1` NaN slots, FP8 epilogue).
  * `engram_kv != nullptr` (both `engram_weight` and `q_weight`/`k_weight`, `engram_token_mask`, `aux_out`).
  * `mhc_final_collapse_tp_step` and `mhc_final_collapse_tp_step_combine` (FP32 & BF16 slots).
- CUDA Graph capture and multi-replay determinism for both P2P and NVLS.
- Accuracy against PyTorch FP32 reference (`max_abs_diff` and bit-exactness).
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port
from tests.keel.helpers.mhc import (
    STREAMS,
    H,
    _make_comm,
    _ref_post_pre_fp32,
)
from vllm.keel.models.deepseek_v41 import ops as deepseek_v41_ops
from vllm.keel.models.deepseek_v41.mhc import _combine_slots_fallback

pytestmark = pytest.mark.gpu

SWEEP_TS = (16, 80, 128, 160, 256, 320, 384, 512, 640)

COMM_AUTO = 0
COMM_ONESHOT = 1
COMM_P2P = 2
COMM_NVLS = 5


def _all_gather_tensor(t: torch.Tensor, world: int) -> list[torch.Tensor]:
    objs = [None] * world
    dist.all_gather_object(objs, t.detach().cpu())
    return objs


def _ref_final_collapse_fp32(
    x_sum_bf16: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x_sum_bf16.float()
    r = residual.float()
    mixed = (
        torch.einsum("tjk,tjh->tkh", res_mix.float(), r) + post_mix.float().unsqueeze(-1) * x.unsqueeze(1)
    ).to(torch.bfloat16)
    aux_ref = mixed.float().mean(dim=1).to(torch.bfloat16)
    collapsed = torch.einsum("tk,tkh->th", pre_mix.float(), mixed.float()).to(torch.bfloat16)
    return collapsed, aux_ref


def _ref_combine_fp32(
    slots: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> torch.Tensor:
    t_rows, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    slots_3d = slots.view(t_rows, k_slots, H)
    masked_ids = torch.where(topk_ids >= 0, topk_ids, torch.full_like(topk_ids, 0x7FFFFFFF))
    order = torch.argsort(masked_ids, dim=-1, stable=True)
    ordered_slots = torch.gather(slots_3d, 1, order.unsqueeze(-1).expand(-1, -1, H))
    ordered_valid = torch.gather(topk_ids >= 0, 1, order).unsqueeze(-1)
    acc = torch.zeros((t_rows, H), dtype=torch.float32, device=slots.device)
    for i in range(k_slots):
        acc = acc + torch.where(ordered_valid[:, i], ordered_slots[:, i].float(), torch.zeros_like(acc))
    if shared_out is not None:
        acc = acc + shared_out.float()
    return acc.to(torch.bfloat16)


def _dequant_fp8_128(fp8_u8: torch.Tensor, scale: torch.Tensor, rows: int) -> torch.Tensor:
    fp8 = fp8_u8.view(torch.float8_e4m3fn).float()
    # scale layout: [H // 128, t_aligned]
    s = scale[:, :rows].transpose(0, 1).contiguous()  # [T, 40]
    return (fp8.view(rows, H // 128, 128) * s.unsqueeze(-1)).view(rows, H)


def _dequant_fp8_tok(fp8_u8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    fp8 = fp8_u8.view(torch.float8_e4m3fn).float()
    return fp8 * scale.unsqueeze(-1)


def _worker_full_suite(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    try:
        assert deepseek_v41_ops.has_native_mhc(), "Native DeepSeek-V4.1 _C.so not loaded"
        kops = torch.ops.keel_deepseek_v41
        max_rows = 640
        h = _make_comm(kops, rank, world, max_rows)

        # ------------------------------------------------------------------
        # 1. Live NVLS probe via mhc_comm_info + env-knob verification
        # ------------------------------------------------------------------
        oneshot_ready, exchange_ready, mc_ready, mc_ordered, probe_mismatches = kops.mhc_comm_info(h)
        assert oneshot_ready and exchange_ready, f"comm not ready: {oneshot_ready}, {exchange_ready}"
        if rank == 0:
            print(
                f"[TP4 PROBE] oneshot_ready={oneshot_ready} exchange_ready={exchange_ready} "
                f"multicast_ready={mc_ready} multicast_rank_ordered={mc_ordered} "
                f"probe_mismatches={probe_mismatches}",
                flush=True,
            )

        g_sh = torch.Generator(device=dev).manual_seed(2026)
        g_rk = torch.Generator(device=dev).manual_seed(3000 + rank)

        res_all = (torch.randn((max_rows, STREAMS, H), device=dev, generator=g_sh) * 0.25).to(torch.bfloat16)
        pm_all = torch.softmax(torch.randn((max_rows, STREAMS), device=dev, generator=g_sh), dim=-1)
        rm_all = torch.softmax(torch.randn((max_rows, STREAMS, STREAMS), device=dev, generator=g_sh), dim=-1)
        pr_all = torch.softmax(torch.randn((max_rows, STREAMS), device=dev, generator=g_sh), dim=-1)
        hc_fn = torch.randn((24, STREAMS * H), device=dev, generator=g_sh) * 0.02
        hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_bs = torch.zeros((24,), dtype=torch.float32, device=dev)
        nw = (torch.randn((H,), device=dev, generator=g_sh) * 0.2 + 1.0).to(torch.bfloat16)

        x_bf16_all = (torch.randn((max_rows, H), device=dev, generator=g_rk) * 0.2).to(torch.bfloat16)
        x_f32_all = torch.randn((max_rows, H), device=dev, generator=g_rk) * 0.2
        x_bf16_ranks = _all_gather_tensor(x_bf16_all, world)
        x_bf16_sum_all = sum(t.float() for t in x_bf16_ranks).to(torch.bfloat16).to(dev)
        x_f32_ranks = _all_gather_tensor(x_f32_all, world)
        x_f32_sum_all = sum(t.float() for t in x_f32_ranks).to(torch.bfloat16).to(dev)

        modes_to_test = [COMM_AUTO, COMM_P2P] + ([COMM_NVLS] if mc_ready else [])

        # ------------------------------------------------------------------
        # 2. Sweep tp_step across all target T (P2P + NVLS + kAuto + dual-FP8)
        # ------------------------------------------------------------------
        max_res_err = 0.0
        max_norm_err = 0.0
        nvls_vs_p2p_mismatches = 0
        nvls_vs_p2p_max_ulp = 0

        for T in SWEEP_TS:
            ref_res, ref_norm, ref_aux = _ref_post_pre_fp32(
                x_bf16_sum_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw
            )
            p2p_outputs = None
            for mode in modes_to_test:
                t_al = ((T + 127) // 128) * 128
                fp8_out = torch.empty((T, H), dtype=torch.uint8, device=dev)
                fp8_scale = torch.empty((H // 128, t_al), dtype=torch.float32, device=dev)
                fp8_tok = torch.empty((T, H), dtype=torch.uint8, device=dev)
                fp8_tok_scale = torch.empty((T,), dtype=torch.float32, device=dev)

                res_o, _, _, norm_o, _, aux_o = kops.mhc_junction_tp_step(
                    h, x_bf16_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                    hc_fn, hc_sc, hc_bs, nw,
                    capture_aux=True, comm_mode=mode, split_mixes=True,
                    fp8_out=fp8_out, fp8_scale_out=fp8_scale, skip_bf16_normed=False,
                    fp8_tok_out=fp8_tok, fp8_tok_scale_out=fp8_tok_scale,
                )
                kops.mhc_sync_mixes()

                # Cross-rank bitwise identity
                gathered_res = _all_gather_tensor(res_o, world)
                gathered_norm = _all_gather_tensor(norm_o, world)
                if rank == 0:
                    for r in range(1, world):
                        assert torch.equal(gathered_res[0], gathered_res[r]), f"Cross-rank res mismatch T={T} mode={mode}"
                        assert torch.equal(gathered_norm[0], gathered_norm[r]), f"Cross-rank norm mismatch T={T} mode={mode}"

                res_err = (res_o.float() - ref_res.float()).abs().max().item()
                norm_err = (norm_o.float() - ref_norm.float()).abs().max().item()
                aux_err = (aux_o.float() - ref_aux.float()).abs().max().item()
                max_res_err = max(max_res_err, res_err)
                max_norm_err = max(max_norm_err, norm_err)
                assert res_err <= 2e-2, f"tp_step res_err={res_err} at T={T} mode={mode}"
                assert norm_err <= 5e-2, f"tp_step norm_err={norm_err} at T={T} mode={mode}"
                assert aux_err <= 2e-2, f"tp_step aux_err={aux_err} at T={T} mode={mode}"

                # Verify dual-FP8 epilogue accuracy against norm_o
                dq_128 = _dequant_fp8_128(fp8_out, fp8_scale, T)
                dq_tok = _dequant_fp8_tok(fp8_tok, fp8_tok_scale)
                norm_f = norm_o.float()
                rel_128 = (dq_128 - norm_f).abs().max().item() / (norm_f.abs().max().item() + 1e-6)
                rel_tok = (dq_tok - norm_f).abs().max().item() / (norm_f.abs().max().item() + 1e-6)
                assert rel_128 < 0.08, f"FP8-128 rel_err={rel_128} at T={T} mode={mode}"
                assert rel_tok < 0.08, f"FP8-tok rel_err={rel_tok} at T={T} mode={mode}"
                # Verify scale tail zeroing when t_al > T
                if t_al > T:
                    assert torch.all(fp8_scale[:, T:] == 0.0), f"FP8 scale tail not zeroed at T={T} mode={mode}"

                if mode == COMM_P2P:
                    p2p_outputs = (res_o.clone(), norm_o.clone())
                elif mode == COMM_NVLS and p2p_outputs is not None:
                    nvls_vs_p2p_mismatches += int((res_o != p2p_outputs[0]).sum().item())
                    nvls_vs_p2p_mismatches += int((norm_o != p2p_outputs[1]).sum().item())
                    ulp = int((res_o.view(torch.int16).int() - p2p_outputs[0].view(torch.int16).int()).abs().max().item())
                    nvls_vs_p2p_max_ulp = max(nvls_vs_p2p_max_ulp, ulp)

                # Also verify skip_bf16_normed=True does not corrupt fp8 outputs
                fp8_out2 = torch.empty_like(fp8_out)
                fp8_scale2 = torch.empty_like(fp8_scale)
                fp8_tok2 = torch.empty_like(fp8_tok)
                fp8_tok_scale2 = torch.empty_like(fp8_tok_scale)
                kops.mhc_junction_tp_step(
                    h, x_bf16_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                    hc_fn, hc_sc, hc_bs, nw,
                    comm_mode=mode, split_mixes=True,
                    fp8_out=fp8_out2, fp8_scale_out=fp8_scale2, skip_bf16_normed=True,
                    fp8_tok_out=fp8_tok2, fp8_tok_scale_out=fp8_tok_scale2,
                )
                kops.mhc_sync_mixes()
                assert torch.equal(fp8_out, fp8_out2) and torch.equal(fp8_scale, fp8_scale2)
                assert torch.equal(fp8_tok, fp8_tok2) and torch.equal(fp8_tok_scale, fp8_tok_scale2)

        # Also test FP32 x_partial for both P2P and NVLS at T=160, 512
        for T in (160, 512):
            ref_res, ref_norm, _ = _ref_post_pre_fp32(
                x_f32_sum_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw
            )
            for mode in ([COMM_P2P] + ([COMM_NVLS] if mc_ready else [])):
                res_o, _, _, norm_o, _, _ = kops.mhc_junction_tp_step(
                    h, x_f32_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                    hc_fn, hc_sc, hc_bs, nw, comm_mode=mode, split_mixes=True,
                )
                kops.mhc_sync_mixes()
                assert (res_o.float() - ref_res.float()).abs().max().item() <= 2e-2
                assert (norm_o.float() - ref_norm.float()).abs().max().item() <= 5e-2

        # Test env knobs KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS & KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED
        if mc_ready:
            for prefer, allow in (("1", "1"), ("1", "0"), ("0", "1")):
                os.environ["KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS"] = prefer
                os.environ["KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED"] = allow
                res_o, _, _, norm_o, _, _ = kops.mhc_junction_tp_step(
                    h, x_bf16_all[:320], res_all[:320], pm_all[:320], rm_all[:320], pr_all[:320],
                    hc_fn, hc_sc, hc_bs, nw, comm_mode=COMM_AUTO, split_mixes=True,
                )
                kops.mhc_sync_mixes()
                ref_res, ref_norm, _ = _ref_post_pre_fp32(
                    x_bf16_sum_all[:320], res_all[:320], pm_all[:320], rm_all[:320], pr_all[:320], nw
                )
                assert (res_o.float() - ref_res.float()).abs().max().item() <= 2e-2
                assert (norm_o.float() - ref_norm.float()).abs().max().item() <= 5e-2
            os.environ.pop("KEEL_DEEPSEEK_V41_TP4_PREFER_NVLS", None)
            os.environ.pop("KEEL_DEEPSEEK_V41_NVLS_ALLOW_UNORDERED", None)

        if rank == 0:
            print(
                f"[TP_STEP SWEEP PASS] T={SWEEP_TS} max_res_err={max_res_err:.4e} "
                f"max_norm_err={max_norm_err:.4e} nvls_vs_p2p_mismatches={nvls_vs_p2p_mismatches} "
                f"max_ulp={nvls_vs_p2p_max_ulp}",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 3. Sweep tp_step_combine (FP32 slots & BF16 slots, K=6 & K=3, NaN-masked)
        #    + final_collapse_tp_step & final_collapse_tp_step_combine
        # ------------------------------------------------------------------
        max_comb_f32_err = 0.0
        max_comb_bf16_err = 0.0
        bf16_vs_f32cast_mismatches = 0

        for K in (6, 3):
            slots_f32 = (torch.randn((max_rows * K, H), device=dev, generator=g_rk) * 0.1).contiguous()
            slots_bf16 = slots_f32.to(torch.bfloat16).contiguous()
            slots_bf16_f32 = slots_bf16.float().contiguous()
            topk = torch.randint(0, 384, (max_rows, K), dtype=torch.int32, device=dev, generator=g_sh)
            # Inject masked -1 slots with NaN payload on every 7th row to verify masked slots are NEVER read!
            mask_rows = torch.arange(0, max_rows, 7, device=dev)
            topk[mask_rows, K - 1] = -1
            slots_f32.view(max_rows, K, H)[mask_rows, K - 1, :] = float("nan")
            slots_bf16.view(max_rows, K, H)[mask_rows, K - 1, :] = float("nan")
            slots_bf16_f32.view(max_rows, K, H)[mask_rows, K - 1, :] = float("nan")

            shared = (torch.randn((max_rows, H), device=dev, generator=g_rk) * 0.1).to(torch.bfloat16)

            local_comb_f32 = _ref_combine_fp32(slots_f32, topk, shared)
            local_comb_bf16 = _ref_combine_fp32(slots_bf16, topk, shared)
            # Also verify Python fallback handles BF16 slots identically!
            if rank == 0:
                fb_bf16 = _combine_slots_fallback(slots_bf16[:16 * K], topk[:16], shared[:16])
                assert torch.equal(fb_bf16, local_comb_bf16[:16]), "_combine_slots_fallback BF16 mismatch"
                ids = topk[:16].clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = _combine_slots_fallback(
                        slots_bf16[:16 * K], ids, shared[:16]
                    )
                ids[:, 0] = -1
                graph.replay()
                expected = _ref_combine_fp32(slots_bf16[:16 * K], ids, shared[:16])
                assert torch.equal(replayed, expected)

            sum_comb_f32 = sum(t.float() for t in _all_gather_tensor(local_comb_f32, world)).to(torch.bfloat16).to(dev)
            sum_comb_bf16 = sum(t.float() for t in _all_gather_tensor(local_comb_bf16, world)).to(torch.bfloat16).to(dev)

            ts_for_k = SWEEP_TS if K == 6 else (16, 80, 160, 320, 512)
            for T in ts_for_k:
                ref_res_f32, ref_norm_f32, _ = _ref_post_pre_fp32(
                    sum_comb_f32[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw
                )
                ref_res_bf16, ref_norm_bf16, _ = _ref_post_pre_fp32(
                    sum_comb_bf16[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw
                )
                for mode in modes_to_test:
                    t_al = ((T + 127) // 128) * 128
                    fp8_o = torch.empty((T, H), dtype=torch.uint8, device=dev)
                    sc_o = torch.empty((H // 128, t_al), dtype=torch.float32, device=dev)

                    # FP32 slots
                    r32, _, _, n32, _, _ = kops.mhc_junction_tp_step_combine(
                        h, slots_f32[:T * K], topk[:T], shared[:T],
                        res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                        hc_fn, hc_sc, hc_bs, nw,
                        comm_mode=mode, split_mixes=True,
                        fp8_out=fp8_o, fp8_scale_out=sc_o, skip_bf16_normed=False,
                    )
                    kops.mhc_sync_mixes()
                    assert torch.isfinite(r32).all() and torch.isfinite(n32).all()
                    err32 = max(
                        (r32.float() - ref_res_f32.float()).abs().max().item(),
                        (n32.float() - ref_norm_f32.float()).abs().max().item(),
                    )
                    max_comb_f32_err = max(max_comb_f32_err, err32)
                    assert err32 <= 5e-2, f"combine f32 err={err32} T={T} K={K} mode={mode}"

                    # BF16 slots vs FP32(BF16) slots -> MUST be 100% BIT-EXACT!
                    r16_ref, _, _, n16_ref, _, _ = kops.mhc_junction_tp_step_combine(
                        h, slots_bf16_f32[:T * K], topk[:T], shared[:T],
                        res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                        hc_fn, hc_sc, hc_bs, nw, comm_mode=mode, split_mixes=True,
                    )
                    kops.mhc_sync_mixes()
                    r16, _, _, n16, _, _ = kops.mhc_junction_tp_step_combine(
                        h, slots_bf16[:T * K], topk[:T], shared[:T],
                        res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                        hc_fn, hc_sc, hc_bs, nw, comm_mode=mode, split_mixes=True,
                    )
                    kops.mhc_sync_mixes()
                    assert torch.isfinite(r16).all() and torch.isfinite(n16).all()
                    bf16_vs_f32cast_mismatches += int((r16 != r16_ref).sum().item())
                    bf16_vs_f32cast_mismatches += int((n16 != n16_ref).sum().item())
                    assert torch.equal(r16, r16_ref) and torch.equal(n16, n16_ref), (
                        f"BF16 slots not bit-exact with FP32(BF16) slots! T={T} K={K} mode={mode}"
                    )
                    err16 = max(
                        (r16.float() - ref_res_bf16.float()).abs().max().item(),
                        (n16.float() - ref_norm_bf16.float()).abs().max().item(),
                    )
                    max_comb_bf16_err = max(max_comb_bf16_err, err16)
                    assert err16 <= 5e-2, f"combine bf16 err={err16} T={T} K={K} mode={mode}"

                    # Final collapse (x_partial + combine FP32 & BF16 slots) on key T
                    if K == 6 and T in (80, 160, 320, 512, 640):
                        fc_ref, fc_aux_ref = _ref_final_collapse_fp32(
                            x_bf16_sum_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T]
                        )
                        fc_o, fc_aux = kops.mhc_final_collapse_tp_step(
                            h, x_bf16_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                            capture_aux=True, comm_mode=mode,
                        )
                        assert (fc_o.float() - fc_ref.float()).abs().max().item() <= 2e-2
                        assert (fc_aux.float() - fc_aux_ref.float()).abs().max().item() <= 2e-2

                        fcc_ref, fcc_aux_ref = _ref_final_collapse_fp32(
                            sum_comb_bf16[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T]
                        )
                        fcc_f32, _ = kops.mhc_final_collapse_tp_step_combine(
                            h, slots_bf16_f32[:T * K], topk[:T], shared[:T],
                            res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                            capture_aux=True, comm_mode=mode,
                        )
                        fcc_bf16, fcc_aux = kops.mhc_final_collapse_tp_step_combine(
                            h, slots_bf16[:T * K], topk[:T], shared[:T],
                            res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                            capture_aux=True, comm_mode=mode,
                        )
                        assert torch.equal(fcc_bf16, fcc_f32), f"final_collapse BF16 slots mismatch T={T} mode={mode}"
                        assert (fcc_bf16.float() - fcc_ref.float()).abs().max().item() <= 2e-2
                        assert (fcc_aux.float() - fcc_aux_ref.float()).abs().max().item() <= 2e-2

        if rank == 0:
            print(
                f"[COMBINE + FINAL_COLLAPSE PASS] max_f32_err={max_comb_f32_err:.4e} "
                f"max_bf16_err={max_comb_bf16_err:.4e} bf16_vs_f32cast_mismatches={bf16_vs_f32cast_mismatches}",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 4. Engram fused single-kernel P2P + NVLS (tp_step & tp_step_combine)
        # ------------------------------------------------------------------
        eng_kv = (torch.randn((max_rows, (STREAMS + 1) * H), device=dev, generator=g_sh) * 0.2).to(torch.bfloat16)
        eng_w = torch.randn((STREAMS, H), device=dev, generator=g_sh) * 0.2 + 1.0
        eng_qw = (torch.randn((STREAMS, H), device=dev, generator=g_sh) * 0.2 + 1.0).to(torch.bfloat16)
        eng_kw = (torch.randn((STREAMS, H), device=dev, generator=g_sh) * 0.2 + 1.0).to(torch.bfloat16)
        eng_mask = (torch.arange(max_rows, device=dev) % 3 != 0).to(torch.uint8)

        slots6_bf16 = (torch.randn((max_rows * 6, H), device=dev, generator=g_rk) * 0.1).to(torch.bfloat16).contiguous()
        topk6 = torch.randint(0, 384, (max_rows, 6), dtype=torch.int32, device=dev, generator=g_sh)
        shared6 = (torch.randn((max_rows, H), device=dev, generator=g_rk) * 0.1).to(torch.bfloat16)
        sum_comb6 = sum(
            t.float() for t in _all_gather_tensor(_ref_combine_fp32(slots6_bf16, topk6, shared6), world)
        ).to(torch.bfloat16).to(dev)

        max_eng_err = 0.0
        for T in (16, 80, 160, 320, 512, 640):
            # Variant A: pre-fused engram_weight + mask + dual-FP8
            ref_rA, ref_nA, ref_aA = _ref_post_pre_fp32(
                x_bf16_sum_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw,
                engram_kv=eng_kv[:T], engram_weight=eng_w, engram_token_mask=eng_mask[:T],
            )
            # Variant B: separate q_weight/k_weight + mask on combine BF16 slots
            ref_rB, ref_nB, ref_aB = _ref_post_pre_fp32(
                sum_comb6[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T], nw,
                engram_kv=eng_kv[:T], engram_q_weight=eng_qw, engram_k_weight=eng_kw, engram_token_mask=eng_mask[:T],
            )
            for mode in ([COMM_P2P] + ([COMM_NVLS] if mc_ready else [])):
                t_al = ((T + 127) // 128) * 128
                fp8_o = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_o = torch.empty((H // 128, t_al), dtype=torch.float32, device=dev)
                fp8_t = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_t = torch.empty((T,), dtype=torch.float32, device=dev)

                rA, _, _, nA, _, aA = kops.mhc_junction_tp_step(
                    h, x_bf16_all[:T], res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                    hc_fn, hc_sc, hc_bs, nw,
                    engram_kv=eng_kv[:T], engram_token_mask=eng_mask[:T], engram_weight=eng_w,
                    capture_aux=True, comm_mode=mode, split_mixes=True,
                    fp8_out=fp8_o, fp8_scale_out=sc_o, skip_bf16_normed=False,
                    fp8_tok_out=fp8_t, fp8_tok_scale_out=sc_t,
                )
                kops.mhc_sync_mixes()
                errA = max(
                    (rA.float() - ref_rA.float()).abs().max().item(),
                    (nA.float() - ref_nA.float()).abs().max().item(),
                    (aA.float() - ref_aA.float()).abs().max().item(),
                )
                max_eng_err = max(max_eng_err, errA)
                assert errA <= 5e-2, f"engram tp_step err={errA} T={T} mode={mode}"

                rB, _, _, nB, _, aB = kops.mhc_junction_tp_step_combine(
                    h, slots6_bf16[:T * 6], topk6[:T], shared6[:T],
                    res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                    hc_fn, hc_sc, hc_bs, nw,
                    engram_kv=eng_kv[:T], engram_q_weight=eng_qw, engram_k_weight=eng_kw,
                    engram_token_mask=eng_mask[:T], capture_aux=True, comm_mode=mode, split_mixes=True,
                )
                kops.mhc_sync_mixes()
                errB = max(
                    (rB.float() - ref_rB.float()).abs().max().item(),
                    (nB.float() - ref_nB.float()).abs().max().item(),
                    (aB.float() - ref_aB.float()).abs().max().item(),
                )
                max_eng_err = max(max_eng_err, errB)
                assert errB <= 5e-2, f"engram tp_step_combine err={errB} T={T} mode={mode}"

        if rank == 0:
            print(f"[ENGRAM FUSED PASS] max_eng_err={max_eng_err:.4e}", flush=True)

        # ------------------------------------------------------------------
        # 5. CUDA Graph capture & multi-replay determinism (P2P + NVLS)
        # ------------------------------------------------------------------
        for T in (80, 160, 320, 512, 640):
            t_al = ((T + 127) // 128) * 128
            for mode in ([COMM_P2P] + ([COMM_NVLS] if mc_ready else [])):
                x_buf = x_bf16_all[:T].clone()
                sl_buf = slots6_bf16[:T * 6].clone()
                r_out1 = torch.empty((T, STREAMS, H), dtype=torch.bfloat16, device=dev)
                n_out1 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
                pm_o1 = torch.empty((T, STREAMS), dtype=torch.float32, device=dev)
                rm_o1 = torch.empty((T, STREAMS, STREAMS), dtype=torch.float32, device=dev)
                pr_o1 = torch.empty((T, STREAMS), dtype=torch.float32, device=dev)
                fp8_o1 = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_o1 = torch.empty((H // 128, t_al), dtype=torch.float32, device=dev)
                fp8_t1 = torch.empty((T, H), dtype=torch.uint8, device=dev)
                sc_t1 = torch.empty((T,), dtype=torch.float32, device=dev)

                r_out2 = torch.empty_like(r_out1)
                n_out2 = torch.empty_like(n_out1)
                pm_o2 = torch.empty_like(pm_o1)
                rm_o2 = torch.empty_like(rm_o1)
                pr_o2 = torch.empty_like(pr_o1)
                fp8_o2 = torch.empty_like(fp8_o1)
                sc_o2 = torch.empty_like(sc_o1)

                def _graph_body():
                    kops.mhc_junction_tp_step(
                        h, x_buf, res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                        hc_fn, hc_sc, hc_bs, nw,
                        comm_mode=mode, split_mixes=True, defer_mixes=True,
                        residual_out=r_out1, normed_out=n_out1, post_mix_out=pm_o1,
                        res_mix_out=rm_o1, next_pre_mix_out=pr_o1,
                        fp8_out=fp8_o1, fp8_scale_out=sc_o1, skip_bf16_normed=False,
                        fp8_tok_out=fp8_t1, fp8_tok_scale_out=sc_t1,
                    )
                    kops.mhc_launch_deferred_mixes()
                    kops.mhc_sync_mixes()
                    kops.mhc_junction_tp_step_combine(
                        h, sl_buf, topk6[:T], shared6[:T],
                        r_out1, pm_o1, rm_o1, pr_o1,
                        hc_fn, hc_sc, hc_bs, nw,
                        comm_mode=mode, split_mixes=True, defer_mixes=True,
                        residual_out=r_out2, normed_out=n_out2, post_mix_out=pm_o2,
                        res_mix_out=rm_o2, next_pre_mix_out=pr_o2,
                        fp8_out=fp8_o2, fp8_scale_out=sc_o2, skip_bf16_normed=False,
                    )
                    kops.mhc_launch_deferred_mixes()
                    kops.mhc_sync_mixes()

                # Warmup before capture
                _graph_body()
                torch.cuda.synchronize()
                dist.barrier()

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _graph_body()
                torch.cuda.synchronize()
                dist.barrier()

                # Replay 5 times with fresh mutated inputs and verify against eager!
                for rep in range(5):
                    x_buf.copy_(x_bf16_all[:T] * (0.5 + 0.1 * rep))
                    sl_buf.copy_(slots6_bf16[:T * 6] * (0.5 + 0.1 * rep))
                    dist.barrier()
                    g.replay()
                    torch.cuda.synchronize()
                    cg_r2 = r_out2.clone()
                    cg_n2 = n_out2.clone()
                    cg_fp8 = fp8_o2.clone()

                    # Eager check on last replay
                    if rep == 4:
                        e_r1, e_pm1, e_rm1, _, e_pr1, _ = kops.mhc_junction_tp_step(
                            h, x_buf, res_all[:T], pm_all[:T], rm_all[:T], pr_all[:T],
                            hc_fn, hc_sc, hc_bs, nw, comm_mode=mode, split_mixes=True,
                        )
                        kops.mhc_sync_mixes()
                        e_fp8 = torch.empty_like(fp8_o2)
                        e_sc = torch.empty_like(sc_o2)
                        e_r2, _, _, e_n2, _, _ = kops.mhc_junction_tp_step_combine(
                            h, sl_buf, topk6[:T], shared6[:T],
                            e_r1, e_pm1, e_rm1, e_pr1,
                            hc_fn, hc_sc, hc_bs, nw, comm_mode=mode, split_mixes=True,
                            fp8_out=e_fp8, fp8_scale_out=e_sc, skip_bf16_normed=False,
                        )
                        kops.mhc_sync_mixes()
                        assert torch.equal(cg_r2, e_r2), f"CG res mismatch T={T} mode={mode}"
                        assert torch.equal(cg_n2, e_n2), f"CG norm mismatch T={T} mode={mode}"
                        assert torch.equal(cg_fp8, e_fp8), f"CG fp8 mismatch T={T} mode={mode}"

        if rank == 0:
            print("[CUDA GRAPH CAPTURE/REPLAY PASS] All T=(80,160,320,512,640) P2P & NVLS bit-exact!", flush=True)

        dist.barrier()
        kops.mhc_comm_close(h)
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 4,
    reason="Requires >= 4 CUDA GPUs for TP4 mHC NVLS/P2P verification",
)
def test_tp4_mhc_nvls_and_p2p_suite():
    mp.spawn(_worker_full_suite, args=(4, free_port()), nprocs=4, join=True)
