# SPDX-License-Identifier: Apache-2.0
"""high-T mHC bandwidth, fused P2P exchange+post_pre/final_collapse,
high-T dynamic split-K MMA mhc_mixes (FP32 default + bf16_split), Engram/aux/NaN-safe combine,
and 50-replay live 4-GPU TP4 CUDA Graph determinism across T=1..2560 (plus local T=4096).
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.keel.helpers.distributed import free_port

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import KeelMhcWeights, MhcPingPongBuffers

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not ops.has_native_mhc(), reason="native SM90a mHC required"),
]

H = ops.HIDDEN_SIZE  # 5120
HC_MULT = 4
MIX_HC = 24
HC_DIM = HC_MULT * H  # 20480
ENGRAM_KV_DIM = (HC_MULT + 1) * H  # 25600

ALL_T = (1, 5, 40, 64, 128, 160, 320, 640, 1280, 2560)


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


def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    xf = x.to(torch.bfloat16).float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(torch.bfloat16)


def _ref_engram(
    h_bf16: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    *,
    eps: float = 1e-20,
    clamp_value: float = 1e-6,
) -> torch.Tensor:
    h = h_bf16.float()
    keys = kv[:, :HC_DIM].view(-1, HC_MULT, H).float()
    val = kv[:, HC_DIM:].unsqueeze(1).float()
    h_rms = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    k_rms = torch.rsqrt(keys.square().mean(dim=-1, keepdim=True) + eps)
    dot = (h * q_weight.float() * k_weight.float() * keys).sum(dim=-1, keepdim=True) * h_rms * k_rms * (H**-0.5)
    gate_in = torch.sqrt(torch.clamp(dot.abs(), min=clamp_value))
    gate_in = torch.where(dot < 0.0, -gate_in, gate_in)
    gate = torch.sigmoid(gate_in)
    if token_mask is not None:
        gate = torch.where(token_mask.view(-1, 1, 1).bool(), gate, torch.zeros_like(gate))
    return (h + gate * val).to(torch.bfloat16)


def _ref_post_pre(
    x: torch.Tensor,
    res: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    nw: torch.Tensor,
    *,
    engram_kv: torch.Tensor | None = None,
    engram_q: torch.Tensor | None = None,
    engram_k: torch.Tensor | None = None,
    engram_mask: torch.Tensor | None = None,
    capture_aux: bool = False,
    norm_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    x_bf = x.to(torch.bfloat16).float()
    r_f = res.float()
    res_next = (
        torch.einsum("tij,tih->tjh", res_mix.float(), r_f) + post_mix.float().unsqueeze(-1) * x_bf.unsqueeze(1)
    ).to(torch.bfloat16)
    aux = res_next.float().mean(dim=1).to(torch.bfloat16) if capture_aux else None
    if engram_kv is not None:
        assert engram_q is not None and engram_k is not None
        res_next = _ref_engram(res_next, engram_kv, engram_q, engram_k, engram_mask)
    if pre_mix is not None:
        x_col = torch.einsum("tj,tjh->th", pre_mix.float(), res_next.float()).to(torch.bfloat16)
    else:
        x_col = res_next[:, 0, :]
    normed = _ref_rmsnorm(x_col, nw)
    if norm_only:
        return res_next, post_mix, res_mix, normed, pre_mix if pre_mix is not None else post_mix, aux
    n_post, n_res, n_pre = _ref_sinkhorn_and_mixes(res_next.view(x.shape[0], HC_DIM), hc_fn, hc_scale, hc_base)
    return res_next, n_post, n_res, normed, n_pre, aux


def _ref_final_collapse(
    x: torch.Tensor,
    res: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
) -> torch.Tensor:
    x_bf = x.to(torch.bfloat16).float()
    res_next = (
        torch.einsum("tij,tih->tjh", res_mix.float(), res.float()) + post_mix.float().unsqueeze(-1) * x_bf.unsqueeze(1)
    ).to(torch.bfloat16)
    if pre_mix is not None:
        return torch.einsum("tj,tjh->th", pre_mix.float(), res_next.float()).to(torch.bfloat16)
    return res_next.float().mean(dim=1).to(torch.bfloat16)


def _make_inputs(
    t: int,
    device: torch.device,
    seed: int = 123,
    *,
    x_dtype: torch.dtype = torch.bfloat16,
    nw_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g) * 0.25).to(x_dtype).contiguous()
    res = (
        (torch.randn((t, HC_MULT, H), dtype=torch.float32, device=device, generator=g) * 0.25)
        .to(torch.bfloat16)
        .contiguous()
    )
    post_mix = torch.softmax(
        torch.randn((t, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()
    res_mix = torch.softmax(
        torch.randn((t, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()
    pre_mix = torch.softmax(
        torch.randn((t, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1
    ).contiguous()
    hc_fn = (torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=g) * 0.02).contiguous()
    hc_fn_bcast = (torch.randn((MIX_HC, H), dtype=torch.float32, device=device, generator=g) * 0.02).contiguous()
    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = (torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    nw = (1.0 + 0.05 * torch.randn((H,), dtype=torch.float32, device=device, generator=g)).to(nw_dtype).contiguous()
    return dict(
        x=x,
        res=res,
        post_mix=post_mix,
        res_mix=res_mix,
        pre_mix=pre_mix,
        hc_fn=hc_fn,
        hc_fn_bcast=hc_fn_bcast,
        hc_scale=hc_scale,
        hc_base=hc_base,
        nw=nw,
    )


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float, name: str) -> None:
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=atol,
        rtol=rtol,
        msg=lambda m: f"{name} mismatch: {m}",
    )


def _setup_comm(rank: int, world: int, max_rows: int) -> int:
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    handle = int(kops.mhc_comm_create(rank, world, max_rows, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(handle, kind)
            all_blobs: list[Any] = [None] * world
            dist.all_gather_object(all_blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(all_blobs)), dtype=torch.uint8)
            rc = int(kops.mhc_comm_import_blobs(handle, kind, packed))
            if rc == 0:
                break
            assert rc == 1
    dist.barrier()
    return handle


# =============================================================================
# 1. Local high-T numerical parity (post_pre, expand, final_collapse, mixes)
# =============================================================================


@pytest.mark.parametrize("t", [1, 5, 40, 64, 128, 137, 160, 320, 640, 641, 1280, 2560, 4096, 8192])
@pytest.mark.parametrize("use_bf16_split", [False, True])
def test_local_fused_post_pre_and_mixes_parity(t: int, use_bf16_split: bool) -> None:
    device = torch.device("cuda:0")
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    inp = _make_inputs(t, device, seed=1000 + t + (7 if use_bf16_split else 0))
    hc_fn_arg = KeelMhcWeights._pack_bf16_split(inp["hc_fn"]) if use_bf16_split else inp["hc_fn"]

    ref_res, ref_post, ref_rmix, ref_norm, ref_pre, ref_aux = _ref_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        inp["hc_fn"],
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        capture_aux=True,
    )

    out_res, out_post, out_rmix, out_norm, out_pre, out_aux = kops.mhc_fused_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        hc_fn_arg,
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        capture_aux=True,
        split_mixes=True,
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()

    _assert_close(out_res, ref_res, atol=2e-2, rtol=2e-2, name=f"res T={t}")
    _assert_close(out_norm, ref_norm, atol=3e-2, rtol=3e-2, name=f"norm T={t}")
    assert out_aux is not None and ref_aux is not None
    _assert_close(out_aux, ref_aux, atol=2e-2, rtol=2e-2, name=f"aux T={t}")
    _assert_close(out_post, ref_post, atol=1e-3, rtol=1e-3, name=f"post_mix T={t}")
    _assert_close(out_rmix, ref_rmix, atol=1e-3, rtol=1e-3, name=f"res_mix T={t}")
    _assert_close(out_pre, ref_pre, atol=1e-3, rtol=1e-3, name=f"pre_mix T={t}")

    # Inline (split_mixes=False) FP32 default parity check at representative high-T points
    if not use_bf16_split and t in (64, 128, 640, 1280, 2560):
        in_res, in_post, in_rmix, in_norm, in_pre, _ = kops.mhc_fused_post_pre(
            inp["x"],
            inp["res"],
            inp["post_mix"],
            inp["res_mix"],
            inp["pre_mix"],
            inp["hc_fn"],
            inp["hc_scale"],
            inp["hc_base"],
            inp["nw"],
            split_mixes=False,
        )
        torch.cuda.synchronize()
        assert torch.equal(in_res, out_res)
        if t > 64:
            assert torch.equal(in_norm, out_norm)
        else:
            _assert_close(in_norm, out_norm, atol=2e-2, rtol=2e-2, name=f"inline_norm T={t}")
        _assert_close(in_post, ref_post, atol=1e-3, rtol=1e-3, name=f"inline_post T={t}")
        _assert_close(in_rmix, ref_rmix, atol=1e-3, rtol=1e-3, name=f"inline_rmix T={t}")
        _assert_close(in_pre, ref_pre, atol=1e-3, rtol=1e-3, name=f"inline_pre T={t}")


@pytest.mark.parametrize("t", [64, 128, 640, 1280, 2560])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
def test_local_engram_aux_expand_final_collapse_parity(t: int, x_dtype: torch.dtype) -> None:
    device = torch.device("cuda:0")
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    inp = _make_inputs(t, device, seed=2000 + t, x_dtype=x_dtype, nw_dtype=torch.float32)

    g = torch.Generator(device=device).manual_seed(3000 + t)
    engram_kv = (torch.randn((t, ENGRAM_KV_DIM), dtype=torch.float32, device=device, generator=g) * 0.2).to(
        torch.bfloat16
    )
    engram_q = (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g)).to(
        torch.bfloat16
    )
    engram_k = (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g)).to(
        torch.bfloat16
    )
    engram_mask = (torch.arange(t, device=device) % 3 != 0).to(torch.uint8)

    ref_res, ref_post, ref_rmix, ref_norm, ref_pre, ref_aux = _ref_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        inp["hc_fn"],
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        engram_kv=engram_kv,
        engram_q=engram_q,
        engram_k=engram_k,
        engram_mask=engram_mask,
        capture_aux=True,
    )
    aux_buf = torch.empty((t, H), dtype=torch.bfloat16, device=device)
    out_res, out_post, out_rmix, out_norm, out_pre, out_aux = kops.mhc_fused_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        inp["hc_fn"],
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        engram_kv=engram_kv,
        engram_q_weight=engram_q,
        engram_k_weight=engram_k,
        engram_token_mask=engram_mask,
        capture_aux=True,
        aux_out=aux_buf,
        split_mixes=True,
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()
    _assert_close(out_res, ref_res, atol=3e-2, rtol=3e-2, name=f"engram_res T={t}")
    _assert_close(out_norm, ref_norm, atol=3e-2, rtol=3e-2, name=f"engram_norm T={t}")
    assert out_aux is not None and ref_aux is not None
    _assert_close(out_aux, ref_aux, atol=2e-2, rtol=2e-2, name=f"engram_aux T={t}")
    _assert_close(out_post, ref_post, atol=2e-3, rtol=2e-3, name=f"engram_post T={t}")
    _assert_close(out_rmix, ref_rmix, atol=2e-3, rtol=2e-3, name=f"engram_rmix T={t}")
    _assert_close(out_pre, ref_pre, atol=2e-3, rtol=2e-3, name=f"engram_pre T={t}")

    # Expand pre (640-thread row kernel + broadcast_fn=True/False)
    if x_dtype == torch.bfloat16:
        for bcast in (False, True):
            fn_w = inp["hc_fn_bcast"] if bcast else inp["hc_fn"]
            er, ep, erm, en, epr = kops.mhc_expand_pre(
                inp["x"], fn_w, inp["hc_scale"], inp["hc_base"], inp["nw"], split_mixes=True
            )
            ops.mhc_sync_mixes()
            torch.cuda.synchronize()
            ref_er = inp["x"].unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
            ref_en = _ref_rmsnorm(inp["x"], inp["nw"])
            ref_ep, ref_erm, ref_epr = _ref_sinkhorn_and_mixes(
                inp["x"] if bcast else ref_er.view(t, HC_DIM), fn_w, inp["hc_scale"], inp["hc_base"]
            )
            assert torch.equal(er, ref_er)
            _assert_close(en, ref_en, atol=2e-2, rtol=2e-2, name=f"exp_norm T={t}")
            _assert_close(ep, ref_ep, atol=1e-3, rtol=1e-3, name=f"exp_post T={t}")
            _assert_close(erm, ref_erm, atol=1e-3, rtol=1e-3, name=f"exp_rmix T={t}")
            _assert_close(epr, ref_epr, atol=1e-3, rtol=1e-3, name=f"exp_pre T={t}")

    # Final collapse
    fc, _ = kops.mhc_final_collapse(inp["x"], inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"])
    ref_fc = _ref_final_collapse(inp["x"], inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"])
    _assert_close(fc, ref_fc, atol=2e-2, rtol=2e-2, name=f"fc T={t}")


# =============================================================================
# 2. Live 4-GPU TP4 parity (junction, combine NaN-safe, engram, aux, final_collapse)
# =============================================================================


def _tp4_parity_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_comm(rank, world, max(ALL_T) + 16)
    try:
        for t in (*ALL_T, 641):
            # Shared replicated tensors across ranks (identical seed)
            inp = _make_inputs(t, device, seed=5000 + t)
            # Rank-specific partial x_partial
            g_r = torch.Generator(device=device).manual_seed(7000 + t * 17 + rank)
            x_part_bf16 = (
                (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.15)
                .to(torch.bfloat16)
                .contiguous()
            )
            # Compute ground-truth all-reduced sum across all 4 ranks
            x_parts_all = [torch.empty_like(x_part_bf16, device="cpu") for _ in range(world)]
            dist.all_gather_object(x_parts_all, x_part_bf16.cpu())
            x_sum = sum(p.to(device=device, dtype=torch.float32) for p in x_parts_all).to(torch.bfloat16)

            # 2a. mhc_junction_tp_step (FP32 hc_fn default + capture_aux + split_mixes=True)
            ref_res, ref_post, ref_rmix, ref_norm, ref_pre, ref_aux = _ref_post_pre(
                x_sum,
                inp["res"],
                inp["post_mix"],
                inp["res_mix"],
                inp["pre_mix"],
                inp["hc_fn"],
                inp["hc_scale"],
                inp["hc_base"],
                inp["nw"],
                capture_aux=True,
            )
            out_res, out_post, out_rmix, out_norm, out_pre, out_aux = kops.mhc_junction_tp_step(
                handle,
                x_part_bf16,
                inp["res"],
                inp["post_mix"],
                inp["res_mix"],
                inp["pre_mix"],
                inp["hc_fn"],
                inp["hc_scale"],
                inp["hc_base"],
                inp["nw"],
                capture_aux=True,
                comm_mode=0,
                split_mixes=True,
            )
            ops.mhc_sync_mixes()
            torch.cuda.synchronize()
            _assert_close(out_res, ref_res, atol=3e-2, rtol=3e-2, name=f"tp4_junc_res T={t} r={rank}")
            _assert_close(out_norm, ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_junc_norm T={t} r={rank}")
            assert out_aux is not None and ref_aux is not None
            _assert_close(out_aux, ref_aux, atol=3e-2, rtol=3e-2, name=f"tp4_junc_aux T={t} r={rank}")
            _assert_close(out_post, ref_post, atol=2e-3, rtol=2e-3, name=f"tp4_junc_post T={t} r={rank}")
            _assert_close(out_rmix, ref_rmix, atol=2e-3, rtol=2e-3, name=f"tp4_junc_rmix T={t} r={rank}")
            _assert_close(out_pre, ref_pre, atol=2e-3, rtol=2e-3, name=f"tp4_junc_pre T={t} r={rank}")

            # 2b. Check rank-0..3 bit-exact agreement on junction outputs (critical for TP4 determinism)
            r0_norm = out_norm.cpu() if rank == 0 else None
            r0_list = [r0_norm]
            dist.broadcast_object_list(r0_list, src=0)
            assert torch.equal(out_norm.cpu(), r0_list[0]), f"Rank {rank} diverged from rank 0 at T={t}"

            # 2c. FP32 x_partial + bf16_split hc_fn + Engram path at key sizes (including fused crossover)
            if t in (64, 128, 640, 1280, 2560):
                x_part_f32 = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.15).contiguous()
                f32_all = [torch.empty((t, H), dtype=torch.float32) for _ in range(world)]
                dist.all_gather_object(f32_all, x_part_f32.cpu())
                x_sum_f32 = sum(p.to(device) for p in f32_all).to(torch.bfloat16)
                hc_spl = KeelMhcWeights._pack_bf16_split(inp["hc_fn"])

                g_e = torch.Generator(device=device).manual_seed(9000 + t)
                ekv = (torch.randn((t, ENGRAM_KV_DIM), dtype=torch.float32, device=device, generator=g_e) * 0.2).to(
                    torch.bfloat16
                )
                eq = (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g_e)).to(
                    torch.bfloat16
                )
                ek = (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g_e)).to(
                    torch.bfloat16
                )
                emask = (torch.arange(t, device=device) % 2 == 0).to(torch.uint8)

                er_ref, ep_ref, erm_ref, en_ref, epr_ref, eaux_ref = _ref_post_pre(
                    x_sum_f32,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    engram_kv=ekv,
                    engram_q=eq,
                    engram_k=ek,
                    engram_mask=emask,
                    capture_aux=True,
                )
                er_o, ep_o, erm_o, en_o, epr_o, eaux_o = kops.mhc_junction_tp_step(
                    handle,
                    x_part_f32,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    hc_spl,
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    engram_kv=ekv,
                    engram_q_weight=eq,
                    engram_k_weight=ek,
                    engram_token_mask=emask,
                    capture_aux=True,
                    comm_mode=0,
                    split_mixes=True,
                )
                ops.mhc_sync_mixes()
                torch.cuda.synchronize()
                _assert_close(er_o, er_ref, atol=3e-2, rtol=3e-2, name=f"tp4_eng_res T={t}")
                _assert_close(en_o, en_ref, atol=4e-2, rtol=4e-2, name=f"tp4_eng_norm T={t}")
                assert eaux_o is not None and eaux_ref is not None
                _assert_close(eaux_o, eaux_ref, atol=3e-2, rtol=3e-2, name=f"tp4_eng_aux T={t}")
                _assert_close(ep_o, ep_ref, atol=2e-3, rtol=2e-3, name=f"tp4_eng_post T={t}")

            # 2d. mhc_junction_tp_step_combine + mhc_final_collapse_tp_step_combine (K=6 & K=3, NaN-safe negative IDs!)
            ks_to_test = (6, 3) if t in (1, 64, 128, 640, 1280, 2560) else (6,)
            for k_val in ks_to_test:
                g_c = torch.Generator(device=device).manual_seed(11000 + t * 31 + k_val * 7 + rank)
                slots = (torch.randn((t * k_val, H), dtype=torch.float32, device=device, generator=g_c) * 0.1).contiguous()
                topk_ids = torch.randint(0, 384, (t, k_val), dtype=torch.int32, device=device, generator=g_c)
                # Poison ~20% of slots with negative topk_ids AND NaN/Inf to verify NaN-safe masking!
                neg_mask = (torch.arange(t * k_val, device=device).view(t, k_val) % 5) == 0
                topk_ids = torch.where(neg_mask, torch.full_like(topk_ids, -1), topk_ids)
                slots_view = slots.view(t, k_val, H)
                slots_view[neg_mask] = float("nan")
                if t >= 2:
                    topk_ids[0, 0] = -1
                    slots_view[0, 0] = float("inf")
                sh_out = (
                    (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_c) * 0.1)
                    .to(torch.bfloat16)
                    .contiguous()
                )
                valid = (topk_ids >= 0).unsqueeze(-1)
                local_comb = torch.where(valid, slots_view, torch.zeros_like(slots_view)).sum(dim=1) + sh_out.float()
                comb_all = [torch.empty((t, H), dtype=torch.float32) for _ in range(world)]
                dist.all_gather_object(comb_all, local_comb.cpu())
                comb_sum = sum(p.to(device) for p in comb_all).to(torch.bfloat16)
                assert torch.isfinite(comb_sum).all()

                c_ref_res, c_ref_post, c_ref_rmix, c_ref_norm, c_ref_pre, _ = _ref_post_pre(
                    comb_sum,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                )
                c_res, c_post, c_rmix, c_norm, c_pre, _ = kops.mhc_junction_tp_step_combine(
                    handle,
                    slots,
                    topk_ids,
                    sh_out,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    comm_mode=0,
                    split_mixes=True,
                )
                ops.mhc_sync_mixes()
                torch.cuda.synchronize()
                assert torch.isfinite(c_res).all() and torch.isfinite(c_norm).all()
                _assert_close(c_res, c_ref_res, atol=3e-2, rtol=3e-2, name=f"tp4_comb_res T={t} K={k_val}")
                _assert_close(c_norm, c_ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_comb_norm T={t} K={k_val}")
                _assert_close(c_post, c_ref_post, atol=2e-3, rtol=2e-3, name=f"tp4_comb_post T={t} K={k_val}")
                _assert_close(c_rmix, c_ref_rmix, atol=2e-3, rtol=2e-3, name=f"tp4_comb_rmix T={t} K={k_val}")
                _assert_close(c_pre, c_ref_pre, atol=2e-3, rtol=2e-3, name=f"tp4_comb_pre T={t} K={k_val}")

                # Final collapse combine
                fcc_out, _ = kops.mhc_final_collapse_tp_step_combine(
                    handle, slots, topk_ids, sh_out, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"], comm_mode=0
                )
                fcc_ref = _ref_final_collapse(comb_sum, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"])
                torch.cuda.synchronize()
                assert torch.isfinite(fcc_out).all()
                _assert_close(fcc_out, fcc_ref, atol=3e-2, rtol=3e-2, name=f"tp4_fcc T={t} K={k_val}")

                # norm_only=True on mhc_junction_tp_step_combine (L19->L20 prefill cut boundary)
                if k_val == 6 and t in (64, 640, 2560):
                    no_res, no_p, no_r, no_norm, no_pre, _ = kops.mhc_junction_tp_step_combine(
                        handle,
                        slots,
                        topk_ids,
                        sh_out,
                        inp["res"],
                        inp["post_mix"],
                        inp["res_mix"],
                        inp["pre_mix"],
                        inp["hc_fn"],
                        inp["hc_scale"],
                        inp["hc_base"],
                        inp["nw"],
                        comm_mode=0,
                        split_mixes=True,
                        norm_only=True,
                    )
                    torch.cuda.synchronize()
                    assert no_res.numel() == 0 and no_p.numel() == 0 and no_r.numel() == 0 and no_pre.numel() == 0
                    _assert_close(no_norm, c_ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_comb_norm_only T={t}")

            # 2e. norm_only=True on mhc_junction_tp_step
            if t in (64, 640, 2560):
                no_res, no_p, no_r, no_norm, no_pre, _ = kops.mhc_junction_tp_step(
                    handle,
                    x_part_bf16,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    comm_mode=0,
                    split_mixes=True,
                    norm_only=True,
                )
                torch.cuda.synchronize()
                assert no_res.numel() == 0 and no_p.numel() == 0 and no_r.numel() == 0 and no_pre.numel() == 0
                _assert_close(no_norm, ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_junc_norm_only T={t}")

            # 2f. Final collapse (non-combine)
            fc_out, _ = kops.mhc_final_collapse_tp_step(
                handle, x_part_bf16, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"], comm_mode=0
            )
            fc_ref = _ref_final_collapse(x_sum, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"])
            torch.cuda.synchronize()
            _assert_close(fc_out, fc_ref, atol=3e-2, rtol=3e-2, name=f"tp4_fc T={t}")
            dist.barrier()
    finally:
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_live_parity_all_t() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for live TP4 test")
    mp.spawn(_tp4_parity_worker, args=(4, free_port()), nprocs=4, join=True)


# =============================================================================
# 3. 50-replay live 4-GPU TP4 CUDA Graph determinism across T=1..2560
# =============================================================================


def _tp4_cg_determinism_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_comm(rank, world, max(ALL_T))
    try:
        for t in ALL_T:
            inp = _make_inputs(t, device, seed=21000 + t)
            g_r = torch.Generator(device=device).manual_seed(23000 + t * 13 + rank)
            x_part = (
                (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.15)
                .to(torch.bfloat16)
                .contiguous()
            )
            k_val = 6
            slots = (torch.randn((t * k_val, H), dtype=torch.float32, device=device, generator=g_r) * 0.1).contiguous()
            topk_ids = torch.randint(0, 384, (t, k_val), dtype=torch.int32, device=device, generator=g_r)
            if t >= 1:
                topk_ids[0, 0] = -1
                slots.view(t, k_val, H)[0, 0] = float("nan")
            sh_out = (
                (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.1)
                .to(torch.bfloat16)
                .contiguous()
            )

            pp1 = MhcPingPongBuffers(t, device)
            b1 = pp1.next_slot(inp["res"])
            pp2 = MhcPingPongBuffers(t, device)
            b2 = pp2.next_slot(inp["res"])
            fc_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)
            fcc_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)

            def _step() -> None:
                kops.mhc_junction_tp_step(
                    handle,
                    x_part,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    comm_mode=0,
                    split_mixes=True,
                    residual_out=b1[0],
                    normed_out=b1[1],
                    post_mix_out=b1[2],
                    res_mix_out=b1[3],
                    next_pre_mix_out=b1[4],
                )
                kops.mhc_junction_tp_step_combine(
                    handle,
                    slots,
                    topk_ids,
                    sh_out,
                    b1[0],
                    b1[2],
                    b1[3],
                    b1[4],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    comm_mode=0,
                    split_mixes=True,
                    residual_out=b2[0],
                    normed_out=b2[1],
                    post_mix_out=b2[2],
                    res_mix_out=b2[3],
                    next_pre_mix_out=b2[4],
                )
                fc_tmp, _ = kops.mhc_final_collapse_tp_step(
                    handle, x_part, b2[0], b2[2], b2[3], b2[4], comm_mode=0
                )
                fc_out.copy_(fc_tmp)
                fcc_tmp, _ = kops.mhc_final_collapse_tp_step_combine(
                    handle, slots, topk_ids, sh_out, b2[0], b2[2], b2[3], b2[4], comm_mode=0
                )
                fcc_out.copy_(fcc_tmp)
                ops.mhc_sync_mixes()

            # Warmup outside capture
            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            dist.barrier()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _step()
            torch.cuda.synchronize()
            dist.barrier()

            # Capture reference snapshot on replay 0, then verify 50 replays are 100% bit-exact!
            graph.replay()
            torch.cuda.synchronize()
            ref_snaps = (
                b1[0].clone(),
                b1[1].clone(),
                b1[2].clone(),
                b1[3].clone(),
                b1[4].clone(),
                b2[0].clone(),
                b2[1].clone(),
                b2[2].clone(),
                b2[3].clone(),
                b2[4].clone(),
                fc_out.clone(),
                fcc_out.clone(),
            )
            for s in ref_snaps:
                assert torch.isfinite(s).all(), f"Non-finite output at T={t} rank={rank}"

            for replay_idx in range(50):
                graph.replay()
                torch.cuda.synchronize()
                cur_snaps = (b1[0], b1[1], b1[2], b1[3], b1[4], b2[0], b2[1], b2[2], b2[3], b2[4], fc_out, fcc_out)
                for idx, (cur, ref) in enumerate(zip(cur_snaps, ref_snaps)):
                    assert torch.equal(cur, ref), (
                        f"CG non-determinism at T={t} rank={rank} replay={replay_idx} tensor={idx}"
                    )

            # Verify rank 0..3 agree bit-exactly on final outputs
            check_pair = (b2[1].cpu(), fcc_out.cpu()) if rank == 0 else None
            bcast = [check_pair]
            dist.broadcast_object_list(bcast, src=0)
            assert torch.equal(b2[1].cpu(), bcast[0][0]), f"CG rank {rank} normed diverged from rank 0 at T={t}"
            assert torch.equal(fcc_out.cpu(), bcast[0][1]), f"CG rank {rank} fcc diverged from rank 0 at T={t}"
            dist.barrier()
    finally:
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_50_replay_cudagraph_determinism() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for live TP4 CUDA Graph determinism test")
    mp.spawn(_tp4_cg_determinism_worker, args=(4, free_port()), nprocs=4, join=True)
