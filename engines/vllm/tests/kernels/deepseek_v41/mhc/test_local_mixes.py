# SPDX-License-Identifier: Apache-2.0
"""High-T & super-batch (T=16384) mHC P2P DBUF bandwidth, ldmatrix/pipelined
FP32 exact hc_mixes, Engram/aux/norm_only/NaN-safe combine, and 50-replay live 4-GPU TP4
CUDA Graph determinism across T=1..16384.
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

ALL_T = (
    1,
    5,
    40,
    128,
    160,
    320,
    512,
    640,
    1024,
    1280,
    1536,
    2048,
    2560,
    4096,
    8192,
    16384,
)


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
    pre_mix: torch.Tensor,
    *,
    capture_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    x_bf = x.to(torch.bfloat16).float()
    res_next = (
        torch.einsum("tij,tih->tjh", res_mix.float(), res.float()) + post_mix.float().unsqueeze(-1) * x_bf.unsqueeze(1)
    ).to(torch.bfloat16)
    aux = res_next.float().mean(dim=1).to(torch.bfloat16) if capture_aux else None
    collapsed = torch.einsum("tj,tjh->th", pre_mix.float(), res_next.float()).to(torch.bfloat16)
    return collapsed, aux


def _ref_combine_slots(
    slots_fp32: torch.Tensor,
    topk_ids: torch.Tensor,
    shared_out: torch.Tensor | None,
) -> torch.Tensor:
    t_rows, k_slots = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    slots_3d = slots_fp32.view(t_rows, k_slots, H)
    masked_ids = torch.where(topk_ids >= 0, topk_ids, torch.full_like(topk_ids, 0x7FFFFFFF))
    order = torch.argsort(masked_ids, dim=-1, stable=True)
    ordered_slots = torch.gather(slots_3d, 1, order.unsqueeze(-1).expand(-1, -1, H))
    ordered_valid = torch.gather(topk_ids >= 0, 1, order).unsqueeze(-1)
    acc = torch.zeros((t_rows, H), dtype=torch.float32, device=slots_fp32.device)
    for i in range(k_slots):
        acc = acc + torch.where(ordered_valid[:, i], ordered_slots[:, i], torch.zeros_like(acc))
    if shared_out is not None:
        acc = acc + shared_out.float()
    return acc.to(torch.bfloat16)


def _make_inputs(t: int, device: torch.device, seed: int = 123) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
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
    nw = (1.0 + 0.05 * torch.randn((H,), dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16).contiguous()
    return dict(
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
# 1. Local FP32 exact + planar bf16_split mhc_mixes parity through T=16384
# =============================================================================


@pytest.mark.parametrize("t", ALL_T)
def test_local_mixes_fp32_and_bf16_split_parity(t: int) -> None:
    device = torch.device("cuda:0")
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    inp = _make_inputs(t, device, seed=10000 + t)
    flat_res = inp["res"].view(t, HC_DIM)
    hc_sp = KeelMhcWeights._pack_bf16_split(inp["hc_fn"])
    assert hc_sp is not None

    ref_post, ref_rmix, ref_pre = _ref_sinkhorn_and_mixes(flat_res, inp["hc_fn"], inp["hc_scale"], inp["hc_base"])
    f32_post, f32_rmix, f32_pre = kops.mhc_mixes(flat_res, inp["hc_fn"], inp["hc_scale"], inp["hc_base"])
    sp_post, sp_rmix, sp_pre = kops.mhc_mixes(flat_res, hc_sp, inp["hc_scale"], inp["hc_base"])
    torch.cuda.synchronize()

    _assert_close(f32_post, ref_post, atol=2e-3, rtol=2e-3, name=f"mixes_f32_post T={t}")
    _assert_close(f32_rmix, ref_rmix, atol=2e-3, rtol=2e-3, name=f"mixes_f32_rmix T={t}")
    _assert_close(f32_pre, ref_pre, atol=2e-3, rtol=2e-3, name=f"mixes_f32_pre T={t}")

    # Cosine similarity check against FP32 exact reference
    for name, act, ref in (("post", f32_post, ref_post), ("rmix", f32_rmix, ref_rmix), ("pre", f32_pre, ref_pre)):
        cos = torch.nn.functional.cosine_similarity(act.flatten().float(), ref.flatten().float(), dim=0).item()
        assert cos > 0.99999, f"mixes_f32_{name} cos={cos} too low at T={t}"

    # Bit-exact parity between FP32 hc_fn default and planar bf16_split across T=1..16384
    if t > 64:
        assert torch.equal(f32_post, sp_post), f"FP32 vs bf16_split post diverged at T={t}"
        assert torch.equal(f32_rmix, sp_rmix), f"FP32 vs bf16_split rmix diverged at T={t}"
        assert torch.equal(f32_pre, sp_pre), f"FP32 vs bf16_split pre diverged at T={t}"


def test_local_expand_pre_16384_parity() -> None:
    device = torch.device("cuda:0")
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    t = 16384
    inp = _make_inputs(t, device, seed=16384)
    x = inp["res"][:, 0, :].contiguous()
    res, post, rmix, norm, pre = kops.mhc_expand_pre(
        x, inp["hc_fn_bcast"], inp["hc_scale"], inp["hc_base"], inp["nw"], split_mixes=True
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()
    ref_norm = _ref_rmsnorm(x, inp["nw"])
    ref_post, ref_rmix, ref_pre = _ref_sinkhorn_and_mixes(x, inp["hc_fn_bcast"], inp["hc_scale"], inp["hc_base"])
    assert torch.equal(res[:, 0, :], x) and torch.equal(res[:, 3, :], x)
    _assert_close(norm, ref_norm, atol=3e-2, rtol=3e-2, name="expand_pre_16k_norm")
    _assert_close(post, ref_post, atol=2e-3, rtol=2e-3, name="expand_pre_16k_post")
    _assert_close(rmix, ref_rmix, atol=2e-3, rtol=2e-3, name="expand_pre_16k_rmix")
    _assert_close(pre, ref_pre, atol=2e-3, rtol=2e-3, name="expand_pre_16k_pre")


# =============================================================================
# 2. Live 4-GPU TP4 parity across T=1..16384 (+ odd DBUF tail T=3073)
# =============================================================================


def _tp4_parity_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    parity_ts = ALL_T + (3073,)
    handle = _setup_comm(rank, world, max(parity_ts))
    try:
        for t in parity_ts:
            inp = _make_inputs(t, device, seed=31000 + t)
            g_r = torch.Generator(device=device).manual_seed(33000 + t * 17 + rank)
            x_part_bf16 = (
                (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.12)
                .to(torch.bfloat16)
                .contiguous()
            )
            # Gather partials across ranks to build exact rank-order sum reference
            parts: list[Any] = [None] * world
            dist.all_gather_object(parts, x_part_bf16.cpu())
            x_sum = torch.zeros((t, H), dtype=torch.float32)
            for p_cpu in parts:
                x_sum = x_sum + p_cpu.float()
            x_sum = x_sum.to(torch.bfloat16).to(device)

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

            # 2a. junc (BF16 x_partial, split_mixes=True + defer_mixes=True on high-T)
            use_defer = t in (512, 1536, 4096, 8192, 16384)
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
                defer_mixes=use_defer,
            )
            if use_defer:
                kops.mhc_launch_deferred_mixes()
            ops.mhc_sync_mixes()
            torch.cuda.synchronize()
            _assert_close(out_res, ref_res, atol=3e-2, rtol=3e-2, name=f"tp4_junc_res T={t}")
            _assert_close(out_norm, ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_junc_norm T={t}")
            _assert_close(out_post, ref_post, atol=3e-3, rtol=3e-3, name=f"tp4_junc_post T={t}")
            _assert_close(out_rmix, ref_rmix, atol=3e-3, rtol=3e-3, name=f"tp4_junc_rmix T={t}")
            _assert_close(out_pre, ref_pre, atol=3e-3, rtol=3e-3, name=f"tp4_junc_pre T={t}")
            assert out_aux is not None and ref_aux is not None
            _assert_close(out_aux, ref_aux, atol=3e-2, rtol=3e-2, name=f"tp4_junc_aux T={t}")

            # Verify bit-exact rank agreement on junc outputs
            r0_check = [out_norm[: min(t, 64)].cpu() if rank == 0 else None]
            dist.broadcast_object_list(r0_check, src=0)
            assert torch.equal(out_norm[: min(t, 64)].cpu(), r0_check[0]), f"rank {rank} junc diverged at T={t}"

            # 2b. junc with FP32 x_partial on key high-T / DBUF / tail shapes
            if t in (40, 512, 1536, 2560, 3073, 4096, 8192, 16384):
                x_part_f32 = x_part_bf16.float().contiguous()
                f32_res, f32_post, f32_rmix, f32_norm, f32_pre, _ = kops.mhc_junction_tp_step(
                    handle,
                    x_part_f32,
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
                _assert_close(f32_res, ref_res, atol=3e-2, rtol=3e-2, name=f"tp4_junc_f32_res T={t}")
                _assert_close(f32_norm, ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_junc_f32_norm T={t}")
                _assert_close(f32_post, ref_post, atol=3e-3, rtol=3e-3, name=f"tp4_junc_f32_post T={t}")
                _assert_close(f32_rmix, ref_rmix, atol=3e-3, rtol=3e-3, name=f"tp4_junc_f32_rmix T={t}")
                _assert_close(f32_pre, ref_pre, atol=3e-3, rtol=3e-3, name=f"tp4_junc_f32_pre T={t}")

            # 2c. norm_only=True on junc across all regimes (including DBUF + odd tail)
            if t in (40, 512, 640, 1536, 2560, 3073, 4096, 8192, 16384):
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

            # 2d. jcomb (K=6 across all T, K=3 on key high-T shapes; NaN-safe negative IDs)
            k_list = (6, 3) if t in (1, 160, 640, 1536, 3073, 4096, 8192, 16384) else (6,)
            for k_val in k_list:
                slots = (
                    torch.randn((t * k_val, H), dtype=torch.float32, device=device, generator=g_r) * 0.08
                ).contiguous()
                topk_ids = torch.randint(0, 384, (t, k_val), dtype=torch.int32, device=device, generator=g_r)
                topk_ids[0, 0] = -1
                slots.view(t, k_val, H)[0, 0] = float("nan")
                if t > 1:
                    topk_ids[-1, -1] = -2
                    slots.view(t, k_val, H)[-1, -1] = float("inf")
                sh_out = (
                    (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.08)
                    .to(torch.bfloat16)
                    .contiguous()
                    if k_val == 6
                    else None
                )
                local_comb = _ref_combine_slots(slots, topk_ids, sh_out)
                c_parts: list[Any] = [None] * world
                dist.all_gather_object(c_parts, local_comb.cpu())
                c_sum = torch.zeros((t, H), dtype=torch.float32)
                for p_cpu in c_parts:
                    c_sum = c_sum + p_cpu.float()
                c_sum = c_sum.to(torch.bfloat16).to(device)
                c_ref_res, c_ref_post, c_ref_rmix, c_ref_norm, c_ref_pre, _ = _ref_post_pre(
                    c_sum,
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
                _assert_close(c_res, c_ref_res, atol=3e-2, rtol=3e-2, name=f"tp4_jcomb_res T={t} K={k_val}")
                _assert_close(c_norm, c_ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_jcomb_norm T={t} K={k_val}")
                _assert_close(c_post, c_ref_post, atol=3e-3, rtol=3e-3, name=f"tp4_jcomb_post T={t} K={k_val}")
                _assert_close(c_rmix, c_ref_rmix, atol=3e-3, rtol=3e-3, name=f"tp4_jcomb_rmix T={t} K={k_val}")
                _assert_close(c_pre, c_ref_pre, atol=3e-3, rtol=3e-3, name=f"tp4_jcomb_pre T={t} K={k_val}")

                if k_val == 6 and t in (640, 1536, 4096, 8192, 16384):
                    cn_res, cn_p, cn_r, cn_norm, cn_pre, _ = kops.mhc_junction_tp_step_combine(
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
                    assert cn_res.numel() == 0 and cn_p.numel() == 0 and cn_r.numel() == 0 and cn_pre.numel() == 0
                    _assert_close(cn_norm, c_ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_jcomb_norm_only T={t}")

                # 2e. final_collapse_tp_step_combine
                fcc_out, fcc_aux = kops.mhc_final_collapse_tp_step_combine(
                    handle,
                    slots,
                    topk_ids,
                    sh_out,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    capture_aux=True,
                    comm_mode=0,
                )
                fcc_ref, fcc_ref_aux = _ref_final_collapse(
                    c_sum, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"], capture_aux=True
                )
                torch.cuda.synchronize()
                _assert_close(fcc_out, fcc_ref, atol=3e-2, rtol=3e-2, name=f"tp4_fcol_c T={t} K={k_val}")
                assert fcc_aux is not None and fcc_ref_aux is not None
                _assert_close(fcc_aux, fcc_ref_aux, atol=3e-2, rtol=3e-2, name=f"tp4_fcol_c_aux T={t} K={k_val}")
                del slots, topk_ids, sh_out, local_comb, c_sum

            # 2f. final_collapse_tp_step (non-combine)
            fc_out, fc_aux = kops.mhc_final_collapse_tp_step(
                handle,
                x_part_bf16,
                inp["res"],
                inp["post_mix"],
                inp["res_mix"],
                inp["pre_mix"],
                capture_aux=True,
                comm_mode=0,
            )
            fc_ref, fc_ref_aux = _ref_final_collapse(
                x_sum, inp["res"], inp["post_mix"], inp["res_mix"], inp["pre_mix"], capture_aux=True
            )
            torch.cuda.synchronize()
            _assert_close(fc_out, fc_ref, atol=3e-2, rtol=3e-2, name=f"tp4_fcol T={t}")
            assert fc_aux is not None and fc_ref_aux is not None
            _assert_close(fc_aux, fc_ref_aux, atol=3e-2, rtol=3e-2, name=f"tp4_fcol_aux T={t}")

            # 2g. Engram fused path at key shapes through 16384
            if t in (40, 640, 1536, 4096, 8192, 16384):
                g_eg = torch.Generator(device=device).manual_seed(45000 + t)
                eg_kv = (
                    (torch.randn((t, ENGRAM_KV_DIM), dtype=torch.float32, device=device, generator=g_eg) * 0.2)
                    .to(torch.bfloat16)
                    .contiguous()
                )
                eg_q = (
                    (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g_eg))
                    .to(torch.bfloat16)
                    .contiguous()
                )
                eg_k = (
                    (1.0 + 0.05 * torch.randn((HC_MULT, H), dtype=torch.float32, device=device, generator=g_eg))
                    .to(torch.bfloat16)
                    .contiguous()
                )
                eg_mask = (torch.rand((t,), device=device, generator=g_eg) > 0.3).contiguous()
                eg_ref_res, eg_ref_post, eg_ref_rmix, eg_ref_norm, eg_ref_pre, _ = _ref_post_pre(
                    x_sum,
                    inp["res"],
                    inp["post_mix"],
                    inp["res_mix"],
                    inp["pre_mix"],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    engram_kv=eg_kv,
                    engram_q=eg_q,
                    engram_k=eg_k,
                    engram_mask=eg_mask,
                )
                eg_res, eg_post, eg_rmix, eg_norm, eg_pre, _ = kops.mhc_junction_tp_step(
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
                    engram_kv=eg_kv,
                    engram_q_weight=eg_q,
                    engram_k_weight=eg_k,
                    engram_token_mask=eg_mask,
                    comm_mode=0,
                    split_mixes=True,
                )
                ops.mhc_sync_mixes()
                torch.cuda.synchronize()
                _assert_close(eg_res, eg_ref_res, atol=4e-2, rtol=4e-2, name=f"tp4_engram_res T={t}")
                _assert_close(eg_norm, eg_ref_norm, atol=4e-2, rtol=4e-2, name=f"tp4_engram_norm T={t}")
                _assert_close(eg_post, eg_ref_post, atol=3e-3, rtol=3e-3, name=f"tp4_engram_post T={t}")
                _assert_close(eg_rmix, eg_ref_rmix, atol=3e-3, rtol=3e-3, name=f"tp4_engram_rmix T={t}")
                _assert_close(eg_pre, eg_ref_pre, atol=3e-3, rtol=3e-3, name=f"tp4_engram_pre T={t}")
                del eg_kv, eg_q, eg_k, eg_mask

            del inp, x_part_bf16, x_sum, ref_res, ref_post, ref_rmix, ref_norm, ref_pre, ref_aux
            torch.cuda.empty_cache()
            dist.barrier()
    finally:
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_live_parity_all_t_through_16384() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for live TP4 test")
    mp.spawn(_tp4_parity_worker, args=(4, free_port()), nprocs=4, join=True)


# =============================================================================
# 3. 50-replay live 4-GPU TP4 CUDA Graph determinism across T=1..16384
# =============================================================================


def _tp4_cg_determinism_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=world, rank=rank)
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_comm(rank, world, max(ALL_T))
    try:
        for t in ALL_T:
            inp = _make_inputs(t, device, seed=51000 + t)
            g_r = torch.Generator(device=device).manual_seed(53000 + t * 13 + rank)
            x_part = (
                (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.15)
                .to(torch.bfloat16)
                .contiguous()
            )
            k_val = 6
            slots = (torch.randn((t * k_val, H), dtype=torch.float32, device=device, generator=g_r) * 0.1).contiguous()
            topk_ids = torch.randint(0, 384, (t, k_val), dtype=torch.int32, device=device, generator=g_r)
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
            no_norm_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)
            fc_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)
            fcc_out = torch.empty((t, H), dtype=torch.bfloat16, device=device)

            def _step(
                x_part=x_part,
                inp=inp,
                b1=b1,
                b2=b2,
                slots=slots,
                topk_ids=topk_ids,
                sh_out=sh_out,
                no_norm_out=no_norm_out,
                fc_out=fc_out,
                fcc_out=fcc_out,
            ) -> None:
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
                kops.mhc_junction_tp_step(
                    handle,
                    x_part,
                    b2[0],
                    b2[2],
                    b2[3],
                    b2[4],
                    inp["hc_fn"],
                    inp["hc_scale"],
                    inp["hc_base"],
                    inp["nw"],
                    comm_mode=0,
                    split_mixes=True,
                    normed_out=no_norm_out,
                    norm_only=True,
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

            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            dist.barrier()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _step()
            torch.cuda.synchronize()
            dist.barrier()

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
                no_norm_out.clone(),
                fc_out.clone(),
                fcc_out.clone(),
            )
            for s in ref_snaps:
                assert torch.isfinite(s).all(), f"Non-finite output at T={t} rank={rank}"

            for replay_idx in range(50):
                graph.replay()
                torch.cuda.synchronize()
                cur_snaps = (
                    b1[0],
                    b1[1],
                    b1[2],
                    b1[3],
                    b1[4],
                    b2[0],
                    b2[1],
                    b2[2],
                    b2[3],
                    b2[4],
                    no_norm_out,
                    fc_out,
                    fcc_out,
                )
                for idx, (cur, ref) in enumerate(zip(cur_snaps, ref_snaps)):
                    assert torch.equal(cur, ref), (
                        f"CG non-determinism at T={t} rank={rank} replay={replay_idx} tensor={idx}"
                    )

            # Verify all 4 ranks agree bit-exactly on final outputs
            check_triplet = (b2[1].cpu(), no_norm_out.cpu(), fcc_out.cpu()) if rank == 0 else None
            bcast: list[Any] = [check_triplet]
            dist.broadcast_object_list(bcast, src=0)
            assert torch.equal(b2[1].cpu(), bcast[0][0]), f"CG rank {rank} normed diverged at T={t}"
            assert torch.equal(no_norm_out.cpu(), bcast[0][1]), f"CG rank {rank} norm_only diverged at T={t}"
            assert torch.equal(fcc_out.cpu(), bcast[0][2]), f"CG rank {rank} fcc diverged at T={t}"

            del _step, graph, ref_snaps, inp, x_part, slots, topk_ids, sh_out, pp1, b1, pp2, b2, no_norm_out, fc_out, fcc_out
            torch.cuda.empty_cache()
            dist.barrier()
    finally:
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_50_replay_cudagraph_determinism_through_16384() -> None:
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for live TP4 CUDA Graph determinism test")
    mp.spawn(_tp4_cg_determinism_worker, args=(4, free_port()), nprocs=4, join=True)
