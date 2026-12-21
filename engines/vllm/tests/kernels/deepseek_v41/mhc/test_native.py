# SPDX-License-Identifier: Apache-2.0
"""SM90a native tests for mHC junction, fused Engram gate, and TP4 CUDA IPC."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.native import native_library
from vllm.keel.models.deepseek_v41 import ops

HIDDEN_SIZE = 5120
HC_MULT = 4
MIX_HC = (2 + HC_MULT) * HC_MULT  # 24
HC_DIM = HC_MULT * HIDDEN_SIZE  # 20480
ENGRAM_KV_DIM = (HC_MULT + 1) * HIDDEN_SIZE  # 25600

_LIB_LOADED = False


def _ensure_loaded() -> Any:
    global _LIB_LOADED
    if not _LIB_LOADED:
        lib = native_library()
        if lib is None:
            pytest.skip("keel_deepseek_v41 _C.so not found (set KEEL_DEEPSEEK_V41_TEST_LIB)")
        torch.ops.load_library(str(lib))
        _LIB_LOADED = True
    return torch.ops.keel_deepseek_v41


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="Requires SM90 (Hopper) CUDA device",
    ),
]


# ---------------------------------------------------------------------------
# Pure-PyTorch mathematical references matching mhc.py and engram.py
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
    mixes = torch.matmul(xf, hc_fn.float().t()) * r  # [T, 24]

    next_pre = torch.sigmoid(mixes[:, :4] * hc_scale[0] + hc_base[:4]) + hc_eps
    next_post = hc_post_alpha * torch.sigmoid(
        mixes[:, 4:8] * hc_scale[1] + hc_base[4:8]
    )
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
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    residual = x.unsqueeze(1).expand(-1, HC_MULT, -1).contiguous()
    if hc_fn.shape[1] == HIDDEN_SIZE:
        post_mix, res_mix, next_pre = _ref_sinkhorn_and_mixes(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            rms_norm_eps=rms_norm_eps,
            hc_eps=hc_eps,
            hc_post_alpha=hc_post_alpha,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
        )
    else:
        post_mix, res_mix, next_pre = _ref_sinkhorn_and_mixes(
            residual.view(x.shape[0], HC_DIM),
            hc_fn,
            hc_scale,
            hc_base,
            rms_norm_eps=rms_norm_eps,
            hc_eps=hc_eps,
            hc_post_alpha=hc_post_alpha,
            hc_sinkhorn_iters=hc_sinkhorn_iters,
        )
    normed = _ref_rmsnorm(x, norm_weight, norm_eps)
    return residual, post_mix, res_mix, normed, next_pre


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
    keys = kv[:, :HC_DIM].view(-1, HC_MULT, HIDDEN_SIZE).float()
    val = kv[:, HC_DIM:].unsqueeze(1).float()
    h_rms = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps)
    k_rms = torch.rsqrt(keys.square().mean(dim=-1, keepdim=True) + eps)
    dot = (
        (h * q_weight.float() * k_weight.float() * keys).sum(dim=-1, keepdim=True)
        * h_rms
        * k_rms
        * (HIDDEN_SIZE**-0.5)
    )
    gate_in = torch.sqrt(torch.clamp(dot.abs(), min=clamp_value))
    gate_in = torch.where(dot < 0.0, -gate_in, gate_in)
    gate = torch.sigmoid(gate_in)
    if token_mask is not None:
        gate = torch.where(
            token_mask.bool().view(-1, 1, 1), gate, torch.zeros_like(gate)
        )
    return (h + gate * val).to(torch.bfloat16)


def _ref_fused_post_pre(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor | None,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    engram_kv: torch.Tensor | None = None,
    engram_q_weight: torch.Tensor | None = None,
    engram_k_weight: torch.Tensor | None = None,
    engram_token_mask: torch.Tensor | None = None,
    capture_aux: bool = False,
    rms_norm_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    hc_post_alpha: float = 2.0,
    hc_sinkhorn_iters: int = 20,
    norm_eps: float = 1e-20,
    engram_clamp: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    y = x.to(torch.bfloat16).float()
    r_f = residual.float()
    pm = post_mix.view(-1, HC_MULT).float()
    # comb[j, k] mixes input stream j into output stream k.
    post_res = torch.einsum("tjk,tjh->tkh", res_mix.float(), r_f) + pm.unsqueeze(
        -1
    ) * y.unsqueeze(1)
    post_res_bf16 = post_res.to(torch.bfloat16)
    aux = post_res_bf16.float().mean(dim=1).to(torch.bfloat16) if capture_aux else None

    if engram_kv is not None:
        assert engram_q_weight is not None and engram_k_weight is not None
        next_res_bf16 = _ref_engram(
            post_res_bf16,
            engram_kv,
            engram_q_weight,
            engram_k_weight,
            engram_token_mask,
            eps=rms_norm_eps,
            clamp_value=engram_clamp,
        )
    else:
        next_res_bf16 = post_res_bf16

    if pre_mix is None:
        collapsed = next_res_bf16[:, 0, :]
    else:
        collapsed = (
            (pre_mix.float().unsqueeze(-1) * next_res_bf16.float())
            .sum(dim=1)
            .to(torch.bfloat16)
        )
    normed = _ref_rmsnorm(collapsed, norm_weight, norm_eps)
    next_post, next_res, next_pre = _ref_sinkhorn_and_mixes(
        next_res_bf16.view(x.shape[0], HC_DIM),
        hc_fn,
        hc_scale,
        hc_base,
        rms_norm_eps=rms_norm_eps,
        hc_eps=hc_eps,
        hc_post_alpha=hc_post_alpha,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
    )
    return next_res_bf16, next_post, next_res, normed, next_pre, aux


def _ref_final_collapse(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    *,
    capture_aux: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    y = x.to(torch.bfloat16).float()
    pm = post_mix.view(-1, HC_MULT).float()
    post_res = (
        torch.einsum("tjk,tjh->tkh", res_mix.float(), residual.float())
        + pm.unsqueeze(-1) * y.unsqueeze(1)
    ).to(torch.bfloat16)
    aux = post_res.float().mean(dim=1).to(torch.bfloat16) if capture_aux else None
    collapsed = (
        (pre_mix.float().unsqueeze(-1) * post_res.float())
        .sum(dim=1)
        .to(torch.bfloat16)
    )
    return collapsed, aux


def _make_mhc_weights(device: torch.device, seed: int, weight_dtype: torch.dtype):
    gen = torch.Generator(device=device).manual_seed(seed)
    hc_fn = torch.randn((MIX_HC, HC_DIM), device=device, dtype=torch.float32, generator=gen) * 0.02
    hc_scale = torch.tensor([0.35, 0.45, 0.25], device=device, dtype=torch.float32)
    hc_base = torch.randn((MIX_HC,), device=device, dtype=torch.float32, generator=gen) * 0.2
    norm_weight = (
        torch.randn((HIDDEN_SIZE,), device=device, dtype=torch.float32, generator=gen) * 0.2
        + 1.0
    ).to(weight_dtype)
    return hc_fn, hc_scale, hc_base, norm_weight


def _make_mhc_state(rows: int, device: torch.device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    residual = torch.randn((rows, HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen).to(
        torch.bfloat16
    )
    post_mix = torch.rand((rows, HC_MULT), device=device, dtype=torch.float32, generator=gen) * 1.5 + 0.1
    raw_res = torch.rand((rows, HC_MULT, HC_MULT), device=device, dtype=torch.float32, generator=gen) + 0.1
    res_mix = raw_res / raw_res.sum(dim=-1, keepdim=True)
    pre_mix = torch.rand((rows, HC_MULT), device=device, dtype=torch.float32, generator=gen) + 0.1
    return residual, post_mix, res_mix, pre_mix


def _assert_close_outputs(got, ref, *, label: str = ""):
    res_g, post_g, rmix_g, norm_g, pre_g, aux_g = got
    res_r, post_r, rmix_r, norm_r, pre_r, aux_r = ref
    torch.testing.assert_close(res_g.float(), res_r.float(), rtol=1e-2, atol=2e-2, msg=f"{label} residual")
    torch.testing.assert_close(norm_g.float(), norm_r.float(), rtol=2e-2, atol=3e-2, msg=f"{label} normed")
    # 1-ULP BF16 rounding differences on intermediate post-mixed residual across 20480 dims
    # can perturb downstream mixes by ~2e-4; check within 1e-3 end-to-end.
    torch.testing.assert_close(post_g, post_r, rtol=1e-3, atol=1e-3, msg=f"{label} post_mix")
    torch.testing.assert_close(rmix_g, rmix_r, rtol=1e-3, atol=1e-3, msg=f"{label} res_mix")
    torch.testing.assert_close(pre_g, pre_r, rtol=1e-3, atol=1e-3, msg=f"{label} pre_mix")
    if aux_r is None:
        assert aux_g is None
    else:
        assert aux_g is not None
        torch.testing.assert_close(aux_g.float(), aux_r.float(), rtol=1e-2, atol=2e-2, msg=f"{label} aux")


# ---------------------------------------------------------------------------
# Single-GPU native operator tests
# ---------------------------------------------------------------------------


def test_mhc_ops_registered() -> None:
    ns = _ensure_loaded()
    for name in (
        "mhc_prepare",
        "mhc_expand_pre",
        "mhc_fused_post_pre",
        "mhc_final_collapse",
        "mhc_comm_create",
        "mhc_comm_export_blob",
        "mhc_comm_import_blobs",
        "mhc_comm_close",
        "mhc_junction_tp_step",
    ):
        assert hasattr(ns, name), f"missing torch.ops.keel_deepseek_v41.{name}"
    ns.mhc_prepare()


@pytest.mark.parametrize("rows", [0, 1, 5, 32, 256, 2048])
@pytest.mark.parametrize("use_broadcast_fn", [True, False])
@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_mhc_expand_pre(rows: int, use_broadcast_fn: bool, weight_dtype: torch.dtype) -> None:
    ns = _ensure_loaded()
    device = torch.device("cuda:0")
    hc_fn, hc_scale, hc_base, norm_weight = _make_mhc_weights(device, 101 + rows, weight_dtype)
    fn_arg = (
        hc_fn.view(MIX_HC, HC_MULT, HIDDEN_SIZE).sum(dim=1).contiguous()
        if use_broadcast_fn
        else hc_fn
    )
    gen = torch.Generator(device=device).manual_seed(202 + rows)
    x = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen).to(torch.bfloat16)

    got = ns.mhc_expand_pre(x, fn_arg, hc_scale, hc_base, norm_weight)
    if rows == 0:
        assert got[0].shape == (0, HC_MULT, HIDDEN_SIZE)
        assert got[3].shape == (0, HIDDEN_SIZE)
        return

    ref = _ref_expand_pre(x, fn_arg, hc_scale, hc_base, norm_weight)
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], ref[1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[2], ref[2], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(got[3].float(), ref[3].float(), rtol=2e-2, atol=3e-2)
    torch.testing.assert_close(got[4], ref[4], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("rows", [1, 5, 32, 256, 2048])
@pytest.mark.parametrize("use_engram", [False, True])
@pytest.mark.parametrize("capture_aux", [False, True])
def test_mhc_fused_post_pre_modes(rows: int, use_engram: bool, capture_aux: bool) -> None:
    ns = _ensure_loaded()
    device = torch.device("cuda:0")
    hc_fn, hc_scale, hc_base, norm_weight = _make_mhc_weights(device, 303 + rows, torch.bfloat16)
    residual, post_mix, res_mix, pre_mix = _make_mhc_state(rows, device, 404 + rows)
    gen = torch.Generator(device=device).manual_seed(505 + rows)
    x = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen).to(torch.bfloat16)

    engram_kv = engram_q = engram_k = engram_mask = None
    if use_engram:
        engram_kv = (
            torch.randn((rows, ENGRAM_KV_DIM), device=device, dtype=torch.float32, generator=gen) * 0.5
        ).to(torch.bfloat16)
        engram_q = (
            torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen) * 0.5 + 1.0
        ).to(torch.bfloat16)
        engram_k = (
            torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=gen) * 0.5 + 1.0
        ).to(torch.bfloat16)
        engram_mask = (torch.arange(rows, device=device) % 3) != 0

    got = ns.mhc_fused_post_pre(
        x,
        residual,
        post_mix,
        res_mix,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        engram_kv,
        engram_q,
        engram_k,
        engram_mask,
        capture_aux,
    )
    ref = _ref_fused_post_pre(
        x,
        residual,
        post_mix,
        res_mix,
        pre_mix,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
        engram_kv=engram_kv,
        engram_q_weight=engram_q,
        engram_k_weight=engram_k,
        engram_token_mask=engram_mask,
        capture_aux=capture_aux,
    )
    _assert_close_outputs(got, ref, label=f"T={rows} engram={use_engram} aux={capture_aux}")


def test_mhc_fused_post_pre_dtypes_and_optional_pre() -> None:
    ns = _ensure_loaded()
    device = torch.device("cuda:0")
    rows = 16
    hc_fn, hc_scale, hc_base, norm_weight = _make_mhc_weights(device, 606, torch.float32)
    residual, post_mix, res_mix, _ = _make_mhc_state(rows, device, 707)
    x_f32 = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.float32)

    got = ns.mhc_fused_post_pre(
        x_f32,
        residual,
        post_mix.unsqueeze(-1),  # [T, 4, 1] form
        res_mix,
        None,  # pre_mix=None selects stream 0
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    ref = _ref_fused_post_pre(
        x_f32,
        residual,
        post_mix,
        res_mix,
        None,
        hc_fn,
        hc_scale,
        hc_base,
        norm_weight,
    )
    _assert_close_outputs(got, ref, label="f32_x+f32_w+none_pre")


@pytest.mark.parametrize("rows", [0, 1, 32, 2048])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("capture_aux", [False, True])
def test_mhc_final_collapse(rows: int, x_dtype: torch.dtype, capture_aux: bool) -> None:
    ns = _ensure_loaded()
    device = torch.device("cuda:0")
    residual, post_mix, res_mix, pre_mix = _make_mhc_state(rows, device, 808 + rows)
    x = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.float32).to(x_dtype)

    collapsed, aux = ns.mhc_final_collapse(x, residual, post_mix, res_mix, pre_mix, capture_aux)
    if rows == 0:
        assert collapsed.shape == (0, HIDDEN_SIZE)
        assert (aux is None) == (not capture_aux)
        return

    ref_col, ref_aux = _ref_final_collapse(x, residual, post_mix, res_mix, pre_mix, capture_aux=capture_aux)
    torch.testing.assert_close(collapsed.float(), ref_col.float(), rtol=1e-2, atol=2e-2)
    if capture_aux:
        assert aux is not None and ref_aux is not None
        torch.testing.assert_close(aux.float(), ref_aux.float(), rtol=1e-2, atol=2e-2)
    else:
        assert aux is None


def test_local_cuda_graph_bit_exact() -> None:
    ns = _ensure_loaded()
    device = torch.device("cuda:0")
    ns.mhc_prepare()

    rows = 32
    hc_fn, hc_scale, hc_base, norm_weight = _make_mhc_weights(device, 909, torch.bfloat16)
    residual, post_mix, res_mix, pre_mix = _make_mhc_state(rows, device, 910)
    x_buf = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
    engram_kv = torch.randn((rows, ENGRAM_KV_DIM), device=device, dtype=torch.bfloat16) * 0.5
    engram_q = torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    engram_k = torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    engram_mask = (torch.arange(rows, device=device) % 2) == 0

    # Warmup outside capture.
    _ = ns.mhc_fused_post_pre(
        x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
        engram_kv, engram_q, engram_k, engram_mask, True,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out = ns.mhc_fused_post_pre(
            x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
            engram_kv, engram_q, engram_k, engram_mask, True,
        )

    for step in range(3):
        new_x = torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
        x_buf.copy_(new_x)
        graph.replay()
        eager_out = ns.mhc_fused_post_pre(
            x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
            engram_kv, engram_q, engram_k, engram_mask, True,
        )
        torch.cuda.synchronize(device)
        for gt, et in zip(g_out, eager_out):
            assert torch.equal(gt, et), f"CUDA Graph replay mismatch at step {step}"


# ---------------------------------------------------------------------------
# 4-Process real TP4 CUDA IPC worker & tests
# ---------------------------------------------------------------------------


def _exchange_blobs_ipc(rank: int, tp: int, handle: int, kind: int, ns: Any, queues: list, barrier: Any) -> None:
    while True:
        blob = ns.mhc_comm_export_blob(handle, kind)
        for q in queues:
            q.put((rank, blob.numpy().tobytes()))
        barrier.wait()
        gathered = [None] * tp
        for _ in range(tp):
            r, data = queues[rank].get()
            gathered[r] = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        blobs_2d = torch.stack(gathered, dim=0).contiguous()
        rc = int(ns.mhc_comm_import_blobs(handle, kind, blobs_2d))
        barrier.wait()
        if rc == 0:
            return
        if rc != 1:
            raise RuntimeError(f"rank {rank} kind={kind} import_blobs failed with rc={rc}")


def _tp4_worker(rank: int, tp: int, lib_path: str, queues: list, result_q: Any, barrier: Any) -> None:
    try:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        torch.ops.load_library(lib_path)
        ns = torch.ops.keel_deepseek_v41

        max_rows = 512
        handle = int(ns.mhc_comm_create(rank, tp, max_rows, True, True))
        _exchange_blobs_ipc(rank, tp, handle, 0, ns, queues, barrier)  # Oneshot
        _exchange_blobs_ipc(rank, tp, handle, 1, ns, queues, barrier)  # Exchange
        barrier.wait()

        # Test cases covering Oneshot (T<=32) and Exchange (T>32), BF16 & FP32,
        # Engram ON/OFF, aux ON/OFF, and explicit Exchange protocols.
        cases = [
            # (rows, x_dtype, comm_mode, use_engram, capture_aux, label)
            (1, torch.bfloat16, 0, False, False, "oneshot_auto_T1_bf16"),
            (5, torch.float32, 0, True, True, "oneshot_auto_T5_f32_engram_aux"),
            (16, torch.bfloat16, 1, False, True, "oneshot_explicit_T16_bf16_aux"),
            (32, torch.float32, 0, True, False, "oneshot_auto_T32_f32_engram"),
            (64, torch.bfloat16, 0, False, False, "exchange_auto_2step_T64_bf16"),
            (256, torch.float32, 2, True, True, "exchange_2step_T256_f32_engram_aux"),
            (512, torch.bfloat16, 0, False, True, "exchange_auto_2step_T512_bf16_aux"),
            (64, torch.bfloat16, 3, False, False, "exchange_lamport_T64_bf16"),
            (64, torch.float32, 4, False, False, "exchange_pull_T64_f32"),
        ]

        hc_fn, hc_scale, hc_base, norm_weight = _make_mhc_weights(device, 1234, torch.bfloat16)

        rank_digests: dict[str, list[bytes]] = {}
        for idx, (rows, x_dtype, comm_mode, use_engram, capture_aux, label) in enumerate(cases):
            # Identical residual/state/weights across all ranks; distinct x_partial per rank.
            residual, post_mix, res_mix, pre_mix = _make_mhc_state(rows, device, 2000 + idx)

            # Build all 4 ranks' partials deterministically on every rank to compute local reference.
            partials = []
            for r in range(tp):
                g = torch.Generator(device=device).manual_seed(3000 + idx * 16 + r)
                p = (torch.randn((rows, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=g) * 0.25).to(
                    x_dtype
                )
                partials.append(p)
            x_partial = partials[rank]

            engram_kv = engram_q = engram_k = engram_mask = None
            if use_engram:
                ge = torch.Generator(device=device).manual_seed(4000 + idx)
                engram_kv = (
                    torch.randn((rows, ENGRAM_KV_DIM), device=device, dtype=torch.float32, generator=ge) * 0.5
                ).to(torch.bfloat16)
                engram_q = (
                    torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=ge) * 0.5 + 1.0
                ).to(torch.bfloat16)
                engram_k = (
                    torch.randn((HC_MULT, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=ge) * 0.5 + 1.0
                ).to(torch.bfloat16)
                engram_mask = (torch.arange(rows, device=device) % 4) != 0

            got = ns.mhc_junction_tp_step(
                handle,
                x_partial,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                engram_kv,
                engram_q,
                engram_k,
                engram_mask,
                capture_aux,
                1e-20,
                1e-6,
                2.0,
                20,
                1e-20,
                1e-6,
                comm_mode,
            )
            torch.cuda.synchronize(device)

            # Reference: rank-order FP32 sum -> single BF16 rounding -> local reference.
            summed = partials[0].float()
            for r in range(1, tp):
                summed = summed + partials[r].float()
            y_ref = summed.to(torch.bfloat16)
            ref = _ref_fused_post_pre(
                y_ref,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                engram_kv=engram_kv,
                engram_q_weight=engram_q,
                engram_k_weight=engram_k,
                engram_token_mask=engram_mask,
                capture_aux=capture_aux,
            )
            _assert_close_outputs(got, ref, label=f"rank{rank}:{label}")

            # Capture raw bytes of normed + next_post + next_res + next_pre to verify bit-identity across all 4 ranks.
            digests = []
            for t in got:
                if t is None:
                    digests.append(b"")
                else:
                    digests.append(t.detach().cpu().view(torch.uint8).numpy().tobytes())
            rank_digests[label] = digests
            barrier.wait()

        # CUDA Graph capture + multi-replay bit-exact test for BOTH Oneshot (T=16) and Exchange (T=64).
        for g_rows, g_mode, g_label in ((16, 0, "graph_oneshot_T16"), (64, 0, "graph_exchange_T64")):
            residual, post_mix, res_mix, pre_mix = _make_mhc_state(g_rows, device, 7000 + g_rows)
            x_buf = torch.zeros((g_rows, HIDDEN_SIZE), device=device, dtype=torch.bfloat16)

            # Warmup once outside capture.
            _ = ns.mhc_junction_tp_step(
                handle, x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
                None, None, None, None, False, 1e-20, 1e-6, 2.0, 20, 1e-20, 1e-6, g_mode,
            )
            torch.cuda.synchronize(device)
            barrier.wait()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = ns.mhc_junction_tp_step(
                    handle, x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
                    None, None, None, None, False, 1e-20, 1e-6, 2.0, 20, 1e-20, 1e-6, g_mode,
                )
            torch.cuda.synchronize(device)
            barrier.wait()

            for replay_i in range(5):
                # Populate distinct per-rank partial for this replay.
                g = torch.Generator(device=device).manual_seed(8000 + g_rows * 100 + replay_i * 16 + rank)
                x_new = (torch.randn((g_rows, HIDDEN_SIZE), device=device, dtype=torch.float32, generator=g) * 0.25).to(
                    torch.bfloat16
                )
                x_buf.copy_(x_new)
                graph.replay()
                # Run eager right after to check bit-exactness against graph replay.
                eager_out = ns.mhc_junction_tp_step(
                    handle, x_buf, residual, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, norm_weight,
                    None, None, None, None, False, 1e-20, 1e-6, 2.0, 20, 1e-20, 1e-6, g_mode,
                )
                torch.cuda.synchronize(device)
                for gt, et in zip(g_out, eager_out):
                    if gt is None:
                        assert et is None
                    else:
                        assert torch.equal(gt, et), f"rank {rank} {g_label} replay {replay_i} mismatch"
                if replay_i == 4:
                    rank_digests[g_label] = [
                        b"" if t is None else t.detach().cpu().view(torch.uint8).numpy().tobytes()
                        for t in g_out
                    ]
                barrier.wait()

        # Safe teardown protocol: sync streams -> close -> barrier.
        torch.cuda.synchronize(device)
        barrier.wait()
        ns.mhc_comm_close(handle)
        barrier.wait()

        result_q.put((rank, None, rank_digests))
    except BaseException:
        import traceback

        result_q.put((rank, traceback.format_exc(), None))


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs (CUDA_VISIBLE_DEVICES=0,1,2,3)")
def test_tp4_multiprocess_cuda_ipc_and_graph() -> None:
    lib = native_library()
    assert lib is not None
    tp = 4
    ctx = mp.get_context("spawn")
    queues = [ctx.Queue() for _ in range(tp)]
    result_q = ctx.Queue()
    barrier = ctx.Barrier(tp)

    procs = [
        ctx.Process(target=_tp4_worker, args=(r, tp, str(lib), queues, result_q, barrier))
        for r in range(tp)
    ]
    for p in procs:
        p.start()

    results = {}
    for _ in range(tp):
        r, err, digests = result_q.get(timeout=180)
        if err is not None:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            pytest.fail(f"TP4 worker rank {r} failed:\n{err}")
        results[r] = digests

    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"TP4 worker exited with code {p.exitcode}"

    # Verify all 4 ranks produced bit-identical outputs for every test case and graph replay.
    ref_digests = results[0]
    for label, ref_blobs in ref_digests.items():
        for r in range(1, tp):
            assert results[r][label] == ref_blobs, f"rank {r} diverged from rank 0 on {label}"


@pytest.mark.parametrize("T", [1, 5, 32, 256])
def test_mhc_split_mixes_and_graph_replay(T: int) -> None:
    torch.manual_seed(314 + T)
    device = torch.device("cuda")
    ops.mhc_prepare()

    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device) * 0.25
    res = torch.randn(T, 4, HIDDEN_SIZE, dtype=torch.bfloat16, device=device) * 0.5
    post_mix = torch.softmax(torch.randn(T, 4, dtype=torch.float32, device=device), dim=-1)
    res_mix = torch.softmax(torch.randn(T, 4, 4, dtype=torch.float32, device=device), dim=-1)
    pre_mix = torch.softmax(torch.randn(T, 4, dtype=torch.float32, device=device), dim=-1)
    hc_fn = torch.randn(24, 4 * HIDDEN_SIZE, dtype=torch.float32, device=device) * 0.01
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_base = torch.randn(24, dtype=torch.float32, device=device)
    nw = torch.randn(HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

    r_inl, pm_inl, rm_inl, n_inl, prm_inl, _ = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw, split_mixes=False,
    )
    r_spl, pm_spl, rm_spl, n_spl, prm_spl, _ = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw, split_mixes=True,
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()
    assert torch.equal(r_inl, r_spl)
    assert torch.equal(n_inl, n_spl)
    assert (pm_inl - pm_spl).abs().max().item() <= 1e-6
    assert (rm_inl - rm_spl).abs().max().item() <= 1e-6
    assert (prm_inl - prm_spl).abs().max().item() <= 1e-6

    # Chained 2-junction split_mixes CUDA Graph with 50-iter bit-exact replay.
    out_r = torch.empty_like(r_spl)
    out_n = torch.empty_like(n_spl)
    out_pm = torch.empty_like(pm_spl)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ra, pma, rma, na, prma, _ = ops.mhc_fused_post_pre(
            x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw, split_mixes=True,
        )
        rb, pmb, _, nb, _, _ = ops.mhc_fused_post_pre(
            na, ra, pma, rma, prma, hc_fn, hc_scale, hc_base, nw, split_mixes=True,
        )
        ops.mhc_sync_mixes()
        out_r.copy_(rb)
        out_n.copy_(nb)
        out_pm.copy_(pmb)
    g.replay()
    torch.cuda.synchronize()
    ref_r, ref_n, ref_pm = out_r.clone(), out_n.clone(), out_pm.clone()
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_r, ref_r)
    assert torch.equal(out_n, ref_n)
    assert torch.equal(out_pm, ref_pm)


@pytest.mark.parametrize("T", [1, 5, 32, 128])
def test_mhc_norm_only_strided_aux_and_engram_qk(T: int) -> None:
    torch.manual_seed(512 + T)
    device = torch.device("cuda")
    ops.mhc_prepare()

    x = torch.randn(T, HIDDEN_SIZE, dtype=torch.bfloat16, device=device) * 0.25
    res = torch.randn(T, 4, HIDDEN_SIZE, dtype=torch.bfloat16, device=device) * 0.5
    post_mix = torch.softmax(torch.randn(T, 4, dtype=torch.float32, device=device), dim=-1)
    res_mix = torch.softmax(torch.randn(T, 4, 4, dtype=torch.float32, device=device), dim=-1)
    pre_mix = torch.softmax(torch.randn(T, 4, dtype=torch.float32, device=device), dim=-1)
    hc_fn = torch.randn(24, 4 * HIDDEN_SIZE, dtype=torch.float32, device=device) * 0.01
    hc_scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    hc_base = torch.randn(24, dtype=torch.float32, device=device)
    nw = torch.randn(HIDDEN_SIZE, dtype=torch.bfloat16, device=device)

    _, _, _, n_full, _, aux_contig = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw, capture_aux=True,
    )
    _, _, _, n_only, _, _ = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw, norm_only=True,
    )
    assert torch.equal(n_full, n_only)

    aux_buf = torch.zeros(T, 3 * HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw,
        aux_out=aux_buf[:, HIDDEN_SIZE : 2 * HIDDEN_SIZE],
    )
    assert torch.equal(aux_buf[:, HIDDEN_SIZE : 2 * HIDDEN_SIZE], aux_contig)
    assert aux_buf[:, :HIDDEN_SIZE].abs().max().item() == 0.0
    assert aux_buf[:, 2 * HIDDEN_SIZE :].abs().max().item() == 0.0

    ew_q = torch.randn(4, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    ew_k = torch.randn(4, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    ew_qk = (ew_q.float() * ew_k.float()).contiguous()
    ekv = torch.randn(T, 5 * HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    emask = torch.ones(T, dtype=torch.bool, device=device)
    r_e1, _, _, n_e1, _, _ = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw,
        engram_kv=ekv, engram_q_weight=ew_q, engram_k_weight=ew_k, engram_token_mask=emask,
    )
    r_e2, _, _, n_e2, _, _ = ops.mhc_fused_post_pre(
        x, res, post_mix, res_mix, pre_mix, hc_fn, hc_scale, hc_base, nw,
        engram_kv=ekv, engram_weight=ew_qk, engram_token_mask=emask,
    )
    assert torch.equal(r_e1, r_e2)
    assert torch.equal(n_e1, n_e2)
