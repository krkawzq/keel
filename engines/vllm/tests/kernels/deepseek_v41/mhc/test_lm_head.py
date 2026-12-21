# SPDX-License-Identifier: Apache-2.0
"""Multi-Row Split-K/MMA mHC Mixes, TP4 Oneshot Cluster
Dispatch & Engram Specialization, PDL Coherent Loads, and
ParallelLMHead (UnquantizedEmbeddingMethod) Native Dispatch."""

from __future__ import annotations

import types
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.dspark import KeelDSparkDraftModel
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    has_native_mhc_expand_pre_tp_step,
    mhc_final_collapse,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM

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


def _ref_hc_post_pre_step(
    x_full: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    rms_norm_eps: float = 1e-6,
    engram_kv: torch.Tensor | None = None,
    engram_q_w: torch.Tensor | None = None,
    engram_k_w: torch.Tensor | None = None,
    engram_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = x_full.shape[0]
    r = residual.view(t, HC_MULT, HIDDEN_SIZE).float()
    y = x_full.float()
    # post_res[t, s, d] = sum_k res_mix[t, s, k] * r[t, k, d] + post_mix[t, s] * y[t, d]
    post_res = torch.einsum("tsk,tkd->tsd", res_mix.float(), r) + post_mix.float().unsqueeze(-1) * y.unsqueeze(1)
    next_r = post_res.to(torch.bfloat16)
    if engram_kv is not None:
        assert engram_q_w is not None and engram_k_w is not None
        kv = engram_kv.view(t, 5, HIDDEN_SIZE).float()
        val = kv[:, 4, :]
        out_streams = []
        for s in range(HC_MULT):
            hs = next_r[:, s, :].float()
            ks = kv[:, s, :]
            qw = engram_q_w[s].float()
            kw = engram_k_w[s].float()
            h_rstd = torch.rsqrt(hs.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            k_rstd = torch.rsqrt(ks.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
            score = ((hs * h_rstd * qw) * (ks * k_rstd * kw)).sum(dim=-1, keepdim=True) * (HIDDEN_SIZE ** -0.5)
            mag = torch.sqrt(score.abs().clamp(min=1e-6))
            gate_in = torch.where(score < 0, -mag, mag)
            g = torch.sigmoid(gate_in)
            if engram_mask is not None:
                g = g * engram_mask.float().view(t, 1)
            out_streams.append((hs + g * val).to(torch.bfloat16))
        next_r = torch.stack(out_streams, dim=1)
    x_col = torch.einsum("ts,tsd->td", pre_mix.float(), next_r.float())
    rrms = torch.rsqrt(x_col.square().mean(dim=-1, keepdim=True) + rms_norm_eps)
    normed = (x_col * rrms * norm_w.float()).to(torch.bfloat16)
    return next_r.reshape(t, HC_DIM), normed


# ---------------------------------------------------------------------------
# 1. mhc_mixes multi-row Split-K / MMA parity & ping-pong PDL determinism
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("k_dim,strided", [(20480, False), (5120, False), (5120, True)])
@pytest.mark.parametrize("T", [0, 1, 2, 4, 5, 7, 8, 16, 32, 40, 48, 64, 128, 320, 640])
def test_mhc_mixes_parity(k_dim: int, strided: bool, T: int) -> None:
    native = _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(1000 + T + k_dim + int(strided))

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


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("T", [1, 5, 16, 40, 64])
def test_mhc_mixes_pdl_pingpong_55replay_determinism(T: int) -> None:
    native = _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(2026 + T)

    num_layers = 40
    acts = [
        torch.randn((T, HC_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        for _ in range(num_layers)
    ]
    hc_fns = [
        torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen) * 0.05
        for _ in range(num_layers)
    ]
    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.3

    post_outs = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(num_layers)]
    res_outs = [torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device) for _ in range(num_layers)]
    pre_outs = [torch.empty((T, HC_MULT), dtype=torch.float32, device=device) for _ in range(num_layers)]

    # Warmup outside graph
    for i in range(num_layers):
        native.mhc_mixes(
            acts[i], hc_fns[i], hc_scale, hc_base, 1e-20, 1e-6, 2.0, 20, post_outs[i], res_outs[i], pre_outs[i]
        )
    torch.cuda.synchronize()

    # Check last layer against FP32 reference to verify ping-pong slot integrity
    ref_post, ref_res, ref_pre = _ref_sinkhorn_and_mixes(acts[-1], hc_fns[-1], hc_scale, hc_base)
    assert (post_outs[-1] - ref_post).abs().max().item() < 1.5e-4
    assert (res_outs[-1] - ref_res).abs().max().item() < 1.5e-4
    assert (pre_outs[-1] - ref_pre).abs().max().item() < 1.5e-4

    # Capture 40 back-to-back calls (2x per layer = 80 transitions through ping-pong slots)
    stream = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            for i in range(num_layers):
                native.mhc_mixes(
                    acts[i], hc_fns[i], hc_scale, hc_base,
                    1e-20, 1e-6, 2.0, 20,
                    post_outs[i], res_outs[i], pre_outs[i],
                )
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    snap_post = [p.clone() for p in post_outs]
    snap_res = [r.clone() for r in res_outs]
    snap_pre = [p.clone() for p in pre_outs]

    for _ in range(55):
        g.replay()
        torch.cuda.synchronize()
        for i in range(num_layers):
            assert torch.equal(post_outs[i], snap_post[i])
            assert torch.equal(res_outs[i], snap_res[i])
            assert torch.equal(pre_outs[i], snap_pre[i])


# ---------------------------------------------------------------------------
# 2. ParallelLMHead (UnquantizedEmbeddingMethod) wiring & parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_lm_head_unquantized_embedding_method_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_native()
    device = torch.device("cuda:0")

    class UnquantizedEmbeddingMethod:
        def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
            raise AssertionError("Should not fall back to qm.apply for BF16 UnquantizedEmbeddingMethod")

    class UnquantizedLinearMethod:
        pass

    class Fp8LinearMethod:
        pass

    class _DummyNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(HIDDEN_SIZE, dtype=torch.bfloat16, device=device))
            self.variance_epsilon = 1e-6

    class _DummyLMHead(nn.Module):
        def __init__(self, width: int, qm: Any) -> None:
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn((width, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.02
            )
            self.bias = None
            self.quant_method = qm

    hidden = torch.randn((5, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

    # Test KeelDeepSeekV41ForCausalLM._native_bf16_lm_head_weight + compute_sharded_logits_from_hidden
    model = object.__new__(KeelDeepSeekV41ForCausalLM)
    nn.Module.__init__(model)
    model.norm = _DummyNorm()
    model.lm_head = _DummyLMHead(16384, UnquantizedEmbeddingMethod())

    assert model._native_bf16_lm_head_weight(hidden) is model.lm_head.weight

    model.lm_head.quant_method = UnquantizedLinearMethod()
    assert model._native_bf16_lm_head_weight(hidden) is model.lm_head.weight

    model.lm_head.quant_method = None
    assert model._native_bf16_lm_head_weight(hidden) is model.lm_head.weight

    model.lm_head.quant_method = Fp8LinearMethod()
    assert model._native_bf16_lm_head_weight(hidden) is None

    # Restore UnquantizedEmbeddingMethod and verify native SM90a path is actually called!
    model.lm_head.quant_method = UnquantizedEmbeddingMethod()
    called = {"rmsnorm_lm_head": 0}
    orig_rmsnorm_lm_head = ops.rmsnorm_lm_head

    def _spy_rmsnorm_lm_head(*args: Any, **kwargs: Any) -> torch.Tensor:
        called["rmsnorm_lm_head"] += 1
        return orig_rmsnorm_lm_head(*args, **kwargs)

    monkeypatch.setattr(ops, "rmsnorm_lm_head", _spy_rmsnorm_lm_head)
    out = model.compute_sharded_logits_from_hidden(hidden)
    assert called["rmsnorm_lm_head"] == 1
    ref = torch.mm(_ref_rmsnorm(hidden, model.norm.weight, 1e-6), model.lm_head.weight.t(), out_dtype=torch.float32)
    assert (out - ref).abs().max().item() < 5e-3

    # Test KeelDSparkDraftModel.compute_sharded_base_logits with UnquantizedEmbeddingMethod
    # (disable default FP8 draft LM head to verify exact BF16 wiring).
    draft = object.__new__(KeelDSparkDraftModel)
    nn.Module.__init__(draft)
    draft.norm = model.norm
    draft.lm_head = model.lm_head
    draft.cfg = types.SimpleNamespace(hidden_size=HIDDEN_SIZE)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_DRAFT_LM_HEAD_FP8", "0")
    draft_out = draft.compute_sharded_base_logits(hidden)
    assert (draft_out - ref).abs().max().item() < 5e-3


@pytest.mark.gpu
@pytest.mark.parametrize("W", [32768, 16384])
@pytest.mark.parametrize("T", [1, 2, 5, 8, 9, 16, 32, 64, 128])
def test_lm_head_real_widths_parity(W: int, T: int) -> None:
    _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(3000 + W + T)

    x = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0
    w = torch.randn((W, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.02

    x_norm = _ref_rmsnorm(x, norm_w, 1e-6)
    ref_logits = torch.mm(x_norm, w.t(), out_dtype=torch.float32)

    out_fwd = ops.lm_head_forward(x_norm, w)
    assert (out_fwd - ref_logits).abs().max().item() < 1e-2

    out_rms = ops.rmsnorm_lm_head(x, norm_w, 1e-6, w)
    assert (out_rms - ref_logits).abs().max().item() < 1e-2

    vals, ids = ops.rmsnorm_lm_head_local_argmax(x, norm_w, 1e-6, w, vocab_begin=W)
    ref_vals, ref_ids = ref_logits.max(dim=-1)
    assert (vals - ref_vals).abs().max().item() < 1e-2
    assert torch.equal(ids, ref_ids.to(torch.int32) + W)


@pytest.mark.gpu
@pytest.mark.slow
def test_lm_head_55replay_determinism() -> None:
    _ensure_native()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(4040)

    for W in (32768, 16384):
        for T in (5, 16):
            x = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
            norm_w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)
            w = torch.randn((W, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.02
            out = torch.empty((T, W), dtype=torch.float32, device=device)

            ops.rmsnorm_lm_head(x, norm_w, 1e-6, w, out=out)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g, stream=stream):
                    ops.rmsnorm_lm_head(x, norm_w, 1e-6, w, out=out)
            torch.cuda.synchronize()

            g.replay()
            torch.cuda.synchronize()
            snap = out.clone()
            for _ in range(55):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out, snap)


# ---------------------------------------------------------------------------
# 3. Multi-GPU TP4 mHC Oneshot (all Cluster regimes 10, 5, 4, 2, 1) + 55-replay
# ---------------------------------------------------------------------------


def _tp4_oneshot_worker(rank: int, tp: int, port: int) -> None:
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
        assert has_native_mhc_expand_pre_tp_step()

        native.mhc_prepare()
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

        # Parity across ALL cluster regimes: T=1,5,8 (CL=10), 16,20 (CL=5), 32 (CL=4), 40,64 (CL=2), 70 (CL=1)
        for T in (1, 5, 8, 16, 20, 32, 40, 64, 70):
            gen_common = torch.Generator(device=device).manual_seed(5000 + T)
            gen_rank = torch.Generator(device=device).manual_seed(6000 + T * 10 + rank)

            norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2 + 1.0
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

            # 1) mhc_expand_pre_tp_step across all Cluster sizes
            embed_local = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_rank) * 0.2
            embed_sum = embed_local.float().clone()
            dist.all_reduce(embed_sum)

            pp = MhcPingPongBuffers(T, device)
            res0, post_m, res_m, normed0, pre_m, _ = mhc.attn_entry(
                embed_local,
                None,
                None,
                None,
                None,
                norm_w,
                1e-6,
                split_mixes=True,
                reduce_results=True,
                mhc_comm_handle=handle,
                out_buffers=pp.next_slot(),
            )
            native.mhc_sync_mixes()
            torch.cuda.synchronize()

            ref_res0 = embed_sum.to(torch.bfloat16).unsqueeze(1).expand(T, HC_MULT, HIDDEN_SIZE).reshape(T, HC_DIM)
            ref_normed0 = _ref_rmsnorm(embed_sum, norm_w, 1e-6)
            assert (res0.reshape(T, HC_DIM).float() - ref_res0.float()).abs().max().item() < 2e-2
            assert (normed0.float() - ref_normed0.float()).abs().max().item() < 3e-2

            # 2) mhc_junction_tp_step (split_mixes=True, HasEngram=False and HasEngram=True)
            for has_engram in (False, True):
                part_local = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_rank) * 0.2
                part_sum = part_local.float().clone()
                dist.all_reduce(part_sum)

                if has_engram:
                    engram_kv = torch.randn((T, 5 * HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2
                    engram_qw = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2 + 1.0
                    engram_kw = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_common) * 0.2 + 1.0
                    engram_mask = torch.ones((T,), dtype=torch.bool, device=device)
                    if T > 1:
                        engram_mask[0] = False
                    eg_fused = (engram_kv, engram_qw, engram_kw, engram_mask)
                else:
                    engram_kv = engram_qw = engram_kw = engram_mask = None
                    eg_fused = None

                res_out, post_out, res_mix_out, normed_out, pre_out, _ = mhc.attn_entry(
                    part_local,
                    res0,
                    pre_m,
                    post_m,
                    res_m,
                    norm_w,
                    1e-6,
                    engram_fused=eg_fused,
                    split_mixes=True,
                    reduce_results=True,
                    mhc_comm_handle=handle,
                    out_buffers=pp.next_slot(res0),
                )
                native.mhc_sync_mixes()
                torch.cuda.synchronize()

                ref_r, ref_n = _ref_hc_post_pre_step(
                    part_sum, res0.reshape(T, HC_DIM), post_m, res_m, pre_m, norm_w,
                    rms_norm_eps=1e-6,
                    engram_kv=engram_kv.reshape(T, 5 * HIDDEN_SIZE) if engram_kv is not None else None,
                    engram_q_w=engram_qw,
                    engram_k_w=engram_kw,
                    engram_mask=engram_mask,
                )
                assert (res_out.reshape(T, HC_DIM).float() - ref_r.float()).abs().max().item() < 4e-2, f"T={T} eng={has_engram}"
                assert (normed_out.float() - ref_n.float()).abs().max().item() < 5e-2, f"T={T} eng={has_engram}"

        # 3) 55-replay TP4 CUDA Graph determinism test at T=5 (CL=10) and T=40 (CL=2)
        for T in (5, 40):
            gen_common = torch.Generator(device=device).manual_seed(7777 + T)
            gen_rank = torch.Generator(device=device).manual_seed(8888 + T * 10 + rank)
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
            out_normed = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            out_collapsed = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)

            def _run_chain() -> None:
                res, po, rm, normed, pr, _ = mhc.attn_entry(
                    embed_local, None, None, None, None, norm_w, 1e-6,
                    split_mixes=True, reduce_results=True, mhc_comm_handle=handle,
                    out_buffers=pp.next_slot(),
                )
                for _ in range(4):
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
                out_normed.copy_(normed)
                out_collapsed.copy_(collapsed)

            dist.barrier()
            _run_chain()
            torch.cuda.synchronize()
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(stream):
                with torch.cuda.graph(g, stream=stream):
                    _run_chain()
            torch.cuda.synchronize()
            dist.barrier()

            g.replay()
            torch.cuda.synchronize()
            snap_normed = out_normed.clone()
            snap_collapsed = out_collapsed.clone()

            for _ in range(55):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_normed, snap_normed), f"Rank {rank} T={T} normed non-deterministic"
                assert torch.equal(out_collapsed, snap_collapsed), f"Rank {rank} T={T} collapsed non-deterministic"

            gathered_col = [torch.empty_like(snap_collapsed) for _ in range(tp)]
            dist.all_gather(gathered_col, snap_collapsed)
            for r_idx in range(1, tp):
                assert torch.equal(gathered_col[0], gathered_col[r_idx])

        dist.barrier()
        native.mhc_comm_close(handle)
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_mhc_oneshot_and_mixes_55replay_determinism() -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("Requires 4 CUDA GPUs for TP4 test")
    if not ops.has_native_ops():
        pytest.skip("keel_deepseek_v41 native _C.so not available")
    port = free_port()
    mp.spawn(_tp4_oneshot_worker, args=(4, port), nprocs=4, join=True)
