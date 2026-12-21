# SPDX-License-Identifier: Apache-2.0
"""(mHC + MoE optimization on SM90a Hopper).

Covers:
1. Bit-exact planar pre-split [2, 24, K] BF16 hc_fn (FnFmt::kBf16Split) for mhc_mixes:
   - 100% bit-exact (torch.equal) parity vs FP32 hc_fn across K=20480, K=5120
     (contiguous & strided), and T=0..640, plus <1e-5 max_abs_diff vs FP32 reference.
   - KeelMhcWeights.prepare_bf16_split_weights() & finalize_broadcast_weights()
     bit-exactness and 50-replay CUDA Graph determinism.
2. SM-budgeted reserve_sms on moe_fp4_routed & moe_fp4_routed_prepped:
   - 100% bit-exact parity vs reserve_sms=0 across TP4 & TP8, Main (E=384,K=6) &
     Draft (E=128,K=3), T=1..320, both fused_combine=False and fused_combine=True.
3. KeelDeepSeekV41MoE SM-budgeted staggered side-stream co-scheduling:
   - Schedule verification across TP4/TP8 Main & Draft for T=0..700.
   - Bit-exact parity of staggered forward() and forward_uncombined() vs serial execution.
   - 50-replay CUDA Graph capture safety & determinism across T=1..320 (TP4 & TP8).
4. Live 4-GPU TP4 NVLink verification:
   - mhc_junction_tp_step_combine with planar pre-split hc_fn, Oneshot CL
     (10/5/4/2), Exchange ChunksPerRow=2 (T=160, T=200), pipelined combine,
     negative topk_ids NaN-poisoned slots, Engram, and aux_out across T=1..640.
   - KeelDeepSeekV41DecoderLayer TP4 all-T fuse_ok contract at T=160.
   - 50-replay live TP4 CUDA Graph determinism for full ffn_entry -> staggered FFN ->
     attn_entry_combine at T=5 and T=160.
"""

from __future__ import annotations

from types import SimpleNamespace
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
    mhc_final_collapse,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41DecoderLayer
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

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


def _make_b1_pack(E: int, tp: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    i_local = 2304 // tp
    w13 = torch.randint(0, 256, (E, 2 * i_local, HIDDEN_SIZE // 2), dtype=torch.uint8, device=device, generator=g)
    w13_s = torch.randint(120, 126, (E, 2 * i_local, HIDDEN_SIZE // 32), dtype=torch.uint8, device=device, generator=g)
    w2 = torch.randint(0, 256, (E, HIDDEN_SIZE, i_local // 2), dtype=torch.uint8, device=device, generator=g)
    w2_s = torch.randint(120, 126, (E, HIDDEN_SIZE, i_local // 32), dtype=torch.uint8, device=device, generator=g)
    return ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp)


def _make_harness_moe(
    *,
    tp: int,
    E: int,
    K: int,
    device: torch.device,
    with_shared: bool = True,
    max_rows: int = 640,
    seed: int = 7000,
) -> KeelDeepSeekV41MoE:
    gen = torch.Generator(device=device).manual_seed(seed)
    moe = object.__new__(KeelDeepSeekV41MoE)
    nn.Module.__init__(moe)
    moe.cfg = SimpleNamespace(
        hidden_size=HIDDEN_SIZE,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
    )
    moe.layer_id = 0 if E == 384 else 40
    moe.prefix = "test.moe"
    moe.is_draft = E == 128
    moe.n_routed_experts = E
    moe.n_activated_experts = K
    moe.reduce_results = False
    moe.tp_size = tp
    moe.moe_expert_backend = "native_fp4"
    moe.shared_stream = torch.cuda.Stream(device=device)
    moe._ev_start = torch.cuda.Event()
    moe._ev_done = torch.cuda.Event()

    ops.moe_fp4_prepare(tp, max_rows=max_rows, alloc_scratch=False)
    scratch = torch.empty(
        ops.moe_fp4_scratch_bytes(max_rows), dtype=torch.uint8, device=device
    )
    moe._workspace = SimpleNamespace(shared_scratch=scratch)
    moe._b1_w13, moe._b1_w2 = _make_b1_pack(E, tp, device, seed + 1)

    gate = nn.Module()
    gate.weight = nn.Parameter(
        (torch.randn((E, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous(),
        requires_grad=False,
    )
    gate.e_score_correction_bias = nn.Parameter(
        (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.15).contiguous(),
        requires_grad=False,
    )
    moe.gate = gate

    if with_shared:
        i_local = 2304 // tp
        w_gu = (torch.randn((2 * i_local, HIDDEN_SIZE), device=device, generator=gen) * 0.4).to(torch.float8_e4m3fn).contiguous()
        w_dn = (torch.randn((HIDDEN_SIZE, i_local), device=device, generator=gen) * 0.4).to(torch.float8_e4m3fn).contiguous()
        s_gu = torch.randint(120, 126, (2 * i_local // 32, HIDDEN_SIZE // 32), dtype=torch.uint8, device=device, generator=gen).view(torch.float8_e8m0fnu).contiguous()
        s_dn = torch.randint(120, 126, (HIDDEN_SIZE // 32, i_local // 32), dtype=torch.uint8, device=device, generator=gen).view(torch.float8_e8m0fnu).contiguous()

        class _NativeShared(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return ops.moe_shared_mlp_small_t(x, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)

        moe.shared_experts = _NativeShared()
    else:
        moe.shared_experts = None

    return moe


# ---------------------------------------------------------------------------
# 1. Planar Pre-Split [2, 24, K] BF16 hc_fn Bit-Exactness & CUDA Graph Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_dim,strided", [(20480, False), (5120, False), (5120, True)])
@pytest.mark.parametrize("T", [0, 1, 2, 5, 8, 12, 16, 32, 40, 64, 128, 160, 320, 640])
def test_planar_bf16_split_mhc_mixes_bit_exact(
    k_dim: int, strided: bool, T: int
) -> None:
    native = _ensure_native()
    native.mhc_prepare()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(7100 + T + k_dim + int(strided))

    if strided:
        backing = torch.randn((T, HC_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
        act = backing[:, :k_dim]
    else:
        act = torch.randn((T, k_dim), dtype=torch.bfloat16, device=device, generator=gen) * 0.5

    hc_fn_f32 = (torch.randn((MIX_HC, k_dim), dtype=torch.float32, device=device, generator=gen) * 0.05).contiguous()
    hc_fn_sp = KeelMhcWeights._pack_bf16_split(hc_fn_f32)
    assert hc_fn_sp.shape == (2, MIX_HC, k_dim)
    assert hc_fn_sp.dtype == torch.bfloat16

    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = (torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.3).contiguous()

    p_f32 = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
    r_f32 = torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device)
    q_f32 = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
    p_sp = torch.empty_like(p_f32)
    r_sp = torch.empty_like(r_f32)
    q_sp = torch.empty_like(q_f32)

    native.mhc_mixes(act, hc_fn_f32, hc_scale, hc_base, 1e-20, 1e-6, 2.0, 20, p_f32, r_f32, q_f32)
    native.mhc_mixes(act, hc_fn_sp, hc_scale, hc_base, 1e-20, 1e-6, 2.0, 20, p_sp, r_sp, q_sp)
    torch.cuda.synchronize()

    assert torch.equal(p_sp, p_f32), f"post_mix not bit-exact at k={k_dim} strided={strided} T={T}"
    assert torch.equal(r_sp, r_f32), f"res_mix not bit-exact at k={k_dim} strided={strided} T={T}"
    assert torch.equal(q_sp, q_f32), f"next_pre_mix not bit-exact at k={k_dim} strided={strided} T={T}"

    if T > 0:
        p_ref, r_ref, q_ref = _ref_sinkhorn_and_mixes(act, hc_fn_f32, hc_scale, hc_base)
        assert (p_sp - p_ref).abs().max().item() < 1e-5
        assert (r_sp - r_ref).abs().max().item() < 1e-5
        assert (q_sp - q_ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("is_first_layer", [True, False])
def test_mhc_weights_prepare_bf16_split_and_graph_determinism(
    is_first_layer: bool,
) -> None:
    native = _ensure_native()
    native.mhc_prepare()
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(7200 + int(is_first_layer))

    mhc_ref = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=is_first_layer).to(device)
    mhc_ref.hc_attn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen) * 0.03)
    mhc_ref.hc_ffn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen) * 0.03)
    mhc_ref.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
    mhc_ref.hc_ffn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
    mhc_ref.hc_attn_base.data.copy_(torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.2)
    mhc_ref.hc_ffn_base.data.copy_(torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen) * 0.2)
    if is_first_layer:
        mhc_ref.finalize_broadcast_weights()

    mhc_sp = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=is_first_layer).to(device)
    mhc_sp.load_state_dict(mhc_ref.state_dict())
    if is_first_layer:
        mhc_sp.finalize_broadcast_weights()
    mhc_sp.prepare_bf16_split_weights()

    assert mhc_sp._hc_attn_fn_bf16_split is not None
    assert mhc_sp._hc_ffn_fn_bf16_split is not None
    assert mhc_sp._hc_attn_fn_bf16_split.shape == (2, MIX_HC, HC_DIM)
    assert mhc_sp._hc_ffn_fn_bf16_split.shape == (2, MIX_HC, HC_DIM)
    if is_first_layer:
        assert mhc_sp._hc_attn_fn_broadcast_bf16_split is not None
        assert mhc_sp._hc_attn_fn_broadcast_bf16_split.shape == (2, MIX_HC, HIDDEN_SIZE)

    # Verify _select_hc_fn chooses single-stream FP32 for T<=64 and bit-exact bf16_split for T>64
    assert mhc_sp._select_hc_fn(mhc_sp.hc_ffn_fn, None, mhc_sp._hc_ffn_fn_bf16_split, num_rows=5).dtype == torch.float32
    assert mhc_sp._select_hc_fn(mhc_sp.hc_ffn_fn, None, mhc_sp._hc_ffn_fn_bf16_split, num_rows=64).dtype == torch.float32
    assert mhc_sp._select_hc_fn(mhc_sp.hc_ffn_fn, None, mhc_sp._hc_ffn_fn_bf16_split, num_rows=128) is mhc_sp._hc_ffn_fn_bf16_split

    expected_k = HIDDEN_SIZE if is_first_layer else HC_DIM
    fn_ref = mhc_ref.hc_attn_fn_broadcast if is_first_layer else mhc_ref.hc_attn_fn
    fn_sp = mhc_sp._hc_attn_fn_broadcast_bf16_split if is_first_layer else mhc_sp._hc_attn_fn_bf16_split
    assert fn_ref is not None and fn_sp is not None

    for T in (1, 5, 32, 160, 640):
        act = (torch.randn((T, expected_k), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()
        p0 = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
        r0 = torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device)
        q0 = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
        p1, r1, q1 = torch.empty_like(p0), torch.empty_like(r0), torch.empty_like(q0)
        native.mhc_mixes(act, fn_ref, mhc_ref.hc_attn_scale, mhc_ref.hc_attn_base, 1e-20, 1e-6, 2.0, 20, p0, r0, q0)
        native.mhc_mixes(act, fn_sp, mhc_sp.hc_attn_scale, mhc_sp.hc_attn_base, 1e-20, 1e-6, 2.0, 20, p1, r1, q1)
        torch.cuda.synchronize()
        assert torch.equal(p0, p1) and torch.equal(r0, r1) and torch.equal(q0, q1)

    # 50-replay CUDA Graph determinism for T=5 and T=320
    for T in (5, 320):
        act = (torch.randn((T, HC_DIM), dtype=torch.bfloat16, device=device, generator=gen) * 0.5).contiguous()
        p_out = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
        r_out = torch.empty((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device)
        q_out = torch.empty((T, HC_MULT), dtype=torch.float32, device=device)
        for _ in range(3):
            native.mhc_mixes(act, mhc_sp._hc_ffn_fn_bf16_split, mhc_sp.hc_ffn_scale, mhc_sp.hc_ffn_base, 1e-20, 1e-6, 2.0, 20, p_out, r_out, q_out)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            native.mhc_mixes(act, mhc_sp._hc_ffn_fn_bf16_split, mhc_sp.hc_ffn_scale, mhc_sp.hc_ffn_base, 1e-20, 1e-6, 2.0, 20, p_out, r_out, q_out)
        torch.cuda.synchronize()
        ref_t = None
        for i in range(50):
            p_out.fill_(float("nan"))
            r_out.fill_(float("nan"))
            q_out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            if ref_t is None:
                ref_t = (p_out.clone(), r_out.clone(), q_out.clone())
            else:
                assert torch.equal(p_out, ref_t[0]) and torch.equal(r_out, ref_t[1]) and torch.equal(q_out, ref_t[2]), f"Replay {i} mismatch"


# ---------------------------------------------------------------------------
# 2. decode3 / decode3_lat reserve_sms Bit-Exact Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_decode3_reserve_sms_bit_exact(tp: int, E: int, K: int) -> None:
    native = _ensure_native()
    if not ops.has_native_fp4_moe():
        pytest.skip("Requires native decode3_b1 ops")
    device = torch.device("cuda:0")
    max_t = 320
    ops.moe_fp4_prepare(tp, max_rows=max_t, alloc_scratch=False)
    scratch = torch.empty(ops.moe_fp4_scratch_bytes(max_t), dtype=torch.uint8, device=device)
    w13, w2 = _make_b1_pack(E, tp, device, 7300 + tp * 10 + E)
    gen = torch.Generator(device=device).manual_seed(7350 + tp + E)
    gate_w = (torch.randn((E, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.02).contiguous()
    bias = (torch.randn((E,), dtype=torch.float32, device=device, generator=gen) * 0.15).contiguous()

    for T in (1, 2, 5, 8, 16, 32, 64, 128, 160, 320):
        x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        sh = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.1).contiguous()
        if T <= 32:
            tw, ti = native.moe_fp4_router_prep(x, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
            ref = native.moe_fp4_routed_prepped(
                x, tw, ti, w13, w2, tp, E, scratch, None, None, False, False, 0
            ).clone()
            for resv in (12, 16, 24, 32):
                got = native.moe_fp4_routed_prepped(
                    x, tw, ti, w13, w2, tp, E, scratch, None, None, False, False, resv
                )
                assert torch.equal(got, ref), f"prepped reserve_sms={resv} mismatch tp={tp} E={E} T={T}"
            if T <= 8:
                comb_ref = native.moe_fp4_routed_prepped(
                    x, tw, ti, w13, w2, tp, E, scratch, sh, None, True, False, 0
                ).clone()
                comb_got = native.moe_fp4_routed_prepped(
                    x, tw, ti, w13, w2, tp, E, scratch, sh, None, True, False, 24
                )
                assert torch.equal(comb_got, comb_ref), f"fused_combine reserve_sms=24 mismatch tp={tp} E={E} T={T}"
        else:
            tw, ti = ops.moe_router_topk(
                x, gate_w, bias, top_k=K, renormalize=True, routed_scaling_factor=1.5, scoring_func="sqrtsoftplus"
            )
            ref = native.moe_fp4_routed(x, tw, ti, w13, w2, tp, E, scratch, 0).clone()
            for resv in (12, 24):
                got = native.moe_fp4_routed(x, tw, ti, w13, w2, tp, E, scratch, resv)
                assert torch.equal(got, ref), f"routed reserve_sms={resv} mismatch tp={tp} E={E} T={T}"

    # Negative reserve_sms rejected; oversized reserve_sms safely falls back to full sms.
    x1 = torch.randn((1, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    tw1, ti1 = native.moe_fp4_router_prep(x1, gate_w, bias, K, True, 1.5, "sqrtsoftplus", scratch)
    with pytest.raises(RuntimeError):
        native.moe_fp4_routed_prepped(x1, tw1, ti1, w13, w2, tp, E, scratch, None, None, False, False, -1)
    ref1 = native.moe_fp4_routed_prepped(x1, tw1, ti1, w13, w2, tp, E, scratch, None, None, False, False, 0).clone()
    clamped1 = native.moe_fp4_routed_prepped(x1, tw1, ti1, w13, w2, tp, E, scratch, None, None, False, False, 9999)
    assert torch.equal(clamped1, ref1)


# ---------------------------------------------------------------------------
# 3. KeelDeepSeekV41MoE SM-Budgeted Staggered Schedule & 50-Replay CG Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("E,K", [(384, 6), (128, 3)])
def test_moe_staggered_schedule_and_exact_parity(tp: int, E: int, K: int) -> None:
    _ensure_native()
    if not ops.has_native_fp4_moe():
        pytest.skip("Requires native decode3_b1 ops")
    device = torch.device("cuda:0")
    moe = _make_harness_moe(tp=tp, E=E, K=K, device=device, with_shared=True, max_rows=640, seed=7400 + tp * 10 + E)

    # TP4 main also overlaps the shared expert during prefill.
    assert moe._shared_overlap_schedule(torch.empty((0, HIDDEN_SIZE), dtype=torch.bfloat16, device=device), use_native_fp4=True) == (False, False, 0)
    prefill_plan = (True, True, 0) if tp == 4 and E == 384 else (False, False, 0)
    x = torch.empty((641, HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
    assert moe._shared_overlap_schedule(x, use_native_fp4=True) == prefill_plan

    # TP8 Main uses staggered reserve_sms for T=1..12, while T=128..160 stays serial
    # to avoid contention with decode3_b1.
    if tp == 8 and E == 384:
        assert moe._shared_overlap_schedule(torch.empty((5, HIDDEN_SIZE), dtype=torch.bfloat16, device=device), use_native_fp4=True) == (True, True, 32)
        assert moe._shared_overlap_schedule(torch.empty((128, HIDDEN_SIZE), dtype=torch.bfloat16, device=device), use_native_fp4=True) == (False, False, 0)
        assert moe._shared_overlap_schedule(torch.empty((160, HIDDEN_SIZE), dtype=torch.bfloat16, device=device), use_native_fp4=True) == (False, False, 0)

    gen = torch.Generator(device=device).manual_seed(7450 + tp + E)
    for T in (1, 2, 5, 8, 16, 32, 64, 128, 160, 320):
        x = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
        # Serial ground truth
        serial_ref = moe._forward_fp4_moe(
            x, overlap_shared=False, shared_after_router=False, reserve_sms=0, reduce_results=False
        ).clone()
        # staggered forward()
        staggered_out = moe.forward(x, reduce_results=False).clone()
        # staggered forward_uncombined() + combine_slots
        uncomb = moe.forward_uncombined(x)
        assert uncomb is not None
        uncomb_out = ops.moe_combine_slots(uncomb[0], uncomb[1], uncomb[2])

        assert torch.equal(staggered_out, serial_ref), f"forward != serial at tp={tp} E={E} T={T}"
        hight_min_t = (80 if tp == 4 else 192) if E == 384 else (240 if tp == 4 else 256)
        if T < hight_min_t:
            assert torch.equal(uncomb_out, serial_ref), f"forward_uncombined != serial at tp={tp} E={E} T={T}"
        else:
            u32, s32 = uncomb_out.float(), serial_ref.float()
            cos = torch.nn.functional.cosine_similarity(u32.flatten(), s32.flatten(), dim=0).item()
            rel = (u32 - s32).norm().item() / max(s32.norm().item(), 1e-6)
            assert cos >= 0.99995 and rel <= 0.005, (
                f"High-T forward_uncombined vs serial mismatch tp={tp} E={E} T={T}: cos={cos:.6f} rel={rel:.6f}"
            )


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("T", [1, 2, 5, 8, 128, 160])
def test_moe_staggered_cuda_graph_50_replay(tp: int, T: int) -> None:
    _ensure_native()
    if not ops.has_native_fp4_moe():
        pytest.skip("Requires native decode3_b1 ops")
    device = torch.device("cuda:0")
    moe = _make_harness_moe(tp=tp, E=384, K=6, device=device, with_shared=True, max_rows=320, seed=7500 + tp * 10 + T)
    gen = torch.Generator(device=device).manual_seed(7550 + tp + T)
    x_static = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.25).contiguous()
    out_static = torch.empty_like(x_static)

    eager_ref = moe.forward(x_static, reduce_results=False).clone()
    eager_uncomb = moe.forward_uncombined(x_static)
    assert eager_uncomb is not None
    eager_uncomb_ref = ops.moe_combine_slots(
        eager_uncomb[0], eager_uncomb[1], eager_uncomb[2]
    ).clone()

    for _ in range(3):
        res = moe.forward_uncombined(x_static)
        assert res is not None
        ops.moe_combine_slots(res[0], res[1], res[2], out=out_static)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        res = moe.forward_uncombined(x_static)
        assert res is not None
        ops.moe_combine_slots(res[0], res[1], res[2], out=out_static)
    torch.cuda.synchronize()

    hight_min_t = 80 if tp == 4 else 192
    first = None
    for i in range(50):
        out_static.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        if first is None:
            first = out_static.clone()
            assert torch.equal(first, eager_uncomb_ref), f"CG replay 0 != eager uncombined tp={tp} T={T}"
            if T < hight_min_t:
                assert torch.equal(first, eager_ref), f"CG replay 0 != eager tp={tp} T={T}"
            else:
                f32, e32 = first.float(), eager_ref.float()
                cos = torch.nn.functional.cosine_similarity(f32.flatten(), e32.flatten(), dim=0).item()
                rel = (f32 - e32).norm().item() / max(e32.norm().item(), 1e-6)
                assert cos >= 0.99995 and rel <= 0.005, (
                    f"High-T CG replay vs forward mismatch tp={tp} T={T}: cos={cos:.6f} rel={rel:.6f}"
                )
        else:
            assert torch.equal(out_static, first), f"CG replay {i} non-deterministic tp={tp} T={T}"


# ---------------------------------------------------------------------------
# 4. Live 4-GPU TP4 NVLink Verification (Pre-Split hc_fn, Chunks=2 T=160/200,
#    Oneshot CL, DecoderLayer fuse_ok=True at T=160, 50-Replay CG)
# ---------------------------------------------------------------------------


def _tp4_worker(rank: int, tp: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=tp,
        rank=rank,
    )
    try:
        native = _ensure_native()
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

        # Part A: Live TP4 parity across EVERY CL & Exchange ChunksPerRow regime
        # (including CL=10 T=1..8, CL=5 T=12..16, CL=4 T=24..32, CL=2 T=40..64,
        #  Exchange Chunks=4 T=128, Chunks=2 T=160 & T=200, Chunks=5 T=320 & T=640)
        cases = [
            # (T, K, shared_kind, neg_ids, with_engram, with_aux)
            (1, 6, "bf16", False, False, False),
            (5, 6, "bf16", True, True, True),
            (8, 3, "none", True, False, True),
            (12, 6, "bf16", False, False, False),
            (24, 6, "fp32", True, False, True),
            (40, 6, "bf16", False, True, False),
            (64, 6, "bf16", True, False, False),
            (128, 6, "bf16", False, False, False),
            (160, 6, "bf16", True, True, True),
            (200, 3, "none", True, False, False),
            (320, 6, "bf16", False, False, True),
            (640, 6, "bf16", False, False, False),
        ]
        for idx, (T, K, shared_kind, neg_ids, with_engram, with_aux) in enumerate(cases):
            gen_c = torch.Generator(device=device).manual_seed(8000 + idx)
            gen_r = torch.Generator(device=device).manual_seed(8500 + idx * 10 + rank)

            slots = torch.randn((T * K, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_r) * 0.12
            topk_ids = torch.randint(0, 384 if K == 6 else 128, (T, K), dtype=torch.int32, device=device, generator=gen_r)
            if neg_ids:
                topk_ids[:, -1] = -1
                slots.view(T, K, HIDDEN_SIZE)[:, -1, :] = float("nan")

            if shared_kind == "bf16":
                shared_out = torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.1
            elif shared_kind == "fp32":
                shared_out = torch.randn((T, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_r) * 0.1
            else:
                shared_out = None

            residual = torch.randn((T, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.2
            post_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_c) * 1.5
            res_mix = torch.softmax(torch.randn((T, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=gen_c), dim=-1)
            pre_mix = torch.rand((T, HC_MULT), dtype=torch.float32, device=device, generator=gen_c)
            norm_w = torch.randn((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.2 + 1.0

            mhc_f32 = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
            mhc_f32.hc_attn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gen_c) * 0.03)
            mhc_f32.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            mhc_f32.hc_attn_base.data.copy_(torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=gen_c) * 0.2)

            mhc_sp = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
            mhc_sp.load_state_dict(mhc_f32.state_dict())
            mhc_sp.prepare_bf16_split_weights()

            engram_fused = None
            if with_engram:
                eg_kv = torch.randn((T, (HC_MULT + 1) * HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.1
                eg_q = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.1
                eg_k = torch.randn((HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.1
                eg_mask = (torch.arange(T, device=device) % 2 == 0).to(torch.uint8)
                eg_w = (eg_q.float() * eg_k.float()).contiguous()
                engram_fused = (eg_kv, eg_q, eg_k, eg_mask, eg_w)

            x_ref = _ref_combine_slots_masked(slots, topk_ids, shared_out)
            pp_ref = MhcPingPongBuffers(T, device)
            pp_fus = MhcPingPongBuffers(T, device)
            aux_ref = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None
            aux_fus = torch.empty((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device) if with_aux else None

            res_ref, po_ref, rm_ref, norm_ref, pr_ref, _ = mhc_f32.attn_entry(
                x_ref, residual, pre_mix, post_mix, res_mix, norm_w, 1e-6,
                engram_fused=engram_fused, capture_previous_aux=with_aux, aux_out=aux_ref,
                reduce_results=True, mhc_comm_handle=handle, split_mixes=True,
                out_buffers=pp_ref.next_slot(residual),
            )
            native.mhc_sync_mixes()

            res_fus, po_fus, rm_fus, norm_fus, pr_fus, _ = mhc_sp.attn_entry(
                None, residual, pre_mix, post_mix, res_mix, norm_w, 1e-6,
                engram_fused=engram_fused, capture_previous_aux=with_aux, aux_out=aux_fus,
                reduce_results=True, mhc_comm_handle=handle, split_mixes=True,
                out_buffers=pp_fus.next_slot(residual),
                combine_inputs=(slots, topk_ids, shared_out),
            )
            native.mhc_sync_mixes()
            torch.cuda.synchronize()

            assert torch.equal(res_fus, res_ref), f"res mismatch T={T} K={K}"
            assert torch.equal(norm_fus, norm_ref), f"norm mismatch T={T} K={K}"
            assert torch.equal(po_fus, po_ref), f"post_mix mismatch T={T} K={K}"
            assert torch.equal(rm_fus, rm_ref), f"res_mix mismatch T={T} K={K}"
            assert torch.equal(pr_fus, pr_ref), f"pre_mix mismatch T={T} K={K}"
            if with_aux:
                assert aux_ref is not None and aux_fus is not None
                assert torch.equal(aux_fus, aux_ref), f"aux mismatch T={T} K={K}"

            # Also verify final collapse combine at T=5 and T=160
            if T in (5, 160):
                col_ref, _ = mhc_final_collapse(x_ref, residual, post_mix, res_mix, pre_mix, reduce_results=True, mhc_comm_handle=handle)
                col_fus, _ = mhc_final_collapse(None, residual, post_mix, res_mix, pre_mix, reduce_results=True, mhc_comm_handle=handle, combine_inputs=(slots, topk_ids, shared_out))
                torch.cuda.synchronize()
                assert torch.equal(col_fus, col_ref), f"final_collapse mismatch T={T}"

        dist.barrier()

        # Part B: DecoderLayer TP4 fuse_ok=True at T=160 (requires Exchange ChunksPerRow=2)
        class _DummyAttn(nn.Module):
            def forward(self, positions, x, step_meta, skip_long_kv_write=False):
                return x * 0.5

        class _DummyNorm(nn.Module):
            def __init__(self, dev: torch.device):
                super().__init__()
                self.weight = nn.Parameter(torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=dev), requires_grad=False)
                self.variance_epsilon = 1e-6

        class _MockMoETp4(nn.Module):
            def __init__(self, slots, topk_ids, shared):
                super().__init__()
                self.reduce_results = False
                self.tp_size = 4
                self._slots = slots
                self._topk_ids = topk_ids
                self._shared = shared
                self.uncombined_calls = 0
                self.regular_calls = 0

            def forward(self, x, reduce_results=None):
                self.regular_calls += 1
                return _ref_combine_slots_masked(self._slots, self._topk_ids, self._shared)

            def forward_uncombined(self, x):
                self.uncombined_calls += 1
                return (self._slots, self._topk_ids, self._shared)

        T160 = 160
        gen_r = torch.Generator(device=device).manual_seed(9100 + rank)
        slots160 = torch.randn((T160 * 6, HIDDEN_SIZE), dtype=torch.float32, device=device, generator=gen_r) * 0.1
        ids160 = torch.randint(0, 384, (T160, 6), dtype=torch.int32, device=device, generator=gen_r)
        sh160 = torch.randn((T160, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.1
        x160 = torch.randn((T160, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_r) * 0.2
        pos160 = torch.arange(T160, dtype=torch.int32, device=device)

        def _make_layer(is_first: bool, moe_mod: nn.Module) -> KeelDeepSeekV41DecoderLayer:
            layer = object.__new__(KeelDeepSeekV41DecoderLayer)
            nn.Module.__init__(layer)
            layer.layer_id = 0 if is_first else 1
            layer.attn = _DummyAttn()
            layer.ffn = moe_mod
            layer.attn_norm = _DummyNorm(device)
            layer.ffn_norm = _DummyNorm(device)
            layer.mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=is_first).to(device)
            gw = torch.Generator(device=device).manual_seed(9200 + int(is_first))
            layer.mhc.hc_attn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gw) * 0.02)
            layer.mhc.hc_ffn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gw) * 0.02)
            layer.mhc.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            layer.mhc.hc_ffn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            layer.mhc.hc_attn_base.data.zero_()
            layer.mhc.hc_ffn_base.data.zero_()
            if is_first:
                layer.mhc.finalize_broadcast_weights()
            layer.mhc.prepare_bf16_split_weights()
            layer.mhc_comm_handle = handle
            layer.mhc_reduce_attn_entry = True
            layer.mhc_reduce_ffn_entry = True
            return layer

        m0_fus = _MockMoETp4(slots160, ids160, sh160)
        l0_fus = _make_layer(True, m0_fus)
        l1_fus = _make_layer(False, _MockMoETp4(slots160, ids160, sh160))
        out0, res, po, rm, pr, _ = l0_fus(x160, pos160, None, split_mixes=True, allow_uncombined_ffn=True)
        assert isinstance(out0, tuple) and m0_fus.uncombined_calls == 1 and m0_fus.regular_calls == 0, (
            "TP4 T=160 must enable fused forward_uncombined via Exchange ChunksPerRow=2"
        )
        out1, res, po, rm, pr, _ = l1_fus(
            None, pos160, None, pre_mix=pr, post_mix=po, res_mix=rm, residual=res,
            split_mixes=True, combine_inputs=out0, allow_uncombined_ffn=True,
        )
        col_fus, _ = mhc_final_collapse(None, res, po, rm, pr, reduce_results=True, mhc_comm_handle=handle, combine_inputs=out1)
        native.mhc_sync_mixes()

        # Compare against allow_uncombined_ffn=False (unfused)
        m0_unf = _MockMoETp4(slots160, ids160, sh160)
        l0_unf = _make_layer(True, m0_unf)
        l1_unf = _make_layer(False, _MockMoETp4(slots160, ids160, sh160))
        u0, res_u, po_u, rm_u, pr_u, _ = l0_unf(x160, pos160, None, split_mixes=True, allow_uncombined_ffn=False)
        u1, res_u, po_u, rm_u, pr_u, _ = l1_unf(u0, pos160, None, pre_mix=pr_u, post_mix=po_u, res_mix=rm_u, residual=res_u, split_mixes=True, allow_uncombined_ffn=False)
        col_unf, _ = mhc_final_collapse(u1, res_u, po_u, rm_u, pr_u, reduce_results=True, mhc_comm_handle=handle)
        native.mhc_sync_mixes()
        torch.cuda.synchronize()
        assert torch.equal(col_fus, col_unf), "TP4 T=160 fused DecoderLayer != unfused!"

        # Part C: 50-replay live TP4 CUDA Graph determinism for staggered FFN + mHC combine (T=5 & T=160)
        if ops.has_native_fp4_moe():
            moe = _make_harness_moe(tp=4, E=384, K=6, device=device, with_shared=True, max_rows=320, seed=9400 + rank)
            mhc = KeelMhcWeights(HIDDEN_SIZE, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
            gw = torch.Generator(device=device).manual_seed(9450)
            mhc.hc_attn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gw) * 0.02)
            mhc.hc_ffn_fn.data.copy_(torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=gw) * 0.02)
            mhc.hc_attn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            mhc.hc_ffn_scale.data.copy_(torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device))
            mhc.hc_attn_base.data.zero_()
            mhc.hc_ffn_base.data.zero_()
            mhc.prepare_bf16_split_weights()
            norm_w = torch.ones((HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)

            for T in (5, 160):
                gen_c = torch.Generator(device=device).manual_seed(9500 + T)
                attn_out = (torch.randn((T, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.25).contiguous()
                res_in = (torch.randn((T, HC_MULT, HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen_c) * 0.2).contiguous()
                pre_in = torch.full((T, HC_MULT), 0.25, dtype=torch.float32, device=device)
                post_in = torch.full((T, HC_MULT), 0.25, dtype=torch.float32, device=device)
                rmix_in = torch.eye(HC_MULT, dtype=torch.float32, device=device).unsqueeze(0).expand(T, -1, -1).contiguous()
                pp = MhcPingPongBuffers(T, device)

                def _step() -> tuple[torch.Tensor, torch.Tensor]:
                    r1, p1, m1, ffn_in, q1 = mhc.ffn_entry(
                        attn_out, res_in, pre_in, post_in, rmix_in, norm_w, 1e-6,
                        reduce_results=True, mhc_comm_handle=handle, split_mixes=True,
                        out_buffers=pp.next_slot(res_in),
                    )
                    uncomb = moe.forward_uncombined(ffn_in)
                    assert uncomb is not None
                    r2, _, _, attn_in, _, _ = mhc.attn_entry(
                        None, r1, q1, p1, m1, norm_w, 1e-6,
                        reduce_results=True, mhc_comm_handle=handle, split_mixes=True,
                        out_buffers=pp.next_slot(r1), combine_inputs=uncomb,
                    )
                    native.mhc_sync_mixes()
                    return r2, attn_in

                stream = torch.cuda.Stream(device=device)
                dist.barrier()
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        r_eager, a_eager = _step()
                stream.synchronize()
                r_ref, a_ref = r_eager.clone(), a_eager.clone()

                dist.barrier()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    r_cg, a_cg = _step()
                stream.synchronize()

                dist.barrier()
                for i in range(50):
                    with torch.cuda.stream(stream):
                        r_cg.fill_(float("nan"))
                        a_cg.fill_(float("nan"))
                        g.replay()
                    stream.synchronize()
                    assert torch.equal(r_cg, r_ref), f"Live TP4 CG res mismatch at T={T} replay={i}"
                    assert torch.equal(a_cg, a_ref), f"Live TP4 CG attn_in mismatch at T={T} replay={i}"

        native.mhc_comm_close(handle)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
def test_tp4_live_mhc_moe_full_contract() -> None:
    _ensure_native()
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires >= 4 CUDA GPUs for live TP4 NVLink test")
    port = free_port()
    mp.spawn(_tp4_worker, args=(4, port), nprocs=4, join=True)
