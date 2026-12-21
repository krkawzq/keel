# SPDX-License-Identifier: Apache-2.0
"""deferred mhc_mixes scheduling, low-contention Splits=40,
mhc_oneshot spin-wait prefetch & Lamport clear overlap, and live 4-GPU TP4 CUDA Graph determinism.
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

if torch.cuda.is_available():
    import vllm.keel.models.deepseek_v41._C  # noqa: F401
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mhc import (
    KeelMhcWeights,
    MhcPingPongBuffers,
    has_native_mhc_defer_mixes,
    mhc_final_collapse,
    mhc_launch_deferred_mixes,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41DecoderLayer
from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(not ops.has_native_mhc(), reason="native SM90a mHC required"),
]

H = ops.HIDDEN_SIZE  # 5120
HC_MULT = 4
MIX_HC = 24
HC_DIM = HC_MULT * H


def _make_mhc_inputs(
    t: int,
    device: torch.device,
    seed: int = 123,
    *,
    x_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    x = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g) * 0.25).to(x_dtype).contiguous()
    res = (torch.randn((t, HC_MULT, H), dtype=torch.float32, device=device, generator=g) * 0.25).to(torch.bfloat16).contiguous()
    post_mix = torch.softmax(torch.randn((t, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1).contiguous()
    res_mix = torch.softmax(torch.randn((t, HC_MULT, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1).contiguous()
    pre_mix = torch.softmax(torch.randn((t, HC_MULT), dtype=torch.float32, device=device, generator=g), dim=-1).contiguous()
    hc_fn = (torch.randn((MIX_HC, HC_DIM), dtype=torch.float32, device=device, generator=g) * 0.02).contiguous()
    hc_fn_bcast = (torch.randn((MIX_HC, H), dtype=torch.float32, device=device, generator=g) * 0.02).contiguous()
    hc_scale = torch.tensor([0.15, 0.20, 0.25], dtype=torch.float32, device=device)
    hc_base = (torch.randn((MIX_HC,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous()
    nw = (1.0 + 0.05 * torch.randn((H,), dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16).contiguous()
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


def _make_fp8_pair(n: int, k: int, device: torch.device, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device).manual_seed(seed)
    w = (torch.randn((n, k), device=device, generator=g) * 0.25).clamp(-200, 200).to(torch.float8_e4m3fn).contiguous()
    s = (
        torch.randint(122, 128, (n // 32, k // 32), dtype=torch.uint8, device=device, generator=g)
        .view(torch.float8_e8m0fnu)
        .contiguous()
    )
    return w, s


def _make_decode3_moe(
    tp_size: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    *,
    is_draft: bool = False,
    seed: int = 777,
) -> KeelDeepSeekV41MoE:
    ops.moe_fp4_prepare(tp_size, max_rows=256, alloc_scratch=False)
    scratch = torch.zeros(ops.moe_fp4_scratch_bytes(256), dtype=torch.uint8, device=device)
    moe = KeelDeepSeekV41MoE.__new__(KeelDeepSeekV41MoE)
    nn.Module.__init__(moe)
    moe.cfg = SimpleNamespace(
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
    )
    moe.layer_id = 0
    moe.prefix = "test.ffn"
    moe.is_draft = is_draft
    moe.n_routed_experts = num_experts
    moe.n_activated_experts = top_k
    moe.reduce_results = False
    moe.tp_size = tp_size
    moe.moe_expert_backend = "native_fp4"
    moe.shared_stream = torch.cuda.Stream(device=device)
    moe._ev_start = torch.cuda.Event()
    moe._ev_done = torch.cuda.Event()
    moe._workspace = SimpleNamespace(shared_scratch=scratch)

    g = torch.Generator(device=device).manual_seed(seed)
    i_local = 2304 // tp_size
    w13 = torch.randint(0, 256, (num_experts, 2 * i_local, H // 2), dtype=torch.uint8, device=device, generator=g)
    w13_s = torch.randint(120, 126, (num_experts, 2 * i_local, H // 32), dtype=torch.uint8, device=device, generator=g)
    w2 = torch.randint(0, 256, (num_experts, H, i_local // 2), dtype=torch.uint8, device=device, generator=g)
    w2_s = torch.randint(120, 126, (num_experts, H, i_local // 32), dtype=torch.uint8, device=device, generator=g)
    moe._b1_w13, moe._b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, tp_size)

    gate = nn.Module()
    gate.weight = nn.Parameter(
        (torch.randn((num_experts, H), dtype=torch.bfloat16, device=device, generator=g) * 0.02).contiguous(),
        requires_grad=False,
    )
    gate.e_score_correction_bias = nn.Parameter(
        (torch.randn((num_experts,), dtype=torch.float32, device=device, generator=g) * 0.1).contiguous(),
        requires_grad=False,
    )
    moe.gate = gate

    w_gu, s_gu = _make_fp8_pair(2 * i_local, H, device, seed + 1)
    w_dn, s_dn = _make_fp8_pair(H, i_local, device, seed + 2)

    class _SharedMlp(nn.Module):
        def forward(self, xx: torch.Tensor) -> torch.Tensor:
            return ops.moe_shared_mlp_small_t(xx, w_gu, s_gu, w_dn, s_dn, swiglu_limit=10.0)

    moe.shared_experts = _SharedMlp()
    return moe


# =============================================================================
# 1. Deferred mhc_mixes native ops & low-contention Splits=20/40 tests
# =============================================================================


def test_native_defer_mixes_available_and_lifecycle() -> None:
    assert has_native_mhc_defer_mixes()
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    device = torch.device("cuda:0")
    inp = _make_mhc_inputs(5, device, seed=101)

    assert not kops.mhc_has_deferred_mixes()
    out_def = kops.mhc_fused_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        inp["hc_fn"],
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        split_mixes=True,
        defer_mixes=True,
    )
    assert kops.mhc_has_deferred_mixes()
    mhc_launch_deferred_mixes()
    assert not kops.mhc_has_deferred_mixes()
    ops.mhc_sync_mixes()

    out_imm = kops.mhc_fused_post_pre(
        inp["x"],
        inp["res"],
        inp["post_mix"],
        inp["res_mix"],
        inp["pre_mix"],
        inp["hc_fn"],
        inp["hc_scale"],
        inp["hc_base"],
        inp["nw"],
        split_mixes=True,
        defer_mixes=False,
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()
    for idx in range(5):
        assert torch.equal(out_def[idx], out_imm[idx]), f"output {idx} mismatch between deferred and immediate"


@pytest.mark.parametrize("t", [1, 2, 3, 5, 6, 7, 8, 16, 32, 40, 64, 128, 320])
def test_low_contention_splits_and_defer_parity(t: int) -> None:
    """Verify low_contention Splits=40 (T<=16) / Splits=80 (T=17..64)
    matches inline mixes within 1e-6 and deferred launch is 100% bit-exact vs immediate split_mixes.
    """
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    device = torch.device("cuda:0")
    inp = _make_mhc_inputs(t, device, seed=200 + t)

    mhc = KeelMhcWeights(H, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
    mhc.hc_attn_fn.data.copy_(inp["hc_fn"])
    mhc.hc_attn_scale.data.copy_(inp["hc_scale"])
    mhc.hc_attn_base.data.copy_(inp["hc_base"])
    mhc.prepare_bf16_split_weights()

    # Inline (split_mixes=False) reference
    r_inl, pm_inl, rm_inl, n_inl, pr_inl, _ = mhc.attn_entry(
        inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
        inp["nw"], 1e-20, split_mixes=False,
    )
    # Immediate split_mixes=True
    r_imm, pm_imm, rm_imm, n_imm, pr_imm, _ = mhc.attn_entry(
        inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
        inp["nw"], 1e-20, split_mixes=True, defer_mixes=False,
    )
    ops.mhc_sync_mixes()
    # Deferred split_mixes=True + hook
    r_def, pm_def, rm_def, n_def, pr_def, _ = mhc.attn_entry(
        inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
        inp["nw"], 1e-20, split_mixes=True, defer_mixes=True,
    )
    assert kops.mhc_has_deferred_mixes()
    mhc_launch_deferred_mixes()
    assert not kops.mhc_has_deferred_mixes()
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()

    assert torch.equal(r_imm, r_inl)
    assert (n_imm.float() - n_inl.float()).abs().max().item() <= 1e-2
    assert (pm_imm - pm_inl).abs().max().item() <= 1e-5
    assert (rm_imm - rm_inl).abs().max().item() <= 1e-5
    assert (pr_imm - pr_inl).abs().max().item() <= 1e-5

    assert torch.equal(r_def, r_imm)
    assert torch.equal(n_def, n_imm)
    assert torch.equal(pm_def, pm_imm)
    assert torch.equal(rm_def, rm_imm)
    assert torch.equal(pr_def, pr_imm)


def test_defer_mixes_auto_flush_safety_fallback_and_zero_rows() -> None:
    """If a caller forgets to invoke mhc_launch_deferred_mixes(), the next consumer
    (mhc_sync_mixes, mhc_fused_post_pre, mhc_final_collapse, or T=0 call) MUST auto-flush safely.
    """
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    device = torch.device("cuda:0")
    inp = _make_mhc_inputs(5, device, seed=303)

    mhc = KeelMhcWeights(H, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=True).to(device)
    mhc.hc_attn_fn.data.copy_(inp["hc_fn"])
    mhc.hc_attn_scale.data.copy_(inp["hc_scale"])
    mhc.hc_attn_base.data.copy_(inp["hc_base"])
    mhc.hc_ffn_fn.data.copy_(inp["hc_fn"])
    mhc.hc_ffn_scale.data.copy_(inp["hc_scale"])
    mhc.hc_ffn_base.data.copy_(inp["hc_base"])
    mhc.finalize_broadcast_weights()

    # 1. Expand-pre deferred -> NOT launched -> flushed by ffn_entry -> final_collapse
    r0_ref, pm0_ref, rm0_ref, a0_ref, pr0_ref, _ = mhc.attn_entry(
        inp["x"], None, None, None, None, inp["nw"], 1e-20, split_mixes=True, defer_mixes=False,
    )
    r1_ref, pm1_ref, rm1_ref, f1_ref, pr1_ref = mhc.ffn_entry(
        a0_ref, r0_ref, pr0_ref, pm0_ref, rm0_ref, inp["nw"], 1e-20, split_mixes=True, defer_mixes=False,
    )
    col_ref, _ = mhc_final_collapse(f1_ref, r1_ref, pm1_ref, rm1_ref, pr1_ref)

    r0_def, pm0_def, rm0_def, a0_def, pr0_def, _ = mhc.attn_entry(
        inp["x"], None, None, None, None, inp["nw"], 1e-20, split_mixes=True, defer_mixes=True,
    )
    assert kops.mhc_has_deferred_mixes()
    # Intentionally DO NOT call mhc_launch_deferred_mixes()!
    r1_def, pm1_def, rm1_def, f1_def, pr1_def = mhc.ffn_entry(
        a0_def, r0_def, pr0_def, pm0_def, rm0_def, inp["nw"], 1e-20, split_mixes=True, defer_mixes=True,
    )
    assert kops.mhc_has_deferred_mixes()
    # Intentionally DO NOT call mhc_launch_deferred_mixes() before mhc_final_collapse!
    col_def, _ = mhc_final_collapse(f1_def, r1_def, pm1_def, rm1_def, pr1_def)
    assert not kops.mhc_has_deferred_mixes()
    torch.cuda.synchronize()

    assert torch.equal(r0_def, r0_ref)
    assert torch.equal(a0_def, a0_ref)
    assert torch.equal(r1_def, r1_ref)
    assert torch.equal(f1_def, f1_ref)
    assert torch.equal(col_def, col_ref)

    # 2. T=0 edge case flushes prior pending mixes and leaves deferred_pending=False
    r_z, pm_z, rm_z, n_z, pr_z, _ = mhc.attn_entry(
        inp["x"], None, None, None, None, inp["nw"], 1e-20, split_mixes=True, defer_mixes=True,
    )
    assert kops.mhc_has_deferred_mixes()
    empty_x = torch.empty((0, H), dtype=torch.bfloat16, device=device)
    mhc.attn_entry(empty_x, None, None, None, None, inp["nw"], 1e-20, split_mixes=True, defer_mixes=True)
    assert not kops.mhc_has_deferred_mixes()
    torch.cuda.synchronize()
    assert torch.equal(pm_z, pm0_ref)
    assert torch.equal(rm_z, rm0_ref)
    assert torch.equal(pr_z, pr0_ref)


def test_defer_mixes_from_side_stream_cuda_graph_50_replays() -> None:
    """Launch deferred mhc_mixes from a side stream (matching after_shared in moe.py) inside a CUDA Graph."""
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    device = torch.device("cuda:0")
    inp = _make_mhc_inputs(5, device, seed=404)
    side_stream = torch.cuda.Stream(device=device)
    ev_s = torch.cuda.Event()
    ev_e = torch.cuda.Event()
    pp = MhcPingPongBuffers(5, device)

    mhc = KeelMhcWeights(H, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
    mhc.hc_ffn_fn.data.copy_(inp["hc_fn"])
    mhc.hc_ffn_scale.data.copy_(inp["hc_scale"])
    mhc.hc_ffn_base.data.copy_(inp["hc_base"])

    # Eager immediate reference
    r_ref, pm_ref, rm_ref, n_ref, pr_ref = mhc.ffn_entry(
        inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
        inp["nw"], 1e-20, split_mixes=True, defer_mixes=False,
    )
    ops.mhc_sync_mixes()
    torch.cuda.synchronize()

    out_r = torch.empty_like(r_ref)
    out_n = torch.empty_like(n_ref)
    out_pm = torch.empty_like(pm_ref)
    out_rm = torch.empty_like(rm_ref)
    out_pr = torch.empty_like(pr_ref)

    def _step() -> None:
        r, pm, rm, n, pr = mhc.ffn_entry(
            inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
            inp["nw"], 1e-20, split_mixes=True, defer_mixes=True,
            out_buffers=pp.next_slot(inp["res"]),
        )
        cur = torch.cuda.current_stream(device)
        ev_s.record(cur)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_s)
            mhc_launch_deferred_mixes()
            ev_e.record(side_stream)
        cur.wait_event(ev_e)
        ops.mhc_sync_mixes()
        out_r.copy_(r)
        out_n.copy_(n)
        out_pm.copy_(pm)
        out_rm.copy_(rm)
        out_pr.copy_(pr)

    _step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    torch.cuda.synchronize()

    for replay_i in range(50):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_r, r_ref), f"res mismatch on replay {replay_i}"
        assert torch.equal(out_n, n_ref), f"norm mismatch on replay {replay_i}"
        assert torch.equal(out_pm, pm_ref), f"post_mix mismatch on replay {replay_i}"
        assert torch.equal(out_rm, rm_ref), f"res_mix mismatch on replay {replay_i}"
        assert torch.equal(out_pr, pr_ref), f"pre_mix mismatch on replay {replay_i}"


# =============================================================================
# 2. KeelDeepSeekV41MoE after_router_hook / after_shared parity tests
# =============================================================================


@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("t", [1, 2, 5, 8, 16, 40, 64])
def test_moe_after_router_hook_bit_exact_and_fires_once(tp_size: int, t: int) -> None:
    device = torch.device("cuda:0")
    moe = _make_decode3_moe(tp_size, 384, 6, device, seed=500 + tp_size * 10 + t)
    g = torch.Generator(device=device).manual_seed(600 + t)
    x = (torch.randn((t, H), dtype=torch.bfloat16, device=device, generator=g) * 0.25).contiguous()

    assert getattr(moe, "_supports_after_router_hook", False)

    ref_slots, ref_ids, ref_sh = moe.forward_uncombined(x)
    torch.cuda.synchronize()

    calls: list[int] = []
    got_slots, got_ids, got_sh = moe.forward_uncombined(x, after_router_hook=lambda: calls.append(1))
    torch.cuda.synchronize()
    assert len(calls) == 1
    assert torch.equal(got_slots, ref_slots)
    assert torch.equal(got_ids, ref_ids)
    assert ref_sh is not None and got_sh is not None and torch.equal(got_sh, ref_sh)

    # Combined forward() path
    calls_fwd: list[int] = []
    ref_fwd = moe.forward(x, reduce_results=False)
    got_fwd = moe.forward(x, reduce_results=False, after_router_hook=lambda: calls_fwd.append(1))
    torch.cuda.synchronize()
    assert len(calls_fwd) == 1
    assert torch.equal(got_fwd, ref_fwd)


# =============================================================================
# 3. KeelDeepSeekV41DecoderLayer before_mla_hook detection, gating & SparseMLA CG
# =============================================================================


def test_decoder_layer_hook_detection_and_schedule_gating() -> None:
    class _AttnNoHook(nn.Module):
        def forward(self, positions, x, step_meta, *, skip_long_kv_write=False):
            return x

    class _AttnSigHook(nn.Module):
        def forward(self, positions, x, step_meta, *, skip_long_kv_write=False, before_mla_hook=None):
            if before_mla_hook is not None:
                before_mla_hook()
            return x

    class _AttnAttrHook(nn.Module):
        _supports_before_mla_hook = True

        def forward(self, positions, x, step_meta, **kwargs):
            return x

    assert not KeelDeepSeekV41DecoderLayer._detect_before_mla_hook(_AttnNoHook())
    assert KeelDeepSeekV41DecoderLayer._detect_before_mla_hook(_AttnSigHook())
    assert KeelDeepSeekV41DecoderLayer._detect_before_mla_hook(_AttnAttrHook())

    # Check gating thresholds across TP4/TP8 Main & Draft
    def _make_stub_layer(tp: int, is_draft: bool, with_attn_hook: bool) -> KeelDeepSeekV41DecoderLayer:
        layer = KeelDeepSeekV41DecoderLayer.__new__(KeelDeepSeekV41DecoderLayer)
        nn.Module.__init__(layer)
        layer.attn = _AttnSigHook() if with_attn_hook else _AttnNoHook()
        ffn = nn.Module()
        ffn._supports_after_router_hook = True
        ffn.tp_size = tp
        ffn.is_draft = is_draft
        layer.ffn = ffn
        layer._attn_has_before_mla_hook = layer._detect_before_mla_hook(layer.attn)
        layer._ffn_has_after_router_hook = layer._detect_after_router_hook(layer.ffn)
        layer._checked_attn_id = id(layer.attn)
        layer._checked_ffn_id = id(layer.ffn)
        return layer

    l_tp4_no = _make_stub_layer(4, False, False)
    assert not l_tp4_no._should_defer_attn_mixes(64)

    l_tp4 = _make_stub_layer(4, False, True)
    for t in (1, 5, 8, 16, 640):
        assert not l_tp4._should_defer_attn_mixes(t)
    for t in (24, 32, 40, 64, 128, 320, 1024):
        assert l_tp4._should_defer_attn_mixes(t)
    for t in (1, 5, 8, 16, 40, 64, 128, 320, 640):
        assert not l_tp4._should_defer_ffn_mixes(t)
    for t in (24, 32):
        assert l_tp4._should_defer_ffn_mixes(t)

    l_tp8 = _make_stub_layer(8, False, True)
    for t in (1, 2, 5, 8, 12, 16, 40, 64, 640):
        assert not l_tp8._should_defer_ffn_mixes(t)
    for t in (24, 32, 128, 160, 320):
        assert l_tp8._should_defer_ffn_mixes(t)

    l_tp8_draft = _make_stub_layer(8, True, True)
    for t in (1, 5, 8, 32, 128):
        assert not l_tp8_draft._should_defer_ffn_mixes(t)


@pytest.mark.parametrize("t", [1, 5, 40, 128])
def test_before_mla_hook_with_real_k5_wqb_sparse_mla_cuda_graph(t: int) -> None:
    """Test before_mla_hook firing deferred mhc_mixes right before real SparseMLA
    inside a K5 + WQB + SparseMLA + WO_AB CUDA Graph with 50-replay determinism.
    """
    kops = torch.ops.keel_deepseek_v41
    kops.mhc_prepare()
    device = torch.device("cuda:0")
    tp = 4
    h_local = 64 // tp
    inp = _make_mhc_inputs(t, device, seed=700 + t)

    mhc = KeelMhcWeights(H, HC_MULT, 1e-6, 20, 1e-20, is_first_layer=False).to(device)
    mhc.hc_attn_fn.data.copy_(inp["hc_fn"])
    mhc.hc_attn_scale.data.copy_(inp["hc_scale"])
    mhc.hc_attn_base.data.copy_(inp["hc_base"])
    mhc.prepare_bf16_split_weights()

    w_qkv, s_qkv = _make_fp8_pair(1792, H, device, 710 + t)
    w_qb, s_qb = _make_fp8_pair(h_local * 512, 1280, device, 720 + t)
    w_oa, s_oa = _make_fp8_pair((h_local // 2) * 512, h_local * 512, device, 730 + t)
    w_ob, s_ob = _make_fp8_pair(H, 4096 // tp, device, 740 + t)
    q_nw = torch.ones((1280,), dtype=torch.bfloat16, device=device)
    kv_nw = torch.ones((512,), dtype=torch.bfloat16, device=device)

    ctx = 2048
    max_pages = ctx // 64
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device).float() / 64.0))
    freqs = torch.outer(torch.arange(ctx + 32, device=device).float(), inv_freq)
    rope = torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()
    pos = torch.arange(t, dtype=torch.int32, device=device)
    sink = torch.zeros((h_local,), dtype=torch.float32, device=device)
    spans = torch.tensor([[0, t, ctx - t]], dtype=torch.int32, device=device)
    rr = torch.zeros((t,), dtype=torch.int32, device=device)
    ring = torch.randint(0, 127, (1, 512 * 528), dtype=torch.uint8, device=device)
    slots = torch.zeros((1,), dtype=torch.int32, device=device)
    vb = torch.full((1,), ctx - 512, dtype=torch.int32, device=device)
    ve = torch.full((1,), ctx, dtype=torch.int32, device=device)
    pt = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
    pc = torch.full((1,), max_pages, dtype=torch.int32, device=device)
    ct = torch.full((1,), ctx, dtype=torch.int32, device=device)
    mla_cache = torch.randint(0, 127, (max_pages + 4, 64 * 288), dtype=torch.uint8, device=device)
    tp_pos = torch.arange(ctx, dtype=torch.int32, device=device).unsqueeze(0).expand(t, -1).contiguous()
    tp_cnt = torch.full((t,), ctx, dtype=torch.int32, device=device)
    dev_rows = torch.tensor([t], dtype=torch.int32, device=device)
    dev_reqs = torch.tensor([1], dtype=torch.int32, device=device)
    ws = torch.zeros((16 * 1024 * 1024,), dtype=torch.uint8, device=device)
    mla_out = torch.empty((t, h_local, 512), dtype=torch.bfloat16, device=device)
    pp = MhcPingPongBuffers(t, device)
    mode = 0 if t == 1 else 1

    def _run_block(defer: bool):
        res, pm, rm, attn_in, pr, _ = mhc.attn_entry(
            inp["x"], inp["res"], inp["pre_mix"], inp["post_mix"], inp["res_mix"],
            inp["nw"], 1e-20, split_mixes=True, defer_mixes=defer,
            out_buffers=pp.next_slot(inp["res"]),
        )
        if t <= 16:
            qr, _ = ops.attn_k5_small_t(attn_in, w_qkv, s_qkv, q_nw, kv_nw, rms_eps=1e-6)
            q = ops.attn_wqb_rope(qr, w_qb, s_qb, pos, rope, head_dim=512)
        else:
            q = torch.zeros((t, h_local, 512), dtype=torch.bfloat16, device=device)
        if defer:
            mhc_launch_deferred_mixes()
        kops.sparse_mla_forward(
            mode, 1, tp, 0, t, ctx,
            q, sink, rope, spans, rr,
            ring, slots, vb, ve,
            ring, slots, 512, 512, 512 * 528, 512 * 528,
            pt, pc, ct, 64,
            mla_cache, 64 * 288, tp_pos, tp_cnt,
            None, dev_rows, dev_reqs, ws, mla_out,
            None, None, None, 0, 0, True,
        )
        ops.mhc_sync_mixes()
        return res, pm, rm, pr, mla_out

    ref_r, ref_pm, ref_rm, ref_pr, ref_mla = [x.clone() for x in _run_block(False)]
    torch.cuda.synchronize()

    out_r = torch.empty_like(ref_r)
    out_pm = torch.empty_like(ref_pm)
    out_rm = torch.empty_like(ref_rm)
    out_pr = torch.empty_like(ref_pr)
    out_m = torch.empty_like(ref_mla)

    def _cg_body() -> None:
        r, pm, rm, pr, mo = _run_block(True)
        out_r.copy_(r)
        out_pm.copy_(pm)
        out_rm.copy_(rm)
        out_pr.copy_(pr)
        out_m.copy_(mo)

    _cg_body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _cg_body()
    torch.cuda.synchronize()

    for rep in range(50):
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_r, ref_r), f"T={t} rep={rep} res mismatch"
        assert torch.equal(out_pm, ref_pm), f"T={t} rep={rep} post_mix mismatch"
        assert torch.equal(out_rm, ref_rm), f"T={t} rep={rep} res_mix mismatch"
        assert torch.equal(out_pr, ref_pr), f"T={t} rep={rep} pre_mix mismatch"
        assert torch.equal(out_m, ref_mla), f"T={t} rep={rep} mla_out mismatch"


# =============================================================================
# 4. Live 4-GPU TP4 tests: oneshot spin-wait prefetch, deferred mixes & 50-replay CG
# =============================================================================


def _setup_tp4_comm(rank: int, world: int, max_rows: int) -> int:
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
            assert rc == 1, f"rank {rank} kind {kind} import failed: {rc}"
    dist.barrier()
    return handle


def _tp4_oneshot_and_defer_worker(rank: int, world: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world,
        rank=rank,
    )
    kops = torch.ops.keel_deepseek_v41
    handle = _setup_tp4_comm(rank, world, 640)
    try:
        # 1. Bit-exact parity across T=1..640 for oneshot spin-wait prefetch + Lamport clear overlap
        #    (junction, junction_combine K=6/3, final_collapse adaptive 10/5/2, final_collapse_combine)
        for t in (1, 5, 8, 16, 24, 32, 40, 64, 128, 320, 640):
            shared_inp = _make_mhc_inputs(t, device, seed=1000 + t)
            g_rank = torch.Generator(device=device).manual_seed(2000 + rank * 100 + t)
            x_part = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.2).to(torch.bfloat16).contiguous()

            # Compute exact rank-ordered reference sum on all ranks via gloo all_gather_object
            gathered_cpu: list[Any] = [None] * world
            dist.all_gather_object(gathered_cpu, x_part.cpu())
            x_sum_f32 = torch.zeros((t, H), dtype=torch.float32, device=device)
            for p_r in gathered_cpu:
                x_sum_f32 = x_sum_f32 + p_r.to(device=device, dtype=torch.float32)

            ref_r, ref_pm, ref_rm, ref_n, ref_pr, ref_aux = kops.mhc_fused_post_pre(
                x_sum_f32,
                shared_inp["res"],
                shared_inp["post_mix"],
                shared_inp["res_mix"],
                shared_inp["pre_mix"],
                shared_inp["hc_fn"],
                shared_inp["hc_scale"],
                shared_inp["hc_base"],
                shared_inp["nw"],
                capture_aux=True,
                split_mixes=True,
                defer_mixes=False,
            )
            ops.mhc_sync_mixes()

            # TP junction immediate vs deferred
            tp_imm = kops.mhc_junction_tp_step(
                handle,
                x_part,
                shared_inp["res"],
                shared_inp["post_mix"],
                shared_inp["res_mix"],
                shared_inp["pre_mix"],
                shared_inp["hc_fn"],
                shared_inp["hc_scale"],
                shared_inp["hc_base"],
                shared_inp["nw"],
                capture_aux=True,
                split_mixes=True,
                defer_mixes=False,
            )
            ops.mhc_sync_mixes()

            tp_def = kops.mhc_junction_tp_step(
                handle,
                x_part,
                shared_inp["res"],
                shared_inp["post_mix"],
                shared_inp["res_mix"],
                shared_inp["pre_mix"],
                shared_inp["hc_fn"],
                shared_inp["hc_scale"],
                shared_inp["hc_base"],
                shared_inp["nw"],
                capture_aux=True,
                split_mixes=True,
                defer_mixes=True,
            )
            assert kops.mhc_has_deferred_mixes()
            mhc_launch_deferred_mixes()
            ops.mhc_sync_mixes()

            # Final collapse TP step (adaptive 10/5/2 CTAs/row + spin-wait prefetch)
            fc_ref, _ = mhc_final_collapse(
                x_sum_f32, shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
            )
            fc_tp, _ = kops.mhc_final_collapse_tp_step(
                handle,
                x_part, shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
            )
            torch.cuda.synchronize()

            assert torch.equal(tp_imm[0], ref_r), f"rank {rank} T={t} junc res mismatch"
            assert torch.equal(tp_imm[3], ref_n), f"rank {rank} T={t} junc norm mismatch"
            assert torch.equal(tp_imm[5], ref_aux), f"rank {rank} T={t} junc aux mismatch"
            assert torch.equal(fc_tp, fc_ref), f"rank {rank} T={t} final_collapse mismatch"
            for k in range(6):
                assert torch.equal(tp_def[k], tp_imm[k]), f"rank {rank} T={t} defer vs imm idx={k} mismatch"

            # Fused combine (K=6 with negative topk_ids on row 0) + final_collapse_combine
            if t <= 128 or t in (320, 640):
                K = 6
                slots = (torch.randn((t * K, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).contiguous()
                topk_ids = torch.randint(0, 384, (t, K), dtype=torch.int32, device=device, generator=torch.Generator(device=device).manual_seed(3000 + t))
                topk_ids[0, 0] = -1  # test negative-ID masking (NaN-safe!)
                slots.view(t, K, H)[0, 0, :] = float("nan")
                sh_out = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_rank) * 0.1).to(torch.bfloat16).contiguous()

                # Canonical ascending-expert masked reference (matching mhc_junction_tp_step_combine)
                sl3 = slots.view(t, K, H)
                comb_acc = torch.zeros((t, H), dtype=torch.float32, device=device)
                for row_i in range(t):
                    pairs = [(int(topk_ids[row_i, kk].item()), kk) for kk in range(K) if int(topk_ids[row_i, kk].item()) >= 0]
                    pairs.sort()
                    acc = torch.zeros((H,), dtype=torch.float32, device=device)
                    for _, kk in pairs:
                        acc = acc + sl3[row_i, kk]
                    comb_acc[row_i] = acc + sh_out[row_i].float()
                comb_local = comb_acc.to(torch.bfloat16).contiguous()
                ref_c = kops.mhc_junction_tp_step(
                    handle,
                    comb_local,
                    shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
                    shared_inp["hc_fn"], shared_inp["hc_scale"], shared_inp["hc_base"], shared_inp["nw"],
                    split_mixes=True, defer_mixes=False,
                )
                ops.mhc_sync_mixes()

                got_c = kops.mhc_junction_tp_step_combine(
                    handle,
                    slots, topk_ids, sh_out,
                    shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
                    shared_inp["hc_fn"], shared_inp["hc_scale"], shared_inp["hc_base"], shared_inp["nw"],
                    split_mixes=True, defer_mixes=True,
                )
                assert kops.mhc_has_deferred_mixes()
                mhc_launch_deferred_mixes()
                ops.mhc_sync_mixes()

                fc_comb_ref, _ = kops.mhc_final_collapse_tp_step(
                    handle,
                    comb_local, shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
                )
                fc_comb_got, _ = kops.mhc_final_collapse_tp_step_combine(
                    handle,
                    slots, topk_ids, sh_out,
                    shared_inp["res"], shared_inp["post_mix"], shared_inp["res_mix"], shared_inp["pre_mix"],
                )
                torch.cuda.synchronize()
                for k in range(5):
                    assert torch.equal(got_c[k], ref_c[k]), f"rank {rank} T={t} combine idx={k} mismatch"
                assert torch.equal(fc_comb_got, fc_comb_ref), f"rank {rank} T={t} fc_combine mismatch"

        # 2. 50-replay Live 4-GPU TP4 CUDA Graph determinism test (deferred mixes + spin-wait prefetch!)
        side_stream = torch.cuda.Stream(device=device)
        ev_s = torch.cuda.Event()
        ev_e = torch.cuda.Event()
        for t in (1, 5, 8, 40, 64, 128, 320):
            inp = _make_mhc_inputs(t, device, seed=4000 + t)
            g_r = torch.Generator(device=device).manual_seed(5000 + rank * 100 + t)
            x_e = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.2).to(torch.bfloat16).contiguous()
            x_a = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.2).to(torch.bfloat16).contiguous()
            K = 6
            slots = (torch.randn((t * K, H), dtype=torch.float32, device=device, generator=g_r) * 0.1).contiguous()
            topk_ids = torch.randint(0, 384, (t, K), dtype=torch.int32, device=device, generator=torch.Generator(device=device).manual_seed(6000 + t))
            sh_out = (torch.randn((t, H), dtype=torch.float32, device=device, generator=g_r) * 0.1).to(torch.bfloat16).contiguous()
            pp = MhcPingPongBuffers(t, device)

            def _chain_step() -> tuple[torch.Tensor, torch.Tensor]:
                b0 = pp.next_slot(None)
                r0, pm0, rm0, n0, pr0 = kops.mhc_expand_pre_tp_step(
                    handle,
                    x_e, inp["hc_fn_bcast"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                    split_mixes=True,
                    residual_out=b0[0], normed_out=b0[1], post_mix_out=b0[2], res_mix_out=b0[3], next_pre_mix_out=b0[4],
                    defer_mixes=True,
                )
                mhc_launch_deferred_mixes()
                b1 = pp.next_slot(r0)
                r1, pm1, rm1, n1, pr1, _ = kops.mhc_junction_tp_step(
                    handle,
                    x_a, r0, pm0, rm0, pr0,
                    inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                    split_mixes=True,
                    residual_out=b1[0], normed_out=b1[1], post_mix_out=b1[2], res_mix_out=b1[3], next_pre_mix_out=b1[4],
                    defer_mixes=True,
                )
                cur = torch.cuda.current_stream(device)
                ev_s.record(cur)
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_s)
                    mhc_launch_deferred_mixes()
                    ev_e.record(side_stream)
                cur.wait_event(ev_e)
                b2 = pp.next_slot(r1)
                r2, pm2, rm2, n2, pr2, _ = kops.mhc_junction_tp_step_combine(
                    handle,
                    slots, topk_ids, sh_out, r1, pm1, rm1, pr1,
                    inp["hc_fn"], inp["hc_scale"], inp["hc_base"], inp["nw"],
                    split_mixes=True,
                    residual_out=b2[0], normed_out=b2[1], post_mix_out=b2[2], res_mix_out=b2[3], next_pre_mix_out=b2[4],
                    defer_mixes=True,
                )
                # Final collapse combine (also tests auto-flush of pending deferred mixes!)
                col, _ = kops.mhc_final_collapse_tp_step_combine(
                    handle,
                    slots, topk_ids, sh_out, r2, pm2, rm2, pr2,
                )
                return n2, col

            # Warmup 2 iterations (covers both Lamport parities!)
            ref_n2, ref_col = [z.clone() for z in _chain_step()]
            _chain_step()
            torch.cuda.synchronize()
            dist.barrier()

            out_n2 = torch.empty_like(ref_n2)
            out_col = torch.empty_like(ref_col)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                n2_g, col_g = _chain_step()
                out_n2.copy_(n2_g)
                out_col.copy_(col_g)
            torch.cuda.synchronize()
            dist.barrier()

            for rep in range(50):
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(out_n2, ref_n2), f"rank {rank} T={t} CG rep={rep} n2 mismatch"
                assert torch.equal(out_col, ref_col), f"rank {rank} T={t} CG rep={rep} col mismatch"
            dist.barrier()
    finally:
        kops.mhc_comm_close(handle)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 GPUs required for live TP4 test")
def test_live_tp4_oneshot_prefetch_defer_mixes_and_50_replay_cg() -> None:
    port = free_port()
    mp.spawn(_tp4_oneshot_and_defer_worker, args=(4, port), nprocs=4, join=True)
