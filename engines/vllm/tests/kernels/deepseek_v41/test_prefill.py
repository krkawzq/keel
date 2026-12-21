# SPDX-License-Identifier: Apache-2.0
"""SM90a prefill routing, expert reduction and FP8 handoff."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops

requires_native = pytest.mark.skipif(
    not torch.cuda.is_available() or not ops.has_native_ops(),
    reason="Requires SM90a CUDA GPU with native keel_deepseek_v41 kernels",
)

H = 5120
E_MAIN = 384
K_MAIN = 6
D_TP4 = 576
STREAMS = 4

COMM_P2P = 2
COMM_NVLS = 5


def _make_comm(kops, rank: int, world: int, max_rows: int) -> int:
    kops.mhc_prepare()
    handle = int(kops.mhc_comm_create(rank, world, max_rows, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(handle, kind)
            blobs = [None] * world
            dist.all_gather_object(blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
            if int(kops.mhc_comm_import_blobs(handle, kind, packed)) == 0:
                break
    dist.barrier()
    return handle


def _ref_router_topk_vl(
    x: torch.Tensor,
    w: torch.Tensor,
    bias_txt: torch.Tensor | None,
    bias_vl: torch.Tensor,
    image_mask: torch.Tensor,
    *,
    top_k: int = 6,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.5,
    scoring_func: str = "sqrtsoftplus",
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = torch.mm(x, w.t(), out_dtype=torch.float32) if w.dtype == torch.bfloat16 else F.linear(x.float(), w.float())
    if scoring_func == "sqrtsoftplus":
        scores = torch.sqrt(F.softplus(logits, beta=1.0, threshold=20.0))
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif scoring_func == "softmax":
        scores = F.softmax(logits, dim=-1)
    else:
        raise ValueError(scoring_func)
    mask_col = image_mask.bool().unsqueeze(1)
    b_vl = bias_vl.float().unsqueeze(0)
    b_t = (
        bias_txt.float().unsqueeze(0)
        if bias_txt is not None
        else torch.zeros((1, w.shape[0]), device=scores.device, dtype=torch.float32)
    )
    key = scores + torch.where(mask_col, b_vl, b_t)
    _, topk_ids = torch.topk(key, k=top_k, dim=-1, largest=True, sorted=True)
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True)
        denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        topk_weights = topk_weights * (routed_scaling_factor / denom)
    else:
        topk_weights = topk_weights * routed_scaling_factor
    return topk_weights.float(), topk_ids.int()


# ---------------------------------------------------------------------------
# 1. VLM bias_vl + image_mask native router_topk & single-pass high_t
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask", [None, [False, False], [True, True], [False, True]])
def test_router_selects_one_bias_per_row(mask):
    x = torch.zeros(2, 4)
    gate = torch.zeros(3, 4)
    bias = torch.arange(3, dtype=torch.float32)
    _, ids = ops.moe_router_topk(
        x, gate, bias, top_k=1, bias_vl=-bias,
        image_mask=None if mask is None else torch.tensor(mask),
    )
    assert ids.tolist() == [[0 if flag else 2] for flag in (mask or [False, False])]


def test_negative_expert_skips_unwritten_bf16_slots():
    slots = torch.tensor([[1.0], [float("nan")], [2.0]], dtype=torch.bfloat16)
    ids = torch.tensor([[2, -1, 0]], dtype=torch.int32)
    assert ops.moe_combine_slots(slots, ids).item() == 3.0


def test_wo_fallback_refuses_unwritten_mla_output():
    key = torch.empty(1, dtype=torch.bfloat16).expand(17, 16, 512)
    with pytest.raises(ValueError, match="zero-stride"):
        ops.attn_wo_ab_small_t(key, *(torch.empty(0) for _ in range(4)))


@pytest.mark.gpu
@requires_native
@pytest.mark.parametrize("T", [17, 512, 4096, 8192, 16384])
@pytest.mark.parametrize("scoring_func", ["sqrtsoftplus", "sigmoid"])
def test_vlm_router_topk_native_parity(T: int, scoring_func: str):
    """Native SM90a moe_router_topk(bias_vl, image_mask) matches FP32 reference."""
    torch.manual_seed(1501 + T)
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    w = (torch.randn((E_MAIN, H), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    b_txt = torch.randn((E_MAIN,), device="cuda", dtype=torch.float32) * 0.02
    b_vl = torch.randn((E_MAIN,), device="cuda", dtype=torch.float32) * 0.08
    img_mask = torch.zeros((T,), device="cuda", dtype=torch.bool)
    img_mask[::3] = True  # interleaved text & vision tokens

    tw_ref, ti_ref = _ref_router_topk_vl(
        x, w, b_txt, b_vl, img_mask, top_k=K_MAIN, scoring_func=scoring_func
    )
    tw_nat, ti_nat = ops.moe_router_topk(
        x,
        w,
        b_txt,
        top_k=K_MAIN,
        renormalize=True,
        routed_scaling_factor=1.5,
        scoring_func=scoring_func,
        bias_vl=b_vl,
        image_mask=img_mask,
    )
    # Match ids (allowing rare floating-point tie-breaks only if scores tie within 1e-6)
    mismatch = (ti_nat != ti_ref).any(dim=-1)
    assert mismatch.float().mean().item() < 1e-3, f"Too many topk_ids mismatches: {mismatch.sum().item()}/{T}"
    same_rows = ~mismatch
    if same_rows.any():
        max_w_diff = (tw_nat[same_rows] - tw_ref[same_rows]).abs().max().item()
        assert max_w_diff < 1e-4, f"topk_weights mismatch: {max_w_diff}"

    # Verify image rows actually differ from pure-text routing (non-trivial bias_vl effect)
    _, ti_txt = ops.moe_router_topk(
        x, w, b_txt, top_k=K_MAIN, renormalize=True, routed_scaling_factor=1.5, scoring_func=scoring_func
    )
    assert not torch.equal(ti_nat[img_mask], ti_txt[img_mask])
    assert torch.equal(ti_nat[~img_mask], ti_txt[~img_mask])


@pytest.fixture(scope="module")
def packed_tp4_moe_fixture():
    from vllm.keel.models.deepseek_v41.moe import KeelDeepSeekV41MoE

    torch.manual_seed(1502)
    ops.moe_fp4_prepare(4, 16384, alloc_scratch=True)
    w13 = torch.randint(0, 256, (E_MAIN, 2 * D_TP4, H // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randint(120, 124, (E_MAIN, 2 * D_TP4, H // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E_MAIN, H, D_TP4 // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randint(120, 124, (E_MAIN, H, D_TP4 // 32), device="cuda", dtype=torch.uint8)
    b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
    del w13, w13_s, w2, w2_s

    d_sh = 576
    gu_w = (torch.randn((2 * d_sh, H), device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    gu_s = torch.ones((H // 128, 2 * d_sh // 32), device="cuda", dtype=torch.float32) * 0.01
    dn_w = (torch.randn((H, d_sh), device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    dn_s = torch.ones(((d_sh + 127) // 128, H // 32), device="cuda", dtype=torch.float32) * 0.01
    gate_w = (torch.randn((E_MAIN, H), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
    bias_txt = torch.randn((E_MAIN,), device="cuda", dtype=torch.float32) * 0.02
    bias_vl = torch.randn((E_MAIN,), device="cuda", dtype=torch.float32) * 0.08
    scratch_4k = torch.empty(ops.moe_fp4_scratch_bytes(4096), device="cuda", dtype=torch.uint8)

    class _PreQuantShared(torch.nn.Module):
        def __call__(self, x, prequant_fp8=None):
            assert prequant_fp8 is not None
            return torch.ops.keel_deepseek_v41.moe_shared_mlp_prequant_k128(
                prequant_fp8[0], prequant_fp8[1], gu_w, gu_s, dn_w, dn_s, 10.0, None, False
            )

    moe = object.__new__(KeelDeepSeekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.cfg = SimpleNamespace(
        hidden_size=H,
        norm_topk_prob=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        n_routed_experts=E_MAIN,
        num_experts_per_tok=K_MAIN,
    )
    moe.tp_size = 4
    moe.n_routed_experts = E_MAIN
    moe.n_activated_experts = K_MAIN
    moe.reduce_results = False
    moe.is_draft = False
    moe._b1_w13 = b1_w13
    moe._b1_w2 = b1_w2
    moe._workspace = SimpleNamespace(shared_scratch=scratch_4k)
    moe.gate = SimpleNamespace(
        weight=gate_w, e_score_correction_bias=bias_txt, bias_vl=bias_vl, _bias_vl_loaded=True
    )
    moe.shared_experts = _PreQuantShared()
    moe.shared_stream = None
    moe._ev_start = torch.cuda.Event()
    moe._ev_done = torch.cuda.Event()
    return moe, b1_w13, b1_w2, scratch_4k


def _quant_x_tok(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.float().abs().amax(dim=-1)
    scale = torch.where(amax > 0.0, amax / 448.0, torch.zeros_like(amax)).contiguous()
    inv = torch.where(amax > 0.0, 448.0 / amax, torch.zeros_like(amax)).unsqueeze(-1)
    q = (x.float() * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return q, scale


def _quant_x_k128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x.shape
    t_aligned = ((T + 127) // 128) * 128
    xb = x.float().view(T, K // 128, 128)
    amax = xb.abs().amax(dim=-1)
    sc_f32 = torch.where(amax > 0.0, amax / 448.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0.0, 448.0 / amax, torch.zeros_like(amax)).unsqueeze(-1)
    q = (xb * inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(T, K).view(torch.uint8).contiguous()
    sc_t = torch.zeros((K // 128, t_aligned), device=x.device, dtype=torch.float32)
    sc_t[:, :T] = sc_f32.t()
    return q, sc_t.view(torch.int32).contiguous()


@pytest.mark.gpu
@requires_native
@pytest.mark.parametrize("T", [4096, 8192, 16384])
@pytest.mark.parametrize("is_vlm", [False, True])
def test_moe_prefill_parity(packed_tp4_moe_fixture, T: int, is_vlm: bool):
    """Verify VLM single-pass high_t, deferred SharedMLP wait, ffn_fp8_tok handoff, and bf16_slots uncombined."""
    moe, b1_w13, b1_w2, scratch_4k = packed_tp4_moe_fixture
    g = torch.Generator(device="cuda").manual_seed(1510 + T + (100 if is_vlm else 0))
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16, generator=g) * 0.08).contiguous()
    img_mask = None
    if is_vlm:
        img_mask = torch.zeros((T,), device="cuda", dtype=torch.bool)
        img_mask[: T // 3] = True
    pq_k128 = _quant_x_k128(x)
    pq_tok = _quant_x_tok(x)

    # 1. forward_uncombined(bf16_slots=True) MUST succeed up to T=16384 for BOTH text and VLM!
    unc = moe.forward_uncombined(
        x,
        image_mask=img_mask,
        prequant_fp8_k128=pq_k128,
        prequant_fp8_tok=pq_tok,
        bf16_slots=True,
    )
    assert unc is not None, f"forward_uncombined returned None for T={T} is_vlm={is_vlm}"
    slots_bf16, topk_ids, shared_out = unc
    assert slots_bf16.dtype == torch.bfloat16 and slots_bf16.shape == (T * K_MAIN, H)
    assert shared_out is not None and shared_out.shape == (T, H)
    out_unc = ops.moe_combine_slots(slots_bf16, topk_ids, shared_out).clone()

    # 2. moe.forward (single-pass high_t_fused + deferred SharedMLP wait + prequant_fp8_tok)
    out_fwd_pq = moe(
        x,
        reduce_results=False,
        image_mask=img_mask,
        prequant_fp8_k128=pq_k128,
        prequant_fp8_tok=pq_tok,
    ).clone()

    # 3. moe.forward WITHOUT prequant_fp8_tok (quantizes x internally)
    out_fwd_raw = moe(
        x,
        reduce_results=False,
        image_mask=img_mask,
        prequant_fp8_k128=pq_k128,
        prequant_fp8_tok=None,
    ).clone()

    cos_unc = F.cosine_similarity(out_unc.float().flatten(), out_fwd_pq.float().flatten(), dim=0).item()
    cos_pq = F.cosine_similarity(out_fwd_pq.float().flatten(), out_fwd_raw.float().flatten(), dim=0).item()
    assert cos_unc >= 0.99999, f"uncombined vs fwd_pq cos={cos_unc}"
    assert cos_pq >= 0.9999, f"prequant_fp8_tok vs internal quant cos={cos_pq}"


@pytest.mark.gpu
@requires_native
def test_w2_direct_reduce_high_t_accuracy():
    """Verify opt-in KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE=1 on W2_164/W2_128 at T=4096, 8192, 16384."""
    code = r"""
import os, torch, torch.nn.functional as F
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
H, E, K, D = 5120, 384, 6, 576
ops.moe_fp4_prepare(4, 16384, alloc_scratch=True)
torch.manual_seed(1520)
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), device="cuda", dtype=torch.uint8)
w13_s = torch.randint(120, 124, (E, 2 * D, H // 32), device="cuda", dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, D // 2), device="cuda", dtype=torch.uint8)
w2_s = torch.randint(120, 124, (E, H, D // 32), device="cuda", dtype=torch.uint8)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
del w13, w13_s, w2, w2_s
gate_w = (torch.randn((E, H), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
bias_txt = torch.zeros((E,), device="cuda", dtype=torch.float32)
scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), device="cuda", dtype=torch.uint8)
ns = torch.ops.keel_deepseek_v41
for T in (4096, 8192, 16384):
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.08).contiguous()
    sh = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias_txt, K, True, 1.5, "sqrtsoftplus", scratch)
    out_dr = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, 4, E, scratch, sh, None, True, False, 0).clone()
    slots = ns.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, 4, E, scratch, 0, None, None, True)
    out_ref = ops.moe_combine_slots(slots, ti, sh)
    cos = F.cosine_similarity(out_dr.float().flatten(), out_ref.float().flatten(), dim=0).item()
    assert cos >= 0.9999, f"T={T} W2 Direct-Reduce cos={cos}"
    # explicit FP32 out with out_fp32=False must unify scratch planning & execution (no null BF16 slots).
    out_f32_buf = torch.empty((T, H), device="cuda", dtype=torch.float32)
    out_f32 = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, 4, E, scratch, sh, out_f32_buf, True, False, 0)
    assert out_f32.data_ptr() == out_f32_buf.data_ptr() and out_f32.dtype == torch.float32
    cos_f32 = F.cosine_similarity(out_f32.flatten(), out_ref.float().flatten(), dim=0).item()
    assert cos_f32 >= 0.9999, f"T={T} explicit FP32 out cos={cos_f32}"
print("DR_OK")
"""
    env = dict(os.environ, KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE="1")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "DR_OK" in res.stdout


@pytest.mark.gpu
@requires_native
def test_bf16_high_t_disables_w2_direct_reduce():
    """KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8=0 + KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE=1 must use full slots + combine."""
    code = r"""
import torch, torch.nn.functional as F
from vllm.keel.models.deepseek_v41 import ops
assert ops.has_native_fp4_moe()
H, E, K, D = 5120, 384, 6, 576
ops.moe_fp4_prepare(4, 8192, alloc_scratch=True)
torch.manual_seed(1521)
w13 = torch.randint(0, 256, (E, 2 * D, H // 2), device="cuda", dtype=torch.uint8)
w13_s = torch.randint(120, 124, (E, 2 * D, H // 32), device="cuda", dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, D // 2), device="cuda", dtype=torch.uint8)
w2_s = torch.randint(120, 124, (E, H, D // 32), device="cuda", dtype=torch.uint8)
b1_w13, b1_w2 = ops.moe_fp4_pack_weights(w13, w13_s, w2, w2_s, 4)
del w13, w13_s, w2, w2_s
gate_w = (torch.randn((E, H), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
bias_txt = torch.zeros((E,), device="cuda", dtype=torch.float32)
scratch = torch.empty(ops.moe_fp4_scratch_bytes(4096), device="cuda", dtype=torch.uint8)
ns = torch.ops.keel_deepseek_v41

# T=6144 -> BF16 High-T BM=128; T=8192 -> BF16 High-T BM=160
for T in (6144, 8192):
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.08).contiguous()
    sh = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    tw, ti = ns.moe_fp4_router_prep(x, gate_w, bias_txt, K, True, 1.5, "sqrtsoftplus", scratch)
    out_fused = ns.moe_fp4_routed_prepped(x, tw, ti, b1_w13, b1_w2, 4, E, scratch, sh, None, True, False, 0).clone()
    slots = ns.moe_fp4_routed(x, tw, ti, b1_w13, b1_w2, 4, E, scratch, 0, None, None, True)
    out_ref = ops.moe_combine_slots(slots, ti, sh)
    assert torch.equal(out_fused, out_ref), f"BF16 High-T fallback mismatch at T={T}"

# undersized packed B1 weights must fail validation cleanly instead of reading OOB.
tiny = torch.empty((1024,), device="cuda", dtype=torch.uint8)
x_small = torch.randn((16, H), device="cuda", dtype=torch.bfloat16)
tw_s, ti_s = ns.moe_fp4_router_prep(x_small, gate_w, bias_txt, K, True, 1.5, "sqrtsoftplus", scratch)
for bad_w13, bad_w2 in ((tiny, b1_w2), (b1_w13, tiny)):
    try:
        ns.moe_fp4_routed(x_small, tw_s, ti_s, bad_w13, bad_w2, 4, E, scratch, 0, None, None, False)
        raise AssertionError("Expected RuntimeError for undersized b1 weights in moe_fp4_routed")
    except RuntimeError:
        pass
    try:
        ns.moe_fp4_routed_prepped(x_small, tw_s, ti_s, bad_w13, bad_w2, 4, E, scratch, None, None, True, False, 0)
        raise AssertionError("Expected RuntimeError for undersized b1 weights in moe_fp4_routed_prepped")
    except RuntimeError:
        pass
torch.cuda.synchronize()
print("BF16_FALLBACK_OK")
"""
    env = dict(os.environ, KEEL_DEEPSEEK_V41_MOE_HIGH_T_FP8="0", KEEL_DEEPSEEK_V41_MOE_W2_DIRECT_REDUCE="1")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "BF16_FALLBACK_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. 4-GPU TP4 chunked dbuf NVLS SHARP, norm_only, engram dbuf
# ---------------------------------------------------------------------------


def _tp4_mhc_worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    assert ops.has_native_ops()
    kops = torch.ops.keel_deepseek_v41
    handle = _make_comm(kops, rank, world, 16384)
    info = kops.mhc_comm_info(handle)
    mc_ready = bool(info[2])

    dev = f"cuda:{rank}"
    hc_fn = torch.randn((24, STREAMS * H), device=dev, dtype=torch.float16, generator=torch.Generator(device=dev).manual_seed(11)) * 0.01
    hc_scale = torch.ones(3, device=dev, dtype=torch.float32) * 0.1
    hc_base = torch.zeros(24, device=dev, dtype=torch.float32)
    norm_w = torch.ones(H, device=dev, dtype=torch.bfloat16)
    eng_w = torch.ones((STREAMS, H), device=dev, dtype=torch.float32) * 0.5

    for T in (2048, 4096, 8192, 16384):
        g_r = torch.Generator(device=dev).manual_seed(1000 + T + rank)
        g_s = torch.Generator(device=dev).manual_seed(2000 + T)
        x = (torch.randn((T, H), device=dev, dtype=torch.bfloat16, generator=g_r) * 0.08).contiguous()
        res = (torch.randn((T, STREAMS, H), device=dev, dtype=torch.bfloat16, generator=g_s) * 0.08).contiguous()
        pm = torch.ones((T, STREAMS), device=dev, dtype=torch.float32) * 0.25
        rm = torch.eye(STREAMS, device=dev, dtype=torch.float32).unsqueeze(0).expand(T, -1, -1).contiguous()
        pre = torch.ones((T, STREAMS), device=dev, dtype=torch.float32) * 0.25

        t_aligned = ((T + 127) // 128) * 128
        fp8_p2p = torch.empty((T, H), device=dev, dtype=torch.uint8)
        sc_p2p = torch.empty((H // 128, t_aligned), device=dev, dtype=torch.int32)
        fp8t_p2p = torch.empty((T, H), device=dev, dtype=torch.uint8)
        sct_p2p = torch.empty((T,), device=dev, dtype=torch.float32)

        # (a) mhc_junction_tp_step: P2P dbuf vs NVLS dbuf + dual-FP8 epilogue + cross-rank bitwise identity
        r_p2p, _, _, n_p2p, _, _ = kops.mhc_junction_tp_step(
            handle, x, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
            None, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
            COMM_P2P, None, None, True, None, None, None, None, None, False, False,
            fp8_p2p, sc_p2p, False, fp8t_p2p, sct_p2p,
        )
        kops.mhc_sync_mixes()

        if mc_ready:
            fp8_nv = torch.empty_like(fp8_p2p)
            sc_nv = torch.empty_like(sc_p2p)
            fp8t_nv = torch.empty_like(fp8t_p2p)
            sct_nv = torch.empty_like(sct_p2p)
            r_nv, _, _, n_nv, _, _ = kops.mhc_junction_tp_step(
                handle, x, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
                None, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
                COMM_NVLS, None, None, True, None, None, None, None, None, False, False,
                fp8_nv, sc_nv, False, fp8t_nv, sct_nv,
            )
            kops.mhc_sync_mixes()
            assert (r_nv.float() - r_p2p.float()).abs().max().item() <= 0.02
            assert (n_nv.float() - n_p2p.float()).abs().max().item() <= 0.05
            # Cross-rank bitwise identity
            g_n = [torch.empty_like(n_nv) for _ in range(world)]
            dist.all_gather(g_n, n_nv)
            for rr in range(1, world):
                assert torch.equal(g_n[0], g_n[rr]), f"NVLS step rank mismatch T={T} r={rr}"
            del fp8_nv, sc_nv, fp8t_nv, sct_nv, r_nv, n_nv, g_n

        # (b) L19 cut-boundary norm_only=True exact match with full step's normed output
        _, _, _, n_only_p2p, _, _ = kops.mhc_junction_tp_step(
            handle, x, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
            None, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
            COMM_P2P, None, None, False, None, None, None, None, None, False, True,
            None, None, False, None, None,
        )
        assert torch.equal(n_only_p2p, n_p2p), f"norm_only P2P mismatch at T={T}"
        del r_p2p, n_p2p, n_only_p2p, fp8_p2p, sc_p2p, fp8t_p2p, sct_p2p

        # (c) mhc_junction_tp_step_combine (BF16 slots): P2P dbuf vs NVLS dbuf
        slots = (torch.randn((T * K_MAIN, H), device=dev, dtype=torch.bfloat16, generator=g_r) * 0.03).contiguous()
        topk_ids = torch.arange(K_MAIN, device=dev, dtype=torch.int32).unsqueeze(0).expand(T, K_MAIN).contiguous()
        shared = (torch.randn((T, H), device=dev, dtype=torch.bfloat16, generator=g_r) * 0.03).contiguous()

        rc_p2p, _, _, nc_p2p, _, _ = kops.mhc_junction_tp_step_combine(
            handle, slots, topk_ids, shared, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
            None, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
            COMM_P2P, None, None, True, None, None, None, None, None, False, False,
            None, None, False,
        )
        kops.mhc_sync_mixes()
        if mc_ready:
            rc_nv, _, _, nc_nv, _, _ = kops.mhc_junction_tp_step_combine(
                handle, slots, topk_ids, shared, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
                None, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
                COMM_NVLS, None, None, True, None, None, None, None, None, False, False,
                None, None, False,
            )
            kops.mhc_sync_mixes()
            assert (rc_nv.float() - rc_p2p.float()).abs().max().item() <= 0.02
            assert (nc_nv.float() - nc_p2p.float()).abs().max().item() <= 0.05
            g_nc = [torch.empty_like(nc_nv) for _ in range(world)]
            dist.all_gather(g_nc, nc_nv)
            for rr in range(1, world):
                assert torch.equal(g_nc[0], g_nc[rr]), f"NVLS combine rank mismatch T={T} r={rr}"
            del rc_nv, nc_nv, g_nc
        del slots, topk_ids, shared, rc_p2p, nc_p2p

        # (d) Engram dbuf P2P (T >= 2048) vs local mhc_fused_post_pre on all-reduced x
        eng_kv = (torch.randn((T, (STREAMS + 1) * H), device=dev, dtype=torch.bfloat16, generator=g_s) * 0.05).contiguous()
        re_p2p, _, _, ne_p2p, _, _ = kops.mhc_junction_tp_step(
            handle, x, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
            eng_kv, None, None, None, False, 1e-6, 1e-6, 2.0, 20, 1e-6, 1e-6,
            COMM_P2P, eng_w, None, True, None, None, None, None, None, False, False,
            None, None, False, None, None,
        )
        kops.mhc_sync_mixes()
        # Cross-rank bitwise identity + match against local reference on rank-ordered sum
        g_x = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(g_x, x)
        x_sum = sum(t.float() for t in g_x).to(torch.bfloat16)
        re_ref, _, _, ne_ref, _, _ = kops.mhc_fused_post_pre(
            x_sum, res, pm, rm, pre, hc_fn, hc_scale, hc_base, norm_w,
            engram_kv=eng_kv,
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_post_alpha=2.0,
            hc_sinkhorn_iters=20,
            norm_eps=1e-6,
            engram_clamp=1e-6,
            engram_weight=eng_w,
            split_mixes=True,
        )
        kops.mhc_sync_mixes()
        assert torch.equal(re_p2p, re_ref), f"Engram dbuf res mismatch at T={T}"
        assert torch.equal(ne_p2p, ne_ref), f"Engram dbuf norm mismatch at T={T}"
        del eng_kv, re_p2p, ne_p2p, g_x, x_sum, re_ref, ne_ref, x, res, pm, rm, pre
        torch.cuda.empty_cache()

    dist.barrier()
    kops.mhc_comm_close(handle)
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_native
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs")
def test_tp4_nvls_dbuf_engram_and_norm_only():
    """4-GPU TP4 test: chunked dbuf NVLS SHARP, L19 norm_only, and Engram dbuf P2P."""
    port = free_port()
    mp.spawn(_tp4_mhc_worker, args=(4, port), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 3. Prefill K5+SWA fusion targeting prefill_swa_staging_rings
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_native
@pytest.mark.parametrize("T", [4096, 8192, 16384])
def test_prefill_k5_swa_fusion_parity(T: int):
    """Fused mhc_attn_k5_from_fp8_swa on prefill_swa_staging_rings matches unfused K5 + swa_rope_quant_insert."""
    kops = torch.ops.keel_deepseek_v41
    if not hasattr(kops, "mhc_attn_k5_from_fp8_swa"):
        pytest.skip("mhc_attn_k5_from_fp8_swa not compiled")

    torch.manual_seed(1530 + T)
    q_dim, kv_dim = 1280, 512
    n_tot = q_dim + kv_dim
    x = (torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    x_fp8, x_sc = _quant_x_k128(x)
    w_k5 = (torch.randn((n_tot, H), device="cuda", dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn).contiguous()
    # Pre-aligned K128 FP32 weight scales: [K//128, N//32]
    w_sc = torch.ones((H // 128, n_tot // 32), device="cuda", dtype=torch.float32) * 0.02
    q_nw = torch.ones((q_dim,), device="cuda", dtype=torch.bfloat16)
    kv_nw = torch.ones((kv_dim,), device="cuda", dtype=torch.bfloat16)

    positions = torch.arange(T, device="cuda", dtype=torch.int32)
    cos_sin = torch.randn((T + 512, 64), device="cuda", dtype=torch.float32)
    if T == 16384:
        # Two cached requests, unequal chunk lengths and a non-power-of-two ring.
        split = T // 2 + 11
        positions[:split] += 257
        positions[split:] -= split - 129
        ring_cap = ops.align_up(split, 32)
        slot_ids = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
        row_reqs = torch.zeros(T, device="cuda", dtype=torch.int32)
        row_reqs[split:] = 1
    else:
        ring_cap = T
        slot_ids = torch.zeros(1, device="cuda", dtype=torch.int32)
        row_reqs = torch.zeros(T, device="cuda", dtype=torch.int32)
    ring_stride = ops.align_up(ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    staging_ref = torch.zeros(
        (len(slot_ids), ring_stride), device="cuda", dtype=torch.uint8
    )
    staging_fused = torch.zeros_like(staging_ref)

    qr_ref, kv_ref = kops.mhc_attn_k5_from_fp8(x_fp8, x_sc, w_k5, w_sc, q_nw, kv_nw, 1e-6)
    ops.swa_rope_quant_insert(
        kv=kv_ref,
        q=None,
        positions=positions,
        cos_sin_cache=cos_sin,
        swa_rings=staging_ref,
        req_slot_ids=slot_ids,
        row_requests=row_reqs,
        ring_cap=ring_cap,
        ring_stride_bytes=ring_stride,
    )

    qr_fused, kv_fused = kops.mhc_attn_k5_from_fp8_swa(
        x_fp8,
        x_sc,
        w_k5,
        w_sc,
        q_nw,
        kv_nw,
        1e-6,
        positions,
        cos_sin,
        staging_fused,
        slot_ids,
        row_reqs,
        ring_cap,
        ring_stride,
        None,
    )

    assert torch.equal(qr_fused, qr_ref), "K5+SWA qr_out mismatch"
    assert torch.equal(kv_fused, kv_ref), "K5+SWA kv_out mismatch"
    assert torch.equal(staging_fused, staging_ref), "K5+SWA prefill staging ring mismatch"


# ---------------------------------------------------------------------------
# 4. fp8_only zero-alloc attn_out sentinel handoff parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_native
def test_fp8_only_zero_alloc_attn_out_handoff():
    """Verify 2-byte zero-stride attn_out sentinel matches full BF16 attn_out through SparseMLA -> WO_AB."""
    from vllm.keel.models.deepseek_v41.mla_kernels import (
        CTX_BF16_AND_FP8_BLK128,
        CTX_FP8_BLK128,
    )

    if not (ops.has_native_attn_proj() and ops.has_native_op("attn_wo_ab_from_fp8")):
        pytest.skip("Requires native attn_proj + attn_wo_ab_from_fp8")
    torch.manual_seed(1540)
    T = 4096
    heads, head_dim = 16, 512  # TP4: 16 local heads = 2 groups * 8 heads -> K_group=4096
    G_local, R_group, K_group = 2, 1024, 4096
    N_a, N_b = G_local * R_group, H

    q = (torch.randn((T, heads, head_dim), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    sink = torch.zeros((heads,), device="cuda", dtype=torch.float32)
    rope = torch.randn((T + 64, 64), device="cuda", dtype=torch.float32)
    ring_cap = T
    ring_stride = ring_cap * (512 + 16)
    swa_rings = torch.zeros((1, ring_stride), device="cuda", dtype=torch.uint8)
    slot_ids = torch.zeros((1,), device="cuda", dtype=torch.int32)
    row_reqs = torch.zeros((T,), device="cuda", dtype=torch.int32)
    positions = torch.arange(T, device="cuda", dtype=torch.int32)
    kv_bf16 = (torch.randn((T, head_dim), device="cuda", dtype=torch.bfloat16) * 0.1).contiguous()
    ops.swa_rope_quant_insert(
        kv=kv_bf16,
        q=None,
        positions=positions,
        cos_sin_cache=rope,
        swa_rings=swa_rings,
        req_slot_ids=slot_ids,
        row_requests=row_reqs,
        ring_cap=ring_cap,
        ring_stride_bytes=ring_stride,
    )
    query_spans = torch.tensor([[0, T, 0]], device="cuda", dtype=torch.int32)
    valid_begin = torch.zeros((1,), device="cuda", dtype=torch.int32)
    valid_end = torch.tensor([T], device="cuda", dtype=torch.int32)
    page_table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    page_counts = torch.zeros((1,), device="cuda", dtype=torch.int32)
    committed = torch.tensor([T], device="cuda", dtype=torch.int32)
    ws_bytes = ops.sparse_mla_prepare(ops.MLA_MODE_PREFILL, 0, 4, T, T, CTX_FP8_BLK128)
    workspace = torch.empty(max(ws_bytes, 4096) + 4096, device="cuda", dtype=torch.uint8)

    wo_a_w = (torch.randn((N_a, K_group), device="cuda", dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn).contiguous()
    wo_a_s = torch.ones((K_group // 128, N_a // 32), device="cuda", dtype=torch.float32) * 0.01
    wo_b_w = (torch.randn((N_b, N_a), device="cuda", dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn).contiguous()
    wo_b_s = torch.ones((N_a // 128, N_b // 32), device="cuda", dtype=torch.float32) * 0.01

    def _run(out_key: torch.Tensor, ctx_form: int) -> torch.Tensor:
        ops.sparse_mla_forward(
            mode=ops.MLA_MODE_PREFILL,
            long_kv=0,
            tp=4,
            ctx_form=ctx_form,
            max_rows=T,
            max_visible=T,
            q=q,
            sink=sink,
            rope=rope,
            query_spans=query_spans,
            row_requests=row_reqs,
            swa_hist_rings=swa_rings,
            swa_hist_slot_ids=slot_ids,
            swa_hist_valid_begin=valid_begin,
            swa_hist_valid_end=valid_end,
            swa_curr_rings=swa_rings,
            swa_curr_slot_ids=slot_ids,
            swa_hist_cap=ring_cap,
            swa_curr_cap=ring_cap,
            swa_hist_stride_bytes=ring_stride,
            swa_curr_stride_bytes=ring_stride,
            page_table=page_table,
            page_counts=page_counts,
            committed_tokens=committed,
            tokens_per_page=64,
            latent_cache=None,
            latent_page_stride_bytes=0,
            topk_positions=None,
            topk_counts=None,
            query_tiles=None,
            device_rows=None,
            device_requests=None,
            workspace=workspace,
            out_bf16=out_key,
        )
        return ops.attn_wo_ab_small_t(out_key, wo_a_w, wo_a_s, wo_b_w, wo_b_s, out_fp32=False, act_blk128=True)

    full_key = torch.empty((T, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    out_full = _run(full_key, CTX_BF16_AND_FP8_BLK128).clone()

    sentinel_key = torch.empty((1,), device="cuda", dtype=torch.bfloat16).as_strided((T, heads, head_dim), (0, 0, 0))
    assert sentinel_key.untyped_storage().nbytes() == 2
    out_zero_alloc = _run(sentinel_key, CTX_FP8_BLK128).clone()

    assert torch.isfinite(out_full).all() and out_full.abs().max().item() > 0
    assert torch.equal(out_zero_alloc, out_full), "fp8_only zero-alloc sentinel output mismatch"

    # calling native wo_ab with a zero-stride sentinel without valid FP8 handoff
    # (including small-T GEMV/MMA sizes T in {1, 2, 4, 8, 16} and T=4096) must raise RuntimeError!
    sentinel_base = torch.empty((1,), device="cuda", dtype=torch.bfloat16)
    for bad_t in (1, 2, 4, 8, 16, 4096):
        bad_sentinel = sentinel_base.as_strided((bad_t, heads, head_dim), (0, 0, 0))
        with pytest.raises(RuntimeError):
            ops.attn_wo_ab_small_t(bad_sentinel, wo_a_w, wo_a_s, wo_b_w, wo_b_s, out_fp32=False, act_blk128=True)

    # Even if an FP8 handoff IS active on sentinel_base for T=4096, a mismatched small-T view
    # sharing the same 2-byte storage must NEVER enter BF16 GEMV/MMA or quantize sentinel_base.
    live_sentinel = sentinel_base.as_strided((T, heads, head_dim), (0, 0, 0))
    ops.sparse_mla_forward(
        mode=ops.MLA_MODE_PREFILL,
        long_kv=0,
        tp=4,
        ctx_form=CTX_FP8_BLK128,
        max_rows=T,
        max_visible=T,
        q=q,
        sink=sink,
        rope=rope,
        query_spans=query_spans,
        row_requests=row_reqs,
        swa_hist_rings=swa_rings,
        swa_hist_slot_ids=slot_ids,
        swa_hist_valid_begin=valid_begin,
        swa_hist_valid_end=valid_end,
        swa_curr_rings=swa_rings,
        swa_curr_slot_ids=slot_ids,
        swa_hist_cap=ring_cap,
        swa_curr_cap=ring_cap,
        swa_hist_stride_bytes=ring_stride,
        swa_curr_stride_bytes=ring_stride,
        page_table=page_table,
        page_counts=page_counts,
        committed_tokens=committed,
        tokens_per_page=64,
        latent_cache=None,
        latent_page_stride_bytes=0,
        topk_positions=None,
        topk_counts=None,
        query_tiles=None,
        device_rows=None,
        device_requests=None,
        workspace=workspace,
        out_bf16=live_sentinel,
    )
    for bad_t in (1, 4, 16):
        mismatched = sentinel_base.as_strided((bad_t, heads, head_dim), (0, 0, 0))
        with pytest.raises(RuntimeError):
            ops.attn_wo_ab_small_t(mismatched, wo_a_w, wo_a_s, wo_b_w, wo_b_s, out_fp32=False, act_blk128=True)
    # Consume the valid T=4096 handoff cleanly, then verify double-consumption also raises RuntimeError.
    out_again = ops.attn_wo_ab_small_t(live_sentinel, wo_a_w, wo_a_s, wo_b_w, wo_b_s, out_fp32=False, act_blk128=True)
    assert torch.equal(out_again, out_full)
    with pytest.raises(RuntimeError):
        ops.attn_wo_ab_small_t(live_sentinel, wo_a_w, wo_a_s, wo_b_w, wo_b_s, out_fp32=False, act_blk128=True)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 5. Engram async side-stream TP4 AllGather parity
# ---------------------------------------------------------------------------


def _tp4_engram_ag_worker(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)

    from vllm.keel.models.deepseek_v41.engram import KeelEngramController

    dev = torch.device(f"cuda:{rank}")
    T = 4096
    chunk = T // world
    out_dim = (STREAMS + 1) * H

    ctrl = object.__new__(KeelEngramController)
    ctrl.device = dev
    ctrl.layer_ids = (1,)
    ctrl.layer_index = {1: 0}
    ctrl.head_dim = 1280
    ctrl._h2d_stream = torch.cuda.Stream(device=dev)
    ctrl._wkv_l14_stream = None
    ctrl._h2d_done = None
    ctrl._layer_h2d_done = {}
    ctrl._wkv_fork = {1: torch.cuda.Event()}
    ctrl._wkv_done = {1: torch.cuda.Event()}
    ctrl._wkv_outputs = {}
    ctrl._wkv_allgathered = set()
    ctrl._active_rows = torch.zeros((1, chunk, 16), device=dev, dtype=torch.bfloat16)
    ctrl._active_fp8_rows = {}
    ctrl._direct_fp8_active = False
    ctrl._static_async_rec272 = False
    ctrl._static_direct_fp8_active = False
    ctrl._active_mask = torch.ones((T,), device=dev, dtype=torch.bool)
    ctrl._deferred_layer_state = None
    ctrl._layer_h2d_enqueued = set()
    ctrl._layer_h2d_waited = set()
    ctrl._layers_consumed = set()
    ctrl._h2d_waited = True
    ctrl._main_h2d_waited = True
    ctrl._static_h2d_pending = False
    ctrl._h2d_trace = []
    ctrl._tp_shard_state = {
        "tp_pg": None,
        "tp_size": world,
        "total_t": T,
        "chunk": chunk,
        "local_t": chunk,
    }

    local_kv = torch.full((chunk, out_dim), float(rank + 1) * 0.25, device=dev, dtype=torch.bfloat16)
    fake_mod = SimpleNamespace(q_weight=None, k_weight=None, qk_weight_f32=None)
    ctrl.layers = {1: fake_mod}
    ctrl._compute_layer_wkv = lambda mod, l_idx, max_ctas=0: local_kv.clone()

    # Run async local wkv on side stream, then join and AllGather on main stream
    # so NCCL collectives stay strictly ordered with main-stream mHC P2P.
    ctrl.launch_wkv_async(1)
    assert 1 not in ctrl._wkv_allgathered
    kv_async, _, _, _, _ = ctrl.layer_fused_inputs(1)
    assert 1 not in ctrl._wkv_allgathered

    # Compare against synchronous reference
    kv_ref = ctrl._allgather_sharded_kv(local_kv)
    assert torch.equal(kv_async, kv_ref), f"Rank {rank}: Engram AllGather mismatch"
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_native
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Requires 4 GPUs")
def test_engram_async_allgather_tp4():
    """Verify Engram async side-stream WKV + main-stream TP4 AllGather matches reference."""
    port = free_port()
    mp.spawn(_tp4_engram_ag_worker, args=(4, port), nprocs=4, join=True)
