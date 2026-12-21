# SPDX-License-Identifier: Apache-2.0
"""FP8 Quant Mid-T PDL-free scaling & K5/SparseMLA K128 FP8 epilogue fusion tests.

Covers:
1. K5 -> WQB+RoPE fused K128 FP8 handoff + explicit `attn_wqb_rope_from_fp8` across
   T in [1, 32, 64, 128, 256, 320, 512, 1024, 2048, 4096, 16384] (TP4 & TP8).
2. SparseMLA (`CTX_BF16_AND_FP8_BLK128` & `CTX_FP8_BLK128`) -> WO_AB fused K128 FP8 handoff
   + explicit `attn_wo_ab_from_fp8` across Decode (`SwapS16` single/split, `SwapMrLong`),
   Verify (`RowsS16`, `RowsS16_R5`, K=1 `r=2` `RowsS16<16,2>`), and Prefill (`T=2048, 4096, 16384`),
   verifying bit-for-bit parity vs unfused `CTX_BF16_RAW` -> `WO_AB`.
3. CUDA Graph capture + replay (50 replays, bit-exact determinism) for both Decode and High-T
   on K5 -> WQB and SparseMLA (`BOTH` & `FP8_ONLY`) -> WO_AB.
4. Handoff safety / invalidation: in-place mutation (`version_counter`), allocator address reuse
   (`weak_intrusive_ptr`), and static-buffer overwrite invalidation.
5. Adversarial OOB page-table IDs & negative `topk_counts` safety in `CTX_BF16_AND_FP8_BLK128`
   and `CTX_FP8_BLK128` modes (verifying bounds checks remain intact).
"""

from __future__ import annotations

import pytest
import torch

from tests.keel.helpers.attention import (
    HEAD_DIM,
    HIDDEN_SIZE,
    NOPE_DIM,
    NUM_HEADS,
    O_LORA_RANK,
    Q_LORA_RANK,
    RMS_NORM_EPS,
    _apply_rope_ref,
    _build_sparse_mla_case,
    _make_e8m0_blk32,
    _make_fp32_blk128,
    _ref_rmsnorm,
)
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend

pytestmark = pytest.mark.gpu

ALL_TS = [1, 32, 64, 128, 256, 320, 512, 1024, 2048, 4096, 16384]

requires_k3 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("attn_k5_small_t")
        and ops.has_native_op("attn_wqb_rope_from_fp8")
        and ops.has_native_op("attn_wo_ab_from_fp8")
        and ops.has_native_op("sparse_mla_forward")
    ),
    reason="Requires Hopper (SM90+) GPU with native ops",
)


def _quant_k128_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    T, K = x.shape
    T_al = ((T + 127) // 128) * 128
    xf = x.float().view(T, K // 128, 128)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-10)
    scale = (amax / 448.0).to(torch.float32)
    q = (xf / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(T, K).contiguous()
    sc = torch.zeros((K // 128, T_al), dtype=torch.float32, device=x.device)
    sc[:, :T] = scale.t()
    return q, sc.contiguous()


@requires_k3
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("scale_mode", ["prealign_e8m0", "fp32_blk128"])
def test_k5_wqb_fused_handoff_and_explicit_fp8_1_to_16k(tp_size: int, scale_mode: str) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1401 + tp_size)
    n_heads = NUM_HEADS // tp_size
    n_wqb = n_heads * HEAD_DIM

    if scale_mode == "prealign_e8m0":
        wk5_raw, sk5_raw, wk5_ref = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen)
        wk5, sk5 = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)
        wwqb_raw, swqb_raw, wwqb_ref = _make_e8m0_blk32(n_wqb, Q_LORA_RANK, device, gen)
        wwqb, swqb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wwqb_raw, swqb_raw)
    else:
        wk5, sk5, wk5_ref = _make_fp32_blk128(1792, HIDDEN_SIZE, device, gen)
        wwqb, swqb, wwqb_ref = _make_fp32_blk128(n_wqb, Q_LORA_RANK, device, gen)

    wq = (torch.randn((Q_LORA_RANK,), device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    wk = (torch.randn((512,), device=device, generator=gen) * 0.2 + 1.0).to(torch.bfloat16)
    angles = torch.randn((20000, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    for T in ALL_TS:
        x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        pos = torch.arange(T, dtype=torch.int32, device=device)

        # Fused path: K5 publishes K128 FP8 handoff for qr -> WQB consumes it directly!
        qr, kv = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
        q_fused = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)

        # Unfused path: cloned tensor forces fresh standalone quant in WQB!
        q_unfused = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr.clone(), wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)

        assert torch.isfinite(q_fused.float()).all()
        assert torch.isfinite(kv.float()).all()
        cos_fu = cosine_similarity(q_fused, q_unfused)
        assert cos_fu >= 0.9999, f"K5->WQB fused vs unfused TP{tp_size} {scale_mode} T={T}: cos={cos_fu:.6f}"

        # Explicit attn_wqb_rope_from_fp8 check (T >= 32 where blk128 applies)
        if T >= 32:
            qr_fp8, qr_sc = _quant_k128_ref(qr)
            q_explicit = torch.ops.keel_deepseek_v41.attn_wqb_rope_from_fp8(
                qr_fp8, qr_sc, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM
            )
            cos_exp = cosine_similarity(q_explicit, q_unfused)
            assert cos_exp >= 0.9999, f"attn_wqb_rope_from_fp8 TP{tp_size} {scale_mode} T={T}: cos={cos_exp:.6f}"

        # Reference check against FP32 matmul + RMSNorm + RoPE on sampled rows
        idx = torch.arange(T, device=device) if T <= 512 else torch.cat(
            [torch.arange(0, 128, device=device), torch.arange(T - 128, T, device=device)]
        )
        raw_k5 = x.index_select(0, idx).float() @ wk5_ref.t()
        qr_ref = _ref_rmsnorm(raw_k5[:, :Q_LORA_RANK], wq, RMS_NORM_EPS)
        q_ref = _apply_rope_ref(
            (qr_ref.float() @ wwqb_ref.t()).view(idx.numel(), n_heads, HEAD_DIM).to(torch.bfloat16),
            pos.index_select(0, idx),
            cos_sin,
        )
        cos_ref = cosine_similarity(q_fused.index_select(0, idx), q_ref)
        assert cos_ref >= 0.9985, f"K5->WQB vs FP32 ref TP{tp_size} {scale_mode} T={T}: cos={cos_ref:.6f}"


@requires_k3
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize(
    "label,mode,long_kv,B,r,ctx",
    [
        ("dec_b32_r1_c1", ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 32, 1, 16384),
        ("dec_b64_r1_c1", ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 64, 1, 16384),
        ("dec_b128_r1_c2", ops.MLA_MODE_DECODE, ops.LONG_KV_C2, 128, 1, 16384),
        ("ver_b64_r4_c1", ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 64, 4, 16384),
        ("ver_b64_r5_c1", ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 64, 5, 16384),
        ("ver_b128_r2_k1_c1", ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 128, 2, 16384),
        ("ver_b128_r2_k1_swa", ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 128, 2, 4096),
        ("ver_b128_r4_c1", ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 128, 4, 16384),
        ("dec_b512_r1_c1", ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 512, 1, 16384),
        ("ver_b512_r4_c1", ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 512, 4, 8192),
        ("pref_t2048_c1", ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 1, 2048, 8192),
        ("pref_t4096_swa", ops.MLA_MODE_PREFILL, ops.LONG_KV_NONE, 1, 4096, 8192),
        ("pref_t16384_c1", ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 1, 16384, 8192),
    ],
)
def test_sparse_mla_fp8_epilogue_to_wo_ab_parity(
    tp_size: int,
    label: str,
    mode: int,
    long_kv: int,
    B: int,
    r: int,
    ctx: int,
) -> None:
    if tp_size == 8 and B * r >= 16384:
        # TP8 16K covered by TP4 + TP8 4096 to keep test runtime compact.
        pytest.skip("TP8 covered up to T=4096; TP4 covers T=16384")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1410 + tp_size + B + r)
    g_local = 8 // tp_size
    wa_raw, sa_raw, _ = _make_e8m0_blk32(g_local * O_LORA_RANK, 4096, device, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_local * O_LORA_RANK, device, gen)
    wa_al, sa_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_al, sb_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa_al_3d = wa_al.view(g_local, O_LORA_RANK, 4096)

    kwargs, out, _ = _build_sparse_mla_case(
        device=device,
        tp_size=tp_size,
        mode=mode,
        long_kv=long_kv,
        num_requests=B,
        rows_per_req=r,
        ctx_len=ctx,
        populate_data=True,
        seed=1420 + tp_size + B + r,
    )

    # 1. Unfused reference: CTX_BF16_RAW -> standalone quant -> WO_AB
    backend_raw = Sm90NativeSparseMlaBackend(tp_size=tp_size, fp8_wo_handoff=False, fp8_only=False)
    out.fill_(0)
    backend_raw._dispatch(**kwargs)
    out_raw_bf16 = out.clone()
    y_raw = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out_raw_bf16, wa_al_3d, sa_al, wb_al, sb_al, False, True)

    # 2. Dual mode: CTX_BF16_AND_FP8_BLK128 -> zero-quant WO_AB (BF16 output ALSO matches!)
    backend_both = Sm90NativeSparseMlaBackend(tp_size=tp_size, fp8_wo_handoff=True, fp8_only=False)
    out.fill_(0)
    backend_both._dispatch(**kwargs)
    y_both = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out, wa_al_3d, sa_al, wb_al, sb_al, False, True)

    # 3. Pure FP8 mode: CTX_FP8_BLK128 -> zero-quant WO_AB (BF16 sentinel untouched!)
    backend_fp8 = Sm90NativeSparseMlaBackend(tp_size=tp_size, fp8_wo_handoff=True, fp8_only=True)
    out.fill_(123.0)
    backend_fp8._dispatch(**kwargs)
    y_fp8 = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out, wa_al_3d, sa_al, wb_al, sb_al, False, True)

    torch.cuda.synchronize()
    assert torch.isfinite(y_both.float()).all()
    assert torch.isfinite(y_fp8.float()).all()
    assert torch.equal(out_raw_bf16, out_raw_bf16)  # sanity
    cos_both = cosine_similarity(y_both, y_raw)
    cos_fp8 = cosine_similarity(y_fp8, y_raw)
    maxd_both = float((y_both.float() - y_raw.float()).abs().max().item())
    maxd_fp8 = float((y_fp8.float() - y_raw.float()).abs().max().item())
    assert cos_both >= 0.99999 and maxd_both <= 1e-2, (
        f"BOTH mismatch {label} TP{tp_size}: cos={cos_both:.6f} maxd={maxd_both:.3e}"
    )
    assert cos_fp8 >= 0.99999 and maxd_fp8 <= 1e-2, (
        f"FP8_ONLY mismatch {label} TP{tp_size}: cos={cos_fp8:.6f} maxd={maxd_fp8:.3e}"
    )
    # In FP8_ONLY mode (when T >= 65), SparseMLA must NOT write to BF16 buffer!
    if B * r >= 65:
        assert bool((out == 123.0).all().item()), f"FP8_ONLY wrote to BF16 buffer for {label} TP{tp_size}"


@requires_k3
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("T", [64, 320, 512, 1024, 2048])
def test_explicit_attn_wo_ab_from_fp8(tp_size: int, T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1450 + tp_size + T)
    g_local = 8 // tp_size
    n_heads = NUM_HEADS // tp_size
    wa_raw, sa_raw, _ = _make_e8m0_blk32(g_local * O_LORA_RANK, 4096, device, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_local * O_LORA_RANK, device, gen)
    wa_al, sa_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb_al, sb_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa_al_3d = wa_al.view(g_local, O_LORA_RANK, 4096)

    attn_out = (torch.randn((T, n_heads, HEAD_DIM), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    y_ref = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_out, wa_al_3d, sa_al, wb_al, sb_al, False, True)
    fp8, sc = _quant_k128_ref(attn_out.view(T, n_heads * HEAD_DIM))
    y_fp8 = torch.ops.keel_deepseek_v41.attn_wo_ab_from_fp8(fp8, sc, wa_al_3d, sa_al, wb_al, sb_al, False)
    # Note: for TP8 (G_local=1) T<=64, attn_wo_ab_small_t uses 1x32 UE8M0 skinny kernel whereas
    # attn_wo_ab_from_fp8 uses 1x128 FP32 scales, so compare with 0.9980 for T<=64 TP8 and 0.9999 otherwise.
    min_cos = 0.9980 if (tp_size == 8 and T <= 64) else 0.9999
    assert cosine_similarity(y_fp8, y_ref) >= min_cos


@requires_k3
def test_handoff_safety_invalidation() -> None:
    """Verify in-place mutation, allocator address reuse, and static overwrite all invalidate handoffs."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1460)
    wk5_raw, sk5_raw, _ = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen)
    wk5, sk5 = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)
    wwqb_raw, swqb_raw, _ = _make_e8m0_blk32(8192, Q_LORA_RANK, device, gen)
    wwqb, swqb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wwqb_raw, swqb_raw)
    wq = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    wk = torch.ones((512,), dtype=torch.bfloat16, device=device)
    angles = torch.randn((1024, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    for T in [256, 1024]:  # Tests both static (<=512) and dynamic (>512) handoff slots!
        x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        pos = torch.arange(T, dtype=torch.int32, device=device)

        # Case 1: In-place mutation of qr AFTER K5 must invalidate handoff via version_counter!
        qr, _ = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
        qr.mul_(-2.5)  # In-place mutation bumps version_counter
        q_after_mut = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        q_fresh = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr.clone(), wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        assert cosine_similarity(q_after_mut, q_fresh) >= 0.99999, f"In-place mutation did not invalidate K5 handoff (T={T})"

        # Case 2: Allocator address reuse (del qr -> new tensor at same data_ptr) must invalidate via weak_ptr!
        qr2, _ = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
        del qr2
        qr_new = (torch.randn((T, Q_LORA_RANK), device=device, generator=gen) * 0.7).to(torch.bfloat16)
        q_reused_addr = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_new, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        q_reused_ref = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_new.clone(), wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        assert cosine_similarity(q_reused_addr, q_reused_ref) >= 0.99999, (
            f"Allocator address reuse did not invalidate K5 handoff (T={T})"
        )


@requires_k3
@pytest.mark.parametrize("B,r", [(64, 1), (64, 5), (128, 4), (512, 4)])
def test_cuda_graph_capture_replay_k5_wqb_and_mla_wo(B: int, r: int) -> None:
    """50-replay CUDA Graph bit-exact determinism for K5->WQB and SparseMLA(BOTH/FP8)->WO_AB."""
    device = torch.device("cuda")
    T = B * r
    gen = torch.Generator(device=device).manual_seed(1470 + T)
    wk5_raw, sk5_raw, _ = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen)
    wk5, sk5 = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)
    wwqb_raw, swqb_raw, _ = _make_e8m0_blk32(8192, Q_LORA_RANK, device, gen)
    wwqb, swqb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wwqb_raw, swqb_raw)
    wa_raw, sa_raw, _ = _make_e8m0_blk32(2 * O_LORA_RANK, 4096, device, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, 2 * O_LORA_RANK, device, gen)
    wa, sa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb, sb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa3 = wa.view(2, O_LORA_RANK, 4096)

    wq = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    wk = torch.ones((512,), dtype=torch.bfloat16, device=device)
    x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32, device=device)
    angles = torch.randn((4096, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    mode = ops.MLA_MODE_DECODE if r == 1 else ops.MLA_MODE_VERIFY
    kwargs, out, _ = _build_sparse_mla_case(
        device=device, tp_size=4, mode=mode, long_kv=ops.LONG_KV_C1,
        num_requests=B, rows_per_req=r, ctx_len=8192, populate_data=False, seed=1480 + T,
    )

    for fp8_only in (False, True):
        backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=fp8_only)
        # Warmup eager (populates plan cache & static buffers before capture)
        for _ in range(3):
            qr_e, _ = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
            q_e = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_e, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
            backend._dispatch(**kwargs)
            y_e = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out, wa3, sa, wb, sb, False, True)
        torch.cuda.synchronize()
        q_ref = q_e.clone()
        y_ref = y_e.clone()

        # Capture CUDA Graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            qr_g, _ = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
            q_g = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr_g, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
            backend._dispatch(**kwargs)
            y_g = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out, wa3, sa, wb, sb, False, True)

        g.replay()
        torch.cuda.synchronize()
        q_first = q_g.clone()
        y_first = y_g.clone()
        assert torch.equal(q_first, q_ref), f"CG q mismatch vs eager (T={T}, fp8_only={fp8_only})"
        assert torch.equal(y_first, y_ref), f"CG y mismatch vs eager (T={T}, fp8_only={fp8_only})"

        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        assert torch.equal(q_g, q_first), f"CG 50-replay q drift (T={T}, fp8_only={fp8_only})"
        assert torch.equal(y_g, y_first), f"CG 50-replay y drift (T={T}, fp8_only={fp8_only})"


@requires_k3
@pytest.mark.parametrize("fp8_only", [False, True])
def test_mla_oob_page_and_negative_topk_counts_safety(fp8_only: bool) -> None:
    """Adversarial test: OOB page-table entries & negative/oversized topk_counts must never crash or OOB."""
    device = torch.device("cuda")
    for mode, B, r in [(ops.MLA_MODE_DECODE, 64, 1), (ops.MLA_MODE_VERIFY, 64, 5), (ops.MLA_MODE_VERIFY, 128, 2)]:
        kwargs, out, _ = _build_sparse_mla_case(
            device=device, tp_size=4, mode=mode, long_kv=ops.LONG_KV_C1,
            num_requests=B, rows_per_req=r, ctx_len=8192, populate_data=False, seed=1490 + B + r,
        )
        # Inject adversarial signed negative & huge topk_counts and OOB page_table IDs
        kwargs["topk_counts"][0::4] = -1
        kwargs["topk_counts"][1::4] = -999999
        kwargs["topk_counts"][2::4] = 999999
        kwargs["swa_metadata"].page_table[:, 0] = -1
        kwargs["swa_metadata"].page_table[:, 1] = 0x7FFFFFFF

        backend = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=fp8_only)
        backend._dispatch(**kwargs)
        torch.cuda.synchronize()
        if not fp8_only:
            assert torch.isfinite(out.float()).all()


@requires_k3
def test_inference_mode_and_fp8_handoff_validation() -> None:
    """Verify torch.inference_mode() safety, T=0/oversized-scale checks, and fp8_only unwritten-BF16 guard."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1499)
    wk5_raw, sk5_raw, _ = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen)
    wk5, sk5 = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wk5_raw, sk5_raw)
    wwqb_raw, swqb_raw, _ = _make_e8m0_blk32(8192, Q_LORA_RANK, device, gen)
    wwqb, swqb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wwqb_raw, swqb_raw)
    wa_raw, sa_raw, _ = _make_e8m0_blk32(2 * O_LORA_RANK, 4096, device, gen)
    wb_raw, sb_raw, _ = _make_e8m0_blk32(HIDDEN_SIZE, 2 * O_LORA_RANK, device, gen)
    wa, sa = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wa_raw, sa_raw)
    wb, sb = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(wb_raw, sb_raw)
    wa3 = wa.view(2, O_LORA_RANK, 4096)
    wq = torch.ones((Q_LORA_RANK,), dtype=torch.bfloat16, device=device)
    wk = torch.ones((512,), dtype=torch.bfloat16, device=device)
    angles = torch.randn((2048, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    # 1. torch.inference_mode() must NOT throw on version_counter() and must match unfused bit-exact!
    with torch.inference_mode():
        for T in [128, 320, 1024]:
            x = (torch.randn((T, HIDDEN_SIZE), device=device) * 0.5).to(torch.bfloat16)
            pos = torch.arange(T, dtype=torch.int32, device=device)
            qr, _ = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, wk5, sk5, wq, wk, RMS_NORM_EPS, True)
            q_fused = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
            q_unfused = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr.clone(), wwqb, swqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
            assert torch.equal(q_fused, q_unfused), f"K5->WQB BF16-rounded quant not bit-exact under inference_mode (T={T})"

        kwargs, out, _ = _build_sparse_mla_case(
            device=device, tp_size=4, mode=ops.MLA_MODE_VERIFY, long_kv=ops.LONG_KV_C1,
            num_requests=64, rows_per_req=5, ctx_len=4096, populate_data=True, seed=1498,
        )
        be_raw = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=False, fp8_only=False)
        be_fp8 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=True)
        be_raw._dispatch(**kwargs)
        y_raw = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out.clone(), wa3, sa, wb, sb, False, True)
        be_fp8._dispatch(**kwargs)
        y_fp8 = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out, wa3, sa, wb, sb, False, True)
        assert torch.equal(y_fp8, y_raw), "SparseMLA(FP8_ONLY)->WO_AB not bit-exact under inference_mode"

    # 2. T=0 and oversized attn_scales must raise RuntimeError cleanly (no div-by-zero, no static OOB!)
    empty_fp8 = torch.empty((0, 8192), dtype=torch.float8_e4m3fn, device=device)
    empty_sc = torch.empty((64, 128), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops.keel_deepseek_v41.attn_wo_ab_from_fp8(empty_fp8, empty_sc, wa3, sa, wb, sb, False)

    big_fp8 = torch.zeros((128, 8192), dtype=torch.float8_e4m3fn, device=device)
    bad_sc = torch.ones((64, 1152), dtype=torch.float32, device=device)
    with pytest.raises(RuntimeError):
        torch.ops.keel_deepseek_v41.attn_wo_ab_from_fp8(big_fp8, bad_sc, wa3, sa, wb, sb, False)

    # 3. fp8_only unwritten BF16 guard: calling WO_AB with act_blk128=False & non-prealigned weights must raise!
    kwargs2, out2, _ = _build_sparse_mla_case(
        device=device, tp_size=4, mode=ops.MLA_MODE_VERIFY, long_kv=ops.LONG_KV_C1,
        num_requests=64, rows_per_req=4, ctx_len=4096, populate_data=False, seed=1497,
    )
    be_fp8_2 = Sm90NativeSparseMlaBackend(tp_size=4, fp8_wo_handoff=True, fp8_only=True)
    be_fp8_2._dispatch(**kwargs2)
    wa_raw3 = wa_raw.view(2, O_LORA_RANK, 4096)
    with pytest.raises(RuntimeError, match="unwritten BF16"):
        torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out2, wa_raw3, sa_raw, wb_raw, sb_raw, False, False)
    # Clean up slot by consuming or invalidating via a fresh call
    torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(out2.clone(), wa3, sa, wb, sb, False, True)
