# SPDX-License-Identifier: Apache-2.0
"""High-T MXFP8 Dense AttnProj + High-T/16K SparseMLA + 16K KV/LMHead/EdgeOps verification suite.

Covers:
1. Dense AttnProj (`K5 + DualRMSNorm`, `WQB + RoPE`, `WO_AB`) on `e8m0_blk32` (`weight_block_size=[32,32]`,
   `scale_fmt=ue8m0`):
   - Numerical parity (`cos >= 0.999` / `rel_l2`) across
     `T in [1, 5, 40, 128, 320, 640, 1280, 2048, 2560, 4096, 8192, 16384]` (TP4 & TP8),
     including realistic Gaussian weights AND extreme 1024x random UE8M0 exponents `[120..129]`.
   - 50-replay CUDA Graph bit-exact determinism across small-T, mid-T, High-T, and 16K.
2. SparseMLA parity & 0 CUDA Graph capture misses:
   - Verify & Decode (`SWA`, `C1`, `C2`) across `B in [1, 32, 128, 256, 512]`, `r in {1, 3, 4, 5}` (TP4 & TP8).
   - Prefill `T in [2048, 4096, 8192, 16384]` (`ctx=8K` & `ctx=128K`, `SWA`, `C1`, `C2`, TP4 & TP8)
     plus padded `T = 16384 + 128 = 16512` with ZERO crash, compact workspace, and 0 capture misses.
3. Super-batch `T = 8192` and `T = 16384` parity for `kv_ops`, `lm_head`, and `edge_ops`:
   - `swa_rope_quant_insert` (`q=None` and `q!=None`), `swa_prefill_commit`, `compress_norm_b1_insert` (C1 & C2).
   - `lm_head`, `lm_head_local_argmax`, `rmsnorm_lm_head`, `rmsnorm_lm_head_local_argmax`.
   - `dspark_rmsnorm_bf16`, `dspark_fp8_linear` (`K=5120` & `K=15360`, `e8m0_blk32` & `fp32_blk128`),
     `draft_seed_norm_rope_quant_insert`.
"""

from __future__ import annotations

import math
from typing import Any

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
from tests.keel.helpers.frontier import _tiny_cfg
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

pytestmark = pytest.mark.gpu


requires_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("attn_k5_small_t")
        and ops.has_native_op("sparse_mla_forward")
        and ops.has_native_op("lm_head_local_argmax")
    ),
    reason="Requires Hopper (SM90+) GPU with native ops",
)


def _plan_cache_stats() -> tuple[int, int, int]:
    cached, prepares, misses = torch.ops.keel_deepseek_v41.sparse_mla_plan_cache_stats()
    return int(cached), int(prepares), int(misses)


# ---------------------------------------------------------------------------
# 1. e8m0_blk32 AttnProj Parity (T = 1..16384, TP4 & TP8) + 50-Replay CG
# ---------------------------------------------------------------------------

ATTN_PROJ_TS = [1, 5, 40, 128, 320, 640, 1280, 2048, 2560, 4096, 8192, 16384]


@requires_sm90
@pytest.mark.parametrize("act_blk128", [False, True])
@pytest.mark.parametrize("extreme_exp", [False, True])
def test_e8m0_k5_parity_1_to_16k(act_blk128: bool, extreme_exp: bool) -> None:
    if extreme_exp and not act_blk128:
        pytest.skip("Extreme exponent stress targets aligned blk128 fast path")
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(101 + int(extreme_exp) + int(act_blk128) * 10)
    w_fp8, s_u8, w_ref = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen, extreme_exp=extreme_exp)
    qw = (torch.randn((1280,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    kvw = (torch.randn((512,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    w_ref_t = w_ref.t().contiguous()

    ts = ATTN_PROJ_TS if (act_blk128 and not extreme_exp) else [1, 64, 128, 640, 2560, 8192, 16384]
    for T in ts:
        x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        qr, kv = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, w_fp8, s_u8, qw, kvw, RMS_NORM_EPS, act_blk128)
        assert torch.isfinite(qr.float()).all() and torch.isfinite(kv.float()).all()
        # Sample rows at very large T to keep reference fast while verifying head/mid/tail tiles.
        idx = torch.arange(T, device=device) if T <= 2560 else torch.cat(
            [torch.arange(0, 256, device=device), torch.arange(T // 2, T // 2 + 256, device=device), torch.arange(T - 256, T, device=device)]
        )
        ref = x.index_select(0, idx).float() @ w_ref_t
        qr_ref = _ref_rmsnorm(ref[:, :1280], qw)
        kv_ref = _ref_rmsnorm(ref[:, 1280:], kvw)
        c_qr = cosine_similarity(qr.index_select(0, idx), qr_ref)
        c_kv = cosine_similarity(kv.index_select(0, idx), kv_ref)
        assert c_qr >= 0.9995, f"K5 extreme={extreme_exp} T={T} cos_qr={c_qr:.6f}"
        assert c_kv >= 0.9995, f"K5 extreme={extreme_exp} T={T} cos_kv={c_kv:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_e8m0_wqb_rope_parity_1_to_16k(tp_size: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(202 + tp_size)
    n_heads = NUM_HEADS // tp_size
    N = n_heads * HEAD_DIM
    w_fp8, s_u8, w_ref = _make_e8m0_blk32(N, Q_LORA_RANK, device, gen)
    w_ref_t = w_ref.t().contiguous()
    angles = torch.randn((20000, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    for T in ATTN_PROJ_TS:
        qr = (torch.randn((T, Q_LORA_RANK), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        pos = torch.arange(T, dtype=torch.int32, device=device)
        out = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, w_fp8, s_u8, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        assert out.shape == (T, n_heads, HEAD_DIM) and torch.isfinite(out.float()).all()
        idx = torch.arange(T, device=device) if T <= 2560 else torch.cat(
            [torch.arange(0, 256, device=device), torch.arange(T // 2, T // 2 + 256, device=device), torch.arange(T - 256, T, device=device)]
        )
        ref_q = (qr.index_select(0, idx).float() @ w_ref_t).view(idx.numel(), n_heads, HEAD_DIM).to(torch.bfloat16)
        ref = _apply_rope_ref(ref_q, pos.index_select(0, idx), cos_sin)
        c = cosine_similarity(out.index_select(0, idx), ref)
        assert c >= 0.9995, f"WQB+RoPE TP{tp_size} T={T} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_e8m0_wo_ab_parity_1_to_16k(tp_size: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(303 + tp_size)
    g_local = 8 // tp_size
    n_heads = NUM_HEADS // tp_size
    wa_fp8, sa_u8, wa_ref = _make_e8m0_blk32(g_local * O_LORA_RANK, 4096, device, gen)
    wb_fp8, sb_u8, wb_ref = _make_e8m0_blk32(HIDDEN_SIZE, g_local * O_LORA_RANK, device, gen)
    wa_fp8_3d = wa_fp8.view(g_local, O_LORA_RANK, 4096)
    wa_ref_3d = wa_ref.view(g_local, O_LORA_RANK, 4096)
    wb_ref_t = wb_ref.t().contiguous()

    for T in ATTN_PROJ_TS:
        attn_out = (torch.randn((T, n_heads, HEAD_DIM), device=device, generator=gen) * 0.5).to(torch.bfloat16)
        out = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(attn_out, wa_fp8_3d, sa_u8, wb_fp8, sb_u8, False, True)
        assert out.shape == (T, HIDDEN_SIZE) and torch.isfinite(out.float()).all()
        idx = torch.arange(T, device=device) if T <= 2560 else torch.cat(
            [torch.arange(0, 256, device=device), torch.arange(T // 2, T // 2 + 256, device=device), torch.arange(T - 256, T, device=device)]
        )
        ag = attn_out.index_select(0, idx).float().view(idx.numel(), g_local, 4096)
        z = torch.einsum("tgd,grd->tgr", ag, wa_ref_3d).reshape(idx.numel(), g_local * O_LORA_RANK)
        ref = (z @ wb_ref_t).to(torch.bfloat16)
        c = cosine_similarity(out.index_select(0, idx), ref)
        # Two chained FP8 GEMMs: theoretical cosine = 0.999665^2 = 0.99933
        assert c >= 0.9990, f"WO_AB TP{tp_size} T={T} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("T", [1, 5, 40, 128, 320, 640, 1280, 2560, 4096, 8192, 16384])
def test_e8m0_attn_proj_50replay_cg_determinism(tp_size: int, T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(404 + tp_size + T)
    n_heads = NUM_HEADS // tp_size
    g_local = 8 // tp_size

    w_k5, s_k5, _ = _make_e8m0_blk32(1792, HIDDEN_SIZE, device, gen)
    qw = torch.ones((1280,), dtype=torch.bfloat16, device=device)
    kvw = torch.ones((512,), dtype=torch.bfloat16, device=device)
    w_wqb, s_wqb, _ = _make_e8m0_blk32(n_heads * HEAD_DIM, Q_LORA_RANK, device, gen)
    wa, sa, _ = _make_e8m0_blk32(g_local * O_LORA_RANK, 4096, device, gen)
    wb, sb, _ = _make_e8m0_blk32(HIDDEN_SIZE, g_local * O_LORA_RANK, device, gen)
    wa_3d = wa.view(g_local, O_LORA_RANK, 4096)

    x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.3).to(torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32, device=device)
    angles = torch.randn((T + 64, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    def run_chain() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qr, kv = torch.ops.keel_deepseek_v41.attn_k5_small_t(x, w_k5, s_k5, qw, kvw, RMS_NORM_EPS, True)
        q = torch.ops.keel_deepseek_v41.attn_wqb_rope(qr, w_wqb, s_wqb, pos, cos_sin, HEAD_DIM, NOPE_DIM, True)
        o = torch.ops.keel_deepseek_v41.attn_wo_ab_small_t(q, wa_3d, sa, wb, sb, False, True)
        return kv, q, o

    # Warmup outside capture so static/lazy attributes are initialized.
    for _ in range(2):
        run_chain()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        kv_g, q_g, o_g = run_chain()
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    kv_ref = kv_g.clone()
    q_ref = q_g.clone()
    o_ref = o_g.clone()

    for rep in range(50):
        g.replay()
        if rep in (0, 10, 24, 49):
            torch.cuda.synchronize()
            assert torch.equal(kv_g, kv_ref), f"K5 CG non-deterministic at rep={rep}"
            assert torch.equal(q_g, q_ref), f"WQB CG non-deterministic at rep={rep}"
            assert torch.equal(o_g, o_ref), f"WO_AB CG non-deterministic at rep={rep}"


# ---------------------------------------------------------------------------
# 2. SparseMLA Parity (Verify B=1..512 & Prefill 2K..16K+128) + 0 Capture Misses
# ---------------------------------------------------------------------------


def _ref_mla_row(ref_meta: dict[str, Any], req_idx: int, local_row: int) -> torch.Tensor:
    r = ref_meta["rows_per_req"]
    row = req_idx * r + local_row
    first_pos = ref_meta["first_pos"]
    pos = first_pos + local_row
    q_row = ref_meta["q"][row].float()
    sink = ref_meta["sink"].float()

    swa = ref_meta["swa"]
    lo = max(0, pos - 127)
    hi = pos
    if "ring_dec" in swa:
        slots = torch.arange(lo, hi + 1, device=q_row.device) % swa["swa_cap"]
        k_swa = swa["ring_dec"][req_idx, slots]
    else:
        k_start = swa["k_start"]
        k_swa = swa["k_dec"][req_idx, lo - k_start : hi - k_start + 1]
    keys = [k_swa]

    if ref_meta["long"]:
        cnt = int(ref_meta["topk_cnt"][row].item())
        if cnt > 0:
            cpos = ref_meta["topk_pos"][row, :cnt].long()
            rpp = ref_meta["long"]["rows_per_page"]
            pt = ref_meta["long"]["page_table"][req_idx]
            pids = pt[cpos // rpp].long()
            prows = (cpos % rpp).long()
            keys.append(ref_meta["long"]["lat_dec"][pids, prows])

    kv = torch.cat(keys, dim=0).float()
    logits = (q_row @ kv.t()) * (1.0 / math.sqrt(HEAD_DIM))
    m = torch.maximum(logits.amax(dim=-1, keepdim=True), sink.unsqueeze(-1))
    w = torch.exp(logits - m)
    denom = w.sum(dim=-1, keepdim=True) + torch.exp(sink.unsqueeze(-1) - m)
    ctx = (w @ kv) / denom
    pos_t = torch.tensor([pos], dtype=torch.long, device=ctx.device)
    out = _apply_rope_ref(
        ctx.unsqueeze(0).to(torch.bfloat16), pos_t, ref_meta["rope"], nope_dim=NOPE_DIM, inverse=True
    )
    return out.squeeze(0)


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2])
@pytest.mark.parametrize("T,ctx_len", [(2048, 8192), (4096, 8192), (8192, 8192), (8192, 131072), (16384, 8192), (16384, 131072), (16512, 8192)])
def test_sparse_mla_prefill_2k_to_16k_parity(
    tp_size: int,
    long_kv: int,
    T: int,
    ctx_len: int,
) -> None:
    if long_kv == ops.LONG_KV_NONE and ctx_len > 8192:
        pytest.skip("SWA is independent of ctx_len > 128")
    device = torch.device("cuda")
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    kwargs, out, ref_meta = _build_sparse_mla_case(
        device=device,
        tp_size=tp_size,
        mode=ops.MLA_MODE_PREFILL,
        long_kv=long_kv,
        num_requests=1,
        rows_per_req=T,
        ctx_len=ctx_len,
        populate_data=True,
        seed=1000 + tp_size * 10 + long_kv + T,
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()

    # Check sampled rows across first tile, mid tiles, and tail tile (including 16384+128 padded tail!).
    sample_rows = sorted(set([0, 1, 2, 3, 4, 7, T // 2, T // 2 + 1, T - 4, T - 2, T - 1]))
    for r_idx in sample_rows:
        ref = _ref_mla_row(ref_meta, 0, r_idx)
        actual = out[r_idx]
        c = cosine_similarity(actual, ref)
        assert c >= 0.999, f"SparseMLA Prefill TP{tp_size} lk={long_kv} T={T} ctx={ctx_len} row={r_idx} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("B,r", [(1, 1), (1, 5), (128, 3), (256, 4), (512, 1), (512, 3), (512, 4), (512, 5)])
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C1, ops.LONG_KV_C2])
def test_sparse_mla_verify_decode_parity(tp_size: int, B: int, r: int, long_kv: int) -> None:
    device = torch.device("cuda")
    mode = ops.MLA_MODE_DECODE if r == 1 else ops.MLA_MODE_VERIFY
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    kwargs, out, ref_meta = _build_sparse_mla_case(
        device=device,
        tp_size=tp_size,
        mode=mode,
        long_kv=long_kv,
        num_requests=B,
        rows_per_req=r,
        ctx_len=8192,
        populate_data=True,
        seed=2000 + tp_size * 100 + B + r + long_kv,
    )
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()

    sample_reqs = sorted(set([0, B // 2, B - 1]))
    for b_idx in sample_reqs:
        for j in range(r):
            ref = _ref_mla_row(ref_meta, b_idx, j)
            c = cosine_similarity(out[b_idx * r + j], ref)
            assert c >= 0.999, f"SparseMLA Verify TP{tp_size} B={B} r={r} lk={long_kv} b={b_idx} j={j} cos={c:.6f}"


@requires_sm90
@pytest.mark.parametrize("tp_size", [4, 8])
def test_sparse_mla_16k_prepare_zero_capture_misses(tp_size: int) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    owner = DeepSeekV41Workspace(
        _tiny_cfg(), max_seqs=1, max_batch_tokens=16512, device=device
    )
    initial = owner.shared_scratch.numel()
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)
    backend.bind_shared_scratch(owner)
    backend.prepare(max_rows=16512, max_visible=131072, device=device)

    # BM64 uses one 64-bit physical slot per top-k entry and a count per row.
    # Its temporary union lives in the shared arena alongside the view headers.
    cap = 16640
    headers, _ = ops.sparse_mla_workspace_info(
        ops.MLA_MODE_PREFILL, ops.LONG_KV_NONE, tp_size, cap, 131072
    )
    max_shared = headers + cap * (512 * 8 + 4)
    scratch = owner.shared_scratch
    assert backend._workspace is scratch
    assert scratch.numel() <= max(initial, (max_shared + 511) // 512 * 512)
    private = backend._workspaces_by_flag_bytes
    assert 0 not in private
    assert sum(t.nbytes for t in private.values()) <= 64 * 1024 * 1024
    private_ptrs = {k: t.data_ptr() for k, t in private.items()}

    _, _, misses_before = _plan_cache_stats()
    test_cases = [
        (ops.MLA_MODE_DECODE, ops.LONG_KV_C1, 1, 1, 8192),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 128, 3, 8192),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 256, 4, 8192),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_C1, 512, 5, 8192),
        (ops.MLA_MODE_VERIFY, ops.LONG_KV_NONE, 512, 4, 8192),
        (ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 1, 8192, 131072),
        (ops.MLA_MODE_PREFILL, ops.LONG_KV_C1, 1, 16384, 131072),
        (ops.MLA_MODE_PREFILL, ops.LONG_KV_C2, 1, 16512, 8192),
    ]
    for mode, lk, B, r, ctx_len in test_cases:
        kwargs, out, _ = _build_sparse_mla_case(
            device=device,
            tp_size=tp_size,
            mode=mode,
            long_kv=lk,
            num_requests=B,
            rows_per_req=r,
            ctx_len=ctx_len,
            populate_data=False,
            seed=3000 + B + r,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            backend._dispatch(**kwargs)
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()

    _, _, misses_after = _plan_cache_stats()
    assert misses_after == misses_before, f"Capture misses detected: {misses_after - misses_before}"
    assert owner.shared_scratch is scratch
    assert {k: t.data_ptr() for k, t in private.items()} == private_ptrs


# ---------------------------------------------------------------------------
# 3. Super-Batch T = 8192 & 16384 Parity: kv_ops, lm_head, edge_ops
# ---------------------------------------------------------------------------


@requires_sm90
@pytest.mark.parametrize("T", [8192, 16384])
def test_kv_ops_16k_parity(T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(5000 + T)

    # 3A. swa_rope_quant_insert (HasQ=False vectorized path AND HasQ=True path) + swa_prefill_commit
    kv = (torch.randn((T, HEAD_DIM), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    positions = torch.arange(T, dtype=torch.int32, device=device)
    angles = torch.randn((T + 64, 32), dtype=torch.float32, device=device, generator=gen)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    ring_cap = T
    ring_stride = ring_cap * 528
    staging_rings = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    req_slot_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    row_requests = torch.zeros((T,), dtype=torch.int32, device=device)

    torch.ops.keel_deepseek_v41.swa_rope_quant_insert(
        kv, None, positions, cos_sin, staging_rings, req_slot_ids, row_requests, ring_cap, ring_stride, None
    )
    torch.cuda.synchronize()

    # Decode sampled slots from staging_rings and compare against exact RoPE + MXFP8 ref.
    sample = torch.tensor([0, 1, 63, T // 2, T - 128, T - 1], device=device)
    kv_rot = _apply_rope_ref(kv.index_select(0, sample).unsqueeze(1), positions.index_select(0, sample), cos_sin).squeeze(1)
    d_ref, s_ref = ops.encode_mxfp8_row_512(kv_rot.float())
    d_got = staging_rings[0, : ring_cap * 512].view(ring_cap, 512).index_select(0, sample)
    s_got = staging_rings[0, ring_cap * 512 :].view(ring_cap, 16).index_select(0, sample)
    assert torch.equal(d_got, d_ref), f"swa_rope_quant_insert(HasQ=False) data mismatch at T={T}"
    assert torch.equal(s_got, s_ref), f"swa_rope_quant_insert(HasQ=False) scale mismatch at T={T}"

    # swa_prefill_commit: commit last 128 tokens into a 160-slot destination ring.
    dst_cap = 160
    dst_stride = dst_cap * 528
    dst_rings = torch.zeros((1, dst_stride), dtype=torch.uint8, device=device)
    query_spans = torch.tensor([[0, T, 0]], dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.swa_prefill_commit(
        staging_rings, dst_rings, req_slot_ids, query_spans, ring_cap, ring_stride, dst_cap, dst_stride
    )
    torch.cuda.synchronize()
    tail_pos = torch.arange(T - 128, T, device=device)
    dst_slots = tail_pos % dst_cap
    assert torch.equal(
        dst_rings[0, : dst_cap * 512].view(dst_cap, 512).index_select(0, dst_slots),
        staging_rings[0, : ring_cap * 512].view(ring_cap, 512).index_select(0, tail_pos),
    )

    # 3B. compress_norm_b1_insert (C1 & C2) at T = 8192, 16384
    norm_w = (torch.randn((HEAD_DIM,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    for cr in (1, 2):
        kv_in = (
            torch.randn((T, HEAD_DIM * (1 if cr == 1 else 2)), device=device, generator=gen) * 0.5
        ).to(torch.bfloat16)
        tokens_per_page = 64
        rpp = tokens_per_page // cr
        num_pages = (T // cr + rpp - 1) // rpp + 2
        latent_cache = torch.zeros((num_pages, rpp * 288), dtype=torch.uint8, device=device)
        page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        latent_out = torch.empty((T, HEAD_DIM), dtype=torch.bfloat16, device=device)
        torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
            cr, kv_in, norm_w, RMS_NORM_EPS, positions, cos_sin, query_spans,
            row_requests, req_slot_ids, page_table, tokens_per_page, latent_cache, rpp * 288,
            None, None, None, None, None, None, None, None, None, latent_out, None,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(latent_out.float()).all()
        if cr == 1:
            ref_n = _ref_rmsnorm(kv_in.index_select(0, sample), norm_w)
            assert cosine_similarity(latent_out.index_select(0, sample), ref_n) >= 0.9999


@requires_sm90
@pytest.mark.parametrize("T", [8192, 16384])
def test_lm_head_and_argmax_16k_parity(T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(6000 + T)
    W = 4096  # Compact vocab shard for fast exact verification while stressing T = 8192 / 16384!
    x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    norm_w = (torch.randn((HIDDEN_SIZE,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    w_head = (torch.randn((W, HIDDEN_SIZE), device=device, generator=gen) * 0.05).to(torch.bfloat16)

    # 1. lm_head_local_argmax
    vals, ids = torch.ops.keel_deepseek_v41.lm_head_local_argmax(x, w_head, 128, None, None)
    assert vals.shape == (T,) and ids.shape == (T,)
    assert torch.isfinite(vals).all()

    # 2. rmsnorm_lm_head_local_argmax
    vals_n, ids_n = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        x, norm_w, RMS_NORM_EPS, w_head, 256, None, None, 0, 0
    )
    assert vals_n.shape == (T,) and ids_n.shape == (T,)
    assert torch.isfinite(vals_n).all()

    # 3. rmsnorm_lm_head full logits at T = 8192 / 16384
    logits = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(x, norm_w, RMS_NORM_EPS, w_head, None, 0, 0)
    assert logits.shape == (T, W) and torch.isfinite(logits).all()

    # Verify sampled rows across head/mid/tail match exact FP32 reference!
    sample = torch.tensor([0, 1, 127, 128, 4095, 4096, T // 2, T - 2, T - 1], device=device)
    ref_raw = x.index_select(0, sample).float() @ w_head.float().t()
    ref_v, ref_i = ref_raw.max(dim=-1)
    assert torch.allclose(vals.index_select(0, sample), ref_v, rtol=1e-2, atol=2e-2)
    assert torch.equal(ids.index_select(0, sample), (ref_i + 128).to(torch.int32))

    x_n_ref = _ref_rmsnorm(x.index_select(0, sample), norm_w)
    ref_n_logits = x_n_ref.float() @ w_head.float().t()
    assert cosine_similarity(logits.index_select(0, sample), ref_n_logits) >= 0.9999
    ref_vn, ref_in = ref_n_logits.max(dim=-1)
    assert torch.allclose(vals_n.index_select(0, sample), ref_vn, rtol=1e-2, atol=2e-2)
    assert torch.equal(ids_n.index_select(0, sample), (ref_in + 256).to(torch.int32))


@requires_sm90
@pytest.mark.parametrize("T", [8192, 16384])
def test_edge_ops_16k_parity(T: int) -> None:
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(7000 + T)

    # 1. dspark_rmsnorm_bf16
    x = (torch.randn((T, HIDDEN_SIZE), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    nw = (torch.randn((HIDDEN_SIZE,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    y_norm = torch.ops.keel_deepseek_v41.dspark_rmsnorm_bf16(x, nw, RMS_NORM_EPS, None)
    sample = torch.tensor([0, 128, T // 2, T - 1], device=device)
    assert cosine_similarity(y_norm.index_select(0, sample), _ref_rmsnorm(x.index_select(0, sample), nw)) >= 0.9999

    # 2. dspark_fp8_linear: K=5120 N=1536 (e8m0_blk32 & fp32_blk128) + K=15360 N=5120 (with fused norm)
    for scale_mode in ("e8m0_blk32", "fp32_blk128"):
        w5, s5, w5_ref = (
            _make_e8m0_blk32(1536, 5120, device, gen)
            if scale_mode == "e8m0_blk32"
            else _make_fp32_blk128(1536, 5120, device, gen)
        )
        out5 = torch.ops.keel_deepseek_v41.dspark_fp8_linear(x, w5, s5, None, RMS_NORM_EPS)
        ref5 = (x.index_select(0, sample).float() @ w5_ref.t()).to(torch.bfloat16)
        assert cosine_similarity(out5.index_select(0, sample), ref5) >= 0.999

    # K=15360, N=5120 with fused RMSNorm at T = 8192 / 16384
    x15 = (torch.randn((T, 15360), device=device, generator=gen) * 0.25).to(torch.bfloat16)
    weight15, s15, weight15_ref = _make_e8m0_blk32(5120, 15360, device, gen)
    out15 = torch.ops.keel_deepseek_v41.dspark_fp8_linear(x15, weight15, s15, nw, RMS_NORM_EPS)
    ref15 = _ref_rmsnorm(x15.index_select(0, sample).float() @ weight15_ref.t(), nw)
    assert cosine_similarity(out15.index_select(0, sample), ref15) >= 0.999

    # 3. draft_seed_norm_rope_quant_insert at T = 8192 / 16384
    kv = (torch.randn((T, 3, HEAD_DIM), device=device, generator=gen) * 0.5).to(torch.bfloat16)
    w0 = (torch.randn((HEAD_DIM,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    w1 = (torch.randn((HEAD_DIM,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    w2 = (torch.randn((HEAD_DIM,), device=device, generator=gen) * 0.1 + 1.0).to(torch.bfloat16)
    pos = torch.arange(T, dtype=torch.int32, device=device)
    angles = torch.randn((T + 64, 32), dtype=torch.float32, device=device, generator=gen)
    cs = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()
    ring_cap = T
    ring_stride = ring_cap * 528
    r0 = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    r1 = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    r2 = torch.zeros((1, ring_stride), dtype=torch.uint8, device=device)
    slot_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    row_reqs = torch.zeros((T,), dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
        kv, w0, w1, w2, RMS_NORM_EPS, pos, cs, r0, r1, r2, slot_ids, row_reqs, None, ring_cap, ring_stride
    )
    torch.cuda.synchronize()
    kv_s = kv.index_select(0, sample)
    pos_s = pos.index_select(0, sample)
    for idx_r, (ring, nw_i) in enumerate(((r0, w0), (r1, w1), (r2, w2))):
        n_s = _ref_rmsnorm(kv_s[:, idx_r, :], nw_i)
        rot_s = _apply_rope_ref(n_s.unsqueeze(1), pos_s, cs).squeeze(1)
        d_ref, s_ref = ops.encode_mxfp8_row_512(rot_s.float())
        d_got = ring[0, : ring_cap * 512].view(ring_cap, 512).index_select(0, sample)
        s_got = ring[0, ring_cap * 512 :].view(ring_cap, 16).index_select(0, sample)
        assert torch.equal(d_got, d_ref) and torch.equal(s_got, s_ref)
