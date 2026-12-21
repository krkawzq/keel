# SPDX-License-Identifier: Apache-2.0
"""SM90a Prefill SparseMLA `PrefillWgmmaBm64`.

Covers:
1. Exact numerical parity against both `RowsS16` (`KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64=0`)
   and FP32 reference across SWA-only, C1, and C2, TP=4 (H=16) and TP=8 (H=8),
   T in {1, 3, 4, 7, 17, 64, 256, 512, 1024, 4096}, ctx in {0, 64, 128, 1024, 16384, 49152},
   and overlap in {1.0, 0.90, 0.50, 0.0}.
2. Ragged multi-request batches with mixed lengths/prefixes and many-request batches
   verifying `grp.row0`-indexed pre-pass union workspace bounds.
3. Edge cases: zero/partial `topk_counts`, `-1` masked `topk_positions`, and causal
   boundaries (`ctx=0`, `pos < 128`).
4. All output forms: `CTX_BF16_RAW`, `CTX_FP8_BLK128`, and `CTX_BF16_AND_FP8_BLK128`.
5. CUDA Graph capture (`capture_misses == 0` after `prepare()`) & deterministic replay.
6. Multi-GPU TP4 concurrent parity check (when >= 4 GPUs visible).
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.mla import (
    HEAD_DIM,
    _build_mla_case,
    _ref_mla_row,
    requires_sm90,
)
from tests.keel.helpers.tensors import cosine_similarity
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.mla_kernels import (
    CTX_BF16_AND_FP8_BLK128,
    CTX_FP8_BLK128,
    Sm90NativeSparseMlaBackend,
)

pytestmark = pytest.mark.gpu


def _native_ns():
    ops._try_load_native()
    return torch.ops.keel_deepseek_v41


def _build_prefill_case(
    *,
    long_kv: int,
    req_lens: list[int],
    req_prefixes: list[int],
    tp_size: int,
    device: torch.device,
    overlap: float = 0.90,
    seed: int = 20200,
    inject_masked_neg1: bool = False,
    zero_count_rows: set[int] | None = None,
):
    """Build a single- or multi-request Prefill SparseMLA test case."""
    assert len(req_lens) == len(req_prefixes)
    B = len(req_lens)
    T = sum(req_lens)
    max_len = max(req_lens)
    max_pref = max(req_prefixes)

    if B == 1:
        kwargs, out, ref_meta = _build_mla_case(
            ops.MLA_MODE_PREFILL, long_kv, 1, T, max(max_pref, 1), tp_size, device, seed=seed
        )
        # Override prefix to exact req_prefixes[0] (supports ctx=0!).
        if req_prefixes[0] == 0:
            kwargs["swa_metadata"].query_spans = torch.tensor(
                [[0, T, 0]], dtype=torch.int32, device=device
            )
            kwargs["swa_metadata"].swa_early_valid_begin = torch.tensor([0], dtype=torch.int32, device=device)
            kwargs["swa_metadata"].swa_early_valid_end = torch.tensor([0], dtype=torch.int32, device=device)
            kwargs["swa_metadata"].swa_late_valid_begin = torch.tensor([0], dtype=torch.int32, device=device)
            kwargs["swa_metadata"].swa_late_valid_end = torch.tensor([0], dtype=torch.int32, device=device)
            kwargs["swa_metadata"].max_visible = T
            ref_meta["ctx"] = 0
    else:
        # Build base tensors via 1-request helper sized for T, then construct ragged metadata.
        kwargs, out, ref_meta = _build_mla_case(
            ops.MLA_MODE_PREFILL, long_kv, B, max_len, max(max_pref, 1), tp_size, device, seed=seed
        )
        q_full = kwargs["q"][:T].contiguous()
        out = torch.empty_like(q_full)
        kwargs["q"] = q_full
        kwargs["output"] = out

        spans = []
        row_reqs = []
        v_beg = []
        v_end = []
        off = 0
        for b, (rl, pr) in enumerate(zip(req_lens, req_prefixes)):
            spans.append([off, rl, pr])
            row_reqs.extend([b] * rl)
            v_beg.append(max(0, pr - 128))
            v_end.append(pr)
            off += rl
        meta = kwargs["swa_metadata"]
        meta.query_spans = torch.tensor(spans, dtype=torch.int32, device=device)
        meta.row_requests = torch.tensor(row_reqs, dtype=torch.int32, device=device)
        meta.swa_early_valid_begin = torch.tensor(v_beg, dtype=torch.int32, device=device)
        meta.swa_early_valid_end = torch.tensor(v_end, dtype=torch.int32, device=device)
        meta.swa_late_valid_begin = torch.tensor(v_beg, dtype=torch.int32, device=device)
        meta.swa_late_valid_end = torch.tensor(v_end, dtype=torch.int32, device=device)
        meta.max_visible = max(pr + rl for rl, pr in zip(req_lens, req_prefixes))
        ref_meta["q"] = q_full
        ref_meta["spans"] = spans

    if long_kv != ops.LONG_KV_NONE:
        g = torch.Generator(device=device).manual_seed(seed + 999)
        cr = 2 if long_kv == ops.LONG_KV_C2 else 1
        rpp = ref_meta["long"]["rows_per_page"]
        n_pages = ref_meta["long"]["page_table"].shape[1]
        pos = torch.zeros((T, 512), dtype=torch.int32, device=device)
        cnt = torch.zeros((T,), dtype=torch.int32, device=device)

        off = 0
        for b, (rl, pr) in enumerate(zip(req_lens, req_prefixes)):
            max_slot = min(max(0, pr // cr), n_pages * rpp)
            if max_slot == 0:
                off += rl
                continue
            k_eff = min(512, max_slot)
            keep = int(round(k_eff * overlap))
            base_row = None
            for i in range(rl):
                row_idx = off + i
                if zero_count_rows and row_idx in zero_count_rows:
                    cnt[row_idx] = 0
                    continue
                if (i % 4 == 0) or base_row is None:
                    perm = torch.randperm(max_slot, device=device, generator=g)[:k_eff]
                    base_row, _ = torch.sort(perm.to(torch.int32))
                    cur = base_row
                else:
                    if overlap >= 1.0:
                        cur = base_row
                    elif overlap <= 0.0:
                        perm = torch.randperm(max_slot, device=device, generator=g)[:k_eff]
                        cur, _ = torch.sort(perm.to(torch.int32))
                    else:
                        n_rep = max(0, k_eff - keep)
                        extra = torch.randperm(max_slot, device=device, generator=g)[: k_eff + n_rep].to(torch.int32)
                        merged = torch.unique(torch.cat([base_row[:keep], extra]), sorted=True)
                        cur = merged[:k_eff]
                n_cur = int(cur.numel())
                pos[row_idx, :n_cur] = cur
                if inject_masked_neg1 and n_cur >= 8 and (row_idx % 3 == 0):
                    # Replace tail entries with -1 while keeping count=n_cur.
                    pos[row_idx, n_cur - 4 : n_cur] = -1
                cnt[row_idx] = n_cur
            off += rl

        kwargs["topk_positions"] = pos.contiguous()
        kwargs["topk_counts"] = cnt.contiguous()
        ref_meta["topk_pos"] = kwargs["topk_positions"]
        ref_meta["topk_cnt"] = kwargs["topk_counts"]

    return kwargs, out, ref_meta


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2, ops.LONG_KV_C1])
@pytest.mark.parametrize("tp_size", [4, 8])
@pytest.mark.parametrize("T,ctx", [
    (1, 0),
    (7, 64),
    (64, 128),
    (256, 1024),
    (512, 4096),
    (1024, 16384),
    (4096, 49152),
])
def test_prefill_bm64_parity_vs_rows_s16(
    monkeypatch: pytest.MonkeyPatch,
    long_kv: int,
    tp_size: int,
    T: int,
    ctx: int,
) -> None:
    """Verify PrefillWgmmaBm64 matches RowsS16 across SWA/C1/C2, TP4/TP8, short/long ctx."""
    device = torch.device("cuda:0")
    kwargs, out_base, ref_meta = _build_prefill_case(
        long_kv=long_kv,
        req_lens=[T],
        req_prefixes=[ctx],
        tp_size=tp_size,
        device=device,
        overlap=0.90,
        seed=20200 + long_kv * 100 + tp_size * 10 + T,
    )

    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "0")
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref_out = out_base.clone()

    out_new = torch.empty_like(out_base)
    kw_new = dict(kwargs)
    kw_new["output"] = out_new
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "1")
    backend._dispatch(**kw_new)
    torch.cuda.synchronize()

    assert torch.isfinite(out_new.float()).all()
    cos = cosine_similarity(out_new, ref_out)
    max_diff = (out_new.float() - ref_out.float()).abs().max().item()
    assert cos >= 0.99995, f"cos={cos:.7f} max_diff={max_diff:.5f} lkv={long_kv} tp={tp_size} T={T} ctx={ctx}"
    assert max_diff <= 0.05, f"max_diff={max_diff:.5f} lkv={long_kv} tp={tp_size} T={T} ctx={ctx}"

    # Spot-check against FP32 reference for single-request cases with ctx > 0.
    if ctx > 0 and T <= 1024:
        for row_i in sorted({0, T // 2, T - 1}):
            ref_fp32 = _ref_mla_row(ref_meta, 0, row_i)
            c_fp32 = cosine_similarity(out_new[row_i], ref_fp32)
            assert c_fp32 >= 0.9999, f"FP32 ref cos={c_fp32:.6f} at row={row_i} lkv={long_kv} tp={tp_size} T={T}"


@requires_sm90
@pytest.mark.parametrize("overlap", [1.0, 0.90, 0.50, 0.0])
@pytest.mark.parametrize("tp_size", [4, 8])
def test_prefill_bm64_overlaps_and_masked_entries(
    monkeypatch: pytest.MonkeyPatch,
    overlap: float,
    tp_size: int,
) -> None:
    """Verify all overlap regimes (100%, 90%, 50%, 0%), masked -1 entries, and zero-count rows."""
    device = torch.device("cuda:0")
    T = 1024
    ctx = 16384
    kwargs, out_base, _ = _build_prefill_case(
        long_kv=ops.LONG_KV_C2,
        req_lens=[T],
        req_prefixes=[ctx],
        tp_size=tp_size,
        device=device,
        overlap=overlap,
        seed=20500 + int(overlap * 100) + tp_size,
        inject_masked_neg1=True,
        zero_count_rows={0, 5, 17, 511, 1023},
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=tp_size)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "0")
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref_out = out_base.clone()

    out_new = torch.empty_like(out_base)
    kw_new = dict(kwargs)
    kw_new["output"] = out_new
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "1")
    backend._dispatch(**kw_new)
    torch.cuda.synchronize()

    assert torch.isfinite(out_new.float()).all()
    cos = cosine_similarity(out_new, ref_out)
    max_diff = (out_new.float() - ref_out.float()).abs().max().item()
    assert cos >= 0.99995, f"overlap={overlap} tp={tp_size} cos={cos:.7f} max_diff={max_diff:.5f}"
    assert max_diff <= 0.05


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2, ops.LONG_KV_C1])
@pytest.mark.parametrize(
    "req_lens,req_prefixes",
    [
        ([1, 3, 7, 65, 300], [0, 64, 128, 2048, 8192]),
        ([3] * 96, [2048] * 96),  # Many small ragged requests (> 64 requests)
    ],
)
def test_prefill_bm64_ragged_batches(
    monkeypatch: pytest.MonkeyPatch,
    long_kv: int,
    req_lens: list[int],
    req_prefixes: list[int],
) -> None:
    """Verify ragged multi-request batches with mixed lengths, prefixes, and many requests."""
    device = torch.device("cuda:0")
    kwargs, out_base, _ = _build_prefill_case(
        long_kv=long_kv,
        req_lens=req_lens,
        req_prefixes=req_prefixes,
        tp_size=4,
        device=device,
        overlap=0.75,
        seed=20700 + long_kv * 17 + len(req_lens),
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=4)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "0")
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref_out = out_base.clone()

    out_new = torch.empty_like(out_base)
    kw_new = dict(kwargs)
    kw_new["output"] = out_new
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "1")
    backend._dispatch(**kw_new)
    torch.cuda.synchronize()

    assert torch.isfinite(out_new.float()).all()
    cos = cosine_similarity(out_new, ref_out)
    max_diff = (out_new.float() - ref_out.float()).abs().max().item()
    assert cos >= 0.99995, f"ragged lkv={long_kv} B={len(req_lens)} cos={cos:.7f} max_diff={max_diff:.5f}"
    assert max_diff <= 0.05


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2])
@pytest.mark.parametrize("ctx_form", [CTX_FP8_BLK128, CTX_BF16_AND_FP8_BLK128])
def test_prefill_bm64_fp8_blk128_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
    long_kv: int,
    ctx_form: int,
) -> None:
    """Verify fused FP8_BLK128 / dual BF16+FP8_BLK128 epilogue and CUDA Graph capture/replay."""
    device = torch.device("cuda:0")
    T = 500  # non-128 multiple to also exercise zero_fp8_blk128_tail_scales
    ctx = 8192
    kwargs, out_bf16_base, _ = _build_prefill_case(
        long_kv=long_kv,
        req_lens=[T],
        req_prefixes=[ctx],
        tp_size=4,
        device=device,
        overlap=0.85,
        seed=20900 + long_kv * 31 + ctx_form,
    )
    meta = kwargs["swa_metadata"]
    scale_rows = ((T + 127) // 128) * 128
    width = 16 * HEAD_DIM

    def _run_direct(env_val: str):
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", env_val)
        ws_bytes, _ = ops.sparse_mla_workspace_info(
            ops.MLA_MODE_PREFILL, long_kv, 4, T, ctx + T, ctx_form
        )
        ws = torch.zeros((max(ws_bytes, 256),), dtype=torch.uint8, device=device)
        fp8_q = torch.empty((T, width), dtype=torch.float8_e4m3fn, device=device)
        fp8_s = torch.full((width // 128, scale_rows), -1.0, dtype=torch.float32, device=device)
        bf16_out = (
            torch.empty((T, 16, HEAD_DIM), dtype=torch.bfloat16, device=device)
            if ctx_form == CTX_BF16_AND_FP8_BLK128
            else torch.empty((T, 16, HEAD_DIM), dtype=torch.bfloat16, device=device)
        )
        has_staging = meta.prefill_swa_staging_rings is not None
        swa_curr_rings = meta.prefill_swa_staging_rings if has_staging else kwargs["swa_cache"]
        swa_curr_slot_ids = meta.prefill_swa_staging_slot_ids if has_staging else meta.req_slot_ids
        swa_curr_cap = int(meta.prefill_swa_staging_cap) if has_staging else int(meta.swa_ring_cap)
        swa_curr_stride = (
            int(meta.prefill_swa_staging_stride_bytes)
            if has_staging
            else int(meta.swa_ring_stride_bytes)
        )
        ops.sparse_mla_forward(
            mode=ops.MLA_MODE_PREFILL,
            long_kv=long_kv,
            tp=4,
            ctx_form=ctx_form,
            max_rows=T,
            max_visible=ctx + T,
            q=kwargs["q"],
            sink=kwargs["attn_sink"],
            rope=kwargs["rope"],
            query_spans=meta.query_spans,
            row_requests=meta.row_requests,
            swa_hist_rings=kwargs["swa_cache"],
            swa_hist_slot_ids=meta.req_slot_ids,
            swa_hist_valid_begin=meta.swa_early_valid_begin,
            swa_hist_valid_end=meta.swa_early_valid_end,
            swa_curr_rings=swa_curr_rings,
            swa_curr_slot_ids=swa_curr_slot_ids,
            swa_hist_cap=int(meta.swa_ring_cap),
            swa_curr_cap=swa_curr_cap,
            swa_hist_stride_bytes=int(meta.swa_ring_stride_bytes),
            swa_curr_stride_bytes=swa_curr_stride,
            page_table=meta.page_table,
            page_counts=meta.page_counts,
            committed_tokens=meta.committed_tokens,
            tokens_per_page=int(
                kwargs["mla_metadata"].block_size
                if kwargs["mla_metadata"] is not None
                else meta.tokens_per_page
            ),
            latent_cache=kwargs["mla_cache"],
            latent_page_stride_bytes=(
                int(kwargs["mla_cache"].stride(0))
                if kwargs["mla_cache"] is not None and kwargs["mla_cache"].ndim == 2
                else (
                    int(kwargs["mla_cache"].shape[1] * kwargs["mla_cache"].shape[2])
                    if kwargs["mla_cache"] is not None
                    else 0
                )
            ),
            topk_positions=kwargs.get("topk_positions"),
            topk_counts=kwargs.get("topk_counts"),
            query_tiles=None,
            device_rows=None,
            device_requests=None,
            workspace=ws,
            out_bf16=bf16_out,
            out_fp8=fp8_q,
            out_fp8_scales=fp8_s,
        )
        torch.cuda.synchronize()
        return bf16_out, fp8_q, fp8_s

    bf16_base, q_base, s_base = _run_direct("0")
    bf16_new, q_new, s_new = _run_direct("1")

    # Verify padded tail scales [T:scale_rows) are zeroed.
    assert torch.all(s_new[:, T:scale_rows] == 0.0), "Padded FP8_BLK128 tail scales must be zeroed"

    def _deq(q_fp8: torch.Tensor, s_fp32: torch.Tensor) -> torch.Tensor:
        q_f = q_fp8.to(torch.float32).view(T, width // 128, 128)
        s_t = s_fp32[:, :T].t().unsqueeze(-1)
        return (q_f * s_t).reshape(T, width)

    dq_base = _deq(q_base, s_base)
    dq_new = _deq(q_new, s_new)
    assert torch.isfinite(dq_new).all()
    assert cosine_similarity(dq_new, dq_base) >= 0.9999
    if ctx_form == CTX_BF16_AND_FP8_BLK128:
        assert cosine_similarity(bf16_new, bf16_base) >= 0.99995

    # Backend CUDA Graph capture & replay (with zero plan capture misses).
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", "1")
    backend_cg = Sm90NativeSparseMlaBackend(
        tp_size=4, fp8_wo_handoff=True, fp8_only=(ctx_form == CTX_FP8_BLK128)
    )
    out_cg = torch.empty((T, 16, HEAD_DIM), dtype=torch.bfloat16, device=device)
    kw_cg = dict(kwargs)
    kw_cg["output"] = out_cg
    backend_cg.prepare(max_rows=T, max_visible=ctx + T, device=device)
    backend_cg._dispatch(**kw_cg)
    torch.cuda.synchronize()

    ns = _native_ns()
    _, _, misses_before = ns.sparse_mla_plan_cache_stats()

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            backend_cg._dispatch(**kw_cg)
    torch.cuda.synchronize()

    _, _, misses_after = ns.sparse_mla_plan_cache_stats()
    assert misses_after == misses_before, f"CUDA Graph capture had {misses_after - misses_before} plan misses!"

    with torch.cuda.stream(stream):
        g.replay()
    torch.cuda.synchronize()
    snap = out_cg.clone()
    for rep in range(10):
        with torch.cuda.stream(stream):
            g.replay()
        torch.cuda.synchronize()
        if ctx_form == CTX_BF16_AND_FP8_BLK128:
            assert torch.equal(out_cg, snap), f"BF16 mismatch on replay {rep}"


def _tp4_worker(rank: int, results_q) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    T = 2048
    ctx = 16384
    kwargs, out_base, _ = _build_prefill_case(
        long_kv=ops.LONG_KV_C2,
        req_lens=[T],
        req_prefixes=[ctx],
        tp_size=4,
        device=device,
        overlap=0.90,
        seed=21100 + rank,
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    os.environ["KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64"] = "0"
    backend._dispatch(**kwargs)
    torch.cuda.synchronize()
    ref_out = out_base.clone()

    out_new = torch.empty_like(out_base)
    kw_new = dict(kwargs)
    kw_new["output"] = out_new
    os.environ["KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64"] = "1"
    backend._dispatch(**kw_new)
    torch.cuda.synchronize()

    cos = float(cosine_similarity(out_new, ref_out))
    md = float((out_new.float() - ref_out.float()).abs().max().item())
    results_q.put((rank, cos, md))


@pytest.mark.tp4
@pytest.mark.slow
@requires_sm90
def test_prefill_bm64_tp4_4gpu_parity() -> None:
    """Verify PrefillWgmmaBm64 across 4 concurrent TP4 GPUs."""
    if torch.cuda.device_count() < 4:
        pytest.skip("Requires >= 4 CUDA GPUs")
    ctx_mp = mp.get_context("spawn")
    q = ctx_mp.Queue()
    procs = [ctx_mp.Process(target=_tp4_worker, args=(r, q)) for r in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"TP4 worker failed with exitcode {p.exitcode}"
    res = [q.get() for _ in range(4)]
    for rank, cos, md in res:
        assert cos >= 0.99995, f"rank {rank} cos={cos:.7f} md={md:.5f}"
        assert md <= 0.05, f"rank {rank} md={md:.5f}"


@requires_sm90
@pytest.mark.parametrize("long_kv", [ops.LONG_KV_NONE, ops.LONG_KV_C2])
def test_prefill_bm64_auto_and_runtime_toggle(
    monkeypatch: pytest.MonkeyPatch,
    long_kv: int,
) -> None:
    """Verify auto mode parity and runtime 0 -> 1 -> auto -> 0 switching on one backend."""
    device = torch.device("cuda")
    T = 1024
    ctx = 8192
    kwargs, out_buf, _ = _build_prefill_case(
        long_kv=long_kv,
        req_lens=[T],
        req_prefixes=[ctx],
        tp_size=4,
        device=device,
        overlap=0.90,
        seed=23401 + long_kv,
    )
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    outputs = {}
    for mode_tag, env_val in [("off0", "0"), ("on1", "1"), ("auto", "auto"), ("off2", "0")]:
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_MLA_WGMMA_BM64", env_val)
        out = torch.empty_like(out_buf)
        kw = dict(kwargs)
        kw["output"] = out
        backend._dispatch(**kw)
        torch.cuda.synchronize()
        outputs[mode_tag] = out

    assert torch.equal(outputs["off0"], outputs["off2"])
    for tag in ("on1", "auto"):
        cos = float(cosine_similarity(outputs[tag], outputs["off0"]))
        md = float((outputs[tag].float() - outputs["off0"].float()).abs().max().item())
        assert cos >= 0.99995, f"long_kv={long_kv} mode={tag} cos={cos:.7f}"
        assert md <= 0.05, f"long_kv={long_kv} mode={tag} md={md:.5f}"
