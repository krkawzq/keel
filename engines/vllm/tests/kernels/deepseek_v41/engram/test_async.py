# SPDX-License-Identifier: Apache-2.0
"""Asynchronous Engram lookup, staging and layer overlap."""

from __future__ import annotations

import mmap

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engram import (
    ENGRAM_RECORD272_HEAD_DIM,
    ENGRAM_RECORD272_PACKED_BYTES,
    ENGRAM_RECORD272_SCALE_COLS,
    KeelEngramController,
    Record272Hasher,
    Record272LayoutConfig,
    Record272ShmLookup,
    _extract_wkv_fp8_pair,
    dequant_packed_fp8_e8m0_to_bf16,
    packed_record272_bytes,
    record272_offset,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires CUDA GPU",
)

requires_sm90_engram = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_lm_head_forward()
        and hasattr(torch.ops.keel_deepseek_v41, "engram_wkv_fp8_linear")
    ),
    reason="Requires Hopper SM90+ GPU with compiled B1 Engram ops in _C.so",
)


def _mini_engram_cfg(
    *,
    engram_layer_ids: tuple[int, ...] = (1, 14),
    engram_head_dim: int = 256,
    engram_n_heads: int = 8,
    engram_max_ngram_size: int = 4,
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=1024,
        hidden_size=64,
        num_hidden_layers=16,
        num_attention_heads=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1,) * 16,
        kv_source_layer_ids=tuple(range(16)),
        index_source_layer_ids=tuple(range(16)),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=0,
        candidate_topk_blocks=16,
        candidate_block_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=engram_layer_ids,
        engram_raw_config={
            "engram_head_dim": engram_head_dim,
            "engram_n_heads": engram_n_heads,
            "engram_max_ngram_size": engram_max_ngram_size,
        },
        num_draft_layers=1,
        dspark_target_layer_ids=(0, 1),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=4,
    )


def _make_synthetic_record272_tables(
    *,
    num_emb: int = 16384,
    n_heads: int = 8,
    max_ngram_size: int = 4,
    vocab_size: int = 512,
    dead_token_ids: tuple[int, ...] = (99, 100, 9999),
) -> tuple[Record272LayoutConfig, Record272Hasher, list[np.ndarray]]:
    token_map = [(i * 7 + 3) % 256 for i in range(vocab_size)]
    cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(num_emb, num_emb),
        max_ngram_size=max_ngram_size,
        n_heads=n_heads,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=256,
        compressed_vocab_size=256,
        pad_token_id=2,
        token_map=tuple(token_map),
        dead_token_ids=dead_token_ids,
    )
    hasher = Record272Hasher(cfg)
    byte_len = packed_record272_bytes(num_emb)
    bufs: list[np.ndarray] = []
    for l_idx, lid in enumerate(cfg.layer_ids):
        raw = np.zeros((byte_len,), dtype=np.uint8)
        rng = np.random.default_rng(1000 + lid)
        # Populate valid finite FP8 E4M3FN bytes (0x20..0x3F) and UE8M0 scales (125..129).
        w_all = rng.integers(0x20, 0x40, size=(num_emb, ENGRAM_RECORD272_HEAD_DIM), dtype=np.uint8)
        s_all = rng.integers(125, 130, size=(num_emb, ENGRAM_RECORD272_SCALE_COLS), dtype=np.uint8)
        for row in range(num_emb):
            off = record272_offset(row)
            raw[off : off + 256] = w_all[row]
            raw[off + 256 : off + 264] = s_all[row]
        bufs.append(raw)
    return cfg, hasher, bufs


# ---------------------------------------------------------------------------
# 1. No-GIL C++ Record272 Direct SHM Lookup Bit-Exact Parity
# ---------------------------------------------------------------------------


def test_record272_cpp_bit_exact_parity_with_python() -> None:
    _, hasher, bufs = _make_synthetic_record272_tables(num_emb=16384, n_heads=8)
    lookup_py = Record272ShmLookup(hasher, bufs, use_native=False)
    lookup_cpp = Record272ShmLookup(hasher, bufs, use_native=True, num_threads=4)
    try:
        ops.has_native_lm_head_forward()
        if hasattr(torch.ops.keel_deepseek_v41, "engram_record272_create"):
            assert lookup_cpp.has_native_cpp is True

        # Exercise: single-token (B=1), ragged multi-request, dead inside LUT (99),
        # dead OOB (9999), unknown OOB (12345), pos=0..2 padding, negative lookback,
        # and large parallel batches (B=32, 128, 256).
        cases = [
            # (query_starts, positions, lookback_tokens, tokens)
            ([0, 1], [0], [-1, -1, -1], [15]),
            ([0, 4, 7], [0, 1, 2, 3, 10, 11, 12], [-1, -1, -1, 41, 99, -1], [12, 34, 99, 56, 78, 9999, 12345]),
        ]
        for B in (5, 16, 32, 64, 128, 256):
            rng = np.random.default_rng(700 + B)
            qs = np.arange(B + 1, dtype=np.int64)
            pos = rng.integers(0, 200, size=(B,), dtype=np.int64)
            lb = rng.integers(-2, 600, size=(B * 3,), dtype=np.int64)
            toks = rng.integers(-1, 600, size=(B,), dtype=np.int64)
            if B >= 5:
                toks[1] = 99
                toks[3] = 9999
                pos[0] = 0
            cases.append((qs, pos, lb, toks))

        for qs, pos, lb, toks in cases:
            T = len(toks)
            ref_rows, ref_mask = lookup_py.gather_packed_fp8(qs, pos, lb, toks)
            got_rows, got_mask = lookup_cpp.gather_packed_fp8(qs, pos, lb, toks)
            assert np.array_equal(got_rows, ref_rows)
            assert np.array_equal(got_mask, ref_mask)

            # Test gather_into_pinned with both int32 and int64 tensor inputs + single-layer mode.
            out_rows = torch.empty((2, T + 4, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES), dtype=torch.uint8)
            out_mask = torch.empty((T + 4,), dtype=torch.bool)
            for dt in (torch.int32, torch.int64):
                n = lookup_cpp.gather_into_pinned(
                    torch.tensor(qs, dtype=dt),
                    torch.tensor(pos, dtype=dt),
                    torch.tensor(lb, dtype=dt),
                    torch.tensor(toks, dtype=dt),
                    out_rows,
                    out_mask,
                )
                assert n == T
                assert np.array_equal(out_rows[:, :T].numpy(), ref_rows)
                assert np.array_equal(out_mask[:T].numpy(), ref_mask)

            # Single-layer 3D output buffer check for L0 and L1 independently.
            for l_idx in (0, 1):
                out_1l = torch.empty((T, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES), dtype=torch.uint8)
                n = lookup_cpp.gather_into_pinned(qs, pos, lb, toks, out_1l, None, layer_idx=l_idx)
                assert n == T
                assert np.array_equal(out_1l.numpy(), ref_rows[l_idx])
    finally:
        lookup_cpp.close()
        lookup_py.close()


# ---------------------------------------------------------------------------
# 2. C++ Async Background Worker Multi-Step Parity & Layer-1-First Signaling
# ---------------------------------------------------------------------------


def test_record272_cpp_async_worker_multistep_parity() -> None:
    _, hasher, bufs = _make_synthetic_record272_tables(num_emb=16384, n_heads=8)
    lookup_py = Record272ShmLookup(hasher, bufs, use_native=False)
    lookup_cpp = Record272ShmLookup(hasher, bufs, use_native=True, num_threads=4)
    try:
        rows_buf = torch.zeros((2, 128, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES), dtype=torch.uint8)
        mask_buf = torch.zeros((128,), dtype=torch.bool)
        flags_buf = torch.zeros((2,), dtype=torch.int32)

        for seq, B in enumerate((1, 4, 17, 64, 128, 3, 45), start=1):
            rng = np.random.default_rng(900 + seq)
            qs = np.arange(B + 1, dtype=np.int64)
            pos = rng.integers(0, 64, size=(B,), dtype=np.int64)
            lb = rng.integers(-1, 512, size=(B * 3,), dtype=np.int64)
            toks = rng.integers(0, 512, size=(B,), dtype=np.int64)
            if B >= 3:
                toks[2] = 9999

            ref_rows, ref_mask = lookup_py.gather_packed_fp8(qs, pos, lb, toks)
            jid = lookup_cpp.submit_async(qs, pos, lb, toks, rows_buf, mask_buf, flags_buf, seq)
            lookup_cpp.wait_async(jid)
            assert flags_buf.tolist() == [seq, seq]
            assert np.array_equal(rows_buf[:, :B].numpy(), ref_rows)
            assert np.array_equal(mask_buf[:B].numpy(), ref_mask)
    finally:
        lookup_cpp.close()
        lookup_py.close()


# ---------------------------------------------------------------------------
# 3. KeelEngramController Record272 Lifecycle & Static Lookup (CPU)
# ---------------------------------------------------------------------------


def test_record272_explicit_lookup_retires_before_staging_reuse() -> None:
    class DeferredLookup:
        def __init__(self):
            self.pending = None

        def submit_async(self, starts, pos, lb, tokens, rows, *args, **kwargs):
            self.pending = rows, tokens[0]
            return 1

        def wait_async(self, job_id):
            assert job_id == 1
            rows, value = self.pending
            rows.fill_(value)
            self.pending = None

    ctrl = KeelEngramController(
        _mini_engram_cfg(), None, max_batch_tokens=16, device=torch.device("cpu")
    )
    first, second = DeferredLookup(), DeferredLookup()
    for lookup, value in ((first, 3), (second, 7)):
        ctrl.begin_async_record272_step(
            [0, 1], [0], [-1] * 3, [value], lookup=lookup
        )
    assert first.pending is None
    assert ctrl._rec272_rows_pin[0, 0, 0, 0].item() == 3
    ctrl.wait_async_record272_step()
    assert ctrl._rec272_rows_pin[0, 0, 0, 0].item() == 7


def test_engram_controller_record272_lifecycle_cpu() -> None:
    cfg_r272, hasher, bufs = _make_synthetic_record272_tables(num_emb=16384, n_heads=8)
    # Also verify AuxSharedBufferMapping sealed memfd attachment path.
    mappings: dict[int, AuxSharedBufferMapping] = {}
    for l_idx, lid in enumerate(cfg_r272.layer_ids):
        byte_len = bufs[l_idx].size
        fd = create_sealed_memfd(f"r272-l{lid}", byte_len)
        mm = mmap.mmap(fd, byte_len, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm[:] = bufs[l_idx].tobytes()
        mm.close()
        mappings[lid] = AuxSharedBufferMapping(
            fd, byte_len, readonly=True, pin_for_cuda=False, close_fd=True
        )

    lookup = Record272ShmLookup.from_aux_buffers(cfg_r272, mappings)
    m_cfg = _mini_engram_cfg(engram_layer_ids=(1, 14), engram_head_dim=256, engram_n_heads=8)
    ctrl = KeelEngramController(m_cfg, None, max_batch_tokens=64, device=torch.device("cpu"))
    try:
        assert not ctrl.has_record272_lookup
        ctrl.attach_record272_lookup(lookup)
        assert ctrl.has_record272_lookup

        qs = [0, 3, 5]
        pos = [0, 1, 2, 10, 11]
        lb = [-1, -1, -1, 7, 8, 9]
        toks = [10, 99, 20, 30, 9999]
        bucket_rows = 8
        static_rows = torch.full((2, bucket_rows, hasher.n_hash_cols * 256), 7.0, dtype=torch.bfloat16)
        static_mask = torch.ones((bucket_rows,), dtype=torch.bool)
        ctrl.lookup_from_record272_into_static(
            lookup, qs, pos, lb, toks, static_rows, static_mask, num_reqs=5, async_h2d=False
        )
        ref_u8, ref_mask = lookup.gather_packed_fp8(qs, pos, lb, toks)
        ref_bf16 = dequant_packed_fp8_e8m0_to_bf16(torch.from_numpy(ref_u8), 256).reshape(2, 5, -1)
        assert torch.equal(static_rows[:, :5], ref_bf16)
        assert torch.equal(static_rows[:, 5:], torch.zeros((2, 3, hasher.n_hash_cols * 256), dtype=torch.bfloat16))
        assert static_mask[:5].tolist() == ref_mask.tolist()
        assert static_mask[5:].tolist() == [False, False, False]

        # Async submit + wait lifecycle on CPU
        jid = ctrl.begin_async_record272_step(qs, pos, lb, toks, num_reqs=5)
        ctrl.wait_async_record272_step(jid)
        assert ctrl._rec272_rows_pin is not None
        assert np.array_equal(ctrl._rec272_rows_pin[:, :5].numpy(), ref_u8)

        ctrl.detach_record272_lookup()
        assert not ctrl.has_record272_lookup
    finally:
        lookup.close()
        for m in mappings.values():
            m.close()


# ---------------------------------------------------------------------------
# 4. Zero-Div SM90a Dequant Fast (GPU & Zero-Copy Pinned) Bit-Exact Parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_cuda
def test_engram_dequant_fast_cuda_bit_exact_and_pinned_zero_copy() -> None:
    ops.has_native_lm_head_forward()
    kops = torch.ops.keel_deepseek_v41
    if not hasattr(kops, "engram_dequant_fp8_e8m0_to_bf16_fast"):
        pytest.skip("engram_dequant_fp8_e8m0_to_bf16_fast not built in _C.so")

    for head_dim, n_cols in ((256, 24), (128, 12)):
        bph = head_dim + head_dim // 32
        for T in (1, 5, 16, 37, 128):
            packed_cpu = torch.randint(0, 255, (2, T, n_cols, bph), dtype=torch.uint8)
            packed_gpu = packed_cpu.cuda()
            packed_pin = torch.empty_like(packed_cpu, pin_memory=True)
            packed_pin.copy_(packed_cpu)

            # Full 2-layer with trailing pad_rows
            pad = 7
            out_ref = torch.empty((2, T + pad, n_cols * head_dim), dtype=torch.bfloat16, device="cuda")
            out_gpu = torch.empty_like(out_ref)
            out_pin = torch.empty_like(out_ref)
            kops.engram_dequant_fp8_e8m0_to_bf16(packed_gpu, head_dim, None, out_ref, pad, -1)
            kops.engram_dequant_fp8_e8m0_to_bf16_fast(packed_gpu, head_dim, None, out_gpu, pad, -1)
            kops.engram_dequant_fp8_e8m0_to_bf16_fast(packed_pin, head_dim, None, out_pin, pad, -1)
            assert torch.equal(out_ref.view(torch.uint16), out_gpu.view(torch.uint16))
            assert torch.equal(out_ref.view(torch.uint16), out_pin.view(torch.uint16))
            assert torch.equal(out_gpu[:, T:], torch.zeros_like(out_gpu[:, T:]))

            # GPU row_indices gather (int32 & int64) + single-layer selection
            sel_n = max(1, T // 2)
            idx_i32 = torch.randint(0, T, (sel_n,), dtype=torch.int32, device="cuda")
            for idx_t in (idx_i32, idx_i32.to(torch.int64)):
                for l_idx in (0, 1):
                    o_ref = torch.empty((sel_n + 3, n_cols * head_dim), dtype=torch.bfloat16, device="cuda")
                    o_fast = torch.empty_like(o_ref)
                    kops.engram_dequant_fp8_e8m0_to_bf16(packed_gpu, head_dim, idx_t, o_ref, 3, l_idx)
                    kops.engram_dequant_fp8_e8m0_to_bf16_fast(packed_gpu, head_dim, idx_t, o_fast, 3, l_idx)
                    assert torch.equal(o_ref.view(torch.uint16), o_fast.view(torch.uint16))


# ---------------------------------------------------------------------------
# 5. CUDA-Graph Layer-0 Window Hiding (CPU Tokens & GPU Async D2H Draft Tokens)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_cuda
def test_engram_layer0_hiding_cuda_graph_cpu_and_gpu_draft_tokens() -> None:
    ops.has_native_lm_head_forward()
    kops = torch.ops.keel_deepseek_v41
    if not hasattr(kops, "engram_wait_and_dequant_pinned"):
        pytest.skip("engram_wait_and_dequant_pinned not built in _C.so")

    _, hasher, bufs = _make_synthetic_record272_tables(num_emb=16384, n_heads=8)
    lookup_py = Record272ShmLookup(hasher, bufs, use_native=False)
    lookup_cpp = Record272ShmLookup(hasher, bufs, use_native=True, num_threads=4)
    m_cfg = _mini_engram_cfg(engram_layer_ids=(1, 14), engram_head_dim=256, engram_n_heads=8)
    dev = torch.device("cuda:0")
    ctrl = KeelEngramController(m_cfg, None, max_batch_tokens=128, device=dev)
    ctrl.attach_record272_lookup(lookup_cpp)

    bucket_rows = 64
    static_rows = torch.zeros((2, bucket_rows, hasher.n_hash_cols * 256), dtype=torch.bfloat16, device=dev)
    static_mask = torch.zeros((bucket_rows,), dtype=torch.bool, device=dev)

    # Lightweight stub fusion layers to exercise full controller fork/join inside CUDA Graph.
    class _StubLayer:
        wkv_is_replicated = True

        def __init__(self) -> None:
            self.q_weight = torch.ones((4, 64), dtype=torch.bfloat16, device=dev)
            self.k_weight = torch.ones((4, 64), dtype=torch.bfloat16, device=dev)
            self.qk_weight_f32 = torch.ones((4, 64), dtype=torch.float32, device=dev)
            self.proj = torch.eye(hasher.n_hash_cols * 256, 320, dtype=torch.bfloat16, device=dev)

        def forward_wkv(self, x: torch.Tensor, *, max_ctas: int = 0) -> torch.Tensor:
            return x @ self.proj

    for lid in (1, 14):
        ctrl.layers[lid] = _StubLayer()  # type: ignore[assignment]

    try:
        # Warmup & capture CUDA Graph with Layer-0 async Record272 hiding enabled!
        ctrl.reset_async_record272_for_capture()
        main_stream = torch.cuda.Stream(device=dev)
        graph = torch.cuda.CUDAGraph()
        out_l1_holder: list[torch.Tensor] = []
        out_l14_holder: list[torch.Tensor] = []

        def _graph_body() -> None:
            ctrl.bind_static_inputs(static_rows, static_mask, async_record272=True)
            ctrl.launch_wkv_async(1)
            # Simulate Layer 0 GPU compute on main stream overlapping with C++ worker + dequant + wkv(L1)
            _ = torch.mm(
                torch.ones((bucket_rows, 256), dtype=torch.bfloat16, device=dev),
                torch.ones((256, 256), dtype=torch.bfloat16, device=dev),
            )
            f1 = ctrl.layer_fused_inputs(1)
            assert f1 is not None
            ctrl.launch_wkv_async(14)
            f14 = ctrl.layer_fused_inputs(14)
            assert f14 is not None
            out_l1_holder.clear()
            out_l14_holder.clear()
            out_l1_holder.append(f1[0])
            out_l14_holder.append(f14[0])

        with torch.cuda.stream(main_stream):
            _graph_body()
        main_stream.synchronize()
        with torch.cuda.graph(graph, stream=main_stream):
            _graph_body()

        # Replay with BOTH CPU tokens and GPU CUDA draft_tokens (async D2H event handoff)!
        for step_idx, (B, gpu_tokens) in enumerate(
            [(1, False), (5, True), (19, False), (37, True), (64, True), (8, False)], start=1
        ):
            rng = np.random.default_rng(2000 + step_idx)
            qs = np.arange(B + 1, dtype=np.int64)
            pos = rng.integers(0, 128, size=(B,), dtype=np.int64)
            lb = rng.integers(-1, 512, size=(B * 3,), dtype=np.int64)
            toks_np = rng.integers(0, 512, size=(B,), dtype=np.int32)
            if B >= 4:
                toks_np[2] = 99

            ref_rows, ref_mask = lookup_py.gather_packed_fp8(qs, pos, lb, toks_np)
            ref_bf16 = dequant_packed_fp8_e8m0_to_bf16(
                torch.from_numpy(ref_rows).to(dev), 256
            ).reshape(2, B, -1)

            toks_in = torch.from_numpy(toks_np).to(dev) if gpu_tokens else toks_np
            jid = ctrl.begin_async_record272_step(qs, pos, lb, toks_in, num_reqs=B)
            with torch.cuda.stream(main_stream):
                graph.replay()
            main_stream.synchronize()
            ctrl.wait_async_record272_step(jid)

            assert torch.equal(static_rows[:, :B].view(torch.uint16), ref_bf16.view(torch.uint16))
            if B < bucket_rows:
                assert torch.equal(static_rows[:, B:], torch.zeros_like(static_rows[:, B:]))
                assert not bool(static_mask[B:].any().item())
            assert static_mask[:B].cpu().tolist() == ref_mask.tolist()
            # Verify wkv outputs inside captured graph consumed the freshly dequantized rows!
            ref_kv1 = ref_bf16[0] @ ctrl.layers[1].proj  # type: ignore[attr-defined]
            ref_kv14 = ref_bf16[1] @ ctrl.layers[14].proj  # type: ignore[attr-defined]
            assert torch.allclose(out_l1_holder[0][:B], ref_kv1, atol=1e-2, rtol=1e-2)
            assert torch.allclose(out_l14_holder[0][:B], ref_kv14, atol=1e-2, rtol=1e-2)
    finally:
        ctrl.detach_record272_lookup()
        lookup_cpp.close()
        lookup_py.close()


# ---------------------------------------------------------------------------
# 6. SM90a FP8 WGMMA engram_wkv_fp8_linear & Scale Compaction + CG Capture
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90_engram
def test_engram_wkv_fp8_sm90_parity_scale_compaction_and_cg_capture() -> None:
    kops = torch.ops.keel_deepseek_v41
    kops.engram_wkv_prepare()

    dev = torch.device("cuda:0")
    N, K = 25600, 6144
    w_fp8 = (torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn)
    sc_compact = torch.randint(124, 130, (N // 32, K // 32), dtype=torch.uint8, device=dev)
    sc_expanded = sc_compact.repeat_interleave(32, dim=0).contiguous()

    # Verify _extract_wkv_fp8_pair compacts [N, K//32] UE8M0 back to [N//32, K//32]
    dummy_lin = nn.Module()
    dummy_lin.weight = nn.Parameter(w_fp8, requires_grad=False)
    dummy_lin.weight_scale = nn.Parameter(sc_expanded.view(torch.float8_e8m0fnu), requires_grad=False)
    pair = _extract_wkv_fp8_pair(dummy_lin, K)
    assert pair is not None
    w_snap, s_snap = pair
    assert w_snap.shape == (N, K) and w_snap.dtype == torch.float8_e4m3fn
    assert s_snap.shape == (N // 32, K // 32) and s_snap.dtype == torch.uint8
    assert torch.equal(s_snap, sc_compact)

    # Reference BF16 linear
    sc_f32 = (sc_compact.to(torch.int32) << 23).view(torch.float32)
    w_ref = (w_fp8.to(torch.float32).view(N // 32, 32, K // 32, 32) * sc_f32[:, None, :, None]).reshape(N, K)

    for T in (1, 4, 5, 8, 16):
        x = (torch.randn((T, K), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).to(torch.bfloat16)
        y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
        for max_ctas in (0, 32):
            y_got = kops.engram_wkv_fp8_linear(x, w_snap, s_snap, None, max_ctas)
            cos = F.cosine_similarity(y_ref.float().flatten(), y_got.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"engram_wkv_fp8_linear cos={cos} at T={T} max_ctas={max_ctas}"

    # Verify CUDA Graph capture & replay safety (zero allocations, zero cudaFuncSetAttribute)
    x_static = torch.randn((5, K), device=dev, dtype=torch.bfloat16)
    y_static = torch.empty((5, N), device=dev, dtype=torch.bfloat16)
    s = torch.cuda.Stream(device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        kops.engram_wkv_fp8_linear(x_static, w_snap, s_snap, y_static, 0)
    s.synchronize()
    with torch.cuda.graph(g, stream=s):
        kops.engram_wkv_fp8_linear(x_static, w_snap, s_snap, y_static, 0)
    for seed in (11, 22, 33):
        x_new = (torch.randn((5, K), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).to(torch.bfloat16)
        x_static.copy_(x_new)
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        y_ref = (x_new.float() @ w_ref.t()).to(torch.bfloat16)
        cos = F.cosine_similarity(y_ref.float().flatten(), y_static.float().flatten(), dim=0).item()
        assert cos > 0.9999, f"CG replay cos={cos} at seed={seed}"


@pytest.mark.gpu
@requires_cuda
def test_engram_stage_static_from_host_parity_and_ring_buffer() -> None:
    """Verify 1-call C++ engram_stage_static_from_host bit-exact parity across T=1..128 & 4-slot ring."""
    import mmap

    from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
    from vllm.keel.ipc.shm_ring import create_sealed_memfd
    from vllm.keel.models.deepseek_v41.kernel_types import StepEngramRef

    ops.has_native_lm_head_forward()
    if not hasattr(torch.ops.keel_deepseek_v41, "engram_stage_static_from_host"):
        pytest.skip("engram_stage_static_from_host not built in _C.so")

    dev = torch.device("cuda:0")
    m_cfg = _mini_engram_cfg(engram_layer_ids=(1, 14), engram_head_dim=256, engram_n_heads=8)
    ctrl = KeelEngramController(m_cfg, None, max_batch_tokens=256, device=dev)

    # Exercise both zero-copy path (T <= 16) and true-pinned async H2D path (T > 16),
    # trailing pad zeroing, single-layer mode, and 8 consecutive steps rotating the 4-slot ring.
    for step_idx, (T, pad) in enumerate(((1, 0), (4, 4), (16, 0), (32, 8), (64, 0), (128, 0), (1, 3), (5, 3))):
        rng = np.random.default_rng(9000 + step_idx)
        raw_rows = rng.integers(0x20, 0x40, size=(2, T, 24, 264), dtype=np.uint8)
        raw_rows[..., 256:] = rng.integers(125, 130, size=(2, T, 24, 8), dtype=np.uint8)
        raw_mask = rng.integers(0, 2, size=(T,), dtype=np.uint8)
        total = ((raw_rows.nbytes + T + 4095) // 4096) * 4096
        fd = create_sealed_memfd(f"stage-{step_idx}", total)
        mm = mmap.mmap(fd, total, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm[: raw_rows.nbytes] = raw_rows.tobytes()
        mm[raw_rows.nbytes : raw_rows.nbytes + T] = raw_mask.tobytes()
        mm.close()
        stg = AuxSharedBufferMapping(fd, total, readonly=True)
        try:
            s_rows = torch.full((2, T + pad, 24 * 256), 1.5, dtype=torch.bfloat16, device=dev)
            s_mask = torch.ones((T + pad,), dtype=torch.bool, device=dev)
            ref = StepEngramRef(
                format=0,
                buf_id=1,
                num_layers=2,
                n_hash_cols=24,
                head_dim=256,
                num_tokens=T,
                rows_offset=0,
                rows_byte_len=raw_rows.nbytes,
                mask_offset=raw_rows.nbytes,
                mask_byte_len=T,
            )
            ctrl.copy_into_static_buffers(ref, stg, s_rows, s_mask, num_reqs=T, async_h2d=True)
            torch.cuda.synchronize()
            ref_bf16 = dequant_packed_fp8_e8m0_to_bf16(
                torch.from_numpy(raw_rows.copy()).to(dev), 256
            ).reshape(2, T, -1)
            assert torch.equal(s_rows[:, :T].view(torch.uint16), ref_bf16.view(torch.uint16))
            assert torch.equal(s_mask[:T].cpu(), torch.from_numpy(raw_mask.astype(bool)))
            if pad > 0:
                assert torch.all(s_rows[:, T:] == 0)
                assert torch.all(~s_mask[T:])
        finally:
            stg.close()


def test_engram_l14_cta_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify calibrated default L14 max_ctas policy & env override."""
    from vllm.keel.models.deepseek_v41.engram import _engram_l14_max_ctas

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ENGRAM_L14_MAX_CTAS", raising=False)
    assert _engram_l14_max_ctas(0) == 0
    assert _engram_l14_max_ctas(1) == 64
    assert _engram_l14_max_ctas(16) == 64
    assert _engram_l14_max_ctas(17) == 0
    assert _engram_l14_max_ctas(128) == 0
    assert _engram_l14_max_ctas(256) == 64
    assert _engram_l14_max_ctas(4096) == 64
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_L14_MAX_CTAS", "32")
    assert _engram_l14_max_ctas(4096) == 32
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_L14_MAX_CTAS", "0")
    assert _engram_l14_max_ctas(4096) == 0


@pytest.mark.gpu
@requires_sm90_engram
def test_engram_wkv_k128_prealign_and_direct_fp8_parity_and_cg_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify K128 prealign (`ACT_BLK128=true`) & direct Record272->FP8 across T=1..16384 + CG."""
    from vllm.keel.models.deepseek_v41.engram import (
        _engram_l14_max_ctas,
        _prealign_wkv_k128_pair,
    )

    kops = torch.ops.keel_deepseek_v41
    if not (
        hasattr(kops, "attn_prealign_e8m0_k128")
        and hasattr(kops, "engram_packed_to_fp8_k128")
        and hasattr(kops, "engram_wkv_fp8_linear_prequant")
    ):
        pytest.skip("Engram K128 prealign / direct-FP8 ops not built in _C.so")

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ENGRAM_L14_MAX_CTAS", raising=False)

    kops.engram_wkv_prepare()
    dev = torch.device("cuda:0")
    N, K = 25600, 6144
    torch.manual_seed(123)
    w_fp8 = (torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn)
    sc_compact = torch.randint(124, 130, (N // 32, K // 32), dtype=torch.uint8, device=dev)

    (w_al, sc_al), did_prealign = _prealign_wkv_k128_pair((w_fp8, sc_compact))
    assert did_prealign is True
    assert w_al.shape == (N, K) and w_al.dtype == torch.float8_e4m3fn
    assert sc_al.shape == (K // 128, N // 32) and sc_al.dtype == torch.float32

    for T in (1, 32, 256, 1024, 2048, 4096, 16384):
        packed = torch.randint(0x20, 0x40, (2, T, 24, 264), dtype=torch.uint8, device=dev)
        packed[..., 256:] = torch.randint(125, 130, (2, T, 24, 8), dtype=torch.uint8, device=dev)
        x_bf16 = kops.engram_dequant_fp8_e8m0_to_bf16_fast(packed, 256, None, None, 0, 1).reshape(T, K)

        y_base = kops.engram_wkv_fp8_linear(x_bf16, w_fp8, sc_compact, None, 0)
        for max_ctas in (0, 64) if T <= 2048 else (0,):
            y_al = kops.engram_wkv_fp8_linear(x_bf16, w_al, sc_al, None, max_ctas)
            row_cos_al = F.cosine_similarity(y_base.float(), y_al.float(), dim=-1)
            assert float(row_cos_al.min().item()) > 0.998, (
                f"prealigned min row cos={row_cos_al.min().item()} at T={T}, max_ctas={max_ctas}"
            )

            x_fp8, x_sc = kops.engram_packed_to_fp8_k128(packed, 256, None, 1)
            y_dir = kops.engram_wkv_fp8_linear_prequant(x_fp8, x_sc, w_al, sc_al, None, max_ctas)
            row_cos_dir = F.cosine_similarity(y_base.float(), y_dir.float(), dim=-1)
            assert float(row_cos_dir.min().item()) > 0.998, (
                f"direct-FP8 min row cos={row_cos_dir.min().item()} at T={T}, max_ctas={max_ctas}"
            )

    # Verify engram_packed_to_fp8_k128 with head_dim=128 & 256 against independent FP32 reference,
    # including negative FP8 values, zero scales (0/255), odd-byte alignment, T=0, pinned & OOB.
    for head_dim, n_cols in ((256, 24), (128, 16)):
        bph = head_dim + head_dim // 32
        T_in = 37
        # Include both positive (0x20..0x3F) and negative (0xA0..0xBF) finite FP8 E4M3 values
        raw_vals = torch.randint(0x20, 0x40, (2, T_in, n_cols, head_dim), dtype=torch.uint8)
        signs = torch.randint(0, 2, (2, T_in, n_cols, head_dim), dtype=torch.uint8) << 7
        packed_cpu = torch.empty((2, T_in, n_cols, bph), dtype=torch.uint8)
        packed_cpu[..., :head_dim] = raw_vals | signs
        packed_cpu[..., head_dim:] = torch.randint(125, 130, (2, T_in, n_cols, head_dim // 32), dtype=torch.uint8)
        packed_cpu[1, 0, 0, head_dim:] = 0    # zero scale block
        packed_cpu[1, 5, 1, head_dim:] = 255  # NaN/zero scale sentinel
        packed_gpu = packed_cpu.to(dev)
        packed_pin = torch.empty_like(packed_cpu, pin_memory=True)
        packed_pin.copy_(packed_cpu)
        idx_i32 = torch.tensor([0, 5, -1, 36, 99, 12], dtype=torch.int32, device=dev)
        for idx_t in (idx_i32, idx_i32.to(torch.int64)):
            f_gpu, s_gpu = kops.engram_packed_to_fp8_k128(packed_gpu, head_dim, idx_t, 1)
            f_pin, s_pin = kops.engram_packed_to_fp8_k128(packed_pin, head_dim, idx_t, 1)
            assert torch.equal(f_gpu, f_pin)
            assert torch.equal(s_gpu, s_pin)
            assert torch.all(f_gpu[2] == 0) and torch.all(s_gpu[:, 2] == 0)
            assert torch.all(f_gpu[4] == 0) and torch.all(s_gpu[:, 4] == 0)
            assert torch.all(s_gpu[:, 6:] == 0)

            # Independent PyTorch FP32 reference on valid rows
            recon_f32 = (
                f_gpu.view(torch.float8_e4m3fn).float().view(6, -1, 128)
                * s_gpu[:, :6].view(torch.float32).t().unsqueeze(-1)
            ).reshape(6, -1)
            for out_r, src_r in ((0, 0), (1, 5), (3, 36), (5, 12)):
                ref_bf16 = dequant_packed_fp8_e8m0_to_bf16(
                    packed_cpu[1:2, src_r : src_r + 1], head_dim
                ).reshape(-1).float().to(dev)
                cos_r = F.cosine_similarity(ref_bf16, recon_f32[out_r], dim=0).item()
                assert cos_r > 0.999, f"hd={head_dim} row {out_r} independent FP32 cos={cos_r}"

        # Odd-byte base alignment test (H11) & T=0 pinned test (M5)
        odd_backing = torch.empty((packed_gpu.numel() + 1,), dtype=torch.uint8, device=dev)
        odd_view = odd_backing[1:].view_as(packed_gpu)
        odd_view.copy_(packed_gpu)
        f_odd, s_odd = kops.engram_packed_to_fp8_k128(odd_view, head_dim, None, 1)
        f_al, s_al = kops.engram_packed_to_fp8_k128(packed_gpu, head_dim, None, 1)
        assert torch.equal(f_odd, f_al) and torch.equal(s_odd, s_al)

        empty_pin = torch.empty((2, 0, n_cols, bph), dtype=torch.uint8, pin_memory=True)
        f_z, s_z = kops.engram_packed_to_fp8_k128(empty_pin, head_dim, None, 0)
        assert f_z.shape == (0, n_cols * head_dim) and s_z.shape == ((n_cols * head_dim) // 128, 0)

    # Verify CUDA Graph capture & replay with K128-prealigned weights (both skinny T=5 & WS T=256).
    for T_cg in (5, 256):
        x_st = torch.randn((T_cg, K), device=dev, dtype=torch.bfloat16)
        y_st = torch.empty((T_cg, N), device=dev, dtype=torch.bfloat16)
        s = torch.cuda.Stream(device=dev)
        g = torch.cuda.CUDAGraph()
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            kops.engram_wkv_fp8_linear(x_st, w_al, sc_al, y_st, 0)
        s.synchronize()
        with torch.cuda.graph(g, stream=s):
            kops.engram_wkv_fp8_linear(x_st, w_al, sc_al, y_st, 0)
        x_new = (torch.randn((T_cg, K), device=dev, dtype=torch.bfloat16) * 0.5).to(torch.float8_e4m3fn).to(torch.bfloat16)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            x_st.copy_(x_new)
            g.replay()
        s.synchronize()
        y_ref = kops.engram_wkv_fp8_linear(x_new, w_fp8, sc_compact, None, 0)
        row_cos = F.cosine_similarity(y_ref.float(), y_st.float(), dim=-1)
        assert float(row_cos.min().item()) > 0.998, f"prealigned CG replay min row cos={row_cos.min().item()} at T={T_cg}"


@pytest.mark.gpu
@requires_sm90_engram
def test_engram_controller_prefill_direct_fp8_async_pipeline_and_pruning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Prefill async pipeline (all/slice/cpu_gather/gpu_gather + pruning) with Direct-FP8."""
    from vllm.keel.models.deepseek_v41.engram import (
        KeelEngramFusionLayer,
        _prealign_wkv_k128_pair,
    )
    from vllm.keel.models.deepseek_v41.kernel_types import StepEngramRef

    kops = torch.ops.keel_deepseek_v41
    if not (
        hasattr(kops, "attn_prealign_e8m0_k128")
        and hasattr(kops, "engram_packed_to_fp8_k128")
        and hasattr(kops, "engram_wkv_fp8_linear_prequant")
    ):
        pytest.skip("Engram ops not built in _C.so")

    kops.engram_wkv_prepare()
    dev = torch.device("cuda:0")
    K, N = 24 * 256, 512  # N divisible by 128 for fast unit test
    m_cfg = _mini_engram_cfg(engram_layer_ids=(1, 14), engram_head_dim=256, engram_n_heads=8)

    def _make_fp8_layer(seed: int) -> KeelEngramFusionLayer:
        layer = nn.Module.__new__(KeelEngramFusionLayer)
        nn.Module.__init__(layer)
        layer.dim = 102  # unused by wkv path
        layer.hc_mult = 4
        layer.eps = 1e-6
        layer.clamp_value = 1e-6
        layer.input_dim = K
        layer.output_dim = N
        layer.wkv = None  # type: ignore[assignment]
        layer.wkv_is_replicated = True
        g = torch.Generator(device=dev).manual_seed(seed)
        w = (torch.randn((N, K), generator=g, device=dev, dtype=torch.bfloat16) * 0.2).to(torch.float8_e4m3fn)
        sc = torch.randint(124, 130, (N // 32, K // 32), generator=g, dtype=torch.uint8, device=dev)
        pair, pre = _prealign_wkv_k128_pair((w, sc))
        assert pre
        layer._small_t_wkv = pair
        layer._prealigned_k128 = True
        layer.q_weight = nn.Parameter(torch.ones((4, 64), dtype=torch.bfloat16, device=dev), requires_grad=False)
        layer.k_weight = nn.Parameter(torch.ones((4, 64), dtype=torch.bfloat16, device=dev), requires_grad=False)
        layer._qk_weight_f32 = torch.ones((4, 64), dtype=torch.float32, device=dev)
        layer._qk_ptrs = (int(layer.q_weight.data_ptr()), int(layer.k_weight.data_ptr()))
        return layer

    ctrl_dir = KeelEngramController(m_cfg, None, max_batch_tokens=512, device=dev)
    ctrl_ref = KeelEngramController(m_cfg, None, max_batch_tokens=512, device=dev)
    for idx_l, lid in enumerate((1, 14)):
        lay = _make_fp8_layer(500 + idx_l)
        ctrl_dir.layers[lid] = lay
        ctrl_ref.layers[lid] = lay

    T_src = 256
    rng = np.random.default_rng(777)
    raw_rows = rng.integers(0x20, 0x40, size=(2, T_src, 24, 264), dtype=np.uint8)
    raw_rows[..., 256:] = rng.integers(125, 130, size=(2, T_src, 24, 8), dtype=np.uint8)
    raw_mask = rng.integers(0, 2, size=(T_src,), dtype=np.uint8)
    total = ((raw_rows.nbytes + T_src + 4095) // 4096) * 4096
    fd = create_sealed_memfd("dirfp8", total)
    mm = mmap.mmap(fd, total, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    mm[: raw_rows.nbytes] = raw_rows.tobytes()
    mm[raw_rows.nbytes : raw_rows.nbytes + T_src] = raw_mask.tobytes()
    mm.close()
    stg = AuxSharedBufferMapping(fd, total, readonly=True)
    ref = StepEngramRef(
        format=0,
        buf_id=1,
        num_layers=2,
        n_hash_cols=24,
        head_dim=256,
        num_tokens=T_src,
        rows_offset=0,
        rows_byte_len=raw_rows.nbytes,
        mask_offset=raw_rows.nbytes,
        mask_byte_len=T_src,
    )
    try:
        idx_cases = [
            ("all", None),
            ("slice", list(range(17, 17 + 193))),
            ("cpu_gather", [int(i) for i in rng.integers(0, T_src, size=(150,))]),
            ("gpu_gather", torch.tensor(rng.integers(0, T_src, size=(160,)), dtype=torch.int32, device=dev)),
        ]
        for label, row_idx in idx_cases:
            ctrl_ref.begin_step_h2d(ref, stg, row_indices=row_idx, pipeline_layers=True, allow_direct_fp8=False, allow_tp_shard=False)
            ctrl_ref.launch_wkv_async(1)
            f1_ref = ctrl_ref.layer_fused_inputs(1)
            ctrl_ref.launch_wkv_async(14)
            f14_ref = ctrl_ref.layer_fused_inputs(14)

            ctrl_dir.begin_step_h2d(ref, stg, row_indices=row_idx, pipeline_layers=True, allow_direct_fp8=True, allow_tp_shard=False)
            assert ctrl_dir._active_rows is not None and ctrl_dir._active_rows.numel() == 0
            ctrl_dir.launch_wkv_async(1)
            f1_dir = ctrl_dir.layer_fused_inputs(1)
            ctrl_dir.launch_wkv_async(14)
            f14_dir = ctrl_dir.layer_fused_inputs(14)
            torch.cuda.synchronize()

            assert f1_ref is not None and f1_dir is not None
            assert f14_ref is not None and f14_dir is not None
            for lid, fr, fd_o in ((1, f1_ref, f1_dir), (14, f14_ref, f14_dir)):
                cos = F.cosine_similarity(fr[0].float().flatten(), fd_o[0].float().flatten(), dim=0).item()
                assert cos > 0.9999, f"{label} L{lid} direct-FP8 cos={cos}"
                assert fr[3] is not None and fd_o[3] is not None
                assert torch.equal(fr[3], fd_o[3])

        # Verify switching from static_async_rec272 mode back to Prefill resets flag cleanly (H2).
        ctrl_dir._static_async_rec272 = True
        ctrl_dir.begin_step_h2d(ref, stg, pipeline_layers=True, allow_direct_fp8=True, allow_tp_shard=False)
        assert ctrl_dir._static_async_rec272 is False
        ctrl_dir.launch_wkv_async(1)
        _ = ctrl_dir.layer_fused_inputs(1)
        ctrl_dir.launch_wkv_async(14)
        _ = ctrl_dir.layer_fused_inputs(14)
        ctrl_dir.select_active_rows(torch.tensor([0, 10, 20], dtype=torch.long, device=dev))
        assert ctrl_dir._active_rows is None
        assert ctrl_dir._active_mask is not None and ctrl_dir._active_mask.shape == (3,)

        # Verify select_active_rows pruning BEFORE L14 runs (must cleanly rematerialize).
        ctrl_dir.begin_step_h2d(ref, stg, pipeline_layers=True, allow_direct_fp8=True, allow_tp_shard=False)
        ctrl_dir.launch_wkv_async(1)
        _ = ctrl_dir.layer_fused_inputs(1)
        sel = torch.tensor([3, 19, 44, 128, 250], dtype=torch.long, device=dev)
        ctrl_dir.select_active_rows(sel)
        f14_pruned = ctrl_dir.layer_fused_inputs(14)
        ctrl_ref.begin_step_h2d(ref, stg, row_indices=sel.cpu().tolist(), pipeline_layers=False, allow_direct_fp8=False, allow_tp_shard=False)
        f14_pruned_ref = ctrl_ref.layer_fused_inputs(14)
        torch.cuda.synchronize()
        assert f14_pruned is not None and f14_pruned_ref is not None
        cos_p = F.cosine_similarity(f14_pruned_ref[0].float().flatten(), f14_pruned[0].float().flatten(), dim=0).item()
        assert cos_p > 0.9999, f"pruned L14 cos={cos_p}"
    finally:
        stg.close()
