# SPDX-License-Identifier: Apache-2.0
"""Accuracy and contract tests for GPU bubble micro-kernels."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.engram import (
    ENGRAM_RECORD272_PACKED_BYTES,
    KeelEngramController,
    Record272MixedGather,
    dequant_packed_fp8_e8m0_to_bf16,
)
from vllm.keel.models.deepseek_v41.engram_lookup import (
    Record272Hasher,
    Record272LayoutConfig,
    Record272ShmLookup,
    packed_record272_bytes,
)
from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers

CUDA_AVAILABLE = torch.cuda.is_available() and ops.has_native_ops()


def _make_record272_lookup(rows_per_layer: int = 4096) -> Record272ShmLookup:
    rng = np.random.default_rng(20261221)
    layer_ids = (1, 15)
    max_ngram = 3
    n_heads = 4
    head_dim = 256
    engram_vocab_size = 257
    cfg = Record272LayoutConfig(
        layer_ids=layer_ids,
        num_embeddings=tuple(rows_per_layer for _ in layer_ids),
        max_ngram_size=max_ngram,
        n_heads=n_heads,
        head_dim=head_dim,
        engram_vocab_size=engram_vocab_size,
        compressed_vocab_size=512,
        pad_token_id=0,
        token_map=tuple((i % 500) + 1 for i in range(1024)),
        dead_token_ids=(7, 13),
        multipliers=((1000003, 1000033, 1000037), (1000039, 1000081, 1000099)),
    )
    hasher = Record272Hasher(cfg)
    nbytes = packed_record272_bytes(rows_per_layer)
    # Keep FP8 bytes in safe finite E4M3 range (0x00..0x76) and E8M0 scales in [120..134].
    bufs = []
    for _ in layer_ids:
        raw = rng.integers(0, 0x70, size=(nbytes,), dtype=np.uint8)
        # Ensure UE8M0 scale bytes [256:264] of every 272-byte slot are finite.
        n_pages = nbytes // 4096
        view = raw[: n_pages * 4096].reshape(n_pages, 4096)
        for s in range(15):
            base = s * 272
            view[:, base + 256 : base + 264] = rng.integers(
                122, 132, size=(n_pages, 8), dtype=np.uint8
            )
        bufs.append(raw)
    return Record272ShmLookup(hasher, bufs)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
@pytest.mark.parametrize("num_reqs", [1, 8, 16, 64])
@pytest.mark.parametrize("uniform", [True, False])
def test_engram_gather_rec272_tokens_mixed_to_pinned(
    num_reqs: int, uniform: bool
) -> None:
    dev = torch.device("cuda")
    max_seqs = 128
    max_qlen = 6
    draft_ws = torch.arange(
        max_seqs * (max_qlen - 1), dtype=torch.int32, device=dev
    ).view(max_seqs, max_qlen - 1) + 10000

    rng = np.random.default_rng(100 + num_reqs + (1 if uniform else 0))
    slots_np = rng.choice(max_seqs, size=num_reqs, replace=False).astype(np.int32)
    req_slots = torch.from_numpy(slots_np).to(dev)

    # Interleaved mixed host/draft rows (always at least 1 host and 1 draft when num_reqs > 1).
    is_draft_np = np.array([(i % 3) != 0 for i in range(num_reqs)], dtype=np.uint8)
    if num_reqs == 1:
        is_draft_np[0] = 1
    is_draft_pin = torch.empty((num_reqs,), dtype=torch.uint8, pin_memory=True)
    is_draft_pin.numpy()[:] = is_draft_np

    if uniform:
        qlens = [max_qlen] * num_reqs
        qstarts_np = np.arange(0, (num_reqs + 1) * max_qlen, max_qlen, dtype=np.int32)
        qstarts_pin = None
    else:
        qlens = [int(rng.integers(1, max_qlen + 1)) for _ in range(num_reqs)]
        qstarts_np = np.zeros((num_reqs + 1,), dtype=np.int32)
        qstarts_np[1:] = np.cumsum(qlens, dtype=np.int32)
        qstarts_pin = torch.empty((num_reqs + 1,), dtype=torch.int32, pin_memory=True)
        qstarts_pin.numpy()[:] = qstarts_np

    total_rows = int(qstarts_np[-1])
    out_pin = torch.full((total_rows,), -99, dtype=torch.int32, pin_memory=True)
    ready_pin = torch.zeros((1,), dtype=torch.int64, pin_memory=True)

    # Pre-fill host rows and col-0 anchors, matching KeelEngramController contract.
    expected = np.full((total_rows,), -99, dtype=np.int32)
    out_np = out_pin.numpy()
    draft_cpu = draft_ws.cpu().numpy()
    for b in range(num_reqs):
        r0 = int(qstarts_np[b])
        ql = qlens[b]
        anchor = 500 + b
        out_np[r0] = anchor
        expected[r0] = anchor
        if is_draft_np[b]:
            if ql > 1:
                expected[r0 + 1 : r0 + ql] = draft_cpu[slots_np[b], : ql - 1]
        else:
            host_tail = [2000 + b * 10 + k for k in range(1, ql)]
            if host_tail:
                out_np[r0 + 1 : r0 + ql] = host_tail
                expected[r0 + 1 : r0 + ql] = host_tail

    torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned(
        draft_ws,
        req_slots,
        is_draft_pin,
        qstarts_pin,
        out_pin,
        ready_pin,
        42,
        num_reqs,
        max_qlen,
    )
    torch.cuda.synchronize()

    np.testing.assert_array_equal(out_pin.numpy(), expected)
    assert int(ready_pin[0].item()) == 42


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
@pytest.mark.parametrize(
    "n_rows,bucket_rows",
    [(0, 8), (1, 1), (1, 8), (8, 8), (13, 16), (32, 32), (50, 64), (64, 64)],
)
def test_engram_stage_record272_pinned_into_static_bit_exact(
    n_rows: int, bucket_rows: int
) -> None:
    dev = torch.device("cuda")
    lookup = _make_record272_lookup()
    n_layers = len(lookup.hasher.layer_ids)
    n_cols = lookup.hasher.n_hash_cols
    head_dim = lookup.hasher.head_dim
    t_cap = 1024

    rows_pin = torch.zeros(
        (n_layers, t_cap, n_cols, ENGRAM_RECORD272_PACKED_BYTES),
        dtype=torch.uint8,
        pin_memory=True,
    )
    mask_pin = torch.zeros((t_cap,), dtype=torch.bool, pin_memory=True)

    if n_rows > 0:
        qstarts = np.arange(n_rows + 1, dtype=np.uint32)
        positions = np.arange(10, 10 + n_rows, dtype=np.int64)
        lookback = np.arange(n_rows * (lookup.hasher.max_ngram_size - 1), dtype=np.int32) % 900
        tokens = (np.arange(n_rows, dtype=np.int32) * 3 + 1) % 900
        # Inject one dead token to verify mask=False propagation.
        tokens[0] = 7
        gathered = lookup.gather_into_pinned(
            qstarts, positions, lookback, tokens, rows_pin, mask_pin
        )
        assert gathered == n_rows

    static_rows = torch.full(
        (n_layers, bucket_rows, n_cols * head_dim), 3.5, dtype=torch.bfloat16, device=dev
    )
    static_mask = torch.ones((bucket_rows,), dtype=torch.bool, device=dev)

    torch.ops.keel_deepseek_v41.engram_stage_record272_pinned_into_static(
        rows_pin, mask_pin, static_rows, static_mask, n_rows, head_dim
    )
    torch.cuda.synchronize()

    ref_rows = torch.zeros_like(static_rows)
    ref_mask = torch.zeros_like(static_mask)
    if n_rows > 0:
        packed_dev = rows_pin[:n_layers, :n_rows].contiguous().to(dev)
        dequant_packed_fp8_e8m0_to_bf16(
            packed_dev, head_dim, out=ref_rows, pad_rows=bucket_rows - n_rows
        )
        ref_mask[:n_rows].copy_(mask_pin[:n_rows].to(dev))

    torch.testing.assert_close(static_rows, ref_rows, rtol=0.0, atol=0.0)
    torch.testing.assert_close(static_mask, ref_mask, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
@pytest.mark.parametrize("n_rows", [1, 16, 64])
def test_engram_wait_and_dequant_and_fp8_k128_pinned(n_rows: int) -> None:
    dev = torch.device("cuda")
    lookup = _make_record272_lookup()
    n_layers = len(lookup.hasher.layer_ids)
    n_cols = lookup.hasher.n_hash_cols
    head_dim = lookup.hasher.head_dim
    t_cap = 256
    bucket_rows = 64

    rows_pin = torch.zeros(
        (n_layers, t_cap, n_cols, ENGRAM_RECORD272_PACKED_BYTES),
        dtype=torch.uint8,
        pin_memory=True,
    )
    mask_pin = torch.zeros((t_cap,), dtype=torch.bool, pin_memory=True)
    ready_flags_pin = torch.full((n_layers,), 7, dtype=torch.int32, pin_memory=True)
    target_seq_pin = torch.tensor([7], dtype=torch.int32, pin_memory=True)
    num_active_pin = torch.tensor([n_rows], dtype=torch.int32, pin_memory=True)

    qstarts = np.arange(n_rows + 1, dtype=np.uint32)
    positions = np.arange(20, 20 + n_rows, dtype=np.int64)
    lookback = (np.arange(n_rows * (lookup.hasher.max_ngram_size - 1), dtype=np.int32) + 5) % 900
    tokens = (np.arange(n_rows, dtype=np.int32) * 5 + 2) % 900
    tokens[0] = 13  # dead token
    lookup.gather_into_pinned(qstarts, positions, lookback, tokens, rows_pin, mask_pin)

    # 1. Verify engram_wait_and_dequant_pinned
    out_rows = torch.full(
        (n_layers, bucket_rows, n_cols * head_dim), -1.0, dtype=torch.bfloat16, device=dev
    )
    out_mask = torch.ones((bucket_rows,), dtype=torch.bool, device=dev)
    for lid in range(n_layers):
        torch.ops.keel_deepseek_v41.engram_wait_and_dequant_pinned(
            rows_pin,
            mask_pin,
            ready_flags_pin,
            target_seq_pin,
            num_active_pin,
            out_rows,
            out_mask if lid == 0 else None,
            head_dim,
            lid,
        )
    torch.cuda.synchronize()

    ref_rows = torch.zeros_like(out_rows)
    packed_dev = rows_pin[:n_layers, :n_rows].contiguous().to(dev)
    dequant_packed_fp8_e8m0_to_bf16(
        packed_dev, head_dim, out=ref_rows, pad_rows=bucket_rows - n_rows
    )
    ref_mask = torch.zeros((bucket_rows,), dtype=torch.bool, device=dev)
    ref_mask[:n_rows].copy_(mask_pin[:n_rows].to(dev))
    torch.testing.assert_close(out_rows, ref_rows, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_mask, ref_mask, rtol=0.0, atol=0.0)

    # 2. Verify engram_wait_and_packed_to_fp8_k128_pinned
    t_aligned = ((bucket_rows + 127) // 128) * 128
    k_dim = n_cols * head_dim
    out_fp8 = torch.empty((bucket_rows, k_dim), dtype=torch.float8_e4m3fn, device=dev)
    out_scales = torch.empty((k_dim // 128, t_aligned), dtype=torch.float32, device=dev)
    out_mask_fp8 = torch.ones((bucket_rows,), dtype=torch.bool, device=dev)
    torch.ops.keel_deepseek_v41.engram_wait_and_packed_to_fp8_k128_pinned(
        rows_pin,
        mask_pin,
        ready_flags_pin,
        target_seq_pin,
        num_active_pin,
        out_fp8,
        out_scales,
        out_mask_fp8,
        head_dim,
        0,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(out_mask_fp8, ref_mask, rtol=0.0, atol=0.0)
    # Reconstruct BF16 from K128 FP8 + scales and verify close match against BF16 ref.
    fp8_f32 = out_fp8[:n_rows].to(torch.float32).view(n_rows, k_dim // 128, 128)
    scales_t = out_scales[:, :n_rows].transpose(0, 1).unsqueeze(-1)
    recon = (fp8_f32 * scales_t).reshape(n_rows, k_dim)
    torch.testing.assert_close(
        recon, ref_rows[0, :n_rows].to(torch.float32), rtol=0.15, atol=0.05
    )
    # Pad rows must be exactly zero.
    if n_rows < bucket_rows:
        assert torch.all(out_fp8[n_rows:].view(torch.uint8) == 0)
        assert torch.all(out_scales[:, n_rows:bucket_rows] == 0.0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_reset_grammar_verify_state_and_coalesced_stage() -> None:
    dev = torch.device("cuda")
    row_cap = 320
    grammar_active = torch.ones((row_cap,), dtype=torch.uint8, device=dev)
    forced_tokens = torch.full((row_cap,), 77, dtype=torch.int32, device=dev)
    any_unforced = torch.zeros((1,), dtype=torch.int32, device=dev)
    any_active = torch.zeros((1,), dtype=torch.int32, device=dev)
    stage_active = torch.zeros((1,), dtype=torch.int32, device=dev)
    stage_count = torch.full((1,), 19, dtype=torch.int32, device=dev)
    expected_seq = torch.full((1,), 123, dtype=torch.int64, device=dev)

    torch.ops.keel_deepseek_v41.reset_grammar_verify_state(
        grammar_active,
        forced_tokens,
        any_unforced,
        1,
        any_active,
        1,
        stage_active,
        stage_count,
        True,
        expected_seq,
        999,
        True,
    )
    torch.cuda.synchronize()
    assert torch.all(grammar_active == 0)
    assert torch.all(forced_tokens == -1)
    assert int(any_unforced.item()) == 1
    assert int(any_active.item()) == 1
    assert int(stage_active.item()) == 1
    assert int(stage_count.item()) == 0
    assert int(expected_seq.item()) == 999

    # Test FusedSamplingBuffers coalesced prepare_stage + set_active(False).
    class _StubRing:
        def __init__(self, cap: int) -> None:
            self.row_map = torch.arange(cap, dtype=torch.int32) + 10
            self.ready = torch.zeros((1,), dtype=torch.int64, pin_memory=True)

    ring = _StubRing(row_cap)
    buf = FusedSamplingBuffers(
        dev, 1024, 0, 1024, 64, row_cap, mask_ring=ring
    )
    buf.prepare_stage(seq=55, rows=12)
    torch.cuda.synchronize()
    assert int(buf.any_grammar_active_dev.item()) == 1
    assert int(buf._stage_active.item()) == 1
    assert int(buf._stage_count.item()) == 12
    assert int(buf.any_unforced_row_dev.item()) == 1
    assert int(buf.bitmask_expected_seq_dev.item()) == 55
    torch.testing.assert_close(
        buf._source_rows[:12].cpu(), torch.arange(10, 22, dtype=torch.int32)
    )

    buf.grammar_active_dev.fill_(1)
    buf.forced_tokens_dev.fill_(5)
    buf.any_unforced_row_dev.zero_()
    buf.set_active(False)
    torch.cuda.synchronize()
    assert int(buf.any_grammar_active_dev.item()) == 0
    assert int(buf._stage_active.item()) == 0
    assert int(buf._stage_count.item()) == 0
    assert int(buf.bitmask_expected_seq_dev.item()) == 0
    assert torch.all(buf.grammar_active_dev == 0)
    assert torch.all(buf.forced_tokens_dev == -1)
    assert int(buf.any_unforced_row_dev.item()) == 1


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_misaligned_views_rejected_before_launch() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    L, T_cap, C, B = 2, 4, 2, 2
    K = C * 256
    t_aligned = ((B + 127) // 128) * 128

    raw_src = torch.zeros((L * T_cap * C * 264 + 16,), dtype=torch.uint8, pin_memory=True)
    misaligned_src = raw_src[1 : 1 + L * T_cap * C * 264].view(L, T_cap, C, 264)
    aligned_src = raw_src[: L * T_cap * C * 264].view(L, T_cap, C, 264)
    mask_pin = torch.ones((T_cap,), dtype=torch.uint8, pin_memory=True)
    ready_pin = torch.full((L,), 1, dtype=torch.int32, pin_memory=True)
    target_dev = torch.tensor([1], dtype=torch.int32, device=dev)
    n_active_dev = torch.tensor([B], dtype=torch.int32, device=dev)

    raw_bf16 = torch.zeros((L * B * K + 16,), dtype=torch.bfloat16, device=dev)
    misaligned_bf16_3d = raw_bf16[1 : 1 + L * B * K].view(L, B, K)
    misaligned_bf16_2d = raw_bf16[1 : 1 + B * K].view(B, K)
    aligned_bf16_3d = raw_bf16[: L * B * K].view(L, B, K)
    aligned_bf16_2d = raw_bf16[: B * K].view(B, K)

    raw_fp8 = torch.zeros((B * K + 16,), dtype=torch.uint8, device=dev)
    misaligned_fp8 = raw_fp8[1 : 1 + B * K].view(B, K)
    aligned_fp8 = raw_fp8[: B * K].view(B, K)
    out_scales = torch.zeros((K // 128, t_aligned), dtype=torch.int32, device=dev)
    out_mask = torch.zeros((B,), dtype=torch.uint8, device=dev)

    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_stage_record272_pinned_into_static(
            misaligned_src, mask_pin, aligned_bf16_3d, out_mask, B, 256
        )
    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_stage_record272_pinned_into_static(
            aligned_src, mask_pin, misaligned_bf16_3d, out_mask, B, 256
        )
    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_wait_and_dequant_pinned(
            misaligned_src, mask_pin, ready_pin, target_dev, n_active_dev,
            aligned_bf16_2d, out_mask, 256, 0,
        )
    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_wait_and_dequant_pinned(
            aligned_src, mask_pin, ready_pin, target_dev, n_active_dev,
            misaligned_bf16_2d, out_mask, 256, 0,
        )
    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_wait_and_packed_to_fp8_k128_pinned(
            misaligned_src, mask_pin, ready_pin, target_dev, n_active_dev,
            aligned_fp8, out_scales, out_mask, 256, 0,
        )
    with pytest.raises(RuntimeError, match="aligned"):
        ns.engram_wait_and_packed_to_fp8_k128_pinned(
            aligned_src, mask_pin, ready_pin, target_dev, n_active_dev,
            misaligned_fp8, out_scales, out_mask, 256, 0,
        )
    torch.cuda.synchronize(dev)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_short_mask_no_leakage_and_row_map_bounds() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    L, T_cap, C, B = 2, 4, 2, 4
    K = C * 256
    t_aligned = 128

    packed_pin = torch.zeros((L, T_cap, C, 264), dtype=torch.uint8, pin_memory=True)
    packed_pin[..., :256] = 0x38  # 1.0 in E4M3
    packed_pin[..., 256:] = 127   # scale = 1.0 in UE8M0
    # Backing storage has 1s in rows [1..3], but passed view only exposes row [0].
    mask_full = torch.ones((T_cap,), dtype=torch.uint8, pin_memory=True)
    short_mask = mask_full[:1]
    ready_pin = torch.full((L,), 3, dtype=torch.int32, pin_memory=True)
    target_dev = torch.tensor([3], dtype=torch.int32, device=dev)
    n_active_dev = torch.tensor([3], dtype=torch.int32, device=dev)

    out_bf16 = torch.full((B, K), 9.0, dtype=torch.bfloat16, device=dev)
    out_mask_bf16 = torch.full((B,), 7, dtype=torch.uint8, device=dev)
    ns.engram_wait_and_dequant_pinned(
        packed_pin, short_mask, ready_pin, target_dev, n_active_dev,
        out_bf16, out_mask_bf16, 256, 0,
    )

    out_fp8 = torch.full((B, K), 5, dtype=torch.uint8, device=dev)
    out_scales = torch.full((K // 128, t_aligned), 1.0, dtype=torch.float32, device=dev)
    out_mask_fp8 = torch.full((B,), 7, dtype=torch.uint8, device=dev)
    ns.engram_wait_and_packed_to_fp8_k128_pinned(
        packed_pin, short_mask, ready_pin, target_dev, n_active_dev,
        out_fp8, out_scales, out_mask_fp8, 256, 0,
    )
    torch.cuda.synchronize(dev)

    expected_mask = torch.tensor([1, 0, 0, 0], dtype=torch.uint8, device=dev)
    assert torch.equal(out_mask_bf16, expected_mask)
    assert torch.equal(out_mask_fp8, expected_mask)
    assert torch.all(out_bf16[3] == 0)
    assert torch.all(out_fp8[3] == 0)

    # Test out-of-range row_map & n_active clamping (n_active > T_cap).
    n_active_dev.fill_(999)
    row_map = torch.tensor([-1, 0, 2, 10], dtype=torch.int32, device=dev)
    gflags = torch.tensor([1 << 5], dtype=torch.int32, device=dev)
    ns.engram_wait_and_dequant_pinned(
        packed_pin, short_mask, ready_pin, target_dev, n_active_dev,
        out_bf16, out_mask_bf16, 256, 0, row_map, gflags,
    )
    ns.engram_wait_and_packed_to_fp8_k128_pinned(
        packed_pin, short_mask, ready_pin, target_dev, n_active_dev,
        out_fp8, out_scales, out_mask_fp8, 256, 0, row_map, gflags,
    )
    torch.cuda.synchronize(dev)
    # Only row_map[1] == 0 is within both n_active and short_mask!
    expected_rm_mask = torch.tensor([0, 1, 0, 0], dtype=torch.uint8, device=dev)
    assert torch.equal(out_mask_bf16, expected_rm_mask)
    assert torch.equal(out_mask_fp8, expected_rm_mask)
    assert torch.all(out_bf16[0] == 0)
    assert torch.all(out_bf16[3] == 0)
    assert torch.all(out_fp8[0] == 0)
    assert torch.all(out_fp8[3] == 0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_mixed_gather_validation_empty_and_overlap() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")

    # 1. B=0 empty pinned tensors succeed and still publish ready_seq_pin.
    ws_empty = torch.zeros((1, 4), dtype=torch.int32, device=dev)
    slots_empty = torch.empty((0,), dtype=torch.int32, device=dev)
    is_draft_empty = torch.empty((0,), dtype=torch.uint8, pin_memory=True)
    out_empty = torch.empty((0, 5), dtype=torch.int32, pin_memory=True)
    ready_pin = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
    ns.engram_gather_rec272_tokens_mixed_to_pinned(
        ws_empty, slots_empty, is_draft_empty, None, out_empty, ready_pin, 17, 0, 5
    )
    torch.cuda.synchronize(dev)
    assert int(ready_pin[0].item()) == 17

    # 2. max_qlen=1 (draft_cols=0) succeeds and publishes ready_seq_pin.
    slots1 = torch.zeros((2,), dtype=torch.int32, device=dev)
    is_draft1 = torch.ones((2,), dtype=torch.uint8, pin_memory=True)
    out1 = torch.tensor([11, 22], dtype=torch.int32, pin_memory=True)
    ns.engram_gather_rec272_tokens_mixed_to_pinned(
        ws_empty, slots1, is_draft1, None, out1, ready_pin, 23, 2, 1
    )
    torch.cuda.synchronize(dev)
    assert int(ready_pin[0].item()) == 23
    assert out1.tolist() == [11, 22]

    # 3. Malformed qstarts rejected before launch (non-monotonic, non-zero start,
    # zero-len segment, segment > max_qlen, total > out_numel).
    ws = torch.arange(16, dtype=torch.int32, device=dev).view(4, 4)
    slots = torch.arange(3, dtype=torch.int32, device=dev)
    is_draft = torch.ones((3,), dtype=torch.uint8, pin_memory=True)
    out_pin = torch.full((8,), -1, dtype=torch.int32, pin_memory=True)
    for bad_q in (
        [1, 3, 5, 7],   # q[0] != 0
        [0, 4, 2, 6],   # non-monotonic
        [0, 0, 2, 4],   # zero-length segment
        [0, 6, 7, 8],   # segment 6 > max_qlen=5
        [0, 3, 6, 9],   # total 9 > out_numel=8
    ):
        q_bad = torch.tensor(bad_q, dtype=torch.int32, pin_memory=True)
        with pytest.raises(RuntimeError):
            ns.engram_gather_rec272_tokens_mixed_to_pinned(
                ws, slots, is_draft, q_bad, out_pin, ready_pin, 99, 3, 5
            )
    assert int(ready_pin[0].item()) == 23  # unchanged because no kernel launched

    # 4. Overlapping out_tokens_pin and qstarts_pin / ready_seq_pin rejected.
    slab = torch.zeros((16,), dtype=torch.int32, pin_memory=True)
    slab[:4].copy_(torch.tensor([0, 2, 4, 6], dtype=torch.int32))
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(
            ws, slots, is_draft, slab[:4], slab[:6], None, 0, 3, 5
        )
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(
            ws, slots, is_draft, None, slab[:15], slab[2:3], 7, 3, 5
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_stage_static_layer_and_nrows_bounds_and_empty_pinned() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    C = 2
    K = C * 256

    # Reject L_src < L_dst (prevents stale extra destination layers).
    rows_1l = torch.zeros((1, 4, C, 264), dtype=torch.uint8, pin_memory=True)
    static_2l = torch.full((2, 4, K), 1.0, dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="layers"):
        ns.engram_stage_record272_pinned_into_static(rows_1l, None, static_2l, None, 2, 256)

    # Reject out-of-range n_rows (< 0, > bucket_rows, > T_cap).
    rows_2l = torch.zeros((2, 3, C, 264), dtype=torch.uint8, pin_memory=True)
    for bad_n in (-1, 4, 5):
        with pytest.raises(RuntimeError, match="n_rows"):
            ns.engram_stage_record272_pinned_into_static(rows_2l, None, static_2l, None, bad_n, 256)

    # Empty T_cap=0 pinned tensors with n_rows=0 succeed and zero all destination layers & mask.
    rows_empty = torch.empty((2, 0, C, 264), dtype=torch.uint8, pin_memory=True)
    mask_empty = torch.empty((0,), dtype=torch.uint8, pin_memory=True)
    static_mask = torch.ones((4,), dtype=torch.uint8, device=dev)
    ns.engram_stage_record272_pinned_into_static(
        rows_empty, mask_empty, static_2l, static_mask, 0, 256
    )
    torch.cuda.synchronize(dev)
    assert torch.all(static_2l == 0)
    assert torch.all(static_mask == 0)

    # Dynamic kernels also handle T_cap=0 empty packed_pin and empty mask_pin cleanly.
    ready_pin = torch.full((2,), 1, dtype=torch.int32, pin_memory=True)
    target_dev = torch.tensor([1], dtype=torch.int32, device=dev)
    n_active_dev = torch.tensor([4], dtype=torch.int32, device=dev)
    out_bf16 = torch.full((4, K), 2.0, dtype=torch.bfloat16, device=dev)
    out_mask = torch.ones((4,), dtype=torch.uint8, device=dev)
    ns.engram_wait_and_dequant_pinned(
        rows_empty, mask_empty, ready_pin, target_dev, n_active_dev, out_bf16, out_mask, 256, 0
    )
    out_fp8 = torch.full((4, K), 9, dtype=torch.uint8, device=dev)
    out_scales = torch.full((K // 128, 128), 3.0, dtype=torch.float32, device=dev)
    out_mask_fp8 = torch.ones((4,), dtype=torch.uint8, device=dev)
    ns.engram_wait_and_packed_to_fp8_k128_pinned(
        rows_empty, mask_empty, ready_pin, target_dev, n_active_dev,
        out_fp8, out_scales, out_mask_fp8, 256, 0,
    )
    torch.cuda.synchronize(dev)
    assert torch.all(out_bf16 == 0)
    assert torch.all(out_mask == 0)
    assert torch.all(out_fp8 == 0)
    assert torch.all(out_scales == 0)
    assert torch.all(out_mask_fp8 == 0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_host_only_and_cross_device_validation() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev0 = torch.device("cuda:0")
    L, T_cap, C, B = 2, 4, 2, 2
    K = C * 256

    packed_cuda = torch.zeros((L, T_cap, C, 264), dtype=torch.uint8, device=dev0)
    packed_pin = torch.zeros((L, T_cap, C, 264), dtype=torch.uint8, pin_memory=True)
    mask_cuda = torch.ones((T_cap,), dtype=torch.uint8, device=dev0)
    mask_pin = torch.ones((T_cap,), dtype=torch.uint8, pin_memory=True)
    ready_cuda = torch.full((L,), 1, dtype=torch.int32, device=dev0)
    ready_pin = torch.full((L,), 1, dtype=torch.int32, pin_memory=True)
    target_dev0 = torch.tensor([1], dtype=torch.int32, device=dev0)
    n_active_dev0 = torch.tensor([B], dtype=torch.int32, device=dev0)
    out_bf16_3d = torch.zeros((L, B, K), dtype=torch.bfloat16, device=dev0)
    out_bf16_2d = torch.zeros((B, K), dtype=torch.bfloat16, device=dev0)
    out_fp8 = torch.zeros((B, K), dtype=torch.uint8, device=dev0)
    out_scales = torch.zeros((K // 128, 128), dtype=torch.int32, device=dev0)

    # Host-only *_pin parameters reject CUDA tensors.
    with pytest.raises(RuntimeError, match="CPU pinned"):
        ns.engram_stage_record272_pinned_into_static(packed_cuda, mask_pin, out_bf16_3d, None, B, 256)
    with pytest.raises(RuntimeError, match="mask_pin"):
        ns.engram_stage_record272_pinned_into_static(packed_pin, mask_cuda, out_bf16_3d, None, B, 256)
    with pytest.raises(RuntimeError, match="CPU pinned"):
        ns.engram_wait_and_dequant_pinned(
            packed_cuda, mask_pin, ready_pin, target_dev0, n_active_dev0, out_bf16_2d, None, 256, 0
        )
    with pytest.raises(RuntimeError, match="ready_flags_pin"):
        ns.engram_wait_and_dequant_pinned(
            packed_pin, mask_pin, ready_cuda, target_dev0, n_active_dev0, out_bf16_2d, None, 256, 0
        )
    with pytest.raises(RuntimeError, match="mask_pin"):
        ns.engram_wait_and_packed_to_fp8_k128_pinned(
            packed_pin, mask_cuda, ready_pin, target_dev0, n_active_dev0, out_fp8, out_scales, None, 256, 0
        )

    ws0 = torch.zeros((4, 4), dtype=torch.int32, device=dev0)
    slots0 = torch.zeros((2,), dtype=torch.int32, device=dev0)
    is_draft_cuda = torch.ones((2,), dtype=torch.uint8, device=dev0)
    is_draft_pin = torch.ones((2,), dtype=torch.uint8, pin_memory=True)
    out_tok_cuda = torch.zeros((2, 5), dtype=torch.int32, device=dev0)
    out_tok_pin = torch.zeros((2, 5), dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError, match="row_is_draft_pin"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(
            ws0, slots0, is_draft_cuda, None, out_tok_pin, None, 0, 2, 5
        )
    with pytest.raises(RuntimeError, match="out_tokens_pin"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(
            ws0, slots0, is_draft_pin, None, out_tok_cuda, None, 0, 2, 5
        )

    # Cross-device CUDA parameters rejected when >=2 GPUs are visible.
    if torch.cuda.device_count() >= 2:
        dev1 = torch.device("cuda:1")
        target_dev1 = torch.tensor([1], dtype=torch.int32, device=dev1)
        n_active_dev1 = torch.tensor([B], dtype=torch.int32, device=dev1)
        slots1 = torch.zeros((2,), dtype=torch.int32, device=dev1)
        out_scales1 = torch.zeros((K // 128, 128), dtype=torch.int32, device=dev1)
        with pytest.raises(RuntimeError):
            ns.engram_wait_and_dequant_pinned(
                packed_pin, mask_pin, ready_pin, target_dev1, n_active_dev0, out_bf16_2d, None, 256, 0
            )
        with pytest.raises(RuntimeError):
            ns.engram_wait_and_packed_to_fp8_k128_pinned(
                packed_pin, mask_pin, ready_pin, target_dev0, n_active_dev1, out_fp8, out_scales, None, 256, 0
            )
        with pytest.raises(RuntimeError):
            ns.engram_wait_and_packed_to_fp8_k128_pinned(
                packed_pin, mask_pin, ready_pin, target_dev0, n_active_dev0, out_fp8, out_scales1, None, 256, 0
            )
        with pytest.raises(RuntimeError):
            ns.engram_gather_rec272_tokens_mixed_to_pinned(
                ws0, slots1, is_draft_pin, None, out_tok_pin, None, 0, 2, 5
            )


def test_record272_uint32_alignment_and_high_bit_validation() -> None:
    # 1. Unaligned uint32 NumPy view must stay uint32 with exact high-bit values and 4-byte alignment.
    buf = bytearray(9)
    unaligned = np.ndarray((2,), dtype=np.uint32, buffer=buf, offset=1)
    unaligned[:] = np.array([2**31 + 1, 2**32 - 1], dtype=np.uint32)
    t = Record272ShmLookup._as_cpu_int_tensor(unaligned)
    assert t.dtype == torch.uint32
    assert (t.data_ptr() % 4) == 0
    assert t.to(torch.int64).tolist() == [2**31 + 1, 2**32 - 1]

    lookup = _make_record272_lookup()
    if not lookup.has_native_cpp:
        pytest.skip("native Record272 C++ ops unavailable")

    n_layers = len(lookup.hasher.layer_ids)
    n_cols = lookup.hasher.n_hash_cols
    rows_u32 = torch.zeros((n_layers, 2, n_cols, ENGRAM_RECORD272_PACKED_BYTES), dtype=torch.uint8)
    mask_u32 = torch.zeros((2,), dtype=torch.bool)
    rows_i64 = torch.zeros_like(rows_u32)
    mask_i64 = torch.zeros_like(mask_u32)

    # High-bit uint32 tokens (>= 2^31) must hash identically to int64 tokens (pad/OOB, not negative).
    qstarts = np.array([0, 2], dtype=np.uint32)
    positions = np.array([10, 11], dtype=np.int64)
    lookback = np.array([1, 2], dtype=np.int32)
    lookup.gather_into_pinned(qstarts, positions, lookback, unaligned, rows_u32, mask_u32)
    lookup.gather_into_pinned(
        qstarts, positions, lookback, unaligned.astype(np.int64), rows_i64, mask_i64
    )
    assert torch.equal(rows_u32, rows_i64)
    assert torch.equal(mask_u32, mask_i64)

    # Direct native op rejects unaligned CPU uint32 tensor and malformed/high-bit query_starts.
    unaligned_torch = torch.from_numpy(unaligned)
    if (unaligned_torch.data_ptr() % 4) != 0:
        with pytest.raises(RuntimeError, match="aligned"):
            torch.ops.keel_deepseek_v41.engram_record272_gather_into_pinned(
                lookup._native_handle,
                torch.tensor([0, 2], dtype=torch.int64),
                torch.tensor([10, 11], dtype=torch.int64),
                torch.tensor([1, 2], dtype=torch.int64),
                unaligned_torch,
                rows_u32,
                mask_u32,
                -1,
            )

    for bad_qs in (
        np.array([1, 2], dtype=np.uint32),
        np.array([0, 2**31 + 1], dtype=np.uint32),
        np.array([0, 3, 2], dtype=np.uint32),
    ):
        with pytest.raises(RuntimeError, match="query_starts"):
            lookup.gather_into_pinned(
                bad_qs,
                positions,
                np.zeros((len(bad_qs) - 1) * (lookup.hasher.max_ngram_size - 1), dtype=np.int32),
                np.array([1, 2], dtype=np.int32),
                rows_u32,
                mask_u32,
            )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_delayed_staging_slot_reuse_and_cross_stream_join() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    L, T_cap, C, B = 2, 16, 2, 8
    K = C * 256
    t_aligned = 128

    # 1. Delayed host publish + repeated slab reuse with changing payload and seq.
    packed_pin = torch.zeros((L, T_cap, C, 264), dtype=torch.uint8, pin_memory=True)
    mask_pin = torch.zeros((T_cap,), dtype=torch.uint8, pin_memory=True)
    ready_pin = torch.zeros((L,), dtype=torch.int32, pin_memory=True)
    target_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
    n_active_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
    out_bf16 = torch.empty((B, K), dtype=torch.bfloat16, device=dev)
    out_fp8 = torch.empty((B, K), dtype=torch.float8_e4m3fn, device=dev)
    out_scales = torch.empty((K // 128, t_aligned), dtype=torch.float32, device=dev)
    out_mask = torch.empty((B,), dtype=torch.uint8, device=dev)

    for step, (n_act, fp8_byte) in enumerate([(3, 0x38), (6, 0x40)], start=1):
        target_dev.fill_(step)
        n_active_dev.fill_(n_act)

        def _publish(s: int = step, na: int = n_act, val: int = fp8_byte) -> None:
            time.sleep(0.005)
            packed_pin[0, :na, :, :256] = val
            packed_pin[0, :na, :, 256:] = 127
            mask_pin[:na] = 1
            mask_pin[na:] = 0
            ready_pin[0] = s

        th = threading.Thread(target=_publish, daemon=True)
        th.start()
        ns.engram_wait_and_dequant_pinned(
            packed_pin, mask_pin, ready_pin, target_dev, n_active_dev,
            out_bf16, out_mask, 256, 0,
        )
        ns.engram_wait_and_packed_to_fp8_k128_pinned(
            packed_pin, mask_pin, ready_pin, target_dev, n_active_dev,
            out_fp8, out_scales, out_mask, 256, 0,
        )
        torch.cuda.synchronize(dev)
        th.join(timeout=5.0)
        assert not th.is_alive()

        expected_val = float(torch.tensor([fp8_byte], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item())
        assert torch.allclose(out_bf16[:n_act].float(), torch.full((n_act, K), expected_val, device=dev))
        assert torch.all(out_bf16[n_act:] == 0)
        assert torch.all(out_mask[:n_act] == 1)
        assert torch.all(out_mask[n_act:] == 0)
        # Verify delayed FP8 payload, active scales, padded rows, and padded scale tail.
        fp8_f32 = out_fp8[:n_act].to(torch.float32).view(n_act, K // 128, 128)
        scales_t = out_scales[:, :n_act].transpose(0, 1).unsqueeze(-1)
        recon = (fp8_f32 * scales_t).reshape(n_act, K)
        assert torch.allclose(recon, torch.full((n_act, K), expected_val, device=dev), rtol=0.1, atol=0.05)
        assert torch.all(out_scales[:, :n_act] > 0.0)
        assert torch.all(out_fp8[n_act:].view(torch.uint8) == 0)
        assert torch.all(out_scales[:, n_act:] == 0.0)

    # 2. Cross-stream event join with explicit producer->aux->consumer handoff (no full-device sync).
    prod_stream = torch.cuda.current_stream(dev)
    aux_stream = torch.cuda.Stream(device=dev)
    cons_stream = torch.cuda.Stream(device=dev)
    ws = torch.arange(32, dtype=torch.int32, device=dev).view(8, 4) + 700
    slots = torch.tensor([2, 5, 1], dtype=torch.int32, device=dev)
    prod_ev = torch.cuda.Event()
    prod_ev.record(prod_stream)

    is_draft = torch.tensor([1, 0, 1], dtype=torch.uint8, pin_memory=True)
    qstarts = torch.tensor([0, 3, 5, 8], dtype=torch.int32, pin_memory=True)
    out_tok = torch.tensor([10, -1, -1, 20, 21, 30, -1, -1], dtype=torch.int32, pin_memory=True)
    ready_seq = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
    gather_ev = torch.cuda.Event()
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(prod_ev)
        ns.engram_gather_rec272_tokens_mixed_to_pinned(
            ws, slots, is_draft, qstarts, out_tok, ready_seq, 88, 3, 5
        )
        gather_ev.record(aux_stream)

    got_tok_dev = torch.empty((8,), dtype=torch.int32, device=dev)
    got_ready_dev = torch.empty((1,), dtype=torch.int64, device=dev)
    cons_ev = torch.cuda.Event()
    with torch.cuda.stream(cons_stream):
        cons_stream.wait_event(gather_ev)
        got_tok_dev.copy_(out_tok, non_blocking=True)
        got_ready_dev.copy_(ready_seq, non_blocking=True)
        cons_ev.record(cons_stream)
    cons_ev.synchronize()
    assert int(got_ready_dev.cpu().item()) == 88
    ws_cpu = ws.cpu().tolist()
    assert got_tok_dev.cpu().tolist() == [10, ws_cpu[2][0], ws_cpu[2][1], 20, 21, 30, ws_cpu[1][0], ws_cpu[1][1]]


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_controller_mixed_gather_dataclass_validation() -> None:
    """Verify Record272MixedGather rejects malformed qstarts before writing host anchors."""
    from types import SimpleNamespace

    dev = torch.device("cuda:0")
    lookup = _make_record272_lookup()
    cfg = SimpleNamespace(
        engram_layer_ids=lookup.hasher.layer_ids,
        engram_raw_config={
            "engram_max_ngram_size": lookup.hasher.max_ngram_size,
            "engram_n_heads": lookup.hasher.n_heads,
            "engram_head_dim": lookup.hasher.head_dim,
        },
    )
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=64, device=dev)
    ctrl.attach_record272_lookup(lookup)
    try:
        gather_op = torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned
        ws = torch.arange(32, dtype=torch.int32, device=dev).view(8, 4) + 100
        slots = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
        mg = Record272MixedGather(
            gather_op=gather_op,
            draft_tokens_ws=ws,
            req_slot_ids=slots,
            is_draft_flags=[True, False, True],
            member_tokens=[[5, 0, 0, 0], [6, 7], [8, 0, 0, 0]],
            max_qlen=4,
            uniform_qlen=False,
        )
        assert ctrl._rec272_tokens_d2h_pin is not None
        ctrl._rec272_tokens_d2h_pin.fill_(-77)
        with pytest.raises(ValueError, match="segment length"):
            ctrl.begin_async_record272_step(
                query_starts=[0, 4, 2, 6],
                positions=[0, 1, 2, 3, 4, 5],
                lookback_tokens=[-1] * 6,
                tokens=[5, 6, 8],
                num_reqs=6,
                mixed_gather=mg,
            )
        # Host buffer must remain untouched when validation fails.
        assert torch.all(ctrl._rec272_tokens_d2h_pin == -77)

        # Draft member length mismatch, positions mismatch, and trailing qstarts entry
        # must all fail BEFORE mutating the host lane.
        bad_draft = Record272MixedGather(
            gather_op=gather_op,
            draft_tokens_ws=ws,
            req_slot_ids=slots[:1],
            is_draft_flags=[True],
            member_tokens=[[5]],
            max_qlen=3,
            uniform_qlen=False,
        )
        with pytest.raises(ValueError, match="member_tokens length"):
            ctrl.begin_async_record272_step([0, 3], [0, 1, 2], [1, 2], [5], num_reqs=3, mixed_gather=bad_draft)
        assert torch.all(ctrl._rec272_tokens_d2h_pin == -77)

        mg1 = Record272MixedGather(
            gather_op=gather_op,
            draft_tokens_ws=ws,
            req_slot_ids=slots[:1],
            is_draft_flags=[True],
            member_tokens=[[5, 0, 0]],
            max_qlen=3,
            uniform_qlen=False,
        )
        with pytest.raises(ValueError, match="positions length"):
            ctrl.begin_async_record272_step([0, 3], [0, 1], [1, 2], [5], num_reqs=3, mixed_gather=mg1)
        assert torch.all(ctrl._rec272_tokens_d2h_pin == -77)

        with pytest.raises(ValueError, match="query_starts prefix"):
            ctrl.begin_async_record272_step([0, 3, 3], [0, 1, 2], [1, 2], [5], num_reqs=3, mixed_gather=mg1)
        assert torch.all(ctrl._rec272_tokens_d2h_pin == -77)

        # Multi-element numpy array tail for host row succeeds cleanly.
        mg_np = Record272MixedGather(
            gather_op=gather_op,
            draft_tokens_ws=ws,
            req_slot_ids=slots[:2],
            is_draft_flags=[True, False],
            member_tokens=[[5], np.array([6, 7, 8], dtype=np.int32)],
            max_qlen=3,
            uniform_qlen=False,
        )
        jid = ctrl.begin_async_record272_step(
            [0, 1, 4], [0, 0, 1, 2], [0, 1, 2, 3], [5, 6], num_reqs=4, mixed_gather=mg_np
        )
        ctrl.wait_async_record272_step(jid)

        # B=0 empty batch with qstarts=[0] succeeds end-to-end.
        mg_empty = Record272MixedGather(
            gather_op=gather_op,
            draft_tokens_ws=ws,
            req_slot_ids=slots[:0],
            is_draft_flags=[],
            member_tokens=[],
            max_qlen=3,
            uniform_qlen=False,
        )
        jid0 = ctrl.begin_async_record272_step(
            [0], [], [], [], num_reqs=0, mixed_gather=mg_empty
        )
        ctrl.wait_async_record272_step(jid0)
    finally:
        ctrl.detach_record272_lookup()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_reset_grammar_verify_state_alignment_and_overlap() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    block = torch.zeros((64,), device=dev, dtype=torch.uint8)

    class _CudaView:
        def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str) -> None:
            self.__cuda_array_interface__ = {
                "shape": shape,
                "typestr": typestr,
                "data": (ptr, False),
                "version": 3,
                "strides": None,
                "stream": None,
            }

    misaligned_i32 = torch.as_tensor(_CudaView(block.data_ptr() + 1, (1,), "<i4"), device=dev)
    with pytest.raises(RuntimeError, match="forced_tokens.*4-byte aligned"):
        ns.reset_grammar_verify_state(
            None, misaligned_i32, None, 1, None, 0, None, None, False, None, 0, False
        )
    misaligned_i64 = torch.as_tensor(_CudaView(block.data_ptr() + 4, (1,), "<i8"), device=dev)
    with pytest.raises(RuntimeError, match="expected_seq.*8-byte aligned"):
        ns.reset_grammar_verify_state(
            None, None, None, 1, None, 0, None, None, False, misaligned_i64, 99, True
        )

    # Overlapping writable ranges must fail before launch.
    pack = torch.zeros((8,), dtype=torch.int32, device=dev)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.reset_grammar_verify_state(
            None, pack[:2], pack[1:2], 1, None, 0, None, None, False, None, 0, False
        )
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.reset_grammar_verify_state(
            pack[:4].view(torch.uint8), None, pack[0:1], 1, None, 0, None, None, False, None, 0, False
        )

    # Subsequent valid reset with disjoint slices of the same buffer succeeds cleanly.
    ga = torch.ones((16,), dtype=torch.uint8, device=dev)
    ft = torch.full((16,), 5, dtype=torch.int32, device=dev)
    ns.reset_grammar_verify_state(
        ga, ft, pack[3:4], 1, pack[0:1], 1, pack[1:2], pack[2:3], True,
        pack[4:6].view(torch.int64), 1234, True,
    )
    torch.cuda.synchronize(dev)
    assert not ga.any()
    assert torch.all(ft == -1)
    assert pack[:4].tolist() == [1, 1, 0, 1]
    assert int(pack[4:6].view(torch.int64).item()) == 1234


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_complete_overlap_and_zero_layer_and_cpu_ready_alignment() -> None:
    ns = torch.ops.keel_deepseek_v41
    dev = torch.device("cuda:0")
    ws = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    flag = torch.tensor([1], dtype=torch.uint8, pin_memory=True)

    # 1. width=1 ready==out rejected before publish; anchor untouched.
    out1 = torch.tensor([321], dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(ws, slots, flag, None, out1, out1, 888, 1, 1)
    assert out1.tolist() == [321]

    # 2. ready overlaps qstarts rejected before publish; qstarts untouched.
    out2 = torch.tensor([321, 0], dtype=torch.int32, pin_memory=True)
    q = torch.tensor([0, 2], dtype=torch.int32, pin_memory=True)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(ws, slots, flag, q, out2, q[1:], 777, 1, 2)
    assert q.tolist() == [0, 2]
    assert out2.tolist() == [321, 0]

    # 3. Pinned req_slot_ids overlapping out_tokens_pin rejected.
    n = 257
    slab = torch.zeros((n * 2 + 255,), dtype=torch.int32, pin_memory=True)
    flags_n = torch.ones((n,), dtype=torch.uint8, pin_memory=True)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_gather_rec272_tokens_mixed_to_pinned(ws, slab[:n], flags_n, None, slab[255:], None, 0, n, 2)

    # 4. Disjoint slices of the same pinned slab succeed.
    disjoint = torch.zeros((16,), dtype=torch.int32, pin_memory=True)
    disjoint[0] = 0
    disjoint[1:3].copy_(torch.tensor([0, 2], dtype=torch.int32))
    disjoint[3:5].copy_(torch.tensor([321, -1], dtype=torch.int32))
    ns.engram_gather_rec272_tokens_mixed_to_pinned(
        ws, disjoint[0:1], flag, disjoint[1:3], disjoint[3:5], disjoint[5:6], 55, 1, 2
    )
    torch.cuda.synchronize(dev)
    assert disjoint[3:5].tolist() == [321, 10]
    assert int(disjoint[5].item()) == 55

    # 5. static_mask vs static_rows overlap & L_dst==0 with non-empty static_mask rejected.
    x = torch.full((1, 1, 1, 264), 56, dtype=torch.uint8, pin_memory=True)
    x[..., 256:] = 127
    y = torch.zeros((1, 1, 256), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_stage_record272_pinned_into_static(x, flag, y, y.view(torch.uint8).flatten()[:1], 1, 256)
    x0 = torch.empty((0, 0, 1, 264), dtype=torch.uint8, pin_memory=True)
    y0 = torch.empty((0, 3, 256), dtype=torch.bfloat16, device=dev)
    m3 = torch.ones((3,), dtype=torch.uint8, device=dev)
    with pytest.raises(RuntimeError, match="0 layers"):
        ns.engram_stage_record272_pinned_into_static(x0, None, y0, m3, 0, 256)
    assert m3.tolist() == [1, 1, 1]

    # 6. Dynamic BF16 & FP8 mask vs payload/scales/control overlap rejected.
    ready_p = torch.tensor([1], dtype=torch.int32, pin_memory=True)
    y2d = torch.empty((1, 256), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_wait_and_dequant_pinned(x, flag, ready_p, ready_p, ready_p, y2d, y2d.view(torch.uint8).flatten()[:1], 256, 0)
    fp = torch.empty((1, 256), dtype=torch.uint8, device=dev)
    sc = torch.empty((2, 128), dtype=torch.float32, device=dev)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_wait_and_packed_to_fp8_k128_pinned(x, flag, ready_p, ready_p, ready_p, fp, sc, fp.flatten()[:1], 256, 0)
    with pytest.raises(RuntimeError, match="overlaps"):
        ns.engram_wait_and_packed_to_fp8_k128_pinned(x, flag, ready_p, ready_p, ready_p, fp, sc, sc.view(torch.uint8).flatten()[:1], 256, 0)

    # 7. CPU ready_flags 1-byte-offset rejected in submit_async.
    lookup = _make_record272_lookup()
    try:
        raw_ready = torch.zeros((32,), dtype=torch.uint8, pin_memory=True)
        bad_ready = torch.from_numpy(np.ndarray((2,), dtype=np.uint32, buffer=raw_ready.numpy(), offset=1))
        out_rows = torch.zeros((2, 1, lookup.hasher.n_hash_cols, 264), dtype=torch.uint8, pin_memory=True)
        with pytest.raises(RuntimeError, match="ready_flags.*4-byte aligned"):
            lookup.submit_async([0, 1], [3], [0, 1], [4], out_rows, None, bad_ready, 31)
    finally:
        lookup.close()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_controller_static_bounds_and_device_validation() -> None:
    from types import SimpleNamespace

    dev0 = torch.device("cuda:0")
    lookup = _make_record272_lookup()
    h = lookup.hasher
    cfg = SimpleNamespace(
        engram_layer_ids=h.layer_ids,
        engram_raw_config={
            "engram_max_ngram_size": h.max_ngram_size,
            "engram_n_heads": h.n_heads,
            "engram_head_dim": h.head_dim,
        },
    )
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=64, device=dev0)
    ctrl.attach_record272_lookup(lookup)
    try:
        # Reject L_src < L_dst (both non-empty and empty) and out-of-capacity n_rows before fallback.
        for l_dst, n_req, n_tok in ((3, 1, 1), (3, 0, 0), (2, 2, 2), (2, 4, 1)):
            y = torch.full((l_dst, 1, h.n_hash_cols * 256), -27, dtype=torch.bfloat16, device=dev0)
            m = torch.ones((1,), dtype=torch.bool, device=dev0)
            with pytest.raises(RuntimeError):
                ctrl.lookup_from_record272_into_static(
                    lookup, [0, n_tok], list(range(n_tok)), [1, 2], [3] * n_tok,
                    y, m, num_reqs=n_req, async_h2d=False,
                )
            assert torch.all(y == -27)
            assert torch.all(m)

        # Reject cross-device CUDA targets when >= 2 GPUs are visible.
        if torch.cuda.device_count() >= 2:
            dev1 = torch.device("cuda:1")
            y1 = torch.empty((2, 1, h.n_hash_cols * 256), dtype=torch.bfloat16, device=dev1)
            m1 = torch.empty((1,), dtype=torch.bool, device=dev1)
            with pytest.raises(RuntimeError, match="cuda:0"):
                ctrl.lookup_from_record272_into_static(
                    lookup, [0, 1], [0], [1, 2], [3], y1, m1, num_reqs=1, async_h2d=False
                )
            ws1 = torch.tensor([[10, 11]], dtype=torch.int32, device=dev1)
            sl1 = torch.tensor([0], dtype=torch.int32, device=dev1)
            mg1 = Record272MixedGather(
                torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned,
                ws1, sl1, [True], [[5, 0, 0]], 3, False,
            )
            with pytest.raises(RuntimeError, match="cuda:0"):
                ctrl.begin_async_record272_step([0, 3], [0, 1, 2], [1, 2], [5], num_reqs=3, mixed_gather=mg1)

        # Pre-write validation catches short ws, int64 slots, 2D positions, and wrong-device anchor
        # BEFORE mutating the host lane.
        gather_op = torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned
        ws0 = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32, device=dev0)
        sl0 = torch.tensor([0], dtype=torch.int32, device=dev0)
        assert ctrl._rec272_tokens_d2h_pin is not None
        lane = ctrl.record272_input_lane
        ctrl._rec272_tokens_d2h_pin[lane, :6].fill_(-777)
        with pytest.raises(ValueError, match="draft_tokens_ws"):
            ctrl.begin_async_record272_step(
                [0, 3], [0, 1, 2], [1, 2], [5],
                mixed_gather=Record272MixedGather(gather_op, ws0[:, :1], sl0, [True], [[5, 0, 0]], 3, False),
            )
        assert torch.all(ctrl._rec272_tokens_d2h_pin[lane, :6] == -777)
        with pytest.raises(ValueError, match="req_slot_ids"):
            ctrl.begin_async_record272_step(
                [0, 3], [0, 1, 2], [1, 2], [5],
                mixed_gather=Record272MixedGather(gather_op, ws0, sl0.long(), [True], [[5, 0, 0]], 3, False),
            )
        assert torch.all(ctrl._rec272_tokens_d2h_pin[lane, :6] == -777)
        with pytest.raises(ValueError, match="1D"):
            ctrl.begin_async_record272_step(
                [0, 3], np.zeros((3, 2), dtype=np.int32), [1, 2], [5],
                mixed_gather=Record272MixedGather(gather_op, ws0, sl0, [True], [[5, 0, 0]], 3, False),
            )
        assert torch.all(ctrl._rec272_tokens_d2h_pin[lane, :6] == -777)
        if torch.cuda.device_count() >= 2:
            with pytest.raises(RuntimeError, match="cuda:0"):
                ctrl.begin_async_record272_step(
                    [0, 3], [0, 1, 2], [1, 2], torch.tensor([5], dtype=torch.int32, device="cuda:1"),
                    mixed_gather=Record272MixedGather(gather_op, ws0, sl0, [True], [[5, 0, 0]], 3, False),
                )
            assert torch.all(ctrl._rec272_tokens_d2h_pin[lane, :6] == -777)
    finally:
        ctrl.detach_record272_lookup()
        lookup.close()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_unindexed_cuda_controller_pins_construction_device() -> None:
    """Controller created with unindexed torch.device('cuda') must stay pinned to its creation GPU."""
    from types import SimpleNamespace

    if torch.cuda.device_count() < 2:
        pytest.skip("requires >= 2 CUDA devices")

    lookup = _make_record272_lookup()
    h = lookup.hasher
    cfg = SimpleNamespace(
        engram_layer_ids=h.layer_ids,
        engram_raw_config={
            "engram_max_ngram_size": h.max_ngram_size,
            "engram_n_heads": h.n_heads,
            "engram_head_dim": h.head_dim,
        },
    )
    torch.cuda.set_device(0)
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=64, device=torch.device("cuda"))
    ctrl.attach_record272_lookup(lookup)
    try:
        assert ctrl.device == torch.device("cuda:0")
        assert ctrl._h2d_stream is not None and ctrl._h2d_stream.device == torch.device("cuda:0")

        # 1. Valid static & mixed execution on cuda:0.
        z0 = torch.empty((2, 1, h.n_hash_cols * 256), dtype=torch.bfloat16, device="cuda:0")
        m0 = torch.empty((1,), dtype=torch.bool, device="cuda:0")
        ctrl.lookup_from_record272_into_static(
            lookup, [0, 1], [0], [1, 2], [3], z0, m0, num_reqs=1, async_h2d=False
        )
        torch.cuda.synchronize(0)
        ref0 = z0.clone()

        # 2. Switch active CUDA device to cuda:1 and pass cuda:1 inputs -> must reject cleanly
        #    leaving both destination buffers and host input lane completely untouched.
        y1 = torch.full((2, 1, h.n_hash_cols * 256), -27, dtype=torch.bfloat16, device="cuda:1")
        m1 = torch.ones((1,), dtype=torch.bool, device="cuda:1")
        ws1 = torch.tensor([[10, 11]], dtype=torch.int32, device="cuda:1")
        sl1 = torch.tensor([0], dtype=torch.int32, device="cuda:1")
        gather_op = torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned
        mg1 = Record272MixedGather(gather_op, ws1, sl1, [True], [[5, 0, 0]], 3, False)
        assert ctrl._rec272_tokens_d2h_pin is not None
        lane = ctrl.record272_input_lane
        ctrl._rec272_tokens_d2h_pin[lane, :3].fill_(-777)

        with torch.cuda.device(1):
            with pytest.raises(RuntimeError, match="cuda:0"):
                ctrl.lookup_from_record272_into_static(
                    lookup, [0, 1], [0], [1, 2], [3], y1, m1, num_reqs=1, async_h2d=False
                )
            with pytest.raises(RuntimeError, match="cuda:0"):
                ctrl.begin_async_record272_step(
                    [0, 3], [0, 1, 2], [1, 2], [5], num_reqs=3, mixed_gather=mg1
                )
        torch.cuda.synchronize(1)
        assert torch.all(y1 == -27)
        assert torch.all(m1)
        assert torch.all(ctrl._rec272_tokens_d2h_pin[lane, :3] == -777)

        # 3. Back on cuda:0, safe reuse of static & mixed paths succeeds with exact output.
        z0.zero_()
        ctrl.lookup_from_record272_into_static(
            lookup, [0, 1], [0], [1, 2], [3], z0, m0, num_reqs=1, async_h2d=False
        )
        torch.cuda.synchronize(0)
        assert torch.equal(z0, ref0)
        ws0 = torch.tensor([[10, 11]], dtype=torch.int32, device="cuda:0")
        sl0 = torch.tensor([0], dtype=torch.int32, device="cuda:0")
        mg0 = Record272MixedGather(gather_op, ws0, sl0, [True], [[5, 0, 0]], 3, False)
        jid = ctrl.begin_async_record272_step(
            [0, 3], [0, 1, 2], [1, 2], [5], num_reqs=3, mixed_gather=mg0
        )
        ctrl.wait_async_record272_step(jid)
        assert ctrl._rec272_tokens_d2h_pin[lane, :3].tolist() == [5, 10, 11]
    finally:
        torch.cuda.set_device(0)
        ctrl.detach_record272_lookup()
        lookup.close()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="requires CUDA + compiled _C")
def test_mixed_record272_gather_host_k7_with_neural_k5_k3_k1() -> None:
    """Mixed host (K=7) and neural (K=5,3,1) gather separates qlen and draft_cols."""
    dev = torch.device("cuda:0")
    gather_op = torch.ops.keel_deepseek_v41.engram_gather_rec272_tokens_mixed_to_pinned

    # Neural draft workspace has 5 cols while host requests have K_host=7 (8 rows).
    ws = torch.tensor(
        [
            [101, 102, 103, 104, 105],  # slot 0 (K_neural=5)
            [201, 202, 203, 204, 205],  # slot 1 (K_neural=3)
            [301, 302, 303, 304, 305],  # slot 2 (K_neural=1)
            [401, 402, 403, 404, 405],  # slot 3 (host - must not be read)
        ],
        dtype=torch.int32,
        device=dev,
    )
    member_tokens = [
        [900, 901, 902, 903, 904, 905, 906, 907],  # req 0: host K_host=7 (seg=8)
        [100, 0, 0, 0, 0, 0],                       # req 1: neural K_neural=5 (seg=6)
        [200, 0, 0, 0],                             # req 2: neural K_neural=3 (seg=4)
        [300, 0],                                   # req 3: neural K_neural=1 (seg=2)
    ]
    is_draft = [False, True, True, True]
    slots = torch.tensor([3, 0, 1, 2], dtype=torch.int32, device=dev)
    qstarts_list = [0, 8, 14, 18, 20]
    total_rows = qstarts_list[-1]

    out_pin = torch.full((total_rows,), -1, dtype=torch.int32, pin_memory=True)
    # Host pre-fills anchors and host tails (identical to begin_async_record272_step).
    for b, toks in enumerate(member_tokens):
        r0 = qstarts_list[b]
        out_pin[r0] = toks[0]
        if not is_draft[b]:
            out_pin[r0 + 1 : r0 + len(toks)] = torch.tensor(toks[1:], dtype=torch.int32)
    flags_pin = torch.tensor(
        [1 if f else 0 for f in is_draft], dtype=torch.uint8, pin_memory=True
    )
    qstarts_pin = torch.tensor(qstarts_list, dtype=torch.int32, pin_memory=True)
    ready_pin = torch.zeros((1,), dtype=torch.int64, pin_memory=True)

    # Test both implicit max_draft_cols (-1) and explicit max_draft_cols=5.
    for explicit_cols in (-1, 5):
        ready_pin.zero_()
        gather_op(
            ws,
            slots,
            flags_pin,
            qstarts_pin,
            out_pin,
            ready_pin,
            77,
            len(member_tokens),
            8,
            explicit_cols,
        )
        torch.cuda.synchronize(dev)
        expected = [
            900, 901, 902, 903, 904, 905, 906, 907,
            100, 101, 102, 103, 104, 105,
            200, 201, 202, 203,
            300, 301,
        ]
        assert out_pin.tolist() == expected
        assert int(ready_pin.item()) == 77

    # Neural request claiming seg=8 (> 5 draft_tokens_ws cols) MUST still be rejected!
    bad_flags = torch.tensor([1, 1, 1, 1], dtype=torch.uint8, pin_memory=True)
    with pytest.raises(RuntimeError, match="draft_tokens_ws"):
        gather_op(ws, slots, bad_flags, qstarts_pin, out_pin, None, 0, 4, 8, -1)

    # Explicit max_draft_cols smaller than an actual neural span must be rejected.
    with pytest.raises(RuntimeError, match="max_draft_cols"):
        gather_op(ws, slots, flags_pin, qstarts_pin, out_pin, None, 0, 4, 8, 4)

    # All-host wide K_host=7 batch with 0 neural draft columns succeeds cleanly.
    host_only_flags = torch.tensor([0, 0, 0, 0], dtype=torch.uint8, pin_memory=True)
    ready_pin.zero_()
    gather_op(ws, slots, host_only_flags, qstarts_pin, out_pin, ready_pin, 88, 4, 8, 0)
    torch.cuda.synchronize(dev)
    assert int(ready_pin.item()) == 88
