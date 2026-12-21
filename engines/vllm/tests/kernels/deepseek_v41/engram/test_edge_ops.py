# SPDX-License-Identifier: Apache-2.0
"""GPU parity, async non-blocking, and CUDA Graph tests for edge ops.

Covers:
1. `vision.py`: strided-slice image token layout equivalence vs `image_token_types`,
   async non-blocking `PrefetchMediaOp` host time (<0.5 ms), `ready_evt` clearing and
   `record_stream` eviction safety.
2. `engram.py` + `engram_dequant_fp8_e8m0_to_bf16`: exhaustive 256x256 FP8+UE8M0
   bit-exactness, Decode/Verify/Prefill shapes, GPU `row_indices` gather, direct-to-static
   `copy_into_static_buffers` with zero-padding, and 50-replay CUDA Graph determinism.
3. `dspark.py` + `draft_seed_norm_rope_quant_insert` + strided `trim_lm` + SM90a
   `dspark_rmsnorm_bf16` / `dspark_fp8_linear`): bit-exact 3-layer DraftSeed SWA ring
   parity, zero-copy strided `rmsnorm_lm_head` / `lm_head_forward` / `compute_sharded_base_logits`,
   and 50-replay CUDA Graph determinism.
"""

from __future__ import annotations

import fcntl
import os
import time
import types

import pytest
import torch
import torch.nn as nn

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.shm_ring import F_ADD_SEALS, F_SEAL_SHRINK, memfd_create
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.dspark import KeelDSparkDraftModel
from vllm.keel.models.deepseek_v41.engram import (
    KeelEngramController,
    dequant_packed_fp8_e8m0_to_bf16,
)
from vllm.keel.models.deepseek_v41.kernel_types import MediaSpanRef, StepEngramRef
from vllm.keel.models.deepseek_v41.vision import KeelDeepSeekV41Vision
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    image_token_types,
)

pytestmark = pytest.mark.gpu

CUDA_AVAILABLE = torch.cuda.is_available()


def _mini_cfg() -> DeepSeekV41Config:
    raw = {
        "vocab_size": 129280,
        "hidden_size": 5120,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "rms_norm_eps": 1e-20,
        "engram_layer_ids": [1, 14],
        "engram_max_ngram_size": 4,
        "engram_n_heads": 8,
        "engram_head_dim": 128,
        "num_draft_layers": 3,
        "dspark_target_layer_ids": [10, 20, 30],
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    return DeepSeekV41Config.from_dict(raw)


def _ref_dequant_fp8_e8m0(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    scale_cols = head_dim // 32
    w_u8 = packed[..., :head_dim]
    s_u8 = packed[..., head_dim : head_dim + scale_cols]
    w_f32 = w_u8.view(torch.float8_e4m3fn).to(torch.float32)
    s_i32 = s_u8.to(torch.int32)
    valid = (s_i32 != 0) & (s_i32 != 255)
    s_f32 = torch.where(
        valid,
        (s_i32 << 23).view(torch.float32),
        torch.zeros((), dtype=torch.float32, device=packed.device),
    )
    return (w_f32.view(*packed.shape[:-1], scale_cols, 32) * s_f32.unsqueeze(-1)).reshape(
        *packed.shape[:-1], head_dim
    ).to(torch.bfloat16)


def _ref_rmsnorm_bf16(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(torch.bfloat16)


def _ref_fp8_block_linear(
    x: torch.Tensor, w_fp8: torch.Tensor, s_u8: torch.Tensor
) -> torch.Tensor:
    n, k = w_fp8.shape
    bn = n // s_u8.shape[0]
    bk = k // s_u8.shape[1]
    s_i32 = s_u8.to(torch.int32)
    s_f32 = torch.where(
        s_i32 == 0,
        torch.full_like(s_i32, 2.0**-127, dtype=torch.float32),
        (s_i32 << 23).view(torch.float32),
    )
    s_exp = s_f32.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    w_f32 = w_fp8.to(torch.float32) * s_exp
    return torch.mm(x.float(), w_f32.t()).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Vision async prefetch & strided layout tests


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (1, 7), (5, 1), (4, 6), (16, 16)])
def test_vision_strided_layout_bit_exact_and_async(grid_h: int, grid_w: int) -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg()
    vis = KeelDeepSeekV41Vision(cfg, None, device=device, dry_run=True)
    vis.dry_run = False
    h_dim = cfg.hidden_size
    vis.image_start = nn.Parameter(
        torch.randn(h_dim, dtype=torch.bfloat16, device=device), requires_grad=False
    )
    vis.image_newline = nn.Parameter(
        torch.randn(h_dim, dtype=torch.bfloat16, device=device), requires_grad=False
    )
    vis.image_end = nn.Parameter(
        torch.randn(h_dim, dtype=torch.bfloat16, device=device), requires_grad=False
    )

    fixed_aligned = torch.randn(
        (grid_h * grid_w, h_dim), dtype=torch.bfloat16, device=device
    )

    class _StubViT(nn.Module):
        def forward(self, patches: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
            return patches

    class _StubAligner(nn.Module):
        def forward(self, x: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
            return fixed_aligned

    vis.vision = _StubViT()
    vis.aligner = _StubAligner()

    p = vis.patch_size
    rgb = torch.randint(0, 256, (grid_h * p, grid_w * p, 3), dtype=torch.uint8)
    got = vis._encode_one_on_current_stream(rgb, grid_h, grid_w)

    # Compare bit-exact against original boolean-mask image_token_types layout.
    types_dev = image_token_types(grid_h, grid_w).to(device)
    ref = torch.empty((types_dev.shape[0], h_dim), dtype=torch.bfloat16, device=device)
    ref[types_dev == IMAGE] = fixed_aligned
    ref[types_dev == IMAGE_START] = vis.image_start
    ref[types_dev == IMAGE_NEW_LINE] = vis.image_newline
    ref[types_dev == IMAGE_END] = vis.image_end

    assert torch.equal(got, ref)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_vision_prefetch_nonblocking_and_chunked_eviction_safety() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg()
    vis = KeelDeepSeekV41Vision(cfg, None, device=device, dry_run=True)
    vis.dry_run = False
    h_dim = cfg.hidden_size
    vis.image_start = nn.Parameter(
        torch.ones(h_dim, dtype=torch.bfloat16, device=device) * 1.0, requires_grad=False
    )
    vis.image_newline = nn.Parameter(
        torch.ones(h_dim, dtype=torch.bfloat16, device=device) * 2.0, requires_grad=False
    )
    vis.image_end = nn.Parameter(
        torch.ones(h_dim, dtype=torch.bfloat16, device=device) * 3.0, requires_grad=False
    )

    # Heavy GPU-compute stub (~6-10 ms with minimal Python launches) so any
    # implicit CUDA sync shows up immediately in host wall-clock time.
    big_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device) * 0.01
    big_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=device) * 0.01
    proj = torch.randn((256, h_dim), dtype=torch.bfloat16, device=device) * 0.01

    class _SlowGpuViT(nn.Module):
        def forward(self, patches: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
            y = big_a
            for _ in range(4):
                y = torch.mm(y, big_b)
            return y[: nh * nw, :256]

    class _Aligner(nn.Module):
        def forward(self, x: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
            return torch.mm(x, proj)

    vis.vision = _SlowGpuViT()
    vis.aligner = _Aligner()

    gh, gw = 16, 16
    p = vis.patch_size
    h, w = gh * p, gw * p
    nbytes = h * w * 3
    fd = memfd_create("test_vis_async")
    os.ftruncate(fd, max(nbytes, 1 << 20))
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK)
    staging = AuxSharedBufferMapping(fd, max(nbytes, 1 << 20), readonly=False, close_fd=True)
    try:
        # Warmup once
        vis.prefetch_media(
            b"warm_00000000000", staging, offset=0, byte_len=nbytes,
            width=w, height=h, grid_h=gh, grid_w=gw,
        )
        vis.evict_media(b"warm_00000000000")
        torch.cuda.synchronize()

        t_ev0 = torch.cuda.Event(enable_timing=True)
        t_ev1 = torch.cuda.Event(enable_timing=True)
        mid = b"async_img_000001"
        t_ev0.record(vis._vision_stream)
        t0 = time.perf_counter()
        vis.prefetch_media(
            mid, staging, offset=0, byte_len=nbytes,
            width=w, height=h, grid_h=gh, grid_w=gw,
        )
        host_ms = (time.perf_counter() - t0) * 1000.0
        t_ev1.record(vis._vision_stream)
        # Must return asynchronously without waiting for multi-ms GPU compute.
        assert host_ms < 0.5, f"PrefetchMediaOp blocked host thread for {host_ms:.3f} ms"

        # Before injection, ready_evt is present.
        _, evt_before = vis._cache[mid]
        assert evt_before is not None

        total_tokens = gh * (gw + 1) + 2
        hidden = torch.zeros((total_tokens + 4, h_dim), dtype=torch.bfloat16, device=device)
        # Chunk 1: waits on ready_evt on the current stream; ready_evt is only cleared
        # once the vision stream has actually completed to avoid cross-stream races.
        span1 = MediaSpanRef(media_id=mid, token_offset=2, embed_offset=0, token_len=10)
        vis.inject_embeddings(hidden, [[span1]], [0])
        vis._vision_stream.synchronize()

        # Chunk 2: vision stream is done, so injection clears ready_evt to None.
        span2 = MediaSpanRef(
            media_id=mid, token_offset=12, embed_offset=10, token_len=total_tokens - 10
        )
        vis.inject_embeddings(hidden, [[span2]], [0])
        _, evt_after = vis._cache[mid]
        assert evt_after is None
        assert vis.evict_media(mid) is True
        torch.cuda.synchronize()

        assert torch.equal(hidden[2], vis.image_start)
        assert torch.equal(hidden[2 + gw + 1], vis.image_newline)
        assert torch.equal(hidden[2 + total_tokens - 1], vis.image_end)
    finally:
        staging.close()


# ---------------------------------------------------------------------------
# Fused Engram FP8+E8M0 -> BF16 dequant & direct-to-static tests


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_engram_dequant_exhaustive_65536_bit_exact() -> None:
    assert ops.has_native_lm_head_forward()
    assert hasattr(torch.ops.keel_deepseek_v41, "engram_dequant_fp8_e8m0_to_bf16")
    device = torch.device("cuda:0")

    # Exhaustively test all 256 FP8 E4M3FN bytes x 256 UE8M0 scales (including 0 and 255).
    # Pack 256 scales across 64 heads of head_dim=128 (4 scale groups per head = 256 groups),
    # replicated 8 times across 256 FP8 values (32 elems per group x 8 = 256 FP8 bytes).
    # Shape: [8, 64, 132] uint8 -> [8, 64, 128] bf16 covering all 65,536 (w, s) pairs.
    packed = torch.empty((8, 64, 132), dtype=torch.uint8, device=device)
    for chunk in range(8):
        vals = torch.arange(chunk * 32, (chunk + 1) * 32, dtype=torch.uint8, device=device)
        packed[chunk, :, :128] = vals.repeat(4).unsqueeze(0).expand(64, 128)
        scales = torch.arange(256, dtype=torch.uint8, device=device).view(64, 4)
        packed[chunk, :, 128:] = scales

    got = dequant_packed_fp8_e8m0_to_bf16(packed, head_dim=128)
    ref = _ref_dequant_fp8_e8m0(packed, head_dim=128)

    got_nan = torch.isnan(got)
    ref_nan = torch.isnan(ref)
    assert torch.equal(got_nan, ref_nan), "NaN mask mismatch in exhaustive 65536 test"
    got_bits = got.view(torch.int16)[~ref_nan]
    ref_bits = ref.view(torch.int16)[~ref_nan]
    assert torch.equal(got_bits, ref_bits), "Non-NaN BF16 bit mismatch in exhaustive 65536 test"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("t_rows", [0, 1, 32, 128, 640, 4096])
def test_engram_dequant_shapes_and_gather_pad(head_dim: int, t_rows: int) -> None:
    device = torch.device("cuda:0")
    n_layers, n_cols = 2, 24
    bph = head_dim + head_dim // 32
    gen = torch.Generator(device=device).manual_seed(1000 + head_dim + t_rows)
    packed = torch.randint(0, 256, (n_layers, t_rows, n_cols, bph), dtype=torch.uint8, device=device, generator=gen)
    # Keep scales finite to avoid random FP8 NaN edge cases in equality check
    packed[..., :head_dim] &= 0x7E
    packed[..., head_dim:] = torch.randint(
        0, 256, (n_layers, t_rows, n_cols, head_dim // 32), dtype=torch.uint8, device=device, generator=gen
    )

    got = dequant_packed_fp8_e8m0_to_bf16(packed, head_dim)
    ref = _ref_dequant_fp8_e8m0(packed, head_dim)
    assert got.shape == (n_layers, t_rows, n_cols, head_dim)
    assert torch.equal(got.view(torch.uint16), ref.view(torch.uint16))

    if t_rows >= 4:
        # Test GPU int32 gather + preallocated 3D static_rows + pad_rows zero-padding.
        sel = torch.tensor([t_rows - 1, 0, t_rows // 2], dtype=torch.int32, device=device)
        bucket = 8
        out_3d = torch.full(
            (n_layers, bucket, n_cols * head_dim), 7.0, dtype=torch.bfloat16, device=device
        )
        ret = dequant_packed_fp8_e8m0_to_bf16(
            packed, head_dim, row_indices=sel, out=out_3d, pad_rows=bucket - sel.numel()
        )
        assert ret.data_ptr() == out_3d.data_ptr()
        expected = ref.index_select(1, sel.long()).reshape(n_layers, 3, n_cols * head_dim)
        assert torch.equal(out_3d[:, :3].view(torch.uint16), expected.view(torch.uint16))
        assert torch.all(out_3d[:, 3:] == 0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_engram_controller_copy_into_static_and_50_replay_graph() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg()
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=256, device=device)

    n_layers = 2
    n_cols = 24
    head_dim = 128
    bph = head_dim + head_dim // 32
    num_tokens = 32
    rows_bytes = n_layers * num_tokens * n_cols * bph
    total_bytes = ((rows_bytes + num_tokens + 4096) // 4096 + 1) * 4096

    fd = memfd_create("test_engram_ctrl_gpu")
    os.ftruncate(fd, total_bytes)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK)
    staging = AuxSharedBufferMapping(fd, total_bytes, readonly=False, close_fd=True)
    try:
        buf = staging.uint8_tensor()
        mask_src = (torch.arange(num_tokens) % 3 != 0).to(torch.uint8)
        buf[:num_tokens] = mask_src
        gen = torch.Generator().manual_seed(42)
        packed_cpu = torch.randint(0, 256, (n_layers, num_tokens, n_cols, bph), dtype=torch.uint8, generator=gen)
        packed_cpu[..., :head_dim] &= 0x7E
        buf[4096 : 4096 + rows_bytes] = packed_cpu.reshape(-1)

        ref_engram = StepEngramRef(
            format=0,
            buf_id=1,
            num_layers=n_layers,
            n_hash_cols=n_cols,
            head_dim=head_dim,
            num_tokens=num_tokens,
            rows_offset=4096,
            rows_byte_len=rows_bytes,
            mask_offset=0,
            mask_byte_len=num_tokens,
        )
        ref_bf16 = _ref_dequant_fp8_e8m0(packed_cpu.to(device), head_dim).reshape(
            n_layers, num_tokens, n_cols * head_dim
        )

        # 1. Contiguous padded bucket (num_reqs=20 into bucket=32)
        static_rows = torch.full((n_layers, 32, n_cols * head_dim), -1.0, dtype=torch.bfloat16, device=device)
        static_mask = torch.ones((32,), dtype=torch.bool, device=device)
        ctrl.copy_into_static_buffers(ref_engram, staging, static_rows, static_mask, num_reqs=20)
        assert torch.equal(static_rows[:, :20].view(torch.uint16), ref_bf16[:, :20].view(torch.uint16))
        assert torch.all(static_rows[:, 20:] == 0)
        assert torch.equal(static_mask[:20].cpu(), mask_src[:20].bool())
        assert torch.all(~static_mask[20:])

        # 2. Non-contiguous CPU row_indices gather + padding
        perm = [31, 0, 15, 7, 2]
        ctrl.copy_into_static_buffers(
            ref_engram, staging, static_rows, static_mask, num_reqs=5, row_indices=perm
        )
        perm_t = torch.tensor(perm, dtype=torch.long, device=device)
        assert torch.equal(
            static_rows[:, :5].view(torch.uint16),
            ref_bf16.index_select(1, perm_t).view(torch.uint16),
        )
        assert torch.all(static_rows[:, 5:] == 0)
        assert torch.equal(static_mask[:5].cpu(), mask_src[perm].bool())
        assert torch.all(~static_mask[5:])

        # 3. CUDA row_indices gather (zero CPU sync)
        perm_cuda = torch.tensor([10, 3, 29, 1], dtype=torch.int32, device=device)
        ctrl.copy_into_static_buffers(
            ref_engram, staging, static_rows, static_mask, num_reqs=4, row_indices=perm_cuda
        )
        assert torch.equal(
            static_rows[:, :4].view(torch.uint16),
            ref_bf16.index_select(1, perm_cuda.long()).view(torch.uint16),
        )
        assert torch.all(static_rows[:, 4:] == 0)

        # 4. Out-of-bounds CPU row_indices raises ValueError
        with pytest.raises(ValueError):
            ctrl.copy_into_static_buffers(
                ref_engram, staging, static_rows, static_mask, num_reqs=2, row_indices=[0, num_tokens]
            )

        # 5. 50-replay CUDA Graph determinism for engram_dequant_fp8_e8m0_to_bf16
        packed_gpu = packed_cpu.to(device)
        out_g = torch.empty((n_layers, 32, n_cols * head_dim), dtype=torch.bfloat16, device=device)
        dequant_packed_fp8_e8m0_to_bf16(
            packed_gpu, head_dim, row_indices=perm_cuda, out=out_g, pad_rows=28
        )
        torch.cuda.synchronize()
        ref_g = out_g.clone()

        s = torch.cuda.Stream(device=device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            dequant_packed_fp8_e8m0_to_bf16(
                packed_gpu, head_dim, row_indices=perm_cuda, out=out_g, pad_rows=28
            )
        s.synchronize()
        for _ in range(50):
            out_g.fill_(9.0)
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert torch.equal(out_g.view(torch.uint16), ref_g.view(torch.uint16))
    finally:
        staging.close()


# ---------------------------------------------------------------------------
# Fused 3-layer DraftSeed, zero-copy strided trim_lm, and DSpark small-T ops


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("t_rows,b_reqs", [(0, 1), (1, 1), (5, 1), (40, 8), (160, 32), (640, 128)])
@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_draft_seed_fused_3layer_bit_exact_parity(
    t_rows: int, b_reqs: int, idx_dtype: torch.dtype
) -> None:
    assert hasattr(torch.ops.keel_deepseek_v41, "draft_seed_norm_rope_quant_insert")
    device = torch.device("cuda:0")
    ring_cap = 256
    ring_stride = ops.align_up(ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    eps = 1e-20

    gen = torch.Generator(device=device).manual_seed(3000 + t_rows + b_reqs)
    all_kv = torch.randn((t_rows, 3, 512), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    nw = [
        (torch.randn((512,), dtype=torch.bfloat16, device=device, generator=gen) * 0.2 + 1.0)
        for _ in range(3)
    ]
    cos_sin = torch.randn((2048, 64), dtype=torch.float32, device=device, generator=gen)
    # Assign strictly unique per-request consecutive positions (covering wrap-around >= ring_cap)
    # so no two rows collide on the same (req, slot) ring address.
    row_requests = (
        (torch.arange(t_rows, dtype=idx_dtype, device=device) // max(1, t_rows // b_reqs)).clamp(max=b_reqs - 1)
        if t_rows > 0
        else torch.empty((0,), dtype=idx_dtype, device=device)
    )
    step_in_req = (
        torch.arange(t_rows, dtype=idx_dtype, device=device) % max(1, t_rows // b_reqs)
        if t_rows > 0
        else torch.empty((0,), dtype=idx_dtype, device=device)
    )
    positions = (row_requests * 7 + step_in_req + 250) % 1024
    if t_rows >= 5:
        positions[2] = -1
    req_slot_ids = torch.arange(b_reqs, dtype=idx_dtype, device=device)
    if b_reqs >= 4:
        req_slot_ids[1] = -1
    req_min_write_pos = torch.full((b_reqs,), 252, dtype=torch.int32, device=device)

    rings_fused = [torch.zeros((b_reqs, ring_stride), dtype=torch.uint8, device=device) for _ in range(3)]
    rings_ref = [torch.zeros((b_reqs, ring_stride), dtype=torch.uint8, device=device) for _ in range(3)]

    torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
        all_kv, nw[0], nw[1], nw[2], eps,
        positions, cos_sin,
        rings_fused[0], rings_fused[1], rings_fused[2],
        req_slot_ids, row_requests, req_min_write_pos,
        ring_cap, ring_stride,
    )

    # Reference: 3x standalone RMSNorm + ops.swa_rope_quant_insert
    for l_idx in range(3):
        kv_normed = _ref_rmsnorm_bf16(all_kv[:, l_idx, :], nw[l_idx], eps)
        ops.swa_rope_quant_insert(
            kv=kv_normed,
            q=None,
            positions=positions,
            cos_sin_cache=cos_sin,
            swa_rings=rings_ref[l_idx],
            req_slot_ids=req_slot_ids,
            row_requests=row_requests,
            ring_cap=ring_cap,
            ring_stride_bytes=ring_stride,
            req_min_write_pos=req_min_write_pos,
        )

    torch.cuda.synchronize()
    for l_idx in range(3):
        assert torch.equal(rings_fused[l_idx], rings_ref[l_idx]), (
            f"Layer {l_idx} SWA ring mismatch at T={t_rows} B={b_reqs} dtype={idx_dtype}"
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_draft_seed_50_replay_cuda_graph_determinism() -> None:
    device = torch.device("cuda:0")
    ring_cap = 256
    ring_stride = ops.align_up(ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    b_reqs, t_rows = 32, 160

    all_kv = torch.randn((t_rows, 3, 512), dtype=torch.bfloat16, device=device) * 0.5
    nw = [torch.ones((512,), dtype=torch.bfloat16, device=device) for _ in range(3)]
    cos_sin = torch.randn((1024, 64), dtype=torch.float32, device=device)
    positions = torch.arange(t_rows, dtype=torch.int32, device=device)
    req_slot_ids = torch.arange(b_reqs, dtype=torch.int32, device=device)
    row_requests = torch.arange(t_rows, dtype=torch.int32, device=device) % b_reqs
    rings = [torch.zeros((b_reqs, ring_stride), dtype=torch.uint8, device=device) for _ in range(3)]

    torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
        all_kv, nw[0], nw[1], nw[2], 1e-20,
        positions, cos_sin, rings[0], rings[1], rings[2],
        req_slot_ids, row_requests, None, ring_cap, ring_stride,
    )
    torch.cuda.synchronize()
    refs = [r.clone() for r in rings]

    s = torch.cuda.Stream(device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        torch.ops.keel_deepseek_v41.draft_seed_norm_rope_quant_insert(
            all_kv, nw[0], nw[1], nw[2], 1e-20,
            positions, cos_sin, rings[0], rings[1], rings[2],
            req_slot_ids, row_requests, None, ring_cap, ring_stride,
        )
    s.synchronize()
    for _ in range(50):
        for r in rings:
            r.zero_()
        with torch.cuda.stream(s):
            g.replay()
        s.synchronize()
        for r, ref in zip(rings, refs, strict=True):
            assert torch.equal(r, ref)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("w_local", [16160, 32320])
@pytest.mark.parametrize("b_reqs", [1, 8, 32, 64, 128])
@pytest.mark.parametrize("active_steps", [1, 2, 4])
def test_strided_trim_lm_parity_and_dspark_wiring(
    w_local: int, b_reqs: int, active_steps: int
) -> None:
    device = torch.device("cuda:0")
    block_size = 5
    gen = torch.Generator(device=device).manual_seed(5000 + w_local + b_reqs * 10 + active_steps)
    head_h = torch.randn((b_reqs * block_size, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.3
    nw = torch.randn((ops.HIDDEN_SIZE,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1 + 1.0
    w = torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    eps = 1e-6

    compacted = head_h.view(b_reqs, block_size, ops.HIDDEN_SIZE)[:, :active_steps, :].reshape(
        b_reqs * active_steps, ops.HIDDEN_SIZE
    )
    ref_rmsnorm_lm = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(compacted, nw, eps, w, None)
    got_rmsnorm_lm = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
        head_h, nw, eps, w, None, block_size, active_steps
    )
    assert got_rmsnorm_lm.shape == (b_reqs * active_steps, w_local)
    assert torch.equal(got_rmsnorm_lm, ref_rmsnorm_lm)

    # Also test strided rmsnorm_lm_head_local_argmax
    ref_v, ref_i = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        compacted, nw, eps, w, w_local, None, None
    )
    got_v, got_i = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        head_h, nw, eps, w, w_local, None, None, block_size, active_steps
    )
    assert torch.equal(got_v, ref_v)
    assert torch.equal(got_i, ref_i)

    # Also test strided lm_head_forward (covers both T_out <= 32 small-T and T_out > 32 WGMMA)
    ref_fwd = torch.ops.keel_deepseek_v41.lm_head_forward(compacted, w, None)
    got_fwd = torch.ops.keel_deepseek_v41.lm_head_forward(head_h, w, None, block_size, active_steps)
    assert torch.equal(got_fwd, ref_fwd)

    # Test KeelDSparkDraftModel.compute_sharded_base_logits with explicit kwargs AND 3D strided slice
    stub = types.SimpleNamespace(
        norm=types.SimpleNamespace(weight=nw, variance_epsilon=eps),
        lm_head=types.SimpleNamespace(weight=w, bias=None, quant_method=None),
    )
    stub.compute_sharded_base_logits = types.MethodType(
        KeelDSparkDraftModel.compute_sharded_base_logits, stub
    )
    got_kw = stub.compute_sharded_base_logits(
        head_h, block_size=block_size, active_steps=active_steps
    )
    got_3d = stub.compute_sharded_base_logits(
        head_h.view(b_reqs, block_size, ops.HIDDEN_SIZE)[:, :active_steps, :]
    )
    assert torch.equal(got_kw, ref_rmsnorm_lm)
    assert torch.equal(got_3d, ref_rmsnorm_lm)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_strided_trim_lm_50_replay_cuda_graph_determinism() -> None:
    device = torch.device("cuda:0")
    w_local = 32320
    w = torch.randn((w_local, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.05
    nw = torch.ones((ops.HIDDEN_SIZE,), dtype=torch.bfloat16, device=device)

    for b_reqs, active_steps in [(4, 4), (32, 4), (64, 2)]:
        head_h = torch.randn((b_reqs * 5, ops.HIDDEN_SIZE), dtype=torch.bfloat16, device=device) * 0.2
        out_r = torch.empty((b_reqs * active_steps, w_local), dtype=torch.float32, device=device)
        out_f = torch.empty((b_reqs * active_steps, w_local), dtype=torch.float32, device=device)

        torch.ops.keel_deepseek_v41.rmsnorm_lm_head(head_h, nw, 1e-6, w, out_r, 5, active_steps)
        torch.ops.keel_deepseek_v41.lm_head_forward(head_h, w, out_f, 5, active_steps)
        torch.cuda.synchronize()
        ref_r, ref_f = out_r.clone(), out_f.clone()

        s = torch.cuda.Stream(device=device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            torch.ops.keel_deepseek_v41.rmsnorm_lm_head(head_h, nw, 1e-6, w, out_r, 5, active_steps)
            torch.ops.keel_deepseek_v41.lm_head_forward(head_h, w, out_f, 5, active_steps)
        s.synchronize()
        for _ in range(50):
            out_r.fill_(float("nan"))
            out_f.fill_(float("nan"))
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            assert torch.equal(out_r, ref_r)
            assert torch.equal(out_f, ref_f)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("t_rows", [0, 1, 4, 8, 16, 32, 64, 128, 320])
def test_dspark_rmsnorm_and_fp8_linear_parity(t_rows: int) -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(7000 + t_rows)

    # 1. dspark_rmsnorm_bf16
    x5 = torch.randn((t_rows, 5120), dtype=torch.bfloat16, device=device, generator=gen) * 0.5
    nw5 = torch.randn((5120,), dtype=torch.bfloat16, device=device, generator=gen) * 0.1 + 1.0
    got_rn = torch.ops.keel_deepseek_v41.dspark_rmsnorm_bf16(x5, nw5, 1e-20, None)
    if t_rows == 0:
        assert got_rn.shape == (0, 5120)
        return
    ref_rn = _ref_rmsnorm_bf16(x5, nw5, 1e-20)
    assert (got_rn.float() - ref_rn.float()).abs().max().item() <= 2e-2

    # 2. dspark_fp8_linear for context_wkv_proj [T, 5120] -> [T, 1536] (compacted [N/32, K/32] UE8M0)
    w_ctx = (torch.randn((1536, 5120), dtype=torch.float32, device=device, generator=gen) * 0.05).to(
        torch.float8_e4m3fn
    )
    s_ctx = torch.randint(122, 128, (1536 // 32, 5120 // 32), dtype=torch.uint8, device=device, generator=gen)
    got_ctx = torch.ops.keel_deepseek_v41.dspark_fp8_linear(x5, w_ctx, s_ctx, None, 1e-20)
    ref_ctx = _ref_fp8_block_linear(x5, w_ctx, s_ctx)
    rel_err = (got_ctx.float() - ref_ctx.float()).abs().max().item() / max(ref_ctx.float().abs().max().item(), 1.0)
    assert rel_err < 0.06, f"T={t_rows} ctx_wkv rel_err={rel_err}"

    # 3. dspark_fp8_linear + PDL-chained main_norm on main_proj [T, 15360] -> [T, 5120]
    if t_rows in (1, 8, 32):
        x15 = torch.randn((t_rows, 15360), dtype=torch.bfloat16, device=device, generator=gen) * 0.1
        w_main = (torch.randn((5120, 15360), dtype=torch.float32, device=device, generator=gen) * 0.05).to(
            torch.float8_e4m3fn
        )
        s_main = torch.randint(122, 128, (5120 // 32, 15360 // 32), dtype=torch.uint8, device=device, generator=gen)
        got_m = torch.ops.keel_deepseek_v41.dspark_fp8_linear(x15, w_main, s_main, nw5, 1e-20)
        ref_m = _ref_rmsnorm_bf16(_ref_fp8_block_linear(x15, w_main, s_main), nw5, 1e-20)
        rel_m = (got_m.float() - ref_m.float()).abs().max().item() / max(ref_m.float().abs().max().item(), 1.0)
        assert rel_m < 0.08, f"T={t_rows} main_proj+norm rel_err={rel_m}"


# ---------------------------------------------------------------------------
# ReplicatedLinear wkv, in-graph fork-join async wkv, and per-layer staging


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_engram_per_layer_dequant_and_copy_into_static() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg()
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=256, device=device)

    n_layers, n_cols, head_dim = 2, 24, 128
    bph = head_dim + head_dim // 32
    num_tokens = 16
    bucket = 24
    rows_bytes = n_layers * num_tokens * n_cols * bph
    total_bytes = ((rows_bytes + num_tokens + 4096) // 4096 + 1) * 4096

    fd = memfd_create("test_engram_per_layer")
    os.ftruncate(fd, total_bytes)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK)
    staging = AuxSharedBufferMapping(
        fd, total_bytes, readonly=False, pin_for_cuda=True, close_fd=True
    )
    try:
        buf = staging.uint8_tensor()
        mask_src = (torch.arange(num_tokens) % 2 == 0).to(torch.uint8)
        buf[:num_tokens] = mask_src
        gen = torch.Generator().manual_seed(2027)
        packed_cpu = torch.randint(
            0, 256, (n_layers, num_tokens, n_cols, bph), dtype=torch.uint8, generator=gen
        )
        packed_cpu[..., :head_dim] &= 0x7E
        buf[4096 : 4096 + rows_bytes] = packed_cpu.reshape(-1)

        ref_engram = StepEngramRef(
            format=0,
            buf_id=1,
            num_layers=n_layers,
            n_hash_cols=n_cols,
            head_dim=head_dim,
            num_tokens=num_tokens,
            rows_offset=4096,
            rows_byte_len=rows_bytes,
            mask_offset=0,
            mask_byte_len=num_tokens,
        )
        packed_gpu = packed_cpu.to(device)
        ref_bf16 = _ref_dequant_fp8_e8m0(packed_gpu, head_dim).reshape(
            n_layers, num_tokens, n_cols * head_dim
        )

        # Direct kernel layer_idx=0 and layer_idx=1 into 2D [bucket, C*D] and 3D [2, bucket, C*D]
        out_2d = torch.full((bucket, n_cols * head_dim), -3.0, dtype=torch.bfloat16, device=device)
        dequant_packed_fp8_e8m0_to_bf16(
            packed_gpu, head_dim, out=out_2d, pad_rows=bucket - num_tokens, layer_idx=1
        )
        assert torch.equal(out_2d[:num_tokens].view(torch.uint16), ref_bf16[1].view(torch.uint16))
        assert torch.all(out_2d[num_tokens:] == 0)

        # Per-layer controller copy_into_static_buffers(layer_id=1) -> ONLY touches slot 0!
        sentinel = torch.full(
            (n_layers, bucket, n_cols * head_dim), 5.0, dtype=torch.bfloat16, device=device
        )
        static_mask = torch.zeros((bucket,), dtype=torch.bool, device=device)
        ctrl.copy_into_static_buffers(
            ref_engram, staging, sentinel, static_mask, num_reqs=12, layer_id=1
        )
        assert torch.equal(sentinel[0, :12].view(torch.uint16), ref_bf16[0, :12].view(torch.uint16))
        assert torch.all(sentinel[0, 12:] == 0)
        assert torch.all(sentinel[1] == 5.0), "layer_id=1 must not clobber layer 14 slot"
        assert torch.equal(static_mask[:12].cpu(), mask_src[:12].bool())
        assert torch.all(~static_mask[12:])

        # Now copy layer_id=14 with static_mask=None -> ONLY touches slot 1!
        ctrl.copy_into_static_buffers(
            ref_engram, staging, sentinel, None, num_reqs=12, layer_id=14
        )
        assert torch.equal(sentinel[0, :12].view(torch.uint16), ref_bf16[0, :12].view(torch.uint16))
        assert torch.equal(sentinel[1, :12].view(torch.uint16), ref_bf16[1, :12].view(torch.uint16))
        assert torch.all(sentinel[1, 12:] == 0)

        # Also test non-contiguous row_indices with single_layer_idx=1
        perm = [15, 3, 8, 0]
        ctrl.copy_into_static_buffers(
            ref_engram, staging, sentinel, static_mask, num_reqs=4, row_indices=perm, single_layer_idx=1
        )
        perm_t = torch.tensor(perm, dtype=torch.long, device=device)
        assert torch.equal(
            sentinel[1, :4].view(torch.uint16),
            ref_bf16[1].index_select(0, perm_t).view(torch.uint16),
        )
        assert torch.all(sentinel[1, 4:] == 0)
    finally:
        staging.close()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_engram_replicated_wkv_weight_loading_and_cg_fork_join() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    device = torch.device("cuda:0")
    cfg = _mini_cfg()
    qcfg = DeepseekV4FP8Config.from_config(
        {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        }
    )
    vcfg = VllmConfig(quant_config=qcfg)
    vcfg.model_config = types.SimpleNamespace(
        dtype=torch.bfloat16,
        quant_config=qcfg,
        quantization="deepseek_v4_fp8",
        is_moe=False,
        is_deepseek_mla=True,
        is_hybrid=False,
        disable_cascade_attn=False,
    )
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29597")

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vcfg), torch.device(device):
            if not torch.distributed.is_initialized():
                init_distributed_environment(
                    world_size=1, rank=0, distributed_init_method="env://", local_rank=0
                )
                initialize_model_parallel(tensor_model_parallel_size=1)

            ctrl = KeelEngramController(cfg, vcfg, max_batch_tokens=64, device=device)
            assert ctrl.enabled is True
            assert ctrl.wkv_is_replicated is True
            assert set(ctrl.layers.keys()) == {1, 14}

            in_dim = ctrl.n_hash_cols * ctrl.head_dim  # 3072
            out_dim = cfg.hidden_size * (cfg.hc_mult + 1)  # 25600
            gen = torch.Generator(device=device).manual_seed(9090)

            for lid, mod in ctrl.layers.items():
                assert isinstance(mod.wkv, ReplicatedLinear)
                assert mod.wkv_is_replicated is True
                # Load full unsharded FP8 weight & [N//32, K//32] UE8M0 scale via ReplicatedLinear weight_loader
                raw_w = (torch.randn((out_dim, in_dim), dtype=torch.float32, device=device, generator=gen) * 0.05).to(
                    torch.float8_e4m3fn
                )
                raw_s = torch.full((out_dim // 32, in_dim // 32), 125, dtype=torch.uint8, device=device)
                w_param = mod.wkv.weight
                s_param = mod.wkv.weight_scale
                getattr(w_param, "weight_loader", default_weight_loader)(w_param, raw_w)
                getattr(s_param, "weight_loader", default_weight_loader)(s_param, raw_s)
                mod.wkv.quant_method.process_weights_after_loading(mod.wkv)
                mod.q_weight.data.fill_(1.0)
                mod.k_weight.data.fill_(1.0)
            ctrl.prepare_fused_weights()

            # Verify in-graph fork-join async wkv capture + 50-replay bit-exact determinism!
            t_rows = 16
            static_rows = torch.randn((2, t_rows, in_dim), dtype=torch.bfloat16, device=device) * 0.2
            static_mask = torch.ones((t_rows,), dtype=torch.bool, device=device)
            out_kv1 = torch.empty((t_rows, out_dim), dtype=torch.bfloat16, device=device)
            out_kv14 = torch.empty((t_rows, out_dim), dtype=torch.bfloat16, device=device)
            dummy_a = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.02
            dummy_b = torch.randn((512, 512), dtype=torch.bfloat16, device=device) * 0.02

            def _graph_body() -> None:
                ctrl.bind_static_inputs(static_rows, static_mask)
                ctrl.launch_wkv_async(1)
                _ = torch.mm(dummy_a, dummy_b)  # Simulated Layer 0 overlapped with L1 wkv
                inp1 = ctrl.layer_fused_inputs(1)
                assert inp1 is not None
                out_kv1.copy_(inp1[0])
                ctrl.launch_wkv_async(14)
                _ = torch.mm(dummy_a, dummy_b)  # Simulated Layers 2..13 overlapped with L14 wkv
                inp14 = ctrl.layer_fused_inputs(14)
                assert inp14 is not None
                out_kv14.copy_(inp14[0])

            s = torch.cuda.Stream(device=device)
            with torch.cuda.stream(s):
                _graph_body()
            s.synchronize()
            ref1, ref14 = out_kv1.clone(), out_kv14.clone()
            # Verify eager sync wkv matches async fork-join output bit-for-bit
            assert torch.equal(ref1, ctrl.layers[1].wkv(static_rows[0]))
            assert torch.equal(ref14, ctrl.layers[14].wkv(static_rows[1]))

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                _graph_body()
            s.synchronize()
            for _ in range(50):
                out_kv1.zero_()
                out_kv14.zero_()
                with torch.cuda.stream(s):
                    g.replay()
                s.synchronize()
                assert torch.equal(out_kv1, ref1)
                assert torch.equal(out_kv14, ref14)
    finally:
        torch.set_default_dtype(old_dtype)


def test_engram_op_supports_arity_probe() -> None:
    from types import SimpleNamespace
    from vllm.keel.models.deepseek_v41.engram import _op_supports_arity

    op_8 = SimpleNamespace(_schema=SimpleNamespace(arguments=[object()] * 8))
    op_9 = SimpleNamespace(_schema=SimpleNamespace(arguments=[object()] * 9))
    op_wrapped = SimpleNamespace(default=op_9)
    assert not _op_supports_arity(None, 9)
    assert not _op_supports_arity(op_8, 9)
    assert _op_supports_arity(op_9, 9)
    assert _op_supports_arity(op_wrapped, 9)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_cuda_copy_and_record_pinned_reuse_and_capture_guards() -> None:
    assert ops.has_native_lm_head_forward()
    copy_op = getattr(torch.ops.keel_deepseek_v41, "cuda_copy_and_record", None)
    gather_op = getattr(
        torch.ops.keel_deepseek_v41, "engram_gather_rec272_tokens_to_pinned", None
    )
    assert copy_op is not None and gather_op is not None

    device = torch.device("cuda:0")
    dev_buf = torch.empty((4096,), dtype=torch.int32, device=device)

    # 1. Reject pageable CPU tensors on both H2D and D2H.
    pageable = torch.full((4096,), 7, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="pinned"):
        copy_op(dev_buf, pageable, 0)
    with pytest.raises(RuntimeError, match="pinned"):
        copy_op(pageable, dev_buf, 0)

    # 2. Pinned allocator stream registration prevents premature address reuse on H2D and D2H.
    stream = torch.cuda.Stream(device=device)
    delay_a = torch.randn((1024, 1024), dtype=torch.float16, device=device)
    delay_b = torch.randn((1024, 1024), dtype=torch.float16, device=device)
    for _ in range(4):
        with torch.cuda.stream(stream):
            for _ in range(6):
                _ = torch.mm(delay_a, delay_b)
            src_pin = torch.full((4096,), 33, dtype=torch.int32, pin_memory=True)
            dev_buf.zero_()
            copy_op(dev_buf, src_pin, 0)
            del src_pin
            reused_h2d = torch.full((4096,), 44, dtype=torch.int32, pin_memory=True)
        stream.synchronize()
        assert torch.all(dev_buf.cpu() == 33), "H2D read overwritten pinned memory"
        del reused_h2d

        with torch.cuda.stream(stream):
            dev_src = torch.full((4096,), 88, dtype=torch.int32, device=device)
            for _ in range(6):
                _ = torch.mm(delay_a, delay_b)
            dst_pin = torch.zeros((4096,), dtype=torch.int32, pin_memory=True)
            copy_op(dst_pin, dev_src, 0)
            del dst_pin
            reused_d2h = torch.full((4096,), 44, dtype=torch.int32, pin_memory=True)
        stream.synchronize()
        assert torch.all(reused_d2h == 44), "D2H clobbered newly allocated pinned memory"
        del reused_d2h

    # 3. Reject non-zero event_ptr during CUDA Graph capture for both ops.
    ev = torch.cuda.Event()
    ev.record(stream)
    stream.synchronize()
    ev_ptr = int(ev.cuda_event)
    assert ev_ptr != 0

    pin_small = torch.zeros((4,), dtype=torch.int32, pin_memory=True)
    dev_small = torch.zeros((4,), dtype=torch.int32, device=device)
    g1 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="capture"):
        with torch.cuda.graph(g1, stream=stream):
            copy_op(dev_small, pin_small, ev_ptr)

    first_pin = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
    drafts_ws = torch.zeros((4, 4), dtype=torch.int32, device=device)
    slots_dev = torch.zeros((1,), dtype=torch.int32, device=device)
    out_pin = torch.zeros((4,), dtype=torch.int32, pin_memory=True)
    g2 = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="capture"):
        with torch.cuda.graph(g2, stream=stream):
            gather_op(first_pin, drafts_ws, slots_dev, out_pin, None, 0, 1, 3, ev_ptr)

    # 4. Cross-device event failure synchronizes the stream before raising.
    if torch.cuda.device_count() >= 2:
        with torch.cuda.device(1):
            other_ev = torch.cuda.Event()
            other_ev.record(torch.cuda.current_stream(1))
            other_ev.synchronize()
        other_ev_ptr = int(other_ev.cuda_event)
        with torch.cuda.stream(stream):
            dev_fill = torch.full((4096,), 231, dtype=torch.int32, device=device)
            for _ in range(4):
                _ = torch.mm(delay_a, delay_b)
            dst_fail = torch.full((4096,), 121, dtype=torch.int32, pin_memory=True)
            with pytest.raises(RuntimeError, match="cudaEventRecord failed"):
                copy_op(dst_fail, dev_fill, other_ev_ptr)
            # Stream was already synchronized before exception return, so no DMA remains in flight.
            assert stream.query()
            assert torch.all(dst_fail == 231)

            # Empty gather branch (eff_reqs == 0, ready_seq_pin == None) also syncs on event failure.
            for _ in range(4):
                _ = torch.mm(delay_a, delay_b)
            with pytest.raises(RuntimeError, match="cudaEventRecord failed"):
                gather_op(first_pin, drafts_ws, slots_dev, out_pin, None, 0, 0, 3, other_ev_ptr)
            assert stream.query()
        # Subsequent CUDA ops remain unpoisoned after clearing runtime error state.
        probe = torch.ones((4,), dtype=torch.int32, device=device)
        torch.cuda.synchronize(device)
        assert probe.sum().item() == 4
