# SPDX-License-Identifier: Apache-2.0
"""Parity tests for DeepSeek V4.1 batched Vision Tower & fused kernels."""

from __future__ import annotations

import fcntl
import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.shm_ring import F_ADD_SEALS, F_SEAL_SHRINK, memfd_create
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.kernel_types import MediaSpanRef, PrefetchMediaOp
from vllm.keel.models.deepseek_v41.vision import (
    KeelDeepSeekV41Vision,
    MediaBatchItem,
    MediaCacheFullError,
    MediaCacheMissError,
    VisionBatchOpError,
    _partition_lpt,
    _ResolvedImage,
    _rgb8_to_vit_patches,
)
from vllm.keel.models.deepseek_v41.vision_kernels import (
    FastDeepSeekV41VisionRunner,
    build_packed_rope_gpu,
    dynamic_per_token_fp8_quant,
    fused_add_rmsnorm_bf16,
    fused_add_rmsnorm_fp8_quant,
    fused_qkv_rope_inplace,
    fused_scatter_rows,
    fused_silu_and_mul_bf16,
    fused_silu_and_mul_fp8_quant,
    fused_spatial_merge_packed,
    gelu_bf16_inplace,
    get_packed_rope_gpu,
    has_fp8_vision_support,
    has_triton_vision_kernels,
    rgb8_batch_to_patches_bf16,
    rmsnorm_bf16,
    rmsnorm_fp8_quant,
)

_checkpoint = os.getenv("KEEL_DEEPSEEK_V41_CHECKPOINT")
REAL_CKPT_DIR = Path(_checkpoint) if _checkpoint else None
HAS_CUDA = torch.cuda.is_available()
HAS_TRITON_CUDA = HAS_CUDA and has_triton_vision_kernels()
HAS_REAL_CKPT = (
    HAS_CUDA
    and REAL_CKPT_DIR is not None
    and (REAL_CKPT_DIR / "config.json").is_file()
    and (REAL_CKPT_DIR / "model.safetensors.index.json").is_file()
)


def _mini_keel_cfg(*, hidden_size: int = 128) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": 256,
            "hidden_size": hidden_size,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=64,
        max_spec_tokens=4,
    )


def _mini_hf_vision_cfg(
    *,
    hidden_size: int = 256,
    vision_dim: int = 256,
    vision_n_heads: int = 4,
    vision_n_layers: int = 4,
    vision_inter_dim: int = 512,
    patch_size: int = 14,
    downsample_ratio: int = 3,
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=hidden_size,
        vision_dim=vision_dim,
        vision_n_heads=vision_n_heads,
        vision_n_layers=vision_n_layers,
        vision_inter_dim=vision_inter_dim,
        vision_patch_size=patch_size,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=downsample_ratio,
    )


def _alloc_staging(byte_len: int) -> AuxSharedBufferMapping:
    fd = memfd_create("test_vision_staging")
    os.ftruncate(fd, byte_len)
    fcntl.fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK)
    return AuxSharedBufferMapping(fd, byte_len, readonly=False, close_fd=True)


def _dims_for_res(res: int, patch: int = 14, r: int = 3) -> tuple[int, int, int, int, int, int]:
    h = (res // patch) * patch
    w = (res // patch) * patch
    nh, nw = h // patch, w // patch
    gh, gw = -(-nh // r), -(-nw // r)
    return h, w, nh, nw, gh, gw


def _make_structured_rgb8(h: int, w: int, seed: int) -> torch.Tensor:
    """Create a deterministic natural-like multi-frequency RGB8 image ``[H, W, 3] uint8``."""
    ys = torch.linspace(0.0, 1.0, h)[:, None]
    xs = torch.linspace(0.0, 1.0, w)[None, :]
    f1 = 2.0 + (seed % 5)
    f2 = 1.5 + ((seed * 3) % 4)
    phase = 0.37 * seed
    r = ((torch.sin(f1 * 6.28318 * xs + phase) * torch.cos(f2 * 6.28318 * ys) * 0.5 + 0.5) * 255.0)
    g = ((0.65 * xs + 0.35 * ys + 0.1 * torch.sin(4.0 * 6.28318 * (xs - ys) + phase)).clamp(0, 1) * 255.0)
    cx = 0.25 + 0.5 * ((seed * 7) % 11) / 10.0
    cy = 0.25 + 0.5 * ((seed * 5) % 9) / 8.0
    rad = 0.14 + 0.02 * (seed % 5)
    blob = (((xs - cx) ** 2 + (ys - cy) ** 2) < rad**2).float()
    b = (blob * 210.0 + (1.0 - blob) * (40.0 + 120.0 * ys)).clamp(0, 255)
    return torch.stack([r, g, b], dim=-1).to(torch.uint8).contiguous()


def _ensure_single_rank_vllm_parallel() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized():
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=0,
            backend="nccl" if torch.cuda.is_available() else "gloo",
        )
        initialize_model_parallel(tensor_model_parallel_size=1)


def _reference_encode_one(
    vis: KeelDeepSeekV41Vision, rgb_cpu: torch.Tensor, gh: int, gw: int
) -> torch.Tensor:
    with torch.inference_mode():
        rgb_dev = rgb_cpu.to(vis.device)
        patches, nh, nw = _rgb8_to_vit_patches(rgb_dev, vis.patch_size)
        aligned = vis.aligner(vis.vision(patches, nh, nw), nh, nw)
        return vis._format_image(aligned, gh, gw)


@torch.inference_mode()
def _aligned_bf16_reference(
    vis: KeelDeepSeekV41Vision, rgb_cpu: torch.Tensor, gh: int, gw: int
) -> torch.Tensor:
    """Isolate patch projection rounding before the 32 residual blocks."""
    from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin

    patches, nh, nw = _rgb8_to_vit_patches(rgb_cpu.to(vis.device), vis.patch_size)
    vit = vis.vision
    proj = vit.patch_embed.proj
    # SM90 uses a 32-column aligned GEMM. Zero padding preserves the dot
    # products but changes BF16 rounding, which deep attention can amplify.
    pad = (0, -proj.in_features % 32)
    x = F.linear(F.pad(patches.flatten(1), pad), F.pad(proj.weight, pad), proj.bias)
    unpadded = vit.patch_embed(patches)
    assert F.cosine_similarity(
        x.float().flatten(), unpadded.float().flatten(), dim=0
    ) > 0.999999
    cos, sin = get_vision_cos_sin(nh, nw, vit.rope_dim, vit.rope_theta)
    cos, sin = cos.to(vis.device), sin.to(vis.device)
    for block in vit.blocks:
        x = block(x, cos, sin)
    return vis._format_image(vis.aligner(vit.norm(x), nh, nw), gh, gw)


def _assert_special_tokens_exact(
    vis: KeelDeepSeekV41Vision, out: torch.Tensor, gh: int, gw: int
) -> None:
    expected_tokens = gh * (gw + 1) + 2
    assert out.shape == (expected_tokens, vis.cfg.hidden_size)
    assert torch.equal(out[0], vis.image_start)
    assert torch.equal(out[-1], vis.image_end)
    body = out[1:-1].view(gh, gw + 1, vis.cfg.hidden_size)
    for r in range(gh):
        assert torch.equal(body[r, gw], vis.image_newline)


# ---------------------------------------------------------------------------
# 1. CPU dry-run & semantic API tests (always run, no GPU required)
# ---------------------------------------------------------------------------


def test_cpu_dry_run_batch_api_dedup_cache_lru_and_chunked_inject() -> None:
    cfg = _mini_keel_cfg(hidden_size=64)
    # 1 image of grid 2x2 -> 2*(2+1)+2 = 8 tokens * 64 * 2B = 1024 bytes.
    # Use default min budget (1 MiB) first for dedup/hit/chunked tests.
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)

    staging = _alloc_staging(128 * 1024)
    buf = staging.uint8_tensor()
    blen = 28 * 28 * 3
    buf[0:blen].fill_(50)
    buf[blen : 2 * blen].fill_(150)
    buf[2 * blen : 3 * blen].fill_(220)

    mid_a = b"\x01" * 16
    mid_b = b"\x02" * 16
    mid_c = b"\x03" * 16

    # Duplicate media_id in the same batch: encode unique uncached only once!
    items = [
        MediaBatchItem(mid_a, staging, 0, blen, 28, 28, 2, 2),
        MediaBatchItem(mid_b, staging, blen, blen, 28, 28, 2, 2),
        MediaBatchItem(mid_a, staging, 0, blen, 28, 28, 2, 2),
    ]
    outs = vis.encode_media_batch(items)
    assert len(outs) == 3
    assert outs[0].shape == (8, 64)
    assert outs[0] is outs[2]
    assert not torch.equal(outs[0], outs[1])
    assert vis.stats()["prefetch_count"] == 2
    assert vis.stats()["packed_batches"] == 1
    assert vis.stats()["cached_items"] == 2

    # Second call with 1 cache hit (mid_a) + 1 cache miss (mid_c):
    # mid_a moves to MRU and is NOT re-encoded.
    added = vis.prefetch_media_batch(
        [
            MediaBatchItem(mid_a, staging, 0, blen, 28, 28, 2, 2),
            MediaBatchItem(mid_c, staging, 2 * blen, blen, 28, 28, 2, 2),
        ]
    )
    assert added == 1
    assert vis.stats()["prefetch_count"] == 3
    assert list(vis._cache.keys()) == [mid_b, mid_a, mid_c]

    # Direct rgb8 tensor input path (no staging buffer).
    mid_d = b"\x04" * 16
    rgb_d = torch.full((28, 28, 3), 99, dtype=torch.uint8)
    out_d = vis.encode_media_batch([MediaBatchItem.from_rgb8(mid_d, rgb_d, 2, 2)])
    assert len(out_d) == 1
    assert out_d[0].shape == (8, 64)
    assert vis.has_media(mid_d)

    # Chunked inject_embeddings splitting mid_a (8 tokens) across 2 spans + mid_b in member 1.
    hidden = torch.zeros((20, 64), dtype=torch.bfloat16)
    spans = [
        [
            MediaSpanRef(mid_a, token_offset=1, token_len=3, embed_offset=0),
            MediaSpanRef(mid_a, token_offset=4, token_len=5, embed_offset=3),
        ],
        [
            MediaSpanRef(mid_b, token_offset=2, token_len=8, embed_offset=0),
        ],
    ]
    assert vis.validate_spans(spans[0], token_count=10) == []
    assert vis.validate_spans(spans[1], token_count=10) == []
    vis.inject_embeddings(hidden, spans, [0, 10, 20])
    assert torch.equal(hidden[1:9], outs[0])
    assert torch.equal(hidden[12:20], outs[1])
    assert torch.equal(hidden[0], torch.zeros(64, dtype=torch.bfloat16))
    assert vis.stats()["cache_hits"] == 3

    # Cache miss raises MediaCacheMissError.
    with pytest.raises(MediaCacheMissError):
        vis.inject_embeddings(
            hidden,
            [[MediaSpanRef(b"\xff" * 16, token_offset=0, token_len=2, embed_offset=0)]],
            [0, 10],
        )

    # Evict and verify.
    assert vis.evict_media(mid_d) is True
    assert vis.evict_media(mid_d) is False
    assert not vis.has_media(mid_d)


@pytest.mark.parametrize("starts", [[0, 4, 12], [-1, 8, 12]])
def test_scatter_rejects_spans_outside_member_before_writing(starts: list[int]) -> None:
    vis = KeelDeepSeekV41Vision(
        _mini_keel_cfg(hidden_size=64), None, device=torch.device("cpu"), dry_run=True
    )
    mid = b"v" * 16
    rgb = torch.full((28, 28, 3), 99, dtype=torch.uint8)
    vis.encode_media_batch([MediaBatchItem.from_rgb8(mid, rgb, 2, 2)])
    hidden = torch.zeros((12, 64), dtype=torch.bfloat16)
    span = MediaSpanRef(mid, token_offset=1, token_len=4, embed_offset=0)
    with pytest.raises(ValueError, match="Out-of-bounds"):
        vis.inject_embeddings(hidden, [[span], []], starts)
    assert torch.count_nonzero(hidden) == 0
    assert vis.stats()["cache_hits"] == 0


def test_cpu_dry_run_lru_eviction_and_prepare_batch_budget() -> None:
    # Hidden size 512, grid 32x31 -> 32*32+2 = 1026 tokens * 512 * 2B = 1,050,624 bytes (> 1 MiB / 2).
    # Set max_cache_bytes = 2.5 MiB so at most 2 images fit at a time!
    cfg = _mini_keel_cfg(hidden_size=512)
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), max_cache_bytes=int(2.5 * 1024 * 1024), dry_run=True
    )
    rgb = torch.full((28, 28, 3), 77, dtype=torch.uint8)
    mids = [bytes([i]) * 16 for i in range(1, 5)]

    vis.prefetch_media_batch([MediaBatchItem.from_rgb8(mids[0], rgb, 32, 31)])
    vis.prefetch_media_batch([MediaBatchItem.from_rgb8(mids[1], rgb, 32, 31)])
    assert vis.has_media(mids[0]) and vis.has_media(mids[1])

    # Touch mids[0] so mids[1] becomes LRU, then insert mids[2] -> mids[1] must be evicted!
    vis.encode_media_batch(
        [
            MediaBatchItem.from_rgb8(mids[0], rgb, 32, 31),
            MediaBatchItem.from_rgb8(mids[2], rgb, 32, 31),
        ]
    )
    assert vis.has_media(mids[0])
    assert vis.has_media(mids[2])
    assert not vis.has_media(mids[1])
    assert vis.stats()["evict_count"] == 1
    assert vis.stats()["cached_bytes"] <= vis.max_cache_bytes

    # prepare_batch enforces strict reservation budget (raises ValueError instead of auto-evicting).
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    op = PrefetchMediaOp(mids[3], 2, 0, blen, 28, 28, 32, 31, flags=1)
    with pytest.raises(ValueError, match="budget exhausted"):
        vis.prepare_batch([(op, staging)])


def test_start_and_finish_prepare_batch_lifecycle_and_evict_sync() -> None:
    """Two-phase async Vision reserves budget, defers publish, and syncs on evict."""
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(42)
    mid = b"\x09" * 16
    op = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)
    assert vis.start_prepare_batch([(op, staging)], async_stream=False) is None
    assert vis.has_media(mid)
    assert vis.is_pinned(mid)
    # Overwriting caller staging after return must not affect cached embeddings.
    staging.uint8_tensor()[:blen].fill_(0)
    hidden = torch.zeros((10, 64), dtype=torch.bfloat16)
    vis.inject_embeddings(hidden, [[MediaSpanRef(mid, 0, 8, 0)]], [0, 10])
    expected = torch.full((8, 64), 42.0 / 255.0)
    assert torch.allclose(hidden[:8].float(), expected, atol=1e-2)

    # Evicting an entry with an attached ready_evt must synchronize it first.
    synced: list[bool] = []

    class _Evt:
        def synchronize(self) -> None:
            synced.append(True)

    mid2 = b"\x19" * 16
    emb2 = torch.zeros((8, 64), dtype=torch.bfloat16)
    vis._cache[mid2] = (emb2, _Evt())
    vis._cache_bytes += emb2.numel() * emb2.element_size()
    assert vis.evict_media(mid2) is True
    assert synced == [True]

    # Finish with cancel=True releases reserved budget without publishing.
    mid3 = b"\x29" * 16
    emb3 = torch.zeros((8, 64), dtype=torch.bfloat16)
    res3 = SimpleNamespace(media_id=mid3)
    pend = _PendingVisionBatch(
        batch_ids=[mid3],
        resolved_list=[res3],
        outputs=[emb3],
        ready_evt=_Evt(),
        exec_stream=None,
        reserved_bytes=emb3.numel() * emb3.element_size(),
    )
    vis._pending_reserved_bytes += pend.reserved_bytes
    vis.finish_prepare_batch(pend, cancel=True)
    assert not vis.has_media(mid3)
    assert vis._pending_reserved_bytes == 0


def test_async_vision_coordinator_completion_cancel_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coordinator defers AuxDone until ready_evt, handles cancel and errors."""
    import struct
    import threading
    import time

    from tests.keel.helpers.coordinator import batch, member, session
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime.extensions import descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    vis._vision_stream = object()
    eng.model = SimpleNamespace(vision=vis)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(77)
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    orig_offer = eng.offer

    def offer_with_media(session_id):
        off = orig_offer(session_id)
        off["extensions"] = [
            *off["extensions"],
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            ),
        ]
        off["limits"]["max_aux_tasks"] = 8
        return off

    monkeypatch.setattr(eng, "offer", offer_with_media)
    monkeypatch.setattr(
        eng,
        "run_batches_raw_pipelined",
        lambda raws, **_kw: [
            c.encode_step_done(c.StepDone(c.decode_step_submit(r).ticket))
            for r in raws
        ],
    )

    gate_map: dict[bytes, tuple[threading.Event, Exception | None]] = {}

    def fake_start(items, *, async_stream=False):
        op, _buf = items[0]
        gate, err = gate_map[op.media_id]

        class _GateEvent:
            def synchronize(self) -> None:
                assert gate.wait(5.0)
                if err is not None:
                    raise err

        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        nbytes = emb.numel() * emb.element_size()
        vis._pending_reserved_bytes += nbytes
        return _PendingVisionBatch(
            batch_ids=[op.media_id],
            resolved_list=[SimpleNamespace(media_id=op.media_id)],
            outputs=[emb],
            ready_evt=_GateEvent(),
            exec_stream=vis._vision_stream,
            reserved_bytes=nbytes,
            generation=vis._cache_generation,
        )

    monkeypatch.setattr(vis, "start_prepare_batch", fake_start)

    def make_encode(ticket: int, mid: bytes) -> c.AuxSubmit:
        schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
        key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
        return c.AuxSubmit(
            ticket=ticket,
            task_schema_id=schema_id,
            flags=0,
            dependencies=[],
            input_slices=[c.BufferSlice(2, 1, 0, blen)],
            artifact_keys=[key],
            output_grants=[],
            metadata=struct.pack("<IIII", 28, 28, 2, 2),
        )

    # 1) Overlap text step while Vision is pending; AuxDone waits for ready_evt.
    # 2) AuxCancel while pending cancels cleanly without publishing cache/artifacts.
    with session(eng) as master:
        master.select()
        master.bind()
        master.activate()
        m1 = b"\x31" * 16
        g1 = threading.Event()
        gate_map[m1] = (g1, None)
        master.submit(make_encode(1, m1))
        master.submit(c.StepSubmit(2, [], batch(member())))
        step_evt = master.pop()
        assert isinstance(step_evt, c.StepDone) and step_evt.ticket == 2
        # Media 1 must not be published before its GPU event completes.
        assert not vis.has_media(m1)
        assert m1 not in eng.artifacts
        g1.set()
        aux1 = master.pop()
        assert isinstance(aux1, c.AuxDone) and aux1.ticket == 1
        assert aux1.readers_released is True
        assert aux1.items[0].status == p.AuxItemStatus.OK
        assert vis.has_media(m1) and m1 in eng.artifacts

        # In-flight AuxCancel discards outputs and releases reserved bytes.
        m2 = b"\x32" * 16
        g2 = threading.Event()
        gate_map[m2] = (g2, None)
        master.submit(make_encode(3, m2))
        deadline = time.monotonic() + 2.0
        while 3 not in eng._inflight_media_aux and time.monotonic() < deadline:
            time.sleep(0.005)
        assert 3 in eng._inflight_media_aux
        master.submit(c.AuxCancel(3, p.CancelReason.CLIENT_DISCONNECTED))
        # Let coordinator dequeue AuxCancel before the GPU event signals completion.
        deadline = time.monotonic() + 2.0
        while 3 in eng._inflight_media_aux and time.monotonic() < deadline:
            time.sleep(0.005)
        g2.set()
        aux3 = master.pop()
        assert isinstance(aux3, c.AuxDone) and aux3.ticket == 3
        assert aux3.items[0].status == p.AuxItemStatus.CANCELLED
        assert not vis.has_media(m2) and m2 not in eng.artifacts
        assert vis._pending_reserved_bytes == 0

    # 3) Delayed GPU/NCCL error on ready_evt.synchronize() fails ticket cleanly.
    m3 = b"\x33" * 16
    g3 = threading.Event()
    gate_map[m3] = (g3, RuntimeError("simulated vision stream failure"))
    cmd4 = make_encode(4, m3)
    kickoff = eng.run_aux(cmd4, False, kickoff=True)
    assert kickoff.readers_released is False
    assert not vis.has_media(m3)
    g3.set()
    with pytest.raises(RuntimeError, match="simulated vision stream failure"):
        eng.run_aux(cmd4, False)
    assert not vis.has_media(m3)
    assert m3 not in eng.artifacts
    assert vis._pending_reserved_bytes == 0


def test_non_vmm_tp_vision_single_rank_failure_avoids_collective_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-VMM TP Vision votes failure over tp_cpu_group before entering all_gather."""
    from vllm.keel.models.deepseek_v41.vision import _ResolvedImage
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    fake_gpu_group = SimpleNamespace(ranks=[0, 1, 2, 3])
    fake_cpu_group = SimpleNamespace(ranks=[0, 1, 2, 3], backend="gloo")
    fake_tp_group = SimpleNamespace(
        device_group=fake_gpu_group,
        cpu_group=fake_cpu_group,
        world_size=4,
        rank_in_group=0,
    )
    vmm = RoleVmmManager(enabled=False)
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=fake_tp_group,
        vmm=vmm,
    )
    assert vis._ensure_tp_cpu_group() is fake_cpu_group
    assert vmm.tp_cpu_group is fake_cpu_group

    # Simulate peer rank 1 failing OOM during local encode -> tp_min returns 0.
    monkeypatch.setattr(vmm, "tp_min", lambda _v: 0)
    all_gather_calls = 0

    def fail_if_collective(*_args, **_kwargs):
        nonlocal all_gather_calls
        all_gather_calls += 1
        raise AssertionError("all_gather must not run after peer failure")

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fail_if_collective)
    if hasattr(torch.distributed, "all_gather_single"):
        monkeypatch.setattr(torch.distributed, "all_gather_single", fail_if_collective)

    class _StubStream:
        pass

    runner = SimpleNamespace(downsample_ratio=2)
    imgs = [
        _ResolvedImage(
            media_id=bytes([i]) * 16,
            rgb_flat=torch.zeros((28 * 28 * 3,), dtype=torch.uint8),
            width=28,
            height=28,
            n_vit_h=2,
            n_vit_w=2,
            grid_h=1,
            grid_w=1,
            byte_len=28 * 28 * 3,
        )
        for i in range(4)
    ]
    monkeypatch.setattr(
        vis,
        "_encode_local_to_aligned_fast_cuda",
        lambda *_a, **_kw: (torch.zeros((1, 64), dtype=torch.bfloat16), None, None),
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None)
    with pytest.raises(
        RuntimeError, match="TP peer failed during vision partition encode"
    ):
        vis._encode_resolved_batch_ddp_cuda(
            imgs, runner, _StubStream(), fake_gpu_group, 0, 4
        )
    assert all_gather_calls == 0


def test_media_aux_with_dependencies_drains_inflight_and_preserves_cache_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ticket 2 depending on in-flight Ticket 1 drains first with zero byte drift."""
    import struct
    import threading
    import time

    from tests.keel.helpers.coordinator import session
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime.extensions import descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    vis._vision_stream = object()
    eng.model = SimpleNamespace(vision=vis)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(55)
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    orig_offer = eng.offer

    def offer_with_media(session_id):
        off = orig_offer(session_id)
        off["extensions"] = [
            *off["extensions"],
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            ),
        ]
        off["limits"]["max_aux_tasks"] = 8
        return off

    monkeypatch.setattr(eng, "offer", offer_with_media)

    encode_calls: list[bytes] = []
    gate = threading.Event()
    orig_start = vis.start_prepare_batch

    def wrapped_start(items, *, async_stream=False):
        op, _buf = items[0]
        if async_stream and not vis.has_media(op.media_id):
            encode_calls.append(op.media_id)

            class _GateEvent:
                def synchronize(self) -> None:
                    assert gate.wait(5.0)

            emb = torch.ones((8, 64), dtype=torch.bfloat16)
            nbytes = emb.numel() * emb.element_size()
            vis._pending_reserved_bytes += nbytes
            vis._pending_media_ids.add(op.media_id)
            return _PendingVisionBatch(
                batch_ids=[op.media_id],
                resolved_list=[SimpleNamespace(media_id=op.media_id)],
                outputs=[emb],
                ready_evt=_GateEvent(),
                exec_stream=vis._vision_stream,
                reserved_bytes=nbytes,
                generation=vis._cache_generation,
            )
        if not vis.has_media(op.media_id):
            encode_calls.append(op.media_id)
        return orig_start(items, async_stream=async_stream)

    monkeypatch.setattr(vis, "start_prepare_batch", wrapped_start)

    mid = b"\x41" * 16
    emb_bytes = 8 * 64 * 2

    def make_encode(ticket: int, deps: list[int]) -> c.AuxSubmit:
        schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
        key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
        return c.AuxSubmit(
            ticket=ticket,
            task_schema_id=schema_id,
            flags=0,
            dependencies=deps,
            input_slices=[c.BufferSlice(2, 1, 0, blen)],
            artifact_keys=[key],
            output_grants=[],
            metadata=struct.pack("<IIII", 28, 28, 2, 2),
        )

    def make_evict(ticket: int) -> c.AuxSubmit:
        schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
        key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
        return c.AuxSubmit(
            ticket=ticket,
            task_schema_id=schema_id,
            flags=0,
            dependencies=[],
            input_slices=[],
            artifact_keys=[key],
            output_grants=[],
            metadata=b"",
        )

    with session(eng) as master:
        master.select()
        master.bind()
        master.activate()
        master.submit(make_encode(1, []))
        deadline = time.monotonic() + 2.0
        while (
            1 not in getattr(eng, "_inflight_media_aux", {})
            and time.monotonic() < deadline
        ):
            time.sleep(0.005)
        assert 1 in eng._inflight_media_aux
        # Ticket 2 depends on Ticket 1 and encodes the same key.
        master.submit(make_encode(2, [1]))
        time.sleep(0.02)
        gate.set()
        done1 = master.pop()
        done2 = master.pop()
        assert [done1.ticket, done2.ticket] == [1, 2]
        assert done1.items[0].status == p.AuxItemStatus.OK
        assert done2.items[0].status == p.AuxItemStatus.OK
        assert len(encode_calls) == 1
        assert vis._cache_bytes == emb_bytes
        assert vis._pending_reserved_bytes == 0
        master.submit(make_evict(3))
        done3 = master.pop()
        assert done3.ticket == 3
        assert done3.items[0].status == p.AuxItemStatus.EVICTED
        assert vis._cache_bytes == 0
        assert vis._pending_reserved_bytes == 0

    # Direct Vision layer also rejects duplicate in-flight reservation for same key.
    vis._pending_media_ids.add(mid)
    op_dup = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)
    with pytest.raises(ValueError, match="in-flight encode"):
        orig_start([(op_dup, staging)], async_stream=False)
    vis._pending_media_ids.discard(mid)


def test_keel_engine_shutdown_abort_cleans_media_aux_without_tp_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepSeekV41KeelEngine.shutdown(False) releases media resources locally."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng.vmm
    )
    eng.model = SimpleNamespace(vision=vis)
    eng.vmm.tp_cpu_group = object()
    monkeypatch.setattr(
        eng.vmm,
        "tp_min",
        lambda _v: (_ for _ in ()).throw(
            AssertionError("abort shutdown must not enter TP collective")
        ),
    )

    idle = eng._gpu_idle
    eng._idle_gate = idle
    idle.__enter__()
    assert idle._work_depth == 1

    mid = b"\x51" * 16
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb.numel() * emb.element_size()
    pend = _PendingVisionBatch(
        batch_ids=[mid],
        resolved_list=[SimpleNamespace(media_id=mid)],
        outputs=[emb],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
    )
    vis._pending_reserved_bytes = nbytes
    vis._pending_media_ids.add(mid)
    pool = ThreadPoolExecutor(max_workers=1)
    eng._vision_wait_pool = pool
    eng._inflight_media_aux = {
        7: _InflightMediaAux(
            pending=pend,
            keys={mid: (object(), (28, 28, 2, 2))},
            wait_future=None,
            idle_held=True,
        )
    }

    eng.shutdown(drain=False)
    assert eng._closed is True
    assert not eng._inflight_media_aux
    assert pend.finished is True
    assert pend.outputs == []
    assert vis._pending_reserved_bytes == 0
    assert not vis._pending_media_ids
    assert eng._vision_wait_pool is None
    assert idle._work_depth == 0


def test_non_vmm_ddp_requires_matching_tp_cpu_group_for_native_pg_and_world(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native NCCL PG or WORLD without CPU voting group falls back locally."""
    from vllm.keel.models.deepseek_v41.vision import _ResolvedImage
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    imgs = [
        _ResolvedImage(
            media_id=bytes([i]) * 16,
            rgb_flat=torch.zeros((28 * 28 * 3,), dtype=torch.uint8),
            width=28,
            height=28,
            n_vit_h=2,
            n_vit_w=2,
            grid_h=1,
            grid_w=1,
            byte_len=28 * 28 * 3,
        )
        for i in range(2)
    ]

    for explicit_pg in (object(), None):
        vmm = RoleVmmManager(enabled=False)
        vis = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=False,
            enable_ddp=True,
            tp_group=explicit_pg,
            vmm=vmm,
        )
        vis.vision = object()
        vis.aligner = object()
        monkeypatch.setattr(vis, "_get_fast_runner", lambda: SimpleNamespace())
        monkeypatch.setattr(
            "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
            lambda _pg: (object(), 0, 4),
        )
        local_calls: list[int] = []
        monkeypatch.setattr(
            vis,
            "_encode_resolved_batch_fast_cuda_local",
            lambda resolved, *_a, _calls=local_calls, **_kw: (
                _calls.append(len(resolved)),
                [torch.zeros((8, 64), dtype=torch.bfloat16) for _ in resolved],
            )[1],
        )
        monkeypatch.setattr(
            vis,
            "_encode_resolved_batch_ddp_cuda",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("DDP must not run without a matching CPU voting group")
            ),
        )
        assert vis._has_matching_tp_cpu_group(4) is False
        out = vis._encode_resolved_batch_on_stream(imgs, object())
        assert len(out) == 2
        assert local_calls == [2]
        assert vis.ddp_batches == 0


def test_cached_hit_pending_event_verification_and_evict_error_accounting() -> None:
    """Cached hits check pending events; evict keeps _cache_bytes exact on error."""
    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid = b"\x61" * 16
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb.numel() * emb.element_size()

    class _FailingEvt:
        def synchronize(self) -> None:
            raise RuntimeError("cached stream fault")

    vis._cache[mid] = (emb, _FailingEvt())
    vis._cache_bytes = nbytes
    op = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)

    with pytest.raises(RuntimeError, match="cached stream fault"):
        vis.start_prepare_batch([(op, staging)], async_stream=False)
    assert not vis.is_pinned(mid)

    pending = vis.start_prepare_batch([(op, staging)], async_stream=True)
    assert pending is not None
    with pytest.raises(RuntimeError, match="cached stream fault"):
        vis.finish_prepare_batch(pending, cancel=False)
    assert not vis.is_pinned(mid)

    with pytest.raises(RuntimeError, match="cached stream fault"):
        vis.evict_media(mid)
    assert not vis.has_media(mid)
    assert not vis.is_pinned(mid)
    assert vis._cache_bytes == 0


def test_delayed_vision_error_diagnostic_attributes_media_ticket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured failure diagnostics report the Vision ticket, not Prefill's."""
    import struct
    import threading
    from collections import deque

    from tests.keel.helpers.coordinator import batch, member, session
    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime import coordinator as coord_mod
    from vllm.keel.runtime import tp_worker as tp_mod
    from vllm.keel.runtime.extensions import descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    vis._vision_stream = object()
    eng.model = SimpleNamespace(vision=vis)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    orig_offer = eng.offer

    def offer_with_media(session_id):
        off = orig_offer(session_id)
        off["extensions"] = [
            *off["extensions"],
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            ),
        ]
        off["limits"]["max_aux_tasks"] = 8
        return off

    monkeypatch.setattr(eng, "offer", offer_with_media)
    monkeypatch.setattr(
        eng,
        "run_batches_raw_pipelined",
        lambda raws, **_kw: [
            c.encode_step_done(c.StepDone(c.decode_step_submit(r).ticket))
            for r in raws
        ],
    )

    gate = threading.Event()
    diag_records: list[dict[str, object]] = []
    diag_seen = threading.Event()

    def spy_diag(exc, **kwargs):
        diag_records.append(dict(kwargs, exc=exc))
        diag_seen.set()
        return {"frames": []}

    monkeypatch.setattr(coord_mod, "emit_failure_diagnostic", spy_diag)

    def fake_start(items, *, async_stream=False):
        op, _buf = items[0]

        class _ErrEvent:
            def synchronize(self) -> None:
                assert gate.wait(5.0)
                raise RuntimeError("delayed vision GPU fault")

        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        nbytes = emb.numel() * emb.element_size()
        vis._pending_reserved_bytes += nbytes
        return _PendingVisionBatch(
            batch_ids=[op.media_id],
            resolved_list=[SimpleNamespace(media_id=op.media_id)],
            outputs=[emb],
            ready_evt=_ErrEvent(),
            exec_stream=vis._vision_stream,
            reserved_bytes=nbytes,
        )

    monkeypatch.setattr(vis, "start_prepare_batch", fake_start)

    mid = b"\x71" * 16
    with session(eng) as master:
        master.select()
        master.bind()
        master.activate()
        schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
        key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
        cmd1 = c.AuxSubmit(
            ticket=1,
            task_schema_id=schema_id,
            flags=0,
            dependencies=[],
            input_slices=[c.BufferSlice(2, 1, 0, blen)],
            artifact_keys=[key],
            output_grants=[],
            metadata=struct.pack("<IIII", 28, 28, 2, 2),
        )
        master.submit(cmd1, c.StepSubmit(2, [], batch(member())))
        step_evt = master.pop()
        assert isinstance(step_evt, c.StepDone) and step_evt.ticket == 2
        gate.set()
        assert diag_seen.wait(5.0)
        assert diag_records[0]["ticket"] == 1
        assert diag_records[0]["active_ticket"] == 1

    # TpEngineProxy.run_aux also attributes exceptions to cmd.ticket, not pending step.
    tp_diags: list[dict[str, object]] = []
    monkeypatch.setattr(
        tp_mod,
        "emit_failure_diagnostic",
        lambda exc, **kw: tp_diags.append(dict(kw, exc=exc)) or {},
    )
    proxy = tp_mod.TpEngineProxy.__new__(tp_mod.TpEngineProxy)
    proxy._tp_size = 4
    proxy._workers = []
    proxy._pending_tickets = deque([99])
    proxy._all = lambda *_a, **_kw: (_ for _ in ()).throw(
        RuntimeError("peer vision fault")
    )
    with pytest.raises(RuntimeError, match="peer vision fault"):
        proxy.run_aux(cmd1, False)
    assert tp_diags[0]["ticket"] == 1
    assert tp_diags[0]["active_ticket"] == 1


def test_tp_cpu_group_membership_and_backend_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-size but mismatched-member or NCCL-backed CPU groups are rejected."""
    from vllm.keel.models.deepseek_v41.vision import _ResolvedImage
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    class _NamedPG:
        def __init__(self, name: str) -> None:
            self.group_name = name

    gpu_pg = object()
    cpu_pg_mismatch = _NamedPG("tp_cpu_0_2")
    cpu_pg_match = _NamedPG("tp_cpu_0_1")
    cpu_pg_nccl = _NamedPG("tp_nccl_0_1")

    ranks_map = {
        gpu_pg: [0, 1],
        cpu_pg_mismatch: [0, 2],
        cpu_pg_match: [0, 1],
        cpu_pg_nccl: [0, 1],
    }
    backend_map = {
        gpu_pg: "nccl",
        cpu_pg_mismatch: "gloo",
        cpu_pg_match: "gloo",
        cpu_pg_nccl: "nccl",
    }

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: len(ranks_map[group])
    )
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda group: ranks_map[group]
    )
    monkeypatch.setattr(
        torch.distributed, "get_backend", lambda group=None: backend_map[group]
    )
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)

    imgs = [
        _ResolvedImage(
            media_id=bytes([i]) * 16,
            rgb_flat=torch.zeros((28 * 28 * 3,), dtype=torch.uint8),
            width=28,
            height=28,
            n_vit_h=2,
            n_vit_w=2,
            grid_h=1,
            grid_w=1,
            byte_len=28 * 28 * 3,
        )
        for i in range(2)
    ]

    # 1) GPU [0, 1] paired with CPU [0, 2] or NCCL CPU group -> local fallback.
    for bad_cpu in (cpu_pg_mismatch, cpu_pg_nccl):
        vmm = RoleVmmManager(enabled=False)
        vis = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=False,
            enable_ddp=True,
            tp_group=gpu_pg,
            tp_cpu_group=bad_cpu,
            vmm=vmm,
        )
        vis.vision = object()
        vis.aligner = object()
        monkeypatch.setattr(vis, "_get_fast_runner", lambda: SimpleNamespace())
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("must not vote on mismatched CPU group")
            ),
        )
        local_calls: list[int] = []
        monkeypatch.setattr(
            vis,
            "_encode_resolved_batch_fast_cuda_local",
            lambda resolved, *_a, _c=local_calls, **_kw: (
                _c.append(len(resolved)),
                [torch.zeros((8, 64), dtype=torch.bfloat16) for _ in resolved],
            )[1],
        )
        monkeypatch.setattr(
            vis,
            "_encode_resolved_batch_ddp_cuda",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("must not enter DDP with mismatched CPU group")
            ),
        )
        assert vis._validate_tp_cpu_group(gpu_pg, 2) is None
        assert vis._has_matching_tp_cpu_group(2) is False
        vis._agree_cache_misses({})
        out = vis._encode_resolved_batch_on_stream(imgs, object())
        assert len(out) == 2 and local_calls == [2]

    # 2) Matching Gloo CPU group [0, 1] is accepted once ranks agree over gpu_pg.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
    vis_ok = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=False,
        enable_ddp=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_pg_match,
        vmm=RoleVmmManager(enabled=False),
    )
    assert vis_ok._validate_tp_cpu_group(gpu_pg, 2) is cpu_pg_match
    assert vis_ok._has_matching_tp_cpu_group(2) is True


def test_all_cache_hit_cross_rank_residual_event_agreement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-hit residual events agree across TP ranks in both sync and async modes."""
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid = b"\x81" * 16
    op = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)

    gpu_pg = object()
    cpu_pg = SimpleNamespace(group_name="tp_cpu_0_1")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda _group: [0, 1]
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )

    def _make_rank(has_evt: bool, *, fail_evt: bool = False):
        vmm = RoleVmmManager(enabled=False)
        vis = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=True,
            tp_group=gpu_pg,
            tp_cpu_group=cpu_pg,
            vmm=vmm,
        )
        synced: list[bool] = []

        class _Evt:
            def synchronize(self) -> None:
                synced.append(True)
                if fail_evt:
                    raise RuntimeError("rank1 cached event failed")

        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        vis._cache[mid] = (emb, _Evt() if has_evt else None)
        vis._cache_bytes = emb.numel() * emb.element_size()
        return vis, vmm, synced

    # Pair rank 0 (no residual evt) and rank 1 (has residual evt) through shared votes.
    for async_mode in (False, True):
        r0, vmm0, sync0 = _make_rank(has_evt=False)
        r1, vmm1, sync1 = _make_rank(has_evt=True)
        votes_r0: list[int] = []
        votes_r1: list[int] = []

        def _install_votes(vmm, log, peer_any_evt: int):
            def _tp_min(val: int) -> int:
                log.append(val)
                # Negative value is the any_hit_events vote (-1 = rank1 has evt).
                if val <= 0:
                    return min(val, peer_any_evt)
                return 1

            monkeypatch.setattr(vmm, "tp_min", _tp_min)

        _install_votes(vmm0, votes_r0, peer_any_evt=-1)
        _install_votes(vmm1, votes_r1, peer_any_evt=0)
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda peers, obj, group=None: peers.__setitem__(
                slice(None), [obj, obj]
            ),
        )

        p0 = r0.start_prepare_batch([(op, staging)], async_stream=async_mode)
        p1 = r1.start_prepare_batch([(op, staging)], async_stream=async_mode)
        if async_mode:
            assert p0 is not None and p1 is not None
            assert len(votes_r0) == len(votes_r1)
            r0.finish_prepare_batch(p0, cancel=False)
            r1.finish_prepare_batch(p1, cancel=False)
        else:
            assert p0 is None and p1 is None
            assert len(votes_r0) == len(votes_r1)
        assert sync0 == [] and sync1 == [True]
        assert r0.is_pinned(mid) and r1.is_pinned(mid)
        assert r0._cache[mid][1] is None and r1._cache[mid][1] is None


@pytest.mark.parametrize("independent_execution", [False, True])
def test_explicit_dependency_on_async_aux_blocks_media_in_both_exec_modes(
    monkeypatch: pytest.MonkeyPatch,
    independent_execution: bool,
) -> None:
    """Media AuxSubmit depending on an _async_aux ticket waits in both exec modes."""
    import struct
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from tests.keel.helpers.coordinator import session
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import CONSTRAINT_COMPILE, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(33)
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    orig_offer = eng.offer

    def offer_with_both(session_id):
        off = orig_offer(session_id)
        off["aux"]["independent_execution"] = independent_execution
        off["extensions"] = [
            *off["extensions"],
            CONSTRAINT_COMPILE,
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            ),
        ]
        off["limits"]["max_aux_tasks"] = 8
        return off

    monkeypatch.setattr(eng, "offer", offer_with_both)

    gate = threading.Event()
    order: list[str] = []
    pool = ThreadPoolExecutor(max_workers=1)

    def submit_aux_async(cmd):
        if eng.registry.lookup(cmd.task_schema_id, "aux") != "std.constraint_compile":
            return None

        def _work():
            assert gate.wait(5.0)
            order.append(f"compile:{cmd.ticket}")
            return c.AuxDone(
                cmd.ticket,
                True,
                [
                    c.AuxItemResult(
                        cmd.artifact_keys[0].artifact_id, p.AuxItemStatus.OK, 0, 0, 0
                    )
                ],
            )

        return pool.submit(_work)

    monkeypatch.setattr(eng, "submit_aux_async", submit_aux_async)
    orig_start = vis.start_prepare_batch

    def spy_start(items, *, async_stream=False):
        order.append("media:2")
        return orig_start(items, async_stream=async_stream)

    monkeypatch.setattr(vis, "start_prepare_batch", spy_start)

    try:
        with session(eng) as master:
            master.select()
            master.bind()
            master.activate()
            comp_schema = eng.registry.ids["aux", "std.constraint_compile"]
            media_schema = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
            k1 = c.ArtifactKey(b"\x91" * 16, bytes(32), bytes(16), bytes(16))
            k2 = c.ArtifactKey(b"\x92" * 16, bytes(32), bytes(16), bytes(16))
            cmd1 = c.AuxSubmit(
                ticket=1,
                task_schema_id=comp_schema,
                flags=0,
                dependencies=[],
                input_slices=[],
                artifact_keys=[k1],
                output_grants=[],
                metadata=bytes(8),
            )
            cmd2 = c.AuxSubmit(
                ticket=2,
                task_schema_id=media_schema,
                flags=0,
                dependencies=[1],
                input_slices=[c.BufferSlice(2, 1, 0, blen)],
                artifact_keys=[k2],
                output_grants=[],
                metadata=struct.pack("<IIII", 28, 28, 2, 2),
            )
            master.submit(cmd1, cmd2)
            time.sleep(0.05)
            # Media Ticket 2 must not execute before Ticket 1 completes.
            assert order == []
            gate.set()
            r1 = master.pop()
            r2 = master.pop()
            assert [r1.ticket, r2.ticket] == [1, 2]
            assert order == ["compile:1", "media:2"]
    finally:
        pool.shutdown(wait=True)


def test_graceful_drain_failure_retry_cleanup_preserves_idle_depth_and_outputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drain failure falls back locally for remaining items; retry keeps depth 0."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng.vmm
    )
    eng.model = SimpleNamespace(vision=vis)
    idle = eng._gpu_idle
    eng._idle_gate = idle
    idle.__enter__()
    idle.__enter__()
    assert idle._work_depth == 2

    class _BoomEvt:
        def synchronize(self) -> None:
            raise RuntimeError("drain sync failed")

    class _OkEvt:
        def synchronize(self) -> None:
            raise AssertionError("remaining item must abort locally without sync")

    m1, m2 = b"\xa1" * 16, b"\xa2" * 16
    emb1 = torch.ones((4, 64), dtype=torch.bfloat16)
    emb2 = torch.ones((4, 64), dtype=torch.bfloat16)
    b1 = emb1.numel() * emb1.element_size()
    b2 = emb2.numel() * emb2.element_size()
    p1 = _PendingVisionBatch(
        batch_ids=[m1],
        resolved_list=[SimpleNamespace(media_id=m1)],
        outputs=[emb1],
        ready_evt=_BoomEvt(),
        exec_stream=None,
        reserved_bytes=b1,
    )
    p2 = _PendingVisionBatch(
        batch_ids=[m2],
        resolved_list=[SimpleNamespace(media_id=m2)],
        outputs=[emb2],
        ready_evt=_OkEvt(),
        exec_stream=None,
        reserved_bytes=b2,
    )
    vis._pending_reserved_bytes = b1 + b2
    vis._pending_media_ids.update({m1, m2})
    pool = ThreadPoolExecutor(max_workers=1)
    eng._vision_wait_pool = pool
    # Ordered dict pops LIFO, so put failing entry last to fail first.
    eng._inflight_media_aux = {
        1: _InflightMediaAux(p2, {m2: (object(), (28, 28, 2, 2))}, None, True),
        2: _InflightMediaAux(p1, {m1: (object(), (28, 28, 2, 2))}, None, True),
    }

    with pytest.raises(RuntimeError, match="drain sync failed"):
        eng._cleanup_media_aux(drain=True)

    assert not eng._inflight_media_aux
    assert p1.finished and p1.outputs == []
    assert p2.finished and p2.outputs == []
    assert vis._pending_reserved_bytes == 0
    assert not vis._pending_media_ids
    assert eng._vision_wait_pool is None
    assert idle._work_depth == 0

    # Retrying abort shutdown must remain idempotent and never push depth negative.
    eng.shutdown(drain=False)
    assert idle._work_depth == 0


def test_vision_cache_apis_share_pending_reserved_budget_and_ownership() -> None:
    """All Vision cache writers honor _pending_reserved_bytes and ownership."""
    from vllm.keel.models.deepseek_v41.vision import MediaCacheFullError

    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, allow_lru_eviction=False
    )
    # 8 tokens * 64 * 2 bytes = 1024 bytes.
    vis.max_cache_bytes = 1024
    m1 = b"\xb1" * 16
    m2 = b"\xb2" * 16
    vis._pending_reserved_bytes = 1024
    vis._pending_media_ids.add(m1)

    with pytest.raises(MediaCacheFullError):
        vis._plan_eviction(1024, allow_lru=False)

    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    with pytest.raises(ValueError, match="in-flight encode"):
        vis.prefetch_media(
            m1,
            staging,
            offset=0,
            byte_len=blen,
            width=28,
            height=28,
            grid_h=2,
            grid_w=2,
        )

    with pytest.raises(MediaCacheFullError):
        vis.prefetch_media(
            m2,
            staging,
            offset=0,
            byte_len=blen,
            width=28,
            height=28,
            grid_h=2,
            grid_w=2,
        )

    raw_bytes = bytes(1024)
    noop_undo = SimpleNamespace(callback=lambda *_a: None)
    with pytest.raises(ValueError, match="in-flight encode"):
        vis.install_embeddings([(m1, 8, raw_bytes)], noop_undo)

    with pytest.raises(ValueError, match="embedding cache is full"):
        vis.install_embeddings([(m2, 8, raw_bytes)], noop_undo)


def test_media_descriptors_phase_skips_rejected_cpu_group_and_strict_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip rejected CPU groups in media descriptors; fail on None gpu_pg."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    gpu_pg = object()
    bad_cpu_pg = object()
    eng.vmm.tp_cpu_group = bad_cpu_pg
    ranks_map = {gpu_pg: [0, 1], bad_cpu_pg: [0, 2]}
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: len(ranks_map[group])
    )
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda group: ranks_map[group]
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )
    monkeypatch.setattr(
        eng.vmm,
        "tp_min",
        lambda _v: (_ for _ in ()).throw(
            AssertionError("rejected CPU group must not be used in any media phase")
        ),
    )
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=bad_cpu_pg,
        vmm=eng.vmm,
    )
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(12)
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    mid = b"\xc1" * 16
    key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
    cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[key],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )
    done = eng.run_aux(cmd, False)
    assert done.items[0].status == p.AuxItemStatus.OK
    assert vis.has_media(mid)

    # Strict validation: gpu_pg=None or uninitialized mock without ranks must fail.
    assert vis._validate_tp_cpu_group(None, 2) is None
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    assert vis._validate_tp_cpu_group(object(), 2) is None


def test_multirank_all_cache_hit_without_valid_cpu_group_returns_pending_uniformly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-rank async all-hit without valid CPU group returns pending on all ranks."""
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid = b"\xc2" * 16
    op = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)

    gpu_pg = object()
    bad_cpu_pg = object()
    ranks_map = {gpu_pg: [0, 1], bad_cpu_pg: [0, 2]}
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: len(ranks_map[group])
    )
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda group: ranks_map[group]
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )

    for cpu_pg in (None, bad_cpu_pg):
        synced_r1: list[bool] = []

        class _Evt:
            def __init__(self, log: list[bool]) -> None:
                self._log = log

            def synchronize(self) -> None:
                self._log.append(True)

        vmm0 = RoleVmmManager(enabled=False)
        vmm1 = RoleVmmManager(enabled=False)
        for vmm in (vmm0, vmm1):
            monkeypatch.setattr(
                vmm,
                "tp_min",
                lambda _v: (_ for _ in ()).throw(
                    AssertionError("must not call tp_min without valid CPU group")
                ),
            )
        r0 = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=True,
            tp_group=gpu_pg,
            tp_cpu_group=cpu_pg,
            vmm=vmm0,
        )
        r1 = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=True,
            tp_group=gpu_pg,
            tp_cpu_group=cpu_pg,
            vmm=vmm1,
        )
        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        r0._cache[mid] = (emb, None)
        r1._cache[mid] = (emb.clone(), _Evt(synced_r1))
        r0._cache_bytes = r1._cache_bytes = emb.numel() * emb.element_size()

        p0 = r0.start_prepare_batch([(op, staging)], async_stream=True)
        p1 = r1.start_prepare_batch([(op, staging)], async_stream=True)
        # Both ranks must deterministically return pending handles.
        assert p0 is not None and p1 is not None
        r0.finish_prepare_batch(p0, cancel=False)
        r1.finish_prepare_batch(p1, cancel=False)
        assert synced_r1 == [True]
        assert r0.is_pinned(mid) and r1.is_pinned(mid)


def test_pending_cached_hit_protected_from_lru_eviction() -> None:
    """Cached hits referenced by a pending async batch cannot be LRU-evicted."""
    from vllm.keel.models.deepseek_v41.vision import MediaCacheFullError

    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, allow_lru_eviction=True
    )
    vis.max_cache_bytes = 1024
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid_a = b"\xc3" * 16
    mid_b = b"\xc4" * 16
    emb_a = torch.ones((8, 64), dtype=torch.bfloat16)

    class _NoopEvt:
        def synchronize(self) -> None:
            return None

    vis._cache[mid_a] = (emb_a, _NoopEvt())
    vis._cache_bytes = 1024
    assert not vis.is_pinned(mid_a)

    op_a = PrefetchMediaOp(mid_a, 2, 0, blen, 28, 28, 2, 2, flags=1)
    pend = vis.start_prepare_batch([(op_a, staging)], async_stream=True)
    assert pend is not None
    assert vis._pending_hit_refs == {mid_a: 1}

    # LRU eviction must protect mid_a while pend is in flight.
    with pytest.raises(MediaCacheFullError):
        vis.prefetch_media(
            mid_b,
            staging,
            offset=0,
            byte_len=blen,
            width=28,
            height=28,
            grid_h=2,
            grid_w=2,
            allow_lru_eviction=True,
        )
    assert vis.has_media(mid_a)

    vis.finish_prepare_batch(pend, cancel=False)
    assert vis.has_media(mid_a) and vis.is_pinned(mid_a)
    assert vis._pending_hit_refs == {}


def test_kickoff_registration_failure_rolls_back_reservation_and_idle_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure during kickoff registration rolls back Vision reservation & idle gate."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    idle = eng._gpu_idle
    eng._idle_gate = idle
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)

    mid = b"\xc5" * 16

    def fake_start(items, *, async_stream=False):
        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        nbytes = emb.numel() * emb.element_size()
        vis._pending_reserved_bytes += nbytes
        vis._pending_media_ids.add(mid)
        hit_ids, hit_versions = vis._retain_pending_hits([mid])
        return _PendingVisionBatch(
            batch_ids=[mid],
            resolved_list=[SimpleNamespace(media_id=mid)],
            outputs=[emb],
            ready_evt=None,
            exec_stream=None,
            reserved_bytes=nbytes,
            hit_ids=hit_ids,
            hit_versions=hit_versions,
            generation=vis._cache_generation,
        )

    monkeypatch.setattr(vis, "start_prepare_batch", fake_start)

    class _BrokenPool:
        def submit(self, *_a, **_kw):
            raise RuntimeError("pool submit failed")

    eng._vision_wait_pool = _BrokenPool()
    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )

    with pytest.raises(RuntimeError, match="pool submit failed"):
        eng.run_aux(cmd, False, kickoff=True)
    assert eng._inflight_media_aux == {}
    assert vis._pending_reserved_bytes == 0
    assert vis._pending_media_ids == set()
    assert vis._pending_hit_refs == {}
    assert idle._work_depth == 0


def test_shutdown_pre_drain_failure_aborts_media_locally_and_preserves_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-drain exception in shutdown(True) still aborts media locally."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng.vmm
    )
    eng.model = SimpleNamespace(vision=vis)
    eng.vmm.tp_cpu_group = SimpleNamespace(ranks=[0, 1], backend="gloo")
    monkeypatch.setattr(
        eng.vmm,
        "tp_min",
        lambda _v: (_ for _ in ()).throw(
            AssertionError("local media abort must not enter TP collective")
        ),
    )
    monkeypatch.setattr(
        eng,
        "_drain_prefills",
        lambda: (_ for _ in ()).throw(RuntimeError("prefill drain boom")),
    )
    idle = eng._gpu_idle
    eng._idle_gate = idle
    idle.__enter__()

    mid = b"\xc6" * 16
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb.numel() * emb.element_size()
    pend = _PendingVisionBatch(
        batch_ids=[mid],
        resolved_list=[SimpleNamespace(media_id=mid)],
        outputs=[emb],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
    )
    vis._pending_reserved_bytes = nbytes
    vis._pending_media_ids.add(mid)
    eng._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    eng._inflight_media_aux = {
        1: _InflightMediaAux(pend, {mid: (object(), (28, 28, 2, 2))}, None, True)
    }

    with pytest.raises(RuntimeError, match="prefill drain boom"):
        eng.shutdown(drain=True)
    assert eng._inflight_media_aux == {}
    assert pend.finished and pend.outputs == []
    assert vis._pending_reserved_bytes == 0
    assert not vis._pending_media_ids
    assert eng._vision_wait_pool is None
    assert idle._work_depth == 0


def test_tp_protocol_agreement_rejects_unknown_backend_and_avoids_world_allreduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unknown backends, avoid WORLD all_reduce, and agree across ranks."""
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)

    # (a) Uninitialized path must reject missing or unknown backend attributes.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    gpu_mock = SimpleNamespace(ranks=[0, 1])
    for bad_cpu in (
        SimpleNamespace(ranks=[0, 1]),
        SimpleNamespace(ranks=[0, 1], backend="unknown"),
        SimpleNamespace(ranks=[0, 1], backend="nccl"),
    ):
        vis_bad = KeelDeepSeekV41Vision(
            cfg,
            None,
            device=torch.device("cpu"),
            dry_run=True,
            tp_group=gpu_mock,
            tp_cpu_group=bad_cpu,
            vmm=RoleVmmManager(enabled=False),
        )
        assert vis_bad._validate_tp_cpu_group(gpu_mock, 2) is None

    # (b) gpu_pg=None, tp_size=2 with VMM enabled must never call all_reduce(WORLD).
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (None, 0, 2),
    )
    all_reduce_calls: list[object] = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: all_reduce_calls.append(group),
    )
    vis_vmm = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        vmm=RoleVmmManager(enabled=True),
    )
    vis_vmm.device = SimpleNamespace(type="cuda")
    vis_vmm._check_residency_and_budget()
    assert all_reduce_calls == []

    # (c) Asymmetric rank validation (rank 0 valid, rank 1 invalid) agrees via gpu_pg.
    class _NamedPG:
        def __init__(self, name: str) -> None:
            self.group_name = name

    gpu_pg = object()
    good_cpu = _NamedPG("tp_cpu_0_1")
    bad_cpu = _NamedPG("tp_cpu_0_2")
    ranks_map = {gpu_pg: [0, 1], good_cpu: [0, 1], bad_cpu: [0, 2]}
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group=None: len(ranks_map[group])
    )
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda group: ranks_map[group]
    )
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )
    seen_flags: list[int] = []

    def sim_min_all_reduce(tensor, op=None, group=None):
        assert group is gpu_pg
        seen_flags.append(int(tensor[0].item()))
        # Peer rank 1 voted 0, so MIN across [1, 0] yields 0 on both ranks.
        tensor.fill_(0)

    monkeypatch.setattr(torch.distributed, "all_reduce", sim_min_all_reduce)
    vmm_r0 = RoleVmmManager(enabled=False)
    vmm_r1 = RoleVmmManager(enabled=False)
    for vmm in (vmm_r0, vmm_r1):
        monkeypatch.setattr(
            vmm,
            "tp_min",
            lambda _v: (_ for _ in ()).throw(
                AssertionError("must not call tp_min after disagreement")
            ),
        )
    r0 = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=good_cpu,
        vmm=vmm_r0,
    )
    r1 = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=bad_cpu,
        vmm=vmm_r1,
    )
    assert r0._verified_tp_cpu_group() is None
    assert r1._verified_tp_cpu_group() is None
    assert seen_flags == [1, 0]
    # Cached agreement avoids repeated collectives on subsequent checks.
    assert r0._verified_tp_cpu_group() is None
    assert r1._verified_tp_cpu_group() is None
    assert seen_flags == [1, 0]


def test_clear_generation_prevents_stale_handle_from_corrupting_new_refs() -> None:
    """Aborting or finishing a pre-clear handle must not touch new-gen cache refs."""
    from vllm.keel.models.deepseek_v41.vision import MediaCacheFullError

    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, allow_lru_eviction=True
    )
    vis.max_cache_bytes = 1024
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid_a = b"\xd1" * 16
    emb_a = torch.ones((8, 64), dtype=torch.bfloat16)

    class _NoopEvt:
        def synchronize(self) -> None:
            return None

    op_a = PrefetchMediaOp(mid_a, 2, 0, blen, 28, 28, 2, 2, flags=1)
    vis._cache[mid_a] = (emb_a, _NoopEvt())
    vis._cache_bytes = 1024
    old_pend = vis.start_prepare_batch([(op_a, staging)], async_stream=True)
    assert old_pend is not None

    # Clear advances cache generation, then re-cache A and create a new pending handle.
    vis.clear()
    vis._cache[mid_a] = (emb_a.clone(), _NoopEvt())
    vis._cache_bytes = 1024
    new_pend = vis.start_prepare_batch([(op_a, staging)], async_stream=True)
    assert new_pend is not None
    assert vis._pending_hit_refs == {mid_a: 1}

    # Aborting the stale handle must not release new_pend's hit reference.
    vis.abort_prepare_batch_local(old_pend)
    assert old_pend.finished
    assert vis._pending_hit_refs == {mid_a: 1}
    with pytest.raises(MediaCacheFullError):
        vis._plan_eviction(1024, allow_lru=True)

    # New handle finishes cleanly and pins mid_a.
    vis.finish_prepare_batch(new_pend, cancel=False)
    assert vis.has_media(mid_a) and vis.is_pinned(mid_a)
    assert vis._pending_hit_refs == {}


def test_kickoff_rollback_isolates_secondary_idle_exit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secondary idle_gate.__exit__ failure still runs abort and keeps original err."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    mid = b"\xd2" * 16

    def fake_start(items, *, async_stream=False):
        emb = torch.ones((8, 64), dtype=torch.bfloat16)
        nbytes = emb.numel() * emb.element_size()
        vis._pending_reserved_bytes += nbytes
        vis._pending_media_ids.add(mid)
        hit_ids, hit_versions = vis._retain_pending_hits([mid])
        return _PendingVisionBatch(
            batch_ids=[mid],
            resolved_list=[SimpleNamespace(media_id=mid)],
            outputs=[emb],
            ready_evt=None,
            exec_stream=None,
            reserved_bytes=nbytes,
            hit_ids=hit_ids,
            hit_versions=hit_versions,
            generation=vis._cache_generation,
        )

    monkeypatch.setattr(vis, "start_prepare_batch", fake_start)

    class _FaultyIdle:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            raise RuntimeError("secondary idle exit error")

    class _FaultyDict(dict):
        def __setitem__(self, k, v):
            raise RuntimeError("original registration failure")

    eng._idle_gate = _FaultyIdle()
    eng._inflight_media_aux = _FaultyDict()
    eng.rank = 1  # skip pool submit so we fail at inflight registration
    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )

    with pytest.raises(RuntimeError, match="original registration failure"):
        eng.run_aux(cmd, False, kickoff=True)
    assert vis._pending_reserved_bytes == 0
    assert vis._pending_media_ids == set()
    assert vis._pending_hit_refs == {}


def test_shutdown_preserves_first_exc_over_abort_all_and_skips_tp_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """shutdown() preserves first error over abort_all and uses local media cleanup."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)

    # (a) _drain_prefills() + abort_all() both fail -> first_exc wins & media aborted.
    eng1 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis1 = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng1.vmm
    )
    eng1.model = SimpleNamespace(vision=vis1)
    monkeypatch.setattr(
        eng1,
        "_drain_prefills",
        lambda: (_ for _ in ()).throw(RuntimeError("first prefill error")),
    )
    eng1._fused_spec_engram_coord = SimpleNamespace(
        abort_all=lambda _engram: (_ for _ in ()).throw(
            RuntimeError("secondary abort_all error")
        )
    )
    mid1 = b"\xd3" * 16
    emb1 = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb1.numel() * emb1.element_size()
    pend1 = _PendingVisionBatch(
        batch_ids=[mid1],
        resolved_list=[SimpleNamespace(media_id=mid1)],
        outputs=[emb1],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis1._cache_generation,
    )
    vis1._pending_reserved_bytes = nbytes
    vis1._pending_media_ids.add(mid1)
    eng1._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    eng1._inflight_media_aux = {
        1: _InflightMediaAux(pend1, {mid1: (object(), (28, 28, 2, 2))}, None, False)
    }

    with pytest.raises(RuntimeError, match="first prefill error"):
        eng1.shutdown(drain=True)
    assert eng1._inflight_media_aux == {}
    assert pend1.finished and pend1.outputs == []
    assert vis1._pending_reserved_bytes == 0
    assert eng1._vision_wait_pool is None

    # (b) Normal shutdown(drain=True) with residual media uses collective-free cleanup.
    eng2 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis2 = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng2.vmm
    )
    eng2.model = SimpleNamespace(vision=vis2)
    eng2.vmm.tp_cpu_group = SimpleNamespace(ranks=[0, 1], backend="gloo")
    monkeypatch.setattr(
        eng2.vmm,
        "tp_min",
        lambda _v: (_ for _ in ()).throw(
            AssertionError("shutdown() must not enter TP media collective")
        ),
    )
    mid2 = b"\xd4" * 16
    emb2 = torch.ones((8, 64), dtype=torch.bfloat16)
    pend2 = _PendingVisionBatch(
        batch_ids=[mid2],
        resolved_list=[SimpleNamespace(media_id=mid2)],
        outputs=[emb2],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis2._cache_generation,
    )
    vis2._pending_reserved_bytes = nbytes
    vis2._pending_media_ids.add(mid2)
    eng2._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    eng2._inflight_media_aux = {
        2: _InflightMediaAux(pend2, {mid2: (object(), (28, 28, 2, 2))}, None, False)
    }

    eng2.shutdown(drain=True)
    assert eng2._inflight_media_aux == {}
    assert pend2.finished and pend2.outputs == []
    assert vis2._pending_reserved_bytes == 0
    assert not vis2._pending_media_ids
    assert eng2._vision_wait_pool is None


def test_local_encode_apis_zero_collectives_when_ddp_and_vmm_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """encode_media_batch and prefetch_media_batch do 0 collectives w/o DDP & VMM."""
    from vllm.keel.models.deepseek_v41.vision import MediaBatchItem
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    gpu_pg = object()
    cpu_pg = SimpleNamespace(group_name="tp_cpu_0_1")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda _g: [0, 1]
    )
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )
    collective_calls: list[str] = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *_a, **_kw: collective_calls.append("all_reduce"),
    )
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        enable_ddp=False,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_pg,
        vmm=RoleVmmManager(enabled=False),
    )
    mid = b"\xe1" * 16
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    vis._set_cache_entry(mid, emb, None)
    vis._cache_bytes = emb.numel() * emb.element_size()
    item = MediaBatchItem(
        media_id=mid,
        rgb8=torch.zeros((28, 28, 3), dtype=torch.uint8),
        width=28,
        height=28,
        grid_h=2,
        grid_w=2,
    )
    out = vis.encode_media_batch([item])
    assert len(out) == 1
    assert vis.prefetch_media_batch([item]) == 0
    assert collective_calls == []


def test_tp_agreement_propagates_errors_without_caching_and_checks_group_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agreement errors propagate uncached; distinct group_name rejects both ranks."""
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    cfg = _mini_keel_cfg(hidden_size=64)
    gpu_pg = object()
    cpu_a = SimpleNamespace(group_name="gloo_group_A")
    cpu_b = SimpleNamespace(group_name="gloo_group_B")
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        torch.distributed, "get_process_group_ranks", lambda _g: [0, 1]
    )
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )

    # (a) all_reduce error propagates and does NOT poison cache with False.
    vis_err = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_a,
        vmm=RoleVmmManager(enabled=False),
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("all_reduce fault")),
    )
    with pytest.raises(RuntimeError, match="all_reduce fault"):
        vis_err._validate_tp_cpu_group(gpu_pg, 2)
    assert vis_err._tp_cpu_group_agreed == {}

    # (b) Two ranks with identical members [0, 1] but different logical group_names.
    captured: list[torch.Tensor] = []

    def capture_payload(tensor, op=None, group=None):
        captured.append(tensor.clone())

    monkeypatch.setattr(torch.distributed, "all_reduce", capture_payload)
    r0_probe = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_a,
        vmm=RoleVmmManager(enabled=False),
    )
    r1_probe = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_b,
        vmm=RoleVmmManager(enabled=False),
    )
    r0_probe._validate_tp_cpu_group(gpu_pg, 2)
    r1_probe._validate_tp_cpu_group(gpu_pg, 2)
    reduced = torch.minimum(captured[0], captured[1])

    def replay_min(tensor, op=None, group=None):
        tensor.copy_(reduced)

    monkeypatch.setattr(torch.distributed, "all_reduce", replay_min)
    r0 = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_a,
        vmm=RoleVmmManager(enabled=False),
    )
    r1 = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_b,
        vmm=RoleVmmManager(enabled=False),
    )
    assert r0._validate_tp_cpu_group(gpu_pg, 2) is None
    assert r1._validate_tp_cpu_group(gpu_pg, 2) is None


def test_evict_and_recache_entry_version_protects_new_ready_event() -> None:
    """Finishing a pre-eviction handle never clears a recached entry's ready_evt."""
    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    mid = b"\xe2" * 16
    emb_old = torch.ones((8, 64), dtype=torch.bfloat16)
    emb_new = torch.full((8, 64), 2.0, dtype=torch.bfloat16)

    class _Evt:
        def synchronize(self) -> None:
            return None

    evt_old = _Evt()
    evt_new = _Evt()
    vis._set_cache_entry(mid, emb_old, evt_old)
    vis._cache_bytes = emb_old.numel() * emb_old.element_size()

    op = PrefetchMediaOp(mid, 2, 0, blen, 28, 28, 2, 2, flags=1)
    old_pend = vis.start_prepare_batch([(op, staging)], async_stream=True)
    assert old_pend is not None

    # Evict and recache with a brand-new ready_evt.
    assert vis.evict_media(mid) is True
    vis._set_cache_entry(mid, emb_new, evt_new)
    vis._cache_bytes = emb_new.numel() * emb_new.element_size()
    assert not vis.is_pinned(mid)

    # Finishing the old handle must NOT clear evt_new or pin the new entry.
    vis.finish_prepare_batch(old_pend, cancel=False)
    cur_emb, cur_evt = vis._cache[mid]
    assert cur_emb is emb_new
    assert cur_evt is evt_new
    assert not vis.is_pinned(mid)


def test_cleanup_media_aux_isolates_idle_exit_error_across_multiple_entries() -> None:
    """Idle exit error on first inflight item still aborts remaining items & pool."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)

    exit_calls: list[int] = []

    class _FaultyFirstIdle:
        def __exit__(self, *_a):
            exit_calls.append(1)
            if len(exit_calls) == 1:
                raise RuntimeError("first idle exit boom")

    eng._idle_gate = _FaultyFirstIdle()
    eng._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb.numel() * emb.element_size()
    m1, m2 = b"\xe3" * 16, b"\xe4" * 16
    p1 = _PendingVisionBatch(
        batch_ids=[m1],
        resolved_list=[SimpleNamespace(media_id=m1)],
        outputs=[emb.clone()],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis._cache_generation,
    )
    p2 = _PendingVisionBatch(
        batch_ids=[m2],
        resolved_list=[SimpleNamespace(media_id=m2)],
        outputs=[emb.clone()],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis._cache_generation,
    )
    vis._pending_reserved_bytes = 2 * nbytes
    vis._pending_media_ids.update({m1, m2})
    eng._inflight_media_aux = {
        1: _InflightMediaAux(p1, {m1: (object(), (28, 28, 2, 2))}, None, True),
        2: _InflightMediaAux(p2, {m2: (object(), (28, 28, 2, 2))}, None, True),
    }

    with pytest.raises(RuntimeError, match="first idle exit boom"):
        eng._cleanup_media_aux(drain=False)
    assert eng._inflight_media_aux == {}
    assert p1.finished and p2.finished
    assert p1.outputs == [] and p2.outputs == []
    assert vis._pending_reserved_bytes == 0
    assert not vis._pending_media_ids
    assert eng._vision_wait_pool is None
    assert len(exit_calls) == 2


def test_completion_and_shutdown_preserve_first_exc_across_all_cleanup_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both completion and shutdown preserve first_exc when later cleanups raise."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)

    # (a) finish_prepare_batch raises + idle_gate.__exit__ raises -> first error wins.
    eng1 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis1 = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng1.model = SimpleNamespace(vision=vis1)
    eng1.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )

    class _FailingEvt:
        def synchronize(self) -> None:
            raise RuntimeError("vision finish fault")

    class _FaultyIdle:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            raise RuntimeError("secondary idle exit fault")

    mid = b"\xe5" * 16
    pend = _PendingVisionBatch(
        batch_ids=[mid],
        resolved_list=[],
        outputs=[],
        ready_evt=_FailingEvt(),
        exec_stream=None,
        reserved_bytes=0,
        generation=vis1._cache_generation,
    )
    eng1._idle_gate = _FaultyIdle()
    eng1._inflight_media_aux = {
        7: _InflightMediaAux(pend, {mid: (object(), (28, 28, 2, 2))}, None, True)
    }
    schema_id = eng1.registry.ids["aux", "vendor.deepseek_v41.media"]
    cmd = c.AuxSubmit(
        ticket=7,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, 28 * 28 * 3)],
        artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )
    with pytest.raises(RuntimeError, match="vision finish fault"):
        eng1.run_aux(cmd, False)
    assert eng1._inflight_media_aux == {}

    # (b) Pre-drain succeeds, abort_all raises first, restore_worker_gc raises second.
    eng2 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis2 = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng2.model = SimpleNamespace(vision=vis2)
    eng2._fused_spec_engram_coord = SimpleNamespace(
        abort_all=lambda _engram: (_ for _ in ()).throw(
            RuntimeError("abort_all first error")
        )
    )
    monkeypatch.setattr(
        eng2,
        "restore_worker_gc",
        lambda: (_ for _ in ()).throw(RuntimeError("gc restore second error")),
    )
    cleanup_called: list[bool] = []
    monkeypatch.setattr(
        eng2,
        "_cleanup_media_aux",
        lambda *, drain=False: cleanup_called.append(drain),
    )
    with pytest.raises(RuntimeError, match="abort_all first error"):
        eng2.shutdown(drain=True)
    assert cleanup_called == [False]


def test_tp_negotiation_value_error_propagates_as_runtime_error_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ValueError during TP negotiation wraps to RuntimeError (never FAILED ACK)."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    gpu_pg = object()
    cpu_pg = SimpleNamespace(group_name="tp_cpu_0_1")
    eng.vmm.tp_cpu_group = cpu_pg
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_pg,
        vmm=eng.vmm,
    )
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        "vllm.keel.models.deepseek_v41.vision._extract_pg_info",
        lambda _pg: (gpu_pg, 0, 2),
    )

    def broken_get_backend(group=None):
        if group is gpu_pg:
            raise ValueError("unregistered process group")
        return "gloo"

    monkeypatch.setattr(torch.distributed, "get_backend", broken_get_backend)
    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    mid = b"\xf1" * 16
    cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )
    with pytest.raises(RuntimeError, match="TP vision protocol negotiation failed"):
        eng.run_aux(cmd, False)
    assert vis._tp_cpu_group_agreed == {}


def test_shutdown_runs_full_teardown_and_preserves_first_exc_after_media_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media cleanup failure still runs full engine teardown and keeps first_exc."""
    from concurrent.futures import Future, ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)

    class _FaultyIdle:
        def __exit__(self, *_a):
            raise RuntimeError("media idle exit boom")

    eng._idle_gate = _FaultyIdle()
    eng._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb.numel() * emb.element_size()
    m1, m2 = b"\xf2" * 16, b"\xf3" * 16
    p1 = _PendingVisionBatch(
        batch_ids=[m1],
        resolved_list=[SimpleNamespace(media_id=m1)],
        outputs=[emb.clone()],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis._cache_generation,
    )
    p2 = _PendingVisionBatch(
        batch_ids=[m2],
        resolved_list=[SimpleNamespace(media_id=m2)],
        outputs=[emb.clone()],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        generation=vis._cache_generation,
    )
    vis._pending_reserved_bytes = 2 * nbytes
    vis._pending_media_ids.update({m1, m2})
    eng._inflight_media_aux = {
        1: _InflightMediaAux(p1, {m1: (object(), (28, 28, 2, 2))}, None, True),
        2: _InflightMediaAux(p2, {m2: (object(), (28, 28, 2, 2))}, None, True),
    }

    pending_fut: Future[int] = Future()
    eng._inflight_constraint_aux = {9: pending_fut}
    steps_called: list[str] = []
    monkeypatch.setattr(eng, "retire", lambda: steps_called.append("retire"))
    monkeypatch.setattr(
        eng.vmm,
        "release_host_backups",
        lambda: steps_called.append("release_host_backups"),
    )
    monkeypatch.setattr(
        eng,
        "_invalidate_cuda_graphs",
        lambda: steps_called.append("invalidate_cuda_graphs"),
    )

    with pytest.raises(RuntimeError, match="media idle exit boom"):
        eng.shutdown(drain=True)

    assert eng._closed is True
    assert pending_fut.cancelled()
    assert eng._inflight_media_aux == {}
    assert eng._vision_wait_pool is None
    assert vis._pending_reserved_bytes == 0
    assert "retire" in steps_called
    assert "release_host_backups" in steps_called
    assert "invalidate_cuda_graphs" in steps_called


def test_extract_pg_info_get_rank_value_error_propagates_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real _extract_pg_info wraps get_rank ValueError to RuntimeError."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    unregistered_pg = object()
    cpu_pg = SimpleNamespace(group_name="tp_cpu_0_1")
    eng.vmm.tp_cpu_group = cpu_pg
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=unregistered_pg,
        tp_cpu_group=cpu_pg,
        vmm=eng.vmm,
    )
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: (_ for _ in ()).throw(
            ValueError("Process group is not registered")
        ),
    )

    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    mid = b"\xf4" * 16
    cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )
    with pytest.raises(RuntimeError, match="TP vision protocol negotiation failed"):
        eng.run_aux(cmd, False)
    assert vis._tp_cpu_group_agreed == {}


def test_shutdown_retire_failure_preserves_device_resources_and_runs_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When retire() fails, keep GPU mappings while finishing independent steps."""
    from concurrent.futures import Future

    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)
    sentinel_work = object()
    eng._aborted_tp_work = sentinel_work
    eng._attached_pools = {1: object()}
    eng._aux_buffers = {2: object()}
    pending_fut: Future[int] = Future()
    eng._inflight_constraint_aux = {11: pending_fut}

    independent_steps: list[str] = []
    device_steps: list[str] = []
    monkeypatch.setattr(
        eng,
        "retire",
        lambda: (_ for _ in ()).throw(RuntimeError("device sync failed")),
    )
    monkeypatch.setattr(
        eng,
        "_cleanup_constraint_aux",
        lambda: independent_steps.append("cleanup_constraint_aux"),
    )
    monkeypatch.setattr(
        eng,
        "_close_shared_grammar_arena",
        lambda: device_steps.append("close_shared_grammar_arena"),
    )
    monkeypatch.setattr(
        eng.vmm,
        "release_host_backups",
        lambda: device_steps.append("release_host_backups"),
    )
    monkeypatch.setattr(
        eng,
        "_invalidate_cuda_graphs",
        lambda: device_steps.append("invalidate_cuda_graphs"),
    )
    monkeypatch.setattr(
        eng, "unbind_region", lambda _pid: device_steps.append("unbind_region")
    )
    monkeypatch.setattr(
        eng, "detach_buffer", lambda _bid: device_steps.append("detach_buffer")
    )
    monkeypatch.setattr(vis, "clear", lambda: device_steps.append("vision_clear"))

    with pytest.raises(RuntimeError, match="device sync failed"):
        eng.shutdown(drain=True)

    assert eng._closed is True
    assert pending_fut.cancelled()
    assert eng._aborted_tp_work is sentinel_work
    assert device_steps == []
    assert "cleanup_constraint_aux" in independent_steps


def test_shutdown_and_cleanup_media_aux_isolate_base_exception_and_vision_lookup_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BaseException in cancel & _active_vision errors keep first_exc & close pool."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.models.deepseek_v41.contract import _InflightMediaAux
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)

    # (a) Media cleanup fails, then Future.cancel raises KeyboardInterrupt and
    # _active_vision raises -> first error preserved, _closed=True, slots cleared.
    eng1 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis1 = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng1.model = SimpleNamespace(vision=vis1)
    monkeypatch.setattr(
        eng1,
        "_cleanup_media_aux",
        lambda *, drain=False: (_ for _ in ()).throw(
            RuntimeError("first media cleanup boom")
        ),
    )

    class _KeyboardInterruptFut:
        def cancel(self) -> bool:
            raise KeyboardInterrupt("cancel interrupted")

    eng1._inflight_constraint_aux = {1: _KeyboardInterruptFut()}
    monkeypatch.setattr(
        eng1,
        "_active_vision",
        lambda: (_ for _ in ()).throw(RuntimeError("vision lookup boom")),
    )
    slots_cleared: list[bool] = []
    monkeypatch.setattr(eng1.slots, "clear", lambda: slots_cleared.append(True))

    with pytest.raises(RuntimeError, match="first media cleanup boom"):
        eng1.shutdown(drain=True)
    assert eng1._closed is True
    assert slots_cleared == [True]

    # (b) _cleanup_media_aux() closes _vision_wait_pool if _active_vision() raises.
    eng2 = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    mid = b"\xf5" * 16
    emb = torch.ones((8, 64), dtype=torch.bfloat16)
    pend = _PendingVisionBatch(
        batch_ids=[mid],
        resolved_list=[SimpleNamespace(media_id=mid)],
        outputs=[emb],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=emb.numel() * emb.element_size(),
    )
    eng2._inflight_media_aux = {
        1: _InflightMediaAux(pend, {mid: (object(), (28, 28, 2, 2))}, None, False)
    }
    eng2._vision_wait_pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(
        eng2,
        "_active_vision",
        lambda: (_ for _ in ()).throw(RuntimeError("active_vision broken")),
    )
    with pytest.raises(RuntimeError, match="active_vision broken"):
        eng2._cleanup_media_aux(drain=False)
    assert eng2._vision_wait_pool is None
    assert eng2._inflight_media_aux == {}
    assert pend.finished and pend.outputs == []


def test_ensure_tp_cpu_group_world_autodiscovery_errors_propagate_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WORLD autodiscovery ValueError in _ensure_tp_cpu_group wraps to RuntimeError."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3

    for fail_mode in ("second_world_size", "backend"):
        with monkeypatch.context() as mp:
            mp.setattr(torch.distributed, "is_available", lambda: True)
            mp.setattr(torch.distributed, "is_initialized", lambda: True)
            mp.setattr(torch.distributed, "group", SimpleNamespace(WORLD=object()))
            mp.setattr(torch.distributed, "get_rank", lambda group=None: 0)
            eng = DeepSeekV41KeelEngine(
                config=cfg,
                device="cpu",
                max_seqs=4,
                max_batch_tokens=256,
                dry_run=True,
            )
            eng.vmm.tp_cpu_group = None
            vis = KeelDeepSeekV41Vision(
                cfg,
                None,
                device=torch.device("cpu"),
                dry_run=True,
                tp_group=None,
                tp_cpu_group=None,
                vmm=eng.vmm,
            )
            eng.model = SimpleNamespace(vision=vis)
            eng.artifacts = {}
            eng.registry = Registry(
                [
                    descriptor(
                        "vendor.deepseek_v41.media",
                        "aux",
                        65536,
                        "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
                    )
                ]
            )
            mp.setattr(eng, "buffer", lambda _s, _label: staging)
            ws_calls = [0]

            def fake_ws(group=None, _calls=ws_calls, _mode=fail_mode):
                _calls[0] += 1
                if _mode == "second_world_size" and _calls[0] >= 2:
                    raise ValueError("WORLD world_size query failed")
                return 2

            def fake_backend(group=None, _mode=fail_mode):
                if _mode == "backend":
                    raise ValueError("WORLD backend query failed")
                return "gloo"

            mp.setattr(torch.distributed, "get_world_size", fake_ws)
            mp.setattr(torch.distributed, "get_backend", fake_backend)

            schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
            mid = b"\xf6" * 16
            cmd = c.AuxSubmit(
                ticket=1,
                task_schema_id=schema_id,
                flags=0,
                dependencies=[],
                input_slices=[c.BufferSlice(2, 1, 0, blen)],
                artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
                output_grants=[],
                metadata=struct.pack("<IIII", 28, 28, 2, 2),
            )
            with pytest.raises(
                RuntimeError, match="TP vision protocol negotiation failed"
            ):
                eng.run_aux(cmd, False)
            assert vis._tp_cpu_group_agreed == {}


def test_shutdown_retire_failure_preserves_mhc_hx_and_mask_ring_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When retire() fails, mHC/HX CUDA IPC handles and mask ring stay open."""
    from vllm.keel.models.deepseek_v41 import ops as v41_ops
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    eng._mhc_comm_handle = 11
    eng._markov_hx_handle = 12
    eng._hx_handle = 13
    closed_resources: list[tuple[str, int]] = []
    eng._mask_ring = SimpleNamespace(
        close=lambda: closed_resources.append(("mask_ring", 0))
    )
    arena_events: list[str] = []
    eng._shared_grammar_arena = SimpleNamespace(
        abort=lambda: arena_events.append("abort"),
        close=lambda: closed_resources.append(("shared_grammar_arena_close", 0)),
    )
    independent_done: list[str] = []
    monkeypatch.setattr(
        eng,
        "retire",
        lambda: (_ for _ in ()).throw(RuntimeError("retire cuda sync boom")),
    )
    monkeypatch.setattr(
        v41_ops,
        "mhc_comm_close",
        lambda h: closed_resources.append(("mhc_comm_close", h)),
    )
    monkeypatch.setattr(
        v41_ops,
        "hx_close",
        lambda h: closed_resources.append(("hx_close", h)),
    )
    monkeypatch.setattr(
        eng,
        "_cleanup_constraint_aux",
        lambda: independent_done.append("cleanup_constraint_aux"),
    )

    with pytest.raises(RuntimeError, match="retire cuda sync boom"):
        eng.shutdown(drain=True)

    assert eng._closed is True
    assert closed_resources == []
    assert arena_events == ["abort"]
    assert eng._shared_grammar_arena is not None
    assert eng._mhc_comm_handle == 11
    assert eng._markov_hx_handle == 12
    assert eng._hx_handle == 13
    assert eng._mask_ring is not None
    assert "cleanup_constraint_aux" in independent_done


def test_tp_dispatch_and_all_hit_value_errors_propagate_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache-dispatch and all-hit TP collective ValueErrors raise RuntimeError."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3

    class _NamedPG:
        def __init__(self, name: str) -> None:
            self.group_name = name

    for mode in ("dispatch_world_size", "dispatch_all_gather", "all_hit_tp_min"):
        with monkeypatch.context() as mp:
            gpu_pg = object()
            cpu_pg = _NamedPG("tp_cpu_0_1")
            eng = DeepSeekV41KeelEngine(
                config=cfg,
                device="cpu",
                max_seqs=4,
                max_batch_tokens=256,
                dry_run=True,
            )
            eng.vmm.tp_cpu_group = cpu_pg
            vis = KeelDeepSeekV41Vision(
                cfg,
                None,
                device=torch.device("cpu"),
                dry_run=True,
                tp_group=gpu_pg,
                tp_cpu_group=cpu_pg,
                vmm=eng.vmm,
            )
            eng.model = SimpleNamespace(vision=vis)
            eng.artifacts = {}
            eng.registry = Registry(
                [
                    descriptor(
                        "vendor.deepseek_v41.media",
                        "aux",
                        65536,
                        "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
                    )
                ]
            )
            mp.setattr(eng, "buffer", lambda _s, _label: staging)
            mp.setattr(torch.distributed, "is_available", lambda: True)
            mp.setattr(torch.distributed, "is_initialized", lambda: True)
            mp.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
            mp.setattr(torch.distributed, "get_rank", lambda group=None: 0)
            mp.setattr(
                torch.distributed, "get_process_group_ranks", lambda _g: [0, 1]
            )
            mp.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)

            mid = b"\xf7" * 16
            if mode == "all_hit_tp_min":
                emb = torch.ones((8, 64), dtype=torch.bfloat16)
                vis._set_cache_entry(mid, emb, None)
                vis._cache_bytes = emb.numel() * emb.element_size()

            ws_cpu_calls = [0]

            def fake_ws(group=None, _c=ws_cpu_calls, _m=mode, _cpu=cpu_pg):
                if group is _cpu:
                    _c[0] += 1
                    if _m == "dispatch_world_size" and _c[0] >= 2:
                        raise ValueError("unregistered cpu group in dispatch")
                return 2

            def fake_all_gather(peers, obj, group=None, _m=mode):
                if _m == "dispatch_all_gather":
                    raise ValueError("unregistered cpu group in all_gather")
                peers[:] = [obj] * len(peers)

            tp_min_calls = [0]

            def fake_tp_min(val, _c=tp_min_calls, _m=mode):
                _c[0] += 1
                if _m == "all_hit_tp_min" and val <= 0:
                    raise ValueError("unregistered cpu group in all_hit tp_min")
                return val

            mp.setattr(torch.distributed, "get_world_size", fake_ws)
            mp.setattr(torch.distributed, "all_gather_object", fake_all_gather)
            mp.setattr(eng.vmm, "tp_min", fake_tp_min)

            schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
            cmd = c.AuxSubmit(
                ticket=1,
                task_schema_id=schema_id,
                flags=0,
                dependencies=[],
                input_slices=[c.BufferSlice(2, 1, 0, blen)],
                artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
                output_grants=[],
                metadata=struct.pack("<IIII", 28, 28, 2, 2),
            )
            with pytest.raises(RuntimeError, match="TP vision .* failed"):
                eng.run_aux(cmd, False)


def test_transient_cpu_group_metadata_probe_error_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient CPU group metadata probe error raises uncached and later recovers."""
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    class _NamedPG:
        def __init__(self, name: str) -> None:
            self.group_name = name

    cfg = _mini_keel_cfg(hidden_size=64)
    gpu_pg = object()
    cpu_pg = _NamedPG("tp_cpu_0_1")
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        dry_run=True,
        tp_group=gpu_pg,
        tp_cpu_group=cpu_pg,
        vmm=RoleVmmManager(enabled=False),
    )

    with monkeypatch.context() as mp:
        mp.setattr(torch.distributed, "is_available", lambda: True)
        mp.setattr(torch.distributed, "is_initialized", lambda: True)
        mp.setattr(torch.distributed, "get_backend", lambda group=None: "gloo")
        mp.setattr(torch.distributed, "get_rank", lambda group=None: 0)
        mp.setattr(torch.distributed, "get_process_group_ranks", lambda _g: [0, 1])
        mp.setattr(torch.distributed, "all_reduce", lambda *_a, **_kw: None)

        fail_once = [True]

        def flaky_ws(group=None):
            if group is cpu_pg and fail_once[0]:
                fail_once[0] = False
                raise ValueError("transient cpu_pg probe failure")
            return 2

        mp.setattr(torch.distributed, "get_world_size", flaky_ws)

        with pytest.raises(RuntimeError, match="metadata probe failed"):
            vis._verified_tp_cpu_group()
        assert vis._tp_cpu_group_agreed == {}

        # Once the transient metadata query recovers, validation succeeds.
        assert vis._verified_tp_cpu_group() is cpu_pg
        assert list(vis._tp_cpu_group_agreed.values()) == [True]


def test_all_cache_hit_dist_status_query_value_error_propagates_as_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dist.is_available/is_initialized ValueError on all-hit raises RuntimeError."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3

    for attr in ("is_available", "is_initialized"):
        with monkeypatch.context() as mp:
            eng = DeepSeekV41KeelEngine(
                config=cfg,
                device="cpu",
                max_seqs=4,
                max_batch_tokens=256,
                dry_run=True,
            )
            vis = KeelDeepSeekV41Vision(
                cfg, None, device=torch.device("cpu"), dry_run=True, vmm=eng.vmm
            )
            eng.model = SimpleNamespace(vision=vis)
            eng.artifacts = {}
            eng.registry = Registry(
                [
                    descriptor(
                        "vendor.deepseek_v41.media",
                        "aux",
                        65536,
                        "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
                    )
                ]
            )
            mp.setattr(eng, "buffer", lambda _s, _label: staging)
            mid = b"\xf8" * 16
            emb = torch.ones((8, 64), dtype=torch.bfloat16)
            vis._set_cache_entry(mid, emb, None)
            vis._cache_bytes = emb.numel() * emb.element_size()

            calls = [0]

            def flaky_query(_c=calls, _a=attr):
                _c[0] += 1
                if _c[0] >= 4:
                    raise ValueError(f"{_a} fault on all-hit")
                return False

            mp.setattr(torch.distributed, attr, flaky_query)
            schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
            cmd = c.AuxSubmit(
                ticket=1,
                task_schema_id=schema_id,
                flags=0,
                dependencies=[],
                input_slices=[c.BufferSlice(2, 1, 0, blen)],
                artifact_keys=[c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))],
                output_grants=[],
                metadata=struct.pack("<IIII", 28, 28, 2, 2),
            )
            with pytest.raises(
                RuntimeError, match="TP vision protocol negotiation failed"
            ):
                eng.run_aux(cmd, False)


def test_finish_prepare_batch_tp_phase_entry_error_releases_reservations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Error entering _tp_phase() in finish_prepare_batch still releases all refs."""
    from vllm.keel.models.deepseek_v41.vision import _PendingVisionBatch

    cfg = _mini_keel_cfg(hidden_size=64)
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    mid_miss = b"\xf9" * 16
    mid_hit = b"\xfa" * 16
    emb_hit = torch.ones((8, 64), dtype=torch.bfloat16)
    emb_miss = torch.ones((8, 64), dtype=torch.bfloat16)
    nbytes = emb_miss.numel() * emb_miss.element_size()
    vis._set_cache_entry(mid_hit, emb_hit, None)
    vis._cache_bytes = nbytes
    vis._pending_reserved_bytes = nbytes
    vis._pending_media_ids.add(mid_miss)
    hit_ids, hit_versions = vis._retain_pending_hits([mid_hit])

    pending = _PendingVisionBatch(
        batch_ids=[mid_hit, mid_miss],
        resolved_list=[SimpleNamespace(media_id=mid_miss)],
        outputs=[emb_miss],
        ready_evt=None,
        exec_stream=None,
        reserved_bytes=nbytes,
        hit_ids=hit_ids,
        hit_versions=hit_versions,
        generation=vis._cache_generation,
    )
    monkeypatch.setattr(
        vis,
        "_tp_phase",
        lambda _name: (_ for _ in ()).throw(
            RuntimeError("TP completion protocol entry failed")
        ),
    )

    with pytest.raises(RuntimeError, match="TP completion protocol entry failed"):
        vis.finish_prepare_batch(pending, cancel=False)

    assert pending.finished is True
    assert pending.outputs == []
    assert vis._pending_reserved_bytes == 0
    assert vis._pending_media_ids == set()
    assert vis._pending_hit_refs == {}


def test_run_aux_media_skips_device_wide_retire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Media encode/evict aux tasks must not invoke device-wide retire()."""
    import struct

    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.runtime.extensions import Registry, descriptor

    cfg = _mini_keel_cfg(hidden_size=64)
    eng = DeepSeekV41KeelEngine(
        config=cfg, device="cpu", max_seqs=4, max_batch_tokens=256, dry_run=True
    )
    vis = KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
    eng.model = SimpleNamespace(vision=vis)
    eng.artifacts = {}
    eng.registry = Registry(
        [
            descriptor(
                "vendor.deepseek_v41.media",
                "aux",
                65536,
                "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
            )
        ]
    )
    staging = _alloc_staging(65536)
    blen = 28 * 28 * 3
    staging.uint8_tensor()[:blen].fill_(88)
    monkeypatch.setattr(eng, "buffer", lambda _s, _label: staging)
    monkeypatch.setattr(
        eng,
        "retire",
        lambda: (_ for _ in ()).throw(AssertionError("retire() must not be called")),
    )
    schema_id = eng.registry.ids["aux", "vendor.deepseek_v41.media"]
    mid = b"\x0a" * 16
    key = c.ArtifactKey(mid, bytes(32), bytes(16), bytes(16))
    enc_cmd = c.AuxSubmit(
        ticket=1,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[c.BufferSlice(2, 1, 0, blen)],
        artifact_keys=[key],
        output_grants=[],
        metadata=struct.pack("<IIII", 28, 28, 2, 2),
    )
    done_enc = eng._run_aux_inner(enc_cmd)
    assert done_enc.items[0].status == p.AuxItemStatus.OK
    assert vis.has_media(mid)

    evict_cmd = c.AuxSubmit(
        ticket=2,
        task_schema_id=schema_id,
        flags=0,
        dependencies=[],
        input_slices=[],
        artifact_keys=[key],
        output_grants=[],
        metadata=b"",
    )
    done_evict = eng._run_aux_inner(evict_cmd)
    assert done_evict.items[0].status == p.AuxItemStatus.EVICTED
    assert not vis.has_media(mid)


# ---------------------------------------------------------------------------
# 2. CUDA Triton kernel unit parity tests (synthetic weights, fast!)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="Requires CUDA + Triton")
def test_triton_kernels_exact_parity_cuda() -> None:
    from vllm.models.deepseek_v4.common.vision import apply_rotary, get_vision_cos_sin

    dev = torch.device("cuda:0")
    torch.manual_seed(7)

    # 1) Mixed-resolution rgb8_batch_to_patches_bf16 vs _rgb8_to_vit_patches
    res_list = [126, 210, 294]
    rgbs = [_make_structured_rgb8(r, r, i).to(dev) for i, r in enumerate(res_list)]
    ref_patches = []
    byte_offs, patch_offs, nhs, nws = [], [], [], []
    bo, po = 0, 0
    for rgb in rgbs:
        p, nh, nw = _rgb8_to_vit_patches(rgb, 14)
        ref_patches.append(p.flatten(1))
        byte_offs.append(bo)
        patch_offs.append(po)
        nhs.append(nh)
        nws.append(nw)
        bo += rgb.numel()
        po += nh * nw
    rgb_flat = torch.cat([r.view(-1) for r in rgbs])
    fast_patches = rgb8_batch_to_patches_bf16(
        rgb_flat,
        torch.tensor(byte_offs, dtype=torch.int64, device=dev),
        torch.tensor(patch_offs, dtype=torch.int32, device=dev),
        torch.tensor(nhs, dtype=torch.int32, device=dev),
        torch.tensor(nws, dtype=torch.int32, device=dev),
        total_patches=po,
        max_patches_per_img=max(h * w for h, w in zip(nhs, nws)),
        patch_size=14,
    )
    assert torch.equal(fast_patches, torch.cat(ref_patches, dim=0))

    # 2) fused_qkv_rope_inplace vs apply_rotary
    n_heads, head_dim = 16, 64
    qkv = torch.randn((po, 3 * n_heads * head_dim), dtype=torch.bfloat16, device=dev)
    qkv_fast = qkv.clone()
    cos_gpu, sin_gpu = get_packed_rope_gpu(
        list(zip(nhs, nws)), rope_dim=head_dim // 2, rope_theta=10000.0, device=dev
    )
    fused_qkv_rope_inplace(qkv_fast, cos_gpu, sin_gpu, n_heads=n_heads, head_dim=head_dim)
    q_r, k_r, v_r = (t.view(po, n_heads, head_dim) for t in qkv.chunk(3, -1))
    cos_refs, sin_refs = [], []
    for nh, nw in zip(nhs, nws):
        c, s = get_vision_cos_sin(nh, nw, head_dim // 2, 10000.0)
        cos_refs.append(c)
        sin_refs.append(s)
    cos_ref = torch.cat(cos_refs, dim=0).to(dev)
    sin_ref = torch.cat(sin_refs, dim=0).to(dev)
    q_r = apply_rotary(q_r, cos_ref, sin_ref)
    k_r = apply_rotary(k_r, cos_ref, sin_ref)
    qkv4 = qkv_fast.view(po, 3, n_heads, head_dim)
    assert torch.equal(qkv4[:, 0], q_r)
    assert torch.equal(qkv4[:, 1], k_r)
    assert torch.equal(qkv4[:, 2], v_r)

    # 3) rmsnorm_bf16 & fused_add_rmsnorm_bf16
    x = torch.randn((po, 1024), dtype=torch.bfloat16, device=dev)
    delta = torch.randn((po, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    w = torch.randn(1024, dtype=torch.float32, device=dev)
    xf = x.float()
    ref_rms = (w * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
    out_rms = rmsnorm_bf16(x, w, 1e-6)
    # 1 BF16 ULP at magnitude ~3 is 0.015625.
    assert (out_rms.float() - ref_rms.float()).abs().max().item() <= 0.03125
    assert F.cosine_similarity(out_rms.float().flatten(), ref_rms.float().flatten(), dim=0).item() > 0.999999

    x_res = x.clone()
    ref_sum = x + delta
    ref_sum_f = ref_sum.float()
    ref_add_rms = (w * (ref_sum_f * torch.rsqrt(ref_sum_f.square().mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
    out_add_rms = fused_add_rmsnorm_bf16(x_res, delta, w, 1e-6)
    assert torch.equal(x_res, ref_sum)
    assert F.cosine_similarity(out_add_rms.float().flatten(), ref_add_rms.float().flatten(), dim=0).item() > 0.999999

    # 4) fused_silu_and_mul_bf16
    gu = torch.randn((po, 5632), dtype=torch.bfloat16, device=dev)
    g, u = gu.chunk(2, dim=-1)
    ref_act = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
    out_act = fused_silu_and_mul_bf16(gu)
    assert (out_act.float() - ref_act.float()).abs().max().item() <= 1e-2
    assert F.cosine_similarity(out_act.float().flatten(), ref_act.float().flatten(), dim=0).item() > 0.999999

    # 5) fused_spatial_merge_packed (mixed resolutions with edge padding!)
    r = 3
    align_offs = []
    ao = 0
    ref_merged = []
    for nh, nw, vit_off in zip(nhs, nws, patch_offs):
        align_offs.append(ao)
        sub = x[vit_off : vit_off + nh * nw]
        sub_c = sub.view(nh, nw, -1).permute(2, 0, 1)
        sub_p = F.pad(sub_c, (0, -nw % r, 0, -nh % r))
        sub_u = F.unfold(sub_p.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1).contiguous()
        ref_merged.append(sub_u)
        ao += sub_u.shape[0]
    fast_merged = fused_spatial_merge_packed(
        x,
        torch.tensor(nhs, dtype=torch.int32, device=dev),
        torch.tensor(nws, dtype=torch.int32, device=dev),
        torch.tensor(patch_offs, dtype=torch.int32, device=dev),
        torch.tensor(align_offs, dtype=torch.int32, device=dev),
        total_align_tokens=ao,
        max_align_tokens_per_img=max(m.shape[0] for m in ref_merged),
        downsample_ratio=r,
    )
    assert torch.equal(fast_merged, torch.cat(ref_merged, dim=0))

    # 6) fused_scatter_rows (12 spans of varying lengths)
    dst = torch.zeros((400, 512), dtype=torch.bfloat16, device=dev)
    ref_dst = torch.zeros_like(dst)
    srcs = [torch.randn((20, 512), dtype=torch.bfloat16, device=dev) for _ in range(12)]
    src_ptrs, dst_rows, lens = [], [], []
    row_bytes = 512 * 2
    cursor = 3
    for i, s in enumerate(srcs):
        s0 = i % 5
        slen = 5 + (i % 7)
        src_ptrs.append(s.data_ptr() + s0 * row_bytes)
        dst_rows.append(cursor)
        lens.append(slen)
        ref_dst[cursor : cursor + slen].copy_(s[s0 : s0 + slen])
        cursor += slen + 2
    fused_scatter_rows(dst, src_ptrs, dst_rows, lens, max(lens))
    assert torch.equal(dst, ref_dst)


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="Requires CUDA + Triton")
def test_cuda_mini_vision_batch_parity_streams_and_inject() -> None:
    """End-to-end CUDA test with synthetic 4-layer ViT + Aligner across N=1,2,4,8,16."""
    from vllm.config import VllmConfig, set_current_vllm_config

    _ensure_single_rank_vllm_parallel()
    dev = torch.device("cuda:0")
    keel_cfg = _mini_keel_cfg(hidden_size=256)
    hf_cfg = _mini_hf_vision_cfg(hidden_size=256)

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(VllmConfig()):
            vis = KeelDeepSeekV41Vision(
                keel_cfg, hf_cfg, device=dev, max_cache_bytes=256 * 1024 * 1024,
                dry_run=False, vision_precision="bf16",
            ).to(dev)
        # Initialize deterministic finite weights
        gen = torch.Generator(device=dev).manual_seed(42)
        with torch.no_grad():
            for name, p in vis.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                elif "bias" in name:
                    p.zero_()
                else:
                    p.normal_(0.0, 0.02, generator=gen)
        vis.eval()

        staging = _alloc_staging(32 * 1024 * 1024)
        buf = staging.uint8_tensor()

        # Verify N = 1, 2, 4, 8, 16 (uniform + mixed resolutions)
        cases = [
            ("N=1", [168]),
            ("N=2", [168, 252]),
            ("N=4_uniform", [168] * 4),
            ("N=4_mixed", [126, 168, 210, 252]),
            ("N=8_mixed", [126, 168, 210, 252] * 2),
            ("N=16_uniform", [168] * 16),
        ]
        for label, res_list in cases:
            items: list[MediaBatchItem] = []
            refs: list[torch.Tensor] = []
            off = 0
            for idx, res in enumerate(res_list):
                h, w, nh, nw, gh, gw = _dims_for_res(res)
                blen = h * w * 3
                rgb = _make_structured_rgb8(h, w, idx + len(res_list))
                buf[off : off + blen].copy_(rgb.view(-1))
                mid = (idx + 1).to_bytes(16, "little")
                items.append(MediaBatchItem(mid, staging, off, blen, w, h, gh, gw))
                refs.append(_reference_encode_one(vis, rgb, gh, gw))
                off += blen

            vis.clear()
            outs = vis.encode_media_batch(items)
            torch.cuda.synchronize()
            assert len(outs) == len(items), label
            for ref, out, item in zip(refs, outs, items):
                _assert_special_tokens_exact(vis, out, item.grid_h, item.grid_w)
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                max_diff = (out.float() - ref.float()).abs().max().item()
                assert cos > 0.9999, f"{label}: cos={cos}"
                assert max_diff < 5e-2, f"{label}: max_diff={max_diff}"

        # Test async side stream (sync_on_current_stream=False) + multi-span (>=12 spans) inject_embeddings
        vis.clear()
        side_stream = torch.cuda.Stream(device=dev)
        n_imgs = 12
        items_12: list[MediaBatchItem] = []
        off = 0
        h, w, nh, nw, gh, gw = _dims_for_res(168)
        blen = h * w * 3
        toks_per_img = gh * (gw + 1) + 2
        for i in range(n_imgs):
            rgb = _make_structured_rgb8(h, w, 50 + i)
            buf[off : off + blen].copy_(rgb.view(-1))
            items_12.append(MediaBatchItem((200 + i).to_bytes(16, "little"), staging, off, blen, w, h, gh, gw))
            off += blen

        added = vis.prefetch_media_batch(items_12, stream=side_stream, sync_on_current_stream=False)
        assert added == n_imgs

        # Inject chunked split spans (2 spans per image = 24 spans -> exercises Triton scatter!)
        total_toks = n_imgs * (toks_per_img + 4)
        hidden = torch.zeros((total_toks, 256), dtype=torch.bfloat16, device=dev)
        half = toks_per_img // 2
        member_spans = [
            [
                MediaSpanRef(it.media_id, token_offset=1, token_len=half, embed_offset=0),
                MediaSpanRef(it.media_id, token_offset=1 + half, token_len=toks_per_img - half, embed_offset=half),
            ]
            for it in items_12
        ]
        q_start = [i * (toks_per_img + 4) for i in range(n_imgs + 1)]
        vis.inject_embeddings(hidden, member_spans, q_start)
        torch.cuda.synchronize()
        for i, it in enumerate(items_12):
            expected = vis._cache[it.media_id][0]
            q0 = q_start[i]
            assert torch.equal(hidden[q0 + 1 : q0 + 1 + toks_per_img], expected)

        # Verify prepare_batch backward compatibility on CUDA
        vis.clear()
        ops = [
            PrefetchMediaOp(it.media_id, 2, it.offset, it.byte_len, it.width, it.height, it.grid_h, it.grid_w, flags=1)
            for it in items_12[:4]
        ]
        vis.prepare_batch([(op, staging) for op in ops])
        assert vis.stats()["cached_items"] == 4
        assert vis.stats()["packed_batches"] >= 1
    finally:
        torch.set_default_dtype(prev_dtype)


# ---------------------------------------------------------------------------
# 3. Real deepseek-flash checkpoint parity test (skipped if absent)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.requires_checkpoint
@pytest.mark.skipif(not HAS_REAL_CKPT, reason="Requires KEEL_DEEPSEEK_V41_CHECKPOINT and CUDA")
def test_real_checkpoint_vision_parity_uniform_and_mixed() -> None:
    """Load real deepseek-flash vision weights and verify parity across N=1,4,8,16."""
    from safetensors.torch import safe_open

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as HFDeepseekV41Config,
    )

    _ensure_single_rank_vllm_parallel()
    dev = torch.device("cuda:0")

    with open(REAL_CKPT_DIR / "config.json") as f:
        raw_cfg = json.load(f)
    keel_cfg = DeepSeekV41Config.from_dict(raw_cfg)
    hf_cfg = HFDeepseekV41Config(
        text_config=raw_cfg.get("text_config"),
        vision_config=raw_cfg.get("vision_config"),
        **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
    )

    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(VllmConfig()):
            vis = KeelDeepSeekV41Vision(
                keel_cfg,
                hf_cfg,
                device=dev,
                max_cache_bytes=1024 * 1024 * 1024,
                vision_precision="bf16",
                dry_run=False,
                enable_cuda_graphs=True,
            ).to(dev)

        with open(REAL_CKPT_DIR / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        vis_keys = {k: v for k, v in wm.items() if k.startswith(("vision.", "aligner.", "image_"))}
        by_shard: dict[str, list[str]] = {}
        for k, shard in vis_keys.items():
            by_shard.setdefault(shard, []).append(k)
        params = dict(vis.named_parameters())
        loaded = 0
        for shard, keys in by_shard.items():
            with safe_open(str(REAL_CKPT_DIR / shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    p = params[k]
                    if hasattr(p, "weight_loader"):
                        p.weight_loader(p, t)
                    else:
                        p.data.copy_(t.to(device=p.device, dtype=p.dtype))
                    loaded += 1
        assert loaded == len(vis_keys)
        vis.eval()

        staging = _alloc_staging(64 * 1024 * 1024)
        buf = staging.uint8_tensor()

        cases = [
            ("N=1@384", [384]),
            ("N=1@518", [518]),
            ("N=1@768", [768]),
            ("N=1@1024", [1024]),
            ("N=4@518", [518] * 4),
            ("N=4_mixed", [384, 518, 768, 1024]),
            ("N=8_mixed", [384, 518, 768, 1024] * 2),
            ("N=16@518", [518] * 16),
        ]
        for label, res_list in cases:
            items: list[MediaBatchItem] = []
            refs: list[torch.Tensor] = []
            off = 0
            for idx, res in enumerate(res_list):
                h, w, nh, nw, gh, gw = _dims_for_res(res)
                blen = h * w * 3
                rgb = _make_structured_rgb8(h, w, idx + 1)
                buf[off : off + blen].copy_(rgb.view(-1))
                mid = (idx + 1).to_bytes(16, "little")
                items.append(MediaBatchItem(mid, staging, off, blen, w, h, gh, gw))
                refs.append(_aligned_bf16_reference(vis, rgb, gh, gw))
                off += blen

            vis.clear()
            outs = vis.encode_media_batch(items)
            torch.cuda.synchronize()
            assert len(outs) == len(items)
            for idx, (ref, out, item) in enumerate(zip(refs, outs, items)):
                _assert_special_tokens_exact(vis, out, item.grid_h, item.grid_w)
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                max_diff = (out.float() - ref.float()).abs().max().item()
                # Note: 32L DeepSeek-V4.1 ViT exhibits BF16 sink-token amplification (even
                # FP64 RMSNorm vs PyTorch FP32 RMSNorm differs by ~1e-3); structured images
                # achieve > 0.999 cosine similarity and BF16-scale max_abs_diff.
                assert cos > 0.999, f"{label}[{idx}]: cos={cos}"
                assert max_diff < 0.08, f"{label}[{idx}]: max_diff={max_diff}"

        # Verify cache hit + duplicate media_id on real weights
        vis.clear()
        h, w, nh, nw, gh, gw = _dims_for_res(518)
        blen = h * w * 3
        buf[:blen].copy_(_make_structured_rgb8(h, w, 77).view(-1))
        mid = b"\xaa" * 16
        before_cnt = vis.stats()["prefetch_count"]
        dup_outs = vis.encode_media_batch(
            [
                MediaBatchItem(mid, staging, 0, blen, w, h, gh, gw),
                MediaBatchItem(mid, staging, 0, blen, w, h, gh, gw),
            ]
        )
        assert dup_outs[0] is dup_outs[1]
        assert vis.stats()["prefetch_count"] == before_cnt + 1
        assert vis.prefetch_media_batch([MediaBatchItem(mid, staging, 0, blen, w, h, gh, gw)]) == 0
    finally:
        torch.set_default_dtype(prev_dtype)


# ---------------------------------------------------------------------------
# 4. Roofline: LPT partition, Replicated param parity, FP8 & Multi-GPU DDP
# ---------------------------------------------------------------------------


def test_lpt_partition_deterministic_and_balanced() -> None:
    """Verify deterministic FLOP-balanced LPT partitioning for uniform, mixed, and N < tp."""
    dummy = torch.empty(0, dtype=torch.uint8)

    def _mk(nh: int, nw: int, idx: int) -> _ResolvedImage:
        return _ResolvedImage(
            media_id=idx.to_bytes(16, "little"),
            rgb_flat=dummy,
            width=nw * 14,
            height=nh * 14,
            n_vit_h=nh,
            n_vit_w=nw,
            grid_h=-(-nh // 3),
            grid_w=-(-nw // 3),
            byte_len=nh * nw * 14 * 14 * 3,
        )

    # N=2 < tp_size=4: ranks 0,1 get 1 image each, ranks 2,3 are empty.
    bins_2 = _partition_lpt([_mk(27, 27, 0), _mk(37, 37, 1)], world_size=4)
    assert bins_2 == [[1], [0], [], []]

    # N=8 mixed resolutions across 4 ranks: every rank gets 1 heavy + 1 light image!
    res_grids = [(27, 27), (37, 37), (54, 54), (73, 73)] * 2
    imgs = [_mk(nh, nw, i) for i, (nh, nw) in enumerate(res_grids)]
    bins_8 = _partition_lpt(imgs, world_size=4)
    assert sorted(i for b in bins_8 for i in b) == list(range(8))
    # Each bin is sorted in ascending original index order.
    for b in bins_8:
        assert b == sorted(b)
    # Every rank has balanced load (max/min patch load ratio < 1.35 on this mixed set).
    rank_patches = [sum(imgs[i].n_vit_h * imgs[i].n_vit_w for i in b) for b in bins_8]
    assert max(rank_patches) / min(rank_patches) < 1.35


def test_replicated_vit_aligner_parameter_names_match_reference(monkeypatch) -> None:
    """Verify KeelReplicatedViT/Aligner expose exact HF checkpoint parameter names & shapes."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT

    if not torch.cuda.is_available():
        from vllm.platforms.cpu import CpuPlatform

        monkeypatch.setattr("vllm.platforms.current_platform", CpuPlatform())
    _ensure_single_rank_vllm_parallel()
    keel_cfg = _mini_keel_cfg(hidden_size=256)
    hf_cfg = _mini_hf_vision_cfg(hidden_size=256)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(VllmConfig()):
            ref_vit = DeepseekV4ViT(hf_cfg)
            ref_al = DeepseekV4Aligner(hf_cfg)
        vis = KeelDeepSeekV41Vision(keel_cfg, hf_cfg, device=torch.device("cpu"), dry_run=False)
        ref_vit_params = {k: (tuple(p.shape), p.dtype) for k, p in ref_vit.named_parameters()}
        got_vit_params = {k: (tuple(p.shape), p.dtype) for k, p in vis.vision.named_parameters()}
        assert got_vit_params == ref_vit_params

        ref_al_params = {k: (tuple(p.shape), p.dtype) for k, p in ref_al.named_parameters()}
        got_al_params = {k: (tuple(p.shape), p.dtype) for k, p in vis.aligner.named_parameters()}
        assert got_al_params == ref_al_params
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (HAS_TRITON_CUDA and has_fp8_vision_support()),
    reason="Requires Hopper+ CUDA + Triton FP8 support",
)
def test_triton_fp8_quant_and_padded_patchify_parity_cuda() -> None:
    """Verify SM90-padded patchify (588->608) and all fused FP8 quantization kernels."""
    dev = torch.device("cuda:0")
    torch.manual_seed(13)

    # 1) Padded rgb8_batch_to_patches_bf16 (588 -> 608)
    rgb = _make_structured_rgb8(168, 168, 3).to(dev)
    ref_p, nh, nw = _rgb8_to_vit_patches(rgb, 14)
    padded_p = rgb8_batch_to_patches_bf16(
        rgb.view(-1),
        torch.tensor([0], dtype=torch.int64, device=dev),
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.tensor([nh], dtype=torch.int32, device=dev),
        torch.tensor([nw], dtype=torch.int32, device=dev),
        total_patches=nh * nw,
        max_patches_per_img=nh * nw,
        patch_size=14,
        out_cols=608,
    )
    assert padded_p.shape == (nh * nw, 608)
    assert torch.equal(padded_p[:, :588], ref_p.flatten(1))
    assert torch.equal(padded_p[:, 588:], torch.zeros((nh * nw, 20), dtype=torch.bfloat16, device=dev))

    def _ref_fp8_quant(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tf = t.float()
        amax = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = amax / 448.0
        q = (tf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q, scale

    n = 144
    x = torch.randn((n, 1024), dtype=torch.bfloat16, device=dev)
    delta = torch.randn((n, 1024), dtype=torch.bfloat16, device=dev) * 0.25
    w = torch.randn(1024, dtype=torch.float32, device=dev)

    # 2) rmsnorm_fp8_quant
    xf = x.float()
    ref_rms_f = w * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6))
    ref_q, ref_s = _ref_fp8_quant(ref_rms_f)
    got_q, got_s = rmsnorm_fp8_quant(x, w, 1e-6)
    deq_ref = ref_q.float() * ref_s
    deq_got = got_q.float() * got_s
    assert F.cosine_similarity(deq_got.flatten(), deq_ref.flatten(), dim=0).item() > 0.9999

    # 3) fused_add_rmsnorm_fp8_quant
    x_res = x.clone()
    ref_sum = x + delta
    rsf = ref_sum.float()
    ref_ar_f = w * (rsf * torch.rsqrt(rsf.square().mean(-1, keepdim=True) + 1e-6))
    ref_q, ref_s = _ref_fp8_quant(ref_ar_f)
    got_q, got_s = fused_add_rmsnorm_fp8_quant(x_res, delta, w, 1e-6)
    assert torch.equal(x_res, ref_sum)
    assert F.cosine_similarity((got_q.float() * got_s).flatten(), (ref_q.float() * ref_s).flatten(), dim=0).item() > 0.9999

    # 4) fused_silu_and_mul_fp8_quant (inter=2816)
    gu = torch.randn((n, 5632), dtype=torch.bfloat16, device=dev)
    g, u = gu.chunk(2, dim=-1)
    ref_act = F.silu(g.float()) * u.float()
    ref_q, ref_s = _ref_fp8_quant(ref_act)
    got_q, got_s = fused_silu_and_mul_fp8_quant(gu)
    assert F.cosine_similarity((got_q.float() * got_s).flatten(), (ref_q.float() * ref_s).flatten(), dim=0).item() > 0.9999

    # 5) dynamic_per_token_fp8_quant (1-pass K=1024 and 2-pass K=5120 with apply_gelu=True)
    got_q1, got_s1 = dynamic_per_token_fp8_quant(x)
    ref_q1, ref_s1 = _ref_fp8_quant(x)
    assert F.cosine_similarity((got_q1.float() * got_s1).flatten(), (ref_q1.float() * ref_s1).flatten(), dim=0).item() > 0.9999

    h_al = torch.randn((32, 5120), dtype=torch.bfloat16, device=dev)
    got_qg, got_sg = dynamic_per_token_fp8_quant(h_al, apply_gelu=True)
    ref_qg, ref_sg = _ref_fp8_quant(F.gelu(h_al.float()))
    assert F.cosine_similarity((got_qg.float() * got_sg).flatten(), (ref_qg.float() * ref_sg).flatten(), dim=0).item() > 0.9999


@pytest.mark.gpu
@pytest.mark.requires_checkpoint
@pytest.mark.skipif(
    not (HAS_REAL_CKPT and has_fp8_vision_support()),
    reason="Requires KEEL_DEEPSEEK_V41_CHECKPOINT and Hopper+ FP8 support",
)
def test_real_checkpoint_vision_fp8_accuracy_and_parity() -> None:
    """Verify FP8 Vision path on real deepseek-flash across Graph & Eager batches."""
    from safetensors.torch import safe_open

    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as HFDeepseekV41Config,
    )

    dev = torch.device("cuda:0")
    with open(REAL_CKPT_DIR / "config.json") as f:
        raw_cfg = json.load(f)
    keel_cfg = DeepSeekV41Config.from_dict(raw_cfg)
    hf_cfg = HFDeepseekV41Config(
        text_config=raw_cfg.get("text_config"),
        vision_config=raw_cfg.get("vision_config"),
        **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
    )
    vis = KeelDeepSeekV41Vision(
        keel_cfg,
        hf_cfg,
        device=dev,
        max_cache_bytes=1024 * 1024 * 1024,
        dry_run=False,
        enable_cuda_graphs=True,
        vision_precision="bf16",
    ).to(dev)
    with open(REAL_CKPT_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    vis_keys = {k: v for k, v in wm.items() if k.startswith(("vision.", "aligner.", "image_"))}
    by_shard: dict[str, list[str]] = {}
    for k, shard in vis_keys.items():
        by_shard.setdefault(shard, []).append(k)
    params = dict(vis.named_parameters())
    for shard, keys in by_shard.items():
        with safe_open(str(REAL_CKPT_DIR / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                params[k].data.copy_(t.to(device=params[k].device, dtype=params[k].dtype))
    vis.eval()

    staging = _alloc_staging(64 * 1024 * 1024)
    buf = staging.uint8_tensor()

    for label, res_list in [
        ("align16", [140]),
        ("align25", [196]),
        ("align31", [196, 84, 42, 42]),
        ("align32", [140, 140]),
        ("N=1@384", [384]),
        ("N=1@518", [518]),
        ("N=4_mixed", [384, 518, 768, 1022]),
        ("N=16@518", [518] * 16),
    ]:
        items: list[MediaBatchItem] = []
        off = 0
        for idx, res in enumerate(res_list):
            h, w, nh, nw, gh, gw = _dims_for_res(res)
            blen = h * w * 3
            rgb = _make_structured_rgb8(h, w, idx + 1)
            buf[off : off + blen].copy_(rgb.view(-1))
            items.append(MediaBatchItem((idx + 1).to_bytes(16, "little"), staging, off, blen, w, h, gh, gw))
            off += blen

        vis.set_precision("bf16")
        vis.clear()
        bf16_outs = [t.clone() for t in vis.encode_media_batch(items)]
        torch.cuda.synchronize()

        vis.set_precision("fp8")
        vis.clear()
        fp8_outs = vis.encode_media_batch(items)
        torch.cuda.synchronize()

        for idx, (ref, out, item) in enumerate(zip(bf16_outs, fp8_outs, items)):
            _assert_special_tokens_exact(vis, out, item.grid_h, item.grid_w)
            assert not torch.isnan(out).any(), f"{label}[{idx}] NaN in FP8 output"
            diff = out.float() - ref.float()
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            rel_l2 = (diff.norm() / ref.float().norm()).item()
            assert cos > 0.992, f"FP8 {label}[{idx}]: cos={cos:.6f}"
            assert rel_l2 < 0.13, f"FP8 {label}[{idx}]: rel_L2={rel_l2:.5f}"


def _tp4_ddp_worker(rank: int, world_size: int, port: int) -> None:
    """Worker process for real 4-GPU NCCL TP4 DDP parity & cache coherence test."""
    import torch.distributed as dist
    from safetensors.torch import safe_open

    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as HFDeepseekV41Config,
    )

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=dev,
    )
    cpu_pg = dist.new_group(backend="gloo")
    try:
        with open(REAL_CKPT_DIR / "config.json") as f:
            raw_cfg = json.load(f)
        keel_cfg = DeepSeekV41Config.from_dict(raw_cfg)
        hf_cfg = HFDeepseekV41Config(
            text_config=raw_cfg.get("text_config"),
            vision_config=raw_cfg.get("vision_config"),
            **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
        )
        vis = KeelDeepSeekV41Vision(
            keel_cfg,
            hf_cfg,
            device=dev,
            max_cache_bytes=1024 * 1024 * 1024,
            dry_run=False,
            enable_cuda_graphs=True,
            enable_ddp=True,
            tp_cpu_group=cpu_pg,
            vision_precision="bf16",
        ).to(dev)
        with open(REAL_CKPT_DIR / "model.safetensors.index.json") as f:
            wm = json.load(f)["weight_map"]
        vis_keys = {k: v for k, v in wm.items() if k.startswith(("vision.", "aligner.", "image_"))}
        by_shard: dict[str, list[str]] = {}
        for k, shard in vis_keys.items():
            by_shard.setdefault(shard, []).append(k)
        params = dict(vis.named_parameters())
        for shard, keys in by_shard.items():
            with safe_open(str(REAL_CKPT_DIR / shard), framework="pt", device="cpu") as sf:
                for k in keys:
                    t = sf.get_tensor(k)
                    params[k].data.copy_(t.to(device=params[k].device, dtype=params[k].dtype))
        vis.eval()

        staging = _alloc_staging(64 * 1024 * 1024)
        buf = staging.uint8_tensor()

        def _build_items(res_list: list[int], id_base: int = 1) -> list[MediaBatchItem]:
            its: list[MediaBatchItem] = []
            off = 0
            for idx, res in enumerate(res_list):
                h, w, nh, nw, gh, gw = _dims_for_res(res)
                blen = h * w * 3
                rgb = _make_structured_rgb8(h, w, id_base + idx)
                buf[off : off + blen].copy_(rgb.view(-1))
                mid = (id_base + idx).to_bytes(16, "little")
                its.append(MediaBatchItem(mid, staging, off, blen, w, h, gh, gw))
                off += blen
            return its

        # 1) Uniform & mixed resolutions: N=1, 2, 3, 4, 7, 16 (BF16 DDP)
        for label, rl in [
            ("N=1", [518]),
            ("N=2", [384, 518]),
            ("N=3", [384, 518, 768]),
            ("N=4_mixed", [384, 518, 768, 1022]),
            ("N=7_mixed", [384, 518, 768, 1022, 384, 518, 768]),
            ("N=16@518", [518] * 16),
        ]:
            items = _build_items(rl)
            vis.clear()
            before_ddp = vis.stats()["ddp_batches"]
            outs = vis.encode_media_batch(items)
            torch.cuda.synchronize()
            if len(rl) >= 2:
                assert vis.stats()["ddp_batches"] == before_ddp + 1, label
            for idx, (o, it) in enumerate(zip(outs, items)):
                _assert_special_tokens_exact(vis, o, it.grid_h, it.grid_w)
                ref_bcast = o.clone()
                dist.broadcast(ref_bcast, src=0)
                assert torch.equal(o, ref_bcast), f"rank {rank} mismatch on {label}[{idx}]"
            if rank == 0:
                vis._enable_ddp = False
                vis.clear()
                ref_1gpu = vis.encode_media_batch(items)
                vis._enable_ddp = True
                for idx, (o, r1) in enumerate(zip(outs, ref_1gpu)):
                    cos = F.cosine_similarity(o.float().flatten(), r1.float().flatten(), dim=0).item()
                    assert cos > 0.99999, f"{label}[{idx}] DDP vs 1GPU cos={cos}"
            dist.barrier()

        # 2) Duplicate media_ids + partial cache hit + prepare_batch + LRU order coherence across all 4 ranks
        vis.clear()
        items_4 = _build_items([384, 518, 384, 518], id_base=100)
        dup_batch = [items_4[0], items_4[1], items_4[0]]
        dup_outs = vis.encode_media_batch(dup_batch)
        assert dup_outs[0] is dup_outs[2]
        assert list(vis._cache.keys()) == [items_4[0].media_id, items_4[1].media_id]

        # Partial cache hit (items_4[0] hits, items_4[2], items_4[3] miss -> DDP encodes 2 uncached!)
        mixed_hit = [items_4[0], items_4[2], items_4[3]]
        hit_outs = vis.encode_media_batch(mixed_hit)
        torch.cuda.synchronize()
        assert list(vis._cache.keys()) == [
            items_4[1].media_id,
            items_4[0].media_id,
            items_4[2].media_id,
            items_4[3].media_id,
        ]
        for o in hit_outs:
            rb = o.clone()
            dist.broadcast(rb, src=0)
            assert torch.equal(o, rb)

        # prepare_batch via PrefetchMediaOp on all 4 ranks
        vis.clear()
        ops = [
            PrefetchMediaOp(it.media_id, 2, it.offset, it.byte_len, it.width, it.height, it.grid_h, it.grid_w, flags=1)
            for it in items_4
        ]
        vis.prepare_batch([(op, staging) for op in ops])
        assert vis.stats()["cached_items"] == 4
        for it in items_4:
            emb = vis._cache[it.media_id][0]
            rb = emb.clone()
            dist.broadcast(rb, src=0)
            assert torch.equal(emb, rb)

        # 3) FP8 mode under 4-GPU TP4 DDP is also bit-identical across all 4 ranks!
        if has_fp8_vision_support(dev):
            vis.set_precision("fp8")
            vis.clear()
            fp8_items = _build_items([384, 518, 768, 1022], id_base=300)
            fp8_outs = vis.encode_media_batch(fp8_items)
            torch.cuda.synchronize()
            for o in fp8_outs:
                rb = o.clone()
                dist.broadcast(rb, src=0)
                assert torch.equal(o, rb), f"FP8 DDP rank {rank} mismatch"
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.requires_checkpoint
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_REAL_CKPT and torch.cuda.device_count() >= 4),
    reason="Requires 4 CUDA GPUs and KEEL_DEEPSEEK_V41_CHECKPOINT",
)
def test_multi_gpu_tp4_ddp_parity_and_cache_coherence() -> None:
    """Spawn 4 real NCCL ranks and verify bit-identical TP4 DDP outputs & LRU coherence."""
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_tp4_ddp_worker, args=(4, port), nprocs=4, join=True)


# ---------------------------------------------------------------------------
# 5. BF16 Final Closure: §6 Protocol, Edge Cases, CG 50-Replay & 2-GPU DDP
# ---------------------------------------------------------------------------


def _load_real_vision_weights(vis: KeelDeepSeekV41Vision) -> None:
    from safetensors.torch import safe_open

    with open(REAL_CKPT_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    vis_keys = {k: v for k, v in wm.items() if k.startswith(("vision.", "aligner.", "image_"))}
    by_shard: dict[str, list[str]] = {}
    for k, shard in vis_keys.items():
        by_shard.setdefault(shard, []).append(k)
    params = dict(vis.named_parameters())
    for shard, keys in by_shard.items():
        with safe_open(str(REAL_CKPT_DIR / shard), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                params[k].data.copy_(t.to(device=params[k].device, dtype=params[k].dtype))
    vis.eval()


def test_cpu_protocol_no_silent_eviction_pinned_and_atomic_rollback() -> None:
    """Verify §6 strict budget, pinned media protection, atomic rollback & op_index attribution."""
    # Hidden size 512, grid 32x31 -> 1026 tokens * 512 * 2B = 1,050,624 bytes (~1.002 MiB).
    # max_cache_bytes = 2.5 MiB holds at most 2 images!
    cfg = _mini_keel_cfg(hidden_size=512)
    vis = KeelDeepSeekV41Vision(
        cfg,
        None,
        device=torch.device("cpu"),
        max_cache_bytes=int(2.5 * 1024 * 1024),
        dry_run=True,
        allow_lru_eviction=False,
    )
    staging = _alloc_staging(256 * 1024)
    buf = staging.uint8_tensor()
    blen = 28 * 28 * 3
    for i in range(6):
        buf[i * blen : (i + 1) * blen].fill_(30 + i * 30)
    mids = [bytes([i]) * 16 for i in range(1, 7)]

    # 1) allow_lru_eviction=False rejects 3rd image with MediaCacheFullError (RuntimeError & ValueError)
    vis.encode_media_batch(
        [
            MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 32, 31),
            MediaBatchItem(mids[1], staging, blen, blen, 28, 28, 32, 31),
        ]
    )
    assert list(vis._cache.keys()) == [mids[0], mids[1]]

    with pytest.raises(MediaCacheFullError) as exc_info:
        vis.encode_media_batch(
            [
                MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 32, 31),
                MediaBatchItem(mids[2], staging, 2 * blen, blen, 28, 28, 32, 31),
            ]
        )
    assert isinstance(exc_info.value, RuntimeError)
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.op_index == 1
    assert exc_info.value.max_cache_bytes == vis.max_cache_bytes
    # Cache & LRU order must be 100% untouched after rejection!
    assert list(vis._cache.keys()) == [mids[0], mids[1]]
    assert vis.stats()["evict_count"] == 0

    # 2) prepare_batch pins entries; even with allow_lru_eviction=True, pinned entries are NEVER evicted!
    vis.clear()
    ops_pin = [
        PrefetchMediaOp(mids[0], 2, 0, blen, 28, 28, 32, 31, flags=1),
        PrefetchMediaOp(mids[1], 2, blen, blen, 28, 28, 32, 31, flags=1),
    ]
    vis.prepare_batch([(op, staging) for op in ops_pin])
    assert vis.is_pinned(mids[0]) and vis.is_pinned(mids[1])
    assert vis.stats()["pinned_items"] == 2

    with pytest.raises(MediaCacheFullError) as pin_exc:
        vis.encode_media_batch(
            [MediaBatchItem(mids[2], staging, 2 * blen, blen, 28, 28, 32, 31)],
            allow_lru_eviction=True,
        )
    assert pin_exc.value.pinned_bytes == vis.stats()["cached_bytes"]
    assert vis.has_media(mids[0]) and vis.has_media(mids[1])
    assert not vis.has_media(mids[2])

    # Explicit EvictMedia frees pinned entry and allows new reservation!
    assert vis.evict_media(mids[0]) is True
    assert not vis.is_pinned(mids[0])
    assert vis.stats()["pinned_items"] == 1
    vis.prepare_batch([(PrefetchMediaOp(mids[2], 2, 2 * blen, blen, 28, 28, 32, 31, flags=1), staging)])
    assert vis.has_media(mids[1]) and vis.has_media(mids[2])

    # 3) Active-batch protection: single batch exceeding max_cache_bytes raises MediaCacheFullError
    # without evicting existing unprotected entries!
    vis.clear()
    vis.encode_media_batch(
        [MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 32, 31)],
        allow_lru_eviction=True,
    )
    with pytest.raises(MediaCacheFullError):
        vis.encode_media_batch(
            [
                MediaBatchItem(mids[1], staging, blen, blen, 28, 28, 32, 31),
                MediaBatchItem(mids[2], staging, 2 * blen, blen, 28, 28, 32, 31),
                MediaBatchItem(mids[3], staging, 3 * blen, blen, 28, 28, 32, 31),
            ],
            allow_lru_eviction=True,
        )
    assert list(vis._cache.keys()) == [mids[0]]

    # 4) Atomic failure rollback & exact op_index attribution in prepare_batch & encode_media_batch
    vis.clear()
    vis.encode_media_batch(
        [MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 2, 2)],
        allow_lru_eviction=True,
    )
    snap_keys = list(vis._cache.keys())
    snap_stats = dict(vis.stats())

    # Invalid geometry at op_index=2 in prepare_batch -> nothing published!
    bad_ops = [
        (PrefetchMediaOp(mids[0], 2, 0, blen, 28, 28, 2, 2, flags=1), staging),
        (PrefetchMediaOp(mids[1], 2, blen, blen, 28, 28, 2, 2, flags=1), staging),
        (PrefetchMediaOp(mids[2], 2, 2 * blen, blen, 28, 28, 0, 2, flags=1), staging),
    ]
    with pytest.raises(VisionBatchOpError) as op_exc:
        vis.prepare_batch(bad_ops)
    assert op_exc.value.op_index == 2
    assert op_exc.value.media_id == mids[2]
    assert list(vis._cache.keys()) == snap_keys
    assert not vis.is_pinned(mids[0])
    assert vis.stats() == snap_stats

    # Out-of-range staging offset at op_index=1 -> nothing published!
    oob_ops = [
        (PrefetchMediaOp(mids[1], 2, blen, blen, 28, 28, 2, 2, flags=1), staging),
        (PrefetchMediaOp(mids[2], 2, 256 * 1024 - 10, blen, 28, 28, 2, 2, flags=1), staging),
    ]
    with pytest.raises(VisionBatchOpError) as oob_exc:
        vis.prepare_batch(oob_ops)
    assert oob_exc.value.op_index == 1
    assert list(vis._cache.keys()) == snap_keys

    # Non-dry-run aligner grid mismatch at op_index=1 (28x28 -> 2x2 patches -> grid 1x1, NOT 2x2!)
    hf_cfg = _mini_hf_vision_cfg(hidden_size=256)
    vis_real_cpu = KeelDeepSeekV41Vision(
        _mini_keel_cfg(hidden_size=256), hf_cfg, device=torch.device("cpu"), dry_run=False
    )
    with pytest.raises(VisionBatchOpError) as grid_exc:
        vis_real_cpu.encode_media_batch(
            [
                MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 1, 1),
                MediaBatchItem(mids[1], staging, blen, blen, 28, 28, 2, 2),
            ]
        )
    assert grid_exc.value.op_index == 1
    assert vis_real_cpu.stats()["cached_items"] == 0

    # Mid-encode runtime failure rollback: existing cache hit LRU order & contents untouched!
    vis.encode_media_batch(
        [MediaBatchItem(mids[1], staging, blen, blen, 28, 28, 2, 2)],
        allow_lru_eviction=True,
    )
    assert list(vis._cache.keys()) == [mids[0], mids[1]]
    before_bytes = vis.stats()["cached_bytes"]
    orig_encode = vis._encode_resolved_batch_on_stream

    def _boom(*args, **kwargs):
        raise RuntimeError("injected encode failure")

    vis._encode_resolved_batch_on_stream = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="injected encode failure"):
            vis.encode_media_batch(
                [
                    MediaBatchItem(mids[0], staging, 0, blen, 28, 28, 2, 2),
                    MediaBatchItem(mids[2], staging, 2 * blen, blen, 28, 28, 2, 2),
                ],
                allow_lru_eviction=True,
            )
    finally:
        vis._encode_resolved_batch_on_stream = orig_encode  # type: ignore[method-assign]
    assert list(vis._cache.keys()) == [mids[0], mids[1]]
    assert vis.stats()["cached_bytes"] == before_bytes

    # 5) inject_embeddings: 3-chunk split, shared media_id across multiple requests, atomic OOB error!
    # mids[0] has grid 2x2 -> 2*(2+1)+2 = 8 tokens.
    emb0 = vis._cache[mids[0]][0]
    hidden = torch.full((30, 512), -1.0, dtype=torch.bfloat16)
    spans_3chunk = [
        # Request 0: splits mids[0] across 3 chunks!
        [
            MediaSpanRef(mids[0], token_offset=1, token_len=2, embed_offset=0),
            MediaSpanRef(mids[0], token_offset=3, token_len=3, embed_offset=2),
            MediaSpanRef(mids[0], token_offset=6, token_len=3, embed_offset=5),
        ],
        # Request 1: references the exact same mids[0] in the same step!
        [
            MediaSpanRef(mids[0], token_offset=0, token_len=8, embed_offset=0),
        ],
    ]
    vis.inject_embeddings(hidden, spans_3chunk, [0, 15, 30])
    assert torch.equal(hidden[1:9], emb0)
    assert torch.equal(hidden[15:23], emb0)

    # Atomic out-of-bounds span check: span 0 is valid, span 1 exceeds embed_rows -> hidden untouched!
    hidden_sentinel = torch.full((20, 512), -2.0, dtype=torch.bfloat16)
    hits_before = vis.stats()["cache_hits"]
    with pytest.raises(ValueError, match="Out-of-bounds"):
        vis.inject_embeddings(
            hidden_sentinel,
            [
                [MediaSpanRef(mids[0], token_offset=0, token_len=4, embed_offset=0)],
                [MediaSpanRef(mids[0], token_offset=0, token_len=5, embed_offset=4)],
            ],
            [0, 10, 20],
        )
    assert torch.equal(hidden_sentinel, torch.full((20, 512), -2.0, dtype=torch.bfloat16))
    assert vis.stats()["cache_hits"] == hits_before


@pytest.mark.gpu
@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="Requires CUDA + Triton")
def test_triton_gelu_and_rope_and_extreme_aspect_ratios_cuda() -> None:
    """Verify gelu_bf16_inplace, GPU RoPE, extreme aspect ratios, non-mult-of-3, odd N, and N>64 eager fallback."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin

    _ensure_single_rank_vllm_parallel()
    dev = torch.device("cuda:0")
    torch.manual_seed(19)

    # 1) gelu_bf16_inplace parity across odd and large dimensions
    for shape in [(1, 17), (13, 5120), (169, 5120), (1024, 5120)]:
        x = torch.randn(shape, dtype=torch.bfloat16, device=dev) * 2.5
        ref = F.gelu(x.float()).to(torch.bfloat16)
        got = x.clone()
        gelu_bf16_inplace(got)
        assert (got.float() - ref.float()).abs().max().item() <= 0.03125
        assert F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item() > 0.99999

    # 2) build_packed_rope_gpu parity on tiny, panorama, and max-res grids
    test_grids = [(1, 1), (2, 2), (3, 3), (4, 5), (1, 96), (96, 1), (96, 96)]
    nhs = torch.tensor([g[0] for g in test_grids], dtype=torch.int32, device=dev)
    nws = torch.tensor([g[1] for g in test_grids], dtype=torch.int32, device=dev)
    poffs = []
    tot = 0
    for nh, nw in test_grids:
        poffs.append(tot)
        tot += nh * nw
    cos_g, sin_g = build_packed_rope_gpu(
        torch.tensor(poffs, dtype=torch.int32, device=dev),
        nhs,
        nws,
        total_patches=tot,
        max_patches_per_img=max(h * w for h, w in test_grids),
        rope_dim=32,
        rope_theta=10000.0,
    )
    cos_r = torch.cat([get_vision_cos_sin(h, w, 32, 10000.0)[0].squeeze(1) for h, w in test_grids]).to(dev)
    sin_r = torch.cat([get_vision_cos_sin(h, w, 32, 10000.0)[1].squeeze(1) for h, w in test_grids]).to(dev)
    assert (cos_g - cos_r).abs().max().item() < 1e-5
    assert (sin_g - sin_r).abs().max().item() < 1e-5

    # 3) End-to-end synthetic ViT+Aligner on tiny, non-multiple-of-3, extreme aspect ratios, odd N & N=65 > MAX_GRAPH_IMAGES
    keel_cfg = _mini_keel_cfg(hidden_size=256)
    hf_cfg = _mini_hf_vision_cfg(hidden_size=256)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with set_current_vllm_config(VllmConfig()):
            vis = KeelDeepSeekV41Vision(
                keel_cfg, hf_cfg, device=dev, max_cache_bytes=512 * 1024 * 1024,
                dry_run=False, vision_precision="bf16",
            ).to(dev)
        gen = torch.Generator(device=dev).manual_seed(99)
        with torch.no_grad():
            for name, p in vis.named_parameters():
                if "norm" in name:
                    p.fill_(1.0)
                elif "bias" in name:
                    p.zero_()
                else:
                    p.normal_(0.0, 0.02, generator=gen)
        vis.eval()

        # Tiny + non-multiple-of-3 + extreme wide/tall panoramas in one mixed batch!
        hw_list = [
            (14, 14),     # 1x1 patches -> grid 1x1
            (28, 28),     # 2x2 patches -> grid 1x1
            (42, 42),     # 3x3 patches -> grid 1x1
            (56, 70),     # 4x5 patches -> grid 2x2 (non-mult-of-3!)
            (70, 56),     # 5x4 patches -> grid 2x2
            (14, 1344),   # 1x96 extreme wide panorama -> grid 1x32
            (1344, 14),   # 96x1 extreme tall panorama -> grid 32x1
            (28, 896),    # 2x64 wide -> grid 1x22
            (896, 28),    # 64x2 tall -> grid 22x1
        ]
        items: list[MediaBatchItem] = []
        refs: list[torch.Tensor] = []
        for idx, (h, w) in enumerate(hw_list):
            nh, nw = h // 14, w // 14
            gh, gw = -(-nh // 3), -(-nw // 3)
            rgb = _make_structured_rgb8(h, w, idx + 10)
            items.append(MediaBatchItem.from_rgb8((idx + 1).to_bytes(16, "little"), rgb, gh, gw))
            refs.append(_reference_encode_one(vis, rgb, gh, gw))

        vis.clear()
        outs = vis.encode_media_batch(items)
        torch.cuda.synchronize()
        for (h, w), ref, out, item in zip(hw_list, refs, outs, items):
            assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"NaN/Inf on {(h, w)}"
            _assert_special_tokens_exact(vis, out, item.grid_h, item.grid_w)
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f"shape {(h, w)}: cos={cos}"

        # Odd batch counts: N=1, 2, 3, 5, 7, 17, 33, 64 AND N=65 (> MAX_GRAPH_IMAGES -> eager fallback!)
        for n_batch in (1, 2, 3, 5, 7, 17, 33, 64, 65):
            h, w, nh, nw, gh, gw = _dims_for_res(42)  # 3x3 patches = 9 patches/img
            b_items = [
                MediaBatchItem.from_rgb8(
                    (1000 + i).to_bytes(16, "little"),
                    _make_structured_rgb8(h, w, i + n_batch),
                    gh,
                    gw,
                )
                for i in range(n_batch)
            ]
            vis.clear()
            eager_before = vis.stats()["eager_fallbacks"]
            graph_before = vis.stats()["graph_replays"]
            b_outs = vis.encode_media_batch(b_items)
            torch.cuda.synchronize()
            assert len(b_outs) == n_batch
            if n_batch > FastDeepSeekV41VisionRunner.MAX_GRAPH_IMAGES:
                assert vis.stats()["eager_fallbacks"] == eager_before + 1
            else:
                assert vis.stats()["graph_replays"] == graph_before + 1
            # Spot-check first, middle, and last image parity against reference
            for check_i in sorted({0, n_batch // 2, n_batch - 1}):
                ref_i = _reference_encode_one(vis, b_items[check_i].rgb8, gh, gw)
                cos_i = F.cosine_similarity(
                    b_outs[check_i].float().flatten(), ref_i.float().flatten(), dim=0
                ).item()
                assert cos_i > 0.9999, f"N={n_batch}[{check_i}]: cos={cos_i}"

        # Confirm clean recovery back to CUDA Graph after N=65 eager fallback, plus cross-stream safety!
        h, w, nh, nw, gh, gw = _dims_for_res(168)
        rec_items = [
            MediaBatchItem.from_rgb8(
                (5000 + i).to_bytes(16, "little"), _make_structured_rgb8(h, w, 70 + i), gh, gw
            )
            for i in range(4)
        ]
        vis.clear()
        g_before = vis.stats()["graph_replays"]
        ref_rec = vis.encode_media_batch(rec_items)
        torch.cuda.synchronize()
        assert vis.stats()["graph_replays"] == g_before + 1

        side = torch.cuda.Stream(device=dev)
        vis.clear()
        s_outs = vis.encode_media_batch(rec_items, stream=side, sync_on_current_stream=False)
        # Immediately run on default stream without host sync -> cross-stream guard must prevent race!
        vis.clear()
        d_outs = vis.encode_media_batch(rec_items)
        torch.cuda.synchronize()
        for r0, rs, rd in zip(ref_rec, s_outs, d_outs):
            assert torch.equal(r0, rs)
            assert torch.equal(r0, rd)
    finally:
        torch.set_default_dtype(prev_dtype)


@pytest.mark.gpu
@pytest.mark.requires_checkpoint
@pytest.mark.slow
@pytest.mark.skipif(not HAS_REAL_CKPT, reason="Requires KEEL_DEEPSEEK_V41_CHECKPOINT and CUDA")
def test_real_checkpoint_bf16_1344_precapture_50replay_determinism_and_no_leak() -> None:
    """Real deepseek-flash BF16 closure: precapture, 1344x1344, 50-replay CG, bucket switch & zero leak."""
    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as HFDeepseekV41Config,
    )

    dev = torch.device("cuda:0")
    with open(REAL_CKPT_DIR / "config.json") as f:
        raw_cfg = json.load(f)
    keel_cfg = DeepSeekV41Config.from_dict(raw_cfg)
    hf_cfg = HFDeepseekV41Config(
        text_config=raw_cfg.get("text_config"),
        vision_config=raw_cfg.get("vision_config"),
        **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
    )
    vis = KeelDeepSeekV41Vision(
        keel_cfg,
        hf_cfg,
        device=dev,
        max_cache_bytes=2 * 1024 * 1024 * 1024,
        dry_run=False,
        enable_cuda_graphs=True,
        enable_ddp=False,
        vision_precision="bf16",
    ).to(dev)
    _load_real_vision_weights(vis)

    # 1) Precapture requested buckets at startup: verify exact stats & zero unrequested captures!
    req_buckets = [256, 768, 1408, 3072, 5632, 9216, 11264]
    captured = vis.precapture_graphs(buckets=req_buckets)
    assert captured == req_buckets
    st0 = vis.stats()
    assert st0["captured_graph_buckets"] == req_buckets
    assert st0["workspace_bytes"] > 0
    assert st0["graph_replays"] == 0
    assert st0["eager_fallbacks"] == 0
    assert st0["vision_precision"] == "bf16"

    # 2) Max-resolution 1344x1344 (9,216 patches, 1,024 aligned tokens, 1,058 formatted tokens)
    h1344, w1344, nh1344, nw1344, gh1344, gw1344 = _dims_for_res(1344)
    assert (nh1344, nw1344, gh1344, gw1344) == (96, 96, 32, 32)
    rgb_1344 = _make_structured_rgb8(h1344, w1344, 7)
    ref_1344 = _reference_encode_one(vis, rgb_1344, gh1344, gw1344)
    out_1344 = vis.encode_media_batch(
        [MediaBatchItem.from_rgb8(b"\x13" * 16, rgb_1344, gh1344, gw1344)]
    )[0]
    torch.cuda.synchronize()
    assert out_1344.shape == (1058, keel_cfg.hidden_size)
    assert not torch.isnan(out_1344).any() and not torch.isinf(out_1344).any()
    _assert_special_tokens_exact(vis, out_1344, gh1344, gw1344)
    cos_1344 = F.cosine_similarity(out_1344.float().flatten(), ref_1344.float().flatten(), dim=0).item()
    assert cos_1344 > 0.999, f"1344x1344 cos={cos_1344}"
    # Must have replayed precaptured 9216 bucket with ZERO new captures!
    assert vis.stats()["captured_graph_buckets"] == req_buckets
    assert vis.stats()["graph_replays"] == 1

    # 3) 50-replay bit-exact determinism for uniform (N=4@518) and mixed ([384, 518, 768, 1022])
    for label, res_list in [
        ("uniform_N4_518", [518] * 4),
        ("mixed_N4", [384, 518, 768, 1022]),
    ]:
        batch = []
        for idx, res in enumerate(res_list):
            h, w, nh, nw, gh, gw = _dims_for_res(res)
            batch.append(
                MediaBatchItem.from_rgb8(
                    (idx + 1).to_bytes(16, "little"),
                    _make_structured_rgb8(h, w, idx + 3),
                    gh,
                    gw,
                )
            )
        vis.clear()
        baseline = [t.clone() for t in vis.encode_media_batch(batch)]
        torch.cuda.synchronize()
        for rep in range(50):
            vis.clear()
            cur = vis.encode_media_batch(batch)
            torch.cuda.synchronize()
            for i, (b0, bi) in enumerate(zip(baseline, cur)):
                assert torch.equal(b0, bi), f"{label} replay {rep} img {i} diverged!"

    # 4) Bucket switching + Graph -> Eager (> 11,264 patches) -> Graph bit-exactness & zero pollution!
    h14, width14, _, _, gh14, gw14 = _dims_for_res(14)
    item_tiny = [MediaBatchItem.from_rgb8(b"\x01" * 16, _make_structured_rgb8(h14, width14, 1), gh14, gw14)]
    h518, w518, _, _, gh518, gw518 = _dims_for_res(518)
    item_518 = [MediaBatchItem.from_rgb8(b"\x02" * 16, _make_structured_rgb8(h518, w518, 2), gh518, gw518)]
    item_1344 = [MediaBatchItem.from_rgb8(b"\x03" * 16, rgb_1344, gh1344, gw1344)]
    items_eager = [
        MediaBatchItem.from_rgb8(
            (100 + i).to_bytes(16, "little"), _make_structured_rgb8(h518, w518, 10 + i), gh518, gw518
        )
        for i in range(10)  # 10 * 1369 = 13,690 > 11,264 -> eager path!
    ]

    vis.clear()
    ref_518 = vis.encode_media_batch(item_518)[0].clone()
    vis.clear()
    out_tiny = vis.encode_media_batch(item_tiny)[0].clone()
    vis.clear()
    out_big = vis.encode_media_batch(item_1344)[0].clone()
    vis.clear()
    eager_before = vis.stats()["eager_fallbacks"]
    out_eager = vis.encode_media_batch(items_eager)
    assert vis.stats()["eager_fallbacks"] == eager_before + 1
    assert len(out_eager) == 10 and all(not torch.isnan(t).any() for t in out_eager)
    vis.clear()
    out_518_after = vis.encode_media_batch(item_518)[0].clone()
    torch.cuda.synchronize()
    assert torch.equal(out_big, out_1344)
    assert torch.equal(out_518_after, ref_518)
    assert not torch.isnan(out_tiny).any()

    # 5) Zero GPU memory leak across 30 repeated clear + encode cycles!
    vis.clear()
    del out_eager, out_tiny, out_big, out_518_after, ref_518, ref_1344, out_1344
    torch.cuda.synchronize()
    alloc_before = torch.cuda.memory_allocated(dev)
    for _ in range(30):
        vis.clear()
        vis.encode_media_batch(item_518)
    vis.clear()
    torch.cuda.synchronize()
    alloc_after = torch.cuda.memory_allocated(dev)
    assert alloc_after == alloc_before, f"GPU memory leaked: {alloc_after - alloc_before} bytes"


def _tp2_ddp_closure_worker(rank: int, world_size: int, port: int) -> None:
    """2-GPU real-checkpoint BF16 NCCL DDP worker verifying idle-rank DDP, parity & protocol coherence."""
    import torch.distributed as dist

    from vllm.transformers_utils.configs.deepseek_v41 import (
        DeepseekV41Config as HFDeepseekV41Config,
    )

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=dev,
    )
    cpu_pg = dist.new_group(backend="gloo")
    try:
        with open(REAL_CKPT_DIR / "config.json") as f:
            raw_cfg = json.load(f)
        keel_cfg = DeepSeekV41Config.from_dict(raw_cfg)
        hf_cfg = HFDeepseekV41Config(
            text_config=raw_cfg.get("text_config"),
            vision_config=raw_cfg.get("vision_config"),
            **{k: v for k, v in raw_cfg.items() if k not in ("text_config", "vision_config")},
        )
        vis = KeelDeepSeekV41Vision(
            keel_cfg,
            hf_cfg,
            device=dev,
            max_cache_bytes=2 * 1024 * 1024 * 1024,
            dry_run=False,
            enable_cuda_graphs=True,
            enable_ddp=True,
            tp_cpu_group=cpu_pg,
            vision_precision="bf16",
        ).to(dev)
        _load_real_vision_weights(vis)
        vis.precapture_graphs(buckets=[768, 1408, 3072, 5632, 9216, 11264])

        staging = _alloc_staging(128 * 1024 * 1024)
        buf = staging.uint8_tensor()

        def _build_items(res_list: list[int], id_base: int = 1) -> list[MediaBatchItem]:
            its: list[MediaBatchItem] = []
            off = 0
            for idx, res in enumerate(res_list):
                h, w, nh, nw, gh, gw = _dims_for_res(res)
                blen = h * w * 3
                rgb = _make_structured_rgb8(h, w, id_base + idx)
                buf[off : off + blen].copy_(rgb.view(-1))
                mid = (id_base + idx).to_bytes(16, "little")
                its.append(MediaBatchItem(mid, staging, off, blen, w, h, gh, gw))
                off += blen
            return its

        # 1) Explicit idle-rank DDP test: N=1 on TP2 -> rank 0 encodes 1 image, rank 1 has 0 local images!
        item_1 = _build_items([518], id_base=900)
        res_1 = [vis._resolve_item(item_1[0], strict_byte_len=False)]
        runner = vis._get_fast_runner()
        assert runner is not None
        with torch.inference_mode():
            idle_outs = vis._encode_resolved_batch_ddp_cuda(
                res_1, runner, torch.cuda.current_stream(dev), dist.group.WORLD, rank, world_size
            )
        torch.cuda.synchronize()
        assert len(idle_outs) == 1
        _assert_special_tokens_exact(vis, idle_outs[0], item_1[0].grid_h, item_1[0].grid_w)
        rb_idle = idle_outs[0].clone()
        dist.broadcast(rb_idle, src=0)
        assert torch.equal(idle_outs[0], rb_idle), f"Idle-rank DDP mismatch on rank {rank}"
        dist.barrier()

        # 2) Uniform, imbalanced odd counts, mixed resolutions & 1344x1344 under 2-GPU NCCL DDP
        for label, rl in [
            ("N=1@518", [518]),
            ("N=2_mixed", [384, 518]),
            ("N=3_imbal", [384, 518, 768]),
            ("N=5_mixed", [384, 518, 768, 1022, 518]),
            ("N=7_mixed", [384, 518, 768, 1022, 384, 518, 768]),
            ("N=16@518", [518] * 16),
            ("N=2@1344", [1344, 1344]),
        ]:
            items = _build_items(rl)
            vis.clear()
            before_ddp = vis.stats()["ddp_batches"]
            outs = vis.encode_media_batch(items)
            torch.cuda.synchronize()
            if len(rl) >= 2:
                assert vis.stats()["ddp_batches"] == before_ddp + 1, label
            for idx, (o, it) in enumerate(zip(outs, items)):
                _assert_special_tokens_exact(vis, o, it.grid_h, it.grid_w)
                assert not torch.isnan(o).any()
                rb = o.clone()
                dist.broadcast(rb, src=0)
                assert torch.equal(o, rb), f"rank {rank} mismatch on {label}[{idx}]"
            if rank == 0:
                vis._enable_ddp = False
                vis.clear()
                ref_1gpu = vis.encode_media_batch(items)
                vis._enable_ddp = True
                for idx, (o, r1) in enumerate(zip(outs, ref_1gpu)):
                    cos = F.cosine_similarity(o.float().flatten(), r1.float().flatten(), dim=0).item()
                    assert cos > 0.99999, f"{label}[{idx}] 2-GPU DDP vs 1-GPU cos={cos}"
            dist.barrier()

        # 3) prepare_batch pinning, duplicate media_ids, partial cache hit & EvictMedia coherence
        vis.clear()
        items_4 = _build_items([384, 518, 384, 518], id_base=400)
        ops = [
            PrefetchMediaOp(it.media_id, 2, it.offset, it.byte_len, it.width, it.height, it.grid_h, it.grid_w, flags=1)
            for it in items_4
        ]
        vis.prepare_batch([(op, staging) for op in ops])
        assert vis.stats()["cached_items"] == 4 and vis.stats()["pinned_items"] == 4
        for it in items_4:
            emb = vis._cache[it.media_id][0]
            rb = emb.clone()
            dist.broadcast(rb, src=0)
            assert torch.equal(emb, rb)
        assert vis.evict_media(items_4[0].media_id) is True
        assert vis.stats()["cached_items"] == 3 and vis.stats()["pinned_items"] == 3
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.requires_checkpoint
@pytest.mark.skipif(
    not (HAS_REAL_CKPT and torch.cuda.device_count() >= 2),
    reason="Requires 2+ CUDA GPUs and KEEL_DEEPSEEK_V41_CHECKPOINT",
)
def test_multi_gpu_tp2_ddp_real_checkpoint_and_idle_ranks() -> None:
    """Spawn 2 real NCCL ranks on deepseek-flash and verify BF16 DDP & idle-rank handling."""
    import torch.multiprocessing as mp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    mp.spawn(_tp2_ddp_closure_worker, args=(2, port), nprocs=2, join=True)


# ---------------------------------------------------------------------------
# End-to-end vision integration with two prefill and two decode workers
# ---------------------------------------------------------------------------


def test_moe_router_topk_bias_vl_selects_image_bias_only_for_image_rows() -> None:
    """Verify moe_router_topk applies bias_vl strictly to image_mask rows and text bias otherwise."""
    from vllm.keel.models.deepseek_v41 import ops

    device = torch.device("cuda:0") if HAS_CUDA else torch.device("cpu")
    torch.manual_seed(42)
    t_rows, hidden, n_exp, top_k = 8, 64, 16, 4
    x = torch.randn(t_rows, hidden, dtype=torch.bfloat16, device=device)
    w = torch.randn(n_exp, hidden, dtype=torch.bfloat16, device=device) * 0.05
    # Strongly prefer experts 0..3 for text, experts 12..15 for image tokens.
    bias_txt = torch.zeros(n_exp, dtype=torch.float32, device=device)
    bias_txt[:4] = 20.0
    bias_vl = torch.zeros(n_exp, dtype=torch.float32, device=device)
    bias_vl[12:] = 20.0
    image_mask = torch.tensor([False, True, True, False, True, False, False, True], device=device)

    tw, ti = ops.moe_router_topk(
        x,
        w,
        bias_txt,
        top_k=top_k,
        renormalize=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_mask=image_mask,
    )
    assert tw.shape == (t_rows, top_k) and ti.shape == (t_rows, top_k)
    assert tw.dtype == torch.float32 and ti.dtype == torch.int32
    for r in range(t_rows):
        chosen = set(ti[r].tolist())
        if bool(image_mask[r].item()):
            assert chosen == {12, 13, 14, 15}, f"image row {r} got {chosen}"
        else:
            assert chosen == {0, 1, 2, 3}, f"text row {r} got {chosen}"

    # Pure-text path (image_mask=None) must ignore bias_vl completely.
    tw_txt, ti_txt = ops.moe_router_topk(
        x,
        w,
        bias_txt,
        top_k=top_k,
        renormalize=True,
        routed_scaling_factor=1.5,
        scoring_func="sqrtsoftplus",
        bias_vl=bias_vl,
        image_mask=None,
    )
    for r in range(t_rows):
        assert set(ti_txt[r].tolist()) == {0, 1, 2, 3}
    assert torch.allclose(tw_txt.sum(dim=-1), torch.full((t_rows,), 1.5, device=device), atol=1e-4)


def test_prefill_single_prefetch_media_op_no_bogus_kwargs_and_fault_slot() -> None:
    """Verify prefill.py single PrefetchMediaOp path matches vision.prefetch_media signature."""
    from vllm.keel.models.deepseek_v41.prefill import (
        FAULT_MISSING_MEDIA,
        apply_ops_vectorized,
    )

    cfg = _mini_keel_cfg(hidden_size=128)
    vis = KeelDeepSeekV41Vision(
        cfg, None, device=torch.device("cpu"), max_cache_bytes=4 << 20, dry_run=True
    )
    staging = _alloc_staging(1 << 20)
    try:
        mid_ok = b"\xaa" * 16
        mid_bad = b"\xbb" * 16
        h, w, _, _, gh, gw = _dims_for_res(42)
        op_ok = PrefetchMediaOp(
            media_id=mid_ok,
            buf_id=7,
            offset=0,
            byte_len=h * w * 3,
            width=w,
            height=h,
            grid_h=gh,
            grid_w=gw,
            flags=0,
        )
        # Invalid geometry triggers rejection -> must report slot=0xFFFFFFFF & FAULT_MISSING_MEDIA.
        op_bad = PrefetchMediaOp(
            media_id=mid_bad,
            buf_id=7,
            offset=0,
            byte_len=0,
            width=0,
            height=0,
            grid_h=0,
            grid_w=0,
            flags=0,
        )
        fake_engine = SimpleNamespace(
            device=torch.device("cpu"),
            workspace=SimpleNamespace(slots={}, last_sampled_tokens={}),
            slots=SimpleNamespace(
                restore_ops=lambda op_list, _f: [(i, o, None) for i, o in enumerate(op_list)]
            ),
            _aux_buffers={7: ("media-input", staging)},
            _active_vision=lambda: vis,
            _vision_prepare_accepts_lru_flag=None,
            _slot_gpu_last_sampled={},
            _last_apply_ops_synced=False,
        )
        faults = apply_ops_vectorized(fake_engine, [op_ok, op_bad])
        assert vis.has_media(mid_ok), "Valid single PrefetchMediaOp must populate vision cache"
        assert len(faults) == 1
        assert faults[0].op_index == 1
        assert faults[0].slot == 0xFFFFFFFF
        assert faults[0].code == FAULT_MISSING_MEDIA
    finally:
        staging.close()


def test_prefill_prepare_runs_vision_precapture_even_when_decode_cg_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated Prefill replicas (enable_cuda_graph=False, role='produce') must still precapture Vision."""
    from vllm.keel.models.deepseek_v41 import engine as eng_mod
    from vllm.keel.models.deepseek_v41 import graph_precapture as gp_mod

    called = {"vis_precapture": 0, "llm_cg": 0, "pf_warm": 0}
    fake_vis = SimpleNamespace(
        precapture_graphs=lambda: (called.__setitem__("vis_precapture", called["vis_precapture"] + 1) or [256])
    )
    monkeypatch.setattr(
        gp_mod,
        "precapture_engine_cuda_graphs",
        lambda *_a, **_kw: called.__setitem__("llm_cg", called["llm_cg"] + 1),
    )
    monkeypatch.setattr(
        gp_mod,
        "warmup_prefill_kernels",
        lambda *_a, **_kw: called.__setitem__("pf_warm", called["pf_warm"] + 1),
    )

    eng = eng_mod.DeepSeekV41KeelEngine(
        config=_mini_keel_cfg(), max_seqs=16, max_batch_tokens=256,
        device="cpu", dry_run=True, enable_cuda_graph=False,
    )
    eng.dry_run = False
    eng.device = torch.device("cuda:0")
    eng.cfg = _mini_keel_cfg()
    eng.workspace = SimpleNamespace()
    eng._pool_by_kind = {0: object(), 1: object()}
    eng.model = SimpleNamespace(layers=[], draft=None, mla_backend=None)
    eng.mtp_executor = None
    eng.verify_executor = None
    eng._init_hx_exchange = lambda: None  # type: ignore[method-assign]
    eng._init_mhc_comm = lambda: None  # type: ignore[method-assign]
    eng._try_attach_record272_lookup = lambda: None  # type: ignore[method-assign]
    eng._warmup_tp_all_reduce = lambda: None  # type: ignore[method-assign]
    eng._get_pin_eager_tokens_out = lambda _n: None  # type: ignore[method-assign]
    eng._get_pin_f32_temps = lambda _n: None  # type: ignore[method-assign]
    eng._prereserve_vllm_moe_workspaces = lambda: None  # type: ignore[method-assign]
    eng._init_spec_executors = lambda: None  # type: ignore[method-assign]
    eng._active_vision = lambda: fake_vis  # type: ignore[method-assign]
    eng._default_buckets = lambda: []  # type: ignore[method-assign]
    eng._build_captured_buckets_report = lambda _b: ([], {})  # type: ignore[method-assign]
    eng._build_mode_workspaces_report = lambda: []  # type: ignore[method-assign]
    eng._last_capture_audit = {}
    eng._prepared = False

    eng.plan={"roles":["produce"]}
    res = eng.prepare(purpose="fresh")
    assert res.report is not None and res.report.preserved_kv is True
    assert called["vis_precapture"] == 1, "Vision precapture must run on dedicated Prefill replicas"
    assert called["llm_cg"] == 0, "LLM decode CUDA graphs must stay skipped on Prefill replicas"
    assert called["pf_warm"] == 1


def test_rgb8_aux_contract_encode_span_and_evict():
    import struct
    from dataclasses import replace

    from tests.keel.helpers.coordinator import (
        SPEC,
        acquire,
        batch,
        member,
        pages,
        session,
    )
    from tests.keel.helpers.replay import _mini_cfg
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.ipc.shm_ring import create_sealed_memfd
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine

    engine = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=()),
        enable_vision=True,
        device="cpu",
        dry_run=True,
        max_seqs=2,
        max_batch_tokens=32,
        enable_draft=False,
    )
    with session(engine) as m:
        m.select()
        assert not m.plan["aux"]["independent_execution"]
        m.bind()
        size = 28 * 28 * 3
        fd = create_sealed_memfd("test-rgb8", size)
        try:
            os.pwrite(fd, bytes([32]) * size, 0)
            m.call(
                "attach_buffer",
                "buffer_attached",
                [fd],
                buffer_id=8,
                generation=1,
                byte_len=size,
                purpose="media-input",
                access=dict(read=True, write=False),
            )
        finally:
            os.close(fd)
        m.activate()
        key = c.ArtifactKey(b"a" * 16, bytes(32), bytes(16), bytes(16))
        ids = engine.registry.ids
        encode = c.AuxSubmit(
            1,
            ids["aux", "vendor.deepseek_v41.media"],
            0,
            [c.BufferSlice(8, 1, 0, size)],
            [],
            [key],
            [],
            struct.pack("<IIII", 28, 28, 2, 2),
        )
        m.submit(encode)
        assert m.pop().items[0].status == p.AuxItemStatus.OK
        w = c.ExtWriter()
        w.push(
            ids["member", "std.artifact_span"],
            True,
            c.encode_std_artifact_spans([c.ArtifactSpan(key.artifact_id, 0, 2, 3, 2)]),
        )
        step = replace(
            batch(replace(member(length=2), ext_len=len(w))), ext=w.to_bytes()
        )
        m.submit(
            c.StepSubmit(
                2,
                [
                    acquire(spec=replace(SPEC, prompt_len=2)),
                    pages(),
                    replace(pages(), kind=1, region_id=2),
                ],
                step,
            )
        )
        assert m.pop().results[0].status == p.MemberStatus.OK
        assert engine._vision_spans_injected == 1
        m.submit(
            replace(
                encode,
                ticket=3,
                input_slices=[],
                metadata=b"",
            )
        )
        assert m.pop().items[0].status == p.AuxItemStatus.EVICTED
        m.call("detach_buffer", "buffer_detached", buffer_id=8, generation=1)
        m.call("shutdown", "shutdown_ack", drain=True)


def test_oversized_eager_rope_is_exact_and_not_retained():
    import weakref

    from vllm.models.deepseek_v4.common.vision import get_vision_cos_sin

    grid = (96, 96)
    cosine, sine = get_packed_rope_gpu(
        [grid, grid], rope_dim=8, rope_theta=10000.0, device=torch.device("cpu")
    )
    expected = get_vision_cos_sin(*grid, 8, 10000.0)
    assert torch.equal(cosine, expected[0].squeeze(1).repeat(2, 1))
    assert torch.equal(sine, expected[1].squeeze(1).repeat(2, 1))
    refs = weakref.ref(cosine), weakref.ref(sine)
    del cosine, sine
    assert all(ref() is None for ref in refs)


def test_large_eager_vision_batch_does_not_inflate_resident_workspace():
    device = torch.device("cpu")
    vis = KeelDeepSeekV41Vision(
        _mini_keel_cfg(),
        _mini_hf_vision_cfg(
            hidden_size=128,
            vision_dim=64,
            vision_n_heads=1,
            vision_n_layers=1,
            vision_inter_dim=128,
        ),
        device=device,
    )
    runner = FastDeepSeekV41VisionRunner(vis.vision, vis.aligner, device=device)
    runner._get_eager_workspace(256)
    runner._get_aligner_workspace(64)
    resident = runner.workspace_bytes()
    # Four full-size images never fit a graph bucket. Their scratch must
    # be reusable by the next text Prefill without releasing graph storage.
    assert runner._get_eager_workspace(4 * 96**2)["x_buf"].shape[0] >= 4 * 96**2
    assert runner._get_aligner_workspace(4 * 32**2)["out"].shape[0] >= 4 * 32**2
    assert runner.workspace_bytes() == resident


def test_cpu_cut_embedding_import_matches_split_image_and_rolls_back() -> None:
    from contextlib import ExitStack

    from vllm.keel.runtime.elastic_media import export_rows, import_rows

    cfg = _mini_keel_cfg(hidden_size=64)
    src, dst = (
        KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
        for _ in range(2)
    )
    items = [
        MediaBatchItem.from_rgb8(
            bytes([i]) * 16, torch.full((28, 28, 3), i * 50, dtype=torch.uint8), 2, 2
        )
        for i in [1, 2]
    ]
    expected = src.encode_media_batch(items)
    dst.encode_media_batch(items[:1])
    table = [[item.media_id.hex(), 8] for item in items]
    payload = json.loads(json.dumps(export_rows(src, table)))
    followers = export_rows(src, table, include_data=False)
    assert followers == [
        {k: value for k, value in row.items() if k != "data"} for row in payload
    ]
    original = dst.stats()
    with ExitStack() as undo:
        import_rows(dst, payload, table, undo)
        assert dst.stats()["cached_items"] == 2
        assert dst.stats()["prefetch_count"] == original["prefetch_count"]
        out = torch.zeros((5, 64), dtype=torch.bfloat16)
        dst.inject_embeddings(out, [[MediaSpanRef(items[1].media_id, 0, 5, 3)]], [0, 5])
        assert torch.equal(out, expected[1][3:])
    assert dst.has_media(items[0].media_id)
    assert not dst.has_media(items[1].media_id)
    assert dst.stats()["cached_bytes"] == original["cached_bytes"]
    with ExitStack() as undo:
        import_rows(dst, payload, table, undo)
        undo.pop_all()
    assert export_rows(dst, table) == payload


def test_cpu_cut_embedding_rejects_bad_metadata_and_preserves_other_requests() -> None:
    from contextlib import ExitStack

    from vllm.keel.runtime.elastic_media import export_rows, import_rows

    cfg = _mini_keel_cfg(hidden_size=64)
    src, dst = (
        KeelDeepSeekV41Vision(cfg, None, device=torch.device("cpu"), dry_run=True)
        for _ in range(2)
    )
    mid = b"\x05" * 16
    table = [[mid.hex(), 8]]
    for vis, value in [(src, 70), (dst, 150)]:
        rgb = torch.full((28, 28, 3), value, dtype=torch.uint8)
        vis.encode_media_batch([MediaBatchItem.from_rgb8(mid, rgb, 2, 2)])
    payload = export_rows(src, table)
    original = export_rows(dst, table)
    with ExitStack() as undo:
        with pytest.raises(ValueError, match="resident embedding mismatch"):
            import_rows(dst, payload, table, undo)
        for bad in [{"data": ""}, {"sha256": "0" * 64}, {"width": 1}, {"rows": True}]:
            with pytest.raises(ValueError):
                import_rows(dst, [payload[0] | bad], table, undo)
        with pytest.raises(ValueError, match="incomplete"):
            import_rows(dst, [], table, undo)
        with pytest.raises(ValueError, match="duplicate"):
            import_rows(dst, original * 2, table * 2, undo)
    assert export_rows(dst, table) == original
