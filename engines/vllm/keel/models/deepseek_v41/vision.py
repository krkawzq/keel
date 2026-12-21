# SPDX-License-Identifier: Apache-2.0
"""Prefill-side DeepSeek V4.1 Vision Tower (ViT + Aligner) with Replicated Multi-GPU DDP.

Designed for tensor-parallel deployments with no dedicated extra Vision GPUs:
- Symmetric elastic ranks retain the tower on the host during Decode.
- Every TP rank holds a full **replicated** copy of the ViT + Aligner (~971 MB BF16,
  a small fraction of device memory) using direct ``nn.Linear`` layers matching all 266 HF
  checkpoint parameter names bit-for-bit -> **ZERO TP All-Reduces** inside Vision and
  full CUDA Graph + direct GEMM acceleration on every rank!
- For batches of ``N >= 2`` uncached images when ``tp_size > 1``, executes deterministic
  FLOP-balanced **Multi-GPU Data Parallel (DDP)** across the TP group:
    1. Deterministic LPT bin-packing assigns images across TP ranks by compute cost
       (``822 * patches + 0.131 * patches^2``) with zero metadata communication.
    2. Each rank stages & runs patchify + 2D RoPE + 32L ViT + Aligner ONLY on its
       ``~N / tp_size`` local subset (fitting into smaller 128-aligned CUDA Graph buckets!).
    3. ONE compact NVLink ``all_gather_into_tensor`` exchanges aligned embeddings
       (``[max_rank_tokens, 5120]`` BF16, 9x smaller than patch tokens, low latency).
    4. Every rank runs ONE zero-copy ``fused_format_images_packed`` launch directly from
       the gathered buffer to produce bit-identical per-image tensors and LRU cache state.
- Supports both exact **BF16** (default, ``cos > 0.9999`` parity) and opt-in dynamic
  row-wise **FP8** (``vision_precision="fp8"`` or ``KEEL_VISION_PRECISION=fp8``).
- ``inject_embeddings`` supports Chunked Prefill splitting one image across multiple chunks
  via ``MediaSpanRef.embed_offset``.
"""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.runtime.vmm_offload import RoleVmmManager
from vllm.models.deepseek_v4.common.vision import (
    DeepseekV4RMSNorm,
    apply_rotary,
    build_packed_merge_metadata,
    build_packed_vit_metadata,
    get_vision_cos_sin,
)

from .config import DeepSeekV41Config
from .kernel_types import MediaSpanRef, PrefetchMediaOp
from .vision_kernels import (
    FastDeepSeekV41VisionRunner,
    build_packed_rope_gpu,
    fused_format_images_packed,
    fused_scatter_rows,
    get_packed_rope_gpu,
    has_triton_vision_kernels,
    rgb8_batch_to_patches_bf16,
)

# ---------------------------------------------------------------------------
# Always-replicated ViT + Aligner (exact HF checkpoint parameter names, tp=1)
# ---------------------------------------------------------------------------


class _KeelReplicatedPatchEmbed(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.proj = nn.Linear(
            3 * int(config.vision_patch_size) ** 2,
            int(config.vision_dim),
            bias=True,
            dtype=torch.bfloat16,
        )
        self.proj.weight.requires_grad_(False)
        self.proj.bias.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


class _KeelReplicatedVisionAttention(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.tp_size = 1
        self.n_heads = int(config.vision_n_heads)
        self.hidden_size = int(config.vision_dim)
        self.head_dim = self.hidden_size // self.n_heads
        self.scale = float(self.head_dim**-0.5)
        self.wqkv = nn.Linear(
            self.hidden_size, 3 * self.hidden_size, bias=True, dtype=torch.bfloat16
        )
        self.wo = nn.Linear(
            self.hidden_size, self.hidden_size, bias=True, dtype=torch.bfloat16
        )
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        n = x.size(0)
        qkv = self.wqkv(x)
        q, k, v = (t.view(n, self.n_heads, self.head_dim) for t in qkv.chunk(3, -1))
        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        if x.is_cuda:
            try:
                from vllm.v1.attention.backends.fa_utils import (
                    flash_attn_varlen_func,
                    get_flash_attn_version,
                )

                if cu_seqlens is None:
                    cu_q = torch.tensor([0, n], dtype=torch.int32, device=x.device)
                    ms = n
                else:
                    cu_q = cu_seqlens
                    ms = (
                        int(max_seqlen.item())
                        if isinstance(max_seqlen, torch.Tensor)
                        else int(max_seqlen or n)
                    )
                fa_ver = get_flash_attn_version()
                o = flash_attn_varlen_func(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_q,
                    max_seqlen_q=ms,
                    max_seqlen_k=ms,
                    dropout_p=0.0,
                    causal=False,
                    softmax_scale=self.scale,
                    fa_version=fa_ver,
                )
                return self.wo(o.reshape(n, -1))
            except Exception:
                pass

        if cu_seqlens is None:
            o = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
                scale=self.scale,
            )
            return self.wo(o.squeeze(0).transpose(0, 1).reshape(n, -1))

        # Generic varlen fallback (CPU or non-FA CUDA).
        cu_cpu = cu_seqlens.tolist()
        outs: list[torch.Tensor] = []
        for s0, s1 in zip(cu_cpu[:-1], cu_cpu[1:]):
            if s1 <= s0:
                continue
            oi = F.scaled_dot_product_attention(
                q[s0:s1].transpose(0, 1).unsqueeze(0),
                k[s0:s1].transpose(0, 1).unsqueeze(0),
                v[s0:s1].transpose(0, 1).unsqueeze(0),
                is_causal=False,
                scale=self.scale,
            )
            outs.append(oi.squeeze(0).transpose(0, 1).reshape(s1 - s0, -1))
        return self.wo(torch.cat(outs, dim=0) if outs else x.new_empty((0, self.hidden_size)))


class _KeelReplicatedVisionMLP(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        dim = int(config.vision_dim)
        inter = int(config.vision_inter_dim)
        self.w1 = nn.Linear(dim, 2 * inter, bias=False, dtype=torch.bfloat16)
        self.w2 = nn.Linear(inter, dim, bias=False, dtype=torch.bfloat16)
        self.w1.weight.requires_grad_(False)
        self.w2.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(x.dtype)
        return self.w2(act)


class _KeelReplicatedVisionBlock(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        dim = int(config.vision_dim)
        self.norm1 = DeepseekV4RMSNorm(dim)
        self.attn = _KeelReplicatedVisionAttention(config)
        self.norm2 = DeepseekV4RMSNorm(dim)
        self.mlp = _KeelReplicatedVisionMLP(config)
        self.norm1.weight.requires_grad_(False)
        self.norm2.weight.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens, max_seqlen)
        return x + self.mlp(self.norm2(x))


class KeelReplicatedViT(nn.Module):
    """Full replicated DeepSeek-V4 ViT (zero TP All-Reduces, exact HF checkpoint names)."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.rope_dim = int(config.vision_dim) // int(config.vision_n_heads) // 2
        self.rope_theta = float(config.vision_rope_theta)
        self.patch_embed = _KeelReplicatedPatchEmbed(config)
        self.blocks = nn.ModuleList(
            [_KeelReplicatedVisionBlock(config) for _ in range(int(config.vision_n_layers))]
        )
        self.norm = DeepseekV4RMSNorm(int(config.vision_dim))
        self.norm.weight.requires_grad_(False)

    def forward(
        self, patches: torch.Tensor, n_vit_h: int, n_vit_w: int
    ) -> torch.Tensor:
        x = self.patch_embed(patches)
        cos, sin = get_vision_cos_sin(n_vit_h, n_vit_w, self.rope_dim, self.rope_theta)
        cos = cos.to(device=x.device, non_blocking=True)
        sin = sin.to(device=x.device, non_blocking=True)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)

    def forward_packed(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor | int,
    ) -> torch.Tensor:
        x = self.patch_embed(patches)
        for block in self.blocks:
            x = block(x, cos, sin, cu_seqlens, max_seqlen)
        return self.norm(x)


class KeelReplicatedAligner(nn.Module):
    """Full replicated spatial-merge + MLP aligner (zero TP All-Reduces, exact HF names)."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.downsample_ratio = int(config.vision_downsample_ratio)
        self.out_dim = int(config.hidden_size)
        in_dim = int(config.vision_dim) * (self.downsample_ratio**2)
        self.w1 = nn.Linear(in_dim, self.out_dim, bias=True, dtype=torch.bfloat16)
        self.w2 = nn.Linear(self.out_dim, self.out_dim, bias=True, dtype=torch.bfloat16)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor, n_vit_h: int, n_vit_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        x = x.view(n_vit_h, n_vit_w, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -n_vit_w % r, 0, -n_vit_h % r))
        x = F.unfold(x.unsqueeze(0), r, stride=r).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(x)))

    def forward_packed(
        self,
        x: torch.Tensor,
        merge_idx: torch.Tensor,
        merge_mask: torch.Tensor,
    ) -> torch.Tensor:
        r2 = self.downsample_ratio**2
        m = merge_idx.shape[0]
        gathered = (x[merge_idx] * merge_mask).view(m, r2, -1)
        gathered = gathered.permute(0, 2, 1).reshape(m, -1)
        return self.w2(F.gelu(self.w1(gathered)))


# ---------------------------------------------------------------------------
# Public data structures & helpers
# ---------------------------------------------------------------------------


class MediaCacheMissError(KeyError):
    """Raised when a required vision embedding is absent from the GPU prefetch cache."""

    def __init__(self, media_id: bytes, message: str | None = None) -> None:
        self.media_id = media_id
        super().__init__(
            message or f"Vision embedding for media_id={media_id.hex()} not in cache"
        )


class MediaCacheFullError(RuntimeError, ValueError):
    """Raised when adding embeddings would exceed ``max_cache_bytes`` without evicting protected media.

    Subclasses both ``RuntimeError`` and ``ValueError`` so callers catching either
    structured cache-full errors or legacy ``ValueError`` budget rejections handle it cleanly.
    """

    def __init__(
        self,
        message: str = "vision embedding budget exhausted",
        *,
        required_bytes: int = 0,
        cached_bytes: int = 0,
        max_cache_bytes: int = 0,
        pinned_bytes: int = 0,
        op_index: int | None = None,
    ) -> None:
        self.required_bytes = int(required_bytes)
        self.cached_bytes = int(cached_bytes)
        self.max_cache_bytes = int(max_cache_bytes)
        self.pinned_bytes = int(pinned_bytes)
        self.op_index = op_index
        super().__init__(message)


class VisionBatchOpError(ValueError):
    """Structured batch validation/encoding failure attributing the failing ``op_index``."""

    def __init__(
        self,
        op_index: int,
        message: str,
        *,
        media_id: bytes | None = None,
    ) -> None:
        self.op_index = int(op_index)
        self.media_id = media_id
        self.detail = message
        super().__init__(f"op_index={self.op_index}: {message}")


@dataclass(frozen=True, slots=True)
class MediaBatchItem:
    """One image entry for ``encode_media_batch`` / ``prefetch_media_batch``.

    Callers supply either a shared staging buffer slice (``staging``, ``offset``,
    ``byte_len``) or a direct ``[H, W, 3] uint8`` tensor via ``rgb8`` (for local
    callers and unit tests).
    """

    media_id: bytes
    staging: AuxSharedBufferMapping | None = None
    offset: int = 0
    byte_len: int = 0
    width: int = 0
    height: int = 0
    grid_h: int = 0
    grid_w: int = 0
    rgb8: torch.Tensor | None = None

    @classmethod
    def from_prefetch_op(
        cls, op: PrefetchMediaOp, staging: AuxSharedBufferMapping
    ) -> MediaBatchItem:
        return cls(
            media_id=op.media_id,
            staging=staging,
            offset=op.offset,
            byte_len=op.byte_len,
            width=op.width,
            height=op.height,
            grid_h=op.grid_h,
            grid_w=op.grid_w,
        )

    @classmethod
    def from_rgb8(
        cls,
        media_id: bytes,
        rgb8: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> MediaBatchItem:
        if rgb8.ndim != 3 or rgb8.shape[2] != 3 or rgb8.dtype != torch.uint8:
            raise ValueError(
                f"rgb8 must be [H, W, 3] uint8, got shape={tuple(rgb8.shape)} dtype={rgb8.dtype}"
            )
        h, w, _ = rgb8.shape
        return cls(
            media_id=media_id,
            staging=None,
            offset=0,
            byte_len=h * w * 3,
            width=w,
            height=h,
            grid_h=grid_h,
            grid_w=grid_w,
            rgb8=rgb8,
        )


def _rgb8_to_vit_patches(
    rgb8_hwc: torch.Tensor,
    patch_size: int,
) -> tuple[torch.Tensor, int, int]:
    """Convert ``[H, W, 3] uint8`` RGB8 tensor on device into ``[np, 3, p, p] bf16`` patches."""
    h, w, c = rgb8_hwc.shape
    if c != 3 or h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(
            f"RGB8 shape {(h, w, c)} must be HxWx3 divisible by patch_size={patch_size}"
        )
    n_vit_h = h // patch_size
    n_vit_w = w // patch_size
    x = rgb8_hwc.permute(2, 0, 1).to(torch.float32)
    x = (x * (2.0 / 255.0) - 1.0).to(torch.bfloat16)
    patches = (
        x.reshape(3, n_vit_h, patch_size, n_vit_w, patch_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, patch_size, patch_size)
        .contiguous()
    )
    return patches, n_vit_h, n_vit_w


@dataclass(slots=True)
class _ResolvedImage:
    media_id: bytes
    rgb_flat: torch.Tensor
    width: int
    height: int
    n_vit_h: int
    n_vit_w: int
    grid_h: int
    grid_w: int
    byte_len: int
    staging_buf: torch.Tensor | None = None
    staging_offset: int = 0


def _partition_lpt(
    resolved: Sequence[_ResolvedImage],
    world_size: int,
) -> list[list[int]]:
    """Deterministic FLOP-balanced LPT bin-packing of image indices across ``world_size`` ranks.

    Uses the ViT FLOP proxy ``822 * P + 0.131 * P^2`` (MFLOPs across 32 layers) so mixed
    resolutions balance both linear GEMM work and quadratic attention work accurately.
    Ties break deterministically on smallest original image index and smallest rank.
    Each rank's assigned indices are returned in ascending original order to preserve
    contiguous staging slices whenever possible.
    """
    bins: list[list[int]] = [[] for _ in range(world_size)]
    loads: list[float] = [0.0] * world_size
    scored = []
    for idx, img in enumerate(resolved):
        p = img.n_vit_h * img.n_vit_w
        cost = 822.0 * p + 0.131 * p * p
        scored.append((-cost, idx, cost))
    scored.sort()
    for _, idx, cost in scored:
        # Argmin with deterministic tie-break on smallest rank id.
        best_r = 0
        best_load = loads[0]
        for r in range(1, world_size):
            if loads[r] < best_load:
                best_load = loads[r]
                best_r = r
        bins[best_r].append(idx)
        loads[best_r] += cost
    for b in bins:
        b.sort()
    return bins


@contextmanager
def _tp_protocol_guard(phase: str = "protocol negotiation"):
    """Wrap non-RuntimeError TP distributed errors as RuntimeError.

    Prevents distributed group lookup or collective errors (such as ValueError
    on an unregistered process group) from being downgraded by callers that
    treat ValueError as a per-request validation error.
    """
    try:
        yield
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"TP vision {phase} failed: {exc}") from exc


def _extract_pg_info(
    explicit_tp_group: Any | None,
) -> tuple[Any | None, int, int]:
    """Return ``(process_group, rank, world_size)`` for DDP across the TP group."""
    if explicit_tp_group is not None:
        # Support either vLLM GroupCoordinator or torch.distributed ProcessGroup.
        if hasattr(explicit_tp_group, "device_group") and hasattr(explicit_tp_group, "world_size"):
            ws = int(explicit_tp_group.world_size)
            rk = int(explicit_tp_group.rank_in_group)
            return (explicit_tp_group.device_group if ws > 1 else None), rk, ws
        with _tp_protocol_guard("protocol negotiation"):
            if dist.is_available() and dist.is_initialized():
                ws = dist.get_world_size(group=explicit_tp_group)
                rk = dist.get_rank(group=explicit_tp_group)
                return (explicit_tp_group if ws > 1 else None), rk, ws
        return None, 0, 1

    # Auto-detect vLLM TP group first (handles TP4/TP8 inside PP/DP serving topologies).
    try:
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            tpg = get_tp_group()
            ws = int(tpg.world_size)
            if ws > 1:
                return tpg.device_group, int(tpg.rank_in_group), ws
            return None, 0, 1
    except Exception:
        pass

    # Fallback: standalone torch.distributed WORLD group (multi-GPU tests & standalone launchers).
    with _tp_protocol_guard("protocol negotiation"):
        if dist.is_available() and dist.is_initialized():
            ws = dist.get_world_size()
            if ws > 1:
                return dist.group.WORLD, dist.get_rank(), ws
    return None, 0, 1


@dataclass
class _PendingVisionBatch:
    """Unpublished Vision batch executing asynchronously on ``_vision_stream``."""

    batch_ids: list[bytes]
    resolved_list: list[_ResolvedImage]
    outputs: list[torch.Tensor]
    ready_evt: Any
    exec_stream: Any
    reserved_bytes: int
    wait_events: tuple[Any, ...] = ()
    hit_ids: tuple[bytes, ...] = ()
    hit_versions: dict[bytes, int] = field(default_factory=dict)
    generation: int = 0
    synced: bool = False
    sync_error: BaseException | None = None
    finished: bool = False

    def wait_ready(self) -> None:
        if self.synced:
            return
        try:
            for ev in self.wait_events:
                if ev is not None:
                    ev.synchronize()
            if self.ready_evt is not None:
                self.ready_evt.synchronize()
        except BaseException as exc:
            self.sync_error = exc
        finally:
            self.synced = True


class KeelDeepSeekV41Vision(nn.Module):
    """DeepSeek V4.1 Replicated ViT + Aligner with Multi-GPU DDP and bounded GPU prefetch cache."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        hf_config: Any | None,
        *,
        device: torch.device,
        max_cache_bytes: int = 5 * 1024 * 1024 * 1024,
        dry_run: bool = False,
        enable_cuda_graphs: bool = True,
        enable_ddp: bool | None = None,
        tp_group: Any | None = None,
        tp_cpu_group: Any | None = None,
        vision_precision: str | None = None,
        allow_lru_eviction: bool = True,
        vmm: RoleVmmManager | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.max_cache_bytes = max(1 << 20, int(max_cache_bytes))
        self.dry_run = dry_run
        self.vmm = vmm or RoleVmmManager(enabled=False)
        if tp_cpu_group is not None and self.vmm.tp_cpu_group is None:
            self.vmm.tp_cpu_group = tp_cpu_group
        self.vision_resident = True
        self.cache_limit = self.max_cache_bytes
        self._enable_cuda_graphs = bool(enable_cuda_graphs)
        self.allow_lru_eviction: bool = bool(allow_lru_eviction)
        if enable_ddp is None:
            env_ddp = os.environ.get("KEEL_VISION_DDP", "1").strip().lower()
            self._enable_ddp = env_ddp not in ("0", "false", "no", "off")
        else:
            self._enable_ddp = bool(enable_ddp)
        self._explicit_tp_group = tp_group

        prec = vision_precision or os.environ.get("KEEL_VISION_PRECISION", "bf16")
        prec = str(prec).strip().lower()
        if prec not in ("bf16", "fp8"):
            raise ValueError(f"Unsupported vision_precision={prec!r}; expected 'bf16' or 'fp8'")
        self._vision_precision: str = prec

        raw = cfg.raw_text_config or {}
        self.patch_size = int(
            getattr(hf_config, "vision_patch_size", None)
            or raw.get("vision_patch_size", 14)
        )

        self.vision: nn.Module | None = None
        self.aligner: nn.Module | None = None
        if not dry_run and hf_config is not None:
            # Always construct replicated ViT + Aligner (zero TP All-Reduces, full CUDA Graphs).
            with self.vmm.use_pool("vision_weights"):
                self.vision = KeelReplicatedViT(hf_config)
                self.aligner = KeelReplicatedAligner(hf_config)
                self.image_start = nn.Parameter(
                    torch.empty(cfg.hidden_size, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                self.image_newline = nn.Parameter(
                    torch.empty(cfg.hidden_size, dtype=torch.bfloat16),
                    requires_grad=False,
                )
                self.image_end = nn.Parameter(
                    torch.empty(cfg.hidden_size, dtype=torch.bfloat16),
                    requires_grad=False,
                )
        else:
            self.register_parameter("image_start", None)
            self.register_parameter("image_newline", None)
            self.register_parameter("image_end", None)

        self._vision_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        # Bounded LRU cache: media_id (16B) -> (embeds [total_img_tokens, H], ready_event | None)
        self._cache: OrderedDict[bytes, tuple[torch.Tensor, torch.cuda.Event | None]] = (
            OrderedDict()
        )
        # Rust-retained / explicitly pinned media_ids that must NEVER be silently LRU-evicted.
        self._pinned_ids: set[bytes] = set()
        self._cache_bytes: int = 0
        self._pending_reserved_bytes: int = 0
        self._pending_media_ids: set[bytes] = set()
        self._pending_hit_refs: dict[bytes, int] = {}
        self._cache_versions: dict[bytes, int] = {}
        self._cache_entry_seq: int = 0
        self._cache_generation: int = 0
        self._tp_cpu_group_agreed: dict[tuple[int, int, int], bool] = {}
        self.prefetch_count: int = 0
        self.packed_batches: int = 0
        self.ddp_batches: int = 0
        self.evict_count: int = 0
        self.cache_hits: int = 0

        # Lazy fast runner + double-buffered pinned staging & metadata DMA buffers.
        self._fast_runner: FastDeepSeekV41VisionRunner | None = None
        self._fast_runner_weight_ptr: int = 0
        self._pinned_rgb_bufs: list[torch.Tensor | None] = [None, None]
        self._pinned_h2d_evts: list[torch.cuda.Event | None] = [None, None]
        self._pinned_rgb_slot: int = 0
        self._gpu_rgb_buf: torch.Tensor | None = None
        self._gpu_rgb_done_evt: torch.cuda.Event | None = None
        self._last_gpu_rgb_stream: torch.cuda.Stream | None = None

        # Cross-stream guard for shared runner workspaces (graph_ws, eager_ws, align_ws).
        self._last_exec_evt: torch.cuda.Event | None = None
        self._last_exec_stream: torch.cuda.Stream | None = None

        # Reusable double-buffered pinned metadata buffers (zero pageable H2D syncs!).
        self._pinned_meta_i32: list[torch.Tensor | None] = [None, None]
        self._pinned_meta_i64: list[torch.Tensor | None] = [None, None]
        self._pinned_meta_evts: list[torch.cuda.Event | None] = [None, None]
        self._pinned_meta_slot: int = 0
        self._gpu_meta_i32: torch.Tensor | None = None
        self._gpu_meta_i64: torch.Tensor | None = None

        # Reusable DDP all_gather buffers (zero per-batch NCCL buffer alloc).
        self._ddp_send_buf: torch.Tensor | None = None
        self._ddp_recv_buf: torch.Tensor | None = None
        self._ddp_done_evt: torch.cuda.Event | None = None
        self._last_ddp_stream: torch.cuda.Stream | None = None
        self._p2p_dma_handle: int = -1

    def set_p2p_dma_handle(self, handle: int) -> None:
        self._p2p_dma_handle = int(handle)

    @property
    def vision_precision(self) -> str:
        return self._vision_precision

    def set_precision(self, precision: str) -> None:
        prec = str(precision).strip().lower()
        if prec not in ("bf16", "fp8"):
            raise ValueError(f"Unsupported vision_precision={prec!r}; expected 'bf16' or 'fp8'")
        if prec != self._vision_precision:
            self._vision_precision = prec
            self._fast_runner = None
            self._fast_runner_weight_ptr = 0

    def offload_to_host(self):
        if not self.vmm.enabled:
            return
        self.vmm.fence_offload()
        self.vision_resident = False
        self.clear()
        self._gpu_rgb_buf = self._gpu_meta_i32 = self._gpu_meta_i64 = None
        self._ddp_send_buf = self._ddp_recv_buf = None
        if self._fast_runner is not None:
            self._fast_runner.offload_to_host()
        else:
            self.vmm.sleep_tag("vision_graph")
        self.vmm.sleep_tag("vision_weights", offload=True, immutable_backup=True)

    def reload_from_host(self, stream=None):
        with self.vmm.restoring("vision_weights"):
            if self._fast_runner is not None:
                self._fast_runner.reload_from_host(stream)
            else:
                self.vmm.wake_tag("vision_graph")
        self.vision_resident = True

    def invalidate_weight_caches(self) -> None:
        if self._fast_runner is not None:
            self._fast_runner.invalidate_weight_caches()

    @torch.inference_mode()
    def precapture_graphs(self, buckets: Sequence[int] | None = None) -> list[int]:
        """Pre-warm Triton vision kernels and pre-capture CUDA Graph buckets at startup.

        Eliminates first-batch Triton JIT and CUDA Graph capture latency during serving
        without capturing unrequested buckets or polluting cache/replay counters.
        Returns the sorted list of captured patch buckets (empty if graphs are disabled).
        """
        runner = self._get_fast_runner()
        if runner is None or self.device.type != "cuda":
            return []
        captured = runner.precapture_graphs(buckets=buckets)
        # Warm auxiliary Triton kernels (patchify, RoPE, spatial merge, aligner, format, scatter)
        # directly on a 1-patch dummy tensor without triggering unrequested bucket captures.
        if (
            self.image_start is not None
            and self.image_newline is not None
            and self.image_end is not None
        ):
            p = self.patch_size
            dev = self.device
            dummy_rgb = torch.zeros(p * p * 3, dtype=torch.uint8, device=dev)
            zero_i64 = torch.zeros(1, dtype=torch.int64, device=dev)
            zero_i32 = torch.zeros(1, dtype=torch.int32, device=dev)
            one_i32 = torch.ones(1, dtype=torch.int32, device=dev)
            rgb8_batch_to_patches_bf16(
                dummy_rgb,
                zero_i64,
                zero_i32,
                one_i32,
                one_i32,
                total_patches=1,
                max_patches_per_img=1,
                patch_size=p,
                out_cols=runner.patch_cols_padded,
            )
            build_packed_rope_gpu(
                zero_i32,
                one_i32,
                one_i32,
                total_patches=1,
                max_patches_per_img=1,
                rope_dim=runner.rope_dim,
                rope_theta=runner.rope_theta,
            )
            dummy_vit = torch.zeros((1, runner.hidden_dim), dtype=torch.bfloat16, device=dev)
            aligned = runner.forward_aligner_packed(
                dummy_vit,
                one_i32,
                one_i32,
                zero_i32,
                zero_i32,
                total_align_tokens=1,
                max_align_tokens_per_img=1,
            )
            fmt_out = torch.empty((4, self.cfg.hidden_size), dtype=torch.bfloat16, device=dev)
            fused_format_images_packed(
                aligned,
                self.image_start,
                self.image_newline,
                self.image_end,
                [fmt_out],
                zero_i32,
                one_i32,
                one_i32,
                max_total_tokens_per_img=4,
            )
            dst = torch.zeros((4, self.cfg.hidden_size), dtype=torch.bfloat16, device=dev)
            fused_scatter_rows(dst, [fmt_out.data_ptr()], [0], [4], 4)
            torch.cuda.synchronize(dev)
        return captured

    def _staging_gpu_bytes(self) -> int:
        total = 0
        for t in (
            self._gpu_rgb_buf,
            self._gpu_meta_i32,
            self._gpu_meta_i64,
            self._ddp_send_buf,
            self._ddp_recv_buf,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def _get_fast_runner(self) -> FastDeepSeekV41VisionRunner | None:
        if (
            self.dry_run
            or self.vision is None
            or self.aligner is None
            or self.device.type != "cuda"
            or not has_triton_vision_kernels()
            or not hasattr(self.vision, "patch_embed")
            or not hasattr(self.vision, "blocks")
            or not hasattr(self.aligner, "downsample_ratio")
        ):
            return None
        w = self.vision.patch_embed.proj.weight
        if w.device.type != "cuda" or w.dtype != torch.bfloat16:
            return None
        w_ptr = int(w.data_ptr())
        if self._fast_runner is None or self._fast_runner_weight_ptr != w_ptr:
            self._fast_runner = FastDeepSeekV41VisionRunner(
                self.vision,
                self.aligner,
                device=self.device,
                enable_cuda_graphs=self._enable_cuda_graphs,
                precision=self._vision_precision,
                vmm=self.vmm,
            )
            self._fast_runner_weight_ptr = w_ptr
        return self._fast_runner

    def _stage_metadata_to_gpu(
        self,
        i32_values: list[int],
        i64_values: list[int],
        stream: torch.cuda.Stream,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfer small int32 and int64 metadata arrays via double-buffered pinned DMA."""
        slot = self._pinned_meta_slot
        self._pinned_meta_slot = 1 - slot
        evt = self._pinned_meta_evts[slot]
        if evt is not None:
            evt.synchronize()

        n32 = len(i32_values)
        n64 = len(i64_values)

        # Reusable encoder buffers may also be updated outside InferenceMode.
        with torch.inference_mode(False), torch.no_grad():
            if self._pinned_meta_i32[slot] is None or self._pinned_meta_i32[slot].numel() < n32:
                cap32 = max(n32, 1024)
                self._pinned_meta_i32[slot] = torch.empty(cap32, dtype=torch.int32, pin_memory=True)
            if self._gpu_meta_i32 is None or self._gpu_meta_i32.numel() < n32:
                cap32 = max(n32, 1024)
                self._gpu_meta_i32 = torch.empty(cap32, dtype=torch.int32, device=self.device)
            self._gpu_meta_i32.record_stream(stream)

            if self._pinned_meta_i64[slot] is None or self._pinned_meta_i64[slot].numel() < n64:
                cap64 = max(n64, 512)
                self._pinned_meta_i64[slot] = torch.empty(cap64, dtype=torch.int64, pin_memory=True)
            if self._gpu_meta_i64 is None or self._gpu_meta_i64.numel() < n64:
                cap64 = max(n64, 512)
                self._gpu_meta_i64 = torch.empty(cap64, dtype=torch.int64, device=self.device)
            self._gpu_meta_i64.record_stream(stream)

            p32 = self._pinned_meta_i32[slot][:n32]
            g32 = self._gpu_meta_i32[:n32]
            if n32 > 0:
                p32.copy_(torch.tensor(i32_values, dtype=torch.int32))
                g32.copy_(p32, non_blocking=True)

            p64 = self._pinned_meta_i64[slot][:n64]
            g64 = self._gpu_meta_i64[:n64]
            if n64 > 0:
                p64.copy_(torch.tensor(i64_values, dtype=torch.int64))
                g64.copy_(p64, non_blocking=True)

        if evt is None:
            evt = torch.cuda.Event()
            self._pinned_meta_evts[slot] = evt
        evt.record(stream)
        return g32, g64

    def _expected_embed_bytes(self, grid_h: int, grid_w: int) -> int:
        """Exact §6 BF16 output byte budget: ``(grid_h * (grid_w + 1) + 2) * hidden_size * 2``."""
        return (grid_h * (grid_w + 1) + 2) * self.cfg.hidden_size * 2

    def _validate_aligner_grid(self, res: _ResolvedImage) -> None:
        if (
            not self.dry_run
            and self.aligner is not None
            and hasattr(self.aligner, "downsample_ratio")
        ):
            r = int(self.aligner.downsample_ratio)
            expected_gh = -(-res.n_vit_h // r)
            expected_gw = -(-res.n_vit_w // r)
            if res.grid_h != expected_gh or res.grid_w != expected_gw:
                raise ValueError(
                    f"Aligner grid ({expected_gh}, {expected_gw}) != "
                    f"requested grid ({res.grid_h}, {res.grid_w})"
                )

    def _pinned_cache_bytes(self) -> int:
        total = 0
        for k in self._pinned_ids:
            entry = self._cache.get(k)
            if entry is not None:
                t = entry[0]
                total += t.numel() * t.element_size()
        return total

    def _plan_eviction(
        self,
        incoming_bytes: int,
        *,
        protected_ids: set[bytes] | None = None,
        allow_lru: bool | None = None,
        op_index: int | None = None,
    ) -> list[bytes]:
        """Plan unprotected LRU victims without mutating cache; raise ``MediaCacheFullError`` if impossible.

        Guarantees:
        - Entries in ``self._pinned_ids`` (Rust-retained) and ``protected_ids`` (active batch)
          are NEVER selected for eviction.
        - If ``allow_lru`` is False or unprotected entries cannot free enough space, raises
          ``MediaCacheFullError`` while leaving ``self._cache`` completely untouched.
        """
        committed_bytes = self._cache_bytes + self._pending_reserved_bytes
        if committed_bytes + incoming_bytes <= self.max_cache_bytes:
            return []

        eff_allow_lru = self.allow_lru_eviction if allow_lru is None else bool(allow_lru)
        pinned_bytes = self._pinned_cache_bytes()
        if not eff_allow_lru:
            raise MediaCacheFullError(
                f"vision embedding budget exhausted: required={incoming_bytes}B + "
                f"cached={committed_bytes}B > max={self.max_cache_bytes}B "
                f"(allow_lru_eviction=False)",
                required_bytes=incoming_bytes,
                cached_bytes=committed_bytes,
                max_cache_bytes=self.max_cache_bytes,
                pinned_bytes=pinned_bytes,
                op_index=op_index,
            )

        eff_protected = (
            self._pinned_ids
            | self._pending_media_ids
            | self._pending_hit_refs.keys()
        )
        if protected_ids:
            eff_protected = eff_protected | protected_ids
        victims: list[bytes] = []
        freed = 0
        needed = committed_bytes + incoming_bytes - self.max_cache_bytes
        for k, (tensor, _) in self._cache.items():
            if k in eff_protected:
                continue
            victims.append(k)
            freed += tensor.numel() * tensor.element_size()
            if freed >= needed:
                return victims

        raise MediaCacheFullError(
            f"vision embedding budget exhausted: required={incoming_bytes}B + "
            f"cached={committed_bytes}B (evictable={freed}B, pinned={pinned_bytes}B) "
            f"> max={self.max_cache_bytes}B",
            required_bytes=incoming_bytes,
            cached_bytes=committed_bytes,
            max_cache_bytes=self.max_cache_bytes,
            pinned_bytes=pinned_bytes,
            op_index=op_index,
        )

    def _set_cache_entry(
        self,
        media_id: bytes,
        embeds: torch.Tensor,
        ready_evt: Any | None,
    ) -> int:
        self._cache_entry_seq += 1
        ver = self._cache_entry_seq
        self._cache[media_id] = (embeds, ready_evt)
        self._cache_versions[media_id] = ver
        return ver

    def _cache_version_for(self, media_id: bytes) -> int:
        ver = self._cache_versions.get(media_id)
        if ver is None:
            self._cache_entry_seq += 1
            ver = self._cache_entry_seq
            self._cache_versions[media_id] = ver
        return ver

    def _apply_evictions(self, victims: Sequence[bytes]) -> None:
        for k in victims:
            entry = self._cache.pop(k, None)
            self._cache_versions.pop(k, None)
            self._pending_hit_refs.pop(k, None)
            if entry is not None:
                tensor, _ = entry
                self._cache_bytes -= tensor.numel() * tensor.element_size()
                self._pinned_ids.discard(k)
                self.evict_count += 1

    def _evict_if_needed(
        self,
        incoming_bytes: int,
        *,
        protected_ids: set[bytes] | None = None,
        allow_lru: bool | None = None,
    ) -> None:
        victims = self._plan_eviction(
            incoming_bytes, protected_ids=protected_ids, allow_lru=allow_lru
        )
        self._apply_evictions(victims)

    def pin_media(self, media_id: bytes) -> bool:
        """Protect a cached ``media_id`` from automatic LRU eviction until unpinned or evicted."""
        if media_id not in self._cache:
            return False
        self._pinned_ids.add(media_id)
        return True

    def unpin_media(self, media_id: bytes) -> bool:
        """Allow a previously pinned ``media_id`` to participate in LRU eviction again."""
        if media_id not in self._pinned_ids:
            return False
        self._pinned_ids.discard(media_id)
        return True

    def is_pinned(self, media_id: bytes) -> bool:
        return media_id in self._pinned_ids

    def _resolve_item(
        self, item: MediaBatchItem, *, strict_byte_len: bool = False
    ) -> _ResolvedImage:
        if item.rgb8 is not None:
            rgb = item.rgb8
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != torch.uint8:
                raise ValueError(
                    f"rgb8 must be [H, W, 3] uint8, got shape={tuple(rgb.shape)} dtype={rgb.dtype}"
                )
            h, w, _ = rgb.shape
            if item.height and item.height != h:
                raise ValueError(f"item.height {item.height} != rgb8.shape[0] {h}")
            if item.width and item.width != w:
                raise ValueError(f"item.width {item.width} != rgb8.shape[1] {w}")
            expected_bytes = h * w * 3
            if item.grid_h <= 0 or item.grid_w <= 0 or expected_bytes <= 0:
                raise ValueError("invalid vision input geometry")
            if h % self.patch_size != 0 or w % self.patch_size != 0:
                raise ValueError(
                    f"RGB8 shape {(h, w, 3)} must be HxWx3 divisible by patch_size={self.patch_size}"
                )
            flat = rgb.contiguous().view(-1)
            return _ResolvedImage(
                media_id=item.media_id,
                rgb_flat=flat,
                width=w,
                height=h,
                n_vit_h=h // self.patch_size,
                n_vit_w=w // self.patch_size,
                grid_h=item.grid_h,
                grid_w=item.grid_w,
                byte_len=expected_bytes,
            )

        if item.staging is None:
            raise ValueError("MediaBatchItem requires either staging or rgb8")
        w, h = item.width, item.height
        expected_bytes = w * h * 3
        if expected_bytes <= 0 or item.grid_h <= 0 or item.grid_w <= 0:
            raise ValueError("invalid vision input geometry")
        if strict_byte_len:
            if item.byte_len != expected_bytes:
                raise ValueError("invalid vision input geometry")
        elif item.byte_len < expected_bytes:
            raise ValueError(
                f"PrefetchMedia byte_len {item.byte_len} < width*height*3 ({expected_bytes})"
            )
        if not self.dry_run and (h % self.patch_size != 0 or w % self.patch_size != 0):
            raise ValueError(
                f"RGB8 shape {(h, w, 3)} must be HxWx3 divisible by patch_size={self.patch_size}"
            )
        buf = item.staging.uint8_tensor()
        if item.offset < 0 or item.offset + expected_bytes > buf.numel():
            raise ValueError("invalid vision input range")
        flat = buf[item.offset : item.offset + expected_bytes]
        if flat.numel() != expected_bytes:
            raise ValueError("invalid vision input range")
        return _ResolvedImage(
            media_id=item.media_id,
            rgb_flat=flat,
            width=w,
            height=h,
            n_vit_h=h // self.patch_size if not self.dry_run else max(1, h // self.patch_size),
            n_vit_w=w // self.patch_size if not self.dry_run else max(1, w // self.patch_size),
            grid_h=item.grid_h,
            grid_w=item.grid_w,
            byte_len=expected_bytes,
            staging_buf=buf,
            staging_offset=item.offset,
        )

    def _stage_rgb_batch_to_gpu(
        self,
        resolved: list[_ResolvedImage],
        stream: torch.cuda.Stream,
        *,
        release_host_inputs: bool = False,
    ) -> tuple[torch.Tensor, list[int]]:
        """Coalesce RGB8 inputs into one flat GPU uint8 tensor and per-image byte offsets."""
        total_bytes = sum(img.byte_len for img in resolved)
        byte_offsets: list[int] = []
        off = 0
        for img in resolved:
            byte_offsets.append(off)
            off += img.byte_len

        # Fast path: all inputs are already resident on target CUDA device (zero H2D).
        if all(img.rgb_flat.device == self.device for img in resolved):
            if len(resolved) == 1:
                return resolved[0].rgb_flat, byte_offsets
            return torch.cat([img.rgb_flat for img in resolved], dim=0), byte_offsets

        if (
            self._gpu_rgb_done_evt is not None
            and self._last_gpu_rgb_stream is not None
            and self._last_gpu_rgb_stream != stream
        ):
            stream.wait_event(self._gpu_rgb_done_evt)

        if self._gpu_rgb_buf is None or self._gpu_rgb_buf.numel() < total_bytes:
            cap = max(total_bytes, 4 * 1024 * 1024)
            if self._gpu_rgb_buf is not None:
                cap = max(cap, self._gpu_rgb_buf.numel() * 2)
            with torch.inference_mode(False), torch.no_grad():
                self._gpu_rgb_buf = torch.empty(cap, dtype=torch.uint8, device=self.device)
        self._gpu_rgb_buf.record_stream(stream)

        gpu_slice = self._gpu_rgb_buf[:total_bytes]

        # Fast path: contiguous CPU staging slice -> single pipelined H2D copy directly.
        # Skip direct staging reads when caller releases host input slices immediately.
        first_buf = resolved[0].staging_buf
        is_contiguous_staging = (
            not release_host_inputs
            and first_buf is not None
            and all(
                img.staging_buf is first_buf
                and img.staging_offset == resolved[0].staging_offset + boff
                for img, boff in zip(resolved, byte_offsets)
            )
        )
        if is_contiguous_staging:
            start = resolved[0].staging_offset
            gpu_slice.copy_(first_buf[start : start + total_bytes], non_blocking=True)
            return gpu_slice, byte_offsets

        # Double-buffered pinned staging for non-contiguous / unpinned CPU tensors.
        slot = self._pinned_rgb_slot
        self._pinned_rgb_slot = 1 - slot
        evt = self._pinned_h2d_evts[slot]
        if evt is not None:
            evt.synchronize()

        if self._pinned_rgb_bufs[slot] is None or self._pinned_rgb_bufs[slot].numel() < total_bytes:
            cap = max(total_bytes, 4 * 1024 * 1024)
            if self._pinned_rgb_bufs[slot] is not None:
                cap = max(cap, self._pinned_rgb_bufs[slot].numel() * 2)
            with torch.inference_mode(False), torch.no_grad():
                self._pinned_rgb_bufs[slot] = torch.empty(cap, dtype=torch.uint8, pin_memory=True)

        pinned = self._pinned_rgb_bufs[slot][:total_bytes]
        for img, boff in zip(resolved, byte_offsets):
            src = img.rgb_flat
            if src.device.type != "cpu":
                src = src.cpu()
            pinned[boff : boff + img.byte_len].copy_(src)

        gpu_slice.copy_(pinned, non_blocking=True)
        if evt is None:
            evt = torch.cuda.Event()
            self._pinned_h2d_evts[slot] = evt
        evt.record(stream)
        return gpu_slice, byte_offsets

    def _wait_workspace_stream(self, stream: torch.cuda.Stream) -> None:
        if (
            self._last_exec_evt is not None
            and self._last_exec_stream is not None
            and self._last_exec_stream != stream
        ):
            stream.wait_event(self._last_exec_evt)
        if (
            self._ddp_done_evt is not None
            and self._last_ddp_stream is not None
            and self._last_ddp_stream != stream
        ):
            stream.wait_event(self._ddp_done_evt)

    def _record_workspace_stream(self, stream: torch.cuda.Stream) -> None:
        if self._last_exec_evt is None:
            self._last_exec_evt = torch.cuda.Event()
        self._last_exec_evt.record(stream)
        self._last_exec_stream = stream

    def _encode_local_to_aligned_fast_cuda(
        self,
        resolved: list[_ResolvedImage],
        runner: FastDeepSeekV41VisionRunner,
        stream: torch.cuda.Stream,
        *,
        extra_i32_tail: list[int] | None = None,
        extra_i64_tail: list[int] | None = None,
        release_host_inputs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run H2D -> patchify -> GPU RoPE -> 32L ViT -> Aligner on ``resolved`` images.

        Returns ``(aligned [total_align_tokens, H], meta_i32_gpu, meta_i64_gpu)``.
        """
        n_imgs = len(resolved)
        r = runner.downsample_ratio

        n_vit_h_list: list[int] = []
        n_vit_w_list: list[int] = []
        patch_offsets_list: list[int] = []
        align_offsets_list: list[int] = []
        cu_seqlens_list: list[int] = [0]

        total_patches = 0
        max_patches = 0
        total_align_tokens = 0
        max_align_tokens = 0

        for img in resolved:
            nh, nw = img.n_vit_h, img.n_vit_w
            expected_gh = -(-nh // r)
            expected_gw = -(-nw // r)
            align_toks = expected_gh * expected_gw
            if img.grid_h != expected_gh or img.grid_w != expected_gw:
                raise ValueError(
                    f"Aligner grid ({expected_gh}, {expected_gw}) != "
                    f"requested grid ({img.grid_h}, {img.grid_w})"
                )
            np_i = nh * nw
            n_vit_h_list.append(nh)
            n_vit_w_list.append(nw)
            patch_offsets_list.append(total_patches)
            align_offsets_list.append(total_align_tokens)

            total_patches += np_i
            if np_i > max_patches:
                max_patches = np_i
            cu_seqlens_list.append(total_patches)

            total_align_tokens += align_toks
            if align_toks > max_align_tokens:
                max_align_tokens = align_toks

        # 1. Coalesced CPU->GPU H2D transfer for raw RGB8 bytes.
        rgb_flat_gpu, byte_offsets_list = self._stage_rgb_batch_to_gpu(
            resolved, stream, release_host_inputs=release_host_inputs
        )

        # 2. Pack ALL metadata into ONE double-buffered pinned DMA (zero pageable syncs!).
        i32_payload = (
            n_vit_h_list
            + n_vit_w_list
            + patch_offsets_list
            + align_offsets_list
            + cu_seqlens_list
        )
        if extra_i32_tail:
            i32_payload.extend(extra_i32_tail)
        i64_payload = list(byte_offsets_list)
        if extra_i64_tail:
            i64_payload.extend(extra_i64_tail)

        meta_i32, meta_i64 = self._stage_metadata_to_gpu(i32_payload, i64_payload, stream)
        n_vit_h_t = meta_i32[0 * n_imgs : 1 * n_imgs]
        n_vit_w_t = meta_i32[1 * n_imgs : 2 * n_imgs]
        patch_off_t = meta_i32[2 * n_imgs : 3 * n_imgs]
        align_off_t = meta_i32[3 * n_imgs : 4 * n_imgs]
        cu_seqlens_t = meta_i32[4 * n_imgs : 5 * n_imgs + 1]
        byte_off_t = meta_i64[:n_imgs]

        # 3. Fused RGB8 -> SM90-aligned BF16 patches written directly into CUDA Graph input buf
        # when eligible, plus GPU-cached bit-exact 2D RoPE tables.
        direct_patch_buf, _ = runner.get_direct_patch_buffer(total_patches, n_imgs)
        patches_flat = rgb8_batch_to_patches_bf16(
            rgb_flat_gpu,
            byte_off_t,
            patch_off_t,
            n_vit_h_t,
            n_vit_w_t,
            total_patches=total_patches,
            max_patches_per_img=max_patches,
            patch_size=self.patch_size,
            out_cols=runner.patch_cols_padded,
            out=direct_patch_buf,
        )
        if self._gpu_rgb_done_evt is None:
            self._gpu_rgb_done_evt = torch.cuda.Event()
        self._gpu_rgb_done_evt.record(stream)
        self._last_gpu_rgb_stream = stream

        cos, sin = get_packed_rope_gpu(
            list(zip(n_vit_h_list, n_vit_w_list)),
            rope_dim=runner.rope_dim,
            rope_theta=runner.rope_theta,
            device=self.device,
        )

        # 4. Zero-allocation 32-layer ViT (replays 128-aligned CUDA Graph bucket when eligible).
        vit_hidden = runner.forward_vit_packed(
            patches_flat,
            cos,
            sin,
            cu_seqlens_t,
            max_patches,
            num_imgs=n_imgs,
        )

        # 5. Zero-allocation fused spatial merge + Aligner MLP.
        aligned = runner.forward_aligner_packed(
            vit_hidden,
            n_vit_h_t,
            n_vit_w_t,
            patch_off_t,
            align_off_t,
            total_align_tokens=total_align_tokens,
            max_align_tokens_per_img=max_align_tokens,
        )
        return aligned, meta_i32, meta_i64

    def _encode_resolved_batch_fast_cuda_local(
        self,
        resolved: list[_ResolvedImage],
        runner: FastDeepSeekV41VisionRunner,
        stream: torch.cuda.Stream,
        *,
        release_host_inputs: bool = False,
    ) -> list[torch.Tensor]:
        """Single-GPU fused path: coalesced H2D + Triton patchify/RoPE/ViT/Aligner/format."""
        self._wait_workspace_stream(stream)
        n_imgs = len(resolved)
        grid_h_list = [img.grid_h for img in resolved]
        grid_w_list = [img.grid_w for img in resolved]
        max_total_tokens = max(img.grid_h * (img.grid_w + 1) + 2 for img in resolved)

        # Pre-allocate independent per-image output tensors BEFORE metadata DMA so out_ptrs
        # ride along in the exact same single pinned H2D transfer!
        outputs = [
            torch.empty(
                (img.grid_h * (img.grid_w + 1) + 2, self.cfg.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for img in resolved
        ]
        out_ptrs_list = [t.data_ptr() for t in outputs]

        aligned, meta_i32, meta_i64 = self._encode_local_to_aligned_fast_cuda(
            resolved,
            runner,
            stream,
            extra_i32_tail=grid_h_list + grid_w_list,
            extra_i64_tail=out_ptrs_list,
            release_host_inputs=release_host_inputs,
        )

        align_off_t = meta_i32[3 * n_imgs : 4 * n_imgs]
        tail_base = 5 * n_imgs + 1
        grid_h_t = meta_i32[tail_base : tail_base + n_imgs]
        grid_w_t = meta_i32[tail_base + n_imgs : tail_base + 2 * n_imgs]
        out_ptrs_t = meta_i64[n_imgs : 2 * n_imgs]

        fused_format_images_packed(
            aligned,
            self.image_start,
            self.image_newline,
            self.image_end,
            outputs,
            align_off_t,
            grid_h_t,
            grid_w_t,
            max_total_tokens_per_img=max_total_tokens,
            out_ptrs=out_ptrs_t,
        )
        self._record_workspace_stream(stream)
        return outputs

    def _encode_resolved_batch_ddp_cuda(
        self,
        resolved: list[_ResolvedImage],
        runner: FastDeepSeekV41VisionRunner,
        stream: torch.cuda.Stream,
        pg: Any,
        tp_rank: int,
        tp_size: int,
        *,
        release_host_inputs: bool = False,
        text_stream: torch.cuda.Stream | None = None,
    ) -> list[torch.Tensor]:
        """Multi-GPU TP-DDP path: LPT partition -> local Vision -> 1 NVLink all_gather -> format."""
        if self._validate_tp_cpu_group(pg, tp_size) is None:
            return self._encode_resolved_batch_fast_cuda_local(
                resolved,
                runner,
                stream,
                release_host_inputs=release_host_inputs,
            )
        n_imgs = len(resolved)
        r = runner.downsample_ratio
        hidden_size = self.cfg.hidden_size

        with self._tp_phase("vision partition encode", gpu_pg=pg, tp_size=tp_size):
            # Wait for prior stream workspace / DDP buffers before writing align_ws.
            self._wait_workspace_stream(stream)

            # Validate grid consistency across all images before collectives.
            align_toks_per_img: list[int] = []
            for img in resolved:
                expected_gh = -(-img.n_vit_h // r)
                expected_gw = -(-img.n_vit_w // r)
                toks = expected_gh * expected_gw
                if img.grid_h != expected_gh or img.grid_w != expected_gw:
                    raise ValueError(
                        f"Aligner grid ({expected_gh}, {expected_gw}) != "
                        f"requested grid ({img.grid_h}, {img.grid_w})"
                    )
                align_toks_per_img.append(toks)

            # 1. Deterministic LPT partition (identical on all ranks, zero comm).
            rank_bins = _partition_lpt(resolved, tp_size)
            rank_align_counts = [
                sum(align_toks_per_img[i] for i in bin_i) for bin_i in rank_bins
            ]
            max_rank_tokens = max(rank_align_counts)

            # 2. Local Vision encode only on this rank's assigned images.
            local_idxs = rank_bins[tp_rank]
            local_resolved = [resolved[i] for i in local_idxs]
            local_tokens = rank_align_counts[tp_rank]

            if local_resolved:
                local_aligned, _, _ = self._encode_local_to_aligned_fast_cuda(
                    local_resolved,
                    runner,
                    stream,
                    release_host_inputs=release_host_inputs,
                )
            else:
                local_aligned = None

            # 3. Single compact NVLink all_gather_into_tensor on [max_rank_tokens, hidden_size] BF16.
            total_recv_rows = tp_size * max_rank_tokens
            if self._ddp_recv_buf is None or self._ddp_recv_buf.shape[0] < total_recv_rows:
                cap = max(total_recv_rows, 1024)
                with torch.inference_mode(False), torch.no_grad():
                    self._ddp_recv_buf = torch.empty(
                        (cap, hidden_size), dtype=torch.bfloat16, device=self.device
                    )
            self._ddp_recv_buf.record_stream(stream)
            recv_buf = self._ddp_recv_buf[:total_recv_rows]

            if local_aligned is not None and local_tokens == max_rank_tokens and local_aligned.is_contiguous():
                send_buf = local_aligned
            else:
                if self._ddp_send_buf is None or self._ddp_send_buf.shape[0] < max_rank_tokens:
                    cap_s = max(max_rank_tokens, 512)
                    with torch.inference_mode(False), torch.no_grad():
                        self._ddp_send_buf = torch.empty(
                            (cap_s, hidden_size), dtype=torch.bfloat16, device=self.device
                        )
                self._ddp_send_buf.record_stream(stream)
                send_buf = self._ddp_send_buf[:max_rank_tokens]
                if local_aligned is not None and local_tokens > 0:
                    send_buf[:local_tokens].copy_(local_aligned)
                if local_tokens < max_rank_tokens:
                    send_buf[local_tokens:].zero_()

        from . import ops as _dsv41_ops

        p2p_handle = getattr(self, "_p2p_dma_handle", -1)
        use_p2p_dma = (
            p2p_handle >= 0
            and not torch.cuda.is_current_stream_capturing()
            and _dsv41_ops.p2p_dma_ready(p2p_handle)
        )
        if use_p2p_dma:
            # Copy Engine P2P DMA + cuStreamWaitValue32 uses 0 SMs, so Vision
            # DDP all_gather never contends or deadlocks with main-stream mHC P2P.
            _dsv41_ops.p2p_dma_allgather(
                p2p_handle, send_buf.contiguous(), recv_buf
            )
        else:
            # Fallback to NCCL: order collectives with text_stream to avoid SM-occupancy deadlock.
            separate_streams = text_stream is not None and text_stream != stream
            if separate_streams:
                stream.wait_stream(text_stream)

            with _tp_protocol_guard("DDP all_gather"):
                all_gather_fn = getattr(
                    dist, "all_gather_single", dist.all_gather_into_tensor
                )
                all_gather_fn(recv_buf, send_buf, group=pg)
            if separate_streams:
                text_stream.wait_stream(stream)

        # 4. Zero-copy format directly from recv_buf into per-image tensors in original order!
        gathered_align_offs = [0] * n_imgs
        for g, bin_g in enumerate(rank_bins):
            cursor = g * max_rank_tokens
            for orig_i in bin_g:
                gathered_align_offs[orig_i] = cursor
                cursor += align_toks_per_img[orig_i]

        grid_h_list = [img.grid_h for img in resolved]
        grid_w_list = [img.grid_w for img in resolved]
        max_total_tokens = max(img.grid_h * (img.grid_w + 1) + 2 for img in resolved)

        outputs = [
            torch.empty(
                (img.grid_h * (img.grid_w + 1) + 2, hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for img in resolved
        ]
        out_ptrs_list = [t.data_ptr() for t in outputs]

        fmt_i32, fmt_i64 = self._stage_metadata_to_gpu(
            gathered_align_offs + grid_h_list + grid_w_list,
            out_ptrs_list,
            stream,
        )
        align_off_t = fmt_i32[0 * n_imgs : 1 * n_imgs]
        grid_h_t = fmt_i32[1 * n_imgs : 2 * n_imgs]
        grid_w_t = fmt_i32[2 * n_imgs : 3 * n_imgs]

        fused_format_images_packed(
            recv_buf,
            self.image_start,
            self.image_newline,
            self.image_end,
            outputs,
            align_off_t,
            grid_h_t,
            grid_w_t,
            max_total_tokens_per_img=max_total_tokens,
            out_ptrs=fmt_i64,
        )
        if self._ddp_done_evt is None:
            self._ddp_done_evt = torch.cuda.Event()
        self._ddp_done_evt.record(stream)
        self._last_ddp_stream = stream
        self._record_workspace_stream(stream)
        self.ddp_batches += 1
        return outputs

    def _encode_resolved_batch_on_stream(
        self,
        resolved: list[_ResolvedImage],
        stream: torch.cuda.Stream | None,
        *,
        release_host_inputs: bool = False,
        text_stream: torch.cuda.Stream | None = None,
    ) -> list[torch.Tensor]:
        """Encode a list of unique resolved images in one packed pass on ``stream``."""
        if not resolved:
            return []

        if self.dry_run or self.vision is None or self.aligner is None:
            outputs: list[torch.Tensor] = []
            for img in resolved:
                total_tokens = img.grid_h * (img.grid_w + 1) + 2
                mean_val = float(img.rgb_flat.float().mean().item()) / 255.0
                outputs.append(
                    torch.full(
                        (total_tokens, self.cfg.hidden_size),
                        mean_val,
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
            return outputs

        runner = self._get_fast_runner()
        if runner is not None and stream is not None:
            if self._enable_ddp and len(resolved) >= 2:
                pg, tp_rank, tp_size = _extract_pg_info(self._explicit_tp_group)
                if (
                    pg is not None
                    and tp_size > 1
                    and self._validate_tp_cpu_group(pg, tp_size) is not None
                ):
                    return self._encode_resolved_batch_ddp_cuda(
                        resolved,
                        runner,
                        stream,
                        pg,
                        tp_rank,
                        tp_size,
                        release_host_inputs=release_host_inputs,
                        text_stream=text_stream,
                    )
            return self._encode_resolved_batch_fast_cuda_local(
                resolved,
                runner,
                stream,
                release_host_inputs=release_host_inputs,
            )

        # Fallback path (CPU / non-Triton / non-BF16).
        if len(resolved) == 1:
            img = resolved[0]
            rgb_dev = img.rgb_flat.view(img.height, img.width, 3).to(
                self.device, non_blocking=True
            )
            patches, n_vit_h, n_vit_w = _rgb8_to_vit_patches(rgb_dev, self.patch_size)
            aligned = self.aligner(self.vision(patches, n_vit_h, n_vit_w), n_vit_h, n_vit_w)
            return [self._format_image(aligned, img.grid_h, img.grid_w)]

        patches_list: list[torch.Tensor] = []
        grids: list[tuple[int, int]] = []
        for img in resolved:
            rgb_dev = img.rgb_flat.view(img.height, img.width, 3).to(
                self.device, non_blocking=True
            )
            p, nh, nw = _rgb8_to_vit_patches(rgb_dev, self.patch_size)
            patches_list.append(p)
            grids.append((nh, nw))
        meta = build_packed_vit_metadata(
            grids,
            rope_dim=self.vision.rope_dim,
            rope_theta=self.vision.rope_theta,
            device=self.device,
        )
        hidden = self.vision.forward_packed(
            torch.cat(patches_list),
            meta["vit_cos"],
            meta["vit_sin"],
            meta["cu_seqlens"],
            meta["max_seqlen"],
        )
        merge = build_packed_merge_metadata(
            grids,
            self.aligner.downsample_ratio,
            device=self.device,
            dtype=hidden.dtype,
        )
        aligned = self.aligner.forward_packed(hidden, **merge)
        chunks = aligned.split([img.grid_h * img.grid_w for img in resolved])
        return [
            self._format_image(chunk, img.grid_h, img.grid_w)
            for chunk, img in zip(chunks, resolved)
        ]

    def _encode_one_on_current_stream(
        self,
        rgb8_u8: torch.Tensor,
        grid_h: int,
        grid_w: int,
    ) -> torch.Tensor:
        total_tokens = grid_h * (grid_w + 1) + 2
        if self.dry_run or self.vision is None or self.aligner is None:
            mean_val = float(rgb8_u8.float().mean().item()) / 255.0
            return torch.full(
                (total_tokens, self.cfg.hidden_size),
                mean_val,
                dtype=torch.bfloat16,
                device=self.device,
            )

        h, w, c = rgb8_u8.shape
        if c != 3 or h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"RGB8 shape {(h, w, c)} must be HxWx3 divisible by patch_size={self.patch_size}"
            )
        cur_stream = (
            torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        )
        resolved = [
            _ResolvedImage(
                media_id=b"",
                rgb_flat=rgb8_u8.contiguous().view(-1),
                width=w,
                height=h,
                n_vit_h=h // self.patch_size,
                n_vit_w=w // self.patch_size,
                grid_h=grid_h,
                grid_w=grid_w,
                byte_len=h * w * 3,
            )
        ]
        return self._encode_resolved_batch_on_stream(resolved, cur_stream)[0]

    def _format_image(
        self, aligned: torch.Tensor, grid_h: int, grid_w: int
    ) -> torch.Tensor:
        total_tokens = grid_h * (grid_w + 1) + 2
        expected_image_tokens = grid_h * grid_w
        if aligned.shape[0] != expected_image_tokens or aligned.shape[1] != self.cfg.hidden_size:
            raise ValueError(
                f"Aligner output shape {tuple(aligned.shape)} != "
                f"({expected_image_tokens}, {self.cfg.hidden_size})"
            )

        out = torch.empty(
            (total_tokens, self.cfg.hidden_size),
            dtype=aligned.dtype,
            device=self.device,
        )
        out[0].copy_(self.image_start)
        body = out[1:-1].view(grid_h, grid_w + 1, self.cfg.hidden_size)
        body[:, :grid_w].copy_(aligned.reshape(grid_h, grid_w, self.cfg.hidden_size))
        body[:, grid_w].copy_(self.image_newline)
        out[-1].copy_(self.image_end)
        return out

    @torch.inference_mode()
    def encode_media_batch(
        self,
        items: Sequence[MediaBatchItem],
        *,
        stream: torch.cuda.Stream | None = None,
        sync_on_current_stream: bool = True,
        allow_lru_eviction: bool | None = None,
    ) -> list[torch.Tensor]:
        """Encode a batch of images in ONE packed (and TP-DDP sharded if tp>1) pass.

        - Cache hits are moved to MRU and returned without re-encoding.
        - Duplicate ``media_id``s among cache misses are encoded once and shared.
        - Atomic on failure: if any item fails validation, budget check, or encoding,
          nothing from the batch is published and existing cache state is untouched.
        - Respects ``allow_lru_eviction`` and NEVER evicts pinned or active-batch entries.
        """
        outputs, _ = self._encode_media_batch_impl(
            items,
            stream=stream,
            sync_on_current_stream=sync_on_current_stream,
            allow_lru_eviction=allow_lru_eviction,
        )
        return outputs

    @torch.inference_mode()
    def prefetch_media_batch(
        self,
        items: Sequence[MediaBatchItem],
        *,
        stream: torch.cuda.Stream | None = None,
        sync_on_current_stream: bool = True,
        allow_lru_eviction: bool | None = None,
    ) -> int:
        """Encode all uncached images in ``items`` in ONE packed GPU batch into the cache.

        Returns the number of newly encoded unique images.
        """
        _, newly_encoded = self._encode_media_batch_impl(
            items,
            stream=stream,
            sync_on_current_stream=sync_on_current_stream,
            allow_lru_eviction=allow_lru_eviction,
        )
        return newly_encoded

    def _encode_media_batch_impl(
        self,
        items: Sequence[MediaBatchItem],
        *,
        stream: torch.cuda.Stream | None,
        sync_on_current_stream: bool,
        allow_lru_eviction: bool | None = None,
    ) -> tuple[list[torch.Tensor], int]:
        if not items:
            return [], 0

        self._check_residency_and_budget()
        is_cuda = self.device.type == "cuda"
        cur_stream = torch.cuda.current_stream(self.device) if is_cuda else None
        exec_stream = stream if (is_cuda and stream is not None) else cur_stream

        # Phase 1: Validate ALL items and plan budget BEFORE any cache mutation or GPU/NCCL work!
        hit_ids_in_order: list[bytes] = []
        cached_results: dict[bytes, torch.Tensor] = {}
        uncached_by_id: dict[bytes, _ResolvedImage] = {}
        batch_ids: set[bytes] = set()
        expected_incoming_bytes = 0
        overflow_op_index: int | None = None

        committed_bytes = self._cache_bytes + self._pending_reserved_bytes
        for op_idx, item in enumerate(items):
            mid = item.media_id
            batch_ids.add(mid)
            if mid in self._pending_media_ids:
                raise VisionBatchOpError(
                    op_idx,
                    f"media_id={mid.hex()} already has an in-flight encode",
                    media_id=mid,
                )
            entry = self._cache.get(mid)
            if entry is not None:
                hit_ids_in_order.append(mid)
                cached_results[mid] = entry[0]
                continue
            if mid in uncached_by_id:
                continue
            try:
                res = self._resolve_item(item, strict_byte_len=False)
                self._validate_aligner_grid(res)
            except ValueError as exc:
                raise VisionBatchOpError(op_idx, str(exc), media_id=mid) from exc
            uncached_by_id[mid] = res
            expected_incoming_bytes += self._expected_embed_bytes(res.grid_h, res.grid_w)
            if (
                overflow_op_index is None
                and committed_bytes + expected_incoming_bytes > self.max_cache_bytes
            ):
                overflow_op_index = op_idx

        planned_victims: list[bytes] = []
        if uncached_by_id:
            planned_victims = self._plan_eviction(
                expected_incoming_bytes,
                protected_ids=batch_ids,
                allow_lru=allow_lru_eviction,
                op_index=overflow_op_index,
            )

        # Phase 2: Encode uncached images (atomic: on failure, cache remains 100% untouched!).
        newly_encoded = 0
        resolved_list: list[_ResolvedImage] = []
        new_embeds: list[torch.Tensor] = []
        evt: torch.cuda.Event | None = None

        if uncached_by_id:
            resolved_list = list(uncached_by_id.values())
            try:
                if is_cuda and stream is not None and stream != cur_stream:
                    evt = torch.cuda.Event()
                    with torch.cuda.stream(stream):
                        new_embeds = self._encode_resolved_batch_on_stream(resolved_list, stream)
                        evt.record(stream)
                    if sync_on_current_stream and cur_stream is not None:
                        cur_stream.wait_event(evt)
                        evt = None
                else:
                    new_embeds = self._encode_resolved_batch_on_stream(resolved_list, exec_stream)
            except Exception:
                # Ensure any in-flight async staging reads finish before returning on error.
                if is_cuda and exec_stream is not None:
                    exec_stream.synchronize()
                raise

            # Verify exact actual tensor byte budget (guards custom stubs with non-BF16 dtypes).
            actual_incoming_bytes = sum(t.numel() * t.element_size() for t in new_embeds)
            if actual_incoming_bytes != expected_incoming_bytes:
                planned_victims = self._plan_eviction(
                    actual_incoming_bytes,
                    protected_ids=batch_ids,
                    allow_lru=allow_lru_eviction,
                    op_index=overflow_op_index,
                )

        # Phase 3: Atomic commit (evict planned unprotected victims, touch hits, publish new).
        for mid in hit_ids_in_order:
            entry = self._cache.get(mid)
            if entry is not None:
                self._cache.move_to_end(mid)
                embeds, ready_evt = entry
                if (
                    ready_evt is not None
                    and is_cuda
                    and sync_on_current_stream
                    and cur_stream is not None
                ):
                    cur_stream.wait_event(ready_evt)
                    self._cache[mid] = (embeds, None)
                cached_results[mid] = embeds

        if resolved_list:
            self._apply_evictions(planned_victims)
            for img, embeds in zip(resolved_list, new_embeds):
                nbytes = embeds.numel() * embeds.element_size()
                self._set_cache_entry(img.media_id, embeds, evt)
                self._cache_bytes += nbytes
                cached_results[img.media_id] = embeds

            newly_encoded = len(resolved_list)
            self.prefetch_count += newly_encoded
            if newly_encoded > 1:
                self.packed_batches += 1

        return [cached_results[item.media_id] for item in items], newly_encoded

    def _ensure_tp_cpu_group(self) -> Any | None:
        """Bind a CPU process group for TP failure voting independently of VMM."""
        if self.vmm.tp_cpu_group is not None:
            return self.vmm.tp_cpu_group
        explicit = self._explicit_tp_group
        if explicit is not None:
            cpu_grp = getattr(explicit, "cpu_group", None)
            if cpu_grp is not None and int(getattr(explicit, "world_size", 1)) > 1:
                self.vmm.tp_cpu_group = cpu_grp
                return cpu_grp
            return None
        try:
            from vllm.distributed.parallel_state import (
                get_tp_group,
                model_parallel_is_initialized,
            )

            if model_parallel_is_initialized():
                tpg = get_tp_group()
                if (
                    int(tpg.world_size) > 1
                    and getattr(tpg, "cpu_group", None) is not None
                ):
                    self.vmm.tp_cpu_group = tpg.cpu_group
                    return tpg.cpu_group
        except Exception:
            pass
        with _tp_protocol_guard("protocol negotiation"):
            if (
                dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
                and dist.get_backend() == "gloo"
            ):
                self.vmm.tp_cpu_group = dist.group.WORLD
                return dist.group.WORLD
        return None

    def _validate_tp_cpu_group(
        self, gpu_pg: Any | None, tp_size: int
    ) -> Any | None:
        """Return a cross-rank-agreed CPU voting group matching ``gpu_pg``."""
        if tp_size <= 1 or gpu_pg is None:
            return None
        cpu_pg = self._ensure_tp_cpu_group()
        with _tp_protocol_guard("protocol negotiation"):
            dist_ready = bool(dist.is_available() and dist.is_initialized())
        if dist_ready:
            cache_key = (id(gpu_pg), id(cpu_pg), int(tp_size))
            cached = self._tp_cpu_group_agreed.get(cache_key)
            if cached is not None:
                return cpu_pg if cached else None
            # 3-state probe: 1=valid match, 0=definite mismatch, -1=probe error.
            local_state = 0
            group_tag = 0
            if cpu_pg is not None:
                try:
                    with _tp_protocol_guard("cpu group metadata probe"):
                        backend = str(dist.get_backend(cpu_pg)).lower()
                        group_name = getattr(cpu_pg, "group_name", None)
                        if (
                            backend in ("gloo", "mpi", "fake")
                            and isinstance(group_name, str)
                            and bool(group_name)
                            and int(dist.get_world_size(group=cpu_pg)) == int(tp_size)
                        ):
                            gpu_ranks = dist.get_process_group_ranks(gpu_pg)
                            cpu_ranks = dist.get_process_group_ranks(cpu_pg)
                            if len(set(gpu_ranks)) == int(tp_size) and set(
                                gpu_ranks
                            ) == set(cpu_ranks):
                                digest = hashlib.sha256(
                                    group_name.encode("utf-8")
                                ).digest()
                                group_tag = int.from_bytes(digest[:7], "little") + 1
                                local_state = 1
                except Exception:
                    local_state = -1
                    group_tag = 0
            # Never swallow or cache failed cross-rank agreement or probe errors.
            with _tp_protocol_guard("protocol negotiation"):
                gpu_backend = str(dist.get_backend(gpu_pg)).lower()
                flag_dev = (
                    self.device
                    if gpu_backend == "nccl" and self.device.type == "cuda"
                    else torch.device("cpu")
                )
                with torch.inference_mode(False):
                    payload = torch.tensor(
                        [local_state, group_tag, -group_tag],
                        dtype=torch.int64,
                        device=flag_dev,
                    )
                    dist.all_reduce(payload, op=dist.ReduceOp.MIN, group=gpu_pg)
                    vals = payload.tolist()
            if int(vals[0]) < 0:
                raise RuntimeError("TP vision CPU group metadata probe failed")
            agreed = (
                local_state == 1
                and int(vals[0]) == 1
                and int(vals[1]) == group_tag
                and int(-vals[2]) == group_tag
            )
            self._tp_cpu_group_agreed[cache_key] = agreed
            return cpu_pg if (agreed and cpu_pg is not None) else None
        if cpu_pg is None:
            return None
        raw_backend = getattr(cpu_pg, "backend", None)
        backend = str(raw_backend).lower() if raw_backend is not None else ""
        if backend not in ("gloo", "mpi", "fake"):
            return None
        gpu_ranks = getattr(gpu_pg, "ranks", None)
        cpu_ranks = getattr(cpu_pg, "ranks", None)
        if (
            gpu_ranks is None
            or cpu_ranks is None
            or len(set(gpu_ranks)) != int(tp_size)
            or set(gpu_ranks) != set(cpu_ranks)
        ):
            return None
        return cpu_pg

    def _verified_tp_cpu_group(self) -> Any | None:
        with _tp_protocol_guard("protocol negotiation"):
            gpu_pg, _, tp_size = _extract_pg_info(self._explicit_tp_group)
            if tp_size <= 1:
                return None
            return self._validate_tp_cpu_group(gpu_pg, tp_size)

    def _has_matching_tp_cpu_group(self, tp_size: int) -> bool:
        """Return True when a member-consistent CPU voting group matches tp_size."""
        with _tp_protocol_guard("protocol negotiation"):
            gpu_pg, _, extracted_size = _extract_pg_info(self._explicit_tp_group)
            eff_size = extracted_size if extracted_size > 1 else tp_size
            if int(eff_size) != int(tp_size):
                return False
            return self._validate_tp_cpu_group(gpu_pg, tp_size) is not None

    @contextmanager
    def _guarded_vmm_phase(self, name: str):
        cm = self.vmm.tp_phase(name)
        with _tp_protocol_guard(f"phase {name}"):
            cm.__enter__()
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield
        except BaseException as exc:
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            with _tp_protocol_guard(f"phase {name}"):
                cm.__exit__(*exc_info)

    def _tp_phase(
        self,
        name: str,
        *,
        gpu_pg: Any | None = None,
        tp_size: int | None = None,
    ):
        if tp_size is not None:
            verified = self._validate_tp_cpu_group(gpu_pg, tp_size)
        else:
            verified = self._verified_tp_cpu_group()
        if verified is None:
            return nullcontext()
        return self._guarded_vmm_phase(name)

    def tp_phase_for_media(self, name: str):
        """Enter a TP agreement phase only when the Vision CPU group is verified."""
        return self._tp_phase(name)

    def _retain_pending_hits(
        self, hit_ids: Sequence[bytes]
    ) -> tuple[tuple[bytes, ...], dict[bytes, int]]:
        unique = tuple(dict.fromkeys(hit_ids))
        hit_versions: dict[bytes, int] = {}
        for mid in unique:
            hit_versions[mid] = self._cache_version_for(mid)
            self._pending_hit_refs[mid] = self._pending_hit_refs.get(mid, 0) + 1
        return unique, hit_versions

    def _release_pending_hits(
        self,
        hit_ids: Sequence[bytes],
        hit_versions: dict[bytes, int] | None = None,
    ) -> None:
        for mid in hit_ids:
            if hit_versions is not None:
                expected_ver = hit_versions.get(mid)
                if (
                    expected_ver is not None
                    and self._cache_versions.get(mid) != expected_ver
                ):
                    continue
            cnt = self._pending_hit_refs.get(mid, 0)
            if cnt <= 1:
                self._pending_hit_refs.pop(mid, None)
            else:
                self._pending_hit_refs[mid] = cnt - 1

    def _check_residency_and_budget(self) -> None:
        if not self.vision_resident:
            raise RuntimeError("vision is offloaded")
        if self.vmm.enabled and self.device.type == "cuda":
            verified_cpu = self._verified_tp_cpu_group()
            # Defer agreement until the activation transaction has succeeded.
            if verified_cpu is not None:
                with _tp_protocol_guard("budget agreement"):
                    self.max_cache_bytes = self.vmm.tp_min(self.max_cache_bytes)
            else:
                group, _, size = _extract_pg_info(self._explicit_tp_group)
                if size > 1 and group is not None:
                    with _tp_protocol_guard("budget agreement"):
                        if dist.is_available() and dist.is_initialized():
                            budget = torch.tensor(
                                self.max_cache_bytes, device=self.device
                            )
                            dist.all_reduce(
                                budget, op=dist.ReduceOp.MIN, group=group
                            )
                            self.max_cache_bytes = int(budget.item())

    def _agree_cache_misses(self, misses: dict[bytes, _ResolvedImage]) -> None:
        group = self._verified_tp_cpu_group()
        if group is None:
            return
        # The partition and gather dimensions depend on ordered cache misses.
        with self._tp_phase("vision dispatch"):
            runner = self._get_fast_runner() if misses else None
            layout = (
                self._cache_bytes,
                self._pending_reserved_bytes,
                self._enable_ddp,
                runner is not None,
                [(mid, img.grid_h, img.grid_w) for mid, img in misses.items()],
            )
            digest = hashlib.sha256(repr(layout).encode()).digest()
        with (
            _tp_protocol_guard("cache dispatch agreement"),
            torch.inference_mode(False),
        ):
            peers = [None] * dist.get_world_size(group)
            dist.all_gather_object(peers, digest, group=group)
        if any(peer != digest for peer in peers):
            raise RuntimeError("inconsistent TP vision cache or dispatch")

    def _publish_prepared_batch(
        self,
        batch_ids: list[bytes],
        resolved_list: list[_ResolvedImage],
        outputs: list[torch.Tensor],
        *,
        hit_versions: dict[bytes, int] | None = None,
    ) -> None:
        resolved_ids = {img.media_id for img in resolved_list}
        for mid in batch_ids:
            if mid in resolved_ids:
                continue
            entry = self._cache.get(mid)
            if entry is not None:
                if hit_versions is not None:
                    expected_ver = hit_versions.get(mid)
                    if (
                        expected_ver is not None
                        and self._cache_versions.get(mid) != expected_ver
                    ):
                        continue
                embeds, _ = entry
                self._cache[mid] = (embeds, None)
                self._pinned_ids.add(mid)
        for img, embeds in zip(resolved_list, outputs):
            prev = self._cache.get(img.media_id)
            if prev is not None:
                prev_t, prev_evt = prev
                if prev_evt is not None:
                    prev_evt.synchronize()
                self._cache_bytes = max(
                    0, self._cache_bytes - prev_t.numel() * prev_t.element_size()
                )
            self._set_cache_entry(img.media_id, embeds, None)
            self._pinned_ids.add(img.media_id)
            self._cache_bytes += embeds.numel() * embeds.element_size()
        self.prefetch_count += len(resolved_list)
        self.packed_batches += int(len(resolved_list) > 1)

    @torch.inference_mode()
    def start_prepare_batch(
        self,
        items: list[tuple[PrefetchMediaOp, AuxSharedBufferMapping]],
        *,
        async_stream: bool = False,
    ) -> _PendingVisionBatch | None:
        """Validate, encode, and optionally defer publication until GPU completion.

        When ``async_stream=True`` on CUDA with fast staging, copies RGB inputs out
        of shared staging on CPU, launches encoding on ``_vision_stream``, records a
        per-batch completion event, reserves cache budget, and returns a pending
        handle without publishing into ``self._cache``. Callers must retire that
        handle via :meth:`finish_prepare_batch` before advertising completion.
        """
        if not items:
            return None

        self._check_residency_and_budget()

        # Validate every reservation before encoding or publishing embeddings.
        resolved_by_id: dict[bytes, _ResolvedImage] = {}
        batch_ids: list[bytes] = []
        hit_ids: list[bytes] = []
        hit_events: list[Any] = []
        seen_hit_evts: set[int] = set()
        required = 0
        overflow_op_index: int | None = None
        committed_bytes = self._cache_bytes + self._pending_reserved_bytes

        with self._tp_phase("vision reservation"):
            for op_idx, (op, buf) in enumerate(items):
                batch_ids.append(op.media_id)
                if op.media_id in self._pending_media_ids:
                    raise VisionBatchOpError(
                        op_idx,
                        f"media_id={op.media_id.hex()} already has an in-flight encode",
                        media_id=op.media_id,
                    )
                cached = self._cache.get(op.media_id)
                if cached is not None:
                    hit_ids.append(op.media_id)
                    _, cached_evt = cached
                    if cached_evt is not None and id(cached_evt) not in seen_hit_evts:
                        seen_hit_evts.add(id(cached_evt))
                        hit_events.append(cached_evt)
                    continue
                if op.media_id in resolved_by_id:
                    continue
                batch_item = MediaBatchItem.from_prefetch_op(op, buf)
                try:
                    res = self._resolve_item(batch_item, strict_byte_len=True)
                    self._validate_aligner_grid(res)
                except ValueError as exc:
                    raise VisionBatchOpError(op_idx, str(exc), media_id=op.media_id) from exc
                resolved_by_id[op.media_id] = res
                required += self._expected_embed_bytes(op.grid_h, op.grid_w)
                if (
                    overflow_op_index is None
                    and required + committed_bytes > self.max_cache_bytes
                ):
                    overflow_op_index = op_idx

            # Resident embeddings are reserved until an explicit EvictMedia (never auto-evict!).
            if required + committed_bytes > self.max_cache_bytes:
                raise MediaCacheFullError(
                    f"vision embedding budget exhausted: required={required}B + "
                    f"cached={committed_bytes}B > max={self.max_cache_bytes}B",
                    required_bytes=required,
                    cached_bytes=committed_bytes,
                    max_cache_bytes=self.max_cache_bytes,
                    pinned_bytes=self._pinned_cache_bytes(),
                    op_index=overflow_op_index,
                )
        self._agree_cache_misses(resolved_by_id)
        if not resolved_by_id:
            _, _, tp_size = _extract_pg_info(self._explicit_tp_group)
            verified_cpu = self._verified_tp_cpu_group()
            any_hit_events = bool(hit_events)
            if verified_cpu is not None:
                with _tp_protocol_guard("cache hit event agreement"):
                    any_hit_events = bool(-self.vmm.tp_min(-int(any_hit_events)))
            elif tp_size > 1 and async_stream:
                # Without a verified CPU voting group, return pending on all ranks
                # deterministically so async kickoff receipts never diverge.
                any_hit_events = True
            if any_hit_events:
                if async_stream:
                    retained_hits, hit_versions = self._retain_pending_hits(hit_ids)
                    return _PendingVisionBatch(
                        batch_ids=batch_ids,
                        resolved_list=[],
                        outputs=[],
                        ready_evt=None,
                        exec_stream=None,
                        reserved_bytes=0,
                        wait_events=tuple(hit_events),
                        hit_ids=retained_hits,
                        hit_versions=hit_versions,
                        generation=self._cache_generation,
                    )
                with self._tp_phase("vision completion"):
                    for ev in hit_events:
                        ev.synchronize()
            # Pin already-cached entries referenced by this reservation round.
            for mid in batch_ids:
                entry = self._cache.get(mid)
                if entry is not None:
                    self._cache[mid] = (entry[0], None)
                    self._pinned_ids.add(mid)
            return None
        if not self.dry_run and (self.vision is None or self.aligner is None):
            raise ValueError("vision tower unavailable")

        # Phase 2: Encode on the dedicated Vision stream (never stall compute stream).
        resolved_list = list(resolved_by_id.values())
        is_cuda = self.device.type == "cuda"
        exec_stream = (
            self._vision_stream
            if (is_cuda and self._vision_stream is not None)
            else (torch.cuda.current_stream(self.device) if is_cuda else None)
        )
        # Only defer completion when fast CUDA staging copied RGB bytes out of
        # caller staging on CPU; fallback paths sync exec_stream immediately.
        use_async_event = bool(
            async_stream
            and is_cuda
            and exec_stream is not None
            and (self.dry_run or self._get_fast_runner() is not None)
        )
        ready_evt: torch.cuda.Event | None = None
        with self._tp_phase("vision publication"):
            try:
                if exec_stream is not None:
                    text_stream = torch.cuda.current_stream(self.device)
                    with torch.cuda.stream(exec_stream):
                        outputs = self._encode_resolved_batch_on_stream(
                            resolved_list,
                            exec_stream,
                            release_host_inputs=use_async_event,
                            text_stream=text_stream,
                        )
                        if use_async_event:
                            ready_evt = torch.cuda.Event()
                            ready_evt.record(exec_stream)
                else:
                    outputs = self._encode_resolved_batch_on_stream(
                        resolved_list, None, release_host_inputs=False
                    )
            except BaseException:
                if exec_stream is not None:
                    exec_stream.synchronize()
                raise
            if not use_async_event:
                if exec_stream is not None:
                    exec_stream.synchronize()
                for ev in hit_events:
                    ev.synchronize()

        if use_async_event:
            reserved_bytes = sum(t.numel() * t.element_size() for t in outputs)
            self._pending_reserved_bytes += reserved_bytes
            for img in resolved_list:
                self._pending_media_ids.add(img.media_id)
            retained_hits, hit_versions = self._retain_pending_hits(hit_ids)
            return _PendingVisionBatch(
                batch_ids=batch_ids,
                resolved_list=resolved_list,
                outputs=outputs,
                ready_evt=ready_evt,
                exec_stream=exec_stream,
                reserved_bytes=reserved_bytes,
                wait_events=tuple(hit_events),
                hit_ids=retained_hits,
                hit_versions=hit_versions,
                generation=self._cache_generation,
            )

        # Phase 3: Atomic publish + pin all retained media_ids.
        self._publish_prepared_batch(batch_ids, resolved_list, outputs)
        return None

    @torch.inference_mode()
    def finish_prepare_batch(
        self,
        pending: _PendingVisionBatch,
        *,
        cancel: bool = False,
    ) -> None:
        """Synchronize an async Vision batch across TP ranks and commit or discard."""
        if pending.finished:
            return
        try:
            with self._tp_phase("vision completion"):
                try:
                    pending.wait_ready()
                    if pending.sync_error is not None:
                        raise pending.sync_error
                finally:
                    pending.finished = True
                    if pending.generation == self._cache_generation:
                        self._pending_reserved_bytes = max(
                            0, self._pending_reserved_bytes - pending.reserved_bytes
                        )
                        for img in pending.resolved_list:
                            self._pending_media_ids.discard(img.media_id)
                        self._release_pending_hits(
                            pending.hit_ids, pending.hit_versions
                        )
        except BaseException:
            if not pending.finished:
                with suppress(BaseException):
                    self.abort_prepare_batch_local(pending)
            pending.outputs.clear()
            raise
        if cancel or pending.generation != self._cache_generation:
            pending.outputs.clear()
            return
        self._publish_prepared_batch(
            pending.batch_ids,
            pending.resolved_list,
            pending.outputs,
            hit_versions=pending.hit_versions,
        )
        pending.outputs.clear()

    def abort_prepare_batch_local(self, pending: _PendingVisionBatch) -> None:
        """Release a pending Vision batch locally without entering any TP collective."""
        if pending.finished:
            return
        pending.finished = True
        pending.outputs.clear()
        if pending.generation != self._cache_generation:
            return
        self._pending_reserved_bytes = max(
            0, self._pending_reserved_bytes - pending.reserved_bytes
        )
        for img in pending.resolved_list:
            self._pending_media_ids.discard(img.media_id)
        self._release_pending_hits(pending.hit_ids, pending.hit_versions)

    @torch.inference_mode()
    def prepare_batch(
        self,
        items: list[tuple[PrefetchMediaOp, AuxSharedBufferMapping]],
    ) -> None:
        """Complete one packed (and TP-DDP sharded when tp>1) Vision round."""
        self.start_prepare_batch(items, async_stream=False)

    @torch.inference_mode()
    def prefetch_media(
        self,
        media_id: bytes,
        staging: AuxSharedBufferMapping,
        *,
        offset: int,
        byte_len: int,
        width: int,
        height: int,
        grid_h: int,
        grid_w: int,
        allow_lru_eviction: bool | None = None,
    ) -> None:
        """Asynchronously encode preprocessed RGB8 pixels into the bounded GPU cache."""
        if not self.vision_resident:
            raise RuntimeError("vision is offloaded")
        if media_id in self._pending_media_ids:
            raise ValueError(
                f"media_id={media_id.hex()} already has an in-flight encode"
            )
        if media_id in self._cache:
            self._cache.move_to_end(media_id)
            return
        expected_bytes = width * height * 3
        if expected_bytes <= 0 or grid_h <= 0 or grid_w <= 0:
            raise ValueError("invalid vision input geometry")
        if byte_len < expected_bytes:
            raise ValueError(
                f"PrefetchMedia byte_len {byte_len} < width*height*3 ({expected_bytes})"
            )
        if not self.dry_run and (height % self.patch_size != 0 or width % self.patch_size != 0):
            raise ValueError(
                f"RGB8 shape {(height, width, 3)} must be HxWx3 divisible by patch_size={self.patch_size}"
            )
        buf = staging.uint8_tensor()
        if offset < 0 or offset + expected_bytes > buf.numel():
            raise ValueError("invalid vision input range")

        expected_embed_bytes = self._expected_embed_bytes(grid_h, grid_w)
        planned_victims = self._plan_eviction(
            expected_embed_bytes, allow_lru=allow_lru_eviction
        )

        rgb_cpu = buf[offset : offset + expected_bytes].view(height, width, 3)

        if self._vision_stream is not None:
            evt = torch.cuda.Event()
            with torch.cuda.stream(self._vision_stream):
                embeds = self._encode_one_on_current_stream(rgb_cpu, grid_h, grid_w)
                evt.record(self._vision_stream)
        else:
            evt = None
            embeds = self._encode_one_on_current_stream(rgb_cpu, grid_h, grid_w)

        nbytes = embeds.numel() * embeds.element_size()
        if nbytes != expected_embed_bytes:
            planned_victims = self._plan_eviction(nbytes, allow_lru=allow_lru_eviction)
        self._apply_evictions(planned_victims)
        self._set_cache_entry(media_id, embeds, evt)
        self._cache_bytes += nbytes
        self.prefetch_count += 1

    @torch.inference_mode()
    def export_embedding(self, media_id: bytes, rows: int) -> bytes:
        """Read all rows so split images keep their original row coordinates."""
        if not self.vision_resident or media_id not in self._cache:
            raise ValueError("source embedding unavailable")
        tensor, ready = self._cache[media_id]
        if tensor.dtype != torch.bfloat16 or tensor.shape != (rows, self.cfg.hidden_size):
            raise ValueError("incompatible vision embedding")
        if ready is not None:
            torch.cuda.current_stream(self.device).wait_event(ready)
        return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()

    @torch.inference_mode()
    def install_embeddings(self, items, undo):
        """Admit one rank's immutable rows with the slot transaction."""
        if not self.vision_resident:
            raise ValueError("vision is offloaded")
        # Independent rank checks must not enter a collective on local failure.
        remaining = self.max_cache_bytes - (
            self._cache_bytes + self._pending_reserved_bytes
        )
        for mid, rows, raw in items:
            if mid in self._pending_media_ids:
                raise ValueError(
                    f"media_id={mid.hex()} already has an in-flight encode"
                )
            if mid in self._cache:
                if self.export_embedding(mid, rows) != raw:
                    raise ValueError("resident embedding mismatch")
            else:
                remaining -= len(raw)
                if remaining < 0:
                    raise ValueError("embedding cache is full")

        for mid, rows, raw in items:
            if mid not in self._cache:
                value = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                tensor = value.reshape(rows, self.cfg.hidden_size).to(self.device)
                undo.callback(self.evict_media, mid)
                self._set_cache_entry(mid, tensor, None)
                self._cache_bytes += len(raw)
            if mid not in self._pinned_ids:
                undo.callback(self._pinned_ids.discard, mid)
                self._pinned_ids.add(mid)

    def evict_media(self, media_id: bytes) -> bool:
        self._pinned_ids.discard(media_id)
        self._cache_versions.pop(media_id, None)
        self._pending_hit_refs.pop(media_id, None)
        entry = self._cache.pop(media_id, None)
        if entry is None:
            return False
        tensor, ready_evt = entry
        self._cache_bytes = max(
            0, self._cache_bytes - tensor.numel() * tensor.element_size()
        )
        self.evict_count += 1
        if ready_evt is not None:
            ready_evt.synchronize()
        return True

    def has_media(self, media_id: bytes) -> bool:
        return media_id in self._cache

    def validate_spans(self, spans: list[MediaSpanRef], token_count: int) -> list[bytes]:
        """Return any ``media_id``s missing from cache or whose span exceeds bounds."""
        invalid: list[bytes] = []
        for sp in spans:
            entry = self._cache.get(sp.media_id)
            if entry is None:
                invalid.append(sp.media_id)
                continue
            embeds, _ = entry
            if (
                sp.token_len < 0
                or sp.token_offset < 0
                or sp.embed_offset < 0
                or sp.token_offset + sp.token_len > token_count
                or sp.embed_offset + sp.token_len > embeds.shape[0]
            ):
                invalid.append(sp.media_id)
        return invalid

    def inject_embeddings(
        self,
        hidden_states: torch.Tensor,
        member_spans: list[list[MediaSpanRef]],
        query_start_loc_cpu: list[int],
    ) -> torch.Tensor:
        """Scatter cached image embeddings into Prefill/ChunkedPrefill ``hidden_states``.

        Atomically validates all spans (cache presence + embed/hidden bounds) before mutating
        ``hidden_states`` or LRU state.
        """
        if not any(member_spans):
            return hidden_states
        out = hidden_states
        total_out_rows = out.shape[0]
        is_cuda = self.device.type == "cuda" and out.is_cuda
        cur_stream = torch.cuda.current_stream(self.device) if is_cuda else None

        # Phase 1: Validate ALL spans atomically before mutating out or cache LRU!
        starts = query_start_loc_cpu
        if len(starts) == len(member_spans):
            starts = [*starts, total_out_rows]
        if (
            len(starts) != len(member_spans) + 1
            or starts[0] < 0
            or starts[-1] > total_out_rows
            or any(a > b for a, b in zip(starts, starts[1:]))
        ):
            raise ValueError("Out-of-bounds media query offsets")
        validated: list[tuple[bytes, torch.Tensor, torch.cuda.Event | None, int, int, int]] = []
        for m_idx, spans in enumerate(member_spans):
            if not spans:
                continue
            q0, q1 = starts[m_idx], starts[m_idx + 1]
            for sp in spans:
                entry = self._cache.get(sp.media_id)
                if entry is None:
                    raise MediaCacheMissError(sp.media_id)
                embeds, ready_evt = entry
                if (
                    sp.token_len < 0
                    or sp.embed_offset < 0
                    or sp.token_offset < 0
                    or sp.embed_offset + sp.token_len > embeds.shape[0]
                    or q0 + sp.token_offset + sp.token_len > q1
                ):
                    raise ValueError(
                        f"Out-of-bounds media span for media_id={sp.media_id.hex()}: "
                        f"token_offset={sp.token_offset}, embed_offset={sp.embed_offset}, "
                        f"token_len={sp.token_len}, embed_rows={embeds.shape[0]}, "
                        f"q0={q0}, q1={q1}, out_rows={total_out_rows}"
                    )
                validated.append(
                    (sp.media_id, embeds, ready_evt, sp.embed_offset, q0 + sp.token_offset, sp.token_len)
                )

        # Phase 2: Commit LRU updates, stream waits, and build scatter list.
        resolved_spans: list[tuple[torch.Tensor, int, int, int]] = []
        for mid, embeds, ready_evt, src0, dst0, tlen in validated:
            self._cache.move_to_end(mid)
            if ready_evt is not None and cur_stream is not None:
                cur_stream.wait_event(ready_evt)
                if ready_evt.query():
                    self._cache[mid] = (embeds, None)
            if cur_stream is not None:
                embeds.record_stream(cur_stream)
            self.cache_hits += 1
            if tlen > 0:
                resolved_spans.append((embeds, src0, dst0, tlen))

        if not resolved_spans:
            return out

        # Single-launch Triton scatter when injecting >= 8 spans on CUDA BF16 row-major tensor
        # using pinned DMA metadata (zero pageable sync).
        if (
            len(resolved_spans) >= 8
            and is_cuda
            and cur_stream is not None
            and has_triton_vision_kernels()
            and out.dtype == torch.bfloat16
            and out.stride(1) == 1
            and all(
                emb.dtype == torch.bfloat16 and emb.is_contiguous() and emb.shape[1] == out.shape[1]
                for emb, _, _, _ in resolved_spans
            )
        ):
            row_bytes = out.shape[1] * out.element_size()
            src_ptrs = [emb.data_ptr() + src0 * row_bytes for emb, src0, _, _ in resolved_spans]
            dst_rows = [dst0 for _, _, dst0, _ in resolved_spans]
            span_lens = [tlen for _, _, _, tlen in resolved_spans]
            # The encoder can reuse its metadata on another stream while this
            # scatter still dereferences the embedding pointers.
            meta_i64_gpu = torch.tensor(
                src_ptrs + dst_rows + span_lens, dtype=torch.int64, pin_memory=True
            ).to(out.device, non_blocking=True)
            fused_scatter_rows(
                out, src_ptrs, dst_rows, span_lens, max(span_lens), meta_i64_gpu=meta_i64_gpu
            )
            return out

        for embeds, src0, dst0, tlen in resolved_spans:
            out[dst0 : dst0 + tlen].copy_(embeds[src0 : src0 + tlen])
        return out

    def stats(self) -> dict[str, Any]:
        runner = self._fast_runner
        runner_ws = runner.workspace_bytes() if runner is not None else 0
        return {
            "cached_items": len(self._cache),
            "cached_bytes": self._cache_bytes,
            "pinned_items": len(self._pinned_ids),
            "max_cache_bytes": self.max_cache_bytes,
            "vision_precision": self._vision_precision,
            "prefetch_count": self.prefetch_count,
            "packed_batches": self.packed_batches,
            "ddp_batches": self.ddp_batches,
            "evict_count": self.evict_count,
            "cache_hits": self.cache_hits,
            "captured_graph_buckets": runner.captured_graph_buckets() if runner is not None else [],
            "workspace_bytes": runner_ws + self._staging_gpu_bytes(),
            "graph_replays": runner.graph_replays if runner is not None else 0,
            "eager_fallbacks": runner.eager_fallbacks if runner is not None else 0,
        }

    def clear(self) -> None:
        self._cache_generation += 1
        self._cache.clear()
        self._cache_versions.clear()
        self._pinned_ids.clear()
        self._cache_bytes = 0
        self._pending_reserved_bytes = 0
        self._pending_media_ids.clear()
        self._pending_hit_refs.clear()
