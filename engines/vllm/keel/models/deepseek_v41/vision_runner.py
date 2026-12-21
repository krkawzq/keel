# SPDX-License-Identifier: Apache-2.0
"""Packed ViT and Aligner execution with CUDA Graph buckets and optional FP8."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from vllm.keel.runtime.vmm_offload import CaptureCleanupError, RoleVmmManager

from .vision_kernels import (
    _DEFAULT_GRAPH_BUCKETS,
    _HAS_TRITON,
    _linear_bf16_out,
    _linear_layer_bf16,
    _quantize_weight_per_channel_fp8,
    dynamic_per_token_fp8_quant,
    fused_add_rmsnorm_bf16,
    fused_add_rmsnorm_fp8_quant,
    fused_qkv_rope_inplace,
    fused_silu_and_mul_bf16,
    fused_silu_and_mul_fp8_quant,
    fused_spatial_merge_packed,
    gelu_bf16_inplace,
    has_fp8_vision_support,
    rmsnorm_bf16,
    rmsnorm_fp8_quant,
)


class FastDeepSeekV41VisionRunner:
    """Packed ViT and Aligner runner with CUDA Graphs and optional FP8.

    Operates directly on replicated ``KeelReplicatedViT`` / ``DeepseekV4ViT`` and
    ``KeelReplicatedAligner`` / ``DeepseekV4Aligner`` parameter modules.
    """

    DEFAULT_GRAPH_BUCKETS = _DEFAULT_GRAPH_BUCKETS
    MAX_GRAPH_IMAGES: int = 64

    def __init__(
        self,
        vision: Any,
        aligner: Any,
        *,
        device: torch.device,
        enable_cuda_graphs: bool = True,
        precision: str = "bf16",
        fp8_fast_accum: bool = True,
        vmm: RoleVmmManager | None = None,
    ) -> None:
        self.vision = vision
        self.vmm = vmm or RoleVmmManager(enabled=False)
        self.vision_resident = True
        self.aligner = aligner
        self.device = device
        prec = str(precision).lower().strip()
        if prec not in ("bf16", "fp8"):
            raise ValueError(f"Unsupported vision precision {precision!r}; expected 'bf16' or 'fp8'")
        self.precision: str = prec if (prec == "bf16" or has_fp8_vision_support(device)) else "bf16"
        self.fp8_fast_accum: bool = bool(fp8_fast_accum)

        blk0 = vision.blocks[0]
        attn0 = blk0.attn
        self.n_heads: int = int(attn0.n_heads)
        self.head_dim: int = int(attn0.head_dim)
        self.hidden_dim: int = int(attn0.hidden_size)
        self.inter_dim: int = int(blk0.mlp.w2.weight.shape[1])
        self.rope_dim: int = int(vision.rope_dim)
        self.rope_theta: float = float(vision.rope_theta)
        self.tp_size: int = int(getattr(attn0, "tp_size", 1))
        self.use_direct_linear: bool = self.tp_size == 1
        self.downsample_ratio: int = int(aligner.downsample_ratio)

        # Compute softmax scale & FA3 availability directly (works for both Replicated & vLLM MMEncoderAttention).
        attn_impl = getattr(attn0, "attn", None)
        if attn_impl is not None and hasattr(attn_impl, "scale"):
            self.softmax_scale: float = float(attn_impl.scale)
            self.fa_version: int | None = getattr(attn_impl, "_fa_version", None)
            self.is_flash_attn: bool = bool(getattr(attn_impl, "is_flash_attn_backend", False))
        else:
            self.softmax_scale = float(self.head_dim**-0.5)
            self.fa_version = None
            self.is_flash_attn = device.type == "cuda"

        self._fa_varlen_func: Any = None
        if self.is_flash_attn and device.type == "cuda":
            try:
                from vllm.v1.attention.backends.fa_utils import (
                    flash_attn_varlen_func,
                    get_flash_attn_version,
                )

                self._fa_varlen_func = flash_attn_varlen_func
                if self.fa_version is None:
                    self.fa_version = get_flash_attn_version()
            except Exception:
                self._fa_varlen_func = None

        # SM90-aligned patch_embed input width (e.g. 588 -> 608, 4.2x faster patch_embed GEMM).
        raw_pp3 = int(vision.patch_embed.proj.weight.shape[1])
        self.raw_patch_cols: int = raw_pp3
        self.patch_cols_padded: int = (
            ((raw_pp3 + 31) // 32) * 32 if (self.use_direct_linear and raw_pp3 % 16 != 0) else raw_pp3
        )
        self._patch_weight_padded: torch.Tensor | None = None
        self._patch_weight_src_ptr: int = 0

        # Lazy FP8 per-channel quantized weights (zero extra checkpoint files).
        self._fp8_weights: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None
        self._fp8_weight_src_ptr: int = 0

        # Reusable eager workspace (zero per-layer allocations!).
        self._eager_ws_cap: int = 0
        self._eager_ws: dict[str, torch.Tensor] = {}

        # Reusable aligner workspace.
        self._align_ws_cap: int = 0
        self._align_ws: dict[str, torch.Tensor] = {}

        self.enable_cuda_graphs: bool = (
            enable_cuda_graphs
            and _HAS_TRITON
            and device.type == "cuda"
            and self._fa_varlen_func is not None
            and self.tp_size == 1
        )
        self._graph_buckets: tuple[int, ...] = self.DEFAULT_GRAPH_BUCKETS
        self._graph_pool: Any = None
        self._capture_stream: torch.cuda.Stream | None = None
        self._graph_ws_cap: int = 0
        self._graph_ws: dict[str, torch.Tensor] | None = None
        self._graphs: dict[int, dict[str, Any]] = {}
        self._graph_failed: set[int] = set()
        self.graph_replays: int = 0
        self.eager_fallbacks: int = 0

    def captured_graph_buckets(self) -> list[int]:
        """Return sorted list of currently captured CUDA Graph patch buckets."""
        return sorted(self._graphs.keys())

    def workspace_bytes(self) -> int:
        """Return total GPU bytes held in runner workspaces and cached padded/FP8 weights."""
        total = 0
        for ws in (self._graph_ws, self._eager_ws, self._align_ws):
            if ws:
                for t in ws.values():
                    total += t.numel() * t.element_size()
        if self._patch_weight_padded is not None:
            total += self._patch_weight_padded.numel() * self._patch_weight_padded.element_size()
        if self._fp8_weights is not None:
            for wf8, sc in self._fp8_weights.values():
                total += wf8.numel() * wf8.element_size() + sc.numel() * sc.element_size()
        return total

    def invalidate_weight_caches(self) -> None:
        self._patch_weight_padded = None
        self._patch_weight_src_ptr = 0
        self._fp8_weights = None
        self._fp8_weight_src_ptr = 0
        self._graphs.clear()
        self._graph_failed.clear()

    def offload_to_host(self):
        if not self.vmm.enabled:
            return
        self.vmm.fence_offload()
        self.vision_resident = False
        for entry in self._graphs.values():
            entry["graph"].offload()
        self._eager_ws.clear()
        self._align_ws.clear()
        self._eager_ws_cap = self._align_ws_cap = 0
        self.vmm.sleep_tag("vision_graph")

    @torch.no_grad()
    def reload_from_host(self, stream=None):
        if self.vmm.wake_tag("vision_graph") and self._graph_ws is not None:
            # Padded patches and rotary rows can be read beyond the live prefix.
            for name, tensor in self._graph_ws.items():
                tensor.fill_(1 if name in ("cos_in", "fp8_scale") else 0)
        if (
            self.vmm.enabled
            and not self.vmm._defer_instantiate
            and not self.vmm.lazy_graph_reload
        ):
            for entry in self._graphs.values():
                entry["graph"].reload(stream)
        self.vision_resident = True

    def _get_patch_embed_weight(self) -> torch.Tensor:
        w = self.vision.patch_embed.proj.weight
        if self.patch_cols_padded == self.raw_patch_cols:
            return w
        ptr = int(w.data_ptr())
        if self._patch_weight_padded is None or self._patch_weight_src_ptr != ptr:
            with (
                self.vmm.use_pool("vision_weights"),
                torch.inference_mode(False), torch.no_grad(),
            ):
                wp = torch.zeros(
                    (w.shape[0], self.patch_cols_padded),
                    dtype=w.dtype,
                    device=w.device,
                )
                wp[:, : self.raw_patch_cols].copy_(w)
            self._patch_weight_padded = wp
            self._patch_weight_src_ptr = ptr
        return self._patch_weight_padded

    def _get_fp8_weights(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        w0_ptr = int(self.vision.blocks[0].attn.wqkv.weight.data_ptr())
        if self._fp8_weights is not None and self._fp8_weight_src_ptr == w0_ptr:
            return self._fp8_weights
        with (
            self.vmm.use_pool("vision_weights"),
            torch.inference_mode(False), torch.no_grad(),
        ):
            cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
            for i, blk in enumerate(self.vision.blocks):
                cache[f"b{i}.wqkv"] = _quantize_weight_per_channel_fp8(blk.attn.wqkv.weight)
                cache[f"b{i}.wo"] = _quantize_weight_per_channel_fp8(blk.attn.wo.weight)
                cache[f"b{i}.w1"] = _quantize_weight_per_channel_fp8(blk.mlp.w1.weight)
                cache[f"b{i}.w2"] = _quantize_weight_per_channel_fp8(blk.mlp.w2.weight)
            cache["al.w1"] = _quantize_weight_per_channel_fp8(self.aligner.w1.weight)
            cache["al.w2"] = _quantize_weight_per_channel_fp8(self.aligner.w2.weight)
        self._fp8_weights = cache
        self._fp8_weight_src_ptr = w0_ptr
        return cache

    def _alloc_vit_workspace(self, cap: int, *, include_inputs: bool) -> dict[str, torch.Tensor]:
        """Allocate zero-initialized, alias-minimized ViT workspace buffers for ``cap`` patches.

        Zero-initialization guarantees CUDA caching-allocator garbage/NaN can never appear in
        padded tail rows ``[total_patches:n_pad]`` even on the very first run or graph capture.
        Allocated outside InferenceMode so callers outside ``torch.inference_mode()`` can safely
        reuse workspace buffers in-place.
        """
        dev = self.device
        h_dim = self.hidden_dim
        n_heads = self.n_heads
        head_dim = self.head_dim
        inter = self.inter_dim
        with torch.inference_mode(False), torch.no_grad():
            ws: dict[str, torch.Tensor] = {
                "x_buf": torch.zeros((cap, h_dim), dtype=torch.bfloat16, device=dev),
                "norm_buf": torch.zeros((cap, h_dim), dtype=torch.bfloat16, device=dev),
                "attn_out_buf": torch.zeros((cap, n_heads, head_dim), dtype=torch.bfloat16, device=dev),
                # Shared wide buffer: aliases qkv [cap, 3*h_dim] and gate_up [cap, 2*inter] (never live simultaneously).
                "wide_buf": torch.zeros(
                    cap * max(3 * h_dim, 2 * inter), dtype=torch.bfloat16, device=dev
                ),
                # Shared mid buffer: aliases act_buf [cap, inter] and proj_buf [cap, h_dim] (never live simultaneously).
                "mid_buf": torch.zeros(cap * max(inter, h_dim), dtype=torch.bfloat16, device=dev),
                "out_buf": torch.zeros((cap, h_dim), dtype=torch.bfloat16, device=dev),
            }
            if include_inputs:
                ws["patches_in"] = torch.zeros(
                    (cap, self.patch_cols_padded), dtype=torch.bfloat16, device=dev
                )
                ws["cos_in"] = torch.ones((cap, self.rope_dim), dtype=torch.float32, device=dev)
                ws["sin_in"] = torch.zeros((cap, self.rope_dim), dtype=torch.float32, device=dev)
                ws["cu_in"] = torch.zeros(
                    self.MAX_GRAPH_IMAGES + 1, dtype=torch.int32, device=dev
                )
            if self.precision == "fp8":
                ws["fp8_a"] = torch.zeros((cap, h_dim), dtype=torch.float8_e4m3fn, device=dev)
                ws["fp8_act"] = torch.zeros((cap, inter), dtype=torch.float8_e4m3fn, device=dev)
                ws["fp8_scale"] = torch.ones((cap, 1), dtype=torch.float32, device=dev)
        return ws

    def _get_eager_workspace(self, n_pad: int) -> dict[str, torch.Tensor]:
        if self._eager_ws_cap < n_pad:
            # Grow with a small headroom to avoid churn across similar sizes.
            cap = max(n_pad, ((n_pad + 127) // 128) * 128)
            ws = self._alloc_vit_workspace(cap, include_inputs=False)
            with torch.inference_mode(False), torch.no_grad():
                ws["patches_pad"] = torch.zeros(
                    (cap, self.patch_cols_padded), dtype=torch.bfloat16, device=self.device
                )
                ws["cos_pad"] = torch.ones(
                    (cap, self.rope_dim), dtype=torch.float32, device=self.device
                )
                ws["sin_pad"] = torch.zeros(
                    (cap, self.rope_dim), dtype=torch.float32, device=self.device
                )
            # Keep the long-lived scratch bounded. Large batches borrow blocks
            # from the stream allocator so text Prefill can reuse them.
            if cap > self.DEFAULT_GRAPH_BUCKETS[-1]:
                return ws
            self._eager_ws = ws
            self._eager_ws_cap = cap
        return self._eager_ws

    def _get_graph_workspace(self, min_cap: int | None = None) -> dict[str, torch.Tensor]:
        if not self.vision_resident:
            raise RuntimeError("vision graph is offloaded")
        needed = max(self._graph_buckets) if self._graph_buckets else 0
        if min_cap is not None:
            needed = max(needed, int(min_cap))
        if self._graph_ws is None or self._graph_ws_cap < needed:
            # Captured graphs bind to fixed workspace addresses.
            if self._graphs:
                self._graphs.clear()
                self._graph_failed.clear()
            with self.vmm.use_pool("vision_graph"):
                self._graph_ws = self._alloc_vit_workspace(needed, include_inputs=True)
            self._graph_ws_cap = needed
        return self._graph_ws

    def _get_aligner_workspace(self, m: int) -> dict[str, torch.Tensor]:
        if self._align_ws_cap < m:
            cap = max(m, 512)
            in_dim = self.hidden_dim * (self.downsample_ratio**2)
            out_dim = int(self.aligner.w2.weight.shape[0])
            hid_dim = int(self.aligner.w1.weight.shape[0])
            with torch.inference_mode(False), torch.no_grad():
                ws: dict[str, torch.Tensor] = {
                    "merged": torch.zeros((cap, in_dim), dtype=torch.bfloat16, device=self.device),
                    "h1": torch.zeros((cap, hid_dim), dtype=torch.bfloat16, device=self.device),
                    "out": torch.zeros((cap, out_dim), dtype=torch.bfloat16, device=self.device),
                }
                if self.precision == "fp8":
                    ws["merged_f8"] = torch.zeros(
                        (cap, in_dim), dtype=torch.float8_e4m3fn, device=self.device
                    )
                    ws["h1_f8"] = torch.zeros(
                        (cap, hid_dim), dtype=torch.float8_e4m3fn, device=self.device
                    )
                    ws["scale"] = torch.ones((cap, 1), dtype=torch.float32, device=self.device)
            if cap * self.downsample_ratio**2 > self.DEFAULT_GRAPH_BUCKETS[-1]:
                return ws
            self._align_ws = ws
            self._align_ws_cap = cap
        return self._align_ws

    def _run_vit_core_bf16(
        self,
        patches_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        ws: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Zero-allocation 32-layer BF16 ViT core (safe for both eager and CUDA Graph)."""
        n = patches_flat.shape[0]
        h_dim = self.hidden_dim
        inter = self.inter_dim
        direct = self.use_direct_linear

        x = ws["x_buf"][:n]
        norm_buf = ws["norm_buf"][:n]
        attn_out_buf = ws["attn_out_buf"][:n]
        qkv_buf = ws["wide_buf"][: n * 3 * h_dim].view(n, 3 * h_dim)
        gate_up_buf = ws["wide_buf"][: n * 2 * inter].view(n, 2 * inter)
        act_buf = ws["mid_buf"][: n * inter].view(n, inter)
        # proj_buf aliases wide_buf (never mid_buf!) because w2 reads act_buf (mid_buf) into proj_buf.
        proj_buf = ws["wide_buf"][: n * h_dim].view(n, h_dim)
        final_out_buf = ws["out_buf"][:n]

        if direct:
            _linear_bf16_out(
                patches_flat,
                self._get_patch_embed_weight(),
                self.vision.patch_embed.proj.bias,
                x,
            )
        else:
            x.copy_(_linear_layer_bf16(patches_flat, self.vision.patch_embed.proj, use_direct_linear=False))

        blocks = self.vision.blocks
        n_layers = len(blocks)
        fa_fn = self._fa_varlen_func
        fa_kwargs: dict[str, Any] = {}
        if self.fa_version is not None:
            fa_kwargs["fa_version"] = self.fa_version

        rmsnorm_bf16(x, blocks[0].norm1.weight, blocks[0].norm1.eps, out=norm_buf)

        for i in range(n_layers):
            blk = blocks[i]
            attn_mod = blk.attn
            qkv = _linear_layer_bf16(
                norm_buf, attn_mod.wqkv, use_direct_linear=direct, out=qkv_buf if direct else None
            )
            fused_qkv_rope_inplace(
                qkv, cos, sin, n_heads=self.n_heads, head_dim=self.head_dim
            )
            qkv_4d = qkv.view(n, 3, self.n_heads, self.head_dim)
            if fa_fn is not None:
                fa_fn(
                    qkv_4d[:, 0],
                    qkv_4d[:, 1],
                    qkv_4d[:, 2],
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=max_seqlen,
                    max_seqlen_k=max_seqlen,
                    dropout_p=0.0,
                    causal=False,
                    softmax_scale=self.softmax_scale,
                    out=attn_out_buf,
                    **fa_kwargs,
                )
                attn_flat = attn_out_buf.view(n, self.n_heads * self.head_dim)
            elif hasattr(attn_mod, "attn"):
                o = attn_mod.attn(
                    qkv_4d[:, 0].unsqueeze(0),
                    qkv_4d[:, 1].unsqueeze(0),
                    qkv_4d[:, 2].unsqueeze(0),
                    cu_seqlens=cu_seqlens,
                    max_seqlen=torch.tensor(max_seqlen, dtype=torch.int32),
                )
                attn_flat = o.reshape(n, -1)
            else:
                cu_cpu = cu_seqlens.tolist()
                attn_out_buf.zero_()
                for s0, s1 in zip(cu_cpu[:-1], cu_cpu[1:]):
                    if s1 <= s0:
                        continue
                    oi = F.scaled_dot_product_attention(
                        qkv_4d[s0:s1, 0].transpose(0, 1).unsqueeze(0),
                        qkv_4d[s0:s1, 1].transpose(0, 1).unsqueeze(0),
                        qkv_4d[s0:s1, 2].transpose(0, 1).unsqueeze(0),
                        is_causal=False,
                        scale=self.softmax_scale,
                    )
                    attn_out_buf[s0:s1].copy_(oi.squeeze(0).transpose(0, 1))
                attn_flat = attn_out_buf.view(n, self.n_heads * self.head_dim)

            attn_proj = _linear_layer_bf16(
                attn_flat, attn_mod.wo, use_direct_linear=direct, out=proj_buf if direct else None
            )
            fused_add_rmsnorm_bf16(x, attn_proj, blk.norm2.weight, blk.norm2.eps, out=norm_buf)

            gate_up = _linear_layer_bf16(
                norm_buf, blk.mlp.w1, use_direct_linear=direct, out=gate_up_buf if direct else None
            )
            fused_silu_and_mul_bf16(gate_up, out=act_buf)
            mlp_out = _linear_layer_bf16(
                act_buf, blk.mlp.w2, use_direct_linear=direct, out=proj_buf if direct else None
            )

            if i + 1 < n_layers:
                nxt_norm = blocks[i + 1].norm1
                fused_add_rmsnorm_bf16(x, mlp_out, nxt_norm.weight, nxt_norm.eps, out=norm_buf)
            else:
                fused_add_rmsnorm_bf16(
                    x, mlp_out, self.vision.norm.weight, self.vision.norm.eps, out=final_out_buf
                )
                return final_out_buf

        return final_out_buf

    def _run_vit_core_fp8(
        self,
        patches_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        ws: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Zero-allocation 32-layer dynamic row-wise FP8 ViT core (Hopper SM90 Tensor Cores)."""
        n = patches_flat.shape[0]
        h_dim = self.hidden_dim
        inter = self.inter_dim
        fp8_w = self._get_fp8_weights()
        fast_accum = self.fp8_fast_accum

        x = ws["x_buf"][:n]
        attn_out_buf = ws["attn_out_buf"][:n]
        qkv_buf = ws["wide_buf"][: n * 3 * h_dim].view(n, 3 * h_dim)
        gate_up_buf = ws["wide_buf"][: n * 2 * inter].view(n, 2 * inter)
        proj_buf = ws["wide_buf"][: n * h_dim].view(n, h_dim)
        final_out_buf = ws["out_buf"][:n]
        fp8_a = ws["fp8_a"][:n]
        fp8_act = ws["fp8_act"][:n]
        fp8_scale = ws["fp8_scale"][:n]

        # Patch embed stays in BF16 (tiny FLOPs, preserves input fidelity).
        _linear_bf16_out(
            patches_flat,
            self._get_patch_embed_weight(),
            self.vision.patch_embed.proj.bias,
            x,
        )

        blocks = self.vision.blocks
        n_layers = len(blocks)
        fa_fn = self._fa_varlen_func
        fa_kwargs: dict[str, Any] = {}
        if self.fa_version is not None:
            fa_kwargs["fa_version"] = self.fa_version

        # Keep wo (1024x1024, only 8% of ViT GEMM FLOPs) in BF16: avoids 32 standalone
        # dynamic FP8 quant launches (~170us) so wall time is within 0.05ms while raising
        # real-checkpoint FP8 cosine similarity from ~0.994 to ~0.997+.
        use_fp8_wo = False

        rmsnorm_fp8_quant(
            x, blocks[0].norm1.weight, blocks[0].norm1.eps, out_fp8=fp8_a, out_scale=fp8_scale
        )

        for i in range(n_layers):
            blk = blocks[i]
            attn_mod = blk.attn
            w_qkv_f8, s_qkv = fp8_w[f"b{i}.wqkv"]
            torch._scaled_mm(
                fp8_a,
                w_qkv_f8,
                scale_a=fp8_scale,
                scale_b=s_qkv,
                bias=attn_mod.wqkv.bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_accum,
                out=qkv_buf,
            )
            fused_qkv_rope_inplace(
                qkv_buf, cos, sin, n_heads=self.n_heads, head_dim=self.head_dim
            )
            qkv_4d = qkv_buf.view(n, 3, self.n_heads, self.head_dim)
            if fa_fn is not None:
                fa_fn(
                    qkv_4d[:, 0],
                    qkv_4d[:, 1],
                    qkv_4d[:, 2],
                    cu_seqlens_q=cu_seqlens,
                    cu_seqlens_k=cu_seqlens,
                    max_seqlen_q=max_seqlen,
                    max_seqlen_k=max_seqlen,
                    dropout_p=0.0,
                    causal=False,
                    softmax_scale=self.softmax_scale,
                    out=attn_out_buf,
                    **fa_kwargs,
                )
                attn_flat = attn_out_buf.view(n, self.n_heads * self.head_dim)
            elif hasattr(attn_mod, "attn"):
                o = attn_mod.attn(
                    qkv_4d[:, 0].unsqueeze(0),
                    qkv_4d[:, 1].unsqueeze(0),
                    qkv_4d[:, 2].unsqueeze(0),
                    cu_seqlens=cu_seqlens,
                    max_seqlen=torch.tensor(max_seqlen, dtype=torch.int32),
                )
                attn_flat = o.reshape(n, -1)
            else:
                cu_cpu = cu_seqlens.tolist()
                attn_out_buf.zero_()
                for s0, s1 in zip(cu_cpu[:-1], cu_cpu[1:]):
                    if s1 <= s0:
                        continue
                    oi = F.scaled_dot_product_attention(
                        qkv_4d[s0:s1, 0].transpose(0, 1).unsqueeze(0),
                        qkv_4d[s0:s1, 1].transpose(0, 1).unsqueeze(0),
                        qkv_4d[s0:s1, 2].transpose(0, 1).unsqueeze(0),
                        is_causal=False,
                        scale=self.softmax_scale,
                    )
                    attn_out_buf[s0:s1].copy_(oi.squeeze(0).transpose(0, 1))
                attn_flat = attn_out_buf.view(n, self.n_heads * self.head_dim)

            if use_fp8_wo:
                dynamic_per_token_fp8_quant(attn_flat, out_fp8=fp8_a, out_scale=fp8_scale)
                w_o_f8, s_o = fp8_w[f"b{i}.wo"]
                torch._scaled_mm(
                    fp8_a,
                    w_o_f8,
                    scale_a=fp8_scale,
                    scale_b=s_o,
                    bias=attn_mod.wo.bias,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=fast_accum,
                    out=proj_buf,
                )
            else:
                _linear_bf16_out(attn_flat, attn_mod.wo.weight, attn_mod.wo.bias, proj_buf)

            # Fused residual add + norm2 + FP8 quant
            fused_add_rmsnorm_fp8_quant(
                x, proj_buf, blk.norm2.weight, blk.norm2.eps, out_fp8=fp8_a, out_scale=fp8_scale
            )

            # MLP w1 (FP8) -> fused SwiGLU+FP8 quant -> w2 (FP8)
            w1_f8, s1 = fp8_w[f"b{i}.w1"]
            torch._scaled_mm(
                fp8_a,
                w1_f8,
                scale_a=fp8_scale,
                scale_b=s1,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_accum,
                out=gate_up_buf,
            )
            fused_silu_and_mul_fp8_quant(gate_up_buf, out_fp8=fp8_act, out_scale=fp8_scale)
            w2_f8, s2 = fp8_w[f"b{i}.w2"]
            torch._scaled_mm(
                fp8_act,
                w2_f8,
                scale_a=fp8_scale,
                scale_b=s2,
                out_dtype=torch.bfloat16,
                use_fast_accum=fast_accum,
                out=proj_buf,
            )

            if i + 1 < n_layers:
                nxt_norm = blocks[i + 1].norm1
                fused_add_rmsnorm_fp8_quant(
                    x, proj_buf, nxt_norm.weight, nxt_norm.eps, out_fp8=fp8_a, out_scale=fp8_scale
                )
            else:
                fused_add_rmsnorm_bf16(
                    x, proj_buf, self.vision.norm.weight, self.vision.norm.eps, out=final_out_buf
                )
                return final_out_buf

        return final_out_buf

    def _run_vit_core(
        self,
        patches_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        ws: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # cuBLASLt row-wise FP8 (torch._scaled_mm) rejects M == 1 (scale_a [1, 1] collides
        # with tensor-wise scale checks) and M < 16 is faster and exact in BF16.
        if self.precision == "fp8" and self.use_direct_linear and patches_flat.shape[0] >= 16:
            return self._run_vit_core_fp8(patches_flat, cos, sin, cu_seqlens, max_seqlen, ws)
        return self._run_vit_core_bf16(patches_flat, cos, sin, cu_seqlens, max_seqlen, ws)

    def _select_graph_bucket(self, total_patches: int, num_imgs: int) -> int | None:
        if not self.enable_cuda_graphs or num_imgs > self.MAX_GRAPH_IMAGES:
            return None
        for b in self._graph_buckets:
            if total_patches <= b:
                return b
        return None

    def get_direct_patch_buffer(
        self, total_patches: int, num_imgs: int
    ) -> tuple[torch.Tensor | None, int | None]:
        """Return pre-allocated patch input buffer to avoid an extra D2D copy when graph-eligible."""
        bucket = self._select_graph_bucket(total_patches, num_imgs)
        if bucket is not None and bucket not in self._graph_failed:
            ws = self._get_graph_workspace()
            return ws["patches_in"][:total_patches], bucket
        return None, None

    def get_direct_graph_input_buffers(
        self, total_patches: int, num_imgs: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int | None]:
        """Return ``(patches_in, cos_in, sin_in, bucket)`` for zero-copy graph input assembly."""
        bucket = self._select_graph_bucket(total_patches, num_imgs)
        if bucket is not None and bucket not in self._graph_failed:
            ws = self._get_graph_workspace()
            return (
                ws["patches_in"][:total_patches],
                ws["cos_in"][:total_patches],
                ws["sin_in"][:total_patches],
                bucket,
            )
        return None, None, None, None

    def precapture_graphs(self, buckets: Sequence[int] | None = None) -> list[int]:
        """Pre-capture CUDA Graph buckets at startup so serving sees zero capture latency.

        Returns the sorted list of all captured bucket sizes after precapture.
        """
        if not self.enable_cuda_graphs:
            return []
        if buckets is None:
            target = list(self._graph_buckets)
        else:
            cleaned: list[int] = []
            for b in buckets:
                bi = int(b)
                if bi <= 0:
                    raise ValueError(f"Graph bucket size must be > 0, got {b}")
                cleaned.append(bi)
            target = sorted(set(cleaned))
            if not target:
                return self.captured_graph_buckets()
            merged = tuple(sorted(set(self._graph_buckets).union(target)))
            self._graph_buckets = merged

        # Ensure shared graph workspace accommodates the largest bucket before capturing any.
        self._get_graph_workspace(min_cap=max(self._graph_buckets))
        for b in target:
            self._get_or_capture_graph(b)
        return self.captured_graph_buckets()

    def _get_or_capture_graph(self, bucket_patches: int) -> dict[str, Any] | None:
        if bucket_patches in self._graph_failed:
            return None
        entry = self._graphs.get(bucket_patches)
        if entry is not None:
            return entry

        ws = self._get_graph_workspace(min_cap=bucket_patches)
        patches_in = ws["patches_in"][:bucket_patches]
        cos_in = ws["cos_in"][:bucket_patches]
        sin_in = ws["sin_in"][:bucket_patches]
        cu_in = ws["cu_in"]
        cu_in.zero_()
        cu_in[1:] = bucket_patches

        try:
            if self._graph_pool is None and not self.vmm.enabled:
                self._graph_pool = torch.cuda.graphs.graph_pool_handle()

            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(device=self.device)
            cap_stream = self._capture_stream
            cur_stream = torch.cuda.current_stream(self.device)
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    self._run_vit_core(
                        patches_in,
                        cos_in,
                        sin_in,
                        cu_in,
                        bucket_patches,
                        ws,
                    )
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(self.device)

            graph = self.vmm.new_graph()
            with self.vmm.capture(
                graph, tag="vision_graph", pool=self._graph_pool,
                stream=cap_stream,
            ):
                out_view = self._run_vit_core(
                    patches_in,
                    cos_in,
                    sin_in,
                    cu_in,
                    bucket_patches,
                    ws,
                )
            torch.cuda.synchronize(self.device)
        except CaptureCleanupError:
            raise
        except Exception:
            self._graph_failed.add(bucket_patches)
            return None

        entry = {
            "graph": graph,
            "patches_in": patches_in,
            "cos_in": cos_in,
            "sin_in": sin_in,
            "cu_in": cu_in,
            "out_buf": out_view,
        }
        self._graphs[bucket_patches] = entry
        return entry

    def forward_vit_packed(
        self,
        patches_flat: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        *,
        num_imgs: int,
    ) -> torch.Tensor:
        """Run packed ViT, replaying a 128-aligned CUDA Graph bucket when eligible."""
        if not self.vision_resident:
            raise RuntimeError("vision graph is offloaded")
        total_patches = patches_flat.shape[0]
        if total_patches == 0:
            return torch.empty((0, self.hidden_dim), dtype=torch.bfloat16, device=self.device)

        bucket = self._select_graph_bucket(total_patches, num_imgs)
        if bucket is not None:
            entry = self._get_or_capture_graph(bucket)
            if entry is not None:
                p_in = entry["patches_in"]
                if p_in.data_ptr() != patches_flat.data_ptr():
                    cols = patches_flat.shape[1]
                    p_in[:total_patches, :cols].copy_(patches_flat)
                    if cols < self.patch_cols_padded:
                        p_in[:total_patches, cols:].zero_()
                if total_patches < bucket:
                    p_in[total_patches:bucket].zero_()
                if entry["cos_in"].data_ptr() != cos.data_ptr():
                    entry["cos_in"][:total_patches].copy_(cos)
                if entry["sin_in"].data_ptr() != sin.data_ptr():
                    entry["sin_in"][:total_patches].copy_(sin)
                cu_in = entry["cu_in"]
                cu_in[: num_imgs + 1].copy_(cu_seqlens)
                if num_imgs + 1 < cu_in.shape[0]:
                    cu_in[num_imgs + 1 :].fill_(total_patches)
                if getattr(entry["graph"], "is_offloaded", False):
                    entry["graph"].reload()
                entry["graph"].replay()
                self.graph_replays += 1
                return entry["out_buf"][:total_patches]

        # Eager path: pad row count to a multiple of 16 for SM90 TMA alignment & zero-alloc workspace!
        self.eager_fallbacks += 1
        n_pad = ((total_patches + 15) // 16) * 16
        ws = self._get_eager_workspace(n_pad)
        if n_pad == total_patches and patches_flat.shape[1] == self.patch_cols_padded:
            out = self._run_vit_core(patches_flat, cos, sin, cu_seqlens, max_seqlen, ws)
            return out[:total_patches]

        p_pad = ws["patches_pad"][:n_pad]
        c_pad = ws["cos_pad"][:n_pad]
        s_pad = ws["sin_pad"][:n_pad]
        p_pad[:total_patches, : patches_flat.shape[1]].copy_(patches_flat)
        if patches_flat.shape[1] < self.patch_cols_padded:
            p_pad[:total_patches, patches_flat.shape[1] :].zero_()
        if n_pad > total_patches:
            p_pad[total_patches:].zero_()
        c_pad[:total_patches].copy_(cos)
        s_pad[:total_patches].copy_(sin)
        out = self._run_vit_core(p_pad, c_pad, s_pad, cu_seqlens, max_seqlen, ws)
        return out[:total_patches]

    def forward_aligner_packed(
        self,
        vit_hidden: torch.Tensor,
        n_vit_h: torch.Tensor,
        n_vit_w: torch.Tensor,
        vit_offsets: torch.Tensor,
        align_offsets: torch.Tensor,
        *,
        total_align_tokens: int,
        max_align_tokens_per_img: int,
    ) -> torch.Tensor:
        """Zero-allocation fused spatial merge + Aligner MLP projector (BF16 or FP8)."""
        if not self.vision_resident:
            raise RuntimeError("vision graph is offloaded")
        if total_align_tokens == 0:
            out_dim = int(self.aligner.w2.weight.shape[0])
            return torch.empty((0, out_dim), dtype=torch.bfloat16, device=self.device)

        ws = self._get_aligner_workspace(total_align_tokens)
        merged = ws["merged"][:total_align_tokens]
        h1 = ws["h1"][:total_align_tokens]
        out = ws["out"][:total_align_tokens]

        fused_spatial_merge_packed(
            vit_hidden,
            n_vit_h,
            n_vit_w,
            vit_offsets,
            align_offsets,
            total_align_tokens=total_align_tokens,
            max_align_tokens_per_img=max_align_tokens_per_img,
            downsample_ratio=self.downsample_ratio,
            out=merged,
        )

        # The 9216-to-5120 projection with bias has no row-wise FP8 algorithm
        # for small M on Hopper. Keep short aligner batches in BF16.
        if (
            self.precision == "fp8"
            and self.use_direct_linear
            and total_align_tokens >= 32
        ):
            fp8_w = self._get_fp8_weights()
            merged_f8 = ws["merged_f8"][:total_align_tokens]
            h1_f8 = ws["h1_f8"][:total_align_tokens]
            scale = ws["scale"][:total_align_tokens]
            dynamic_per_token_fp8_quant(merged, out_fp8=merged_f8, out_scale=scale)
            w1_f8, s1 = fp8_w["al.w1"]
            torch._scaled_mm(
                merged_f8,
                w1_f8,
                scale_a=scale,
                scale_b=s1,
                bias=self.aligner.w1.bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=self.fp8_fast_accum,
                out=h1,
            )
            dynamic_per_token_fp8_quant(h1, out_fp8=h1_f8, out_scale=scale, apply_gelu=True)
            w2_f8, s2 = fp8_w["al.w2"]
            torch._scaled_mm(
                h1_f8,
                w2_f8,
                scale_a=scale,
                scale_b=s2,
                bias=self.aligner.w2.bias,
                out_dtype=torch.bfloat16,
                use_fast_accum=self.fp8_fast_accum,
                out=out,
            )
            return out

        direct = self.use_direct_linear
        h1_res = _linear_layer_bf16(
            merged, self.aligner.w1, use_direct_linear=direct, out=h1 if direct else None
        )
        gelu_bf16_inplace(h1_res)
        return _linear_layer_bf16(
            h1_res, self.aligner.w2, use_direct_linear=direct, out=out if direct else None
        )
