# SPDX-License-Identifier: Apache-2.0
"""FP8 + Native SM90 FP4-KV Sparse MLA Attention, Compressor, and Lightning Indexer.

Operates directly on Keel's bounded planar MXFP8 SWA working rings (528 B/row),
planar B1 NVFP4 long-range latent pages (288 B/row), and vLLM's MXFP4 Lightning
Indexer (68 B/row), with zero 64-head padding and direct BF16 ``wo_a`` projection
on SM90.
"""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import Any
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import model_parallel_is_initialized
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.model_executor.model_loader.weight_utils import make_attention_sink
from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.models.deepseek_v4.attention import fill_short_context_topk_indices
from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear
from vllm.models.deepseek_v4.nvidia.ops.o_proj import compute_fp8_einsum_recipe
from vllm.models.deepseek_v41.common.ops import (
    fused_indexer_q_rope_quant,
    indexer_k_norm_rope_store,
)
from vllm.models.deepseek_v41.common.rope import build_deepseek_v4_rope
try:
    from vllm.models.deepseek_v41.nvidia.ops.o_proj import deepseek_v41_o_proj
except ImportError:
    from vllm.models.deepseek_v41.nvidia.ops.o_proj import (
        dsv41_o_proj as deepseek_v41_o_proj,
    )
from vllm.triton_utils import triton
from vllm.utils.multi_stream_utils import (
    execute_in_parallel,
    maybe_execute_in_parallel,
)

from . import ops
from .config import DeepSeekV41Config
from .mla_kernels import SparseMlaBackend
from .step_context import KeelSwaStepMetadata, LayerStepMetadata
from .workspace import DeepSeekV41Workspace

__all__ = [
    "KeelCompressor",
    "KeelDeepSeekV41Attention",
    "KeelIndexer",
    "LayerStepMetadata",
    "_BoundCacheHolder",
]


def _close_indexer_tp_handle(handle: int) -> None:
    if handle > 0 and hasattr(torch.ops, "keel_deepseek_v41") and hasattr(torch.ops.keel_deepseek_v41, "indexer_tp_close"):
        try:
            torch.ops.keel_deepseek_v41.indexer_tp_close(handle)
        except Exception:
            pass


def _ensure_indexer_tp_handle(
    workspace: DeepSeekV41Workspace,
    device: torch.device,
) -> tuple[int, int]:
    """Lazily initialize per-workspace NVLink TP-sharded Indexer channel.

    Returns ``(tp_handle, row_capacity)`` or ``(0, 0)`` when TP==1, unavailable,
    or while capturing a CUDA Graph before eager warmup.
    """
    cached = getattr(workspace, "_indexer_tp_handle", None)
    if cached is not None:
        return int(cached), int(getattr(workspace, "_indexer_tp_row_cap", 0))
    if not device.type == "cuda" or torch.cuda.is_current_stream_capturing():
        return 0, 0
    if (
        not ops.has_native_indexer_full_scan()
        or not hasattr(torch.ops, "keel_deepseek_v41")
        or not hasattr(torch.ops.keel_deepseek_v41, "indexer_tp_create")
        or not hasattr(torch.ops.keel_deepseek_v41, "indexer_full_scan_tp_sharded")
        or not hasattr(torch.ops.keel_deepseek_v41, "indexer_c1_rescore_tp_sharded")
    ):
        workspace._indexer_tp_handle = 0
        workspace._indexer_tp_row_cap = 0
        return 0, 0
    if not model_parallel_is_initialized():
        return 0, 0
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1 or tp_size > 8:
        workspace._indexer_tp_handle = 0
        workspace._indexer_tp_row_cap = 0
        return 0, 0
    handle = 0
    try:
        rank = get_tensor_model_parallel_rank()
        tp_group = get_tp_group()
        buf = getattr(workspace, "topk_indices_buffer", None)
        buf_rows = int(buf.shape[0]) if isinstance(buf, torch.Tensor) else 8192
        tp_max_env = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_TP_MAX_ROWS", "").strip()
        if tp_max_env.isdigit() and int(tp_max_env) > 0:
            max_tp_rows = int(tp_max_env)
        else:
            # Size TP4 NVLink arena up to 16384 rows when workspace serves 16K Prefill chunks
            # (eliminating 2x8K splits & extra TP merge barriers), while keeping Decode lean.
            max_tp_rows = (16384 if buf_rows > 8192 else 8192) if tp_size <= 4 else 4096
        row_cap = min(max(buf_rows, 640), max_tp_rows)
        ok = 0
        try:
            handle = int(torch.ops.keel_deepseek_v41.indexer_tp_create(rank, tp_size, row_cap))
            ok = 1 if handle > 0 else 0
        except Exception:
            handle = 0
            ok = 0
        # Synchronize creation status across TP ranks before all_gather so an asymmetric OOM
        # on one rank cannot hang peers or leak SYMM NVLink arena memory on surviving ranks.
        status = torch.tensor([ok], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            status, op=torch.distributed.ReduceOp.MIN, group=tp_group.device_group
        )
        if int(status.item()) == 0:
            if handle > 0:
                _close_indexer_tp_handle(handle)
                handle = 0
            workspace._indexer_tp_handle = 0
            workspace._indexer_tp_row_cap = 0
            return 0, 0
        blob = torch.ops.keel_deepseek_v41.indexer_tp_export_blob(handle).to(device=device)
        gathered = [torch.empty_like(blob) for _ in range(tp_size)]
        torch.distributed.all_gather(gathered, blob, group=tp_group.device_group)
        all_blobs_cpu = torch.cat(gathered, dim=0).cpu().contiguous()
        torch.ops.keel_deepseek_v41.indexer_tp_import_blobs(handle, all_blobs_cpu)
        workspace._indexer_tp_handle = handle
        workspace._indexer_tp_row_cap = row_cap
        weakref.finalize(workspace, _close_indexer_tp_handle, handle)
        return handle, row_cap
    except Exception:
        if handle > 0:
            _close_indexer_tp_handle(handle)
        workspace._indexer_tp_handle = 0
        workspace._indexer_tp_row_cap = 0
        return 0, 0


def _ensure_packed_topk_buffers(
    workspace: DeepSeekV41Workspace,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Lazily allocate/cache packed ``(topk_positions [max_T, K], topk_counts [max_T])`` on workspace."""
    buf = getattr(workspace, "topk_indices_buffer", None)
    if buf is None or not isinstance(buf, torch.Tensor) or not buf.is_cuda:
        return None
    pos = getattr(workspace, "topk_positions_buffer", None)
    cnt = getattr(workspace, "topk_counts_buffer", None)
    if pos is None or cnt is None:
        pos = getattr(workspace, "_topk_positions_buffer", None)
        cnt = getattr(workspace, "_topk_counts_buffer", None)
    if (
        pos is None
        or cnt is None
        or pos.device != buf.device
        or pos.shape != buf.shape
        or cnt.device != buf.device
        or cnt.shape[0] != buf.shape[0]
    ):
        if buf.is_cuda and torch.cuda.is_current_stream_capturing():
            # Never leak a graph-pool allocation onto workspace during CUDA Graph capture.
            return (
                torch.empty_like(buf),
                torch.empty((buf.shape[0],), dtype=torch.int32, device=buf.device),
            )
        retired = getattr(workspace, "_retired_scratch_refs", None)
        if isinstance(retired, list):
            if pos is not None:
                retired.append(pos)
            if cnt is not None:
                retired.append(cnt)
        pos = torch.empty_like(buf)
        cnt = torch.empty((buf.shape[0],), dtype=torch.int32, device=buf.device)
        workspace._topk_positions_buffer = pos
        workspace._topk_counts_buffer = cnt
    return pos, cnt


def _get_step_causal_limits(
    workspace: DeepSeekV41Workspace,
    positions: torch.Tensor,
    num_tokens: int,
    compress_ratio: int,
    step_meta: LayerStepMetadata | None = None,
) -> torch.Tensor:
    """Return per-step int32 causal limits ``(positions + 1) // cr`` (CUDA Graph safe)."""
    _ = workspace
    pre_map = getattr(step_meta, "row_causal_limits_by_cr", None)
    if isinstance(pre_map, dict):
        pre = pre_map.get(int(compress_ratio))
        if (
            pre is not None
            and pre.shape[0] >= num_tokens
            and pre.device == positions.device
        ):
            return pre[:num_tokens]
    pos_p1 = positions[:num_tokens].to(torch.int32) + 1
    return (
        pos_p1
        if compress_ratio == 1
        else torch.div(pos_p1, compress_ratio, rounding_mode="floor")
    )


class _BoundCacheHolder:
    """Minimal adapter satisfying SparseAttnIndexer's ``k_cache.kv_cache`` protocol."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.kv_cache = torch.tensor([])


class KeelCompressor(nn.Module):
    """DeepSeek V4.1 C1/C2 KV latent compressor writing planar 288 B B1 NVFP4 pages."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        *,
        layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.compress_ratio = cfg.layer_compress_ratio(layer_id)
        if self.compress_ratio not in (1, 2):
            raise ValueError(
                f"Compressor requires compress_ratio in (1, 2), got {self.compress_ratio}"
            )
        self.has_gate = self.compress_ratio > 1
        self.head_dim = cfg.head_dim
        self.rms_norm_eps = cfg.rms_norm_eps

        wkv_wgate_sizes = (
            [self.head_dim, self.head_dim] if self.has_gate else [self.head_dim]
        )
        self.fused_wkv_wgate = DeepseekV4CompressorKVScoreLinear(
            cfg.hidden_size,
            wkv_wgate_sizes,
            bias=False,
            return_bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.fused_wkv_wgate",
        )
        self.norm = RMSNorm(self.head_dim, self.rms_norm_eps)
        self._fp8_wkv_cache: tuple[int, int, torch.Tensor, torch.Tensor] | None = None

    def _get_fp8_wkv_pair(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        w = getattr(self.fused_wkv_wgate, "weight", None)
        if (
            w is None
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.ndim != 2
            or (w.shape[0] % 32) != 0
            or (w.shape[1] % 128) != 0
            or not hasattr(torch.ops, "keel_deepseek_v41")
            or not hasattr(torch.ops.keel_deepseek_v41, "indexer_quant_bf16_weight_fp8_k128")
        ):
            return None
        ptr = int(w.data_ptr())
        ver = int(getattr(w, "_version", 0))
        cached = self._fp8_wkv_cache
        if cached is not None and cached[0] == ptr and cached[1] == ver:
            return cached[2], cached[3]
        if torch.cuda.is_current_stream_capturing():
            return None
        w_fp8, w_sc = torch.ops.keel_deepseek_v41.indexer_quant_bf16_weight_fp8_k128(w, 32)
        self._fp8_wkv_cache = (ptr, ver, w_fp8, w_sc)
        return w_fp8, w_sc

    def project_kv_score(
        self,
        hidden_states: torch.Tensor,
        *,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Native SM90a compressor projection (High-T FP8 prequant or small-T BF16)."""
        num_tokens = hidden_states.shape[0]
        if (
            prequant_fp8 is not None
            and num_tokens > 32
            and os.environ.get("KEEL_DEEPSEEK_V41_COMP_FP8", "1") != "0"
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_fp8_linear_from_prequant")
        ):
            fp8_pair = self._get_fp8_wkv_pair()
            if fp8_pair is not None:
                return torch.ops.keel_deepseek_v41.indexer_fp8_linear_from_prequant(
                    prequant_fp8[0], prequant_fp8[1], fp8_pair[0], fp8_pair[1], True
                )
        max_t = 16 if self.has_gate else 48
        w = getattr(self.fused_wkv_wgate, "weight", None)
        if (
            0 < num_tokens <= max_t
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and w is not None
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.ndim == 2
            and (w.shape[0] % 64) == 0
            and (w.shape[1] % 512) == 0
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_bf16_linear_small_t")
        ):
            return torch.ops.keel_deepseek_v41.indexer_bf16_linear_small_t(
                hidden_states, w, True
            )
        return self.fused_wkv_wgate(hidden_states)

    def compress_and_insert_b1(
        self,
        kv_score: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        *,
        workspace: DeepSeekV41Workspace,
        swa_meta: KeelSwaStepMetadata,
        mode: str,
    ) -> torch.Tensor:
        """Run C1/C2 compression, RMSNorm, RoPE, and B1 NVFP4 planar page insertion.

        Returns ``latent_out_bf16 [T, 512]`` for downstream ``KeelIndexer.produce_mxfp4_k``.
        For ``mode == "verify"``, C2 pending outputs are written to per-row Verify
        checkpoints (``c2_ckpt_*``) without mutating committed ``c2_pending_*``.
        """
        num_tokens = kv_score.shape[0]
        latent_out = torch.empty(
            (num_tokens, self.head_dim),
            dtype=torch.bfloat16,
            device=kv_score.device,
        )
        latent_cache = workspace.mla_latent_caches[self.layer_id]
        latent_page_stride = (
            int(latent_cache.stride(0))
            if latent_cache.ndim == 2
            else int(latent_cache.shape[1] * latent_cache.shape[2])
        )

        c2_in_lat = c2_in_gate = c2_in_pos = None
        c2_out_lat = c2_out_gate = c2_out_pos = None
        c2_ckpt_lat = c2_ckpt_gate = c2_ckpt_pos = None
        need_commit = False

        if self.compress_ratio == 2:
            pending_lat_map = getattr(workspace, "c2_pending_latent", None)
            if pending_lat_map is not None and self.layer_id in pending_lat_map:
                c2_in_lat = workspace.c2_pending_latent[self.layer_id]
                c2_in_gate = workspace.c2_pending_gate[self.layer_id]
                c2_in_pos = workspace.c2_pending_pos[self.layer_id]
                if mode == "verify":
                    c2_ckpt_lat = workspace.c2_ckpt_latent[self.layer_id]
                    c2_ckpt_gate = workspace.c2_ckpt_gate[self.layer_id]
                    c2_ckpt_pos = workspace.c2_ckpt_pos[self.layer_id]
                else:
                    scratch_lat_map = getattr(workspace, "c2_pending_scratch_latent", None)
                    if scratch_lat_map is not None and self.layer_id in scratch_lat_map:
                        c2_out_lat = workspace.c2_pending_scratch_latent[self.layer_id]
                        c2_out_gate = workspace.c2_pending_scratch_gate[self.layer_id]
                        c2_out_pos = workspace.c2_pending_scratch_pos[self.layer_id]
                        need_commit = True
                    else:
                        c2_out_lat = c2_in_lat
                        c2_out_gate = c2_in_gate
                        c2_out_pos = c2_in_pos

        pt_slot_indexed = bool(getattr(swa_meta, "page_table_mla_is_slot_indexed", False))
        if pt_slot_indexed and kv_score.is_cuda and latent_cache.is_cuda and ops.has_native_ops():
            torch.ops.keel_deepseek_v41.compress_norm_b1_insert(
                self.compress_ratio,
                kv_score,
                self.norm.weight,
                float(self.rms_norm_eps),
                positions,
                cos_sin_cache,
                swa_meta.query_spans,
                swa_meta.row_requests,
                swa_meta.req_slot_ids,
                swa_meta.page_table,
                swa_meta.tokens_per_page,
                latent_cache,
                latent_page_stride,
                c2_in_lat,
                c2_in_gate,
                c2_in_pos,
                c2_out_lat,
                c2_out_gate,
                c2_out_pos,
                c2_ckpt_lat,
                c2_ckpt_gate,
                c2_ckpt_pos,
                latent_out,
                swa_meta.req_cached_tokens,
                True,
            )
        else:
            ops.compress_norm_b1_insert(
                compress_ratio=self.compress_ratio,
                kv_score=kv_score,
                norm_weight=self.norm.weight,
                rms_eps=self.rms_norm_eps,
                positions=positions,
                cos_sin_cache=cos_sin_cache,
                query_spans=swa_meta.query_spans,
                row_requests=swa_meta.row_requests,
                req_slot_ids=swa_meta.req_slot_ids,
                page_table=swa_meta.page_table,
                tokens_per_page=swa_meta.tokens_per_page,
                latent_cache=latent_cache,
                latent_page_stride_bytes=latent_page_stride,
                c2_pending_in_latent=c2_in_lat,
                c2_pending_in_gate=c2_in_gate,
                c2_pending_in_pos=c2_in_pos,
                c2_pending_out_latent=c2_out_lat,
                c2_pending_out_gate=c2_out_gate,
                c2_pending_out_pos=c2_out_pos,
                c2_ckpt_latent=c2_ckpt_lat,
                c2_ckpt_gate=c2_ckpt_gate,
                c2_ckpt_pos=c2_ckpt_pos,
                latent_out_bf16=latent_out,
                req_cached_tokens=swa_meta.req_cached_tokens,
            )

        if need_commit:
            assert c2_out_lat is not None and c2_out_gate is not None and c2_out_pos is not None
            assert c2_in_lat is not None and c2_in_gate is not None and c2_in_pos is not None
            ops.commit_c2_pending(
                swa_meta.req_slot_ids,
                c2_out_lat,
                c2_out_gate,
                c2_out_pos,
                c2_in_lat,
                c2_in_gate,
                c2_in_pos,
            )

        return latent_out


def _use_sharded_full_scan(
    tp_size: int, candidate_source: bool, num_tokens: int, max_visible: int
) -> bool:
    if tp_size <= 1 or num_tokens <= 0:
        return False
    if not candidate_source:
        return max_visible >= 4096 or (max_visible >= 1024 and num_tokens >= 2048)
    return (
        max_visible >= 32768
        or (max_visible >= 16384 and num_tokens >= 2)
        or (tp_size == 4 and max_visible >= 4096 and num_tokens >= 5)
    )


def _resolve_indexer_envelope_config() -> tuple[int, int, float, float, int, int]:
    """Resolve Page-Envelope config from env vars (off by default)."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE", "off").strip().lower()
    if raw in ("strict", "1"):
        mode = 1
    elif raw in ("topm", "2", "on", "true"):
        mode = 2
    else:
        mode = 0
    if mode == 0:
        return (0, 131072, 0.20, 0.25, 256, 8)
    min_ctx = int(os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_MIN_CTX", "131072"))
    keep_ratio = float(os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_KEEP_RATIO", "0.20"))
    alpha = float(os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_ALPHA", "0.25"))
    min_keep = int(os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_MIN_KEEP_PAGES", "256"))
    local_keep = int(os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE_LOCAL_KEEP_PAGES", "8"))
    return (mode, min_ctx, keep_ratio, alpha, min_keep, local_keep)


def _op_has_arg(op: Any | None, arg_name: str) -> bool:
    if op is None:
        return False
    schema = getattr(getattr(op, "default", op), "_schema", None)
    return any(arg.name == arg_name for arg in getattr(schema, "arguments", ()))


class KeelIndexer(nn.Module):
    """DeepSeek V4.1 MXFP4 Lightning Indexer operating directly on Keel's index_k pool."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        layer_id: int,
        kv_source_layer_id: int,
        prefix: str,
        topk_indices_buffer: torch.Tensor,
        candidate_block_buffer: torch.Tensor | None,
        k_cache_holder: _BoundCacheHolder,
        workspace: DeepSeekV41Workspace | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.kv_source_layer_id = kv_source_layer_id
        self.owns_k = layer_id == kv_source_layer_id
        self._workspace = workspace
        self.compress_ratio = cfg.layer_compress_ratio(layer_id)
        self.n_head = cfg.index_n_heads
        self.head_dim = cfg.index_head_dim
        self.topk_tokens = cfg.index_topk
        self.softmax_scale = self.head_dim**-0.5
        self.topk_indices_buffer = topk_indices_buffer
        self.k_cache = k_cache_holder
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size

        self.wq_b = ReplicatedLinear(
            cfg.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.wq_b",
        )
        self.weights_proj = ReplicatedLinear(
            cfg.hidden_size,
            self.n_head,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        if self.owns_k:
            self.wk = ReplicatedLinear(
                cfg.head_dim,
                self.head_dim,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.wk",
            )
            self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

        is_candidate_source = layer_id == cfg.candidate_source_layer_id
        uses_candidates = 0 <= cfg.candidate_source_layer_id < layer_id
        self.is_candidate_source = is_candidate_source
        self.uses_candidates = uses_candidates
        self.candidate_block_buffer = candidate_block_buffer
        self._is_sm90_cache: dict[int, bool] = {}
        self._small_t_wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fp8_weights_proj_cache: tuple[int, int, torch.Tensor, torch.Tensor] | None = None
        max_len = cfg.max_position_embeddings // self.compress_ratio
        self.indexer_op = SparseAttnIndexer(
            self.k_cache,  # type: ignore[arg-type]
            128,
            "ue8m0",
            self.topk_tokens,
            self.head_dim,
            max_len,
            max_len,
            self.topk_indices_buffer,
            skip_k_cache_insert=True,
            use_fp4_cache=True,
            compress_ratio=self.compress_ratio,
            candidate_blocks=(
                candidate_block_buffer if (is_candidate_source or uses_candidates) else None
            ),
            candidate_block_size=cfg.candidate_block_size,
            candidate_write=is_candidate_source,
        )

    def _get_fp8_weights_proj_pair(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        w = getattr(self.weights_proj, "weight", None)
        if (
            w is None
            or not w.is_cuda
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or w.ndim != 2
            or (w.shape[0] % 32) != 0
            or (w.shape[1] % 128) != 0
            or not hasattr(torch.ops, "keel_deepseek_v41")
            or not hasattr(torch.ops.keel_deepseek_v41, "indexer_quant_bf16_weight_fp8_k128")
        ):
            return None
        ptr = int(w.data_ptr())
        ver = int(getattr(w, "_version", 0))
        cached = self._fp8_weights_proj_cache
        if cached is not None and cached[0] == ptr and cached[1] == ver:
            return cached[2], cached[3]
        if torch.cuda.is_current_stream_capturing():
            return None
        w_fp8, w_sc = torch.ops.keel_deepseek_v41.indexer_quant_bf16_weight_fp8_k128(w, 1)
        self._fp8_weights_proj_cache = (ptr, ver, w_fp8, w_sc)
        return w_fp8, w_sc

    def project_weights(
        self,
        hidden_states: torch.Tensor,
        *,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Native SM90a indexer.weights_proj (High-T FP8 prequant or small-T BF16 MMA)."""
        num_tokens = hidden_states.shape[0]
        if (
            prequant_fp8 is not None
            and num_tokens > 32
            and os.environ.get("KEEL_DEEPSEEK_V41_COMP_FP8", "1") != "0"
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_fp8_linear_from_prequant")
        ):
            fp8_pair = self._get_fp8_weights_proj_pair()
            if fp8_pair is not None:
                return torch.ops.keel_deepseek_v41.indexer_fp8_linear_from_prequant(
                    prequant_fp8[0], prequant_fp8[1], fp8_pair[0], fp8_pair[1], False
                )
        w = getattr(self.weights_proj, "weight", None)
        if (
            0 < num_tokens <= 128
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and w is not None
            and w.is_cuda
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and w.ndim == 2
            and w.shape[0] <= 128
            and (w.shape[1] % 32) == 0
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_bf16_linear_small_t")
        ):
            return torch.ops.keel_deepseek_v41.indexer_bf16_linear_small_t(
                hidden_states, w, False
            )
        return self.weights_proj(hidden_states)[0]

    def _get_envelope_valid_buf(self) -> torch.Tensor | None:
        ws = self._workspace
        if ws is None:
            return None
        triple = ws.index_k_envelopes.get(self.kv_source_layer_id)
        if triple is None:
            return None
        return triple[2]

    def _resolve_prev_committed_pages(
        self,
        step_meta: LayerStepMetadata | None,
        indexer_metadata: Any | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Resolve each active request's previous committed full physical page (CUDA Graph safe).

        For a request whose committed anchor starts at ``first_pos``, every compressed row in
        logical page ``(first_pos // page_tokens) - 1`` lies strictly before ``first_pos`` and
        is guaranteed accepted and immutable under speculative verification.
        """
        if step_meta is None:
            return None
        # StaticGraphStepBuffers reuses metadata across warmup and capture.
        # The first source must capture the gather even after an eager warmup.
        sources = self.cfg.kv_source_layer_ids
        cached = getattr(step_meta, "_env_prev_committed_pages", None)
        if self.layer_id == min(sources):
            cached = None
        last_source = self.layer_id == max(sources)
        if cached is None or last_source:
            setattr(step_meta, "_env_prev_committed_pages", None)
        swa_meta = step_meta.swa_metadata
        query_spans = getattr(swa_meta, "query_spans", None)
        if (
            query_spans is None
            or not query_spans.is_cuda
            or query_spans.ndim != 2
            or query_spans.shape[0] == 0
        ):
            return None
        page_table = (
            getattr(indexer_metadata, "block_table", None)
            if indexer_metadata is not None
            else None
        )
        used_mla_fallback = page_table is None
        if page_table is None:
            page_table = getattr(swa_meta, "page_table", None)
        if (
            page_table is None
            or not page_table.is_cuda
            or page_table.ndim != 2
            or page_table.shape[0] == 0
            or page_table.shape[1] == 0
        ):
            return None
        pt_is_slot_indexed = bool(
            getattr(
                swa_meta,
                "page_table_mla_is_slot_indexed"
                if used_mla_fallback
                else "page_table_idx_is_slot_indexed",
                False,
            )
        )
        stream = torch.cuda.current_stream(device)
        if cached is not None:
            table, slot_indexed, producer, pages = cached
            if (
                table is page_table
                and slot_indexed == pt_is_slot_indexed
                and producer == stream
            ):
                return pages
        num_reqs = int(query_spans.shape[0])
        pt_num_rows = int(page_table.shape[0])
        pt_max_pages = int(page_table.shape[1])
        row_cnt = query_spans[:, 1]
        first_pos = query_spans[:, 2]
        page_tokens = int(self.cfg.page_tokens)
        prev_lpage = torch.div(first_pos, page_tokens, rounding_mode="floor") - 1
        if pt_is_slot_indexed:
            if swa_meta.req_slot_ids is None or swa_meta.req_slot_ids.numel() < num_reqs:
                return None
            pt_rows = swa_meta.req_slot_ids[:num_reqs]
        else:
            pt_rows = torch.arange(num_reqs, device=device, dtype=torch.int32)
        valid = (
            (row_cnt > 0)
            & (pt_rows >= 0)
            & (pt_rows < pt_num_rows)
            & (prev_lpage >= 0)
            & (prev_lpage < pt_max_pages)
        )
        safe_r = pt_rows.clamp(0, pt_num_rows - 1).to(torch.long)
        safe_c = prev_lpage.clamp(0, pt_max_pages - 1).to(torch.long)
        gathered = page_table[safe_r, safe_c].to(torch.int32)
        p_prev = torch.where(valid, gathered, gathered.new_full((), -1)).contiguous()
        if num_reqs > 1:
            # Shared prefixes can map several slots to one page. Give each
            # physical page one writer without a dynamic-size unique() in CG.
            p_prev = p_prev.sort().values
            p_prev[1:].masked_fill_(p_prev[1:] == p_prev[:-1], -1)
        if not last_source:
            setattr(
                step_meta,
                "_env_prev_committed_pages",
                (page_table, pt_is_slot_indexed, stream, p_prev),
            )
        return p_prev

    def _maintain_page_envelope_after_store(
        self,
        index_k_cache: torch.Tensor,
        index_slot_mapping: torch.Tensor,
        *,
        already_invalidated: bool = False,
        step_meta: LayerStepMetadata | None = None,
        indexer_metadata: Any | None = None,
        is_verify_spec: bool = False,
    ) -> None:
        ws = self._workspace
        if ws is None or not index_k_cache.is_cuda:
            return
        triple = ws.index_k_envelopes.get(self.kv_source_layer_id)
        if triple is None:
            return
        ns = getattr(torch.ops, "keel_deepseek_v41", None)
        if (
            ns is None
            or not hasattr(ns, "indexer_invalidate_page_envelopes")
            or not hasattr(ns, "indexer_update_page_envelopes")
        ):
            return
        env_data, env_scales, env_valid = triple
        rows_per_page = int(index_k_cache.shape[1]) if index_k_cache.ndim == 3 else (
            self.cfg.page_tokens // self.compress_ratio
        )
        if not already_invalidated:
            ns.indexer_invalidate_page_envelopes(index_slot_mapping, rows_per_page, env_valid)
        mode = step_meta.mode if step_meta is not None else None
        verify_spec = bool(is_verify_spec or mode == "verify")
        if verify_spec:
            # Never seal a page written by uncommitted draft tokens during SpecVerify.
            # Seal the previous committed full page (anchor_page - 1) instead.
            if hasattr(ns, "indexer_rebuild_page_envelopes"):
                p_prev = self._resolve_prev_committed_pages(
                    step_meta, indexer_metadata, index_k_cache.device
                )
                if p_prev is not None and p_prev.numel() > 0:
                    ns.indexer_rebuild_page_envelopes(
                        index_k_cache,
                        rows_per_page,
                        env_data,
                        env_scales,
                        env_valid,
                        p_prev,
                        True,
                    )
            return
        ns.indexer_update_page_envelopes(
            index_k_cache, index_slot_mapping, rows_per_page, env_data, env_scales, env_valid
        )
        if mode == "decode" and hasattr(ns, "indexer_rebuild_page_envelopes"):
            p_prev = self._resolve_prev_committed_pages(
                step_meta, indexer_metadata, index_k_cache.device
            )
            if p_prev is not None and p_prev.numel() > 0:
                ns.indexer_rebuild_page_envelopes(
                    index_k_cache,
                    rows_per_page,
                    env_data,
                    env_scales,
                    env_valid,
                    p_prev,
                    True,
                )

    def produce_mxfp4_k(
        self,
        latent: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
        index_slot_mapping: torch.Tensor,
        *,
        step_meta: LayerStepMetadata | None = None,
        indexer_metadata: Any | None = None,
        is_verify_spec: bool = False,
    ) -> None:
        assert self.owns_k
        num_tokens = int(index_slot_mapping.shape[0])
        wk_w = getattr(self.wk, "weight", None)
        env_valid = self._get_envelope_valid_buf()
        if (
            0 < num_tokens <= 8
            and latent.is_cuda
            and latent.dtype == torch.bfloat16
            and latent.ndim == 2
            and latent.shape[1] == 512
            and latent.stride(1) == 1
            and wk_w is not None
            and wk_w.is_cuda
            and wk_w.dtype == torch.bfloat16
            and wk_w.is_contiguous()
            and wk_w.shape == (128, 512)
            and index_k_cache.ndim == 3
            and index_k_cache.shape[2] == 68
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_wk_norm_rope_mxfp4_store")
        ):
            wk_store_op = torch.ops.keel_deepseek_v41.indexer_wk_norm_rope_mxfp4_store
            fused_inv = env_valid is not None and _op_has_arg(wk_store_op, "env_valid")
            if fused_inv:
                wk_store_op(
                    latent,
                    wk_w,
                    positions,
                    cos_sin_cache,
                    self.k_norm.weight,
                    self.k_norm.variance_epsilon,
                    index_k_cache,
                    index_slot_mapping,
                    self.compress_ratio,
                    env_valid,
                )
            else:
                wk_store_op(
                    latent,
                    wk_w,
                    positions,
                    cos_sin_cache,
                    self.k_norm.weight,
                    self.k_norm.variance_epsilon,
                    index_k_cache,
                    index_slot_mapping,
                    self.compress_ratio,
                )
            self._maintain_page_envelope_after_store(
                index_k_cache,
                index_slot_mapping,
                already_invalidated=fused_inv,
                step_meta=step_meta,
                indexer_metadata=indexer_metadata,
                is_verify_spec=is_verify_spec,
            )
            return
        k_pre, _ = self.wk(latent)
        if k_pre.is_cuda and ops.has_native_indexer():
            k_store_op = getattr(getattr(torch.ops, "keel_deepseek_v41", None), "indexer_k_norm_rope_mxfp4_store", None)
            fused_inv = env_valid is not None and _op_has_arg(k_store_op, "env_valid")
            if fused_inv and k_store_op is not None:
                k_store_op(
                    k_pre,
                    positions,
                    cos_sin_cache,
                    self.k_norm.weight,
                    self.k_norm.variance_epsilon,
                    index_k_cache,
                    index_slot_mapping,
                    self.compress_ratio,
                    env_valid,
                )
            else:
                ops.indexer_k_norm_rope_mxfp4_store(
                    k_pre,
                    positions,
                    cos_sin_cache,
                    self.k_norm.weight,
                    self.k_norm.variance_epsilon,
                    index_k_cache,
                    index_slot_mapping,
                    compress_ratio=self.compress_ratio,
                )
            self._maintain_page_envelope_after_store(
                index_k_cache,
                index_slot_mapping,
                already_invalidated=fused_inv,
                step_meta=step_meta,
                indexer_metadata=indexer_metadata,
                is_verify_spec=is_verify_spec,
            )
            return
        indexer_k_norm_rope_store(
            k_pre,
            positions,
            cos_sin_cache,
            self.k_norm.weight,
            self.k_norm.variance_epsilon,
            index_k_cache,
            index_slot_mapping,
            self.compress_ratio,
            True,  # MXFP4 68 B/row
        )
        self._maintain_page_envelope_after_store(
            index_k_cache,
            index_slot_mapping,
            step_meta=step_meta,
            indexer_metadata=indexer_metadata,
            is_verify_spec=is_verify_spec,
        )

    def _is_sm90_device(self, device: torch.device) -> bool:
        idx = device.index if device.index is not None else 0
        cached = self._is_sm90_cache.get(idx)
        if cached is None:
            cached = torch.cuda.get_device_capability(device)[0] == 9
            self._is_sm90_cache[idx] = cached
        return cached

    def prepare_q_and_maybe_bypass(
        self,
        qr: torch.Tensor,
        latent: torch.Tensor | None,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        index_k_cache: torch.Tensor,
        indexer_metadata: Any,
        *,
        step_meta: LayerStepMetadata | None = None,
        topk_positions_out: torch.Tensor | None = None,
        topk_counts_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        self.k_cache.kv_cache = index_k_cache
        if self.owns_k and latent is not None:
            self.produce_mxfp4_k(
                latent,
                positions,
                cos_sin_cache,
                index_k_cache,
                indexer_metadata.slot_mapping,
                step_meta=step_meta,
                indexer_metadata=indexer_metadata,
            )

        if indexer_metadata.max_seq_len // self.compress_ratio <= self.topk_tokens:
            num_tokens = (
                indexer_metadata.num_decode_tokens + indexer_metadata.num_prefill_tokens
            )
            indices = self.topk_indices_buffer
            if step_meta is not None:
                indices = step_meta.indexer_view(indices)
            if num_tokens > 0:
                if positions.is_cuda and ops.has_native_fill_short_context_packed_topk():
                    ops.fill_short_context_packed_topk(
                        positions[:num_tokens],
                        indices[:num_tokens],
                        topk_positions_out[:num_tokens] if topk_positions_out is not None else None,
                        topk_counts_out[:num_tokens] if topk_counts_out is not None else None,
                        compress_ratio=self.compress_ratio,
                        top_k=self.topk_tokens,
                    )
                    self._last_bypass_packed = (
                        topk_positions_out is not None and topk_counts_out is not None
                    )
                else:
                    fill_short_context_topk_indices[(num_tokens,)](
                        indices,
                        positions,
                        TOP_K=self.topk_tokens,
                        COMPRESS_RATIO=self.compress_ratio,
                        PADDED_TOP_K=triton.next_power_of_2(self.topk_tokens),
                        num_warps=8,
                    )
                    self._last_bypass_packed = False
            else:
                self._last_bypass_packed = False
            return None, None, None

        self._last_bypass_packed = False
        num_q_tokens = int(positions.shape[0])
        if (
            num_q_tokens > 0
            and qr.is_cuda
            and qr.dtype == torch.bfloat16
            and qr.ndim == 2
            and qr.shape[1] == 1280
            and qr.stride(1) == 1
            and self.n_head == 32
            and self.head_dim == 128
            and cos_sin_cache.is_cuda
            and cos_sin_cache.dtype == torch.float32
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_wq_b_rope_mxfp4_quant")
        ):
            wq_w = getattr(self.wq_b, "weight", None)
            if (
                num_q_tokens <= 16
                and wq_w is not None
                and wq_w.is_cuda
                and wq_w.dtype == torch.bfloat16
                and wq_w.is_contiguous()
                and wq_w.shape == (4096, 1280)
            ):
                return torch.ops.keel_deepseek_v41.indexer_wq_b_rope_mxfp4_quant(
                    qr,
                    wq_w,
                    None,
                    positions,
                    cos_sin_cache,
                    indexer_weights,
                    self.softmax_scale,
                    self.n_head**-0.5,
                )
            wqb_fused_env = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_HIGHT_WQB_FUSED", "")
            if wqb_fused_env == "0":
                wqb_fused_max_t = 16
            elif wqb_fused_env.lower() == "force":
                wqb_fused_max_t = 1 << 30
            elif wqb_fused_env.isdigit():
                wqb_fused_max_t = int(wqb_fused_env)
            else:
                # Fused TMA FP8 wq_b+RoPE+MXFP4 wins for T <= 1024 (-5%..-20% vs cutlass_scaled_mm);
                # T > 1024 stays on CUTLASS/cuBLAS by default (opt-in up to 16384 via env for VRAM savings).
                wqb_fused_max_t = 1024
            allow_hight_wqb = num_q_tokens <= wqb_fused_max_t
            fp8_pair = self._small_t_wq_b if allow_hight_wqb else None
            if (
                allow_hight_wqb
                and fp8_pair is None
                and wq_w is not None
                and wq_w.dtype == torch.float8_e4m3fn
                and wq_w.is_contiguous()
                and wq_w.shape == (4096, 1280)
            ):
                ws = getattr(self.wq_b, "weight_scale", None)
                if ws is None:
                    ws = getattr(self.wq_b, "weight_scale_inv", None)
                if isinstance(ws, torch.Tensor) and ws.is_cuda and ws.ndim == 2 and ws.is_contiguous():
                    fp8_pair = (wq_w, ws)
            if fp8_pair is not None and fp8_pair[0].shape == (4096, 1280):
                return torch.ops.keel_deepseek_v41.indexer_wq_b_rope_mxfp4_quant(
                    qr,
                    fp8_pair[0],
                    fp8_pair[1],
                    positions,
                    cos_sin_cache,
                    indexer_weights,
                    self.softmax_scale,
                    self.n_head**-0.5,
                )
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim)
        if q.is_cuda and ops.has_native_indexer():
            return ops.indexer_q_rope_mxfp4_quant(
                positions,
                q,
                cos_sin_cache,
                indexer_weights,
                softmax_scale=self.softmax_scale,
                head_scale=self.n_head**-0.5,
            )
        q_quant, weights = fused_indexer_q_rope_quant(
            positions,
            q,
            cos_sin_cache,
            indexer_weights,
            self.softmax_scale,
            self.n_head**-0.5,
            use_fp4=True,
            weights_out_dtype=torch.float32,
        )
        if isinstance(q_quant, tuple):
            return q_quant[0], q_quant[1], weights
        return q_quant, None, weights

    def score_topk(
        self,
        hidden_states: torch.Tensor,
        index_q: torch.Tensor | None,
        index_q_scale: torch.Tensor | None,
        index_weights: torch.Tensor | None,
        *,
        positions: torch.Tensor | None = None,
        swa_meta: KeelSwaStepMetadata | None = None,
        indexer_metadata: Any = None,
        rescore_workspace: torch.Tensor | None = None,
        full_scan_workspace: torch.Tensor | None = None,
        step_meta: LayerStepMetadata | None = None,
        topk_positions_out: torch.Tensor | None = None,
        topk_counts_out: torch.Tensor | None = None,
        row_causal_limits: torch.Tensor | None = None,
        tp_handle: int = 0,
        tp_row_cap: int = 0,
        mode: str | None = None,
    ) -> bool:
        if index_q is None:
            return bool(getattr(self, "_last_bypass_packed", False))
        assert index_weights is not None
        indices = self.topk_indices_buffer
        candidates = self.candidate_block_buffer
        if step_meta is not None and step_meta.indexer_rows is not None:
            indices = step_meta.indexer_view(indices)
            if candidates is not None:
                candidates = step_meta.indexer_view(candidates)
        if (
            self.uses_candidates
            and self.compress_ratio == 1
            and index_q_scale is not None
            and index_q.is_cuda
            and candidates is not None
            and positions is not None
            and swa_meta is not None
            and indexer_metadata is not None
            and ops.has_native_indexer()
        ):
            num_tokens = index_q.shape[0]
            page_table = getattr(indexer_metadata, "block_table", None)
            used_mla_pt_fallback = False
            if page_table is None:
                page_table = swa_meta.page_table
                used_mla_pt_fallback = True
            limits = (
                row_causal_limits
                if row_causal_limits is not None
                else (positions[:num_tokens].to(torch.int32) + 1)
            )
            pos_out = topk_positions_out[:num_tokens] if topk_positions_out is not None else None
            cnt_out = topk_counts_out[:num_tokens] if topk_counts_out is not None else None
            cand_blocks = candidates[:num_tokens]
            pt_is_slot_indexed = bool(
                getattr(
                    swa_meta,
                    "page_table_mla_is_slot_indexed" if used_mla_pt_fallback else "page_table_idx_is_slot_indexed",
                    False,
                )
            )
            req_slot_ids = swa_meta.req_slot_ids if pt_is_slot_indexed else None
            if (
                tp_handle > 0
                and (num_tokens >= 2 or cand_blocks.shape[1] >= 1024)
                and hasattr(torch.ops.keel_deepseek_v41, "indexer_c1_rescore_tp_sharded")
            ):
                op_tp = torch.ops.keel_deepseek_v41.indexer_c1_rescore_tp_sharded
                if req_slot_ids is not None and _op_has_arg(op_tp, "req_slot_ids"):
                    op_tp(
                        tp_handle,
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        cand_blocks,
                        indices[:num_tokens],
                        swa_meta.tokens_per_page,
                        self.cfg.candidate_block_size,
                        rescore_workspace,
                        pos_out,
                        cnt_out,
                        req_slot_ids,
                    )
                else:
                    op_tp(
                        tp_handle,
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        cand_blocks,
                        indices[:num_tokens],
                        swa_meta.tokens_per_page,
                        self.cfg.candidate_block_size,
                        rescore_workspace,
                        pos_out,
                        cnt_out,
                    )
                return pos_out is not None and cnt_out is not None
            if (
                req_slot_ids is not None
                and hasattr(torch.ops.keel_deepseek_v41, "indexer_c1_rescore")
                and _op_has_arg(torch.ops.keel_deepseek_v41.indexer_c1_rescore, "req_slot_ids")
            ):
                torch.ops.keel_deepseek_v41.indexer_c1_rescore(
                    index_q,
                    index_q_scale,
                    index_weights,
                    self.k_cache.kv_cache,
                    page_table,
                    swa_meta.row_requests,
                    limits,
                    cand_blocks,
                    indices[:num_tokens],
                    swa_meta.tokens_per_page,
                    self.cfg.candidate_block_size,
                    rescore_workspace,
                    pos_out,
                    cnt_out,
                    req_slot_ids,
                )
                return pos_out is not None and cnt_out is not None
            ops.indexer_c1_rescore(
                q_quant=index_q,
                q_scale=index_q_scale,
                weights=index_weights,
                index_k_cache=self.k_cache.kv_cache,
                page_table=page_table,
                row_requests=swa_meta.row_requests,
                row_causal_limits=limits,
                candidate_blocks=cand_blocks,
                topk_indices_out=indices[:num_tokens],
                tokens_per_page=swa_meta.tokens_per_page,
                candidate_block_size=self.cfg.candidate_block_size,
                workspace=rescore_workspace,
                topk_positions_out=pos_out,
                topk_counts_out=cnt_out,
            )
            return pos_out is not None and cnt_out is not None
        if (
            index_q_scale is not None
            and index_q.is_cuda
            and positions is not None
            and swa_meta is not None
            and indexer_metadata is not None
            and self._is_sm90_device(index_q.device)
            and ops.has_native_indexer_full_scan()
        ):
            num_tokens = index_q.shape[0]
            if num_tokens == 0:
                return False
            page_table = getattr(indexer_metadata, "block_table", None)
            used_mla_pt_fallback = False
            if page_table is None:
                page_table = swa_meta.page_table
                used_mla_pt_fallback = True
            rows_per_page = swa_meta.tokens_per_page // self.compress_ratio
            limits = (
                row_causal_limits
                if row_causal_limits is not None
                else ((positions[:num_tokens].to(torch.int32) + 1) // self.compress_ratio).clamp_min(0)
            )
            max_seq_hint = int(getattr(indexer_metadata, "max_seq_len", 0) or 0)
            max_vis_meta = int(getattr(swa_meta, "max_visible_tokens", 0) or 0)
            max_visible_hint = max(max_seq_hint, max_vis_meta) // self.compress_ratio
            if max_visible_hint <= 0:
                max_visible_hint = int(page_table.shape[1]) * rows_per_page
            cand_out = (
                candidates[:num_tokens]
                if (self.is_candidate_source and candidates is not None)
                else None
            )
            ws = full_scan_workspace if full_scan_workspace is not None else rescore_workspace
            pos_out = topk_positions_out[:num_tokens] if topk_positions_out is not None else None
            cnt_out = topk_counts_out[:num_tokens] if topk_counts_out is not None else None
            use_tp_full_scan = (
                tp_handle > 0
                and _use_sharded_full_scan(
                    self.tp_size, self.is_candidate_source, num_tokens, max_visible_hint
                )
                and hasattr(torch.ops.keel_deepseek_v41, "indexer_full_scan_tp_sharded")
            )
            num_prefill_attr = getattr(indexer_metadata, "num_prefill_tokens", None)
            allow_prefill_g32 = (
                True if num_prefill_attr is None else (int(num_prefill_attr) >= 32)
            )
            pt_is_slot_indexed = bool(
                getattr(
                    swa_meta,
                    "page_table_mla_is_slot_indexed" if used_mla_pt_fallback else "page_table_idx_is_slot_indexed",
                    False,
                )
            )
            req_slot_ids = swa_meta.req_slot_ids if pt_is_slot_indexed else None
            max_rows_per_req = 0
            if mode == "decode":
                max_rows_per_req = 1
            elif mode == "verify":
                n_reqs = (
                    int(req_slot_ids.shape[0])
                    if req_slot_ids is not None
                    else int(page_table.shape[0])
                )
                qsl_cpu = getattr(swa_meta, "query_start_loc_cpu", None)
                if (
                    n_reqs > 1
                    and (num_tokens % (n_reqs - 1)) == 0
                    and 1 <= (num_tokens // (n_reqs - 1)) <= 5
                ):
                    if isinstance(qsl_cpu, torch.Tensor) and qsl_cpu.numel() >= 2:
                        diffs = qsl_cpu[1:] - qsl_cpu[:-1]
                        max_r = int(diffs.max().item()) if diffs.numel() > 0 else 0
                        max_rows_per_req = (
                            max_r if 1 <= max_r <= 5 else (num_tokens // (n_reqs - 1))
                        )
                    else:
                        max_rows_per_req = num_tokens // (n_reqs - 1)
                elif isinstance(qsl_cpu, torch.Tensor) and qsl_cpu.numel() >= 2:
                    diffs = qsl_cpu[1:] - qsl_cpu[:-1]
                    max_r = int(diffs.max().item()) if diffs.numel() > 0 else 0
                    if max_r > 0:
                        max_rows_per_req = max_r
                elif n_reqs > 0 and (num_tokens % n_reqs) == 0 and 1 <= (num_tokens // n_reqs) <= 5:
                    max_rows_per_req = num_tokens // n_reqs
            elif mode in ("prefill", "mixed"):
                max_rows_per_req = 4

            env_mode, env_min_ctx, env_keep_ratio, env_alpha, env_min_keep, env_local_keep = (
                _resolve_indexer_envelope_config()
            )
            env_data = None
            env_scales = None
            env_valid = None
            env_min_vis = max(1, env_min_ctx // self.compress_ratio)
            if env_mode != 0 and self._workspace is not None:
                triple = self._workspace.index_k_envelopes.get(self.kv_source_layer_id)
                if triple is None:
                    triple = self._workspace.ensure_index_k_envelope(self.kv_source_layer_id)
                if triple is not None:
                    env_data, env_scales, env_valid = triple
                else:
                    env_mode = 0

            if use_tp_full_scan:
                op_tp = torch.ops.keel_deepseek_v41.indexer_full_scan_tp_sharded
                if (req_slot_ids is not None or env_mode != 0) and _op_has_arg(op_tp, "env_mode"):
                    op_tp(
                        tp_handle,
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        indices[:num_tokens],
                        cand_out,
                        rows_per_page,
                        self.cfg.candidate_block_size,
                        max_visible_hint,
                        ws,
                        pos_out,
                        cnt_out,
                        allow_prefill_g32,
                        max_rows_per_req,
                        req_slot_ids,
                        env_data,
                        env_scales,
                        env_valid,
                        env_mode,
                        env_min_vis,
                        env_keep_ratio,
                        env_alpha,
                        env_min_keep,
                        env_local_keep,
                    )
                else:
                    op_tp(
                        tp_handle,
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        indices[:num_tokens],
                        cand_out,
                        rows_per_page,
                        self.cfg.candidate_block_size,
                        max_visible_hint,
                        ws,
                        pos_out,
                        cnt_out,
                        allow_prefill_g32,
                        max_rows_per_req,
                    )
                return pos_out is not None and cnt_out is not None
            if hasattr(torch.ops.keel_deepseek_v41, "indexer_full_scan"):
                op_fs = torch.ops.keel_deepseek_v41.indexer_full_scan
                if (req_slot_ids is not None or env_mode != 0) and _op_has_arg(op_fs, "env_mode"):
                    op_fs(
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        indices[:num_tokens],
                        cand_out,
                        rows_per_page,
                        self.cfg.candidate_block_size,
                        max_visible_hint,
                        ws,
                        pos_out,
                        cnt_out,
                        allow_prefill_g32,
                        max_rows_per_req,
                        req_slot_ids,
                        env_data,
                        env_scales,
                        env_valid,
                        env_mode,
                        env_min_vis,
                        env_keep_ratio,
                        env_alpha,
                        env_min_keep,
                        env_local_keep,
                    )
                else:
                    op_fs(
                        index_q,
                        index_q_scale,
                        index_weights,
                        self.k_cache.kv_cache,
                        page_table,
                        swa_meta.row_requests,
                        limits,
                        indices[:num_tokens],
                        cand_out,
                        rows_per_page,
                        self.cfg.candidate_block_size,
                        max_visible_hint,
                        ws,
                        pos_out,
                        cnt_out,
                        allow_prefill_g32,
                        max_rows_per_req,
                    )
                return pos_out is not None and cnt_out is not None
            ops.indexer_full_scan(
                q_quant=index_q,
                q_scale=index_q_scale,
                weights=index_weights,
                index_k_cache=self.k_cache.kv_cache,
                page_table=page_table,
                row_requests=swa_meta.row_requests,
                row_causal_limits=limits,
                topk_indices_out=indices[:num_tokens],
                candidate_blocks_out=cand_out,
                rows_per_page=rows_per_page,
                candidate_block_size=self.cfg.candidate_block_size,
                max_visible_hint=max_visible_hint,
                workspace=ws,
                topk_positions_out=pos_out,
                topk_counts_out=cnt_out,
            )
            return pos_out is not None and cnt_out is not None
        q_quant = (index_q, index_q_scale) if index_q_scale is not None else index_q
        op = self.indexer_op
        if step_meta is None or step_meta.indexer_rows is None:
            op(hidden_states, q_quant, None, index_weights)
        else:
            # The fallback op binds its output tensors at construction.
            original = op.topk_indices_buffer, op.candidate_blocks
            try:
                op.topk_indices_buffer = indices
                if op.candidate_blocks is not None:
                    op.candidate_blocks = candidates
                op(hidden_states, q_quant, None, index_weights)
            finally:
                op.topk_indices_buffer, op.candidate_blocks = original
        return False


def _quantize_grouped_bf16_fp8_for_einsum(
    grouped_x: torch.Tensor,
    block_k: int,
    tma_aligned_scales: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-scaled FP8 quantization of post-inverse-RoPE ``[T, G, D]`` for DeepGEMM."""
    return ops.quantize_grouped_bf16_to_fp8(
        grouped_x, block_k=block_k, tma_aligned_scales=tma_aligned_scales
    )


def _insert_prefill_swa(
    meta: KeelSwaStepMetadata,
    kv: torch.Tensor,
    q: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
) -> None:
    ids = meta.prefill_swa_staging_slot_ids
    assert ids is not None
    runs = getattr(meta, "staging_runs", ())
    if not runs:
        ops.swa_rope_quant_insert(
            kv,
            q,
            positions,
            cos_sin,
            meta.prefill_swa_staging_rings,
            ids,
            meta.row_requests,
            meta.prefill_swa_staging_cap,
            meta.prefill_swa_staging_stride_bytes,
        )
        return
    for run in runs:
        rows = run.rows
        ops.swa_rope_quant_insert(
            kv[rows],
            q[rows] if q is not None else None,
            positions[rows],
            cos_sin,
            run.rings,
            ids,
            meta.row_requests[rows],
            run.cap,
            run.stride,
        )


def _commit_staging(meta: KeelSwaStepMetadata, dst: torch.Tensor) -> None:
    runs = getattr(meta, "staging_runs", ())
    if not runs:
        ops.swa_prefill_commit(
            meta.prefill_swa_staging_rings,
            dst,
            meta.req_slot_ids,
            meta.query_spans,
            meta.prefill_swa_staging_cap,
            meta.prefill_swa_staging_stride_bytes,
            meta.swa_ring_cap,
            meta.swa_ring_stride_bytes,
        )
        return
    for run in runs:
        ops.swa_prefill_commit(
            run.rings,
            dst,
            meta.req_slot_ids[run.requests],
            meta.query_spans[run.requests],
            run.cap,
            run.stride,
            meta.swa_ring_cap,
            meta.swa_ring_stride_bytes,
        )


class KeelDeepSeekV41Attention(nn.Module):
    """FP8 + Native SM90 FP4-KV DeepSeek V4.1 attention layer driven by Keel workspace."""

    PREFILL_CHUNK_SIZE = 4
    SMALL_T_FP8_PROJ_THRESHOLD = 640

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        layer_id: int,
        prefix: str,
        workspace: DeepSeekV41Workspace,
        mla_backend: SparseMlaBackend,
        index_k_holders: dict[int, _BoundCacheHolder],
        aux_streams: list[torch.cuda.Stream] | None = None,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.prefix = prefix
        self.workspace = workspace
        self.mla_backend = mla_backend
        self.aux_streams = aux_streams
        self.use_native_sm90 = bool(getattr(mla_backend, "outputs_post_inv_rope", False))
        self._supports_prepacked_topk = bool(
            getattr(mla_backend, "supports_prepacked_topk", False)
        )
        # Pre-allocate packed topk buffers on workspace before any CUDA Graph capture.
        if self._supports_prepacked_topk:
            _ensure_packed_topk_buffers(workspace)

        tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        assert self.n_heads % tp_size == 0
        self.n_local_heads = self.n_heads // tp_size
        # Zero head padding on SM90 native MLA (exact n_local_heads: TP4=16, TP8=8).
        self.padded_heads = (
            self.n_local_heads
            if self.use_native_sm90
            else (64 if self.n_local_heads <= 64 else 128)
        )
        self.q_lora_rank = cfg.q_lora_rank
        self.o_lora_rank = cfg.o_lora_rank
        self.head_dim = cfg.head_dim
        self.rope_head_dim = cfg.qk_rope_head_dim
        self.nope_head_dim = cfg.nope_head_dim
        self.n_groups = cfg.o_groups
        self.n_local_groups = self.n_groups // tp_size
        self.window_size = cfg.sliding_window
        self.eps = cfg.rms_norm_eps
        self.scale = self.head_dim**-0.5

        self.compress_ratio = cfg.layer_compress_ratio(layer_id)
        self.is_kv_source = cfg.is_kv_source(layer_id)
        self.is_index_source = cfg.is_index_source(layer_id)
        self.kv_source_layer_id = cfg.kv_source_of(layer_id)
        if layer_id >= cfg.num_hidden_layers:
            self.layer_group = "draft"
        elif cfg.last_kv_source_layer_id >= 0 and layer_id >= cfg.last_kv_source_layer_id:
            self.layer_group = "late"
        else:
            self.layer_group = "early"

        quant_config = vllm_config.quant_config
        self.attn_sink = make_attention_sink(self.padded_heads, torch.float32)

        self.fused_wqa_wkv = MergedColumnParallelLinear(
            self.hidden_size,
            [self.q_lora_rank, self.head_dim],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fused_wqa_wkv",
            disable_tp=True,
        )
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wq_b",
        )
        self.kv_norm = RMSNorm(self.head_dim, self.eps)

        self.wo_a = DeepseekV4GroupedWoA(
            self.n_heads * self.head_dim // self.n_groups,
            self.n_groups * self.o_lora_rank,
            n_groups=self.n_groups,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.wo_a",
        )
        self.wo_a.is_bmm = True
        self.wo_a.bmm_batch_size = self.n_local_groups
        self._o_proj_block_size = (
            32 if getattr(self.wo_a, "weight_block_size", None) == [1, 32] else 128
        )
        self._einsum_recipe, self._tma_aligned_scales = (
            compute_fp8_einsum_recipe(self._o_proj_block_size)
            if torch.cuda.is_available()
            else ((1, 128, 128), False)
        )
        self.wo_b = RowParallelLinear(
            self.n_groups * self.o_lora_rank,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            reduce_results=reduce_results,
            prefix=f"{prefix}.wo_b",
        )

        self.rotary_emb = build_deepseek_v4_rope(
            vllm_config.model_config.hf_config,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            max_position_embeddings=cfg.max_position_embeddings,
            compress_ratio=self.compress_ratio,
        )
        self.ln_events = (
            [torch.cuda.Event() for _ in range(5)]
            if torch.cuda.is_available()
            else []
        )
        # Optional Prefill-only pre-dequantized BF16 caches (--prefill-bf16-attn-proj).
        self._bf16_wq_b: torch.Tensor | None = None
        self._bf16_wo_a: torch.Tensor | None = None
        self._bf16_wo_b: torch.Tensor | None = None
        # Canonical row-major (or load-time statically K=128 pre-aligned) FP8 snapshots
        # for deterministic SM90a native AttnProj kernels across T = 1..16384.
        self._small_t_wqa_wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        self._small_t_wq_b: tuple[torch.Tensor, torch.Tensor] | None = None
        self._small_t_wo_a: tuple[torch.Tensor, torch.Tensor] | None = None
        self._small_t_wo_b: tuple[torch.Tensor, torch.Tensor] | None = None
        self.tp_size = tp_size
        self._attn_hight_e8m0 = os.environ.get("KEEL_DEEPSEEK_V41_ATTN_HIGHT_E8M0", "1") != "0"
        self._prealign_k128 = os.environ.get("KEEL_DEEPSEEK_V41_PREALIGN_K128", "1") != "0"
        self._drop_bf16_attn_weights = (
            os.environ.get("KEEL_DEEPSEEK_V41_DROP_BF16_ATTN_WEIGHTS", "1") != "0"
        )
        self._prealigned_k128_k5 = False
        self._prealigned_k128_wqb = False
        self._prealigned_k128_wo = False

        self.compressor: KeelCompressor | None = (
            KeelCompressor(cfg, layer_id=layer_id, prefix=f"{prefix}.compressor")
            if self.is_kv_source
            else None
        )
        self.indexer: KeelIndexer | None = None
        if self.is_index_source:
            assert self.kv_source_layer_id is not None
            holder = index_k_holders.setdefault(
                self.kv_source_layer_id,
                _BoundCacheHolder(f"layers.{self.kv_source_layer_id}.attn.indexer.k_cache"),
            )
            self.indexer = KeelIndexer(
                cfg,
                vllm_config,
                layer_id=layer_id,
                kv_source_layer_id=self.kv_source_layer_id,
                prefix=f"{prefix}.indexer",
                topk_indices_buffer=workspace.topk_indices_buffer,
                candidate_block_buffer=workspace.candidate_block_buffer,
                k_cache_holder=holder,
                workspace=workspace,
            )

    @staticmethod
    def _row_major_fp8_pair(
        layer: nn.Module, expected_k: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        w = getattr(layer, "weight", None)
        s = (
            layer.weight_scale
            if hasattr(layer, "weight_scale") and isinstance(layer.weight_scale, torch.Tensor)
            else (
                layer.weight_scale_inv
                if hasattr(layer, "weight_scale_inv")
                and isinstance(layer.weight_scale_inv, torch.Tensor)
                else None
            )
        )
        if (
            w is None
            or s is None
            or w.dtype != torch.float8_e4m3fn
            or w.ndim not in (2, 3)
            or w.shape[-1] != expected_k
        ):
            return None
        return w, s

    @staticmethod
    def _clone_fp8_pair(
        pair: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if pair is None:
            return None
        w, s = pair
        w_c = w.detach().contiguous().clone()
        rows = w_c.reshape(-1, w_c.shape[-1]).shape[0]
        cols = w_c.shape[-1]
        s_c = s.detach()
        if s_c.ndim == 2 and cols % 32 == 0:
            scale_k = cols // 32
            if s_c.shape[1] >= scale_k:
                if s_c.shape[0] == rows or s_c.shape[0] == rows // 32:
                    s_c = s_c[:, :scale_k]
                elif s_c.shape[0] > rows:
                    s_c = s_c[:rows, :scale_k]
                elif rows % 32 == 0 and s_c.shape[0] > rows // 32:
                    s_c = s_c[: rows // 32, :scale_k]
            # Compact row-expanded 32x32 block scales to [N // 32, K // 32] so
            # SM90a QGMMA kernels use the SMEM-cached block-32 scale path.
            if rows % 32 == 0 and s_c.shape[0] == rows:
                s_blk = s_c.view(rows // 32, 32, s_c.shape[1])
                if bool((s_blk == s_blk[:, :1, :]).all().item()):
                    s_c = s_blk[:, 0, :]
        return w_c, s_c.contiguous().clone()

    @staticmethod
    def _is_block32_fp8_pair(pair: tuple[torch.Tensor, torch.Tensor] | None) -> bool:
        if pair is None:
            return False
        w, s = pair
        if not (w.is_cuda and s.is_cuda and w.dtype == torch.float8_e4m3fn and s.ndim == 2):
            return False
        cols = int(w.shape[-1])
        rows = int(w.reshape(-1, cols).shape[0])
        if cols <= 0 or (cols % 128) != 0 or rows <= 0 or (rows % 32) != 0:
            return False
        scale_k = cols // 32
        return int(s.shape[1]) >= scale_k and int(s.shape[0]) >= (rows // 32)

    @staticmethod
    def _drop_linear_bf16_weight(layer: nn.Module) -> int:
        """Release redundant linear weight/scale tensors and skip load-time BF16 dequant."""
        freed = 0
        for attr in ("weight", "weight_scale", "weight_scale_inv"):
            t = getattr(layer, attr, None)
            if isinstance(t, torch.Tensor):
                freed += int(t.numel() * t.element_size())
                if attr in layer._parameters:
                    layer._parameters[attr] = None
                elif attr in layer._buffers:
                    layer._buffers[attr] = None
                else:
                    setattr(layer, attr, None)
        if hasattr(layer, "quant_method"):
            layer.quant_method = None
        return freed

    @staticmethod
    def _prealign_k128_pair(
        pair: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w, s = pair
        w_c = w.detach().contiguous()
        cols = int(w_c.shape[-1])
        rows = int(w_c.reshape(-1, cols).shape[0])
        scale_k = cols // 32
        s_c = s.detach()
        if s_c.ndim == 2 and s_c.shape[1] > scale_k:
            s_c = s_c[:, :scale_k]
        if s_c.ndim == 2:
            if s_c.shape[0] > rows:
                s_c = s_c[:rows, :]
            elif s_c.shape[0] > (rows // 32) and s_c.shape[0] < rows:
                s_c = s_c[: (rows // 32), :]
        w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(w_c, s_c.contiguous())
        return w_al, s_al

    def snapshot_small_t_fp8_weights(self) -> None:
        """Pre-align block-32 FP8 weights to static K=128 (and optionally drop BF16 weights)."""
        wo_a_in = self.n_heads * self.head_dim // self.n_groups
        wo_b_in = self.n_local_groups * self.o_lora_rank
        pair_k5 = self._row_major_fp8_pair(self.fused_wqa_wkv, self.hidden_size)
        pair_wqb = self._row_major_fp8_pair(self.wq_b, self.q_lora_rank)
        pair_woa = self._row_major_fp8_pair(self.wo_a, wo_a_in)
        pair_wob = self._row_major_fp8_pair(self.wo_b, wo_b_in)

        can_prealign = (
            self._prealign_k128
            and self.use_native_sm90
            and ops.has_native_attn_proj()
            and hasattr(torch.ops.keel_deepseek_v41, "attn_prealign_e8m0_k128")
        )

        # 1. K5 (fused_wqa_wkv)
        if (
            can_prealign
            and self._is_block32_fp8_pair(pair_k5)
            and ((self.q_lora_rank + self.head_dim) % 128) == 0
        ):
            assert pair_k5 is not None
            self._small_t_wqa_wkv = self._prealign_k128_pair(pair_k5)
            self._prealigned_k128_k5 = True
            if self._drop_bf16_attn_weights:
                self._drop_linear_bf16_weight(self.fused_wqa_wkv)
        else:
            self._small_t_wqa_wkv = self._clone_fp8_pair(pair_k5)
            self._prealigned_k128_k5 = False

        # 2. WQB (wq_b)
        if (
            can_prealign
            and self._is_block32_fp8_pair(pair_wqb)
            and self.q_lora_rank == 1280
            and ((self.n_local_heads * self.head_dim) % 512) == 0
        ):
            assert pair_wqb is not None
            self._small_t_wq_b = self._prealign_k128_pair(pair_wqb)
            self._prealigned_k128_wqb = True
            if self._drop_bf16_attn_weights:
                self._drop_linear_bf16_weight(self.wq_b)
        else:
            self._small_t_wq_b = self._clone_fp8_pair(pair_wqb)
            self._prealigned_k128_wqb = False

        # 3. WO_AB (wo_a + wo_b)
        if (
            can_prealign
            and self._is_block32_fp8_pair(pair_woa)
            and self._is_block32_fp8_pair(pair_wob)
            and wo_a_in == 4096
            and wo_b_in in (1024, 2048)
            and (self.hidden_size % 128) == 0
        ):
            assert pair_woa is not None and pair_wob is not None
            self._small_t_wo_a = self._prealign_k128_pair(pair_woa)
            self._small_t_wo_b = self._prealign_k128_pair(pair_wob)
            self._prealigned_k128_wo = True
            if self._drop_bf16_attn_weights:
                self._drop_linear_bf16_weight(self.wo_a)
                self._drop_linear_bf16_weight(self.wo_b)
        else:
            self._small_t_wo_a = self._clone_fp8_pair(pair_woa)
            self._small_t_wo_b = self._clone_fp8_pair(pair_wob)
            self._prealigned_k128_wo = False

        if self.indexer is not None:
            pair_idx_wqb = self._row_major_fp8_pair(self.indexer.wq_b, self.q_lora_rank)
            if can_prealign and self._is_block32_fp8_pair(pair_idx_wqb):
                assert pair_idx_wqb is not None
                w_al, s_al = self._prealign_k128_pair(pair_idx_wqb)
                # s_al is [K/128, N/32] float32; transpose once to row-major [N/32, K/128].
                self.indexer._small_t_wq_b = (w_al, s_al.t().contiguous())
            else:
                self.indexer._small_t_wq_b = self._clone_fp8_pair(pair_idx_wqb)
            self.indexer._get_fp8_weights_proj_pair()
        compressor = getattr(self, "compressor", None)
        if compressor is not None:
            compressor._get_fp8_wkv_pair()

    def _can_use_fp8_aux_projs(self, num_tokens: int) -> bool:
        if (
            num_tokens <= 32
            or os.environ.get("KEEL_DEEPSEEK_V41_COMP_FP8", "1") == "0"
            or not self.use_native_sm90
            or not hasattr(torch.ops, "keel_deepseek_v41")
            or not hasattr(torch.ops.keel_deepseek_v41, "indexer_fp8_linear_from_prequant")
        ):
            return False
        if self.compressor is not None and self.compressor._get_fp8_wkv_pair() is None:
            return False
        if self.indexer is not None and self.indexer._get_fp8_weights_proj_pair() is None:
            return False
        return True

    def prepare_prefill_bf16_attn_proj(self) -> None:
        """Pre-dequantize ``wq_b`` / ``wo_a`` / ``wo_b`` to BF16 for Prefill cuBLAS GEMM."""
        if getattr(self.wq_b, "weight", None) is not None and self.wq_b.weight.dtype == torch.bfloat16:
            return
        pair_wqb = self._row_major_fp8_pair(self.wq_b, self.q_lora_rank)
        if pair_wqb is not None:
            self._bf16_wq_b = ops._dequant_fp8_block_2d(
                pair_wqb[0], pair_wqb[1]
            ).to(torch.bfloat16).contiguous()

        wo_a_in = self.n_heads * self.head_dim // self.n_groups
        pair_woa = self._row_major_fp8_pair(self.wo_a, wo_a_in)
        if pair_woa is not None:
            w2d = pair_woa[0].reshape(-1, wo_a_in)
            s2d = pair_woa[1].reshape(-1, pair_woa[1].shape[-1])
            self._bf16_wo_a = (
                ops._dequant_fp8_block_2d(w2d, s2d)
                .to(torch.bfloat16)
                .view(self.n_local_groups, self.o_lora_rank, wo_a_in)
                .contiguous()
            )

        wo_b_in = self.n_local_groups * self.o_lora_rank
        pair_wob = self._row_major_fp8_pair(self.wo_b, wo_b_in)
        if pair_wob is not None:
            self._bf16_wo_b = ops._dequant_fp8_block_2d(
                pair_wob[0], pair_wob[1]
            ).to(torch.bfloat16).contiguous()

    def _is_k5_bf16_fallback(self) -> bool:
        w = getattr(self.fused_wqa_wkv, "weight", None)
        return w is not None and w.dtype == torch.bfloat16

    def _is_wqb_bf16_fallback(self) -> bool:
        if self._bf16_wq_b is not None:
            return True
        w = getattr(self.wq_b, "weight", None)
        return w is not None and w.dtype == torch.bfloat16

    def _is_wo_bf16_fallback(self) -> bool:
        if self._bf16_wo_a is not None and self._bf16_wo_b is not None:
            return True
        wa = getattr(self.wo_a, "weight", None)
        wb = getattr(self.wo_b, "weight", None)
        has_bf16_a = self._bf16_wo_a is not None or (
            wa is not None and wa.dtype == torch.bfloat16
        )
        has_bf16_b = self._bf16_wo_b is not None or (
            wb is not None and wb.dtype == torch.bfloat16
        )
        return has_bf16_a and has_bf16_b

    def _should_use_native_k5(self, num_tokens: int) -> bool:
        """SM90a native K5 projection dispatch decision for the active fallback mode and token count."""
        if num_tokens <= 0:
            return False
        if getattr(self, "_prealigned_k128_k5", False):
            return True
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return num_tokens <= 16384
        if getattr(self, "_attn_hight_e8m0", True) and num_tokens >= 3584:
            return True
        if self._is_k5_bf16_fallback():
            return num_tokens <= 16
        return num_tokens <= 256

    def _should_use_native_wqb(self, num_tokens: int) -> bool:
        """SM90a native wq_b dispatch decision for the active TP size, fallback mode, and token count."""
        if num_tokens <= 0:
            return False
        if getattr(self, "_prealigned_k128_wqb", False):
            return True
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return num_tokens <= 16384
        if getattr(self, "_attn_hight_e8m0", True) and num_tokens >= (
            2048 if self.tp_size <= 4 else 4096
        ):
            return True
        if self._is_wqb_bf16_fallback():
            return num_tokens <= (64 if self.tp_size <= 4 else 32)
        return num_tokens <= (512 if self.tp_size <= 4 else 640)

    def _should_fuse_wqb_rope(self, num_tokens: int, positions: torch.Tensor) -> bool:
        """Fuse Q-RoPE into wq_b when fused epilogue beats separate Q-RoPE pass."""
        cos_sin = self.rotary_emb.cos_sin_cache
        cfg = getattr(self, "cfg", None)
        is_blk128 = cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128)
        in_range = (
            (num_tokens > 0)
            if getattr(self, "_prealigned_k128_wqb", False)
            else (
                (0 < num_tokens <= 16384)
                if is_blk128
                else (
                    (0 < num_tokens <= 64)
                    or (
                        getattr(self, "_attn_hight_e8m0", True)
                        and num_tokens >= (2048 if self.tp_size <= 4 else 4096)
                    )
                )
            )
        )
        return (
            in_range
            and self.rope_head_dim == 64
            and self.nope_head_dim % 64 == 0
            and positions.is_cuda
            and cos_sin.is_cuda
            and cos_sin.dtype == torch.float32
        )

    def _should_use_native_wo(self, num_tokens: int) -> bool:
        """SM90a native wo_a + wo_b dispatch decision for the active TP size, fallback mode, and token count."""
        if num_tokens <= 0:
            return False
        if getattr(self, "_prealigned_k128_wo", False):
            return True
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return num_tokens <= 16384
        if getattr(self, "_attn_hight_e8m0", True) and num_tokens >= (
            2048 if self.tp_size <= 4 else 6144
        ):
            return True
        if self._is_wo_bf16_fallback():
            return num_tokens <= 16
        return num_tokens <= (256 if self.tp_size <= 4 else 384)

    def _small_t_limit_k5(self) -> int:
        """Max T covered by native SM90a K5 under the active fallback."""
        if getattr(self, "_prealigned_k128_k5", False):
            return 16384
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return 16384
        return 16 if self._is_k5_bf16_fallback() else 256

    def _small_t_limit_wqb(self) -> int:
        """Max T covered by native SM90a wq_b under the active fallback."""
        if getattr(self, "_prealigned_k128_wqb", False):
            return 16384
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return 16384
        if self._is_wqb_bf16_fallback():
            return 64 if self.tp_size <= 4 else 32
        return 512 if self.tp_size <= 4 else 640

    def _small_t_limit_wo(self) -> int:
        """Max T covered by native SM90a wo_a+wo_b under the active fallback."""
        if getattr(self, "_prealigned_k128_wo", False):
            return 16384
        cfg = getattr(self, "cfg", None)
        if cfg is not None and getattr(cfg, "weight_block_size", None) == (128, 128):
            return 16384
        if self._is_wo_bf16_fallback():
            return 16
        return 256 if self.tp_size <= 4 else 384

    def _wo_b_proj(self, z: torch.Tensor) -> torch.Tensor:
        if self._bf16_wo_b is not None:
            out = F.linear(z, self._bf16_wo_b)
            if self.wo_b.reduce_results and self.tp_size > 1:
                out = tensor_model_parallel_all_reduce(out)
            return out
        return self.wo_b(z)

    def _can_use_mla_fp8_only_common(self, num_tokens: int) -> bool:
        if not (
            self.use_native_sm90
            and getattr(self.mla_backend, "supports_fp8_only_kwarg", False)
            and self.tp_size in (4, 8)
            and num_tokens >= (17 if self.tp_size == 4 else 65)
            and self._should_use_native_wo(num_tokens)
            and self.padded_heads == self.n_local_heads
            and ops.has_native_attn_proj()
            and ops.has_native_op("attn_wo_ab_small_t")
            and ops.has_native_op("attn_wo_ab_from_fp8")
        ):
            return False
        wo_a_in = self.n_heads * self.head_dim // self.n_groups
        wo_b_in = self.n_local_groups * self.o_lora_rank
        if wo_a_in != 4096 or wo_b_in not in (1024, 2048):
            return False
        pair_woa = self._small_t_wo_a or self._row_major_fp8_pair(self.wo_a, wo_a_in)
        pair_wob = self._small_t_wo_b or self._row_major_fp8_pair(self.wo_b, wo_b_in)
        if pair_woa is None or pair_wob is None:
            return False
        if getattr(self, "_prealigned_k128_wo", False):
            return True
        if (
            pair_woa[1].dtype == torch.float32
            and pair_wob[1].dtype == torch.float32
            and pair_woa[1].ndim == 2
            and pair_woa[1].shape[0] * 128 == pair_woa[0].shape[0]
            and pair_woa[1].shape[1] * 128 == pair_woa[0].shape[1]
        ):
            return num_tokens >= (33 if self.tp_size == 4 else 65)
        return False

    def _can_use_mla_fp8_only_for_step(
        self, num_tokens: int, hidden_states: torch.Tensor, mode: str
    ) -> bool:
        """True iff this step is guaranteed to run SparseMLA CTX_FP8_BLK128 (zero BF16 attn_out alloc)."""
        return (
            mode == "prefill"
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and bool(getattr(self.mla_backend, "fp8_wo_handoff", False))
            and (num_tokens <= 512 or not torch.cuda.is_current_stream_capturing())
            and self._can_use_mla_fp8_only_common(num_tokens)
        )

    def _can_use_mla_fp8_only(self, num_tokens: int, attn_out: torch.Tensor) -> bool:
        """True iff `_project_wo_a_bf16_direct(attn_out)` will consume CTX_FP8_BLK128 directly."""
        if not (
            attn_out.is_cuda
            and attn_out.dtype == torch.bfloat16
            and (attn_out.is_contiguous() or (attn_out.dim() == 3 and attn_out.stride() == (0, 0, 0)))
            and attn_out.storage_offset() == 0
        ):
            return False
        return KeelDeepSeekV41Attention._can_use_mla_fp8_only_common(self, num_tokens)

    def _project_wo_a_bf16_direct(self, attn_out_bf16: torch.Tensor) -> torch.Tensor:
        """Zero-inv-RoPE BF16 ``wo_a`` -> ``wo_b`` projection for ``CTX_BF16_RAW`` outputs."""
        num_tokens = attn_out_bf16.shape[0]
        if (
            self._should_use_native_wo(num_tokens)
            and attn_out_bf16.is_cuda
            and attn_out_bf16.dtype == torch.bfloat16
            and ops.has_native_attn_proj()
        ):
            wo_a_in = self.n_heads * self.head_dim // self.n_groups
            wo_b_in = self.n_local_groups * self.o_lora_rank
            pair_woa = self._small_t_wo_a or self._row_major_fp8_pair(self.wo_a, wo_a_in)
            pair_wob = self._small_t_wo_b or self._row_major_fp8_pair(self.wo_b, wo_b_in)
            if (
                pair_woa is not None
                and pair_wob is not None
                and wo_a_in == 4096
                and wo_b_in in (1024, 2048)
            ):
                attn_in = (
                    attn_out_bf16
                    if (
                        self.padded_heads == self.n_local_heads
                        and (
                            attn_out_bf16.is_contiguous()
                            or (attn_out_bf16.dim() == 3 and attn_out_bf16.stride() == (0, 0, 0))
                        )
                    )
                    else attn_out_bf16[:, : self.n_local_heads, :].contiguous()
                )
                out = ops.attn_wo_ab_small_t(
                    attn_in,
                    pair_woa[0],
                    pair_woa[1],
                    pair_wob[0],
                    pair_wob[1],
                    out_fp32=False,
                    act_blk128=(
                        (
                            pair_woa[1].dtype == torch.float32
                            and pair_wob[1].dtype == torch.float32
                        )
                        or num_tokens >= 1024
                    ),
                )
                if self.wo_b.reduce_results and self.tp_size > 1:
                    out = tensor_model_parallel_all_reduce(out)
                return out

        attn_slice = (
            attn_out_bf16
            if self.padded_heads == self.n_local_heads
            else attn_out_bf16[:, : self.n_local_heads, :]
        )
        grouped_x = attn_slice.reshape(num_tokens, self.n_local_groups, -1)
        if self._bf16_wo_a is not None:
            z = torch.empty(
                (num_tokens, self.n_local_groups, self.o_lora_rank),
                dtype=grouped_x.dtype,
                device=grouped_x.device,
            )
            torch.bmm(
                grouped_x.transpose(0, 1),
                self._bf16_wo_a.transpose(1, 2),
                out=z.transpose(0, 1),
            )
            return self._wo_b_proj(z.flatten(1))

        weight = self.wo_a.weight
        if weight.dtype in (torch.bfloat16, torch.float16, torch.float32):
            grouped_w = weight.view(self.n_local_groups, self.o_lora_rank, -1)
            z = torch.empty(
                (num_tokens, self.n_local_groups, self.o_lora_rank),
                dtype=grouped_x.dtype,
                device=grouped_x.device,
            )
            torch.bmm(
                grouped_x.transpose(0, 1),
                grouped_w.transpose(1, 2),
                out=z.transpose(0, 1),
            )
            return self._wo_b_proj(z.flatten(1))

        # Fallback for raw 2D FP8 wo_a when neither BF16 conversion nor --prefill-bf16-attn-proj
        # is active: dequantize once and cache when not capturing a CUDA Graph.
        if weight.dtype == torch.float8_e4m3fn and weight.ndim == 2:
            w_scale = (
                self.wo_a.weight_scale
                if hasattr(self.wo_a, "weight_scale")
                else self.wo_a.weight_scale_inv
            )
            if w_scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
                from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                    dequant_mxfp8_to_bf16,
                )

                w_deq = dequant_mxfp8_to_bf16(weight.contiguous(), w_scale.contiguous())
            else:
                w_deq = ops._dequant_fp8_block_2d(
                    weight.contiguous(), w_scale.contiguous()
                )
            grouped_w = (
                w_deq.to(grouped_x.dtype)
                .view(self.n_local_groups, self.o_lora_rank, -1)
                .contiguous()
            )
            if grouped_x.dtype == torch.bfloat16 and (
                not grouped_x.is_cuda or not torch.cuda.is_current_stream_capturing()
            ):
                self._bf16_wo_a = grouped_w
            z = torch.empty(
                (num_tokens, self.n_local_groups, self.o_lora_rank),
                dtype=grouped_x.dtype,
                device=grouped_x.device,
            )
            torch.bmm(
                grouped_x.transpose(0, 1),
                grouped_w.transpose(1, 2),
                out=z.transpose(0, 1),
            )
            return self._wo_b_proj(z.flatten(1))

        # Humming W8A16 or non-3D quant method accepting BF16 directly without quantization.
        qm = getattr(self.wo_a, "quant_method", None)
        fp8_linear = getattr(qm, "fp8_linear", None) if qm is not None else None
        if qm is not None and (hasattr(fp8_linear, "layer_config") or weight.ndim != 3):
            z = qm.apply(self.wo_a, grouped_x)
            return self._wo_b_proj(z.reshape(num_tokens, self.n_local_groups * self.o_lora_rank))

        # DeepGEMM 3D grouped FP8 weight [G, R, D]: block-quantize grouped_x directly (no inv-RoPE).
        from vllm.utils.deep_gemm import fp8_einsum

        qx, qs = _quantize_grouped_bf16_fp8_for_einsum(
            grouped_x,
            block_k=self._einsum_recipe[2],
            tma_aligned_scales=self._tma_aligned_scales,
        )
        weight_scale = (
            self.wo_a.weight_scale
            if hasattr(self.wo_a, "weight_scale")
            else self.wo_a.weight_scale_inv
        )
        z = torch.empty(
            (num_tokens, self.n_local_groups, self.o_lora_rank),
            dtype=torch.bfloat16,
            device=grouped_x.device,
        )
        fp8_einsum(
            "bhr,hdr->bhd",
            (qx, qs),
            (weight, weight_scale),
            z,
            recipe=self._einsum_recipe,
        )
        return self._wo_b_proj(z.flatten(1))

    def _try_fused_idx_weights_and_kv_score(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.indexer is None or self.compressor is None:
            return None
        num_tokens = hidden_states.shape[0]
        max_t = 16 if self.compressor.has_gate else 32
        w_wp = getattr(self.indexer.weights_proj, "weight", None)
        w_comp = getattr(self.compressor.fused_wkv_wgate, "weight", None)
        if (
            0 < num_tokens <= max_t
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and w_wp is not None
            and w_comp is not None
            and w_wp.is_cuda
            and w_comp.is_cuda
            and w_wp.dtype == torch.bfloat16
            and w_comp.dtype == torch.bfloat16
            and w_wp.is_contiguous()
            and w_comp.is_contiguous()
            and w_wp.ndim == 2
            and w_comp.ndim == 2
            and w_wp.shape[1] == hidden_states.shape[1]
            and w_comp.shape[1] == hidden_states.shape[1]
            and (hidden_states.shape[1] % 32) == 0
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "indexer_bf16_linear_dual_small_t")
        ):
            return torch.ops.keel_deepseek_v41.indexer_bf16_linear_dual_small_t(
                hidden_states, w_wp, w_comp, False, True
            )
        return None

    def _run_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.compressor is None and self.indexer is None:
            return self.fused_wqa_wkv(hidden_states)[0], None, None

        if (
            self.aux_streams is not None
            and len(self.ln_events) >= 3
            and hidden_states.shape[0] <= 256
        ):
            if (
                self.compressor is not None
                and self.indexer is not None
                and hidden_states.shape[0] <= (16 if self.compressor.has_gate else 32)
            ):
                main_stream = torch.cuda.current_stream(hidden_states.device)
                hidden_states.record_stream(self.aux_streams[0])
                qr_kv, (dual_out,) = execute_in_parallel(
                    lambda: self.fused_wqa_wkv(hidden_states)[0],
                    [lambda: self._try_fused_idx_weights_and_kv_score(hidden_states)],
                    self.ln_events[0],
                    self.ln_events[1:2],
                    self.aux_streams[:1],
                    enable=True,
                )
                if dual_out is not None:
                    idx_weights, kv_score = dual_out
                    idx_weights.record_stream(main_stream)
                    kv_score.record_stream(main_stream)
                    return qr_kv, kv_score, idx_weights
                return (
                    qr_kv,
                    self.compressor.project_kv_score(hidden_states),
                    self.indexer.project_weights(hidden_states),
                )
            main_stream = torch.cuda.current_stream(hidden_states.device)
            aux_fns: list[Any] = [None, None]
            if self.compressor is not None:
                comp = self.compressor
                hidden_states.record_stream(self.aux_streams[0])
                aux_fns[0] = lambda: comp.project_kv_score(hidden_states)
            if self.indexer is not None:
                idx = self.indexer
                hidden_states.record_stream(self.aux_streams[1])
                aux_fns[1] = lambda: idx.project_weights(hidden_states)
            qr_kv, (kv_score, idx_weights) = execute_in_parallel(
                lambda: self.fused_wqa_wkv(hidden_states)[0],
                aux_fns,
                self.ln_events[0],
                self.ln_events[1:3],
                self.aux_streams[:2],
                enable=True,
            )
            if kv_score is not None:
                kv_score.record_stream(main_stream)
            if idx_weights is not None:
                idx_weights.record_stream(main_stream)
            return qr_kv, kv_score, idx_weights

        qr_kv = self.fused_wqa_wkv(hidden_states)[0]
        kv_score = (
            self.compressor.project_kv_score(hidden_states)
            if self.compressor is not None
            else None
        )
        idx_weights = (
            self.indexer.project_weights(hidden_states)
            if self.indexer is not None
            else None
        )
        return qr_kv, kv_score, idx_weights

    def _insert_swa_and_rope_q(
        self,
        kv: torch.Tensor,
        q: torch.Tensor | None,
        positions: torch.Tensor,
        swa_ring: torch.Tensor,
        swa_meta: KeelSwaStepMetadata,
        mode: str,
    ) -> None:
        cos_sin = self.rotary_emb.cos_sin_cache
        if mode == "prefill" and swa_meta.prefill_swa_staging_rings is not None:
            _insert_prefill_swa(swa_meta, kv, q, positions, cos_sin)
            return

        if mode == "mixed":
            n_dec = swa_meta.num_decode_tokens
            if n_dec > 0 and swa_meta.decode_view is not None:
                dv = swa_meta.decode_view
                ops.swa_rope_quant_insert(
                    kv=kv[:n_dec],
                    q=q[:n_dec] if q is not None else None,
                    positions=positions[:n_dec],
                    cos_sin_cache=cos_sin,
                    swa_rings=swa_ring,
                    req_slot_ids=dv.req_slot_ids,
                    row_requests=dv.row_requests,
                    ring_cap=dv.swa_ring_cap,
                    ring_stride_bytes=dv.swa_ring_stride_bytes,
                )
            if swa_meta.num_prefill_tokens > 0 and swa_meta.prefill_view is not None:
                pv = swa_meta.prefill_view
                _insert_prefill_swa(
                    pv,
                    kv[n_dec:],
                    q[n_dec:] if q is not None else None,
                    positions[n_dec:],
                    cos_sin,
                )
            return

        ops.swa_rope_quant_insert(
            kv=kv,
            q=q,
            positions=positions,
            cos_sin_cache=cos_sin,
            swa_rings=swa_ring,
            req_slot_ids=swa_meta.req_slot_ids,
            row_requests=swa_meta.row_requests,
            ring_cap=swa_meta.swa_ring_cap,
            ring_stride_bytes=swa_meta.swa_ring_stride_bytes,
        )

    def _commit_prefill_swa(
        self,
        swa_ring: torch.Tensor,
        pf_meta: KeelSwaStepMetadata,
    ) -> None:
        if pf_meta.prefill_swa_staging_rings is None:
            return
        _commit_staging(pf_meta, swa_ring)

    def forward_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        step_meta: LayerStepMetadata,
    ) -> None:
        """Long-KV-only path used at the prefill cut layer during Stage 1 (Early).

        Populates only the long-range NVFP4 latent cache and MXFP4 Indexer K cache
        over all Early rows. Cut-layer SWA belongs strictly to Stage 2 (Late) so
        the trailing Late window writes cleanly through ``prefill_swa_staging_rings``
        without overflowing or aliasing the persistent SWA ring.
        """
        if self.compressor is None:
            return
        kv_score = self.compressor.project_kv_score(hidden_states)
        swa_meta = step_meta.swa_metadata
        latent = self.compressor.compress_and_insert_b1(
            kv_score,
            positions,
            self.rotary_emb.cos_sin_cache,
            workspace=self.workspace,
            swa_meta=swa_meta,
            mode=step_meta.mode,
        )
        if self.indexer is not None and self.indexer.owns_k:
            idx_meta = step_meta.indexer_metadata_by_source[self.layer_id]
            self.indexer.produce_mxfp4_k(
                latent,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.workspace.index_k_caches[self.layer_id],
                idx_meta.slot_mapping,
                step_meta=step_meta,
                indexer_metadata=idx_meta,
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        skip_long_kv_write: bool = False,
        before_mla_hook: Callable[[], None] | None = None,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        mode = step_meta.mode
        if self._can_use_mla_fp8_only_for_step(num_tokens, hidden_states, mode):
            # Avoid a 268 MB BF16 allocation at T=16384 when
            # the FP8 handoff needs only the output pointer as a key.
            attn_out = torch.empty(
                (1,), dtype=hidden_states.dtype, device=hidden_states.device
            ).as_strided((num_tokens, self.padded_heads, self.head_dim), (0, 0, 0))
        else:
            attn_out = torch.empty(
                (num_tokens, self.padded_heads, self.head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

        k5_pair = (
            (self._small_t_wqa_wkv or self._row_major_fp8_pair(self.fused_wqa_wkv, self.hidden_size))
            if (
                self._should_use_native_k5(num_tokens)
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and ops.has_native_attn_proj()
            )
            else None
        )

        swa_ring = self.workspace.swa_rings[self.layer_id]
        swa_meta = step_meta.swa_metadata
        packed_pair = (
            _ensure_packed_topk_buffers(self.workspace)
            if self._supports_prepacked_topk
            else None
        )
        topk_indices = step_meta.indexer_view(self.workspace.topk_indices_buffer)
        if packed_pair is not None and step_meta.indexer_rows is not None:
            packed_pair = (
                step_meta.indexer_view(packed_pair[0]),
                step_meta.indexer_view(packed_pair[1]),
            )
        tp_handle, tp_row_cap = (
            _ensure_indexer_tp_handle(self.workspace, hidden_states.device)
            if (self.indexer is not None and self.kv_source_layer_id is not None)
            else (0, 0)
        )

        # Fuse SWA K-RoPE + MXFP8 quant + planar ring insert directly into K5 DualRMSNorm
        # epilogue whenever K5 runs from prequantized FP8, WQB fuses Q-RoPE (so q=None for SWA),
        # and SWA writes directly to `swa_ring` (eliminates 40x swa_rope_quant_insert launches
        # and up to 41.9 MB/step BF16 kv_out re-read!).
        pair_wqb_preflight = (
            (self._small_t_wq_b or self._row_major_fp8_pair(self.wq_b, self.q_lora_rank))
            if (
                self._should_use_native_wqb(num_tokens)
                and hidden_states.is_cuda
                and hidden_states.dtype == torch.bfloat16
                and ops.has_native_attn_proj()
            )
            else None
        )
        wqb_fuses_rope = pair_wqb_preflight is not None and self._should_fuse_wqb_rope(
            num_tokens, positions
        )
        k5_fp8_swa_op = (
            getattr(
                getattr(torch.ops, "keel_deepseek_v41", None),
                "mhc_attn_k5_from_fp8_swa",
                None,
            )
            if ops.has_native_ops()
            else None
        )
        k5_small_t_swa_op = (
            getattr(
                getattr(torch.ops, "keel_deepseek_v41", None),
                "mhc_attn_k5_small_t_swa",
                None,
            )
            if (
                ops.has_native_ops()
                and os.environ.get("KEEL_DEEPSEEK_V41_K5_SMALL_T_SWA", "1").strip().lower()
                not in ("0", "false", "off")
            )
            else None
        )
        # Fuse SWA K-RoPE + MXFP8 quant + planar ring insert directly into K5 DualRMSNorm
        # epilogue, supporting both uniform staging rings and ragged staging_runs via
        # per-request byte-offset/cap lookup tables.
        k5_swa_req_offs: torch.Tensor | None = None
        k5_swa_req_caps: torch.Tensor | None = None
        staging_runs = getattr(swa_meta, "staging_runs", ())
        if mode == "prefill" and swa_meta.prefill_swa_staging_rings is not None:
            k5_swa_rings = swa_meta.prefill_swa_staging_rings
            k5_swa_slot_ids = swa_meta.prefill_swa_staging_slot_ids
            k5_swa_cap = int(swa_meta.prefill_swa_staging_cap)
            k5_swa_stride = int(swa_meta.prefill_swa_staging_stride_bytes)
            if staging_runs:
                k5_swa_req_offs = getattr(
                    swa_meta, "prefill_swa_staging_req_byte_offsets", None
                )
                k5_swa_req_caps = getattr(
                    swa_meta, "prefill_swa_staging_req_caps", None
                )
        else:
            k5_swa_rings = swa_ring
            k5_swa_slot_ids = getattr(swa_meta, "req_slot_ids", None)
            k5_swa_cap = int(getattr(swa_meta, "swa_ring_cap", 0))
            k5_swa_stride = int(getattr(swa_meta, "swa_ring_stride_bytes", 0))

        k5_swa_supports_ragged = False
        if k5_fp8_swa_op is not None and staging_runs:
            cached_flag = getattr(self, "_k5_swa_supports_ragged", None)
            if cached_flag is None:
                try:
                    ov = getattr(k5_fp8_swa_op, "default", k5_fp8_swa_op)
                    schema = getattr(ov, "_schema", None)
                    cached_flag = bool(
                        schema is not None
                        and any(a.name == "req_ring_byte_offsets" for a in schema.arguments)
                    )
                except Exception:
                    cached_flag = False
                self._k5_swa_supports_ragged = cached_flag
            k5_swa_supports_ragged = bool(cached_flag)

        ragged_ok = (not staging_runs) or (
            k5_swa_supports_ragged
            and k5_swa_req_offs is not None
            and k5_swa_req_caps is not None
            and k5_swa_req_offs.is_cuda
            and k5_swa_req_caps.is_cuda
        )

        swa_row_reqs = getattr(swa_meta, "row_requests", None)
        swa_common_ok = (
            k5_pair is not None
            and wqb_fuses_rope
            and mode != "mixed"
            and ragged_ok
            and self.head_dim == ops.HEAD_DIM
            and k5_swa_rings is not None
            and k5_swa_rings.is_cuda
            and positions.is_cuda
            and self.rotary_emb.cos_sin_cache.is_cuda
            and k5_swa_slot_ids is not None
            and k5_swa_slot_ids.is_cuda
            and swa_row_reqs is not None
            and swa_row_reqs.is_cuda
        )
        can_fuse_swa_in_k5 = (
            swa_common_ok
            and prequant_fp8 is not None
            and num_tokens > 32
            and self._prealigned_k128_k5
            and k5_fp8_swa_op is not None
        )
        can_fuse_swa_in_k5_small_t = (
            swa_common_ok
            and 0 < num_tokens <= 32
            and hidden_states.shape[1] == 5120
            and k5_pair is not None
            and k5_pair[0].shape[0] <= 4096
            and k5_small_t_swa_op is not None
        )
        swa_inserted_in_k5 = False

        def _run_k5() -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal swa_inserted_in_k5
            assert k5_pair is not None
            if can_fuse_swa_in_k5:
                assert prequant_fp8 is not None and k5_fp8_swa_op is not None
                assert k5_swa_slot_ids is not None
                swa_inserted_in_k5 = True
                if staging_runs:
                    return k5_fp8_swa_op(
                        prequant_fp8[0],
                        prequant_fp8[1],
                        k5_pair[0],
                        k5_pair[1],
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        float(self.eps),
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        k5_swa_rings,
                        k5_swa_slot_ids,
                        swa_meta.row_requests,
                        k5_swa_cap,
                        k5_swa_stride,
                        None,
                        k5_swa_req_offs,
                        k5_swa_req_caps,
                    )
                return k5_fp8_swa_op(
                    prequant_fp8[0],
                    prequant_fp8[1],
                    k5_pair[0],
                    k5_pair[1],
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    float(self.eps),
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    k5_swa_rings,
                    k5_swa_slot_ids,
                    swa_meta.row_requests,
                    k5_swa_cap,
                    k5_swa_stride,
                    None,
                )
            if can_fuse_swa_in_k5_small_t:
                assert k5_small_t_swa_op is not None and k5_swa_slot_ids is not None
                swa_inserted_in_k5 = True
                act_blk128_flag = bool(k5_pair[1].dtype == torch.float32 or num_tokens >= 1024)
                if staging_runs:
                    return k5_small_t_swa_op(
                        hidden_states,
                        k5_pair[0],
                        k5_pair[1],
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        float(self.eps),
                        act_blk128_flag,
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        k5_swa_rings,
                        k5_swa_slot_ids,
                        swa_meta.row_requests,
                        k5_swa_cap,
                        k5_swa_stride,
                        None,
                        k5_swa_req_offs,
                        k5_swa_req_caps,
                    )
                return k5_small_t_swa_op(
                    hidden_states,
                    k5_pair[0],
                    k5_pair[1],
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    float(self.eps),
                    act_blk128_flag,
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    k5_swa_rings,
                    k5_swa_slot_ids,
                    swa_meta.row_requests,
                    k5_swa_cap,
                    k5_swa_stride,
                    None,
                )
            if (
                prequant_fp8 is not None
                and num_tokens > 32
                and self._prealigned_k128_k5
                and ops.has_native_ops()
            ):
                k5_fp8_op = getattr(
                    getattr(torch.ops, "keel_deepseek_v41", None),
                    "mhc_attn_k5_from_fp8",
                    None,
                )
                if k5_fp8_op is not None:
                    return k5_fp8_op(
                        prequant_fp8[0],
                        prequant_fp8[1],
                        k5_pair[0],
                        k5_pair[1],
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        float(self.eps),
                    )
            return ops.attn_k5_small_t(
                hidden_states,
                k5_pair[0],
                k5_pair[1],
                self.q_norm.weight.data,
                self.kv_norm.weight.data,
                rms_eps=self.eps,
                act_blk128=(k5_pair[1].dtype == torch.float32 or num_tokens >= 1024),
            )

        def _project_q_and_insert_swa(
            qr_in: torch.Tensor,
            kv_in: torch.Tensor,
            *,
            overlap_swa_stream: torch.cuda.Stream | None = None,
        ) -> torch.Tensor:
            q_roped_in_wqb = False
            pair_wqb = None
            if (
                self._should_use_native_wqb(num_tokens)
                and qr_in.is_cuda
                and qr_in.dtype == torch.bfloat16
                and ops.has_native_attn_proj()
            ):
                pair_wqb = pair_wqb_preflight or self._small_t_wq_b or self._row_major_fp8_pair(
                    self.wq_b, self.q_lora_rank
                )
            fuse_rope = pair_wqb is not None and self._should_fuse_wqb_rope(num_tokens, positions)

            # When K5 epilogue already inserted SWA K-RoPE MXFP8 and WQB fuses Q-RoPE,
            # only WQB_RoPE runs (zero separate swa_rope_quant_insert launch or event overhead!).
            if swa_inserted_in_k5 and fuse_rope:
                assert pair_wqb is not None
                q = ops.attn_wqb_rope(
                    qr_in,
                    pair_wqb[0],
                    pair_wqb[1],
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    head_dim=self.head_dim,
                    nope_dim=self.nope_head_dim,
                    act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                )
            elif (
                fuse_rope
                and overlap_swa_stream is not None
                and len(self.ln_events) >= 2
                and num_tokens <= 128
            ):
                # When WQB fuses Q-RoPE, swa_rope_quant_insert(kv, q=None) has zero dependency on q,
                # so on non-Indexer layers we overlap SWA insertion on aux_stream with WQB_RoPE!
                assert pair_wqb is not None
                cur_stream = torch.cuda.current_stream(qr_in.device)
                ev_swa_fork, ev_swa_join = self.ln_events[0], self.ln_events[1]
                ev_swa_fork.record(cur_stream)
                with torch.cuda.stream(overlap_swa_stream):
                    overlap_swa_stream.wait_event(ev_swa_fork)
                    self._insert_swa_and_rope_q(
                        kv_in, None, positions, swa_ring, swa_meta, mode
                    )
                    ev_swa_join.record(overlap_swa_stream)
                q = ops.attn_wqb_rope(
                    qr_in,
                    pair_wqb[0],
                    pair_wqb[1],
                    positions,
                    self.rotary_emb.cos_sin_cache,
                    head_dim=self.head_dim,
                    nope_dim=self.nope_head_dim,
                    act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                )
                cur_stream.wait_event(ev_swa_join)
            else:
                if pair_wqb is not None:
                    if fuse_rope:
                        q = ops.attn_wqb_rope(
                            qr_in,
                            pair_wqb[0],
                            pair_wqb[1],
                            positions,
                            self.rotary_emb.cos_sin_cache,
                            head_dim=self.head_dim,
                            nope_dim=self.nope_head_dim,
                            act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                        )
                        q_roped_in_wqb = True
                    else:
                        q = ops.attn_wqb_small_t(
                            qr_in,
                            pair_wqb[0],
                            pair_wqb[1],
                            head_dim=self.head_dim,
                            act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                        )
                elif self._bf16_wq_b is not None:
                    q = F.linear(qr_in, self._bf16_wq_b).view(
                        num_tokens, self.n_local_heads, self.head_dim
                    )
                else:
                    q = self.wq_b(qr_in).view(num_tokens, self.n_local_heads, self.head_dim)
                if not (swa_inserted_in_k5 and q_roped_in_wqb):
                    self._insert_swa_and_rope_q(
                        kv_in,
                        None if q_roped_in_wqb else q,
                        positions,
                        swa_ring,
                        swa_meta,
                        mode,
                    )
            if self.padded_heads > self.n_local_heads:
                q_padded = torch.zeros(
                    (num_tokens, self.padded_heads, self.head_dim),
                    dtype=q.dtype,
                    device=q.device,
                )
                q_padded[:, : self.n_local_heads, :] = q
                return q_padded
            return q

        aux_stream = self.aux_streams[0] if self.aux_streams else None

        # Side-stream Indexer overlap up to T <= 1024 (covers B=128 K=4 T=640):
        # aux_stream reads qr after ev_k5_done while main_stream runs WQB+SWA_insert
        # using disjoint qr_fp8 scratch and events.
        overlap_idx_max_t = int(os.environ.get("KEEL_DEEPSEEK_V41_OVERLAP_INDEXER_MAX_T", "1024"))
        can_overlap_indexer = (
            not skip_long_kv_write
            and self.indexer is not None
            and self.kv_source_layer_id is not None
            and aux_stream is not None
            and len(self.ln_events) >= 3
            and num_tokens <= overlap_idx_max_t
        )

        pregathered_decode_shadow = False
        if can_overlap_indexer:
            assert self.indexer is not None and self.kv_source_layer_id is not None
            assert aux_stream is not None
            main_stream = torch.cuda.current_stream(hidden_states.device)
            ev_start, ev_k5_done, ev_idx_done = (
                self.ln_events[0],
                self.ln_events[1],
                self.ln_events[2],
            )
            idx_meta = step_meta.indexer_metadata_by_source[self.kv_source_layer_id]
            pos_buf = packed_pair[0] if packed_pair is not None else None
            cnt_buf = packed_pair[1] if packed_pair is not None else None
            causal_limits = _get_step_causal_limits(
                self.workspace,
                positions,
                num_tokens,
                self.indexer.compress_ratio,
                step_meta=step_meta,
            )
            next_gen = getattr(self.workspace, "_topk_generation", 0) + 1
            mla_cache_aux = self.workspace.mla_latent_caches.get(self.kv_source_layer_id)
            mla_meta_aux = step_meta.mla_metadata_by_source.get(self.kv_source_layer_id)

            ev_start.record(main_stream)
            if k5_pair is not None:
                qr, kv = _run_k5()
            else:
                qr_kv = self.fused_wqa_wkv(hidden_states)[0]
                if (
                    qr_kv.is_cuda
                    and qr_kv.dtype == torch.bfloat16
                    and ops.has_native_dual_rmsnorm_split()
                ):
                    qr, kv = ops.attn_dual_rmsnorm_split(
                        qr_kv,
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        rms_eps=self.eps,
                    )
                else:
                    qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
                    qr, kv = fused_q_kv_rmsnorm(
                        qr, kv, self.q_norm.weight.data, self.kv_norm.weight.data, self.eps
                    )
            ev_k5_done.record(main_stream)

            overlap_idx_wqb = self.compressor is not None and len(self.ln_events) >= 5
            ev_dual_done = self.ln_events[3] if overlap_idx_wqb else None
            ev_idx_q_done = self.ln_events[4] if overlap_idx_wqb else None

            with torch.cuda.stream(aux_stream):
                aux_stream.wait_event(ev_start)
                hidden_states.record_stream(aux_stream)
                aux_prequant_fp8 = (
                    prequant_fp8
                    if (prequant_fp8 is not None and self._can_use_fp8_aux_projs(num_tokens))
                    else None
                )
                if aux_prequant_fp8 is not None:
                    aux_prequant_fp8[0].record_stream(aux_stream)
                    aux_prequant_fp8[1].record_stream(aux_stream)
                if positions.is_cuda:
                    positions.record_stream(aux_stream)
                if idx_meta.slot_mapping is not None and idx_meta.slot_mapping.is_cuda:
                    idx_meta.slot_mapping.record_stream(aux_stream)
                latent_aux: torch.Tensor | None = None
                if self.compressor is not None:
                    dual = (
                        None
                        if aux_prequant_fp8 is not None
                        else self._try_fused_idx_weights_and_kv_score(hidden_states)
                    )
                    if dual is not None:
                        idx_weights, kv_score_aux = dual
                    else:
                        idx_weights = self.indexer.project_weights(
                            hidden_states, prequant_fp8=aux_prequant_fp8
                        )
                        kv_score_aux = self.compressor.project_kv_score(
                            hidden_states, prequant_fp8=aux_prequant_fp8
                        )
                    if ev_dual_done is not None:
                        ev_dual_done.record(aux_stream)
                    latent_aux = self.compressor.compress_and_insert_b1(
                        kv_score_aux,
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        workspace=self.workspace,
                        swa_meta=swa_meta,
                        mode=mode,
                    )
                    if self.indexer.owns_k:
                        self.indexer.produce_mxfp4_k(
                            latent_aux,
                            positions,
                            self.rotary_emb.cos_sin_cache,
                            self.workspace.index_k_caches[self.kv_source_layer_id],
                            idx_meta.slot_mapping,
                            step_meta=step_meta,
                            indexer_metadata=idx_meta,
                        )
                else:
                    idx_weights = self.indexer.project_weights(
                        hidden_states, prequant_fp8=aux_prequant_fp8
                    )
                if not overlap_idx_wqb:
                    qr.record_stream(aux_stream)
                    aux_stream.wait_event(ev_k5_done)
                    index_q, index_q_scale, index_weights_out = (
                        self.indexer.prepare_q_and_maybe_bypass(
                            qr,
                            None,
                            idx_weights,
                            positions,
                            self.rotary_emb.cos_sin_cache,
                            self.workspace.index_k_caches[self.kv_source_layer_id],
                            idx_meta,
                            step_meta=step_meta,
                            topk_positions_out=pos_buf,
                            topk_counts_out=cnt_buf,
                        )
                    )

            if overlap_idx_wqb:
                # Overlap WQB+SWA and indexer Q projection on main_stream with KV
                # compression and K quantization on aux_stream.
                assert ev_dual_done is not None and ev_idx_q_done is not None
                q = _project_q_and_insert_swa(qr, kv)
                main_stream.wait_event(ev_dual_done)
                idx_weights.record_stream(main_stream)
                index_q, index_q_scale, index_weights_out = (
                    self.indexer.prepare_q_and_maybe_bypass(
                        qr,
                        None,
                        idx_weights,
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        self.workspace.index_k_caches[self.kv_source_layer_id],
                        idx_meta,
                        step_meta=step_meta,
                        topk_positions_out=pos_buf,
                        topk_counts_out=cnt_buf,
                    )
                )
                ev_idx_q_done.record(main_stream)

            with torch.cuda.stream(aux_stream):
                if overlap_idx_wqb:
                    assert ev_idx_q_done is not None
                    aux_stream.wait_event(ev_idx_q_done)
                    if index_q is not None:
                        index_q.record_stream(aux_stream)
                    if index_q_scale is not None:
                        index_q_scale.record_stream(aux_stream)
                    if index_weights_out is not None:
                        index_weights_out.record_stream(aux_stream)
                if causal_limits is not None:
                    causal_limits.record_stream(aux_stream)
                wrote_packed = self.indexer.score_topk(
                    hidden_states,
                    index_q,
                    index_q_scale,
                    index_weights_out,
                    positions=positions,
                    swa_meta=swa_meta,
                    indexer_metadata=idx_meta,
                    rescore_workspace=self.workspace.shared_scratch,
                    full_scan_workspace=self.workspace.shared_scratch,
                    step_meta=step_meta,
                    topk_positions_out=pos_buf,
                    topk_counts_out=cnt_buf,
                    row_causal_limits=causal_limits if index_q is not None else None,
                    tp_handle=tp_handle,
                    tp_row_cap=tp_row_cap,
                    mode=mode,
                )
                # Overlap Decode/Verify shadow KV gather right behind score_topk on aux_stream
                # while main_stream runs WQB_RoPE + SWA insert.
                if (
                    wrote_packed
                    and mode in ("decode", "verify")
                    and mla_cache_aux is not None
                    and pos_buf is not None
                    and cnt_buf is not None
                    and os.environ.get("KEEL_DEEPSEEK_V41_OVERLAP_SHADOW_GATHER", "1") != "0"
                ):
                    pregather_fn = getattr(
                        self.mla_backend, "try_pregather_decode_shadow_kv", None
                    )
                    if pregather_fn is not None:
                        if self.compressor is not None:
                            inv_shadow = getattr(self.mla_backend, "invalidate_shadow_kv", None)
                            if inv_shadow is not None:
                                inv_shadow(int(mla_cache_aux.data_ptr()))
                        pregathered_decode_shadow = bool(
                            pregather_fn(
                                mode_str=mode,
                                compress_ratio=self.compress_ratio,
                                num_rows=num_tokens,
                                mla_cache=mla_cache_aux,
                                swa_metadata=swa_meta,
                                mla_metadata=mla_meta_aux,
                                packed_pos=pos_buf,
                                packed_cnt=cnt_buf,
                                topk_generation=next_gen,
                                device=hidden_states.device,
                                stream=aux_stream,
                            )
                        )
                ev_idx_done.record(aux_stream)

            if not overlap_idx_wqb:
                q = _project_q_and_insert_swa(qr, kv)
            main_stream.wait_event(ev_idx_done)
            self.workspace._topk_generation = next_gen
            step_meta.topk_generation = next_gen
            step_meta.topk_packed = wrote_packed
            step_meta.topk_dense_causal = index_q is None
        else:
            if k5_pair is not None:
                seq_prequant_fp8 = (
                    prequant_fp8
                    if (prequant_fp8 is not None and self._can_use_fp8_aux_projs(num_tokens))
                    else None
                )
                if skip_long_kv_write or (self.compressor is None and self.indexer is None):
                    qr, kv = _run_k5()
                    kv_score = None
                    idx_weights = (
                        self.indexer.project_weights(
                            hidden_states, prequant_fp8=seq_prequant_fp8
                        )
                        if self.indexer is not None
                        else None
                    )
                else:
                    aux_fns: list[Any] = [None, None]
                    if self.compressor is not None:
                        comp = self.compressor
                        aux_fns[0] = lambda: comp.project_kv_score(
                            hidden_states, prequant_fp8=seq_prequant_fp8
                        )
                    if self.indexer is not None:
                        idx = self.indexer
                        aux_fns[1] = lambda: idx.project_weights(
                            hidden_states, prequant_fp8=seq_prequant_fp8
                        )
                    if (
                        self.aux_streams is not None
                        and len(self.ln_events) >= 3
                        and num_tokens <= 256
                    ):
                        main_stream = torch.cuda.current_stream(hidden_states.device)
                        if aux_fns[0] is not None:
                            hidden_states.record_stream(self.aux_streams[0])
                            if seq_prequant_fp8 is not None:
                                seq_prequant_fp8[0].record_stream(self.aux_streams[0])
                                seq_prequant_fp8[1].record_stream(self.aux_streams[0])
                        if aux_fns[1] is not None:
                            hidden_states.record_stream(self.aux_streams[1])
                            if seq_prequant_fp8 is not None:
                                seq_prequant_fp8[0].record_stream(self.aux_streams[1])
                                seq_prequant_fp8[1].record_stream(self.aux_streams[1])
                        (qr, kv), (kv_score, idx_weights) = execute_in_parallel(
                            _run_k5,
                            aux_fns,
                            self.ln_events[0],
                            self.ln_events[1:3],
                            self.aux_streams[:2],
                            enable=True,
                        )
                        if kv_score is not None:
                            kv_score.record_stream(main_stream)
                        if idx_weights is not None:
                            idx_weights.record_stream(main_stream)
                    else:
                        qr, kv = _run_k5()
                        kv_score = aux_fns[0]() if aux_fns[0] is not None else None
                        idx_weights = aux_fns[1]() if aux_fns[1] is not None else None
            else:
                if skip_long_kv_write:
                    qr_kv = self.fused_wqa_wkv(hidden_states)[0]
                    kv_score = None
                    idx_weights = (
                        self.indexer.project_weights(hidden_states)
                        if self.indexer is not None
                        else None
                    )
                else:
                    qr_kv, kv_score, idx_weights = self._run_input_projections(hidden_states)

                if (
                    qr_kv.is_cuda
                    and qr_kv.dtype == torch.bfloat16
                    and ops.has_native_dual_rmsnorm_split()
                ):
                    qr, kv = ops.attn_dual_rmsnorm_split(
                        qr_kv,
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        rms_eps=self.eps,
                    )
                else:
                    qr, kv = qr_kv.split([self.q_lora_rank, self.head_dim], dim=-1)
                    qr, kv = fused_q_kv_rmsnorm(
                        qr, kv, self.q_norm.weight.data, self.kv_norm.weight.data, self.eps
                    )

            latent: torch.Tensor | None = None
            if not skip_long_kv_write and self.compressor is not None and kv_score is not None:

                def _run_compressor_and_b1_insert() -> torch.Tensor:
                    assert self.compressor is not None
                    return self.compressor.compress_and_insert_b1(
                        kv_score,
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        workspace=self.workspace,
                        swa_meta=swa_meta,
                        mode=mode,
                    )

                if aux_stream is not None and len(self.ln_events) >= 2 and num_tokens <= 256:
                    main_stream = torch.cuda.current_stream(kv_score.device)
                    kv_score.record_stream(aux_stream)
                    if positions.is_cuda:
                        positions.record_stream(aux_stream)
                    q, latent = maybe_execute_in_parallel(
                        lambda: _project_q_and_insert_swa(qr, kv),
                        _run_compressor_and_b1_insert,
                        self.ln_events[0],
                        self.ln_events[1],
                        aux_stream,
                    )
                    if latent is not None:
                        latent.record_stream(main_stream)
                else:
                    q = _project_q_and_insert_swa(qr, kv)
                    latent = _run_compressor_and_b1_insert()
            else:
                q = _project_q_and_insert_swa(qr, kv, overlap_swa_stream=aux_stream)

            if self.indexer is not None and self.kv_source_layer_id is not None:
                assert idx_weights is not None
                idx_latent = None if skip_long_kv_write else latent
                idx_meta = step_meta.indexer_metadata_by_source[self.kv_source_layer_id]
                pos_buf = packed_pair[0] if packed_pair is not None else None
                cnt_buf = packed_pair[1] if packed_pair is not None else None
                index_q, index_q_scale, index_weights_out = (
                    self.indexer.prepare_q_and_maybe_bypass(
                        qr,
                        idx_latent,
                        idx_weights,
                        positions,
                        self.rotary_emb.cos_sin_cache,
                        self.workspace.index_k_caches[self.kv_source_layer_id],
                        idx_meta,
                        step_meta=step_meta,
                        topk_positions_out=pos_buf,
                        topk_counts_out=cnt_buf,
                    )
                )
                causal_limits = (
                    _get_step_causal_limits(
                        self.workspace,
                        positions,
                        index_q.shape[0],
                        self.indexer.compress_ratio,
                        step_meta=step_meta,
                    )
                    if (index_q is not None and index_q.is_cuda)
                    else None
                )
                wrote_packed = self.indexer.score_topk(
                    hidden_states,
                    index_q,
                    index_q_scale,
                    index_weights_out,
                    positions=positions,
                    swa_meta=swa_meta,
                    indexer_metadata=idx_meta,
                    rescore_workspace=self.workspace.shared_scratch,
                    full_scan_workspace=self.workspace.shared_scratch,
                    step_meta=step_meta,
                    topk_positions_out=pos_buf,
                    topk_counts_out=cnt_buf,
                    row_causal_limits=causal_limits,
                    tp_handle=tp_handle,
                    tp_row_cap=tp_row_cap,
                    mode=mode,
                )
                next_gen = getattr(self.workspace, "_topk_generation", 0) + 1
                self.workspace._topk_generation = next_gen
                step_meta.topk_generation = next_gen
                step_meta.topk_packed = wrote_packed
                step_meta.topk_dense_causal = index_q is None

        mla_cache = (
            self.workspace.mla_latent_caches.get(self.kv_source_layer_id)
            if self.kv_source_layer_id is not None
            else None
        )
        if (
            not skip_long_kv_write
            and not pregathered_decode_shadow
            and self.compressor is not None
            and mla_cache is not None
        ):
            inv_shadow = getattr(self.mla_backend, "invalidate_shadow_kv", None)
            if inv_shadow is not None:
                inv_shadow(int(mla_cache.data_ptr()))
        mla_meta = (
            step_meta.mla_metadata_by_source.get(self.kv_source_layer_id)
            if self.kv_source_layer_id is not None
            else None
        )
        rope = self.rotary_emb.cos_sin_cache
        topk_gen = step_meta.topk_generation
        use_prepacked = (
            self._supports_prepacked_topk
            and packed_pair is not None
            and topk_gen is not None
            and step_meta.topk_packed
        )

        if before_mla_hook is not None:
            before_mla_hook()

        fp8_only_kw: dict[str, Any] = (
            {"fp8_only": True} if self._can_use_mla_fp8_only(num_tokens, attn_out) else {}
        )

        if mode in ("mtp", "draft"):
            self.mla_backend.forward_mtp(
                q=q,
                swa_cache=swa_ring,
                swa_metadata=swa_meta,
                scale=self.scale,
                attn_sink=self.attn_sink,
                n_local_heads=self.n_local_heads,
                output=attn_out,
                rope=rope,
                **fp8_only_kw,
            )
        elif mode == "verify":
            if use_prepacked and packed_pair is not None:
                self.mla_backend.forward_verify(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    topk_positions=packed_pair[0],
                    topk_counts=packed_pair[1],
                    **fp8_only_kw,
                )
            else:
                self.mla_backend.forward_verify(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    **fp8_only_kw,
                )
        elif mode == "decode":
            if use_prepacked and packed_pair is not None:
                self.mla_backend.forward_decode(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    topk_positions=packed_pair[0],
                    topk_counts=packed_pair[1],
                    **fp8_only_kw,
                )
            else:
                self.mla_backend.forward_decode(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    **fp8_only_kw,
                )
        elif mode == "prefill":
            dense_causal_kw: dict[str, Any] = {}
            if (
                topk_gen is not None
                and step_meta.topk_dense_causal
                and hasattr(self.mla_backend, "invalidate_shadow_kv")
            ):
                dense_causal_kw["dense_causal_long"] = True
            if use_prepacked and packed_pair is not None:
                self.mla_backend.forward_prefill(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    window_size=self.window_size,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    topk_positions=packed_pair[0],
                    topk_counts=packed_pair[1],
                    **fp8_only_kw,
                    **dense_causal_kw,
                )
            else:
                self.mla_backend.forward_prefill(
                    q=q,
                    swa_cache=swa_ring,
                    mla_cache=mla_cache,
                    swa_metadata=swa_meta,
                    mla_metadata=mla_meta,
                    topk_indices=topk_indices,
                    compress_ratio=self.compress_ratio,
                    window_size=self.window_size,
                    scale=self.scale,
                    attn_sink=self.attn_sink,
                    n_local_heads=self.n_local_heads,
                    prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
                    output=attn_out,
                    rope=rope,
                    layer_group=self.layer_group,
                    topk_generation=topk_gen,
                    **fp8_only_kw,
                    **dense_causal_kw,
                )
            self._commit_prefill_swa(swa_ring, swa_meta)
        else:
            # Mixed batch: split leading decode rows and trailing prefill rows cleanly.
            n_dec = swa_meta.num_decode_tokens
            if n_dec > 0:
                dv = swa_meta.decode_view or swa_meta
                if use_prepacked and packed_pair is not None:
                    self.mla_backend.forward_decode(
                        q=q[:n_dec],
                        swa_cache=swa_ring,
                        mla_cache=mla_cache,
                        swa_metadata=dv,
                        mla_metadata=mla_meta,
                        topk_indices=topk_indices[:n_dec],
                        compress_ratio=self.compress_ratio,
                        scale=self.scale,
                        attn_sink=self.attn_sink,
                        n_local_heads=self.n_local_heads,
                        output=attn_out[:n_dec],
                        rope=rope,
                        layer_group=self.layer_group,
                        topk_generation=topk_gen,
                        topk_positions=packed_pair[0][:n_dec],
                        topk_counts=packed_pair[1][:n_dec],
                    )
                else:
                    self.mla_backend.forward_decode(
                        q=q[:n_dec],
                        swa_cache=swa_ring,
                        mla_cache=mla_cache,
                        swa_metadata=dv,
                        mla_metadata=mla_meta,
                        topk_indices=topk_indices[:n_dec],
                        compress_ratio=self.compress_ratio,
                        scale=self.scale,
                        attn_sink=self.attn_sink,
                        n_local_heads=self.n_local_heads,
                        output=attn_out[:n_dec],
                        rope=rope,
                        layer_group=self.layer_group,
                        topk_generation=topk_gen,
                    )
            if swa_meta.num_prefill_tokens > 0:
                pv = swa_meta.prefill_view or swa_meta
                if use_prepacked and packed_pair is not None:
                    self.mla_backend.forward_prefill(
                        q=q[n_dec:],
                        swa_cache=swa_ring,
                        mla_cache=mla_cache,
                        swa_metadata=pv,
                        mla_metadata=mla_meta,
                        topk_indices=topk_indices[n_dec:num_tokens],
                        compress_ratio=self.compress_ratio,
                        window_size=self.window_size,
                        scale=self.scale,
                        attn_sink=self.attn_sink,
                        n_local_heads=self.n_local_heads,
                        prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
                        output=attn_out[n_dec:],
                        rope=rope,
                        layer_group=self.layer_group,
                        topk_generation=topk_gen,
                        topk_positions=packed_pair[0][n_dec:num_tokens],
                        topk_counts=packed_pair[1][n_dec:num_tokens],
                    )
                else:
                    self.mla_backend.forward_prefill(
                        q=q[n_dec:],
                        swa_cache=swa_ring,
                        mla_cache=mla_cache,
                        swa_metadata=pv,
                        mla_metadata=mla_meta,
                        topk_indices=topk_indices[n_dec:num_tokens],
                        compress_ratio=self.compress_ratio,
                        window_size=self.window_size,
                        scale=self.scale,
                        attn_sink=self.attn_sink,
                        n_local_heads=self.n_local_heads,
                        prefill_chunk_size=self.PREFILL_CHUNK_SIZE,
                        output=attn_out[n_dec:],
                        rope=rope,
                        layer_group=self.layer_group,
                        topk_generation=topk_gen,
                    )
                if not skip_long_kv_write:
                    self._commit_prefill_swa(swa_ring, pv)

        if self.use_native_sm90:
            return self._project_wo_a_bf16_direct(attn_out)
        return deepseek_v41_o_proj(self, attn_out, positions, wo_b_proj=self._wo_b_proj)
