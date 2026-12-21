# SPDX-License-Identifier: Apache-2.0
"""Keel-native DeepSeek V4.1 full model assembly (FP8 + FP4 KV + Keel SWA workspace)."""

from __future__ import annotations

import inspect
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .vision import KeelDeepSeekV41Vision

import regex as re
import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.runtime.vmm_offload import RoleVmmManager
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import WeightsMapper
from vllm.utils.math_utils import cdiv

from . import ops
from .attention import (
    KeelDeepSeekV41Attention,
    LayerStepMetadata,
    _BoundCacheHolder,
)
from .config import DeepSeekV41Config
from .dspark import KeelDSparkDraftModel
from .engram import KeelEngramController
from .kernel_types import MediaSpanRef, StepEngramRef
from .mhc import (
    KeelMhcWeights,
    MhcHalfSlotView,
    MhcPingPongBuffers,
    has_native_mhc_attn_k5_from_fp8,
    has_native_mhc_defer_mixes,
    has_native_mhc_expand_pre_tp_step,
    has_native_mhc_final_collapse_tp_step_combine,
    has_native_mhc_fp8_epilogue,
    has_native_mhc_fp8_tok_epilogue,
    has_native_mhc_junction_tp_step_combine,
    has_native_mhc_tbo_controls,
    has_native_mhc_tp_norm_only,
    has_native_mhc_tp_reduced_y,
    mhc_final_collapse,
    mhc_launch_deferred_mixes,
    mhc_set_mixes_slot,
    mhc_set_tbo_sm_budget,
    mhc_sync_all_mixes,
)
from .mla_kernels import SparseMlaBackend, select_sparse_mla_backend
from .moe import KeelDeepSeekV41MoE, can_skip_router_bf16
from .spec_verify import _advance_workspace_swa_range
from .stage2_graph import Stage2PrefillCudaGraphRunner
from .step_context import choose_prefill_tbo_split, split_prefill_step_metadata
from .workspace import DeepSeekV41Workspace


class KeelDeepSeekV41DecoderLayer(nn.Module):
    """Single DeepSeek V4.1 decoder layer (main trunk or DSpark draft)."""

    _supports_mhc_ping_pong: bool = True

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
        enable_vision: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.prefix = prefix

        self.attn = KeelDeepSeekV41Attention(
            cfg,
            vllm_config,
            layer_id=layer_id,
            prefix=f"{prefix}.attn",
            workspace=workspace,
            mla_backend=mla_backend,
            index_k_holders=index_k_holders,
            aux_streams=aux_streams,
            reduce_results=True,
        )
        self.ffn = KeelDeepSeekV41MoE(
            cfg,
            vllm_config,
            layer_id=layer_id,
            prefix=f"{prefix}.ffn",
            reduce_results=True,
            shared_stream=(
                aux_streams[2]
                if aux_streams is not None and len(aux_streams) >= 3
                else None
            ),
            workspace=workspace,
            enable_vision=enable_vision,
        )
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mhc = KeelMhcWeights(
            cfg.hidden_size,
            cfg.hc_mult,
            cfg.hc_eps,
            cfg.hc_sinkhorn_iters,
            cfg.rms_norm_eps,
            is_first_layer=(layer_id == 0 or layer_id == cfg.num_hidden_layers),
        )
        self.mhc_comm_handle: int = -1
        self.mhc_reduce_attn_entry: bool = False
        self.mhc_reduce_ffn_entry: bool = False
        self._attn_has_before_mla_hook: bool = self._detect_before_mla_hook(self.attn)
        self._ffn_has_after_router_hook: bool = self._detect_after_router_hook(self.ffn)
        self._checked_attn_id: int = id(self.attn)
        self._checked_ffn_id: int = id(self.ffn)

    @staticmethod
    def _detect_before_mla_hook(attn_mod: Any) -> bool:
        if bool(getattr(attn_mod, "_supports_before_mla_hook", False)):
            return True
        fwd = getattr(attn_mod, "forward", None)
        if fwd is None:
            return False
        try:
            return "before_mla_hook" in inspect.signature(fwd).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _detect_after_router_hook(ffn_mod: Any) -> bool:
        if bool(getattr(ffn_mod, "_supports_after_router_hook", False)):
            return True
        fwd = getattr(ffn_mod, "forward", None)
        if fwd is None:
            return False
        try:
            return "after_router_hook" in inspect.signature(fwd).parameters
        except (TypeError, ValueError):
            return False

    def _should_defer_attn_mixes(self, t_rows: int) -> bool:
        """Gate deferred Attention mhc_mixes (fired via before_mla_hook) to verified regimes.

        - T <= 16: low_contention mhc_mixes (20-40 CTAs) overlaps cleanly with K5/WQB.
        - 24 <= T <= 384 and 768 <= T <= 1280: deferring to before_mla_hook avoids K5/WQB collision.
        - 385 <= T <= 767 (B=128 Verify T=512/640) and 1281 <= T <= 5120 (B=512 Verify T=1536/2048,
          P4096): immediate mhc_mixes overlaps cleanly during QKV/WQB and avoids SparseMLA+WO_AB
          tail contention.
        - T >= 6144 (P6144/P8192/P16384): deferring to before_mla_hook hides mixes inside long MLA.
        """
        if id(self.attn) != getattr(self, "_checked_attn_id", None):
            self._attn_has_before_mla_hook = self._detect_before_mla_hook(self.attn)
            self._checked_attn_id = id(self.attn)
        if not (self._attn_has_before_mla_hook and has_native_mhc_defer_mixes()):
            return False
        return (24 <= t_rows <= 384) or (768 <= t_rows <= 1280) or (t_rows >= 6144)

    def _should_defer_ffn_mixes(self, t_rows: int) -> bool:
        """Gate deferred FFN mhc_mixes (fired right after router) to verified regimes.

        - T <= 16: low_contention Splits=40 immediate mhc_mixes beats deferred on both TP4 & TP8
          (avoids stalling mhc_oneshot behind SharedMLP/fp4_moe_low_lat).
        - TP4 Main: 24 <= T <= 36 (Decode B=32) and T >= 6144 (Prefill P6144/P8192/P16384:
          avoids Router+SharedMLP L2/SM collision).
        - TP8 Main: 24 <= T <= 36, 128 <= T <= 384, and T >= 6144.
        """
        if id(self.ffn) != getattr(self, "_checked_ffn_id", None):
            self._ffn_has_after_router_hook = self._detect_after_router_hook(self.ffn)
            self._checked_ffn_id = id(self.ffn)
        if not (self._ffn_has_after_router_hook and has_native_mhc_defer_mixes()):
            return False
        if t_rows <= 0:
            return False
        ffn_tp = int(getattr(self.ffn, "tp_size", 1))
        is_draft = bool(getattr(self.ffn, "is_draft", False))
        if is_draft:
            return False
        if ffn_tp <= 4:
            return (24 <= t_rows <= 36) or (t_rows >= 6144)
        return (24 <= t_rows <= 36) or (128 <= t_rows <= 384) or (t_rows >= 6144)

    def forward(
        self,
        x: torch.Tensor | None,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_fn: Any = None,
        engram_fused: Any = None,
        capture_previous_aux: bool = False,
        aux_out: torch.Tensor | None = None,
        skip_long_kv_write: bool = False,
        split_mixes: bool = False,
        reduce_attn_entry: bool | None = None,
        reduce_ffn: bool | None = None,
        mhc_ping_pong: MhcPingPongBuffers | None = None,
        combine_inputs: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
        ) = None,
        allow_uncombined_ffn: bool = False,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[
        Any,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        eff_reduce_attn = (
            self.mhc_reduce_attn_entry if reduce_attn_entry is None else reduce_attn_entry
        )
        t_attn = (
            int(x.shape[0])
            if x is not None
            else (int(residual.shape[0]) if residual is not None else 0)
        )
        defer_attn = bool(split_mixes and self._should_defer_attn_mixes(t_attn))
        attn_out_bufs = mhc_ping_pong.next_slot(residual) if mhc_ping_pong is not None else None
        probe_tensor = x if x is not None else residual
        attn_fp8_bufs = (
            mhc_ping_pong.fp8_buffers()
            if (
                mhc_ping_pong is not None
                and t_attn > 32
                and probe_tensor is not None
                and self.mhc._can_use_native_mhc(probe_tensor)
                and (engram_fn is None or engram_fused is not None)
                and (residual is not None or (x is not None and x.dim() == 2))
                and getattr(self.attn, "_prealigned_k128_k5", False)
                and has_native_mhc_fp8_epilogue()
                and has_native_mhc_attn_k5_from_fp8()
            )
            else None
        )
        skip_bf16_attn_normed = bool(
            attn_fp8_bufs is not None
            and getattr(self.attn, "_should_use_native_k5", lambda _: False)(t_attn)
            and getattr(self.attn, "_small_t_wqa_wkv", None) is not None
            and (
                (
                    getattr(self.attn, "indexer", None) is None
                    and getattr(self.attn, "compressor", None) is None
                )
                or getattr(self.attn, "_can_use_fp8_aux_projs", lambda _: False)(t_attn)
            )
        )
        residual, post_mix, res_mix, attn_in, attn_pre, previous_aux = (
            self.mhc.attn_entry(
                x,
                residual,
                pre_mix,
                post_mix,
                res_mix,
                self.attn_norm.weight,
                self.attn_norm.variance_epsilon,
                engram_fn=engram_fn,
                engram_fused=engram_fused,
                capture_previous_aux=capture_previous_aux,
                aux_out=aux_out,
                reduce_results=eff_reduce_attn,
                mhc_comm_handle=self.mhc_comm_handle,
                split_mixes=split_mixes,
                defer_mixes=defer_attn,
                out_buffers=attn_out_bufs,
                fp8_out_buffers=attn_fp8_bufs,
                skip_bf16_normed=skip_bf16_attn_normed,
                combine_inputs=combine_inputs,
            )
        )
        if defer_attn:
            if attn_fp8_bufs is not None:
                attn_out = self.attn(
                    positions,
                    attn_in,
                    step_meta,
                    skip_long_kv_write=skip_long_kv_write,
                    before_mla_hook=mhc_launch_deferred_mixes,
                    prequant_fp8=attn_fp8_bufs,
                )
            else:
                attn_out = self.attn(
                    positions,
                    attn_in,
                    step_meta,
                    skip_long_kv_write=skip_long_kv_write,
                    before_mla_hook=mhc_launch_deferred_mixes,
                )
        else:
            if attn_fp8_bufs is not None:
                attn_out = self.attn(
                    positions,
                    attn_in,
                    step_meta,
                    skip_long_kv_write=skip_long_kv_write,
                    prequant_fp8=attn_fp8_bufs,
                )
            else:
                attn_out = self.attn(
                    positions, attn_in, step_meta, skip_long_kv_write=skip_long_kv_write
                )
        t_ffn = int(attn_out.shape[0])
        defer_ffn = bool(split_mixes and self._should_defer_ffn_mixes(t_ffn))
        ffn_out_bufs = mhc_ping_pong.next_slot(residual) if mhc_ping_pong is not None else None
        shared_exp = getattr(self.ffn, "shared_experts", None)
        shared_can_k128 = (
            shared_exp is not None
            and getattr(shared_exp, "can_use_prequant_k128", lambda _: False)(t_ffn)
        )
        ffn_tp = int(getattr(self.ffn, "tp_size", 1))
        ffn_is_draft = bool(getattr(self.ffn, "is_draft", False))
        ffn_high_t_min = (
            (240 if ffn_tp <= 4 else 256) if ffn_is_draft else (80 if ffn_tp <= 4 else 192)
        )
        ffn_fp8_tok = (
            mhc_ping_pong.fp8_tok_buffers()
            if (
                mhc_ping_pong is not None
                and t_ffn >= ffn_high_t_min
                and t_ffn <= 16384
                and getattr(self.ffn, "_b1_w13", None) is not None
                and getattr(self.ffn, "_b1_w2", None) is not None
                and has_native_mhc_fp8_tok_epilogue()
            )
            else None
        )
        share_tok_with_shared_mlp = (
            ffn_fp8_tok is not None
            and shared_can_k128
            and os.environ.get("KEEL_DEEPSEEK_V41_SHARED_MLP_FP8_TOK", "1") != "0"
        )
        mhc_ffn_fp8_k128 = (
            None
            if share_tok_with_shared_mlp
            else (
                mhc_ping_pong.fp8_buffers()
                if (
                    mhc_ping_pong is not None
                    and shared_can_k128
                    and has_native_mhc_fp8_epilogue()
                )
                else None
            )
        )
        ffn_fp8_k128 = ffn_fp8_tok if share_tok_with_shared_mlp else mhc_ffn_fp8_k128
        eff_reduce_ffn = self.ffn.reduce_results if reduce_ffn is None else reduce_ffn
        uncombined = (
            allow_uncombined_ffn
            and not eff_reduce_ffn
            and self.mhc_comm_handle >= 0
            and hasattr(self.ffn, "forward_uncombined")
        )
        ffn_gate = getattr(self.ffn, "gate", None)
        ffn_active_bvl = (
            self.ffn._active_bias_vl(image_mask)
            if hasattr(self.ffn, "_active_bias_vl")
            else None
        )
        skip_ffn_bf16 = bool(
            ffn_fp8_tok is not None
            and (shared_exp is None or share_tok_with_shared_mlp)
            and ffn_active_bvl is None
            and 160 <= t_ffn <= 768
            and ffn_gate is not None
            and getattr(ffn_gate, "weight", None) is not None
            and ffn_gate.weight.dtype == torch.bfloat16
            and can_skip_router_bf16(
                uncombined=uncombined, rows=t_ffn, tp_size=ffn_tp, is_draft=ffn_is_draft
            )
        )
        residual, post_mix, res_mix, ffn_in, ffn_pre = self.mhc.ffn_entry(
            attn_out,
            residual,
            attn_pre,
            post_mix,
            res_mix,
            self.ffn_norm.weight,
            self.ffn_norm.variance_epsilon,
            reduce_results=self.mhc_reduce_ffn_entry,
            mhc_comm_handle=self.mhc_comm_handle,
            split_mixes=split_mixes,
            defer_mixes=defer_ffn,
            out_buffers=ffn_out_bufs,
            fp8_out_buffers=mhc_ffn_fp8_k128,
            fp8_tok_out_buffers=ffn_fp8_tok,
            skip_bf16_normed=skip_ffn_bf16,
        )
        ffn_hook = mhc_launch_deferred_mixes if defer_ffn else None
        ffn_out: Any = None
        if uncombined:
            t_rows = int(ffn_in.shape[0])
            # Regimes for fused mHC+MoE combine:
            # - TP4: Oneshot (T<=64), 1-wave Chunks=4 (T<=128), 1-wave Chunks=2 (T=129..255),
            #   and full-wave Exchange (T>=256) — beats unfused across ALL T.
            # - TP8: Oneshot (T<=24) and full-wave Exchange/NVLS (T>=160);
            #   skip 25..128 where 2-warp NVLS (50..80 CTAs) starves on 6-slot FP32 reads.
            fuse_ok = (t_rows <= 24 or t_rows >= 160) if ffn_tp >= 8 else True
            if fuse_ok:
                ffn_unc_kw: dict[str, Any] = {}
                if ffn_hook is not None:
                    ffn_unc_kw["after_router_hook"] = ffn_hook
                if image_mask is not None:
                    ffn_unc_kw["image_mask"] = image_mask
                if ffn_fp8_k128 is not None:
                    ffn_unc_kw["prequant_fp8_k128"] = ffn_fp8_k128
                if ffn_fp8_tok is not None:
                    ffn_unc_kw["prequant_fp8_tok"] = ffn_fp8_tok
                if (
                    t_rows >= min(ffn_high_t_min, 160)
                    and getattr(self.ffn, "supports_bf16_slots", False)
                    and os.environ.get("KEEL_DEEPSEEK_V41_MOE_BF16_SLOTS", "1") != "0"
                ):
                    ffn_unc_kw["bf16_slots"] = True
                ffn_out = (
                    self.ffn.forward_uncombined(ffn_in, **ffn_unc_kw)
                    if ffn_unc_kw
                    else self.ffn.forward_uncombined(ffn_in)
                )
        if ffn_out is None:
            ffn_kw: dict[str, Any] = {}
            if reduce_ffn is not None:
                ffn_kw["reduce_results"] = reduce_ffn
            if ffn_hook is not None:
                ffn_kw["after_router_hook"] = ffn_hook
            if image_mask is not None:
                ffn_kw["image_mask"] = image_mask
            if ffn_fp8_k128 is not None:
                ffn_kw["prequant_fp8_k128"] = ffn_fp8_k128
            if ffn_fp8_tok is not None:
                ffn_kw["prequant_fp8_tok"] = ffn_fp8_tok
            ffn_out = self.ffn(ffn_in, **ffn_kw) if ffn_kw else self.ffn(ffn_in)
        return ffn_out, residual, post_mix, res_mix, ffn_pre, previous_aux

    def write_kv_only(
        self,
        x: torch.Tensor | None,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
        reduce_results: bool = False,
        combine_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        reduced_y_spec: tuple[torch.Tensor, torch.Tensor | None, int, int] | None = None,
    ) -> None:
        """Write only KV caches at the last KV-source layer before tail-window replay."""
        _, _, _, attn_in, _, _ = self.mhc.attn_entry(
            x,
            residual,
            pre_mix,
            post_mix,
            res_mix,
            self.attn_norm.weight,
            self.attn_norm.variance_epsilon,
            engram_fn=None,
            capture_previous_aux=False,
            reduce_results=reduce_results,
            mhc_comm_handle=self.mhc_comm_handle if reduce_results else -1,
            split_mixes=False,
            norm_only=True,
            combine_inputs=combine_inputs,
            reduced_y_spec=reduced_y_spec,
        )
        self.attn.forward_kv(positions, attn_in, step_meta)


def _linear_scale_param_name(cfg: DeepSeekV41Config) -> str:
    if cfg.weight_block_size == (32, 32) and cfg.expert_dtype == "fp4":
        return "weight_scale"
    return "weight_scale_inv"


def make_checkpoint_mapper(cfg: DeepSeekV41Config) -> WeightsMapper:
    """Map DeepSeek V4.1 checkpoint tensor names onto ``KeelDeepSeekV41ForCausalLM``."""
    linear_scale = _linear_scale_param_name(cfg)
    if cfg.expert_dtype == "fp4":
        scale_regex = {
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale",
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale}",
        }
    else:
        scale_regex = {
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale_inv",
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale}",
        }
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "layers.",
            "embed.": "embed.",
            "norm.": "norm.",
        },
        orig_to_new_regex={
            **scale_regex,
            re.compile(r"(layers\.\d+)\.(hc_(?:attn|ffn)_(?:fn|base|scale))$"): r"\1.mhc.\2",
            re.compile(r"(draft\.layers\.\d+)\.(hc_(?:attn|ffn)_(?:fn|base|scale))$"): r"\1.mhc.\2",
        },
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "vision.": None,
            "aligner.": None,
            "image_": None,
        },
    )


class KeelDeepSeekV41ForCausalLM(nn.Module):
    """Self-contained DeepSeek V4.1 main + optional DSpark draft assembly for Keel."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        workspace: DeepSeekV41Workspace,
        mla_backend: SparseMlaBackend | None = None,
        enable_draft: bool = True,
        enable_vision: bool = False,
        max_vision_cache_bytes: int = 5 * 1024 * 1024 * 1024,
        vmm: RoleVmmManager | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.vllm_config = vllm_config
        self.workspace = workspace
        self.mla_backend = mla_backend or select_sparse_mla_backend(
            tp_size=get_tensor_model_parallel_world_size()
        )
        if hasattr(self.mla_backend, "bind_shared_scratch"):
            self.mla_backend.bind_shared_scratch(workspace)
        if hasattr(self.mla_backend, "register_swa_rings") and getattr(workspace, "swa_rings", None):
            n_trunk = cfg.num_hidden_layers
            if len(workspace.swa_rings) >= n_trunk:
                self.mla_backend.register_swa_rings(workspace.swa_rings[:n_trunk])
                cut = cfg.last_kv_source_layer_id
                if 0 < cut < n_trunk:
                    self.mla_backend.register_swa_rings(workspace.swa_rings[:cut])
                    self.mla_backend.register_swa_rings(workspace.swa_rings[cut:n_trunk])
                # Pre-register E2-Plus Engram sub-graph layer ranges (0..1, 1..14, 14..N).
                if n_trunk > 14:
                    self.mla_backend.register_swa_rings(workspace.swa_rings[0:1])
                    self.mla_backend.register_swa_rings(workspace.swa_rings[1:14])
                    self.mla_backend.register_swa_rings(workspace.swa_rings[14:n_trunk])
        self.aux_streams = (
            [torch.cuda.Stream() for _ in range(3)]
            if torch.cuda.is_available()
            else None
        )
        self.index_k_holders: dict[int, _BoundCacheHolder] = {}

        self.embed_tokens = VocabParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix="embed_tokens",
        )
        self.engram = KeelEngramController(
            cfg,
            vllm_config,
            max_batch_tokens=workspace.max_batch_tokens,
            device=workspace.device,
        )
        self.engram_modules = nn.ModuleDict(
            {str(lid): mod for lid, mod in self.engram.layers.items()}
        )
        self.vision: KeelDeepSeekV41Vision | None = None
        if enable_vision:
            from .vision import KeelDeepSeekV41Vision

            vis_kwargs: dict[str, Any] = {
                "device": workspace.device,
                "vmm": vmm,
                "max_cache_bytes": max_vision_cache_bytes,
                "dry_run": False,
            }
            try:
                import inspect

                if (
                    "allow_lru_eviction"
                    in inspect.signature(KeelDeepSeekV41Vision.__init__).parameters
                ):
                    vis_kwargs["allow_lru_eviction"] = False
            except (TypeError, ValueError):
                pass
            self.vision = KeelDeepSeekV41Vision(
                cfg,
                vllm_config.model_config.hf_config,
                **vis_kwargs,
            )

        self.layers = nn.ModuleList(
            [
                KeelDeepSeekV41DecoderLayer(
                    cfg,
                    vllm_config,
                    layer_id=i,
                    prefix=f"layers.{i}",
                    workspace=workspace,
                    mla_backend=self.mla_backend,
                    index_k_holders=self.index_k_holders,
                    aux_streams=self.aux_streams,
                    enable_vision=enable_vision,
                )
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = ParallelLMHead(
            cfg.vocab_size,
            cfg.hidden_size,
            prefix="lm_head",
        )
        self.logits_processor = LogitsProcessor(cfg.vocab_size)

        self.draft: KeelDSparkDraftModel | None = None
        if enable_draft and cfg.num_draft_layers > 0:
            draft_layers = [
                KeelDeepSeekV41DecoderLayer(
                    cfg,
                    vllm_config,
                    layer_id=cfg.num_hidden_layers + i,
                    prefix=f"draft.layers.{i}",
                    workspace=workspace,
                    mla_backend=self.mla_backend,
                    index_k_holders=self.index_k_holders,
                    aux_streams=self.aux_streams,
                )
                for i in range(cfg.num_draft_layers)
            ]
            self.draft = KeelDSparkDraftModel(
                cfg,
                vllm_config,
                workspace=workspace,
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                layers=draft_layers,
                max_seqs=workspace.max_seqs,
            )

        self._target_aux_set = set(cfg.dspark_target_layer_ids)
        self._target_aux_slot = {
            lid: pos for pos, lid in enumerate(cfg.dspark_target_layer_ids)
        }
        self._engram_layer_set = set(self.engram.layers.keys())
        self._engram_fork_events: dict[int, torch.cuda.Event] = (
            {lid: torch.cuda.Event() for lid in self._engram_layer_set}
            if torch.cuda.is_available()
            else {}
        )
        self._mhc_comm_handle: int = -1
        self._stage2_graph_runner: Stage2PrefillCudaGraphRunner | None = (
            Stage2PrefillCudaGraphRunner(self, vmm=vmm)
            if torch.cuda.is_available() else None
        )

    def has_stage2_cuda_graphs(self) -> bool:
        """Return True when any Stage-2 Prefill CUDA Graph is currently captured."""
        runner = getattr(self, "_stage2_graph_runner", None)
        return bool(runner is not None and runner.has_graphs)

    def clear_stage2_cuda_graphs(self) -> None:
        """Invalidate all captured Stage-2 Prefill CUDA Graphs safely."""
        runner = getattr(self, "_stage2_graph_runner", None)
        if runner is not None:
            runner.clear()

    def set_mhc_comm_handle(self, handle: int) -> None:
        """Bind multi-rank SM90a mHC IPC handle and fuse TP all-reduces into mHC junctions."""
        clear_s2 = getattr(self, "clear_stage2_cuda_graphs", None)
        if clear_s2 is not None:
            clear_s2()
        self._mhc_comm_handle = int(handle)
        enabled = handle >= 0 and ops.has_native_mhc()
        fuse_final_collapse = enabled and ops.has_native_mhc_final_collapse_tp_step()
        embed_tokens = getattr(self, "embed_tokens", None)
        fuse_expand_pre = (
            enabled
            and has_native_mhc_expand_pre_tp_step()
            and embed_tokens is not None
            and hasattr(embed_tokens, "reduce_results")
        )
        if embed_tokens is not None and hasattr(embed_tokens, "reduce_results"):
            embed_tokens.reduce_results = not fuse_expand_pre
        num_layers = len(self.layers)

        for idx, layer in enumerate(self.layers):
            layer.mhc_comm_handle = handle if enabled else -1
            # Every attn -> ffn_entry junction fuses wo_b's TP all-reduce.
            layer.attn.wo_b.reduce_results = not enabled
            layer.mhc_reduce_ffn_entry = enabled
            # Fuse Layer cut_layer-1 -> cut_layer on Decode/Verify/normal forward; 3-stage
            # Prefill overrides cut_layer-1/cut_layer at call time without mutating attributes.
            # Fuse Layer num_layers-1 -> mhc_final_collapse when final-collapse TP step is available.
            keep_ffn_reduced = (idx == num_layers - 1) and not fuse_final_collapse
            layer.ffn.reduce_results = True if (not enabled or keep_ffn_reduced) else False
            layer.mhc_reduce_attn_entry = (enabled and idx > 0) or (fuse_expand_pre and idx == 0)

        if self.draft is not None:
            n_draft = len(self.draft.layers)
            for idx, layer in enumerate(self.draft.layers):
                layer.mhc_comm_handle = handle if enabled else -1
                layer.attn.wo_b.reduce_results = not enabled
                layer.mhc_reduce_ffn_entry = enabled
                keep_draft_ffn_reduced = (idx == n_draft - 1) and not fuse_final_collapse
                layer.ffn.reduce_results = True if (not enabled or keep_draft_ffn_reduced) else False
                layer.mhc_reduce_attn_entry = (enabled and idx > 0) or (fuse_expand_pre and idx == 0)

    def _engram_wkv_is_replicated(self, layer_id: int) -> bool:
        mod = self.engram.layers.get(layer_id)
        if mod is None:
            return False
        if getattr(mod, "wkv_is_replicated", False):
            return True
        return isinstance(getattr(mod, "wkv", None), ReplicatedLinear)

    def _launch_engram_wkv_fork_join(self, layer_id: int) -> None:
        """CUDA-Graph-safe fork of ``engram.wkv`` onto the Engram aux stream."""
        active_rows = getattr(self.engram, "_active_rows", None)
        if active_rows is None:
            return
        layer_index = getattr(self.engram, "layer_index", None)
        if layer_index is None or layer_id not in layer_index:
            return
        if layer_index[layer_id] >= active_rows.shape[0]:
            return
        wkv_done = getattr(self.engram, "_wkv_done", None)
        if not wkv_done or layer_id not in wkv_done:
            return
        wkv_outputs = getattr(self.engram, "_wkv_outputs", None)
        if wkv_outputs is not None and layer_id in wkv_outputs:
            return
        aux_stream = getattr(self.engram, "_h2d_stream", None)
        if aux_stream is None:
            return
        # `launch_wkv_async` records `_wkv_fork[layer_id]` on `cur_stream` and waits on
        # `_h2d_stream`, so avoid recording a redundant duplicate fork event here.
        self.engram.launch_wkv_async(layer_id)

    def _can_async_engram_layer(
        self,
        layer_id: int,
        *,
        is_cuda: bool,
        in_graph: bool,
        static_engram: bool,
    ) -> bool:
        if not (self.engram.enabled and is_cuda and layer_id in self._engram_layer_set):
            return False
        if not ops.has_native_mhc():
            return False
        # ReplicatedLinear wkv has zero NCCL collectives -> safe inside CUDA Graph capture/replay
        # and static-buffer eager warmup alike via fork_event/join_event.
        if self._engram_wkv_is_replicated(layer_id):
            return True
        return (
            not in_graph
            and not static_engram
            and (
                get_tensor_model_parallel_world_size() <= 1
                or self._mhc_comm_handle >= 0
            )
        )

    def _engram_args(self, layer_id: int) -> tuple[Any, Any]:
        if layer_id not in self._engram_layer_set:
            return None, None
        if ops.has_native_mhc() and self.workspace.device.type == "cuda":
            fused = self.engram.layer_fused_inputs(layer_id)
            if fused is not None:
                return None, fused
        return self.engram.layer_fn(layer_id), None

    def _prepare_trunk_mla_views(
        self,
        step_meta: LayerStepMetadata,
        *,
        layer_start: int = 0,
        layer_end: int | None = None,
        layer_group_override: str | None = None,
    ) -> None:
        if not hasattr(self.mla_backend, "prepare_step_views"):
            return
        swa_rings = getattr(self.workspace, "swa_rings", None)
        if not swa_rings:
            return
        end = len(self.layers) if layer_end is None else layer_end
        if end > len(swa_rings):
            return
        rings_slice = swa_rings[layer_start:end]
        swa_meta = step_meta.swa_metadata
        mode = step_meta.mode
        cut_rel = (
            max(0, self.cfg.last_kv_source_layer_id - layer_start)
            if self.cfg.last_kv_source_layer_id >= 0
            else 0
        )
        if mode == "mixed":
            self.mla_backend.clear_step_views()
            if swa_meta.num_decode_tokens > 0:
                dv = swa_meta.decode_view or swa_meta
                self.mla_backend.prepare_step_views(
                    rings_slice,
                    dv,
                    cut_layer=cut_rel,
                    use_prefill_staging=False,
                    layer_group_override=layer_group_override,
                    slot_index=0,
                    clear_previous=True,
                )
            if swa_meta.num_prefill_tokens > 0:
                pv = swa_meta.prefill_view or swa_meta
                self.mla_backend.prepare_step_views(
                    rings_slice,
                    pv,
                    cut_layer=cut_rel,
                    use_prefill_staging=True,
                    layer_group_override=layer_group_override,
                    slot_index=1,
                    clear_previous=False,
                )
            return
        self.mla_backend.prepare_step_views(
            rings_slice,
            swa_meta,
            cut_layer=cut_rel,
            use_prefill_staging=(mode == "prefill"),
            layer_group_override=layer_group_override,
            slot_index=0,
            clear_previous=True,
        )

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        engram_ref: StepEngramRef | None = None,
        engram_staging: AuxSharedBufferMapping | None = None,
        engram_row_indices: list[int] | torch.Tensor | None = None,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        member_media_spans: list[list[MediaSpanRef]] | None = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the main trunk, with explicit 3-stage Prefill pruning when planned.

        Returns ``(hidden_states [T_out, H], dspark_aux [T_out, 3*H] | None)``
        where ``hidden_states`` is RMS-normalized unless ``apply_final_norm=False``,
        and ``T_out`` equals ``T_late`` under 3-stage Prefill pruning (possibly 0) or
        ``T`` otherwise.
        """
        if self.engram.enabled:
            if static_engram_inputs is not None:
                self.engram.bind_static_inputs(*static_engram_inputs)
            else:
                self.engram.begin_step_h2d(
                    engram_ref, engram_staging, row_indices=engram_row_indices
                )

        plan = step_meta.prefill_plan
        use_split_mixes = input_ids.is_cuda and ops.has_native_mhc()
        in_graph = input_ids.is_cuda and torch.cuda.is_current_stream_capturing()
        has_static_engram = static_engram_inputs is not None
        # For non-3-stage Decode/SpecVerify, fork Layer 1's Engram wkv BEFORE embed_tokens so
        # it overlaps across both embed_tokens (~15 us) and Layer 0 (~100 us).
        if (
            plan is None
            and self._can_async_engram_layer(
                1,
                is_cuda=input_ids.is_cuda,
                in_graph=in_graph,
                static_engram=has_static_engram,
            )
        ):
            self._launch_engram_wkv_fork_join(1)

        hidden_states = self.embed_tokens(input_ids)
        embed_already_reduced = getattr(self.embed_tokens, "reduce_results", True)
        image_mask: torch.Tensor | None = None
        image_row_ranges: list[tuple[int, int]] | None = None
        if member_media_spans is not None and any(member_media_spans):
            if self.vision is None or not self.vision.vision_resident:
                raise RuntimeError("media spans require resident vision weights")
            if not embed_already_reduced:
                hidden_states = tensor_model_parallel_all_reduce(hidden_states)
                embed_already_reduced = True
            qsl = step_meta.swa_metadata.query_start_loc_cpu
            assert qsl is not None
            qsl_list = qsl.tolist()
            hidden_states = self.vision.inject_embeddings(
                hidden_states,
                member_media_spans,
                qsl_list,
            )
            if any(member_media_spans):
                t_total = int(hidden_states.shape[0])
                mask_cpu = torch.zeros(t_total, dtype=torch.bool)
                spans_flat: list[tuple[int, int]] = []
                for m_idx, spans in enumerate(member_media_spans):
                    if not spans:
                        continue
                    q0 = qsl_list[m_idx]
                    for sp in spans:
                        if sp.token_len > 0:
                            s0 = q0 + sp.token_offset
                            s1 = s0 + sp.token_len
                            mask_cpu[s0:s1] = True
                            spans_flat.append((s0, s1))
                if spans_flat:
                    image_mask = mask_cpu.to(device=hidden_states.device, non_blocking=True)
                    image_row_ranges = spans_flat

        if plan is not None and 0 <= plan.cut_layer < len(self.layers):
            return self._forward_trunk_prefill_3stage(
                hidden_states,
                positions,
                step_meta,
                capture_dspark_aux=capture_dspark_aux,
                apply_final_norm=apply_final_norm,
                embed_already_reduced=embed_already_reduced,
                image_mask=image_mask,
                image_row_ranges=image_row_ranges,
            )

        if (
            plan is not None
            and self._can_async_engram_layer(
                1,
                is_cuda=hidden_states.is_cuda,
                in_graph=in_graph,
                static_engram=has_static_engram,
            )
        ):
            self._launch_engram_wkv_fork_join(1)

        self._prepare_trunk_mla_views(step_meta)

        residual = post_mix = res_mix = pre_mix = None
        dspark_aux_buf: torch.Tensor | None = None
        if capture_dspark_aux and self._target_aux_set:
            dspark_aux_buf = torch.empty(
                (
                    hidden_states.shape[0],
                    len(self.cfg.dspark_target_layer_ids) * self.cfg.hidden_size,
                ),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

        engram_enabled = self.engram.enabled
        engram_set = self._engram_layer_set
        target_aux_slot = self._target_aux_slot
        hidden_size = self.cfg.hidden_size
        hc_mult = getattr(self.cfg, "hc_mult", 0)
        mhc_pool: MhcPingPongBuffers | None = (
            MhcPingPongBuffers(
                hidden_states.shape[0],
                hidden_states.device,
                hidden_size=hidden_size,
                hc_mult=hc_mult,
                dtype=hidden_states.dtype,
            )
            if (
                use_split_mixes
                and hidden_states.shape[0] > 0
                and hidden_size == ops.HIDDEN_SIZE
                and hc_mult == 4
            )
            else None
        )
        async_l14 = self._can_async_engram_layer(
            14,
            is_cuda=hidden_states.is_cuda,
            in_graph=in_graph,
            static_engram=has_static_engram,
        )
        num_layers = len(self.layers)
        can_junc_comb = self._mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        reduce_final = self._mhc_comm_handle >= 0 and not getattr(
            getattr(self.layers[-1], "ffn", None), "reduce_results", True
        )
        can_fc_comb = reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        try:
            for idx, layer in enumerate(self.layers):
                aux_slot = target_aux_slot.get(idx) if dspark_aux_buf is not None else None
                aux_view = (
                    dspark_aux_buf[
                        :,
                        aux_slot * hidden_size : (aux_slot + 1) * hidden_size,
                    ]
                    if aux_slot is not None and dspark_aux_buf is not None
                    else None
                )
                if engram_enabled and idx in engram_set:
                    engram_fn, engram_fused = self._engram_args(idx)
                else:
                    engram_fn = engram_fused = None
                is_native_layer = isinstance(layer, KeelDeepSeekV41DecoderLayer)
                layer_extra_kw: dict[str, Any] = {}
                if mhc_pool is not None and is_native_layer:
                    layer_extra_kw["mhc_ping_pong"] = mhc_pool
                if idx == 0 and embed_already_reduced and is_native_layer:
                    layer_extra_kw["reduce_attn_entry"] = False
                if is_native_layer:
                    if image_mask is not None:
                        layer_extra_kw["image_mask"] = image_mask
                    if idx + 1 < num_layers:
                        nxt = self.layers[idx + 1]
                        allow_uncomb = (
                            can_junc_comb
                            and isinstance(nxt, KeelDeepSeekV41DecoderLayer)
                            and nxt.mhc_comm_handle >= 0
                            and nxt.mhc_reduce_attn_entry
                        )
                    else:
                        allow_uncomb = can_fc_comb
                    if allow_uncomb:
                        layer_extra_kw["allow_uncombined_ffn"] = True
                if isinstance(hidden_states, tuple):
                    cur_x = None
                    layer_extra_kw["combine_inputs"] = hidden_states
                else:
                    cur_x = hidden_states
                hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                    cur_x,
                    positions,
                    step_meta,
                    pre_mix=pre_mix,
                    post_mix=post_mix,
                    res_mix=res_mix,
                    residual=residual,
                    engram_fn=engram_fn,
                    engram_fused=engram_fused,
                    capture_previous_aux=(aux_view is not None),
                    aux_out=aux_view,
                    split_mixes=use_split_mixes,
                    **layer_extra_kw,
                )
                if async_l14 and idx == 1:
                    self._launch_engram_wkv_fork_join(14)
        finally:
            if hasattr(self.mla_backend, "clear_step_views"):
                self.mla_backend.clear_step_views()

        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        last_slot = (
            target_aux_slot.get(self.cfg.num_hidden_layers)
            if dspark_aux_buf is not None
            else None
        )
        last_aux_view = (
            dspark_aux_buf[
                :,
                last_slot * hidden_size : (last_slot + 1) * hidden_size,
            ]
            if last_slot is not None and dspark_aux_buf is not None
            else None
        )
        final_comb = hidden_states if isinstance(hidden_states, tuple) else None
        final_x = None if final_comb is not None else hidden_states
        collapsed, _ = mhc_final_collapse(
            final_x,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            capture_aux=(last_aux_view is not None),
            aux_out=last_aux_view,
            reduce_results=reduce_final,
            mhc_comm_handle=self._mhc_comm_handle,
            combine_inputs=final_comb,
        )

        out = self.norm(collapsed) if apply_final_norm else collapsed
        return out, dspark_aux_buf

    def forward_trunk_layers(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        start_layer: int = 0,
        end_layer: int | None = None,
        residual: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        pre_mix: torch.Tensor | None = None,
        dspark_aux_buf: torch.Tensor | None = None,
        capture_dspark_aux: bool = False,
        apply_final_collapse: bool = False,
        apply_final_norm: bool = True,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        prepare_mla_views: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Execute a contiguous trunk layer range ``[start_layer, end_layer)``.

        Enables splitting CUDA Graph capture into independent sub-graphs (e.g.
        ``0..1``, ``1..14``, ``14..40`` for E2-Plus layered Engram prefetch) while
        keeping every sub-graph strictly fork-join closed on side streams.
        """
        num_layers = len(self.layers)
        end = num_layers if end_layer is None else min(int(end_layer), num_layers)
        start = max(0, int(start_layer))
        if static_engram_inputs is not None and self.engram.enabled:
            self.engram.bind_static_inputs(*static_engram_inputs)

        use_split_mixes = hidden_states.is_cuda and ops.has_native_mhc()
        in_graph = hidden_states.is_cuda and torch.cuda.is_current_stream_capturing()
        has_static_engram = static_engram_inputs is not None

        if dspark_aux_buf is None and capture_dspark_aux and self._target_aux_set:
            dspark_aux_buf = torch.empty(
                (
                    hidden_states.shape[0],
                    len(self.cfg.dspark_target_layer_ids) * self.cfg.hidden_size,
                ),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

        if prepare_mla_views and start < end:
            self._prepare_trunk_mla_views(step_meta, layer_start=start, layer_end=end)

        # Overlap replicated Engram wkv only when the target layer executes within this range.
        if (
            start == 0
            and 1 < end
            and self._can_async_engram_layer(
                1,
                is_cuda=hidden_states.is_cuda,
                in_graph=in_graph,
                static_engram=has_static_engram,
            )
        ):
            self._launch_engram_wkv_fork_join(1)

        async_l14 = (
            14 < end
            and self._can_async_engram_layer(
                14,
                is_cuda=hidden_states.is_cuda,
                in_graph=in_graph,
                static_engram=has_static_engram,
            )
        )
        if async_l14 and 1 < start < 14:
            self._launch_engram_wkv_fork_join(14)

        engram_enabled = self.engram.enabled
        engram_set = self._engram_layer_set
        target_aux_slot = self._target_aux_slot
        hidden_size = self.cfg.hidden_size
        hc_mult = getattr(self.cfg, "hc_mult", 0)
        mhc_pool: MhcPingPongBuffers | None = (
            MhcPingPongBuffers(
                hidden_states.shape[0],
                hidden_states.device,
                hidden_size=hidden_size,
                hc_mult=hc_mult,
                dtype=hidden_states.dtype,
            )
            if (
                use_split_mixes
                and hidden_states.shape[0] > 0
                and hidden_size == ops.HIDDEN_SIZE
                and hc_mult == 4
            )
            else None
        )
        can_junc_comb = self._mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        reduce_final = self._mhc_comm_handle >= 0 and not getattr(
            getattr(self.layers[-1], "ffn", None), "reduce_results", True
        )
        can_fc_comb = apply_final_collapse and reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        try:
            for idx in range(start, end):
                layer = self.layers[idx]
                aux_slot = target_aux_slot.get(idx) if dspark_aux_buf is not None else None
                aux_view = (
                    dspark_aux_buf[
                        :,
                        aux_slot * hidden_size : (aux_slot + 1) * hidden_size,
                    ]
                    if aux_slot is not None and dspark_aux_buf is not None
                    else None
                )
                if engram_enabled and idx in engram_set:
                    engram_fn, engram_fused = self._engram_args(idx)
                else:
                    engram_fn = engram_fused = None
                is_native_layer = isinstance(layer, KeelDeepSeekV41DecoderLayer)
                pp_kw: dict[str, Any] = {}
                if mhc_pool is not None and is_native_layer:
                    pp_kw["mhc_ping_pong"] = mhc_pool
                if is_native_layer:
                    if idx + 1 < end:
                        nxt = self.layers[idx + 1]
                        if (
                            can_junc_comb
                            and isinstance(nxt, KeelDeepSeekV41DecoderLayer)
                            and nxt.mhc_comm_handle >= 0
                            and nxt.mhc_reduce_attn_entry
                        ):
                            pp_kw["allow_uncombined_ffn"] = True
                    elif idx == end - 1 and can_fc_comb:
                        pp_kw["allow_uncombined_ffn"] = True
                if isinstance(hidden_states, tuple):
                    cur_x = None
                    pp_kw["combine_inputs"] = hidden_states
                else:
                    cur_x = hidden_states
                hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                    cur_x,
                    positions,
                    step_meta,
                    pre_mix=pre_mix,
                    post_mix=post_mix,
                    res_mix=res_mix,
                    residual=residual,
                    engram_fn=engram_fn,
                    engram_fused=engram_fused,
                    capture_previous_aux=(aux_view is not None),
                    aux_out=aux_view,
                    split_mixes=use_split_mixes,
                    **pp_kw,
                )
                if async_l14 and idx == 1:
                    self._launch_engram_wkv_fork_join(14)
        finally:
            if prepare_mla_views and hasattr(self.mla_backend, "clear_step_views"):
                self.mla_backend.clear_step_views()

        if apply_final_collapse:
            assert residual is not None and post_mix is not None
            assert res_mix is not None and pre_mix is not None
            last_slot = (
                target_aux_slot.get(self.cfg.num_hidden_layers)
                if dspark_aux_buf is not None
                else None
            )
            last_aux_view = (
                dspark_aux_buf[
                    :,
                    last_slot * hidden_size : (last_slot + 1) * hidden_size,
                ]
                if last_slot is not None and dspark_aux_buf is not None
                else None
            )
            final_comb = hidden_states if isinstance(hidden_states, tuple) else None
            final_x = None if final_comb is not None else hidden_states
            collapsed, _ = mhc_final_collapse(
                final_x,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                capture_aux=(last_aux_view is not None),
                aux_out=last_aux_view,
                reduce_results=reduce_final,
                mhc_comm_handle=self._mhc_comm_handle,
                combine_inputs=final_comb,
            )
            out = self.norm(collapsed) if apply_final_norm else collapsed
            return out, None, None, None, None, dspark_aux_buf

        # Close mHC side-stream mixes before exiting a sub-graph so CUDA Graph capture
        # sees zero unjoined streams at the sub-graph boundary.
        if use_split_mixes:
            ops.mhc_sync_mixes()
        return hidden_states, residual, post_mix, res_mix, pre_mix, dspark_aux_buf

    def _assemble_dspark_aux(
        self,
        aux_by_layer: dict[int, torch.Tensor],
        capture_dspark_aux: bool,
    ) -> torch.Tensor | None:
        if not (capture_dspark_aux and self._target_aux_set):
            return None
        ordered = [
            aux_by_layer[lid]
            for lid in self.cfg.dspark_target_layer_ids
            if lid in aux_by_layer
        ]
        if len(ordered) == len(self.cfg.dspark_target_layer_ids):
            return torch.cat(ordered, dim=-1)
        return None

    @staticmethod
    def _resolve_contiguous_late_slice(
        plan: Any,
        step_meta: LayerStepMetadata,
        total_rows: int,
    ) -> tuple[int, int] | None:
        """Return ``(start, end)`` on CPU when ``plan.late_row_indices`` is a single contiguous slice."""
        late_idx = plan.late_row_indices
        n_late = int(late_idx.shape[0])
        if n_late == 0:
            return (0, 0)
        if n_late == total_rows and getattr(plan, "late_is_full_identity", False):
            return (0, total_rows)
        qsl = getattr(step_meta.swa_metadata, "query_start_loc_cpu", None)
        req_last = getattr(plan, "late_request_last_row", None)
        req_spans = getattr(plan, "late_req_spans", None)
        if qsl is None or not req_last or not req_spans or len(req_last) != len(req_spans):
            return None
        ordered_rids = sorted(req_last.keys())
        num_early_reqs = int(qsl.numel()) - 1
        if ordered_rids[-1] >= num_early_reqs:
            return None
        first_r = ordered_rids[0]
        _, beg0, end0 = req_spans[0]
        keep0 = int(end0) - int(beg0)
        r0_end = int(qsl[first_r + 1].item())
        slice_start = r0_end - keep0
        if keep0 <= 0 or slice_start < int(qsl[first_r].item()):
            return None
        cursor = r0_end
        for j in range(1, len(ordered_rids)):
            rj = ordered_rids[j]
            if rj != ordered_rids[j - 1] + 1:
                return None
            rj_start = int(qsl[rj].item())
            rj_end = int(qsl[rj + 1].item())
            _, begj, endj = req_spans[j]
            keepj = int(endj) - int(begj)
            if rj_start != cursor or keepj != (rj_end - rj_start):
                return None
            cursor = rj_end
        if cursor - slice_start != n_late or slice_start < 0 or cursor > total_rows:
            return None
        return (slice_start, cursor)

    @staticmethod
    def _record_tbo_stream(obj: Any, stream: torch.cuda.Stream) -> None:
        if isinstance(obj, torch.Tensor):
            obj.record_stream(stream)
        elif isinstance(obj, tuple):
            for item in obj:
                if isinstance(item, torch.Tensor):
                    item.record_stream(stream)

    @staticmethod
    def _slice_engram_fused(
        engram_fused: tuple[Any, ...], start: int, end: int
    ) -> tuple[Any, ...]:
        eg_kv = engram_fused[0][start:end]
        eg_q = engram_fused[1]
        eg_k = engram_fused[2]
        eg_mask = engram_fused[3][start:end] if engram_fused[3] is not None else None
        if len(engram_fused) == 5:
            return (eg_kv, eg_q, eg_k, eg_mask, engram_fused[4])
        return (eg_kv, eg_q, eg_k, eg_mask)

    @staticmethod
    def _slice_ffn_out(ffn_out: Any, start: int, end: int) -> Any:
        if isinstance(ffn_out, tuple):
            slots, topk_ids, shared_out = ffn_out
            k_slots = int(topk_ids.shape[1])
            if slots.dim() == 2:
                sl_slice = slots[start * k_slots : end * k_slots]
            else:
                sl_slice = slots[start:end]
            tk_slice = topk_ids[start:end]
            sh_slice = shared_out[start:end] if shared_out is not None else None
            return (sl_slice, tk_slice, sh_slice)
        return ffn_out[start:end]

    @staticmethod
    def _count_late_rows_in_a(
        plan: Any,
        spans_cpu: tuple[tuple[int, int, int], ...],
        t_a: int,
    ) -> int:
        req_last = getattr(plan, "late_request_last_row", None)
        req_spans = getattr(plan, "late_req_spans", None)
        if not req_last or not req_spans or len(req_last) != len(req_spans):
            return -1
        ordered_rids = sorted(req_last.keys())
        n_a = 0
        for j, r_idx in enumerate(ordered_rids):
            if r_idx >= len(spans_cpu):
                return -1
            rb, rc, _ = spans_cpu[r_idx]
            _, beg, end = req_spans[j]
            keep = int(end) - int(beg)
            r_late_start = rb + rc - keep
            r_late_end = rb + rc
            if r_late_end <= t_a:
                n_a += keep
            elif r_late_start < t_a:
                n_a += t_a - r_late_start
        return n_a

    def _ensure_tbo_resources(
        self, device: torch.device
    ) -> tuple[
        torch.cuda.Stream,
        tuple[torch.cuda.Event, torch.cuda.Event],
        tuple[torch.cuda.Event, torch.cuda.Event],
        list[torch.Tensor | None],
    ]:
        comm_stream = getattr(self, "_tbo_comm_stream", None)
        if comm_stream is None or comm_stream.device != device:
            # High-priority stream lets SM-capped AllReduce CTAs preempt wave boundaries
            # without starving the Compute stream.
            comm_stream = torch.cuda.Stream(device=device, priority=-1)
            self._tbo_comm_stream = comm_stream
            self._tbo_ev_comp_done = (torch.cuda.Event(), torch.cuda.Event())
            self._tbo_ev_comm_done = (torch.cuda.Event(), torch.cuda.Event())
            self._tbo_staging_bufs: list[torch.Tensor | None] = [None, None]
        return (
            comm_stream,
            self._tbo_ev_comp_done,
            self._tbo_ev_comm_done,
            self._tbo_staging_bufs,
        )

    def _resolve_stage1_tbo_config(
        self,
        total_rows: int,
        tp_size: int,
    ) -> tuple[str, int, int] | None:
        raw = os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_TBO", "auto").strip().lower()
        if raw in ("0", "false", "no", "off", "none"):
            return None
        if tp_size not in (4, 8):
            return None

        min_t_env = os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_TBO_MIN_T", "").strip()
        if raw in ("full", "attn"):
            min_t = int(min_t_env) if min_t_env else 256
            if total_rows < min_t:
                return None
            mode = raw
        elif raw in ("auto", "1", "true", "on", ""):
            # On NVLS systems, Full TBO wins when per-GPU MoE weight re-read
            # is smaller than overlapped TP exchange (TP8 at T >= 12K). TP4 and
            # smaller batches stay on serial unless explicitly opted in.
            if tp_size < 8:
                return None
            min_t = int(min_t_env) if min_t_env else 12288
            if total_rows < min_t:
                return None
            mode = "full"
        else:
            return None

        comm_ctas_env = os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_TBO_COMM_CTAS", "").strip()
        reserve_sms_env = os.environ.get("KEEL_DEEPSEEK_V41_PREFILL_TBO_RESERVE_SMS", "").strip()
        default_comm_ctas = 128 if (tp_size >= 8 and total_rows >= 12288) else 96
        comm_ctas = int(comm_ctas_env) if comm_ctas_env else default_comm_ctas
        reserve_sms = int(reserve_sms_env) if reserve_sms_env else 0
        return mode, max(0, comm_ctas), max(0, reserve_sms)

    @staticmethod
    def _tbo_attn_entry(
        layer: KeelDeepSeekV41DecoderLayer,
        x_in: Any,
        residual: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        *,
        out_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        fp8_bufs_cand: tuple[torch.Tensor, torch.Tensor] | None,
        reduce_results: bool,
        engram_fused: Any = None,
        mixes_slot: int = 0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        combine_inputs = x_in if isinstance(x_in, tuple) else None
        cur_x = None if combine_inputs is not None else x_in
        t_attn = (
            int(cur_x.shape[0])
            if cur_x is not None
            else (int(residual.shape[0]) if residual is not None else 0)
        )
        probe_tensor = cur_x if cur_x is not None else residual
        attn_fp8_bufs = (
            fp8_bufs_cand
            if (
                fp8_bufs_cand is not None
                and t_attn > 32
                and probe_tensor is not None
                and layer.mhc._can_use_native_mhc(probe_tensor)
                and (residual is not None or (cur_x is not None and cur_x.dim() == 2))
                and getattr(layer.attn, "_prealigned_k128_k5", False)
                and has_native_mhc_fp8_epilogue()
                and has_native_mhc_attn_k5_from_fp8()
            )
            else None
        )
        skip_bf16_attn_normed = bool(
            attn_fp8_bufs is not None
            and getattr(layer.attn, "_should_use_native_k5", lambda _: False)(t_attn)
            and getattr(layer.attn, "_small_t_wqa_wkv", None) is not None
            and (
                (
                    getattr(layer.attn, "indexer", None) is None
                    and getattr(layer.attn, "compressor", None) is None
                )
                or getattr(layer.attn, "_can_use_fp8_aux_projs", lambda _: False)(t_attn)
            )
        )
        mhc_set_mixes_slot(mixes_slot)
        res_o, post_o, rmix_o, attn_in, pre_o, _ = layer.mhc.attn_entry(
            cur_x,
            residual,
            pre_mix,
            post_mix,
            res_mix,
            layer.attn_norm.weight,
            layer.attn_norm.variance_epsilon,
            engram_fn=None,
            engram_fused=engram_fused,
            capture_previous_aux=False,
            reduce_results=reduce_results,
            mhc_comm_handle=layer.mhc_comm_handle if reduce_results else -1,
            split_mixes=True,
            defer_mixes=False,
            out_buffers=out_bufs,
            fp8_out_buffers=attn_fp8_bufs,
            skip_bf16_normed=skip_bf16_attn_normed,
            combine_inputs=combine_inputs,
        )
        return res_o, post_o, rmix_o, attn_in, pre_o, attn_fp8_bufs

    @staticmethod
    def _tbo_ffn_entry(
        layer: KeelDeepSeekV41DecoderLayer,
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        attn_pre: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        *,
        out_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        fp8_k128_cand: tuple[torch.Tensor, torch.Tensor] | None,
        fp8_tok_cand: tuple[torch.Tensor, torch.Tensor] | None,
        mixes_slot: int = 0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        t_ffn = int(attn_out.shape[0])
        shared_exp = getattr(layer.ffn, "shared_experts", None)
        shared_can_k128 = (
            shared_exp is not None
            and getattr(shared_exp, "can_use_prequant_k128", lambda _: False)(t_ffn)
        )
        ffn_tp = int(getattr(layer.ffn, "tp_size", 1))
        ffn_is_draft = bool(getattr(layer.ffn, "is_draft", False))
        ffn_high_t_min = 256 if ffn_is_draft else (160 if ffn_tp <= 4 else 192)
        ffn_fp8_tok = (
            fp8_tok_cand
            if (
                fp8_tok_cand is not None
                and t_ffn >= ffn_high_t_min
                and t_ffn <= 16384
                and getattr(layer.ffn, "_b1_w13", None) is not None
                and getattr(layer.ffn, "_b1_w2", None) is not None
                and has_native_mhc_fp8_tok_epilogue()
            )
            else None
        )
        share_tok_with_shared_mlp = (
            ffn_fp8_tok is not None
            and shared_can_k128
            and os.environ.get("KEEL_DEEPSEEK_V41_SHARED_MLP_FP8_TOK", "1") != "0"
        )
        mhc_ffn_fp8_k128 = (
            None
            if share_tok_with_shared_mlp
            else (
                fp8_k128_cand
                if (
                    fp8_k128_cand is not None
                    and shared_can_k128
                    and has_native_mhc_fp8_epilogue()
                )
                else None
            )
        )
        ffn_fp8_k128 = ffn_fp8_tok if share_tok_with_shared_mlp else mhc_ffn_fp8_k128
        mhc_set_mixes_slot(mixes_slot)
        res_o, post_o, rmix_o, ffn_in, ffn_pre = layer.mhc.ffn_entry(
            attn_out,
            residual,
            attn_pre,
            post_mix,
            res_mix,
            layer.ffn_norm.weight,
            layer.ffn_norm.variance_epsilon,
            reduce_results=layer.mhc_reduce_ffn_entry,
            mhc_comm_handle=layer.mhc_comm_handle,
            split_mixes=True,
            defer_mixes=False,
            out_buffers=out_bufs,
            fp8_out_buffers=mhc_ffn_fp8_k128,
            fp8_tok_out_buffers=ffn_fp8_tok,
        )
        return res_o, post_o, rmix_o, ffn_in, ffn_pre, ffn_fp8_k128, ffn_fp8_tok

    @staticmethod
    def _tbo_ffn_compute(
        layer: KeelDeepSeekV41DecoderLayer,
        ffn_in: torch.Tensor,
        *,
        allow_uncombined_ffn: bool,
        ffn_fp8_k128: tuple[torch.Tensor, torch.Tensor] | None,
        ffn_fp8_tok: tuple[torch.Tensor, torch.Tensor] | None,
        image_mask: torch.Tensor | None,
    ) -> Any:
        eff_reduce_ffn = layer.ffn.reduce_results
        ffn_tp = int(getattr(layer.ffn, "tp_size", 1))
        if (
            allow_uncombined_ffn
            and not eff_reduce_ffn
            and layer.mhc_comm_handle >= 0
            and hasattr(layer.ffn, "forward_uncombined")
        ):
            t_rows = int(ffn_in.shape[0])
            fuse_ok = (t_rows <= 24 or t_rows >= 160) if ffn_tp >= 8 else True
            if fuse_ok:
                kw: dict[str, Any] = {}
                if image_mask is not None:
                    kw["image_mask"] = image_mask
                if ffn_fp8_k128 is not None:
                    kw["prequant_fp8_k128"] = ffn_fp8_k128
                if ffn_fp8_tok is not None:
                    kw["prequant_fp8_tok"] = ffn_fp8_tok
                if (
                    t_rows >= 160
                    and getattr(layer.ffn, "supports_bf16_slots", False)
                    and os.environ.get("KEEL_DEEPSEEK_V41_MOE_BF16_SLOTS", "1") != "0"
                ):
                    kw["bf16_slots"] = True
                uncombined = (
                    layer.ffn.forward_uncombined(ffn_in, **kw)
                    if kw
                    else layer.ffn.forward_uncombined(ffn_in)
                )
                if uncombined is not None:
                    return uncombined
        kw = {}
        if image_mask is not None:
            kw["image_mask"] = image_mask
        if ffn_fp8_k128 is not None:
            kw["prequant_fp8_k128"] = ffn_fp8_k128
        if ffn_fp8_tok is not None:
            kw["prequant_fp8_tok"] = ffn_fp8_tok
        return layer.ffn(ffn_in, **kw) if kw else layer.ffn(ffn_in)

    def _try_stage1_tbo(
        self,
        *,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        plan: Any,
        cut_layer: int,
        embed_already_reduced: bool,
        image_mask: torch.Tensor | None,
        use_split_mixes: bool,
        engram_enabled: bool,
        engram_set: set[int] | frozenset[int],
        can_async_engram: bool,
        mhc_comm_handle: int,
        can_junc_comb: bool,
        has_late: bool,
        use_mhc_cut_boundary: bool,
        use_l19_fused_late_reduce: bool,
    ) -> (
        tuple[
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            bool,
        ]
        | None
    ):
        """Run Stage-1 (L0..cut_layer-1 + cut_layer.write_kv_only) with Two-Batch Overlap.

        Returns ``(late_hidden, late_res, late_post, late_rmix, late_pre, l19_already_reduced)``
        (with ``None`` tensors when ``not has_late``) or ``None`` if ineligible.
        """
        if not hidden_states.is_cuda or mhc_comm_handle < 0:
            return None
        total_rows = int(hidden_states.shape[0])
        try:
            tp_size = get_tensor_model_parallel_world_size()
        except AssertionError:
            return None
        tbo_cfg = self._resolve_stage1_tbo_config(total_rows, tp_size)
        if tbo_cfg is None:
            return None
        tbo_mode, comm_ctas, reserve_sms = tbo_cfg

        if (
            hidden_states.dtype != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()
            or not use_split_mixes
            or not use_mhc_cut_boundary
            or not has_native_mhc_tbo_controls()
            or self.cfg.hidden_size != ops.HIDDEN_SIZE
            or self.cfg.hc_mult != 4
            or cut_layer < 1
        ):
            return None

        spans_cpu = step_meta.swa_metadata.prefill_query_spans_cpu
        if not spans_cpu:
            return None
        split_row = choose_prefill_tbo_split(spans_cpu, total_rows)
        if split_row is None:
            return None

        for idx in range(cut_layer):
            layer = self.layers[idx]
            if (
                not isinstance(layer, KeelDeepSeekV41DecoderLayer)
                or layer.mhc_comm_handle < 0
                or not layer.mhc_reduce_ffn_entry
            ):
                return None

        device = hidden_states.device
        comm_stream, ev_comp_done, ev_comm_done, staging_bufs = self._ensure_tbo_resources(device)
        split_pair = split_prefill_step_metadata(step_meta, self.cfg, split_row, staging_bufs)
        if split_pair is None:
            return None
        meta_a, meta_b = split_pair
        t_a = split_row
        t_b = total_rows - split_row

        pos_a = positions[:t_a]
        pos_b = positions[t_a:]
        img_a = image_mask[:t_a] if image_mask is not None else None
        img_b = image_mask[t_a:] if image_mask is not None else None

        # Prepare Stage-1 MLA views for both microbatches in slots 0 and 1.
        mla_backend = getattr(self, "mla_backend", None)
        if mla_backend is not None and hasattr(mla_backend, "prepare_step_views"):
            swa_rings = getattr(self.workspace, "swa_rings", None)
            if swa_rings and cut_layer <= len(swa_rings):
                rings_slice = swa_rings[0:cut_layer]
                mla_backend.prepare_step_views(
                    rings_slice,
                    meta_a.swa_metadata,
                    cut_layer=cut_layer,
                    use_prefill_staging=True,
                    layer_group_override="early",
                    slot_index=0,
                    clear_previous=True,
                )
                mla_backend.prepare_step_views(
                    rings_slice,
                    meta_b.swa_metadata,
                    cut_layer=cut_layer,
                    use_prefill_staging=True,
                    layer_group_override="early",
                    slot_index=1,
                    clear_previous=False,
                )

        # Precompute L19 -> L20 fused late-row reduction specs for A and B.
        late_idx = plan.late_row_indices
        contig_slice = (
            self._resolve_contiguous_late_slice(plan, step_meta, total_rows)
            if has_late
            else None
        )
        late_reduced_y: torch.Tensor | None = None
        spec_a: tuple[torch.Tensor, torch.Tensor | None, int, int] | None = None
        spec_b: tuple[torch.Tensor, torch.Tensor | None, int, int] | None = None
        if use_l19_fused_late_reduce:
            late_rows_cnt = int(late_idx.numel())
            late_reduced_y = torch.empty(
                (late_rows_cnt, self.cfg.hidden_size),
                dtype=hidden_states.dtype,
                device=device,
            )
            if contig_slice is not None:
                s_beg, s_end = contig_slice
                a_beg = min(s_beg, t_a)
                a_end = min(s_end, t_a)
                if a_end > a_beg:
                    spec_a = (late_reduced_y[: a_end - a_beg], None, a_beg, a_end)
                b_beg = max(s_beg, t_a) - t_a
                b_end = max(s_end, t_a) - t_a
                if b_end > b_beg:
                    off = max(0, t_a - s_beg)
                    spec_b = (late_reduced_y[off : off + (b_end - b_beg)], None, b_beg, b_end)
            else:
                row_map = torch.full(
                    (total_rows,), -1, dtype=torch.int32, device=device
                )
                row_map.scatter_(
                    0,
                    late_idx.to(torch.int64),
                    torch.arange(late_rows_cnt, dtype=torch.int32, device=device),
                )
                spec_a = (late_reduced_y, row_map[:t_a].contiguous(), 0, 0)
                spec_b = (late_reduced_y, row_map[t_a:].contiguous(), 0, 0)

        comp_stream = torch.cuda.current_stream(device)
        cut_layer_mod = self.layers[cut_layer]
        allow_l19_unc = bool(can_junc_comb and (not has_late or use_l19_fused_late_reduce))

        def _can_next_comb(idx: int) -> bool:
            if idx + 1 >= cut_layer:
                return allow_l19_unc
            nxt = self.layers[idx + 1]
            return bool(
                can_junc_comb
                and isinstance(nxt, KeelDeepSeekV41DecoderLayer)
                and nxt.mhc_comm_handle >= 0
                and nxt.mhc_reduce_attn_entry
            )

        def _fetch_engram_slices(
            layer_id: int,
        ) -> tuple[Any, Any]:
            if not (engram_enabled and layer_id in engram_set):
                return None, None
            eg_fn, eg_fused = self._engram_args(layer_id)
            assert eg_fused is not None and eg_fn is None, (
                f"Stage-1 TBO requires native fused Engram on layer {layer_id}"
            )
            return (
                self._slice_engram_fused(eg_fused, 0, t_a),
                self._slice_engram_fused(eg_fused, t_a, total_rows),
            )

        try:
            if tbo_mode == "full":
                pool_a = MhcPingPongBuffers(
                    t_a,
                    device,
                    hidden_size=self.cfg.hidden_size,
                    hc_mult=self.cfg.hc_mult,
                    dtype=hidden_states.dtype,
                )
                pool_b = MhcPingPongBuffers(
                    t_b,
                    device,
                    hidden_size=self.cfg.hidden_size,
                    hc_mult=self.cfg.hc_mult,
                    dtype=hidden_states.dtype,
                )

                # Prologue: Layer 0 attn_entry for A and B.
                l0 = self.layers[0]
                l0_reduce = (not embed_already_reduced) and bool(l0.mhc_reduce_attn_entry)
                if l0_reduce:
                    ev_comp_done[0].record(comp_stream)
                    hidden_states.record_stream(comm_stream)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_comp_done[0])
                        mhc_set_tbo_sm_budget(0, 0)
                        res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = self._tbo_attn_entry(
                            l0,
                            hidden_states[:t_a],
                            None,
                            None,
                            None,
                            None,
                            out_bufs=pool_a.next_slot(None),
                            fp8_bufs_cand=pool_a.fp8_buffers(),
                            reduce_results=True,
                            mixes_slot=0,
                        )
                        ev_comm_done[0].record(comm_stream)
                        mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                        res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = self._tbo_attn_entry(
                            l0,
                            hidden_states[t_a:],
                            None,
                            None,
                            None,
                            None,
                            out_bufs=pool_b.next_slot(None),
                            fp8_bufs_cand=pool_b.fp8_buffers(),
                            reduce_results=True,
                            mixes_slot=1,
                        )
                        ev_comm_done[1].record(comm_stream)
                    l0_a_needs_wait = True
                    l0_b_needs_wait = True
                else:
                    mhc_set_tbo_sm_budget(0, 0)
                    res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = self._tbo_attn_entry(
                        l0,
                        hidden_states[:t_a],
                        None,
                        None,
                        None,
                        None,
                        out_bufs=pool_a.next_slot(None),
                        fp8_bufs_cand=pool_a.fp8_buffers(),
                        reduce_results=False,
                        mixes_slot=0,
                    )
                    res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = self._tbo_attn_entry(
                        l0,
                        hidden_states[t_a:],
                        None,
                        None,
                        None,
                        None,
                        out_bufs=pool_b.next_slot(None),
                        fp8_bufs_cand=pool_b.fp8_buffers(),
                        reduce_results=False,
                        mixes_slot=1,
                    )
                    l0_a_needs_wait = False
                    l0_b_needs_wait = False

                ffn_out_a: Any = None
                ffn_out_b: Any = None
                for idx in range(cut_layer):
                    layer = self.layers[idx]
                    # 1) Comp: L.attn(A)  ||  Comm: (L-1).attn_entry(B)
                    if idx > 0 or l0_a_needs_wait:
                        comp_stream.wait_event(ev_comm_done[0])
                        mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                    else:
                        # L0.attn(A) with local embed has no concurrent Comm yet -> use all SMs.
                        mhc_set_tbo_sm_budget(0, 0)
                    # Uncombined MoE slots borrow shared scratch. The next
                    # attention may overwrite them via its indexer or MLA.
                    if isinstance(ffn_out_b, tuple):
                        comp_stream.wait_event(ev_comm_done[1])
                    attn_out_a = layer.attn(
                        pos_a, attn_in_a, meta_a, prequant_fp8=attn_fp8_a
                    )
                    self._record_tbo_stream(attn_out_a, comm_stream)
                    ev_comp_done[0].record(comp_stream)

                    # 2) Comm: L.ffn_entry(A)
                    mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_comp_done[0])
                        res_a, post_a, rmix_a, ffn_in_a, pre_a, ffn_fp8_k128_a, ffn_fp8_tok_a = (
                            self._tbo_ffn_entry(
                                layer,
                                attn_out_a,
                                res_a,
                                pre_a,
                                post_a,
                                rmix_a,
                                out_bufs=pool_a.next_slot(res_a),
                                fp8_k128_cand=pool_a.fp8_buffers(),
                                fp8_tok_cand=pool_a.fp8_tok_buffers(),
                                mixes_slot=0,
                            )
                        )
                        ev_comm_done[0].record(comm_stream)

                    # 3) Comp: L.attn(B)  ||  Comm: L.ffn_entry(A)
                    if idx > 0 or l0_b_needs_wait:
                        comp_stream.wait_event(ev_comm_done[1])
                    attn_out_b = layer.attn(
                        pos_b, attn_in_b, meta_b, prequant_fp8=attn_fp8_b
                    )
                    self._record_tbo_stream(attn_out_b, comm_stream)
                    ev_comp_done[1].record(comp_stream)

                    # 4) Comm: L.ffn_entry(B)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_comp_done[1])
                        res_b, post_b, rmix_b, ffn_in_b, pre_b, ffn_fp8_k128_b, ffn_fp8_tok_b = (
                            self._tbo_ffn_entry(
                                layer,
                                attn_out_b,
                                res_b,
                                pre_b,
                                post_b,
                                rmix_b,
                                out_bufs=pool_b.next_slot(res_b),
                                fp8_k128_cand=pool_b.fp8_buffers(),
                                fp8_tok_cand=pool_b.fp8_tok_buffers(),
                                mixes_slot=1,
                            )
                        )
                        ev_comm_done[1].record(comm_stream)

                    # 5) Comp: L.ffn(A)  ||  Comm: L.ffn_entry(B)
                    allow_unc = _can_next_comb(idx)
                    comp_stream.wait_event(ev_comm_done[0])
                    ffn_out_a = self._tbo_ffn_compute(
                        layer,
                        ffn_in_a,
                        allow_uncombined_ffn=allow_unc,
                        ffn_fp8_k128=ffn_fp8_k128_a,
                        ffn_fp8_tok=ffn_fp8_tok_a,
                        image_mask=img_a,
                    )
                    self._record_tbo_stream(ffn_out_a, comm_stream)
                    ev_comp_done[0].record(comp_stream)

                    # 6) Comm: (L+1).attn_entry(A) (or L20 cut norm_only(A))
                    nxt_engram_b = None
                    if idx + 1 < cut_layer:
                        nxt_layer = self.layers[idx + 1]
                        with torch.cuda.stream(comm_stream):
                            comm_stream.wait_event(ev_comp_done[0])
                            nxt_engram_a, nxt_engram_b = _fetch_engram_slices(idx + 1)
                            res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = (
                                self._tbo_attn_entry(
                                    nxt_layer,
                                    ffn_out_a,
                                    res_a,
                                    post_a,
                                    rmix_a,
                                    pre_a,
                                    out_bufs=pool_a.next_slot(res_a),
                                    fp8_bufs_cand=pool_a.fp8_buffers(),
                                    reduce_results=bool(nxt_layer.mhc_reduce_attn_entry),
                                    engram_fused=nxt_engram_a,
                                    mixes_slot=0,
                                )
                            )
                            ev_comm_done[0].record(comm_stream)
                    else:
                        with torch.cuda.stream(comm_stream):
                            comm_stream.wait_event(ev_comp_done[0])
                            mhc_set_mixes_slot(0)
                            comb_a = ffn_out_a if isinstance(ffn_out_a, tuple) else None
                            x_a = None if comb_a is not None else ffn_out_a
                            _, _, _, attn_in_20_a, _, _ = cut_layer_mod.mhc.attn_entry(
                                x_a,
                                res_a,
                                pre_a,
                                post_a,
                                rmix_a,
                                cut_layer_mod.attn_norm.weight,
                                cut_layer_mod.attn_norm.variance_epsilon,
                                engram_fn=None,
                                capture_previous_aux=False,
                                reduce_results=True,
                                mhc_comm_handle=cut_layer_mod.mhc_comm_handle,
                                split_mixes=False,
                                norm_only=True,
                                combine_inputs=comb_a,
                                reduced_y_spec=spec_a,
                            )
                            self._record_tbo_stream(attn_in_20_a, comp_stream)
                            ev_comm_done[0].record(comm_stream)

                    # 7) Comp: L.ffn(B)  ||  Comm: (L+1).attn_entry(A) / L20.norm_only(A)
                    comp_stream.wait_event(ev_comm_done[1])
                    # Slot ranges depend on each half's shape. Keep B from
                    # reusing A's storage until its fused combine has read it.
                    if isinstance(ffn_out_a, tuple):
                        comp_stream.wait_event(ev_comm_done[0])
                    ffn_out_b = self._tbo_ffn_compute(
                        layer,
                        ffn_in_b,
                        allow_uncombined_ffn=allow_unc,
                        ffn_fp8_k128=ffn_fp8_k128_b,
                        ffn_fp8_tok=ffn_fp8_tok_b,
                        image_mask=img_b,
                    )
                    self._record_tbo_stream(ffn_out_b, comm_stream)
                    ev_comp_done[1].record(comp_stream)

                    # 8) Comm: (L+1).attn_entry(B) (or L20 cut norm_only(B))
                    if idx + 1 < cut_layer:
                        nxt_layer = self.layers[idx + 1]
                        with torch.cuda.stream(comm_stream):
                            comm_stream.wait_event(ev_comp_done[1])
                            res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = (
                                self._tbo_attn_entry(
                                    nxt_layer,
                                    ffn_out_b,
                                    res_b,
                                    post_b,
                                    rmix_b,
                                    pre_b,
                                    out_bufs=pool_b.next_slot(res_b),
                                    fp8_bufs_cand=pool_b.fp8_buffers(),
                                    reduce_results=bool(nxt_layer.mhc_reduce_attn_entry),
                                    engram_fused=nxt_engram_b,
                                    mixes_slot=1,
                                )
                            )
                            ev_comm_done[1].record(comm_stream)
                        if can_async_engram and idx == 1 and cut_layer > 14 and 14 in engram_set:
                            self.engram.launch_wkv_async(14)
                    else:
                        with torch.cuda.stream(comm_stream):
                            comm_stream.wait_event(ev_comp_done[1])
                            mhc_set_mixes_slot(1)
                            comb_b = ffn_out_b if isinstance(ffn_out_b, tuple) else None
                            x_b = None if comb_b is not None else ffn_out_b
                            _, _, _, attn_in_20_b, _, _ = cut_layer_mod.mhc.attn_entry(
                                x_b,
                                res_b,
                                pre_b,
                                post_b,
                                rmix_b,
                                cut_layer_mod.attn_norm.weight,
                                cut_layer_mod.attn_norm.variance_epsilon,
                                engram_fn=None,
                                capture_previous_aux=False,
                                reduce_results=True,
                                mhc_comm_handle=cut_layer_mod.mhc_comm_handle,
                                split_mixes=False,
                                norm_only=True,
                                combine_inputs=comb_b,
                                reduced_y_spec=spec_b,
                            )
                            self._record_tbo_stream(attn_in_20_b, comp_stream)
                            ev_comm_done[1].record(comm_stream)

                # Epilogue: L20.forward_kv(A) || L20.norm_only(B), then L20.forward_kv(B).
                comp_stream.wait_event(ev_comm_done[0])
                if isinstance(ffn_out_b, tuple):
                    comp_stream.wait_event(ev_comm_done[1])
                cut_layer_mod.attn.forward_kv(pos_a, attn_in_20_a, meta_a)
                comp_stream.wait_event(ev_comm_done[1])
                mhc_set_tbo_sm_budget(0, 0)
                cut_layer_mod.attn.forward_kv(pos_b, attn_in_20_b, meta_b)
                mhc_sync_all_mixes()

                if not has_late:
                    return None, None, None, None, None, False

                l19_already_reduced = late_reduced_y is not None
                if contig_slice is not None:
                    s_beg, s_end = contig_slice
                    if s_beg >= t_a:
                        la, lb = s_beg - t_a, s_end - t_a
                        late_res = res_b[la:lb]
                        late_post = post_b[la:lb]
                        late_rmix = rmix_b[la:lb]
                        late_pre = pre_b[la:lb]
                        late_h = late_reduced_y if l19_already_reduced else ffn_out_b[la:lb]
                    elif s_end <= t_a:
                        late_res = res_a[s_beg:s_end]
                        late_post = post_a[s_beg:s_end]
                        late_rmix = rmix_a[s_beg:s_end]
                        late_pre = pre_a[s_beg:s_end]
                        late_h = late_reduced_y if l19_already_reduced else ffn_out_a[s_beg:s_end]
                    else:
                        late_res = torch.cat((res_a[s_beg:], res_b[: s_end - t_a]), dim=0)
                        late_post = torch.cat((post_a[s_beg:], post_b[: s_end - t_a]), dim=0)
                        late_rmix = torch.cat((rmix_a[s_beg:], rmix_b[: s_end - t_a]), dim=0)
                        late_pre = torch.cat((pre_a[s_beg:], pre_b[: s_end - t_a]), dim=0)
                        late_h = (
                            late_reduced_y
                            if l19_already_reduced
                            else torch.cat((ffn_out_a[s_beg:], ffn_out_b[: s_end - t_a]), dim=0)
                        )
                    if engram_enabled and not (s_beg == 0 and s_end == total_rows):
                        self.engram.select_active_rows(late_idx)
                    return late_h, late_res, late_post, late_rmix, late_pre, l19_already_reduced

                n_late_a = self._count_late_rows_in_a(plan, spans_cpu, t_a)
                if n_late_a < 0:
                    n_late_a = int((late_idx < t_a).sum().item())
                n_late_tot = int(late_idx.numel())
                if n_late_a == 0:
                    idx_b = late_idx - t_a
                    late_res = res_b.index_select(0, idx_b)
                    late_post = post_b.index_select(0, idx_b)
                    late_rmix = rmix_b.index_select(0, idx_b)
                    late_pre = pre_b.index_select(0, idx_b)
                    late_h = (
                        late_reduced_y
                        if l19_already_reduced
                        else ffn_out_b.index_select(0, idx_b)
                    )
                elif n_late_a == n_late_tot:
                    late_res = res_a.index_select(0, late_idx)
                    late_post = post_a.index_select(0, late_idx)
                    late_rmix = rmix_a.index_select(0, late_idx)
                    late_pre = pre_a.index_select(0, late_idx)
                    late_h = (
                        late_reduced_y
                        if l19_already_reduced
                        else ffn_out_a.index_select(0, late_idx)
                    )
                else:
                    idx_a = late_idx[:n_late_a]
                    idx_b = late_idx[n_late_a:] - t_a
                    late_res = torch.cat(
                        (res_a.index_select(0, idx_a), res_b.index_select(0, idx_b)), dim=0
                    )
                    late_post = torch.cat(
                        (post_a.index_select(0, idx_a), post_b.index_select(0, idx_b)), dim=0
                    )
                    late_rmix = torch.cat(
                        (rmix_a.index_select(0, idx_a), rmix_b.index_select(0, idx_b)), dim=0
                    )
                    late_pre = torch.cat(
                        (pre_a.index_select(0, idx_a), pre_b.index_select(0, idx_b)), dim=0
                    )
                    late_h = (
                        late_reduced_y
                        if l19_already_reduced
                        else torch.cat(
                            (
                                ffn_out_a.index_select(0, idx_a),
                                ffn_out_b.index_select(0, idx_b),
                            ),
                            dim=0,
                        )
                    )
                if engram_enabled:
                    self.engram.select_active_rows(late_idx)
                return late_h, late_res, late_post, late_rmix, late_pre, l19_already_reduced

            # ---- Attn-Only TBO (zero MoE weight re-read; overlaps 50% FFN AR + 50% Attn AR) ----
            pool_full = MhcPingPongBuffers(
                total_rows,
                device,
                hidden_size=self.cfg.hidden_size,
                hc_mult=self.cfg.hc_mult,
                dtype=hidden_states.dtype,
            )
            view_a = MhcHalfSlotView(pool_full, 0, t_a)
            view_b = MhcHalfSlotView(pool_full, t_a, total_rows)
            # Ping-pong slot index inside pool_full:
            # attn_entry writes `attn_slot` (0), ffn_entry writes `ffn_slot` (1).
            attn_slot = 0
            ffn_slot = 1

            l0 = self.layers[0]
            l0_reduce = (not embed_already_reduced) and bool(l0.mhc_reduce_attn_entry)
            if l0_reduce:
                ev_comp_done[0].record(comp_stream)
                hidden_states.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[0])
                    mhc_set_tbo_sm_budget(0, 0)
                    res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = self._tbo_attn_entry(
                        l0,
                        hidden_states[:t_a],
                        None,
                        None,
                        None,
                        None,
                        out_bufs=view_a.slot(attn_slot),
                        fp8_bufs_cand=view_a.fp8_buffers(),
                        reduce_results=True,
                        mixes_slot=0,
                    )
                    ev_comm_done[0].record(comm_stream)
                    mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                    res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = self._tbo_attn_entry(
                        l0,
                        hidden_states[t_a:],
                        None,
                        None,
                        None,
                        None,
                        out_bufs=view_b.slot(attn_slot),
                        fp8_bufs_cand=view_b.fp8_buffers(),
                        reduce_results=True,
                        mixes_slot=1,
                    )
                    ev_comm_done[1].record(comm_stream)
                l0_a_needs_wait = True
                l0_b_needs_wait = True
            else:
                mhc_set_tbo_sm_budget(0, 0)
                res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = self._tbo_attn_entry(
                    l0,
                    hidden_states[:t_a],
                    None,
                    None,
                    None,
                    None,
                    out_bufs=view_a.slot(attn_slot),
                    fp8_bufs_cand=view_a.fp8_buffers(),
                    reduce_results=False,
                    mixes_slot=0,
                )
                res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = self._tbo_attn_entry(
                    l0,
                    hidden_states[t_a:],
                    None,
                    None,
                    None,
                    None,
                    out_bufs=view_b.slot(attn_slot),
                    fp8_bufs_cand=view_b.fp8_buffers(),
                    reduce_results=False,
                    mixes_slot=1,
                )
                l0_a_needs_wait = False
                l0_b_needs_wait = False

            ffn_out_full: Any = None
            for idx in range(cut_layer):
                layer = self.layers[idx]
                # 1) Comp: L.attn(A)  ||  Comm: L.attn_entry(B)
                if idx > 0 or l0_a_needs_wait:
                    comp_stream.wait_event(ev_comm_done[0])
                    mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                else:
                    mhc_set_tbo_sm_budget(0, 0)
                attn_out_a = layer.attn(
                    pos_a, attn_in_a, meta_a, prequant_fp8=attn_fp8_a
                )
                self._record_tbo_stream(attn_out_a, comm_stream)
                ev_comp_done[0].record(comp_stream)

                # 2) Comm: L.ffn_entry(A) writing into full pool_full[ffn_slot][:t_a]
                mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[0])
                    res_a, post_a, rmix_a, _, pre_a, ffn_fp8_k128_a, ffn_fp8_tok_a = (
                        self._tbo_ffn_entry(
                            layer,
                            attn_out_a,
                            res_a,
                            pre_a,
                            post_a,
                            rmix_a,
                            out_bufs=view_a.slot(ffn_slot),
                            fp8_k128_cand=None,
                            fp8_tok_cand=view_a.fp8_tok_buffers(),
                            mixes_slot=0,
                        )
                    )
                    ev_comm_done[0].record(comm_stream)

                # 3) Comp: L.attn(B)  ||  Comm: L.ffn_entry(A)
                if idx > 0 or l0_b_needs_wait:
                    comp_stream.wait_event(ev_comm_done[1])
                attn_out_b = layer.attn(
                    pos_b, attn_in_b, meta_b, prequant_fp8=attn_fp8_b
                )
                self._record_tbo_stream(attn_out_b, comm_stream)
                ev_comp_done[1].record(comp_stream)

                # 4) Comm: L.ffn_entry(B) (un-overlapped -> full SMs, writes pool_full[ffn_slot][t_a:])
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_comp_done[1])
                    mhc_set_tbo_sm_budget(0, 0)
                    res_b, post_b, rmix_b, _, pre_b, ffn_fp8_k128_b, ffn_fp8_tok_b = (
                        self._tbo_ffn_entry(
                            layer,
                            attn_out_b,
                            res_b,
                            pre_b,
                            post_b,
                            rmix_b,
                            out_bufs=view_b.slot(ffn_slot),
                            fp8_k128_cand=None,
                            fp8_tok_cand=view_b.fp8_tok_buffers(),
                            mixes_slot=1,
                        )
                    )
                    ev_comm_done[1].record(comm_stream)

                # 5) Comp: Single 1xT MoE pass on FULL 132 SMs (ZERO MoE weight re-read, ZERO concat!)
                comp_stream.wait_event(ev_comm_done[1])
                mhc_set_tbo_sm_budget(0, 0)
                full_ffn_in = pool_full._normed[ffn_slot]
                full_fp8_tok = (
                    pool_full.fp8_tok_buffers()
                    if (ffn_fp8_tok_a is not None and ffn_fp8_tok_b is not None)
                    else None
                )
                full_fp8_k128 = (
                    full_fp8_tok
                    if (
                        full_fp8_tok is not None
                        and ffn_fp8_k128_a is not None
                        and ffn_fp8_k128_b is not None
                    )
                    else None
                )
                allow_unc = _can_next_comb(idx)
                ffn_out_full = self._tbo_ffn_compute(
                    layer,
                    full_ffn_in,
                    allow_uncombined_ffn=allow_unc,
                    ffn_fp8_k128=full_fp8_k128,
                    ffn_fp8_tok=full_fp8_tok,
                    image_mask=image_mask,
                )
                self._record_tbo_stream(ffn_out_full, comm_stream)
                ev_comp_done[0].record(comp_stream)

                # 6) Comm: (L+1).attn_entry(A) (uncapped) followed immediately by (L+1).attn_entry(B) (capped)
                ffn_a_view = self._slice_ffn_out(ffn_out_full, 0, t_a)
                ffn_b_view = self._slice_ffn_out(ffn_out_full, t_a, total_rows)
                if idx + 1 < cut_layer:
                    nxt_layer = self.layers[idx + 1]
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_comp_done[0])
                        nxt_engram_a, nxt_engram_b = _fetch_engram_slices(idx + 1)
                        mhc_set_tbo_sm_budget(0, 0)
                        res_a, post_a, rmix_a, attn_in_a, pre_a, attn_fp8_a = (
                            self._tbo_attn_entry(
                                nxt_layer,
                                ffn_a_view,
                                res_a,
                                post_a,
                                rmix_a,
                                pre_a,
                                out_bufs=view_a.slot(attn_slot),
                                fp8_bufs_cand=view_a.fp8_buffers(),
                                reduce_results=bool(nxt_layer.mhc_reduce_attn_entry),
                                engram_fused=nxt_engram_a,
                                mixes_slot=0,
                            )
                        )
                        ev_comm_done[0].record(comm_stream)
                        mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                        res_b, post_b, rmix_b, attn_in_b, pre_b, attn_fp8_b = (
                            self._tbo_attn_entry(
                                nxt_layer,
                                ffn_b_view,
                                res_b,
                                post_b,
                                rmix_b,
                                pre_b,
                                out_bufs=view_b.slot(attn_slot),
                                fp8_bufs_cand=view_b.fp8_buffers(),
                                reduce_results=bool(nxt_layer.mhc_reduce_attn_entry),
                                engram_fused=nxt_engram_b,
                                mixes_slot=1,
                            )
                        )
                        ev_comm_done[1].record(comm_stream)
                    if can_async_engram and idx == 1 and cut_layer > 14 and 14 in engram_set:
                        self.engram.launch_wkv_async(14)
                else:
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_comp_done[0])
                        mhc_set_tbo_sm_budget(0, 0)
                        mhc_set_mixes_slot(0)
                        comb_a = ffn_a_view if isinstance(ffn_a_view, tuple) else None
                        x_a = None if comb_a is not None else ffn_a_view
                        _, _, _, attn_in_20_a, _, _ = cut_layer_mod.mhc.attn_entry(
                            x_a,
                            res_a,
                            pre_a,
                            post_a,
                            rmix_a,
                            cut_layer_mod.attn_norm.weight,
                            cut_layer_mod.attn_norm.variance_epsilon,
                            engram_fn=None,
                            capture_previous_aux=False,
                            reduce_results=True,
                            mhc_comm_handle=cut_layer_mod.mhc_comm_handle,
                            split_mixes=False,
                            norm_only=True,
                            combine_inputs=comb_a,
                            reduced_y_spec=spec_a,
                        )
                        self._record_tbo_stream(attn_in_20_a, comp_stream)
                        ev_comm_done[0].record(comm_stream)
                        mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
                        mhc_set_mixes_slot(1)
                        comb_b = ffn_b_view if isinstance(ffn_b_view, tuple) else None
                        x_b = None if comb_b is not None else ffn_b_view
                        _, _, _, attn_in_20_b, _, _ = cut_layer_mod.mhc.attn_entry(
                            x_b,
                            res_b,
                            pre_b,
                            post_b,
                            rmix_b,
                            cut_layer_mod.attn_norm.weight,
                            cut_layer_mod.attn_norm.variance_epsilon,
                            engram_fn=None,
                            capture_previous_aux=False,
                            reduce_results=True,
                            mhc_comm_handle=cut_layer_mod.mhc_comm_handle,
                            split_mixes=False,
                            norm_only=True,
                            combine_inputs=comb_b,
                            reduced_y_spec=spec_b,
                        )
                        self._record_tbo_stream(attn_in_20_b, comp_stream)
                        ev_comm_done[1].record(comm_stream)

            # Epilogue: L20.forward_kv(A) || L20.norm_only(B), then L20.forward_kv(B).
            comp_stream.wait_event(ev_comm_done[0])
            mhc_set_tbo_sm_budget(reserve_sms, comm_ctas)
            cut_layer_mod.attn.forward_kv(pos_a, attn_in_20_a, meta_a)
            comp_stream.wait_event(ev_comm_done[1])
            mhc_set_tbo_sm_budget(0, 0)
            cut_layer_mod.attn.forward_kv(pos_b, attn_in_20_b, meta_b)
            mhc_sync_all_mixes()

            if not has_late:
                return None, None, None, None, None, False

            full_res = pool_full._res[ffn_slot]
            full_post = pool_full._post[ffn_slot]
            full_rmix = pool_full._res_mix[ffn_slot]
            full_pre = pool_full._pre[ffn_slot]
            l19_already_reduced = late_reduced_y is not None
            if contig_slice is not None:
                s_beg, s_end = contig_slice
                if s_beg == 0 and s_end == total_rows:
                    late_res, late_post, late_rmix, late_pre = (
                        full_res,
                        full_post,
                        full_rmix,
                        full_pre,
                    )
                    late_h = late_reduced_y if l19_already_reduced else ffn_out_full
                else:
                    late_res = full_res[s_beg:s_end]
                    late_post = full_post[s_beg:s_end]
                    late_rmix = full_rmix[s_beg:s_end]
                    late_pre = full_pre[s_beg:s_end]
                    late_h = (
                        late_reduced_y
                        if l19_already_reduced
                        else ffn_out_full[s_beg:s_end]
                    )
                    if engram_enabled:
                        self.engram.select_active_rows(late_idx)
            else:
                late_res = full_res.index_select(0, late_idx)
                late_post = full_post.index_select(0, late_idx)
                late_rmix = full_rmix.index_select(0, late_idx)
                late_pre = full_pre.index_select(0, late_idx)
                late_h = (
                    late_reduced_y
                    if l19_already_reduced
                    else ffn_out_full.index_select(0, late_idx)
                )
                if engram_enabled:
                    self.engram.select_active_rows(late_idx)
            return late_h, late_res, late_post, late_rmix, late_pre, l19_already_reduced
        finally:
            mhc_set_tbo_sm_budget(0, 0)
            mhc_set_mixes_slot(0)
            if mla_backend is not None and hasattr(mla_backend, "clear_step_views"):
                mla_backend.clear_step_views()

    @staticmethod
    def _row_ranges_intersect(
        a: Sequence[tuple[int, int]],
        b: Sequence[tuple[int, int]],
    ) -> bool:
        """Return True if any interval ``[s, e)`` in ``a`` intersects ``b``."""
        if not a or not b:
            return False
        a_sorted = sorted(a) if len(a) > 1 else a
        b_sorted = sorted(b) if len(b) > 1 else b
        i = j = 0
        na, nb = len(a_sorted), len(b_sorted)
        while i < na and j < nb:
            a0, a1 = a_sorted[i]
            b0, b1 = b_sorted[j]
            if a0 >= a1:
                i += 1
            elif b0 >= b1:
                j += 1
            elif a1 <= b0:
                i += 1
            elif b1 <= a0:
                j += 1
            else:
                return True
        return False

    def _forward_trunk_prefill_3stage(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        capture_dspark_aux: bool,
        apply_final_norm: bool = True,
        embed_already_reduced: bool = True,
        image_mask: torch.Tensor | None = None,
        image_row_ranges: Sequence[tuple[int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """3-stage Prefill: Early (0..cut KV) -> Late (pruned tail) -> DraftSeed."""
        plan = step_meta.prefill_plan
        assert plan is not None
        cut_layer = plan.cut_layer
        total_early_rows = int(hidden_states.shape[0])

        # Stage 1 (Early): layers 0 .. cut_layer - 1 over all T rows.
        use_split_mixes = hidden_states.is_cuda and ops.has_native_mhc()
        engram_enabled = self.engram.enabled
        engram_set = getattr(self, "_engram_layer_set", frozenset(self.cfg.engram_layer_ids))
        mhc_comm_handle = int(getattr(self, "_mhc_comm_handle", -1))
        target_aux_slot = getattr(self, "_target_aux_slot", None)
        if target_aux_slot is None:
            target_aux_slot = {
                lid: slot_idx
                for slot_idx, lid in enumerate(self.cfg.dspark_target_layer_ids)
            }
        can_async_engram = (
            engram_enabled
            and hidden_states.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and (
                get_tensor_model_parallel_world_size() <= 1
                or mhc_comm_handle >= 0
            )
        )
        if can_async_engram and cut_layer > 1 and 1 in engram_set:
            self.engram.launch_wkv_async(1)

        mla_backend = getattr(self, "mla_backend", None)
        can_junc_comb = mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        late_idx = plan.late_row_indices
        has_late = (
            late_idx.numel() > 0
            and plan.late_step_meta is not None
            and plan.late_positions is not None
        )
        cut_layer_mod = self.layers[cut_layer]
        # Fuse the cut-boundary reduction into
        # mhc_junction_tp_step(..., norm_only=True) inside L20.write_kv_only().
        use_mhc_cut_boundary = (
            mhc_comm_handle >= 0
            and isinstance(cut_layer_mod, KeelDeepSeekV41DecoderLayer)
            and cut_layer_mod.mhc_comm_handle >= 0
            and has_native_mhc_tp_norm_only()
        )
        use_l19_fused_late_reduce = (
            use_mhc_cut_boundary
            and has_late
            and has_native_mhc_tp_reduced_y()
            and os.environ.get("KEEL_DEEPSEEK_V41_L19_FUSED_REDUCE", "1") != "0"
        )

        # Stage-1 Two-Batch Overlap (TBO / Ping-Pong): overlaps TP4/TP8 AllReduce+mHC
        # on a dedicated SM-capped high-priority Comm stream with Compute.
        contig_slice = (
            self._resolve_contiguous_late_slice(plan, step_meta, total_early_rows)
            if has_late
            else None
        )
        tbo_res = self._try_stage1_tbo(
            hidden_states=hidden_states,
            positions=positions,
            step_meta=step_meta,
            plan=plan,
            cut_layer=cut_layer,
            embed_already_reduced=embed_already_reduced,
            image_mask=image_mask,
            use_split_mixes=use_split_mixes,
            engram_enabled=engram_enabled,
            engram_set=engram_set,
            can_async_engram=can_async_engram,
            mhc_comm_handle=mhc_comm_handle,
            can_junc_comb=can_junc_comb,
            has_late=has_late,
            use_mhc_cut_boundary=use_mhc_cut_boundary,
            use_l19_fused_late_reduce=use_l19_fused_late_reduce,
        )
        if tbo_res is not None:
            late_h_tbo, late_res_tbo, late_post_tbo, late_rmix_tbo, late_pre_tbo, l19_already_reduced = tbo_res
            if not has_late:
                return (
                    torch.empty(
                        (0, self.cfg.hidden_size),
                        dtype=hidden_states.dtype,
                        device=hidden_states.device,
                    ),
                    None,
                )
            assert (
                late_h_tbo is not None
                and late_res_tbo is not None
                and late_post_tbo is not None
                and late_rmix_tbo is not None
                and late_pre_tbo is not None
            )
            hidden_states = late_h_tbo
            residual = late_res_tbo
            post_mix = late_post_tbo
            res_mix = late_rmix_tbo
            pre_mix = late_pre_tbo
        else:
            if mla_backend is not None:
                self._prepare_trunk_mla_views(
                    step_meta, layer_start=0, layer_end=cut_layer, layer_group_override="early"
                )

            residual = post_mix = res_mix = pre_mix = None
            split_kw = {"split_mixes": True} if use_split_mixes else {}
            early_mhc_pool: MhcPingPongBuffers | None = (
                MhcPingPongBuffers(
                    total_early_rows,
                    hidden_states.device,
                    hidden_size=self.cfg.hidden_size,
                    hc_mult=self.cfg.hc_mult,
                    dtype=hidden_states.dtype,
                )
                if (
                    use_split_mixes
                    and total_early_rows > 0
                    and self.cfg.hidden_size == ops.HIDDEN_SIZE
                    and self.cfg.hc_mult == 4
                )
                else None
            )

            try:
                for idx in range(cut_layer):
                    layer = self.layers[idx]
                    if engram_enabled and idx in engram_set:
                        engram_fn, engram_fused = self._engram_args(idx)
                    else:
                        engram_fn = engram_fused = None
                    is_native_layer = isinstance(layer, KeelDeepSeekV41DecoderLayer)
                    # Cut boundary uses norm_only write_kv_only (skips full-T residual write
                    # & mhc_mixes at the cut boundary).
                    cut_reduce_kw: dict[str, Any] = {}
                    if idx == cut_layer - 1 and mhc_comm_handle >= 0 and is_native_layer:
                        if not use_mhc_cut_boundary:
                            cut_reduce_kw["reduce_ffn"] = True
                        elif can_junc_comb and (not has_late or use_l19_fused_late_reduce):
                            cut_reduce_kw["allow_uncombined_ffn"] = True
                    if idx == 0 and embed_already_reduced and is_native_layer:
                        cut_reduce_kw["reduce_attn_entry"] = False
                    if early_mhc_pool is not None and is_native_layer:
                        cut_reduce_kw["mhc_ping_pong"] = early_mhc_pool
                    if image_mask is not None and is_native_layer:
                        cut_reduce_kw["image_mask"] = image_mask
                    if is_native_layer and idx + 1 < cut_layer:
                        nxt = self.layers[idx + 1]
                        if (
                            can_junc_comb
                            and isinstance(nxt, KeelDeepSeekV41DecoderLayer)
                            and nxt.mhc_comm_handle >= 0
                            and nxt.mhc_reduce_attn_entry
                        ):
                            cut_reduce_kw["allow_uncombined_ffn"] = True
                    if isinstance(hidden_states, tuple):
                        cur_x = None
                        cut_reduce_kw["combine_inputs"] = hidden_states
                    else:
                        cur_x = hidden_states
                    if engram_fused is not None:
                        hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                            cur_x,
                            positions,
                            step_meta,
                            pre_mix=pre_mix,
                            post_mix=post_mix,
                            res_mix=res_mix,
                            residual=residual,
                            engram_fn=engram_fn,
                            engram_fused=engram_fused,
                            capture_previous_aux=False,
                            **cut_reduce_kw,
                            **split_kw,
                        )
                    else:
                        hidden_states, residual, post_mix, res_mix, pre_mix, _ = layer(
                            cur_x,
                            positions,
                            step_meta,
                            pre_mix=pre_mix,
                            post_mix=post_mix,
                            res_mix=res_mix,
                            residual=residual,
                            engram_fn=engram_fn,
                            capture_previous_aux=False,
                            **cut_reduce_kw,
                            **split_kw,
                        )
                    if can_async_engram and idx == 1 and cut_layer > 14 and 14 in engram_set:
                        self.engram.launch_wkv_async(14)
            finally:
                if mla_backend is not None and hasattr(mla_backend, "clear_step_views"):
                    mla_backend.clear_step_views()

            assert residual is not None and post_mix is not None
            assert res_mix is not None and pre_mix is not None

            # Join side-stream hc_mixes before cut_layer KV write and Stage 2 gather.
            if use_split_mixes:
                ops.mhc_sync_mixes()

            late_reduced_y: torch.Tensor | None = None
            reduced_y_spec: tuple[torch.Tensor, torch.Tensor | None, int, int] | None = None
            if use_l19_fused_late_reduce:
                late_rows_cnt = int(late_idx.numel())
                late_reduced_y = torch.empty(
                    (late_rows_cnt, self.cfg.hidden_size),
                    dtype=residual.dtype,
                    device=residual.device,
                )
                if contig_slice is not None:
                    reduced_y_spec = (late_reduced_y, None, int(contig_slice[0]), int(contig_slice[1]))
                else:
                    row_map = torch.full(
                        (total_early_rows,), -1, dtype=torch.int32, device=residual.device
                    )
                    row_map.scatter_(
                        0,
                        late_idx.to(torch.int64),
                        torch.arange(late_rows_cnt, dtype=torch.int32, device=residual.device),
                    )
                    reduced_y_spec = (late_reduced_y, row_map, 0, 0)

            # Cut layer long-KV-only write over all T rows (populates C1/C2 NVFP4 + Indexer K;
            # cut-layer SWA belongs strictly to Stage 2).
            if use_mhc_cut_boundary:
                if isinstance(hidden_states, tuple):
                    cut_layer_mod.write_kv_only(
                        None,
                        positions,
                        step_meta,
                        pre_mix=pre_mix,
                        post_mix=post_mix,
                        res_mix=res_mix,
                        residual=residual,
                        reduce_results=True,
                        combine_inputs=hidden_states,
                        reduced_y_spec=reduced_y_spec,
                    )
                else:
                    cut_layer_mod.write_kv_only(
                        hidden_states,
                        positions,
                        step_meta,
                        pre_mix=pre_mix,
                        post_mix=post_mix,
                        res_mix=res_mix,
                        residual=residual,
                        reduce_results=True,
                        reduced_y_spec=reduced_y_spec,
                    )
            else:
                cut_layer_mod.write_kv_only(
                    hidden_states,
                    positions,
                    step_meta,
                    pre_mix=pre_mix,
                    post_mix=post_mix,
                    res_mix=res_mix,
                    residual=residual,
                )

            # Stage 2 (Late): gather to late_row_indices (empty for Early-only chunks).
            if not has_late:
                return (
                    torch.empty(
                        (0, self.cfg.hidden_size),
                        dtype=residual.dtype,
                        device=residual.device,
                    ),
                    None,
                )

            l19_already_reduced = late_reduced_y is not None
            if l19_already_reduced:
                hidden_states = late_reduced_y
            # Zero-copy contiguous slice when late_row_indices is a single suffix/range slice
            # (covers 100% of single-request Tail-Full and single-tail mixed batches).
            if contig_slice is not None:
                s_beg, s_end = contig_slice
                if not (s_beg == 0 and s_end == total_early_rows):
                    if not l19_already_reduced:
                        hidden_states = hidden_states[s_beg:s_end]
                    residual = residual[s_beg:s_end]
                    post_mix = post_mix[s_beg:s_end]
                    res_mix = res_mix[s_beg:s_end]
                    pre_mix = pre_mix[s_beg:s_end]
                    if engram_enabled:
                        self.engram.select_active_rows(late_idx)
            else:
                if not l19_already_reduced:
                    hidden_states = hidden_states.index_select(0, late_idx)
                residual = residual.index_select(0, late_idx)
                post_mix = post_mix.index_select(0, late_idx)
                res_mix = res_mix.index_select(0, late_idx)
                pre_mix = pre_mix.index_select(0, late_idx)
                if engram_enabled:
                    self.engram.select_active_rows(late_idx)

        stage2_cut_boundary = use_mhc_cut_boundary and not l19_already_reduced
        split_kw = {"split_mixes": True} if use_split_mixes else {}

        late_meta = plan.late_step_meta
        late_positions = plan.late_positions
        assert late_meta is not None and late_positions is not None
        late_rows = int(residual.shape[0])
        late_image_mask: torch.Tensor | None = None
        if image_mask is not None:
            if image_row_ranges is not None:
                late_ranges = plan.late_row_ranges or (
                    (contig_slice,) if contig_slice is not None else ()
                )
                has_late_image = (
                    self._row_ranges_intersect(image_row_ranges, late_ranges)
                    if late_ranges
                    else True
                )
            else:
                has_late_image = True
            if has_late_image:
                if contig_slice is not None:
                    late_image_mask = image_mask[contig_slice[0] : contig_slice[1]]
                else:
                    late_image_mask = image_mask.index_select(0, late_idx)

        # Stage-2 + Stage-3 CUDA Graph fast path (eliminates ~850 Python/CUDA launches
        # across L20..39 + DraftSeed on packed short-incremental Prefill steps).
        stage2_runner = getattr(self, "_stage2_graph_runner", None)
        if stage2_runner is not None:
            cg_res = stage2_runner.try_run(
                hidden_states=hidden_states,
                residual=residual,
                post_mix=post_mix,
                res_mix=res_mix,
                pre_mix=pre_mix,
                late_positions=late_positions,
                late_meta=late_meta,
                plan=plan,
                cut_layer=cut_layer,
                capture_dspark_aux=capture_dspark_aux,
                apply_final_norm=apply_final_norm,
                use_split_mixes=use_split_mixes,
                use_mhc_cut_boundary=stage2_cut_boundary,
                late_image_mask=late_image_mask,
                engram_enabled=engram_enabled,
                engram_set=engram_set,
                target_aux_slot=target_aux_slot,
                decoder_layer_cls=KeelDeepSeekV41DecoderLayer,
            )
            if cg_res is not None:
                return cg_res

        dspark_aux_buf: torch.Tensor | None = None
        if capture_dspark_aux and self._target_aux_set:
            dspark_aux_buf = torch.empty(
                (
                    late_rows,
                    len(self.cfg.dspark_target_layer_ids) * self.cfg.hidden_size,
                ),
                dtype=residual.dtype,
                device=residual.device,
            )

        # Switch vLLM forward_context to Late indexer metadata so layers 20..39
        # see exact T_late query lengths and causal bounds on long contexts (>512).
        from contextlib import nullcontext

        if late_meta.indexer_metadata_by_source and self.vllm_config is not None:
            from vllm.forward_context import set_forward_context

            late_indexer_attn_meta = {
                f"layers.{src_lid}.attn.indexer.k_cache": meta
                for src_lid, meta in late_meta.indexer_metadata_by_source.items()
            }
            late_ctx = set_forward_context(
                attn_metadata=late_indexer_attn_meta,
                vllm_config=self.vllm_config,
            )
        else:
            late_ctx = nullcontext()

        if mla_backend is not None:
            self._prepare_trunk_mla_views(
                late_meta,
                layer_start=cut_layer,
                layer_end=len(self.layers),
                layer_group_override="late",
            )

        hidden_size = self.cfg.hidden_size
        late_mhc_pool: MhcPingPongBuffers | None = (
            MhcPingPongBuffers(
                late_rows,
                residual.device,
                hidden_size=hidden_size,
                hc_mult=self.cfg.hc_mult,
                dtype=residual.dtype,
            )
            if (
                use_split_mixes
                and late_rows > 0
                and hidden_size == ops.HIDDEN_SIZE
                and self.cfg.hc_mult == 4
            )
            else None
        )
        reduce_final = mhc_comm_handle >= 0 and not getattr(
            getattr(self.layers[-1], "ffn", None), "reduce_results", True
        )
        can_fc_comb = reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        with late_ctx:
            try:
                num_total = len(self.layers)
                for idx in range(cut_layer, num_total):
                    layer = self.layers[idx]
                    aux_slot = target_aux_slot.get(idx) if dspark_aux_buf is not None else None
                    aux_view = (
                        dspark_aux_buf[
                            :,
                            aux_slot * hidden_size : (aux_slot + 1) * hidden_size,
                        ]
                        if aux_slot is not None and dspark_aux_buf is not None
                        else None
                    )
                    if engram_enabled and idx in engram_set:
                        engram_fn, engram_fused = self._engram_args(idx)
                    else:
                        engram_fn = engram_fused = None
                    is_native_layer = isinstance(layer, KeelDeepSeekV41DecoderLayer)
                    aux_kw = {"aux_out": aux_view} if aux_view is not None and is_native_layer else {}
                    cut_attn_kw: dict[str, Any] = (
                        {"reduce_attn_entry": False}
                        if (
                            idx == cut_layer
                            and mhc_comm_handle >= 0
                            and is_native_layer
                            and not stage2_cut_boundary
                        )
                        else {}
                    )
                    if late_mhc_pool is not None and is_native_layer:
                        cut_attn_kw["mhc_ping_pong"] = late_mhc_pool
                    if late_image_mask is not None and is_native_layer:
                        cut_attn_kw["image_mask"] = late_image_mask
                    if is_native_layer:
                        if idx + 1 < num_total:
                            nxt = self.layers[idx + 1]
                            if (
                                can_junc_comb
                                and isinstance(nxt, KeelDeepSeekV41DecoderLayer)
                                and nxt.mhc_comm_handle >= 0
                                and nxt.mhc_reduce_attn_entry
                            ):
                                cut_attn_kw["allow_uncombined_ffn"] = True
                        elif can_fc_comb:
                            cut_attn_kw["allow_uncombined_ffn"] = True
                    if isinstance(hidden_states, tuple):
                        cur_x = None
                        cut_attn_kw["combine_inputs"] = hidden_states
                    else:
                        cur_x = hidden_states
                    if engram_fused is not None:
                        hidden_states, residual, post_mix, res_mix, pre_mix, prev_aux = layer(
                            cur_x,
                            late_positions,
                            late_meta,
                            pre_mix=pre_mix,
                            post_mix=post_mix,
                            res_mix=res_mix,
                            residual=residual,
                            engram_fn=engram_fn,
                            engram_fused=engram_fused,
                            capture_previous_aux=(aux_view is not None),
                            skip_long_kv_write=(idx == cut_layer),
                            **aux_kw,
                            **cut_attn_kw,
                            **split_kw,
                        )
                    else:
                        hidden_states, residual, post_mix, res_mix, pre_mix, prev_aux = layer(
                            cur_x,
                            late_positions,
                            late_meta,
                            pre_mix=pre_mix,
                            post_mix=post_mix,
                            res_mix=res_mix,
                            residual=residual,
                            engram_fn=engram_fn,
                            capture_previous_aux=(aux_view is not None),
                            skip_long_kv_write=(idx == cut_layer),
                            **aux_kw,
                            **cut_attn_kw,
                            **split_kw,
                        )
                    if aux_view is not None and not aux_kw and prev_aux is not None:
                        aux_view.copy_(prev_aux)
            finally:
                if mla_backend is not None and hasattr(mla_backend, "clear_step_views"):
                    mla_backend.clear_step_views()

            last_slot = (
                target_aux_slot.get(self.cfg.num_hidden_layers)
                if dspark_aux_buf is not None
                else None
            )
            last_aux_view = (
                dspark_aux_buf[
                    :,
                    last_slot * hidden_size : (last_slot + 1) * hidden_size,
                ]
                if last_slot is not None and dspark_aux_buf is not None
                else None
            )
            final_comb = hidden_states if isinstance(hidden_states, tuple) else None
            final_x = None if final_comb is not None else hidden_states
            if last_aux_view is not None and isinstance(self.layers[-1], KeelDeepSeekV41DecoderLayer):
                collapsed, _ = mhc_final_collapse(
                    final_x,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    capture_aux=True,
                    aux_out=last_aux_view,
                    reduce_results=reduce_final,
                    mhc_comm_handle=mhc_comm_handle,
                    combine_inputs=final_comb,
                )
            elif reduce_final:
                collapsed, last_aux = mhc_final_collapse(
                    final_x,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    capture_aux=(last_aux_view is not None),
                    reduce_results=True,
                    mhc_comm_handle=mhc_comm_handle,
                    combine_inputs=final_comb,
                )
                if last_aux_view is not None and last_aux is not None:
                    last_aux_view.copy_(last_aux)
            else:
                fc_kw = {"combine_inputs": final_comb} if final_comb is not None else {}
                collapsed, last_aux = mhc_final_collapse(
                    final_x,
                    residual,
                    post_mix,
                    res_mix,
                    pre_mix,
                    capture_aux=(last_aux_view is not None),
                    **fc_kw,
                )
                if last_aux_view is not None and last_aux is not None:
                    last_aux_view.copy_(last_aux)

            out = self.norm(collapsed) if apply_final_norm else collapsed
            dspark_aux = dspark_aux_buf

            # Stage 3 (DraftSeed): unified with Stage 2 when seed_from == late_from
            # (zero index_select copy and no graph split); slices only on custom override.
            if (
                self.draft is not None
                and dspark_aux is not None
                and plan.draft_seed_positions is not None
                and plan.draft_seed_req_slot_ids is not None
                and plan.draft_seed_row_requests is not None
                and plan.draft_seed_positions.numel() > 0
            ):
                seed_positions = plan.draft_seed_positions
                seed_row_requests = plan.draft_seed_row_requests
                if plan.draft_seed_matches_late or plan.draft_seed_late_indices is None:
                    seed_aux = dspark_aux
                else:
                    seed_aux = dspark_aux.index_select(0, plan.draft_seed_late_indices)
                main_x = self.draft.combine_target_aux(seed_aux)
                self.draft.seed_context_kv_planar(
                    main_x,
                    seed_positions,
                    plan.draft_seed_req_slot_ids,
                    seed_row_requests,
                    req_min_write_pos=plan.draft_seed_min_write_pos,
                )
                spans = plan.draft_seed_spans
                if spans:
                    if hasattr(self.workspace, "advance_swa_ranges_batch"):
                        if (
                            plan.draft_seed_matches_late
                            and late_meta is not None
                            and late_meta.swa_metadata.seq_lens is not None
                        ):
                            late_swa = late_meta.swa_metadata
                            self.workspace.advance_swa_ranges_batch(
                                late_swa.req_slot_ids,
                                late_swa.committed_tokens,
                                late_swa.seq_lens,
                                groups=("draft",),
                                device_req_count=late_swa.device_requests,
                            )
                        else:
                            dev = out.device
                            n_sp = len(spans)
                            fe_t = torch.tensor(
                                [f for _, f, _ in spans] + [e for _, _, e in spans],
                                dtype=torch.int32,
                                device=dev,
                            )
                            self.workspace.advance_swa_ranges_batch(
                                plan.draft_seed_req_slot_ids,
                                fe_t[:n_sp],
                                fe_t[n_sp:],
                                groups=("draft",),
                            )
                    else:
                        for slot, seed_first_pos, seed_end_pos in spans:
                            _advance_workspace_swa_range(
                                self.workspace, slot, "draft", seed_first_pos, seed_end_pos
                            )

        return out, dspark_aux

    def _native_bf16_lm_head_weight(self, hidden: torch.Tensor) -> torch.Tensor | None:
        """Return ``lm_head.weight`` if ``hidden`` is eligible for native SM90a BF16 LM Head."""
        qm = getattr(self.lm_head, "quant_method", None)
        weight = getattr(self.lm_head, "weight", None)
        if (
            hidden.is_cuda
            and hidden.dtype == torch.bfloat16
            and hidden.ndim == 2
            and hidden.shape[1] == ops.HIDDEN_SIZE
            and weight is not None
            and weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.shape[1] == ops.HIDDEN_SIZE
            and weight.shape[0] % 4 == 0
            and getattr(self.lm_head, "bias", None) is None
            and (
                qm is None
                or type(qm).__name__
                in ("UnquantizedLinearMethod", "UnquantizedEmbeddingMethod")
            )
        ):
            return weight
        return None

    def compute_sharded_logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        """Compute local-rank sharded FP32 logits ``[T, W]`` without full-vocab all-gather."""
        if normed_hidden.shape[0] == 0:
            local_w = self.lm_head.weight.shape[0]
            return torch.empty(
                (0, local_w), dtype=torch.float32, device=normed_hidden.device
            )
        weight = self._native_bf16_lm_head_weight(normed_hidden)
        if weight is not None:
            if ops.has_native_lm_head_forward():
                return ops.lm_head_forward(normed_hidden, weight)
            if 1 <= normed_hidden.shape[0] <= 32 and ops.has_native_lm_head_small_t():
                return ops.lm_head_small_t(normed_hidden, weight)
            return torch.mm(
                normed_hidden.contiguous(), weight.t(), out_dtype=torch.float32
            )
        qm = getattr(self.lm_head, "quant_method", None)
        if qm is not None and hasattr(qm, "apply"):
            local_logits = qm.apply(self.lm_head, normed_hidden)
        else:
            local_logits = F.linear(normed_hidden, self.lm_head.weight)
        return local_logits.float().contiguous()

    def compute_sharded_logits_from_hidden(self, collapsed_hidden: torch.Tensor) -> torch.Tensor:
        """Compute local-rank sharded FP32 logits ``[T, W]`` directly from pre-norm hidden states."""
        if collapsed_hidden.shape[0] == 0:
            local_w = self.lm_head.weight.shape[0]
            return torch.empty(
                (0, local_w), dtype=torch.float32, device=collapsed_hidden.device
            )
        weight = self._native_bf16_lm_head_weight(collapsed_hidden)
        norm_w = getattr(self.norm, "weight", None)
        norm_eps = getattr(self.norm, "variance_epsilon", None)
        if (
            weight is not None
            and 1 <= collapsed_hidden.shape[0] <= 2048
            and norm_w is not None
            and norm_w.is_cuda
            and norm_w.dtype == torch.bfloat16
            and norm_w.numel() == ops.HIDDEN_SIZE
            and norm_eps is not None
            and ops.has_native_rmsnorm_lm_head()
        ):
            return ops.rmsnorm_lm_head(
                collapsed_hidden, norm_w, float(norm_eps), weight
            )
        return self.compute_sharded_logits(self.norm(collapsed_hidden))

    def compute_sharded_greedy_argmax(
        self,
        normed_hidden: torch.Tensor,
        *,
        vocab_begin: int = 0,
        banned_bitmask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local-rank greedy ``(max_vals [T] fp32, global_ids [T] int32)`` skipping logit writeback."""
        t = normed_hidden.shape[0]
        if t == 0:
            return (
                torch.empty((0,), dtype=torch.float32, device=normed_hidden.device),
                torch.empty((0,), dtype=torch.int32, device=normed_hidden.device),
            )
        weight = self._native_bf16_lm_head_weight(normed_hidden)
        if weight is not None and t <= 2048 and ops.has_native_lm_head_local_argmax():
            return ops.lm_head_local_argmax(
                normed_hidden,
                weight,
                vocab_begin=vocab_begin,
                banned_bitmask=banned_bitmask,
            )
        logits = self.compute_sharded_logits(normed_hidden)
        if banned_bitmask is not None:
            logits = ops._apply_banned_bitmask_to_logits(
                logits, banned_bitmask, vocab_begin=vocab_begin
            )
        vals, local_ids = logits.max(dim=-1)
        return vals, local_ids.to(torch.int32) + int(vocab_begin)

    def compute_sharded_greedy_argmax_from_hidden(
        self,
        collapsed_hidden: torch.Tensor,
        *,
        vocab_begin: int = 0,
        banned_bitmask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute local-rank greedy ``(max_vals, global_ids)`` directly from pre-norm hidden states."""
        t = collapsed_hidden.shape[0]
        if t == 0:
            return (
                torch.empty((0,), dtype=torch.float32, device=collapsed_hidden.device),
                torch.empty((0,), dtype=torch.int32, device=collapsed_hidden.device),
            )
        weight = self._native_bf16_lm_head_weight(collapsed_hidden)
        norm_w = getattr(self.norm, "weight", None)
        norm_eps = getattr(self.norm, "variance_epsilon", None)
        if (
            weight is not None
            and t <= 2048
            and norm_w is not None
            and norm_w.is_cuda
            and norm_w.dtype == torch.bfloat16
            and norm_w.numel() == ops.HIDDEN_SIZE
            and norm_eps is not None
            and ops.has_native_rmsnorm_lm_head_local_argmax()
        ):
            return ops.rmsnorm_lm_head_local_argmax(
                collapsed_hidden,
                norm_w,
                float(norm_eps),
                weight,
                vocab_begin=vocab_begin,
                banned_bitmask=banned_bitmask,
            )
        return self.compute_sharded_greedy_argmax(
            self.norm(collapsed_hidden),
            vocab_begin=vocab_begin,
            banned_bitmask=banned_bitmask,
        )

    def compute_logits(self, normed_hidden: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, normed_hidden)

    @staticmethod
    def _pad_shared_expert(
        weight_block_size: tuple[int, int],
        name: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        step = 1 if name.endswith(("weight_scale_inv", "weight_scale")) else weight_block_size[0]
        dim = 1 if ".down_proj." in name else 0
        mult = get_tensor_model_parallel_world_size() * step
        pad = cdiv(tensor.shape[dim], mult) * mult - tensor.shape[dim]
        if pad == 0:
            return tensor
        pad_shape = list(tensor.shape)
        pad_shape[dim] = pad
        return torch.cat([tensor, tensor.new_zeros(pad_shape)], dim=dim)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load safetensors weights for main trunk (+ optional DSpark mtp.* layers)."""
        stacked_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        mapper = make_checkpoint_mapper(self.cfg)

        main_expert_map = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.cfg.n_routed_experts,
            num_redundant_experts=0,
        )
        draft_expert_map = (
            fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.cfg.dspark_n_routed_experts,
                num_redundant_experts=0,
            )
            if self.draft is not None
            else []
        )
        main_exp_by_key = {
            weight_name: (param_name, expert_id, shard_id)
            for param_name, weight_name, expert_id, shard_id in main_expert_map
        }
        draft_exp_by_key = {
            weight_name: (param_name, expert_id, shard_id)
            for param_name, weight_name, expert_id, shard_id in draft_expert_map
        }
        expert_weight_re = re.compile(r"experts\.\d+\.w[123]\.")
        expert_scale_suffix = (
            ".weight_scale" if self.cfg.expert_dtype == "fp4" else ".weight_scale_inv"
        )

        # Normalize mtp.* prefixes to draft.* before applying standard mapper.
        # Each mtp.{i}.attn.wkv.* weight is also duplicated into draft.context_wkv_proj.*
        # (shard i) to mirror vLLM's fused target-context KV seeding projection.
        def _iter_remapped():
            for raw_name, tensor in weights:
                # Fast path for the ~94k routed expert tensors (avoids per-key regex mapper).
                if ".ffn.experts." in raw_name:
                    if raw_name.startswith("mtp."):
                        if self.draft is None:
                            continue
                        remapped = self._remap_draft_name(raw_name)
                        if remapped is not None:
                            yield remapped, tensor, None
                    else:
                        if raw_name.endswith(".scale"):
                            yield raw_name[:-6] + expert_scale_suffix, tensor, None
                        else:
                            yield raw_name, tensor, None
                    continue
                if raw_name.startswith(("vision.", "aligner.", "image_")):
                    if self.vision is None:
                        continue
                    yield f"vision.{raw_name}", tensor, None
                    continue
                if raw_name.startswith("mtp."):
                    if self.draft is None:
                        continue
                    remapped = self._remap_draft_name(raw_name)
                    if remapped is None:
                        continue
                    yield remapped, tensor, None
                    m_wkv = re.match(r"^mtp\.(\d+)\.attn\.wkv\.(.+)$", raw_name)
                    if m_wkv is not None:
                        shard_i = int(m_wkv.group(1))
                        if shard_i < self.cfg.num_draft_layers:
                            suffix = m_wkv.group(2)
                            if suffix == "scale":
                                suffix = _linear_scale_param_name(self.cfg)
                            yield f"draft.context_wkv_proj.{suffix}", tensor, shard_i
                    continue
                # Route GPU-only Engram fusion weights (wkv/q_weight/k_weight) to
                # self.engram_modules.<layer_id>.*, skipping giant engram.embed.* tables
                # owned exclusively by the node-wide keel-engram-host process.
                m_eng = re.match(r"^layers\.(\d+)\.engram\.(.+)$", raw_name)
                if m_eng is not None:
                    lid, rest = m_eng.group(1), m_eng.group(2)
                    if rest.startswith("embed."):
                        continue
                    if rest.endswith(".scale"):
                        rest = rest[: -len(".scale")] + "." + _linear_scale_param_name(self.cfg)
                    yield f"engram_modules.{lid}.{rest}", tensor, None
                    continue
                for mapped_name, t in mapper.apply([(raw_name, tensor)]):
                    yield mapped_name, t, None

        for name, weight, explicit_shard_id in _iter_remapped():
            if explicit_shard_id is not None:
                if name in params_dict:
                    param = params_dict[name]
                    param.weight_loader(param, weight, explicit_shard_id)
                    loaded.add(name)
                continue

            if ".shared_experts." in name:
                weight = self._pad_shared_expert(self.cfg.weight_block_size, name, weight)

            # Stacked linear projections (non-expert, layer-scoped so markov_w1/w2 never match).
            is_layer_weight = name.startswith(("layers.", "draft.layers."))
            if is_layer_weight and ".experts." not in name:
                matched_stack = False
                for param_name, ckpt_name, shard_id in stacked_mapping:
                    if ckpt_name in name:
                        target = name.replace(ckpt_name, param_name)
                        if target in params_dict:
                            param = params_dict[target]
                            param.weight_loader(param, weight, shard_id)
                            loaded.add(target)
                            matched_stack = True
                            break
                if matched_stack:
                    continue

            # Routed experts (E8M0 scales must be viewed as raw uint8 to preserve exponents)
            if ".experts." in name:
                if "weight_scale" in name and weight.dtype == torch.float8_e8m0fnu:
                    weight = weight.view(torch.uint8)
                exp_by_key = draft_exp_by_key if name.startswith("draft.") else main_exp_by_key
                m_exp = expert_weight_re.search(name)
                if m_exp is not None:
                    entry = exp_by_key.get(m_exp.group(0))
                    if entry is not None:
                        param_name, expert_id, shard_id = entry
                        target = name[: m_exp.start()] + param_name + name[m_exp.end() :]
                        param = params_dict.get(target)
                        if param is not None and param.weight_loader(
                            param,
                            weight,
                            target,
                            shard_id=shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        ):
                            loaded.add(target)
                continue

            if name in params_dict:
                param = params_dict[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, weight)
                loaded.add(name)

        # Finalize layer 0 mHC broadcast weights for trunk and draft after loading.
        if len(self.layers) > 0:
            self.layers[0].mhc.finalize_broadcast_weights()
        if self.draft is not None and len(self.draft.layers) > 0:
            self.draft.layers[0].mhc.finalize_broadcast_weights()
        if self.draft is not None and hasattr(self.draft, "mark_confidence_head_loaded"):
            self.draft.mark_confidence_head_loaded(loaded)
        return loaded

    def snapshot_small_t_fp8_weights(self) -> None:
        """Retain row-major FP8 snapshots on dense projections and pack B1 routed experts if enabled."""
        pack_mhc_f16 = os.environ.get("KEEL_DEEPSEEK_V41_MHC_FP16_FN", "0") == "1"
        all_layers = list(self.layers) + (
            list(self.draft.layers) if self.draft is not None else []
        )
        max_rows = int(getattr(self.workspace, "max_batch_tokens", 512))
        for layer in all_layers:
            layer.attn.snapshot_small_t_fp8_weights()
            ffn = getattr(layer, "ffn", None)
            se = getattr(ffn, "shared_experts", None)
            if se is not None and hasattr(se, "snapshot_small_t_fp8_weights"):
                se.snapshot_small_t_fp8_weights()
            if ffn is not None and hasattr(ffn, "prepare_fp4_weights"):
                # Pre-size FP4 High-T scratch to full max_batch_tokens (capped at 16384) so
                # hybrid/Prefill steps after CUDA Graph capture never trigger buffer growth.
                ffn.prepare_fp4_weights(max_rows=min(max(max_rows, 512), 16384))
            mhc_mod = getattr(layer, "mhc", None)
            if mhc_mod is not None:
                if hasattr(mhc_mod, "prepare_bf16_split_weights"):
                    mhc_mod.prepare_bf16_split_weights()
                if pack_mhc_f16 and hasattr(mhc_mod, "prepare_packed_weights"):
                    mhc_mod.prepare_packed_weights()
        if self.draft is not None and hasattr(self.draft, "snapshot_small_t_fp8_weights"):
            self.draft.snapshot_small_t_fp8_weights()
        if self.engram.enabled:
            self.engram.snapshot_small_t_fp8_weights()
            self.engram.prepare_fused_weights()
        if self.workspace.device.type == "cuda":
            ops.mhc_prepare()
            ops.lm_head_prepare()

    def prepare_prefill_bf16_attn_proj(self) -> None:
        """Pre-dequantize wq_b/wo_a/wo_b to BF16 across trunk layers (Prefill-only option)."""
        for layer in self.layers:
            layer.attn.prepare_prefill_bf16_attn_proj()

    def _remap_draft_name(self, raw_name: str) -> str | None:
        """Map ``mtp.{i}.*`` checkpoint names onto ``draft.*`` module paths."""
        linear_scale = _linear_scale_param_name(self.cfg)
        m_layer = re.match(r"^mtp\.(\d+)\.(.+)$", raw_name)
        if m_layer is None:
            return None
        idx, rest = m_layer.group(1), m_layer.group(2)

        if rest.startswith("confidence_head.") and (
            self.draft is None or self.draft.confidence_head is None
        ):
            return None

        if rest.startswith("markov_head.embed."):
            out = "draft.markov_head.markov_w1." + rest[len("markov_head.embed.") :]
        elif rest.startswith("markov_head.head."):
            out = "draft.markov_head.markov_w2." + rest[len("markov_head.head.") :]
        elif rest.startswith(
            ("main_proj.", "main_norm.", "norm.", "markov_head.", "confidence_head.")
        ):
            out = f"draft.{rest}"
        else:
            out = f"draft.layers.{idx}.{rest}"

        out = re.sub(
            r"(draft\.layers\.\d+)\.(hc_(?:attn|ffn)_(?:fn|base|scale))$",
            r"\1.mhc.\2",
            out,
        )
        out = out.replace(".shared_experts.w2", ".shared_experts.down_proj")
        out = out.replace(".ffn.gate.bias", ".ffn.gate.e_score_correction_bias")
        if self.cfg.expert_dtype == "fp4":
            out = re.sub(r"(\.experts\.\d+\.w[123])\.scale$", r"\1.weight_scale", out)
        else:
            out = re.sub(r"(\.experts\.\d+\.w[123])\.scale$", r"\1.weight_scale_inv", out)
        if out.endswith(".scale"):
            out = out[: -len(".scale")] + f".{linear_scale}"
        return out


def _should_read_checkpoint_key(
    key: str,
    *,
    include_draft: bool,
    include_vision: bool,
    include_confidence_head: bool,
) -> bool:
    """Filter out giant host-only or disabled submodel tensors before reading from disk."""
    if ".engram.embed." in key:
        return False
    if not include_vision:
        if key.startswith(("vision.", "aligner.", "image_")) or key.endswith(".bias_vl"):
            return False
    if key.startswith("mtp."):
        if not include_draft:
            return False
        if not include_confidence_head and ".confidence_head." in key:
            return False
    return True


def iter_safetensors_weights(
    model_dir: str | Path,
    *,
    include_draft: bool = True,
    include_vision: bool = False,
    include_confidence_head: bool = False,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Stream needed weights from safetensors shards in ``model_dir``.

    Uses ``model.safetensors.index.json`` when present to skip shards that contain
    only filtered-out weights (such as host-owned ``engram.embed.*`` tables).
    """
    import json

    from safetensors import safe_open

    path = Path(model_dir)
    index_path = path / "model.safetensors.index.json"
    shard_to_keys: list[tuple[Path, list[str] | None]] = []
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text()).get(
            "weight_map", {}
        )
        by_shard: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            if _should_read_checkpoint_key(
                key,
                include_draft=include_draft,
                include_vision=include_vision,
                include_confidence_head=include_confidence_head,
            ):
                by_shard.setdefault(filename, []).append(key)
        for filename in sorted(by_shard.keys()):
            shard_to_keys.append((path / filename, by_shard[filename]))
    else:
        shards = sorted(path.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {path}")
        for shard in shards:
            shard_to_keys.append((shard, None))

    for shard, keys in shard_to_keys:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            iter_keys = keys if keys is not None else [
                k
                for k in f.keys()
                if _should_read_checkpoint_key(
                    k,
                    include_draft=include_draft,
                    include_vision=include_vision,
                    include_confidence_head=include_confidence_head,
                )
            ]
            for key in iter_keys:
                yield key, f.get_tensor(key)
