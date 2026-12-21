# SPDX-License-Identifier: Apache-2.0
"""Keel-native 3-layer DSpark/MTP draft model for DeepSeek V4.1 (SpecDraft mode)."""

from __future__ import annotations

from collections.abc import Callable
import os
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)

from . import ops
from .config import DeepSeekV41Config
from .mhc import (
    MhcPingPongBuffers,
    has_native_mhc_final_collapse_tp_step_combine,
    has_native_mhc_junction_tp_step_combine,
    mhc_final_collapse,
)
from .step_context import LayerStepMetadata
from .workspace import DeepSeekV41Workspace

if TYPE_CHECKING:
    from .model import KeelDeepSeekV41DecoderLayer

_NATIVE_EDGE_CHECKED: bool = False
_NATIVE_DRAFT_SEED: Callable[..., None] | None = None
_NATIVE_DSPARK_RMSNORM: Callable[..., torch.Tensor] | None = None
_NATIVE_DSPARK_FP8_LINEAR: Callable[..., torch.Tensor] | None = None
_NATIVE_RMSNORM_LM_HEAD: Callable[..., torch.Tensor] | None = None
_NATIVE_LM_HEAD_FORWARD: Callable[..., torch.Tensor] | None = None
_NATIVE_RMSNORM_QUANT_FP8: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None


def draft_lm_head_fp8_enabled() -> bool:
    """Return True when FP8 W8A8 projection is enabled for the DSpark draft LM head.

    Target Verify LM head always stays strictly BF16 (100% lossless target distribution);
    Draft only proposes candidate tokens, so FP8 E4M3 halves weight HBM traffic (331 -> 165.5 MB).
    """
    raw = os.environ.get("KEEL_DEEPSEEK_V41_DRAFT_LM_HEAD_FP8", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _ensure_native_edge_ops() -> None:
    global _NATIVE_EDGE_CHECKED
    global _NATIVE_DRAFT_SEED
    global _NATIVE_DSPARK_RMSNORM
    global _NATIVE_DSPARK_FP8_LINEAR
    global _NATIVE_RMSNORM_LM_HEAD
    global _NATIVE_LM_HEAD_FORWARD
    global _NATIVE_RMSNORM_QUANT_FP8
    if _NATIVE_EDGE_CHECKED:
        return
    ops.has_native_lm_head_forward()
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is not None:
        if hasattr(ns, "draft_seed_norm_rope_quant_insert"):
            _NATIVE_DRAFT_SEED = ns.draft_seed_norm_rope_quant_insert
        if hasattr(ns, "dspark_rmsnorm_bf16"):
            _NATIVE_DSPARK_RMSNORM = ns.dspark_rmsnorm_bf16
        if hasattr(ns, "dspark_fp8_linear"):
            _NATIVE_DSPARK_FP8_LINEAR = ns.dspark_fp8_linear
        if hasattr(ns, "rmsnorm_lm_head"):
            _NATIVE_RMSNORM_LM_HEAD = ns.rmsnorm_lm_head
        if hasattr(ns, "lm_head_forward"):
            _NATIVE_LM_HEAD_FORWARD = ns.lm_head_forward
        if hasattr(ns, "rmsnorm_quant_fp8"):
            _NATIVE_RMSNORM_QUANT_FP8 = ns.rmsnorm_quant_fp8
    _NATIVE_EDGE_CHECKED = True


def _extract_row_major_fp8_pair(
    layer: nn.Module,
    expected_k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    w = getattr(layer, "weight", None)
    s = getattr(layer, "weight_scale", None)
    if s is None:
        s = getattr(layer, "weight_scale_inv", None)
    if (
        w is None
        or s is None
        or w.dtype != torch.float8_e4m3fn
        or w.ndim != 2
        or w.shape[1] != expected_k
    ):
        return None
    return w, s


def _compact_fp8_pair(
    pair: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if pair is None:
        return None
    w, s = pair
    w_c = w.detach().contiguous().clone()
    rows, cols = int(w_c.shape[0]), int(w_c.shape[1])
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
        # Compact row-expanded 32x32 block scales to [N // 32, K // 32] for SMEM scale cache.
        if rows % 32 == 0 and s_c.shape[0] == rows:
            s_blk = s_c.view(rows // 32, 32, s_c.shape[1])
            if bool((s_blk == s_blk[:, :1, :]).all().item()):
                s_c = s_blk[:, 0, :]
    return w_c, s_c.contiguous().clone()


class KeelDSparkDraftModel(nn.Module):
    """3-layer SWA-only MTP/DSpark draft model operating on Keel's planar SWA workspace.

    Shares ``embed_tokens`` and ``lm_head`` directly with ``KeelDeepSeekV41ForCausalLM``.
    Draft SWA working rings live at ``workspace.swa_rings[num_hidden_layers + i]`` and
    are included in Keel's ``swa_state`` (``KindId(2)``) snapshots.
    """

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        vllm_config: VllmConfig,
        *,
        workspace: DeepSeekV41Workspace,
        embed_tokens: VocabParallelEmbedding,
        lm_head: ParallelLMHead,
        layers: list[KeelDeepSeekV41DecoderLayer],
        max_seqs: int,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.workspace = workspace
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.layers = nn.ModuleList(layers)
        self.num_draft_layers = len(layers)
        self.max_seqs = max_seqs

        self.main_proj = ReplicatedLinear(
            cfg.hidden_size * len(cfg.dspark_target_layer_ids),
            cfg.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix="draft.main_proj",
        )
        self.main_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.context_wkv_proj = MergedColumnParallelLinear(
            cfg.hidden_size,
            [cfg.head_dim] * self.num_draft_layers,
            bias=False,
            return_bias=False,
            quant_config=vllm_config.quant_config,
            prefix="draft.context_wkv_proj",
            disable_tp=True,
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.logits_processor = LogitsProcessor(cfg.vocab_size)
        self.markov_head = DSparkMarkovHead(
            cfg.vocab_size,
            cfg.vocab_size,
            cfg.dspark_markov_rank,
            prefix="draft.markov_head",
        )
        self.confidence_head: DSparkConfidenceHead | None = (
            DSparkConfidenceHead(
                cfg.hidden_size + cfg.dspark_markov_rank,
                prefix="draft.confidence_head",
            )
            if cfg.enable_confidence_head
            else None
        )
        self.confidence_head_loaded: bool = False
        self._small_t_context_wkv: tuple[torch.Tensor, torch.Tensor] | None = None
        self._small_t_main_proj: tuple[torch.Tensor, torch.Tensor] | None = None
        self._draft_swa_rings_registered = False
        self._register_draft_swa_rings()

    def _register_draft_swa_rings(self) -> None:
        """Pre-register draft SWA ring pointers for batched 1-launch MLA view prep (CUDA-Graph safe)."""
        if self._draft_swa_rings_registered or not self.layers:
            return
        mla_backend = getattr(getattr(self.layers[0], "attn", None), "mla_backend", None)
        reg = getattr(mla_backend, "register_swa_rings", None)
        swa_rings = getattr(self.workspace, "swa_rings", None)
        if reg is not None and swa_rings is not None:
            draft_rings = [swa_rings[layer.layer_id] for layer in self.layers]
            if draft_rings and draft_rings[0].is_cuda:
                reg(draft_rings)
                self._draft_swa_rings_registered = True

    def snapshot_small_t_fp8_weights(self) -> None:
        """Retain prealigned K128 FP8 snapshots for SM90a DSpark projections across all T."""
        ctx_pair = _compact_fp8_pair(
            _extract_row_major_fp8_pair(self.context_wkv_proj, self.cfg.hidden_size)
        )
        main_in_dim = self.cfg.hidden_size * len(self.cfg.dspark_target_layer_ids)
        main_pair = _compact_fp8_pair(
            _extract_row_major_fp8_pair(self.main_proj, main_in_dim)
        )
        can_prealign = (
            ops.has_native_attn_proj()
            and hasattr(torch.ops.keel_deepseek_v41, "attn_prealign_e8m0_k128")
        )

        def _maybe_prealign(
            pair: tuple[torch.Tensor, torch.Tensor] | None,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if pair is None or not can_prealign:
                return pair
            w, s = pair
            if (
                w.is_cuda
                and s.is_cuda
                and w.dtype == torch.float8_e4m3fn
                and s.dtype == torch.uint8
                and w.ndim == 2
                and s.ndim == 2
                and (w.shape[0] % 32 == 0)
                and (w.shape[1] % 128 == 0)
                and s.shape[1] >= (w.shape[1] // 32)
            ):
                rows, cols = int(w.shape[0]), int(w.shape[1])
                scale_k = cols // 32
                s_c = s[:, :scale_k] if s.shape[1] > scale_k else s
                if s_c.shape[0] > rows:
                    s_c = s_c[:rows, :]
                elif s_c.shape[0] > (rows // 32) and s_c.shape[0] < rows:
                    s_c = s_c[: (rows // 32), :]
                if s_c.shape[0] == (rows // 32):
                    w_al, s_al = torch.ops.keel_deepseek_v41.attn_prealign_e8m0_k128(
                        w.contiguous(), s_c.contiguous()
                    )
                    return w_al, s_al
            return pair

        self._small_t_context_wkv = _maybe_prealign(ctx_pair)
        self._small_t_main_proj = _maybe_prealign(main_pair)
        # Inference tensors have no mutation counter. Refresh at the weight-load boundary.
        self._cached_fp8_lm_head = None
        self.prepare_fp8_lm_head()

    def combine_target_aux(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """Project concatenated target auxiliary hidden states (``[T, 3*H]``) -> ``main_x [T, H]``."""
        _ensure_native_edge_ops()
        norm_w = getattr(self.main_norm, "weight", None)
        norm_eps = getattr(self.main_norm, "variance_epsilon", None)
        norm_ok = (
            norm_w is not None
            and norm_w.is_cuda
            and norm_w.dtype == torch.bfloat16
            and norm_w.numel() == ops.HIDDEN_SIZE
            and norm_eps is not None
        )
        t_rows = int(aux_hidden_states.shape[0])
        if (
            _NATIVE_DSPARK_FP8_LINEAR is not None
            and norm_ok
            and aux_hidden_states.is_cuda
            and aux_hidden_states.dtype == torch.bfloat16
            and aux_hidden_states.ndim == 2
            and aux_hidden_states.shape[1] == 3 * ops.HIDDEN_SIZE
            and t_rows >= 1
        ):
            fp8_pair = getattr(self, "_small_t_main_proj", None)
            if fp8_pair is None:
                fp8_pair = _extract_row_major_fp8_pair(
                    self.main_proj, 3 * ops.HIDDEN_SIZE
                )
            if (
                fp8_pair is not None
                and fp8_pair[0].is_cuda
                and fp8_pair[1].is_cuda
                and fp8_pair[0].shape[0] == ops.HIDDEN_SIZE
            ):
                return _NATIVE_DSPARK_FP8_LINEAR(
                    aux_hidden_states,
                    fp8_pair[0],
                    fp8_pair[1],
                    norm_w,
                    float(norm_eps),
                )
        proj = self.main_proj(aux_hidden_states)
        if (
            _NATIVE_DSPARK_RMSNORM is not None
            and norm_ok
            and proj.is_cuda
            and proj.dtype == torch.bfloat16
            and proj.ndim == 2
            and proj.shape[1] == ops.HIDDEN_SIZE
        ):
            return _NATIVE_DSPARK_RMSNORM(proj, norm_w, float(norm_eps), None)
        return self.main_norm(proj)

    def _project_context_wkv(self, main_x: torch.Tensor) -> torch.Tensor:
        """Project ``main_x [T, H]`` -> ``[T, num_draft_layers * head_dim]`` BF16."""
        _ensure_native_edge_ops()
        t_rows = int(main_x.shape[0])
        if (
            _NATIVE_DSPARK_FP8_LINEAR is not None
            and main_x.is_cuda
            and main_x.dtype == torch.bfloat16
            and main_x.ndim == 2
            and main_x.shape[1] == ops.HIDDEN_SIZE
            and t_rows >= 1
        ):
            fp8_pair = getattr(self, "_small_t_context_wkv", None)
            if fp8_pair is None:
                fp8_pair = _extract_row_major_fp8_pair(
                    self.context_wkv_proj, self.cfg.hidden_size
                )
            if fp8_pair is not None and fp8_pair[0].is_cuda and fp8_pair[1].is_cuda:
                return _NATIVE_DSPARK_FP8_LINEAR(
                    main_x, fp8_pair[0], fp8_pair[1], None, self.cfg.rms_norm_eps
                )
        return self.context_wkv_proj(main_x)

    @torch.inference_mode()
    def seed_context_kv_planar(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        req_slot_ids: torch.Tensor,
        row_requests: torch.Tensor,
        *,
        req_min_write_pos: torch.Tensor | None = None,
    ) -> None:
        """Write target-derived context KV into all 3 planar draft SWA working rings."""
        if main_x.shape[0] == 0:
            return
        ring_cap = int(getattr(self.workspace, "swa_ring_cap", self.cfg.swa_ring_capacity))
        ring_stride = int(
            getattr(
                self.workspace,
                "swa_ring_stride_bytes",
                ops.align_up(ring_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN),
            )
        )
        proj_fn = getattr(self, "_project_context_wkv", None)
        all_kv_flat = proj_fn(main_x) if proj_fn is not None else self.context_wkv_proj(main_x)
        all_kv = all_kv_flat.view(
            main_x.shape[0], self.num_draft_layers, self.cfg.head_dim
        )

        # Fused 3-layer SM90a kernel: 6 kernels + 3 temp allocations -> 1 kernel + 0 allocations.
        _ensure_native_edge_ops()
        if (
            _NATIVE_DRAFT_SEED is not None
            and all_kv.is_cuda
            and all_kv.dtype == torch.bfloat16
            and self.num_draft_layers == 3
            and self.cfg.head_dim == ops.HEAD_DIM
            and positions.is_cuda
            and req_slot_ids.is_cuda
        ):
            l0, l1, l2 = self.layers[0], self.layers[1], self.layers[2]
            a0, a1, a2 = l0.attn, l1.attn, l2.attn
            w0 = getattr(a0.kv_norm, "weight", None)
            w1 = getattr(a1.kv_norm, "weight", None)
            w2 = getattr(a2.kv_norm, "weight", None)
            eps0 = getattr(a0.kv_norm, "variance_epsilon", None)
            eps1 = getattr(a1.kv_norm, "variance_epsilon", None)
            eps2 = getattr(a2.kv_norm, "variance_epsilon", None)
            cs0 = a0.rotary_emb.cos_sin_cache
            cs1 = a1.rotary_emb.cos_sin_cache
            cs2 = a2.rotary_emb.cos_sin_cache
            if (
                w0 is not None
                and w1 is not None
                and w2 is not None
                and w0.is_cuda
                and w1.is_cuda
                and w2.is_cuda
                and w0.dtype == torch.bfloat16
                and w1.dtype == torch.bfloat16
                and w2.dtype == torch.bfloat16
                and eps0 is not None
                and eps0 == eps1 == eps2
                and cs0.is_cuda
                and cs0.dtype == torch.float32
                and cs0.data_ptr() == cs1.data_ptr() == cs2.data_ptr()
            ):
                _NATIVE_DRAFT_SEED(
                    all_kv,
                    w0,
                    w1,
                    w2,
                    float(eps0),
                    positions,
                    cs0,
                    self.workspace.swa_rings[l0.layer_id],
                    self.workspace.swa_rings[l1.layer_id],
                    self.workspace.swa_rings[l2.layer_id],
                    req_slot_ids,
                    row_requests,
                    req_min_write_pos,
                    ring_cap,
                    ring_stride,
                )
                return

        for layer, kv in zip(self.layers, all_kv.unbind(1), strict=True):
            attn = layer.attn
            kv_normed = attn.kv_norm(kv)
            swa_ring = self.workspace.swa_rings[layer.layer_id]
            ops.swa_rope_quant_insert(
                kv=kv_normed,
                q=None,
                positions=positions,
                cos_sin_cache=attn.rotary_emb.cos_sin_cache,
                swa_rings=swa_ring,
                req_slot_ids=req_slot_ids,
                row_requests=row_requests,
                ring_cap=ring_cap,
                ring_stride_bytes=ring_stride,
                req_min_write_pos=req_min_write_pos,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
    ) -> torch.Tensor:
        """Run the 3 SWA-only draft layers in MTP mode and return pre-norm collapsed hidden ``[T, H]``."""
        hidden_states = self.embed_tokens(input_ids)

        use_split_mixes = hidden_states.is_cuda and ops.has_native_mhc()
        mhc_pool: MhcPingPongBuffers | None = (
            MhcPingPongBuffers(
                hidden_states.shape[0],
                hidden_states.device,
                hidden_size=self.cfg.hidden_size,
                hc_mult=self.cfg.hc_mult,
                dtype=hidden_states.dtype,
            )
            if (
                use_split_mixes
                and hidden_states.shape[0] > 0
                and self.cfg.hidden_size == ops.HIDDEN_SIZE
                and self.cfg.hc_mult == 4
            )
            else None
        )
        residual = post_mix = res_mix = pre_mix = None
        last_layer = self.layers[-1]
        mhc_comm_handle = int(getattr(last_layer, "mhc_comm_handle", -1))
        reduce_final = mhc_comm_handle >= 0 and not getattr(
            getattr(last_layer, "ffn", None), "reduce_results", True
        )
        can_junc_comb = mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        can_fc_comb = reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        n_layers = len(self.layers)
        mla_backend = (
            getattr(getattr(self.layers[0], "attn", None), "mla_backend", None)
            if n_layers > 0
            else None
        )
        prep_views = getattr(mla_backend, "prepare_step_views", None)
        clear_views = getattr(mla_backend, "clear_step_views", None)
        prepared_draft_views = False
        if (
            prep_views is not None
            and hidden_states.is_cuda
            and hidden_states.shape[0] > 0
            and getattr(self.workspace, "swa_rings", None) is not None
        ):
            if not self._draft_swa_rings_registered and not torch.cuda.is_current_stream_capturing():
                self._register_draft_swa_rings()
            draft_rings = [self.workspace.swa_rings[layer.layer_id] for layer in self.layers]
            prep_views(
                draft_rings,
                step_meta.swa_metadata,
                layer_group_override="draft",
                slot_index=0,
                clear_previous=True,
            )
            prepared_draft_views = True
        try:
            for idx, layer in enumerate(self.layers):
                supports_pp = getattr(layer, "_supports_mhc_ping_pong", False)
                pp_kw: dict[str, Any] = {}
                if mhc_pool is not None and supports_pp:
                    pp_kw["mhc_ping_pong"] = mhc_pool
                if supports_pp:
                    if idx + 1 < n_layers:
                        nxt = self.layers[idx + 1]
                        if (
                            can_junc_comb
                            and getattr(nxt, "_supports_mhc_ping_pong", False)
                            and int(getattr(nxt, "mhc_comm_handle", -1)) >= 0
                            and getattr(nxt, "mhc_reduce_attn_entry", False)
                        ):
                            pp_kw["allow_uncombined_ffn"] = True
                    elif can_fc_comb:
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
                    split_mixes=use_split_mixes,
                    **pp_kw,
                )
        finally:
            if prepared_draft_views and clear_views is not None:
                clear_views()
        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        final_comb = hidden_states if isinstance(hidden_states, tuple) else None
        final_x = None if final_comb is not None else hidden_states
        collapsed, _ = mhc_final_collapse(
            final_x,
            residual,
            post_mix,
            res_mix,
            pre_mix,
            reduce_results=reduce_final,
            mhc_comm_handle=mhc_comm_handle,
            combine_inputs=final_comb,
        )
        return collapsed

    def _get_fp8_lm_head_weight(
        self, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Lazily quantize BF16 draft LM head weight ``[W, 5120]`` to per-row FP8 E4M3."""
        if weight.shape[0] % 16 != 0 or weight.shape[1] % 16 != 0:
            return None
        version = None if weight.is_inference() else weight._version
        key = (int(weight.data_ptr()), version, tuple(weight.shape))
        cached = getattr(self, "_cached_fp8_lm_head", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        if torch.cuda.is_current_stream_capturing():
            return None
        with torch.no_grad():
            wf = weight.float()
            w_amax = wf.abs().amax(dim=1, keepdim=True).clamp_(min=1e-12)
            w_scale = (w_amax * (1.0 / 448.0)).to(torch.float32)  # [W, 1]
            w_fp8 = (wf / w_scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            w_fp8_t = w_fp8.t()  # [5120, W] column-major view required by cuBLASLt FP8
            w_scale_t = w_scale.t().contiguous()  # [1, W]
        self._cached_fp8_lm_head = (key, w_fp8_t, w_scale_t)
        return w_fp8_t, w_scale_t

    def prepare_fp8_lm_head(self) -> bool:
        """Pre-quantize draft LM head weight before CUDA Graph capture."""
        if not draft_lm_head_fp8_enabled():
            return False
        lm_head = getattr(self, "lm_head", None)
        weight = getattr(lm_head, "weight", None)
        if (
            weight is None
            or not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.shape[1] != ops.HIDDEN_SIZE
        ):
            return False
        return self._get_fp8_lm_head_weight(weight) is not None

    def compute_sharded_base_logits(
        self,
        head_hidden: torch.Tensor,
        *,
        block_size: int | None = None,
        active_steps: int | None = None,
        out: torch.Tensor | None = None,
        banned_bitmask: torch.Tensor | None = None,
        vocab_begin: int = 0,
    ) -> torch.Tensor:
        """Compute local-rank sharded FP32 base logits ``[T_out, W]`` without full-vocab all-gather.

        Supports zero-copy ``trim_lm`` row selection via either explicit ``(block_size, active_steps)``
        on a flat ``[B * block_size, H]`` tensor or a 3D strided slice ``[B, active_steps, H]``
        with uniform block stride ``stride(0) == block_size * stride(1)``.
        """
        eff_bs = int(block_size) if block_size is not None else 0
        eff_act = int(active_steps) if active_steps is not None else 0

        # Auto-detect 3D strided slice head_h.view(B, block_size, H)[:, :active_steps, :]
        # and reconstruct a zero-copy 2D strided view over the backing storage.
        flat_hidden = head_hidden
        if head_hidden.ndim == 3:
            b_dim, act_dim, h_dim = head_hidden.shape
            s0, s1, s2 = head_hidden.stride()
            storage_elems = (
                head_hidden.untyped_storage().nbytes() // head_hidden.element_size()
            )
            if (
                b_dim > 0
                and act_dim > 0
                and s2 == 1
                and s1 == h_dim
                and s0 > act_dim * s1
                and s0 % s1 == 0
                and head_hidden.storage_offset() + b_dim * s0 <= storage_elems
            ):
                eff_bs = s0 // s1
                eff_act = act_dim
                flat_hidden = torch.as_strided(
                    head_hidden,
                    (b_dim * eff_bs, h_dim),
                    (s1, 1),
                    head_hidden.storage_offset(),
                )
            else:
                flat_hidden = head_hidden.reshape(b_dim * act_dim, h_dim)

        use_strided = 0 < eff_act < eff_bs
        if flat_hidden.shape[0] == 0:
            local_w = self.lm_head.weight.shape[0]
            return torch.empty(
                (0, local_w), dtype=torch.float32, device=flat_hidden.device
            )

        t_out = (
            (flat_hidden.shape[0] // eff_bs) * eff_act
            if use_strided
            else flat_hidden.shape[0]
        )

        lm_head = getattr(self, "lm_head", None)
        qm = getattr(lm_head, "quant_method", None)
        weight = getattr(lm_head, "weight", None)
        is_native_bf16 = (
            flat_hidden.is_cuda
            and flat_hidden.dtype == torch.bfloat16
            and flat_hidden.ndim == 2
            and flat_hidden.shape[1] == ops.HIDDEN_SIZE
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
        )
        if is_native_bf16:
            _ensure_native_edge_ops()
            norm_w = getattr(self.norm, "weight", None)
            norm_eps = getattr(self.norm, "variance_epsilon", None)
            has_norm = (
                norm_w is not None
                and norm_w.is_cuda
                and norm_w.dtype == torch.bfloat16
                and norm_w.numel() == ops.HIDDEN_SIZE
                and norm_eps is not None
            )
            if (
                2 <= t_out <= 2048
                and not (129 <= t_out <= 160)
                and has_norm
                and banned_bitmask is None
                and draft_lm_head_fp8_enabled()
                and _NATIVE_RMSNORM_QUANT_FP8 is not None
            ):
                get_fp8_weight = getattr(self, "_get_fp8_lm_head_weight", None)
                fp8_pair = (
                    get_fp8_weight(weight) if get_fp8_weight is not None else None
                )
                if fp8_pair is not None:
                    w_fp8_t, w_scale_t = fp8_pair
                    x_fp8, x_scale = _NATIVE_RMSNORM_QUANT_FP8(
                        flat_hidden,
                        norm_w,
                        float(norm_eps),
                        eff_bs if use_strided else 0,
                        eff_act if use_strided else 0,
                    )
                    if out is not None:
                        return torch._scaled_mm(
                            x_fp8,
                            w_fp8_t,
                            scale_a=x_scale,
                            scale_b=w_scale_t,
                            out_dtype=torch.float32,
                            out=out,
                        )
                    return torch._scaled_mm(
                        x_fp8,
                        w_fp8_t,
                        scale_a=x_scale,
                        scale_b=w_scale_t,
                        out_dtype=torch.float32,
                    )
            if (
                1 <= t_out <= 2048
                and has_norm
                and _NATIVE_RMSNORM_LM_HEAD is not None
            ):
                if banned_bitmask is not None:
                    return _NATIVE_RMSNORM_LM_HEAD(
                        flat_hidden,
                        norm_w,
                        float(norm_eps),
                        weight,
                        out,
                        eff_bs if use_strided else 0,
                        eff_act if use_strided else 0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        True,
                        0,
                        banned_bitmask,
                        int(vocab_begin),
                    )
                if use_strided:
                    return _NATIVE_RMSNORM_LM_HEAD(
                        flat_hidden, norm_w, float(norm_eps), weight, out, eff_bs, eff_act
                    )
                return _NATIVE_RMSNORM_LM_HEAD(
                    flat_hidden, norm_w, float(norm_eps), weight, out
                )

            if use_strided:
                b_dim = flat_hidden.shape[0] // eff_bs
                flat_hidden = (
                    flat_hidden.view(b_dim, eff_bs, ops.HIDDEN_SIZE)[:, :eff_act, :]
                    .reshape(t_out, ops.HIDDEN_SIZE)
                )
            normed = self.norm(flat_hidden)
            if _NATIVE_LM_HEAD_FORWARD is not None:
                if banned_bitmask is not None:
                    return _NATIVE_LM_HEAD_FORWARD(
                        normed,
                        weight,
                        out,
                        0,
                        0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        True,
                        0,
                        banned_bitmask,
                        int(vocab_begin),
                    )
                return _NATIVE_LM_HEAD_FORWARD(normed, weight, out)
            if 1 <= normed.shape[0] <= 32 and ops.has_native_lm_head_small_t():
                return ops.lm_head_small_t(normed, weight, out=out)
            res = torch.mm(normed.contiguous(), weight.t(), out_dtype=torch.float32)
            if out is not None:
                out.copy_(res)
                return out
            return res

        if use_strided:
            b_dim = flat_hidden.shape[0] // eff_bs
            flat_hidden = (
                flat_hidden.view(b_dim, eff_bs, flat_hidden.shape[1])[:, :eff_act, :]
                .reshape(t_out, flat_hidden.shape[1])
            )
        normed = self.norm(flat_hidden)
        if qm is not None and hasattr(qm, "apply"):
            local_logits = qm.apply(self.lm_head, normed)
        else:
            local_logits = F.linear(normed, self.lm_head.weight)
        res = local_logits.float().contiguous()
        if out is not None:
            out.copy_(res)
            return out
        return res

    def markov_w1_weight(self) -> torch.Tensor:
        """Full Markov input embedding weight ``[V, R]``."""
        return self.markov_head.markov_w1.weight

    def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
        """Local-rank Markov output projection shard ``[W, R]`` matching ``lm_head``."""
        w2 = self.markov_head.markov_w2.weight
        if tp_size <= 1:
            return w2
        local_w = w2.shape[0] // tp_size
        if w2.shape[0] == self.lm_head.weight.shape[0]:
            return w2
        cache_key = (w2.data_ptr(), rank, tp_size)
        cached = getattr(self, "_cached_markov_w2_shard", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        start = rank * local_w
        shard = w2[start : start + local_w].contiguous()
        self._cached_markov_w2_shard = (cache_key, shard)
        return shard

    def mark_confidence_head_loaded(self, loaded_param_names: set[str]) -> bool:
        """Record whether ``draft.confidence_head`` received valid non-zero checkpoint weights."""
        if self.confidence_head is None:
            self.confidence_head_loaded = False
            return False
        if "draft.confidence_head.proj.weight" not in loaded_param_names:
            self.confidence_head_loaded = False
            return False
        w = getattr(getattr(self.confidence_head, "proj", None), "weight", None)
        if w is None or w.numel() == 0:
            self.confidence_head_loaded = False
            return False
        with torch.no_grad():
            valid = bool(torch.isfinite(w).all().item() and (w.abs().max().item() > 0.0))
        self.confidence_head_loaded = valid
        return valid

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Per-position acceptance probability ``sigmoid(confidence_head(head_hidden, markov_embed))``."""
        assert self.confidence_head is not None
        return torch.sigmoid(self.confidence_head(head_hidden, markov_embed))

    def compute_base_logits(self, head_hidden: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, self.norm(head_hidden))
