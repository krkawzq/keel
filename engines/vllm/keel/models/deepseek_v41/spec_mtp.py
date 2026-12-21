# SPDX-License-Identifier: Apache-2.0
"""MTP / DSpark parallel draft block execution for Keel DeepSeek V4.1 (SpecDraft mode).

Builds exact 5-row blocks ``[anchor, 128799, 128799, 128799, 128799]``, runs the 3-layer
SWA-only draft model in non-causal ``mode="mtp"`` (128 committed history + 5 block rows =
133 keys, writing into rollback slots without advancing ``swa_draft_valid_end``), computes
sharded FP32 base logits without full-vocab all-gather, and executes fused 5-step Markov
sampling (greedy or stochastic) via ``ops.markov_draft_step``.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.grammar import (
    RING_MASK,
    RING_SLOTS,
    OverlappedSoMaskRing,
    SoMaskBuffer,
    is_device_plan_slot,
)
from vllm.keel.runtime.tracing import current_step_trace

from . import ops
from .adaptive_verify import (
    adaptive_verify_min_batch,
    adaptive_verify_mode,
    confidence_head_ready,
)
from .config import DeepSeekV41Config
from .mhc import (
    MhcPingPongBuffers,
    has_native_mhc_attn_k5_from_fp8,
    has_native_mhc_final_collapse_tp_step_combine,
    has_native_mhc_fp8_epilogue,
    has_native_mhc_fp8_tok_epilogue,
    has_native_mhc_junction_tp_step_combine,
    mhc_final_collapse,
    mhc_launch_deferred_mixes,
)
from .sampling import (
    BANNED_CAPS,
    BannedTokenBuffer,
    apply_logits_mask_penalties_sharded,
    banned_capacity,
    get_cached_banned_tensor,
    has_native_filtered_sampling,
    has_native_mtp_workspace_ops,
    mask_banned_sharded_logits_,
)
from .step_context import (
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
    _valid_members,
)
from .workspace import DeepSeekV41Workspace, copy_host_mirror


class _DraftRequiresVerifySyncError(RuntimeError):
    """Overlapped SPEC_DRAFT cannot replay a graph behind an un-finalized Verify."""


def _draft_filtered_support_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_DRAFT_FILTERED_SUPPORT", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _extract_slot_draft_filters(
    slot_states: list[SlotState] | None,
    num_reqs: int,
    vocab_size: int,
) -> tuple[list[int] | None, list[float] | None, list[float] | None]:
    if not _draft_filtered_support_enabled() or slot_states is None or num_reqs <= 0:
        return None, None, None
    tks: list[int] = []
    tps: list[float] = []
    mps: list[float] = []
    any_active = False
    for st in slot_states[:num_reqs]:
        sp = getattr(st, "sampling", None)
        tk = int(getattr(sp, "top_k", 0) or 0) if sp is not None else 0
        tp = float(getattr(sp, "top_p", 1.0) if sp is not None else 1.0)
        st_mp = getattr(st, "min_p", None)
        mp = float(
            st_mp
            if st_mp is not None
            else (getattr(sp, "min_p", 0.0) if sp is not None else 0.0)
        )
        if (0 < tk < vocab_size) or (0.0 < tp < 1.0) or (0.0 < mp < 1.0):
            any_active = True
        tks.append(tk)
        tps.append(tp)
        mps.append(mp)
    if not any_active:
        return None, None, None
    return tks, tps, mps


def confidence_bucket_eligible(rows: int, min_batch: int) -> bool:
    """Confidence production and consumption must agree on the captured shape."""
    return rows >= min_batch or 5 <= rows <= 8


def build_mtp_block_tokens(
    anchors: list[int],
    *,
    noise_token_id: int = ops.DSPARK_NOISE_TOKEN_ID,
    block_size: int = ops.DRAFT_BLOCK_SIZE,
) -> list[int]:
    """Construct flat ``[B * block_size]`` MTP input IDs: ``[anchor, noise, ..., noise]``."""
    out: list[int] = []
    tail = [noise_token_id] * (block_size - 1)
    for anchor in anchors:
        out.append(int(anchor))
        out.extend(tail)
    return out


@dataclass
class MtpDraftOutput:
    """Outputs of one MTP / SpecDraft execution step."""

    draft_tokens_per_req: list[list[int]]
    draft_tokens_tensor: torch.Tensor  # [B, DRAFT_BLOCK_SIZE] int32
    q_stats: torch.Tensor  # [B, DRAFT_BLOCK_SIZE, 3] float32
    q_logits: torch.Tensor | None  # [B * DRAFT_BLOCK_SIZE, W] float32 | None
    draft_input_ids: torch.Tensor  # [B * DRAFT_BLOCK_SIZE] int32
    d2h_pin: torch.Tensor | None = None
    d2h_event: torch.cuda.Event | None = None


def _draft_l2_trim_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_DRAFT_L2_TRIM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _trim_block_rows(
    t: torch.Tensor, num_blocks: int, block_size: int, active_steps: int
) -> torch.Tensor:
    """Slice ``[B * block_size, ...]`` -> contiguous ``[B * active_steps, ...]``."""
    tail = t.shape[1:]
    return (
        t.view(num_blocks, block_size, *tail)[:, :active_steps]
        .reshape(num_blocks * active_steps, *tail)
        .contiguous()
    )


class _DraftGrammarBuffers:
    """Fixed graph inputs. Inactive replays publish to an unobserved slot."""

    @torch.inference_mode(False)
    def __init__(self, device, capacity, width, ring):
        from .constraint_device import DevicePlanBatch

        self.capacity = capacity
        self.plans = DevicePlanBatch(capacity, device, hints=True)
        self.masks = torch.empty(
            (capacity, (width + 31) // 32), dtype=torch.int32, device=device
        )
        self.active = torch.zeros(capacity, dtype=torch.uint8, device=device)
        self.anchor_rows = torch.empty(capacity, dtype=torch.int32, device=device)
        self._anchor_widths = ()
        self._host_offsets = torch.empty(capacity, dtype=torch.int32, device="cpu")
        self._host_control = torch.tensor(
            [RING_SLOTS, 0], dtype=torch.int64, device="cpu"
        )
        self._control = self._host_control.to(device, copy=True)
        self.slot = self._control[:1].view(torch.int32)[:1]
        self.seq = self._control[1:]
        self.use_workspace_state = torch.zeros(1, dtype=torch.int32, device=device)
        self._use_workspace_state_val: int = 0
        self.drafts = torch.empty(
            (RING_SLOTS + 1, capacity, ops.DRAFT_BLOCK_SIZE),
            dtype=torch.int32,
            pin_memory=device.type == "cuda",
        )
        self.ready = torch.zeros(
            (RING_SLOTS + 1, 8), dtype=torch.int64, pin_memory=device.type == "cuda"
        )
        for i, buf in enumerate(ring.slots):
            buf.pinned_draft_in = self.drafts[i]
            buf.draft_ready_seq = self.ready[i, :1]
        self.enabled = False

    def set_use_workspace_state(self, enabled: bool) -> None:
        val = 1 if enabled else 0
        if self._use_workspace_state_val != val:
            self.use_workspace_state.fill_(val)
            self._use_workspace_state_val = val
        if enabled:
            self.plans.invalidate_binding()

    def prepare(self, buf, widths, seq):
        if buf is None and not self.enabled:
            return
        self.enabled = buf is not None
        self._host_control.numpy()[:] = (
            (seq & RING_MASK, seq) if self.enabled else (RING_SLOTS, 0)
        )
        copy_host_mirror(self._control, self._host_control)
        if not self.enabled:
            self.active.zero_()
            return
        # Ragged Verify rows include each anchor followed by that request's drafts.
        count = len(widths)
        indices = self.anchor_rows[:count]
        layout = tuple(widths)
        if layout != self._anchor_widths:
            offsets = self._host_offsets.numpy()
            offset = 0
            for i, w in enumerate(layout):
                offsets[i] = offset
                offset += w + 1
            copy_host_mirror(indices, self._host_offsets[:count])
            self._anchor_widths = layout
        ops.stage_grammar_bitmask_to_device(
            -1,
            1,
            buf.bitmask_pin,
            buf.row_mask_pin,
            None,
            self.masks[:count],
            self.active[:count],
            None,
            row_index_map=indices,
        )

    def publish(self, tokens, count):
        ops.publish_draft_ready_ring(
            tokens,
            count,
            self.drafts,
            self.capacity,
            self.ready,
            self.ready.stride(0),
            self.slot,
            len(self.drafts),
            self.seq,
        )


class MtpDraftExecutor:
    """Orchestrates native SM90 MTP / DSpark 5-row draft block execution."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        draft_model: Any,
        meta_builder: DeepSeekV41StepMetadataBuilder,
        *,
        rank: int = 0,
        tp_size: int = 1,
        hx_handle: int = 0,
        cuda_graph_runner: Any = None,
    ) -> None:
        self.cfg = cfg
        self.workspace = workspace
        self.draft_model = draft_model
        self.meta_builder = meta_builder
        self.rank = int(rank)
        self.tp_size = max(1, int(tp_size))
        self.hx_handle = int(hx_handle)
        self.device = workspace.device
        self.cuda_graph_runner = cuda_graph_runner

        self.greedy_plan_handle: int = 0
        self.stochastic_plan_handle: int = 0
        self._q_workspace: torch.Tensor | None = None
        self._retired_q_workspaces: list[torch.Tensor] = []
        self._slot_q_logits: dict[int, torch.Tensor] = {}
        self._slot_has_q_logits: set[int] = set()
        self.confidence_slots: set[int] = set()
        self._banned_bufs: dict[
            tuple[int, int, int], tuple[BannedTokenBuffer, torch.Tensor]
        ] = {}
        self._pin_draft_out: torch.Tensor | None = None
        self._control_buffers: dict[int, torch.Tensor] = {}
        self._control_hosts: dict[int, torch.Tensor] = {}
        self._control_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._control_keys: dict[int, tuple] = {}
        self.so_mask_ring: OverlappedSoMaskRing | None = None
        self._owned_ring: OverlappedSoMaskRing | None = None
        self.so_mask: SoMaskBuffer | None = None
        self.draft_step_seq = 0
        self.followerless_shared_grammar: bool = False
        self._grammar: _DraftGrammarBuffers | None = None
        self._native_filt_avail: bool = (
            self.device.type == "cuda" and has_native_filtered_sampling()
        )
        self._in_graph_scatter: bool = has_native_mtp_workspace_ops()
        self._has_draft_lm_head: bool = hasattr(self.draft_model, "lm_head")
        self._can_trim_draft_l2: bool = self._detect_draft_l2_trim_support()
        self._has_native_confidence: bool = bool(
            self.device.type == "cuda"
            and hasattr(torch.ops, "keel_deepseek_v41")
            and hasattr(torch.ops.keel_deepseek_v41, "compute_draft_confidence")
        )

    def _emit_draft_confidence(
        self,
        *,
        head_hidden: torch.Tensor,
        w1: torch.Tensor,
        anchors: torch.Tensor,
        draft_tokens: torch.Tensor,
        req_slot_ids: torch.Tensor,
        device_req_count: torch.Tensor,
        head_stride: int,
        active_steps: int,
    ) -> None:
        """Compute per-position acceptance probabilities into ``workspace.draft_confidence_probs``."""
        ws_conf = getattr(self.workspace, "draft_confidence_probs", None)
        if ws_conf is None or active_steps <= 0:
            return
        conf_head = getattr(self.draft_model, "confidence_head", None)
        if conf_head is None:
            return
        proj = getattr(conf_head, "proj", None)
        conf_w = getattr(proj, "weight", None)
        conf_b = getattr(proj, "bias", None)
        if conf_w is None:
            return
        with_markov = bool(getattr(conf_head, "with_markov", True))
        if (
            self._has_native_confidence
            and head_hidden.is_cuda
            and conf_w.is_cuda
            and ws_conf.is_cuda
        ):
            torch.ops.keel_deepseek_v41.compute_draft_confidence(
                head_hidden.contiguous(),
                w1.contiguous(),
                conf_w.contiguous(),
                conf_b.contiguous() if conf_b is not None else None,
                anchors.contiguous(),
                draft_tokens.contiguous(),
                req_slot_ids.contiguous(),
                device_req_count.contiguous(),
                ws_conf,
                int(head_stride),
                int(active_steps),
                with_markov,
            )
            return

        # Eager / CPU fallback matching DSparkConfidenceHead exactly.
        num_reqs = int(device_req_count.item())
        if num_reqs <= 0:
            return
        h_3d = head_hidden[: num_reqs * head_stride].view(num_reqs, head_stride, -1)[
            :, :active_steps, :
        ]
        if with_markov:
            prev_toks = torch.empty(
                (num_reqs, active_steps), dtype=torch.long, device=anchors.device
            )
            prev_toks[:, 0] = anchors[:num_reqs].to(torch.long)
            if active_steps > 1:
                prev_toks[:, 1:] = draft_tokens[:num_reqs, : active_steps - 1].to(torch.long)
            prev_toks.clamp_(0, max(0, int(w1.shape[0]) - 1))
            m_emb = F.embedding(prev_toks.reshape(-1), w1)
        else:
            m_emb = torch.empty(
                (num_reqs * active_steps, 0),
                dtype=h_3d.dtype,
                device=h_3d.device,
            )
        probs = torch.sigmoid(conf_head(h_3d.reshape(num_reqs * active_steps, -1), m_emb))
        probs = torch.nan_to_num(probs.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)
        probs_2d = probs.view(num_reqs, active_steps)
        slots_l = req_slot_ids[:num_reqs].to(torch.long)
        ws_conf[:, :active_steps].index_copy_(0, slots_l, probs_2d)
        if active_steps < ws_conf.shape[1]:
            zeros_tail = torch.zeros(
                (num_reqs, ws_conf.shape[1] - active_steps),
                dtype=torch.float32,
                device=ws_conf.device,
            )
            ws_conf[:, active_steps:].index_copy_(0, slots_l, zeros_tail)

    def _detect_draft_l2_trim_support(self) -> bool:
        dm = self.draft_model
        if dm is None or not hasattr(dm, "embed_tokens") or not hasattr(dm, "layers"):
            return False
        layers = getattr(dm, "layers", None)
        if not layers or len(layers) < 1:
            return False
        last = layers[-1]
        for attr in ("mhc", "attn", "ffn", "attn_norm", "ffn_norm"):
            if not hasattr(last, attr):
                return False
        attn = last.attn
        if getattr(attn, "indexer", None) is not None or getattr(attn, "compressor", None) is not None:
            return False
        return bool(
            getattr(attn, "use_native_sm90", False)
            and hasattr(attn, "mla_backend")
            and hasattr(attn, "workspace")
            and hasattr(attn, "_project_wo_a_bf16_direct")
            and hasattr(attn, "_insert_swa_and_rope_q")
            and hasattr(attn, "rotary_emb")
        )

    def _forward_draft_layer2_trimmed(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        num_blocks: int,
        block_size: int,
        active_steps: int,
    ) -> torch.Tensor:
        """Run 3-layer MTP draft model, trimming final layer WO/mHC/MoE/collapse to ``active_steps`` rows/block.

        Preserves 100% bit-exact non-causal 133-key block attention in Layer 2 by running
        ``attn_entry``, K5/WQB, SWA insert, and ``forward_mtp`` across all ``block_size`` rows,
        then slicing ``attn_out`` and mHC residual/mixes to ``[:active_steps]`` per block
        before WO, ``ffn_entry``, MoE, and ``mhc_final_collapse``.
        """
        if not 0 < active_steps < block_size:
            raise ValueError("trimmed Draft requires 0 < active_steps < block_size")
        if num_blocks <= 0 or input_ids.shape[0] != num_blocks * block_size:
            raise ValueError("trimmed Draft requires complete input blocks")
        dm = self.draft_model
        hidden_states: Any = dm.embed_tokens(input_ids)

        use_split_mixes = (
            hidden_states.is_cuda
            and ops.has_native_mhc()
            and hasattr(torch.ops.keel_deepseek_v41, "mhc_sync_mixes")
        )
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
        last_layer = dm.layers[-1]
        mhc_comm_handle = int(getattr(last_layer, "mhc_comm_handle", -1))
        reduce_final = mhc_comm_handle >= 0 and not getattr(
            getattr(last_layer, "ffn", None), "reduce_results", True
        )
        can_junc_comb = mhc_comm_handle >= 0 and has_native_mhc_junction_tp_step_combine()
        can_fc_comb = reduce_final and has_native_mhc_final_collapse_tp_step_combine()
        n_layers = len(dm.layers)

        # Layers 0 .. n_layers-2 run on all B * block_size rows identically to draft_model.forward.
        for idx in range(n_layers - 1):
            layer = dm.layers[idx]
            supports_pp = getattr(layer, "_supports_mhc_ping_pong", False)
            pp_kw: dict[str, Any] = {}
            if mhc_pool is not None and supports_pp:
                pp_kw["mhc_ping_pong"] = mhc_pool
            if supports_pp:
                nxt = dm.layers[idx + 1]
                if (
                    can_junc_comb
                    and getattr(nxt, "_supports_mhc_ping_pong", False)
                    and int(getattr(nxt, "mhc_comm_handle", -1)) >= 0
                    and getattr(nxt, "mhc_reduce_attn_entry", False)
                ):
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

        # Final Draft Layer (Layer 2):
        # 1. Run attn_entry on all B * block_size rows with split_mixes=use_split_mixes so
        #    mhc_mixes overlaps on the side stream with K5/WQB/SWA/forward_mtp; sync right
        #    before trimming post_mix/res_mix/attn_pre.
        last_comb = hidden_states if isinstance(hidden_states, tuple) else None
        last_x = None if last_comb is not None else hidden_states
        num_tokens = int(input_ids.shape[0])
        supports_pp_last = getattr(last_layer, "_supports_mhc_ping_pong", False)
        attn_out_bufs = (
            mhc_pool.next_slot(residual)
            if (mhc_pool is not None and supports_pp_last)
            else None
        )
        probe_tensor = last_x if last_x is not None else residual
        attn = last_layer.attn
        attn_fp8_bufs = (
            mhc_pool.fp8_buffers()
            if (
                mhc_pool is not None
                and supports_pp_last
                and num_tokens > 32
                and probe_tensor is not None
                and last_layer.mhc._can_use_native_mhc(probe_tensor)
                and (residual is not None or (last_x is not None and last_x.dim() == 2))
                and getattr(attn, "_prealigned_k128_k5", False)
                and has_native_mhc_fp8_epilogue()
                and has_native_mhc_attn_k5_from_fp8()
            )
            else None
        )
        skip_bf16_attn_normed = bool(
            attn_fp8_bufs is not None
            and getattr(attn, "_should_use_native_k5", lambda _: False)(num_tokens)
            and getattr(attn, "_small_t_wqa_wkv", None) is not None
        )
        residual, post_mix, res_mix, attn_in, attn_pre, _ = last_layer.mhc.attn_entry(
            last_x,
            residual,
            pre_mix,
            post_mix,
            res_mix,
            last_layer.attn_norm.weight,
            last_layer.attn_norm.variance_epsilon,
            engram_fn=None,
            engram_fused=None,
            capture_previous_aux=False,
            aux_out=None,
            reduce_results=last_layer.mhc_reduce_attn_entry,
            mhc_comm_handle=last_layer.mhc_comm_handle,
            split_mixes=use_split_mixes,
            defer_mixes=False,
            out_buffers=attn_out_bufs,
            fp8_out_buffers=attn_fp8_bufs,
            skip_bf16_normed=skip_bf16_attn_normed,
            combine_inputs=last_comb,
        )

        # 2. Run Layer 2 K5 + WQB/RoPE + SWA insert + forward_mtp on ALL B * block_size rows
        #    so non-causal block attention over all 128 history + 5 block keys stays bit-exact.
        k5_pair = (
            (attn._small_t_wqa_wkv or attn._row_major_fp8_pair(attn.fused_wqa_wkv, attn.hidden_size))
            if (
                attn._should_use_native_k5(num_tokens)
                and attn_in.is_cuda
                and attn_in.dtype == torch.bfloat16
                and ops.has_native_attn_proj()
            )
            else None
        )
        if k5_pair is not None:
            k5_fp8_op = (
                getattr(getattr(torch.ops, "keel_deepseek_v41", None), "mhc_attn_k5_from_fp8", None)
                if (
                    attn_fp8_bufs is not None
                    and num_tokens > 32
                    and attn._prealigned_k128_k5
                    and ops.has_native_ops()
                )
                else None
            )
            if k5_fp8_op is not None:
                assert attn_fp8_bufs is not None
                qr, kv = k5_fp8_op(
                    attn_fp8_bufs[0],
                    attn_fp8_bufs[1],
                    k5_pair[0],
                    k5_pair[1],
                    attn.q_norm.weight.data,
                    attn.kv_norm.weight.data,
                    float(attn.eps),
                )
            else:
                qr, kv = ops.attn_k5_small_t(
                    attn_in,
                    k5_pair[0],
                    k5_pair[1],
                    attn.q_norm.weight.data,
                    attn.kv_norm.weight.data,
                    rms_eps=attn.eps,
                    act_blk128=(k5_pair[1].dtype == torch.float32 or num_tokens >= 1024),
                )
        else:
            qr_kv = attn.fused_wqa_wkv(attn_in)[0]
            if (
                qr_kv.is_cuda
                and qr_kv.dtype == torch.bfloat16
                and ops.has_native_dual_rmsnorm_split()
            ):
                qr, kv = ops.attn_dual_rmsnorm_split(
                    qr_kv,
                    attn.q_norm.weight.data,
                    attn.kv_norm.weight.data,
                    rms_eps=attn.eps,
                )
            else:
                from .attention import fused_q_kv_rmsnorm

                qr, kv = qr_kv.split([attn.q_lora_rank, attn.head_dim], dim=-1)
                qr, kv = fused_q_kv_rmsnorm(
                    qr, kv, attn.q_norm.weight.data, attn.kv_norm.weight.data, attn.eps
                )

        swa_ring = attn.workspace.swa_rings[attn.layer_id]
        swa_meta = step_meta.swa_metadata
        mode = step_meta.mode
        q_roped_in_wqb = False
        pair_wqb = None
        if (
            attn._should_use_native_wqb(num_tokens)
            and qr.is_cuda
            and qr.dtype == torch.bfloat16
            and ops.has_native_attn_proj()
        ):
            pair_wqb = attn._small_t_wq_b or attn._row_major_fp8_pair(attn.wq_b, attn.q_lora_rank)
        fuse_rope = pair_wqb is not None and attn._should_fuse_wqb_rope(num_tokens, positions)
        overlap_swa_stream = attn.aux_streams[0] if attn.aux_streams else None
        if (
            fuse_rope
            and overlap_swa_stream is not None
            and len(attn.ln_events) >= 2
            and num_tokens <= 128
        ):
            assert pair_wqb is not None
            cur_stream = torch.cuda.current_stream(qr.device)
            ev_swa_fork, ev_swa_join = attn.ln_events[0], attn.ln_events[1]
            ev_swa_fork.record(cur_stream)
            with torch.cuda.stream(overlap_swa_stream):
                overlap_swa_stream.wait_event(ev_swa_fork)
                attn._insert_swa_and_rope_q(kv, None, positions, swa_ring, swa_meta, mode)
                ev_swa_join.record(overlap_swa_stream)
            q = ops.attn_wqb_rope(
                qr,
                pair_wqb[0],
                pair_wqb[1],
                positions,
                attn.rotary_emb.cos_sin_cache,
                head_dim=attn.head_dim,
                nope_dim=attn.nope_head_dim,
                act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
            )
            cur_stream.wait_event(ev_swa_join)
        else:
            if pair_wqb is not None:
                if fuse_rope:
                    q = ops.attn_wqb_rope(
                        qr,
                        pair_wqb[0],
                        pair_wqb[1],
                        positions,
                        attn.rotary_emb.cos_sin_cache,
                        head_dim=attn.head_dim,
                        nope_dim=attn.nope_head_dim,
                        act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                    )
                    q_roped_in_wqb = True
                else:
                    q = ops.attn_wqb_small_t(
                        qr,
                        pair_wqb[0],
                        pair_wqb[1],
                        head_dim=attn.head_dim,
                        act_blk128=(pair_wqb[1].dtype == torch.float32 or num_tokens >= 1024),
                    )
            elif attn._bf16_wq_b is not None:
                q = F.linear(qr, attn._bf16_wq_b).view(
                    num_tokens, attn.n_local_heads, attn.head_dim
                )
            else:
                q = attn.wq_b(qr).view(num_tokens, attn.n_local_heads, attn.head_dim)
            attn._insert_swa_and_rope_q(
                kv,
                None if q_roped_in_wqb else q,
                positions,
                swa_ring,
                swa_meta,
                mode,
            )
        if attn.padded_heads > attn.n_local_heads:
            q_padded = torch.zeros(
                (num_tokens, attn.padded_heads, attn.head_dim),
                dtype=q.dtype,
                device=q.device,
            )
            q_padded[:, : attn.n_local_heads, :] = q
            q = q_padded

        attn_out = torch.empty(
            (num_tokens, attn.padded_heads, attn.head_dim),
            dtype=attn_in.dtype,
            device=attn_in.device,
        )
        attn.mla_backend.forward_mtp(
            q=q,
            swa_cache=swa_ring,
            swa_metadata=swa_meta,
            scale=attn.scale,
            attn_sink=attn.attn_sink,
            n_local_heads=attn.n_local_heads,
            output=attn_out,
            rope=attn.rotary_emb.cos_sin_cache,
        )

        # 3. Trim rows K..block_size-1 BEFORE WO, mHC ffn_entry, MoE, and mHC final_collapse!
        attn_out_trim = _trim_block_rows(attn_out, num_blocks, block_size, active_steps)
        wo_out_trim = attn._project_wo_a_bf16_direct(attn_out_trim)
        if use_split_mixes:
            # The no-argument sync op uses the calling thread's current device.
            with torch.cuda.device(residual.device):
                ops.mhc_sync_mixes()
        quad_trim_op = getattr(
            getattr(torch.ops, "keel_deepseek_v41", None), "mhc_trim_block_rows_quad", None
        )
        if (
            quad_trim_op is not None
            and residual.is_cuda
            and residual.dtype == torch.bfloat16
            and residual.dim() == 3
            and residual.shape[1] == 4
            and residual.shape[2] == ops.HIDDEN_SIZE
            and active_steps < block_size
        ):
            res_trim, pre_trim, post_trim, rmix_trim = quad_trim_op(
                residual, attn_pre, post_mix, res_mix, num_blocks, block_size, active_steps
            )
        else:
            res_trim = _trim_block_rows(residual, num_blocks, block_size, active_steps)
            pre_trim = _trim_block_rows(attn_pre, num_blocks, block_size, active_steps)
            post_trim = _trim_block_rows(post_mix, num_blocks, block_size, active_steps)
            rmix_trim = _trim_block_rows(res_mix, num_blocks, block_size, active_steps)

        t_ffn = int(wo_out_trim.shape[0])
        defer_ffn = bool(use_split_mixes and last_layer._should_defer_ffn_mixes(t_ffn))
        ffn_tp = int(getattr(last_layer.ffn, "tp_size", 1))
        draft_high_t_min = 240 if ffn_tp <= 4 else 256
        shared_exp = getattr(last_layer.ffn, "shared_experts", None)
        shared_can_k128 = (
            shared_exp is not None
            and getattr(shared_exp, "can_use_prequant_k128", lambda _: False)(t_ffn)
        )
        raw_fp8_tok = mhc_pool.fp8_tok_buffers() if mhc_pool is not None else None
        ffn_fp8_tok = (
            (raw_fp8_tok[0][:t_ffn], raw_fp8_tok[1][:t_ffn])
            if (
                raw_fp8_tok is not None
                and t_ffn >= draft_high_t_min
                and t_ffn <= 16384
                and getattr(last_layer.ffn, "_b1_w13", None) is not None
                and getattr(last_layer.ffn, "_b1_w2", None) is not None
                and has_native_mhc_fp8_tok_epilogue()
            )
            else None
        )
        share_tok_with_shared_mlp = (
            ffn_fp8_tok is not None
            and shared_can_k128
            and os.environ.get("KEEL_DEEPSEEK_V41_SHARED_MLP_FP8_TOK", "1") != "0"
        )
        ffn_fp8_k128 = ffn_fp8_tok if share_tok_with_shared_mlp else None
        ffn_gate = getattr(last_layer.ffn, "gate", None)
        skip_ffn_bf16 = bool(
            ffn_fp8_tok is not None
            and (shared_exp is None or share_tok_with_shared_mlp)
            and 160 <= t_ffn <= 768
            and ffn_gate is not None
            and getattr(ffn_gate, "weight", None) is not None
            and ffn_gate.weight.dtype == torch.bfloat16
            and os.environ.get("KEEL_DEEPSEEK_V41_ROUTER_FP8", "0") not in ("", "0")
            and getattr(getattr(torch.ops, "keel_deepseek_v41", None), "moe_router_topk_fp8", None)
            is not None
        )
        residual, post_mix, res_mix, ffn_in, pre_mix = last_layer.mhc.ffn_entry(
            wo_out_trim,
            res_trim,
            pre_trim,
            post_trim,
            rmix_trim,
            last_layer.ffn_norm.weight,
            last_layer.ffn_norm.variance_epsilon,
            reduce_results=last_layer.mhc_reduce_ffn_entry,
            mhc_comm_handle=last_layer.mhc_comm_handle,
            split_mixes=use_split_mixes,
            defer_mixes=defer_ffn,
            out_buffers=None,
            fp8_tok_out_buffers=ffn_fp8_tok,
            skip_bf16_normed=skip_ffn_bf16,
        )

        eff_reduce_ffn = last_layer.ffn.reduce_results
        ffn_hook = mhc_launch_deferred_mixes if defer_ffn else None
        ffn_out: Any = None
        if (
            can_fc_comb
            and not eff_reduce_ffn
            and last_layer.mhc_comm_handle >= 0
            and hasattr(last_layer.ffn, "forward_uncombined")
        ):
            fuse_ok = (t_ffn <= 24 or t_ffn >= 160) if ffn_tp >= 8 else True
            if fuse_ok:
                ffn_unc_kw: dict[str, Any] = {}
                if ffn_hook is not None:
                    ffn_unc_kw["after_router_hook"] = ffn_hook
                if ffn_fp8_k128 is not None:
                    ffn_unc_kw["prequant_fp8_k128"] = ffn_fp8_k128
                if ffn_fp8_tok is not None:
                    ffn_unc_kw["prequant_fp8_tok"] = ffn_fp8_tok
                if (
                    t_ffn >= min(draft_high_t_min, 160)
                    and getattr(last_layer.ffn, "supports_bf16_slots", False)
                    and os.environ.get("KEEL_DEEPSEEK_V41_MOE_BF16_SLOTS", "1") != "0"
                ):
                    ffn_unc_kw["bf16_slots"] = True
                ffn_out = (
                    last_layer.ffn.forward_uncombined(ffn_in, **ffn_unc_kw)
                    if ffn_unc_kw
                    else last_layer.ffn.forward_uncombined(ffn_in)
                )
        if ffn_out is None:
            ffn_kw: dict[str, Any] = {}
            if ffn_hook is not None:
                ffn_kw["after_router_hook"] = ffn_hook
            if ffn_fp8_k128 is not None:
                ffn_kw["prequant_fp8_k128"] = ffn_fp8_k128
            if ffn_fp8_tok is not None:
                ffn_kw["prequant_fp8_tok"] = ffn_fp8_tok
            ffn_out = (
                last_layer.ffn(ffn_in, **ffn_kw) if ffn_kw else last_layer.ffn(ffn_in)
            )

        final_comb = ffn_out if isinstance(ffn_out, tuple) else None
        final_x = None if final_comb is not None else ffn_out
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

    def set_cuda_graph_runner(self, runner: Any) -> None:
        self.cuda_graph_runner = runner

    def prepare(self, *, max_seqs: int, temperature: bool | float = False) -> None:
        """Prepare both greedy and stochastic fused Markov plans and reusable workspace."""
        _ = temperature
        self.greedy_plan_handle = ops.markov_prepare(self.tp_size, False)
        self.stochastic_plan_handle = ops.markov_prepare(self.tp_size, True)
        self._ensure_q_workspace(max_seqs)

    def set_hx_handle(self, hx_handle: int) -> None:
        self.hx_handle = int(hx_handle)

    def _ensure_q_logits_slab(self, local_vocab_w: int) -> torch.Tensor:
        """Lazily allocate contiguous ``[max_seqs, DRAFT_BLOCK_SIZE, W]`` q_logits slab on workspace."""
        if hasattr(self.workspace, "ensure_draft_q_logits"):
            slab = self.workspace.ensure_draft_q_logits(local_vocab_w)
            self.workspace._draft_q_logits_slab = slab
            return slab
        slab = getattr(self.workspace, "_draft_q_logits_slab", None)
        max_seqs = int(self.workspace.max_seqs)
        block_size = ops.DRAFT_BLOCK_SIZE
        if (
            slab is None
            or slab.device != self.device
            or slab.shape != (max_seqs, block_size, local_vocab_w)
        ):
            slab = torch.empty(
                (max_seqs, block_size, local_vocab_w),
                dtype=torch.float32,
                device=self.device,
            )
            self.workspace._draft_q_logits_slab = slab
        return slab

    def _mark_confidence(self, slots: list[int], produced: bool) -> None:
        # Cancellation can move Verify into a different confidence bucket.
        if produced:
            self.confidence_slots.update(slots)
        elif self.confidence_slots:
            self.confidence_slots.difference_update(slots)

    def clear_slot(self, slot: int) -> None:
        self._slot_has_q_logits.discard(slot)
        self.confidence_slots.discard(slot)
        self._slot_q_logits.pop(slot, None)

    def get_slot_q_logits(self, slot: int) -> torch.Tensor | None:
        if slot in self._slot_has_q_logits:
            slab = getattr(self.workspace, "_draft_q_logits_slab", None)
            if slab is not None and 0 <= slot < slab.shape[0]:
                return slab[slot]
        return self._slot_q_logits.get(slot)

    def _get_banned_graph_bufs(
        self, bucket_rows: int, base_stride: int, banned_cap: int
    ) -> tuple[BannedTokenBuffer, torch.Tensor]:
        key = (bucket_rows, base_stride, banned_cap)
        cached = self._banned_bufs.get(key)
        if cached is not None:
            return cached
        buffer = BannedTokenBuffer(bucket_rows, banned_cap, self.device)
        row_reqs = (
            torch.arange(bucket_rows, dtype=torch.int32, device=self.device)
            .unsqueeze(1)
            .expand(bucket_rows, base_stride)
            .reshape(-1)
            .contiguous()
        )
        cached = (buffer, row_reqs)
        self._banned_bufs[key] = cached
        return cached

    def clear_retired_workspaces(self) -> None:
        """Release retired MTP workspaces after captured CUDA Graphs are cleared."""
        self._retired_q_workspaces.clear()

    def _ensure_q_workspace(self, num_reqs: int) -> torch.Tensor:
        needed = max(ops.markov_q_workspace_bytes(num_reqs * ops.DRAFT_BLOCK_SIZE), 256)
        if (
            self._q_workspace is None
            or self._q_workspace.device != self.device
            or self._q_workspace.numel() < needed
        ):
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                return torch.empty((needed,), dtype=torch.uint8, device=self.device)
            new_ws = torch.empty((needed,), dtype=torch.uint8, device=self.device)
            if self._q_workspace is not None:
                self._retired_q_workspaces.append(self._q_workspace)
            self._q_workspace = new_ws
        return self._q_workspace

    def _get_rng_state(
        self,
        member_slots: list[int],
        rng_seeds_override: list[int] | None,
        rng_counters_override: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ws_seed = getattr(self.workspace, "rng_seed", None)
        ws_ctr = getattr(self.workspace, "rng_counter", None)
        if rng_seeds_override is not None:
            seeds = torch.tensor(rng_seeds_override, dtype=torch.int64, device=self.device)
        elif ws_seed is not None:
            idx = torch.tensor(member_slots, dtype=torch.long, device=self.device)
            seeds = ws_seed.index_select(0, idx).contiguous()
        else:
            seeds = torch.zeros((len(member_slots),), dtype=torch.int64, device=self.device)

        if rng_counters_override is not None:
            counters = torch.tensor(
                rng_counters_override, dtype=torch.int64, device=self.device
            )
        elif ws_ctr is not None:
            idx = torch.tensor(member_slots, dtype=torch.long, device=self.device)
            counters = ws_ctr.index_select(0, idx).contiguous()
        else:
            counters = torch.zeros((len(member_slots),), dtype=torch.int64, device=self.device)
        return seeds, counters

    def _draft_controls(
        self, states: list[Any] | None, widths: list[int], cap: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update fixed graph addresses, clearing stale rows on bucket reuse."""
        if states and (len(states) > cap or len(states) != len(widths)):
            raise ValueError("invalid Draft control geometry")
        packed = self._control_buffers.get(cap)
        if packed is None:
            with torch.inference_mode(False):
                packed = torch.full(
                    (9 * cap,), -1, dtype=torch.int32, device=self.device
                )
                self._control_buffers[cap] = packed
                self._control_hosts[cap] = torch.empty_like(packed, device="cpu")
            self._control_views[cap] = (
                packed[: 4 * cap].view(cap, 4),
                packed[4 * cap :].view(cap, 5),
            )
            self._control_keys[cap] = ()
        # All ranks bind the same immutable program at acquire. Only a
        # deterministic global singleton may bypass a Markov exchange.
        entries = []
        native = self._grammar is not None and self._grammar.plans.available
        allow_host_forced = not bool(getattr(self, "followerless_shared_grammar", False))
        for i, st in enumerate(states or ()):
            bans = tuple(st.dynamic_banned_tokens())
            if len(bans) > 4:
                raise ValueError("too many dynamic Draft bans")
            # Native Markov reads device hints from the request descriptors.
            # In shared mode only dynamic bans remain in the control slab.
            if not allow_host_forced and (
                native
                or not is_device_plan_slot(st)
                or st.grammar_matcher.device_plan() is None
            ):
                if bans:
                    entries.append((i, bans, ()))
                continue
            forced = []
            matcher = st.grammar_matcher
            if (
                matcher is not None
                and st.is_grammar_active()
                and not (native and matcher.device_plan() is not None)
            ):
                width = min(widths[i], ops.DRAFT_BLOCK_SIZE)
                suffix = matcher.peek_forced_suffix(width)
                for token in suffix:
                    if (
                        not 0 <= token < self.cfg.vocab_size
                        or token in st.banned_tokens
                        or token in st.dynamic_banned_tokens(forced)
                    ):
                        break
                    forced.append(token)
            if bans or forced:
                entries.append((i, bans, tuple(forced)))
        key = tuple(entries)
        if self._control_keys.get(cap) != key:
            host = self._control_hosts[cap].fill_(-1)
            data = host.numpy()
            for row, banned, suffix in entries:
                data[4 * row : 4 * row + len(banned)] = banned
                start = 4 * cap + 5 * row
                data[start : start + len(suffix)] = suffix
            copy_host_mirror(packed, host)
            self._control_keys[cap] = key
        return self._control_views[cap]

    def close(self) -> None:
        if self._owned_ring is not None:
            self._owned_ring.close()
            if self.so_mask_ring is self._owned_ring:
                self.so_mask_ring = None
            self._owned_ring = None
        self.so_mask = None
        self._grammar = None

    def _grammar_buffers(self, local_width):
        if self._grammar is not None:
            return self._grammar
        if self.so_mask_ring is None:
            capacity = self.workspace.max_seqs
            self._owned_ring = self.so_mask_ring = OverlappedSoMaskRing(
                capacity * (1 + ops.DRAFT_BLOCK_SIZE),
                (local_width + 31) // 32,
                capacity,
                pin_memory=self.device.type == "cuda",
            )
        self._grammar = _DraftGrammarBuffers(
            self.device, self.workspace.max_seqs, local_width, self.so_mask_ring
        )
        return self._grammar

    @contextmanager
    def _publish_masks(
        self, states, widths, local_width, *, use_workspace_state: bool = False
    ):
        grammar = self._grammar_buffers(local_width)
        followerless = bool(getattr(self, "followerless_shared_grammar", False))
        shared_verify = bool(
            getattr(self.so_mask_ring, "is_shared_owner", False)
            or getattr(self.so_mask_ring, "is_shared_follower", False)
        )
        if followerless:
            # A Draft must leave headroom for Verify's bonus row.
            direct = grammar.plans.prepare(states or (), steps=ops.DRAFT_BLOCK_SIZE + 1)
            # Followers have only Plan matchers. Use the wire tracker for all
            # other rows, including temporarily ineligible Plan stacks.
            has_host = any(
                i not in grammar.plans.device_rows and st.is_constraint_active()
                for i, st in enumerate(states or ())
            )
            any_grammar = direct or has_host
        else:
            direct = grammar.plans.prepare(states or ())
            has_host = grammar.plans.has_host or (
                shared_verify
                and any(
                    i not in grammar.plans.device_rows and st.is_constraint_active()
                    for i, st in enumerate(states or ())
                )
            )
            any_grammar = direct or has_host or (
                not grammar.plans.available
                and any(st.is_grammar_active() for st in states or ())
            )
        if (
            not has_host
            and states
            and any(
                st.needs_trigger_preview(w)
                for st, w in zip(states, widths, strict=True)
            )
        ):
            has_host = any_grammar = True
        set_ws = getattr(grammar, "set_use_workspace_state", None)
        if set_ws is not None:
            # Gather touches only populated Plan descriptors. Other rows may
            # independently publish a host preview for a pending trigger.
            set_ws(bool(use_workspace_state and direct))
        if (direct and not has_host) or not any_grammar:
            if hasattr(self.so_mask_ring, "cancel_pending"):
                self.so_mask_ring.cancel_pending()
            elif hasattr(self.so_mask_ring, "discard_pending"):
                self.so_mask_ring.discard_pending()
            # Markov consumes the immutable plans in place. No CPU mask
            # publication or anchor materialization is needed in this mode.
            self.so_mask = None
            grammar.prepare(None, widths, 0)
            try:
                yield grammar
            finally:
                if direct:
                    grammar.plans.retire()
            return
        host_states = [getattr(st, "_base", st) for st in states]
        for i in grammar.plans.device_rows:
            # Preserve row numbering in the pinned draft matrix. Only
            # dynamic grammars need a detached host cursor.
            host_states[i] = copy(host_states[i])
            host_states[i].grammar_matcher = None
        # Only the indexed Verify path understands inactive suffix hints.
        # Plain dense grammar callers still require all continuation masks.
        if hasattr(self.so_mask_ring, "truncate_host_drafts"):
            self.so_mask_ring.truncate_host_drafts = len(host_states) > 1
        self.draft_step_seq, buf = self.so_mask_ring.arm_next_verify_overlap(
            host_states,
            [w + 1 for w in widths],
            self.rank * local_width,
            local_width,
        )
        self.so_mask = buf
        try:
            try:
                grammar.prepare(buf, widths, self.draft_step_seq)
                yield grammar
            finally:
                if self.device.type == "cuda":
                    if buf.published is None:
                        buf.published = torch.cuda.Event()
                    buf.published.record(torch.cuda.current_stream(self.device))
        except BaseException:
            if hasattr(self.so_mask_ring, "cancel_pending"):
                self.so_mask_ring.cancel_pending()
            buf.cancelled.set()
            raise
        finally:
            grammar.plans.retire()

    @torch.inference_mode()
    def execute(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        anchor_tokens: list[int],
        spec_widths: list[int],
        temperatures: list[float],
        draft_temperatures: list[float] | None = None,
        rng_seeds: list[int] | None = None,
        rng_counters: list[int] | None = None,
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        vllm_config: Any = None,
        slot_states: list[Any] | None = None,
        input_source_flags: list[int] | None = None,
        return_tensors: bool = False,
        async_d2h: bool = False,
        enqueue_async_d2h: bool = False,
        use_workspace_constraint_state: bool = False,
        require_gpu_verify_cg: bool = False,
        protected_keys: tuple[Any, ...] = (),
    ) -> MtpDraftOutput:
        """Run one MTP SpecDraft batch over ``B`` requests with exact 5-row noise blocks."""
        num_reqs = len(member_slots)
        self.so_mask = None
        if (
            not num_reqs
            or not _valid_members(
                self.workspace.max_seqs, member_slots, member_positions,
                anchor_tokens, spec_widths, temperatures, draft_temperatures,
                input_source_flags, slot_states,
            )
            or any(not 1 <= w <= ops.DRAFT_BLOCK_SIZE for w in spec_widths)
            or (
                slot_states is not None
                and any(st.slot != s for st, s in zip(slot_states, member_slots))
            )
        ):
            raise ValueError("invalid Markov draft batch or slot layout")
        if self.greedy_plan_handle == 0 or self.stochastic_plan_handle == 0:
            self.prepare(max_seqs=max(self.workspace.max_seqs, num_reqs))

        block_size = ops.DRAFT_BLOCK_SIZE
        flat_ids: list[int] | None = None

        w1 = self.draft_model.markov_w1_weight()
        w2 = self.draft_model.markov_w2_weight_shard(self.rank, self.tp_size)

        dtemps = (
            draft_temperatures
            if draft_temperatures is not None
            else list(temperatures)
        )
        # Greedy proposals need no probability distribution even for a stochastic target.
        any_stochastic = any(
            ops.effective_temperature(t, dt) > 0.0
            for t, dt in zip(temperatures, dtemps, strict=True)
        )
        active_steps = max(1, min(max(spec_widths, default=block_size - 1), block_size))
        skip_last = (not any_stochastic) and (active_steps < block_size)
        trim_lm = (
            active_steps < block_size
            and block_size > 1
            and self._has_draft_lm_head
        )
        trim_l2 = bool(
            trim_lm
            and self._can_trim_draft_l2
            and _draft_l2_trim_enabled()
        )
        max_banned_len = (
            max((len(st.banned_tokens) for st in slot_states), default=0)
            if slot_states is not None
            else 0
        )
        has_banned = max_banned_len > 0
        can_in_graph_banned = (
            not has_banned
            or (self._native_filt_avail and max_banned_len <= BANNED_CAPS[-1])
        )
        banned_cap = 0
        if has_banned and can_in_graph_banned:
            banned_cap = banned_capacity(max_banned_len)

        plan_handle = (
            self.stochastic_plan_handle if any_stochastic else self.greedy_plan_handle
        )
        effective_hx = (
            self.hx_handle
            if self.tp_size > 1
            else (self.hx_handle if self.hx_handle > 0 else -1)
        )

        # CUDA Graph fast path for SPEC_DRAFT (MTP) — supports in-graph banned_tokens & scatter.
        runner = self.cuda_graph_runner
        bucket_rows = None
        if (
            runner is not None
            and self.device.type == "cuda"
            and can_in_graph_banned
            and rng_seeds is None
            and rng_counters is None
        ):
            bucket_rows = runner.select_bucket(ExecMode.SPEC_DRAFT, num_reqs)
        trace = current_step_trace.get()
        if trace is not None:
            control_start = time.perf_counter_ns()
        dynamic, forced = self._draft_controls(
            slot_states, spec_widths, bucket_rows or num_reqs
        )
        if trace is not None:
            trace.add_elapsed("draft_controls_us", control_start)
        adv_mode = adaptive_verify_mode()
        adv_min_b = adaptive_verify_min_batch(adv_mode)
        want_conf_for_b = confidence_bucket_eligible(bucket_rows or num_reqs, adv_min_b)
        use_confidence = bool(
            confidence_head_ready(self.draft_model, mode=adv_mode)
            and want_conf_for_b
            and hasattr(self.workspace, "draft_confidence_probs")
        )
        if runner is not None:
            variant: tuple[Any, ...] = (
                (any_stochastic, active_steps, trim_lm)
                if not has_banned
                else (any_stochastic, active_steps, trim_lm, banned_cap)
            )
            has_draft_graph = (
                bucket_rows is not None
                and not runner.is_failed(ExecMode.SPEC_DRAFT, bucket_rows, variant)
                and runner.has_graph(ExecMode.SPEC_DRAFT, bucket_rows, variant)
            )
            draft_ready = True
            if has_draft_graph and not runner._precapturing:
                draft_ready = runner.ensure_graph_ready(
                    ExecMode.SPEC_DRAFT,
                    bucket_rows,
                    variant,
                    protected_keys=protected_keys,
                )
                if not draft_ready:
                    if require_gpu_verify_cg or getattr(
                        self.workspace, "_mtp_dependent_pos", False
                    ):
                        raise _DraftRequiresVerifySyncError(
                            "SPEC_DRAFT graph reload OOM while paired SPEC_VERIFY "
                            "is un-finalized"
                        )
                    runner.record_eager_fallback(
                        ExecMode.SPEC_DRAFT, num_reqs, "draft_graph_reload_oom"
                    )
            if (
                draft_ready
                and bucket_rows is not None
                and not runner.is_failed(ExecMode.SPEC_DRAFT, bucket_rows, variant)
                and (runner._precapturing or has_draft_graph)
            ):
                local_vocab_w = int(w2.shape[0])
                use_direct_slab_buf = bool(any_stochastic and self._in_graph_scatter)
                bufs: StaticGraphStepBuffers = runner.get_or_create_buffers(
                    ExecMode.SPEC_DRAFT,
                    bucket_rows,
                    variant,
                    lambda: StaticGraphStepBuffers(
                        mode="mtp",
                        bucket_reqs=bucket_rows,
                        cfg=self.cfg,
                        workspace=self.workspace,
                        stochastic=any_stochastic,
                        local_vocab_width=0 if use_direct_slab_buf else local_vocab_w,
                    ),
                )
                # C++ pack_mtp_pinned constructs [anchor, noise, ..., noise] directly into pinned
                # staging when flat_ids is empty, avoiding per-step Python list construction.
                if bufs._pack_mtp_op is not None and bufs._use_gpu_gather:
                    mtp_flat_ids: list[int] = []
                else:
                    if flat_ids is None:
                        flat_ids = build_mtp_block_tokens(
                            anchor_tokens,
                            noise_token_id=ops.DSPARK_NOISE_TOKEN_ID,
                            block_size=block_size,
                        )
                    mtp_flat_ids = flat_ids
                if trace is not None:
                    pack_start = time.perf_counter_ns()
                draft_tk, draft_tp, draft_mp = (
                    _extract_slot_draft_filters(
                        slot_states, num_reqs, int(self.cfg.vocab_size)
                    )
                    if any_stochastic
                    else (None, None, None)
                )
                if bufs.populate_mtp(
                    member_slots=member_slots,
                    member_positions=member_positions,
                    anchor_tokens=anchor_tokens,
                    flat_ids=mtp_flat_ids,
                    temperatures=temperatures,
                    draft_temperatures=dtemps,
                    input_source_flags=input_source_flags,
                    top_k=draft_tk,
                    top_p=draft_tp,
                    min_p=draft_mp,
                ):
                    if trace is not None:
                        trace.add_elapsed("pack_metadata_us", pack_start)
                    base_stride = active_steps if trim_lm else block_size
                    banned_dev: torch.Tensor | None = None
                    banned_row_reqs: torch.Tensor | None = None
                    if has_banned:
                        assert slot_states is not None
                        buffer, banned_row_reqs = self._get_banned_graph_bufs(
                            bucket_rows, base_stride, banned_cap
                        )
                        buffer.populate(slot_states)
                        banned_dev = buffer.ids

                    q_workspace = self._ensure_q_workspace(bucket_rows) if any_stochastic else None
                    q_logits_slab = (
                        self._ensure_q_logits_slab(local_vocab_w)
                        if any_stochastic
                        else None
                    )
                    in_graph_scatter = self._in_graph_scatter
                    direct_slab_write = bool(
                        any_stochastic and q_logits_slab is not None and in_graph_scatter
                    )
                    ws_q_stats = getattr(self.workspace, "draft_q_stats", None)
                    copy_w = min(block_size, int(self.workspace.draft_tokens.shape[1]))

                    grammar = self._grammar_buffers(local_vocab_w)
                    if not runner.has_graph(ExecMode.SPEC_DRAFT, bucket_rows, variant):
                        def _mtp_graph_body() -> None:
                            bufs.gather_workspace_state()
                            def _run_draft() -> torch.Tensor:
                                if trim_l2:
                                    return self._forward_draft_layer2_trimmed(
                                        bufs.input_ids,
                                        bufs.positions,
                                        bufs.step_meta,
                                        num_blocks=bucket_rows,
                                        block_size=block_size,
                                        active_steps=active_steps,
                                    )
                                return self.draft_model.forward(
                                    bufs.input_ids, bufs.positions, bufs.step_meta
                                )

                            if vllm_config is not None:
                                from vllm.forward_context import set_forward_context

                                with set_forward_context(attn_metadata={}, vllm_config=vllm_config):
                                    head_h = _run_draft()
                            else:
                                head_h = _run_draft()
                            if trim_l2:
                                bl_2d = self.draft_model.compute_sharded_base_logits(head_h)
                            elif trim_lm:
                                if getattr(self, "_draft_supports_strided_lm", None) is None:
                                    import inspect as _inspect

                                    self._draft_supports_strided_lm = (
                                        "block_size"
                                        in _inspect.signature(
                                            self.draft_model.compute_sharded_base_logits
                                        ).parameters
                                    )
                                if self._draft_supports_strided_lm:
                                    bl_2d = self.draft_model.compute_sharded_base_logits(
                                        head_h,
                                        block_size=block_size,
                                        active_steps=active_steps,
                                    )
                                else:
                                    act_h = (
                                        head_h.view(bucket_rows, block_size, -1)[:, :active_steps, :]
                                        .reshape(bucket_rows * active_steps, -1)
                                    )
                                    bl_2d = self.draft_model.compute_sharded_base_logits(act_h)
                            else:
                                bl_2d = self.draft_model.compute_sharded_base_logits(head_h)

                            if banned_dev is not None:
                                apply_logits_mask_penalties_sharded(
                                    bl_2d,
                                    vocab_begin=self.rank * local_vocab_w,
                                    row_requests=banned_row_reqs,
                                    banned_tokens=banned_dev,
                                    banned_fill_value=float("-inf"),
                                )

                            assert bufs.anchors is not None and bufs.draft_tokens_out is not None
                            if (
                                grammar.plans.available
                                and grammar.plans.supports_verify_draft_overlap
                            ):
                                grammar.plans.gather_draft_state(
                                    device_req_count=bufs.device_requests,
                                    req_slot_ids=bufs.req_slot_ids[:bucket_rows],
                                    use_workspace_flag=grammar.use_workspace_state,
                                    slot_states=self.workspace.constraint_plan_state,
                                    slot_stacks=self.workspace.constraint_plan_stack,
                                )
                            ops.markov_draft_step(
                                plan_handle=plan_handle,
                                hx_handle=effective_hx,
                                base_logits=bl_2d,
                                w1=w1,
                                w2=w2,
                                anchors=bufs.anchors,
                                device_req_count=bufs.device_requests,
                                temperatures=(
                                    bufs.temperatures if any_stochastic else None
                                ),
                                draft_temperatures=(
                                    bufs.draft_temperatures if any_stochastic else None
                                ),
                                rng_seed=bufs.rng_seed if any_stochastic else None,
                                rng_counter=(
                                    bufs.rng_counter if any_stochastic else None
                                ),
                                anchor_positions=(
                                    bufs.anchor_positions if any_stochastic else None
                                ),
                                skip_last_proposal=skip_last,
                                draft_tokens_out=bufs.draft_tokens_out,
                                q_stats_out=(
                                    bufs.q_stats_out if any_stochastic else None
                                ),
                                q_logits_out=(
                                    q_logits_slab if direct_slab_write
                                    else bufs.q_logits_out
                                ) if any_stochastic else None,
                                q_logits_slot_ids=(
                                    bufs.req_slot_ids if direct_slab_write else None
                                ),
                                q_workspace=q_workspace,
                                active_steps=active_steps,
                                dynamic_banned_tokens=dynamic,
                                forced_draft_tokens=forced,
                                step0_grammar_bitmask=grammar.masks,
                                step0_grammar_active=grammar.active,
                                constraint_requests=grammar.plans.requests if grammar.plans.available else None,
                                constraint_forced=grammar.plans.forced_tables,
                                top_k=bufs.draft_top_k if any_stochastic else None,
                                top_p=bufs.draft_top_p if any_stochastic else None,
                                min_p=bufs.draft_min_p if any_stochastic else None,
                            )
                            grammar.publish(bufs.draft_tokens_out, bufs.device_requests)

                            if use_confidence:
                                self._emit_draft_confidence(
                                    head_hidden=head_h,
                                    w1=w1,
                                    anchors=bufs.anchors,
                                    draft_tokens=bufs.draft_tokens_out,
                                    req_slot_ids=bufs.req_slot_ids,
                                    device_req_count=bufs.device_requests,
                                    head_stride=active_steps if trim_l2 else block_size,
                                    active_steps=active_steps,
                                )

                            if in_graph_scatter:
                                torch.ops.keel_deepseek_v41.scatter_mtp_workspace_state(
                                    bufs.req_slot_ids,
                                    bufs.device_requests,
                                    bufs.draft_tokens_out if copy_w > 0 else None,
                                    self.workspace.draft_tokens if copy_w > 0 else None,
                                    int(copy_w),
                                    bufs.q_stats_out if (any_stochastic and ws_q_stats is not None) else None,
                                    ws_q_stats if (any_stochastic and ws_q_stats is not None) else None,
                                    None if direct_slab_write else (bufs.q_logits_out if q_logits_slab is not None else None),
                                    None if direct_slab_write else q_logits_slab,
                                )

                        graph_ok = runner.try_capture_bucket(
                            ExecMode.SPEC_DRAFT,
                            bucket_rows,
                            _mtp_graph_body,
                            variant=variant,
                        )
                    else:
                        graph_ok = True

                    if graph_ok:
                        if getattr(runner, "_precapturing", False) and (
                            os.environ.get("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "1")
                            .strip()
                            .lower()
                            not in ("0", "false", "no", "off")
                        ):
                            assert (
                                bufs.draft_tokens_out is not None
                                and bufs.q_stats_out is not None
                            )
                            return MtpDraftOutput(
                                draft_tokens_per_req=[[] for _ in range(num_reqs)],
                                draft_tokens_tensor=bufs.draft_tokens_out[:num_reqs],
                                q_stats=bufs.q_stats_out[:num_reqs],
                                q_logits=None,
                                draft_input_ids=bufs.input_ids[: num_reqs * block_size],
                            )
                        if trace is not None:
                            masks_start = time.perf_counter_ns()
                        with self._publish_masks(
                            slot_states,
                            spec_widths,
                            local_vocab_w,
                            use_workspace_state=use_workspace_constraint_state,
                        ):
                            if trace is not None:
                                trace.add_elapsed("draft_masks_us", masks_start)
                            runner.replay(ExecMode.SPEC_DRAFT, bucket_rows, variant=variant)
                        assert bufs.draft_tokens_out is not None and bufs.q_stats_out is not None
                        d2h_pin: torch.Tensor | None = None
                        d2h_ev: torch.cuda.Event | None = None
                        if enqueue_async_d2h and not async_d2h:
                            d2h_pin, d2h_ev = bufs.enqueue_d2h_draft(num_reqs)
                        draft_out_slice = bufs.draft_tokens_out[:num_reqs]
                        q_stats_slice = bufs.q_stats_out[:num_reqs]
                        q_logits_slice = (
                            None
                            if direct_slab_write
                            else (
                                bufs.q_logits_out[: num_reqs * block_size]
                                if (any_stochastic and bufs.q_logits_out is not None)
                                else None
                            )
                        )
                        self._mark_confidence(member_slots, use_confidence)
                        return self._finalize_outputs(
                            member_slots=member_slots,
                            spec_widths=spec_widths,
                            block_size=block_size,
                            slot_idx=bufs.safe_slot_idx[:num_reqs],
                            draft_tokens_out=draft_out_slice,
                            q_stats_out=q_stats_slice,
                            q_logits_out=q_logits_slice,
                            draft_input_ids=bufs.input_ids[: num_reqs * block_size],
                            any_stochastic=any_stochastic,
                            clone_tensors=return_tensors,
                            already_scattered=in_graph_scatter,
                            direct_slab_write=direct_slab_write,
                            q_logits_slab=q_logits_slab,
                            async_d2h=(async_d2h or enqueue_async_d2h),
                            d2h_pin=d2h_pin,
                            d2h_event=d2h_ev,
                        )

        if flat_ids is None:
            flat_ids = build_mtp_block_tokens(
                anchor_tokens,
                noise_token_id=ops.DSPARK_NOISE_TOKEN_ID,
                block_size=block_size,
            )
        draft_input_ids = torch.tensor(flat_ids, dtype=torch.int32, device=self.device)

        positions, step_meta = self.meta_builder.build(
            mode="mtp",
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=[block_size] * num_reqs,
            page_tables=page_tables or {},
        )

        # Forward 3-layer SWA-only draft backbone (non-causal 128 hist + 5 block = 133 keys).
        def _run_draft_eager() -> torch.Tensor:
            if trim_l2 and num_reqs > 0:
                return self._forward_draft_layer2_trimmed(
                    draft_input_ids,
                    positions,
                    step_meta,
                    num_blocks=num_reqs,
                    block_size=block_size,
                    active_steps=active_steps,
                )
            return self.draft_model.forward(draft_input_ids, positions, step_meta)

        if vllm_config is not None:
            from vllm.forward_context import set_forward_context

            with set_forward_context(attn_metadata={}, vllm_config=vllm_config):
                head_hidden = _run_draft_eager()
        else:
            head_hidden = _run_draft_eager()

        base_stride = active_steps if (trim_lm and num_reqs > 0) else block_size
        if trim_l2 and num_reqs > 0:
            base_logits = self.draft_model.compute_sharded_base_logits(head_hidden)
            local_vocab_width = base_logits.shape[-1]
        elif trim_lm and num_reqs > 0:
            active_hidden = (
                head_hidden.view(num_reqs, block_size, -1)[:, :active_steps, :]
                .reshape(num_reqs * active_steps, -1)
            )
            base_logits = self.draft_model.compute_sharded_base_logits(active_hidden)
            local_vocab_width = base_logits.shape[-1]
        else:
            base_logits = self.draft_model.compute_sharded_base_logits(head_hidden)
            local_vocab_width = base_logits.shape[-1]

        if slot_states is not None and has_banned:
            if self._native_filt_avail and max_banned_len <= BANNED_CAPS[-1]:
                bt_h = torch.full((num_reqs, max_banned_len), -1, dtype=torch.int32)
                for b, st in enumerate(slot_states):
                    if st.banned_tokens:
                        bt_h[b, : len(st.banned_tokens)].copy_(
                            get_cached_banned_tensor(st.banned_tokens)
                        )
                row_reqs = (
                    torch.arange(num_reqs, dtype=torch.int32, device=self.device)
                    .unsqueeze(1)
                    .expand(num_reqs, base_stride)
                    .reshape(-1)
                    .contiguous()
                )
                apply_logits_mask_penalties_sharded(
                    base_logits,
                    vocab_begin=self.rank * local_vocab_width,
                    row_requests=row_reqs,
                    banned_tokens=bt_h.to(self.device),
                    banned_fill_value=float("-inf"),
                )
            else:
                for b, st in enumerate(slot_states):
                    if st.banned_tokens:
                        mask_banned_sharded_logits_(
                            base_logits[b * base_stride : (b + 1) * base_stride],
                            st.banned_tokens,
                            rank=self.rank,
                            tp_size=self.tp_size,
                        )

        anchors_t = torch.tensor(anchor_tokens, dtype=torch.int32, device=self.device)
        device_req_count = step_meta.swa_metadata.device_requests
        eff_temps = [ops.effective_temperature(t) for t in temperatures]
        eff_dtemps = [
            ops.effective_temperature(t, dt)
            for t, dt in zip(temperatures, dtemps, strict=True)
        ]
        temps_t = torch.tensor(eff_temps, dtype=torch.float32, device=self.device) if any_stochastic else None
        dtemps_t = torch.tensor(eff_dtemps, dtype=torch.float32, device=self.device) if any_stochastic else None
        rng_seed_t, rng_ctr_t = (
            self._get_rng_state(member_slots, rng_seeds, rng_counters)
            if any_stochastic
            else (None, None)
        )
        anchor_pos_t = step_meta.swa_metadata.committed_tokens if any_stochastic else None

        draft_tokens_out = torch.zeros(
            (num_reqs, block_size), dtype=torch.int32, device=self.device
        )
        q_stats_out = torch.zeros(
            (num_reqs, block_size, 3), dtype=torch.float32, device=self.device
        )
        q_logits_out: torch.Tensor | None = (
            torch.empty(
                (num_reqs * block_size, local_vocab_width),
                dtype=torch.float32,
                device=self.device,
            )
            if any_stochastic
            else None
        )
        q_workspace = self._ensure_q_workspace(num_reqs) if any_stochastic else None
        eager_tk, eager_tp, eager_mp = (
            _extract_slot_draft_filters(
                slot_states, num_reqs, int(self.cfg.vocab_size)
            )
            if any_stochastic
            else (None, None, None)
        )
        eager_tk_t = (
            torch.tensor(eager_tk, dtype=torch.int32, device=self.device)
            if eager_tk is not None
            else None
        )
        eager_tp_t = (
            torch.tensor(eager_tp, dtype=torch.float32, device=self.device)
            if eager_tp is not None
            else None
        )
        eager_mp_t = (
            torch.tensor(eager_mp, dtype=torch.float32, device=self.device)
            if eager_mp is not None
            else None
        )

        with self._publish_masks(
            slot_states, spec_widths, local_vocab_width
        ) as grammar:
            ops.markov_draft_step(
                dynamic_banned_tokens=dynamic,
                forced_draft_tokens=forced,
                step0_grammar_bitmask=grammar.masks,
                step0_grammar_active=grammar.active,
                constraint_requests=grammar.plans.requests if grammar.plans.available else None,
                constraint_forced=grammar.plans.forced_tables,
                top_k=eager_tk_t,
                top_p=eager_tp_t,
                min_p=eager_mp_t,
                plan_handle=plan_handle,
                hx_handle=effective_hx,
                base_logits=base_logits,
                w1=w1,
                w2=w2,
                anchors=anchors_t,
                device_req_count=device_req_count,
                temperatures=temps_t,
                draft_temperatures=dtemps_t,
                rng_seed=rng_seed_t,
                rng_counter=rng_ctr_t,
                anchor_positions=anchor_pos_t,
                skip_last_proposal=skip_last,
                draft_tokens_out=draft_tokens_out,
                q_stats_out=q_stats_out if any_stochastic else None,
                q_logits_out=q_logits_out,
                q_workspace=q_workspace,
                active_steps=active_steps,
            )
            if grammar.enabled:
                grammar.publish(draft_tokens_out, device_req_count)

        if use_confidence:
            self._emit_draft_confidence(
                head_hidden=head_hidden,
                w1=w1,
                anchors=anchors_t,
                draft_tokens=draft_tokens_out,
                req_slot_ids=step_meta.swa_metadata.req_slot_ids,
                device_req_count=device_req_count,
                head_stride=active_steps if trim_l2 else block_size,
                active_steps=active_steps,
            )

        slot_idx = step_meta.swa_metadata.req_slot_ids.to(torch.long)
        self._mark_confidence(member_slots, use_confidence)
        return self._finalize_outputs(
            member_slots=member_slots,
            spec_widths=spec_widths,
            block_size=block_size,
            slot_idx=slot_idx,
            draft_tokens_out=draft_tokens_out,
            q_stats_out=q_stats_out,
            q_logits_out=q_logits_out,
            draft_input_ids=draft_input_ids,
            any_stochastic=any_stochastic,
            clone_tensors=False,
            already_scattered=False,
            async_d2h=async_d2h,
        )

    def _finalize_outputs(
        self,
        *,
        member_slots: list[int],
        spec_widths: list[int],
        block_size: int,
        slot_idx: torch.Tensor,
        draft_tokens_out: torch.Tensor,
        q_stats_out: torch.Tensor,
        q_logits_out: torch.Tensor | None,
        draft_input_ids: torch.Tensor,
        any_stochastic: bool,
        clone_tensors: bool,
        already_scattered: bool,
        direct_slab_write: bool = False,
        q_logits_slab: torch.Tensor | None = None,
        async_d2h: bool = False,
        d2h_pin: torch.Tensor | None = None,
        d2h_event: torch.cuda.Event | None = None,
    ) -> MtpDraftOutput:
        num_reqs = len(member_slots)
        if not already_scattered:
            ws_q_stats = getattr(self.workspace, "draft_q_stats", None)
            ws_draft_width = self.workspace.draft_tokens.shape[1]
            copy_w = min(block_size, ws_draft_width)
            if copy_w > 0:
                self.workspace.draft_tokens[:, :copy_w].index_copy_(
                    0, slot_idx, draft_tokens_out[:, :copy_w]
                )
            if any_stochastic and ws_q_stats is not None:
                ws_q_stats[:, :block_size].index_copy_(0, slot_idx, q_stats_out[:, :block_size])
            if q_logits_out is not None:
                slab = self._ensure_q_logits_slab(int(q_logits_out.shape[-1]))
                slab.index_copy_(0, slot_idx, q_logits_out.view(num_reqs, block_size, -1))

        has_ql = (q_logits_out is not None) or direct_slab_write
        if has_ql:
            self._slot_has_q_logits.update(member_slots)
        else:
            self._slot_has_q_logits.difference_update(member_slots)
        if self._slot_q_logits:
            for slot in member_slots:
                self._slot_q_logits.pop(slot, None)

        if async_d2h and self.device.type == "cuda":
            draft_per_req: list[list[int]] = []
        else:
            if self.device.type == "cuda":
                if self._pin_draft_out is None or self._pin_draft_out.shape[0] < num_reqs:
                    self._pin_draft_out = torch.empty(
                        (max(num_reqs, 64), block_size), dtype=torch.int32, pin_memory=True
                    )
                pin_view = self._pin_draft_out[:num_reqs]
                pin_view.copy_(draft_tokens_out, non_blocking=False)
                draft_cpu = pin_view.tolist()
            else:
                draft_cpu = draft_tokens_out.cpu().tolist()

            draft_per_req = []
            for b, width in enumerate(spec_widths):
                w = max(1, min(int(width), block_size))
                draft_per_req.append(draft_cpu[b][:w])

        if clone_tensors and direct_slab_write and q_logits_slab is not None:
            q_logits_ret: torch.Tensor | None = (
                q_logits_slab.index_select(0, slot_idx).reshape(num_reqs * block_size, -1).contiguous()
            )
        elif clone_tensors and q_logits_out is not None:
            q_logits_ret = q_logits_out.clone()
        else:
            q_logits_ret = q_logits_out

        return MtpDraftOutput(
            draft_tokens_per_req=draft_per_req,
            draft_tokens_tensor=draft_tokens_out.clone() if clone_tensors else draft_tokens_out,
            q_stats=q_stats_out.clone() if clone_tensors else q_stats_out,
            q_logits=q_logits_ret,
            draft_input_ids=draft_input_ids.clone() if clone_tensors else draft_input_ids,
            d2h_pin=d2h_pin,
            d2h_event=d2h_event,
        )

    def prepare_fused_draft_graph(
        self,
        *,
        runner: Any,
        bucket_rows: int,
        member_slots: list[int],
        member_positions: list[int],
        anchor_tokens: list[int],
        spec_width: int,
        temperatures: list[float],
        draft_temperatures: list[float],
        slot_states: list[Any] | None,
        input_source_flags: list[int],
        vllm_config: Any = None,
        any_stochastic: bool = False,
        dependent_pos: bool = False,
        build_body: bool = True,
    ) -> tuple[StaticGraphStepBuffers, Any, bool, torch.Tensor | None] | None:
        """Populate static MTP buffers and optionally build the Draft body for a fused Spec graph."""
        num_reqs = len(member_slots)
        if (
            self.device.type != "cuda"
            or not self._in_graph_scatter
            or not 0 < num_reqs <= bucket_rows
        ):
            return None
        if self.greedy_plan_handle == 0 or self.stochastic_plan_handle == 0:
            self.prepare(max_seqs=max(self.workspace.max_seqs, num_reqs))

        block_size = ops.DRAFT_BLOCK_SIZE
        active_steps = max(1, min(int(spec_width), block_size))
        skip_last = (not any_stochastic) and (active_steps < block_size)
        trim_lm = (
            active_steps < block_size
            and block_size > 1
            and self._has_draft_lm_head
        )
        trim_l2 = bool(
            trim_lm
            and self._can_trim_draft_l2
            and _draft_l2_trim_enabled()
        )
        w1 = self.draft_model.markov_w1_weight()
        w2 = self.draft_model.markov_w2_weight_shard(self.rank, self.tp_size)
        local_vocab_w = int(w2.shape[0])

        banned_cap = BANNED_CAPS[-1] if (any_stochastic and self._native_filt_avail) else 0
        if any_stochastic and banned_cap == 0:
            return None

        plan_handle = (
            self.stochastic_plan_handle if any_stochastic else self.greedy_plan_handle
        )
        effective_hx = (
            self.hx_handle
            if self.tp_size > 1
            else (self.hx_handle if self.hx_handle > 0 else -1)
        )
        adv_mode = adaptive_verify_mode()
        adv_min_b = adaptive_verify_min_batch(adv_mode)
        want_conf_for_b = confidence_bucket_eligible(bucket_rows, adv_min_b)
        use_confidence = bool(
            confidence_head_ready(self.draft_model, mode=adv_mode)
            and want_conf_for_b
            and hasattr(self.workspace, "draft_confidence_probs")
        )

        buf_variant = ("fused_draft", any_stochastic, active_steps, trim_lm, banned_cap)
        bufs: StaticGraphStepBuffers = runner.get_or_create_buffers(
            ExecMode.DECODE,
            bucket_rows,
            buf_variant,
            lambda: StaticGraphStepBuffers(
                mode="mtp",
                bucket_reqs=bucket_rows,
                cfg=self.cfg,
                workspace=self.workspace,
                stochastic=any_stochastic,
                local_vocab_width=0,
            ),
        )
        if bufs._pack_mtp_op is not None and bufs._use_gpu_gather:
            mtp_flat_ids: list[int] = []
        else:
            mtp_flat_ids = build_mtp_block_tokens(
                anchor_tokens,
                noise_token_id=ops.DSPARK_NOISE_TOKEN_ID,
                block_size=block_size,
            )
        fused_tk, fused_tp, fused_mp = (
            _extract_slot_draft_filters(
                slot_states, num_reqs, int(self.cfg.vocab_size)
            )
            if any_stochastic
            else (None, None, None)
        )
        if not bufs.populate_mtp(
            member_slots=member_slots,
            member_positions=member_positions,
            anchor_tokens=anchor_tokens,
            flat_ids=mtp_flat_ids,
            temperatures=temperatures,
            draft_temperatures=draft_temperatures,
            input_source_flags=input_source_flags,
            dependent_pos=dependent_pos,
            top_k=fused_tk,
            top_p=fused_tp,
            min_p=fused_mp,
        ):
            return None

        base_stride = active_steps if trim_lm else block_size
        banned_dev: torch.Tensor | None = None
        banned_row_reqs: torch.Tensor | None = None
        if banned_cap > 0:
            buffer, banned_row_reqs = self._get_banned_graph_bufs(
                bucket_rows, base_stride, banned_cap
            )
            buffer.populate(slot_states if slot_states is not None else [])
            banned_dev = buffer.ids

        q_workspace = self._ensure_q_workspace(bucket_rows) if any_stochastic else None
        q_logits_slab = (
            self._ensure_q_logits_slab(local_vocab_w) if any_stochastic else None
        )
        ws_q_stats = getattr(self.workspace, "draft_q_stats", None)
        copy_w = min(block_size, int(self.workspace.draft_tokens.shape[1]))

        dynamic, _ = self._draft_controls(
            slot_states, [active_steps] * num_reqs, bucket_rows
        )
        if not build_body:
            return bufs, None, use_confidence, q_logits_slab

        def _fused_draft_body() -> None:
            bufs.gather_workspace_state()

            def _run_draft() -> torch.Tensor:
                if trim_l2:
                    return self._forward_draft_layer2_trimmed(
                        bufs.input_ids,
                        bufs.positions,
                        bufs.step_meta,
                        num_blocks=bucket_rows,
                        block_size=block_size,
                        active_steps=active_steps,
                    )
                return self.draft_model.forward(
                    bufs.input_ids, bufs.positions, bufs.step_meta
                )

            if vllm_config is not None:
                from vllm.forward_context import set_forward_context

                with set_forward_context(attn_metadata={}, vllm_config=vllm_config):
                    head_h = _run_draft()
            else:
                head_h = _run_draft()

            if trim_l2:
                bl_2d = self.draft_model.compute_sharded_base_logits(head_h)
            elif trim_lm:
                if getattr(self, "_draft_supports_strided_lm", None) is None:
                    import inspect as _inspect

                    self._draft_supports_strided_lm = (
                        "block_size"
                        in _inspect.signature(
                            self.draft_model.compute_sharded_base_logits
                        ).parameters
                    )
                if self._draft_supports_strided_lm:
                    bl_2d = self.draft_model.compute_sharded_base_logits(
                        head_h,
                        block_size=block_size,
                        active_steps=active_steps,
                    )
                else:
                    act_h = (
                        head_h.view(bucket_rows, block_size, -1)[:, :active_steps, :]
                        .reshape(bucket_rows * active_steps, -1)
                    )
                    bl_2d = self.draft_model.compute_sharded_base_logits(act_h)
            else:
                bl_2d = self.draft_model.compute_sharded_base_logits(head_h)

            if banned_dev is not None:
                apply_logits_mask_penalties_sharded(
                    bl_2d,
                    vocab_begin=self.rank * local_vocab_w,
                    row_requests=banned_row_reqs,
                    banned_tokens=banned_dev,
                    banned_fill_value=float("-inf"),
                )

            assert bufs.anchors is not None and bufs.draft_tokens_out is not None
            ops.markov_draft_step(
                plan_handle=plan_handle,
                hx_handle=effective_hx,
                base_logits=bl_2d,
                w1=w1,
                w2=w2,
                anchors=bufs.anchors,
                device_req_count=bufs.device_requests,
                temperatures=(bufs.temperatures if any_stochastic else None),
                draft_temperatures=(
                    bufs.draft_temperatures if any_stochastic else None
                ),
                rng_seed=bufs.rng_seed if any_stochastic else None,
                rng_counter=bufs.rng_counter if any_stochastic else None,
                anchor_positions=(
                    bufs.anchor_positions if any_stochastic else None
                ),
                skip_last_proposal=skip_last,
                draft_tokens_out=bufs.draft_tokens_out,
                q_stats_out=(bufs.q_stats_out if any_stochastic else None),
                q_logits_out=(q_logits_slab if any_stochastic else None),
                q_logits_slot_ids=(bufs.req_slot_ids if any_stochastic else None),
                q_workspace=q_workspace,
                active_steps=active_steps,
                dynamic_banned_tokens=dynamic,
                top_k=bufs.draft_top_k if any_stochastic else None,
                top_p=bufs.draft_top_p if any_stochastic else None,
                min_p=bufs.draft_min_p if any_stochastic else None,
            )

            if use_confidence:
                self._emit_draft_confidence(
                    head_hidden=head_h,
                    w1=w1,
                    anchors=bufs.anchors,
                    draft_tokens=bufs.draft_tokens_out,
                    req_slot_ids=bufs.req_slot_ids,
                    device_req_count=bufs.device_requests,
                    head_stride=active_steps if trim_l2 else block_size,
                    active_steps=active_steps,
                )

            torch.ops.keel_deepseek_v41.scatter_mtp_workspace_state(
                bufs.req_slot_ids,
                bufs.device_requests,
                bufs.draft_tokens_out if copy_w > 0 else None,
                self.workspace.draft_tokens if copy_w > 0 else None,
                int(copy_w),
                bufs.q_stats_out if (any_stochastic and ws_q_stats is not None) else None,
                ws_q_stats if (any_stochastic and ws_q_stats is not None) else None,
                None,
                None,
            )

        return bufs, _fused_draft_body, use_confidence, q_logits_slab
