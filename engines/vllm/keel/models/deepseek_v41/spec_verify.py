# SPDX-License-Identifier: Apache-2.0
"""Speculative verification and atomic state commit for Keel DeepSeek V4.1 (SpecVerify mode).

Processes ragged ``M + 1`` verification blocks ``[anchor, d_0, ..., d_{M-1}]`` in causal
``mode="verify"``, executes greedy, stochastic, or HX-distributed filtered speculative
acceptance (``top_k`` / ``top_p`` / ``min_p`` / ``banned_tokens``), and atomically commits:
1. ``swa_early_valid_end`` and ``swa_late_valid_end`` to ``L + 1 + a`` (zero-copy rollback),
   plus ``last_sampled_tokens`` and ``rng_counter`` on-device.
2. Exact C2 compressor pending checkpoints via ``ops.commit_verify_c2_pending``.
3. ``engram_lookback`` with the accepted ``1 + a`` tokens.
4. Immediate draft SWA ring projection over all ``M + 1`` rows of ``main_hidden`` with
   ``swa_draft_valid_end`` advanced to ``L + 1 + a`` so the next MTP step has zero
   draft-seeding latency.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from functools import wraps
from typing import Any

import numpy as np
import torch

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.grammar import is_device_plan_slot
from vllm.keel.runtime.tracing import current_step_trace

from . import ops
from .adaptive_verify import (
    adaptive_verify_min_batch,
    adaptive_verify_min_k,
    adaptive_verify_min_survival,
    adaptive_verify_mode,
    confidence_head_ready,
    has_explicit_adaptive_verify_override,
    select_adaptive_verify_width,
)
from .config import DeepSeekV41Config
from .engram import Record272MixedGather
from .graph_buffers import StaticGraphStepBuffers, verify_draft_temperatures
from .spec_mtp import confidence_bucket_eligible
from .kernel_types import StepEngramRef, TokenLogprob
from .sampling import (
    BANNED_CAPS,
    BannedTokenBuffer,
    FusedSamplingBuffers,
    NativePreprocessWorkspace,
    advance_rng_stream,
    apply_logits_mask_penalties_sharded,
    apply_sharded_grammar_mask,
    banned_capacity,
    build_local_banned_bitmask,
    compute_sampling_probs,
    compute_token_logprobs_batch,
    score_request_groups,
    gather_full_logits,
    can_fuse_masked_greedy,
    has_fused_constraints,
    sampling_head,
    supports_masked_head,
    has_native_filtered_sampling,
    has_native_hx_argmax_merge,
    has_native_mtp_workspace_ops,
    has_native_sharded_logprob_topk,
    has_uniform_banned_tokens,
    needs_custom_sampling,
    needs_python_custom_sampling,
    sample_from_logits,
    verify_accept_filtered_step,
    verify_greedy_from_argmax,
)
from .step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    DeepSeekV41StepMetadataBuilder,
    _valid_members,
    context_regime_for_max_seq,
)
from .verify_mask_ring import VerifyMaskRing
from .workspace import DeepSeekV41Workspace, copy_host_mirror

logger = logging.getLogger(__name__)


class _VerifyRequiresDraftSyncError(RuntimeError):
    """Internal signal: overlapped SPEC_VERIFY cannot take a precaptured GPU-gather CG and
    must synchronize its paired SPEC_DRAFT first so eager/non-CG execution receives real tokens."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass
class SpecVerifyOutput:
    """Outputs of one SpecVerify execution step."""

    accepted_counts: list[int]  # per request: a_b in [0, M_b]
    next_tokens: list[int]  # per request: correction or bonus token y_{a_b}
    emitted_tokens_per_req: list[list[int]]  # accepted drafts + next_token
    committed_positions: list[int]  # L_b + 1 + a_b
    logprobs_per_req: list[list[TokenLogprob] | None] | None = None
    gpu_last_sampled_updated: bool = False
    gpu_constraint_plan_updated: bool = False
    d2h_pin: torch.Tensor | None = None
    d2h_event: torch.cuda.Event | None = None
    trigger_fired: torch.Tensor | None = None
    mask_publication: Future[None] | None = None
    actual_query_spans_dev: torch.Tensor | None = None
    adaptive_verify_used: bool = False
    adaptive_selected_k_dev: torch.Tensor | None = None
    adaptive_selected_k_cpu: list[int] | None = None
    confidence_mass_words: tuple[int, int] | None = None
    d2h_pin_has_telemetry: bool = False
    d2h_req_cap: int = 0
    read_scores: Callable[[list[int]], list[list[TokenLogprob] | None]] | None = None


class _VerifyFilterAuxBuffers:
    """Fixed-address per-bucket sampling filter & banned-token buffers for Verify CUDA Graphs."""

    def __init__(
        self,
        req_cap: int,
        banned_cap: int,
        device: torch.device,
        *,
        vocab_begin: int = 0,
        local_width: int = 0,
        vocab_size: int = 0,
        row_cap: int = 0,
        mask_ring: VerifyMaskRing | None = None,
    ) -> None:
        is_cuda = device.type == "cuda"
        self.req_cap = req_cap
        self.banned_cap = banned_cap
        self.has_sparse_bans = False
        # Double-buffer trigger_fired_pin so Depth-2 async D2H copies never
        # overwrite the predecessor step's pinned slice before CPU reads it.
        self._trigger_fired_pins = [
            torch.empty(req_cap, dtype=torch.uint8, pin_memory=is_cuda),
            torch.empty(req_cap, dtype=torch.uint8, pin_memory=is_cuda),
        ]
        self._trigger_fired_idx = 0
        self.trigger_fired_pin = self._trigger_fired_pins[0]
        self.constraints = (
            FusedSamplingBuffers(
                device, vocab_size, vocab_begin, local_width, req_cap, row_cap,
                mask_ring=mask_ring,
                enable_device_plan=True,
            )
            if row_cap else None
        )
        if self.constraints is not None:
            self.top_k_dev = self.constraints.top_k_dev
            self.f32_dev = self.constraints.f32_dev
        else:
            from .sampling import _PinnedUploadRing

            packed = torch.zeros(req_cap * 3, dtype=torch.int32, device=device)
            self._filter_upload = _PinnedUploadRing(packed)
            self.top_k_dev = packed[:req_cap]
            self.f32_dev = packed[req_cap:].view(torch.float32)
        self.top_p_dev = self.f32_dev[:req_cap]
        self.min_p_dev = self.f32_dev[req_cap:]
        self._banned = (
            BannedTokenBuffer(
                req_cap,
                banned_cap,
                device,
                vocab_begin=vocab_begin,
                local_width=local_width,
            )
            if banned_cap
            else None
        )
        self.banned_dev = self._banned.ids if self._banned is not None else None
        self.banned_active_count_dev = (
            self._banned.active_count_dev if self._banned is not None else None
        )
        self._filter_key: tuple[Any, ...] | None = None

    def _prepare_controls(self, states, verify, include_filters, filtered_verify=False):
        buf = self.constraints
        assert buf is not None
        # Precapture can write default filters directly to the graph addresses.
        if self._filter_key is None:
            buf._control_key = ()
        overflow = buf.prepare_controls(
            states, verify=verify, include_filters=include_filters,
            filtered_verify=filtered_verify,
        )
        self._filter_key = buf._control_key
        return overflow

    def populate_defaults(self, num_reqs: int) -> None:
        self.populate([], include_filters=False, include_banned=False)

    def populate(
        self,
        slot_states: list[Any],
        *,
        include_filters: bool,
        include_banned: bool,
    ) -> None:
        if len(slot_states) > self.req_cap:
            raise ValueError("sampling filters exceed bucket capacity")
        if self.constraints is not None:
            self._prepare_controls(
                slot_states, True, include_filters, filtered_verify=True
            )
        else:
            key = tuple(
                (st.sampling.top_k, st.sampling.top_p, st.min_p)
                for st in slot_states
            ) if include_filters else ()
            if key != self._filter_key:
                host = self._filter_upload.acquire().numpy()
                rc = self.req_cap
                tk = host[:rc]
                tp, mp = host[rc:].view("float32").reshape(2, rc)
                tk.fill(0)
                tp.fill(1.0)
                mp.fill(0.0)
                for i, (k, p, minimum) in enumerate(key):
                    tk[i], tp[i] = k, p
                    mp[i] = 0.0 if 0 < minimum < 1e-38 else minimum
                self._filter_upload.upload()
                self._filter_key = key
        if include_banned:
            assert self._banned is not None
            self._banned.populate(slot_states)

    def prepare_constraints(
        self, states: list[Any], *, verify: bool, skip_sparse_bans: bool = False,
        include_filters: bool = True, filtered_verify: bool = False,
    ) -> FusedSamplingBuffers:
        buf = self.constraints
        assert buf is not None
        self.has_sparse_bans = self._prepare_controls(
            states, verify, include_filters, filtered_verify
        )
        if self._banned is not None:
            self._banned.populate(
                states if (self.has_sparse_bans and not skip_sparse_bans) else []
            )
        return buf


def _make_verify_variant(
    reg: int,
    vw: int,
    *,
    any_stochastic: bool,
    has_q_logits: bool,
    engram_active: bool,
    variant_filtered: bool,
    banned_cap: int,
    use_direct_slab: bool,
    use_greedy_banned_bitmask: bool,
    use_fused_logits_banned_bitmask: bool,
    use_local_topk_fast_path: bool,
    topk_fast_k: int,
    use_async_rec272: bool,
    ragged: bool = False,
) -> tuple[Any, ...]:
    tight = vw != ops.DRAFT_BLOCK_SIZE
    if engram_active or variant_filtered or banned_cap > 0:
        v: tuple[Any, ...] = (
            (
                reg,
                any_stochastic,
                has_q_logits,
                engram_active,
                variant_filtered,
                banned_cap,
                vw,
            )
            if tight
            else (
                reg,
                any_stochastic,
                has_q_logits,
                engram_active,
                variant_filtered,
                banned_cap,
            )
        )
    else:
        v = (
            (reg, any_stochastic, has_q_logits, vw)
            if tight
            else (reg, any_stochastic, has_q_logits)
        )
    if has_q_logits and not use_direct_slab:
        v = (*v, "dense_q")
    if use_greedy_banned_bitmask:
        v = (*v, "gbmask")
    if use_fused_logits_banned_bitmask:
        v = (*v, "fbmask")
    if use_local_topk_fast_path:
        v = (*v, f"topk{topk_fast_k}")
    if ragged:
        v = (*v, "ragged")
    return (*v, "rec272") if use_async_rec272 else v


def _suffix_gather(gather, index: int, proposal: list[int]):
    """Fill one host proposal directly between two disjoint mapped GPU writes."""

    def mixed(first, drafts, slots, output, ready, seq, count, k):
        # The controller records a single completion event after both launches.
        if ready is not None or len(proposal) != k + 1 or not 0 <= index < count:
            raise ValueError("invalid mixed Record272 gather")
        rows = output.view(count, k + 1)
        host = rows[index].numpy()
        host[0] = first.numpy()[index]
        host[1:] = proposal[1:]
        for start, stop in ((0, index), (index + 1, count)):
            if start < stop:
                gather(
                    first[start:stop], drafts, slots[start:stop], rows[start:stop],
                    None, seq, stop - start, k,
                )

    return mixed


def _sampling_spans(spans: torch.Tensor, forced: torch.Tensor) -> torch.Tensor:
    """Read the host prefix bound after the mask fence, without a CPU readback.

    Negative hints below -1 on inactive tail rows encode -(valid_rows + 1).
    Keep the physical row starts and KV layout intact for the trunk and C2.
    Padded requests can have arbitrary offsets but are never sampled.
    """
    result = spans.clone()
    lengths = result[:, 1]
    last = (result[:, 0] + lengths - 1).clamp_(0, forced.numel() - 1)
    hints = forced.index_select(0, last)
    lengths.copy_(torch.where(hints < -1, torch.minimum(lengths, -1 - hints), lengths))
    return result


def _record_aux_stream(aux: Any, stream: torch.cuda.Stream) -> None:
    """Safely call ``record_stream(stream)`` on a Tensor, dict of Tensors, or list/tuple of Tensors."""
    if isinstance(aux, torch.Tensor):
        aux.record_stream(stream)
    elif isinstance(aux, dict):
        for v in aux.values():
            if isinstance(v, torch.Tensor):
                v.record_stream(stream)
    elif isinstance(aux, (list, tuple)):
        for v in aux:
            if isinstance(v, torch.Tensor):
                v.record_stream(stream)


def _advance_workspace_swa_range(
    workspace: DeepSeekV41Workspace,
    slot: int,
    group: str,
    first_pos: int,
    new_end: int,
) -> None:
    """Advance workspace SWA valid range for ``group`` (early/late/draft)."""
    if hasattr(workspace, "advance_swa_range"):
        workspace.advance_swa_range(slot, group, first_pos, new_end)
        return
    b_attr = f"swa_{group}_valid_begin"
    e_attr = f"swa_{group}_valid_end"
    if hasattr(workspace, b_attr) and hasattr(workspace, e_attr):
        vb = getattr(workspace, b_attr)
        ve = getattr(workspace, e_attr)
        cur_b = int(vb[slot].item())
        cur_e = int(ve[slot].item())
        if cur_b == cur_e:
            vb[slot] = max(first_pos, new_end - ops.SLIDING_WINDOW)
        else:
            vb[slot] = max(cur_b, new_end - ops.SLIDING_WINDOW)
        ve[slot] = new_end


def _update_workspace_engram_lookback(
    workspace: DeepSeekV41Workspace,
    slot: int,
    accepted_tokens: list[int],
) -> None:
    if hasattr(workspace, "update_engram_lookback"):
        workspace.update_engram_lookback(slot, accepted_tokens)
        return
    depth = workspace.lookback_depth
    if not accepted_tokens or depth <= 0:
        return
    cur = workspace.engram_lookback[slot].cpu().tolist()
    combined = [t for t in cur if t >= 0] + [int(t) for t in accepted_tokens]
    tail = combined[-depth:]
    padded = ([-1] * (depth - len(tail))) + tail
    workspace.engram_lookback[slot] = torch.tensor(
        padded, dtype=torch.int32, device=workspace.device
    )


def _save_score_rows(
    logits: torch.Tensor, lengths: list[int], requested: list[int]
) -> dict[int, torch.Tensor]:
    """Snapshot unpenalized logits without syncing a row index to the device."""
    if not requested:
        return {}
    if len(requested) == len(lengths):
        return dict(enumerate(logits[: sum(lengths)].clone().split(lengths)))
    wanted = set(requested)
    return {
        i: rows.clone()
        for i, rows in enumerate(logits[: sum(lengths)].split(lengths))
        if i in wanted
    }


def _q_logits_match_slab(
    workspace: DeepSeekV41Workspace,
    member_slots: list[int],
    q_logits_by_slot: dict[int, torch.Tensor] | None,
    draft_temperatures: list[float] | None = None,
    temperatures: list[float] | None = None,
) -> tuple[torch.Tensor | None, bool]:
    """Check whether all present ``q_logits_by_slot`` views originate from the contiguous slab.

    In mixed batches (``dg0`` + ``dg1``/greedy), slots with effective draft temperature ``0.0``
    never read ``q_logits``, so missing entries for those slots still match the direct slab path.
    """
    slab = getattr(workspace, "_draft_q_logits_slab", None)
    if slab is None or not q_logits_by_slot:
        return None, False
    slab_storage_ptr = slab.untyped_storage().data_ptr()
    slab_rows = int(slab.shape[0])
    any_present = False
    for b, s in enumerate(member_slots):
        t = q_logits_by_slot.get(s)
        if t is None:
            if draft_temperatures is not None and b < len(draft_temperatures):
                req_t = (
                    temperatures[b]
                    if (temperatures is not None and b < len(temperatures))
                    else 0.0
                )
                if ops.effective_temperature(req_t, draft_temperatures[b]) == 0.0:
                    continue
            return None, False
        if (
            t.device != slab.device
            or t.untyped_storage().data_ptr() != slab_storage_ptr
            or not (0 <= s < slab_rows)
            or t.data_ptr() != slab[s].data_ptr()
        ):
            return None, False
        any_present = True
    return (slab, True) if any_present else (None, False)


def _verify_custom_request(
    st: Any,
    logits: torch.Tensor,
    drafts: list[int],
    draft_temperature: float,
    q_logits: torch.Tensor | None,
    *,
    skip_grammar: bool = False,
) -> tuple[int, int]:
    """Return the accepted prefix and one correction, boundary or bonus token."""
    rng_stream = st.rng_stream

    def result(accepted: int, token: int) -> tuple[int, int]:
        if token >= 0:
            st.rng_stream = rng_stream
        return accepted, token

    preview = st
    pending = (
        st.grammar_matcher is not None or st.constraint is not None
    ) and not st.is_constraint_active()
    if not skip_grammar and st.is_grammar_active():
        preview = copy(st)
        preview.grammar_matcher = st.grammar_matcher.fork()
    gate = st.control_gate_spec
    eff_draft_temp = ops.effective_temperature(
        st.sampling.temperature, draft_temperature
    )
    use_q = (
        st.sampling.temperature > 0.0
        and st.sampling.top_k != 1
        and eff_draft_temp > 0.0
        and q_logits is not None
        and len(drafts) <= q_logits.shape[0]
    )
    for j, draft in enumerate(drafts):
        if use_q:
            assert q_logits is not None
            p = compute_sampling_probs(
                logits[j], preview, extra_generated=drafts[:j], skip_grammar=skip_grammar
            )
            if not bool(p.any()):
                return j, -1
            q = ops.shifted_softmax(q_logits[j], eff_draft_temp)
            rng_stream = advance_rng_stream(rng_stream)
            gen = torch.Generator(device=p.device)
            gen.manual_seed(rng_stream & 0x7FFFFFFFFFFFFFFF)
            u = torch.rand((), generator=gen, device=p.device)
            if not (0 <= draft < p.numel() and bool(u * q[draft] < p[draft])):
                residual = (p - q).clamp_min_(0)
                total = residual.sum()
                dist = torch.where(total > 1e-12, residual / total.clamp_min(1e-30), p)
                return result(j, int(torch.multinomial(dist, 1, generator=gen).item()))
        else:
            token, rng_stream = sample_from_logits(
                logits[j],
                preview,
                rng_stream,
                extra_generated=drafts[:j],
                skip_grammar=skip_grammar,
            )
            if token != draft:
                return result(j, token)
        if (pending and st.is_constraint_active(drafts[: j + 1])) or (
            gate is not None
            and gate.advance(st.control_gate_state, draft) != st.control_gate_state
        ):
            return result(j, draft)
        if not skip_grammar and preview is not st and not preview.grammar_matcher.accept_token(draft):
            return result(j, draft)
    bonus, rng_stream = sample_from_logits(
        logits[len(drafts)],
        preview,
        rng_stream,
        extra_generated=drafts,
        skip_grammar=skip_grammar,
    )
    return result(len(drafts), bonus)


def _guard_mask_submission(execute):
    """Keep staged rows leased across packing, capture, and replay failures."""

    @wraps(execute)
    def guarded(self, **kwargs):
        ring = getattr(self, "mask_ring", None)
        if ring is None:
            return execute(self, **kwargs)
        previous = ring.publication
        try:
            return execute(self, **kwargs)
        except _VerifyRequiresDraftSyncError:
            raise
        except BaseException:
            ring.abort_publications()
            if ring.publication is not previous:
                stream = (
                    torch.cuda.current_stream(self.device)
                    if self.device.type == "cuda"
                    else None
                )
                try:
                    if stream is not None and ring._staged_sequences:
                        # A warmup can fail between starting rollout and
                        # joining it on the replay stream.
                        for other in (
                            getattr(self, "_rollout_stream", None),
                            getattr(self.cuda_graph_runner, "_capture_stream", None),
                        ):
                            if other is not None:
                                stream.wait_stream(other)
                    ring.retire_unsubmitted(stream)
                except BaseException:
                    logger.debug("Verify publication cleanup failed", exc_info=True)
            raise

    return guarded


class SpecVerifyExecutor:
    """Orchestrates native SM90 SpecVerify forward, acceptance, and atomic state commit."""

    mask_ring: VerifyMaskRing | None = None
    _b1_verify_cache: tuple[Any, ...] | None = None
    _greedy_banned_bm_last_ref: tuple[int, ...] | None = None

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        model: Any,
        meta_builder: DeepSeekV41StepMetadataBuilder,
        *,
        rank: int = 0,
        tp_size: int = 1,
        hx_handle: int = 0,
        cuda_graph_runner: Any = None,
        constraint_eos_id: int = -1,
    ) -> None:
        self.cfg = cfg
        self.constraint_eos_id = constraint_eos_id
        self.workspace = workspace
        self.model = model
        self.meta_builder = meta_builder
        self.rank = int(rank)
        self.tp_size = max(1, int(tp_size))
        self.hx_handle = int(hx_handle)
        self.device = workspace.device
        self.cuda_graph_runner = cuda_graph_runner

        self.mask_ring: VerifyMaskRing | None = None
        self.followerless_shared_grammar: bool = False
        self._rollout_stream = (
            torch.cuda.Stream(device=self.device)
            if self.device.type == "cuda"
            else None
        )
        if (
            self.cuda_graph_runner is not None
            and self._rollout_stream is not None
            and hasattr(self.cuda_graph_runner, "add_aux_stream")
        ):
            self.cuda_graph_runner.add_aux_stream(self._rollout_stream)
        self._filter_aux_bufs: dict[tuple[int, int], _VerifyFilterAuxBuffers] = {}
        self._pin_verify_out: torch.Tensor | None = None
        self._trunk_supports_apply_final_norm = self._detect_trunk_kwarg("apply_final_norm")
        self._trunk_supports_static_engram = self._detect_trunk_kwarg("static_engram_inputs")
        self._native_filt_avail: bool = (
            self.device.type == "cuda" and has_native_filtered_sampling()
        )
        self._native_topk_lp_avail: bool = (
            self.device.type == "cuda" and has_native_sharded_logprob_topk()
        )
        self._raw_score_logits_buf: torch.Tensor | None = None
        self._score_lp_dev: torch.Tensor | None = None
        self._score_lp_pin: torch.Tensor | None = None
        self._score_top_lp_dev: torch.Tensor | None = None
        self._score_top_lp_pin: torch.Tensor | None = None
        self._score_top_id_dev: torch.Tensor | None = None
        self._score_top_id_pin: torch.Tensor | None = None
        self._score_mask_dev: torch.Tensor | None = None
        self._score_mask_pin: torch.Tensor | None = None
        self._score_mask_key: tuple[int, ...] | None = None
        self._in_graph_slab_gather: bool = has_native_mtp_workspace_ops()
        self._has_fast_engram_lb: bool = hasattr(self.workspace, "update_engram_lookback")
        self._engram_ctrl: Any = getattr(self.model, "engram", None)
        self._engram_ctrl_enabled: bool = bool(
            self._engram_ctrl is not None and getattr(self._engram_ctrl, "enabled", False)
        )
        self._precapture_async_record272: bool = False
        self._rec272_tok_gpu: torch.Tensor | None = None
        self._rec272_draft_gather_gpu: torch.Tensor | None = None
        self._rec272_first_pins: list[torch.Tensor | None] = [None, None]
        self._rec272_first_evs: list[torch.cuda.Event | None] = [
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None,
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None,
        ]
        self._rec272_pin_cursor: int = 0
        self._rec272_inputs: tuple[dict[str, tuple[torch.Tensor, np.ndarray]], ...] = ({}, {})
        self._rec272_qstarts_cache: dict[tuple[int, int], Any] = {}
        self._rec272_arange_cache: dict[int, Any] = {}
        self._b1_verify_cache: tuple[Any, ...] | None = None
        self._cached_local_vocab_range: tuple[int, int] | None = None
        self._preprocess_ws: NativePreprocessWorkspace | None = None
        self._ev_trunk_done: torch.cuda.Event | None = (
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
        )
        self._ev_draft_seed_done: torch.cuda.Event | None = (
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
        )
        self._argmax_supports_banned_bitmask: bool = self._detect_method_kwarg(
            "compute_sharded_greedy_argmax_from_hidden", "banned_bitmask"
        ) or self._detect_method_kwarg(
            "compute_sharded_greedy_argmax", "banned_bitmask"
        )
        self._fused_greedy_argmax_ok: bool = (
            self.device.type == "cuda"
            and has_native_hx_argmax_merge()
            and hasattr(self.model, "_native_bf16_lm_head_weight")
            and hasattr(self.model, "lm_head")
            and hasattr(self.model, "compute_sharded_greedy_argmax")
        )
        self._gather_rec272_op = getattr(
            torch.ops.keel_deepseek_v41, "engram_gather_rec272_tokens_to_pinned", None
        )
        self._gather_rec272_mixed_op = getattr(
            torch.ops.keel_deepseek_v41, "engram_gather_rec272_tokens_mixed_to_pinned", None
        )
        self._greedy_banned_bm_static: torch.Tensor | None = None
        self._greedy_banned_bm_last_key: tuple[Any, ...] | None = None
        self._greedy_banned_bm_last_ref: tuple[int, ...] | None = None
        self._fused_banned_applied_variants: set[tuple[int, tuple[Any, ...]]] = set()

    def _get_static_greedy_banned_bitmask(
        self,
        canon_banned: tuple[int, ...],
        *,
        runner: Any = None,
    ) -> torch.Tensor:
        """Return a stable device bitmask buffer updated in-place for CUDA-graph safety."""
        # A non-owner rank must also be able to reject a banned singleton.
        eff_runner = runner if runner is not None else getattr(self, "cuda_graph_runner", None)
        if eff_runner is not None and not getattr(eff_runner, "resident", True):
            raise RuntimeError("decode buffers are offloaded")
        buf = self._greedy_banned_bm_static
        if (
            buf is not None
            and self._greedy_banned_bm_last_key is not None
            and self._greedy_banned_bm_last_ref is canon_banned
            and buf.device == self.device
        ):
            return buf
        v_beg, local_w = 0, self.cfg.vocab_size
        n_words = (int(local_w) + 31) // 32
        if buf is None or buf.numel() != n_words or buf.device != self.device:
            vmm = getattr(eff_runner, "vmm", None) if eff_runner is not None else None
            if vmm is not None and self.device.type == "cuda":
                vote = (
                    vmm.tp_phase("sampling buffers")
                    if getattr(eff_runner, "_precapturing", False)
                    else nullcontext()
                )
                with vote, vmm.use_pool("decode_static"):
                    buf = torch.zeros((n_words,), dtype=torch.int32, device=self.device)
            else:
                buf = torch.zeros((n_words,), dtype=torch.int32, device=self.device)
            self._greedy_banned_bm_static = buf
            self._greedy_banned_bm_last_key = None
            self._greedy_banned_bm_last_ref = None
        key = (canon_banned, v_beg, local_w)
        if self._greedy_banned_bm_last_key != key:
            src = build_local_banned_bitmask(
                canon_banned, v_beg, local_w, torch.device("cpu")
            )
            buf.copy_(src, non_blocking=False)
            self._greedy_banned_bm_last_key = key
        self._greedy_banned_bm_last_ref = canon_banned
        return buf

    def _detect_method_kwarg(self, method_name: str, kwarg_name: str) -> bool:
        fn = getattr(self.model, method_name, None)
        if fn is None:
            return False
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        return kwarg_name in sig.parameters

    def _local_vocab_range(self) -> tuple[int, int]:
        cached = self._cached_local_vocab_range
        if cached is not None:
            return cached
        lm_head = getattr(self.model, "lm_head", None)
        lm_w = getattr(lm_head, "weight", None) if lm_head is not None else None
        if lm_w is not None and getattr(lm_w, "ndim", 0) == 2 and int(lm_w.shape[0]) > 0:
            local_w = int(lm_w.shape[0])
            res = (self.rank * local_w, local_w)
            self._cached_local_vocab_range = res
            return res
        local_w = int(self.cfg.vocab_size) // self.tp_size
        return self.rank * local_w, local_w

    def _get_preprocess_ws(self) -> NativePreprocessWorkspace:
        if self._preprocess_ws is None:
            self._preprocess_ws = NativePreprocessWorkspace(self.device, self.cfg.vocab_size)
        return self._preprocess_ws

    def _has_shared_verify_arena(self) -> bool:
        return bool(
            self.mask_ring is not None
            and (
                self.mask_ring.is_shared_owner
                or self.mask_ring.is_shared_follower
            )
        )

    def _prepare_shared_verify_constraints(
        self,
        slot_states: list[Any],
        member_tokens: list[list[int]],
        vocab_begin: int,
        local_w: int,
        req_cap: int,
        rows: int,
    ) -> tuple[FusedSamplingBuffers, bool] | None:
        """Prepare Verify masks via SharedVerifyGrammarArena so owner and followers agree."""
        if not self._has_shared_verify_arena():
            return None
        assert self.mask_ring is not None
        buf = self._get_preprocess_ws().ensure_constraints_buf(
            vocab_begin, local_w, req_cap, rows, verify=True
        )
        has_banned = buf.prepare_controls(
            slot_states, verify=True,
            filtered_verify=self.device.type == "cuda" and self._native_filt_avail,
        )
        buf.prepare_device_verify([])
        if any(
            st.is_constraint_active(block[1:])
            for st, block in zip(slot_states, member_tokens, strict=True)
        ):
            sync_seq, s_masks, s_active, s_forced = self.mask_ring.sync_fill_shared(
                slot_states, member_tokens, vocab_begin, local_w
            )
            buf.fill_masks_from_arrays(s_masks, s_active, s_forced)
            if self.mask_ring.is_shared_follower:
                self.mask_ring.acknowledge_retired(sync_seq)
        else:
            buf.set_active(False)
        return buf, has_banned

    def _apply_shared_verify_grammar_mask(
        self,
        sharded_logits: torch.Tensor,
        slot_states: list[Any],
        member_tokens: list[list[int]],
        vocab_begin: int,
        local_w: int,
    ) -> bool:
        """Apply shared Verify grammar masks directly to local-shard logits before full gather."""
        if not self._has_shared_verify_arena() or not any(
            st.is_constraint_active(block[1:])
            for st, block in zip(slot_states, member_tokens, strict=True)
        ):
            return False
        prepared = self._prepare_shared_verify_constraints(
            slot_states,
            member_tokens,
            vocab_begin,
            local_w,
            len(slot_states),
            sharded_logits.shape[0],
        )
        assert prepared is not None
        buf, _ = prepared
        apply_sharded_grammar_mask(
            sharded_logits,
            buf.grammar_bitmask_dev,
            buf.grammar_active_dev,
            vocab_begin=vocab_begin,
            bitmask_is_sharded=buf.sharded,
        )
        return True

    def _prepare_rec272_async(self, *, engram_ctrl, **kwargs) -> None:
        with engram_ctrl.record272_lock:
            try:
                self._stage_rec272_inputs(engram_ctrl=engram_ctrl, **kwargs)
            except BaseException:
                # A partial mixed-row upload still owns the pinned input lane.
                event = self._rec272_first_evs[self._rec272_pin_cursor]
                if event is not None:
                    stream = torch.cuda.current_stream(self.device)
                    stream.wait_event(event)
                    event.record(stream)
                raise

    @staticmethod
    def _reserve_rec272_pair(
        scratch: dict[str, tuple[torch.Tensor, np.ndarray]],
        name: str,
        size: int,
        t_dtype: torch.dtype = torch.int64,
    ) -> tuple[torch.Tensor, np.ndarray]:
        pair = scratch.get(name)
        if pair is None or pair[0].numel() < size:
            t = torch.empty((max(size, 128),), dtype=t_dtype, device="cpu")
            pair = scratch[name] = (t, t.numpy())
        return pair[0][:size], pair[1][:size]

    def _stage_rec272_inputs(
        self,
        *,
        engram_ctrl: Any,
        bufs: StaticGraphStepBuffers,
        record272_async_spec: tuple[int, Any, Any],
        member_positions: list[int],
        member_tokens: list[list[int]],
        input_source_flags: list[int] | None,
        num_reqs: int,
        num_rows: int,
        max_qlen: int,
        member_slots: list[int] | None = None,
    ) -> None:
        _lb_depth, _lb_arr, _ft_arr = record272_async_spec
        if (
            num_reqs == 1
            and self.device.type == "cuda"
            and hasattr(engram_ctrl, "_begin_async_record272_step_b1_unlocked")
        ):
            use_draft_b1 = bool(
                input_source_flags is not None
                and len(input_source_flags) == 1
                and input_source_flags[0] == INPUT_SRC_DRAFT_BUFFER
                and member_slots is not None
                and hasattr(self.workspace, "draft_tokens")
            )
            lb_arg = (
                (int(_lb_arr[0]), int(_lb_arr[1]), int(_lb_arr[2]))
                if len(_lb_arr) == 3
                else (_lb_arr.tolist() if hasattr(_lb_arr, "tolist") else list(_lb_arr))
            )
            if use_draft_b1:
                assert member_slots is not None
                jid = engram_ctrl._begin_async_record272_step_b1_unlocked(
                    pos0=member_positions[0],
                    width=max_qlen,
                    n_active=num_rows,
                    anchor_token=int(_ft_arr[0]),
                    lookback_tokens=lb_arg,
                    draft_tokens_ws=self.workspace.draft_tokens,
                    draft_slot=int(member_slots[0]),
                )
            else:
                toks0 = member_tokens[0]
                jid = engram_ctrl._begin_async_record272_step_b1_unlocked(
                    pos0=member_positions[0],
                    width=len(toks0),
                    n_active=num_rows,
                    anchor_token=int(toks0[0]),
                    lookback_tokens=lb_arg,
                    draft_slot=-1,
                    host_tokens=toks0,
                )
            if jid is not None:
                return
        # Reuse persistent CPU tensors with cached numpy views per input lane so
        # native Record272 submission receives contiguous CPU tensors directly.
        scratch = self._rec272_inputs[engram_ctrl.record272_input_lane]
        reserve_pair = self._reserve_rec272_pair

        lookback_t, lookback = reserve_pair(scratch, "lookback", len(_lb_arr), torch.int32)
        lookback[:] = _lb_arr
        _pos_t, _pos_arr = reserve_pair(scratch, "positions", num_rows, torch.int64)
        _uniform_qlen = num_reqs == 1 or all(len(t) == max_qlen for t in member_tokens)
        if _uniform_qlen:
            _qs_key = (num_reqs, max_qlen)
            _qstarts = self._rec272_qstarts_cache.get(_qs_key)
            if _qstarts is None:
                _qstarts = torch.arange(0, num_rows + 1, max_qlen, dtype=torch.int64, device="cpu")
                if len(self._rec272_qstarts_cache) >= 64:
                    self._rec272_qstarts_cache.clear()
                self._rec272_qstarts_cache[_qs_key] = _qstarts
            if num_reqs == 1:
                _p0 = member_positions[0]
                for _k in range(max_qlen):
                    _pos_arr[_k] = _p0 + _k
            else:
                _ar = self._rec272_arange_cache.get(max_qlen)
                if _ar is None:
                    _ar = np.arange(max_qlen, dtype=np.int64)
                    self._rec272_arange_cache[max_qlen] = _ar
                _, bases = reserve_pair(scratch, "bases", num_reqs, torch.int64)
                bases[:] = member_positions
                np.add(bases[:, None], _ar, out=_pos_arr.reshape(num_reqs, max_qlen))
        else:
            _qstarts, _qstarts_np = reserve_pair(scratch, "starts", num_reqs + 1, torch.int64)
            _qstarts_np[0] = 0
            _cur = 0
            for _b in range(num_reqs):
                _ql = len(member_tokens[_b])
                _p0 = member_positions[_b]
                for _k in range(_ql):
                    _pos_arr[_cur + _k] = _p0 + _k
                _cur += _ql
                _qstarts_np[_b + 1] = _cur
        _pin_idx = None
        if (
            input_source_flags is not None
            and any(f == INPUT_SRC_DRAFT_BUFFER for f in input_source_flags)
            and hasattr(self.workspace, "draft_tokens")
        ):
            gather = getattr(self, "_gather_rec272_op", None)
            if gather is None:
                gather = getattr(
                    torch.ops.keel_deepseek_v41,
                    "engram_gather_rec272_tokens_to_pinned",
                    None,
                )
                self._gather_rec272_op = gather
            if (
                gather is not None
                and self.device.type == "cuda"
                and _uniform_qlen
                and len(input_source_flags) == num_reqs
                and (
                    (num_reqs == 1 and input_source_flags[0] == INPUT_SRC_DRAFT_BUFFER)
                    or input_source_flags.count(INPUT_SRC_DRAFT_BUFFER) == num_reqs
                    or (
                        INPUT_SRC_TOKENS in input_source_flags
                        and input_source_flags.count(INPUT_SRC_DRAFT_BUFFER)
                        == num_reqs - 1
                    )
                )
                and not torch.cuda.is_current_stream_capturing()
            ):
                if num_reqs > 1 and INPUT_SRC_TOKENS in input_source_flags:
                    index = input_source_flags.index(INPUT_SRC_TOKENS)
                    gather = _suffix_gather(gather, index, member_tokens[index])
                slot_b1 = (
                    member_slots[0]
                    if (
                        num_reqs == 1
                        and member_slots is not None
                        and input_source_flags[0] == INPUT_SRC_DRAFT_BUFFER
                    )
                    else None
                )
                engram_ctrl.begin_async_record272_step(
                    _qstarts, _pos_t, lookback_t, _ft_arr, num_reqs=num_rows,
                    draft_gather=(
                        gather, self.workspace.draft_tokens,
                        bufs.req_slot_ids[:num_reqs], max_qlen,
                    ),
                    draft_slot_b1=slot_b1,
                )
                return
            gather_mixed = getattr(self, "_gather_rec272_mixed_op", None)
            if gather_mixed is None:
                gather_mixed = getattr(
                    torch.ops.keel_deepseek_v41,
                    "engram_gather_rec272_tokens_mixed_to_pinned",
                    None,
                )
                self._gather_rec272_mixed_op = gather_mixed
            if (
                gather_mixed is not None
                and self.device.type == "cuda"
                and len(input_source_flags) == num_reqs
                and not torch.cuda.is_current_stream_capturing()
            ):
                is_draft_flags = [
                    f == INPUT_SRC_DRAFT_BUFFER for f in input_source_flags
                ]
                max_draft_cols = max(
                    (
                        len(member_tokens[_b]) - 1
                        for _b in range(num_reqs)
                        if is_draft_flags[_b]
                    ),
                    default=0,
                )
                engram_ctrl.begin_async_record272_step(
                    _qstarts, _pos_t, lookback_t, _ft_arr, num_reqs=num_rows,
                    mixed_gather=Record272MixedGather(
                        gather_op=gather_mixed,
                        draft_tokens_ws=self.workspace.draft_tokens,
                        req_slot_ids=bufs.req_slot_ids[:num_reqs],
                        is_draft_flags=is_draft_flags,
                        member_tokens=member_tokens,
                        max_qlen=max_qlen,
                        uniform_qlen=_uniform_qlen,
                        max_draft_cols=max_draft_cols,
                    ),
                )
                return
            if (
                self._rec272_tok_gpu is None
                or self._rec272_tok_gpu.shape[0] < num_reqs
                or self._rec272_tok_gpu.shape[1] < max_qlen
            ):
                self._rec272_tok_gpu = torch.empty(
                    (max(num_reqs, 128), max(max_qlen, ops.MAX_VERIFY_WIDTH)),
                    dtype=torch.int32,
                    device=self.device,
                )
            _pin_idx = self._rec272_pin_cursor
            _fp_ev = self._rec272_first_evs[_pin_idx]
            if _fp_ev is not None and not _fp_ev.query():
                # All first-token and mixed-row DMA for this lane share one fence.
                _fp_ev.synchronize()
            _fp_buf = self._rec272_first_pins[_pin_idx]
            if _fp_buf is None or _fp_buf.numel() < num_reqs:
                _fp_buf = torch.empty(
                    (max(num_reqs, 128),),
                    dtype=torch.int32,
                    pin_memory=True,
                )
                self._rec272_first_pins[_pin_idx] = _fp_buf
            _fp = _fp_buf[:num_reqs]
            _fp.numpy()[:] = _ft_arr
            engram_ctrl.order_record272_token_reuse()
            _tok2d = self._rec272_tok_gpu[:num_reqs, :max_qlen]
            _tok2d[:, 0].copy_(_fp, non_blocking=True)
            _w = max_qlen - 1
            if _w > 0:
                _slots_g = bufs.req_slot_ids[:num_reqs]
                _dt_ws = self.workspace.draft_tokens
                _dt_w = int(_dt_ws.shape[1])
                if (
                    self._rec272_draft_gather_gpu is None
                    or self._rec272_draft_gather_gpu.shape[0] < num_reqs
                    or self._rec272_draft_gather_gpu.shape[1] != _dt_w
                ):
                    self._rec272_draft_gather_gpu = torch.empty(
                        (max(num_reqs, 128), _dt_w),
                        dtype=_dt_ws.dtype,
                        device=self.device,
                    )
                _gather_view = self._rec272_draft_gather_gpu[:num_reqs]
                torch.index_select(_dt_ws, 0, _slots_g, out=_gather_view)
                _copy_w = min(_w, _dt_w)
                if _copy_w > 0:
                    _tok2d[:, 1 : 1 + _copy_w].copy_(_gather_view[:, :_copy_w])
                if not all(f == INPUT_SRC_DRAFT_BUFFER for f in input_source_flags):
                    _host_rows = [
                        _b
                        for _b, _f in enumerate(input_source_flags)
                        if _f != INPUT_SRC_DRAFT_BUFFER and len(member_tokens[_b]) > 1
                    ]
                    _n_host = len(_host_rows)
                    if _n_host:
                        _is_cuda = self.device.type == "cuda"
                        _ht_pins = getattr(self, "_rec272_host_tok_pins", None)
                        if _ht_pins is None:
                            _ht_pins = [None, None]
                            self._rec272_host_tok_pins = _ht_pins
                        _ht_buf = _ht_pins[_pin_idx]
                        if (
                            _ht_buf is None
                            or _ht_buf.shape[0] < _n_host
                            or _ht_buf.shape[1] < _w
                        ):
                            _ht_buf = torch.empty(
                                (max(_n_host, 128), max(_w, ops.DRAFT_BLOCK_SIZE - 1)),
                                dtype=torch.int32,
                                pin_memory=_is_cuda,
                            )
                            _ht_pins[_pin_idx] = _ht_buf
                        _ht_view = _ht_buf[:_n_host, :_w]
                        _ht_np = _ht_view.numpy()
                        if _uniform_qlen:
                            _ht_np[:] = [member_tokens[b][1:] for b in _host_rows]
                        else:
                            _ht_np.fill(0)
                            for _i, _b in enumerate(_host_rows):
                                tail = member_tokens[_b][1:]
                                _ht_np[_i, : len(tail)] = tail
                        if _host_rows[-1] - _host_rows[0] + 1 == _n_host:
                            _r0 = _host_rows[0]
                            _tok2d[_r0 : _r0 + _n_host, 1 : 1 + _w].copy_(
                                _ht_view, non_blocking=True
                            )
                        else:
                            _hi_pins = getattr(self, "_rec272_host_idx_pins", None)
                            if _hi_pins is None:
                                _hi_pins = [None, None]
                                self._rec272_host_idx_pins = _hi_pins
                            _hi_buf = _hi_pins[_pin_idx]
                            if _hi_buf is None or _hi_buf.numel() < _n_host:
                                _hi_buf = torch.empty(
                                    (max(_n_host, 128),),
                                    dtype=torch.int64,
                                    pin_memory=_is_cuda,
                                )
                                _hi_pins[_pin_idx] = _hi_buf
                            _hi_view = _hi_buf[:_n_host]
                            _hi_view.numpy()[:] = _host_rows
                            _ht_gpu = getattr(self, "_rec272_host_tok_gpu", None)
                            if (
                                _ht_gpu is None
                                or _ht_gpu.shape[0] < _n_host
                                or _ht_gpu.shape[1] < _w
                            ):
                                _ht_gpu = torch.empty(
                                    (max(_n_host, 128), max(_w, ops.DRAFT_BLOCK_SIZE - 1)),
                                    dtype=torch.int32,
                                    device=self.device,
                                )
                                self._rec272_host_tok_gpu = _ht_gpu
                            _hi_gpu = getattr(self, "_rec272_host_idx_gpu", None)
                            if _hi_gpu is None or _hi_gpu.numel() < _n_host:
                                _hi_gpu = torch.empty(
                                    (max(_n_host, 128),),
                                    dtype=torch.int64,
                                    device=self.device,
                                )
                                self._rec272_host_idx_gpu = _hi_gpu
                            _ht_g = _ht_gpu[:_n_host, :_w]
                            _hi_g = _hi_gpu[:_n_host]
                            _ht_g.copy_(_ht_view, non_blocking=True)
                            _hi_g.copy_(_hi_view, non_blocking=True)
                            _tok2d[:, 1 : 1 + _w].index_copy_(0, _hi_g, _ht_g)
            if _fp_ev is not None:
                _fp_ev.record(torch.cuda.current_stream(self.device))
            # GPU-backed rows may have only placeholders on the host.
            _tok_arg: Any = (
                _tok2d.reshape(-1)
                if _uniform_qlen
                else torch.cat([
                    _tok2d[i, :len(tokens)] for i, tokens in enumerate(member_tokens)
                ])
            )
        else:
            _flat_toks_t, _flat_toks = reserve_pair(scratch, "tokens", num_rows, torch.int32)
            if num_reqs == 1:
                _tlist = member_tokens[0]
                _flat_toks[0] = int(_ft_arr[0])
                if num_rows > 1:
                    _flat_toks[1:num_rows] = _tlist[1:]
            else:
                _cur = 0
                for _b in range(num_reqs):
                    _tlist = member_tokens[_b]
                    _ql = len(_tlist)
                    _flat_toks[_cur] = int(_ft_arr[_b])
                    _flat_toks[_cur + 1 : _cur + _ql] = _tlist[1:]
                    _cur += _ql
            _tok_arg = _flat_toks_t
        job_id = engram_ctrl.begin_async_record272_step(
            _qstarts,
            _pos_t,
            lookback_t,
            _tok_arg,
            num_reqs=num_rows,
        )
        if job_id > 0 and _pin_idx is not None:
            self._rec272_pin_cursor = _pin_idx ^ 1

    def _detect_trunk_kwarg(self, name: str) -> bool:
        fn = getattr(self.model, "forward_trunk", None)
        if fn is None:
            return False
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return False
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    def set_hx_handle(self, hx_handle: int) -> None:
        self.hx_handle = int(hx_handle)

    def _make_filter_aux(self, *args, **kwargs):
        factory = getattr(
            self.cuda_graph_runner, "make_filter_aux", _VerifyFilterAuxBuffers
        )
        return factory(*args, **kwargs)

    def set_cuda_graph_runner(self, runner: Any) -> None:
        if runner is not self.cuda_graph_runner:
            self._greedy_banned_bm_static = None
            self._greedy_banned_bm_last_key = None
            self._greedy_banned_bm_last_ref = None
        self.cuda_graph_runner = runner
        if (
            runner is not None
            and self._rollout_stream is not None
            and hasattr(runner, "add_aux_stream")
        ):
            runner.add_aux_stream(self._rollout_stream)

    def _can_use_fused_greedy_argmax(self) -> bool:
        ok = getattr(self, "_fused_greedy_argmax_ok", None)
        if ok is None:
            ok = (
                self.device.type == "cuda"
                and has_native_hx_argmax_merge()
                and hasattr(self.model, "_native_bf16_lm_head_weight")
                and hasattr(self.model, "lm_head")
                and hasattr(self.model, "compute_sharded_greedy_argmax")
            )
            self._fused_greedy_argmax_ok = ok
        return ok

    def _d2h_verify_out(self, verify_out_slice: torch.Tensor) -> tuple[list[int], list[int]]:
        num_reqs = int(verify_out_slice.shape[1])
        if self.device.type == "cuda":
            if self._pin_verify_out is None or self._pin_verify_out.shape[1] < num_reqs:
                self._pin_verify_out = torch.empty(
                    (2, max(num_reqs, 64)), dtype=torch.int32, pin_memory=True
                )
            pin_view = self._pin_verify_out[:, :num_reqs]
            pin_view.copy_(verify_out_slice, non_blocking=False)
            out_cpu = pin_view.tolist()
        else:
            out_cpu = verify_out_slice.cpu().tolist()
        return out_cpu[0], out_cpu[1]

    @torch.inference_mode()
    @_guard_mask_submission
    def execute(
        self,
        *,
        member_slots: list[int],
        member_positions: list[int],
        member_tokens: list[list[int]],  # per req: [anchor, d_0, ..., d_{M_b - 1}]
        temperatures: list[float],
        draft_temperatures: list[float] | None = None,
        rng_seeds: list[int] | None = None,
        rng_counters: list[int] | None = None,
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        engram_ref: StepEngramRef | None = None,
        engram_staging: AuxSharedBufferMapping | None = None,
        engram_row_indices: list[int] | torch.Tensor | None = None,
        record272_async_spec: tuple[int, Any, Any] | None = None,
        vllm_config: Any = None,
        q_logits_by_slot: dict[int, torch.Tensor] | None = None,
        q_logits_slab: torch.Tensor | None = None,
        input_source_flags: list[int] | None = None,
        slot_states: list[Any] | None = None,
        want_logprobs_by_req: list[bool] | None = None,
        collect_results: bool = True,
        async_d2h: bool = False,
        require_gpu_draft_cg: bool = False,
        allow_trunk_logits_with_gpu_draft: bool = False,
        track_graph_fallback: bool = False,
        confidence_slots: set[int] | None = None,
        update_engram_lookback: bool = True,
        adaptive_row_budget: int | None = None,
        target_verify_width: int | None = None,
        closed_loop_only: bool = False,
    ) -> SpecVerifyOutput:
        """Run ragged ``M + 1`` Verify forward, speculative accept, and atomic state commit."""
        num_reqs = len(member_slots)
        if num_reqs == 1:
            if (
                len(member_positions) != 1
                or not (0 <= member_positions[0] < 2147483648 and 0 <= member_slots[0] < self.workspace.max_seqs)
                or len(member_tokens) != 1
                or len(temperatures) != 1
                or (draft_temperatures is not None and len(draft_temperatures) != 1)
                or (slot_states is not None and (len(slot_states) != 1 or slot_states[0].slot != member_slots[0]))
                or (input_source_flags is not None and len(input_source_flags) != 1)
                or (want_logprobs_by_req is not None and len(want_logprobs_by_req) != 1)
            ):
                raise ValueError("invalid Verify batch or slot layout")
        elif (
            not num_reqs
            or not _valid_members(
                self.workspace.max_seqs, member_slots, member_positions,
                member_tokens, temperatures, draft_temperatures,
                slot_states, input_source_flags, want_logprobs_by_req,
            )
            or (
                slot_states is not None
                and any(st.slot != s for st, s in zip(slot_states, member_slots))
            )
        ):
            raise ValueError("invalid Verify batch or slot layout")

        dtemps = (
            draft_temperatures if draft_temperatures is not None else list(temperatures)
        )
        # Resolve availability before packing the trunk or padding dense Q rows.
        if q_logits_slab is not None and q_logits_slab.shape[1] < ops.DRAFT_BLOCK_SIZE:
            q_logits_by_slot = {s: q_logits_slab[s] for s in member_slots}
            q_logits_slab = None
        if q_logits_slab is None and q_logits_by_slot is not None:
            dtemps = verify_draft_temperatures(
                member_slots, [len(t) for t in member_tokens], q_logits_by_slot, dtemps
            )
        want_lp_flags = (
            [bool(want_logprobs_by_req[0])]
            if (num_reqs == 1 and want_logprobs_by_req is not None)
            else (
                [bool(f) for f in want_logprobs_by_req]
                if want_logprobs_by_req is not None
                else [False] * num_reqs
            )
        )

        native_filt_avail = self._native_filt_avail
        max_banned_len = 0
        if slot_states is not None:
            if num_reqs == 1:
                max_banned_len = len(slot_states[0].banned_tokens)
            else:
                for st in slot_states:
                    bl = len(st.banned_tokens)
                    if bl > max_banned_len:
                        max_banned_len = bl
        native_banned_avail = native_filt_avail and max_banned_len <= BANNED_CAPS[-1]

        custom_req_indices: list[int] = []
        fast_req_indices: list[int] = []
        constrained = False
        active = needs_tail = False
        any_filtered_cand = False
        vocab_size = self.cfg.vocab_size
        if slot_states is not None:
            if num_reqs == 1:
                st0 = slot_states[0]
                s_p0 = st0.sampling
                if (
                    native_filt_avail
                    and not want_lp_flags[0]
                    and st0.logprobs is None
                    and st0.grammar_matcher is None
                    and st0.constraint is None
                    and getattr(st0, "control_gate_spec", None) is None
                    and (not st0.in_thinking or st0.thinking_budget is None)
                    and not st0.banned_tokens
                    and s_p0.repetition_penalty == 1.0
                    and s_p0.presence_penalty == 0.0
                    and s_p0.frequency_penalty == 0.0
                ):
                    fast_req_indices.append(0)
                    if native_filt_avail and s_p0.temperature > 0.0:
                        any_filtered_cand = (
                            0 < s_p0.top_k < vocab_size
                            or 0.0 < s_p0.top_p < 1.0
                            or 0.0 < st0.min_p < 1.0
                        )
                else:
                    if has_fused_constraints(st0):
                        constrained = True
                        if st0.is_constraint_active():
                            active = True
                        else:
                            needs_tail = (
                                st0.needs_trigger_preview(len(member_tokens[0]) - 1)
                                if input_source_flags is not None
                                and input_source_flags[0] == INPUT_SRC_DRAFT_BUFFER
                                else st0.is_constraint_active(member_tokens[0][1:])
                            )
                            active |= needs_tail
                    if needs_custom_sampling(
                        st0,
                        want_logprobs=want_lp_flags[0],
                        lookahead_tokens=len(member_tokens[0]),
                        native_filtered=native_filt_avail,
                        native_banned=native_banned_avail,
                        member_tokens=member_tokens[0],
                    ):
                        custom_req_indices.append(0)
                    else:
                        fast_req_indices.append(0)
                    if native_filt_avail:
                        any_filtered_cand = constrained or (
                            s_p0.temperature > 0.0
                            and (
                                0 < s_p0.top_k < vocab_size
                                or 0.0 < s_p0.top_p < 1.0
                                or 0.0 < st0.min_p < 1.0
                            )
                        )
            else:
                for b, st in enumerate(slot_states):
                    if has_fused_constraints(st):
                        constrained = True
                        if st.is_constraint_active():
                            active = True
                        elif not needs_tail:
                            needs_tail = (
                                st.needs_trigger_preview(len(member_tokens[b]) - 1)
                                if input_source_flags is not None
                                and input_source_flags[b] == INPUT_SRC_DRAFT_BUFFER
                                else st.is_constraint_active(member_tokens[b][1:])
                            )
                            active |= needs_tail
                    if needs_custom_sampling(
                        st,
                        want_logprobs=want_lp_flags[b],
                        lookahead_tokens=len(member_tokens[b]),
                        native_filtered=native_filt_avail,
                        native_banned=native_banned_avail,
                        member_tokens=member_tokens[b],
                    ):
                        custom_req_indices.append(b)
                    else:
                        fast_req_indices.append(b)
                    if not any_filtered_cand and native_filt_avail:
                        s_p = st.sampling
                        any_filtered_cand = constrained or (
                            s_p.temperature > 0.0
                            and (
                                0 < s_p.top_k < vocab_size
                                or 0.0 < s_p.top_p < 1.0
                                or 0.0 < st.min_p < 1.0
                            )
                        )
        else:
            fast_req_indices = list(range(num_reqs))

        # CUDA Graph fast path for SPEC_VERIFY (zero host syncs inside replay).
        # Supports: greedy fused-argmax HX merge, stochastic, filtered top_k/top_p/min_p,
        # in-graph banned_tokens, contiguous q_logits slab gather, and static-buffer Engram!
        runner = self.cuda_graph_runner
        fallback_reason = "verify_dispatch_ineligible"
        trace = current_step_trace.get()
        if trace is not None:
            scheduled = max(map(len, member_tokens))
            trace.metrics.update(
                actual_B=num_reqs,
                draft_K=scheduled - 1,
                verify_host_inputs=(
                    input_source_flags.count(INPUT_SRC_TOKENS)
                    if input_source_flags is not None else num_reqs
                ),
                verify_dispatch="eager",
                target_vw=target_verify_width or scheduled,
                actual_vw=scheduled,
            )
        engram_ctrl = getattr(self.model, "engram", None)
        engram_enabled = bool(
            engram_ctrl is not None
            and getattr(engram_ctrl, "enabled", False)
            and self._trunk_supports_static_engram
        )
        dummy_engram = bool(
            getattr(self.workspace, "_precapture_readonly_kv", False)
            and slot_states is not None
            and engram_ref is None
        )
        has_rec272 = bool(
            engram_enabled and getattr(engram_ctrl, "has_record272_lookup", False)
        )
        zero_async_rec272 = bool(
            has_rec272
            and record272_async_spec is None
            and not dummy_engram
            and (engram_ref is None or getattr(engram_ref, "num_tokens", 1) == 0)
            and runner is not None
            and runner.has_verify_rec272()
        )
        use_async_rec272 = bool(
            engram_enabled
            and (
                (record272_async_spec is not None and has_rec272)
                or (dummy_engram and self._precapture_async_record272)
                or zero_async_rec272
            )
        )
        engram_active = bool(
            engram_enabled
            and (
                dummy_engram
                or use_async_rec272
                or (engram_ref is not None and engram_staging is not None)
            )
        )
        if (
            runner is not None
            and self.device.type == "cuda"
            and rng_seeds is None
            and rng_counters is None
        ):
            # Single-pass extraction of max_seq, max_qlen, num_rows, and block-size eligibility.
            all_valid_qlen = True
            max_seq = 0
            max_qlen = 1
            num_rows = 0
            max_block = ops.MAX_VERIFY_WIDTH
            for b in range(num_reqs):
                ql = len(member_tokens[b])
                if ql < 1 or ql > max_block:
                    all_valid_qlen = False
                    break
                num_rows += ql
                if ql > max_qlen:
                    max_qlen = ql
                end_pos = member_positions[b] + ql
                if end_pos > max_seq:
                    max_seq = end_pos
            bucket_rows = (
                runner.select_bucket(ExecMode.SPEC_VERIFY, num_reqs)
                if all_valid_qlen
                else None
            )
            fallback_reason = "verify_no_bucket" if all_valid_qlen else "verify_invalid_width"
            if (
                custom_req_indices
                and require_gpu_draft_cg
                and not allow_trunk_logits_with_gpu_draft
            ):
                raise _VerifyRequiresDraftSyncError(
                    "draft_sync_custom_samp",
                    "post-graph sampling requires materialized draft proposals"
                )
            if bucket_rows is not None and custom_req_indices:
                # Keep the trunk captured when post-graph processing is required.
                assert slot_states is not None
                ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)
                verify_width = max(2, min(max_qlen, ops.MAX_VERIFY_WIDTH))

                def _make_trunk_logits_variant(reg: int, vw: int) -> tuple[Any, ...]:
                    v: tuple[Any, ...] = (reg, engram_active, vw, "trunk_logits")
                    return (*v, "rec272") if use_async_rec272 else v

                tl_variant = _make_trunk_logits_variant(ctx_regime, verify_width)
                if (
                    not getattr(runner, "_precapturing", False)
                    and not runner.has_graph(ExecMode.SPEC_VERIFY, bucket_rows, tl_variant)
                ):
                    promoted = False
                    for cand_reg in range(ctx_regime, 3):
                        for cand_vw in range(verify_width, ops.MAX_VERIFY_WIDTH + 1):
                            cand_var = _make_trunk_logits_variant(cand_reg, cand_vw)
                            if runner.has_graph(ExecMode.SPEC_VERIFY, bucket_rows, cand_var):
                                ctx_regime = cand_reg
                                verify_width = cand_vw
                                tl_variant = cand_var
                                promoted = True
                                break
                        if promoted:
                            break

                tl_has_graph = runner.has_graph(
                    ExecMode.SPEC_VERIFY, bucket_rows, tl_variant
                )
                tl_ready = True
                if (
                    tl_has_graph
                    and not runner._precapturing
                    and not runner.is_failed(
                        ExecMode.SPEC_VERIFY, bucket_rows, tl_variant
                    )
                ):
                    tl_ready = runner.ensure_graph_ready(
                        ExecMode.SPEC_VERIFY,
                        bucket_rows,
                        tl_variant,
                        protected_keys=runner.active_paired_keys(ExecMode.SPEC_VERIFY),
                    )
                    if not tl_ready:
                        fallback_reason = "verify_trunk_graph_reload_oom"
                if (
                    tl_ready
                    and not runner.is_failed(
                        ExecMode.SPEC_VERIFY, bucket_rows, tl_variant
                    )
                    and (runner._precapturing or tl_has_graph)
                ):
                    bufs_tl: StaticGraphStepBuffers = runner.get_or_create_buffers(
                        ExecMode.SPEC_VERIFY,
                        bucket_rows,
                        tl_variant,
                        lambda: StaticGraphStepBuffers(
                            mode="verify",
                            bucket_reqs=bucket_rows,
                            cfg=self.cfg,
                            workspace=self.workspace,
                            ctx_regime=ctx_regime,
                            stochastic=True,
                            local_vocab_width=0,
                            enable_engram=engram_active,
                            engram_n_hash_cols=(
                                int(engram_ctrl.n_hash_cols)
                                if engram_active and engram_ctrl is not None
                                else 0
                            ),
                            engram_head_dim=(
                                int(engram_ctrl.head_dim)
                                if engram_active and engram_ctrl is not None
                                else 0
                            ),
                            verify_width=verify_width,
                        ),
                    )
                    if require_gpu_draft_cg and not bufs_tl._use_gpu_gather:
                        raise _VerifyRequiresDraftSyncError(
                            "draft_sync_cg_graph", "trunk graph lacks GPU gather"
                        )
                    if trace is not None:
                        pack_start = time.perf_counter_ns()
                    packed = bufs_tl.populate_verify(
                        member_slots=member_slots,
                        member_positions=member_positions,
                        member_tokens=member_tokens,
                        temperatures=temperatures,
                        draft_temperatures=dtemps,
                        page_tables=page_tables,
                        q_logits_by_slot=None,
                        input_source_flags=input_source_flags,
                    )
                    if trace is not None:
                        trace.add_elapsed("pack_metadata_us", pack_start)
                    if packed:
                        if trace is not None:
                            engram_start = time.perf_counter_ns()
                        static_engram_pair_tl: tuple[torch.Tensor, torch.Tensor] | None = None
                        if use_async_rec272 and engram_ctrl is not None:
                            assert bufs_tl.engram_rows is not None
                            assert bufs_tl.engram_mask is not None
                            if dummy_engram or zero_async_rec272:
                                engram_ctrl.reset_async_record272_for_capture()
                                if hasattr(engram_ctrl, "sync_pending_static_h2d_on_current_stream"):
                                    engram_ctrl.sync_pending_static_h2d_on_current_stream()
                                bufs_tl.engram_rows.zero_()
                                bufs_tl.engram_mask.zero_()
                            else:
                                assert record272_async_spec is not None
                                self._prepare_rec272_async(
                                    engram_ctrl=engram_ctrl,
                                    bufs=bufs_tl,
                                    record272_async_spec=record272_async_spec,
                                    member_positions=member_positions,
                                    member_tokens=member_tokens,
                                    input_source_flags=input_source_flags,
                                    num_reqs=num_reqs,
                                    num_rows=num_rows,
                                    max_qlen=max_qlen,
                                    member_slots=member_slots,
                                )
                            static_engram_pair_tl = (bufs_tl.engram_rows, bufs_tl.engram_mask)
                        elif dummy_engram and engram_active:
                            assert bufs_tl.engram_rows is not None
                            assert bufs_tl.engram_mask is not None
                            bufs_tl.engram_rows.zero_()
                            bufs_tl.engram_mask.zero_()
                            static_engram_pair_tl = (bufs_tl.engram_rows, bufs_tl.engram_mask)
                        elif (
                            engram_active
                            and engram_ctrl is not None
                            and engram_ref is not None
                            and engram_staging is not None
                            and bufs_tl.engram_rows is not None
                            and bufs_tl.engram_mask is not None
                        ):
                            engram_ctrl.copy_into_static_buffers(
                                engram_ref,
                                engram_staging,
                                bufs_tl.engram_rows,
                                bufs_tl.engram_mask,
                                num_reqs=num_rows,
                                row_indices=engram_row_indices,
                            )
                            static_engram_pair_tl = (bufs_tl.engram_rows, bufs_tl.engram_mask)

                        if trace is not None:
                            trace.add_elapsed("engram_prepare_us", engram_start)
                        draft_model_tl = getattr(self.model, "draft", None)
                        capture_aux_tl = (
                            draft_model_tl is not None and self.cfg.num_draft_layers > 0
                        )
                        if not runner.has_graph(ExecMode.SPEC_VERIFY, bucket_rows, tl_variant):
                            snap_tl = self.workspace.snapshot_slots_for_capture(member_slots)

                            def _restore_tl_state() -> None:
                                self.workspace.restore_slots_from_capture(snap_tl)

                            def _verify_trunk_logits_graph_body() -> None:
                                bufs_tl.gather_workspace_state(gather_q_stats=True)
                                trunk_kw_tl: dict[str, Any] = {
                                    "engram_ref": None,
                                    "engram_staging": None,
                                    "member_media_spans": None,
                                    "capture_dspark_aux": capture_aux_tl,
                                }
                                if static_engram_pair_tl is not None:
                                    trunk_kw_tl["static_engram_inputs"] = static_engram_pair_tl
                                use_fused_norm_tl = (
                                    self._trunk_supports_apply_final_norm
                                    and hasattr(self.model, "compute_sharded_logits_from_hidden")
                                )
                                if use_fused_norm_tl:
                                    trunk_kw_tl["apply_final_norm"] = False
                                if vllm_config is not None:
                                    from vllm.forward_context import set_forward_context

                                    with set_forward_context(
                                        attn_metadata=bufs_tl.indexer_attn_meta,
                                        vllm_config=vllm_config,
                                    ):
                                        hidden_g, main_h_g = self.model.forward_trunk(
                                            bufs_tl.input_ids,
                                            bufs_tl.positions,
                                            bufs_tl.step_meta,
                                            **trunk_kw_tl,
                                        )
                                else:
                                    hidden_g, main_h_g = self.model.forward_trunk(
                                        bufs_tl.input_ids,
                                        bufs_tl.positions,
                                        bufs_tl.step_meta,
                                        **trunk_kw_tl,
                                    )

                                seeded_tl = False
                                draft_ovl_tl = False
                                main_s_tl = torch.cuda.current_stream(self.device)
                                aux_s_list_tl = getattr(self.model, "aux_streams", None)
                                if draft_model_tl is not None and main_h_g is not None:
                                    if (
                                        aux_s_list_tl is not None
                                        and len(aux_s_list_tl) >= 2
                                        and self._ev_trunk_done is not None
                                        and self._ev_draft_seed_done is not None
                                    ):
                                        seed_s_tl = aux_s_list_tl[1]
                                        self._ev_trunk_done.record(main_s_tl)
                                        seed_s_tl.wait_event(self._ev_trunk_done)
                                        with torch.cuda.stream(seed_s_tl):
                                            _record_aux_stream(main_h_g, seed_s_tl)
                                            bufs_tl.positions.record_stream(seed_s_tl)
                                            bufs_tl.req_slot_ids.record_stream(seed_s_tl)
                                            bufs_tl.row_requests.record_stream(seed_s_tl)
                                            main_x_tl = draft_model_tl.combine_target_aux(main_h_g)
                                            draft_model_tl.seed_context_kv_planar(
                                                main_x_tl,
                                                bufs_tl.positions,
                                                bufs_tl.req_slot_ids,
                                                bufs_tl.row_requests,
                                            )
                                            self._ev_draft_seed_done.record(seed_s_tl)
                                        draft_ovl_tl = True
                                        seeded_tl = True
                                    else:
                                        main_x_tl = draft_model_tl.combine_target_aux(main_h_g)
                                        draft_model_tl.seed_context_kv_planar(
                                            main_x_tl,
                                            bufs_tl.positions,
                                            bufs_tl.req_slot_ids,
                                            bufs_tl.row_requests,
                                        )
                                        seeded_tl = True

                                target_logits_tl = (
                                    self.model.compute_sharded_logits_from_hidden(hidden_g)
                                    if use_fused_norm_tl
                                    else self.model.compute_sharded_logits(hidden_g)
                                )
                                if draft_ovl_tl and self._ev_draft_seed_done is not None:
                                    main_s_tl.wait_event(self._ev_draft_seed_done)
                                bufs_tl._custom_target_logits = target_logits_tl
                                bufs_tl._custom_seeded_draft = seeded_tl

                            if use_async_rec272 and engram_ctrl is not None:
                                _prev_rec272_tl = bool(
                                    getattr(engram_ctrl, "_rec272_async_pending", False)
                                )
                                engram_ctrl._rec272_async_pending = True
                                try:
                                    tl_ok = runner.try_capture_bucket(
                                        ExecMode.SPEC_VERIFY,
                                        bucket_rows,
                                        _verify_trunk_logits_graph_body,
                                        before_iter=_restore_tl_state,
                                        variant=tl_variant,
                                    )
                                finally:
                                    engram_ctrl._rec272_async_pending = _prev_rec272_tl
                            else:
                                tl_ok = runner.try_capture_bucket(
                                    ExecMode.SPEC_VERIFY,
                                    bucket_rows,
                                    _verify_trunk_logits_graph_body,
                                    before_iter=_restore_tl_state,
                                    variant=tl_variant,
                                )
                            if (
                                tl_ok
                                and runner._precapturing
                                and getattr(self.workspace, "_precapture_readonly_kv", False)
                            ):
                                # No real tokens or scores to commit during capture.
                                if use_async_rec272 and engram_ctrl is not None:
                                    engram_ctrl.record272_reads_submitted()
                                _restore_tl_state()
                                return SpecVerifyOutput(
                                    accepted_counts=[0] * num_reqs,
                                    next_tokens=[0] * num_reqs,
                                    emitted_tokens_per_req=[[0] for _ in member_slots],
                                    committed_positions=[p + 1 for p in member_positions],
                                )
                        else:
                            tl_ok = True
                        if tl_ok:
                            pre_rolled_aux: _VerifyFilterAuxBuffers | None = None
                            any_draft_buf_tl = bool(
                                input_source_flags is not None
                                and any(
                                    flag == INPUT_SRC_DRAFT_BUFFER
                                    for flag in input_source_flags
                                )
                            )
                            if (
                                not any_draft_buf_tl
                                and self._rollout_stream is not None
                                and slot_states is not None
                                and any(st.is_grammar_active() for st in slot_states)
                                and (
                                    not self.followerless_shared_grammar
                                    or all(
                                        not st.is_constraint_active()
                                        or (
                                            is_device_plan_slot(st)
                                            and st.grammar_matcher.device_plan(max_qlen)
                                            is not None
                                        )
                                        for st in slot_states
                                    )
                                )
                                and not needs_tail
                                and not any(
                                    needs_python_custom_sampling(
                                        st,
                                        lookahead_tokens=len(member_tokens[b]),
                                        native_filtered=native_filt_avail,
                                        native_banned=native_banned_avail,
                                        member_tokens=member_tokens[b],
                                    )
                                    for b, st in enumerate(slot_states)
                                )
                            ):
                                any_banned_tl = bool(
                                    native_banned_avail and max_banned_len > 0
                                )
                                banned_cap_tl = (
                                    banned_capacity(max_banned_len)
                                    if any_banned_tl
                                    else 0
                                )
                                v_beg_tl, w_sh_tl = self._local_vocab_range()
                                aux_key_tl = (bucket_rows, banned_cap_tl)
                                aux_tl = self._filter_aux_bufs.get(aux_key_tl)
                                if aux_tl is None:
                                    aux_tl = self._make_filter_aux(
                                        bufs_tl.req_cap,
                                        banned_cap_tl,
                                        self.device,
                                        vocab_begin=v_beg_tl,
                                        local_width=w_sh_tl,
                                        vocab_size=self.cfg.vocab_size,
                                        row_cap=bucket_rows * ops.MAX_VERIFY_WIDTH,
                                        mask_ring=self.mask_ring,
                                    )
                                    self._filter_aux_bufs[aux_key_tl] = aux_tl
                                constraints_tl = aux_tl.prepare_constraints(
                                    slot_states, verify=True, filtered_verify=True
                                )
                                if constraints_tl.prepare_device_verify(
                                    slot_states, steps=max_qlen
                                ):
                                    assert bufs_tl.draft_mat is not None
                                    eff_hx_tl = (
                                        self.hx_handle
                                        if self.tp_size > 1
                                        else (
                                            self.hx_handle
                                            if self.hx_handle > 0
                                            else -1
                                        )
                                    )
                                    constraints_tl.start_verify_rollout(
                                        self._rollout_stream,
                                        bufs_tl.query_spans[:bucket_rows],
                                        bufs_tl.draft_mat[:bucket_rows],
                                        hx_handle=eff_hx_tl,
                                        tp=self.tp_size,
                                        live_rows=bufs_tl.device_rows,
                                    )
                                    pre_rolled_aux = aux_tl
                                else:
                                    constraints_tl.retire_device_verify()
                                    constraints_tl.set_active(False)
                            rec272_tl_fenced = False
                            try:
                                if trace is not None:
                                    trace.metrics.update(
                                        verify_dispatch="trunk_cg",
                                        actual_vw=verify_width,
                                    )
                                runner.replay(ExecMode.SPEC_VERIFY, bucket_rows, variant=tl_variant)
                                if use_async_rec272 and engram_ctrl is not None:
                                    engram_ctrl.record272_reads_submitted()
                                    rec272_tl_fenced = True
                                return self._post_graph_custom_verify(
                                    bufs=bufs_tl,
                                    bucket_rows=bucket_rows,
                                    member_slots=member_slots,
                                    member_positions=member_positions,
                                    member_tokens=member_tokens,
                                    temperatures=temperatures,
                                    dtemps=dtemps,
                                    slot_states=slot_states,
                                    want_lp_flags=want_lp_flags,
                                    q_logits_by_slot=q_logits_by_slot,
                                    q_logits_slab=q_logits_slab,
                                    native_filt_avail=native_filt_avail,
                                    native_banned_avail=native_banned_avail,
                                    max_banned_len=max_banned_len,
                                    collect_results=collect_results,
                                    update_engram_lookback=update_engram_lookback,
                                    pre_rolled_aux=pre_rolled_aux,
                                    defer_emission=require_gpu_draft_cg,
                                    async_scores=async_d2h and require_gpu_draft_cg,
                                )
                            finally:
                                if (
                                    use_async_rec272
                                    and engram_ctrl is not None
                                    and not rec272_tl_fenced
                                ):
                                    engram_ctrl.record272_reads_submitted()
                                if (
                                    pre_rolled_aux is not None
                                    and pre_rolled_aux.constraints is not None
                                ):
                                    if (
                                        self._rollout_stream is not None
                                        and self.device.type == "cuda"
                                    ):
                                        torch.cuda.current_stream(self.device).wait_stream(
                                            self._rollout_stream
                                        )
                                    pre_rolled_aux.constraints.retire_device_verify()
                        if use_async_rec272 and engram_ctrl is not None:
                            engram_ctrl.record272_reads_submitted()

            elif bucket_rows is not None:
                precapturing = runner._precapturing
                b1_greedy_cache_hit = False
                b1_bt0: tuple[int, ...] | None = None
                b1_dyn0: tuple[int, ...] = ()
                b1_g0: int | None = None
                b1_cache_key: tuple[Any, ...] | None = None
                ws_slab_ref = getattr(self.workspace, "_draft_q_logits_slab", None)
                if (
                    num_reqs == 1
                    and bucket_rows == 1
                    and not precapturing
                    and not dummy_engram
                    and not active
                    and not needs_tail
                    and q_logits_by_slot is None
                    and (q_logits_slab is None or q_logits_slab is ws_slab_ref)
                    and adaptive_verify_min_batch() > 1
                    and not os.environ.get("KEEL_DEEPSEEK_V41_LM_HEAD_TOPK_FAST_PATH")
                ):
                    if max_banned_len == 0:
                        b1_bt0 = ()
                    elif (
                        slot_states is not None
                        and type(slot_states[0].banned_tokens) is tuple
                        and len(slot_states[0].banned_tokens) > 4
                    ):
                        b1_bt0 = slot_states[0].banned_tokens
                    if b1_bt0 is not None:
                        if slot_states is not None:
                            st0_c = slot_states[0]
                            b1_dyn0 = st0_c.dynamic_banned_tokens()
                            eff_g_c = getattr(st0_c, "effective_verify_guard_token", None)
                            b1_g0 = (
                                eff_g_c()
                                if eff_g_c is not None
                                else st0_c.constraint_trigger_guard_token()
                            )
                        else:
                            b1_g0 = -1
                        if len(b1_dyn0) <= 4:
                            ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)
                            verify_width = max(2, min(max_qlen, ops.MAX_VERIFY_WIDTH))
                            t0 = temperatures[0]
                            dt0 = dtemps[0]
                            b1_cache_key = (
                                id(runner),
                                id(self.mask_ring),
                                ctx_regime,
                                verify_width,
                                engram_active,
                                use_async_rec272,
                                native_banned_avail,
                                constrained,
                                any_filtered_cand,
                                t0 > 0.0,
                                ops.effective_temperature(t0, dt0) == 0.0,
                                q_logits_slab is not None,
                                b1_g0 == -1,
                                bool(b1_dyn0),
                            )
                            cache = self._b1_verify_cache
                            if (
                                cache is not None
                                and cache[0] == b1_cache_key
                                and cache[1] is b1_bt0
                            ):
                                if not runner.resident:
                                    raise RuntimeError("decode buffers are offloaded")
                                (
                                    _,
                                    cached_bt0,
                                    cached_flags,
                                    variant,
                                    v_key,
                                    bufs,
                                    aux_bufs,
                                    aux_key,
                                    ctx_regime,
                                    verify_width,
                                ) = cache
                                (
                                    any_filtered,
                                    any_stochastic,
                                    any_banned,
                                    use_greedy_banned_bitmask,
                                    use_fused_logits_banned_bitmask,
                                    banned_cap,
                                    unified_stoch_filt,
                                    has_q_logits,
                                    use_direct_slab,
                                    use_slab_gather,
                                    variant_filtered,
                                    local_vocab_w,
                                ) = cached_flags
                                q_slab_ok = (
                                    (not has_q_logits)
                                    or (
                                        ws_slab_ref is not None
                                        and ws_slab_ref.device == self.device
                                        and int(ws_slab_ref.shape[-1]) == local_vocab_w
                                    )
                                )
                                if (
                                    q_slab_ok
                                    and v_key in runner._graphs
                                    and runner._static_buffers.get(v_key) is bufs
                                    and self._filter_aux_bufs.get(aux_key) is aux_bufs
                                ):
                                    b1_greedy_cache_hit = True
                                    uniform_banned = True
                                    canon_banned = cached_bt0 if any_banned else ()
                                    topk_fast_k = 0
                                    use_local_topk_fast_path = False
                                    q_slab = ws_slab_ref if has_q_logits else None
                                    all_from_slab = has_q_logits
                                    use_adaptive_verify = False
                                    eff_adaptive_budget = None
                                    eff_adaptive_min_surv = 0.0
                                    want_conf_mass = False
                                    has_existing_graph = True
                                    buf_ragged_verify = False
                                    ragged_buf_ok = True
                                    plan_buf_ok = True
                                    if trace is not None:
                                        trace.metrics["verify_constraint_active"] = False
                                        if target_verify_width:
                                            trace.metrics["adaptive_skip"] = "batch_size"
                                    constraints = aux_bufs.constraints
                                    assert constraints is not None

                if not b1_greedy_cache_hit:
                    masked_greedy = (
                        (constrained or max_banned_len > 0)
                        and not any(t > 0.0 for t in temperatures)
                        and self._can_use_fused_greedy_argmax()
                        and supports_masked_head(self.model)
                        and can_fuse_masked_greedy(
                            slot_states, verify=True, tp_size=self.tp_size
                        )
                    )
                    any_filtered = any_filtered_cand and not masked_greedy
                    any_stochastic = any_filtered or any(
                        t > 0.0 for t in temperatures
                    )
                    any_banned = bool(native_banned_avail and max_banned_len > 0 and not masked_greedy)
                    uniform_banned = True
                    canon_banned = ()
                    if any_banned and slot_states is not None:
                        uniform_banned, canon_banned = has_uniform_banned_tokens(slot_states)
                    use_greedy_banned_bitmask = bool(
                        (not any_stochastic)
                        and (not any_filtered)
                        and any_banned
                        and uniform_banned
                        and self._argmax_supports_banned_bitmask
                        and self._can_use_fused_greedy_argmax()
                    )
                    use_fused_logits_banned_bitmask = bool(
                        any_stochastic
                        and (uniform_banned or self._native_filt_avail)
                        and ops.has_native_rmsnorm_lm_head()
                        and callable(getattr(self.model, "_native_bf16_lm_head_weight", None))
                    )
                    topk_fast_k = 0
                    if (
                        any_stochastic
                        and not constrained
                        and uniform_banned
                        and slot_states is not None
                    ):
                        _topk_env = os.environ.get("KEEL_DEEPSEEK_V41_LM_HEAD_TOPK_FAST_PATH")
                        if (
                            _topk_env is not None
                            and _topk_env.strip().lower() not in ("", "0", "false", "no", "off")
                            and all(
                                ops.effective_temperature(t, dt) == 0.0
                                for t, dt in zip(temperatures, dtemps, strict=True)
                            )
                            and ops.has_native_op("rmsnorm_lm_head_local_topk_lse")
                            and ops.has_native_op("verify_accept_from_local_topk")
                            and callable(getattr(self.model, "_native_bf16_lm_head_weight", None))
                        ):
                            req_tks = [int(getattr(st.sampling, "top_k", 0) or 0) for st in slot_states]
                            if req_tks and all(1 <= k <= 63 for k in req_tks):
                                topk_fast_k = max(req_tks)
                    use_local_topk_fast_path = topk_fast_k > 0
                    banned_cap = (
                        0
                        if use_greedy_banned_bitmask
                        else (banned_capacity(max_banned_len) if any_banned else 0)
                    )
                    ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)
                    unified_stoch_filt = bool(any_stochastic and self._native_filt_avail)
                    if unified_stoch_filt:
                        # Graph shape is independent of the live deny list.
                        banned_cap = BANNED_CAPS[-1]
                        any_banned = True
                    # Only the workspace slab has a stable address across replays.
                    if q_logits_slab is not None and q_logits_slab is not getattr(
                        self.workspace, "_draft_q_logits_slab", None
                    ):
                        q_logits_by_slot = {s: q_logits_slab[s] for s in member_slots}
                        q_logits_slab = None
                    if any_stochastic and q_logits_slab is not None:
                        has_q_logits = True
                        q_slab = q_logits_slab
                        all_from_slab = True
                        local_vocab_w = int(q_logits_slab.shape[-1])
                    else:
                        present_ql = (
                            [q_logits_by_slot.get(s) for s in member_slots]
                            if (any_stochastic and q_logits_by_slot)
                            else []
                        )
                        has_q_logits = any(t is not None for t in present_ql)
                        q_slab, all_from_slab = (
                            _q_logits_match_slab(
                                self.workspace,
                                member_slots,
                                q_logits_by_slot,
                                draft_temperatures=dtemps,
                                temperatures=temperatures,
                            )
                            if has_q_logits
                            else (None, False)
                        )
                        local_vocab_w = (
                            int(next(t.shape[-1] for t in present_ql if t is not None))
                            if has_q_logits
                            else 0
                        )
                    # Unified dg0 / dg1 / mixed CUDA Graph key:
                    # When all effective draft temperatures are 0 (dg1 / mixed dg1+greedy),
                    # verify_accept_filtered_step never reads q_logits, so reusing the workspace
                    # q_slab binds dg0, dg1, mixed, and startup precapture onto ONE CUDA Graph key.
                    if unified_stoch_filt and not has_q_logits:
                        all_draft_greedy = all(
                            ops.effective_temperature(t, dt) == 0.0
                            for t, dt in zip(temperatures, dtemps, strict=True)
                        )
                        is_precapture = bool(
                            getattr(self.workspace, "_precapture_readonly_kv", False)
                        )
                        if all_draft_greedy or is_precapture:
                            ws_slab = getattr(self.workspace, "_draft_q_logits_slab", None)
                            if ws_slab is None and hasattr(self.workspace, "ensure_draft_q_logits"):
                                lm_head = getattr(self.model, "lm_head", None)
                                lm_w = getattr(lm_head, "weight", None) if lm_head is not None else None
                                if (
                                    lm_w is not None
                                    and lm_w.ndim == 2
                                    and int(lm_w.shape[0]) > 0
                                    and (int(lm_w.shape[0]) % 4) == 0
                                ):
                                    ws_slab = self.workspace.ensure_draft_q_logits(int(lm_w.shape[0]))
                                    self.workspace._draft_q_logits_slab = ws_slab
                            if ws_slab is not None and ws_slab.device == self.device:
                                q_slab = ws_slab
                                has_q_logits = True
                                all_from_slab = True
                                local_vocab_w = int(ws_slab.shape[-1])
                    use_direct_slab = bool(
                        all_from_slab and q_slab is not None and self._native_filt_avail
                    )
                    use_slab_gather = bool(
                        (not use_direct_slab)
                        and all_from_slab
                        and q_slab is not None
                        and self._in_graph_slab_gather
                    )
                    # Unified filtered path: when unified_stoch_filt is active, always bind aux_bufs
                    # (defaulting to top_k=0, top_p=1.0, min_p=0.0 when unfiltered) so unfiltered,
                    # top_k/top_p/min_p, and mixed batches share ONE single CUDA Graph key!
                    variant_filtered = False if unified_stoch_filt else any_filtered
                    sched_verify_width = max(2, min(max_qlen, ops.MAX_VERIFY_WIDTH))
                    verify_width = sched_verify_width
                    req_ctx_regime = ctx_regime
                    req_verify_width = verify_width

                    adv_mode = adaptive_verify_mode()
                    adv_min_b = adaptive_verify_min_batch(adv_mode)
                    use_adaptive_verify = False
                    eff_adaptive_budget = None
                    eff_adaptive_min_surv = 0.0
                    want_conf_mass = False
                    conf_ready = False
                    skip = None
                    if bucket_rows < adv_min_b and not (5 <= bucket_rows <= 8) and not precapturing:
                        skip = "batch_size"
                    else:
                        draft_m = getattr(self.model, "draft", None)
                        conf_ready = confidence_head_ready(draft_m, mode=adv_mode)
                        head_ready = conf_ready
                        if conf_ready and confidence_slots is not None and input_source_flags:
                            conf_ready = all(
                                slot in confidence_slots
                                for slot, flag in zip(member_slots, input_source_flags, strict=True)
                                if flag == INPUT_SRC_DRAFT_BUFFER
                            )
                        has_any_draft_buf = (
                            input_source_flags is not None
                            and len(input_source_flags) == num_reqs
                            and any(f == INPUT_SRC_DRAFT_BUFFER for f in input_source_flags)
                        )
                        want_conf_mass = bool(
                            conf_ready
                            and bucket_rows <= 512
                            and not precapturing
                            and hasattr(self.workspace, "draft_confidence_probs")
                            and confidence_bucket_eligible(bucket_rows, adv_min_b)
                            and has_any_draft_buf
                            and max_qlen >= 3
                            and max_qlen <= ops.DRAFT_BLOCK_SIZE + 1
                        )
                        if not conf_ready:
                            skip = "confidence_slots" if head_ready else "confidence_head"
                        elif bucket_rows > 512 or bucket_rows < adv_min_b:
                            skip = "batch_size"
                        elif precapturing:
                            skip = "capture"
                        elif not hasattr(self.workspace, "draft_confidence_probs"):
                            skip = "confidence_buffer"
                        elif not adaptive_verify_min_k() <= max_qlen - 1 < ops.DRAFT_BLOCK_SIZE:
                            skip = "width"
                        elif not has_any_draft_buf:
                            skip = "draft_source"
                        elif has_q_logits and not use_direct_slab:
                            skip = "dense_q"
                        elif any(
                            has_fused_constraints(st)
                            and not st.inactive_for_verify(
                                len(member_tokens[i]) - 1,
                                None if input_source_flags[i] == INPUT_SRC_DRAFT_BUFFER
                                else member_tokens[i][1:],
                            )
                            for i, st in enumerate(slot_states or ())
                        ):
                            skip = "constraint"
                        elif (
                            engram_active
                            and not use_async_rec272
                            and not dummy_engram
                            and engram_ref is not None
                            and int(getattr(engram_ref, "num_tokens", 0)) > 0
                        ):
                            skip = "engram"
                    if skip is None:
                        if target_verify_width is not None:
                            target_adv_vw = (
                                int(target_verify_width)
                                if 2 <= int(target_verify_width) < max_qlen
                                else None
                            )
                        elif (
                            closed_loop_only
                            and adv_mode == "auto"
                            and adaptive_row_budget is None
                            and not has_explicit_adaptive_verify_override()
                        ):
                            target_adv_vw = None
                        else:
                            target_adv_vw = select_adaptive_verify_width(
                                num_reqs, bucket_rows, max_qlen
                            )
                        if target_adv_vw is not None:
                            if trace is not None:
                                trace.metrics["target_vw"] = target_adv_vw
                            cand_found = False
                            skip = "ragged_graph"
                            for cand_reg in range(ctx_regime, 3):
                                for cand_vw in range(target_adv_vw, max_qlen):
                                    cand_var = _make_verify_variant(
                                        cand_reg, cand_vw,
                                        any_stochastic=any_stochastic,
                                        has_q_logits=has_q_logits,
                                        engram_active=engram_active,
                                        variant_filtered=variant_filtered,
                                        banned_cap=banned_cap,
                                        use_direct_slab=use_direct_slab,
                                        use_greedy_banned_bitmask=use_greedy_banned_bitmask,
                                        use_fused_logits_banned_bitmask=use_fused_logits_banned_bitmask,
                                        use_local_topk_fast_path=use_local_topk_fast_path,
                                        topk_fast_k=topk_fast_k,
                                        use_async_rec272=use_async_rec272,
                                        ragged=True,
                                    )
                                    if runner.has_graph(
                                        ExecMode.SPEC_VERIFY, bucket_rows, cand_var
                                    ):
                                        if not runner.resident:
                                            raise RuntimeError("decode buffers are offloaded")
                                        skip = "ragged_buffer"
                                        existing_buf = runner._static_buffers.get(
                                            (ExecMode.SPEC_VERIFY, bucket_rows, cand_var)
                                        )
                                        if existing_buf is not None and getattr(
                                            existing_buf, "ragged_verify", False
                                        ):
                                            ctx_regime = cand_reg
                                            verify_width = cand_vw
                                            variant = cand_var
                                            use_adaptive_verify = True
                                            cand_found = True
                                            break
                                if cand_found:
                                    break
                            if use_adaptive_verify:
                                eff_adaptive_min_surv = adaptive_verify_min_survival()
                                cap_rows = bucket_rows * verify_width
                                if adaptive_row_budget is not None:
                                    eff_adaptive_budget = max(
                                        num_reqs, min(int(adaptive_row_budget), cap_rows)
                                    )
                                elif target_verify_width is not None:
                                    eff_adaptive_budget = min(
                                        cap_rows, num_reqs * verify_width, num_rows
                                    )
                                else:
                                    eff_adaptive_budget = min(cap_rows, num_rows)

                    if trace is not None:
                        trace.metrics["verify_constraint_active"] = active
                        if not use_adaptive_verify and target_verify_width:
                            trace.metrics["adaptive_skip"] = skip or "target_width"
                    variant_ragged = bool(use_adaptive_verify)
                    if not use_adaptive_verify:
                        if precapturing:
                            variant_ragged = bool(
                                conf_ready
                                and verify_width < ops.DRAFT_BLOCK_SIZE
                                and bucket_rows >= adv_min_b
                            )
                        variant = _make_verify_variant(
                            ctx_regime, verify_width,
                            any_stochastic=any_stochastic,
                            has_q_logits=has_q_logits,
                            engram_active=engram_active,
                            variant_filtered=variant_filtered,
                            banned_cap=banned_cap,
                            use_direct_slab=use_direct_slab,
                            use_greedy_banned_bitmask=use_greedy_banned_bitmask,
                            use_fused_logits_banned_bitmask=use_fused_logits_banned_bitmask,
                            use_local_topk_fast_path=use_local_topk_fast_path,
                            topk_fast_k=topk_fast_k,
                            use_async_rec272=use_async_rec272,
                            ragged=variant_ragged,
                        )
                    v_key = (ExecMode.SPEC_VERIFY, bucket_rows, variant)
                    has_existing_graph = v_key in runner._graphs
                    # Pruned-CG lookup promotion: route large-B short-context (regime=0) or
                    # rare cancellation/drain widths cleanly onto the tightest precaptured
                    # (cand_reg >= ctx_regime, cand_vw >= verify_width) graph with 0 fallbacks.
                    if (
                        not has_existing_graph
                        and not use_adaptive_verify
                        and not precapturing
                        and not runner.has_graph(ExecMode.SPEC_VERIFY, bucket_rows, variant)
                    ):
                        promoted = False
                        for cand_reg in range(ctx_regime, 3):
                            for cand_vw in range(verify_width, ops.MAX_VERIFY_WIDTH + 1):
                                for cand_ragged in (False, True):
                                    cand_var = _make_verify_variant(
                                        cand_reg, cand_vw,
                                        any_stochastic=any_stochastic,
                                        has_q_logits=has_q_logits,
                                        engram_active=engram_active,
                                        variant_filtered=variant_filtered,
                                        banned_cap=banned_cap,
                                        use_direct_slab=use_direct_slab,
                                        use_greedy_banned_bitmask=use_greedy_banned_bitmask,
                                        use_fused_logits_banned_bitmask=use_fused_logits_banned_bitmask,
                                        use_local_topk_fast_path=use_local_topk_fast_path,
                                        topk_fast_k=topk_fast_k,
                                        use_async_rec272=use_async_rec272,
                                        ragged=cand_ragged,
                                    )
                                    if runner.has_graph(
                                        ExecMode.SPEC_VERIFY, bucket_rows, cand_var
                                    ):
                                        ctx_regime = cand_reg
                                        verify_width = cand_vw
                                        variant = cand_var
                                        variant_ragged = cand_ragged
                                        v_key = (ExecMode.SPEC_VERIFY, bucket_rows, variant)
                                        has_existing_graph = True
                                        promoted = True
                                        break
                                if promoted:
                                    break
                            if promoted:
                                break
                    buf_ragged_verify = bool(use_adaptive_verify or variant_ragged)
                    if not runner.resident:
                        raise RuntimeError("decode buffers are offloaded")
                    existing_verify_buf = runner._static_buffers.get(v_key)
                    ragged_buf_ok = (
                        (not buf_ragged_verify)
                        or (existing_verify_buf is None and not has_existing_graph)
                        or (
                            existing_verify_buf is not None
                            and bool(getattr(existing_verify_buf, "ragged_verify", False))
                        )
                    )
                    plan_buf_ok = (
                        (not (use_adaptive_verify or want_conf_mass))
                        or (existing_verify_buf is None and not has_existing_graph)
                        or (
                            existing_verify_buf is not None
                            and bool(getattr(existing_verify_buf, "has_adaptive_plan", False))
                        )
                    )
                fallback_reason = (
                    "verify_missing_adaptive_plan"
                    if not plan_buf_ok
                    else "verify_graph_unavailable"
                )
                verify_ready = True
                if (
                    ragged_buf_ok
                    and plan_buf_ok
                    and has_existing_graph
                    and not precapturing
                ):
                    verify_ready = runner.ensure_graph_ready(
                        ExecMode.SPEC_VERIFY,
                        bucket_rows,
                        variant,
                        protected_keys=runner.active_paired_keys(ExecMode.SPEC_VERIFY),
                    )
                    if not verify_ready:
                        fallback_reason = "verify_graph_reload_oom"
                if (
                    verify_ready
                    and ragged_buf_ok
                    and plan_buf_ok
                    and (
                        has_existing_graph
                        or (
                            precapturing
                            and not runner.is_failed(
                                ExecMode.SPEC_VERIFY, bucket_rows, variant
                            )
                        )
                    )
                ):
                    if not b1_greedy_cache_hit:
                        if existing_verify_buf is not None:
                            bufs = existing_verify_buf
                        else:
                            bufs = runner.get_or_create_buffers(
                                ExecMode.SPEC_VERIFY,
                                bucket_rows,
                                variant,
                                lambda: StaticGraphStepBuffers(
                                    mode="verify",
                                    bucket_reqs=bucket_rows,
                                    cfg=self.cfg,
                                    workspace=self.workspace,
                                    ctx_regime=ctx_regime,
                                    stochastic=any_stochastic,
                                    local_vocab_width=0 if use_direct_slab else local_vocab_w,
                                    enable_engram=engram_active,
                                    engram_n_hash_cols=(
                                        int(engram_ctrl.n_hash_cols)
                                        if engram_active and engram_ctrl is not None
                                        else 0
                                    ),
                                    engram_head_dim=(
                                        int(engram_ctrl.head_dim)
                                        if engram_active and engram_ctrl is not None
                                        else 0
                                    ),
                                    verify_width=verify_width,
                                    ragged_verify=buf_ragged_verify,
                                ),
                            )
                        if require_gpu_draft_cg and not bufs._use_gpu_gather:
                            raise _VerifyRequiresDraftSyncError(
                                "draft_sync_cg_graph", "Verify graph lacks GPU gather"
                            )
                        aux_bufs = None
                        need_aux_bufs = bool(
                            unified_stoch_filt
                            or (not any_stochastic and self._can_use_fused_greedy_argmax())
                            or (
                                (
                                    any_filtered
                                    or (any_banned and not use_greedy_banned_bitmask)
                                )
                                and slot_states is not None
                            )
                        )
                        if need_aux_bufs:
                            v_beg_loc, local_w_loc = self._local_vocab_range()
                            aux_key = (bucket_rows, banned_cap)
                            aux_bufs = self._filter_aux_bufs.get(aux_key)
                            if aux_bufs is None:
                                aux_bufs = self._make_filter_aux(
                                    bufs.req_cap,
                                    banned_cap,
                                    self.device,
                                    vocab_begin=v_beg_loc,
                                    local_width=local_w_loc,
                                    vocab_size=self.cfg.vocab_size,
                                    row_cap=bucket_rows * ops.MAX_VERIFY_WIDTH,
                                    mask_ring=self.mask_ring,
                                )
                                self._filter_aux_bufs[aux_key] = aux_bufs
                            constraints = aux_bufs.constraints
                            assert constraints is not None
                        if (
                            b1_cache_key is not None
                            and b1_bt0 is not None
                            and has_existing_graph
                            and not use_adaptive_verify
                            and not want_conf_mass
                            and not buf_ragged_verify
                            and not use_local_topk_fast_path
                            and (not has_q_logits or (all_from_slab and q_slab is getattr(self.workspace, "_draft_q_logits_slab", None)))
                            and (
                                (not any_banned)
                                or (
                                    uniform_banned
                                    and canon_banned is b1_bt0
                                    and (use_greedy_banned_bitmask or unified_stoch_filt)
                                )
                            )
                            and aux_bufs is not None
                        ):
                            self._b1_verify_cache = (
                                (
                                    id(runner),
                                    id(self.mask_ring),
                                    req_ctx_regime,
                                    req_verify_width,
                                    engram_active,
                                    use_async_rec272,
                                    native_banned_avail,
                                    constrained,
                                    any_filtered_cand,
                                    temperatures[0] > 0.0,
                                    ops.effective_temperature(temperatures[0], dtemps[0]) == 0.0,
                                    q_logits_slab is not None,
                                    b1_g0 == -1,
                                    bool(b1_dyn0),
                                ),
                                b1_bt0,
                                (
                                    any_filtered,
                                    any_stochastic,
                                    any_banned,
                                    use_greedy_banned_bitmask,
                                    use_fused_logits_banned_bitmask,
                                    banned_cap,
                                    unified_stoch_filt,
                                    has_q_logits,
                                    use_direct_slab,
                                    use_slab_gather,
                                    variant_filtered,
                                    local_vocab_w,
                                ),
                                variant,
                                v_key,
                                bufs,
                                aux_bufs,
                                (bucket_rows, banned_cap),
                                ctx_regime,
                                verify_width,
                            )
                    elif require_gpu_draft_cg and not bufs._use_gpu_gather:
                        raise _VerifyRequiresDraftSyncError(
                            "draft_sync_cg_graph", "Verify graph lacks GPU gather"
                        )

                    publication = None
                    if aux_bufs is not None:
                        states = slot_states or []
                        seq = 0
                        if not active:
                            # Clear previous plan bindings without touching a
                            # pending host publication for unrelated slots.
                            if constraints.device_rows:
                                constraints.prepare_device_verify([])
                            if constraints._active or constraints._expected_seq:
                                constraints.set_active(False)
                            direct = False
                        else:
                            direct = constraints.prepare_device_verify(
                                states, steps=max_qlen
                            ) and not needs_tail
                            if direct and self.followerless_shared_grammar:
                                direct = all(
                                    i in constraints.device_rows
                                    or not st.is_constraint_active()
                                    for i, st in enumerate(states)
                                )
                        if (
                            active and not direct
                            and self.mask_ring is not None
                            # If a mixed Draft was compacted to a singleton,
                            # rebuild its dense masks after the producer retires.
                            and not (
                                bucket_rows == 1
                                and getattr(
                                    self.mask_ring, "truncate_host_drafts", False
                                )
                            )
                            and (
                                input_source_flags is not None
                                or self._has_shared_verify_arena()
                            )
                        ):
                            sources = input_source_flags
                            if sources is None:
                                sources = [INPUT_SRC_TOKENS] * len(states)
                            seq = self.mask_ring.stage(
                                states, member_tokens, constraints.device_rows,
                                input_source_flags=sources,
                                member_positions=member_positions,
                                vocab_begin=v_beg_loc, local_w=local_w_loc,
                                trace=trace,
                            )
                            if seq:
                                publication = self.mask_ring.publication
                        if active and not seq and not direct:
                            if require_gpu_draft_cg:
                                constraints.retire_device_verify()
                                raise _VerifyRequiresDraftSyncError(
                                    "draft_sync_mask",
                                    "no matching mask for pending Draft",
                                )
                            constraints.retire_device_verify()
                            constraints.prepare_device_verify([])
                            if trace is not None:
                                mask_start = time.perf_counter_ns()
                                trace.metrics["mask_fallback_members"] = len(states)
                            if self._has_shared_verify_arena():
                                v_beg_s, local_w_s = self._local_vocab_range()
                                sync_seq, s_masks, s_active, s_forced = (
                                    self.mask_ring.sync_fill_shared(
                                        states, member_tokens, v_beg_s, local_w_s
                                    )
                                )
                                constraints.fill_masks_from_arrays(
                                    s_masks, s_active, s_forced
                                )
                                if self.mask_ring.is_shared_follower:
                                    self.mask_ring.acknowledge_retired(sync_seq)
                            else:
                                constraints.fill_masks(states, member_tokens)
                            if trace is not None:
                                trace.add_elapsed("mask_sync_fill_us", mask_start)

                    if trace is not None:
                        pack_start = time.perf_counter_ns()
                    packed = bufs.populate_verify(
                        member_slots=member_slots,
                        member_positions=member_positions,
                        member_tokens=member_tokens,
                        temperatures=temperatures,
                        draft_temperatures=dtemps,
                        page_tables=page_tables,
                        q_logits_by_slot=(
                            None if (use_direct_slab or use_slab_gather) else q_logits_by_slot
                        ),
                        gather_q_from_slab=use_slab_gather,
                        input_source_flags=input_source_flags,
                        adaptive_verify=use_adaptive_verify,
                        adaptive_row_budget=eff_adaptive_budget,
                        adaptive_min_survival=eff_adaptive_min_surv,
                        compute_conf_mass=want_conf_mass,
                    )
                    if trace is not None:
                        trace.add_elapsed("pack_metadata_us", pack_start)
                    if packed:
                        if use_slab_gather and q_slab is not None and bufs.q_logits is not None:
                            q_dst = (
                                bufs.q_logits_3d
                                if bufs.q_logits_3d is not None
                                else bufs.q_logits
                            )
                            torch.ops.keel_deepseek_v41.gather_q_logits_from_slab(
                                bufs.req_slot_ids,
                                bufs.device_requests,
                                q_slab,
                                q_dst,
                            )
                        if aux_bufs is not None:
                            if trace is not None:
                                sampling_start = time.perf_counter_ns()
                            skip_sampling_prep = False
                            skip_sparse = bool(
                                uniform_banned
                                and use_fused_logits_banned_bitmask
                                and has_existing_graph
                                and (bucket_rows, variant) in self._fused_banned_applied_variants
                            )
                            if (
                                not active
                                and not seq
                                and not constraints.device_rows
                                and not constraints._active
                                and not constraints._expected_seq
                            ):
                                fk = aux_bufs._filter_key
                                if (
                                    not any_filtered
                                    and not unified_stoch_filt
                                    and (
                                        not any_banned
                                        or (
                                            use_greedy_banned_bitmask
                                            and aux_bufs._banned is None
                                        )
                                    )
                                ):
                                    if not any_banned and fk == ():
                                        constraints.has_guard = False
                                        aux_bufs.has_sparse_bans = False
                                        skip_sampling_prep = True
                                    elif (
                                        num_reqs == 1
                                        and isinstance(fk, tuple)
                                        and len(fk) == 3
                                        and len(fk[0]) == 1
                                        and not fk[2]
                                        and slot_states is not None
                                    ):
                                        st0 = slot_states[0]
                                        bt0 = st0.banned_tokens
                                        if not bt0 or len(bt0) > 4:
                                            dyn0 = b1_dyn0 if b1_g0 is not None else st0.dynamic_banned_tokens()
                                            if len(dyn0) <= 4 and fk[0][0] == dyn0:
                                                if b1_g0 is not None:
                                                    g0 = b1_g0
                                                else:
                                                    eff_g = getattr(st0, "effective_verify_guard_token", None)
                                                    g0 = eff_g() if eff_g else st0.constraint_trigger_guard_token()
                                                if fk[1] == [g0] and g0 < 0:
                                                    constraints.has_guard = False
                                                    aux_bufs.has_sparse_bans = bool(bt0)
                                                    skip_sampling_prep = True
                                elif (
                                    unified_stoch_filt
                                    and num_reqs == 1
                                    and slot_states is not None
                                    and isinstance(fk, tuple)
                                    and len(fk) == 3
                                    and len(fk[0]) == 1
                                    and len(fk[2]) == 1
                                    and (
                                        aux_bufs._banned is None
                                        or (
                                            aux_bufs._banned._uniform_ref == ()
                                            and aux_bufs._banned._uniform_len == 0
                                        )
                                    )
                                ):
                                    st0 = slot_states[0]
                                    bt0 = st0.banned_tokens
                                    if not bt0 or (len(bt0) > 4 and skip_sparse):
                                        dyn0 = b1_dyn0 if b1_g0 is not None else st0.dynamic_banned_tokens()
                                        if len(dyn0) <= 4 and fk[0][0] == dyn0:
                                            sp0 = st0.sampling
                                            mp0 = float(st0.min_p)
                                            f0 = (
                                                sp0.top_k,
                                                sp0.top_p,
                                                0.0 if 0 < mp0 < 1e-38 else mp0,
                                            )
                                            if b1_g0 is not None:
                                                g0 = b1_g0
                                            else:
                                                eff_g = getattr(st0, "effective_verify_guard_token", None)
                                                g0 = eff_g() if eff_g else st0.constraint_trigger_guard_token()
                                            if (
                                                fk[1] == [g0]
                                                and fk[2][0] == f0
                                                and (
                                                    g0 < 0
                                                    or (
                                                        getattr(
                                                            torch.ops.keel_deepseek_v41,
                                                            "pack_verify_sampling_controls_pinned",
                                                            None,
                                                        )
                                                        is not None
                                                        and constraints.trigger_fired_dev.is_cuda
                                                    )
                                                )
                                            ):
                                                constraints.has_guard = g0 >= 0
                                                aux_bufs.has_sparse_bans = bool(bt0)
                                                skip_sampling_prep = True
                            if not skip_sampling_prep:
                                constraints = aux_bufs.prepare_constraints(
                                    slot_states or [],
                                    verify=True,
                                    skip_sparse_bans=skip_sparse,
                                    filtered_verify=any_filtered or unified_stoch_filt,
                                    include_filters=any_filtered or unified_stoch_filt,
                                )
                                if seq:
                                    constraints.prepare_stage(seq, num_rows)
                            if trace is not None:
                                trace.add_elapsed("sampling_prepare_us", sampling_start)

                        if trace is not None:
                            engram_start = time.perf_counter_ns()
                        static_engram_pair: tuple[Any, ...] | None = None
                        if use_async_rec272 and engram_ctrl is not None:
                            assert bufs.engram_rows is not None
                            assert bufs.engram_mask is not None
                            if dummy_engram or zero_async_rec272:
                                engram_ctrl.reset_async_record272_for_capture()
                                if hasattr(engram_ctrl, "sync_pending_static_h2d_on_current_stream"):
                                    engram_ctrl.sync_pending_static_h2d_on_current_stream()
                                bufs.engram_rows.zero_()
                                bufs.engram_mask.zero_()
                            else:
                                assert record272_async_spec is not None
                                self._prepare_rec272_async(
                                    engram_ctrl=engram_ctrl,
                                    bufs=bufs,
                                    record272_async_spec=record272_async_spec,
                                    member_positions=member_positions,
                                    member_tokens=member_tokens,
                                    # Retired proposals are materialized by the engine.
                                    input_source_flags=(
                                        input_source_flags
                                        if require_gpu_draft_cg else None
                                    ),
                                    num_reqs=num_reqs,
                                    num_rows=num_rows,
                                    max_qlen=max_qlen,
                                    member_slots=member_slots,
                                )
                            if bufs.adaptive_engram_row_map is not None:
                                static_engram_pair = (
                                    bufs.engram_rows,
                                    bufs.engram_mask,
                                    bufs.adaptive_engram_row_map,
                                    bufs.gather_flags,
                                )
                            else:
                                static_engram_pair = (bufs.engram_rows, bufs.engram_mask)
                        elif dummy_engram and engram_active:
                            assert bufs.engram_rows is not None
                            assert bufs.engram_mask is not None
                            bufs.engram_rows.zero_()
                            bufs.engram_mask.zero_()
                            static_engram_pair = (bufs.engram_rows, bufs.engram_mask)
                        elif (
                            engram_active
                            and engram_ctrl is not None
                            and engram_ref is not None
                            and engram_staging is not None
                            and bufs.engram_rows is not None
                            and bufs.engram_mask is not None
                        ):
                            engram_ctrl.copy_into_static_buffers(
                                engram_ref,
                                engram_staging,
                                bufs.engram_rows,
                                bufs.engram_mask,
                                num_reqs=min(num_rows, bufs.row_cap)
                                if use_adaptive_verify
                                else num_rows,
                                row_indices=engram_row_indices,
                            )
                            static_engram_pair = (bufs.engram_rows, bufs.engram_mask)

                        if trace is not None:
                            trace.add_elapsed("engram_prepare_us", engram_start)

                        greedy_banned_bm: torch.Tensor | None = None
                        if use_greedy_banned_bitmask:
                            greedy_banned_bm = self._get_static_greedy_banned_bitmask(
                                canon_banned, runner=runner
                            )

                        fused_logits_banned_bm: torch.Tensor | None = None
                        if use_fused_logits_banned_bitmask or use_local_topk_fast_path:
                            # A mixed batch has no common deny mask. Its row-specific
                            # IDs live in the same buffers as the captured batch.
                            fused_logits_banned_bm = self._get_static_greedy_banned_bitmask(
                                canon_banned if uniform_banned else (), runner=runner
                            )

                        if not has_existing_graph:
                            use_fused_greedy = (
                                (not any_stochastic)
                                and (not any_filtered)
                                and ((not any_banned) or use_greedy_banned_bitmask)
                                and self._can_use_fused_greedy_argmax()
                            )
                            draft_model = getattr(self.model, "draft", None)
                            capture_aux = (
                                draft_model is not None and self.cfg.num_draft_layers > 0
                            )
                            effective_hx = (
                                self.hx_handle
                                if self.tp_size > 1
                                else (self.hx_handle if self.hx_handle > 0 else -1)
                            )
                            c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
                            c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
                            c2_commit_lids = (
                                [
                                    lid
                                    for lid in self.cfg.c2_kv_source_layer_ids
                                    if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map
                                ]
                                if (c2_ckpt_lat_map is not None and c2_pend_lat_map is not None)
                                else []
                            )
                            snap = self.workspace.snapshot_slots_for_capture(member_slots)

                            def _restore_verify_state() -> None:
                                self.workspace.restore_slots_from_capture(snap)

                            def _verify_graph_body() -> None:
                                bufs.gather_workspace_state(gather_q_stats=any_stochastic)
                                if aux_bufs is not None:
                                    assert bufs.draft_mat is not None
                                    constraints.start_verify_rollout(
                                        self._rollout_stream,
                                        bufs.query_spans[:bucket_rows],
                                        bufs.draft_mat[:bucket_rows],
                                        effective_hx,
                                        self.tp_size,
                                        live_rows=bufs.device_rows,
                                    )

                                trunk_kw: dict[str, Any] = {
                                    "engram_ref": None,
                                    "engram_staging": None,
                                    "member_media_spans": None,
                                    "capture_dspark_aux": capture_aux,
                                }
                                if static_engram_pair is not None:
                                    trunk_kw["static_engram_inputs"] = static_engram_pair
                                use_fused_norm_head = (
                                    self._trunk_supports_apply_final_norm
                                    and (
                                        (
                                            use_fused_greedy
                                            and hasattr(
                                                self.model,
                                                "compute_sharded_greedy_argmax_from_hidden",
                                            )
                                        )
                                        or (
                                            not use_fused_greedy
                                            and hasattr(
                                                self.model,
                                                "compute_sharded_logits_from_hidden",
                                            )
                                        )
                                    )
                                )
                                if use_fused_norm_head:
                                    trunk_kw["apply_final_norm"] = False

                                def _run_trunk() -> tuple[torch.Tensor, torch.Tensor | None]:
                                    return self.model.forward_trunk(
                                        bufs.input_ids,
                                        bufs.positions,
                                        bufs.step_meta,
                                        **trunk_kw,
                                    )

                                if vllm_config is not None:
                                    from vllm.forward_context import set_forward_context

                                    with set_forward_context(
                                        attn_metadata=bufs.indexer_attn_meta,
                                        vllm_config=vllm_config,
                                    ):
                                        hidden_g, main_h_g = _run_trunk()
                                else:
                                    hidden_g, main_h_g = _run_trunk()

                                # Overlap combine_target_aux + seed_context_kv_planar
                                # on aux_streams[1] with LM Head + Verify sampling + C2 commit.
                                seeded_g = False
                                draft_seed_overlapped = False
                                main_s = torch.cuda.current_stream(self.device)
                                aux_s_list = getattr(self.model, "aux_streams", None)
                                if (
                                    draft_model is not None
                                    and main_h_g is not None
                                    and aux_s_list is not None
                                    and len(aux_s_list) >= 2
                                    and self._ev_trunk_done is not None
                                    and self._ev_draft_seed_done is not None
                                ):
                                    seed_s = aux_s_list[1]
                                    self._ev_trunk_done.record(main_s)
                                    seed_s.wait_event(self._ev_trunk_done)
                                    with torch.cuda.stream(seed_s):
                                        _record_aux_stream(main_h_g, seed_s)
                                        bufs.positions.record_stream(seed_s)
                                        bufs.req_slot_ids.record_stream(seed_s)
                                        bufs.row_requests.record_stream(seed_s)
                                        main_x_g = draft_model.combine_target_aux(main_h_g)
                                        draft_model.seed_context_kv_planar(
                                            main_x_g,
                                            bufs.positions,
                                            bufs.req_slot_ids,
                                            bufs.row_requests,
                                        )
                                        self._ev_draft_seed_done.record(seed_s)
                                    seeded_g = True
                                    draft_seed_overlapped = True

                                assert bufs.draft_mat is not None and bufs.verify_out is not None
                                acc_out_g = bufs.verify_out[0]
                                next_out_g = bufs.verify_out[1]
                                qspans_b = bufs.query_spans[:bucket_rows]
                                draft_mat_b = bufs.draft_mat[:bucket_rows]
                                acc_out_b = acc_out_g[:bucket_rows]
                                next_out_b = next_out_g[:bucket_rows]
                                rng_ctr_b = bufs.rng_counter[:bucket_rows]

                                if aux_bufs is not None:
                                    constraints.stage_verify(
                                        effective_hx,
                                        self.tp_size,
                                        bufs.device_rows,
                                        self._rollout_stream,
                                    )
                                    if bucket_rows > 1 and hasattr(
                                        constraints.mask_ring, "truncate_host_drafts"
                                    ):
                                        qspans_b = _sampling_spans(
                                            qspans_b, constraints.forced_tokens_dev
                                        )
                                if use_fused_greedy:
                                    l_vals, l_ids = sampling_head(
                                        self.model,
                                        hidden_g,
                                        pre_norm=use_fused_norm_head,
                                        greedy=True,
                                        vocab_begin=self.rank
                                        * self.model.lm_head.weight.shape[0],
                                        constraints=constraints
                                        if aux_bufs is not None
                                        else None,
                                        row_requests=bufs.row_requests,
                                        banned_bitmask=greedy_banned_bm,
                                    )
                                    verify_greedy_from_argmax(
                                        hx_handle=effective_hx,
                                        tp=self.tp_size,
                                        local_vals=l_vals,
                                        local_ids=l_ids,
                                        query_spans=qspans_b,
                                        draft_tokens=draft_mat_b,
                                        device_req_count=bufs.device_requests,
                                        rng_counter=rng_ctr_b,
                                        accepted_counts_out=acc_out_b,
                                        next_tokens_out=next_out_b,
                                    )
                                elif use_local_topk_fast_path:
                                    v_beg_tk = self.rank * int(self.model.lm_head.weight.shape[0])
                                    w_tk = self.model._native_bf16_lm_head_weight(hidden_g)
                                    assert w_tk is not None
                                    # Fetch k+1 per shard so slot k acts as the upper bound on any
                                    # discarded score; any shard >= global cutoff triggers exact
                                    # full-logits fallback for that request.
                                    fetch_k = topk_fast_k + 1
                                    if use_fused_norm_head:
                                        norm_w_tk = self.model.norm.weight
                                        norm_eps_tk = float(self.model.norm.variance_epsilon)
                                        tk_vals, tk_ids, _, _ = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_topk_lse(
                                            hidden_g,
                                            norm_w_tk,
                                            norm_eps_tk,
                                            w_tk,
                                            fetch_k,
                                            v_beg_tk,
                                            None,
                                            None,
                                            None,
                                            None,
                                            0,
                                            0,
                                            fused_logits_banned_bm,
                                        )
                                    else:
                                        tk_vals, tk_ids, _, _ = torch.ops.keel_deepseek_v41.lm_head_local_topk_lse(
                                            hidden_g,
                                            w_tk,
                                            fetch_k,
                                            v_beg_tk,
                                            None,
                                            None,
                                            None,
                                            None,
                                            fused_logits_banned_bm,
                                        )
                                    topk_fb_flags = torch.zeros(
                                        (bucket_rows + 1,), dtype=torch.int32, device=hidden_g.device
                                    )
                                    torch.ops.keel_deepseek_v41.verify_accept_from_local_topk(
                                        effective_hx,
                                        self.tp_size,
                                        tk_vals,
                                        tk_ids,
                                        qspans_b,
                                        draft_mat_b,
                                        bufs.device_requests,
                                        bufs.temperatures[:bucket_rows],
                                        aux_bufs.top_k_dev[:bucket_rows] if aux_bufs is not None else None,
                                        aux_bufs.top_p_dev[:bucket_rows] if aux_bufs is not None else None,
                                        aux_bufs.min_p_dev[:bucket_rows] if aux_bufs is not None else None,
                                        bufs.rng_seed[:bucket_rows],
                                        rng_ctr_b,
                                        acc_out_b,
                                        next_out_b,
                                        topk_fb_flags,
                                    )
                                    fb_any = topk_fb_flags[bucket_rows : bucket_rows + 1]
                                    if use_fused_norm_head and len(hidden_g) <= 2048:
                                        fb_logits_g = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
                                            hidden_g,
                                            self.model.norm.weight,
                                            float(self.model.norm.variance_epsilon),
                                            w_tk,
                                            None,
                                            0,
                                            0,
                                            None,
                                            fb_any,
                                            None,
                                            None,
                                            None,
                                            True,
                                            self.cfg.vocab_size,
                                            fused_logits_banned_bm,
                                            v_beg_tk,
                                        )
                                    else:
                                        fb_in_g = (
                                            self.model.norm(hidden_g)
                                            if use_fused_norm_head
                                            else hidden_g
                                        )
                                        fb_logits_g = torch.ops.keel_deepseek_v41.lm_head_forward(
                                            fb_in_g,
                                            w_tk,
                                            None,
                                            0,
                                            0,
                                            None,
                                            fb_any,
                                            None,
                                            None,
                                            None,
                                            True,
                                            self.cfg.vocab_size,
                                            fused_logits_banned_bm,
                                            v_beg_tk,
                                        )
                                    torch.ops.keel_deepseek_v41.verify_accept_filtered_step(
                                        effective_hx,
                                        self.tp_size,
                                        fb_logits_g,
                                        qspans_b,
                                        draft_mat_b,
                                        bufs.device_requests,
                                        bufs.temperatures[:bucket_rows],
                                        bufs.draft_temperatures[:bucket_rows],
                                        aux_bufs.top_k_dev[:bucket_rows] if aux_bufs is not None else None,
                                        aux_bufs.top_p_dev[:bucket_rows] if aux_bufs is not None else None,
                                        aux_bufs.min_p_dev[:bucket_rows] if aux_bufs is not None else None,
                                        bufs.rng_seed[:bucket_rows],
                                        rng_ctr_b,
                                        bufs.q_stats[:bucket_rows] if bufs.q_stats is not None else None,
                                        None,
                                        acc_out_b,
                                        next_out_b,
                                        None,
                                        True,
                                        None,
                                        True,
                                        True,
                                        None,
                                        None,
                                        None,
                                        None,
                                        0,
                                        None,
                                        None,
                                        None,
                                        None,
                                        None,
                                        topk_fb_flags,
                                    )
                                else:
                                    fused_banned_applied = False
                                    if (
                                        use_fused_logits_banned_bitmask
                                        and fused_logits_banned_bm is not None
                                    ):
                                        w_lm = self.model._native_bf16_lm_head_weight(hidden_g)
                                        if w_lm is not None:
                                            v_beg_lm = self.rank * int(w_lm.shape[0])
                                            c_args = (
                                                constraints.head_args(bufs.row_requests, greedy=False)
                                                if aux_bufs is not None
                                                else {}
                                            )
                                            if use_fused_norm_head and len(hidden_g) <= 2048:
                                                target_logits_g = torch.ops.keel_deepseek_v41.rmsnorm_lm_head(
                                                    hidden_g,
                                                    self.model.norm.weight,
                                                    float(self.model.norm.variance_epsilon),
                                                    w_lm,
                                                    None,
                                                    0,
                                                    0,
                                                    c_args.get("forced_tokens"),
                                                    c_args.get("any_unforced_row_dev"),
                                                    c_args.get("grammar_active"),
                                                    c_args.get("dynamic_banned_tokens"),
                                                    c_args.get("row_requests"),
                                                    bool(c_args.get("bitmask_per_row", True)),
                                                    int(c_args.get("total_vocab", 0) or self.cfg.vocab_size),
                                                    fused_logits_banned_bm,
                                                    v_beg_lm,
                                                )
                                                fused_banned_applied = True
                                            elif not use_fused_norm_head:
                                                target_logits_g = torch.ops.keel_deepseek_v41.lm_head_forward(
                                                    hidden_g,
                                                    w_lm,
                                                    None,
                                                    0,
                                                    0,
                                                    c_args.get("forced_tokens"),
                                                    c_args.get("any_unforced_row_dev"),
                                                    c_args.get("grammar_active"),
                                                    c_args.get("dynamic_banned_tokens"),
                                                    c_args.get("row_requests"),
                                                    bool(c_args.get("bitmask_per_row", True)),
                                                    int(c_args.get("total_vocab", 0) or self.cfg.vocab_size),
                                                    fused_logits_banned_bm,
                                                    v_beg_lm,
                                                )
                                                fused_banned_applied = True
                                    if fused_banned_applied:
                                        self._fused_banned_applied_variants.add((bucket_rows, variant))
                                    else:
                                        self._fused_banned_applied_variants.discard((bucket_rows, variant))
                                    if not fused_banned_applied:
                                        target_logits_g = sampling_head(
                                            self.model,
                                            hidden_g,
                                            pre_norm=use_fused_norm_head,
                                            greedy=False,
                                            vocab_begin=0,
                                            constraints=constraints
                                            if aux_bufs is not None
                                            else None,
                                            row_requests=bufs.row_requests,
                                        )

                                    # Unified graphs must capture the sparse pass even
                                    # when the capture batch uses a shared head mask.
                                    if (
                                        any_banned
                                        and not use_greedy_banned_bitmask
                                        and (unified_stoch_filt or not fused_banned_applied)
                                        and aux_bufs is not None
                                        and aux_bufs.banned_dev is not None
                                    ):
                                        w_sh = int(target_logits_g.shape[-1])
                                        apply_logits_mask_penalties_sharded(
                                            target_logits_g,
                                            vocab_begin=self.rank * w_sh,
                                            device_row_count=bufs.device_rows,
                                            row_requests=bufs.row_requests,
                                            banned_tokens=aux_bufs.banned_dev,
                                            banned_fill_value=float("-inf"),
                                            device_banned_count=aux_bufs.banned_active_count_dev,
                                        )

                                    q_logits_arg = (
                                        q_slab
                                        if use_direct_slab
                                        else (
                                            (
                                                bufs.q_logits_3d
                                                if bufs.q_logits_3d is not None
                                                else bufs.q_logits
                                            )
                                            if has_q_logits
                                            else None
                                        )
                                    )
                                    q_slot_ids_arg = (
                                        bufs.req_slot_ids[:bucket_rows]
                                        if use_direct_slab
                                        else None
                                    )
                                    if (any_filtered and aux_bufs is not None) or (
                                        any_stochastic and self._native_filt_avail
                                    ):
                                        pass_aux_filt = aux_bufs is not None and (
                                            any_filtered or unified_stoch_filt
                                        )
                                        verify_accept_filtered_step(
                                            **constraints.verify_args(),
                                            draft_includes_bonus=True,
                                            hx_handle=effective_hx,
                                            tp=self.tp_size,
                                            target_logits=target_logits_g,
                                            query_spans=qspans_b,
                                            draft_tokens=draft_mat_b,
                                            device_req_count=bufs.device_requests,
                                            temperatures=(
                                                bufs.temperatures[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            draft_temperatures=(
                                                bufs.draft_temperatures[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            top_k=(
                                                aux_bufs.top_k_dev[:bucket_rows]
                                                if pass_aux_filt
                                                else None
                                            ),
                                            top_p=(
                                                aux_bufs.top_p_dev[:bucket_rows]
                                                if pass_aux_filt
                                                else None
                                            ),
                                            min_p=(
                                                aux_bufs.min_p_dev[:bucket_rows]
                                                if pass_aux_filt
                                                else None
                                            ),
                                            rng_seed=(
                                                bufs.rng_seed[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            rng_counter=rng_ctr_b,
                                            q_stats=(
                                                bufs.q_stats[:bucket_rows]
                                                if (any_stochastic and bufs.q_stats is not None)
                                                else None
                                            ),
                                            q_logits=q_logits_arg,
                                            q_logits_slot_ids=q_slot_ids_arg,
                                            accepted_counts_out=acc_out_b,
                                            next_tokens_out=next_out_b,
                                        )
                                    else:
                                        ops.verify_accept_step(
                                            hx_handle=effective_hx,
                                            tp=self.tp_size,
                                            target_logits=target_logits_g,
                                            query_spans=qspans_b,
                                            draft_tokens=draft_mat_b,
                                            device_req_count=bufs.device_requests,
                                            temperatures=(
                                                bufs.temperatures[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            draft_temperatures=(
                                                bufs.draft_temperatures[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            rng_seed=(
                                                bufs.rng_seed[:bucket_rows]
                                                if any_stochastic
                                                else None
                                            ),
                                            rng_counter=rng_ctr_b,
                                            q_stats=(
                                                bufs.q_stats[:bucket_rows]
                                                if (any_stochastic and bufs.q_stats is not None)
                                                else None
                                            ),
                                            q_logits=q_logits_arg,
                                            accepted_counts_out=acc_out_b,
                                            next_tokens_out=next_out_b,
                                        )

                                for lid in c2_commit_lids:
                                    ops.commit_verify_c2_pending(
                                        accepted_counts=acc_out_g,
                                        next_tokens=next_out_g,
                                        query_spans=bufs.query_spans,
                                        req_slot_ids=bufs.req_slot_ids,
                                        c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                                        c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                                        c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                                        c2_dst_latent=self.workspace.c2_pending_latent[lid],
                                        c2_dst_gate=self.workspace.c2_pending_gate[lid],
                                        c2_dst_pos=self.workspace.c2_pending_pos[lid],
                                    )

                                if draft_seed_overlapped and self._ev_draft_seed_done is not None:
                                    main_s.wait_event(self._ev_draft_seed_done)
                                elif not seeded_g and draft_model is not None and main_h_g is not None:
                                    main_x_g = draft_model.combine_target_aux(main_h_g)
                                    draft_model.seed_context_kv_planar(
                                        main_x_g,
                                        bufs.positions,
                                        bufs.req_slot_ids,
                                        bufs.row_requests,
                                    )
                                    seeded_g = True

                                self.workspace.advance_swa_ranges_batch(
                                    bufs.req_slot_ids,
                                    bufs.committed_tokens,
                                    bufs.new_ends,
                                    groups=("early", "late", "draft")
                                    if seeded_g
                                    else ("early", "late"),
                                    device_req_count=bufs.device_requests,
                                    accepted_counts=acc_out_g,
                                    rng_counter_src=bufs.rng_counter,
                                    last_tokens_src=next_out_g,
                                )

                                if (
                                    aux_bufs is not None
                                    and constraints._plans is not None
                                    and constraints._plans.supports_verify_draft_overlap
                                ):
                                    constraints._plans.advance_verify(
                                        device_req_count=bufs.device_requests,
                                        req_slot_ids=bufs.req_slot_ids[:bucket_rows],
                                        drafts=draft_mat_b,
                                        accepted_counts=acc_out_b,
                                        next_tokens=next_out_b,
                                        out_slot_states=self.workspace.constraint_plan_state,
                                        out_slot_stacks=self.workspace.constraint_plan_stack,
                                        eos_token_id=self.constraint_eos_id,
                                    )

                            if use_async_rec272 and engram_ctrl is not None:
                                _prev_rec272_pend = bool(
                                    getattr(engram_ctrl, "_rec272_async_pending", False)
                                )
                                engram_ctrl._rec272_async_pending = True
                                try:
                                    graph_ok = runner.try_capture_bucket(
                                        ExecMode.SPEC_VERIFY,
                                        bucket_rows,
                                        _verify_graph_body,
                                        before_iter=_restore_verify_state,
                                        variant=variant,
                                    )
                                finally:
                                    engram_ctrl._rec272_async_pending = _prev_rec272_pend
                            else:
                                graph_ok = runner.try_capture_bucket(
                                    ExecMode.SPEC_VERIFY,
                                    bucket_rows,
                                    _verify_graph_body,
                                    before_iter=_restore_verify_state,
                                    variant=variant,
                                )
                        else:
                            graph_ok = True

                        fallback_reason = "verify_capture_failed"
                        if graph_ok:
                            if getattr(runner, "_precapturing", False) and (
                                os.environ.get("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "1")
                                .strip()
                                .lower()
                                not in ("0", "false", "no", "off")
                            ):
                                if use_async_rec272 and engram_ctrl is not None:
                                    engram_ctrl.record272_reads_submitted()
                                _restore_verify_state()
                                if publication is not None:
                                    self.mask_ring.retire_unsubmitted(
                                        torch.cuda.current_stream(self.device)
                                    )
                                if aux_bufs is not None:
                                    constraints.retire_device_verify()
                                return SpecVerifyOutput(
                                    accepted_counts=[0] * num_reqs,
                                    next_tokens=[0] * num_reqs,
                                    emitted_tokens_per_req=[[0] for _ in range(num_reqs)],
                                    committed_positions=[p + 1 for p in member_positions],
                                    logprobs_per_req=None,
                                    gpu_last_sampled_updated=False,
                                )
                            try:
                                if trace is not None:
                                    trace.metrics.update(
                                        verify_dispatch="full_cg",
                                        actual_vw=verify_width,
                                    )
                                runner.replay(ExecMode.SPEC_VERIFY, bucket_rows, variant=variant)
                            finally:
                                if publication is not None:
                                    self.mask_ring.fence_staged_rows(
                                        torch.cuda.current_stream(self.device)
                                    )
                                if aux_bufs is not None:
                                    constraints.retire_device_verify()
                                if use_async_rec272 and engram_ctrl is not None:
                                    engram_ctrl.record272_reads_submitted()
                            trigger_fired = None
                            if aux_bufs is not None and constraints.has_guard:
                                tf_idx = aux_bufs._trigger_fired_idx & 1
                                aux_bufs._trigger_fired_idx = tf_idx ^ 1
                                aux_bufs.trigger_fired_pin = aux_bufs._trigger_fired_pins[tf_idx]
                                trigger_fired = aux_bufs.trigger_fired_pin[:num_reqs]
                                trigger_fired.copy_(
                                    constraints.trigger_fired_dev[:num_reqs],
                                    non_blocking=True,
                                )
                            gpu_plan_updated = bool(
                                aux_bufs is not None
                                and direct
                                and self.constraint_eos_id >= 0
                                and constraints._plans is not None
                                and constraints._plans.supports_verify_draft_overlap
                            )
                            assert bufs.verify_out is not None
                            actual_spans_dev = (
                                bufs.query_spans[:num_reqs] if use_adaptive_verify else None
                            )
                            sel_k_dev = (
                                bufs.adaptive_selected_k[:num_reqs]
                                if (use_adaptive_verify and bufs.adaptive_selected_k is not None)
                                else None
                            )
                            include_telemetry = bool(
                                want_conf_mass
                                and bufs._adaptive_plan_supports_mass
                                and bufs._verify_out_slab is not None
                                and bool(getattr(bufs, "has_adaptive_plan", False))
                            )
                            if async_d2h:
                                if include_telemetry:
                                    pin_v, ev_v = bufs.enqueue_d2h_verify_with_telemetry(num_reqs)
                                else:
                                    pin_v, ev_v = bufs.enqueue_d2h_verify(num_reqs)
                                return SpecVerifyOutput(
                                    accepted_counts=[],
                                    next_tokens=[],
                                    emitted_tokens_per_req=[],
                                    committed_positions=[],
                                    gpu_last_sampled_updated=True,
                                    gpu_constraint_plan_updated=gpu_plan_updated,
                                    d2h_pin=pin_v,
                                    d2h_event=ev_v,
                                    trigger_fired=trigger_fired,
                                    mask_publication=publication,
                                    actual_query_spans_dev=actual_spans_dev,
                                    adaptive_verify_used=use_adaptive_verify,
                                    adaptive_selected_k_dev=sel_k_dev,
                                    d2h_pin_has_telemetry=include_telemetry,
                                    d2h_req_cap=bufs.req_cap if include_telemetry else 0,
                                )
                            conf_mass_words: tuple[int, int] | None = None
                            sel_k_cpu: list[int] | None = None
                            if include_telemetry:
                                slab_cpu = bufs._verify_out_slab.cpu().tolist()
                                rc = bufs.req_cap
                                accepted_cpu = slab_cpu[:num_reqs]
                                next_tok_cpu = slab_cpu[rc : rc + num_reqs]
                                if use_adaptive_verify:
                                    sel_k_cpu = slab_cpu[2 * rc : 2 * rc + num_reqs]
                                conf_mass_words = (
                                    int(slab_cpu[3 * rc]),
                                    int(slab_cpu[3 * rc + 1]),
                                )
                            else:
                                accepted_cpu, next_tok_cpu = self._d2h_verify_out(
                                    bufs.verify_out[:, :num_reqs]
                                )
                            if publication is not None:
                                publication.result()
                            emitted_per_req: list[list[int]] = []
                            committed_positions: list[int] = []
                            fast_lb = (
                                self.workspace.update_engram_lookback
                                if self._has_fast_engram_lb
                                else None
                            )
                            for b in range(num_reqs):
                                slot = member_slots[b]
                                pos0 = member_positions[b]
                                toks = member_tokens[b]
                                a = accepted_cpu[b]
                                y_a = next_tok_cpu[b]
                                committed_positions.append(
                                    pos0 if y_a < 0 else pos0 + 1 + a
                                )
                                if update_engram_lookback and y_a >= 0:
                                    if fast_lb is not None:
                                        fast_lb(slot, toks[: 1 + a])
                                    else:
                                        _update_workspace_engram_lookback(
                                            self.workspace, slot, toks[: 1 + a]
                                        )
                                emitted_per_req.append(toks[1 : 1 + a] + [y_a])
                            return SpecVerifyOutput(
                                accepted_counts=accepted_cpu,
                                next_tokens=next_tok_cpu,
                                emitted_tokens_per_req=emitted_per_req,
                                committed_positions=committed_positions,
                                trigger_fired=trigger_fired,
                                gpu_last_sampled_updated=True,
                                gpu_constraint_plan_updated=gpu_plan_updated,
                                actual_query_spans_dev=actual_spans_dev,
                                adaptive_verify_used=use_adaptive_verify,
                                adaptive_selected_k_dev=sel_k_dev,
                                adaptive_selected_k_cpu=sel_k_cpu,
                                confidence_mass_words=conf_mass_words,
                            )

                        if publication is not None:
                            stream = torch.cuda.current_stream(self.device)
                            if runner._capture_stream is not None:
                                stream.wait_stream(runner._capture_stream)
                            self.mask_ring.retire_unsubmitted(stream)
                        if aux_bufs is not None:
                            constraints.retire_device_verify()
                        if use_async_rec272 and engram_ctrl is not None:
                            # Fence any GPU readers launched during failed capture warmup before
                            # eager fallback overwrites Record272 pinned staging on CPU.
                            engram_ctrl.record272_reads_submitted()

                    else:
                        if aux_bufs is not None:
                            constraints.retire_device_verify()
                        if publication is not None:
                            self.mask_ring.retire_unsubmitted()
                        fallback_reason = bufs.verify_rejection or "verify_buffer_rejected"

        if require_gpu_draft_cg:
            raise _VerifyRequiresDraftSyncError(
                "draft_sync_cg_graph",
                "SPEC_VERIFY could not replay a precaptured GPU-gather CUDA Graph while paired "
                "SPEC_DRAFT is un-finalized"
            )
        if track_graph_fallback and runner is not None:
            runner.record_eager_fallback(ExecMode.SPEC_VERIFY, num_reqs, fallback_reason)

        if q_logits_by_slot is None and q_logits_slab is not None:
            q_logits_by_slot = {s: q_logits_slab[s] for s in member_slots}

        member_qlens = [len(t) for t in member_tokens]
        # Missing a captured trunk does not preclude sharded sampling. Keep
        # true Python processors on their request-specific path, including
        # the exact RNG and score semantics of mixed custom batches.
        eager_scores = []
        if (
            custom_req_indices
            and native_filt_avail
            and slot_states is not None
            and all(
                not needs_python_custom_sampling(
                    slot_states[b],
                    lookahead_tokens=member_qlens[b],
                    native_filtered=True,
                    native_banned=native_banned_avail,
                    member_tokens=member_tokens[b],
                )
                for b in custom_req_indices
            )
        ):
            eager_scores = [
                b for b in custom_req_indices
                if want_lp_flags[b] or slot_states[b].logprobs is not None
            ]
            custom_req_indices = []
        flat_tokens = [tok for seq in member_tokens for tok in seq]
        input_ids = torch.tensor(flat_tokens, dtype=torch.int32, device=self.device)

        readonly_kv = getattr(self.workspace, "_precapture_readonly_kv", False)
        positions, step_meta = self.meta_builder.build(
            mode="verify",
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=member_qlens,
            page_tables=page_tables,
            member_cached_tokens=[0x3FFF_FFFF] * len(member_slots) if readonly_kv else None,
        )

        # 1. Run trunk forward in causal mode="verify", capturing layers 37/38/39 main_hidden.
        capture_aux = (
            getattr(self.model, "draft", None) is not None
            and self.cfg.num_draft_layers > 0
        )
        forward_kwargs: dict[str, Any] = {
            "engram_ref": engram_ref,
            "engram_staging": engram_staging,
            "member_media_spans": None,
            "capture_dspark_aux": capture_aux,
        }
        if engram_row_indices is not None:
            forward_kwargs["engram_row_indices"] = engram_row_indices

        if record272_async_spec is not None:
            if not use_async_rec272:
                raise RuntimeError("Verify requires an attached Record272 lookup")
            import numpy as np

            _, lookback, first = record272_async_spec
            starts = np.cumsum([0, *member_qlens], dtype=np.uint32)
            pos = np.asarray(member_positions, dtype=np.int64)
            row_pos = np.repeat(pos - starts[:-1], member_qlens) + np.arange(len(flat_tokens))
            anchors = np.asarray(first, dtype=np.int32)
            ids = np.asarray(flat_tokens, dtype=np.int32)
            ids[starts[:-1]] = np.where(anchors >= 0, anchors, ids[starts[:-1]])
            rows = self.workspace.get_graph_engram_rows(
                len(self.cfg.engram_layer_ids),
                len(flat_tokens),
                engram_ctrl.n_hash_cols * engram_ctrl.head_dim,
            )
            mask = torch.empty(len(flat_tokens), dtype=torch.bool, device=self.device)
            engram_ctrl.lookup_from_record272_into_static(
                engram_ctrl._record272_lookup,
                starts,
                row_pos,
                lookback,
                ids,
                rows,
                mask,
                async_h2d=False,
            )
            forward_kwargs["static_engram_inputs"] = (rows, mask)

        use_eager_fused_norm = (
            self._trunk_supports_apply_final_norm
            and hasattr(self.model, "compute_sharded_logits_from_hidden")
        )
        if use_eager_fused_norm:
            forward_kwargs["apply_final_norm"] = False

        context = nullcontext()
        if vllm_config is not None:
            from vllm.forward_context import set_forward_context

            indexer_attn_meta = {
                f"layers.{src_lid}.attn.indexer.k_cache": meta
                for src_lid, meta in step_meta.indexer_metadata_by_source.items()
            }
            context = set_forward_context(
                attn_metadata=indexer_attn_meta, vllm_config=vllm_config
            )
        prepared = None
        begin = 0
        eager_argmax = False
        with context:
            hidden_out, main_hidden = self.model.forward_trunk(
                input_ids, positions, step_meta, **forward_kwargs
            )
            if (
                native_filt_avail
                and not custom_req_indices
                and not eager_scores
                and slot_states
                and (constrained or max_banned_len > 0)
                and supports_masked_head(self.model)
                and self.model._native_bf16_lm_head_weight(hidden_out) is not None
            ):
                begin, width = self._local_vocab_range()
                prepared = self._prepare_shared_verify_constraints(
                    slot_states, member_tokens, begin, width, num_reqs, len(flat_tokens)
                )
                if prepared is None:
                    prepared = self._get_preprocess_ws().prepare_constraints(
                        slot_states, member_tokens, begin, width, num_reqs, len(flat_tokens)
                    )
                eager_argmax = (
                    not prepared[1]
                    and not prepared[0].has_guard
                    and not any(t > 0.0 for t in temperatures)
                    and self._can_use_fused_greedy_argmax()
                    and can_fuse_masked_greedy(
                        slot_states, verify=True, tp_size=self.tp_size
                    )
                )
            head_output = sampling_head(
                self.model,
                hidden_out,
                pre_norm=use_eager_fused_norm,
                greedy=eager_argmax,
                vocab_begin=begin,
                constraints=prepared[0] if prepared else None,
                row_requests=step_meta.swa_metadata.row_requests,
            )
            if not eager_argmax:
                target_logits = head_output

        # 2. Gather per-request draft tokens [B, draft_width], q_stats [B, 5, 3], optional tight q_logits [B, q_steps, W].
        max_qlen_eager = max((len(t) for t in member_tokens), default=1)
        max_drafts = max((len(t) - 1 for t in member_tokens), default=0)
        draft_width = max(max_qlen_eager, max_drafts, 1)
        draft_rows_h = [
            list(toks[1:]) + [0] * (draft_width - (len(toks) - 1))
            for toks in member_tokens
        ]
        draft_mat = torch.tensor(draft_rows_h, dtype=torch.int32, device=self.device)

        ws_q_stats = getattr(self.workspace, "draft_q_stats", None)
        slot_idx = step_meta.swa_metadata.req_slot_ids.to(torch.long)
        if ws_q_stats is not None:
            q_stats = ws_q_stats.index_select(0, slot_idx).contiguous()
        else:
            q_stats = torch.zeros(
                (num_reqs, ops.DRAFT_BLOCK_SIZE, 3),
                dtype=torch.float32,
                device=self.device,
            )

        q_steps = max(1, min(max_qlen_eager, ops.DRAFT_BLOCK_SIZE))
        q_logits: torch.Tensor | None = None  # [num_reqs, q_steps, W]
        if q_logits_by_slot and not eager_argmax:
            q_slab, all_from_slab = _q_logits_match_slab(
                self.workspace,
                member_slots,
                q_logits_by_slot,
                draft_temperatures=dtemps,
                temperatures=temperatures,
            )
            if all_from_slab and q_slab is not None:
                q_logits = q_slab.index_select(0, slot_idx)[:, :q_steps, :].contiguous()
            else:
                present = [q_logits_by_slot.get(s) for s in member_slots]
                if any(t is not None for t in present):
                    ref = next(t for t in present if t is not None)
                    q_logits = torch.zeros(
                        (num_reqs, q_steps, ref.shape[-1]),
                        dtype=ref.dtype,
                        device=self.device,
                    )
                    for b, t in enumerate(present):
                        if t is not None:
                            rows = min(t.shape[0], q_steps)
                            q_logits[b, :rows].copy_(t[:rows].to(self.device))

        def _format_q_logits_for_verify_step(
            ql_3d: torch.Tensor | None, logits_t: torch.Tensor
        ) -> torch.Tensor | None:
            if ql_3d is None:
                return None
            native_ok = (
                self.device.type == "cuda"
                and self.tp_size in (1, 2, 4, 8)
                and logits_t.shape[-1] == ops.VOCAB_SIZE // self.tp_size
                and ops.has_native_op("verify_accept_step")
            )
            if native_ok:
                return ql_3d
            # Non-native CPU / tiny-vocab Python fallback in ops.py indexes by DRAFT_BLOCK_SIZE.
            b_n, s_n, w_n = ql_3d.shape
            if s_n < ops.DRAFT_BLOCK_SIZE:
                padded = torch.zeros(
                    (b_n, ops.DRAFT_BLOCK_SIZE, w_n),
                    dtype=ql_3d.dtype,
                    device=ql_3d.device,
                )
                padded[:, :s_n, :].copy_(ql_3d)
                return padded.reshape(b_n * ops.DRAFT_BLOCK_SIZE, w_n)
            return ql_3d.reshape(b_n * s_n, w_n)

        eff_temps = [ops.effective_temperature(t) for t in temperatures]
        eff_dtemps = [
            ops.effective_temperature(t, dt)
            for t, dt in zip(temperatures, dtemps, strict=True)
        ]
        temps_t = torch.tensor(eff_temps, dtype=torch.float32, device=self.device)
        dtemps_t = torch.tensor(eff_dtemps, dtype=torch.float32, device=self.device)

        ws_seed = getattr(self.workspace, "rng_seed", None)
        ws_ctr = getattr(self.workspace, "rng_counter", None)
        if rng_seeds is not None:
            rng_seed_t = torch.tensor(rng_seeds, dtype=torch.int64, device=self.device)
        elif ws_seed is not None:
            rng_seed_t = ws_seed.index_select(0, slot_idx).contiguous()
        else:
            rng_seed_t = torch.zeros((num_reqs,), dtype=torch.int64, device=self.device)

        if rng_counters is not None:
            rng_ctr_t = torch.tensor(rng_counters, dtype=torch.int64, device=self.device)
        elif ws_ctr is not None:
            rng_ctr_t = ws_ctr.index_select(0, slot_idx).contiguous()
        else:
            rng_ctr_t = torch.zeros((num_reqs,), dtype=torch.int64, device=self.device)

        device_req_count = step_meta.swa_metadata.device_requests
        verify_out = torch.zeros((2, num_reqs), dtype=torch.int32, device=self.device)
        accepted_counts_t = verify_out[0]
        next_tokens_t = verify_out[1]
        logprobs_by_req: list[list[TokenLogprob] | None] = [None] * num_reqs

        raw_scores = (
            _save_score_rows(target_logits, member_qlens, eager_scores)
            if eager_scores else {}
        )

        # 3. Isolate requests that need a Python processor from native Verify.
        effective_hx = (
            self.hx_handle
            if self.tp_size > 1
            else (self.hx_handle if self.hx_handle > 0 else -1)
        )
        if eager_argmax:
            l_vals, l_ids = head_output
            verify_greedy_from_argmax(
                hx_handle=effective_hx,
                tp=self.tp_size,
                local_vals=l_vals,
                local_ids=l_ids,
                query_spans=step_meta.swa_metadata.query_spans,
                draft_tokens=draft_mat,
                device_req_count=device_req_count,
                rng_counter=rng_ctr_t,
                accepted_counts_out=accepted_counts_t,
                next_tokens_out=next_tokens_t,
            )
        elif not custom_req_indices:
            any_stochastic = any(t > 0.0 for t in temperatures)
            if native_filt_avail and slot_states is not None:
                v_beg_e = self.rank * target_logits.shape[1]
                if prepared is None:
                    prepared = self._prepare_shared_verify_constraints(
                        slot_states,
                        member_tokens,
                        v_beg_e,
                        target_logits.shape[1],
                        num_reqs,
                        target_logits.shape[0],
                    )
                fused_args = self._get_preprocess_ws().apply(
                    target_logits,
                    slot_states,
                    vocab_begin=v_beg_e,
                    device_row_count=step_meta.swa_metadata.device_rows,
                    row_requests=step_meta.swa_metadata.row_requests,
                    query_spans=step_meta.swa_metadata.query_spans,
                    draft_tokens=draft_mat,
                    member_tokens=member_tokens,
                    prepared=prepared,
                )
                tk_t = torch.tensor(
                    [int(st.sampling.top_k) for st in slot_states],
                    dtype=torch.int32,
                    device=self.device,
                )
                tp_t = torch.tensor(
                    [float(st.sampling.top_p) for st in slot_states],
                    dtype=torch.float32,
                    device=self.device,
                )
                mp_t = torch.tensor(
                    [float(st.min_p) for st in slot_states],
                    dtype=torch.float32,
                    device=self.device,
                )
                verify_accept_filtered_step(
                    **fused_args,
                    draft_includes_bonus=True,
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    target_logits=target_logits,
                    query_spans=step_meta.swa_metadata.query_spans,
                    draft_tokens=draft_mat,
                    device_req_count=device_req_count,
                    temperatures=temps_t if any_stochastic else None,
                    draft_temperatures=dtemps_t if any_stochastic else None,
                    top_k=tk_t,
                    top_p=tp_t,
                    min_p=mp_t,
                    rng_seed=rng_seed_t if any_stochastic else None,
                    rng_counter=rng_ctr_t,
                    q_stats=q_stats if any_stochastic else None,
                    q_logits=q_logits if any_stochastic else None,
                    accepted_counts_out=accepted_counts_t,
                    next_tokens_out=next_tokens_t,
                )
            else:
                ops.verify_accept_step(
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    target_logits=target_logits,
                    query_spans=step_meta.swa_metadata.query_spans,
                    draft_tokens=draft_mat,
                    device_req_count=device_req_count,
                    temperatures=temps_t if any_stochastic else None,
                    draft_temperatures=dtemps_t if any_stochastic else None,
                    rng_seed=rng_seed_t if any_stochastic else None,
                    rng_counter=rng_ctr_t,
                    q_stats=q_stats if any_stochastic else None,
                    q_logits=(
                        _format_q_logits_for_verify_step(q_logits, target_logits)
                        if any_stochastic
                        else None
                    ),
                    accepted_counts_out=accepted_counts_t,
                    next_tokens_out=next_tokens_t,
                )
        else:
            assert slot_states is not None
            req_row_starts: list[int] = []
            cursor = 0
            for qlen in member_qlens:
                req_row_starts.append(cursor)
                cursor += qlen

            # 3a. Native fast path for standard / filtered requests (zero all_gather for them).
            if fast_req_indices:
                fast_idx_t = torch.tensor(
                    fast_req_indices, dtype=torch.long, device=self.device
                )
                fast_row_indices: list[int] = []
                fast_spans_h: list[tuple[int, int, int]] = []
                fast_row_reqs_h: list[int] = []
                f_cursor = 0
                for f_pos, b in enumerate(fast_req_indices):
                    r0 = req_row_starts[b]
                    qlen = member_qlens[b]
                    fast_row_indices.extend(range(r0, r0 + qlen))
                    fast_row_reqs_h.extend([f_pos] * qlen)
                    fast_spans_h.append((f_cursor, qlen, member_positions[b]))
                    f_cursor += qlen
                fast_row_idx_t = torch.tensor(
                    fast_row_indices, dtype=torch.long, device=self.device
                )
                fast_logits = target_logits.index_select(0, fast_row_idx_t).contiguous()
                fast_spans_t = torch.tensor(
                    fast_spans_h, dtype=torch.int32, device=self.device
                )
                fast_draft_mat = draft_mat.index_select(0, fast_idx_t).contiguous()
                fast_any_stoch = any(
                    temperatures[b] > 0.0 for b in fast_req_indices
                )
                fast_temps = temps_t.index_select(0, fast_idx_t).contiguous()
                fast_dtemps = dtemps_t.index_select(0, fast_idx_t).contiguous()
                fast_seeds = rng_seed_t.index_select(0, fast_idx_t).contiguous()
                fast_ctrs = rng_ctr_t.index_select(0, fast_idx_t).contiguous()
                fast_q_stats = q_stats.index_select(0, fast_idx_t).contiguous()
                fast_q_logits: torch.Tensor | None = None
                if fast_any_stoch and q_logits is not None:
                    fast_q_logits = q_logits.index_select(0, fast_idx_t).contiguous()

                fast_cnt_t = torch.tensor(
                    [len(fast_req_indices)], dtype=torch.int32, device=self.device
                )
                fast_acc_out = torch.zeros(
                    (len(fast_req_indices),), dtype=torch.int32, device=self.device
                )
                fast_next_out = torch.zeros(
                    (len(fast_req_indices),), dtype=torch.int32, device=self.device
                )
                if native_filt_avail:
                    fast_states = [slot_states[b] for b in fast_req_indices]
                    fast_member_toks = [member_tokens[b] for b in fast_req_indices]
                    fast_v_beg = self.rank * fast_logits.shape[1]
                    fast_prepared = self._prepare_shared_verify_constraints(
                        fast_states,
                        fast_member_toks,
                        fast_v_beg,
                        fast_logits.shape[1],
                        len(fast_req_indices),
                        fast_logits.shape[0],
                    )
                    fused_args = self._get_preprocess_ws().apply(
                        fast_logits,
                        fast_states,
                        vocab_begin=fast_v_beg,
                        row_requests=torch.tensor(
                            fast_row_reqs_h, dtype=torch.int32, device=self.device
                        ),
                        query_spans=fast_spans_t,
                        draft_tokens=fast_draft_mat,
                        member_tokens=fast_member_toks,
                        prepared=fast_prepared,
                    )
                    f_tk = torch.tensor(
                        [int(slot_states[b].sampling.top_k) for b in fast_req_indices],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    f_tp = torch.tensor(
                        [float(slot_states[b].sampling.top_p) for b in fast_req_indices],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    f_mp = torch.tensor(
                        [float(slot_states[b].min_p) for b in fast_req_indices],
                        dtype=torch.float32,
                        device=self.device,
                    )
                    verify_accept_filtered_step(
                        **fused_args,
                        draft_includes_bonus=True,
                        hx_handle=effective_hx,
                        tp=self.tp_size,
                        target_logits=fast_logits,
                        query_spans=fast_spans_t,
                        draft_tokens=fast_draft_mat,
                        device_req_count=fast_cnt_t,
                        temperatures=fast_temps if fast_any_stoch else None,
                        draft_temperatures=fast_dtemps if fast_any_stoch else None,
                        top_k=f_tk,
                        top_p=f_tp,
                        min_p=f_mp,
                        rng_seed=fast_seeds if fast_any_stoch else None,
                        rng_counter=fast_ctrs,
                        q_stats=fast_q_stats if fast_any_stoch else None,
                        q_logits=fast_q_logits if fast_any_stoch else None,
                        accepted_counts_out=fast_acc_out,
                        next_tokens_out=fast_next_out,
                    )
                else:
                    ops.verify_accept_step(
                        hx_handle=effective_hx,
                        tp=self.tp_size,
                        target_logits=fast_logits,
                        query_spans=fast_spans_t,
                        draft_tokens=fast_draft_mat,
                        device_req_count=fast_cnt_t,
                        temperatures=fast_temps if fast_any_stoch else None,
                        draft_temperatures=fast_dtemps if fast_any_stoch else None,
                        rng_seed=fast_seeds if fast_any_stoch else None,
                        rng_counter=fast_ctrs,
                        q_stats=fast_q_stats if fast_any_stoch else None,
                        q_logits=(
                            _format_q_logits_for_verify_step(fast_q_logits, fast_logits)
                            if fast_any_stoch
                            else None
                        ),
                        accepted_counts_out=fast_acc_out,
                        next_tokens_out=fast_next_out,
                    )
                accepted_counts_t.index_copy_(0, fast_idx_t, fast_acc_out)
                next_tokens_t.index_copy_(0, fast_idx_t, fast_next_out)
                rng_ctr_t.index_copy_(0, fast_idx_t, fast_ctrs)

            # 3b. Custom-sampling subset ONLY: gather full vocab logits solely for custom rows.
            custom_row_indices: list[int] = []
            custom_local_spans: list[tuple[int, int]] = []
            c_cursor = 0
            for b in custom_req_indices:
                r0 = req_row_starts[b]
                qlen = member_qlens[b]
                custom_row_indices.extend(range(r0, r0 + qlen))
                custom_local_spans.append((c_cursor, qlen))
                c_cursor += qlen
            custom_row_idx_t = torch.tensor(
                custom_row_indices, dtype=torch.long, device=self.device
            )
            custom_sharded = target_logits.index_select(0, custom_row_idx_t).contiguous()
            custom_states = [slot_states[b] for b in custom_req_indices]
            custom_member_toks = [member_tokens[b] for b in custom_req_indices]
            want_any_custom_lp = any(
                want_lp_flags[b] or slot_states[b].logprobs is not None
                for b in custom_req_indices
            )
            custom_v_beg = self.rank * int(custom_sharded.shape[1])
            custom_local_w = int(custom_sharded.shape[1])
            raw_full_custom_target: torch.Tensor | None = None
            custom_grammar_masked = False
            if self._has_shared_verify_arena() and any(
                st.is_constraint_active(block[1:])
                for st, block in zip(custom_states, custom_member_toks, strict=True)
            ):
                if want_any_custom_lp:
                    raw_full_custom_target = gather_full_logits(
                        custom_sharded, self.cfg.vocab_size, self.tp_size
                    )
                custom_grammar_masked = self._apply_shared_verify_grammar_mask(
                    custom_sharded,
                    custom_states,
                    custom_member_toks,
                    custom_v_beg,
                    custom_local_w,
                )
            full_custom_target = gather_full_logits(
                custom_sharded, self.cfg.vocab_size, self.tp_size
            )

            custom_idx_t = torch.tensor(
                custom_req_indices, dtype=torch.long, device=self.device
            )
            full_custom_q: torch.Tensor | None = None
            if q_logits is not None and any(
                slot_states[b].sampling.temperature > 0.0
                for b in custom_req_indices
            ):
                custom_q_sharded = (
                    q_logits.index_select(0, custom_idx_t)
                    .reshape(len(custom_req_indices) * q_steps, q_logits.shape[-1])
                    .contiguous()
                )
                full_custom_q = gather_full_logits(
                    custom_q_sharded, self.cfg.vocab_size, self.tp_size
                ).view(len(custom_req_indices), q_steps, -1)

            custom_ctrs_cpu = rng_ctr_t.index_select(0, custom_idx_t).cpu().tolist()
            custom_acc_list: list[int] = []
            custom_next_list: list[int] = []
            custom_new_ctrs: list[int] = []

            for c_pos, b in enumerate(custom_req_indices):
                st = slot_states[b]
                toks = member_tokens[b]
                c_start, qlen = custom_local_spans[c_pos]
                req_logits = full_custom_target[c_start : c_start + qlen]
                drafts = toks[1:]

                accepted_b, next_tok_b = _verify_custom_request(
                    st, req_logits, drafts, dtemps[b],
                    full_custom_q[c_pos] if full_custom_q is not None else None,
                    skip_grammar=custom_grammar_masked,
                )
                custom_acc_list.append(accepted_b)
                custom_next_list.append(next_tok_b)
                # Aligned with native verify_accept_step (+1 per Verify step).
                custom_new_ctrs.append(int(custom_ctrs_cpu[c_pos]) + 1)
                if (
                    collect_results
                    and (want_lp_flags[b] or st.logprobs is not None)
                ):
                    top_k_b = int(st.logprobs) if st.logprobs is not None else 0
                    emitted_b = [int(d) for d in drafts[:accepted_b]] + [int(next_tok_b)]
                    raw_req_logits = (
                        raw_full_custom_target[c_start : c_start + qlen]
                        if raw_full_custom_target is not None
                        else req_logits
                    )
                    logprobs_by_req[b] = compute_token_logprobs_batch(
                        raw_req_logits[: len(emitted_b)],
                        emitted_b,
                        top_k_b,
                        rank=self.rank,
                        tp_size=1,  # req_logits is already full-vocab
                        sharded=False,
                        collect_results=True,
                    )

            accepted_counts_t.index_copy_(
                0,
                custom_idx_t,
                torch.tensor(custom_acc_list, dtype=torch.int32, device=self.device),
            )
            next_tokens_t.index_copy_(
                0,
                custom_idx_t,
                torch.tensor(custom_next_list, dtype=torch.int32, device=self.device),
            )
            rng_ctr_t.index_copy_(
                0,
                custom_idx_t,
                torch.tensor(custom_new_ctrs, dtype=torch.int64, device=self.device),
            )

        # 4. Atomic State Commit:
        c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
        c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
        if c2_ckpt_lat_map is not None and c2_pend_lat_map is not None:
            for lid in self.cfg.c2_kv_source_layer_ids:
                if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map:
                    ops.commit_verify_c2_pending(
                        accepted_counts=accepted_counts_t,
                        next_tokens=next_tokens_t,
                        query_spans=step_meta.swa_metadata.query_spans,
                        req_slot_ids=step_meta.swa_metadata.req_slot_ids,
                        c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                        c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                        c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                        c2_dst_latent=self.workspace.c2_pending_latent[lid],
                        c2_dst_gate=self.workspace.c2_pending_gate[lid],
                        c2_dst_pos=self.workspace.c2_pending_pos[lid],
                    )

        draft_model = getattr(self.model, "draft", None)
        seeded_draft = False
        if draft_model is not None and main_hidden is not None:
            main_x = draft_model.combine_target_aux(main_hidden)
            draft_model.seed_context_kv_planar(
                main_x,
                positions,
                step_meta.swa_metadata.req_slot_ids,
                step_meta.swa_metadata.row_requests,
            )
            seeded_draft = True

        if hasattr(self.workspace, "advance_swa_ranges_batch"):
            self.workspace.advance_swa_ranges_batch(
                step_meta.swa_metadata.req_slot_ids,
                step_meta.swa_metadata.committed_tokens,
                step_meta.swa_metadata.committed_tokens,
                groups=("early", "late", "draft") if seeded_draft else ("early", "late"),
                device_req_count=device_req_count,
                accepted_counts=accepted_counts_t,
                rng_counter_src=rng_ctr_t if ws_ctr is not None else None,
                last_tokens_src=next_tokens_t,
            )
        else:
            if ws_ctr is not None:
                ws_ctr.index_copy_(0, slot_idx, torch.where(
                    next_tokens_t >= 0, rng_ctr_t, ws_ctr.index_select(0, slot_idx)
                ))

        accepted_cpu, next_tok_cpu = self._d2h_verify_out(verify_out)
        emitted_per_req = []
        committed_positions = []

        for b, (slot, pos0, toks) in enumerate(
            zip(member_slots, member_positions, member_tokens, strict=True)
        ):
            a = int(accepted_cpu[b])
            y_a = int(next_tok_cpu[b])
            new_end = pos0 if y_a < 0 else pos0 + 1 + a
            committed_positions.append(new_end)

            if y_a >= 0 and not hasattr(self.workspace, "advance_swa_ranges_batch"):
                _advance_workspace_swa_range(self.workspace, slot, "early", pos0, new_end)
                _advance_workspace_swa_range(self.workspace, slot, "late", pos0, new_end)
                if seeded_draft:
                    _advance_workspace_swa_range(self.workspace, slot, "draft", pos0, new_end)

            if update_engram_lookback and y_a >= 0:
                _update_workspace_engram_lookback(self.workspace, slot, toks[: 1 + a])

            drafts = toks[1:]
            emitted = [int(d) for d in drafts[:a]] + [y_a]
            emitted_per_req.append(emitted)

        if eager_scores:
            groups = score_request_groups(
                ((b, int(slot_states[b].logprobs or 0), raw_scores[b],
                  emitted_per_req[b]) for b in eager_scores),
                rank=self.rank, tp_size=self.tp_size, hx_handle=effective_hx,
                collect_results=collect_results,
            )
            for b, scores in groups.items():
                logprobs_by_req[b] = scores

        return SpecVerifyOutput(
            accepted_counts=[int(x) for x in accepted_cpu],
            next_tokens=[int(x) for x in next_tok_cpu],
            emitted_tokens_per_req=emitted_per_req,
            committed_positions=committed_positions,
            logprobs_per_req=logprobs_by_req if any(x is not None for x in logprobs_by_req) else None,
        )

    def _ensure_verify_score_bufs(self, num_rows: int, req_cap: int, k: int) -> None:
        is_cuda = self.device.type == "cuda"
        r_cap = max(num_rows, 40)
        if self._score_lp_dev is None or self._score_lp_dev.numel() < r_cap:
            self._score_lp_dev = torch.empty((r_cap,), dtype=torch.float32, device=self.device)
            self._score_lp_pin = torch.empty((r_cap,), dtype=torch.float32, pin_memory=is_cuda)
        if k > 0:
            need_elems = max(r_cap * max(k, 8), num_rows * k)
            if self._score_top_lp_dev is None or self._score_top_lp_dev.numel() < need_elems:
                self._score_top_lp_dev = torch.empty((need_elems,), dtype=torch.float32, device=self.device)
                self._score_top_lp_pin = torch.empty((need_elems,), dtype=torch.float32, pin_memory=is_cuda)
                self._score_top_id_dev = torch.empty((need_elems,), dtype=torch.int32, device=self.device)
                self._score_top_id_pin = torch.empty((need_elems,), dtype=torch.int32, pin_memory=is_cuda)
        b_cap = max(req_cap, 16)
        if self._score_mask_dev is None or self._score_mask_dev.numel() < b_cap:
            self._score_mask_dev = torch.zeros((b_cap,), dtype=torch.uint8, device=self.device)
            self._score_mask_pin = torch.zeros((b_cap,), dtype=torch.uint8, pin_memory=is_cuda)
            self._score_mask_key = None

    def _get_raw_score_scratch(self, num_rows: int, width: int) -> torch.Tensor:
        if num_rows <= 64:
            if (
                self._raw_score_logits_buf is None
                or self._raw_score_logits_buf.shape[0] < num_rows
                or self._raw_score_logits_buf.shape[1] != width
            ):
                cap = max(num_rows, 40)
                self._raw_score_logits_buf = torch.empty(
                    (cap, width), dtype=torch.float32, device=self.device
                )
            return self._raw_score_logits_buf[:num_rows]
        return torch.empty((num_rows, width), dtype=torch.float32, device=self.device)

    def _post_graph_custom_verify(
        self,
        *,
        bufs: StaticGraphStepBuffers,
        bucket_rows: int,
        member_slots: list[int],
        member_positions: list[int],
        member_tokens: list[list[int]],
        temperatures: list[float],
        dtemps: list[float],
        slot_states: list[Any],
        want_lp_flags: list[bool],
        q_logits_by_slot: dict[int, torch.Tensor] | None,
        q_logits_slab: torch.Tensor | None,
        native_filt_avail: bool,
        native_banned_avail: bool,
        max_banned_len: int,
        collect_results: bool,
        update_engram_lookback: bool,
        pre_rolled_aux: _VerifyFilterAuxBuffers | None = None,
        defer_emission: bool = False,
        async_scores: bool = False,
    ) -> SpecVerifyOutput:
        """Run GPU-native preprocessing, sharded verify, atomic commit, and sharded logprobs
        directly on the CUDA-Graph-produced ``target_logits_g`` (zero 40-layer eager fallback!)."""
        num_reqs = len(member_slots)
        target_logits_g: torch.Tensor = bufs._custom_target_logits  # type: ignore[attr-defined]
        seeded_g = bool(getattr(bufs, "_custom_seeded_draft", False))
        w_sh = int(target_logits_g.shape[-1])
        v_beg = self.rank * w_sh
        effective_hx = (
            self.hx_handle
            if self.tp_size > 1
            else (self.hx_handle if self.hx_handle > 0 else -1)
        )

        member_qlens = [len(t) for t in member_tokens]
        req_row_starts: list[int] = []
        cursor = 0
        for ql in member_qlens:
            req_row_starts.append(cursor)
            cursor += ql
        num_rows = cursor

        gpu_native_reqs: list[int] = []
        py_custom_reqs: list[int] = []
        lp_reqs: list[int] = []
        for b, st in enumerate(slot_states):
            if want_lp_flags[b] or st.logprobs is not None:
                lp_reqs.append(b)
            if needs_python_custom_sampling(
                st,
                lookahead_tokens=member_qlens[b],
                native_filtered=native_filt_avail,
                native_banned=native_banned_avail,
                member_tokens=member_tokens[b],
            ):
                py_custom_reqs.append(b)
            else:
                gpu_native_reqs.append(b)

        uniform_lp_k = -1
        if lp_reqs:
            uniform_lp_k = max(int(slot_states[b].logprobs or 0) for b in lp_reqs)
        use_fused_verify_scores = (
            bool(lp_reqs)
            and not py_custom_reqs
            and 0 <= uniform_lp_k <= min(128, w_sh * self.tp_size)
            and self._native_topk_lp_avail
            and (self.tp_size == 1 or effective_hx >= 0)
        )

        if defer_emission and (
            py_custom_reqs
            or (lp_reqs and not use_fused_verify_scores)
            or update_engram_lookback
        ):
            raise _VerifyRequiresDraftSyncError(
                "draft_sync_custom_samp", "host scores require Draft tokens"
            )
        raw_lp_logits_by_req: dict[int, torch.Tensor] = {}
        raw_score_view: torch.Tensor | None = None
        if not use_fused_verify_scores:
            # Preserve raw sharded target logits ONLY for logprob-requesting rows before in-place
            # masking/penalties mutate `target_logits_g`.
            raw_lp_logits_by_req = _save_score_rows(
                target_logits_g, member_qlens, lp_reqs
            )

        any_stochastic = any(t > 0.0 for t in temperatures)
        q_slab: torch.Tensor | None = None
        use_direct_slab = False
        q_logits_dense: torch.Tensor | None = None
        if any_stochastic:
            if q_logits_slab is not None:
                q_slab = q_logits_slab
                use_direct_slab = bool(native_filt_avail)
            elif q_logits_by_slot:
                q_slab_c, all_from_slab = _q_logits_match_slab(
                    self.workspace,
                    member_slots,
                    q_logits_by_slot,
                    draft_temperatures=dtemps,
                    temperatures=temperatures,
                )
                if all_from_slab and q_slab_c is not None and native_filt_avail:
                    q_slab = q_slab_c
                    use_direct_slab = True
                else:
                    present_ql = [q_logits_by_slot.get(s) for s in member_slots]
                    if any(t is not None for t in present_ql):
                        ref_q = next(t for t in present_ql if t is not None)
                        q_steps = max(1, min(max(member_qlens), ops.DRAFT_BLOCK_SIZE))
                        q_logits_dense = torch.zeros(
                            (bucket_rows, q_steps, int(ref_q.shape[-1])),
                            dtype=ref_q.dtype,
                            device=self.device,
                        )
                        for b, t in enumerate(present_ql):
                            if t is not None:
                                r_cp = min(int(t.shape[0]), q_steps)
                                q_logits_dense[b, :r_cp].copy_(t[:r_cp].to(self.device))

        assert bufs.draft_mat is not None and bufs.verify_out is not None
        acc_out_g = bufs.verify_out[0]
        next_out_g = bufs.verify_out[1]
        qspans_b = bufs.query_spans[:bucket_rows]
        draft_mat_b = bufs.draft_mat[:bucket_rows]
        acc_out_b = acc_out_g[:bucket_rows]
        next_out_b = next_out_g[:bucket_rows]
        rng_ctr_b = bufs.rng_counter[:bucket_rows]

        if not py_custom_reqs:
            # 100% GPU-native path: zero full-vocab AllGather for grammar, penalties, and top_logprobs<=128!
            any_banned = bool(native_banned_avail and max_banned_len > 0)
            if pre_rolled_aux is not None:
                aux_bufs = pre_rolled_aux
                assert aux_bufs.constraints is not None
                aux_bufs.constraints.stage_verify(
                    effective_hx,
                    self.tp_size,
                    bufs.device_rows,
                    self._rollout_stream,
                )
                prepared_constraints: tuple[FusedSamplingBuffers, bool] | None = (
                    aux_bufs.constraints,
                    aux_bufs.has_sparse_bans,
                )
            else:
                banned_cap = banned_capacity(max_banned_len) if any_banned else 0
                aux_key = (bucket_rows, banned_cap)
                aux_bufs = self._filter_aux_bufs.get(aux_key)
                if aux_bufs is None:
                    aux_bufs = self._make_filter_aux(
                        bufs.req_cap,
                        banned_cap,
                        self.device,
                        vocab_begin=v_beg,
                        local_width=w_sh,
                        vocab_size=self.cfg.vocab_size,
                        row_cap=bucket_rows * ops.MAX_VERIFY_WIDTH,
                        mask_ring=self.mask_ring,
                    )
                    self._filter_aux_bufs[aux_key] = aux_bufs
                prepared_constraints = None
                if self._has_shared_verify_arena():
                    assert self.mask_ring is not None
                    c_eager = aux_bufs.prepare_constraints(
                        slot_states, verify=True, filtered_verify=True
                    )
                    c_eager.prepare_device_verify([])
                    if any(
                        st.is_constraint_active(block[1:])
                        for st, block in zip(slot_states, member_tokens, strict=True)
                    ):
                        sync_seq, s_masks, s_active, s_forced = (
                            self.mask_ring.sync_fill_shared(
                                slot_states, member_tokens, v_beg, w_sh
                            )
                        )
                        c_eager.fill_masks_from_arrays(s_masks, s_active, s_forced)
                        if self.mask_ring.is_shared_follower:
                            self.mask_ring.acknowledge_retired(sync_seq)
                    else:
                        c_eager.set_active(False)
                    prepared_constraints = (c_eager, aux_bufs.has_sparse_bans)
                else:
                    aux_bufs.populate(
                        slot_states, include_filters=True, include_banned=any_banned
                    )

            if use_fused_verify_scores and num_rows > 0:
                # Penalties on an unscored peer leave the scored rows intact.
                score_mutated = any(
                    slot_states[b].sampling.repetition_penalty != 1.0
                    or slot_states[b].sampling.presence_penalty != 0.0
                    or slot_states[b].sampling.frequency_penalty != 0.0
                    or slot_states[b].banned_tokens
                    for b in lp_reqs
                )
                if score_mutated:
                    raw_score_view = self._get_raw_score_scratch(num_rows, w_sh)
                    # The score kernel reads only rows selected by its request mask.
                    # Keep physical offsets, including gaps between scored members.
                    for b in lp_reqs:
                        start = req_row_starts[b]
                        rows = slice(start, start + member_qlens[b])
                        raw_score_view[rows].copy_(target_logits_g[rows])
                else:
                    raw_score_view = target_logits_g[:num_rows]

            fused_args = self._get_preprocess_ws().apply(
                target_logits_g,
                slot_states,
                vocab_begin=v_beg,
                device_row_count=bufs.device_rows,
                row_requests=bufs.row_requests,
                query_spans=qspans_b,
                draft_tokens=draft_mat_b,
                member_tokens=member_tokens,
                banned_tokens=aux_bufs.banned_dev if any_banned else None,
                device_banned_count=aux_bufs.banned_active_count_dev if any_banned else None,
                banned_fill_value=float("-inf"),
                prepared=prepared_constraints,
            )

            q_logits_arg = q_slab if use_direct_slab else q_logits_dense
            q_slot_ids_arg = bufs.req_slot_ids[:bucket_rows] if use_direct_slab else None
            verify_accept_filtered_step(
                **fused_args,
                draft_includes_bonus=True,
                hx_handle=effective_hx,
                tp=self.tp_size,
                target_logits=target_logits_g,
                query_spans=qspans_b,
                draft_tokens=draft_mat_b,
                device_req_count=bufs.device_requests,
                temperatures=bufs.temperatures[:bucket_rows] if any_stochastic else None,
                draft_temperatures=(
                    bufs.draft_temperatures[:bucket_rows] if any_stochastic else None
                ),
                top_k=aux_bufs.top_k_dev[:bucket_rows],
                top_p=aux_bufs.top_p_dev[:bucket_rows],
                min_p=aux_bufs.min_p_dev[:bucket_rows],
                rng_seed=bufs.rng_seed[:bucket_rows] if any_stochastic else None,
                rng_counter=rng_ctr_b,
                q_stats=(
                    bufs.q_stats[:bucket_rows]
                    if (any_stochastic and bufs.q_stats is not None)
                    else None
                ),
                q_logits=q_logits_arg,
                q_logits_slot_ids=q_slot_ids_arg,
                accepted_counts_out=acc_out_b,
                next_tokens_out=next_out_b,
            )
        else:
            # Gather the full vocabulary only for the Python subset.
            if gpu_native_reqs:
                gn_idx_t = torch.tensor(gpu_native_reqs, dtype=torch.long, device=self.device)
                gn_row_indices: list[int] = []
                gn_spans_h: list[tuple[int, int, int]] = []
                gn_row_reqs_h: list[int] = []
                gn_cur = 0
                for g_pos, b in enumerate(gpu_native_reqs):
                    r0 = req_row_starts[b]
                    ql = member_qlens[b]
                    gn_row_indices.extend(range(r0, r0 + ql))
                    gn_row_reqs_h.extend([g_pos] * ql)
                    gn_spans_h.append((gn_cur, ql, member_positions[b]))
                    gn_cur += ql
                gn_row_idx_t = torch.tensor(gn_row_indices, dtype=torch.long, device=self.device)
                gn_logits = target_logits_g.index_select(0, gn_row_idx_t).contiguous()
                gn_spans_t = torch.tensor(gn_spans_h, dtype=torch.int32, device=self.device)
                gn_row_reqs_t = torch.tensor(gn_row_reqs_h, dtype=torch.int32, device=self.device)
                gn_row_cnt_t = torch.tensor([len(gn_row_indices)], dtype=torch.int32, device=self.device)
                gn_req_cnt_t = torch.tensor([len(gpu_native_reqs)], dtype=torch.int32, device=self.device)
                gn_draft_mat = draft_mat_b.index_select(0, gn_idx_t).contiguous()
                gn_states = [slot_states[b] for b in gpu_native_reqs]
                gn_member_toks = [member_tokens[b] for b in gpu_native_reqs]
                gn_max_banned = max((len(st.banned_tokens) for st in gn_states), default=0)
                gn_any_banned = bool(native_banned_avail and gn_max_banned > 0)
                gn_banned_t: torch.Tensor | None = None
                if gn_any_banned:
                    bt_buf = BannedTokenBuffer(
                        len(gpu_native_reqs),
                        banned_capacity(gn_max_banned),
                        self.device,
                        vocab_begin=v_beg,
                        local_width=w_sh,
                    )
                    bt_buf.populate(gn_states)
                    gn_banned_t = bt_buf.ids
                    gn_banned_cnt = bt_buf.active_count_dev
                else:
                    gn_banned_cnt = None
                gn_prepared = self._prepare_shared_verify_constraints(
                    gn_states,
                    gn_member_toks,
                    v_beg,
                    w_sh,
                    len(gpu_native_reqs),
                    gn_logits.shape[0],
                )
                fused_args = self._get_preprocess_ws().apply(
                    gn_logits,
                    gn_states,
                    vocab_begin=v_beg,
                    device_row_count=gn_row_cnt_t,
                    row_requests=gn_row_reqs_t,
                    query_spans=gn_spans_t,
                    draft_tokens=gn_draft_mat,
                    member_tokens=gn_member_toks,
                    banned_tokens=gn_banned_t,
                    device_banned_count=gn_banned_cnt,
                    banned_fill_value=float("-inf"),
                    prepared=gn_prepared,
                )
                gn_any_stoch = any(temperatures[b] > 0.0 for b in gpu_native_reqs)
                gn_tk = torch.tensor(
                    [int(st.sampling.top_k) for st in gn_states],
                    dtype=torch.int32,
                    device=self.device,
                )
                gn_tp = torch.tensor(
                    [float(st.sampling.top_p) for st in gn_states],
                    dtype=torch.float32,
                    device=self.device,
                )
                gn_mp = torch.tensor(
                    [float(st.min_p) for st in gn_states],
                    dtype=torch.float32,
                    device=self.device,
                )
                gn_acc_out = torch.zeros((len(gpu_native_reqs),), dtype=torch.int32, device=self.device)
                gn_next_out = torch.zeros((len(gpu_native_reqs),), dtype=torch.int32, device=self.device)
                gn_ctrs = rng_ctr_b.index_select(0, gn_idx_t).contiguous()
                gn_q_arg: torch.Tensor | None = None
                gn_q_slots: torch.Tensor | None = None
                if gn_any_stoch:
                    if use_direct_slab and q_slab is not None:
                        gn_q_arg = q_slab
                        gn_q_slots = bufs.req_slot_ids[:bucket_rows].index_select(0, gn_idx_t).contiguous()
                    elif q_logits_dense is not None:
                        gn_q_arg = q_logits_dense.index_select(0, gn_idx_t).contiguous()
                verify_accept_filtered_step(
                    **fused_args,
                    draft_includes_bonus=True,
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    target_logits=gn_logits,
                    query_spans=gn_spans_t,
                    draft_tokens=gn_draft_mat,
                    device_req_count=gn_req_cnt_t,
                    temperatures=(
                        bufs.temperatures[:bucket_rows].index_select(0, gn_idx_t).contiguous()
                        if gn_any_stoch
                        else None
                    ),
                    draft_temperatures=(
                        bufs.draft_temperatures[:bucket_rows].index_select(0, gn_idx_t).contiguous()
                        if gn_any_stoch
                        else None
                    ),
                    top_k=gn_tk,
                    top_p=gn_tp,
                    min_p=gn_mp,
                    rng_seed=(
                        bufs.rng_seed[:bucket_rows].index_select(0, gn_idx_t).contiguous()
                        if gn_any_stoch
                        else None
                    ),
                    rng_counter=gn_ctrs,
                    q_stats=(
                        bufs.q_stats[:bucket_rows].index_select(0, gn_idx_t).contiguous()
                        if (gn_any_stoch and bufs.q_stats is not None)
                        else None
                    ),
                    q_logits=gn_q_arg,
                    q_logits_slot_ids=gn_q_slots,
                    accepted_counts_out=gn_acc_out,
                    next_tokens_out=gn_next_out,
                )
                acc_out_b.index_copy_(0, gn_idx_t, gn_acc_out)
                next_out_b.index_copy_(0, gn_idx_t, gn_next_out)
                rng_ctr_b.index_copy_(0, gn_idx_t, gn_ctrs)

            py_row_indices: list[int] = []
            py_local_spans: list[tuple[int, int]] = []
            p_cur = 0
            for b in py_custom_reqs:
                r0 = req_row_starts[b]
                ql = member_qlens[b]
                py_row_indices.extend(range(r0, r0 + ql))
                py_local_spans.append((p_cur, ql))
                p_cur += ql
            py_row_idx_t = torch.tensor(py_row_indices, dtype=torch.long, device=self.device)
            py_sharded = target_logits_g.index_select(0, py_row_idx_t).contiguous()
            py_states = [slot_states[b] for b in py_custom_reqs]
            py_member_toks = [member_tokens[b] for b in py_custom_reqs]
            py_grammar_masked = self._apply_shared_verify_grammar_mask(
                py_sharded,
                py_states,
                py_member_toks,
                v_beg,
                w_sh,
            )
            full_py_target = gather_full_logits(py_sharded, self.cfg.vocab_size, self.tp_size)

            py_idx_t = torch.tensor(py_custom_reqs, dtype=torch.long, device=self.device)
            full_py_q: torch.Tensor | None = None
            py_q_steps = max(1, min(max(member_qlens), ops.DRAFT_BLOCK_SIZE))
            if any(
                slot_states[b].sampling.temperature > 0.0
                and ops.effective_temperature(slot_states[b].sampling.temperature, dtemps[b]) > 0.0
                for b in py_custom_reqs
            ):
                if use_direct_slab and q_slab is not None:
                    py_slots_t = bufs.req_slot_ids[:bucket_rows].index_select(0, py_idx_t).to(torch.long)
                    py_q_sh = q_slab.index_select(0, py_slots_t)[:, :py_q_steps, :].reshape(-1, w_sh).contiguous()
                    full_py_q = gather_full_logits(py_q_sh, self.cfg.vocab_size, self.tp_size).view(
                        len(py_custom_reqs), py_q_steps, -1
                    )
                elif q_logits_dense is not None:
                    py_q_sh = (
                        q_logits_dense.index_select(0, py_idx_t)[:, :py_q_steps, :]
                        .reshape(-1, w_sh)
                        .contiguous()
                    )
                    full_py_q = gather_full_logits(py_q_sh, self.cfg.vocab_size, self.tp_size).view(
                        len(py_custom_reqs), py_q_steps, -1
                    )

            py_ctrs_cpu = rng_ctr_b.index_select(0, py_idx_t).cpu().tolist()
            py_acc_list: list[int] = []
            py_next_list: list[int] = []
            py_new_ctrs: list[int] = []
            for p_pos, b in enumerate(py_custom_reqs):
                st = slot_states[b]
                toks = member_tokens[b]
                c_start, ql = py_local_spans[p_pos]
                req_logits = full_py_target[c_start : c_start + ql]
                drafts = toks[1:]
                accepted_b, next_tok_b = _verify_custom_request(
                    st, req_logits, drafts, dtemps[b],
                    full_py_q[p_pos] if full_py_q is not None else None,
                    skip_grammar=py_grammar_masked,
                )
                py_acc_list.append(accepted_b)
                py_next_list.append(next_tok_b)
                py_new_ctrs.append(int(py_ctrs_cpu[p_pos]) + 1)
            acc_out_b.index_copy_(
                0, py_idx_t, torch.tensor(py_acc_list, dtype=torch.int32, device=self.device)
            )
            next_out_b.index_copy_(
                0, py_idx_t, torch.tensor(py_next_list, dtype=torch.int32, device=self.device)
            )
            rng_ctr_b.index_copy_(
                0, py_idx_t, torch.tensor(py_new_ctrs, dtype=torch.int64, device=self.device)
            )

        # Atomic on-device C2 pending + SWA + rng_counter + last_sampled commit.
        c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
        c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
        if c2_ckpt_lat_map is not None and c2_pend_lat_map is not None:
            for lid in self.cfg.c2_kv_source_layer_ids:
                if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map:
                    ops.commit_verify_c2_pending(
                        accepted_counts=acc_out_g,
                        next_tokens=next_out_g,
                        query_spans=bufs.query_spans,
                        req_slot_ids=bufs.req_slot_ids,
                        c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                        c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                        c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                        c2_dst_latent=self.workspace.c2_pending_latent[lid],
                        c2_dst_gate=self.workspace.c2_pending_gate[lid],
                        c2_dst_pos=self.workspace.c2_pending_pos[lid],
                    )
        self.workspace.advance_swa_ranges_batch(
            bufs.req_slot_ids,
            bufs.committed_tokens,
            bufs.new_ends,
            groups=("early", "late", "draft") if seeded_g else ("early", "late"),
            device_req_count=bufs.device_requests,
            accepted_counts=acc_out_g,
            rng_counter_src=bufs.rng_counter,
            last_tokens_src=next_out_g,
        )

        # Single-RTT HX on-device Verify score extraction BEFORE the single D2H sync!
        fused_scores_ready = False
        if use_fused_verify_scores and raw_score_view is not None and num_rows > 0:
            self._ensure_verify_score_bufs(num_rows, bucket_rows, uniform_lp_k)
            assert self._score_lp_dev is not None and self._score_lp_pin is not None
            assert self._score_mask_dev is not None and self._score_mask_pin is not None
            mask_key = (num_reqs, *lp_reqs)
            if mask_key != self._score_mask_key:
                m_np = self._score_mask_pin.numpy()
                m_np[:bucket_rows] = 0
                for b in lp_reqs:
                    m_np[b] = 1
                copy_host_mirror(
                    self._score_mask_dev[:bucket_rows], self._score_mask_pin[:bucket_rows]
                )
                self._score_mask_key = mask_key
            lp_dev = self._score_lp_dev[:num_rows]
            n_top = num_rows * uniform_lp_k
            tlp_dev = (
                self._score_top_lp_dev[:n_top].view(num_rows, uniform_lp_k)
                if uniform_lp_k > 0 and self._score_top_lp_dev is not None
                else None
            )
            tid_dev = (
                self._score_top_id_dev[:n_top].view(num_rows, uniform_lp_k)
                if uniform_lp_k > 0 and self._score_top_id_dev is not None
                else None
            )
            torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
                int(effective_hx),
                int(self.tp_size),
                raw_score_view,
                None,
                int(uniform_lp_k),
                lp_dev,
                tlp_dev,
                tid_dev,
                qspans_b,
                bufs.row_requests[:num_rows],
                draft_mat_b,
                acc_out_b,
                next_out_b,
                bufs.device_requests,
                self._score_mask_dev[:bucket_rows],
            )
            if collect_results:
                self._score_lp_pin[:num_rows].copy_(lp_dev, non_blocking=True)
                if uniform_lp_k > 0 and tlp_dev is not None and tid_dev is not None:
                    assert self._score_top_lp_pin is not None and self._score_top_id_pin is not None
                    self._score_top_lp_pin[:n_top].copy_(
                        self._score_top_lp_dev[:n_top], non_blocking=True
                    )
                    self._score_top_id_pin[:n_top].copy_(
                        self._score_top_id_dev[:n_top], non_blocking=True
                    )
            fused_scores_ready = True

        def read_scores(accepted: list[int]) -> list[list[TokenLogprob] | None]:
            # Verify owns the pinned score buffers until retirement. Only a
            # Draft can overlap this readback and it uses disjoint storage.
            results: list[list[TokenLogprob] | None] = [None] * num_reqs
            if not collect_results:
                for b in lp_reqs:
                    results[b] = [
                        TokenLogprob(logprob=0.0, top_logprobs=[])
                        for _ in range(int(accepted[b]) + 1)
                    ]
                return results
            assert self._score_lp_pin is not None
            lp = self._score_lp_pin.numpy()
            if uniform_lp_k:
                assert self._score_top_lp_pin is not None
                assert self._score_top_id_pin is not None
                top = self._score_top_lp_pin.numpy()
                ids = self._score_top_id_pin.numpy()
            for b in lp_reqs:
                start = req_row_starts[b]
                k = int(slot_states[b].logprobs or 0)
                results[b] = [
                    TokenLogprob(
                        logprob=float(lp[row]),
                        top_logprobs=[
                            (int(ids[idx]), float(top[idx]))
                            for idx in range(row * uniform_lp_k, row * uniform_lp_k + k)
                        ],
                    )
                    for row in range(start, start + int(accepted[b]) + 1)
                ]
            return results

        if async_scores:
            pin, event = bufs.enqueue_d2h_verify(num_reqs)
            return SpecVerifyOutput(
                accepted_counts=[], next_tokens=[], emitted_tokens_per_req=[],
                committed_positions=[], gpu_last_sampled_updated=True,
                d2h_pin=pin, d2h_event=event,
                read_scores=read_scores if fused_scores_ready else None,
            )

        accepted_cpu, next_tok_cpu = self._d2h_verify_out(bufs.verify_out[:, :num_reqs])
        emitted_per_req: list[list[int]] = []
        committed_positions: list[int] = []
        fast_lb = (
            self.workspace.update_engram_lookback
            if self._has_fast_engram_lb
            else None
        )
        for b in range(num_reqs):
            slot = member_slots[b]
            pos0 = member_positions[b]
            toks = member_tokens[b]
            a = int(accepted_cpu[b])
            y_a = int(next_tok_cpu[b])
            committed_positions.append(pos0 if y_a < 0 else pos0 + 1 + a)
            if update_engram_lookback and y_a >= 0:
                if fast_lb is not None:
                    fast_lb(slot, toks[: 1 + a])
                else:
                    _update_workspace_engram_lookback(self.workspace, slot, toks[: 1 + a])
            if not defer_emission:
                emitted_per_req.append([int(d) for d in toks[1 : 1 + a]] + [y_a])

        logprobs_by_req: list[list[TokenLogprob] | None] | None = None
        if lp_reqs:
            if fused_scores_ready:
                logprobs_by_req = read_scores(accepted_cpu)
            else:
                groups = score_request_groups(
                    ((b, int(slot_states[b].logprobs or 0), raw_lp_logits_by_req[b],
                      emitted_per_req[b]) for b in lp_reqs),
                    rank=self.rank, tp_size=self.tp_size, hx_handle=effective_hx,
                    collect_results=collect_results,
                )
                logprobs_by_req = [groups.get(b) for b in range(num_reqs)]

        return SpecVerifyOutput(
            accepted_counts=[int(x) for x in accepted_cpu],
            next_tokens=[int(x) for x in next_tok_cpu],
            emitted_tokens_per_req=emitted_per_req,
            committed_positions=committed_positions,
            logprobs_per_req=logprobs_by_req,
            gpu_last_sampled_updated=True,
        )

    def prepare_fused_verify_graph(
        self,
        *,
        runner: Any,
        bucket_rows: int,
        ctx_regime: int,
        verify_width: int,
        member_slots: list[int],
        member_positions: list[int],
        temperatures: list[float],
        draft_temperatures: list[float],
        slot_states: list[Any] | None,
        q_logits_slab: torch.Tensor | None,
        page_tables: dict[tuple[int, int], list[int]] | None = None,
        vllm_config: Any = None,
        any_stochastic: bool = False,
        engram_active: bool = False,
        use_async_rec272: bool = False,
        want_conf_mass: bool = False,
        dependent_pos: bool = False,
        build_body: bool = True,
    ) -> tuple[StaticGraphStepBuffers, Any, Any, bool] | None:
        """Populate static Verify buffers and optionally build the Verify body for a fused Spec graph."""
        num_reqs = len(member_slots)
        if self.device.type != "cuda" or not 0 < num_reqs <= bucket_rows:
            return None
        if any_stochastic and (not self._native_filt_avail or q_logits_slab is None):
            return None

        engram_ctrl = getattr(self.model, "engram", None)
        banned_cap = BANNED_CAPS[-1] if any_stochastic else 0
        buf_variant = (
            "fused_verify",
            ctx_regime,
            any_stochastic,
            verify_width,
            engram_active,
            use_async_rec272,
            banned_cap,
        )
        bufs: StaticGraphStepBuffers = runner.get_or_create_buffers(
            ExecMode.DECODE,
            bucket_rows,
            buf_variant,
            lambda: StaticGraphStepBuffers(
                mode="verify",
                bucket_reqs=bucket_rows,
                cfg=self.cfg,
                workspace=self.workspace,
                ctx_regime=ctx_regime,
                stochastic=any_stochastic,
                local_vocab_width=0,
                enable_engram=engram_active,
                engram_n_hash_cols=(
                    int(engram_ctrl.n_hash_cols)
                    if engram_active and engram_ctrl is not None
                    else 0
                ),
                engram_head_dim=(
                    int(engram_ctrl.head_dim)
                    if engram_active and engram_ctrl is not None
                    else 0
                ),
                verify_width=verify_width,
                ragged_verify=False,
            ),
        )
        if not bufs.populate_verify(
            member_slots=member_slots,
            member_positions=member_positions,
            member_tokens=None,
            member_qlens=[verify_width] * num_reqs,
            temperatures=temperatures,
            draft_temperatures=draft_temperatures,
            page_tables=page_tables,
            q_logits_by_slot=None,
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * num_reqs,
            adaptive_verify=False,
            compute_conf_mass=want_conf_mass,
            dependent_pos=dependent_pos,
        ):
            return None

        aux_bufs: _VerifyFilterAuxBuffers | None = None
        constraints: Any = None
        if any_stochastic:
            v_beg_loc, local_w_loc = self._local_vocab_range()
            aux_key = ("fused", bucket_rows, banned_cap)
            aux_bufs = self._filter_aux_bufs.get(aux_key)
            if aux_bufs is None:
                aux_bufs = self._make_filter_aux(
                    bufs.req_cap,
                    banned_cap,
                    self.device,
                    vocab_begin=v_beg_loc,
                    local_width=local_w_loc,
                    vocab_size=self.cfg.vocab_size,
                    row_cap=bucket_rows * (ops.DRAFT_BLOCK_SIZE + 1),
                    mask_ring=self.mask_ring,
                )
                self._filter_aux_bufs[aux_key] = aux_bufs
            constraints = aux_bufs.prepare_constraints(
                slot_states or [], verify=True, filtered_verify=True
            )
            constraints.prepare_device_verify([])
            constraints.set_active(False)

        static_engram_pair: tuple[Any, ...] | None = None
        if engram_active and (bufs.engram_rows is None or bufs.engram_mask is None):
            return None
        if build_body and engram_active:
            if use_async_rec272 and engram_ctrl is not None:
                engram_ctrl.reset_async_record272_for_capture()
                if hasattr(engram_ctrl, "sync_pending_static_h2d_on_current_stream"):
                    engram_ctrl.sync_pending_static_h2d_on_current_stream()
            bufs.engram_rows.zero_()
            bufs.engram_mask.zero_()
            static_engram_pair = (bufs.engram_rows, bufs.engram_mask)

        include_telemetry = bool(
            want_conf_mass
            and bufs._adaptive_plan_supports_mass
            and bufs._verify_out_slab is not None
        )
        if not build_body:
            return bufs, None, None, include_telemetry

        use_fused_greedy = (not any_stochastic) and self._can_use_fused_greedy_argmax()
        draft_model = getattr(self.model, "draft", None)
        capture_aux = draft_model is not None and self.cfg.num_draft_layers > 0
        effective_hx = (
            self.hx_handle
            if self.tp_size > 1
            else (self.hx_handle if self.hx_handle > 0 else -1)
        )
        c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
        c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
        c2_commit_lids = (
            [
                lid
                for lid in self.cfg.c2_kv_source_layer_ids
                if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map
            ]
            if (c2_ckpt_lat_map is not None and c2_pend_lat_map is not None)
            else []
        )
        snap = self.workspace.snapshot_slots_for_capture(member_slots)

        def _restore_fused_state() -> None:
            self.workspace.restore_slots_from_capture(snap)

        def _fused_verify_body() -> None:
            bufs.gather_workspace_state(gather_q_stats=any_stochastic)
            bufs.refresh_comp_seq_lens()

            trunk_kw: dict[str, Any] = {
                "engram_ref": None,
                "engram_staging": None,
                "member_media_spans": None,
                "capture_dspark_aux": capture_aux,
            }
            if static_engram_pair is not None:
                trunk_kw["static_engram_inputs"] = static_engram_pair
            use_fused_norm_head = self._trunk_supports_apply_final_norm and (
                (
                    use_fused_greedy
                    and hasattr(
                        self.model, "compute_sharded_greedy_argmax_from_hidden"
                    )
                )
                or (
                    not use_fused_greedy
                    and hasattr(self.model, "compute_sharded_logits_from_hidden")
                )
            )
            if use_fused_norm_head:
                trunk_kw["apply_final_norm"] = False

            def _run_trunk() -> tuple[torch.Tensor, torch.Tensor | None]:
                return self.model.forward_trunk(
                    bufs.input_ids,
                    bufs.positions,
                    bufs.step_meta,
                    **trunk_kw,
                )

            if vllm_config is not None:
                from vllm.forward_context import set_forward_context

                with set_forward_context(
                    attn_metadata=bufs.indexer_attn_meta,
                    vllm_config=vllm_config,
                ):
                    hidden_g, main_h_g = _run_trunk()
            else:
                hidden_g, main_h_g = _run_trunk()

            seeded_g = False
            draft_seed_overlapped = False
            main_s = torch.cuda.current_stream(self.device)
            aux_s_list = getattr(self.model, "aux_streams", None)
            if (
                draft_model is not None
                and main_h_g is not None
                and aux_s_list is not None
                and len(aux_s_list) >= 2
                and self._ev_trunk_done is not None
                and self._ev_draft_seed_done is not None
            ):
                seed_s = aux_s_list[1]
                self._ev_trunk_done.record(main_s)
                seed_s.wait_event(self._ev_trunk_done)
                with torch.cuda.stream(seed_s):
                    _record_aux_stream(main_h_g, seed_s)
                    bufs.positions.record_stream(seed_s)
                    bufs.req_slot_ids.record_stream(seed_s)
                    bufs.row_requests.record_stream(seed_s)
                    main_x_g = draft_model.combine_target_aux(main_h_g)
                    draft_model.seed_context_kv_planar(
                        main_x_g,
                        bufs.positions,
                        bufs.req_slot_ids,
                        bufs.row_requests,
                    )
                    self._ev_draft_seed_done.record(seed_s)
                seeded_g = True
                draft_seed_overlapped = True

            assert bufs.draft_mat is not None and bufs.verify_out is not None
            acc_out_g = bufs.verify_out[0]
            next_out_g = bufs.verify_out[1]
            qspans_b = bufs.query_spans[:bucket_rows]
            draft_mat_b = bufs.draft_mat[:bucket_rows]
            acc_out_b = acc_out_g[:bucket_rows]
            next_out_b = next_out_g[:bucket_rows]
            rng_ctr_b = bufs.rng_counter[:bucket_rows]

            if use_fused_greedy:
                l_vals, l_ids = sampling_head(
                    self.model,
                    hidden_g,
                    pre_norm=use_fused_norm_head,
                    greedy=True,
                    vocab_begin=self.rank * self.model.lm_head.weight.shape[0],
                    constraints=None,
                    row_requests=bufs.row_requests,
                )
                verify_greedy_from_argmax(
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    local_vals=l_vals,
                    local_ids=l_ids,
                    query_spans=qspans_b,
                    draft_tokens=draft_mat_b,
                    device_req_count=bufs.device_requests,
                    rng_counter=rng_ctr_b,
                    accepted_counts_out=acc_out_b,
                    next_tokens_out=next_out_b,
                )
            elif not any_stochastic:
                target_logits_g = sampling_head(
                    self.model,
                    hidden_g,
                    pre_norm=use_fused_norm_head,
                    greedy=False,
                    vocab_begin=0,
                    constraints=None,
                    row_requests=bufs.row_requests,
                )
                ops.verify_accept_step(
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    target_logits=target_logits_g,
                    query_spans=qspans_b,
                    draft_tokens=draft_mat_b,
                    device_req_count=bufs.device_requests,
                    temperatures=None,
                    draft_temperatures=None,
                    rng_seed=None,
                    rng_counter=rng_ctr_b,
                    q_stats=None,
                    q_logits=None,
                    accepted_counts_out=acc_out_b,
                    next_tokens_out=next_out_b,
                )
            else:
                assert aux_bufs is not None and constraints is not None
                target_logits_g = sampling_head(
                    self.model,
                    hidden_g,
                    pre_norm=use_fused_norm_head,
                    greedy=False,
                    vocab_begin=0,
                    constraints=constraints,
                    row_requests=bufs.row_requests,
                )
                if aux_bufs.banned_dev is not None:
                    w_sh = int(target_logits_g.shape[-1])
                    apply_logits_mask_penalties_sharded(
                        target_logits_g,
                        vocab_begin=self.rank * w_sh,
                        device_row_count=bufs.device_rows,
                        row_requests=bufs.row_requests,
                        banned_tokens=aux_bufs.banned_dev,
                        banned_fill_value=float("-inf"),
                        device_banned_count=aux_bufs.banned_active_count_dev,
                    )
                verify_accept_filtered_step(
                    **constraints.verify_args(),
                    draft_includes_bonus=True,
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    target_logits=target_logits_g,
                    query_spans=qspans_b,
                    draft_tokens=draft_mat_b,
                    device_req_count=bufs.device_requests,
                    temperatures=bufs.temperatures[:bucket_rows],
                    draft_temperatures=bufs.draft_temperatures[:bucket_rows],
                    top_k=aux_bufs.top_k_dev[:bucket_rows],
                    top_p=aux_bufs.top_p_dev[:bucket_rows],
                    min_p=aux_bufs.min_p_dev[:bucket_rows],
                    rng_seed=bufs.rng_seed[:bucket_rows],
                    rng_counter=rng_ctr_b,
                    q_stats=(bufs.q_stats[:bucket_rows] if bufs.q_stats is not None else None),
                    q_logits=q_logits_slab,
                    q_logits_slot_ids=bufs.req_slot_ids[:bucket_rows],
                    accepted_counts_out=acc_out_b,
                    next_tokens_out=next_out_b,
                )

            for lid in c2_commit_lids:
                ops.commit_verify_c2_pending(
                    accepted_counts=acc_out_g,
                    next_tokens=next_out_g,
                    query_spans=bufs.query_spans,
                    req_slot_ids=bufs.req_slot_ids,
                    c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                    c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                    c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                    c2_dst_latent=self.workspace.c2_pending_latent[lid],
                    c2_dst_gate=self.workspace.c2_pending_gate[lid],
                    c2_dst_pos=self.workspace.c2_pending_pos[lid],
                )

            if draft_seed_overlapped and self._ev_draft_seed_done is not None:
                main_s.wait_event(self._ev_draft_seed_done)
            elif not seeded_g and draft_model is not None and main_h_g is not None:
                main_x_g = draft_model.combine_target_aux(main_h_g)
                draft_model.seed_context_kv_planar(
                    main_x_g,
                    bufs.positions,
                    bufs.req_slot_ids,
                    bufs.row_requests,
                )
                seeded_g = True

            self.workspace.advance_swa_ranges_batch(
                bufs.req_slot_ids,
                bufs.committed_tokens,
                bufs.new_ends,
                groups=("early", "late", "draft") if seeded_g else ("early", "late"),
                device_req_count=bufs.device_requests,
                accepted_counts=acc_out_g,
                rng_counter_src=bufs.rng_counter,
                last_tokens_src=next_out_g,
            )

        return bufs, _fused_verify_body, _restore_fused_state, include_telemetry
