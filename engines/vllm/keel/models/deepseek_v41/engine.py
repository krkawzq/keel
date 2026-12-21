# SPDX-License-Identifier: Apache-2.0
"""KeelModelEngine implementation for DeepSeek V4.1 (FP8 weights + FP4 KV + Keel SWA)."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import socket
import struct
import time
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .vision import KeelDeepSeekV41Vision

import torch

from vllm.keel.ipc import codec as _codec
from vllm.keel.ipc import protocol as _protocol
from vllm.keel.ipc.cuda_vmm import (
    AuxSharedBufferMapping,
    SharedHostMapping,
    attach_region_mapping,
)
from vllm.keel.ipc.protocol import (
    MEMBER_FLAG_DEPENDENT_POS,
    MEMBER_FLAG_SAMPLE,
    MEMBER_FLAG_SCORES,
    AuxBufferAttach,
    ExecMode,
    FinishReason,
    PreparePurpose,
    RegionBinding,
    close_fds,
)
from vllm.keel.ipc.schema_constants import FAULT_CODE_INVALID_STATE
from vllm.keel.models.deepseek_v41_policy import worker_gc_enabled
from vllm.keel.runtime.constraint_pool import xgrammar_available
from vllm.keel.runtime.vmm_offload import CaptureCleanupError, RoleVmmManager
from vllm.keel.runtime.elastic import CONTROL, enabled as elastic_enabled
from vllm.keel.runtime.elastic_wire import (
    EXTENT_ACTIONS,
    OPERATIONS,
    apply_extent,
    required_aux_ids,
)
from vllm.keel.runtime.engine_base import AttachedKvPool, ExtCallError
from vllm.keel.runtime.extensions import ControlGateSpec, SamplingParams
from vllm.keel.runtime.gpu_idle import (
    DEFAULT_STALLED_SLOT_RESUME_DELAY_S,
    KeelIdleGpuController,
    validate_idle_gpu_utilization,
)
from vllm.keel.runtime.env import env_str
from vllm.keel.runtime.grammar import (
    GrammarManager,
    HybridGrammarSlots,
    is_device_plan_slot,
)
from vllm.keel.runtime.slot_table import FlatPageTable, SlotState
from vllm.keel.runtime.step import StepEngine as _StepEngine, decode_pipeline_metadata
from vllm.keel.runtime.tp_worker import tp_rendezvous_blobs
from vllm.keel.runtime.tracing import (
    _StepBubbleToken,
    _StepBubbleTracer,
    current_step_trace,
    resolve_bubble_trace_dir,
)
from vllm.keel.runtime.worker_gc import WorkerGC

from . import graph_planner, ops
from .adaptive_verify import (
    adaptive_verify_budget_ratio,
    adaptive_verify_min_batch,
    adaptive_verify_min_k,
    adaptive_verify_min_survival,
    adaptive_verify_mode,
    adaptive_verify_width_override,
    confidence_head_ready,
    has_explicit_adaptive_verify_override,
)
from .compatibility import (
    B1_KV_LAYOUT as B1_KV_LAYOUT,
    _compute_cache_compat as _compute_cache_compat,
    _compute_compat_tags as _compute_compat_tags,
    _effective_prefill_attn_proj as _effective_prefill_attn_proj,
    _gpu_uuid_bytes as _gpu_uuid_bytes,
    _normalized_vision_precision as _normalized_vision_precision,
)
from .config import DeepSeekV41Config
from .constraint_plan import Vocab
from .contract import (
    FUSED_SPEC_FAST_MAX_BATCH,
    DeepSeekContract,
    _ExecutionBatch,
    _env_enabled,
    fused_spec_fast_enabled,
)
from .engram import dequant_packed_fp8_e8m0_to_bf16
from .fused_spec_engram import (
    FUSED_ENGRAM_LOOKBACK_DEPTH,
    FUSED_ENGRAM_MAX_VW,
    FusedSpecEngramCoordinator,
    fused_spec_engram_enabled,
    has_native_fused_spec_engram_ops,
    record272_worker_ready,
    sync_host_lookback_after_fused_commit,
)
from .graph_runner import (
    CudaGraphBucketRunner,
    GraphVmmManager,
    _strict_no_runtime_cg_enabled as _strict_no_runtime_cg_enabled,
    graph_family_stats,
)
from .graph_variants import (
    _fast_precapture_enabled as _fast_precapture_enabled,
    _parse_precapture_variant_dims,
)
from .kernel_types import (
    InputSource,
    MediaSpanRef,
    MemberResult,
    ModeWorkspace,
    PrepareReport,
    PrepareResult,
    StepBatch,
    StepBucket,
    StepEngramRef,
    StepMember,
    StepMemberPrefillExt,
    TokenLogprob,
)
from .sampling import (
    BANNED_CAPS,
    BannedTokenBuffer,
    FusedSamplingBuffers,
    NativePreprocessWorkspace,
    _decode_capture_aux as _decode_capture_aux,
    advance_rng_stream,
    apply_logits_mask_penalties_sharded,
    apply_sharded_grammar_mask,
    banned_capacity,
    can_fuse_masked_greedy,
    sampling_head,
    supports_masked_head,
    compute_sampling_probs,
    draw_or_empty,
    compute_token_logprob,
    score_request_groups,
    gather_full_logits,
    has_fused_constraints,
    has_native_filtered_sampling,
    has_native_hx_argmax_merge,
    needs_custom_sampling,
    needs_python_custom_sampling,
    reduce_sharded_greedy_argmax,
    sample_decode_filtered_step,
    sample_from_logits,
)
from .spec_mtp import MtpDraftExecutor, _DraftRequiresVerifySyncError
from .spec_verify import (
    SpecVerifyExecutor,
    _advance_workspace_swa_range,
    _record_aux_stream,
    _VerifyFilterAuxBuffers,
    _VerifyRequiresDraftSyncError,
)
from .step_context import (
    DEFAULT_PREFILL_LATE_TAIL_TOKENS,
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_LAST_SAMPLED,
    INPUT_SRC_TOKENS,
    DeepSeekV41StepMetadataBuilder,
    PrefillStagePlan,
    StaticGraphStepBuffers,
    context_regime_for_max_seq,
)
from .verify_mask_ring import VerifyMaskRing
from .workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
    DeepSeekV41Workspace,
    copy_host_mirror,
)

logger = logging.getLogger(__name__)

FAULT_INVALID_SLOT = 1
FAULT_INVALID_POOL = 2
FAULT_UNSUPPORTED_OP = 3
FAULT_MISSING_INPUT = 4
FAULT_PAGES = 5
FAULT_MISSING_MEDIA = 6
FAULT_INVALID_INPUT_SOURCE = 7
FAULT_INVALID_SPEC_WIDTH = 8
FAULT_CAPACITY_EXCEEDED = 9


class _FusedRequiresPrevSyncError(RuntimeError):
    """Raised when overlapped FusedSpec cannot execute via CUDA Graph behind an un-finalized predecessor."""


class _SkippedMemberResult(MemberResult):
    """Sentinel MemberResult emitted when a dependent Draft member is discarded after terminal/faulted Verify."""

    skipped: bool = True


def _empty_support(
    member: StepMember, row: int = 0, *, position: int | None = None
) -> MemberResult:
    """A failed target row must not publish a draft, token ID or score."""
    if position is None:
        position = member.position
    logger.error(
        "no finite allowed token slot=%d position=%d verify_row=%d",
        member.slot, position, row,
    )
    return MemberResult(
        slot=member.slot, committed_pos=position, fault=FAULT_CODE_INVALID_STATE
    )


_DEFAULT_SCRATCH_RESERVE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety margin
_VISION_MIN_HEADROOM_BYTES = 3584 << 20
_VISION_KV_CAP_BYTES = 27136 << 20

_UNIFIED_BANNED_CAP: int = int(BANNED_CAPS[-1])
_UNIFIED_BANNED_PAD_LEN: int = (
    int(BANNED_CAPS[-2]) + 1 if len(BANNED_CAPS) >= 2 else 1
)
_UNIFIED_EMPTY_BANNED: tuple[int, ...] = (-1,) * _UNIFIED_BANNED_PAD_LEN
# Match the startup filter key while rounding to exactly zero in the FP32 kernel.
_UNIFIED_FILTER_MIN_P = 1e-50
_UNIFIED_BANNED_PAD_CACHE_MAX = 64
_UNIFIED_BANNED_PAD_CACHE: dict[tuple[int, ...], tuple[int, ...]] = {}


def _unify_banned_tuple(bt: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Return a tuple of length >= ``_UNIFIED_BANNED_PAD_LEN`` so ``banned_capacity == BANNED_CAPS[-1]``.

    Trailing ``-1`` sentinels are ignored by ``apply_logits_mask_penalties_sharded`` and
    cached by tuple identity so ``BannedTokenBuffer`` stays on its O(B) zero-H2D uniform path.
    """
    if not bt:
        return _UNIFIED_EMPTY_BANNED
    key = bt if type(bt) is tuple else tuple(int(t) for t in bt)
    if len(key) >= _UNIFIED_BANNED_PAD_LEN:
        return key
    cached = _UNIFIED_BANNED_PAD_CACHE.get(key)
    if cached is not None:
        return cached
    padded = key + (-1,) * (_UNIFIED_BANNED_PAD_LEN - len(key))
    if len(_UNIFIED_BANNED_PAD_CACHE) >= _UNIFIED_BANNED_PAD_CACHE_MAX:
        _UNIFIED_BANNED_PAD_CACHE.clear()
    _UNIFIED_BANNED_PAD_CACHE[key] = padded
    return padded


@lru_cache(maxsize=512)
def _greedy_topk1_sampling(sp: SamplingParams) -> SamplingParams:
    """Return a cached SamplingParams clone with ``top_k=1`` for bit-exact greedy via filtered kernel."""
    return SamplingParams(
        temperature=sp.temperature,
        top_k=1,
        top_p=1.0,
        repetition_penalty=sp.repetition_penalty,
        presence_penalty=sp.presence_penalty,
        frequency_penalty=sp.frequency_penalty,
        seed=sp.seed,
        eos_token=sp.eos_token,
        stop_token_ids=sp.stop_token_ids,
    )


class _UnifiedSlotStateProxy:
    """Zero-mutation lightweight view over ``SlotState`` for unified CUDA Graph variant keys."""

    __slots__ = ("_base", "sampling", "banned_tokens", "grammar_matcher", "min_p")

    def __init__(
        self,
        base: SlotState,
        *,
        sampling: SamplingParams | None = None,
        banned_tokens: tuple[int, ...] | None = None,
        draft: bool = False,
        min_p: float | None = None,
    ) -> None:
        self._base = base
        self.min_p = base.min_p if min_p is None else min_p
        self.grammar_matcher = (
            None if draft and not base.is_grammar_active() else base.grammar_matcher
        )
        self.sampling = base.sampling if sampling is None else sampling
        self.banned_tokens = base.banned_tokens if banned_tokens is None else banned_tokens

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    # These predicates run on every row, including inactive grammar rows.
    # Delegate directly so they see live cursors without a failed attribute lookup.
    def dynamic_banned_tokens(self, extra_generated=()):
        return self._base.dynamic_banned_tokens(extra_generated)

    def is_grammar_active(self, extra_generated=()):
        return self._base.is_grammar_active(extra_generated)

    def is_constraint_active(self, extra_generated=()):
        return self._base.is_constraint_active(extra_generated)

    def needs_trigger_preview(self, width):
        return self._base.needs_trigger_preview(width)

    def effective_verify_guard_token(self):
        return self._base.effective_verify_guard_token()


class _ZeroEngramStaging:
    """Zero-byte dummy staging object paired with a 0-token ``StepEngramRef`` (mask=False no-op)."""

    __slots__ = ("_buf",)

    def __init__(self) -> None:
        self._buf = torch.zeros((1,), dtype=torch.uint8)

    def uint8_tensor(self) -> torch.Tensor:
        return self._buf


def _unify_draft_slot_states(
    slot_states: list[SlotState], *, unified: bool = True, shared_host: bool = False
) -> list[Any]:
    """Expose active matchers to Draft and keep pending triggers on Verify."""
    pad = unified and all(
        len(st.banned_tokens) < _UNIFIED_BANNED_PAD_LEN for st in slot_states
    )
    # Shared publication also needs inactive matchers for trigger previews.
    if not pad and (
        shared_host
        or not any(
            st.grammar_matcher is not None and not st.is_grammar_active()
            for st in slot_states
        )
    ):
        return slot_states
    return [
        _UnifiedSlotStateProxy(
            st,
            banned_tokens=_unify_banned_tuple(st.banned_tokens) if pad else None,
            draft=not shared_host,
        )
        if pad or st.grammar_matcher is not None else st
        for st in slot_states
    ]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _reject_overlap(trace: _StepBubbleToken | None, reason: str) -> bool:
    if trace is not None:
        trace.metrics["overlap_reject_reason"] = reason
    return False


def _fused_spec_controls_supported(st: SlotState, spec_k: int) -> bool:
    """A fused round can stop at one guard but cannot roll out grammar masks."""
    return not (
        st.is_constraint_active()
        or (st.constraint is not None and st.constraint.get("fallback") is not None)
        or st.effective_verify_guard_token() == -2
        or (
            st.in_thinking and st.thinking_budget is not None
            and st.thinking_tokens_used + spec_k + 1 >= st.thinking_budget
        )
    )


def _commit_verify_prefix(
    st: SlotState, tokens: list[int], kernel_fired=False, *, masked=False
):
    """Commit through the first control boundary, including unguarded triggers."""
    if not kernel_fired and st.try_commit_verify_block(tokens):
        return tokens, None, False
    # A fault publishes the original cursor and no tokens, including before a gate.
    if any(tok < 0 for tok in tokens):
        return [], None, False
    emitted = []
    pending = not st.is_constraint_active()
    gate_state = st.control_gate_state
    for tok in tokens:
        st.generated += 1
        st.record_generated_token(
            tok, masked_tail=masked and len(emitted) + 1 == len(tokens)
        )
        emitted.append(tok)
        finish = st.check_finish_after_token(tok)
        fired = st.control_gate_state != gate_state or (
            pending and st.is_constraint_active()
        )
        if fired or finish is not None:
            return emitted, finish, fired
    return emitted, None, False


def _ensure_vllm_distributed(rank: int, tp_size: int) -> None:
    import torch.distributed as dist

    from vllm.distributed.parallel_state import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )

    if model_parallel_is_initialized():
        return

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        master_port = os.environ.get("MASTER_PORT")
        if master_port is None:
            master_port = str(_find_free_port())
        init_method = f"tcp://{master_addr}:{master_port}"
        init_distributed_environment(
            world_size=tp_size,
            rank=rank,
            distributed_init_method=init_method,
            local_rank=rank,
            backend=backend,
        )
    initialize_model_parallel(tensor_model_parallel_size=tp_size)
    # This fixed group replaces all ranks together. Blocking MQ setup waits
    # for every reader to map the ring before the creator retires its name.
    broadcaster = get_tp_group().mq_broadcaster
    if broadcaster is not None and broadcaster.buffer is not None:
        if hasattr(broadcaster.buffer, "unlink"):
            broadcaster.buffer.unlink()
        elif getattr(broadcaster.buffer, "is_creator", False):
            broadcaster.buffer.shared_memory.unlink()
            broadcaster.buffer.is_creator = False


def _build_minimal_vllm_config(
    model_path: str,
    cfg: DeepSeekV41Config,
    *,
    tp_size: int,
    max_seqs: int,
    max_batch_tokens: int,
) -> Any:
    """Construct a minimal VllmConfig for FP8 layers without launching EngineCore."""
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        CompilationMode,
        DeviceConfig,
        LoadConfig,
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config

    model_config = ModelConfig(
        model=model_path,
        tokenizer=model_path,
        tokenizer_mode="auto",
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=cfg.max_position_embeddings,
        enforce_eager=True,
    )
    quant_dict = getattr(model_config.hf_config, "quantization_config", None) or {}
    if not quant_dict:
        text_cfg = getattr(model_config.hf_config, "text_config", None)
        quant_dict = getattr(text_cfg, "quantization_config", None) or {}
    quant_config = DeepseekV4FP8Config.from_config(quant_dict)

    parallel_config = ParallelConfig(tensor_parallel_size=tp_size)
    cache_config = CacheConfig(
        block_size=cfg.page_tokens,
        gpu_memory_utilization=0.9,
        cache_dtype="nvfp4_ds_mla",
    )
    scheduler_config = SchedulerConfig(
        max_num_batched_tokens=max_batch_tokens,
        max_num_seqs=max_seqs,
        max_model_len=cfg.max_position_embeddings,
        is_encoder_decoder=False,
    )
    compilation_config = CompilationConfig(mode=CompilationMode.NONE)
    device_config = DeviceConfig(device="cuda" if torch.cuda.is_available() else "cpu")
    load_config = LoadConfig(load_format="auto")

    return VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        scheduler_config=scheduler_config,
        device_config=device_config,
        load_config=load_config,
        quant_config=quant_config,
        compilation_config=compilation_config,
    )


def _sample_from_logits(
    logits: torch.Tensor,
    sampling: SamplingParams | SlotState,
    rng_stream: int,
) -> tuple[int, int]:
    """Sample a single token from 1D ``logits`` and return ``(token_id, next_rng_stream)``."""
    return sample_from_logits(logits, sampling, rng_stream)


def _member_engram_token_len(member: StepMember) -> int:
    if member.input_source == InputSource.TOKENS:
        return int(member.tokens_len)
    if member.input_source == InputSource.USE_LAST_SAMPLED:
        return 1
    if member.input_source == InputSource.USE_DRAFT_BUFFER:
        return int(member.spec_width) + 1
    return 0


def _build_engram_row_indices(
    engram_ref: StepEngramRef | None,
    *,
    ordered_spans: list[tuple[int, int, int, int]],
    total_acquired_tokens: int,
    total_all_tokens: int,
    total_valid_tokens: int,
) -> list[int] | None:
    """Compute source Engram row indices matching reordered/filtered members.

    Each tuple in ``ordered_spans`` is ``(acq_start, all_start, valid_start, qlen)``.
    Performs an O(B) identity check before materializing any O(T) index list.
    """
    if engram_ref is None or engram_ref.num_tokens == 0:
        return None
    if engram_ref.num_tokens == total_acquired_tokens:
        col = 0
    elif engram_ref.num_tokens == total_all_tokens:
        col = 1
    elif engram_ref.num_tokens == total_valid_tokens:
        col = 2
    else:
        raise ValueError(
            f"StepEngramRef num_tokens={engram_ref.num_tokens} does not match step token "
            f"counts (acquired={total_acquired_tokens}, all={total_all_tokens}, valid={total_valid_tokens})"
        )

    expected = 0
    is_identity = True
    for span in ordered_spans:
        if span[col] != expected:
            is_identity = False
            break
        expected += span[3]
    if is_identity and expected == engram_ref.num_tokens:
        return None

    indices: list[int] = []
    for span in ordered_spans:
        start = span[col]
        qlen = span[3]
        indices.extend(range(start, start + qlen))
    return indices


@dataclass(slots=True)
class _DraftPreparation:
    """Immutable request columns for a single pending Verify successor."""

    states: list[SlotState]
    refs: list[Any]
    slots: list[int]
    widths: list[int]
    temperatures: list[float]
    draft_temperatures: list[float]
    bucket: int | None
    captured_width: int | None

    def matches(self, entries) -> bool:
        # Validation may skip terminal members or see a new slot generation.
        if len(entries) != len(self.states):
            return False
        for i, (_, member, state, _) in enumerate(entries):
            if (
                state is not self.states[i]
                or state.ref != self.refs[i]
                or state.finished
                or member.slot != self.slots[i]
                or member.spec_width != self.widths[i]
                or state.sampling.temperature != self.temperatures[i]
                or (0.0 if state.draft_greedy else self.temperatures[i])
                != self.draft_temperatures[i]
            ):
                return False
        return True


@dataclass
class PendingStepHandle:
    """In-flight async step handle for Depth-2 inter-step GPU/CPU overlap."""

    step: StepBatch
    active_slots: frozenset[int]
    d2h_event: torch.cuda.Event | None
    finalize: Callable[[], list[MemberResult]]
    result: list[MemberResult] | None = None
    requires_tp_confirm: bool = False
    d2h_ready: bool = False


_PREFILL_MODES = (ExecMode.PREFILL, ExecMode.CHUNKED_PREFILL)

# GPU gather replaces both the anchor and the tail. These shared rows carry
# only geometry until the paired Draft retires.
_GPU_VERIFY_ROWS = tuple([0] * (k + 1) for k in range(ops.MAX_VERIFY_SPEC_TOKENS + 1))


class _PrefillStaging:
    """Host storage owned by one ticket until its completion callback returns."""

    def __init__(self, capacity: int, *, pin_memory: bool) -> None:
        self.capacity = int(capacity)
        self._pin_memory = bool(pin_memory)
        self.tokens = torch.empty(capacity, dtype=torch.int32, pin_memory=pin_memory)
        self.temps = torch.empty(capacity, dtype=torch.float32, pin_memory=pin_memory)
        self.scores: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._score_lp_pool: torch.Tensor | None = None
        self._score_id_pool: torch.Tensor | None = None
        self.in_flight = False

    def _ensure_score_pools(self, width: int, *, pin: bool) -> tuple[torch.Tensor, torch.Tensor]:
        need_w = max(width, 16)
        if (
            self._score_lp_pool is None
            or self._score_id_pool is None
            or self._score_lp_pool.shape[1] < need_w
        ):
            cap_w = max(
                need_w,
                (self._score_lp_pool.shape[1] * 2) if self._score_lp_pool is not None else 0,
            )
            use_pin = bool(pin and self._pin_memory)
            self._score_lp_pool = torch.empty(
                (self.capacity, cap_w), dtype=torch.float32, pin_memory=use_pin
            )
            self._score_id_pool = torch.empty(
                (self.capacity, cap_w), dtype=torch.int64, pin_memory=use_pin
            )
        return self._score_lp_pool, self._score_id_pool

    def stage_custom(
        self,
        row: int,
        logits: torch.Tensor,
        st: SlotState,
        top_k: int | None,
        *,
        score_logits: torch.Tensor | None = None,
        skip_grammar: bool = False,
    ) -> torch.Tensor:
        """Match single-row sampling and score the original logits."""
        probs = compute_sampling_probs(logits, st, skip_grammar=skip_grammar)
        st.rng_stream = advance_rng_stream(st.rng_stream)
        if st.sampling.temperature <= 0 or st.sampling.top_k == 1:
            token = draw_or_empty(probs, None)
        else:
            gen = torch.Generator(device=probs.device)
            gen.manual_seed(st.rng_stream & 0x7FFFFFFFFFFFFFFF)
            token = draw_or_empty(probs, gen)
        token_i32 = token.int()
        self.tokens[row : row + 1].copy_(token_i32, non_blocking=True)
        if top_k is not None:
            lp = (
                score_logits if score_logits is not None else logits
            ).float().log_softmax(dim=-1)
            k = min(max(0, top_k), lp.numel())
            values, ids = lp.topk(k)
            chosen = lp.index_select(0, token.clamp_min(0))
            values = torch.cat((chosen, values))
            if 0 <= row < self.capacity:
                lp_pool, id_pool = self._ensure_score_pools(
                    int(values.numel()), pin=lp.is_cuda
                )
                host_lp = lp_pool[row, : int(values.numel())]
                host_ids = id_pool[row, : int(ids.numel())]
            else:
                host_lp = torch.empty_like(values, device="cpu", pin_memory=lp.is_cuda)
                host_ids = torch.empty_like(ids, device="cpu", pin_memory=lp.is_cuda)
            host_lp.copy_(values, non_blocking=True)
            host_ids.copy_(ids, non_blocking=True)
            self.scores[row] = host_lp, host_ids
        return token_i32

    def unpack(
        self,
        indices: list[int],
        sampled_by_req: dict[int, int],
        logprobs_by_req: dict[int, tuple[int, TokenLogprob]],
    ) -> None:
        for row, token in enumerate(self.tokens[: len(indices)].tolist()):
            req = indices[row]
            sampled_by_req[req] = token
            if row in self.scores:
                host_lp, host_ids = self.scores[row]
                chosen, *values = host_lp.tolist()
                tops = list(zip(host_ids.tolist(), values, strict=True))
                logprobs_by_req[req] = len(tops), TokenLogprob(chosen, tops)


class DeepSeekV41KeelEngine(DeepSeekContract):
    """Standalone Keel Slave Engine executing DeepSeek V4.1 (FP8 + FP4 KV + Keel SWA).

    Master owns ``mla_latent`` (KindId 0, NVFP4), ``index_k`` (KindId 1, MXFP4), and
    ``swa_state`` (KindId 2, Handoff snapshots). This engine holds only bounded-concurrency
    ``max_seqs`` SWA working rings and C2 compressor rings on device.
    """

    def __init__(
        self,
        *,
        model_path: str | None = None,
        config: DeepSeekV41Config | None = None,
        rank: int = 0,
        tp_size: int = 1,
        max_seqs: int = 64,
        max_batch_tokens: int = 4096,
        page_tokens: int = 64,
        enable_draft: bool = True,
        enable_vision: bool = False,
        elastic_symmetric_vision: bool | None = None,
        elastic_initial_role: str | None = None,
        prefill_max_rows: int | None = None,
        decode_max_rows: int | None = None,
        prefill_max_members: int | None = None,
        decode_max_members: int | None = None,
        max_vision_cache_bytes: int = 5 * 1024 * 1024 * 1024,
        scratch_reserve_bytes: int = _DEFAULT_SCRATCH_RESERVE_BYTES,
        available_kv_bytes: int | None = None,
        model_id: str | None = None,
        dry_run: bool = False,
        device: str | torch.device | None = None,
        prefill_late_prune_tail: int | None = DEFAULT_PREFILL_LATE_TAIL_TOKENS,
        enable_cuda_graph: bool = False,
        adaptive_spec_widths: list[list[int]] | None = None,
        prefill_bf16_attn_proj: bool = False,
        reusable_frontier: bool | None = None,
        truncation_policy: str = "frontier_v1",
        idle_gpu_utilization: float | None = None,
        stalled_slot_resume_delay_s: float = DEFAULT_STALLED_SLOT_RESUME_DELAY_S,
        freeze_static_heap: bool = False,
        role_vmm: RoleVmmManager | None = None,
    ) -> None:
        self._freeze_static_heap = freeze_static_heap and not dry_run
        self._worker_gc: WorkerGC | None = None
        self._local_tracer: _StepBubbleTracer | None = None
        self._heap_frozen = False
        if config is None and model_path is None:
            raise ValueError("Either model_path or config must be provided")
        self.model_path = str(model_path) if model_path is not None else None
        self._snapshot = ""
        if model_path and not dry_run:
            root = Path(model_path).resolve()
            digest = hashlib.sha256()
            for name in ("config.json", "model.safetensors.index.json"):
                path = root / name
                if path.is_file():
                    digest.update(path.read_bytes())
            for shard in sorted(root.glob("*.safetensors")):
                meta = shard.stat()
                digest.update(
                    f"{shard.name}:{meta.st_size}:{meta.st_mtime_ns};".encode()
                )
            self._snapshot = digest.hexdigest()
        self._explicit_config = config
        self.rank = int(rank)
        self.tp_size = int(tp_size)
        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available() and not dry_run:
            self.device = torch.device(f"cuda:{self.rank}")
        else:
            self.device = torch.device("cpu")
        symmetric = _env_enabled("KEEL_DEEPSEEK_V41_ELASTIC_PD", default=False)
        self.vmm = role_vmm or GraphVmmManager(
            self.device,
            enabled=symmetric and self.device.type == "cuda" and not dry_run
            and _env_enabled("KEEL_DEEPSEEK_V41_VMM_OFFLOAD"),
        )
        self.elastic_initial_role = elastic_initial_role or os.getenv(
            "KEEL_DEEPSEEK_V41_ELASTIC_INITIAL_ROLE"
        )
        self.max_seqs = int(max_seqs)
        self.max_batch_tokens = int(max_batch_tokens)
        self._role_limits = {}
        if self.vmm.enabled:
            for limit in (prefill_max_rows, decode_max_rows,
                          prefill_max_members, decode_max_members):
                if limit is not None and (type(limit) is not int or limit <= 0):
                    raise ValueError("role limits must be positive integers")
            if elastic_symmetric_vision is None:
                path = Path(model_path) / "config.json" if model_path else None
                raw = json.loads(path.read_text()) if path and path.is_file() else {}
                elastic_symmetric_vision = _env_enabled(
                    "KEEL_DEEPSEEK_V41_ELASTIC_SYMMETRIC_VISION",
                    default=bool(raw.get("vision_dim") or raw.get("vision_config")),
                )
            enable_vision = enable_vision or elastic_symmetric_vision
            if enable_vision and max_vision_cache_bytes == 0:
                max_vision_cache_bytes = 5 << 30
            self._role_limits = {
                "produce": (
                    int(prefill_max_rows or max(16384, max_batch_tokens)),
                    int(prefill_max_members or max_seqs),
                ),
                "consume": (
                    int(decode_max_rows or min(2048, max_batch_tokens)),
                    int(decode_max_members or max_seqs),
                ),
            }
            self.max_batch_tokens = max(x[0] for x in self._role_limits.values())
            self.max_seqs = max(x[1] for x in self._role_limits.values())
        self.page_tokens = int(page_tokens)
        self.enable_draft = bool(enable_draft)
        self.truncation_policy = str(truncation_policy)
        # Frontier reuse is supported for both draft-enabled (Early+Late+Draft) and
        # no-draft (Early+Late) topologies; keep optional frontier enablement separate
        # from the truncation_policy storage compatibility version.
        if reusable_frontier is not None:
            self.reusable_frontier = bool(reusable_frontier)
        else:
            self.reusable_frontier = (
                os.environ.get("KEEL_DEEPSEEK_V41_REUSABLE_FRONTIER") == "1"
            )
        self.enable_vision = bool(enable_vision)
        self.max_vision_cache_bytes = int(max_vision_cache_bytes)
        self.scratch_reserve_bytes = int(scratch_reserve_bytes)
        self._configured_available_kv_bytes = (
            int(available_kv_bytes) if available_kv_bytes is not None else None
        )
        self._min_prepare_headroom = self.scratch_reserve_bytes
        if self.enable_vision:
            self._min_prepare_headroom = max(
                self.scratch_reserve_bytes, _VISION_MIN_HEADROOM_BYTES
            )
            if self._configured_available_kv_bytes is not None and not self.vmm.enabled:
                self._configured_available_kv_bytes = min(
                    self._configured_available_kv_bytes, _VISION_KV_CAP_BYTES
                )
        self._model_id_override = model_id
        self.dry_run = bool(dry_run)
        self.prefill_late_prune_tail = prefill_late_prune_tail
        self.enable_cuda_graph = bool(enable_cuda_graph)
        self.adaptive_spec_widths = adaptive_spec_widths
        self._capture_requirements = {}
        self.prefill_bf16_attn_proj = bool(prefill_bf16_attn_proj)
        self.idle_gpu_utilization = validate_idle_gpu_utilization(idle_gpu_utilization)
        self.slots = HybridGrammarSlots(self.max_seqs)
        self._gpu_idle = KeelIdleGpuController(
            device=None if self.dry_run else self.device,
            target_utilization=self.idle_gpu_utilization,
            stalled_slot_resume_delay_s=stalled_slot_resume_delay_s,
            has_active_slots=self.slots.__len__,
        )
        self._idle_gate = self._gpu_idle if self._gpu_idle.enabled else None

        self.cfg: DeepSeekV41Config | None = config
        self.workspace: DeepSeekV41Workspace | None = None
        self.meta_builder: DeepSeekV41StepMetadataBuilder | None = None
        self.model: Any = None
        self.mtp_executor: MtpDraftExecutor | None = None
        self.verify_executor: SpecVerifyExecutor | None = None
        self.cuda_graph_runner = CudaGraphBucketRunner(
            self.device, rank=self.rank, tp_size=self.tp_size, vmm=self.vmm
        )
        self._hx_handle: int = -1
        self._markov_hx_handle: int = -1
        self._mhc_comm_handle: int = -1
        self._vision_p2p_dma_handle: int = -1
        self._engram_p2p_dma_handle: int = -1
        self._vllm_config: Any = None
        self.grammar_manager: GrammarManager | None = None
        self._shared_grammar_seq = 0
        self._mask_ring: VerifyMaskRing | None = None
        self._grammar_init_attempted: bool = False
        self._attached_pools: dict[int, AttachedKvPool] = {}
        self._pool_by_kind: dict[int, int] = {}
        self._aux_buffers: dict[int, tuple[AuxBufferAttach, AuxSharedBufferMapping]] = {}
        self._record272_layer_bufs: dict[int, tuple[int, AuxSharedBufferMapping]] = {}
        self._vision_dry_run: KeelDeepSeekV41Vision | None = None
        self._engram_steps_consumed: int = 0
        self._engram_last_tokens: int = 0
        self._engram_last_active_mask_sum: int = 0
        self._engram_last_rows_sum: float = 0.0
        self._vision_spans_injected: int = 0
        self._resident_weights = 0
        self._prepared: bool = False
        self._mapping_generation = 0
        self._prepared_mapping = -1
        self._excluded_extents = {}
        self._loaded: bool = False
        self._closed: bool = False
        # Track clean slots to avoid redundant ReleaseOp + AcquireOp resets.
        self._slot_clean: list[bool] = [True] * self.max_seqs
        # Track GPU-resident lookahead & draft validity per slot for async Depth-2 overlap.
        self._slot_gpu_last_sampled: list[bool] = [False] * self.max_seqs
        self._slot_gpu_draft_valid: list[bool] = [False] * self.max_seqs
        # Pre-allocated pinned D2H output buffer for eager fast sampling.
        self._pin_eager_tokens_out: torch.Tensor | None = None
        self._pin_f32_temps: torch.Tensor | None = None
        self._prefill_staging: list[_PrefillStaging | None] = [None, None]
        self._prefill_lane = 0
        self._pending_prefills: list[PendingStepHandle] = []
        self._decode_filter_aux_bufs = self.cuda_graph_runner.decode_filter_aux
        self._eager_filter_aux: dict[Any, _VerifyFilterAuxBuffers] = {}
        self._decode_preprocess_ws: NativePreprocessWorkspace | None = None
        self._ev_decode_trunk_done: torch.cuda.Event | None = (
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
        )
        self._ev_decode_draft_seed_done: torch.cuda.Event | None = (
            torch.cuda.Event(enable_timing=False) if self.device.type == "cuda" else None
        )
        self._decode_rec272_rows_buf: torch.Tensor | None = None
        self._decode_rec272_mask_buf: torch.Tensor | None = None
        self._cached_trunk_norm_model_id: int = -1
        self._cached_trunk_supports_norm_flag: bool = False
        self._vision_prepare_accepts_lru_flag: bool | None = None
        self._last_capture_audit: dict[str, Any] = {}
        self._unified_engram_graphs: bool = False
        self._zero_engram_staging: _ZeroEngramStaging | None = None
        self._zero_engram_ref: StepEngramRef | None = None
        self._prefill_warmed: bool = False
        self._last_async_draft_count: int = 0
        self._last_async_verify_count: int = 0
        self._last_async_fused_count: int = 0
        self._last_async_prev_max_rows: int = 0
        self._last_async_verify_constraint_plan_updated: bool = False
        self._allow_zero_sync_async_step: bool = False
        self._verify_require_gpu_draft_cg: bool = False
        self._draft_require_gpu_verify_cg: bool = False
        self._fused_require_gpu_prev_cg: bool = False
        self._overlapped_draft_slots: set[int] = set()
        self._prepared_draft: _DraftPreparation | None = None
        self._verify_invalidated_draft_slots: set[int] = set()
        self._overlapped_fused_slots: set[int] = set()
        self._fused_invalidated_slots: set[int] = set()
        self._fused_spec_engram_coord: FusedSpecEngramCoordinator | None = None
        self._fused_spec_cg_replays: int = 0
        self._fused_spec_fallbacks: int = 0
        self._last_zero_sync_overlaps: int = 0
        self._pipe_pending: Any = None
        self._pipe_idle_held: bool = False
        self._last_pending_handle: PendingStepHandle | None = None

    @property
    def _cg_capture_count(self) -> int:
        """Cumulative captures for the TP tracer, independent of graph residency."""
        stage = getattr(self.model, "_stage2_graph_runner", None)
        total = self.cuda_graph_runner.capture_count + getattr(stage, "capture_count", 0)
        if isinstance(self.vmm, GraphVmmManager):
            vision = self.vmm.vision_counters
            total += vision.startup_capture_count + vision.runtime_capture_count
        return total

    def _graph_family_stats(self) -> dict[str, Any]:
        return graph_family_stats(
            self.cuda_graph_runner,
            getattr(self.model, "_stage2_graph_runner", None),
            getattr(self._vision_module(), "_fast_runner", None),
            self._fused_spec_fallbacks,
        )

    @property
    def runtime_cg_captures(self) -> int:
        return self.cuda_graph_runner.runtime_cg_captures

    @property
    def eager_decode_fallbacks(self) -> int:
        return self.cuda_graph_runner.eager_decode_fallbacks

    @property
    def precapture_cg_captures(self) -> int:
        return self.cuda_graph_runner.precapture_cg_captures

    def _get_zero_engram_inputs(self) -> tuple[StepEngramRef, Any]:
        """Return a reusable 0-token StepEngramRef + dummy staging (mask=False bit-exact no-op)."""
        assert self.cfg is not None
        if self._zero_engram_staging is None:
            self._zero_engram_staging = _ZeroEngramStaging()
        if self._zero_engram_ref is None:
            engram_ctrl = getattr(self.model, "engram", None) if self.model is not None else None
            n_cols = int(getattr(engram_ctrl, "n_hash_cols", 0)) if engram_ctrl is not None else 0
            h_dim = int(getattr(engram_ctrl, "head_dim", 256)) if engram_ctrl is not None else 256
            self._zero_engram_ref = StepEngramRef(
                format=0,
                buf_id=0,
                num_layers=len(self.cfg.engram_layer_ids),
                n_hash_cols=n_cols,
                head_dim=h_dim,
                num_tokens=0,
                rows_offset=0,
                rows_byte_len=0,
                mask_offset=0,
                mask_byte_len=0,
            )
        return self._zero_engram_ref, self._zero_engram_staging

    def _measure_model_weight_bytes(self) -> int:
        """Sum unique CUDA storage bytes owned by ``self.model`` (params, buffers, packed B1/FP8 weights)."""
        if self.model is None or self.device.type != "cuda":
            return 0
        ws_ptrs: set[int] = set()
        if self.workspace is not None:
            for val in self.workspace.__dict__.values():
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    ws_ptrs.add(val.untyped_storage().data_ptr())
                elif isinstance(val, dict):
                    for tv in val.values():
                        if isinstance(tv, torch.Tensor) and tv.is_cuda:
                            ws_ptrs.add(tv.untyped_storage().data_ptr())
        seen_storages: set[int] = set()
        seen_objs: set[int] = set()
        total = 0

        def _visit(obj: Any, depth: int = 0) -> None:
            nonlocal total
            if obj is None or depth > 6:
                return
            if isinstance(obj, torch.Tensor):
                if obj.is_cuda:
                    st = obj.untyped_storage()
                    ptr = st.data_ptr()
                    if ptr and ptr not in seen_storages and ptr not in ws_ptrs:
                        seen_storages.add(ptr)
                        total += int(st.nbytes())
                return
            oid = id(obj)
            if oid in seen_objs:
                return
            seen_objs.add(oid)
            if isinstance(obj, torch.nn.Module):
                for p in obj._parameters.values():
                    _visit(p, depth + 1)
                for b in obj._buffers.values():
                    _visit(b, depth + 1)
                for k, v in obj.__dict__.items():
                    if k in ("_parameters", "_buffers", "_modules", "workspace", "_workspace"):
                        continue
                    _visit(v, depth + 1)
                for m in obj._modules.values():
                    _visit(m, depth + 1)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    _visit(item, depth + 1)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _visit(item, depth + 1)

        _visit(self.model)
        return total

    def _resolve_engram_meta_path(self) -> Path | None:
        raw = env_str("KEEL_DEEPSEEK_V41_ENGRAM_META")
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
        if self.model_path:
            p = Path(self.model_path) / "engram_meta.json"
            if p.is_file():
                return p
        return None

    def _should_advertise_engram_async_worker(self) -> bool:
        """Return True when ``engram_async_worker`` should be advertised in capabilities."""
        raw = env_str("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER").lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        if self.cfg is None or not self.cfg.engram_layer_ids:
            return False
        engram_raw = self.cfg.engram_raw_config or {}
        head_dim = int(engram_raw.get("engram_head_dim", 256))
        if head_dim != 256:
            return False
        if not self.dry_run and self._resolve_engram_meta_path() is None:
            return False
        try:
            from .engram import KeelEngramController, Record272ShmLookup

            return Record272ShmLookup is not None and hasattr(
                KeelEngramController, "begin_async_record272_step"
            )
        except Exception:
            return False

    def _try_attach_record272_lookup(self) -> bool:
        """Attach exported Record272 SHM tables to the Engram controller when complete."""
        engram_ctrl = getattr(self.model, "engram", None) if self.model is not None else None
        if engram_ctrl is None or not getattr(engram_ctrl, "enabled", False):
            return False
        if engram_ctrl.has_record272_lookup:
            return True
        layer_ids = tuple(int(lid) for lid in getattr(engram_ctrl, "layer_ids", ()))
        if not layer_ids or not all(lid in self._record272_layer_bufs for lid in layer_ids):
            return False
        meta_path = self._resolve_engram_meta_path()
        if meta_path is None:
            return False
        try:
            from .engram import (
                Record272Hasher,
                Record272LayoutConfig,
                Record272ShmLookup,
            )

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cfg = Record272LayoutConfig(
                layer_ids=tuple(int(x) for x in meta["layer_ids"]),
                num_embeddings=tuple(int(x) for x in meta["num_embeddings"]),
                max_ngram_size=int(meta["max_ngram_size"]),
                n_heads=int(meta["n_heads"]),
                head_dim=int(meta["head_dim"]),
                engram_vocab_size=int(meta["engram_vocab_size"]),
                compressed_vocab_size=int(meta["compressed_vocab_size"]),
                pad_token_id=int(meta["pad_token_id"]),
                token_map=tuple(int(x) for x in meta["token_map"]),
                dead_token_ids=tuple(int(x) for x in meta.get("dead_token_ids", ())),
                multipliers=(
                    tuple(tuple(int(v) for v in row) for row in meta["multipliers"])
                    if meta.get("multipliers")
                    else None
                ),
            )
            ordered_bufs = [self._record272_layer_bufs[lid][1] for lid in cfg.layer_ids]
            lookup = Record272ShmLookup(Record272Hasher(cfg), ordered_bufs)
            engram_ctrl.attach_record272_lookup(lookup)
            logger.info(
                "Attached worker-local Record272 SHM lookup for Engram layers %s (%s)",
                cfg.layer_ids,
                meta_path,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to attach Record272 SHM lookup: %s", exc)
            return False

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> DeepSeekV41KeelEngine:
        return cls(
            model_path=kwargs.get("model_path"),
            freeze_static_heap=bool(kwargs.get("freeze_static_heap", False)),
            config=kwargs.get("config"),
            rank=int(kwargs.get("rank", 0)),
            tp_size=int(kwargs.get("tp_size", 1)),
            max_seqs=int(kwargs.get("max_seqs", 64)),
            max_batch_tokens=int(kwargs.get("max_batch_tokens", 4096)),
            page_tokens=int(kwargs.get("page_tokens", 64)),
            enable_draft=bool(kwargs.get("enable_draft", True)),
            enable_vision=bool(kwargs.get("enable_vision", False)),
            elastic_symmetric_vision=kwargs.get("elastic_symmetric_vision"),
            elastic_initial_role=kwargs.get("elastic_initial_role"),
            prefill_max_rows=kwargs.get("prefill_max_rows"),
            decode_max_rows=kwargs.get("decode_max_rows"),
            prefill_max_members=kwargs.get("prefill_max_members"),
            decode_max_members=kwargs.get("decode_max_members"),
            max_vision_cache_bytes=int(
                kwargs.get("max_vision_cache_bytes", 5 * 1024 * 1024 * 1024)
            ),
            scratch_reserve_bytes=int(
                kwargs.get("scratch_reserve_bytes", _DEFAULT_SCRATCH_RESERVE_BYTES)
            ),
            available_kv_bytes=kwargs.get("available_kv_bytes"),
            model_id=kwargs.get("model_id"),
            dry_run=bool(kwargs.get("dry_run", False)),
            device=kwargs.get("device"),
            prefill_late_prune_tail=kwargs.get(
                "prefill_late_prune_tail", DEFAULT_PREFILL_LATE_TAIL_TOKENS
            ),
            enable_cuda_graph=bool(kwargs.get("enable_cuda_graph", False)),
            adaptive_spec_widths=kwargs.get("adaptive_spec_widths"),
            prefill_bf16_attn_proj=bool(kwargs.get("prefill_bf16_attn_proj", False)),
            idle_gpu_utilization=kwargs.get("idle_gpu_utilization"),
            stalled_slot_resume_delay_s=kwargs.get(
                "stalled_slot_resume_delay_s", DEFAULT_STALLED_SLOT_RESUME_DELAY_S
            ),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _has_shared_grammar_arena(self) -> bool:
        return getattr(getattr(self, "slots", None), "_arena", None) is not None

    def _fill_decode_masks(self, controls, states, *, sparse_cap=0):
        arena = self.slots._arena
        if arena is None or not any(st.constraint is not None for st in states):
            controls.fill_masks(states, manager=self.grammar_manager, sparse_cap=sparse_cap)
            return
        # Only the wire activation state is identical on all ranks. Decode
        # samples one token, so a trigger affects the next submission.
        if not any(st.is_constraint_active() for st in states):
            controls.clear_shared_decode()
            return
        self._shared_grammar_seq += 1
        seq = self._shared_grammar_seq
        batch = self.slots.shared_grammar_batch(seq, [st.ref for st in states])
        try:
            # fill_masks snapshots the lease before scheduling DMA.
            controls.fill_masks(states, shared_batch=batch)
        finally:
            arena.release(seq)

    def _prepare_shared_decode_constraints(
        self,
        states: list[SlotState],
        vocab_begin: int,
        local_w: int,
        req_cap: int,
        rows: int,
    ) -> tuple[FusedSamplingBuffers, bool] | None:
        """Prepare Decode masks via SharedGrammarArena when a TP-shared arena is active."""
        if not self._has_shared_grammar_arena():
            return None
        assert self.cfg is not None
        if self._decode_preprocess_ws is None:
            self._decode_preprocess_ws = NativePreprocessWorkspace(
                self.device, self.cfg.vocab_size
            )
        buf = self._decode_preprocess_ws.ensure_constraints_buf(
            vocab_begin, local_w, req_cap, rows, verify=False
        )
        has_banned = buf.prepare_controls(states, verify=False)
        self._fill_decode_masks(buf, states)
        return buf, has_banned

    def _apply_shared_decode_grammar_mask(
        self,
        sharded_logits: torch.Tensor,
        states: list[SlotState],
        vocab_begin: int,
        local_w: int,
    ) -> bool:
        """Apply SharedGrammarArena bitmasks to local-shard logits before full vocab gather."""
        if not self._has_shared_grammar_arena() or not any(
            st.is_constraint_active() for st in states
        ):
            return False
        prepared = self._prepare_shared_decode_constraints(
            states, vocab_begin, local_w, len(states), sharded_logits.shape[0]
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

    def _ensure_grammar_manager(self) -> GrammarManager | None:
        """Construct the model-local constraint compiler once per engine."""
        if self.grammar_manager is not None:
            return self.grammar_manager
        if self._grammar_init_attempted or self.model_path is None or self.cfg is None:
            return None
        self._grammar_init_attempted = True
        self.grammar_manager = GrammarManager.from_model_dir(
            self.model_path, self.cfg.vocab_size, vocab_type=Vocab
        )
        return self.grammar_manager

    def _constraint_eos_for_graph(self) -> int:
        """Hybrid followers need the same EOS even before their first slot bind."""
        manager = self.grammar_manager
        if (
            manager is None and not self.dry_run and self.model_path
            and (Path(self.model_path) / "tokenizer.json").is_file()
        ):
            manager = self._ensure_grammar_manager()
        return manager.vocab.eos_id if manager is not None else -1

    def load_weights(self) -> None:
        if self._loaded:
            return
        t_lw0 = time.perf_counter()
        prof_enabled = os.environ.get("KEEL_DEEPSEEK_V41_STARTUP_PROFILE", "0").strip() not in (
            "",
            "0",
            "false",
        )

        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            # Touch the CUDA context and wait briefly for idle-power burners
            # to release VRAM ballast before allocating full model weights.
            _ = torch.empty((1,), dtype=torch.uint8, device=self.device)
            if not self.dry_run:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
                    if free_bytes >= int(total_bytes * 0.70):
                        break
                    time.sleep(0.05)

        if self.cfg is None:
            assert self.model_path is not None
            self.cfg = DeepSeekV41Config.from_model_dir(
                self.model_path, page_tokens=self.page_tokens
            )

        # Hybrid followers link their own device Plans. Build the vocabulary
        # tables on every rank before the first Acquire can enter the step loop.
        if (
            not self.dry_run
            and self.model_path
            and (Path(self.model_path) / "tokenizer.json").is_file()
        ):
            manager = self._ensure_grammar_manager()
            if manager is not None:
                manager.warmup(
                    replica_only=self.rank > 0 and self.tp_size > 1
                    and _env_enabled("KEEL_DEEPSEEK_V41_SHARED_GRAMMAR_ARENA", default=True),
                    warm_xgrammar=xgrammar_available(),
                )

        self.workspace = DeepSeekV41Workspace(
            self.cfg,
            max_seqs=self.max_seqs,
            max_batch_tokens=self.max_batch_tokens,
            device=self.device,
            include_draft=self.enable_draft,
        )
        self.meta_builder = DeepSeekV41StepMetadataBuilder(self.cfg, self.workspace)
        if self.device.type == "cuda" and not self.dry_run:
            # Each ticket can stage page selection, both metadata passes,
            # seed indices and sampling inputs. A wrap onto the predecessor's
            # last copy would block host preparation behind its entire trunk.
            builder = self.meta_builder
            extra = max(0, 2 * 6 - builder._pin_ring_size)
            builder._pin_i32_ring.extend([None] * extra)
            builder._pin_i64_ring.extend([None] * extra)
            builder._pin_events.extend(torch.cuda.Event() for _ in range(extra))
            builder._pin_ring_size += extra

        if not self.dry_run:
            assert self.model_path is not None
            # Keep canonical row-major FP8 snapshots for SM90a small-T kernels (T <= 16)
            # while converting the primary MXFP8 linear weights once at load time to
            # contiguous BF16 for deterministic, peak-throughput Hopper cuBLAS GEMM at
            # larger T. Routed MoE experts stay on Mxfp4MoEMethod (HUMMING).
            if (
                self.device.type == "cuda"
                and self.cfg.weight_block_size == (32, 32)
                and self.cfg.expert_dtype == "fp4"
            ):
                os.environ.setdefault(
                    "VLLM_DISABLED_KERNELS",
                    "MarlinMxfp8LinearKernel,HummingMxfp8LinearKernel",
                )
                os.environ.setdefault("VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "1")

            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.utils import (
                process_weights_after_loading,
            )
            from vllm.utils.torch_utils import set_default_torch_dtype
            from vllm.v1.worker.workspace import init_workspace_manager

            from .fast_loader import load_weights_fast
            from .model import KeelDeepSeekV41ForCausalLM

            self._vllm_config = _build_minimal_vllm_config(
                self.model_path,
                self.cfg,
                tp_size=self.tp_size,
                max_seqs=self.max_seqs,
                max_batch_tokens=self.max_batch_tokens,
            )
            self._vllm_config.kernel_config.set_platform_defaults(self._vllm_config)
            self._vllm_config.kernel_config.ir_op_priority.set_default()
            with set_current_vllm_config(self._vllm_config):
                t_dist = time.perf_counter()
                elastic_tp = self.tp_size > 1 and _env_enabled(
                    "KEEL_DEEPSEEK_V41_ELASTIC_PD", default=False
                )
                if elastic_tp:
                    os.environ.setdefault("NCCL_GRAPH_REGISTER", "0")
                _ensure_vllm_distributed(self.rank, self.tp_size)
                if self.tp_size > 1:
                    from vllm.distributed.parallel_state import get_tp_group

                    tp = get_tp_group()
                    # Keep TP capture/reload agreement active without VMM.
                    self.vmm.tp_cpu_group = tp.cpu_group
                    if elastic_tp:
                        active = int(self.vmm.enabled)
                        if self.vmm.tp_min(active) != -self.vmm.tp_min(-active):
                            raise RuntimeError("inconsistent role VMM availability")
                if self.vmm.enabled and elastic_tp:
                    if os.environ["NCCL_GRAPH_REGISTER"] != "0":
                        raise ValueError("role VMM requires NCCL_GRAPH_REGISTER=0")
                    # Keel captures outside VllmConfig's graph runner. Use the
                    # pre-registered copy path for remappable graph inputs.
                    ca_comm = getattr(tp.device_communicator, "ca_comm", None)
                    if ca_comm is not None:
                        ca_comm._capture_registered = False
                init_workspace_manager(self.device)
                t_init = time.perf_counter()
                with set_default_torch_dtype(torch.bfloat16), torch.device(self.device):
                    self.model = KeelDeepSeekV41ForCausalLM(
                        self.cfg,
                        self._vllm_config,
                        workspace=self.workspace,
                        enable_draft=self.enable_draft,
                        enable_vision=self.enable_vision,
                        max_vision_cache_bytes=self.max_vision_cache_bytes,
                        vmm=self.vmm,
                    )
                self.model.eval()
                self.cuda_graph_runner.register_aux_streams(
                    getattr(self.model, "aux_streams", None)
                )
                t_load = time.perf_counter()
                if self.rank == 0:
                    logger.info(
                        "[rank0] model init: %.2fs (dist=%.2fs), loading safetensors...",
                        t_load - t_init,
                        t_init - t_dist,
                    )
                with self._gpu_idle.load_scope():
                    loaded = load_weights_fast(
                        self.model,
                        self.model_path,
                        include_draft=self.enable_draft,
                        include_vision=self.enable_vision,
                        include_confidence_head=self.cfg.enable_confidence_head,
                    )
                if (
                    self.model.draft is not None
                    and hasattr(self.model.draft, "mark_confidence_head_loaded")
                ):
                    self.model.draft.mark_confidence_head_loaded(loaded)
                t_post = time.perf_counter()
                if self.rank == 0:
                    logger.info(
                        "[rank0] load_weights: %.2fs (%d params), running process_weights_after_loading...",
                        t_post - t_load,
                        len(loaded),
                    )
                self.model.snapshot_small_t_fp8_weights()
                process_weights_after_loading(
                    self.model,
                    self._vllm_config.model_config,
                    self.device,
                )
                for lyr in list(self.model.layers) + (
                    list(self.model.draft.layers) if self.model.draft is not None else []
                ):
                    se = getattr(getattr(lyr, "ffn", None), "shared_experts", None)
                    if se is not None and hasattr(se, "prepare_small_t_scales"):
                        se.prepare_small_t_scales()
                if self.prefill_bf16_attn_proj:
                    self.model.prepare_prefill_bf16_attn_proj()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if self.rank == 0:
                    t_done = time.perf_counter()
                    logger.info(
                        "[rank0] process_weights_after_loading: %.2fs",
                        t_done - t_post,
                    )
                    if prof_enabled:
                        logger.info(
                            f"[startup-profile rank0] load_weights: total={t_done-t_lw0:.2f}s "
                            f"pre_dist={t_dist-t_lw0:.2f}s dist={t_init-t_dist:.2f}s "
                            f"model_init={t_load-t_init:.2f}s ckpt={t_post-t_load:.2f}s "
                            f"post_proc={t_done-t_post:.2f}s",
                        )
                self._init_spec_executors()
        elif self.enable_vision:
            from .vision import KeelDeepSeekV41Vision

            vis_kwargs: dict[str, Any] = {
                "device": self.device,
                "max_cache_bytes": self.max_vision_cache_bytes,
                "vmm": self.vmm,
                "dry_run": True,
            }
            try:
                if "allow_lru_eviction" in inspect.signature(KeelDeepSeekV41Vision.__init__).parameters:
                    vis_kwargs["allow_lru_eviction"] = False
            except (TypeError, ValueError):
                pass
            self._vision_dry_run = KeelDeepSeekV41Vision(
                self.cfg,
                None,
                **vis_kwargs,
            )

        # Release transient weight-loading caching-allocator blocks before
        # reporting remaining VRAM / attaching Master's KV pool.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()

        if self.device.type == "cuda" and self.model is not None:
            self._resident_weights = self._measure_model_weight_bytes()
            self._init_hx_exchange()
            self._init_mhc_comm()
            self._init_p2p_dma_comm()
            self._warmup_tp_all_reduce()
            self._prereserve_vllm_moe_workspaces()
            mla_backend = getattr(self.model, "mla_backend", None)
            if mla_backend is not None and hasattr(mla_backend, "prepare"):
                max_vis = max(
                    1024,
                    ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
                    self.cfg.index_topk
                    + self.cfg.sliding_window
                    + ops.DRAFT_BLOCK_SIZE,
                )
                if self.vmm.enabled:
                    # Either family can pin the shared MLA scratch first.
                    max_vis = max(
                        max_vis, 2 * self.cfg.index_topk + 1 + ops.DRAFT_BLOCK_SIZE
                    )
                mla_backend.prepare(
                    max_rows=self.max_batch_tokens,
                    max_visible=max_vis,
                    device=self.device,
                    num_layers=max(40, int(self.cfg.num_hidden_layers)),
                )
            self._get_pin_eager_tokens_out(max(self.max_seqs, 64))
            self._get_pin_f32_temps(max(self.max_seqs, 64))
            if self.mtp_executor and getattr(self.model, "draft", None) is not None:
                self.mtp_executor.prepare(max_seqs=self.max_seqs)
                weights = self.model.draft.markov_w2_weight_shard(
                    self.rank, self.tp_size
                )
                self.mtp_executor._ensure_q_logits_slab(int(weights.shape[0])).zero_()
            self.retire()
            torch.cuda.empty_cache()
        # Keep the serving buffers in the allocator baseline. The thread waits
        # for ACTIVE throughout negotiation, VMM attachment and graph capture.
        if self.grammar_manager is not None:
            self.grammar_manager.finish_warmup()
        self._gpu_idle.reserve()
        self._loaded = True

    _build_continuous_bucket_ladder = staticmethod(
        graph_planner._build_continuous_bucket_ladder
    )
    _default_buckets = graph_planner._default_buckets

    def _has_captured_cuda_graphs(self) -> bool:
        """Return True if Decode/Verify OR Stage-2 Prefill CUDA Graphs are currently captured."""
        return bool(self.cuda_graph_runner._graphs) or (
            self.model is not None
            and hasattr(self.model, "has_stage2_cuda_graphs")
            and bool(self.model.has_stage2_cuda_graphs())
        )

    def _invalidate_cuda_graphs(self) -> None:
        """Clear captured CUDA Graphs and release retired scratch references safely."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
        self.cuda_graph_runner.clear()
        self._eager_filter_aux.clear()
        if self.model is not None and hasattr(self.model, "clear_stage2_cuda_graphs"):
            self.model.clear_stage2_cuda_graphs()
        if self.workspace is not None and hasattr(self.workspace, "clear_retired_scratch"):
            self.workspace.clear_retired_scratch()
        if self.model is not None:
            mla_backend = getattr(self.model, "mla_backend", None)
            if mla_backend is not None and hasattr(mla_backend, "clear_retired_buffers"):
                mla_backend.clear_retired_buffers()
            engram_ctrl = getattr(self.model, "engram", None)
            if engram_ctrl is not None and hasattr(engram_ctrl, "clear_retired_pin_refs"):
                engram_ctrl.clear_retired_pin_refs()
        if self.mtp_executor is not None and hasattr(
            self.mtp_executor, "clear_retired_workspaces"
        ):
            self.mtp_executor.clear_retired_workspaces()

    def bind_region(self, spec: RegionBinding, fds: list[int]) -> None:
        if self.workspace is None:
            close_fds(fds)
            raise RuntimeError("load_weights() must be called before attach_kv_pool()")
        if spec.rank != self.rank:
            close_fds(fds)
            raise ValueError(
                f"Pool {spec.region_id} targets rank {spec.rank}, but this engine is rank {self.rank}"
            )
        if spec.region_id in self._attached_pools:
            close_fds(fds)
            raise ValueError(f"KV pool {spec.region_id} is already attached")
        if elastic_enabled(self.plan):
            if spec.kind in self._pool_by_kind or len(self.slots):
                close_fds(fds)
                raise ValueError("retire slots and unbind the previous KV pool first")
            try:
                self._elastic_idle()
                self.retire()
            except BaseException:
                close_fds(fds)
                raise

        mapping = attach_region_mapping(spec, fds)
        attached = AttachedKvPool(
            spec=spec,
            mapping=mapping,
        )
        try:
            if mapping.is_device and mapping.device_index != (self.device.index or 0):
                raise ValueError("mapped CUDA ordinal differs from selected rank")
            if self.device.type == "cuda":
                if spec.kind == KIND_SWA_STATE:
                    if not isinstance(mapping, SharedHostMapping):
                        raise ValueError("SWA exchange requires a shared host mapping")
                    mapping.map_for_cuda(self.device.index or 0)
                elif not mapping.is_device:
                    raise ValueError("long-range KV must reside on the selected GPU")
            parts = attached.part_tensors()
            if spec.kind == KIND_MLA_LATENT:
                if self._has_captured_cuda_graphs():
                    self._invalidate_cuda_graphs()
                self.workspace.bind_mla_latent_pool(parts)
            elif spec.kind == KIND_INDEX_K:
                if self._has_captured_cuda_graphs():
                    self._invalidate_cuda_graphs()
                self.workspace.bind_index_k_pool(parts)
            elif spec.kind == KIND_SWA_STATE:
                if len(parts) != 1:
                    raise ValueError(f"Expected 1 part for swa_state pool, got {len(parts)}")
                self.workspace.bind_swa_state_pool(parts[0])
            else:
                raise ValueError(f"Unknown DeepSeek V4.1 KV kind id: {spec.kind}")
        except Exception:
            attached.close()
            raise

        self._attached_pools[spec.region_id] = attached
        self._pool_by_kind[spec.kind] = spec.region_id
        if spec.segmented is not None:
            if not mapping.ext_mapped:
                self._excluded_extents[spec.region_id] = (
                    spec.segmented.base_slots, spec.segmented.total_slots, 0
                )
            self._refresh_active_pages()
        self._mapping_generation += 1

    def unbind_region(self, pool_id: int) -> None:
        if (not self._closed and pool_id in self._attached_pools
                and elastic_enabled(self.plan)):
            if len(self.slots):
                raise ValueError("cannot unbind KV with resident slots")
            self._elastic_idle()
            self.retire()
        self._gpu_idle.deactivate()
        attached = self._attached_pools.pop(pool_id, None)
        if attached is None:
            return
        if self._pool_by_kind.get(attached.kind) == pool_id:
            del self._pool_by_kind[attached.kind]
            self._excluded_extents.pop(pool_id, None)
            if self.workspace is not None:
                self._refresh_active_pages()
            self._mapping_generation += 1
            if attached.kind in (KIND_MLA_LATENT, KIND_INDEX_K) and self._has_captured_cuda_graphs():
                # Captured Decode/Verify/Stage-2 graphs bake raw VMM addresses of KV caches;
                # invalidate before unmapping so stale graphs can never replay into unmapped GPU memory.
                self._invalidate_cuda_graphs()
            if self.workspace is not None:
                if attached.kind == KIND_MLA_LATENT:
                    self.workspace.mla_latent_caches.clear()
                elif attached.kind == KIND_INDEX_K:
                    self.workspace.index_k_caches.clear()
                    self.workspace.index_k_envelopes.clear()
                elif attached.kind == KIND_SWA_STATE:
                    self.workspace.swa_state_pool = None
        attached.close()

    def attach_buffer(self, spec: AuxBufferAttach, fd: int) -> None:
        if spec.buffer_id in self._aux_buffers:
            close_fds([fd])
            raise ValueError(f"Auxiliary buffer {spec.buffer_id} is already attached")
        pin = (
            spec.purpose in ("engram-staging", "media-input")
            and self.device.type == "cuda"
        )
        mapping = AuxSharedBufferMapping(
            fd,
            spec.byte_len,
            readonly=not spec.access.write,
            pin_for_cuda=pin,
            close_fd=True,
        )
        self._aux_buffers[spec.buffer_id] = (spec, mapping)
        _rec272_prefix = "engram-table-record272-l"
        if spec.purpose.startswith(_rec272_prefix):
            try:
                lid = int(spec.purpose[len(_rec272_prefix) :])
                self._record272_layer_bufs[lid] = (spec.buffer_id, mapping)
                self._try_attach_record272_lookup()
            except ValueError:
                pass

    def detach_buffer(self, buf_id: int) -> None:
        entry = self._aux_buffers.get(buf_id)
        if entry is not None:
            removed_rec272 = [
                lid for lid, (bid, _m) in self._record272_layer_bufs.items() if bid == buf_id
            ]
            if removed_rec272:
                engram_ctrl = (
                    getattr(self.model, "engram", None) if self.model is not None else None
                )
                if engram_ctrl is not None and hasattr(engram_ctrl, "detach_record272_lookup"):
                    engram_ctrl.detach_record272_lookup()
                for lid in removed_rec272:
                    self._record272_layer_bufs.pop(lid, None)
            entry[1].close()
            del self._aux_buffers[buf_id]

    def _active_vision(self) -> KeelDeepSeekV41Vision | None:
        vis = self._vision_module()
        return vis if getattr(vis, "vision_resident", True) else None

    def _vision_module(self):
        if self.model is not None and getattr(self.model, "vision", None) is not None:
            return self.model.vision
        return self._vision_dry_run

    def _init_spec_executors(self) -> None:
        if self.model is None or self.workspace is None or self.meta_builder is None or self.cfg is None:
            return
        active_runner = (
            self.cuda_graph_runner
            if (self.enable_cuda_graph and not self.dry_run and self.device.type == "cuda")
            else None
        )
        if getattr(self.model, "draft", None) is not None and self.cfg.num_draft_layers > 0:
            self.mtp_executor = MtpDraftExecutor(
                self.cfg,
                self.workspace,
                self.model.draft,
                self.meta_builder,
                rank=self.rank,
                tp_size=self.tp_size,
                hx_handle=self._markov_hx_handle,
                cuda_graph_runner=active_runner,
            )
            if self.device.type == "cuda" and not self.dry_run:
                if self._mask_ring is None:
                    width = self.cfg.vocab_size // self.tp_size
                    self._mask_ring = VerifyMaskRing(self.max_seqs, width)
                self.mtp_executor.so_mask_ring = self._mask_ring
                self.mtp_executor.draft_step_seq = self._mask_ring.sequence
        self.verify_executor = SpecVerifyExecutor(
            self.cfg,
            self.workspace,
            self.model,
            self.meta_builder,
            rank=self.rank,
            tp_size=self.tp_size,
            hx_handle=self._hx_handle,
            cuda_graph_runner=active_runner,
            constraint_eos_id=self._constraint_eos_for_graph(),
        )
        self.verify_executor.mask_ring = self._mask_ring
        if (
            active_runner is not None
            and getattr(self.verify_executor, "_rollout_stream", None) is not None
            and hasattr(active_runner, "add_aux_stream")
        ):
            active_runner.add_aux_stream(self.verify_executor._rollout_stream)

    def _create_hx_channel(self, tag_prefix: str, row_capacity: int) -> int:
        from vllm.keel.runtime.tp_worker import tp_barrier

        handle = ops.hx_create(
            self.rank,
            self.tp_size,
            row_capacity,
            use_ipc=True,
        )
        local_blob = ops.hx_export_blob(handle).detach().cpu().contiguous()
        local_bytes = bytes(local_blob.tolist())
        blob_len = len(local_bytes)
        combined = tp_rendezvous_blobs(f"{tag_prefix}_init", local_bytes)
        if len(combined) != self.tp_size * blob_len:
            ops.hx_close(handle)
            raise RuntimeError(
                f"HX rendezvous blob length mismatch ({tag_prefix}): "
                f"got {len(combined)}, expected {self.tp_size * blob_len}"
            )
        all_blobs = torch.frombuffer(bytearray(combined), dtype=torch.uint8).contiguous()
        ops.hx_import_blobs(handle, all_blobs)
        ops.hx_prepare(handle)
        tp_barrier(f"{tag_prefix}_ready")
        return handle

    def _init_hx_exchange(self) -> None:
        if self.dry_run or self.device.type != "cuda" or self.tp_size <= 1:
            self._hx_handle = -1
            self._markov_hx_handle = -1
            return
        if self._hx_handle < 0:
            # HX is used only for Decode/Verify/Prefill sampling rows (bounded by max_seqs * 16),
            # keeping IPC VRAM bounded even for T=16384 super-batch Prefill replicas.
            hx_rows = max(min(self.max_batch_tokens, 4096), self.max_seqs * 16)
            self._hx_handle = self._create_hx_channel("keel_deepseek_v41_hx", hx_rows)
        # Markov drafting addresses 16 consecutive exchange rows per request
        # (req * 16 + cluster_id) and assumes uniform per-cluster use counters, so
        # it uses a dedicated HX channel isolated from single-row Decode/Verify.
        if self.enable_draft and self._markov_hx_handle < 0:
            self._markov_hx_handle = self._create_hx_channel(
                "keel_deepseek_v41_markov_hx", max(self.max_seqs * 16, 16)
            )

    def _init_mhc_comm(self) -> None:
        if self._mhc_comm_handle >= 0:
            return
        if (
            self.dry_run
            or self.device.type != "cuda"
            or not ops.has_native_mhc()
        ):
            self._mhc_comm_handle = -1
            return
        ops.mhc_prepare()
        if self.tp_size not in (4, 8):
            self._mhc_comm_handle = -1
            return

        from vllm.keel.runtime.tp_worker import tp_barrier

        mhc_max_rows = (
            max(int(self.max_batch_tokens), int(self.max_seqs) * int(ops.DRAFT_BLOCK_SIZE))
            if self.enable_draft
            else int(self.max_batch_tokens)
        )
        handle = ops.mhc_comm_create(
            self.rank,
            self.tp_size,
            mhc_max_rows,
            enable_oneshot=True,
            enable_exchange=True,
        )
        if handle < 0:
            self._mhc_comm_handle = -1
            return

        for kind in (0, 1):
            last_rc = 1
            for round_idx in range(16):
                local_blob = ops.mhc_comm_export_blob(handle, kind).detach().cpu().contiguous()
                local_bytes = bytes(local_blob.tolist())
                blob_len = len(local_bytes)
                combined = tp_rendezvous_blobs(
                    f"keel_deepseek_v41_mhc_k{kind}_r{round_idx}", local_bytes
                )
                if len(combined) != self.tp_size * blob_len:
                    ops.mhc_comm_close(handle)
                    raise RuntimeError(
                        f"mHC rendezvous blob length mismatch (kind={kind}, round={round_idx})"
                    )
                blobs_2d = (
                    torch.frombuffer(bytearray(combined), dtype=torch.uint8)
                    .view(self.tp_size, blob_len)
                    .contiguous()
                )
                last_rc = ops.mhc_comm_import_blobs(handle, kind, blobs_2d)
                if last_rc == 0:
                    break
                if last_rc < 0:
                    ops.mhc_comm_close(handle)
                    raise RuntimeError(
                        f"mhc_comm_import_blobs failed (kind={kind}, round={round_idx}, rc={last_rc})"
                    )
            if last_rc != 0:
                ops.mhc_comm_close(handle)
                raise RuntimeError(
                    f"mhc_comm_import_blobs did not finish handshake (kind={kind}, last_rc={last_rc})"
                )
        tp_barrier("keel_deepseek_v41_mhc_ready")
        self._mhc_comm_handle = handle
        if self.model is not None and hasattr(self.model, "set_mhc_comm_handle"):
            self.model.set_mhc_comm_handle(handle)

    def _create_p2p_dma_channel(self, name: str, chunk_bytes: int) -> int:
        if (
            self.dry_run
            or self.device.type != "cuda"
            or self.tp_size < 2
            or not ops.has_native_p2p_dma()
        ):
            return -1
        from vllm.keel.runtime.tp_worker import tp_barrier

        try:
            handle = ops.p2p_dma_create(self.rank, self.tp_size, int(chunk_bytes))
        except Exception as exc:
            logger.warning("p2p_dma_create(%s) unavailable: %s", name, exc)
            handle = -1
        ok_votes = tp_rendezvous_blobs(
            f"keel_deepseek_v41_p2pdma_{name}_create",
            b"\x01" if handle >= 0 else b"\x00",
        )
        if ok_votes != b"\x01" * self.tp_size:
            if handle >= 0:
                ops.p2p_dma_close(handle)
            return -1
        try:
            local_blob = ops.p2p_dma_export_blob(handle).detach().cpu().contiguous()
            local_bytes = bytes(local_blob.tolist())
            blob_len = len(local_bytes)
            combined = tp_rendezvous_blobs(f"keel_deepseek_v41_p2pdma_{name}", local_bytes)
            if len(combined) != self.tp_size * blob_len:
                rc = -1
            else:
                blobs_2d = (
                    torch.frombuffer(bytearray(combined), dtype=torch.uint8)
                    .view(self.tp_size, blob_len)
                    .contiguous()
                )
                rc = ops.p2p_dma_import_blobs(handle, blobs_2d)
        except Exception as exc:
            logger.warning("p2p_dma(%s) import failed: %s", name, exc)
            rc = -1
        import_votes = tp_rendezvous_blobs(
            f"keel_deepseek_v41_p2pdma_{name}_import",
            b"\x01" if rc == 0 else b"\x00",
        )
        if import_votes != b"\x01" * self.tp_size:
            ops.p2p_dma_close(handle)
            logger.warning("p2p_dma(%s) consensus fallback to NCCL (rc=%s)", name, rc)
            return -1
        tp_barrier(f"keel_deepseek_v41_p2pdma_{name}_ready")
        return handle

    def _init_p2p_dma_comm(self) -> None:
        if (
            self.dry_run
            or self.device.type != "cuda"
            or self.tp_size < 2
            or not ops.has_native_p2p_dma()
        ):
            return
        if _env_enabled("KEEL_DEEPSEEK_V41_P2P_DMA", default=True):
            vis = self._vision_module() if hasattr(self, "_vision_module") else None
            if self.enable_vision and vis is not None and self._vision_p2p_dma_handle < 0:
                vis_mb = int(os.environ.get("KEEL_DEEPSEEK_V41_VISION_P2P_DMA_CHUNK_MB", "4"))
                h = self._create_p2p_dma_channel("vision", max(1, vis_mb) << 20)
                self._vision_p2p_dma_handle = h
                if h >= 0 and hasattr(vis, "set_p2p_dma_handle"):
                    vis.set_p2p_dma_handle(h)
            engram = getattr(self.model, "engram", None) if self.model is not None else None
            if (
                engram is not None
                and self._engram_p2p_dma_handle < 0
                and _env_enabled("KEEL_DEEPSEEK_V41_ENGRAM_P2P_DMA", default=True)
            ):
                eng_mb = int(os.environ.get("KEEL_DEEPSEEK_V41_ENGRAM_P2P_DMA_CHUNK_MB", "8"))
                h = self._create_p2p_dma_channel("engram", max(1, eng_mb) << 20)
                self._engram_p2p_dma_handle = h
                if h >= 0 and hasattr(engram, "set_p2p_dma_handle"):
                    engram.set_p2p_dma_handle(h)

    def _prereserve_vllm_moe_workspaces(self) -> None:
        """Pre-size vLLM's shared WorkspaceManager and MoEPermuteScratch before CG capture.

        Without pre-reservation, capturing a smaller-row CUDA Graph (e.g. SPEC_DRAFT)
        followed by a larger-row Humming MoE call (e.g. SPEC_VERIFY or PREFILL) causes
        WorkspaceManager / MoEPermuteScratch to reallocate and free the backing tensor
        whose address was baked into the earlier CUDA Graph.
        """
        if (
            self.device.type != "cuda"
            or self.cfg is None
            or self.model is None
            or not hasattr(self.model, "modules")
        ):
            return
        humming_moes = [
            m
            for m in self.model.modules()
            if getattr(m, "moe_expert_backend", None) == "humming"
        ]
        if not humming_moes:
            return

        # Only pre-reserve full worst-case WorkspaceManager slab when CUDA Graph address
        # stability is required; for eager P16384 Prefill replicas avoid unnecessary upfront VRAM.
        if not self.enable_cuda_graph:
            return
        max_rows = max(int(self.max_batch_tokens), int(self.max_seqs) * int(ops.DRAFT_BLOCK_SIZE))
        topk_main = max(1, int(self.cfg.num_experts_per_tok))
        topk_draft = max(1, int(self.cfg.dspark_num_experts_per_tok))
        inter_local = max(1, int(self.cfg.moe_intermediate_size) // max(1, int(self.tp_size)))
        # Cover worst-case Humming intermediate + permuted input/output buffers in one fixed slab,
        # capped to 25% of currently free VRAM so T=16384 super-batch configs never OOM.
        per_pair_bytes = int(self.cfg.hidden_size) * 2 + inter_local * 4 + 4096
        ws_bytes = max(768 * 1024 * 1024, max_rows * topk_main * per_pair_bytes)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            if free_bytes > 0:
                ws_bytes = min(ws_bytes, max(256 * 1024 * 1024, free_bytes // 4))
        except Exception:
            pass
        try:
            from vllm.v1.worker.workspace import (
                current_workspace_manager,
                is_workspace_manager_initialized,
            )

            if is_workspace_manager_initialized():
                mgr = current_workspace_manager()
                if not mgr.is_locked():
                    mgr.get_simultaneous(((ws_bytes,), torch.uint8))
        except Exception:
            pass
        try:
            from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
                get_moe_permute_scratch,
                moe_permute_unpermute_supported,
            )

            if moe_permute_unpermute_supported():
                reserve_devs = {self.device, torch.device("cuda")}
                seen_pairs: set[tuple[int, int, torch.device]] = set()
                for m in humming_moes:
                    exp = getattr(m, "experts", None)
                    mcfg = getattr(exp, "moe_config", None)
                    if mcfg is None:
                        continue
                    ne = int(getattr(mcfg, "num_experts", 0))
                    nle = int(getattr(mcfg, "num_local_experts", 0))
                    mdev = torch.device(getattr(mcfg, "device", self.device))
                    is_draft = bool(getattr(m, "is_draft", False))
                    rows_needed = (
                        max(int(self.max_seqs) * int(ops.DRAFT_BLOCK_SIZE), min(max_rows, 4096))
                        * topk_draft
                        if is_draft
                        else max_rows * topk_main
                    )
                    if ne > 0 and nle > 0:
                        for dev in (mdev, *reserve_devs):
                            key = (ne, nle, dev)
                            if key not in seen_pairs:
                                seen_pairs.add(key)
                                get_moe_permute_scratch(ne, nle, dev).reserve(rows_needed)
        except Exception:
            pass

    def _build_captured_buckets_report(
        self, candidate_buckets: list[StepBucket]
    ) -> tuple[list[StepBucket], dict[str, Any]]:
        """Build honest `captured_buckets` strictly from actually captured graphs + audit log."""
        runner = self.cuda_graph_runner
        allowed_by_mode: dict[ExecMode, set[int]] = {
            ExecMode(b.mode): set(int(r) for r in b.rows if int(r) > 0)
            for b in candidate_buckets
        }
        captured_by_mode: dict[ExecMode, set[int]] = {}
        variants_by_mode: dict[str, list[dict[str, Any]]] = {}
        for (m, r, v) in runner._graphs.keys():
            mode = ExecMode(m)
            row = int(r)
            if row in allowed_by_mode.get(mode, ()):
                captured_by_mode.setdefault(mode, set()).add(row)
            variants_by_mode.setdefault(mode.to_json(), []).append(
                {"rows": row, "variant": repr(v), "status": "captured"}
            )
        failed_entries: list[dict[str, Any]] = [
            {"mode": ExecMode(m).to_json(), "rows": int(r), "variant": repr(v), "status": "eager_fallback"}
            for (m, r, v) in sorted(runner._failed_keys, key=lambda k: (int(k[0]), int(k[1]), repr(k[2])))
        ]
        captured_list: list[StepBucket] = []
        for b in candidate_buckets:
            mode = ExecMode(b.mode)
            rows = sorted(captured_by_mode.get(mode, ()))
            if rows:
                captured_list.append(StepBucket(mode=mode, rows=rows, contexts=list(b.contexts)))
        audit = {
            "enable_cuda_graph": self.enable_cuda_graph,
            "captured_graph_count": len(runner._graphs),
            "graph_families": self._graph_family_stats(),
            "captured_variants": variants_by_mode,
            "failed_or_eager_fallback": failed_entries,
        }
        return captured_list, audit

    def _build_mode_workspaces_report(self) -> list[ModeWorkspace]:
        """Compute deterministic single-rank workspace bytes per supported execution mode."""
        assert self.workspace is not None and self.cfg is not None
        base_ws = int(self.workspace.workspace_bytes())
        graph_buf_by_mode: dict[ExecMode, int] = {}
        for (m, _r, _v), bufs in self.cuda_graph_runner._static_buffers.items():
            mode = ExecMode(m)
            buf_b = int(bufs.buffer_bytes()) if hasattr(bufs, "buffer_bytes") else 0
            graph_buf_by_mode[mode] = graph_buf_by_mode.get(mode, 0) + buf_b

        modes: list[ExecMode] = [
            ExecMode.PREFILL,
            ExecMode.CHUNKED_PREFILL,
            ExecMode.DECODE,
            ExecMode.MIXED,
        ]
        if self.enable_draft and self.cfg.num_draft_layers > 0:
            modes.extend([ExecMode.SPEC_DRAFT, ExecMode.SPEC_VERIFY])

        return [
            ModeWorkspace(mode=m, bytes=base_ws + graph_buf_by_mode.get(m, 0))
            for m in modes
        ]

    def _warmup_tp_all_reduce(self) -> list[tuple[int, int]]:
        """Warm up FlashInfer MNNVL / NCCL TP AllReduce during ``prepare()`` before ready.

        On a cold FlashInfer cache, the first ``tensor_model_parallel_all_reduce`` triggers
        a ~52 s ninja/nvcc JIT build of ``trtllm_mnnvl_comm`` while sibling ranks block on
        the build filelock. Running representative Prefill/Decode shapes here compiles and
        initializes the communicator workspaces before reporting ``ready`` to Rust master.
        """
        raw = os.environ.get("KEEL_DEEPSEEK_V41_WARMUP_ALLREDUCE", "1").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return []
        if (
            self.tp_size <= 1
            or self.dry_run
            or self.device.type != "cuda"
            or self.cfg is None
        ):
            return []
        try:
            from vllm.distributed import tensor_model_parallel_all_reduce
            from vllm.distributed.parallel_state import model_parallel_is_initialized
        except Exception:
            return []
        if not model_parallel_is_initialized():
            return []

        hidden = max(1, int(self.cfg.hidden_size))
        max_t = max(1, int(self.max_batch_tokens))
        cand_ts: list[int] = []
        for t in (1, 64, 512, 2048):
            clamped = min(t, max_t)
            if clamped not in cand_ts:
                cand_ts.append(clamped)
        warmed_shapes: list[tuple[int, int]] = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for t in cand_ts:
                buf = torch.zeros((t, hidden), dtype=torch.bfloat16, device=self.device)
                _ = tensor_model_parallel_all_reduce(buf)
                warmed_shapes.append((t, hidden))
        torch.cuda.synchronize(self.device)
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.barrier()
        except Exception:
            pass
        self._tp_allreduce_warmed = True
        if self.rank == 0:
            logger.info(
                "[rank0] TP AllReduce warmup %s completed in %.2fs",
                warmed_shapes,
                time.perf_counter() - t0,
            )
        return warmed_shapes

    def _role_capacity(self, role):
        rows, members = self._role_limits.get(role, super()._role_capacity(role))
        if role == "produce" and self._prepared:
            rows = min(rows, self._text_prefill_rows)
        return rows, members

    def _prepare_role_graphs(self, role, capture_decode, warm_prefill, capture_vision):
        """Warm shared scratch before pinning any graph pointers."""
        stage = getattr(self.model, "_stage2_graph_runner", None)
        vis = self._vision_module()
        decode = self.cuda_graph_runner
        from .graph_precapture import precapture_stage2

        direction = int(role == "produce")
        if self.vmm.tp_min(direction) != -self.vmm.tp_min(-direction):
            raise RuntimeError("inconsistent TP startup role")
        if role == "produce":
            with self.vmm.tp_phase("release prefill"):
                if vis is not None:
                    vis.offload_to_host()
                if stage is not None:
                    stage.offload_to_host()
            warm_prefill()
            with self.vmm.defer_instantiate():
                with self.vmm.tp_phase("load decode"):
                    decode.reload_from_host()
                capture_decode()
            with self.vmm.tp_phase("load prefill"):
                decode.offload_to_host()
                self.vmm.trim_graph_mem()
                self._sample_role_memory()
                with (
                    self.vmm.defer_instantiate()
                    if self.vmm.lazy_graph_reload
                    else contextlib.nullcontext()
                ):
                    if vis is not None:
                        vis.reload_from_host()
                        capture_vision(vis)
                    if stage is not None:
                        stage.reload_from_host()
            if stage is not None:
                with (
                    self.vmm.defer_instantiate()
                    if self.vmm.lazy_graph_reload
                    else contextlib.nullcontext()
                ):
                    precapture_stage2(self)
        else:
            with self.vmm.defer_instantiate():
                with self.vmm.tp_phase("load prefill"):
                    decode.offload_to_host()
                    if vis is not None:
                        vis.reload_from_host()
                        capture_vision(vis)
                    if stage is not None:
                        stage.reload_from_host()
                warm_prefill()
                if stage is not None:
                    precapture_stage2(self)
            with self.vmm.tp_phase("load decode"):
                if vis is not None:
                    vis.offload_to_host()
                if stage is not None:
                    stage.offload_to_host()
                self.vmm.trim_graph_mem()
                self._sample_role_memory()
                decode.reload_from_host()
            with (
                self.vmm.defer_instantiate()
                if self.vmm.lazy_graph_reload
                else contextlib.nullcontext()
            ):
                capture_decode()
        if role == "produce":
            if vis is not None:
                self.vmm.preallocate_host_backups(
                    "vision_weights", snapshot=True, immutable_backup=True
                )
            if stage is not None:
                self.vmm.preallocate_host_backups("prefill_static")
        else:
            self.vmm.preallocate_host_backups("decode_static")
        self._sample_role_memory()
        self._cap_vision_cache()

    def _sample_role_memory(self):
        if self.device.type != "cuda":
            return 0
        self.vmm.synchronize()
        free, _ = torch.cuda.mem_get_info(self.device)
        self._prepare_low_water = min(getattr(self, "_prepare_low_water", free), free)
        return free

    def _cap_vision_cache(self):
        vis = self._active_vision()
        if vis is not None and self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            reserve_bytes = (5 << 30) if self.vmm.lazy_graph_reload else (4 << 30)
            vis.max_cache_bytes = min(vis.cache_limit, max(0, free - reserve_bytes))
            if vis.max_cache_bytes == 0:
                raise MemoryError("no vision cache headroom after profile activation")

    def _switch_residency(self, role):
        with self._idle_gate or contextlib.nullcontext():
            self._switch_residency_idle(role)

    def _switch_residency_idle(self, role):
        start = time.perf_counter()
        vis = self._vision_module()
        stage = getattr(self.model, "_stage2_graph_runner", None)
        prompt = [component for component in (vis, stage) if component is not None]
        decode = [self.cuda_graph_runner]
        outgoing, incoming = (prompt, decode) if role == "consume" else (decode, prompt)
        with self.vmm.retiring_pools():
            for component in outgoing:
                component.offload_to_host()
        t_offload = time.perf_counter()
        self.vmm.trim_graph_mem()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        t_trim = time.perf_counter()
        with self.vmm.restore_pools():
            for component in incoming:
                component.reload_from_host()
        t_reload = time.perf_counter()
        free = self._sample_role_memory()
        if self.device.type == "cuda" and free < self.scratch_reserve_bytes:
            raise MemoryError(f"insufficient scratch after loading {role}: {free}")
        self._cap_vision_cache()
        if self.rank == 0 and logger.isEnabledFor(logging.INFO):
            logger.info(
                f"[vram-ledger rank0 post-role-switch] role={role} "
                f"offload_ms={1000 * (t_offload - start):.1f} "
                f"trim_ms={1000 * (t_trim - t_offload):.1f} "
                f"reload_ms={1000 * (t_reload - t_trim):.1f} "
                f"total_ms={1000 * (t_reload - start):.1f} "
                f"free_headroom_gb={free / (1 << 30):.2f} "
                f"tags={self.vmm.tag_stats()}",
            )

    def _restore_profile(self, roles, execution, generation):
        try:
            if self.vmm.enabled:
                self._switch_residency(roles[0])
            self._install_profile(roles, execution, generation)
        except BaseException:
            self._elastic_failed = True
            raise

    def prepare(
        self, purpose: str | PreparePurpose = PreparePurpose.FRESH
    ) -> PrepareResult:
        elastic = elastic_enabled(self.plan)
        if elastic:
            self._elastic_idle()
            if len(self.slots) or self._has_logical_exclusions():
                raise ValueError("graph preparation requires idle, fully mapped pools")
            self._prepared_mapping = -1
        is_prefill_purpose = self.plan is not None and (
            self.plan["roles"] == ["produce"]
            or (elastic and "produce" in self._profile_roles)
        )
        warm_text = elastic or is_prefill_purpose or not self.enable_cuda_graph
        norm_purpose = PreparePurpose(purpose)
        if self.workspace is None or self.cfg is None:
            raise RuntimeError("load_weights() must be called before prepare()")
        if self.cfg.kv_source_layer_ids:
            if KIND_MLA_LATENT not in self._pool_by_kind:
                raise RuntimeError("KindId(0) mla_latent KV pool must be attached before prepare()")
            if KIND_INDEX_K not in self._pool_by_kind:
                raise RuntimeError("KindId(1) index_k KV pool must be attached before prepare()")

        t_prep0 = time.perf_counter()
        prof_enabled = os.environ.get("KEEL_DEEPSEEK_V41_STARTUP_PROFILE", "0").strip() not in (
            "",
            "0",
            "false",
        )
        self._init_hx_exchange()
        self._init_mhc_comm()
        self._try_attach_record272_lookup()
        t_comm = time.perf_counter()
        if not getattr(self, "_tp_allreduce_warmed", False):
            self._warmup_tp_all_reduce()
        t_ar = time.perf_counter()
        if self.device.type == "cuda" and not self.dry_run:
            # Pre-allocate pinned host staging buffers to avoid first-step cudaHostAlloc stalls.
            self._get_pin_eager_tokens_out(max(self.max_seqs, 64))
            self._get_pin_f32_temps(max(self.max_seqs, 64))
        if self.model is not None:
            if self.mtp_executor is None or self.verify_executor is None:
                self._init_spec_executors()
        t_mla = time.perf_counter()
        buckets = self._default_buckets()
        active_runner = (
            self.cuda_graph_runner
            if (self.enable_cuda_graph and not self.dry_run and self.device.type == "cuda")
            else None
        )
        if active_runner is not None:
            active_runner.register_buckets(buckets)
        if self.mtp_executor is not None:
            self.mtp_executor.set_hx_handle(self._markov_hx_handle)
            self.mtp_executor.set_cuda_graph_runner(active_runner)
            if self.mtp_executor._q_workspace is None:
                self.mtp_executor.prepare(max_seqs=self.max_seqs)
            if (
                not self.dry_run
                and self.device.type == "cuda"
                and self.model is not None
                and getattr(self.model, "draft", None) is not None
            ):
                w2 = self.model.draft.markov_w2_weight_shard(self.rank, self.tp_size)
                slab = self.mtp_executor._ensure_q_logits_slab(int(w2.shape[0]))
                slab.zero_()
        if self.verify_executor is not None:
            self.verify_executor.set_hx_handle(self._hx_handle)
            self.verify_executor.set_cuda_graph_runner(active_runner)
        from .graph_precapture import (
            DEFAULT_PREFILL_WARMUP_CHUNKS,
            precapture_engine_cuda_graphs,
            warmup_prefill_kernels,
        )

        def warm_prefill():
            if self.dry_run or self.device.type != "cuda" or self.model is None:
                return
            chunks = (
                (*DEFAULT_PREFILL_WARMUP_CHUNKS, self.max_batch_tokens)
                if elastic else DEFAULT_PREFILL_WARMUP_CHUNKS if warm_text else (256,)
            )
            warmup_prefill_kernels(
                self, chunk_sizes=chunks, force=elastic and self.vmm.enabled
            )
            if elastic and self.max_batch_tokens not in getattr(
                self, "_prefill_warmed_chunks", ()
            ):
                raise RuntimeError("elastic profile requires full text prefill warmup")

        def capture_decode():
            if active_runner is not None and (not is_prefill_purpose or elastic):
                with self.vmm.capture_batch():
                    precapture_engine_cuda_graphs(self, buckets, unified=True)

        def capture_vision(vis):
            if self.dry_run or self.device.type != "cuda" or vis is None:
                return
            t_vis0 = time.perf_counter()
            try:
                with (
                    self.vmm.vision_warmup()
                    if isinstance(self.vmm, GraphVmmManager)
                    else contextlib.nullcontext()
                ):
                    captured_vis = vis.precapture_graphs()
                if prof_enabled and self.rank == 0:
                    logger.info(
                        f"[startup-profile rank0] vision_precapture: "
                        f"{time.perf_counter()-t_vis0:.2f}s buckets={captured_vis}",
                    )
            except CaptureCleanupError:
                raise
            except Exception as exc:
                logger.warning("Vision capture skipped (eager fallback): %s", exc)

        if elastic and self.vmm.enabled and self.plan["roles"] != ["generate"]:
            role = self.plan["roles"][0]
            if len(self.plan["roles"]) > 1:
                role = self.elastic_initial_role or next(
                    (r for r in self.plan["roles"] if r != "generate"), role
                )
            if role not in ("produce", "consume") or role not in self._profile_roles:
                raise ValueError("symmetric P/D needs a produce or consume profile")
            execution = self._role_execution(role)
            t_pf = time.perf_counter()
            self._prepare_role_graphs(
                role, capture_decode, warm_prefill, capture_vision
            )
            self._install_profile([role], execution, self._profile_generation)
            if self.rank == 0:
                logger.info("[vram-ledger rank0 post-capture] role=%s tags=%s",
                            role, self.vmm.tag_stats())
        else:
            warm_prefill()
            t_pf = time.perf_counter()
            capture_decode()
            capture_vision(self._active_vision())
            if self.vmm.enabled and getattr(self.model, "_stage2_graph_runner", None):
                from .graph_precapture import precapture_stage2

                precapture_stage2(self)
                self._cap_vision_cache()

        t_cg = time.perf_counter()
        if prof_enabled and self.rank == 0:
            logger.info(
                f"[startup-profile rank0] prepare: total={t_cg-t_prep0:.2f}s "
                f"comm={t_comm-t_prep0:.2f}s tp_ar={t_ar-t_comm:.2f}s "
                f"mla_moe={t_mla-t_ar:.2f}s pf_warm={t_pf-t_mla:.2f}s cg={t_cg-t_pf:.2f}s",
            )

        self.cuda_graph_runner.refresh_verify_widths()
        self.cuda_graph_runner.has_verify_rec272()
        captured_buckets, capture_audit = self._build_captured_buckets_report(buckets)
        capture_audit["purpose"] = norm_purpose.value
        capture_audit["roles"] = self.plan["roles"] if self.plan else []
        capture_audit["precapture_cg_captures"] = self.precapture_cg_captures
        capture_audit["runtime_cg_captures"] = self.runtime_cg_captures
        capture_audit["eager_decode_fallbacks"] = self.eager_decode_fallbacks
        self._last_capture_audit = capture_audit
        mode_workspaces = self._build_mode_workspaces_report()
        report = PrepareReport(
            purpose=norm_purpose,
            preserved_kv=True,
            captured_buckets=captured_buckets,
            mode_workspaces=mode_workspaces,
        )
        if getattr(self, "_freeze_static_heap", False) and not getattr(
            self, "_heap_frozen", False
        ):
            # The vocabulary trie, model and captured graph objects persist
            # across requests. Scanning them in a TP step stalls every peer.
            from vllm.utils.gc_utils import freeze_gc_heap

            freeze_gc_heap()
            self._heap_frozen = True
            if worker_gc_enabled():
                self._worker_gc = WorkerGC()
        self._prepared = True
        self._prepared_mapping = self._mapping_generation
        self._text_prefill_rows = (
            self.max_batch_tokens if elastic else min(
                max(DEFAULT_PREFILL_WARMUP_CHUNKS) if warm_text else 256,
                self.max_batch_tokens,
            )
        )
        return PrepareResult(buckets=buckets, report=report)

    def health(self) -> tuple[bool, str]:
        if not self._loaded:
            return False, "weights_not_loaded"
        if not self._prepared:
            return True, "awaiting_prepare"
        return True, "ok"

    def on_session_active(self) -> None:
        if self._closed or not self._prepared:
            raise RuntimeError("session activation requires a prepared engine")
        self._gpu_idle.activate()

    def abort_tp_pipeline(self) -> None:
        """Keep in-flight storage alive through shutdown without committing receipts."""
        # Both admission and speculation can be waiting on the failed transport.
        if self._has_shared_grammar_arena():
            self.slots._arena.abort()
        if self._mask_ring is not None:
            self._mask_ring.abort_publications()
        self._aborted_tp_work = (
            self._pipe_pending, self._last_pending_handle, self._pending_prefills
        )
        self._pipe_pending = self._last_pending_handle = None
        self._pending_prefills = []
        self._pipe_exit_idle_gate(failed=True)

    def on_session_inactive(self) -> None:
        self._abort_or_drain_pipe_pending(drain=True)
        self._drain_prefills()
        if self._mask_ring is not None:
            self._mask_ring.cancel_pending()
        self._gpu_idle.deactivate()

    def enable_step_trace(self) -> None:
        trace_dir = resolve_bubble_trace_dir()
        if trace_dir is not None and self._local_tracer is None:
            self._local_tracer = _StepBubbleTracer(trace_dir, rank=self.rank)

    @property
    def worker_gc_enabled(self) -> bool:
        return self._worker_gc is not None

    def busy_gc_due(self) -> bool:
        return self._worker_gc is not None and self._worker_gc.busy_due()

    def idle_gc_ready(self) -> bool:
        if (
            self._worker_gc is None
            or self.has_pending_step()
            or self._pending_prefills
            or self.pending
            or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
        ):
            return False
        if self._mask_ring is not None:
            for buf in self._mask_ring.slots:
                jobs = (buf.worker, buf.retired)
                if any(f is not None and not f.done() for f in jobs):
                    return False
                if buf.published is not None and not buf.published.query():
                    return False
            publication = self._mask_ring.publication
            if publication is not None and not publication.done():
                return False
        # Compilation and cursor preparation are CPU-only and can be queued
        # continuously. They get a grace interval, unlike live GPU publications.
        return self._worker_gc.full_overdue() or (
            not self._inflight_constraint_aux
            and (self.grammar_manager is None or not self.grammar_manager.busy())
        )

    def collect_idle_gc(self, *, pressure_only: bool) -> bool:
        if not self.idle_gc_ready():
            return False
        assert self._worker_gc is not None
        if self._worker_gc.generation_due(pressure_only=pressure_only) is None:
            return True
        if self.device.type == "cuda":
            # Retirement can enqueue final slot updates on the serving stream.
            torch.cuda.current_stream(self.device).synchronize()
        self._worker_gc.collect_idle(pressure_only=pressure_only)
        return True

    def restore_worker_gc(self) -> None:
        if self._heap_frozen:
            import gc

            try:
                gc.unfreeze()
            finally:
                self._heap_frozen = False
                if self._worker_gc is not None:
                    self._worker_gc.restore()
                    self._worker_gc = None

    def shutdown(self, drain: bool = True) -> None:
        if self._closed:
            return
        first_exc: BaseException | None = None

        def _run_step(fn) -> None:
            nonlocal first_exc
            try:
                fn()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc

        if (
            not drain
            and self._fused_spec_engram_coord is not None
            and self._pipe_pending is not None
            and self._pipe_pending[3] == "fused_spec"
        ):
            # Keep D2H storage alive without retiring a cancelled result.
            _run_step(self.abort_tp_pipeline)
        if first_exc is None:
            _run_step(lambda: self._abort_or_drain_pipe_pending(drain=drain))
        if first_exc is None:
            _run_step(self._drain_prefills)
        if self._fused_spec_engram_coord is not None:
            _run_step(
                lambda: self._fused_spec_engram_coord.abort_all(
                    getattr(self.model, "engram", None)
                )
            )
        _run_step(self.restore_worker_gc)
        if self._local_tracer is not None:
            _run_step(self._local_tracer.close)
        # Graceful coordinator teardown drains pending aux beforehand;
        # engine shutdown performs collective-free local media cleanup so
        # a single-rank pre-drain error cannot strand peer ranks.
        _run_step(lambda: self._cleanup_media_aux(drain=False))
        inflight_aux = getattr(self, "_inflight_constraint_aux", None)
        if inflight_aux:
            for fut in list(inflight_aux.values()):
                _run_step(fut.cancel)
            inflight_aux.clear()
        _run_step(self._cleanup_constraint_aux)
        self._closed = True
        _run_step(self._gpu_idle.deactivate)
        retired_ok = False

        def _do_retire() -> None:
            nonlocal retired_ok
            self.retire()
            retired_ok = True

        _run_step(_do_retire)
        if not retired_ok:
            # Notify shared-grammar peers on the host without unregistering or
            # unmapping CUDA-registered shared memory while launches may run.
            arena = getattr(self, "_shared_grammar_arena", None)
            if arena is not None and hasattr(arena, "abort"):
                _run_step(arena.abort)
        if retired_ok:
            # Release GPU-backed storage, pinned/IPC handles, and post-retire
            # resources only after device retirement confirms completion.
            self._aborted_tp_work = None
            _run_step(self.vmm.release_host_backups)
            if getattr(self, "_original_fraction", None) is not None:
                orig_frac = self._original_fraction
                self._original_fraction = None
                _run_step(
                    lambda: torch.cuda.memory.set_per_process_memory_fraction(
                        orig_frac, self.device
                    )
                )
            _run_step(self._invalidate_cuda_graphs)
            if self._mask_ring is not None:
                ring = self._mask_ring
                self._mask_ring = None
                _run_step(ring.close)
            _run_step(self._close_shared_grammar_arena)
            if self.grammar_manager is not None:
                gm = self.grammar_manager
                self.grammar_manager = None
                self._grammar_init_attempted = False
                _run_step(gm.close)
            if self._vision_p2p_dma_handle >= 0:
                handle = self._vision_p2p_dma_handle
                self._vision_p2p_dma_handle = -1
                vis = self._vision_module() if hasattr(self, "_vision_module") else None
                if vis is not None and hasattr(vis, "set_p2p_dma_handle"):
                    _run_step(lambda: vis.set_p2p_dma_handle(-1))
                _run_step(lambda: ops.p2p_dma_close(handle))
            if self._engram_p2p_dma_handle >= 0:
                handle = self._engram_p2p_dma_handle
                self._engram_p2p_dma_handle = -1
                engram = getattr(self.model, "engram", None) if self.model is not None else None
                if engram is not None and hasattr(engram, "set_p2p_dma_handle"):
                    _run_step(lambda: engram.set_p2p_dma_handle(-1))
                _run_step(lambda: ops.p2p_dma_close(handle))
            if self._mhc_comm_handle >= 0:
                handle = self._mhc_comm_handle
                self._mhc_comm_handle = -1
                if self.model is not None and hasattr(
                    self.model, "set_mhc_comm_handle"
                ):
                    _run_step(lambda: self.model.set_mhc_comm_handle(-1))
                _run_step(lambda: ops.mhc_comm_close(handle))
            if self._markov_hx_handle >= 0:
                handle = self._markov_hx_handle
                self._markov_hx_handle = -1
                _run_step(lambda: ops.hx_close(handle))
            if self._hx_handle >= 0:
                handle = self._hx_handle
                self._hx_handle = -1
                _run_step(lambda: ops.hx_close(handle))
            for pool_id in list(self._attached_pools.keys()):
                _run_step(lambda pid=pool_id: self.unbind_region(pid))
            for buf_id in list(self._aux_buffers.keys()):
                _run_step(lambda bid=buf_id: self.detach_buffer(bid))

            def _clear_vision() -> None:
                vis = self._active_vision()
                if vis is not None:
                    vis.clear()

            _run_step(_clear_vision)
            _run_step(self.slots.clear)
            self._slot_clean = [True] * self.max_seqs
            self._slot_gpu_last_sampled = [False] * self.max_seqs
            self._slot_gpu_draft_valid = [False] * self.max_seqs
            self._overlapped_draft_slots.clear()
            self._verify_invalidated_draft_slots.clear()
            self._overlapped_fused_slots.clear()
            self._fused_invalidated_slots.clear()
        if first_exc is not None:
            raise first_exc

    def _resident_graphs_ready(self, execution):
        runner = self.cuda_graph_runner
        if not runner._graphs or runner._failed_keys:
            return False
        captured = {}
        for mode, bucket, variant in runner._graphs:
            if (
                (mode, bucket, variant) not in runner._static_buffers
                or not isinstance(variant, tuple) or len(variant) < 2
                or "trunk_logits" in variant or variant[0] == "fused_spec"
            ):
                continue
            _, width, _ = _parse_precapture_variant_dims(mode, bucket, variant)
            if mode == ExecMode.DECODE:
                stochastic = len(variant) >= 3 and bool(variant[2])
                shape = (width, variant[0], stochastic, variant[1])
            elif mode == ExecMode.SPEC_DRAFT:
                shape = (width, None, variant[0], None)
            else:
                shape = (width, variant[0], variant[1], None)
            captured.setdefault((mode, bucket), set()).add(shape)
        for mode in (ExecMode.DECODE, ExecMode.SPEC_DRAFT, ExecMode.SPEC_VERIFY):
            if mode.to_json() not in execution["modes"]:
                continue
            rows = execution["max_rows"] // (1 if mode == ExecMode.DECODE else 2)
            limit = min(execution["max_members"], rows)
            for bucket in runner.reachable_buckets(mode, limit):
                if bucket is None:
                    return False
                key = mode, bucket
                required = self._capture_requirements.get(key)
                if not required or not required.issubset(captured.get(key, ())):
                    return False
        return True

    def _profile_capabilities(self, roles, execution, *, preview=False):
        runner = self.cuda_graph_runner
        ready = (
            self._prepared and self._prepared_mapping == self._mapping_generation
            and not self._has_logical_exclusions()
        )
        vis = self._vision_module() if preview else self._active_vision()
        vision = bool(ready and self.enable_vision and vis)
        caps = []
        if ready:
            if ({"produce", "generate"}.intersection(roles)
                    and {"prefill", "chunked_prefill"}.intersection(execution["modes"])):
                caps.append("text_prefill")
                if vision:
                    caps.append("vision")
            if ({"consume", "generate"}.intersection(roles)
                    and "decode" in execution["modes"]):
                caps.append("decode")
                if (preview or runner.resident) and self._resident_graphs_ready(
                    execution
                ):
                    caps.append("decode_graph")
        return ready, vision, caps

    def _profile(self, roles, execution, generation, *, preview=False):
        runner = self.cuda_graph_runner
        graphs = sorted({
            (ExecMode(mode).to_json(), n)
            for mode, n, _ in runner._graphs
        })
        ready, vision, caps = self._profile_capabilities(
            roles, execution, preview=preview
        )
        limits = self._profile_execution
        envelope = dict(
            roles=list(self._profile_roles), max_members=limits["max_members"],
            max_rows=limits["max_rows"], modes=limits["modes"],
            graph_buckets={b.mode.to_json(): b.rows for b in self._default_buckets()},
            vision=self.enable_vision,
            text_prefill_rows=min(limits["max_rows"], self._text_prefill_rows)
            if ready else 0,
        )
        resident = dict(
            roles=list(roles), profile_generation=generation,
            mapping_generation=self._mapping_generation, ready_capabilities=caps,
            max_members=execution["max_members"], max_rows=execution["max_rows"],
            modes=execution["modes"], vision_ready="vision" in caps,
            captured_buckets=[list(g) for g in graphs],
            graph_digest=hashlib.sha256(json.dumps(sorted(
                (int(mode), n, repr(variant)) for mode, n, variant in runner._graphs
            )).encode()).hexdigest(),
        )
        return dict(profile_envelope=envelope, resident_profile=resident)

    def _refresh_active_pages(self):
        # The ranks receive separate controls for each KV kind.
        self.workspace.active_num_pages = min(
            (pool.mapping.active_slots for pool in self._attached_pools.values()
             if pool.spec.segmented is not None),
            default=None,
        )

    def _has_logical_exclusions(self):
        return any(
            self._attached_pools[region].spec.segmented is None
            for region in self._excluded_extents
        )

    def remap_kv_extent(
        self, region_id, region_gen, mapping_gen, action, ext_fd=None,
        ext_alloc_len=0, plane_index=None,
    ):
        """Change physical residency without changing the graph's VA generation."""
        from vllm.keel.runtime.portable import uint

        pool = self._attached_pools.get(uint(region_id, 32))
        if (
            pool is None or pool.spec.region_gen != uint(region_gen, 32)
            or pool.spec.segmented is None
            or pool.spec.rank != self.rank
            or self._pool_by_kind.get(pool.kind) != region_id
            or pool.kind not in (KIND_MLA_LATENT, KIND_INDEX_K)
        ):
            raise ValueError("unknown or stale segmented region")
        uint(mapping_gen)
        spec = pool.spec.segmented
        mapping = pool.mapping
        start, end = spec.base_slots, spec.total_slots
        with self._idle_gate or contextlib.nullcontext():
            self._elastic_idle()
            if action == "unmap_ext" and ext_fd is None and not ext_alloc_len:
                for slot in self.slots.active_slots():
                    for pages in self.slots.get(slot).page_phys_tables.values():
                        if any(page >= start for page in pages):
                            raise ValueError("extent in use")
                self.workspace.wait_pending_envelope_rebuild()
                self.retire()
                for _, _, valid in self.workspace.index_k_envelopes.values():
                    valid[start:end].zero_()
                try:
                    mapping.unmap_ext()
                except BaseException:
                    # A driver error can leave only a subset of the planes mapped.
                    self._elastic_failed = True
                    raise
                self._excluded_extents[region_id] = (start, end, mapping_gen)
            elif action == "map_ext" and ext_fd is not None:
                if plane_index is None:
                    if len(spec.planes) != 1:
                        raise ValueError("plane_index required for multi-plane mapping")
                    plane_index = 0
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                try:
                    mapping.map_ext_plane(
                        plane_index, ext_fd, ext_alloc_len, mapping_gen=mapping_gen
                    )
                except BaseException:
                    if mapping.quarantined:
                        self._elastic_failed = True
                    raise
                if mapping.ext_mapped:
                    self._excluded_extents.pop(region_id, None)
            else:
                raise ValueError("invalid extent action or FD")
            self._refresh_active_pages()
            result = dict(
                ok=True, region_id=region_id, rank=self.rank, mapping_gen=mapping_gen,
                active_slots=mapping.active_slots, ext_mapped=mapping.ext_mapped,
            )
            if action == "map_ext":
                result["plane_index"] = plane_index
            return result

    def extent_control(self, params):
        """Reserve a logical interval on a non-segmented binding."""
        from vllm.keel.runtime.portable import uint

        region = uint(params["region_id"])
        pool = self._attached_pools[region]
        start, end = uint(params["begin"]), uint(params["end"])
        extent = (start, end)
        if (
            set(params) != {"op", "version", "mapping_generation", "region_id",
                            "region_gen", "begin", "end"}
            or uint(params["mapping_generation"]) != self._mapping_generation
            or pool.spec.region_gen != uint(params["region_gen"])
            or self._pool_by_kind.get(pool.kind) != region
            or pool.kind not in (KIND_MLA_LATENT, KIND_INDEX_K)
            or pool.spec.segmented is not None
            or not start < end <= pool.num_slots
        ):
            raise ValueError("stale region or invalid extent")
        old = self._excluded_extents.copy()
        generation = self._mapping_generation
        captured = self._has_captured_cuda_graphs()
        if captured and (len(self.slots) or self.plan["resources"]["strict_graph_capture"]):
            raise ValueError("cannot retire graphs with live slots or strict capture")
        if params["op"] == "exclude_extent":
            if region in old:
                raise ValueError("region transition in progress")
            for slot in self.slots.active_slots():
                pages = self.slots.get(slot).page_phys_tables.get(pool.kind, ())
                if any(start <= page < end for page in pages):
                    raise ValueError("extent in use")
        elif old.get(region) != extent:
            raise ValueError("extent mismatch")
        self.retire()
        self._elastic_undo.callback(setattr, self, "_excluded_extents", old)
        self._elastic_undo.callback(setattr, self, "_mapping_generation", generation)
        if params["op"] == "exclude_extent":
            self._excluded_extents[region] = extent
        else:
            del self._excluded_extents[region]
        self._mapping_generation += 1

        def retire_mapping():
            self._prepared_mapping = -1
            if captured:
                self._invalidate_cuda_graphs()
            if pool.kind == KIND_INDEX_K and self.workspace.index_k_envelopes:
                self.workspace.wait_pending_envelope_rebuild()
                for _, _, valid in self.workspace.index_k_envelopes.values():
                    valid[start:end].zero_()
                self.retire()

        self._elastic_publish = retire_mapping
        return dict(mapping_generation=self._mapping_generation, region_id=region,
                    excluded=region in self._excluded_extents, graphs_retired=captured)

    def profile_control(self, action, params):
        from vllm.keel.runtime.portable import uint

        if action == "reconfigure_profile" and self.vmm.tp_cpu_group is not None:
            self.vmm.invalidate_replay_votes()
        if not elastic_enabled(self.plan):
            raise ValueError("profile control not negotiated")
        if action == "profile":
            return self._profile(
                self.plan["roles"], self.plan["execution"], self._profile_generation
            )
        _, _, current_caps = self._profile_capabilities(
            self.plan["roles"], self.plan["execution"]
        )
        if (
            action not in ("prepare_profile", "reconfigure_profile")
            or params.keys() - {
                "version", "op", "role", "profile_generation", "mapping_generation",
                "max_rows", "max_members", "require_graph", "required_aux_ids",
            }
            or uint(params["profile_generation"]) != self._profile_generation
            or uint(params["mapping_generation"]) != self._mapping_generation
            or type(params.get("require_graph", False)) is not bool
            or not current_caps
        ):
            raise ValueError("stale or unprepared profile")
        role = params["role"]
        if role not in ("produce", "consume") or role not in self._profile_roles:
            raise ValueError("role outside selected envelope")
        prompt = role == "produce"
        if any(
            k in params and type(params[k]) is not int
            for k in ("max_rows", "max_members")
        ):
            raise ValueError("invalid role limits")
        execution = self._role_execution(
            role, params.get("max_rows"), params.get("max_members")
        )
        generation = self._profile_generation + 1
        if action == "prepare_profile":
            result = self._profile([role], execution, generation, preview=True)
            caps = result["resident_profile"]["ready_capabilities"]
        else:
            _, _, caps = self._profile_capabilities([role], execution, preview=True)
        required = required_aux_ids(params)
        if (
            (required and (not self.plan["limits"]["max_aux_tasks"]
                           or not set(required).issubset(caps)))
            or (params.get("require_graph") or (not prompt and self.enable_cuda_graph))
            and "decode_graph" not in caps
        ):
            raise ValueError("required component not resident")
        if action == "reconfigure_profile":
            if len(self.slots) or self.artifacts:
                raise ValueError("profile change requires retired slots and artifacts")
            self.retire()
            previous = (
                self.plan["roles"], self.plan["execution"], self._profile_generation
            )
            switching = self.vmm.enabled and previous[0] != [role]
            undo = self._restore_profile if switching else self._install_profile
            if self._elastic_undo is not None:
                self._elastic_undo.callback(undo, *previous)
            try:
                if switching:
                    self._switch_residency(role)
                self._install_profile([role], execution, generation)
                result = self._profile([role], execution, generation)
                if result["resident_profile"]["ready_capabilities"] != caps:
                    raise RuntimeError("incomplete profile activation")
            except BaseException:
                if self._elastic_undo is None:
                    undo(*previous)
                raise
        return result

    def ext_call(self, op: str, params: Any, fds: list[int]) -> tuple[Any, list[int]]:
        key = op.removeprefix("std.")
        if key in EXTENT_ACTIONS:
            try:
                return apply_extent(self, key, params, fds), []
            finally:
                close_fds(fds)
        if (op == CONTROL
                or op.removeprefix("std.") in OPERATIONS):
            return super().ext_call(op, params, fds)
        close_fds(fds)
        if op == "workspace_stats":
            ws = self.workspace
            vis = self._active_vision()
            return (
                {
                    "active_slots": len(self.slots),
                    "max_seqs": self.max_seqs,
                    "workspace_bytes": ws.workspace_bytes() if ws is not None else 0,
                    "swa_snapshot_bytes": (
                        ws.snapshot_layout.total_bytes if ws is not None else 0
                    ),
                    "attached_kinds": sorted(self._pool_by_kind.keys()),
                    "attached_buffers": sorted(self._aux_buffers.keys()),
                    "engram_steps_consumed": self._engram_steps_consumed,
                    "engram_last_tokens": self._engram_last_tokens,
                    "engram_last_active_mask_sum": self._engram_last_active_mask_sum,
                    "engram_last_rows_sum": self._engram_last_rows_sum,
                    "vision_spans_injected": self._vision_spans_injected,
                    "vision_stats": vis.stats() if vis is not None else None,
                    "graph_capture_audit": self._last_capture_audit,
                    "graph_families": self._graph_family_stats(),
                    "precapture_cg_captures": self.precapture_cg_captures,
                    "runtime_cg_captures": self.runtime_cg_captures,
                    "eager_decode_fallbacks": self.eager_decode_fallbacks,
                    "runtime_cg_capture_keys": [
                        {"mode": ExecMode(m).to_json(), "bucket": int(r), "variant": repr(v)}
                        for (m, r, v) in self.cuda_graph_runner.runtime_cg_capture_keys
                    ],
                    "gpu_idle": self._gpu_idle.stats(),
                },
                [],
            )
        raise ExtCallError("unknown_ext_op", f"unsupported ExtCall op: {op}")

    # ------------------------------------------------------------------
    # Hot path: SlotOp application
    # ------------------------------------------------------------------

    def _collect_page_tables(self, slots: list[int]) -> dict[tuple[int, int], list[int]]:
        tables: dict[tuple[int, int], list[int]] = {}
        for slot in slots:
            st = self.slots.get(slot)
            if st is None:
                continue
            for kind_id in (KIND_MLA_LATENT, KIND_INDEX_K):
                entries = st.page_tables.get(kind_id, ())
                if type(entries) is FlatPageTable:
                    tables[(slot, kind_id)] = [
                        page if page >= 0 else 0 for page in entries.phys
                    ]
                    continue
                tables[(slot, kind_id)] = [
                    entry[1] if entry is not None else 0
                    for entry in entries
                ]
        return tables

    def _resolve_member_tokens(
        self,
        member: StepMember,
        state: SlotState,
        step_tokens: list[int],
    ) -> list[int] | None:
        if member.input_source == InputSource.TOKENS:
            return step_tokens[member.tokens_offset : member.tokens_offset + member.tokens_len]
        if member.input_source == InputSource.USE_LAST_SAMPLED:
            if state.last_sampled_token is not None:
                return [state.last_sampled_token]
            if 0 <= member.slot < self.max_seqs and self._slot_gpu_last_sampled[member.slot]:
                return [0]
            return None
        if member.input_source == InputSource.USE_DRAFT_BUFFER:
            req_k = int(member.spec_width)
            gpu_ready = (
                0 < req_k < len(_GPU_VERIFY_ROWS)
                and 0 <= member.slot < self.max_seqs
                and self._slot_gpu_last_sampled[member.slot]
                and self._slot_gpu_draft_valid[member.slot]
            )
            if gpu_ready and getattr(self, "_verify_require_gpu_draft_cg", False):
                return _GPU_VERIFY_ROWS[req_k]
            if state.last_sampled_token is not None:
                if req_k > 0:
                    if len(state.draft_tokens) >= req_k:
                        return [state.last_sampled_token, *state.draft_tokens[:req_k]]
                    return None
                if not state.draft_tokens:
                    return None
                return [state.last_sampled_token, *state.draft_tokens]
            return None
        return None

    def _update_engram_lookback(self, slot: int, new_tokens: list[int]) -> None:
        assert self.workspace is not None
        fn = getattr(self.workspace, "update_engram_lookback", None)
        if fn is not None:
            fn(slot, new_tokens)

    def _next_prefill_staging(self) -> _PrefillStaging:
        lane = self._prefill_lane
        staging = self._prefill_staging[lane]
        if staging is None or staging.in_flight:
            # A failed launch may have enqueued DMA without returning a handle.
            with torch.inference_mode(False):
                staging = _PrefillStaging(
                    self.max_seqs, pin_memory=self.device.type == "cuda"
                )
            self._prefill_staging[lane] = staging
        self._prefill_lane ^= 1
        staging.scores.clear()
        return staging

    def _get_pin_eager_tokens_out(self, n: int) -> torch.Tensor:
        buf = self._pin_eager_tokens_out
        if buf is None or buf.numel() < n:
            with torch.inference_mode(False):
                buf = torch.empty(
                    (max(n, self.max_seqs, 64),),
                    dtype=torch.int32,
                    pin_memory=(self.device.type == "cuda"),
                )
            self._pin_eager_tokens_out = buf
        return buf[:n]

    def _get_pin_f32_temps(self, n: int) -> torch.Tensor:
        buf = self._pin_f32_temps
        if buf is None or buf.numel() < n:
            with torch.inference_mode(False):
                buf = torch.empty(
                    (max(n, self.max_seqs, 64),),
                    dtype=torch.float32,
                    pin_memory=(self.device.type == "cuda"),
                )
            self._pin_f32_temps = buf
        return buf[:n]

    @torch.inference_mode()
    def execute_step(
        self, step: StepBatch, *, collect_results: bool = True
    ) -> list[MemberResult]:
        self._drain_prefills()
        if self.workspace is None or self.meta_builder is None or self.cfg is None:
            raise RuntimeError("Engine is not initialized")
        if not step.members:
            return []

        if step.mode == ExecMode.SPEC_DRAFT:
            out_d = self._execute_spec_draft(
                step, collect_results=collect_results, async_d2h=False
            )
            assert not isinstance(out_d, PendingStepHandle)
            return out_d
        if step.mode == ExecMode.SPEC_VERIFY:
            out_v = self._execute_spec_verify(
                step, collect_results=collect_results, async_d2h=False
            )
            assert not isinstance(out_v, PendingStepHandle)
            return out_v
        if step.mode == ExecMode.DECODE and any(m.spec_width > 0 for m in step.members):
            out_f = self._execute_fused_spec(
                step, collect_results=collect_results, async_d2h=False
            )
            assert not isinstance(out_f, PendingStepHandle)
            return out_f
        if step.mode in _PREFILL_MODES:
            return self.complete_step_async(
                self.submit_step_async(step, collect_results=collect_results)
            )
        out = self._execute_trunk_step(
            step, collect_results=collect_results, async_d2h=False
        )
        assert not isinstance(out, PendingStepHandle)
        return out

    @torch.inference_mode()
    def submit_step_async(
        self, step: StepBatch, *, collect_results: bool = True
    ) -> PendingStepHandle | list[MemberResult]:
        """Launch a step and return a ``PendingStepHandle`` when async D2H overlap is possible."""
        if self._closed:
            raise RuntimeError("Engine is closed")
        if self.workspace is None or self.meta_builder is None or self.cfg is None:
            raise RuntimeError("Engine is not initialized")
        if not step.members:
            return []
        async_prefill = (
            step.mode in _PREFILL_MODES
            and not self.dry_run
            and self.device.type == "cuda"
            and not any(m.spans for m in step.members)
        )
        if self._pending_prefills:
            slots = {m.slot for m in step.members}
            if not async_prefill or step.lookup is not None or any(
                h.step.lookup is not None
                or (
                    not h.active_slots.isdisjoint(slots)
                    and any(
                        hm.flags & MEMBER_FLAG_SAMPLE
                        and hm.slot in slots and hm.slot in h.active_slots
                        for hm in h.step.members
                    )
                )
                for h in self._pending_prefills
            ):
                self._drain_prefills()
            elif len(self._pending_prefills) == 2:
                self.complete_step_async(self._pending_prefills[0])
        if step.mode == ExecMode.DECODE:
            if any(m.spec_width > 0 for m in step.members):
                res = self._execute_fused_spec(
                    step,
                    collect_results=collect_results,
                    async_d2h=self._allow_zero_sync_async_step,
                )
            else:
                res = self._execute_trunk_step(
                    step, collect_results=collect_results, async_d2h=True
                )
            self._last_pending_handle = res if isinstance(res, PendingStepHandle) else None
            return res
        if step.mode == ExecMode.SPEC_DRAFT:
            res = self._execute_spec_draft(
                step,
                collect_results=collect_results,
                async_d2h=self._allow_zero_sync_async_step,
            )
            self._last_pending_handle = res if isinstance(res, PendingStepHandle) else None
            return res
        if step.mode == ExecMode.SPEC_VERIFY:
            res = self._execute_spec_verify(
                step,
                collect_results=collect_results,
                async_d2h=self._allow_zero_sync_async_step,
            )
            self._last_pending_handle = res if isinstance(res, PendingStepHandle) else None
            return res
        try:
            result = self._execute_trunk_step(
                step, collect_results=collect_results, async_d2h=async_prefill
            )
        except BaseException:
            if step.mode in _PREFILL_MODES:
                self._abort_prefills()
            raise
        if async_prefill and isinstance(result, PendingStepHandle):
            self._pending_prefills.append(result)
            self._last_pending_handle = result
        else:
            self._last_pending_handle = None
        return result

    def _drain_prefills(self) -> None:
        while self._pending_prefills:
            self.complete_step_async(self._pending_prefills[0])

    def _abort_prefills(self) -> None:
        # A partial launch can leave side streams outside the last recorded event.
        while self._pending_prefills:
            with contextlib.suppress(Exception):
                self.complete_step_async(self._pending_prefills[0])
        with contextlib.suppress(Exception):
            self.retire()

    def run_batch(self, submit):
        self._abort_or_drain_pipe_pending(drain=True)
        self._drain_prefills()
        try:
            return super().run_batch(submit)
        except BaseException:
            self._abort_prefills()
            raise

    def _pipeline_prefill(self, submit) -> bool:
        """Decide from the shared wire journal, independently of rank and encoding."""
        from vllm.keel.ipc import codec as c

        batch = submit.step
        allowed_ops = (
            c.MapPagesOp,
            c.AcquireOp,
            c.ReleaseOp,
            c.SaveOp,
            c.RestoreOp,
        )
        if (
            batch is None
            or batch.shape.mode not in _PREFILL_MODES
            or not batch.members
            or submit.ext
            or any(not isinstance(op, allowed_ops) for op in submit.ops)
        ):
            return False
        if batch.step_ext_bytes:
            if not self.registry.prefill_safe(
                batch.ext[: batch.step_ext_bytes]
            ):
                return False
        # A prefill boundary is ordinary metadata. Artifact spans can touch the
        # shared vision cache and must retire before the next launch.
        for m in batch.members:
            if m.chained is not None:
                return False
            if m.ext_len:
                ext = batch.ext[m.ext_offset : m.ext_offset + m.ext_len]
                try:
                    names = self.registry.decode(ext, "member").keys()
                except (LookupError, ValueError, struct.error):
                    return False
                if names != {"vendor.deepseek_v41.prefill"}:
                    return False
        return True

    def _ops_allow_depth2_overlap(
        self,
        ops: Sequence[Any],
        active_slots: set[int],
        step_member_slots: set[int],
    ) -> bool:
        """Allow Depth-2 overlap across routine append/disjoint MapPagesOp and disjoint
        AcquireOp, RestoreOp (handoff or frontier), read-only SaveOp, and ReleaseOp.

        All GPU H2D page-table updates, snapshot unpacks/saves, and batched slot resets
        run on the default CUDA stream strictly behind the pending step's kernels.
        Header checks run off-stream on ``_handoff_check_stream``. Reject any op that can
        mutate an in-flight slot's live pages, trigger page-table reallocation, read an
        uncommitted slot, or conflict with the pending step or same-submit members.
        """
        if not ops:
            return True
        if self.workspace is None:
            return False
        from vllm.keel.ipc import codec as c

        ws = self.workspace
        max_cap = int(ws.max_pages_cap)
        max_seqs = int(ws.max_seqs)
        plan = getattr(self, "plan", None)
        allowed_roles = getattr(self, "_allowed_roles", None)
        if allowed_roles is None and plan is not None:
            allowed_roles = frozenset(plan.get("roles", ()))
        max_active = getattr(self, "_max_active_requests", None)
        if max_active is None:
            max_active = (
                int(plan["limits"]["max_active_requests"])
                if (plan is not None and "limits" in plan)
                else max_seqs
            )
        last_stream = int(getattr(self, "last_stream", 0))
        active_count = len(self.slots)
        gens = getattr(self.slots, "_generations", None)

        released_slots: set[int] = set()
        acquired_slots: dict[int, Any] = {}
        restored_slots: set[int] = set()
        saved_slots: set[int] = set()
        saved_snap_offsets: set[int] = set()
        read_snap_offsets: set[int] = set()
        map_slots: set[int] = set()
        seen_len: dict[tuple[int, int], int] = {}

        for op in ops:
            if isinstance(op, c.AcquireOp):
                slot = op.slot_ref.slot
                was_released = slot in released_slots
                if (
                    not 0 <= slot < max_seqs
                    or slot in active_slots
                    or slot in step_member_slots
                    or slot in acquired_slots
                    or slot in map_slots
                    or slot in restored_slots
                    or slot in saved_slots
                    or (not was_released and self.slots.get(slot) is not None)
                    or (gens is not None and op.slot_ref.generation <= gens[slot])
                    or (
                        allowed_roles is not None
                        and op.role.to_json() not in allowed_roles
                    )
                    or op.stream_id <= last_stream
                    or active_count >= max_active
                ):
                    return False
                if was_released:
                    released_slots.discard(slot)
                last_stream = op.stream_id
                active_count += 1
                acquired_slots[slot] = op.slot_ref
            elif isinstance(op, c.MapPagesOp):
                if (
                    not op.pages
                    or op.kind not in (KIND_MLA_LATENT, KIND_INDEX_K)
                    or op.first_page < 0
                    or op.first_page + len(op.pages) > max_cap
                ):
                    return False
                slot = op.slot_ref.slot
                if slot in released_slots or slot in saved_slots:
                    return False
                if slot in acquired_slots:
                    if acquired_slots[slot] != op.slot_ref:
                        return False
                else:
                    st = self.slots.get(slot)
                    if st is None or st.ref != op.slot_ref:
                        return False
                    if slot in active_slots:
                        key = (slot, op.kind)
                        cur_len = seen_len.get(
                            key, len(st.page_phys_tables.get(op.kind, ()))
                        )
                        if op.first_page < cur_len:
                            return False
                        seen_len[key] = op.first_page + len(op.pages)
                map_slots.add(slot)
            elif isinstance(op, c.RestoreOp):
                slot = op.slot_ref.slot
                if (
                    slot in active_slots
                    or slot in step_member_slots
                    or slot in released_slots
                    or slot in saved_slots
                ):
                    return False
                if slot in acquired_slots:
                    if acquired_slots[slot] != op.slot_ref:
                        return False
                else:
                    st = self.slots.get(slot)
                    if st is None or st.ref != op.slot_ref:
                        return False
                if op.snapshots:
                    if (
                        len(op.snapshots) != 1
                        or op.snapshots[0].kind != KIND_SWA_STATE
                        or not (op.handoff or self.reusable_frontier)
                        or not ws.has_snapshot_slot(op.snapshots[0].offset)
                    ):
                        return False
                    snap_off = op.snapshots[0].offset
                    if snap_off in saved_snap_offsets:
                        return False
                    read_snap_offsets.add(snap_off)
                restored_slots.add(slot)
            elif isinstance(op, c.SaveOp):
                slot = op.slot_ref.slot
                if (
                    slot in active_slots
                    or slot in step_member_slots
                    or slot in released_slots
                    or slot in acquired_slots
                    or slot in restored_slots
                ):
                    return False
                st = self.slots.get(slot)
                if st is None or st.ref != op.slot_ref or st.position != op.position:
                    return False
                if (
                    len(op.targets) != 1
                    or op.targets[0].kind != KIND_SWA_STATE
                    or not (op.handoff or self.reusable_frontier)
                    or not ws.has_snapshot_slot(op.targets[0].offset)
                ):
                    return False
                target_off = op.targets[0].offset
                if target_off in saved_snap_offsets or target_off in read_snap_offsets:
                    return False
                saved_snap_offsets.add(target_off)
                saved_slots.add(slot)
            elif isinstance(op, c.ReleaseOp):
                slot = op.slot_ref.slot
                if (
                    slot in active_slots
                    or slot in step_member_slots
                    or slot in released_slots
                    or slot in map_slots
                    or slot in acquired_slots
                    or slot in restored_slots
                    or slot in saved_slots
                ):
                    return False
                st = self.slots.get(slot)
                if st is None or st.ref != op.slot_ref:
                    return False
                released_slots.add(slot)
                active_count -= 1
            else:
                return False
        return True

    @staticmethod
    def _needs_non_logprob_custom_sampling(
        st: SlotState,
        *,
        lookahead_tokens: int,
        native_filtered: bool,
        native_banned: bool,
        member_tokens: Sequence[int] | None = None,
    ) -> bool:
        if needs_python_custom_sampling(
            st,
            lookahead_tokens=lookahead_tokens,
            native_filtered=native_filtered,
            native_banned=native_banned,
            member_tokens=member_tokens,
        ):
            return True
        s = st.sampling
        return (
            s.repetition_penalty != 1.0
            or s.presence_penalty != 0.0
            or s.frequency_penalty != 0.0
        )

    def _check_spec_schedule(self, ticket, batch, valid):
        ring = self._mask_ring
        arena = getattr(ring, "_shared_arena", None)
        if arena is None:
            return
        draft = batch.shape.mode == ExecMode.SPEC_DRAFT
        phase = "draft" if draft else "verify"
        check_digest = getattr(arena, "check_decision_digest", None)

        # Include adaptive-verify policy, confidence readiness, and captured Verify
        # graph plan capability in the Verify schedule consensus so single-rank
        # configuration or graph-plan divergence aborts before replay/fallback fork.
        adv_mode_code = 0
        adv_min_b = 0
        adv_min_k = 0
        adv_width_ovr = 0
        adv_ratio_bits = 0
        adv_surv_bits = 0
        adv_explicit = 0
        conf_head_ok = 0
        conf_slots = None
        verify_plan_sig = 0
        if not draft:
            adv_mode = adaptive_verify_mode()
            adv_mode_code = 0 if adv_mode == "0" else (2 if adv_mode == "1" else 1)
            adv_min_b = int(adaptive_verify_min_batch(adv_mode))
            adv_min_k = int(adaptive_verify_min_k())
            ovr = adaptive_verify_width_override()
            adv_width_ovr = 0 if ovr is None else int(ovr)
            ratio_f = float(adaptive_verify_budget_ratio())
            if not math.isfinite(ratio_f):
                adv_ratio_bits = 0x7FF8000000000000
            else:
                if ratio_f == 0.0:
                    ratio_f = 0.0
                adv_ratio_bits = struct.unpack("<Q", struct.pack("<d", ratio_f))[0]
            surv_f = float(adaptive_verify_min_survival())
            if not math.isfinite(surv_f):
                adv_surv_bits = 0x7FF8000000000000
            else:
                if surv_f == 0.0:
                    surv_f = 0.0
                adv_surv_bits = struct.unpack("<Q", struct.pack("<d", surv_f))[0]
            adv_explicit = 1 if has_explicit_adaptive_verify_override() else 0
            draft_m = getattr(getattr(self, "model", None), "draft", None)
            conf_head_ok = 1 if confidence_head_ready(draft_m, mode=adv_mode) else 0
            conf_slots = getattr(
                getattr(self, "mtp_executor", None), "confidence_slots", None
            )
            runner = getattr(self, "cuda_graph_runner", None)
            if runner is not None:
                b_rows = (
                    runner.select_bucket(ExecMode.SPEC_VERIFY, len(valid))
                    if hasattr(runner, "select_bucket") and valid
                    else len(valid)
                )
                sig_fn = getattr(runner, "verify_plan_signature", None)
                if sig_fn is not None and b_rows is not None:
                    verify_plan_sig = int(sig_fn(b_rows))

        # All TP ranks participate unconditionally on every round. Domain bit 0
        # separates the fast unconstrained integer hash (0) from the full
        # constraint/pending blake2b digest (1) so any single-rank divergence
        # fails immediately without skipped votes or stall timeouts.
        if check_digest is not None and ring._pending is None:
            all_unconstrained = True
            for _, _, st, _ in valid:
                if (
                    st.grammar_matcher is not None
                    or st.constraint is not None
                    or st._constraint_tracker is not None
                ):
                    all_unconstrained = False
                    break
            if all_unconstrained:
                mask64 = 0xFFFFFFFFFFFFFFFF
                prime = 0x100000001B3
                eos = self.verify_executor.constraint_eos_id
                h = 0xCBF29CE484222325
                h = ((h ^ (int(ticket) & mask64)) * prime) & mask64
                h = ((h ^ (1 if draft else 0)) * prime) & mask64
                h = ((h ^ (1 if self._draft_require_gpu_verify_cg else 0)) * prime) & mask64
                h = ((h ^ (1 if self._verify_require_gpu_draft_cg else 0)) * prime) & mask64
                h = ((h ^ ((-1 if eos is None else int(eos)) & mask64)) * prime) & mask64
                h = ((h ^ (int(ring.sequence) & mask64)) * prime) & mask64
                h = ((h ^ len(valid)) * prime) & mask64
                if not draft:
                    adv_flags = (
                        adv_mode_code
                        | (adv_explicit << 2)
                        | (conf_head_ok << 3)
                    )
                    h = ((h ^ (adv_flags & mask64)) * prime) & mask64
                    h = ((h ^ (adv_min_b & mask64)) * prime) & mask64
                    h = ((h ^ (adv_min_k & mask64)) * prime) & mask64
                    h = ((h ^ (adv_width_ovr & mask64)) * prime) & mask64
                    h = ((h ^ (adv_ratio_bits & mask64)) * prime) & mask64
                    h = ((h ^ (adv_surv_bits & mask64)) * prime) & mask64
                    h = ((h ^ (verify_plan_sig & mask64)) * prime) & mask64
                last_sampled = self._slot_gpu_last_sampled
                draft_valid = self._slot_gpu_draft_valid
                for _, _, st, _ in valid:
                    slot = st.slot
                    h = ((h ^ (slot & mask64)) * prime) & mask64
                    h = ((h ^ (int(st.ref.generation) & mask64)) * prime) & mask64
                    h = ((h ^ (int(st.position) & mask64)) * prime) & mask64
                    flags = (
                        (1 if st.finished else 0)
                        | (2 if st.in_thinking else 0)
                        | (4 if last_sampled[slot] else 0)
                        | (8 if draft_valid[slot] else 0)
                        | (16 if st.control_gate_spec is not None else 0)
                        | (32 if (conf_slots is not None and slot in conf_slots) else 0)
                    )
                    h = ((h ^ flags) * prime) & mask64
                    h = ((h ^ (int(st.control_gate_state) & mask64)) * prime) & mask64
                    guard = (
                        -1
                        if st.control_gate_spec is None
                        else int(st.effective_verify_guard_token())
                    )
                    h = ((h ^ (guard & mask64)) * prime) & mask64
                    h = ((h ^ (int(st.thinking_tokens_used) & mask64)) * prime) & mask64
                h ^= h >> 33
                h = (h * 0xFF51AFD7ED558CCD) & mask64
                h ^= h >> 33
                check_digest(
                    ticket,
                    phase,
                    h & ~1,
                    local_desc=("unconstrained", ring.sequence, len(valid)),
                )
                return
        steps = (
            ops.DRAFT_BLOCK_SIZE + 1 if draft
            else 1 + max((int(m.spec_width) for _, m, _, _ in valid), default=0)
        )
        rows = []
        for _, _, st, _ in valid:
            plan = None
            if is_device_plan_slot(st):
                info = st.grammar_matcher.device_plan(steps=steps)
                if info is not None:
                    plan = (int(info[1]), int(info[2]))
            tracker = st._constraint_tracker
            rows.append(
                (
                    st.slot, st.ref.generation, st.position, st.finished,
                    st.is_constraint_active(), st.needs_trigger_preview(steps - 1),
                    tracker.trigger_progress if tracker is not None else None,
                    st.control_gate_state, st.effective_verify_guard_token(),
                    st.in_thinking, st.thinking_tokens_used, plan,
                    self._slot_gpu_last_sampled[st.slot],
                    self._slot_gpu_draft_valid[st.slot],
                    bool(conf_slots is not None and st.slot in conf_slots),
                )
            )
        adv_key = (
            None
            if draft
            else (
                adv_mode_code,
                adv_min_b,
                adv_min_k,
                adv_width_ovr,
                adv_ratio_bits,
                adv_surv_bits,
                adv_explicit,
                conf_head_ok,
                verify_plan_sig,
            )
        )
        key = (
            self._draft_require_gpu_verify_cg, self._verify_require_gpu_draft_cg,
            self.verify_executor.constraint_eos_id, ring.sequence,
            ring._pending is not None, adv_key, rows,
        )
        if check_digest is not None:
            digest = (
                int.from_bytes(
                    hashlib.blake2b(repr((ticket, phase, key)).encode(), digest_size=8).digest(),
                    "little",
                )
                | 1
            )
            check_digest(ticket, phase, digest, local_desc=key)
        else:
            arena.check_decision(ticket, phase, key)

    def _can_overlap_draft_verify(
        self,
        draft_submit: Any,
        verify_submit: Any,
        active_slots: set[int],
        trace: _StepBubbleToken | None = None,
        *,
        runner: CudaGraphBucketRunner | None = None,
    ) -> bool:
        """Return True when ``verify_submit`` can launch on GPU immediately behind ``draft_submit``."""
        c = _codec
        p = _protocol

        if (
            self.dry_run
            or self.device.type != "cuda"
            or not self.enable_cuda_graph
            or self.workspace is None
            or draft_submit.step is None
            or verify_submit.step is None
            or draft_submit.step.shape.mode != ExecMode.SPEC_DRAFT
            or verify_submit.step.shape.mode != ExecMode.SPEC_VERIFY
            or self._last_async_draft_count != len(draft_submit.step.members)
            or not draft_submit.step.members
            or not verify_submit.step.members
        ):
            return False
        d_members = draft_submit.step.members
        v_members = verify_submit.step.members
        d_single = len(d_members) == 1
        v_single = len(v_members) == 1
        if d_single:
            d0 = d_members[0]
            d0_slot = d0.slot_ref.slot
            d0_width = int(d0.spec_width)
            draft_width_by_slot: dict[int, int] | None = None
        else:
            d0_slot = -1
            d0_width = 0
            draft_width_by_slot = {
                m.slot_ref.slot: int(m.spec_width) for m in d_members
            }
            if len(draft_width_by_slot) != len(d_members):
                return _reject_overlap(trace, "duplicate_draft_slot")
        if v_single:
            v_slot0 = v_members[0].slot_ref.slot
            v_slots = [v_slot0]
            v_slots_set = {v_slot0} if verify_submit.ops else None
        else:
            v_slots = [m.slot_ref.slot for m in v_members]
            v_slots_set = set(v_slots)
            if len(v_slots_set) != len(v_slots):
                return False
        if verify_submit.ops:
            assert v_slots_set is not None
            if not self._ops_allow_depth2_overlap(
                verify_submit.ops, active_slots, v_slots_set
            ):
                return False
        sep_idx = getattr(self, "_cached_gather_sep_idx", None)
        if sep_idx is None:
            from .step_context import _gather_op_supports_separate_idx

            sep_idx = _gather_op_supports_separate_idx()
            self._cached_gather_sep_idx = sep_idx
        if not sep_idx:
            if v_slots_set is None:
                v_slots_set = set(v_slots)
            if (
                not self.workspace.slots_have_identical_mla_idx(v_slots)
                or any(
                    isinstance(op, c.MapPagesOp) and op.slot_ref.slot in v_slots_set
                    for op in verify_submit.ops
                )
            ):
                return False
        first_w = int(v_members[0].spec_width)
        if not 1 <= first_w <= ops.DRAFT_BLOCK_SIZE:
            return False
        native_filt = getattr(self, "_cached_native_filt", None)
        if native_filt is None:
            native_filt = has_native_filtered_sampling()
            self._cached_native_filt = native_filt
        if runner is not None and not native_filt:
            return _reject_overlap(trace, "verify_sampler")
        shared_host = getattr(
            self.verify_executor, "followerless_shared_grammar", False
        )
        max_pos = 0
        any_want_lp = False
        uniform_lp_k: int | None = None
        any_constraint_or_gate = False
        for m in v_members:
            if m.action != p.StepAction.VERIFY or int(m.spec_width) != first_w:
                return False
            slot = m.slot_ref.slot
            st = self.slots.get(slot)
            if (st is None or st.ref != m.slot_ref or st.finished
                    or st.frozen or st.staged_inactive):
                return False
            pos = st.position if m.flags & MEMBER_FLAG_DEPENDENT_POS else m.position
            max_pos = max(pos, max_pos)
            if m.input_source == p.InputSource.CHAINED:
                if (
                    m.chained is None
                    or m.chained.result_kind != p.ChainResultKind.DRAFT_PROPOSAL
                    or m.chained.producer_slot_ref != m.slot_ref
                ):
                    return False
                if shared_host and st.is_constraint_active() and not (
                    is_device_plan_slot(st)
                    and st.grammar_matcher.device_plan(steps=first_w + 1) is not None
                ) and (
                    self._mask_ring is None or pos != st.position
                    or not self._mask_ring.has_pending_row(
                        st, first_w + 1, m.chained.producer_ticket
                    )
                ):
                    return _reject_overlap(trace, "draft_sync_mask")
                if d_single:
                    if slot == d0_slot:
                        if m.chained.producer_ticket != draft_submit.ticket or first_w != d0_width:
                            return False
                    elif m.chained.producer_ticket != st.draft_ticket or first_w != st.draft_width:
                        return False
                elif draft_width_by_slot is not None and slot in draft_width_by_slot:
                    if (
                        m.chained.producer_ticket != draft_submit.ticket
                        or int(m.spec_width) != draft_width_by_slot[slot]
                    ):
                        return False
                elif (
                    m.chained.producer_ticket != st.draft_ticket
                    or first_w != st.draft_width
                ):
                    return False
                if not (
                    0 <= slot < self.max_seqs
                    and st.last_sampled_token is not None
                    and self._slot_gpu_last_sampled[slot]
                    and self._slot_gpu_draft_valid[slot]
                ):
                    return False
            elif not (
                m.input_source == p.InputSource.TOKENS
                and m.chained is None
                and m.tokens_len == first_w + 1
            ):
                return False
            sp = st.sampling
            if not (
                native_filt
                and not st.banned_tokens
                and st.grammar_matcher is None
                and st.constraint is None
                and st.control_gate_spec is None
                and not st.in_thinking
                and sp.repetition_penalty == 1.0
                and not sp.presence_penalty
                and not sp.frequency_penalty
            ):
                m_toks = (
                    verify_submit.step.tokens[
                        m.tokens_offset : m.tokens_offset + m.tokens_len
                    ]
                    if m.input_source == p.InputSource.TOKENS
                    else None
                )
                if needs_python_custom_sampling(
                    st,
                    lookahead_tokens=first_w + 1,
                    native_filtered=native_filt,
                    native_banned=len(st.banned_tokens) <= _UNIFIED_BANNED_CAP,
                    member_tokens=m_toks,
                ):
                    return False
            want_lp = bool(m.flags & MEMBER_FLAG_SCORES) or st.logprobs is not None
            if (want_lp or sp.repetition_penalty != 1.0
                    or sp.presence_penalty or sp.frequency_penalty):
                any_want_lp = True
                uniform_lp_k = max(uniform_lp_k or 0, int(st.logprobs or 0))
            any_constraint_or_gate = any_constraint_or_gate or (
                has_fused_constraints(st) or st.in_thinking
            )
        if any_want_lp:
            if (
                not native_filt
                or len(v_members) > 128
                or any_constraint_or_gate
                or self.cfg is None
                or uniform_lp_k is None
                or not (0 <= uniform_lp_k <= min(128, int(self.cfg.vocab_size)))
                or self.verify_executor is None
                or not bool(getattr(self.verify_executor, "_native_topk_lp_avail", False))
                or (
                    self.tp_size > 1
                    and int(getattr(self.verify_executor, "hx_handle", -1)) < 0
                )
            ):
                return False
            runner = self.cuda_graph_runner
        if runner is not None:
            assert self.cfg is not None
            vw = first_w + 1
            if first_w > self.cfg.max_spec_tokens or len(v_members) * vw > min(
                self.max_batch_tokens, self.workspace.max_verify_rows
            ):
                return _reject_overlap(trace, "verify_capacity")
            rows = runner.select_bucket(ExecMode.SPEC_VERIFY, len(v_members))
            if rows is None or (any_want_lp and rows > 128):
                return _reject_overlap(trace, "verify_bucket")
            regime = context_regime_for_max_seq(self.cfg, max_pos + vw)
            # Only full adaptive graphs can narrow the scheduled block.
            minimum = vw if any_want_lp or vw > ops.DRAFT_BLOCK_SIZE else 2
            if runner.max_verify_width(rows, any_want_lp, regime) < minimum:
                return _reject_overlap(trace, "verify_graph_width_or_context")
        return True

    def _can_overlap_verify_draft(
        self,
        verify_submit: Any,
        draft_submit: Any,
        active_slots: set[int],
        trace: _StepBubbleToken | None = None,
        *,
        runner: CudaGraphBucketRunner | None = None,
    ) -> bool:
        """Return True when ``draft_submit`` can launch on GPU immediately behind ``verify_submit``."""
        p = _protocol
        native_filt = getattr(self, "_cached_native_filt", None)
        if native_filt is None:
            native_filt = has_native_filtered_sampling()
            self._cached_native_filt = native_filt

        if (
            self.dry_run
            or self.device.type != "cuda"
            or not self.enable_cuda_graph
            or self.workspace is None
            or not (self.enable_draft and self.cfg is not None and self.cfg.num_draft_layers > 0)
            or verify_submit.step is None
            or draft_submit.step is None
            or verify_submit.step.shape.mode != ExecMode.SPEC_VERIFY
            or draft_submit.step.shape.mode != ExecMode.SPEC_DRAFT
            or self._last_async_verify_count != len(verify_submit.step.members)
            or not verify_submit.step.members
            or not draft_submit.step.members
            or not native_filt
        ):
            return _reject_overlap(trace, "verify_ineligible")
        d_members = draft_submit.step.members
        v_members = verify_submit.step.members
        d_count = len(d_members)
        if d_count == 1:
            if draft_submit.ops and not self._ops_allow_depth2_overlap(
                draft_submit.ops, active_slots, {d_members[0].slot_ref.slot}
            ):
                return _reject_overlap(trace, "slot_ops")
        else:
            d_slots_set = {m.slot_ref.slot for m in d_members}
            if len(d_slots_set) != d_count:
                return _reject_overlap(trace, "duplicate_draft_slot")
            if not self._ops_allow_depth2_overlap(
                draft_submit.ops, active_slots, d_slots_set
            ):
                return _reject_overlap(trace, "slot_ops")
        v_single = len(v_members) == 1
        if v_single:
            v0 = v_members[0]
            v0_slot = v0.slot_ref.slot
            verify_by_slot: dict[int, Any] | None = None
        else:
            v0 = None
            v0_slot = -1
            verify_by_slot = {m.slot_ref.slot: m for m in v_members}
            if len(verify_by_slot) != len(v_members):
                return _reject_overlap(trace, "duplicate_verify_slot")
        max_draft_width = 0
        stochastic = False
        for m in d_members:
            if (
                m.action != p.StepAction.DRAFT
                or not 1 <= int(m.spec_width) <= ops.DRAFT_BLOCK_SIZE
                or m.input_source != p.InputSource.CHAINED
                or m.chained is None
                or m.chained.result_kind != p.ChainResultKind.LAST_SAMPLED
                or m.chained.producer_slot_ref != m.slot_ref
                or not (m.flags & MEMBER_FLAG_DEPENDENT_POS)
            ):
                return _reject_overlap(trace, "draft_chain")
            slot = m.slot_ref.slot
            verifier = (
                (v0 if slot == v0_slot else None)
                if v_single
                else verify_by_slot.get(slot)  # type: ignore[union-attr]
            )
            if verifier is not None and (
                verifier.slot_ref != m.slot_ref
                or m.chained.producer_ticket != verify_submit.ticket
            ):
                return _reject_overlap(trace, "slot_generation")
            st = self.slots.get(slot)
            if (st is None or st.ref != m.slot_ref or st.finished
                    or st.frozen or st.staged_inactive):
                return _reject_overlap(trace, "slot_not_live")
            if not (0 <= slot < self.max_seqs and self._slot_gpu_last_sampled[slot]):
                return _reject_overlap(trace, "last_sampled")
            if len(st.banned_tokens) > _UNIFIED_BANNED_CAP:
                return _reject_overlap(trace, "ban_capacity")
            max_draft_width = max(max_draft_width, int(m.spec_width))
            if not st.draft_greedy and st.sampling.temperature > 0.0:
                stochastic = True
            if verifier is None:
                # A newly ready host has a retired anchor in its own workspace
                # slot. Never borrow a pending Verify cursor for that member.
                if (
                    st.producer != m.chained.producer_ticket
                    or st.producer >= verify_submit.ticket
                    or not st.is_constraint_active() or is_device_plan_slot(st)
                    or st.last_sampled_token is None
                ):
                    return _reject_overlap(trace, "retired_anchor")
                continue
            v_steps = int(verifier.spec_width) + 1
            if (
                st.in_thinking and st.thinking_budget is not None
                and st.thinking_tokens_used + v_steps >= st.thinking_budget
            ):
                return _reject_overlap(trace, "thinking_budget")
            if st.constraint is not None and st.constraint.get("fallback") is not None:
                return _reject_overlap(trace, "constraint_fallback")
            if (
                st.control_gate_spec is not None
                and type(st.control_gate_spec) is not ControlGateSpec
            ) or st.effective_verify_guard_token() == -2:
                return _reject_overlap(trace, "control_gate")
            if st.is_constraint_active():
                # The producer reports a direct plan only for a fully device-backed
                # Verify. Shared host grammar never branches on owner-local state.
                if not self._last_async_verify_constraint_plan_updated:
                    return _reject_overlap(trace, "active_constraint")
                if not is_device_plan_slot(st):
                    return _reject_overlap(trace, "missing_device_plan")
                matcher = st.grammar_matcher
                if matcher.overlap_plan(v_steps, ops.DRAFT_BLOCK_SIZE) is None:
                    if trace is not None:
                        trace.metrics.update(
                            constraint_kind=(st.constraint or {}).get("type"),
                            plan_pop=matcher._plan.max_pop,
                            plan_push=matcher._plan.max_push,
                            stack_bits=matcher._stack.bit_length(),
                        )
                    return _reject_overlap(trace, "device_plan_window")
        if runner is not None:
            rows = runner.select_bucket(ExecMode.SPEC_DRAFT, d_count)
            if rows is None or max_draft_width + 1 > self.max_batch_tokens:
                return _reject_overlap(trace, "draft_bucket")
            trim = bool(getattr(self.mtp_executor, "_has_draft_lm_head", True))
            captured = runner.find_captured_draft_width(
                rows, stochastic, max_draft_width, int(self.cfg.max_spec_tokens),
                banned_cap=_UNIFIED_BANNED_CAP, trim_lm=trim,
            )
            if captured is None:
                return _reject_overlap(trace, "draft_graph_width")
        return True

    def _can_overlap_fused_spec(
        self,
        prev_submit: Any,
        next_submit: Any,
        active_slots: set[int],
    ) -> bool:
        """Return True when ``next_submit`` (FusedSpec) can launch on GPU behind ``prev_submit``."""
        eligible = self._local_fused_overlap(prev_submit, next_submit, active_slots)
        if (
            self._fused_engram_requested()
            and next_submit.step is not None
            and next_submit.step.shape.mode == ExecMode.DECODE
            and next_submit.step.shape.spec_width > 0
        ):
            return self._fused_engram_agree(("overlap",) if eligible else None)
        return eligible

    def _local_fused_overlap(
        self, prev_submit: Any, next_submit: Any, active_slots: set[int]
    ) -> bool:
        from vllm.keel.ipc import protocol as p

        if (
            self.dry_run
            or self.device.type != "cuda"
            or not self.enable_cuda_graph
            or self.workspace is None
            or not (self.enable_draft and self.cfg is not None and self.cfg.num_draft_layers > 0)
            or prev_submit.step is None
            or next_submit.step is None
            or next_submit.step.shape.mode != ExecMode.DECODE
            or int(next_submit.step.shape.spec_width) <= 0
            or next_submit.step.step_ext_bytes != 0
            or not prev_submit.step.members
            or not next_submit.step.members
            or len(next_submit.step.members) > FUSED_SPEC_FAST_MAX_BATCH
            or not has_native_filtered_sampling()
        ):
            return False
        prev_mode = prev_submit.step.shape.mode
        if prev_mode == ExecMode.DECODE:
            if self._last_async_fused_count != len(prev_submit.step.members):
                return False
        elif prev_mode == ExecMode.SPEC_VERIFY:
            if getattr(getattr(self.model, "engram", None), "enabled", False):
                # Split Verify advances the host history only at retirement.
                return False
            if self._last_async_verify_count != len(prev_submit.step.members):
                return False
        else:
            return False

        n_members = next_submit.step.members
        n_slots_set = {m.slot_ref.slot for m in n_members}
        if self._fused_engram_requested() and (
            self._fused_spec_engram_coord is None
            or not self._fused_invalidated_slots.isdisjoint(n_slots_set)
        ):
            return False
        if not self._ops_allow_depth2_overlap(next_submit.ops, active_slots, n_slots_set):
            return False
        prev_slots = {m.slot_ref.slot for m in prev_submit.step.members}
        first_w = int(n_members[0].spec_width)
        if first_w <= 0:
            return False
        for m in n_members:
            if (
                m.action != p.StepAction.DECODE
                or int(m.spec_width) != first_w
                or m.input_source != p.InputSource.CHAINED
                or m.chained is None
                or m.chained.result_kind != p.ChainResultKind.LAST_SAMPLED
                or m.chained.producer_ticket != prev_submit.ticket
                or not (m.flags & MEMBER_FLAG_DEPENDENT_POS)
            ):
                return False
            slot = m.slot_ref.slot
            if slot not in prev_slots:
                return False
            st = self.slots.get(slot)
            if (st is None or st.ref != m.slot_ref or st.finished
                    or st.frozen or st.staged_inactive):
                return False
            if not (0 <= slot < self.max_seqs and self._slot_gpu_last_sampled[slot]):
                return False
            if (
                bool(m.flags & MEMBER_FLAG_SCORES)
                or st.logprobs is not None
                or st.has_possible_gate_transition()
                or st.grammar_matcher is not None
                or st.constraint is not None
                or len(st.banned_tokens) > _UNIFIED_BANNED_CAP
            ):
                return False
            if self._needs_non_logprob_custom_sampling(
                st,
                lookahead_tokens=first_w + 1,
                native_filtered=True,
                native_banned=True,
                member_tokens=None,
            ):
                return False
        return True

    def _pipe_enter_idle_gate(self) -> None:
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is not None and not self._pipe_idle_held:
            gpu_idle.__enter__()
            self._pipe_idle_held = True

    def _pipe_exit_idle_gate(self, *, failed: bool = False) -> None:
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is not None and self._pipe_idle_held:
            self._pipe_idle_held = False
            if failed:
                gpu_idle.__exit__(RuntimeError, RuntimeError("pipeline_failed"), None)
            else:
                gpu_idle.__exit__(None, None, None)

    def has_pending_step(self) -> bool:
        return self._pipe_pending is not None

    def pending_step_requires_tp_confirm(self) -> bool:
        """Peer mask publication errors are observed during retirement."""
        handle = self._last_pending_handle
        return (
            self.has_pending_step()
            and handle is not None
            and handle.requires_tp_confirm
        )

    def is_pending_step_ready(self) -> bool:
        entry = self._pipe_pending
        if entry is None:
            return True
        ev = entry[5]
        if ev is None:
            return True
        handle = self._last_pending_handle
        if handle is None or handle.d2h_event is not ev:
            return bool(ev.query())
        if not handle.d2h_ready:
            handle.d2h_ready = bool(ev.query())
        return handle.d2h_ready

    def pending_step_event(self):
        entry = self._pipe_pending
        return entry[5] if entry is not None else None

    def _retire_pipe_pending(
        self,
        *,
        encode: bool | None = None,
        tracer: Any = None,
        successor: _StepBubbleToken | None = None,
        defer_encoding: list | None = None,
    ) -> bytes | None:
        from vllm.keel.ipc import codec as c

        entry = self._pipe_pending
        if entry is None:
            return None
        (
            finish,
            token,
            _submit,
            _async_kind,
            _active,
            _d2h_event,
            _non_sample_members,
            entry_encode,
            entry_tracer,
        ) = entry
        self._pipe_pending = None
        use_encode = entry_encode if encode is None else encode
        use_tracer = tracer if tracer is not None else entry_tracer
        if successor is not None:
            retire_start = time.perf_counter_ns()
        failed = True
        try:
            done = finish()
            encoded = None
            if use_encode and done is not None:
                if defer_encoding is not None:
                    defer_encoding.append(done)
                else:
                    encoded = c.encode_step_done(done)
            if token is not None and use_tracer is not None:
                use_tracer.end_step(
                    token, engine=self, pipelined=True,
                    swmr_wait_us=(
                        use_tracer.take_swmr_wait_us()
                        if isinstance(use_tracer, _StepBubbleTracer) else None
                    ),
                )
            failed = False
            return encoded
        finally:
            if successor is not None:
                successor.metrics["predecessor_retire_us"] += (
                    time.perf_counter_ns() - retire_start
                ) / 1000
            self._pipe_exit_idle_gate(failed=failed)

    def _abort_or_drain_pipe_pending(self, *, drain: bool) -> None:
        if self._pipe_pending is None:
            return
        if drain:
            try:
                self._retire_pipe_pending(encode=False)
            except BaseException:
                self._pipe_pending = None
                self._pipe_exit_idle_gate(failed=True)
                self._overlapped_draft_slots.clear()
                self._verify_invalidated_draft_slots.clear()
                self._overlapped_fused_slots.clear()
                self._fused_invalidated_slots.clear()
                self._abort_prefills()
                raise
        else:
            with contextlib.suppress(Exception):
                self._retire_pipe_pending(encode=False)
            self._pipe_pending = None
            self._pipe_exit_idle_gate(failed=True)
            self._overlapped_draft_slots.clear()
            self._verify_invalidated_draft_slots.clear()
            self._overlapped_fused_slots.clear()
            self._fused_invalidated_slots.clear()

    def _can_overlap_prefill_steps(
        self,
        pending_entry: Any,
        next_submit: Any,
        next_touched: set[int],
    ) -> tuple[bool, list[tuple[Any, int, int]]]:
        """Return (can_overlap, pre_advance_list) for Prefill(t) -> Prefill(t+1)."""
        from vllm.keel.ipc import codec as c

        _fin, _tok, sub_p, async_kind, active_p, _ev, non_sample_p, _enc, _tr = pending_entry
        if async_kind != "prefill" or not self._pipeline_prefill(next_submit):
            return False, []
        ws = self.workspace
        max_cap = int(ws.max_pages_cap) if ws is not None else 0
        seen_len: dict[tuple[int, int], int] = {}
        for op in next_submit.ops:
            slot = op.slot_ref.slot
            if not isinstance(op, c.MapPagesOp):
                if slot in active_p:
                    return False, []
                continue
            if (
                max_cap > 0
                and (op.first_page < 0 or op.first_page + len(op.pages) > max_cap)
            ):
                return False, []
            if slot in active_p:
                if slot not in non_sample_p:
                    return False, []
                st = self.slots.get(slot)
                if st is None or st.ref != op.slot_ref:
                    return False, []
                key = (slot, op.kind)
                cur_len = seen_len.get(
                    key, len(st.page_phys_tables.get(op.kind, ()))
                )
                if op.first_page < cur_len:
                    return False, []
                seen_len[key] = op.first_page + len(op.pages)
        shared = next_touched & active_p
        if not shared:
            return True, []
        # Same-slot overlap is valid only for non-sampling ChunkedPrefill continuation.
        if not shared.issubset(non_sample_p.keys()):
            return False, []
        pre_advance: list[tuple[Any, int, int]] = []
        for s in shared:
            m_prev = non_sample_p[s]
            st = self.slots.get(s)
            if (st is None or st.ref != m_prev.slot_ref or st.finished
                    or st.frozen or st.staged_inactive):
                return False, []
            pre_advance.append(
                (st, m_prev.position + m_prev.tokens_len, m_prev.protected_prefix_end)
            )
        return True, pre_advance

    prepare_pipeline_metadata = staticmethod(decode_pipeline_metadata)

    def _prepare_draft_successor(self, submit) -> _DraftPreparation | None:
        """Resolve only static Draft columns while Verify still owns the cursors."""
        from vllm.keel.ipc import codec as c

        batch = submit.step
        if (
            batch is None
            or batch.shape.mode != ExecMode.SPEC_DRAFT
            or not batch.members
            or any(not isinstance(op, c.MapPagesOp) for op in submit.ops)
        ):
            return None
        states = []
        refs = []
        slots = []
        widths = []
        temperatures = []
        dtemps = []
        for member in batch.members:
            slot = member.slot_ref.slot
            st = self.slots.get(slot)
            if (st is None or st.ref != member.slot_ref or st.finished
                    or st.frozen or st.staged_inactive):
                return None
            states.append(st)
            refs.append(member.slot_ref)
            slots.append(slot)
            widths.append(int(member.spec_width))
            temperature = float(st.sampling.temperature)
            temperatures.append(temperature)
            dtemps.append(0.0 if st.draft_greedy else temperature)
        runner = self.cuda_graph_runner
        bucket = runner.select_bucket(ExecMode.SPEC_DRAFT, len(slots))
        cap = None
        if bucket is not None and self.mtp_executor is not None:
            cap = runner.find_captured_draft_width(
                bucket,
                any(
                    ops.effective_temperature(t, dt) > 0.0
                    for t, dt in zip(temperatures, dtemps, strict=True)
                ),
                max(widths),
                int(self.cfg.max_spec_tokens),
                banned_cap=_UNIFIED_BANNED_CAP,
                trim_lm=getattr(self.mtp_executor, "_has_draft_lm_head", True),
            )
        return _DraftPreparation(
            states, refs, slots, widths, temperatures, dtemps, bucket, cap
        )

    def _submit_steps_persistent(
        self, raw, *, tracer=None, encode: bool = True, drain_end: bool = False,
        first_metadata=None,
    ):
        """Persistent cross-call Depth-2 pipeline for Spec Draft/Verify, Prefill, and Decode."""
        c = _codec
        StepEngine = _StepEngine

        if tracer is None and encode:
            tracer = getattr(self, "_local_tracer", None)
        if self.dry_run or self.device.type != "cuda":
            self._abort_or_drain_pipe_pending(drain=True)
            self._drain_prefills()
            try:
                if not encode:
                    return StepEngine.run_batches_raw_pipelined_no_encode(self, raw)
                return StepEngine.run_batches_raw_pipelined(self, raw, tracer=tracer)
            except BaseException:
                self._abort_prefills()
                raise

        results: list[bytes] = []
        if not raw:
            if drain_end and self._pipe_pending is not None:
                done_b = self._retire_pipe_pending(encode=encode, tracer=tracer)
                if done_b is not None:
                    results.append(done_b)
            return results if encode else None

        self._allow_zero_sync_async_step = self.enable_cuda_graph
        deferred_wire = None
        try:
            for data in raw:
                if first_metadata is None:
                    submit, touched = self.prepare_pipeline_metadata(data)
                else:
                    submit, touched = first_metadata
                    first_metadata = None

                prefill = self._pipeline_prefill(submit)
                draft_prep = None
                deferred_wire = None
                overlapped_draft = False
                overlapped_verify = False
                overlapped_fused = False
                overlap_prefill = False
                overlap_decode = False
                overlap_ops = False
                saved_draft_meta: list[tuple[Any, int, int, int]] = []
                saved_verify_meta: list[tuple[Any, int, int, int]] = []
                saved_fused_meta: list[tuple[Any, int, int, int]] = []
                saved_prefill_meta: list[tuple[Any, int, int]] = []
                added_overlapped_slots: list[int] = []

                tok = (
                    tracer.begin_step(batch=submit, engine=self)
                    if tracer is not None
                    else None
                )
                trace = tok if isinstance(tok, _StepBubbleToken) else None
                if self._pipe_pending is not None:
                    sub_p = self._pipe_pending[2]
                    async_kind = self._pipe_pending[3]
                    active = self._pipe_pending[4]
                    if trace is not None:
                        trace.metrics["overlap_reject_reason"] = (
                            f"{async_kind}_dependency"
                        )
                    # Disjoint slot updates can queue behind the predecessor's
                    # kernels. Keep both ACKs ordered and fence the ops separately.
                    if (
                        submit.step is None and submit.ops
                        and async_kind in ("draft", "verify", "decode", "prefill")
                        and active.isdisjoint(touched)
                        and all(
                            isinstance(op, (c.ReleaseOp, c.MapPagesOp))
                            for op in submit.ops
                        )
                        and self._ops_allow_depth2_overlap(submit.ops, active, set())
                    ):
                        overlap_ops = True
                    elif async_kind == "draft" and self._can_overlap_draft_verify(
                        sub_p, submit, active, trace,
                        runner=getattr(self.verify_executor, "cuda_graph_runner", None),
                    ):
                        for m_d in sub_p.step.members:
                            st_d = self.slots.get(m_d.slot_ref.slot)
                            assert st_d is not None
                            saved_draft_meta.append(
                                (st_d, st_d.protected_r, st_d.draft_ticket, st_d.draft_width)
                            )
                            st_d.protected_r = m_d.protected_prefix_end
                            st_d.draft_ticket = sub_p.ticket
                            st_d.draft_width = m_d.spec_width
                        overlapped_draft = True
                    elif async_kind == "verify" and self._can_overlap_verify_draft(
                        sub_p, submit, active, trace,
                        runner=getattr(self.mtp_executor, "cuda_graph_runner", None),
                    ):
                        for m_v in sub_p.step.members:
                            st_v = self.slots.get(m_v.slot_ref.slot)
                            assert st_v is not None
                            saved_verify_meta.append(
                                (st_v, st_v.protected_r, st_v.producer, st_v.draft_ticket)
                            )
                            st_v.protected_r = m_v.protected_prefix_end
                            st_v.producer = sub_p.ticket
                            st_v.draft_ticket = 0
                        for m_nd in submit.step.members:
                            slot_nd = m_nd.slot_ref.slot
                            self._overlapped_draft_slots.add(slot_nd)
                            added_overlapped_slots.append(slot_nd)
                        overlapped_verify = True
                    elif async_kind in ("fused_spec", "verify") and self._can_overlap_fused_spec(
                        sub_p, submit, active
                    ):
                        for m_p in sub_p.step.members:
                            st_p = self.slots.get(m_p.slot_ref.slot)
                            assert st_p is not None
                            saved_fused_meta.append(
                                (st_p, st_p.protected_r, st_p.producer, st_p.draft_ticket)
                            )
                            st_p.protected_r = m_p.protected_prefix_end
                            st_p.producer = sub_p.ticket
                            st_p.draft_ticket = 0
                        overlapped_fused = True
                    elif async_kind == "prefill" and prefill:
                        can_pf, pre_adv = self._can_overlap_prefill_steps(
                            self._pipe_pending, submit, touched
                        )
                        if can_pf:
                            for st_pf, new_pos, new_pr in pre_adv:
                                saved_prefill_meta.append(
                                    (st_pf, st_pf.position, st_pf.protected_r)
                                )
                                st_pf.position = new_pos
                                st_pf.protected_r = new_pr
                            overlap_prefill = True
                        else:
                            done_b = self._retire_pipe_pending(
                                encode=encode, tracer=tracer, successor=trace
                            )
                            if done_b is not None:
                                results.append(done_b)
                    elif (
                        async_kind == "decode"
                        and submit.step is not None
                        and submit.step.shape.mode == ExecMode.DECODE
                        and active.isdisjoint(
                            {m.slot_ref.slot for m in submit.step.members}
                        )
                        and self._ops_allow_depth2_overlap(
                            submit.ops,
                            active,
                            {m.slot_ref.slot for m in submit.step.members},
                        )
                    ):
                        overlap_decode = True
                    else:
                        if async_kind == "verify":
                            if trace is not None:
                                prep_start = time.perf_counter_ns()
                            try:
                                draft_prep = self._prepare_draft_successor(submit)
                            except BaseException:
                                # A predecessor failure takes precedence over
                                # speculative work on the next ticket.
                                self._retire_pipe_pending(
                                    encode=encode, tracer=tracer, successor=trace
                                )
                                raise
                            if draft_prep is not None:
                                if encode:
                                    deferred_wire = []
                                if trace is not None:
                                    trace.add_elapsed("draft_pre_retire_us", prep_start)
                        done_b = self._retire_pipe_pending(
                            encode=encode, tracer=tracer, successor=trace,
                            defer_encoding=deferred_wire,
                        )
                        if done_b is not None:
                            results.append(done_b)

                self._pipe_enter_idle_gate()
                self._last_async_draft_count = 0
                self._last_async_verify_count = 0
                self._last_async_fused_count = 0
                self._last_async_verify_constraint_plan_updated = False
                self._last_pending_handle = None
                prev_last_ticket = self.last_ticket
                self._verify_require_gpu_draft_cg = overlapped_draft
                self._draft_require_gpu_verify_cg = overlapped_verify
                self._fused_require_gpu_prev_cg = overlapped_fused
                launch = self._launch
                if trace is not None:
                    launch = partial(trace.launch, launch)
                self._prepared_draft = draft_prep
                try:
                    finish = launch(submit, build_done=encode)
                except _VerifyRequiresDraftSyncError as exc:
                    if trace is not None:
                        trace.metrics["overlap_reject_reason"] = exc.reason
                    self._verify_require_gpu_draft_cg = False
                    self.last_ticket = prev_last_ticket
                    for st_d, prev_pr, prev_dt, prev_dw in saved_draft_meta:
                        st_d.protected_r = prev_pr
                        st_d.draft_ticket = prev_dt
                        st_d.draft_width = prev_dw
                    saved_draft_meta.clear()
                    overlapped_draft = False
                    done_b = self._retire_pipe_pending(
                        encode=encode, tracer=tracer, successor=trace
                    )
                    if done_b is not None:
                        results.append(done_b)
                    self._pipe_enter_idle_gate()
                    self._last_pending_handle = None
                    finish = launch(submit, build_done=encode)
                except _DraftRequiresVerifySyncError:
                    if trace is not None:
                        trace.metrics["overlap_reject_reason"] = "verify_sync"
                    self._draft_require_gpu_verify_cg = False
                    self.last_ticket = prev_last_ticket
                    for st_v, prev_pr, prev_prod, prev_dt in saved_verify_meta:
                        st_v.protected_r = prev_pr
                        st_v.producer = prev_prod
                        st_v.draft_ticket = prev_dt
                    saved_verify_meta.clear()
                    for slot_nd in added_overlapped_slots:
                        self._overlapped_draft_slots.discard(slot_nd)
                    added_overlapped_slots.clear()
                    overlapped_verify = False
                    done_b = self._retire_pipe_pending(
                        encode=encode, tracer=tracer, successor=trace
                    )
                    if done_b is not None:
                        results.append(done_b)
                    self._pipe_enter_idle_gate()
                    self._last_pending_handle = None
                    finish = launch(submit, build_done=encode)
                except _FusedRequiresPrevSyncError:
                    if trace is not None:
                        trace.metrics["overlap_reject_reason"] = "fused_sync"
                    self._fused_require_gpu_prev_cg = False
                    self.last_ticket = prev_last_ticket
                    for st_p, prev_pr, prev_prod, prev_dt in saved_fused_meta:
                        st_p.protected_r = prev_pr
                        st_p.producer = prev_prod
                        st_p.draft_ticket = prev_dt
                    saved_fused_meta.clear()
                    overlapped_fused = False
                    done_b = self._retire_pipe_pending(
                        encode=encode, tracer=tracer, successor=trace
                    )
                    if done_b is not None:
                        results.append(done_b)
                    self._pipe_enter_idle_gate()
                    self._last_pending_handle = None
                    finish = launch(submit, build_done=encode)
                except BaseException:
                    self._deferred_retry_ops = None
                    self._verify_require_gpu_draft_cg = False
                    self._draft_require_gpu_verify_cg = False
                    self._fused_require_gpu_prev_cg = False
                    if overlapped_draft:
                        for st_d, prev_pr, prev_dt, prev_dw in saved_draft_meta:
                            st_d.protected_r = prev_pr
                            st_d.draft_ticket = prev_dt
                            st_d.draft_width = prev_dw
                    if overlapped_verify:
                        for st_v, prev_pr, prev_prod, prev_dt in saved_verify_meta:
                            st_v.protected_r = prev_pr
                            st_v.producer = prev_prod
                            st_v.draft_ticket = prev_dt
                        for slot_nd in added_overlapped_slots:
                            self._overlapped_draft_slots.discard(slot_nd)
                    if overlapped_fused:
                        for st_p, prev_pr, prev_prod, prev_dt in saved_fused_meta:
                            st_p.protected_r = prev_pr
                            st_p.producer = prev_prod
                            st_p.draft_ticket = prev_dt
                    if overlap_prefill:
                        for st_pf, prev_pos, prev_pr in saved_prefill_meta:
                            st_pf.position = prev_pos
                            st_pf.protected_r = prev_pr
                    raise
                finally:
                    self._prepared_draft = None
                    self._verify_require_gpu_draft_cg = False
                    self._draft_require_gpu_verify_cg = False
                    self._fused_require_gpu_prev_cg = False

                if (
                    overlapped_draft
                    or overlapped_verify
                    or overlapped_fused
                    or overlap_prefill
                    or overlap_decode
                    or overlap_ops
                ):
                    self._last_zero_sync_overlaps += 1
                    if trace is not None:
                        trace.metrics["overlap_reject_reason"] = None

                handle = self._last_pending_handle
                if trace is not None and handle is not None:
                    handle.finalize = trace.timed_finalize(handle.finalize)
                new_async_kind = ""
                non_sample_members: dict[int, Any] = {}
                if submit.step is not None:
                    mode = submit.step.shape.mode
                    if (
                        mode == ExecMode.SPEC_DRAFT
                        and self._last_async_draft_count == len(submit.step.members)
                        and self._last_async_draft_count > 0
                    ):
                        new_async_kind = "draft"
                    elif (
                        mode == ExecMode.SPEC_VERIFY
                        and self._last_async_verify_count == len(submit.step.members)
                        and self._last_async_verify_count > 0
                    ):
                        new_async_kind = "verify"
                    elif prefill and handle is not None:
                        new_async_kind = "prefill"
                        active_pf = handle.active_slots
                        release_or_save = {
                            op.slot_ref.slot
                            for op in submit.ops
                            if isinstance(op, (c.ReleaseOp, c.SaveOp))
                        }
                        for m_pf in submit.step.members:
                            s_pf = m_pf.slot_ref.slot
                            if (
                                not (m_pf.flags & MEMBER_FLAG_SAMPLE)
                                and s_pf in active_pf
                                and s_pf not in release_or_save
                            ):
                                non_sample_members[s_pf] = m_pf
                    elif (
                        mode == ExecMode.DECODE
                        and int(submit.step.shape.spec_width) > 0
                        and self._last_async_fused_count == len(submit.step.members)
                        and self._last_async_fused_count > 0
                    ):
                        new_async_kind = "fused_spec"
                    elif mode == ExecMode.DECODE and handle is not None:
                        new_async_kind = "decode"

                # A synchronous rejection has no readback of its own, even
                # while the predecessor still owns a Prefill lane.
                d2h_ev = handle.d2h_event if handle is not None else None
                new_entry = (
                    finish,
                    tok,
                    submit,
                    new_async_kind,
                    touched,
                    d2h_ev,
                    non_sample_members,
                    encode,
                    tracer,
                )

                # Retire any overlapped predecessor while the successor runs on GPU.
                old_entry = self._pipe_pending
                self._pipe_pending = new_entry
                if deferred_wire:
                    if trace is not None:
                        encode_start = time.perf_counter_ns()
                    results.append(c.encode_step_done(deferred_wire.pop()))
                    if trace is not None:
                        trace.add_elapsed("predecessor_retire_us", encode_start)
                if old_entry is not None:
                    old_fin, old_tok, _, _, _, _, _, old_enc, old_tr = old_entry
                    if trace is not None:
                        retire_start = time.perf_counter_ns()
                    # Only the predecessor may invalidate this successor. A
                    # slot can be both producer and consumer in a longer chain.
                    if overlapped_fused and handle is not None:
                        self._overlapped_fused_slots.update(handle.active_slots)
                    try:
                        old_done = old_fin()
                    finally:
                        self._overlapped_fused_slots.clear()
                    if overlapped_verify:
                        # The wire tracker, gate, reasoning state and finish reason
                        # are identical on TP followers without a grammar session.
                        retry = any(
                            slot in self._verify_invalidated_draft_slots
                            and (state := self.slots.get(slot)) is not None
                            and not state.finished
                            and state.producer == sub_p.ticket
                            for slot in added_overlapped_slots
                        )
                        ring = self._mask_ring
                        arena = getattr(ring, "_shared_arena", None)
                        if arena is not None:
                            check_digest = getattr(arena, "check_decision_digest", None)
                            ring_pending = ring._pending is not None
                            ring_seq = int(ring.sequence)
                            sorted_succ = sorted(added_overlapped_slots)
                            if (
                                check_digest is not None
                                and not retry
                                and not self._verify_invalidated_draft_slots
                                and not ring_pending
                            ):
                                mask64 = 0xFFFFFFFFFFFFFFFF
                                prime = 0x100000001B3
                                h = ((0xCBF29CE484222325 ^ (int(submit.ticket) & mask64)) * prime) & mask64
                                h = ((h ^ 0x52454452414654) * prime) & mask64
                                h = ((h ^ (ring_seq & mask64)) * prime) & mask64
                                h = ((h ^ len(sorted_succ)) * prime) & mask64
                                last_sampled = self._slot_gpu_last_sampled
                                draft_valid = self._slot_gpu_draft_valid
                                for slot in sorted_succ:
                                    st = self.slots.get(slot)
                                    h = ((h ^ (int(slot) & mask64)) * prime) & mask64
                                    if st is None:
                                        h = ((h ^ 0xFFFFFFFF) * prime) & mask64
                                    else:
                                        h = ((h ^ (int(st.ref.generation) & mask64)) * prime) & mask64
                                        h = ((h ^ (int(st.position) & mask64)) * prime) & mask64
                                        flags = (
                                            (1 if st.finished else 0)
                                            | (2 if st.in_thinking else 0)
                                            | (4 if last_sampled[slot] else 0)
                                            | (8 if draft_valid[slot] else 0)
                                            | (16 if st.is_constraint_active() else 0)
                                        )
                                        h = ((h ^ flags) * prime) & mask64
                                        h = ((h ^ (int(st.control_gate_state) & mask64)) * prime) & mask64
                                        h = ((h ^ (int(st.thinking_tokens_used) & mask64)) * prime) & mask64
                                        h = ((h ^ (int(st.producer) & mask64)) * prime) & mask64
                                        guard = st.effective_verify_guard_token()
                                        h = ((h ^ ((-1 if guard is None else int(guard)) & mask64)) * prime) & mask64
                                h ^= h >> 33
                                h = (h * 0xFF51AFD7ED558CCD) & mask64
                                h ^= h >> 33
                                check_digest(
                                    submit.ticket,
                                    "redraft",
                                    h & ~1,
                                    local_desc=("redraft_fast", ring_seq, len(sorted_succ)),
                                )
                            else:
                                succ_rows = []
                                for slot in sorted_succ:
                                    st = self.slots.get(slot)
                                    if st is None:
                                        succ_rows.append((slot, None))
                                    else:
                                        succ_rows.append(
                                            (
                                                slot,
                                                st.ref.generation,
                                                st.position,
                                                st.finished,
                                                st.in_thinking,
                                                st.thinking_tokens_used,
                                                st.control_gate_state,
                                                st.producer,
                                                st.is_constraint_active(),
                                                st.effective_verify_guard_token(),
                                                self._slot_gpu_last_sampled[slot],
                                                self._slot_gpu_draft_valid[slot],
                                            )
                                        )
                                redraft_key = (
                                    retry,
                                    tuple(sorted(self._verify_invalidated_draft_slots)),
                                    ring_pending,
                                    ring_seq,
                                    tuple(succ_rows),
                                )
                                if check_digest is not None:
                                    digest = (
                                        int.from_bytes(
                                            hashlib.blake2b(
                                                repr((submit.ticket, "redraft", redraft_key)).encode(),
                                                digest_size=8,
                                            ).digest(),
                                            "little",
                                        )
                                        | 1
                                    )
                                    check_digest(
                                        submit.ticket,
                                        "redraft",
                                        digest,
                                        local_desc=redraft_key,
                                    )
                                else:
                                    arena.check_decision(
                                        submit.ticket, "redraft", redraft_key,
                                    )
                        # Rejected members have no Draft finalizer to release them.
                        if not retry:
                            for slot in added_overlapped_slots:
                                if handle is None or slot not in handle.active_slots:
                                    self._overlapped_draft_slots.discard(slot)
                                    self._verify_invalidated_draft_slots.discard(slot)
                        if retry:
                            # Discard the readback without invoking its finalizer:
                            # it would publish proposals for the wrong controls.
                            if d2h_ev is not None:
                                d2h_ev.synchronize()
                            self._pipe_pending = None
                            ring = getattr(self.mtp_executor, "so_mask_ring", None)
                            if ring is None:
                                ring = self._mask_ring
                            if ring is not None:
                                if hasattr(ring, "cancel_pending"):
                                    ring.cancel_pending()
                                else:
                                    ring.discard_pending()
                            for slot in self._overlapped_draft_slots:
                                state = self.slots.get(slot)
                                if state is not None:
                                    state.draft_tokens.clear()
                                    state.draft_ticket = state.draft_width = 0
                                self._slot_gpu_draft_valid[slot] = False
                                if self.mtp_executor is not None:
                                    self.mtp_executor.clear_slot(slot)
                            self._overlapped_draft_slots.clear()
                            self._verify_invalidated_draft_slots.clear()
                            self.last_ticket = prev_last_ticket
                            self._last_pending_handle = None
                            self._last_async_draft_count = 0
                            # _launch reuses the retained ops receipt, then validates
                            # all dependent positions against the retired producer.
                            finish = launch(submit, build_done=encode)
                            handle = self._last_pending_handle
                            if trace is not None:
                                trace.metrics["overlap_reject_reason"] = "redraft"
                                if handle is not None:
                                    handle.finalize = trace.timed_finalize(
                                        handle.finalize
                                    )
                            # Only a full async count admits another overlap.
                            new_async_kind = "draft" if handle is not None else ""
                            self._last_zero_sync_overlaps -= 1
                            self._pipe_pending = (
                                finish, tok, submit, new_async_kind, touched,
                                handle.d2h_event if handle is not None else None,
                                non_sample_members, encode, tracer,
                            )
                        self._deferred_retry_ops = None
                    if encode and old_enc and old_done is not None:
                        results.append(c.encode_step_done(old_done))
                    use_tr = tracer if tracer is not None else old_tr
                    if old_tok is not None and use_tr is not None:
                        use_tr.end_step(
                            old_tok, engine=self, pipelined=True,
                            swmr_wait_us=(
                                use_tr.take_swmr_wait_us()
                                if isinstance(use_tr, _StepBubbleTracer) else None
                            ),
                        )
                    if trace is not None:
                        trace.metrics["predecessor_retire_us"] += (
                            time.perf_counter_ns() - retire_start
                        ) / 1000

                # If the newly launched step is synchronous (not async), retire it now.
                if not new_async_kind:
                    done_b = self._retire_pipe_pending(encode=encode, tracer=tracer)
                    if done_b is not None:
                        results.append(done_b)

            if drain_end and self._pipe_pending is not None:
                done_b = self._retire_pipe_pending(encode=encode, tracer=tracer)
                if done_b is not None:
                    results.append(done_b)
        except BaseException:
            with contextlib.suppress(BaseException):
                self._retire_pipe_pending(encode=False)
            self._pipe_pending = None
            self._pipe_exit_idle_gate(failed=True)
            self._overlapped_draft_slots.clear()
            self._verify_invalidated_draft_slots.clear()
            self._overlapped_fused_slots.clear()
            self._fused_invalidated_slots.clear()
            self._abort_prefills()
            if deferred_wire:
                # Preserve codec error precedence even when Draft launch
                # fails. A failed submit cannot emit a partial receipt list.
                c.encode_step_done(deferred_wire.pop())
            raise
        finally:
            self._deferred_retry_ops = None
            self._allow_zero_sync_async_step = False
            self._verify_require_gpu_draft_cg = False
            self._draft_require_gpu_verify_cg = False
            self._fused_require_gpu_prev_cg = False
        return results if encode else None

    def submit_pipelined_steps_raw(self, raw, *, tracer=None, first_metadata=None):
        return self._submit_steps_persistent(
            raw, tracer=tracer, encode=True, drain_end=False,
            first_metadata=first_metadata,
        )

    def submit_pipelined_steps_raw_no_encode(self, raw):
        return self._submit_steps_persistent(
            raw, tracer=None, encode=False, drain_end=False
        )

    def poll_pipelined_step_raw(self, *, tracer=None):
        if self._pipe_pending is None or not self.is_pending_step_ready():
            return []
        done_b = self._retire_pipe_pending(encode=True, tracer=tracer)
        return [done_b] if done_b is not None else []

    def drain_pipelined_step_raw(self, *, tracer=None):
        if self._pipe_pending is None:
            return []
        done_b = self._retire_pipe_pending(encode=True, tracer=tracer)
        return [done_b] if done_b is not None else []

    def drain_pipelined_step_raw_no_encode(self):
        if self._pipe_pending is None:
            return None
        self._retire_pipe_pending(encode=False, tracer=None)
        return None

    def run_batches_raw_pipelined(self, raw, *, tracer=None):
        self._last_zero_sync_overlaps = 0
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is None:
            return self._submit_steps_persistent(
                raw, tracer=tracer, encode=True, drain_end=True
            )
        with gpu_idle:
            return self._submit_steps_persistent(
                raw, tracer=tracer, encode=True, drain_end=True
            )

    def run_batches_raw_pipelined_no_encode(self, raw):
        self._last_zero_sync_overlaps = 0
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is None:
            return self._submit_steps_persistent(
                raw, tracer=None, encode=False, drain_end=True
            )
        with gpu_idle:
            return self._submit_steps_persistent(
                raw, tracer=None, encode=False, drain_end=True
            )

    def complete_step_async(
        self, pending: PendingStepHandle | list[MemberResult]
    ) -> list[MemberResult]:
        """Synchronize an in-flight ``PendingStepHandle`` and return its ``MemberResult`` list."""
        if not isinstance(pending, PendingStepHandle):
            return pending
        if pending.result is not None:
            return pending.result
        if pending.step.mode in _PREFILL_MODES:
            while self._pending_prefills:
                handle = self._pending_prefills.pop(0)
                if handle.d2h_event is not None and not handle.d2h_ready:
                    handle.d2h_event.synchronize()
                handle.result = handle.finalize()
                if self._last_pending_handle is handle:
                    self._last_pending_handle = None
                if handle is pending:
                    return handle.result
            raise RuntimeError("Unknown or failed prefill handle")
        if pending.d2h_event is not None and not pending.d2h_ready:
            pending.d2h_event.synchronize()
        pending.result = pending.finalize()
        # The finalizer closes over the batch's SlotStates and output journals.
        if self._last_pending_handle is pending:
            self._last_pending_handle = None
        return pending.result

    def _fault_member(self, member: StepMember, code: int) -> MemberResult:
        st = self.slots.get(member.slot)
        pos = st.position if st is not None else member.position
        return MemberResult(slot=member.slot, committed_pos=pos, fault=code)

    def _fault_all_members(self, step: StepBatch, code: int) -> list[MemberResult]:
        return [self._fault_member(m, code) for m in step.members]

    def _has_required_kv_pages(
        self,
        st: SlotState,
        pos0: int,
        qlen: int,
        cached_tokens: int = 0,
    ) -> bool:
        """Verify page-table coverage for uncached long-KV positions ``[max(pos0, cached), pos0+qlen)``."""
        assert self.cfg is not None
        if self.dry_run or not self.cfg.kv_source_layer_ids:
            return True
        assert self.workspace is not None
        if not self.workspace.mla_latent_caches:
            return True
        write_start = max(pos0, cached_tokens)
        write_end = pos0 + qlen
        if write_end <= write_start:
            return True
        page_tokens = self.cfg.page_tokens
        first_page = write_start // page_tokens
        last_page = (write_end - 1) // page_tokens
        for kind_id in (KIND_MLA_LATENT, KIND_INDEX_K):
            raw = st.page_tables.get(kind_id)
            if raw is None or len(raw) <= last_page:
                return False
            if type(raw) is FlatPageTable:
                if first_page == last_page:
                    if raw.phys[first_page] < 0:
                        return False
                elif min(raw.phys[first_page : last_page + 1]) < 0:
                    return False
                continue
            for p_idx in range(first_page, last_page + 1):
                entry = raw[p_idx]
                if entry is None or entry[1] < 0:
                    return False
        return True

    def _model_supports_skip_trunk_norm(self) -> bool:
        if self.model is None:
            return False
        mid = id(self.model)
        if mid != self._cached_trunk_norm_model_id:
            self._cached_trunk_norm_model_id = mid
            self._cached_trunk_supports_norm_flag = bool(
                hasattr(self.model, "compute_sharded_logits_from_hidden")
                and hasattr(self.model, "forward_trunk")
                and "apply_final_norm"
                in inspect.signature(self.model.forward_trunk).parameters
            )
        return self._cached_trunk_supports_norm_flag

    def _run_model_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        engram_ref: StepEngramRef | None,
        engram_staging: AuxSharedBufferMapping | None,
        engram_row_indices: list[int] | torch.Tensor | None = None,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        member_media_spans: list[list[MediaSpanRef]] | None,
        capture_dspark_aux: bool,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run trunk forward and return ``(hidden, dspark_aux)`` (no lm_head)."""
        assert self.model is not None
        from vllm.forward_context import set_forward_context

        indexer_attn_meta = {
            f"layers.{src_lid}.attn.indexer.k_cache": meta
            for src_lid, meta in step_meta.indexer_metadata_by_source.items()
        }
        forward_kwargs: dict[str, Any] = {
            "engram_ref": engram_ref,
            "engram_staging": engram_staging,
            "member_media_spans": member_media_spans,
            "capture_dspark_aux": capture_dspark_aux,
        }
        if not apply_final_norm:
            forward_kwargs["apply_final_norm"] = False
        if engram_row_indices is not None:
            forward_kwargs["engram_row_indices"] = engram_row_indices
        if static_engram_inputs is not None:
            forward_kwargs["static_engram_inputs"] = static_engram_inputs

        if self.enable_cuda_graph and step_meta.mode == "prefill":
            runner = getattr(self.model, "_stage2_graph_runner", None)
            if runner is not None:
                result = runner.try_prefill(
                    input_ids, positions, step_meta, **forward_kwargs
                )
                if result is not None:
                    return result
        if self._vllm_config is not None:
            with set_forward_context(
                attn_metadata=indexer_attn_meta,
                vllm_config=self._vllm_config,
            ):
                return self.model.forward_trunk(
                    input_ids,
                    positions,
                    step_meta,
                    **forward_kwargs,
                )
        return self.model.forward_trunk(
            input_ids,
            positions,
            step_meta,
            **forward_kwargs,
        )

    def _post_graph_custom_decode(
        self,
        *,
        bufs: StaticGraphStepBuffers,
        bucket_rows: int,
        ordered: list[Any],
        member_slots: list[int],
        results: list[MemberResult | None],
        native_filt_avail: bool,
        native_banned_avail: bool,
        max_banned_len: int,
        collect_results: bool,
    ) -> list[MemberResult]:
        """Run GPU-native preprocessing, sharded Decode sampling, atomic SWA commit, and
        sharded logprobs directly on the CUDA-Graph-produced ``sh_logits``."""
        assert self.workspace is not None and self.cfg is not None
        assert bufs.tokens_out is not None
        num_reqs = len(ordered)
        sh_logits_g: torch.Tensor = bufs._custom_decode_logits  # type: ignore[attr-defined]
        seeded_g = bool(getattr(bufs, "_custom_decode_seeded", False))
        w_sh = int(sh_logits_g.shape[-1])
        v_beg = self.rank * w_sh
        effective_hx = (
            self._hx_handle
            if self.tp_size > 1
            else (self._hx_handle if self._hx_handle >= 0 else -1)
        )
        slot_states = [e[2] for e in ordered]

        gpu_native_reqs: list[int] = []
        py_custom_reqs: list[int] = []
        lp_reqs: list[int] = []
        for idx, (_oi, m, st, _toks, _pf, _ms, _es) in enumerate(ordered):
            if bool(m.flags & MEMBER_FLAG_SCORES) or st.logprobs is not None:
                lp_reqs.append(idx)
            if needs_python_custom_sampling(
                st,
                lookahead_tokens=1,
                native_filtered=native_filt_avail,
                native_banned=native_banned_avail,
            ):
                py_custom_reqs.append(idx)
            else:
                gpu_native_reqs.append(idx)

        raw_lp_logits_by_req: dict[int, torch.Tensor] = {}
        if lp_reqs:
            lp_idx_t = torch.tensor(lp_reqs, dtype=torch.long, device=self.device)
            raw_lp_all = sh_logits_g.index_select(0, lp_idx_t).contiguous()
            for pos, req_i in enumerate(lp_reqs):
                raw_lp_logits_by_req[req_i] = raw_lp_all[pos : pos + 1]

        if self._decode_preprocess_ws is None:
            self._decode_preprocess_ws = NativePreprocessWorkspace(
                self.device, self.cfg.vocab_size
            )

        if not py_custom_reqs:
            any_banned = bool(native_banned_avail and max_banned_len > 0)
            banned_cap = banned_capacity(max_banned_len) if any_banned else 0
            aux_key = ("custom_decode", bucket_rows, banned_cap)
            aux_bufs = self._decode_filter_aux_bufs.get(aux_key)
            if aux_bufs is None:
                aux_bufs = self.cuda_graph_runner.make_filter_aux(
                    bufs.req_cap,
                    banned_cap,
                    self.device,
                    vocab_begin=v_beg,
                    local_width=w_sh,
                )
                self._decode_filter_aux_bufs[aux_key] = aux_bufs
            aux_bufs.populate(
                slot_states,
                include_filters=True,
                include_banned=any_banned,
            )
            prepared = self._prepare_shared_decode_constraints(
                slot_states, v_beg, w_sh, bufs.req_cap, sh_logits_g.shape[0]
            )
            fused_args = self._decode_preprocess_ws.apply(
                sh_logits_g,
                slot_states,
                vocab_begin=v_beg,
                device_row_count=bufs.device_rows,
                row_requests=bufs.row_requests,
                banned_tokens=aux_bufs.banned_dev if any_banned else None,
                device_banned_count=aux_bufs.banned_active_count_dev if any_banned else None,
                banned_fill_value=float("-inf"),
                prepared=prepared,
            )
            sample_decode_filtered_step(
                **fused_args,
                hx_handle=effective_hx,
                tp=self.tp_size,
                logits=sh_logits_g,
                device_row_count=bufs.device_rows,
                row_requests=bufs.row_requests,
                temperatures=bufs.temperatures[:bucket_rows],
                top_k=aux_bufs.top_k_dev[:bucket_rows],
                top_p=aux_bufs.top_p_dev[:bucket_rows],
                min_p=aux_bufs.min_p_dev[:bucket_rows],
                rng_seed=bufs.rng_seed[:bucket_rows],
                rng_counter=bufs.rng_counter[:bucket_rows],
                positions=bufs.positions_i32,
                tokens_out=bufs.tokens_out,
            )
        else:
            if gpu_native_reqs:
                gn_idx_t = torch.tensor(gpu_native_reqs, dtype=torch.long, device=self.device)
                gn_logits = sh_logits_g.index_select(0, gn_idx_t).contiguous()
                gn_states = [slot_states[i] for i in gpu_native_reqs]
                n_gn = len(gpu_native_reqs)
                gn_row_cnt_t = torch.tensor([n_gn], dtype=torch.int32, device=self.device)
                gn_row_reqs_t = torch.arange(n_gn, dtype=torch.int32, device=self.device)
                gn_max_b = max((len(st.banned_tokens) for st in gn_states), default=0)
                gn_any_b = bool(native_banned_avail and gn_max_b > 0)
                gn_bt: torch.Tensor | None = None
                gn_bc: torch.Tensor | None = None
                if gn_any_b:
                    bt_buf = BannedTokenBuffer(
                        n_gn,
                        banned_capacity(gn_max_b),
                        self.device,
                        vocab_begin=v_beg,
                        local_width=w_sh,
                    )
                    bt_buf.populate(gn_states)
                    gn_bt = bt_buf.ids
                    gn_bc = bt_buf.active_count_dev
                gn_prepared = self._prepare_shared_decode_constraints(
                    gn_states, v_beg, w_sh, n_gn, gn_logits.shape[0]
                )
                fused_args = self._decode_preprocess_ws.apply(
                    gn_logits,
                    gn_states,
                    vocab_begin=v_beg,
                    device_row_count=gn_row_cnt_t,
                    row_requests=gn_row_reqs_t,
                    banned_tokens=gn_bt,
                    device_banned_count=gn_bc,
                    banned_fill_value=float("-inf"),
                    prepared=gn_prepared,
                )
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
                gn_out = torch.empty((n_gn,), dtype=torch.int32, device=self.device)
                sample_decode_filtered_step(
                    **fused_args,
                    hx_handle=effective_hx,
                    tp=self.tp_size,
                    logits=gn_logits,
                    device_row_count=gn_row_cnt_t,
                    row_requests=gn_row_reqs_t,
                    temperatures=bufs.temperatures[:bucket_rows].index_select(0, gn_idx_t).contiguous(),
                    top_k=gn_tk,
                    top_p=gn_tp,
                    min_p=gn_mp,
                    rng_seed=bufs.rng_seed[:bucket_rows].index_select(0, gn_idx_t).contiguous(),
                    rng_counter=bufs.rng_counter[:bucket_rows].index_select(0, gn_idx_t).contiguous(),
                    positions=bufs.positions_i32.index_select(0, gn_idx_t).contiguous(),
                    tokens_out=gn_out,
                )
                bufs.tokens_out.index_copy_(0, gn_idx_t, gn_out)

            py_idx_t = torch.tensor(py_custom_reqs, dtype=torch.long, device=self.device)
            py_sharded = sh_logits_g.index_select(0, py_idx_t).contiguous()
            py_states = [slot_states[req_i] for req_i in py_custom_reqs]
            py_grammar_masked = self._apply_shared_decode_grammar_mask(
                py_sharded, py_states, v_beg, w_sh
            )
            full_py = gather_full_logits(py_sharded, self.cfg.vocab_size, self.tp_size)
            py_toks: list[int] = []
            for pos, req_i in enumerate(py_custom_reqs):
                st_c = slot_states[req_i]
                tok_c, next_rng = sample_from_logits(
                    full_py[pos],
                    st_c,
                    st_c.rng_stream,
                    skip_grammar=py_grammar_masked,
                )
                if tok_c >= 0:
                    st_c.rng_stream = next_rng
                py_toks.append(int(tok_c))
            bufs.tokens_out.index_copy_(
                0, py_idx_t, torch.tensor(py_toks, dtype=torch.int32, device=self.device)
            )
            bufs.rng_counter.index_add_(
                0, py_idx_t, torch.ones((len(py_custom_reqs),), dtype=torch.int64, device=self.device)
            )

        self.workspace.advance_swa_ranges_batch(
            bufs.req_slot_ids[:bucket_rows],
            bufs.committed_tokens[:bucket_rows],
            bufs.new_ends[:bucket_rows],
            groups=("early", "late", "draft") if seeded_g else ("early", "late"),
            device_req_count=bufs.device_requests,
            rng_counter_src=bufs.rng_counter[:bucket_rows],
            last_tokens_src=bufs.tokens_out,
        )
        for s in member_slots:
            self._slot_gpu_last_sampled[s] = True
            self._slot_clean[s] = False

        pin_out, d2h_ev = bufs.enqueue_d2h_tokens(num_reqs)
        if d2h_ev is not None:
            d2h_ev.synchronize()
        sampled_cpu = pin_out.tolist()

        logprobs_by_req: dict[int, TokenLogprob] = {}
        if lp_reqs:
            groups = score_request_groups(
                ((b, int(slot_states[b].logprobs or 0), raw_lp_logits_by_req[b],
                  [int(sampled_cpu[b])]) for b in lp_reqs),
                rank=self.rank, tp_size=self.tp_size, hx_handle=effective_hx,
                collect_results=collect_results,
            )
            logprobs_by_req = {b: scores[0] for b, scores in groups.items()}

        for req_idx, (
            orig_idx,
            m,
            st,
            toks,
            _pf_ext,
            _m_spans,
            _engram_span,
        ) in enumerate(ordered):
            sampled_tok = int(sampled_cpu[req_idx])
            if sampled_tok < 0:
                self._slot_gpu_last_sampled[m.slot] = False
                results[orig_idx] = _empty_support(m)
                continue
            committed = m.position + 1
            st.position = committed
            if self.cfg.engram_layer_ids:
                self._update_engram_lookback(m.slot, toks)
            st.last_sampled_token = sampled_tok
            st.generated += 1
            st.record_generated_token(sampled_tok, masked_tail=True)
            finish = st.check_finish_after_token(sampled_tok)
            if collect_results:
                lp_obj = logprobs_by_req.get(req_idx)
                results[orig_idx] = MemberResult(
                    slot=m.slot,
                    committed_pos=committed,
                    accepted_drafts=0,
                    finish=finish,
                    tokens=[sampled_tok],
                    scores=[lp_obj] if lp_obj is not None else [],
                )
        return self._finalize_step_results(results, collect_results)

    def _run_model_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        engram_ref: StepEngramRef | None,
        engram_staging: AuxSharedBufferMapping | None,
        engram_row_indices: list[int] | torch.Tensor | None = None,
        member_media_spans: list[list[MediaSpanRef]] | None,
        capture_dspark_aux: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.dry_run:
            # Validate real zero-copy Engram staging reads & Vision cache injection in dry-run.
            if engram_ref is not None and engram_staging is not None and engram_ref.num_tokens > 0:
                buf = engram_staging.uint8_tensor()
                r0 = engram_ref.rows_offset
                r1 = r0 + engram_ref.rows_byte_len
                m0 = engram_ref.mask_offset
                m1 = m0 + engram_ref.mask_byte_len
                bph = engram_ref.bytes_per_head()
                rows_u8 = buf[r0:r1].view(
                    engram_ref.num_layers,
                    engram_ref.num_tokens,
                    engram_ref.n_hash_cols,
                    bph,
                )
                mask = buf[m0:m1].view(torch.bool)
                if engram_row_indices is not None:
                    idx_t = (
                        engram_row_indices.detach().to(device="cpu", dtype=torch.long)
                        if isinstance(engram_row_indices, torch.Tensor)
                        else torch.tensor(engram_row_indices, dtype=torch.long)
                    )
                    rows_u8 = rows_u8.index_select(1, idx_t)
                    mask = mask.index_select(0, idx_t)
                bf16 = (
                    dequant_packed_fp8_e8m0_to_bf16(rows_u8, engram_ref.head_dim)
                    if engram_ref.format == 0
                    else rows_u8.view(torch.bfloat16)
                )
                self._engram_steps_consumed += 1
                self._engram_last_tokens = int(mask.shape[0])
                self._engram_last_active_mask_sum = int(mask.sum().item())
                self._engram_last_rows_sum = float(bf16.float().abs().sum().item())

            vis = self._active_vision()
            if vis is not None and member_media_spans is not None and any(member_media_spans):
                synth_hidden = torch.zeros(
                    (input_ids.shape[0], self.cfg.hidden_size if self.cfg else 64),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                vis.inject_embeddings(
                    synth_hidden,
                    member_media_spans,
                    step_meta.swa_metadata.query_start_loc_cpu.tolist(),
                )
                self._vision_spans_injected += sum(len(s) for s in member_media_spans)

            # Deterministic synthetic logits for CPU protocol/workspace testing without weights.
            vocab = self.cfg.vocab_size if self.cfg is not None else 1024
            logits = torch.zeros((input_ids.shape[0], vocab), dtype=torch.float32, device=input_ids.device)
            next_tok = (input_ids.to(torch.long) + 1) % vocab
            logits.scatter_(1, next_tok.unsqueeze(1), 10.0)
            aux = (
                torch.zeros(
                    (
                        input_ids.shape[0],
                        len(self.cfg.dspark_target_layer_ids) * self.cfg.hidden_size,
                    ),
                    dtype=torch.bfloat16,
                )
                if capture_dspark_aux and self.cfg is not None
                else None
            )
            if step_meta.mode != "verify":
                # A synthetic handoff needs the same cut for Draft and unpaired C2 rows.
                swa = step_meta.swa_metadata
                assert swa.seq_lens is not None
                if capture_dspark_aux:
                    self.workspace.advance_swa_ranges_batch(
                        swa.req_slot_ids,
                        swa.committed_tokens,
                        swa.seq_lens,
                        groups=("draft",),
                        device_req_count=swa.device_requests,
                    )
                for slot, end in zip(swa.req_slot_ids.tolist(), swa.seq_lens.tolist()):
                    if slot >= 0:
                        for pending in self.workspace.c2_pending_pos.values():
                            pending[slot] = end - 1 if end % 2 else -1
            return logits, aux

        normed, dspark_aux = self._run_model_trunk(
            input_ids,
            positions,
            step_meta,
            engram_ref=engram_ref,
            engram_staging=engram_staging,
            engram_row_indices=engram_row_indices,
            member_media_spans=member_media_spans,
            capture_dspark_aux=capture_dspark_aux,
        )
        logits = self.model.compute_logits(normed)
        return logits, dspark_aux

    @staticmethod
    def _finalize_step_results(
        results: list[MemberResult | None], collect_results: bool
    ) -> list[MemberResult]:
        if collect_results:
            return [r for r in results if r is not None]
        # Non-zero TP ranks still report faulted members so rank 0 can never mask a fault.
        return [r for r in results if r is not None and r.fault is not None]

    @staticmethod
    def _validate_trunk_member_source(mode: ExecMode | int, member: StepMember) -> int | None:
        src = member.input_source
        if mode == ExecMode.MIXED:
            if src == InputSource.USE_LAST_SAMPLED:
                return None if member.tokens_len == 0 else FAULT_INVALID_INPUT_SOURCE
            if src == InputSource.TOKENS:
                return None if member.tokens_len > 0 else FAULT_MISSING_INPUT
            return FAULT_INVALID_INPUT_SOURCE
        if mode == ExecMode.DECODE:
            if src == InputSource.USE_LAST_SAMPLED:
                return None if member.tokens_len == 0 else FAULT_INVALID_INPUT_SOURCE
            if src == InputSource.TOKENS:
                return None if member.tokens_len == 1 else FAULT_INVALID_INPUT_SOURCE
            return FAULT_INVALID_INPUT_SOURCE
        if mode in (ExecMode.PREFILL, ExecMode.CHUNKED_PREFILL):
            if src == InputSource.TOKENS:
                return None if member.tokens_len > 0 else FAULT_MISSING_INPUT
            return FAULT_INVALID_INPUT_SOURCE
        return FAULT_UNSUPPORTED_OP

    def _execute_trunk_step(
        self,
        step: StepBatch,
        *,
        collect_results: bool = True,
        async_d2h: bool = False,
        staged_rows: list[int] | None = None,
    ) -> list[MemberResult] | PendingStepHandle:
        assert self.workspace is not None
        assert self.meta_builder is not None
        assert self.cfg is not None

        engram_ref = step.engram
        engram_staging = (
            self._aux_buffers[engram_ref.buf_id][1] if engram_ref else None
        )

        results: list[MemberResult | None] = [None] * len(step.members)
        # Tuple: (orig_idx, member, slot_state, toks, pf_ext, media_spans, (acq_start, all_start, valid_start, qlen))
        valid_entries: list[
            tuple[
                int,
                StepMember,
                SlotState,
                list[int],
                StepMemberPrefillExt | None,
                list[MediaSpanRef],
                tuple[int, int, int, int],
            ]
        ] = []

        vis = self._active_vision()
        acq_cursor = 0
        all_cursor = 0
        valid_cursor = 0

        for orig_idx, m in enumerate(step.members):
            orig_engram_len = _member_engram_token_len(m)
            all_start = all_cursor
            all_cursor += orig_engram_len

            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_INVALID_SLOT
                )
                continue

            acq_start = acq_cursor
            acq_cursor += orig_engram_len

            if st.finished:
                results[orig_idx] = MemberResult(
                    slot=m.slot,
                    committed_pos=st.position,
                    finish=st.finish_reason,
                )
                continue
            src_fault = self._validate_trunk_member_source(step.mode, m)
            if src_fault is not None:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=src_fault
                )
                continue
            toks = self._resolve_member_tokens(m, st, step.tokens)
            if not toks:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_MISSING_INPUT
                )
                continue

            pf_ext, m_spans = m.prefill, m.spans
            if m_spans:
                if vis is None or vis.validate_spans(m_spans, len(toks)):
                    logger.warning(
                        "Vision cache miss or invalid span for slot=%d pos=%d; faulting member",
                        m.slot,
                        m.position,
                    )
                    results[orig_idx] = MemberResult(
                        slot=m.slot,
                        committed_pos=m.position,
                        fault=FAULT_MISSING_MEDIA,
                    )
                    continue

            cached_toks = pf_ext.cached_tokens if pf_ext is not None else 0
            if not self._has_required_kv_pages(st, m.position, len(toks), cached_toks):
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_PAGES
                )
                continue

            v_start = valid_cursor
            valid_cursor += len(toks)
            valid_entries.append(
                (orig_idx, m, st, toks, pf_ext, m_spans, (acq_start, all_start, v_start, len(toks)))
            )

        if not valid_entries:
            if step.mode in _PREFILL_MODES and self.device.type == "cuda":
                # Slot operations can still have outstanding GPU writes.
                torch.cuda.current_stream(self.device).record_event().synchronize()
            return self._finalize_step_results(results, collect_results)

        if step.mode == ExecMode.MIXED:
            # Classify strictly by InputSource (never by token length):
            # USE_LAST_SAMPLED = Decode, TOKENS = Prefill (including 1-token prompt suffix).
            decode_entries = [
                e for e in valid_entries if e[1].input_source == InputSource.USE_LAST_SAMPLED
            ]
            prefill_entries = [
                e for e in valid_entries if e[1].input_source == InputSource.TOKENS
            ]
            # Split incompatible Mixed batches into pure steps whenever any prefill
            # member requires Late/Draft pruning (e.g. N > 140 with explicit late_from > pos0).
            needs_prefill_prune = False
            if prefill_entries:
                for _oi, m_p, _st_p, toks_p, pf_p, _ms_p, _eg_p in prefill_entries:
                    pos0_p = m_p.position
                    qlen_p = len(toks_p)
                    wants_p = bool(m_p.flags & MEMBER_FLAG_SAMPLE)
                    lf_p = pf_p.late_from if pf_p is not None else None
                    sf_p = pf_p.seed_from if pf_p is not None else None
                    if lf_p is not None:
                        if max(0, (pos0_p + qlen_p) - max(pos0_p, int(lf_p))) < qlen_p:
                            needs_prefill_prune = True
                            break
                    elif not wants_p and self.prefill_late_prune_tail is not None:
                        needs_prefill_prune = True
                        break
                    elif (
                        self.prefill_late_prune_tail is not None
                        and self.prefill_late_prune_tail > 0
                        and qlen_p > int(self.prefill_late_prune_tail)
                    ):
                        needs_prefill_prune = True
                        break
                    if sf_p is not None and int(sf_p) > pos0_p:
                        needs_prefill_prune = True
                        break

            if needs_prefill_prune and not decode_entries:
                ordered = prefill_entries
                mode_str = "prefill"
                num_dec_override: int | None = 0
            elif needs_prefill_prune and decode_entries:
                # Staged Engram layers share the original row stride. Both
                # substeps retain that buffer and select their own source rows.
                for mode, group in (
                    (ExecMode.DECODE, decode_entries),
                    (ExecMode.PREFILL, prefill_entries),
                ):
                    lookup = None
                    if step.lookup is not None:
                        indices = [e[0] for e in group]
                        depth, lookback, first = step.lookup
                        lookup = (depth, lookback[indices], first[indices])
                    substep = StepBatch(
                        mode=mode,
                        members=[e[1] for e in group],
                        tokens=step.tokens,
                        engram=step.engram,
                        lookup=lookup,
                    )
                    source_rows = _build_engram_row_indices(
                        engram_ref,
                        ordered_spans=[e[6] for e in group],
                        total_acquired_tokens=acq_cursor,
                        total_all_tokens=all_cursor,
                        total_valid_tokens=valid_cursor,
                    )
                    subset = self._execute_trunk_step(
                        substep,
                        collect_results=collect_results,
                        async_d2h=False,
                        staged_rows=source_rows,
                    )
                    assert isinstance(subset, list)
                    if collect_results:
                        for entry, result in zip(group, subset, strict=True):
                            results[entry[0]] = result
                    elif subset:
                        # Non-collecting ranks return only faulted members.
                        original = {e[1].slot: e[0] for e in group}
                        for result in subset:
                            results[original[result.slot]] = result
                return self._finalize_step_results(results, collect_results)
            else:
                ordered = decode_entries + prefill_entries
                mode_str = "mixed"
                num_dec_override = len(decode_entries)
        elif step.mode == ExecMode.DECODE:
            ordered = valid_entries
            mode_str = "decode"
            num_dec_override = len(ordered)
        else:
            ordered = valid_entries
            mode_str = "prefill"
            num_dec_override = 0

        engram_row_indices = staged_rows
        if engram_row_indices is None:
            engram_row_indices = _build_engram_row_indices(
                engram_ref,
                ordered_spans=[e[6] for e in ordered],
                total_acquired_tokens=acq_cursor,
                total_all_tokens=all_cursor,
                total_valid_tokens=valid_cursor,
            )

        # Single-pass extraction of per-member lists and fast-path eligibility flags.
        member_slots: list[int] = []
        member_positions: list[int] = []
        member_qlens: list[int] = []
        member_wants_sample: list[bool] = []
        member_late_from: list[int | None] = []
        member_seed_from: list[int | None] = []
        member_cached_tokens: list[int] = []
        flat_tokens: list[int] = []
        media_spans: list[list[MediaSpanRef]] = []
        sample_temps: list[float] = []
        input_source_flags: list[int] = []

        has_any_late_hint = False
        has_any_seed_hint = False
        has_any_cached = False
        all_qlen_1 = True
        all_wants_sample = True
        any_media = False
        any_custom_sampling = False
        can_skip_d2h_non0 = not self.vmm.enabled
        max_seq = 0
        native_filt_avail = (
            mode_str == "decode"
            and not self.dry_run
            and self.device.type == "cuda"
            and has_native_filtered_sampling()
        )
        max_banned_len = 0
        if native_filt_avail:
            for e in ordered:
                bl = len(e[2].banned_tokens)
                if bl > max_banned_len:
                    max_banned_len = bl
        native_banned_avail = native_filt_avail and max_banned_len <= BANNED_CAPS[-1]

        for _orig_idx, m, st, toks, pf_ext, m_spans, _engram_span in ordered:
            slot = m.slot
            pos = m.position
            qlen = len(toks)
            wants = bool(m.flags & MEMBER_FLAG_SAMPLE)
            member_slots.append(slot)
            member_positions.append(pos)
            member_qlens.append(qlen)
            member_wants_sample.append(wants)
            if qlen == 1:
                flat_tokens.append(toks[0])
            else:
                all_qlen_1 = False
                flat_tokens.extend(toks)
            if not wants:
                all_wants_sample = False
            if pos + qlen > max_seq:
                max_seq = pos + qlen

            if pf_ext is not None:
                lf = pf_ext.late_from
                sf = pf_ext.seed_from
                ct = pf_ext.cached_tokens
                if lf is not None:
                    has_any_late_hint = True
                if sf is not None:
                    has_any_seed_hint = True
                if ct > 0:
                    has_any_cached = True
                member_late_from.append(lf)
                member_seed_from.append(sf)
                member_cached_tokens.append(ct)
            else:
                member_late_from.append(None)
                member_seed_from.append(None)
                member_cached_tokens.append(0)

            media_spans.append(m_spans)
            if m_spans:
                any_media = True
            sample_temps.append(float(st.sampling.temperature))
            if (
                m.input_source == InputSource.USE_LAST_SAMPLED
                and 0 <= slot < self.max_seqs
                and self._slot_gpu_last_sampled[slot]
            ):
                input_source_flags.append(INPUT_SRC_LAST_SAMPLED)
            else:
                input_source_flags.append(INPUT_SRC_TOKENS)

            if not any_custom_sampling and needs_custom_sampling(
                st,
                want_logprobs=bool(m.flags & MEMBER_FLAG_SCORES),
                native_filtered=native_filt_avail,
                native_banned=native_banned_avail,
            ):
                any_custom_sampling = True
            if can_skip_d2h_non0 and (
                bool(self.cfg.engram_layer_ids)
                or st.sampling.eos_token is not None
                or st.sampling.stop_token_ids
                or st.in_thinking
                or has_fused_constraints(st)
                or st.needs_gen_counts
                or st.retain_history
                or (st.max_new_tokens > 0 and st.generated + 1 >= st.max_new_tokens)
            ):
                can_skip_d2h_non0 = False

            # Record prompt tokens before sampling only when repetition_penalty is active.
            if (
                m.input_source == InputSource.TOKENS
                and st.generated == 0
                and st.sampling.repetition_penalty != 1.0
            ):
                st.record_prompt_tokens(toks, pos + qlen)

        use_ws_page_tables = (
            not self.dry_run
            and self.device.type == "cuda"
            and hasattr(self.workspace, "slot_page_table_mla")
        )
        page_tables_arg: dict[tuple[int, int], list[int]] | None = (
            None if use_ws_page_tables else self._collect_page_tables(member_slots)
        )

        # CUDA Graph fast path for DECODE (including static-buffer Engram,
        # Record272 async lookup, and fused grammar and control-gate sampling).
        engram_ctrl = getattr(self.model, "engram", None) if self.model is not None else None
        engram_ctrl_enabled = bool(
            engram_ctrl is not None and getattr(engram_ctrl, "enabled", False)
        )
        decode_use_rec272 = bool(
            mode_str == "decode"
            and engram_ref is None
            and step.lookup is not None
            and engram_ctrl_enabled
            and engram_ctrl is not None
            and getattr(engram_ctrl, "has_record272_lookup", False)
        )
        if step.lookup is not None and not decode_use_rec272 and not self.dry_run:
            raise RuntimeError("Decode requires an attached Record272 lookup")
        has_engram_step = bool(
            (
                decode_use_rec272
                or (engram_ref is not None and engram_staging is not None)
            )
            and engram_ctrl_enabled
        )

        def _stage_decode_rec272_into(
            dst_rows: torch.Tensor,
            dst_mask: torch.Tensor,
            *,
            async_h2d: bool | None = None,
        ) -> None:
            import numpy as _np

            assert engram_ctrl is not None and step.lookup is not None
            _depth, _lookback, _first = step.lookup
            _indices = [e[0] for e in ordered]
            _n = len(ordered)
            _qstarts = _np.arange(_n + 1, dtype=_np.uint32)
            _pos_arr = _np.asarray(member_positions, dtype=_np.int64)
            _lb_flat = _lookback[_indices].reshape(-1)
            _ft_arr = _first[_indices]
            if bool((_ft_arr < 0).any()):
                _tok_arr = _np.asarray(flat_tokens, dtype=_np.int32)
                _ft_arr = _np.where(_ft_arr >= 0, _ft_arr, _tok_arr)
            engram_ctrl.lookup_from_record272_into_static(
                engram_ctrl._record272_lookup,
                _qstarts,
                _pos_arr,
                _lb_flat,
                _ft_arr,
                dst_rows,
                dst_mask,
                num_reqs=_n,
                async_h2d=async_h2d,
            )

        decode_cg_eligible = (
            mode_str == "decode"
            and self.enable_cuda_graph
            and not self.dry_run
            and self.device.type == "cuda"
            and self.model is not None
            and all_qlen_1
            and all_wants_sample
            and not any_media
            and not has_any_cached
        )
        decode_cg_fallback_reason: str | None = None
        if decode_cg_eligible:
            num_reqs = len(ordered)
            trace = current_step_trace.get()
            if trace is not None:
                trace.metrics["actual_B"] = num_reqs
            replay_only = not self.cuda_graph_runner._precapturing
            bucket_rows = self.cuda_graph_runner.select_bucket(ExecMode.DECODE, num_reqs)
            if bucket_rows is None:
                decode_cg_fallback_reason = "no_registered_bucket"
            elif any_custom_sampling:
                # Keep the trunk captured when extra post-graph processing is needed.
                ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)
                graph_engram = has_engram_step or bool(
                    engram_ctrl_enabled and self._unified_engram_graphs
                )
                tl_variant: tuple[Any, ...] = (ctx_regime, graph_engram, "trunk_logits")
                if (
                    not getattr(self.cuda_graph_runner, "_precapturing", False)
                    and not self.cuda_graph_runner.has_graph(
                        ExecMode.DECODE, bucket_rows, tl_variant
                    )
                ):
                    for cand_regime in range(ctx_regime + 1, 3):
                        cand_var = (cand_regime, graph_engram, "trunk_logits")
                        if self.cuda_graph_runner.has_graph(
                            ExecMode.DECODE, bucket_rows, cand_var
                        ):
                            ctx_regime = cand_regime
                            tl_variant = cand_var
                            break
                tl_has_graph = self.cuda_graph_runner.has_graph(
                    ExecMode.DECODE, bucket_rows, tl_variant
                )
                if self.cuda_graph_runner.is_failed(ExecMode.DECODE, bucket_rows, tl_variant):
                    decode_cg_fallback_reason = f"failed_variant:{tl_variant!r}"
                elif replay_only and not tl_has_graph:
                    # Custom sampling (penalties/logprobs/thinking_budget) is not
                    # precaptured into trunk_logits graphs; fall through cleanly to eager
                    # without raising in strict no-runtime-CG mode.
                    pass
                elif (
                    tl_has_graph
                    and not getattr(self.cuda_graph_runner, "_precapturing", False)
                    and not self.cuda_graph_runner.ensure_graph_ready(
                        ExecMode.DECODE,
                        bucket_rows,
                        tl_variant,
                        protected_keys=self.cuda_graph_runner.active_paired_keys(
                            ExecMode.DECODE
                        ),
                    )
                ):
                    decode_cg_fallback_reason = "decode_trunk_graph_reload_oom"
                else:
                    bufs_tl: StaticGraphStepBuffers = (
                        self.cuda_graph_runner.get_or_create_buffers(
                            ExecMode.DECODE,
                            bucket_rows,
                            tl_variant,
                            lambda: StaticGraphStepBuffers(
                                mode="decode",
                                bucket_reqs=bucket_rows,
                                cfg=self.cfg,
                                workspace=self.workspace,
                                ctx_regime=ctx_regime,
                                enable_engram=graph_engram,
                                engram_n_hash_cols=(
                                    int(engram_ctrl.n_hash_cols)
                                    if graph_engram and engram_ctrl is not None
                                    else 0
                                ),
                                engram_head_dim=(
                                    int(engram_ctrl.head_dim)
                                    if graph_engram and engram_ctrl is not None
                                    else 0
                                ),
                            ),
                        )
                    )
                    if not bufs_tl.populate_decode(
                        member_slots=member_slots,
                        member_positions=member_positions,
                        flat_tokens=flat_tokens,
                        temperatures=sample_temps,
                        page_tables=page_tables_arg,
                        input_source_flags=input_source_flags,
                    ):
                        decode_cg_fallback_reason = (
                            bufs_tl.decode_rejection or "populate_decode_false"
                        )
                    else:
                        static_engram_pair_tl: tuple[torch.Tensor, torch.Tensor] | None = None
                        if (
                            graph_engram
                            and engram_ctrl is not None
                            and bufs_tl.engram_rows is not None
                            and bufs_tl.engram_mask is not None
                        ):
                            if decode_use_rec272:
                                _stage_decode_rec272_into(
                                    bufs_tl.engram_rows, bufs_tl.engram_mask
                                )
                                bufs_tl._engram_mask_dirty = True
                            elif (
                                has_engram_step
                                and engram_ref is not None
                                and engram_staging is not None
                            ):
                                engram_ctrl.copy_into_static_buffers(
                                    engram_ref,
                                    engram_staging,
                                    bufs_tl.engram_rows,
                                    bufs_tl.engram_mask,
                                    num_reqs=num_reqs,
                                    row_indices=engram_row_indices,
                                )
                                bufs_tl._engram_mask_dirty = True
                            elif getattr(bufs_tl, "_engram_mask_dirty", True):
                                if hasattr(engram_ctrl, "sync_pending_static_h2d_on_current_stream"):
                                    engram_ctrl.sync_pending_static_h2d_on_current_stream()
                                bufs_tl.engram_mask.zero_()
                                bufs_tl._engram_mask_dirty = False
                            static_engram_pair_tl = (
                                bufs_tl.engram_rows,
                                bufs_tl.engram_mask,
                            )

                        if not self.cuda_graph_runner.has_graph(
                            ExecMode.DECODE, bucket_rows, tl_variant
                        ):
                            snap_tl = self.workspace.snapshot_slots_for_capture(member_slots)

                            def _restore_decode_tl_state() -> None:
                                self.workspace.restore_slots_from_capture(snap_tl)

                            trunk_supports_norm_tl = (
                                "apply_final_norm"
                                in inspect.signature(self.model.forward_trunk).parameters
                            )
                            use_fused_norm_tl = trunk_supports_norm_tl and hasattr(
                                self.model, "compute_sharded_logits_from_hidden"
                            )
                            decode_draft_tl = (
                                getattr(self.model, "draft", None)
                                if (self.enable_draft and self.cfg.num_draft_layers > 0)
                                else None
                            )

                            def _decode_trunk_logits_graph_body() -> None:
                                bufs_tl.gather_workspace_state()
                                trunk_kw_tl: dict[str, Any] = {
                                    "engram_ref": None,
                                    "engram_staging": None,
                                    "static_engram_inputs": static_engram_pair_tl,
                                    "member_media_spans": None,
                                    "capture_dspark_aux": decode_draft_tl is not None,
                                }
                                if use_fused_norm_tl:
                                    trunk_kw_tl["apply_final_norm"] = False
                                if self._vllm_config is not None:
                                    from vllm.forward_context import set_forward_context

                                    with set_forward_context(
                                        attn_metadata=bufs_tl.indexer_attn_meta,
                                        vllm_config=self._vllm_config,
                                    ):
                                        hidden_g, dspark_aux_g = self.model.forward_trunk(
                                            bufs_tl.input_ids,
                                            bufs_tl.positions,
                                            bufs_tl.step_meta,
                                            **trunk_kw_tl,
                                        )
                                else:
                                    hidden_g, dspark_aux_g = self.model.forward_trunk(
                                        bufs_tl.input_ids,
                                        bufs_tl.positions,
                                        bufs_tl.step_meta,
                                        **trunk_kw_tl,
                                    )
                                seeded_tl = False
                                draft_ovl_tl = False
                                main_s_tl = torch.cuda.current_stream(self.device)
                                aux_s_tl = getattr(self.model, "aux_streams", None)
                                if decode_draft_tl is not None and dspark_aux_g is not None:
                                    if (
                                        aux_s_tl is not None
                                        and len(aux_s_tl) >= 2
                                        and self._ev_decode_trunk_done is not None
                                        and self._ev_decode_draft_seed_done is not None
                                    ):
                                        seed_s_tl = aux_s_tl[1]
                                        self._ev_decode_trunk_done.record(main_s_tl)
                                        seed_s_tl.wait_event(self._ev_decode_trunk_done)
                                        with torch.cuda.stream(seed_s_tl):
                                            _record_aux_stream(dspark_aux_g, seed_s_tl)
                                            bufs_tl.positions.record_stream(seed_s_tl)
                                            bufs_tl.req_slot_ids.record_stream(seed_s_tl)
                                            bufs_tl.row_requests.record_stream(seed_s_tl)
                                            main_x_tl = decode_draft_tl.combine_target_aux(
                                                dspark_aux_g
                                            )
                                            decode_draft_tl.seed_context_kv_planar(
                                                main_x_tl,
                                                bufs_tl.positions,
                                                bufs_tl.req_slot_ids,
                                                bufs_tl.row_requests,
                                            )
                                            self._ev_decode_draft_seed_done.record(seed_s_tl)
                                        draft_ovl_tl = True
                                        seeded_tl = True
                                    else:
                                        main_x_tl = decode_draft_tl.combine_target_aux(
                                            dspark_aux_g
                                        )
                                        decode_draft_tl.seed_context_kv_planar(
                                            main_x_tl,
                                            bufs_tl.positions,
                                            bufs_tl.req_slot_ids,
                                            bufs_tl.row_requests,
                                        )
                                        seeded_tl = True
                                sh_logits_tl = (
                                    self.model.compute_sharded_logits_from_hidden(hidden_g)
                                    if use_fused_norm_tl
                                    else self.model.compute_sharded_logits(hidden_g)
                                )
                                if draft_ovl_tl and self._ev_decode_draft_seed_done is not None:
                                    main_s_tl.wait_event(self._ev_decode_draft_seed_done)
                                bufs_tl._custom_decode_logits = sh_logits_tl
                                bufs_tl._custom_decode_seeded = seeded_tl

                            tl_ok = self.cuda_graph_runner.try_capture_bucket(
                                ExecMode.DECODE,
                                bucket_rows,
                                _decode_trunk_logits_graph_body,
                                before_iter=_restore_decode_tl_state,
                                variant=tl_variant,
                            )
                        else:
                            tl_ok = True

                        if tl_ok:
                            self.cuda_graph_runner.replay(
                                ExecMode.DECODE, bucket_rows, variant=tl_variant
                            )
                            return self._post_graph_custom_decode(
                                bufs=bufs_tl,
                                bucket_rows=bucket_rows,
                                ordered=ordered,
                                member_slots=member_slots,
                                results=results,
                                native_filt_avail=native_filt_avail,
                                native_banned_avail=native_banned_avail,
                                max_banned_len=max_banned_len,
                                collect_results=collect_results,
                            )
                        decode_cg_fallback_reason = f"capture_failed:{tl_variant!r}"
            else:
                ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)
                any_stochastic = any(t > 0.0 for t in sample_temps)
                any_filtered = bool(
                    native_filt_avail
                    and any(
                        has_fused_constraints(e[2])
                        or (0 < e[2].sampling.top_k < self.cfg.vocab_size)
                        or (0.0 < e[2].sampling.top_p < 1.0)
                        or (0.0 < e[2].min_p < 1.0)
                        for e in ordered
                    )
                )
                any_banned = bool(native_banned_avail and max_banned_len > 0)
                banned_cap = (
                    banned_capacity(max_banned_len)
                    if any_banned
                    else 0
                )
                masked_greedy = (
                    not any_stochastic and (any_filtered or any_banned)
                    and supports_masked_head(self.model)
                    and can_fuse_masked_greedy(
                        [e[2] for e in ordered], tp_size=self.tp_size
                    )
                )
                use_fused_greedy = (
                    (not any_stochastic)
                    and (masked_greedy or (not any_filtered and not any_banned))
                    and has_native_hx_argmax_merge()
                    and hasattr(self.model, "_native_bf16_lm_head_weight")
                    and hasattr(self.model, "lm_head")
                    and hasattr(self.model, "compute_sharded_greedy_argmax_from_hidden")
                )
                # When Engram is enabled and unified Engram graphs are precaptured,
                #    route non-Engram steps through the same graph with engram_mask=0 (bit-exact no-op).
                # Unify all non-fused-greedy Decode paths (stochastic, filtered, banned, mixed)
                #    into ONE precaptured variant `(ctx_regime, graph_engram, True, True, BANNED_CAPS[-1])`.
                graph_engram = has_engram_step or bool(
                    engram_ctrl_enabled and self._unified_engram_graphs
                )
                use_unified_non_greedy = (
                    (not use_fused_greedy)
                    and native_filt_avail
                    and (
                        any_stochastic
                        or any_filtered
                        or any_banned
                        or not self.cuda_graph_runner.has_graph(
                            ExecMode.DECODE, bucket_rows, (ctx_regime, graph_engram)
                        )
                    )
                )
                if use_unified_non_greedy:
                    eff_any_filtered = True
                    eff_any_banned = True
                    eff_banned_cap = _UNIFIED_BANNED_CAP
                    variant: tuple[Any, ...] = (
                        ctx_regime,
                        graph_engram,
                        True,
                        True,
                        eff_banned_cap,
                    )
                elif not use_fused_greedy and (any_stochastic or any_filtered or banned_cap > 0):
                    eff_any_filtered = any_filtered
                    eff_any_banned = any_banned
                    eff_banned_cap = banned_cap
                    variant = (
                        ctx_regime,
                        graph_engram,
                        any_stochastic,
                        any_filtered,
                        banned_cap,
                    )
                else:
                    eff_any_filtered = False
                    eff_any_banned = False
                    eff_banned_cap = 0
                    variant = (ctx_regime, graph_engram)
                if (
                    not getattr(self.cuda_graph_runner, "_precapturing", False)
                    and not self.cuda_graph_runner.has_graph(
                        ExecMode.DECODE, bucket_rows, variant
                    )
                ):
                    for cand_regime in range(ctx_regime + 1, 3):
                        cand_variant = (cand_regime, *variant[1:])
                        if self.cuda_graph_runner.has_graph(
                            ExecMode.DECODE, bucket_rows, cand_variant
                        ):
                            ctx_regime = cand_regime
                            variant = cand_variant
                            break
                decode_has_graph = self.cuda_graph_runner.has_graph(
                    ExecMode.DECODE, bucket_rows, variant
                )
                if replay_only and not decode_has_graph:
                    decode_cg_fallback_reason = "decode_graph_unavailable"
                elif self.cuda_graph_runner.is_failed(ExecMode.DECODE, bucket_rows, variant):
                    decode_cg_fallback_reason = f"failed_variant:{variant!r}"
                elif (
                    decode_has_graph
                    and not getattr(self.cuda_graph_runner, "_precapturing", False)
                    and not self.cuda_graph_runner.ensure_graph_ready(
                        ExecMode.DECODE,
                        bucket_rows,
                        variant,
                        protected_keys=self.cuda_graph_runner.active_paired_keys(
                            ExecMode.DECODE
                        ),
                    )
                ):
                    decode_cg_fallback_reason = "decode_graph_reload_oom"
                else:
                    bufs: StaticGraphStepBuffers = (
                        self.cuda_graph_runner.get_or_create_buffers(
                            ExecMode.DECODE,
                            bucket_rows,
                            variant,
                            lambda: StaticGraphStepBuffers(
                                mode="decode",
                                bucket_reqs=bucket_rows,
                                cfg=self.cfg,
                                workspace=self.workspace,
                                ctx_regime=ctx_regime,
                                enable_engram=graph_engram,
                                engram_n_hash_cols=(
                                    int(engram_ctrl.n_hash_cols)
                                    if graph_engram and engram_ctrl is not None
                                    else 0
                                ),
                                engram_head_dim=(
                                    int(engram_ctrl.head_dim)
                                    if graph_engram and engram_ctrl is not None
                                    else 0
                                ),
                            ),
                        )
                    )
                    if not bufs.populate_decode(
                        member_slots=member_slots,
                        member_positions=member_positions,
                        flat_tokens=flat_tokens,
                        temperatures=sample_temps,
                        page_tables=page_tables_arg,
                        input_source_flags=input_source_flags,
                    ):
                        decode_cg_fallback_reason = (
                            bufs.decode_rejection or "populate_decode_false"
                        )
                    else:
                        decode_aux_bufs: _VerifyFilterAuxBuffers | None = None
                        if eff_any_filtered or eff_any_banned or use_fused_greedy:
                            aux_key_d = (bucket_rows, eff_banned_cap)
                            decode_aux_bufs = self._decode_filter_aux_bufs.get(aux_key_d)
                            if decode_aux_bufs is None:
                                lm_head = getattr(self.model, "lm_head", None)
                                lm_w = getattr(lm_head, "weight", None)
                                width = (
                                    int(lm_w.shape[0])
                                    if lm_w is not None
                                    else (self.cfg.vocab_size // max(1, self.tp_size))
                                )
                                make_aux = self.cuda_graph_runner.make_filter_aux
                                decode_aux_bufs = make_aux(
                                    bucket_rows,
                                    eff_banned_cap,
                                    self.device,
                                    vocab_begin=self.rank * width,
                                    local_width=width,
                                    vocab_size=self.cfg.vocab_size,
                                    row_cap=bucket_rows,
                                )
                                self._decode_filter_aux_bufs[aux_key_d] = decode_aux_bufs
                            decode_states = [e[2] for e in ordered]
                            constraints = decode_aux_bufs.prepare_constraints(
                                decode_states, verify=False,
                                include_filters=eff_any_filtered,
                            )
                            self._fill_decode_masks(constraints, decode_states)

                        static_engram_pair: tuple[torch.Tensor, torch.Tensor] | None = None
                        if (
                            graph_engram
                            and engram_ctrl is not None
                            and bufs.engram_rows is not None
                            and bufs.engram_mask is not None
                        ):
                            if decode_use_rec272:
                                _stage_decode_rec272_into(bufs.engram_rows, bufs.engram_mask)
                                bufs._engram_mask_dirty = True
                            elif has_engram_step and engram_ref is not None and engram_staging is not None:
                                engram_ctrl.copy_into_static_buffers(
                                    engram_ref,
                                    engram_staging,
                                    bufs.engram_rows,
                                    bufs.engram_mask,
                                    num_reqs=num_reqs,
                                    row_indices=engram_row_indices,
                                )
                                bufs._engram_mask_dirty = True
                            elif getattr(bufs, "_engram_mask_dirty", True):
                                if hasattr(engram_ctrl, "sync_pending_static_h2d_on_current_stream"):
                                    engram_ctrl.sync_pending_static_h2d_on_current_stream()
                                bufs.engram_mask.zero_()
                                bufs._engram_mask_dirty = False
                            static_engram_pair = (bufs.engram_rows, bufs.engram_mask)

                        effective_hx = (
                            self._hx_handle
                            if self.tp_size > 1
                            else (self._hx_handle if self._hx_handle >= 0 else -1)
                        )
                        if not self.cuda_graph_runner.has_graph(
                            ExecMode.DECODE, bucket_rows, variant
                        ):
                            snap = self.workspace.snapshot_slots_for_capture(member_slots)

                            def _restore_decode_state() -> None:
                                self.workspace.restore_slots_from_capture(snap)

                            trunk_supports_norm_flag = (
                                "apply_final_norm"
                                in inspect.signature(self.model.forward_trunk).parameters
                            )
                            use_fused_norm_head = trunk_supports_norm_flag and (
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

                            decode_draft_model = (
                                getattr(self.model, "draft", None)
                                if (self.enable_draft and self.cfg.num_draft_layers > 0)
                                else None
                            )

                            def _decode_graph_body() -> None:
                                bufs.gather_workspace_state()
                                trunk_kw: dict[str, Any] = {
                                    "engram_ref": None,
                                    "engram_staging": None,
                                    "static_engram_inputs": static_engram_pair,
                                    "member_media_spans": None,
                                    "capture_dspark_aux": decode_draft_model is not None,
                                }
                                if use_fused_norm_head:
                                    trunk_kw["apply_final_norm"] = False
                                if self._vllm_config is not None:
                                    from vllm.forward_context import set_forward_context

                                    with set_forward_context(
                                        attn_metadata=bufs.indexer_attn_meta,
                                        vllm_config=self._vllm_config,
                                    ):
                                        hidden_g, dspark_aux_g = self.model.forward_trunk(
                                            bufs.input_ids,
                                            bufs.positions,
                                            bufs.step_meta,
                                            **trunk_kw,
                                        )
                                else:
                                    hidden_g, dspark_aux_g = self.model.forward_trunk(
                                        bufs.input_ids,
                                        bufs.positions,
                                        bufs.step_meta,
                                        **trunk_kw,
                                    )
                                seeded_draft_g = False
                                draft_ovl_g = False
                                main_s_g = torch.cuda.current_stream(self.device)
                                aux_s_g = getattr(self.model, "aux_streams", None)
                                if decode_draft_model is not None and dspark_aux_g is not None:
                                    if (
                                        aux_s_g is not None
                                        and len(aux_s_g) >= 2
                                        and self._ev_decode_trunk_done is not None
                                        and self._ev_decode_draft_seed_done is not None
                                    ):
                                        seed_s_g = aux_s_g[1]
                                        self._ev_decode_trunk_done.record(main_s_g)
                                        seed_s_g.wait_event(self._ev_decode_trunk_done)
                                        with torch.cuda.stream(seed_s_g):
                                            _record_aux_stream(dspark_aux_g, seed_s_g)
                                            bufs.positions.record_stream(seed_s_g)
                                            bufs.req_slot_ids.record_stream(seed_s_g)
                                            bufs.row_requests.record_stream(seed_s_g)
                                            main_x_g = decode_draft_model.combine_target_aux(
                                                dspark_aux_g
                                            )
                                            decode_draft_model.seed_context_kv_planar(
                                                main_x_g,
                                                bufs.positions,
                                                bufs.req_slot_ids,
                                                bufs.row_requests,
                                            )
                                            self._ev_decode_draft_seed_done.record(seed_s_g)
                                        draft_ovl_g = True
                                        seeded_draft_g = True
                                    else:
                                        main_x_g = decode_draft_model.combine_target_aux(
                                            dspark_aux_g
                                        )
                                        decode_draft_model.seed_context_kv_planar(
                                            main_x_g,
                                            bufs.positions,
                                            bufs.req_slot_ids,
                                            bufs.row_requests,
                                        )
                                        seeded_draft_g = True
                                assert bufs.tokens_out is not None
                                if use_fused_greedy:
                                    lm_w_local = int(self.model.lm_head.weight.shape[0])
                                    v_begin = self.rank * lm_w_local
                                    if use_fused_norm_head:
                                        l_vals, l_ids = (
                                            self.model.compute_sharded_greedy_argmax_from_hidden(
                                                hidden_g, vocab_begin=v_begin
                                            )
                                        )
                                    else:
                                        l_vals, l_ids = self.model.compute_sharded_greedy_argmax(
                                            hidden_g, vocab_begin=v_begin
                                        )
                                    reduce_sharded_greedy_argmax(
                                        l_vals,
                                        l_ids,
                                        tp_size=self.tp_size,
                                        hx_handle=effective_hx,
                                        device_row_count=bufs.device_rows,
                                        out=bufs.tokens_out,
                                    )
                                else:
                                    if use_fused_norm_head:
                                        sh_logits = self.model.compute_sharded_logits_from_hidden(
                                            hidden_g
                                        )
                                    else:
                                        sh_logits = self.model.compute_sharded_logits(hidden_g)
                                    if (
                                        eff_any_banned
                                        and decode_aux_bufs is not None
                                        and decode_aux_bufs.banned_dev is not None
                                    ):
                                        w_sh = int(sh_logits.shape[-1])
                                        apply_logits_mask_penalties_sharded(
                                            sh_logits,
                                            vocab_begin=self.rank * w_sh,
                                            device_row_count=bufs.device_rows,
                                            row_requests=bufs.row_requests,
                                            banned_tokens=decode_aux_bufs.banned_dev,
                                            banned_fill_value=float("-inf"),
                                            device_banned_count=decode_aux_bufs.banned_active_count_dev,
                                        )
                                    if eff_any_filtered and decode_aux_bufs is not None:
                                        sample_decode_filtered_step(
                                            **constraints.sample_args(),
                                            hx_handle=effective_hx,
                                            tp=self.tp_size,
                                            logits=sh_logits,
                                            device_row_count=bufs.device_rows,
                                            row_requests=bufs.row_requests,
                                            temperatures=bufs.temperatures[:bucket_rows],
                                            top_k=decode_aux_bufs.top_k_dev,
                                            top_p=decode_aux_bufs.top_p_dev,
                                            min_p=decode_aux_bufs.min_p_dev,
                                            rng_seed=bufs.rng_seed[:bucket_rows],
                                            rng_counter=bufs.rng_counter[:bucket_rows],
                                            positions=bufs.positions_i32,
                                            tokens_out=bufs.tokens_out,
                                        )
                                    else:
                                        ops.sample_decode_step(
                                            hx_handle=effective_hx,
                                            tp=self.tp_size,
                                            logits=sh_logits,
                                            device_row_count=bufs.device_rows,
                                            temperatures=bufs.temperatures[:bucket_rows],
                                            rng_seed=bufs.rng_seed[:bucket_rows],
                                            rng_counter=bufs.rng_counter[:bucket_rows],
                                            positions=bufs.positions_i32,
                                            tokens_out=bufs.tokens_out,
                                        )
                                if draft_ovl_g and self._ev_decode_draft_seed_done is not None:
                                    main_s_g.wait_event(self._ev_decode_draft_seed_done)
                                self.workspace.advance_swa_ranges_batch(
                                    bufs.req_slot_ids[:bucket_rows],
                                    bufs.committed_tokens[:bucket_rows],
                                    bufs.new_ends[:bucket_rows],
                                    groups=("early", "late", "draft")
                                    if seeded_draft_g
                                    else ("early", "late"),
                                    device_req_count=bufs.device_requests,
                                    rng_counter_src=bufs.rng_counter[:bucket_rows],
                                    last_tokens_src=bufs.tokens_out,
                                )

                            graph_ok = self.cuda_graph_runner.try_capture_bucket(
                                ExecMode.DECODE,
                                bucket_rows,
                                _decode_graph_body,
                                before_iter=_restore_decode_state,
                                variant=variant,
                            )
                        else:
                            graph_ok = True

                        if graph_ok:
                            self.cuda_graph_runner.replay(
                                ExecMode.DECODE, bucket_rows, variant=variant
                            )
                            for s in member_slots:
                                self._slot_gpu_last_sampled[s] = True
                                self._slot_clean[s] = False

                            if not collect_results and can_skip_d2h_non0:
                                for _orig_idx, m, st, toks, _pf, _ms, _es in ordered:
                                    st.position = m.position + 1
                                    st.generated += 1
                                    st.last_sampled_token = None
                                if (
                                    not async_d2h
                                    and os.environ.get("KEEL_TP_NON0_ASYNC_ACK", "1") != "1"
                                    and self.device.type == "cuda"
                                ):
                                    torch.cuda.current_stream(self.device).synchronize()
                                return self._finalize_step_results(results, False)

                            pin_out, d2h_ev = bufs.enqueue_d2h_tokens(num_reqs)

                            def _finalize_decode_cg() -> list[MemberResult]:
                                sampled_cpu = pin_out.tolist()
                                for req_idx, (
                                    orig_idx,
                                    m,
                                    st,
                                    toks,
                                    _pf_ext,
                                    _m_spans,
                                    _engram_span,
                                ) in enumerate(ordered):
                                    sampled_tok = int(sampled_cpu[req_idx])
                                    if sampled_tok < 0:
                                        self._slot_gpu_last_sampled[m.slot] = False
                                        results[orig_idx] = _empty_support(m)
                                        continue
                                    committed = m.position + 1
                                    st.position = committed
                                    if self.cfg.engram_layer_ids:
                                        self._update_engram_lookback(m.slot, toks)
                                    st.last_sampled_token = sampled_tok
                                    st.generated += 1
                                    st.record_generated_token(
                                        sampled_tok, masked_tail=True
                                    )
                                    finish = st.check_finish_after_token(sampled_tok)
                                    if collect_results:
                                        results[orig_idx] = MemberResult(
                                            slot=m.slot,
                                            committed_pos=committed,
                                            accepted_drafts=0,
                                            finish=finish,
                                            tokens=[sampled_tok],
                                        )
                                return self._finalize_step_results(results, collect_results)

                            if async_d2h:
                                return PendingStepHandle(
                                    step=step,
                                    active_slots=frozenset(member_slots),
                                    d2h_event=d2h_ev,
                                    finalize=_finalize_decode_cg,
                                )
                            if d2h_ev is not None:
                                d2h_ev.synchronize()
                            return _finalize_decode_cg()
                        decode_cg_fallback_reason = f"capture_failed:{variant!r}"

            if decode_cg_fallback_reason is not None:
                self.cuda_graph_runner.record_eager_fallback(
                    ExecMode.DECODE, len(ordered), decode_cg_fallback_reason
                )

        precomputed_pt: tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        prefill_plan: PrefillStagePlan | None = None
        if (
            mode_str == "prefill"
            and not self.dry_run
            and (self.prefill_late_prune_tail is not None or has_any_late_hint)
        ):
            # Skip 3-stage split when every member keeps all qlen rows (e.g. short prompts
            # <= 140 tokens, final chunks <= 140 tokens, or explicit late_from <= pos0):
            # unified 40-layer forward avoids cut-layer duplicate work & metadata rebuild.
            all_full_late = True
            for r_idx, (pos0, qlen, wants) in enumerate(
                zip(member_positions, member_qlens, member_wants_sample, strict=True)
            ):
                lf = member_late_from[r_idx] if has_any_late_hint else None
                if lf is not None:
                    keep_r = max(0, (pos0 + qlen) - max(pos0, int(lf)))
                elif not wants:
                    keep_r = 0
                elif self.prefill_late_prune_tail is None or self.prefill_late_prune_tail <= 0:
                    keep_r = qlen
                else:
                    keep_r = min(qlen, int(self.prefill_late_prune_tail))
                if keep_r < qlen:
                    all_full_late = False
                    break
            if not all_full_late:
                precomputed_pt = self.meta_builder.build_page_table_tensors(
                    member_slots, page_tables_arg
                )
                prefill_plan = self.meta_builder.build_prefill_stage_plan(
                    member_slots=member_slots,
                    member_positions=member_positions,
                    member_query_lens=member_qlens,
                    member_wants_sample=member_wants_sample,
                    page_tables=page_tables_arg,
                    late_tail_tokens=self.prefill_late_prune_tail,
                    draft_seed_tail_tokens=self.prefill_late_prune_tail,
                    member_late_from=member_late_from if has_any_late_hint else None,
                    member_seed_from=member_seed_from if has_any_seed_hint else None,
                    member_cached_tokens=member_cached_tokens if has_any_cached else None,
                    enable_draft_seed=(self.enable_draft and self.cfg.num_draft_layers > 0),
                    precomputed_page_tables=precomputed_pt,
                )

        input_ids, positions, step_meta = self.meta_builder.build_with_input_ids(
            mode=mode_str,
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=member_qlens,
            flat_tokens=flat_tokens,
            page_tables=page_tables_arg,
            num_decodes_override=num_dec_override,
            prefill_plan=prefill_plan,
            member_cached_tokens=member_cached_tokens if has_any_cached else None,
            precomputed_page_tables=precomputed_pt,
        )

        # Capture draft auxiliary states whenever draft is enabled and either:
        # - ordinary DECODE maintains 3-layer Draft SWA (1 row/req, zero autoregressive draft steps), or
        # - Prefill/Mixed has DraftSeed rows to project.
        capture_aux = (
            self.enable_draft
            and self.cfg.num_draft_layers > 0
            and (
                mode_str == "decode"
                or prefill_plan is None
                or (
                    prefill_plan.draft_seed_positions is not None
                    and prefill_plan.draft_seed_positions.numel() > 0
                )
            )
        )

        # Compute per-member output row indices up front so non-dry-run paths project
        # lm_head ONLY on rows that actually sample, via sharded FP32 logits + HX.
        out_rows: list[int | None] = []
        tok_cursor = 0
        for req_idx, (_orig_idx, _m, _st, toks, _pf_ext, _m_spans, _engram_span) in enumerate(
            ordered
        ):
            qlen = len(toks)
            full_last_row = tok_cursor + qlen - 1
            tok_cursor += qlen
            out_row = (
                prefill_plan.late_request_last_row.get(req_idx)
                if prefill_plan is not None
                else full_last_row
            )
            out_rows.append(out_row)

        sampled_by_req: dict[int, int] = {}
        staged_rng: dict[int, int] = {}
        logprobs_by_req: dict[int, tuple[int, TokenLogprob]] = {}
        fast_req_set: set[int] = set()
        dspark_aux: torch.Tensor | None = None
        dry_logits: torch.Tensor | None = None
        swa_advanced = False
        decode_seeded_draft = False
        stream_synced = False
        staging = (
            self._next_prefill_staging()
            if async_d2h and step.mode in _PREFILL_MODES
            else None
        )
        if staging is not None:
            staging.in_flight = True

        if self.dry_run:
            dry_logits, dspark_aux = self._run_model_forward(
                input_ids,
                positions,
                step_meta,
                engram_ref=engram_ref,
                engram_staging=engram_staging,
                engram_row_indices=engram_row_indices,
                member_media_spans=media_spans,
                capture_dspark_aux=capture_aux,
            )
        else:
            assert self.model is not None
            # Defer final RMSNorm to LM Head so only sampling rows (1/req, or 0 on
            # non-sampling chunks) pay RMSNorm, fused directly into SM90a LM Head.
            skip_trunk_norm = (
                self.device.type == "cuda" and self._model_supports_skip_trunk_norm()
            )
            eager_static_engram: tuple[torch.Tensor, torch.Tensor] | None = None
            if decode_use_rec272 and engram_ctrl is not None and self.cfg.engram_layer_ids:
                n_eg_layers = len(self.cfg.engram_layer_ids)
                eg_flat_dim = int(engram_ctrl.n_hash_cols) * int(engram_ctrl.head_dim)
                n_dec_rows = len(ordered)
                if (
                    self._decode_rec272_rows_buf is None
                    or self._decode_rec272_rows_buf.shape[0] != n_eg_layers
                    or self._decode_rec272_rows_buf.shape[1] < n_dec_rows
                    or self._decode_rec272_rows_buf.shape[2] != eg_flat_dim
                ):
                    cap_r = max(n_dec_rows, 128)
                    self._decode_rec272_rows_buf = torch.zeros(
                        (n_eg_layers, cap_r, eg_flat_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._decode_rec272_mask_buf = torch.zeros(
                        (cap_r,), dtype=torch.bool, device=self.device
                    )
                assert self._decode_rec272_mask_buf is not None
                eg_rows_v = self._decode_rec272_rows_buf.view(-1, eg_flat_dim)[
                    : n_eg_layers * n_dec_rows
                ].view(n_eg_layers, n_dec_rows, eg_flat_dim)
                eg_mask_v = self._decode_rec272_mask_buf[:n_dec_rows]
                _stage_decode_rec272_into(eg_rows_v, eg_mask_v, async_h2d=False)
                eager_static_engram = (eg_rows_v, eg_mask_v)
            normed, dspark_aux = self._run_model_trunk(
                input_ids,
                positions,
                step_meta,
                engram_ref=None if eager_static_engram is not None else engram_ref,
                engram_staging=None if eager_static_engram is not None else engram_staging,
                engram_row_indices=None if eager_static_engram is not None else engram_row_indices,
                static_engram_inputs=eager_static_engram,
                member_media_spans=media_spans,
                capture_dspark_aux=capture_aux,
                apply_final_norm=(not skip_trunk_norm),
            )
            if (
                mode_str == "decode"
                and self.enable_draft
                and self.cfg.num_draft_layers > 0
                and getattr(self.model, "draft", None) is not None
                and dspark_aux is not None
                and dspark_aux.shape[0] == positions.shape[0]
            ):
                main_x_dec = self.model.draft.combine_target_aux(dspark_aux)
                self.model.draft.seed_context_kv_planar(
                    main_x_dec,
                    positions,
                    step_meta.swa_metadata.req_slot_ids,
                    step_meta.swa_metadata.row_requests,
                )
                decode_seeded_draft = True
            fast_req_indices: list[int] = []
            custom_req_indices: list[int] = []
            if normed.shape[0] > 0:
                eager_filt_avail = (
                    self.device.type == "cuda" and has_native_filtered_sampling()
                )
                eager_max_banned = 0
                if eager_filt_avail:
                    for req_idx, (_orig_idx, m, st, _toks, _pf_ext, _m_spans, _engram_span) in enumerate(
                        ordered
                    ):
                        if (m.flags & MEMBER_FLAG_SAMPLE) and out_rows[req_idx] is not None:
                            bl = len(st.banned_tokens)
                            if bl > eager_max_banned:
                                eager_max_banned = bl
                eager_banned_avail = eager_filt_avail and eager_max_banned <= BANNED_CAPS[-1]
                for req_idx, (_orig_idx, m, st, _toks, _pf_ext, _m_spans, _engram_span) in enumerate(
                    ordered
                ):
                    if (m.flags & MEMBER_FLAG_SAMPLE) and out_rows[req_idx] is not None:
                        if needs_custom_sampling(
                            st,
                            want_logprobs=bool(m.flags & MEMBER_FLAG_SCORES),
                            native_filtered=eager_filt_avail,
                            native_banned=eager_banned_avail,
                        ):
                            custom_req_indices.append(req_idx)
                        else:
                            fast_req_indices.append(req_idx)

                if fast_req_indices:
                    n_fast = len(fast_req_indices)
                    fast_rows = [int(out_rows[r]) for r in fast_req_indices]
                    fast_states = [ordered[r][2] for r in fast_req_indices]
                    sample_slots = [ordered[r][1].slot for r in fast_req_indices]
                    sample_temps = [float(st.sampling.temperature) for st in fast_states]
                    sample_pos = [
                        ordered[r][1].position + len(ordered[r][3]) - 1
                        for r in fast_req_indices
                    ]
                    is_identity_rows = (
                        n_fast == normed.shape[0]
                        and all(fast_rows[i] == i for i in range(n_fast))
                    )
                    is_single_slice = (not is_identity_rows) and n_fast == 1
                    any_stochastic_f = any(t > 0.0 for t in sample_temps)
                    any_filtered_f = bool(
                        eager_filt_avail
                        and any(
                            has_fused_constraints(st)
                            or bool(st.banned_tokens)
                            or (0 < st.sampling.top_k < self.cfg.vocab_size)
                            or (0.0 < st.sampling.top_p < 1.0)
                            or (0.0 < st.min_p < 1.0)
                            for st in fast_states
                        )
                    )
                    fast_max_banned = (
                        max((len(st.banned_tokens) for st in fast_states), default=0)
                        if eager_banned_avail
                        else 0
                    )
                    any_banned_f = bool(eager_banned_avail and fast_max_banned > 0)
                    use_fused_greedy_f = (
                        self.device.type == "cuda"
                        and not any_stochastic_f
                        and ((not any_filtered_f and not any_banned_f) or (
                            supports_masked_head(self.model)
                            and can_fuse_masked_greedy(fast_states, tp_size=self.tp_size)
                            and self.model._native_bf16_lm_head_weight(normed) is not None
                        ))
                        and has_native_hx_argmax_merge()
                        and hasattr(self.model, "_native_bf16_lm_head_weight")
                        and hasattr(self.model, "lm_head")
                        and hasattr(self.model, "compute_sharded_greedy_argmax_from_hidden")
                    )

                    # Coalesce fast-sampling H2D metadata through meta_builder's pinned slab.
                    if self.device.type == "cuda":
                        need_row_idx_h2d = not (is_identity_rows or is_single_slice)
                        n_i64_f = n_fast + (n_fast if need_row_idx_h2d else 0)
                        n_i32_f = 1 if use_fused_greedy_f else (n_fast + 1)
                        p32_f, p64_f, ev_f = self.meta_builder._acquire_pinned_buffers(
                            n_i32_f, max(1, n_i64_f)
                        )
                        if use_fused_greedy_f:
                            p32_f[0] = n_fast
                        else:
                            for i, pv in enumerate(sample_pos):
                                p32_f[i] = pv
                            p32_f[n_fast] = n_fast
                        for i, sv in enumerate(sample_slots):
                            p64_f[i] = sv
                        if need_row_idx_h2d:
                            for i, rv in enumerate(fast_rows):
                                p64_f[n_fast + i] = rv
                        d32_f = p32_f[:n_i32_f].to(self.device, non_blocking=True)
                        d64_f = p64_f[:n_i64_f].to(self.device, non_blocking=True)
                        temps_t: torch.Tensor | None = None
                        if not use_fused_greedy_f:
                            pin_temps = (
                                staging.temps[:n_fast]
                                if staging is not None
                                else self._get_pin_f32_temps(n_fast)
                            )
                            for i, tv in enumerate(sample_temps):
                                pin_temps[i] = tv
                            temps_t = pin_temps.to(self.device, non_blocking=True)
                        if ev_f is not None:
                            ev_f.record(torch.cuda.current_stream(self.device))
                        pos_t = None if use_fused_greedy_f else d32_f[:n_fast]
                        row_cnt_t = d32_f[0:1] if use_fused_greedy_f else d32_f[n_fast : n_fast + 1]
                        slot_idx_t = d64_f[:n_fast]
                        if is_identity_rows:
                            sample_hidden = normed
                        elif is_single_slice:
                            r0 = fast_rows[0]
                            sample_hidden = normed[r0 : r0 + 1]
                        else:
                            sample_hidden = normed.index_select(0, d64_f[n_fast : 2 * n_fast])
                    else:
                        if is_identity_rows:
                            sample_hidden = normed
                        elif is_single_slice:
                            r0 = fast_rows[0]
                            sample_hidden = normed[r0 : r0 + 1]
                        else:
                            sample_hidden = normed.index_select(
                                0, torch.tensor(fast_rows, dtype=torch.int64, device=self.device)
                            )
                        slot_idx_t = torch.tensor(
                            sample_slots, dtype=torch.int64, device=self.device
                        )
                        temps_t = torch.tensor(
                            sample_temps, dtype=torch.float32, device=self.device
                        )
                        pos_t = torch.tensor(
                            sample_pos, dtype=torch.int32, device=self.device
                        )
                        row_cnt_t = torch.tensor(
                            [n_fast], dtype=torch.int32, device=self.device
                        )

                    effective_hx = (
                        self._hx_handle
                        if self.tp_size > 1
                        else (self._hx_handle if self._hx_handle >= 0 else -1)
                    )
                    sampled_t = torch.empty(
                        (n_fast,), dtype=torch.int32, device=self.device
                    )
                    constraints = None
                    if any_filtered_f:
                        banned_cap_f = banned_capacity(fast_max_banned)
                        req_cap_f = max(16, 1 << (n_fast - 1).bit_length())
                        aux_key_f = ("eager", req_cap_f, banned_cap_f)
                        eager_aux_bufs = self._eager_filter_aux.get(aux_key_f)
                        if eager_aux_bufs is None:
                            lm_head = getattr(self.model, "lm_head", None)
                            lm_w = getattr(lm_head, "weight", None)
                            width = (
                                int(lm_w.shape[0])
                                if lm_w is not None
                                else (self.cfg.vocab_size // max(1, self.tp_size))
                            )
                            # Eager sampling also serves Prefill while Decode sleeps.
                            eager_aux_bufs = _VerifyFilterAuxBuffers(
                                req_cap_f,
                                banned_cap_f,
                                self.device,
                                vocab_begin=self.rank * width,
                                local_width=width,
                                vocab_size=self.cfg.vocab_size,
                                row_cap=req_cap_f,
                            )
                            self._eager_filter_aux[aux_key_f] = eager_aux_bufs
                        constraints = eager_aux_bufs.prepare_constraints(
                            fast_states, verify=False
                        )
                        self._fill_decode_masks(
                            constraints,
                            fast_states,
                            sparse_cap=128
                            if use_fused_greedy_f and n_fast <= 16
                            else 0,
                        )
                    if use_fused_greedy_f:
                        l_vals, l_ids = sampling_head(
                            self.model,
                            sample_hidden,
                            pre_norm=skip_trunk_norm,
                            greedy=True,
                            vocab_begin=self.rank * self.model.lm_head.weight.shape[0],
                            constraints=constraints,
                            eager_sparse=mode_str == "decode",
                        )
                        reduce_sharded_greedy_argmax(
                            l_vals,
                            l_ids,
                            tp_size=self.tp_size,
                            hx_handle=effective_hx,
                            device_row_count=row_cnt_t,
                            out=sampled_t,
                        )
                    else:
                        sharded_logits = sampling_head(
                            self.model,
                            sample_hidden,
                            pre_norm=skip_trunk_norm,
                            greedy=False,
                            vocab_begin=0,
                            constraints=constraints,
                        )
                        seeds_t = self.workspace.rng_seed.index_select(0, slot_idx_t)
                        ctrs_t = self.workspace.rng_counter.index_select(0, slot_idx_t)
                        if any_filtered_f:
                            row_reqs_f = self.meta_builder._get_arange_i32(n_fast)
                            if eager_aux_bufs.has_sparse_bans:
                                apply_logits_mask_penalties_sharded(
                                    sharded_logits,
                                    vocab_begin=constraints.vocab_begin,
                                    device_row_count=row_cnt_t,
                                    row_requests=row_reqs_f,
                                    banned_tokens=eager_aux_bufs.banned_dev,
                                    device_banned_count=(
                                        eager_aux_bufs.banned_active_count_dev
                                    ),
                                )
                            assert temps_t is not None and pos_t is not None
                            sample_decode_filtered_step(
                                **constraints.sample_args(),
                                hx_handle=effective_hx,
                                tp=self.tp_size,
                                logits=sharded_logits,
                                device_row_count=row_cnt_t,
                                row_requests=row_reqs_f,
                                temperatures=temps_t,
                                top_k=eager_aux_bufs.top_k_dev[:n_fast],
                                top_p=eager_aux_bufs.top_p_dev[:n_fast],
                                min_p=eager_aux_bufs.min_p_dev[:n_fast],
                                rng_seed=seeds_t,
                                rng_counter=ctrs_t,
                                positions=pos_t,
                                tokens_out=sampled_t,
                            )
                        else:
                            assert temps_t is not None and pos_t is not None
                            ops.sample_decode_step(
                                hx_handle=effective_hx,
                                tp=self.tp_size,
                                logits=sharded_logits,
                                device_row_count=row_cnt_t,
                                temperatures=temps_t,
                                rng_seed=seeds_t,
                                rng_counter=ctrs_t,
                                positions=pos_t,
                                tokens_out=sampled_t,
                            )
                        counters = self.workspace.rng_counter
                        counters.index_copy_(0, slot_idx_t, torch.where(
                            sampled_t >= 0, ctrs_t, counters.index_select(0, slot_idx_t)
                        ))
                    last = self.workspace.last_sampled_tokens
                    last.index_copy_(0, slot_idx_t, torch.where(
                        sampled_t >= 0, sampled_t, last.index_select(0, slot_idx_t)
                    ))
                    for s in sample_slots:
                        self._slot_gpu_last_sampled[s] = True
                    if self.device.type == "cuda":
                        pin_out = (
                            staging.tokens[:n_fast]
                            if staging is not None
                            else self._get_pin_eager_tokens_out(n_fast)
                        )
                        pin_out.copy_(sampled_t, non_blocking=True)
                        # Enqueue lightweight SWA range advance before host sync so no
                        # trailing GPU kernel launches after execute_step wakes up.
                        if not swa_advanced and step_meta.swa_metadata.seq_lens is not None:
                            if prefill_plan is not None:
                                self.workspace.advance_swa_ranges_batch(
                                    step_meta.swa_metadata.req_slot_ids,
                                    step_meta.swa_metadata.committed_tokens,
                                    step_meta.swa_metadata.seq_lens,
                                    groups=("early",),
                                    device_req_count=step_meta.swa_metadata.device_requests,
                                )
                                if (
                                    prefill_plan.late_req_spans
                                    and prefill_plan.late_step_meta is not None
                                    and prefill_plan.late_step_meta.swa_metadata.seq_lens is not None
                                ):
                                    late_swa = prefill_plan.late_step_meta.swa_metadata
                                    self.workspace.advance_swa_ranges_batch(
                                        late_swa.req_slot_ids,
                                        late_swa.committed_tokens,
                                        late_swa.seq_lens,
                                        groups=("late",),
                                        device_req_count=late_swa.device_requests,
                                    )
                                    swa_advanced = True
                                elif not prefill_plan.late_req_spans:
                                    swa_advanced = True
                            else:
                                self.workspace.advance_swa_ranges_batch(
                                    step_meta.swa_metadata.req_slot_ids,
                                    step_meta.swa_metadata.committed_tokens,
                                    step_meta.swa_metadata.seq_lens,
                                    groups=("early", "late", "draft")
                                    if decode_seeded_draft
                                    else ("early", "late"),
                                    device_req_count=step_meta.swa_metadata.device_requests,
                                )
                                swa_advanced = True
                    if staging is None:
                        if self.device.type == "cuda":
                            torch.cuda.current_stream(self.device).synchronize()
                            stream_synced = True
                            sampled_cpu = pin_out.tolist()
                        else:
                            sampled_cpu = sampled_t.tolist()
                        sampled_by_req.update(
                            zip(fast_req_indices, sampled_cpu, strict=True)
                        )
                    fast_req_set.update(fast_req_indices)

                if custom_req_indices:
                    custom_rows = [int(out_rows[r]) for r in custom_req_indices]
                    if len(custom_rows) == 1:
                        rc0 = custom_rows[0]
                        custom_hidden = normed[rc0 : rc0 + 1]
                    else:
                        custom_row_idx_t = torch.empty(
                            (len(custom_rows),), dtype=torch.int64, device=self.device
                        )
                        copy_host_mirror(
                            custom_row_idx_t,
                            torch.tensor(custom_rows, dtype=torch.int64, device="cpu"),
                        )
                        custom_hidden = normed.index_select(0, custom_row_idx_t)
                    if skip_trunk_norm:
                        sharded_custom = self.model.compute_sharded_logits_from_hidden(
                            custom_hidden
                        )
                    else:
                        sharded_custom = self.model.compute_sharded_logits(custom_hidden)
                    custom_states = [ordered[r][2] for r in custom_req_indices]
                    want_any_custom_scores = any(
                        bool(ordered[r][1].flags & MEMBER_FLAG_SCORES)
                        or ordered[r][2].logprobs is not None
                        for r in custom_req_indices
                    )
                    v_beg_c = self.rank * int(sharded_custom.shape[1])
                    local_w_c = int(sharded_custom.shape[1])
                    raw_full_custom: torch.Tensor | None = None
                    custom_grammar_masked = False
                    if self._has_shared_grammar_arena() and any(
                        st.is_constraint_active() for st in custom_states
                    ):
                        if want_any_custom_scores:
                            raw_full_custom = gather_full_logits(
                                sharded_custom, self.cfg.vocab_size, self.tp_size
                            )
                        custom_grammar_masked = self._apply_shared_decode_grammar_mask(
                            sharded_custom, custom_states, v_beg_c, local_w_c
                        )
                    full_custom = gather_full_logits(
                        sharded_custom, self.cfg.vocab_size, self.tp_size
                    )
                    for c_pos, req_idx in enumerate(custom_req_indices):
                        m_c = ordered[req_idx][1]
                        st_c = ordered[req_idx][2]
                        slot_c = m_c.slot
                        score_row = (
                            raw_full_custom[c_pos]
                            if raw_full_custom is not None
                            else full_custom[c_pos]
                        )
                        if staging is not None:
                            score = collect_results and (
                                bool(m_c.flags & MEMBER_FLAG_SCORES)
                                or st_c.logprobs is not None
                            )
                            staged_rng[req_idx] = st_c.rng_stream
                            token = staging.stage_custom(
                                len(fast_req_indices) + c_pos,
                                full_custom[c_pos],
                                st_c,
                                (st_c.logprobs or 0) if score else None,
                                score_logits=score_row,
                                skip_grammar=custom_grammar_masked,
                            )
                            last = self.workspace.last_sampled_tokens[slot_c : slot_c + 1]
                            last.copy_(torch.where(token >= 0, token, last))
                            self._slot_gpu_last_sampled[slot_c] = True
                            if hasattr(self.workspace, "rng_counter"):
                                self.workspace.rng_counter[slot_c : slot_c + 1] += token >= 0
                            continue
                        tok_c, next_rng = sample_from_logits(
                            full_custom[c_pos],
                            st_c,
                            st_c.rng_stream,
                            skip_grammar=custom_grammar_masked,
                        )
                        if tok_c >= 0:
                            st_c.rng_stream = next_rng
                            if hasattr(self.workspace, "rng_counter"):
                                self.workspace.rng_counter[slot_c : slot_c + 1] += 1
                        sampled_by_req[req_idx] = tok_c
                        if (
                            collect_results
                            and (bool(m_c.flags & MEMBER_FLAG_SCORES) or st_c.logprobs is not None)
                        ):
                            top_k_c = int(st_c.logprobs) if st_c.logprobs is not None else 0
                            logprobs_by_req[req_idx] = (
                                top_k_c,
                                compute_token_logprob(score_row, tok_c, top_k_c),
                            )

        # Advance SWA valid ranges on device (zero per-slot .item() host syncs).
        assert step_meta.swa_metadata.seq_lens is not None
        if prefill_plan is not None:
            if not swa_advanced:
                self.workspace.advance_swa_ranges_batch(
                    step_meta.swa_metadata.req_slot_ids,
                    step_meta.swa_metadata.committed_tokens,
                    step_meta.swa_metadata.seq_lens,
                    groups=("early",),
                    device_req_count=step_meta.swa_metadata.device_requests,
                )
                if prefill_plan.late_req_spans:
                    if prefill_plan.late_step_meta is not None:
                        late_swa = prefill_plan.late_step_meta.swa_metadata
                        assert late_swa.seq_lens is not None
                        self.workspace.advance_swa_ranges_batch(
                            late_swa.req_slot_ids,
                            late_swa.committed_tokens,
                            late_swa.seq_lens,
                            groups=("late",),
                            device_req_count=late_swa.device_requests,
                        )
                    else:
                        late_slots_t = torch.tensor(
                            [s for s, _, _ in prefill_plan.late_req_spans],
                            dtype=torch.int32,
                            device=self.device,
                        )
                        late_beg_t = torch.tensor(
                            [b for _, b, _ in prefill_plan.late_req_spans],
                            dtype=torch.int32,
                            device=self.device,
                        )
                        late_end_t = torch.tensor(
                            [e for _, _, e in prefill_plan.late_req_spans],
                            dtype=torch.int32,
                            device=self.device,
                        )
                        self.workspace.advance_swa_ranges_batch(
                            late_slots_t, late_beg_t, late_end_t, groups=("late",)
                        )
        else:
            if not swa_advanced:
                self.workspace.advance_swa_ranges_batch(
                    step_meta.swa_metadata.req_slot_ids,
                    step_meta.swa_metadata.committed_tokens,
                    step_meta.swa_metadata.seq_lens,
                    groups=("early", "late", "draft")
                    if decode_seeded_draft
                    else ("early", "late"),
                    device_req_count=step_meta.swa_metadata.device_requests,
                )
            # On non-pruned Prefill/Mixed steps with draft enabled, honor explicit seed_from
            # (or full 140-row context projection tail up to swa_ring_cap) without pre-clipping
            # to 128 rows; advance_swa_ranges_batch still commits at most the last 128 visible rows.
            if (
                mode_str != "decode"
                and not self.dry_run
                and self.model is not None
                and getattr(self.model, "draft", None) is not None
                and dspark_aux is not None
                and dspark_aux.shape[0] == positions.shape[0]
            ):
                default_seed_tail = (
                    int(self.prefill_late_prune_tail)
                    if (self.prefill_late_prune_tail is not None and self.prefill_late_prune_tail > 0)
                    else ops.SLIDING_WINDOW
                )
                max_ring_write = min(
                    self.workspace.swa_ring_cap, max(ops.SLIDING_WINDOW, default_seed_tail)
                )
                seed_row_indices: list[int] = []
                seed_positions: list[int] = []
                seed_row_reqs: list[int] = []
                seed_slots: list[int] = []
                seed_first_pos: list[int] = []
                seed_end_pos: list[int] = []
                row_cursor = 0
                for req_idx, (slot, pos0, qlen) in enumerate(
                    zip(member_slots, member_positions, member_qlens, strict=True)
                ):
                    chunk_end = pos0 + qlen
                    explicit_seed = member_seed_from[req_idx]
                    if explicit_seed is not None:
                        keep_start = max(pos0, int(explicit_seed))
                        if chunk_end - keep_start > self.workspace.swa_ring_cap:
                            keep_start = chunk_end - self.workspace.swa_ring_cap
                    else:
                        keep_start = max(pos0, chunk_end - max_ring_write)
                    if keep_start < chunk_end:
                        drop = keep_start - pos0
                        keep = chunk_end - keep_start
                        seed_req_idx = len(seed_slots)
                        seed_slots.append(slot)
                        seed_first_pos.append(keep_start)
                        seed_end_pos.append(chunk_end)
                        seed_row_indices.extend(
                            range(row_cursor + drop, row_cursor + qlen)
                        )
                        seed_positions.extend(range(keep_start, chunk_end))
                        seed_row_reqs.extend([seed_req_idx] * keep)
                    row_cursor += qlen

                if seed_row_indices:
                    n_sb = len(seed_slots)
                    if len(seed_row_indices) == positions.shape[0]:
                        seed_aux = dspark_aux
                        seed_pos_t = positions
                        seed_slots_t = step_meta.swa_metadata.req_slot_ids
                        seed_row_reqs_t = step_meta.swa_metadata.row_requests
                        if self.device.type == "cuda":
                            p32_s, _, ev_s = self.meta_builder._acquire_pinned_buffers(
                                2 * n_sb, 1
                            )
                            p32_s[:n_sb] = torch.tensor(seed_first_pos, dtype=torch.int32)
                            p32_s[n_sb : 2 * n_sb] = torch.tensor(seed_end_pos, dtype=torch.int32)
                            d32_s = p32_s[: 2 * n_sb].to(self.device, non_blocking=True)
                            if ev_s is not None:
                                ev_s.record(torch.cuda.current_stream(self.device))
                            seed_first_t = d32_s[:n_sb]
                            seed_end_t = d32_s[n_sb:]
                        else:
                            seed_first_t = torch.tensor(
                                seed_first_pos, dtype=torch.int32, device=self.device
                            )
                            seed_end_t = torch.tensor(
                                seed_end_pos, dtype=torch.int32, device=self.device
                            )
                    else:
                        n_sr = len(seed_row_reqs)
                        n_si = len(seed_row_indices)
                        is_contig_seed = (
                            n_si > 0
                            and seed_row_indices[-1] - seed_row_indices[0] + 1 == n_si
                            and all(
                                seed_row_indices[k] == seed_row_indices[0] + k
                                for k in range(1, n_si)
                            )
                        )
                        if is_contig_seed and n_sb == 1 and len(member_slots) == 1:
                            s0 = seed_row_indices[0]
                            s1 = s0 + n_si
                            seed_aux = dspark_aux[s0:s1]
                            seed_pos_t = positions[s0:s1]
                            seed_slots_t = step_meta.swa_metadata.req_slot_ids
                            seed_row_reqs_t = step_meta.swa_metadata.row_requests[s0:s1]
                            if self.device.type == "cuda":
                                p32_s, _, ev_s = self.meta_builder._acquire_pinned_buffers(2, 1)
                                p32_s[0] = seed_first_pos[0]
                                p32_s[1] = seed_end_pos[0]
                                d32_s = p32_s[:2].to(self.device, non_blocking=True)
                                if ev_s is not None:
                                    ev_s.record(torch.cuda.current_stream(self.device))
                                seed_first_t = d32_s[:1]
                                seed_end_t = d32_s[1:2]
                            else:
                                seed_first_t = torch.tensor(
                                    seed_first_pos, dtype=torch.int32, device=self.device
                                )
                                seed_end_t = torch.tensor(
                                    seed_end_pos, dtype=torch.int32, device=self.device
                                )
                        elif self.device.type == "cuda":
                            p32_s, p64_s, ev_s = self.meta_builder._acquire_pinned_buffers(
                                3 * n_sb + n_sr, 2 * n_si
                            )
                            p32_s[:n_sb] = torch.tensor(seed_slots, dtype=torch.int32)
                            p32_s[n_sb : 2 * n_sb] = torch.tensor(
                                seed_first_pos, dtype=torch.int32
                            )
                            p32_s[2 * n_sb : 3 * n_sb] = torch.tensor(
                                seed_end_pos, dtype=torch.int32
                            )
                            p32_s[3 * n_sb : 3 * n_sb + n_sr] = torch.tensor(
                                seed_row_reqs, dtype=torch.int32
                            )
                            p64_s[:n_si] = torch.tensor(seed_row_indices, dtype=torch.int64)
                            p64_s[n_si : 2 * n_si] = torch.tensor(
                                seed_positions, dtype=torch.int64
                            )
                            d32_s = p32_s[: 3 * n_sb + n_sr].to(self.device, non_blocking=True)
                            d64_s = p64_s[: 2 * n_si].to(self.device, non_blocking=True)
                            if ev_s is not None:
                                ev_s.record(torch.cuda.current_stream(self.device))
                            seed_slots_t = d32_s[:n_sb]
                            seed_first_t = d32_s[n_sb : 2 * n_sb]
                            seed_end_t = d32_s[2 * n_sb : 3 * n_sb]
                            seed_row_reqs_t = d32_s[3 * n_sb :]
                            seed_aux = dspark_aux.index_select(0, d64_s[:n_si])
                            seed_pos_t = d64_s[n_si:]
                        else:
                            seed_idx_t = torch.tensor(
                                seed_row_indices, dtype=torch.long, device=self.device
                            )
                            seed_aux = dspark_aux.index_select(0, seed_idx_t)
                            seed_pos_t = torch.tensor(
                                seed_positions, dtype=torch.int64, device=self.device
                            )
                            seed_slots_t = torch.tensor(
                                seed_slots, dtype=torch.int32, device=self.device
                            )
                            seed_row_reqs_t = torch.tensor(
                                seed_row_reqs, dtype=torch.int32, device=self.device
                            )
                            seed_first_t = torch.tensor(
                                seed_first_pos, dtype=torch.int32, device=self.device
                            )
                            seed_end_t = torch.tensor(
                                seed_end_pos, dtype=torch.int32, device=self.device
                            )
                    main_x = self.model.draft.combine_target_aux(seed_aux)
                    self.model.draft.seed_context_kv_planar(
                        main_x,
                        seed_pos_t,
                        seed_slots_t,
                        seed_row_reqs_t,
                    )
                    self.workspace.advance_swa_ranges_batch(
                        seed_slots_t,
                        seed_first_t,
                        seed_end_t,
                        groups=("draft",),
                    )

        # Only custom/dry-run sampled slots still need host->GPU last_sampled_tokens scatter
        # (fast_req_indices already updated last_sampled_tokens directly on GPU).
        sampled_slots_batch: list[int] = []
        sampled_toks_batch: list[int] = []

        def finalize_members() -> list[MemberResult]:
            if staging is not None:
                staging.unpack(
                    fast_req_indices + custom_req_indices,
                    sampled_by_req,
                    logprobs_by_req,
                )
                staging.in_flight = False
            for req_idx, (orig_idx, m, st, toks, *_) in enumerate(ordered):
                qlen = len(toks)
                out_row = out_rows[req_idx]

                committed = m.position + qlen
                self._slot_clean[m.slot] = False

                out_tokens = []
                out_scores = []
                finish = None
                if (m.flags & MEMBER_FLAG_SAMPLE) and out_row is not None:
                    if req_idx in sampled_by_req:
                        sampled_tok = sampled_by_req[req_idx]
                        lp_pair = logprobs_by_req.get(req_idx)
                        if lp_pair is not None and collect_results:
                            out_scores = [lp_pair[1]]
                    else:
                        assert dry_logits is not None
                        sampled_tok, next_rng = _sample_from_logits(
                            dry_logits[out_row], st, st.rng_stream
                        )
                        if sampled_tok >= 0:
                            st.rng_stream = next_rng
                            if hasattr(self.workspace, "rng_counter"):
                                self.workspace.rng_counter[m.slot : m.slot + 1] += 1
                        if collect_results and (
                            bool(m.flags & MEMBER_FLAG_SCORES)
                            or st.logprobs is not None
                        ):
                            top_k = int(st.logprobs) if st.logprobs is not None else 0
                            lp = compute_token_logprob(
                                dry_logits[out_row], sampled_tok, top_k
                            )
                            out_scores = [lp]
                    if sampled_tok < 0:
                        if req_idx in staged_rng:
                            st.rng_stream = staged_rng[req_idx]
                        self._slot_gpu_last_sampled[m.slot] = False
                        results[orig_idx] = _empty_support(m)
                        continue
                    st.position = committed
                    st.last_sampled_token = sampled_tok
                    if staging is None and req_idx not in fast_req_set:
                        sampled_slots_batch.append(m.slot)
                        sampled_toks_batch.append(sampled_tok)
                    st.generated += 1
                    st.record_generated_token(sampled_tok)
                    out_tokens.append(sampled_tok)
                    finish = st.check_finish_after_token(sampled_tok)
                else:
                    st.position = committed
                self._update_engram_lookback(m.slot, toks)
                if collect_results:
                    results[orig_idx] = MemberResult(
                        slot=m.slot,
                        committed_pos=committed,
                        accepted_drafts=0,
                        finish=finish,
                        tokens=out_tokens,
                        scores=out_scores,
                    )

            return self._finalize_step_results(results, collect_results)

        if staging is not None:
            # The event covers sampling, SWA, draft seeding and Engram joins,
            # including Early-only chunks that never enqueue a token copy.
            return PendingStepHandle(
                step=step,
                active_slots=frozenset(member_slots),
                d2h_event=torch.cuda.current_stream(self.device).record_event(),
                finalize=finalize_members,
            )

        finalized = finalize_members()
        if sampled_slots_batch:
            n_ls = len(sampled_slots_batch)
            if self.device.type == "cuda":
                p32_l, p64_l, ev_l = self.meta_builder._acquire_pinned_buffers(n_ls, n_ls)
                for i in range(n_ls):
                    p64_l[i] = sampled_slots_batch[i]
                    p32_l[i] = sampled_toks_batch[i]
                s_idx = p64_l[:n_ls].to(self.device, non_blocking=True)
                s_val = p32_l[:n_ls].to(self.device, non_blocking=True)
                if ev_l is not None:
                    ev_l.record(torch.cuda.current_stream(self.device))
            else:
                s_idx = torch.tensor(sampled_slots_batch, dtype=torch.long, device=self.device)
                s_val = torch.tensor(sampled_toks_batch, dtype=torch.int32, device=self.device)
            self.workspace.last_sampled_tokens.index_copy_(0, s_idx, s_val)
            for s in sampled_slots_batch:
                self._slot_gpu_last_sampled[s] = True
            stream_synced = False

        if not self.dry_run and self.device.type == "cuda" and not stream_synced:
            torch.cuda.current_stream(self.device).synchronize()

        return finalized

    def _execute_spec_draft(
        self,
        step: StepBatch,
        *,
        collect_results: bool = True,
        async_d2h: bool = False,
    ) -> list[MemberResult] | PendingStepHandle:
        assert self.workspace is not None
        assert self.meta_builder is not None
        assert self.cfg is not None

        if not (self.enable_draft and self.cfg.num_draft_layers > 0):
            return self._fault_all_members(step, FAULT_UNSUPPORTED_OP)

        results: list[MemberResult | None] = [None] * len(step.members)
        valid_entries: list[tuple[int, StepMember, SlotState, int]] = []
        max_k = int(self.cfg.max_spec_tokens)
        max_host_k = int(self.cfg.max_verify_spec_tokens)

        for orig_idx, m in enumerate(step.members):
            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_INVALID_SLOT
                )
                continue
            if st.finished:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, finish=st.finish_reason
                )
                continue
            if m.input_source == InputSource.USE_DRAFT_BUFFER:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_INPUT_SOURCE
                )
                continue
            req_k = int(m.spec_width)
            if req_k <= 0 or req_k > max_k:
                logger.warning(
                    "SpecDraft rejected out-of-range spec_width=%d (max_spec_tokens=%d) for slot=%d",
                    req_k,
                    max_k,
                    m.slot,
                )
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_SPEC_WIDTH
                )
                continue
            if req_k + 1 > self.max_batch_tokens:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_CAPACITY_EXCEEDED
                )
                continue
            anchor = st.last_sampled_token
            if anchor is None and m.tokens_len > 0:
                anchor = step.tokens[m.tokens_offset + m.tokens_len - 1]
            if anchor is None and 0 <= m.slot < self.max_seqs and self._slot_gpu_last_sampled[m.slot]:
                anchor = 0
            if anchor is None:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_MISSING_INPUT
                )
                continue
            valid_entries.append((orig_idx, m, st, anchor))

        if not valid_entries:
            return self._finalize_step_results(results, collect_results)

        if self.dry_run or self.model is None or self.model.draft is None:
            vocab = self.cfg.vocab_size
            for orig_idx, m, st, anchor in valid_entries:
                w = int(m.spec_width)
                banned = set(st.banned_tokens)
                banned.update(st.dynamic_banned_tokens())
                drafted: list[int] = []
                cand = (anchor + 1) % vocab
                for _ in range(w):
                    if banned and len(banned) < vocab:
                        while cand in banned:
                            cand = (cand + 1) % vocab
                    drafted.append(cand)
                    cand = (cand + 1) % vocab
                st.draft_tokens[:] = drafted
                self.workspace.draft_tokens[m.slot, :w] = torch.tensor(
                    drafted, dtype=torch.int32, device=self.device
                )
                self._slot_gpu_draft_valid[m.slot] = True
                if collect_results:
                    results[orig_idx] = MemberResult(
                        slot=m.slot, committed_pos=m.position, tokens=list(drafted)
                    )
            return self._finalize_step_results(results, collect_results)

        if self.mtp_executor is None:
            self._init_spec_executors()
        assert self.mtp_executor is not None

        prep = self._prepared_draft
        if prep is not None and not prep.matches(valid_entries):
            prep = None
        member_slots = prep.slots if prep else []
        member_positions: list[int] = []
        anchor_tokens: list[int] = []
        spec_widths = prep.widths if prep else []
        temperatures = prep.temperatures if prep else []
        draft_temperatures = prep.draft_temperatures if prep else []
        slot_states = prep.states if prep else []
        draft_input_flags: list[int] = []
        for _orig_idx, m, st, anchor in valid_entries:
            if prep is None:
                member_slots.append(m.slot)
                spec_widths.append(int(m.spec_width))
                temp = float(st.sampling.temperature)
                temperatures.append(temp)
                draft_temperatures.append(0.0 if st.draft_greedy else temp)
                slot_states.append(st)
            member_positions.append(m.position)
            anchor_tokens.append(anchor)
            if (
                m.input_source == InputSource.USE_LAST_SAMPLED
                and 0 <= m.slot < self.max_seqs
                and self._slot_gpu_last_sampled[m.slot]
            ):
                draft_input_flags.append(INPUT_SRC_LAST_SAMPLED)
            else:
                draft_input_flags.append(INPUT_SRC_TOKENS)

        exec_spec_widths = spec_widths
        req_max_w = max(spec_widths)
        trace = current_step_trace.get()
        if trace is not None:
            trace.metrics.update(actual_B=len(member_slots), draft_K=req_max_w)
            trace.metrics["draft_prep_reused"] = prep is not None
        draft_cg_eligible = (
            self.enable_cuda_graph
            and not self.dry_run
            and self.device.type == "cuda"
            and has_native_filtered_sampling()
            and max((len(st.banned_tokens) for st in slot_states), default=0) <= _UNIFIED_BANNED_CAP
        )
        exec_slot_states = _unify_draft_slot_states(
            slot_states,
            unified=draft_cg_eligible,
            shared_host=getattr(
                self.mtp_executor, "followerless_shared_grammar", False
            ),
        )
        cap_w = None
        if draft_cg_eligible and prep is not None and prep.captured_width is not None:
            bucket_rows_d = prep.bucket
            cap_w = prep.captured_width
        elif draft_cg_eligible:
            # Unify banned_cap=BANNED_CAPS[-1] and promote smaller near-EOS spec_widths
            # onto a precaptured width >= max(spec_widths), slicing [:orig_w] cleanly below.
            bucket_rows_d = self.cuda_graph_runner.select_bucket(
                ExecMode.SPEC_DRAFT, len(member_slots)
            )
            if bucket_rows_d is not None:
                any_draft_stoch = any(
                    ops.effective_temperature(t, dt) > 0.0
                    for t, dt in zip(temperatures, draft_temperatures, strict=True)
                )
                trim_lm_avail = bool(getattr(self.mtp_executor, "_has_draft_lm_head", True))
                cap_w = self.cuda_graph_runner.find_captured_draft_width(
                    bucket_rows_d,
                    any_draft_stoch,
                    req_max_w,
                    max_k,
                    banned_cap=_UNIFIED_BANNED_CAP,
                    trim_lm=trim_lm_avail,
                )
        if cap_w is not None and cap_w > req_max_w:
            exec_spec_widths = [cap_w] * len(spec_widths)

        # Followers commit the accepted prefix even when they omit wire results.
        want_enqueue_d2h = bool(
            async_d2h
            and self.device.type == "cuda"
            and self.enable_cuda_graph
            and not self.dry_run
        )
        require_gpu_verify_cg = bool(getattr(self, "_draft_require_gpu_verify_cg", False))
        if require_gpu_verify_cg:
            if not draft_cg_eligible:
                raise _DraftRequiresVerifySyncError("Draft is not graph eligible")
            any_draft_stoch_d = any(
                ops.effective_temperature(t, dt) > 0.0
                for t, dt in zip(temperatures, draft_temperatures, strict=True)
            )
            active_steps_d = max(
                1, min(max(exec_spec_widths, default=ops.DRAFT_BLOCK_SIZE - 1), ops.DRAFT_BLOCK_SIZE)
            )
            trim_lm_d = (
                active_steps_d < ops.DRAFT_BLOCK_SIZE
                and ops.DRAFT_BLOCK_SIZE > 1
                and bool(getattr(self.mtp_executor, "_has_draft_lm_head", True))
            )
            max_banned_d = max((len(st.banned_tokens) for st in exec_slot_states), default=0)
            variant_d: tuple[Any, ...] = (
                (any_draft_stoch_d, active_steps_d, trim_lm_d, banned_capacity(max_banned_d))
                if max_banned_d > 0
                else (any_draft_stoch_d, active_steps_d, trim_lm_d)
            )
            draft_buf = self.cuda_graph_runner._static_buffers.get(
                (ExecMode.SPEC_DRAFT, bucket_rows_d, variant_d)
            )
            if not (
                draft_buf is not None
                and draft_buf._use_gpu_gather
                and want_enqueue_d2h
                and bucket_rows_d is not None
                and self.cuda_graph_runner.has_graph(
                    ExecMode.SPEC_DRAFT, bucket_rows_d, variant_d
                )
                and not self.cuda_graph_runner.is_failed(
                    ExecMode.SPEC_DRAFT, bucket_rows_d, variant_d
                )
            ):
                raise _DraftRequiresVerifySyncError(
                    "SPEC_DRAFT is not CUDA-Graph eligible while paired SPEC_VERIFY "
                    "is un-finalized"
                )
            if not self.cuda_graph_runner.ensure_graph_ready(
                ExecMode.SPEC_DRAFT,
                bucket_rows_d,
                variant_d,
                protected_keys=self.cuda_graph_runner.active_paired_keys(
                    ExecMode.SPEC_DRAFT
                ),
            ):
                raise _DraftRequiresVerifySyncError(
                    "SPEC_DRAFT graph reload OOM while paired SPEC_VERIFY "
                    "is un-finalized"
                )
        replays_before_draft = self.cuda_graph_runner.replay_count
        runner = self.mtp_executor.cuda_graph_runner
        missing_graph = (
            runner is not None and not runner._precapturing and cap_w is None
            and any(has_fused_constraints(st) for st in slot_states)
        )
        if missing_graph:
            self.mtp_executor.set_cuda_graph_runner(None)
        if require_gpu_verify_cg:
            self.cuda_graph_runner._pending_dependent_draft = (
                self.workspace,
                len(member_slots),
                ops.DRAFT_BLOCK_SIZE,
            )
            self.workspace._mtp_dependent_pos = True
        try:
            mtp_out = self.mtp_executor.execute(
                member_slots=member_slots,
                member_positions=member_positions,
                anchor_tokens=anchor_tokens,
                spec_widths=exec_spec_widths,
                temperatures=temperatures,
                draft_temperatures=draft_temperatures,
                page_tables={},
                vllm_config=self._vllm_config,
                slot_states=exec_slot_states,
                input_source_flags=draft_input_flags,
                enqueue_async_d2h=want_enqueue_d2h,
                use_workspace_constraint_state=bool(
                    require_gpu_verify_cg
                    and any(st.is_constraint_active() for st in exec_slot_states)
                ),
                require_gpu_verify_cg=require_gpu_verify_cg,
                protected_keys=self.cuda_graph_runner.active_paired_keys(
                    ExecMode.SPEC_DRAFT
                ),
            )
        finally:
            if require_gpu_verify_cg:
                self.cuda_graph_runner._pending_dependent_draft = None
                self.workspace._mtp_dependent_pos = False
            if missing_graph:
                self.mtp_executor.set_cuda_graph_runner(runner)
        if draft_cg_eligible and self.cuda_graph_runner.replay_count == replays_before_draft:
            self.cuda_graph_runner.record_eager_fallback(
                ExecMode.SPEC_DRAFT, len(member_slots), "mtp_eager_fallback"
            )

        if (
            self._mask_ring is not None
            and getattr(self.mtp_executor, "so_mask", None) is not None
        ):
            self._mask_ring.bind_draft(self.last_ticket, member_slots, spec_widths)

        if want_enqueue_d2h and mtp_out.d2h_pin is not None:
            for _orig_idx, m, _st, _ in valid_entries:
                self._slot_gpu_draft_valid[m.slot] = True
                self._slot_clean[m.slot] = False
            if len(valid_entries) == len(step.members):
                self._last_async_draft_count = len(valid_entries)
            pin_draft = mtp_out.d2h_pin
            ev_draft = mtp_out.d2h_event

            def _finalize_draft_cg() -> list[MemberResult]:
                draft_cpu = pin_draft.tolist()
                overlapped = self._overlapped_draft_slots
                invalid = self._verify_invalidated_draft_slots
                for idx, (orig_idx, m, st, _) in enumerate(valid_entries):
                    slot = m.slot
                    was_overlapped = slot in overlapped
                    if was_overlapped:
                        overlapped.remove(slot)
                    if slot in invalid or st.finished:
                        invalid.discard(slot)
                        st.draft_tokens.clear()
                        self._slot_gpu_draft_valid[m.slot] = False
                        if self.mtp_executor is not None:
                            self.mtp_executor.clear_slot(m.slot)
                        if collect_results:
                            results[orig_idx] = _SkippedMemberResult(
                                slot=m.slot,
                                committed_pos=st.position,
                            )
                        continue
                    orig_w = spec_widths[idx]
                    drafted = draft_cpu[idx]
                    del drafted[orig_w:]
                    st.draft_tokens[:] = drafted
                    committed_pos = (
                        st.position
                        if (was_overlapped or bool(m.flags & MEMBER_FLAG_DEPENDENT_POS))
                        else m.position
                    )
                    if collect_results:
                        results[orig_idx] = MemberResult(
                            slot, committed_pos, tokens=drafted
                        )
                return self._finalize_step_results(results, collect_results)

            return PendingStepHandle(
                step=step,
                active_slots=frozenset(member_slots),
                d2h_event=ev_draft,
                finalize=_finalize_draft_cg,
            )

        draft_list = mtp_out.draft_tokens_per_req
        for idx, (orig_idx, m, st, _) in enumerate(valid_entries):
            orig_w = spec_widths[idx]
            drafted = draft_list[idx][:orig_w]
            st.draft_tokens[:] = drafted
            self._slot_gpu_draft_valid[m.slot] = True
            self._slot_clean[m.slot] = False
            if collect_results:
                results[orig_idx] = MemberResult(
                    slot=m.slot,
                    committed_pos=m.position,
                    tokens=list(drafted),
                )

        return self._finalize_step_results(results, collect_results)

    def _execute_spec_verify(
        self,
        step: StepBatch,
        *,
        collect_results: bool = True,
        async_d2h: bool = False,
    ) -> list[MemberResult] | PendingStepHandle:
        assert self.workspace is not None
        assert self.meta_builder is not None
        assert self.cfg is not None

        if not (self.enable_draft and self.cfg.num_draft_layers > 0):
            return self._fault_all_members(step, FAULT_UNSUPPORTED_OP)

        engram_ref = step.engram
        engram_staging = (
            self._aux_buffers[engram_ref.buf_id][1] if engram_ref else None
        )

        results: list[MemberResult | None] = [None] * len(step.members)
        valid_entries: list[
            tuple[int, StepMember, SlotState, list[int], tuple[int, int, int, int]]
        ] = []

        max_k = int(self.cfg.max_spec_tokens)
        max_host_k = int(self.cfg.max_verify_spec_tokens)
        verify_row_limit = min(int(self.max_batch_tokens), int(self.workspace.max_verify_rows))
        member_slots: list[int] = []
        member_positions: list[int] = []
        member_tokens: list[list[int]] = []
        ordered_spans: list[tuple[int, int, int, int]] = []
        acq_cursor = 0
        all_cursor = 0
        valid_cursor = 0

        run_model = not self.dry_run and self.model is not None
        cached_nf = getattr(self, "_cached_native_filt", None)
        if cached_nf is None:
            cached_nf = has_native_filtered_sampling()
            self._cached_native_filt = cached_nf
        native_filt_v = run_model and self.device.type == "cuda" and cached_nf
        validated = getattr(self, "_validated_verify", False)
        temperatures: list[float] = []
        draft_temperatures: list[float] = []
        slot_states: list[SlotState] = []
        want_lp_flags: list[bool] = []
        verify_input_flags: list[int] = []
        stoch_draft_slots: list[int] = []
        max_banned_v = max_qlen_v = 0
        any_lp_v = any_non_lp_custom_v = any_stoch_v = any_real_filt_v = False
        any_penalty = False
        uniform_bans = True
        vocab_v = self.cfg.vocab_size

        for orig_idx, m in enumerate(step.members):
            orig_engram_len = _member_engram_token_len(m)
            all_start = all_cursor
            all_cursor += orig_engram_len

            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_INVALID_SLOT
                )
                continue

            acq_start = acq_cursor
            acq_cursor += orig_engram_len

            if st.finished:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, finish=st.finish_reason
                )
                continue
            if m.input_source == InputSource.USE_LAST_SAMPLED:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_INPUT_SOURCE
                )
                continue
            if m.input_source == InputSource.USE_DRAFT_BUFFER:
                req_k = int(m.spec_width)
                if req_k <= 0 or req_k > max_k:
                    logger.warning(
                        "SpecVerify rejected out-of-range spec_width=%d (max_spec_tokens=%d) for slot=%d",
                        req_k,
                        max_k,
                        m.slot,
                    )
                    results[orig_idx] = MemberResult(
                        slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_SPEC_WIDTH
                    )
                    continue
            toks = self._resolve_member_tokens(m, st, step.tokens)
            if not toks:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_MISSING_INPUT
                )
                continue
            eff_k = len(toks) - 1
            eff_max_k = (
                max_k
                if m.input_source == InputSource.USE_DRAFT_BUFFER
                else max_host_k
            )
            if eff_k <= 0 or eff_k > eff_max_k or (m.spec_width > 0 and eff_k != int(m.spec_width)):
                logger.warning(
                    "SpecVerify rejected invalid token block len=%d (spec_width=%d, max_k=%d) for slot=%d",
                    len(toks),
                    m.spec_width,
                    eff_max_k,
                    m.slot,
                )
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_SPEC_WIDTH
                )
                continue
            if valid_cursor + len(toks) > verify_row_limit:
                logger.warning(
                    "SpecVerify capacity overflow: rows=%d + %d > limit=%d (slot=%d)",
                    valid_cursor,
                    len(toks),
                    verify_row_limit,
                    m.slot,
                )
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_CAPACITY_EXCEEDED
                )
                continue
            if (
                not (
                    validated and m.position == st.position
                    and m.position + len(toks)
                    <= st._fast_rw_pages * self.cfg.page_tokens
                )
                and not self._has_required_kv_pages(st, m.position, len(toks))
            ):
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_PAGES
                )
                continue
            v_start = valid_cursor
            valid_cursor += len(toks)
            span = (acq_start, all_start, v_start, len(toks))
            valid_entries.append((orig_idx, m, st, toks, span))
            member_slots.append(m.slot)
            member_positions.append(m.position)
            member_tokens.append(toks)
            ordered_spans.append(span)
            if not run_model:
                continue
            sp = st.sampling
            temp = float(sp.temperature)
            dt = (
                0.0 if st.draft_greedy or m.input_source == InputSource.TOKENS else temp
            )
            temperatures.append(temp)
            draft_temperatures.append(dt)
            if ops.effective_temperature(temp, dt) > 0.0:
                stoch_draft_slots.append(m.slot)
            slot_states.append(st)
            want_lp_flags.append(bool(m.flags & MEMBER_FLAG_SCORES))
            any_lp_v = any_lp_v or want_lp_flags[-1] or st.logprobs is not None
            max_qlen_v = max(max_qlen_v, len(toks))
            max_banned_v = max(max_banned_v, len(st.banned_tokens))
            any_stoch_v = any_stoch_v or temp > 0.0
            any_real_filt_v = any_real_filt_v or (
                st.grammar_matcher is not None
                or st.constraint is not None
                or getattr(st, "control_gate_spec", None) is not None
                or 0 < sp.top_k < vocab_v
                or 0.0 < sp.top_p < 1.0
                or 0.0 < st.min_p < 1.0
            )
            if not any_stoch_v and not any_real_filt_v and uniform_bans:
                first = slot_states[0].banned_tokens
                uniform_bans = st.banned_tokens is first or st.banned_tokens == first
            any_penalty = any_penalty or (
                sp.repetition_penalty != 1.0 or sp.presence_penalty != 0.0
                or sp.frequency_penalty != 0.0
            )
            if not any_non_lp_custom_v:
                if (
                    native_filt_v
                    and max_banned_v == 0
                    and st.grammar_matcher is None
                    and st.constraint is None
                    and getattr(st, "control_gate_spec", None) is None
                    and (not st.in_thinking or st.thinking_budget is None)
                    and not any_penalty
                ):
                    pass
                else:
                    any_non_lp_custom_v = (
                        max_banned_v > _UNIFIED_BANNED_CAP
                        or needs_python_custom_sampling(
                            st, lookahead_tokens=len(toks), native_filtered=native_filt_v,
                            native_banned=native_filt_v, member_tokens=toks,
                        )
                    )
            gpu_draft = (
                m.input_source == InputSource.USE_DRAFT_BUFFER
                and 0 <= m.slot < self.max_seqs
                and self._slot_gpu_last_sampled[m.slot]
                and self._slot_gpu_draft_valid[m.slot]
            )
            verify_input_flags.append(
                INPUT_SRC_DRAFT_BUFFER if gpu_draft else INPUT_SRC_TOKENS
            )

        if not valid_entries:
            return self._finalize_step_results(results, collect_results)
        engram_row_indices = (
            _build_engram_row_indices(
                engram_ref,
                ordered_spans=ordered_spans,
                total_acquired_tokens=acq_cursor,
                total_all_tokens=all_cursor,
                total_valid_tokens=valid_cursor,
            )
            if engram_ref is not None
            else None
        )
        use_ws_page_tables = (
            not self.dry_run
            and self.device.type == "cuda"
            and hasattr(self.workspace, "slot_page_table_mla")
        )
        page_tables_arg: dict[tuple[int, int], list[int]] | None = (
            None if use_ws_page_tables else self._collect_page_tables(member_slots)
        )

        if not self.dry_run and self.model is not None:
            if self.verify_executor is None:
                self._init_spec_executors()
            assert self.verify_executor is not None
            q_logits_by_slot: dict[int, torch.Tensor] | None = None
            q_logits_slab: torch.Tensor | None = None
            mtp_ex = self.mtp_executor
            if mtp_ex is not None and (mtp_ex._slot_has_q_logits or mtp_ex._slot_q_logits):
                slab = getattr(self.workspace, "_draft_q_logits_slab", None)
                if slab is not None and (
                    not stoch_draft_slots
                    or mtp_ex._slot_has_q_logits.issuperset(stoch_draft_slots)
                ):
                    q_logits_slab = slab
                else:
                    ql_map: dict[int, torch.Tensor] = {}
                    for s in member_slots:
                        ql = mtp_ex.get_slot_q_logits(s)
                        if ql is not None:
                            ql_map[s] = ql
                    if ql_map:
                        q_logits_by_slot = ql_map

            exec_temperatures = temperatures
            exec_draft_temperatures = draft_temperatures
            exec_slot_states: list[Any] = slot_states
            exec_engram_ref = engram_ref
            exec_engram_staging = engram_staging
            exec_engram_row_indices = engram_row_indices
            record272_async_spec: tuple[int, Any, Any] | None = None

            engram_ctrl_v = getattr(self.model, "engram", None)
            if step.lookup is not None and not getattr(
                engram_ctrl_v, "has_record272_lookup", False
            ):
                raise RuntimeError("Verify requires an attached Record272 lookup")
            if (
                exec_engram_ref is None
                and engram_ctrl_v is not None
                and getattr(engram_ctrl_v, "has_record272_lookup", False)
                and step.lookup is not None
            ):
                depth, lookback, first = step.lookup
                if len(valid_entries) != len(step.members):
                    indices = [x[0] for x in valid_entries]
                    lookback, first = lookback[indices], first[indices]
                if len(valid_entries) == 1 and lookback.ndim == 2 and lookback.shape[0] == 1:
                    record272_async_spec = (depth, lookback[0], first)
                else:
                    record272_async_spec = (depth, lookback.reshape(-1), first)

            any_custom_v = any_non_lp_custom_v or any_lp_v or any_penalty
            verify_cg_eligible = (
                self.enable_cuda_graph
                and native_filt_v
                and not any_custom_v
            )
            if verify_cg_eligible:
                if (
                    self._unified_engram_graphs
                    and exec_engram_ref is None
                    and record272_async_spec is None
                    and engram_ctrl_v is not None
                    and getattr(engram_ctrl_v, "enabled", False)
                ):
                    exec_engram_ref, exec_engram_staging = self._get_zero_engram_inputs()
                    exec_engram_row_indices = None

                any_banned_v = max_banned_v > 0
                if any_banned_v:
                    strict_no_rt_verify = (
                        not getattr(self.cuda_graph_runner, "_precapturing", False)
                        and self.cuda_graph_runner.strict_no_runtime_cg_enabled()
                    )
                    has_precaptured_gbmask = (
                        self.cuda_graph_runner.has_verify_gbmask()
                        if strict_no_rt_verify
                        else True
                    )
                    greedy_banned_bm_ok = bool(
                        (not any_stoch_v)
                        and (not any_real_filt_v)
                        and has_precaptured_gbmask
                        and getattr(self.verify_executor, "_argmax_supports_banned_bitmask", False)
                        and uniform_bans
                    )
                else:
                    greedy_banned_bm_ok = False
                masked_greedy_v = (
                    not any_stoch_v and (any_real_filt_v or any_banned_v)
                    and self.verify_executor._can_use_fused_greedy_argmax()
                    and supports_masked_head(self.model)
                    and can_fuse_masked_greedy(
                        slot_states, verify=True, tp_size=self.tp_size
                    )
                )
                if not masked_greedy_v and (
                    any_stoch_v or any_real_filt_v or (any_banned_v and not greedy_banned_bm_ok)
                ):
                    # Ensure direct q_logits_slab is always bound so `has_q_logits=True`
                    # matches precapture (sample_filtered.cu ignores q_logits when t_draft <= 0).
                    if (
                        q_logits_slab is None
                        and q_logits_by_slot is None
                        and mtp_ex is not None
                        and getattr(self.model, "draft", None) is not None
                    ):
                        w2 = self.model.draft.markov_w2_weight_shard(self.rank, self.tp_size)
                        q_logits_slab = mtp_ex._ensure_q_logits_slab(int(w2.shape[0]))

                    # Unify pure-greedy + banned/filtered onto the same precaptured stochastic
                    # graph using top_k=1 per greedy row (exact is_greedy=true in sample_filtered.cu).
                    if not any_stoch_v:
                        exec_temperatures = [1.0] * len(temperatures)
                        exec_draft_temperatures = [0.0] * len(draft_temperatures)
                        exec_slot_states = [
                            _UnifiedSlotStateProxy(
                                st,
                                sampling=_greedy_topk1_sampling(st.sampling),
                            )
                            for st in slot_states
                        ]
                    elif not any_real_filt_v:
                        exec_slot_states = list(slot_states)
                        exec_slot_states[0] = _UnifiedSlotStateProxy(
                            slot_states[0], min_p=_UNIFIED_FILTER_MIN_P
                        )

            require_gpu_draft_cg = bool(getattr(self, "_verify_require_gpu_draft_cg", False))
            only_lp_trunk_logits_cg = False
            if (
                require_gpu_draft_cg
                and not verify_cg_eligible
                and (any_lp_v or any_penalty)
                and not any_non_lp_custom_v
                and self.enable_cuda_graph
                and native_filt_v
                and len(member_slots) <= 128
                and not any(
                    st.is_constraint_active()
                    or st.grammar_matcher is not None
                    or st.constraint is not None
                    or st.control_gate_spec is not None
                    or st.in_thinking
                    for st in slot_states
                )
                and bool(getattr(self.verify_executor, "_native_topk_lp_avail", False))
                and (
                    self.tp_size == 1
                    or int(getattr(self.verify_executor, "hx_handle", -1)) >= 0
                )
            ):
                lp_ks = {
                    max(0, int(st.logprobs or 0))
                    for b, st in enumerate(slot_states)
                    if want_lp_flags[b] or st.logprobs is not None
                }
                bucket_tl = self.cuda_graph_runner.select_bucket(
                    ExecMode.SPEC_VERIFY, len(member_slots)
                )
                if (
                    max(lp_ks, default=0) <= min(128, int(self.cfg.vocab_size))
                    and bucket_tl is not None
                    and bucket_tl <= 128
                    and self.cuda_graph_runner.has_verify_trunk_logits_bucket(bucket_tl)
                ):
                    max_seq_tl = max(
                        (
                            member_positions[b] + len(member_tokens[b])
                            for b in range(len(member_slots))
                        ),
                        default=1,
                    )
                    max_qlen_tl = max((len(t) for t in member_tokens), default=2)
                    ctx_reg_tl = context_regime_for_max_seq(self.cfg, max_seq_tl)
                    vw_tl = max(2, min(max_qlen_tl, ops.MAX_VERIFY_WIDTH))
                    trunk_static_engram = bool(
                        getattr(self.verify_executor, "_trunk_supports_static_engram", False)
                    )
                    engram_on = bool(
                        engram_ctrl_v is not None
                        and getattr(engram_ctrl_v, "enabled", False)
                        and trunk_static_engram
                    )
                    has_rec272_g = self.cuda_graph_runner.has_verify_rec272()
                    zero_rec272_tl = bool(
                        engram_on
                        and record272_async_spec is None
                        and (
                            exec_engram_ref is None
                            or getattr(exec_engram_ref, "num_tokens", 1) == 0
                        )
                        and has_rec272_g
                        and getattr(engram_ctrl_v, "has_record272_lookup", False)
                    )
                    use_rec272_tl = bool(
                        engram_on
                        and (
                            (
                                record272_async_spec is not None
                                and getattr(engram_ctrl_v, "has_record272_lookup", False)
                            )
                            or zero_rec272_tl
                        )
                    )
                    want_zero_engram_tl = bool(
                        self._unified_engram_graphs
                        and exec_engram_ref is None
                        and record272_async_spec is None
                        and engram_on
                        and not use_rec272_tl
                    )
                    engram_act_tl = bool(
                        engram_on
                        and (
                            use_rec272_tl
                            or want_zero_engram_tl
                            or (
                                exec_engram_ref is not None
                                and exec_engram_staging is not None
                            )
                        )
                    )
                    found_tl = False
                    for cand_reg in range(ctx_reg_tl, 3):
                        for cand_vw in range(vw_tl, ops.MAX_VERIFY_WIDTH + 1):
                            cand_var: tuple[Any, ...] = (
                                (cand_reg, engram_act_tl, cand_vw, "trunk_logits", "rec272")
                                if use_rec272_tl
                                else (cand_reg, engram_act_tl, cand_vw, "trunk_logits")
                            )
                            if self.cuda_graph_runner.has_graph(
                                ExecMode.SPEC_VERIFY, bucket_tl, cand_var
                            ) and not self.cuda_graph_runner.is_failed(
                                ExecMode.SPEC_VERIFY, bucket_tl, cand_var
                            ):
                                found_tl = True
                                break
                        if found_tl:
                            break
                    if found_tl:
                        if want_zero_engram_tl:
                            exec_engram_ref, exec_engram_staging = (
                                self._get_zero_engram_inputs()
                            )
                            exec_engram_row_indices = None
                        only_lp_trunk_logits_cg = True

            if require_gpu_draft_cg and not verify_cg_eligible and not only_lp_trunk_logits_cg:
                raise _VerifyRequiresDraftSyncError(
                    "draft_sync_verify_elig",
                    "Verify requires a graph while its paired Draft is pending",
                )
            want_verify_async_d2h = bool(
                async_d2h and (verify_cg_eligible or only_lp_trunk_logits_cg)
            )
            if require_gpu_draft_cg and not (
                want_verify_async_d2h or only_lp_trunk_logits_cg
            ):
                raise _VerifyRequiresDraftSyncError(
                    "draft_sync_verify_elig", "Verify requires deferred retirement"
                )
            ver_out = self.verify_executor.execute(
                member_slots=member_slots,
                member_positions=member_positions,
                member_tokens=member_tokens,
                temperatures=exec_temperatures,
                draft_temperatures=exec_draft_temperatures,
                page_tables=page_tables_arg,
                engram_ref=exec_engram_ref,
                engram_staging=exec_engram_staging,
                engram_row_indices=exec_engram_row_indices,
                record272_async_spec=record272_async_spec,
                vllm_config=self._vllm_config,
                q_logits_by_slot=q_logits_by_slot,
                q_logits_slab=q_logits_slab,
                input_source_flags=verify_input_flags,
                slot_states=exec_slot_states,
                want_logprobs_by_req=want_lp_flags,
                collect_results=collect_results,
                async_d2h=want_verify_async_d2h,
                require_gpu_draft_cg=require_gpu_draft_cg,
                allow_trunk_logits_with_gpu_draft=only_lp_trunk_logits_cg,
                track_graph_fallback=verify_cg_eligible,
                confidence_slots=getattr(mtp_ex, "confidence_slots", None),
                update_engram_lookback=False,
                target_verify_width=getattr(step, "verify_width", None),
                closed_loop_only=True,
            )

            # A direct Plan or inactive trigger can bypass the Draft's host lease.
            # Resolve it before a successor installs a new publication.
            mask_ring = getattr(self, "_mask_ring", None)
            if mask_ring is not None:
                mask_ring.discard_verified_draft(slot_states)
            gpu_last_updated = bool(getattr(ver_out, "gpu_last_sampled_updated", False))
            lookup_job = (
                getattr(engram_ctrl_v, "pending_record272_job", 0)
                if record272_async_spec is not None else 0
            )

            def _complete_verify(
                accepted_list: list[int],
                next_tok_list: list[int] | None,
                committed_list: list[int] | None,
                emitted_list: list[list[int]] | None,
                update_engram_lb: bool,
            ) -> list[MemberResult]:
                # Native errors also signal the GPU ready flags to unblock replay.
                if lookup_job:
                    engram_ctrl_v.wait_async_record272_step(lookup_job)
                try:
                    if ver_out.mask_publication is not None:
                        ver_out.mask_publication.result()
                finally:
                    if mask_ring is not None:
                        mask_ring.acknowledge_retired_nonblocking()
                ver_last_slots: list[int] = []
                ver_last_toks: list[int] = []
                trunc_c2_acc: list[int] = []
                trunc_c2_spans: list[tuple[int, int, int]] = []
                trunc_c2_req_indices: list[int] = []
                trunc_c2_slots: list[int] = []
                swa_limits: list[tuple[int, int, int]] = []
                trigger_flags = (
                    ver_out.trigger_fired.tolist()
                    if ver_out.trigger_fired is not None else None
                )
                row_cursor_v = 0
                overlapped_draft = getattr(self, "_overlapped_draft_slots", ())
                invalidated_draft = getattr(self, "_verify_invalidated_draft_slots", ())
                ws = self.workspace
                ring_slack = (
                    ws.swa_ring_cap - self.cfg.sliding_window
                    if hasattr(ws, "swa_ring_cap") else max_k
                )
                batch_lb = (
                    update_engram_lb and self.device.type == "cuda"
                    and getattr(ws, "lookback_depth", 0) == 3
                    and hasattr(ws, "_engram_lookback_pending_d2h")
                    and not ws._engram_lookback_pending_d2h
                )
                dirty_lb: list[int] = []
                for idx, (orig_idx, m, st, toks, _engram_span) in enumerate(valid_entries):
                    row_begin_v = row_cursor_v
                    qlen_v = len(toks)
                    row_cursor_v += qlen_v
                    raw_accepted = accepted_list[idx]
                    eff_k = qlen_v - 1
                    if (
                        verify_input_flags[idx] == INPUT_SRC_DRAFT_BUFFER
                        and st.last_sampled_token is not None
                        and len(st.draft_tokens) >= eff_k
                    ):
                        drafts = st.draft_tokens
                        if len(drafts) > eff_k:
                            drafts = drafts[:eff_k]
                        real_toks = [st.last_sampled_token, *drafts]
                    elif (
                        require_gpu_draft_cg
                        and verify_input_flags[idx] == INPUT_SRC_DRAFT_BUFFER
                    ):
                        raise RuntimeError("Verify retired without its Draft tokens")
                    else:
                        real_toks = toks
                    if emitted_list is not None and committed_list is not None:
                        raw_committed = committed_list[idx]
                        raw_emitted = emitted_list[idx]
                    else:
                        assert next_tok_list is not None
                        y_a = next_tok_list[idx]
                        raw_committed = m.position + 1 + raw_accepted
                        raw_emitted = real_toks[1 : 1 + raw_accepted]
                        raw_emitted.append(y_a)

                    kernel_fired = trigger_flags is not None and trigger_flags[idx]
                    was_thinking = st.in_thinking
                    emitted, finish, fired = _commit_verify_prefix(
                        st, raw_emitted, kernel_fired, masked=verify_cg_eligible
                    )

                    if not fired and finish is None and len(emitted) < len(raw_emitted):
                        row = next(i for i, tok in enumerate(raw_emitted) if tok < 0)
                        results[orig_idx] = _empty_support(m, row)
                        swa_limits.append((m.slot, m.position, m.position + qlen_v))
                        if m.slot in self._overlapped_draft_slots:
                            self._verify_invalidated_draft_slots.add(m.slot)
                        if m.slot in self._overlapped_fused_slots:
                            self._fused_invalidated_slots.add(m.slot)
                        self._slot_gpu_draft_valid[m.slot] = False
                        self._slot_gpu_last_sampled[m.slot] = False
                        if mtp_ex is not None:
                            mtp_ex.clear_slot(m.slot)
                        continue
                    truncated_emit = len(emitted) < len(raw_emitted)
                    # Reasoning alone can change Draft controls without a GPU
                    # guard. Keep the sampled prefix and invalidate its successor.
                    if (
                        finish is not None or truncated_emit or fired
                        or was_thinking != st.in_thinking
                    ):
                        if m.slot in self._overlapped_draft_slots:
                            self._verify_invalidated_draft_slots.add(m.slot)
                        if m.slot in self._overlapped_fused_slots:
                            self._fused_invalidated_slots.add(m.slot)
                    if fired or (kernel_fired and not truncated_emit):
                        st.draft_ticket = 0
                        st.draft_width = 0
                    if truncated_emit:
                        accepted = (
                            len(emitted) - 1
                            if fired
                            else min(raw_accepted, len(emitted))
                        )
                        committed = m.position + len(emitted)
                        if emitted:
                            trunc_c2_acc.append(len(emitted) - 1)
                            trunc_c2_spans.append((row_begin_v, qlen_v, m.position))
                            trunc_c2_req_indices.append(idx)
                            trunc_c2_slots.append(m.slot)
                    else:
                        accepted = raw_accepted
                        committed = raw_committed
                    # The device already clips ordinary accepts to the sliding window.
                    written = m.position + qlen_v
                    if truncated_emit or written - committed > ring_slack:
                        swa_limits.append((m.slot, committed, written))

                    if update_engram_lb:
                        lb_count = committed - m.position
                        if lb_count > 0:
                            if batch_lb:
                                window = ws._engram_lookback_host[m.slot]
                                if lb_count == 1:
                                    window[:] = (window[1], window[2], real_toks[0])
                                elif lb_count == 2:
                                    window[:] = (window[2], real_toks[0], real_toks[1])
                                else:
                                    window[:] = real_toks[lb_count - 3 : lb_count]
                                dirty_lb.append(m.slot)
                            else:
                                self._update_engram_lookback(m.slot, real_toks[:lb_count])

                    st.position = committed
                    keep_overlapped_draft = (
                        m.slot in overlapped_draft and m.slot not in invalidated_draft
                    )
                    if not keep_overlapped_draft:
                        st.draft_tokens.clear()
                        self._slot_gpu_draft_valid[m.slot] = False
                        if mtp_ex is not None:
                            mtp_ex.clear_slot(m.slot)
                    self._slot_clean[m.slot] = False
                    if emitted:
                        st.last_sampled_token = emitted[-1]
                        if gpu_last_updated and not truncated_emit:
                            self._slot_gpu_last_sampled[m.slot] = True
                        else:
                            ver_last_slots.append(m.slot)
                            ver_last_toks.append(emitted[-1])

                    if collect_results:
                        out_scores = []
                        if ver_out.logprobs_per_req is not None:
                            raw_lps = ver_out.logprobs_per_req[idx]
                            if raw_lps is not None and emitted:
                                out_scores = raw_lps[: len(emitted)]

                        results[orig_idx] = MemberResult(
                            slot=m.slot,
                            committed_pos=committed,
                            accepted_drafts=accepted,
                            finish=finish,
                            tokens=emitted,
                            scores=out_scores,
                        )

                if dirty_lb:
                    ws._engram_lookback_dirty.update(dirty_lb)
                if swa_limits:
                    self.workspace.clamp_swa_ranges_batch(swa_limits, verify=True)
                if trunc_c2_slots and self.device.type == "cuda":
                    c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
                    c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
                    if (
                        c2_ckpt_lat_map is not None
                        and c2_pend_lat_map is not None
                        and self.cfg is not None
                    ):
                        n_tc = len(trunc_c2_slots)
                        t_acc = torch.empty((n_tc,), dtype=torch.int32, device=self.device)
                        copy_host_mirror(
                            t_acc, torch.tensor(trunc_c2_acc, dtype=torch.int32, device="cpu")
                        )
                        actual_spans_dev = getattr(ver_out, "actual_query_spans_dev", None)
                        if actual_spans_dev is not None:
                            t_req_idx = torch.empty((n_tc,), dtype=torch.long, device=self.device)
                            copy_host_mirror(
                                t_req_idx,
                                torch.tensor(
                                    trunc_c2_req_indices, dtype=torch.long, device="cpu"
                                ),
                            )
                            t_spans = actual_spans_dev.index_select(0, t_req_idx).contiguous()
                        else:
                            t_spans = torch.empty((n_tc, 3), dtype=torch.int32, device=self.device)
                            copy_host_mirror(
                                t_spans,
                                torch.tensor(trunc_c2_spans, dtype=torch.int32, device="cpu"),
                            )
                        t_slots = torch.empty((n_tc,), dtype=torch.int32, device=self.device)
                        copy_host_mirror(
                            t_slots,
                            torch.tensor(trunc_c2_slots, dtype=torch.int32, device="cpu"),
                        )
                        for lid in self.cfg.c2_kv_source_layer_ids:
                            if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map:
                                ops.commit_verify_c2_pending(
                                    accepted_counts=t_acc,
                                    query_spans=t_spans,
                                    req_slot_ids=t_slots,
                                    c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                                    c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                                    c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                                    c2_dst_latent=self.workspace.c2_pending_latent[lid],
                                    c2_dst_gate=self.workspace.c2_pending_gate[lid],
                                    c2_dst_pos=self.workspace.c2_pending_pos[lid],
                                )

                if ver_last_slots:
                    n_vl = len(ver_last_slots)
                    if self.device.type == "cuda":
                        p32_v, p64_v, ev_v = self.meta_builder._acquire_pinned_buffers(n_vl, n_vl)
                        p64_v.numpy()[:n_vl] = ver_last_slots
                        p32_v.numpy()[:n_vl] = ver_last_toks
                        s_idx = p64_v[:n_vl].to(self.device, non_blocking=True)
                        s_val = p32_v[:n_vl].to(self.device, non_blocking=True)
                        if ev_v is not None:
                            ev_v.record(torch.cuda.current_stream(self.device))
                    else:
                        s_idx = torch.tensor(ver_last_slots, dtype=torch.long, device=self.device)
                        s_val = torch.tensor(ver_last_toks, dtype=torch.int32, device=self.device)
                    self.workspace.last_sampled_tokens.index_copy_(0, s_idx, s_val)
                    for s in ver_last_slots:
                        self._slot_gpu_last_sampled[s] = True

                return self._finalize_step_results(results, collect_results)

            def _publish_conf_mass(
                conf_words: tuple[int, int] | None,
                sel_k: list[int] | None,
            ) -> None:
                if not collect_results or conf_words is None:
                    return
                if not isinstance(step, _ExecutionBatch):
                    return
                sel_all: list[int] | None = None
                if sel_k is not None:
                    if len(sel_k) != len(valid_entries):
                        raise ValueError("selected_k count does not match Verify members")
                    if len(valid_entries) == len(step.members):
                        sel_all = sel_k
                    else:
                        sel_all = [0] * len(step.members)
                        for i_v, (orig_i, _m, _st, _t, _sp) in enumerate(valid_entries):
                            sel_all[orig_i] = sel_k[i_v]
                step.confidence = conf_words, sel_all

            if want_verify_async_d2h and ver_out.d2h_pin is not None:
                for _orig_idx, m, _st, _toks, _engram_span in valid_entries:
                    self._slot_gpu_draft_valid[m.slot] = False
                    self._slot_clean[m.slot] = False
                    self._slot_gpu_last_sampled[m.slot] = True
                if len(valid_entries) == len(step.members):
                    self._last_async_verify_count = len(valid_entries)
                    self._last_async_prev_max_rows = max_qlen_v
                    self._last_async_verify_constraint_plan_updated = bool(
                        getattr(ver_out, "gpu_constraint_plan_updated", False)
                    )
                pin_ver = ver_out.d2h_pin
                ev_ver = ver_out.d2h_event
                has_tel = bool(getattr(ver_out, "d2h_pin_has_telemetry", False))
                tel_rc = int(getattr(ver_out, "d2h_req_cap", 0))
                n_valid = len(valid_entries)
                used_adv = bool(getattr(ver_out, "adaptive_verify_used", False))

                def _finalize_verify_cg() -> list[MemberResult]:
                    out_cpu = pin_ver.tolist()
                    if getattr(ver_out, "read_scores", None) is not None:
                        ver_out.logprobs_per_req = ver_out.read_scores(out_cpu[0])
                    if has_tel:
                        acc_l = out_cpu[:n_valid]
                        nxt_l = out_cpu[tel_rc : tel_rc + n_valid]
                        sel_l = (
                            out_cpu[2 * tel_rc : 2 * tel_rc + n_valid]
                            if used_adv
                            else None
                        )
                        c_words = (int(out_cpu[3 * tel_rc]), int(out_cpu[3 * tel_rc + 1]))
                        res_list = _complete_verify(
                            acc_l, nxt_l, None, None, update_engram_lb=True
                        )
                        _publish_conf_mass(c_words, sel_l)
                        return res_list
                    return _complete_verify(
                        out_cpu[0], out_cpu[1], None, None, update_engram_lb=True
                    )

                return PendingStepHandle(
                    step=step,
                    active_slots=frozenset(member_slots),
                    d2h_event=ev_ver,
                    finalize=_finalize_verify_cg,
                    requires_tp_confirm=(
                        ver_out.mask_publication is not None or lookup_job > 0
                    ),
                )

            if only_lp_trunk_logits_cg:
                # Defer CPU completion behind Draft(t) retirement so st.draft_tokens holds
                # the real proposals while GPU-computed logprobs and accepted counts are reused.
                def _finalize_verify_trunk_logits_lp() -> list[MemberResult]:
                    res_lp = _complete_verify(
                        ver_out.accepted_counts,
                        ver_out.next_tokens,
                        None,
                        None,
                        update_engram_lb=True,
                    )
                    _publish_conf_mass(
                        getattr(ver_out, "confidence_mass_words", None),
                        getattr(ver_out, "adaptive_selected_k_cpu", None),
                    )
                    return res_lp

                return PendingStepHandle(
                    step=step,
                    active_slots=frozenset(member_slots),
                    d2h_event=None,
                    finalize=_finalize_verify_trunk_logits_lp,
                    requires_tp_confirm=(
                        ver_out.mask_publication is not None or lookup_job > 0
                    ),
                )

            res_sync = _complete_verify(
                ver_out.accepted_counts,
                None,
                ver_out.committed_positions,
                ver_out.emitted_tokens_per_req,
                update_engram_lb=True,
            )
            _publish_conf_mass(
                getattr(ver_out, "confidence_mass_words", None),
                getattr(ver_out, "adaptive_selected_k_cpu", None),
            )
            return res_sync

        # Dry-run synthetic SpecVerify path for weightless CPU protocol tests.
        member_qlens = [len(t) for t in member_tokens]
        flat_tokens = [tok for seq in member_tokens for tok in seq]
        input_ids = torch.tensor(flat_tokens, dtype=torch.int32, device=self.device)
        positions, step_meta = self.meta_builder.build(
            mode="verify",
            member_slots=member_slots,
            member_positions=member_positions,
            member_query_lens=member_qlens,
            page_tables=page_tables_arg,
        )
        capture_aux = self.enable_draft and self.cfg.num_draft_layers > 0
        logits, _dspark_aux = self._run_model_forward(
            input_ids,
            positions,
            step_meta,
            engram_ref=engram_ref,
            engram_staging=engram_staging,
            engram_row_indices=engram_row_indices,
            member_media_spans=None,
            capture_dspark_aux=capture_aux,
        )

        tok_cursor = 0
        for orig_idx, m, st, toks, _engram_span in valid_entries:
            qlen = len(toks)
            drafts = toks[1:]
            member_logits = logits[tok_cursor : tok_cursor + qlen]
            tok_cursor += qlen

            accepted = 0
            emitted: list[int] = []
            emitted_lps: list[TokenLogprob] = []
            want_lp = collect_results and (
                bool(m.flags & MEMBER_FLAG_SCORES) or st.logprobs is not None
            )
            top_k = int(st.logprobs) if st.logprobs is not None else 0
            finish: FinishReason | None = None

            # Sample against a private preview until every emitted row is valid.
            preview = copy(st)
            preview._constraint_tracker = copy(st._constraint_tracker)
            if st.grammar_matcher is not None:
                preview.grammar_matcher = st.grammar_matcher.fork()
            if st.retain_history and not st.needs_gen_counts:
                preview.retain_history = False
            if st.needs_gen_counts:
                preview.generated_tokens = st.generated_tokens.copy()
                preview.generated_token_counts = st.generated_token_counts.copy()
            for k in range(len(drafts) + 1):
                token, preview.rng_stream = sample_from_logits(
                    member_logits[k], preview, preview.rng_stream
                )
                if token < 0:
                    break
                gate_state = preview.control_gate_state
                active = preview.is_constraint_active()
                preview.generated += 1
                preview.record_generated_token(token)
                emitted.append(token)
                if want_lp:
                    emitted_lps.append(
                        compute_token_logprob(member_logits[k], token, top_k)
                    )
                finish = preview.check_finish_after_token(token)
                if preview.control_gate_state != gate_state or (
                    not active and preview.is_constraint_active()
                ):
                    break
                if k == len(drafts) or token != drafts[k]:
                    break
                accepted += 1
                if finish is not None:
                    break

            if token < 0:
                results[orig_idx] = _empty_support(m, len(emitted))
                continue
            emitted, finish, fired = _commit_verify_prefix(st, emitted)
            if fired:
                st.draft_ticket = st.draft_width = 0
            st.rng_stream = preview.rng_stream
            if hasattr(self.workspace, "rng_counter"):
                self.workspace.rng_counter[m.slot : m.slot + 1] += 1
            committed = m.position + len(emitted)
            st.position = committed
            st.draft_tokens.clear()
            self._slot_gpu_draft_valid[m.slot] = False
            self._slot_clean[m.slot] = False
            if emitted:
                st.last_sampled_token = emitted[-1]
                self.workspace.last_sampled_tokens[m.slot] = emitted[-1]
                self._slot_gpu_last_sampled[m.slot] = True
            _advance_workspace_swa_range(
                self.workspace, m.slot, "early", m.position, committed
            )
            _advance_workspace_swa_range(
                self.workspace, m.slot, "late", m.position, committed
            )
            self._update_engram_lookback(m.slot, toks[: len(emitted)])

            if collect_results:
                out_scores = emitted_lps
                results[orig_idx] = MemberResult(
                    slot=m.slot,
                    committed_pos=committed,
                    accepted_drafts=accepted,
                    finish=finish,
                    tokens=emitted,
                    scores=out_scores,
                )

        return self._finalize_step_results(results, collect_results)

    def _fused_engram_requested(self) -> bool:
        return fused_spec_engram_enabled() and bool(
            getattr(self.cfg, "engram_layer_ids", ())
            or getattr(getattr(self.model, "engram", None), "enabled", False)
        )

    def _fused_engram_agree(self, key: tuple[Any, ...] | None) -> bool:
        """Vote before branching, including ranks with no eligible local graph."""
        if self.tp_size == 1:
            return key is not None
        from vllm.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if not model_parallel_is_initialized():
            return False
        tp = get_tp_group()
        if tp.world_size != self.tp_size:
            raise RuntimeError("Fused Engram TP group size mismatch")
        # CPU agreement must not synchronize the CUDA stream of the predecessor.
        digest = hashlib.sha256(repr(key).encode()).digest()
        with torch.inference_mode(False):
            vote = torch.tensor(list(digest), dtype=torch.uint8, device="cpu")
            votes = [torch.empty_like(vote) for _ in range(self.tp_size)]
            torch.distributed.all_gather(votes, vote, group=tp.cpu_group)
        return key is not None and all(torch.equal(vote, v) for v in votes)

    def _fused_engram_layout(self) -> tuple[Any, ...] | None:
        ctrl = getattr(self.model, "engram", None)
        if not (
            self.device.type == "cuda"
            and not self.dry_run
            and self.enable_draft
            and self.cfg.num_draft_layers > 0
            and getattr(self.model, "draft", None) is not None
            and getattr(self.verify_executor, "_trunk_supports_static_engram", False)
            and self._should_advertise_engram_async_worker()
            and record272_worker_ready(ctrl)
            and tuple(ctrl.layer_ids) == tuple(self.cfg.engram_layer_ids)
            and self.workspace is not None
            and self.workspace.lookback_depth == FUSED_ENGRAM_LOOKBACK_DEPTH
        ):
            return None
        hasher = ctrl._record272_lookup.hasher
        return (
            tuple(ctrl.layer_ids),
            ctrl.n_hash_cols,
            tuple(hasher.num_embeddings),
            hasher.lookback_depth,
        )

    def _get_fused_spec_engram_coordinator(
        self, layout: tuple[Any, ...] | None
    ) -> FusedSpecEngramCoordinator | None:
        if not (
            layout is not None
            and fused_spec_fast_enabled()
            and self.enable_cuda_graph
            and getattr(self.mtp_executor, "_in_graph_scatter", False)
            and has_native_filtered_sampling()
        ):
            return None
        coord = self._fused_spec_engram_coord
        if coord is None:
            coord = FusedSpecEngramCoordinator(self.device)
            self._fused_spec_engram_coord = coord
        return coord if coord.is_eligible(self.model.engram) else None

    def _can_advertise_fused_engram(self, width: int) -> bool:
        runner = self.cuda_graph_runner
        if not runner._fused_engram_buffers and not self._prepared:
            # Hello precedes table attachment, executor setup and capture.
            static_ok = (
                width > 0 and fused_spec_fast_enabled()
                and not self.dry_run and self.device.type == "cuda"
                and self.enable_cuda_graph and self.enable_draft
                and self.cfg is not None and self.cfg.num_draft_layers > 0
                and bool(self.cfg.engram_layer_ids)
                and getattr(self.model, "draft", None) is not None
                and getattr(getattr(self.model, "engram", None), "enabled", False)
                and self.model.engram.head_dim == 256
                and tuple(self.model.engram.layer_ids) == self.cfg.engram_layer_ids
                and self.workspace is not None
                and self.workspace.lookback_depth == FUSED_ENGRAM_LOOKBACK_DEPTH
                and self._should_advertise_engram_async_worker()
                and has_native_filtered_sampling()
                and has_native_fused_spec_engram_ops()
            )
            return self._fused_engram_agree(("pre_offer", width) if static_ok else None)
        keys = sorted(
            (b, v)
            for (mode, b, v), buffers in runner._fused_engram_buffers.items()
            if 1 <= v[3] <= width
            and runner.has_graph(mode, b, v)
            and not runner.is_failed(mode, b, v)
            and self._fused_buffers_ready(*buffers)
        )
        layout = self._fused_engram_layout() if keys else None
        coord = self._get_fused_spec_engram_coordinator(layout)
        return self._fused_engram_agree(
            ("offer", width, keys, layout) if coord else None
        )

    @staticmethod
    def _fused_buffers_ready(draft: Any, verify: Any) -> bool:
        return (
            draft.anchor_positions is not None
            and verify.engram_rows is not None
            and verify.engram_mask is not None
            and all(
                buf._use_gpu_gather and buf._gather_supports_dependent_pos
                for buf in (draft, verify)
            )
        )

    def precapture_fused_spec_bucket(
        self,
        *,
        bucket_rows: int,
        spec_width: int,
        ctx_regime: int,
        pos: int,
        any_stochastic: bool,
        slot_states: list[SlotState] | None,
        page_tables: dict[tuple[int, int], list[int]] | None = None,
    ) -> bool:
        """Precapture one single-graph ``FusedSpec`` (Draft + Verify) CUDA Graph."""
        requested = self._fused_engram_requested()
        if (
            self.dry_run
            or self.device.type != "cuda"
            or not self.enable_cuda_graph
            or self.model is None
            or self.model.draft is None
            or self.workspace is None
            or self.cfg is None
        ):
            if requested:
                self._fused_engram_agree(None)
            return False
        if self.mtp_executor is None or self.verify_executor is None:
            self._init_spec_executors()
        assert self.mtp_executor is not None and self.verify_executor is not None
        runner = self.cuda_graph_runner
        if not has_native_filtered_sampling():
            if requested:
                self._fused_engram_agree(None)
            return False

        active_steps = max(1, min(int(spec_width), ops.DRAFT_BLOCK_SIZE))
        verify_width = active_steps + 1
        trim_lm = (
            active_steps < ops.DRAFT_BLOCK_SIZE
            and ops.DRAFT_BLOCK_SIZE > 1
            and bool(getattr(self.mtp_executor, "_has_draft_lm_head", True))
        )
        engram_ctrl = getattr(self.model, "engram", None)
        if not requested and getattr(engram_ctrl, "enabled", False):
            return False
        layout = self._fused_engram_layout() if requested else None
        coord = self._get_fused_spec_engram_coordinator(layout)
        engram_active = use_async_rec272 = coord is not None
        fused_variant: tuple[Any, ...] = (
            "fused_spec",
            int(ctx_regime),
            bool(any_stochastic),
            int(active_steps),
            bool(trim_lm),
            bool(engram_active),
            bool(use_async_rec272),
        )
        key = (ExecMode.DECODE, bucket_rows, fused_variant)
        captured = runner.has_graph(*key)
        failed = runner.is_failed(*key)
        if requested:
            buffers = runner._fused_engram_buffers.get(key)
            eligible = (
                coord is not None
                and not failed
                and 1 <= bucket_rows <= FUSED_SPEC_FAST_MAX_BATCH
                and active_steps == spec_width <= self.cfg.max_spec_tokens
                and verify_width <= FUSED_ENGRAM_MAX_VW
                and (not captured or (buffers and self._fused_buffers_ready(*buffers)))
            )
            if not self._fused_engram_agree(
                ("capture", key, captured, layout) if eligible else None
            ):
                return False
        if captured or failed:
            return captured

        member_slots = list(range(bucket_rows))
        member_positions = [pos] * bucket_rows
        temp_val = 0.6 if any_stochastic else 0.0
        temps = [temp_val] * bucket_rows
        dtemps = [temp_val] * bucket_rows
        d_prep = self.mtp_executor.prepare_fused_draft_graph(
            runner=runner,
            bucket_rows=bucket_rows,
            member_slots=member_slots,
            member_positions=member_positions,
            anchor_tokens=[0] * bucket_rows,
            spec_width=active_steps,
            temperatures=temps,
            draft_temperatures=dtemps,
            slot_states=slot_states[:bucket_rows] if slot_states is not None else None,
            input_source_flags=[INPUT_SRC_LAST_SAMPLED] * bucket_rows,
            vllm_config=self._vllm_config,
            any_stochastic=any_stochastic,
            dependent_pos=False,
            build_body=True,
        )
        if d_prep is None:
            if coord:
                self._fused_engram_agree(None)
            return False
        _bufs_d, draft_body, _use_conf, q_logits_slab = d_prep
        v_prep = self.verify_executor.prepare_fused_verify_graph(
            runner=runner,
            bucket_rows=bucket_rows,
            ctx_regime=ctx_regime,
            verify_width=verify_width,
            member_slots=member_slots,
            member_positions=member_positions,
            temperatures=temps,
            draft_temperatures=dtemps,
            slot_states=slot_states[:bucket_rows] if slot_states is not None else None,
            q_logits_slab=q_logits_slab,
            page_tables=page_tables,
            vllm_config=self._vllm_config,
            any_stochastic=any_stochastic,
            engram_active=engram_active,
            use_async_rec272=use_async_rec272,
            want_conf_mass=False,
            dependent_pos=False,
            build_body=True,
        )
        if coord and not self._fused_engram_agree(
            ("buffers", key)
            if v_prep and self._fused_buffers_ready(_bufs_d, v_prep[0])
            else None
        ):
            return False
        if v_prep is None:
            return False
        _bufs_v, verify_body, restore_fn, _inc_tel = v_prep
        assert draft_body is not None and verify_body is not None and restore_fn is not None

        def _fused_body() -> None:
            draft_body()
            if coord:
                coord.emit_publish_in_graph(
                    bufs_d=_bufs_d,
                    workspace=self.workspace,
                    verify_width=verify_width,
                    vocab_size=self.cfg.vocab_size,
                )
            verify_body()
            if coord:
                coord.emit_commit_lookback_in_graph(
                    bufs_v=_bufs_v, workspace=self.workspace
                )

        capture_context = (
            coord.bind_capture_context(engram_ctrl)
            if coord else contextlib.nullcontext()
        )
        with capture_context:
            ok = runner.try_capture_bucket(
                ExecMode.DECODE,
                bucket_rows,
                _fused_body,
                before_iter=restore_fn,
                variant=fused_variant,
            )
        restore_fn()
        if coord and not self._fused_engram_agree(
            ("captured", key) if ok and runner.has_graph(*key) else None
        ):
            runner._graphs.pop(key, None)
            runner._failed_keys.add(key)
            return False
        if coord:
            runner._fused_engram_buffers[key] = (_bufs_d, _bufs_v)
        return ok

    def _fused_split_lookup(
        self, members: list[StepMember], layout: tuple[Any, ...] | None
    ) -> tuple:
        """Build standard Verify metadata from retired slots, newest history first."""
        import numpy as np

        if layout is None:
            raise RuntimeError("Split Verify requires a native Record272 worker")
        depth = layout[-1]
        history = np.full((len(members), depth), -1, dtype=np.int32)
        anchors = np.empty(len(members), dtype=np.int32)
        ws = self.workspace
        for i, m in enumerate(members):
            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive or st.position != m.position:
                raise RuntimeError("Split Verify requires a retired Engram position")
            anchor = st.last_sampled_token
            if anchor is None and self._slot_gpu_last_sampled[m.slot]:
                anchor = int(ws.last_sampled_tokens[m.slot].item())
            if anchor is None or not 0 <= anchor < self.cfg.vocab_size:
                raise RuntimeError("Missing Split Verify Engram anchor")
            anchors[i] = anchor
            row = ws._engram_lookback_host[m.slot]
            valid = [tok for tok in row if tok >= 0]
            needed = min(depth, m.position)
            if len(valid) < needed or any(tok >= self.cfg.vocab_size for tok in valid):
                raise RuntimeError("Incomplete Split Verify Engram history")
            history[i, :needed] = valid[::-1][:needed]
            # The standard Verify completion shifts the host row in place.
            row[:] = [-1] * (ws.lookback_depth - len(valid)) + valid
            st.last_sampled_token = anchor
        return depth, history, anchors

    def _execute_fused_spec_fallback(
        self,
        step: StepBatch,
        *,
        collect_results: bool,
    ) -> list[MemberResult]:
        """Fallback path executing Draft then Verify sequentially inside one FusedSpec call."""
        self._fused_spec_fallbacks += 1
        draft_members: list[StepMember] = []
        draft_map: list[int] = []
        results: list[MemberResult | None] = [None] * len(step.members)
        for orig_idx, m in enumerate(step.members):
            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_INVALID_SLOT
                )
                continue
            if st.finished:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, finish=st.finish_reason
                )
                continue
            pos = st.position if (m.flags & MEMBER_FLAG_DEPENDENT_POS) else m.position
            draft_members.append(
                StepMember(
                    slot=m.slot,
                    input_source=m.input_source,
                    spec_width=m.spec_width,
                    position=pos,
                    flags=0,
                    tokens_offset=m.tokens_offset,
                    tokens_len=m.tokens_len,
                )
            )
            draft_map.append(orig_idx)
        lookup = step.lookup
        requested = self._fused_engram_requested()
        engram_enabled = getattr(getattr(self.model, "engram", None), "enabled", False)
        rebuild = (
            (requested or engram_enabled) and step.engram is None and lookup is None
        )
        if rebuild:
            if not requested:
                raise RuntimeError("Unnegotiated FusedSpec lacks Engram inputs")
            if self._fused_require_gpu_prev_cg:
                raise _FusedRequiresPrevSyncError("Engram needs retired history")
            try:
                layout = self._fused_engram_layout()
                lookup = self._fused_split_lookup(draft_members, layout)
            except Exception:
                self._fused_engram_agree(None)
                raise
            if not self._fused_engram_agree(
                ("split", layout, draft_map, lookup[1].tolist(), lookup[2].tolist())
            ):
                raise RuntimeError("TP ranks disagree on Split Verify Engram inputs")
        if not draft_members:
            return self._finalize_step_results(results, collect_results)

        draft_step = StepBatch(
            mode=ExecMode.SPEC_DRAFT,
            flags=0,
            members=draft_members,
            tokens=step.tokens,
        )
        draft_res = self._execute_spec_draft(
            draft_step, collect_results=True, async_d2h=False
        )
        assert not isinstance(draft_res, PendingStepHandle)

        verify_members: list[StepMember] = []
        verify_map: list[int] = []
        verify_indices: list[int] = []
        valid_drafts = True
        for idx, d_res in enumerate(draft_res):
            orig_idx = draft_map[idx]
            m = step.members[orig_idx]
            if d_res.fault is not None or d_res.finish is not None:
                results[orig_idx] = d_res
                continue
            st = self.slots.get(m.slot)
            assert st is not None
            if rebuild:
                valid_drafts &= (
                    len(d_res.tokens) == m.spec_width
                    and d_res.tokens == st.draft_tokens
                    and all(0 <= t < self.cfg.vocab_size for t in d_res.tokens)
                )
            pos = st.position if (m.flags & MEMBER_FLAG_DEPENDENT_POS) else m.position
            verify_members.append(
                StepMember(
                    slot=m.slot,
                    input_source=InputSource.USE_DRAFT_BUFFER,
                    spec_width=m.spec_width,
                    position=pos,
                    flags=m.flags & ~MEMBER_FLAG_DEPENDENT_POS,
                    tokens_offset=0,
                    tokens_len=0,
                )
            )
            verify_map.append(orig_idx)
            verify_indices.append(idx)
        if rebuild:
            # USE_DRAFT_BUFFER makes Verify gather these proposals from workspace.
            assert lookup is not None
            depth, history, anchors = lookup
            proposals = [draft_res[i].tokens for i in verify_indices]
            if not self._fused_engram_agree(
                ("draft", verify_indices, proposals) if valid_drafts else None
            ):
                raise RuntimeError("Missing or inconsistent Split Verify draft results")
            lookup = depth, history[verify_indices], anchors[verify_indices]
        elif requested and lookup is not None and len(verify_map) != len(step.members):
            depth, history, anchors = lookup
            lookup = depth, history[verify_map], anchors[verify_map]
        if not verify_members:
            return self._finalize_step_results(results, collect_results)

        verify_step = _ExecutionBatch(
            mode=ExecMode.SPEC_VERIFY,
            members=verify_members,
            tokens=(),
            engram=step.engram,
            lookup=lookup,
        )
        verify_res = self._execute_spec_verify(
            verify_step, collect_results=collect_results, async_d2h=False
        )
        assert not isinstance(verify_res, PendingStepHandle)
        if collect_results:
            for idx, v_res in enumerate(verify_res):
                results[verify_map[idx]] = v_res
            if isinstance(step, _ExecutionBatch) and verify_step.confidence:
                words, selected = verify_step.confidence
                if selected is not None and len(verify_map) != len(step.members):
                    expanded = [0] * len(step.members)
                    for idx, k in zip(verify_map, selected, strict=True):
                        expanded[idx] = k
                    selected = expanded
                step.confidence = words, selected
        return self._finalize_step_results(results, collect_results)

    def _execute_fused_spec(
        self,
        step: StepBatch,
        *,
        collect_results: bool = True,
        async_d2h: bool = False,
    ) -> list[MemberResult] | PendingStepHandle:
        """Execute fast-tier ``B=1..8`` Draft+Verify inside one single CUDA Graph."""
        assert self.workspace is not None
        assert self.meta_builder is not None
        assert self.cfg is not None

        require_prev_cg = bool(getattr(self, "_fused_require_gpu_prev_cg", False))
        requested = self._fused_engram_requested()

        def _fallback_or_sync(*, voted: bool = False) -> list[MemberResult]:
            # Match the replay vote even on a rank that rejected the step early.
            if requested and not voted:
                self._fused_engram_agree(None)
            if require_prev_cg:
                raise _FusedRequiresPrevSyncError(
                    "FusedSpec is not CUDA-Graph eligible while predecessor is un-finalized"
                )
            return self._execute_fused_spec_fallback(step, collect_results=collect_results)

        if not (self.enable_draft and self.cfg.num_draft_layers > 0):
            if requested:
                return _fallback_or_sync()
            return self._fault_all_members(step, FAULT_UNSUPPORTED_OP)

        if (
            self.dry_run
            or self.model is None
            or self.model.draft is None
            or self.device.type != "cuda"
            or not self.enable_cuda_graph
            or not has_native_filtered_sampling()
            or step.engram is not None
            or step.lookup is not None
            or not (1 <= len(step.members) <= FUSED_SPEC_FAST_MAX_BATCH)
        ):
            return _fallback_or_sync()

        if self.mtp_executor is None or self.verify_executor is None:
            self._init_spec_executors()
        assert self.mtp_executor is not None and self.verify_executor is not None

        max_k = int(self.cfg.max_spec_tokens)
        max_host_k = int(self.cfg.max_verify_spec_tokens)
        verify_row_limit = min(int(self.max_batch_tokens), int(self.workspace.max_verify_rows))
        results: list[MemberResult | None] = [None] * len(step.members)
        valid_entries: list[tuple[int, StepMember, SlotState, int]] = []
        valid_rows = 0
        prev_max_rows = self._last_async_prev_max_rows if require_prev_cg else 0

        for orig_idx, m in enumerate(step.members):
            st = self.slots.get(m.slot)
            if st is None or st.frozen or st.staged_inactive:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=m.position, fault=FAULT_INVALID_SLOT
                )
                continue
            if st.finished:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, finish=st.finish_reason
                )
                continue
            req_k = int(m.spec_width)
            if req_k <= 0 or req_k > max_k:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_INVALID_SPEC_WIDTH
                )
                continue
            if valid_rows + req_k + 1 > verify_row_limit:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_CAPACITY_EXCEEDED
                )
                continue
            page_check_pos = (
                st.position + prev_max_rows
                if require_prev_cg
                else m.position
            )
            if not self._has_required_kv_pages(st, page_check_pos, req_k + 1):
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_PAGES
                )
                continue
            anchor = st.last_sampled_token
            if anchor is None and m.tokens_len > 0:
                anchor = step.tokens[m.tokens_offset + m.tokens_len - 1]
            if anchor is None and 0 <= m.slot < self.max_seqs and self._slot_gpu_last_sampled[m.slot]:
                anchor = 0
            if anchor is None:
                results[orig_idx] = MemberResult(
                    slot=m.slot, committed_pos=st.position, fault=FAULT_MISSING_INPUT
                )
                continue
            valid_rows += req_k + 1
            valid_entries.append((orig_idx, m, st, anchor))

        if not valid_entries and not requested:
            return self._finalize_step_results(results, collect_results)
        if len(valid_entries) != len(step.members):
            return _fallback_or_sync()

        spec_k = int(valid_entries[0][1].spec_width)
        if any(int(m.spec_width) != spec_k for _, m, _, _ in valid_entries):
            return _fallback_or_sync()

        num_reqs = len(valid_entries)
        member_slots: list[int] = []
        member_positions: list[int] = []
        anchor_tokens: list[int] = []
        temperatures: list[float] = []
        draft_temperatures: list[float] = []
        slot_states: list[SlotState] = []
        for _orig_idx, m, st, anchor in valid_entries:
            if (
                not (0 <= m.slot < self.max_seqs and self._slot_gpu_last_sampled[m.slot])
                or bool(m.flags & MEMBER_FLAG_SCORES)
                or st.logprobs is not None
                or not _fused_spec_controls_supported(st, spec_k)
                or len(st.banned_tokens) > _UNIFIED_BANNED_CAP
                or self._needs_non_logprob_custom_sampling(
                    st,
                    lookahead_tokens=spec_k + 1,
                    native_filtered=True,
                    native_banned=True,
                    member_tokens=None,
                )
            ):
                return _fallback_or_sync()
            member_slots.append(m.slot)
            member_positions.append(m.position)
            anchor_tokens.append(anchor)
            temp = float(st.sampling.temperature)
            temperatures.append(temp)
            draft_temperatures.append(0.0 if st.draft_greedy else temp)
            slot_states.append(st)

        vocab_v = self.cfg.vocab_size
        any_stoch = any(t > 0.0 for t in temperatures) or any(
            ops.effective_temperature(t, dt) > 0.0
            for t, dt in zip(temperatures, draft_temperatures, strict=True)
        )
        any_filt = any(
            (0 < st.sampling.top_k < vocab_v)
            or (0.0 < st.sampling.top_p < 1.0)
            or (0.0 < st.min_p < 1.0)
            for st in slot_states
        )
        # The filtered Verify graph binds dynamic gate controls even when
        # the static deny list is empty.
        any_banned = any(
            st.banned_tokens or has_fused_constraints(st) for st in slot_states
        )
        fused_stoch = bool(any_stoch or any_filt or any_banned)

        exec_temperatures = temperatures
        exec_draft_temperatures = draft_temperatures
        exec_verify_states: list[Any] = slot_states
        if fused_stoch and not any(t > 0.0 for t in temperatures):
            exec_temperatures = [1.0] * num_reqs
            exec_draft_temperatures = [0.0] * num_reqs
            exec_verify_states = [
                _UnifiedSlotStateProxy(
                    st, sampling=_greedy_topk1_sampling(st.sampling)
                )
                for st in slot_states
            ]

        runner = self.cuda_graph_runner
        bucket_rows = runner.select_fused_spec_bucket(num_reqs)
        if bucket_rows is None:
            return _fallback_or_sync()

        active_steps = max(1, min(spec_k, ops.DRAFT_BLOCK_SIZE))
        verify_width = active_steps + 1
        trim_lm = (
            active_steps < ops.DRAFT_BLOCK_SIZE
            and ops.DRAFT_BLOCK_SIZE > 1
            and bool(getattr(self.mtp_executor, "_has_draft_lm_head", True))
        )
        engram_ctrl = getattr(self.model, "engram", None)
        if not requested and getattr(engram_ctrl, "enabled", False):
            return _fallback_or_sync()
        layout = self._fused_engram_layout() if requested else None
        fused_engram_coord = self._get_fused_spec_engram_coordinator(layout)
        engram_active = use_async_rec272 = fused_engram_coord is not None
        if requested and (
            fused_engram_coord is None
            or active_steps != spec_k
            or verify_width > FUSED_ENGRAM_MAX_VW
            or bucket_rows > FUSED_SPEC_FAST_MAX_BATCH
            or len(set(member_slots)) != num_reqs
        ):
            return _fallback_or_sync()
        max_seq = max(
            (
                (p + prev_max_rows + verify_width) if require_prev_cg else (p + verify_width)
                for p in member_positions
            ),
            default=verify_width,
        )
        ctx_regime = context_regime_for_max_seq(self.cfg, max_seq)

        def _make_fused_variant(reg: int) -> tuple[Any, ...]:
            return (
                "fused_spec",
                int(reg),
                bool(fused_stoch),
                int(active_steps),
                bool(trim_lm),
                bool(engram_active),
                bool(use_async_rec272),
            )

        fused_variant = _make_fused_variant(ctx_regime)
        if not runner._precapturing and not runner.has_graph(
            ExecMode.DECODE, bucket_rows, fused_variant
        ):
            for cand_reg in range(ctx_regime, 3):
                cand_var = _make_fused_variant(cand_reg)
                if runner.has_graph(ExecMode.DECODE, bucket_rows, cand_var):
                    ctx_regime = cand_reg
                    fused_variant = cand_var
                    break
        has_graph = runner.has_graph(ExecMode.DECODE, bucket_rows, fused_variant)
        if requested and (
            not has_graph
            or runner.is_failed(ExecMode.DECODE, bucket_rows, fused_variant)
        ):
            return _fallback_or_sync()
        if not has_graph and (
            runner.is_failed(ExecMode.DECODE, bucket_rows, fused_variant)
            or runner.strict_no_runtime_cg_enabled()
        ):
            return _fallback_or_sync()

        d_prep = self.mtp_executor.prepare_fused_draft_graph(
            runner=runner,
            bucket_rows=bucket_rows,
            member_slots=member_slots,
            member_positions=member_positions,
            anchor_tokens=anchor_tokens,
            spec_width=active_steps,
            temperatures=exec_temperatures,
            draft_temperatures=exec_draft_temperatures,
            slot_states=slot_states,
            input_source_flags=[INPUT_SRC_LAST_SAMPLED] * num_reqs,
            vllm_config=self._vllm_config,
            any_stochastic=fused_stoch,
            dependent_pos=require_prev_cg,
            build_body=not has_graph,
        )
        if d_prep is None:
            return _fallback_or_sync()
        bufs_d, draft_body, use_conf_d, q_logits_slab = d_prep

        # _fused_verify_body() does not compute adaptive counterfactual survival
        # mass M(vw)/S_5; keep telemetry disabled here so FusedSpec never
        # publishes zero or stale confidence-mass words to the scheduler.
        want_conf_mass = False
        use_ws_pt = hasattr(self.workspace, "slot_page_table_mla")
        page_tables_arg = None if use_ws_pt else self._collect_page_tables(member_slots)
        v_prep = self.verify_executor.prepare_fused_verify_graph(
            runner=runner,
            bucket_rows=bucket_rows,
            ctx_regime=ctx_regime,
            verify_width=verify_width,
            member_slots=member_slots,
            member_positions=member_positions,
            temperatures=exec_temperatures,
            draft_temperatures=exec_draft_temperatures,
            slot_states=exec_verify_states,
            q_logits_slab=q_logits_slab,
            page_tables=page_tables_arg,
            vllm_config=self._vllm_config,
            any_stochastic=fused_stoch,
            engram_active=engram_active,
            use_async_rec272=use_async_rec272,
            want_conf_mass=want_conf_mass,
            dependent_pos=require_prev_cg,
            build_body=not has_graph,
        )
        if v_prep is None:
            return _fallback_or_sync()
        bufs_v, verify_body, restore_fn, include_telemetry = v_prep
        if not (bufs_d._use_gpu_gather and bufs_v._use_gpu_gather) or (
            require_prev_cg
            and not (
                bufs_d._gather_supports_dependent_pos
                and bufs_v._gather_supports_dependent_pos
            )
        ):
            return _fallback_or_sync()

        if requested:
            key = (ExecMode.DECODE, bucket_rows, fused_variant)
            ready = (
                self._fused_buffers_ready(bufs_d, bufs_v)
                and runner._fused_engram_buffers.get(key) == (bufs_d, bufs_v)
            )
            replay_key = (
                "replay",
                key,
                layout,
                member_slots,
                member_positions,
                require_prev_cg,
                async_d2h,
            )
            if not self._fused_engram_agree(replay_key if ready else None):
                return _fallback_or_sync(voted=True)

        if not has_graph:
            assert draft_body is not None and verify_body is not None and restore_fn is not None

            def _fused_body() -> None:
                draft_body()
                verify_body()

            graph_ok = runner.try_capture_bucket(
                ExecMode.DECODE,
                bucket_rows,
                _fused_body,
                before_iter=restore_fn,
                variant=fused_variant,
            )
            if not graph_ok:
                return _fallback_or_sync(voted=requested)
        elif not runner._precapturing:
            # Complete lazy graph reload and TP agreement before starting the
            # CPU Engram handoff timeout timer or submitting the handoff job.
            try:
                fused_ready = runner.ensure_graph_ready(
                    ExecMode.DECODE,
                    bucket_rows,
                    fused_variant,
                    protected_keys=runner.active_paired_keys(ExecMode.DECODE),
                )
            except BaseException:
                if fused_engram_coord is not None:
                    fused_engram_coord.reload_failure_count += 1
                raise
            if not fused_ready:
                return _fallback_or_sync(voted=requested)

        def _invalidate_fused() -> None:
            self.workspace._engram_lookback_dirty.update(member_slots)
            self._fused_invalidated_slots.update(
                self._overlapped_fused_slots.intersection(member_slots)
            )
            for slot in member_slots:
                self._slot_gpu_last_sampled[slot] = False
                self._slot_gpu_draft_valid[slot] = False
                self.mtp_executor.clear_slot(slot)
                self._slot_clean[slot] = False

        anchor_pin = None
        if fused_engram_coord is not None:
            try:
                with contextlib.ExitStack() as stack:
                    try:
                        fused_tok = stack.enter_context(
                            fused_engram_coord.step_guard(
                                engram_ctrl=engram_ctrl,
                                workspace=self.workspace,
                                member_slots=member_slots,
                                num_reqs=num_reqs,
                                verify_width=verify_width,
                            )
                        )
                    except Exception:
                        self._fused_engram_agree(None)
                        raise
                    if not self._fused_engram_agree(("submitted",)):
                        raise RuntimeError("TP peer failed to submit Fused Engram")
                    runner.replay(ExecMode.DECODE, bucket_rows, variant=fused_variant)
                    fused_engram_coord.mark_replayed(fused_tok)
                if any(st.last_sampled_token is None for st in slot_states):
                    # Snapshot the resolved anchors before another replay reuses bufs_d.
                    anchor_pin = torch.empty(
                        num_reqs, dtype=torch.int32, device="cpu", pin_memory=True
                    )
                    anchor_pin.copy_(bufs_d.anchors[:num_reqs], non_blocking=True)
            except BaseException:
                _invalidate_fused()
                raise
        else:
            runner.replay(ExecMode.DECODE, bucket_rows, variant=fused_variant)
        # Fused replay consumes its own proposals, including the Q slab.
        # Retire old split-Draft metadata before a successor can publish.
        for slot in member_slots:
            self.mtp_executor.clear_slot(slot)
        self._fused_spec_cg_replays += 1

        if fused_engram_coord is None:
            for _orig_idx, m, _st, _anchor in valid_entries:
                self._slot_gpu_last_sampled[m.slot] = True
                self._slot_gpu_draft_valid[m.slot] = False
                self._slot_clean[m.slot] = False

        def _publish_fused_conf_mass(conf_words: tuple[int, int] | None) -> None:
            if not collect_results or conf_words is None:
                return
            if isinstance(step, _ExecutionBatch):
                step.confidence = conf_words, None

        def _complete_fused(
            draft_cpu: list[list[int]],
            accepted_list: list[int],
            next_tok_list: list[int],
            conf_words: tuple[int, int] | None,
        ) -> list[MemberResult]:
            if fused_engram_coord is not None:
                try:
                    fused_engram_coord.finish_step(fused_tok)
                except BaseException:
                    _invalidate_fused()
                    self._fused_engram_agree(None)
                    raise
                if not self._fused_engram_agree(("retire",)):
                    _invalidate_fused()
                    raise RuntimeError("TP peer failed Fused Engram verification")
            ver_last_slots: list[int] = []
            ver_last_toks: list[int] = []
            trunc_c2_acc: list[int] = []
            trunc_c2_spans: list[tuple[int, int, int]] = []
            trunc_c2_slots: list[int] = []
            swa_limits: list[tuple[int, int, int]] = []
            ring_slack = self.workspace.swa_ring_cap - self.cfg.sliding_window
            fast_lb = (
                self.workspace.update_engram_lookback
                if hasattr(self.workspace, "update_engram_lookback")
                else None
            )
            for idx, (orig_idx, m, st, _anchor) in enumerate(valid_entries):
                invalidated = m.slot in self._fused_invalidated_slots
                self._fused_invalidated_slots.discard(m.slot)
                if fused_engram_coord is not None:
                    if self.slots.get(m.slot) is not st:
                        # A released generation no longer owns this slot's mirrors.
                        if collect_results:
                            results[orig_idx] = _SkippedMemberResult(
                                slot=m.slot, committed_pos=st.position
                            )
                        continue
                    self._slot_gpu_draft_valid[m.slot] = False
                    self._slot_clean[m.slot] = False
                if invalidated or st.finished:
                    if fused_engram_coord is not None:
                        self.workspace._engram_lookback_dirty.add(m.slot)
                        self._slot_gpu_last_sampled[m.slot] = False
                    if m.slot in self._overlapped_fused_slots:
                        self._fused_invalidated_slots.add(m.slot)
                    if collect_results:
                        results[orig_idx] = _SkippedMemberResult(
                            slot=m.slot,
                            committed_pos=st.position,
                        )
                    continue

                base_pos = (
                    st.position
                    if (require_prev_cg or bool(m.flags & MEMBER_FLAG_DEPENDENT_POS))
                    else m.position
                )
                prev_anchor = st.last_sampled_token
                if fused_engram_coord is not None and prev_anchor is None:
                    if anchor_pin is None:
                        _invalidate_fused()
                        raise RuntimeError("Missing resolved Fused Engram anchor")
                    prev_anchor = int(anchor_pin[idx])
                raw_accepted = int(accepted_list[idx])
                y_a = int(next_tok_list[idx])
                drafts_b = draft_cpu[idx][:spec_k]
                raw_emitted = drafts_b[:raw_accepted] + [y_a]

                was_thinking = st.in_thinking
                emitted, finish, fired = _commit_verify_prefix(st, raw_emitted)
                if fired:
                    st.draft_ticket = st.draft_width = 0
                if not fired and finish is None and len(emitted) < len(raw_emitted):
                    row = next(i for i, tok in enumerate(raw_emitted) if tok < 0)
                    results[orig_idx] = _empty_support(m, row, position=base_pos)
                    swa_limits.append((m.slot, base_pos, base_pos + verify_width))
                    if fused_engram_coord is not None:
                        self.workspace._engram_lookback_dirty.add(m.slot)
                    if m.slot in self._overlapped_fused_slots:
                        self._fused_invalidated_slots.add(m.slot)
                    if m.slot in self._overlapped_draft_slots:
                        self._verify_invalidated_draft_slots.add(m.slot)
                    self._slot_gpu_last_sampled[m.slot] = False
                    continue

                truncated_emit = len(emitted) < len(raw_emitted)
                if (
                    finish is not None or truncated_emit or fired
                    or was_thinking != st.in_thinking
                ):
                    if m.slot in self._overlapped_fused_slots:
                        self._fused_invalidated_slots.add(m.slot)
                    if m.slot in self._overlapped_draft_slots:
                        self._verify_invalidated_draft_slots.add(m.slot)

                if truncated_emit:
                    accepted = len(emitted) - 1 if fired else min(raw_accepted, len(emitted))
                    committed = base_pos + len(emitted)
                    if emitted:
                        trunc_c2_acc.append(len(emitted) - 1)
                        trunc_c2_spans.append((idx * verify_width, verify_width, base_pos))
                        trunc_c2_slots.append(m.slot)
                else:
                    accepted = raw_accepted
                    committed = base_pos + 1 + raw_accepted
                written = base_pos + verify_width
                if truncated_emit or written - committed > ring_slack:
                    swa_limits.append((m.slot, committed, written))

                lb_count = committed - base_pos
                if lb_count > 0 and prev_anchor is not None:
                    real_toks = [prev_anchor, *drafts_b]
                    if fused_engram_coord is not None:
                        sync_host_lookback_after_fused_commit(
                            self.workspace,
                            m.slot,
                            real_toks[:lb_count],
                            truncated=truncated_emit or finish is not None,
                        )
                    elif fast_lb is not None:
                        fast_lb(m.slot, real_toks[:lb_count])
                    else:
                        self._update_engram_lookback(m.slot, real_toks[:lb_count])

                st.position = committed
                st.draft_tokens.clear()
                if emitted:
                    st.last_sampled_token = emitted[-1]
                    if fused_engram_coord is not None:
                        self._slot_gpu_last_sampled[m.slot] = True
                    if truncated_emit:
                        ver_last_slots.append(m.slot)
                        ver_last_toks.append(emitted[-1])

                if collect_results:
                    results[orig_idx] = MemberResult(
                        slot=m.slot,
                        committed_pos=committed,
                        accepted_drafts=accepted,
                        finish=finish,
                        tokens=emitted,
                        scores=[],
                    )

            if swa_limits:
                self.workspace.clamp_swa_ranges_batch(swa_limits, verify=True)
            if trunc_c2_slots and self.device.type == "cuda":
                c2_ckpt_lat_map = getattr(self.workspace, "c2_ckpt_latent", None)
                c2_pend_lat_map = getattr(self.workspace, "c2_pending_latent", None)
                if (
                    c2_ckpt_lat_map is not None
                    and c2_pend_lat_map is not None
                    and self.cfg is not None
                ):
                    n_tc = len(trunc_c2_slots)
                    t_acc = torch.empty((n_tc,), dtype=torch.int32, device=self.device)
                    copy_host_mirror(
                        t_acc, torch.tensor(trunc_c2_acc, dtype=torch.int32, device="cpu")
                    )
                    t_spans = torch.empty((n_tc, 3), dtype=torch.int32, device=self.device)
                    copy_host_mirror(
                        t_spans, torch.tensor(trunc_c2_spans, dtype=torch.int32, device="cpu")
                    )
                    t_slots = torch.empty((n_tc,), dtype=torch.int32, device=self.device)
                    copy_host_mirror(
                        t_slots, torch.tensor(trunc_c2_slots, dtype=torch.int32, device="cpu")
                    )
                    for lid in self.cfg.c2_kv_source_layer_ids:
                        if lid in c2_ckpt_lat_map and lid in c2_pend_lat_map:
                            ops.commit_verify_c2_pending(
                                accepted_counts=t_acc,
                                query_spans=t_spans,
                                req_slot_ids=t_slots,
                                c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                                c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                                c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                                c2_dst_latent=self.workspace.c2_pending_latent[lid],
                                c2_dst_gate=self.workspace.c2_pending_gate[lid],
                                c2_dst_pos=self.workspace.c2_pending_pos[lid],
                            )

            if ver_last_slots:
                n_vl = len(ver_last_slots)
                p32_v, p64_v, ev_v = self.meta_builder._acquire_pinned_buffers(n_vl, n_vl)
                for i in range(n_vl):
                    p64_v[i] = ver_last_slots[i]
                    p32_v[i] = ver_last_toks[i]
                s_idx = p64_v[:n_vl].to(self.device, non_blocking=True)
                s_val = p32_v[:n_vl].to(self.device, non_blocking=True)
                if ev_v is not None:
                    ev_v.record(torch.cuda.current_stream(self.device))
                self.workspace.last_sampled_tokens.index_copy_(0, s_idx, s_val)
                for s in ver_last_slots:
                    self._slot_gpu_last_sampled[s] = True

            _publish_fused_conf_mass(conf_words)
            return self._finalize_step_results(results, collect_results)

        if async_d2h:
            pin_d = bufs_d.enqueue_d2h_draft_no_event(num_reqs)
            if include_telemetry:
                pin_v, ev_v = bufs_v.enqueue_d2h_verify_with_telemetry(num_reqs)
            else:
                pin_v, ev_v = bufs_v.enqueue_d2h_verify(num_reqs)
            self._last_async_fused_count = num_reqs
            self._last_async_prev_max_rows = verify_width
            tel_rc = bufs_v.req_cap if include_telemetry else 0

            def _finalize_fused_cg() -> list[MemberResult]:
                draft_cpu = pin_d.tolist()
                out_cpu = pin_v.tolist()
                if include_telemetry:
                    acc_l = out_cpu[:num_reqs]
                    nxt_l = out_cpu[tel_rc : tel_rc + num_reqs]
                    c_words = (int(out_cpu[3 * tel_rc]), int(out_cpu[3 * tel_rc + 1]))
                else:
                    acc_l = out_cpu[0]
                    nxt_l = out_cpu[1]
                    c_words = None
                return _complete_fused(draft_cpu, acc_l, nxt_l, c_words)

            return PendingStepHandle(
                step=step,
                active_slots=frozenset(member_slots),
                d2h_event=ev_v,
                finalize=_finalize_fused_cg,
                requires_tp_confirm=fused_engram_coord is not None,
            )

        assert bufs_d.draft_tokens_out is not None and bufs_v.verify_out is not None
        draft_cpu = bufs_d.draft_tokens_out[:num_reqs].cpu().tolist()
        if include_telemetry and bufs_v._verify_out_slab is not None:
            slab_cpu = bufs_v._verify_out_slab.cpu().tolist()
            rc = bufs_v.req_cap
            acc_l = slab_cpu[:num_reqs]
            nxt_l = slab_cpu[rc : rc + num_reqs]
            c_words = (int(slab_cpu[3 * rc]), int(slab_cpu[3 * rc + 1]))
        else:
            acc_l, nxt_l = self.verify_executor._d2h_verify_out(
                bufs_v.verify_out[:, :num_reqs]
            )
            c_words = None
        return _complete_fused(draft_cpu, acc_l, nxt_l, c_words)
