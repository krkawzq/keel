# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-specific translation from negotiated records into kernel inputs."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import struct
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.models.deepseek_v41_policy import ENGRAM
from vllm.keel.runtime import constraint_pool
from vllm.keel.runtime.compile_budget import CompileLimit, watch_compile
from vllm.keel.runtime.elastic import EXTENSION, EXTENSIONS, enabled as elastic_enabled
from vllm.keel.runtime.engine_base import (
    host_memory,
    limits,
    make_offer,
    step_execution,
)
from vllm.keel.runtime.env import env_str
from vllm.keel.runtime.extensions import (
    CONSTRAINT,
    CONSTRAINT_COMPILE,
    CONSTRAINT_PREPARE,
    GENERATION,
    STEP,
    _decode_constraint,
    descriptor,
)
from vllm.keel.runtime.step import StepEngine, commit_member

from .adaptive_verify import (
    ADAPTIVE_VERIFY_VW_FEATURE,
    CONFIDENCE_MASS_EXT_LAYOUT,
    CONFIDENCE_MASS_EXT_NAME,
    encode_confidence_mass_payload,
    encode_optional_ext_record,
    unpack_confidence_mass_words,
    confidence_head_ready,
)
from .compatibility import B1_KV_LAYOUT, _compute_compat_tags, _gpu_uuid_bytes
from .frontier_wire import (
    FRONTIER_FLAG_DROP_LATE_DRAFT as FRONTIER_FLAG_DROP_LATE_DRAFT,
    FRONTIER_FLAG_HAS_PENDING_C2_MASK as FRONTIER_FLAG_HAS_PENDING_C2_MASK,
    FRONTIER_FLAG_HAS_PRIVATE_TAIL as FRONTIER_FLAG_HAS_PRIVATE_TAIL,
    FRONTIER_FLAG_IS_HANDOFF as FRONTIER_FLAG_IS_HANDOFF,
    FRONTIER_GROUP_DRAFT as FRONTIER_GROUP_DRAFT,
    FRONTIER_GROUP_EARLY as FRONTIER_GROUP_EARLY,
    FRONTIER_GROUP_LATE as FRONTIER_GROUP_LATE,
    FRONTIER_KNOWN_FLAGS as FRONTIER_KNOWN_FLAGS,
    FRONTIER_KNOWN_GROUPS as FRONTIER_KNOWN_GROUPS,
    FRONTIER_RESTORE_BYTES,
    FRONTIER_RESTORE_DIGEST as FRONTIER_RESTORE_DIGEST,
    FRONTIER_RESTORE_FMT as FRONTIER_RESTORE_FMT,
    FRONTIER_RESTORE_LAYOUT,
    FRONTIER_RESTORE_VERSION as FRONTIER_RESTORE_VERSION,
    FrontierRestoreExt,
    decode_frontier_restore,
    validate_frontier_restore,
)
from .graph_variants import _parse_precapture_variant_dims
from .kernel_types import (
    InputSource,
    MediaSpanRef,
    PrefetchMediaOp,
    StepBatch,
    StepEngramRef,
    StepMember,
    StepMemberPrefillExt,
)
from .schema_plan import CONSTRAINT_PLUGINS, TOOLS_CAPABILITY
from .workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
    build_kv_kind_specs,
    copy_host_mirror,
)

logger = logging.getLogger(__name__)

# Native exceptions can contain whole declarations. Only project known
# diagnostics and discard all other exception text and traceback context.
_CONSTRAINT_REASONS = {
    "grammar manager closed": "manager_closed",
    "constraint compiler unavailable": "manager_unavailable",
    "constraint admission lease expired": "lease_expired",
    "constraint has no active admission lease": "lease_missing",
    "missing owner grammar": "owner_missing",
    "constraint cursor already bound": "duplicate_binding",
    "conflicting constraint admissions": "program_conflict",
    "grammar admission lease capacity exhausted: keys": "lease_keys_full",
    "grammar admission lease capacity exhausted: bytes": "lease_bytes_full",
    "grammar compile queue full": "compile_full",
    "grammar replay queue full": "replay_full",
    "grammar install queue full": "install_full",
    "replica compile queue full": "replica_full",
    "program digest mismatch": "digest_mismatch",
    "incompatible compiled grammar": "program_incompatible",
}


def _constraint_reason(exc: Exception) -> str:
    if isinstance(exc, TimeoutError):
        return "deadline"
    if isinstance(exc, CompileLimit):
        return "compile_limit"
    if len(exc.args) == 1 and type(exc.args[0]) is str and len(exc.args[0]) <= 96:
        return _CONSTRAINT_REASONS.get(exc.args[0], "internal")
    return "internal"


class _SpecRow(NamedTuple):
    """Chained kernel input with no inline token, media or prefill payload."""

    slot: int
    input_source: InputSource
    spec_width: int
    position: int
    flags: int
    tokens_offset = tokens_len = 0
    prefill = None
    spans = ()


@dataclass(slots=True)
class _ExecutionBatch(StepBatch):
    verify_width: int | None = None
    confidence: tuple[tuple[int, int], list[int] | None] | None = None

    def feedback(self, registry, valid, results):
        if self.confidence is None:
            return b""
        idx = registry.output_ids.get(("result", CONFIDENCE_MASS_EXT_NAME))
        if idx is None:
            return b""
        words, selected = self.confidence
        ordered = None
        if selected is not None:
            ordered = [0] * len(results)
            for (i, member, _, _), k in zip(valid, selected, strict=True):
                result = results[i]
                if result.slot_ref != member.slot_ref or not (
                    result.accepted_proposals <= k <= member.spec_width
                ):
                    raise ValueError("invalid selected_k for Verify member")
                ordered[i] = k
        payload = encode_confidence_mass_payload(
            *unpack_confidence_mass_words(*words), ordered
        )
        if len(payload) > registry.table[idx - 1]["descriptor"]["max_bytes"]:
            payload = payload[:8]
        return encode_optional_ext_record(idx, payload)


_PREFILL_APPLY_OPS = None
_U64_TO_I64 = None


def _get_apply_ops_vectorized():
    global _PREFILL_APPLY_OPS
    if _PREFILL_APPLY_OPS is None:
        from .prefill import apply_ops_vectorized

        _PREFILL_APPLY_OPS = apply_ops_vectorized
    return _PREFILL_APPLY_OPS


def _get_u64_to_i64():
    global _U64_TO_I64
    if _U64_TO_I64 is None:
        from .sampling import u64_to_i64

        _U64_TO_I64 = u64_to_i64
    return _U64_TO_I64


class _DeferredMemberResults:
    """Lazy iterable that completes an async engine step only when ``finish()`` consumes it."""

    __slots__ = ("_engine", "_valid", "_pending", "_step")

    def __init__(self, engine, valid, pending, step=None) -> None:
        self._step = step
        self._engine = engine
        self._valid = valid
        self._pending = pending

    def result_extensions(self, results):
        if self._step is None or self._step.confidence is None:
            return b""
        return self._step.feedback(self._engine.registry, self._valid, results)

    def _complete(self):
        outs = self._engine.complete_step_async(self._pending)
        valid = self._valid
        if len(valid) != len(outs):
            raise ValueError("zip() argument 2 is shorter/longer than argument 1")
        return zip(valid, outs, strict=True)

    def retire_local(self, ticket):
        """TP followers consume kernel outputs without constructing wire rows."""
        for (_, m, st, _), out in self._complete():
            if out.slot != st.slot:
                raise RuntimeError(
                    f"runner result slot mismatch: expected {st.slot}, got {out.slot}"
                )
            scores = (
                [c.ScoreEntry(s.logprob, list(s.top_logprobs)) for s in out.scores]
                if out.scores else ()
            )
            commit_member(
                ticket, m, st, not out.fault and not getattr(out, "skipped", False),
                out.tokens, scores,
            )

    def __iter__(self):
        mk_res = c.StepMemberResult
        mk_score = c.ScoreEntry
        st_ok = p.MemberStatus.OK
        st_fault = p.MemberStatus.FAULT
        st_skip = p.MemberStatus.SKIPPED
        res_list = []
        append = res_list.append
        for (_, _m, st, _), out in self._complete():
            if out.slot != st.slot:
                raise RuntimeError(
                    f"runner result slot mismatch: expected {st.slot}, got {out.slot}"
                )
            if getattr(out, "skipped", False):
                status = st_skip
            elif out.fault:
                status = st_fault
            else:
                status = st_ok
            scores = (
                [mk_score(s.logprob, list(s.top_logprobs)) for s in out.scores]
                if out.scores
                else []
            )
            append(
                mk_res(
                    st.ref,
                    out.committed_pos,
                    out.accepted_drafts,
                    out.finish,
                    status,
                    out.fault or 0,
                    list(out.tokens)
                    if _m.action == p.StepAction.VERIFY
                    else out.tokens,
                    scores,
                )
            )
        return iter(res_list)

HOST_VERIFY_SCHEMA_DIGEST = hashlib.sha256(
    b"vendor.keel.host_verify:anchor-and-proposals:v1"
).hexdigest()
FUSED_SPEC_FAST_FEATURE = "vendor.keel.fused_spec_fast"
FUSED_SPEC_FAST_MAX_BATCH = 8


def fused_spec_fast_enabled() -> bool:
    """Return True when fast-tier B=1..8 single-graph FusedSpec is enabled."""
    return _env_enabled("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", default=True)


@dataclass(slots=True)
class _InflightMediaAux:
    """Tracks an asynchronous Vision encode awaiting GPU completion across ranks."""

    pending: object
    keys: dict[bytes, tuple[object, tuple[int, ...]]]
    wait_future: Future | None
    idle_held: bool = False


class _ConstraintReceipt(Future):
    """Only detached CPU work can release a ticket before worker retirement."""

    def __init__(self, cmd):
        super().__init__()
        self._cmd = cmd
        self.work = None

    def cancel_aux(self):
        if not self.cancel():
            return None
        # Each receipt owns its warm continuation or mask job. The underlying
        # schema compilation can still serve other tickets.
        work = self.work
        if work is not None:
            work.cancel()
        return c.AuxDone(
            self._cmd.ticket,
            True,
            [
                c.AuxItemResult(k.artifact_id, p.AuxItemStatus.CANCELLED, 0, 0, 0)
                for k in self._cmd.artifact_keys
            ],
        )


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = env_str(name)
    return raw.lower() not in ("0", "false", "no", "off") if raw else default


def vendor(name, scope, size, layout):
    return descriptor("vendor.deepseek_v41." + name, scope, size, layout)


def allocation_properties(device):
    from cuda.bindings import driver as cu

    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    prop.requestedHandleTypes = (
        cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    rc, size = cu.cuMemGetAllocationGranularity(
        prop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    )
    if rc or not size:
        raise RuntimeError("CUDA VMM granularity unavailable")
    attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED
    rc, supported = cu.cuDeviceGetAttribute(attr, device)
    return int(size), bool(not rc and supported)


def _init_handoff_sampling(ws, loads):
    """Restore overrides after snapshot loads, preserving snapshot-only counters."""
    signed = _get_u64_to_i64()
    if len(loads) == 1 or len({x[0] for x in loads}) != len(loads):
        for slot, _, _, _, seed, override, counter, token in loads:
            ws.rng_seed[slot].fill_(signed(seed))
            if override:
                ws.rng_counter[slot].fill_(signed(counter))
            ws.last_sampled_tokens[slot].fill_(token or 0)
            for name, value in (
                ("draft_tokens", 0), ("draft_q_stats", 0), ("draft_confidence_probs", 1)
            ):
                if (tensor := getattr(ws, name, None)) is not None:
                    tensor[slot].fill_(value)
        return

    # Put explicit counters first so one index prefix covers partial overrides.
    ordered = sorted(loads, key=lambda item: not item[5])
    n_ctr = sum(bool(item[5]) for item in ordered)
    host = torch.tensor(
        [
            [item[0] for item in ordered],
            [signed(item[4]) for item in ordered],
            [signed(item[6]) if item[5] else 0 for item in ordered],
            [item[7] or 0 for item in ordered],
        ],
        dtype=torch.int64, device="cpu",
    )
    packed = torch.empty_like(host, device=ws.rng_seed.device)
    copy_host_mirror(packed, host)
    slots, seeds, counters, tokens = packed.unbind()
    ws.rng_seed.index_copy_(0, slots, seeds)
    if n_ctr:
        ws.rng_counter.index_copy_(0, slots[:n_ctr], counters[:n_ctr])
    ws.last_sampled_tokens.index_copy_(
        0, slots, tokens.to(ws.last_sampled_tokens.dtype)
    )
    for name, value in (
        ("draft_tokens", 0), ("draft_q_stats", 0), ("draft_confidence_probs", 1)
    ):
        if (tensor := getattr(ws, name, None)) is not None:
            tensor.index_fill_(0, slots, value)


def _driver_graph_bytes(free_before, free, resident, vmm):
    vmm_resident = sum(row["resident"] for row in vmm.tag_stats().values())
    return max(0, free_before - free - max(0, resident) - vmm_resident)


class DeepSeekContract(StepEngine):
    constraint_plugins = CONSTRAINT_PLUGINS
    elastic_phases = ("P", "D")
    step_extensions = (ENGRAM,)
    trace_metric_aliases = {"engram_prepare_us": "aux_prepare_us"}

    def select(self, plan):
        super().select(plan)
        self.artifacts = {}
        self._profile_execution = self.plan["execution"]
        self._profile_roles = tuple(self.plan["roles"])
        if (
            self._profile_roles in (("produce",), ("consume",))
            and elastic_enabled(self.plan)
            and self.vmm.enabled
        ):
            # A single-role boot plan selects initial residency. The negotiated
            # execution modes and limits still bound every activation.
            self._profile_roles = ("produce", "consume")
        self._profile_generation = 0
        self._excluded_extents = {}
        self._prepared_mapping = -1
        self._inflight_constraint_aux: dict[int, Future] = {}
        self._shared_grammar_arena = None
        self._maybe_attach_shared_verify_arena()
        self._maybe_attach_shared_grammar_arena()

    def _cleanup_constraint_aux(self) -> None:
        inflight = getattr(self, "_inflight_constraint_aux", None)
        if inflight:
            for fut in list(inflight.values()):
                fut.cancel()
            inflight.clear()

    def _close_shared_grammar_arena(self) -> None:
        arena = getattr(self, "_shared_grammar_arena", None)
        if arena is not None:
            self._shared_grammar_arena = None
            if getattr(self.slots, "_arena", None) is arena:
                self.slots._arena = None
            arena.close()

    def _cleanup_media_aux(self, drain: bool = False) -> None:
        inflight = getattr(self, "_inflight_media_aux", None)
        gpu_idle = getattr(self, "_idle_gate", None)
        first_err: BaseException | None = None
        use_drain = bool(drain)
        try:
            if inflight:
                vision = None
                if hasattr(self, "_active_vision"):
                    try:
                        vision = self._active_vision()
                    except BaseException as exc:
                        if first_err is None:
                            first_err = exc
                        use_drain = False
                while inflight:
                    _, entry = inflight.popitem()
                    failed = False
                    if entry.wait_future is not None and not use_drain:
                        try:
                            entry.wait_future.cancel()
                        except BaseException as exc:
                            if first_err is None:
                                first_err = exc
                    try:
                        if use_drain and vision is not None:
                            vision.finish_prepare_batch(entry.pending, cancel=True)
                        elif vision is not None and hasattr(
                            vision, "abort_prepare_batch_local"
                        ):
                            vision.abort_prepare_batch_local(entry.pending)
                        else:
                            entry.pending.finished = True
                            if hasattr(entry.pending, "outputs"):
                                entry.pending.outputs.clear()
                    except BaseException as exc:
                        failed = True
                        if first_err is None:
                            first_err = exc
                        # Switch remaining entries to collective-free local abort.
                        use_drain = False
                        if entry.wait_future is not None:
                            with contextlib.suppress(BaseException):
                                entry.wait_future.cancel()
                        with contextlib.suppress(BaseException):
                            if vision is not None and hasattr(
                                vision, "abort_prepare_batch_local"
                            ):
                                vision.abort_prepare_batch_local(entry.pending)
                            else:
                                entry.pending.finished = True
                                if hasattr(entry.pending, "outputs"):
                                    entry.pending.outputs.clear()
                    if entry.idle_held:
                        entry.idle_held = False
                        if gpu_idle is not None:
                            try:
                                if failed or not drain:
                                    gpu_idle.__exit__(
                                        RuntimeError,
                                        RuntimeError("media_aux_cleanup"),
                                        None,
                                    )
                                else:
                                    gpu_idle.__exit__(None, None, None)
                            except BaseException as exc:
                                if first_err is None:
                                    first_err = exc
        finally:
            pool = getattr(self, "_vision_wait_pool", None)
            if pool is not None:
                self._vision_wait_pool = None
                graceful = bool(drain and first_err is None)
                try:
                    pool.shutdown(wait=graceful, cancel_futures=not graceful)
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def shutdown(self, drain: bool = True):
        self._cleanup_media_aux(drain=drain)
        self._cleanup_constraint_aux()
        self._close_shared_grammar_arena()
        return super().shutdown(drain=drain)

    def _maybe_attach_shared_grammar_arena(self) -> None:
        """Bind a TP-shared rank-0-owner SharedGrammarArena before any slots exist."""
        if not _env_enabled("KEEL_DEEPSEEK_V41_SHARED_GRAMMAR_ARENA", default=True):
            return
        tp_size = int(getattr(self, "tp_size", 1))
        if (
            tp_size <= 1
            or getattr(self, "dry_run", True)
            or getattr(self, "device", None) is None
            or self.device.type != "cuda"
        ):
            return
        cfg = getattr(self, "cfg", None)
        if (
            cfg is None
            or cfg.vocab_size % (32 * tp_size) != 0
            or self.slots._arena is not None
            or len(self.slots) != 0
        ):
            return
        from vllm.keel.runtime import tp_worker
        import torch.distributed as dist

        has_rendezvous = tp_worker._ACTIVE_WORKER_CHANNEL is not None or (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() == tp_size
        )
        if not has_rendezvous:
            return

        from vllm.keel.runtime.grammar import (
            GrammarArenaSpec,
            SharedGrammarArena,
            cuda_host_register_shm,
        )

        if self.rank == 0:
            arena = SharedGrammarArena.create_owner(
                tp_size,
                self.max_seqs,
                cfg.vocab_size,
                register=cuda_host_register_shm,
            )
            local_blob = struct.pack(
                "<Q64s", arena.spec.generation, arena.spec.name.encode("utf-8")
            )
        else:
            local_blob = b"\x00" * 72
        combined = tp_worker.tp_rendezvous_blobs(
            "keel_deepseek_v41_grammar_arena", local_blob
        )
        if self.rank > 0:
            gen, raw_name = struct.unpack_from("<Q64s", combined, 0)
            spec = GrammarArenaSpec(
                raw_name.rstrip(b"\x00").decode("utf-8"),
                gen,
                tp_size,
                self.max_seqs,
                cfg.vocab_size,
            )
            arena = SharedGrammarArena.attach_follower(
                spec, self.rank, register=cuda_host_register_shm
            )
        try:
            from vllm.keel.runtime.grammar import _fingerprint

            manager = self._ensure_grammar_manager()
            identity = _fingerprint(manager.vocab) if manager is not None else None
            arena.check_decision(0, "vocabulary", identity, timeout_s=30)
            self.slots.bind_grammar_arena(arena)
        except BaseException:
            arena.close()
            raise
        self._shared_grammar_arena = arena
        mtp_exec = getattr(self, "mtp_executor", None)
        if mtp_exec is not None:
            mtp_exec.followerless_shared_grammar = True
        verify_exec = getattr(self, "verify_executor", None)
        if verify_exec is not None:
            verify_exec.followerless_shared_grammar = True

    def _maybe_attach_shared_verify_arena(self) -> None:
        """Promote VerifyMaskRing to a TP-shared single-owner POSIX arena before capture."""
        tp_size = int(getattr(self, "tp_size", 1))
        if (
            tp_size <= 1
            or getattr(self, "dry_run", True)
            or getattr(self, "device", None) is None
            or self.device.type != "cuda"
        ):
            return
        ring = getattr(self, "_mask_ring", None)
        cfg = getattr(self, "cfg", None)
        if (
            ring is None
            or ring._shared_arena is not None
            or cfg is None
            or cfg.vocab_size % (32 * tp_size) != 0
        ):
            return
        from vllm.keel.runtime import tp_worker
        import torch.distributed as dist

        has_rendezvous = tp_worker._ACTIVE_WORKER_CHANNEL is not None or (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() == tp_size
        )
        if not has_rendezvous:
            return

        from vllm.keel.runtime.grammar import (
            SharedVerifyGrammarArena,
            VerifyGrammarArenaSpec,
            cuda_host_register_shm,
        )
        from . import ops
        from .verify_mask_ring import VerifyMaskRing

        rows = self.max_seqs * ops.MAX_VERIFY_WIDTH
        width = cfg.vocab_size // tp_size
        if self.rank == 0:
            arena = SharedVerifyGrammarArena.create_owner(
                tp_size,
                self.max_seqs,
                rows,
                cfg.vocab_size,
                register=cuda_host_register_shm,
            )
            local_blob = struct.pack(
                "<Q64s", arena.spec.generation, arena.spec.name.encode("utf-8")
            )
        else:
            local_blob = b"\x00" * 72
        combined = tp_worker.tp_rendezvous_blobs(
            "keel_deepseek_v41_verify_grammar_arena", local_blob
        )
        if self.rank > 0:
            gen, raw_name = struct.unpack_from("<Q64s", combined, 0)
            spec = VerifyGrammarArenaSpec(
                raw_name.rstrip(b"\x00").decode("utf-8"),
                gen,
                tp_size,
                self.max_seqs,
                rows,
                cfg.vocab_size,
            )
            arena = SharedVerifyGrammarArena.attach_follower(
                spec, self.rank, register=cuda_host_register_shm
            )
        try:
            tp_worker.tp_barrier("keel_deepseek_v41_verify_grammar_arena_ready")
            new_ring = VerifyMaskRing(
                self.max_seqs,
                width,
                shared_arena=arena,
                owns_shared_arena=True,
            )
        except BaseException:
            arena.close()
            raise
        ring.close()
        self._mask_ring = new_ring
        mtp_exec = getattr(self, "mtp_executor", None)
        if mtp_exec is not None:
            mtp_exec.so_mask_ring = new_ring
            mtp_exec.draft_step_seq = new_ring.sequence
        verify_exec = getattr(self, "verify_executor", None)
        if verify_exec is not None:
            verify_exec.mask_ring = new_ring

    def private_reserve(self, *, both_roles=False):
        cfg = self.cfg
        rows = self.max_batch_tokens
        width = cfg.max_spec_tokens if self.enable_draft else 0
        verify_width = cfg.max_verify_spec_tokens if self.enable_draft else 0
        tp = max(1, int(self.tp_size))
        serialized = self.vmm.enabled and not both_roles
        limits = self._role_limits if serialized else {}
        decode_rows, decode_members = limits.get("consume", (rows, self.max_seqs))
        prompt_rows, prompt_members = limits.get("produce", (rows, self.max_seqs))
        spec_rows = min(decode_rows, decode_members * (1 + verify_width))
        vocab_shard = (cfg.vocab_size + tp - 1) // tp
        # Include simultaneous live residual, HC, routed pairs, attention gathers
        # and TP-sharded FP32 logits. Count cached graph slabs separately.
        activation_per_row = (
            cfg.hidden_size * (16 + 8 * cfg.hc_mult)
            + cfg.num_experts_per_tok
            * (4 * cfg.moe_intermediate_size + 2 * cfg.hidden_size)
            + 8 * (cfg.index_topk + cfg.sliding_window)
        )
        logits = spec_rows * vocab_shard * 12
        graph = 0
        if self.enable_cuda_graph:
            buckets = sum(len(b.rows) for b in self._default_buckets())
            graph_width = max(1, width, verify_width)
            # Shared graph pool + static step buffers + CUDA driver executable metadata.
            graph = buckets * 3 * graph_width * (2400 << 10) + spec_rows * (
                cfg.hidden_size * 64 + cfg.index_topk * 16
            )
            if verify_width > width:
                # Wide host-verify adds low-batch full and trunk graph executables.
                wide_tiers = verify_width - width
                wide_buckets = sum(
                    1
                    for b in self._default_buckets()
                    if b.mode == p.ExecMode.SPEC_VERIFY
                    for r in b.rows
                    if int(r) <= 8
                )
                graph += wide_buckets * wide_tiers * 6 * (4 << 20)
            if _env_enabled("KEEL_DEEPSEEK_V41_ELASTIC_PD", default=False):
                # The bucket estimate includes the executable. Bound it from
                # below by one active Decode family (~4.54 GiB), scaling when
                # wide host-verify adds extra executable variants.
                base_floor = (4650 if serialized else 4608) << 20
                wide_floor_extra = (
                    (verify_width - width) * (256 << 20)
                    if verify_width > width
                    else 0
                )
                graph = max(graph, base_floor + wide_floor_extra)
        self._decode_graph_reserve = graph
        prefill_graph = 0
        if not self.dry_run and tp in (4, 8):
            from .stage2_graph import stage2_slab_bytes

            prefill_graph = stage2_slab_bytes(cfg, prompt_rows, tp)
        vision = (self.max_vision_cache_bytes + (2 << 30)) if self.enable_vision else 0
        activation_per_row += len(cfg.engram_layer_ids) * cfg.hidden_size * 4
        self._prefill_reserve = vision + prefill_graph
        if serialized:
            # Decode logits, graph pools and executable are live together.
            # Prefill samples the final row of each member.
            prompt_logits = min(prompt_rows, prompt_members) * vocab_shard * 12
            total = max(
                decode_rows * activation_per_row + logits + graph,
                prompt_rows * activation_per_row
                + prompt_logits
                + self._prefill_reserve,
            )
        else:
            total = rows * activation_per_row + logits + graph + self._prefill_reserve
        if tp > 1:
            total += 512 << 20
        reserve = total + max(self.scratch_reserve_bytes, total // 5)
        env_mode = os.environ.get("KEEL_DEEPSEEK_V41_INDEXER_ENVELOPE", "off").strip().lower()
        if env_mode in ("strict", "topm", "1", "2", "on", "true"):
            kv_page_bytes = sum(
                (cfg.page_tokens // cfg.layer_compress_ratio(lid))
                * (cfg.mla_bytes_per_token + cfg.index_k_bytes_per_token)
                for lid in cfg.kv_source_layer_ids
            )
            if kv_page_bytes > 0:
                if self._configured_available_kv_bytes is not None:
                    est_kv_bytes = max(0, int(self._configured_available_kv_bytes))
                elif self.device.type == "cuda":
                    free_now, _ = torch.cuda.mem_get_info(self.device.index or 0)
                    est_kv_bytes = max(0, free_now - reserve)
                else:
                    est_kv_bytes = 0
                est_kv_pages = est_kv_bytes // kv_page_bytes
                reserve += est_kv_pages * len(cfg.kv_source_layer_ids) * 265
        return reserve

    def offer(self, session_id):
        if not self._loaded:
            raise RuntimeError("weights unavailable")
        cfg = self.cfg
        memory = host_memory(self.rank)
        memory["resident_workspace_bytes"] = self.workspace.workspace_bytes()
        if self.device.type == "cuda":
            idx = self.device.index or 0
            uid = _gpu_uuid_bytes(idx) or list(
                uuid.UUID(
                    str(torch.cuda.get_device_properties(idx).uuid).removeprefix("GPU-")
                ).bytes
            )
            granularity, direct = allocation_properties(idx)
            self.retire()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(idx)
            peak = self.private_reserve()
            self._allocator_baseline = torch.cuda.memory_reserved(idx)
            self._allocator_cap = (
                self._allocator_baseline + peak - self.scratch_reserve_bytes
            )
            if self.vmm.enabled:
                # Torch counts the virtual reservations of both families.
                self._allocator_cap += min(
                    self._prefill_reserve, self._decode_graph_reserve
                )
            self._physical_bytes = total
            self._private_peak = peak
            if self.enable_vision:
                # Prepare growth can reach the full private peak on reattach.
                peak += self._min_prepare_headroom
            # Keep the unused part of the device out of the node's allocatable budget.
            if self._configured_available_kv_bytes is not None:
                peak = max(peak, free - self._configured_available_kv_bytes)
            if peak >= free or self.scratch_reserve_bytes < 0:
                raise MemoryError(
                    f"rank {self.rank} requires {peak} private bytes, free {free}"
                )
            alloc = torch.cuda.memory_allocated(idx)
            resv = self._allocator_baseline
            frag = max(0, resv - alloc)
            cuda_ctx = max(0, total - free - resv)
            ws_bytes = max(0, alloc - self._resident_weights)
            if self.rank == 0:
                g = float(1 << 30)
                logger.info(
                    f"[vram-ledger rank0 offer] total={total/g:.2f}G "
                    f"weights={self._resident_weights/g:.2f}G workspace={ws_bytes/g:.2f}G "
                    f"frag={frag/g:.2f}G cuda_ctx={cuda_ctx/g:.2f}G free={free/g:.2f}G "
                    f"decode_spec_graph={self._decode_graph_reserve/g:.2f}G "
                    f"private_reserve={peak/g:.2f}G -> kv_budget={max(0, free-peak)/g:.2f}G",
                )
            memory.update(
                gpu_uuid=uid,
                gpu_ordinal=idx,
                alloc_granularity=granularity,
                supports_gpudirect=direct,
                handle_kinds=["cuda_vmm_fd", "shared_host_memfd"],
                free_bytes=free,
                post_attach_live_peak_bytes=peak,
                resident_weights_bytes=self._resident_weights,
                resident_workspace_bytes=ws_bytes,
            )
        self.memory = memory
        self.kinds = build_kv_kind_specs(
            cfg, ranks=[memory], include_draft=self.enable_draft
        )
        if self.device.type == "cuda":
            for rank in self.kinds[-1]["ranks"]:
                rank["packing"] = "swa_c2_host_v1"
        model = self._model_id_override or "deepseek-flash"
        truncation = self.truncation_policy
        if self.prefill_late_prune_tail == 128:
            truncation = f"{truncation}-tail128"
        prefix, handoff = _compute_compat_tags(
            cfg,
            self.tp_size,
            model,
            self.enable_draft,
            self.dry_run,
            self._snapshot,
            prefill_bf16_attn_proj=self.prefill_bf16_attn_proj,
            truncation_policy=truncation,
        )
        control = hashlib.sha256()
        if self.model_path:
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "generation_config.json",
            ):
                path = Path(self.model_path) / name
                if path.is_file():
                    control.update(path.read_bytes())
        if self.reusable_frontier:
            self.kinds[-1]["schema"].update(reusable=True, format=f"swa:{handoff}")
        width = cfg.max_spec_tokens if self.enable_draft and cfg.num_draft_layers else 0
        modes = list(p.ExecMode) if width else list(p.ExecMode)[:4]
        host_enabled = width and _env_enabled(
            "KEEL_DEEPSEEK_V41_HOST_VERIFY", default=True
        )
        ex = step_execution(
            modes,
            cfg.page_tokens,
            self.max_seqs,
            self.max_batch_tokens,
            4,
            width,
            max_host_verify_width=cfg.max_verify_spec_tokens if host_enabled else None,
            max_chain_depth=4,
            device_cursor_resolution=True,
        )
        if width:
            ex["scheduling"] = dict(
                fused_max_members=8,
                promoted_width=5,
                promotion_max_members=12,
                unconditional_members=4,
                adaptive_min_members=32,
                costs=dict(
                    base_ns=13_300_000,
                    member_ns=41_000,
                    row_ns=32_000,
                    context_row_ns=2_500,
                    context_unit=131_072,
                    max_context_units=8,
                    batch_unit=64,
                    min_width=2,
                    marginal_ppm=[
                        [40000, 25000, 15000],
                        [40000, 25000, 15000],
                        [48000, 22000, 16000],
                        [55000, 42000, 32000],
                        [55000, 50000, 15000],
                    ],
                    promotion_reference_members=8,
                    promotion_ppm=49200,
                ),
            )
        extensions = (
            GENERATION
            + STEP
            + [
                vendor("reasoning", "generation", 12, "<III:starts,end,budget"),
                vendor(
                    "prefill",
                    "member",
                    24,
                    "<IIQQ:presence,reserved,late_from,seed_from",
                ),
                vendor("engram_lookback", "restore", 24, "<QI3I:end,count,ids"),
                vendor(
                    "frontier_restore",
                    "restore",
                    FRONTIER_RESTORE_BYTES,
                    FRONTIER_RESTORE_LAYOUT,
                ),
                dict(ENGRAM.descriptor),
                vendor("workspace_stats", "control", 4096, "json"),
                descriptor("vendor.keel.spec_budget_truncation", "step", 0, "v1"),
            ]
        )
        if _env_enabled("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", default=False):
            extensions.append(
                descriptor("vendor.keel.prefill_depth2", "step", 0, "v1")
            )
        if width and _env_enabled("KEEL_DEEPSEEK_V41_SPEC_DEPTH2_DRAFT", default=True):
            extensions.append(
                descriptor("vendor.keel.spec_depth2_draft", "step", 0, "v1")
            )
        engram_ctrl = getattr(self.model, "engram", None)
        engram_enabled = bool(
            engram_ctrl is not None and getattr(engram_ctrl, "enabled", False)
        )
        fused_ready = not engram_enabled
        if self._fused_engram_requested():
            # An initial offer can precede table attachment and graph preparation.
            fused_ready = self._can_advertise_fused_engram(width)
        if (
            width
            and fused_spec_fast_enabled()
            and fused_ready
            and (self.enable_cuda_graph or self.dry_run)
        ):
            extensions.append(descriptor(FUSED_SPEC_FAST_FEATURE, "step", 0, "v1"))
        if host_enabled:
            host_verify = descriptor("vendor.keel.host_verify", "step", 0, "v1")
            host_verify["schema_digest"] = HOST_VERIFY_SCHEMA_DIGEST
            extensions.append(host_verify)
        if (
            width
            and getattr(cfg, "enable_confidence_head", False)
            and confidence_head_ready(getattr(self.model, "draft", None))
        ):
            extensions.append(descriptor(ADAPTIVE_VERIFY_VW_FEATURE, "step", 0, "v1"))
            conf_mass_desc = vendor(
                "confidence_mass", "result", 528, CONFIDENCE_MASS_EXT_LAYOUT
            )
            conf_mass_desc["required"] = False
            extensions.append(conf_mass_desc)
        if self.prefill_late_prune_tail == 128:
            extensions.append(
                descriptor("vendor.keel.prefill_late_tail_128", "step", 0, "v1")
            )
        if _env_enabled("KEEL_DEEPSEEK_V41_ELASTIC_PD", default=False):
            self._elastic_session = session_id
            extensions.extend(EXTENSIONS)
        constraints = []
        if not self.dry_run and self.grammar_manager is not None:
            extensions.extend([CONSTRAINT, CONSTRAINT_COMPILE, CONSTRAINT_PREPARE])
            constraints = ["json_object", "json_schema", TOOLS_CAPABILITY]
            if constraint_pool.pool_available():
                constraints.append(constraint_pool.CAPABILITY)
            if constraint_pool.xgrammar_available():
                constraints.extend(["regex", "grammar", "structural_tag"])
        if self._should_advertise_engram_async_worker():
            extensions.extend(
                [
                    vendor(
                        "engram_async_worker",
                        "step",
                        1 << 20,
                        "<II:depth,count;i32[count,depth];i32[count]",
                    ),
                    vendor("engram_async_decode", "step", 0, "v1"),
                ]
            )
        if self.enable_vision:
            extensions.extend(
                [
                    descriptor("std.artifact_span", "member", 65536),
                    vendor(
                        "media",
                        "aux",
                        65536,
                        "encode(keys,slices,RGB8:<IIII:width,height,grid_h,grid_w)|evict(keys)",
                    ),
                ]
            )
        offer = make_offer(
            session_id,
            engine="vllm-keel-deepseek-v41",
            model=model,
            vocab=cfg.vocab_size,
            world=self.tp_size,
            synthetic=self.dry_run,
            limits=limits(
                cfg.max_position_embeddings,
                self.max_seqs,
                4,
                max(int(self.enable_vision), 16 if constraints else 0),
            ),
            execution=ex,
            memory=[memory],
            kinds=self.kinds,
            roles=["generate", "produce", "consume"],
            handles=memory["handle_kinds"],
            extensions=extensions,
            prefix=prefix,
            handoff=handoff,
            constraints=constraints,
            formats=["RGB8"] if self.enable_vision else [],
            components=["engram"] if cfg.engram_layer_ids else [],
            rng="deepseek_v41",
            identity=dict(
                weights_fingerprint=self._snapshot or prefix,
                numerical_config=f"fp8-{B1_KV_LAYOUT}-{truncation}",
                tokenizer_id=control.hexdigest(),
                control_tokens_digest=control.hexdigest(),
            ),
        )

        if EXTENSION in extensions:
            # The TP coordinator checks rank agreement. Each participant needs
            # both paged bindings and its own continuation workspace.
            offer["generation"]["exact_resume"] = (
                0 <= self.rank < self.tp_size
                and {k["id"] for k in self.kinds if k["coverage"] == "every_page"}
                == {KIND_MLA_LATENT, KIND_INDEX_K}
                and all(
                    kind["schema"]["storage"] == "fixed"
                    and [row["rank"] for row in kind["ranks"]] == [self.rank]
                    for kind in self.kinds
                )
            )
        return offer

    def prepare_rank(self, purpose):
        if not self.dry_run and "engram" in self.plan["aux"]["required_components"]:
            staged = any(
                spec.purpose == "engram-staging"
                for spec, _ in self._aux_buffers.values()
            )
            if not staged and not self._try_attach_record272_lookup():
                raise ValueError("missing required Engram storage")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            start = self._allocator_baseline
            # Each rank owns its allocator. Leave room for CUDA allocations outside PyTorch.
            if getattr(self, "_original_fraction", None) is None:
                self._original_fraction = torch.cuda.memory.get_per_process_memory_fraction(
                    self.device
                )
            if self.vmm.enabled and (
                not elastic_enabled(self.plan) or self.plan["roles"] == ["generate"]
            ):
                # Offer precedes role selection. A dual-resident plan needs
                # the sum of the families before any capture starts.
                self._private_peak = self.private_reserve(both_roles=True)
                self._allocator_cap = (
                    start + self._private_peak - self.scratch_reserve_bytes
                )
                free, _ = torch.cuda.mem_get_info(self.device)
                if self.vmm.tp_min(free) < self._private_peak:
                    raise MemoryError("insufficient memory for dual residency")
            torch.cuda.memory.set_per_process_memory_fraction(
                min(
                    self._original_fraction, self._allocator_cap / self._physical_bytes
                ),
                self.device,
            )
            free_before, _ = torch.cuda.mem_get_info(self.device)
            self._prepare_low_water = free_before
        report = self.prepare(purpose).report
        rec = super().prepare_rank(purpose)
        rec["preserved_kv"] = report.preserved_kv
        if self.device.type == "cuda":
            self.retire()
            free, _ = torch.cuda.mem_get_info(self.device)
            resident = torch.cuda.memory_reserved(self.device) - start
            external = _driver_graph_bytes(free_before, free, resident, self.vmm)
            growth = torch.cuda.max_memory_reserved(self.device) - start + external
            if self.vmm.enabled:
                growth = free_before - min(free, self._prepare_low_water)
            min_headroom = (
                self.scratch_reserve_bytes
                if purpose == p.PreparePurpose.REATTACH
                else self._min_prepare_headroom
            )
            if growth > self._private_peak or free < min_headroom:
                raise MemoryError(
                    f"rank {self.rank} peak {growth}, free {free}, "
                    f"reserve {self._private_peak}, "
                    f"min_headroom {min_headroom}"
                )
            if self.rank == 0:
                g = float(1 << 30)
                gpu_pools = [
                    pool for pool in self._attached_pools.values()
                    if pool.spec.backing.type == "cuda_device"
                ]
                reserved_va = sum(pool.spec.backing_extent for pool in gpu_pools)
                mapped = 0
                for pool in gpu_pools:
                    seg = pool.spec.segmented
                    if seg is None:
                        mapped += pool.spec.backing_extent
                    else:
                        mapped += seg.base_alloc_len
                        if pool.mapping.ext_mapped:
                            mapped += seg.ext_alloc_len
                logger.info(
                    f"[vram-ledger rank0 post-prepare] kv_mapped={mapped/g:.2f}G "
                    f"host_mapped={(rec['mapped_region_bytes']-reserved_va)/g:.2f}G "
                    f"prepare_growth={growth/g:.2f}G (torch_peak={(torch.cuda.max_memory_reserved(self.device)-start)/g:.2f}G "
                    f"driver_cg={external/g:.2f}G, reserve={self._private_peak/g:.2f}G) "
                    f"free_headroom={free/g:.2f}G",
                )
            rec.update(gpu_uuid=self.memory["gpu_uuid"], post_prepare_free_bytes=free)
        for mode, n, variant in self.cuda_graph_runner._graphs:
            rows, block, flags = _parse_precapture_variant_dims(mode, n, variant)
            context = (
                flags[0]
                if mode != p.ExecMode.SPEC_DRAFT
                and isinstance(variant, tuple)
                and flags
                and type(flags[0]) is int
                else 0
            )
            k = block if mode == p.ExecMode.SPEC_DRAFT else block - 1
            tag = int.from_bytes(
                hashlib.sha256(repr(variant).encode()).digest()[:4], "little"
            )
            rec["captured_shapes"].append(
                p.StepShape(mode, n, rows, context, k, tag).to_dict()
            )
        return rec

    def _binding_arena(self):
        arena = self.slots._arena
        if arena is None:
            arena = getattr(getattr(self, "_mask_ring", None), "_shared_arena", None)
        return arena

    def _build_slot(self, op):
        if (
            ("aux", "std.constraint_compile") not in self.registry.ids
            or not self.plan["limits"]["max_aux_tasks"]
        ):
            return super()._build_slot(op)
        st = self.slots.build(op, self, defer_matcher=True)
        if not st.constraint:
            return st

        # Agree before installation or any mapping writes. A lease can expire
        # between the Aux receipt and Acquire on just one rank.
        try:
            gm = self._ensure_grammar_manager()
            if gm is None:
                raise ValueError("constraint compiler unavailable")
            signature = gm.bind_admitted(
                st, follower=self._is_shared_grammar_follower()
            )
        except Exception as exc:
            logger.warning(
                "Constraint binding failed rank=%d ticket=%d slot=%d reason=%s",
                self.rank, self.last_ticket, st.slot, _constraint_reason(exc),
            )
            signature = None
        arena = self._binding_arena()
        if arena is not None:
            if not arena.agree_binding(self.last_ticket, st.ref, signature):
                if signature is not None:
                    logger.warning(
                        "Constraint binding failed rank=%d ticket=%d slot=%d "
                        "reason=tp_disagreement",
                        self.rank, self.last_ticket, st.slot,
                    )
                raise ValueError("constraint admission failed across ranks")
        elif signature is None:
            raise ValueError("constraint admission failed")
        return st

    def _check_op_schedule(self, ticket, ops, statuses):
        arena = self._binding_arena()
        if arena is None:
            return
        # A follower can accept a host-only schema without ever invoking its
        # compiler. Compare admission and replicated cursors before any launch.
        bound = []
        for op in ops:
            if not isinstance(op, (c.AcquireOp, c.RestoreOp)):
                continue
            st = self.slots.get(op.slot_ref.slot)
            if st is None or st.constraint is None:
                continue
            session = st.grammar_matcher
            plan = None
            if (
                session is not None and session._plan is not None
                and not session._shared_only
            ):
                plan = (
                    self._ensure_grammar_manager().plan_digest(session._plan),
                    session._state, session._stack, session.trigger_progress,
                )
            bound.append((st.ref, st.is_constraint_active(), plan))
        arena.check_decision(
            ticket, "bindings",
            ([(int(s.status), s.fault_code) for s in statuses], bound),
            timeout_s=30,
        )

    def _prepare_ops_batch(self, ops):
        self._prefetched_handoff_valid = {}
        self._pending_handoff_loads = []
        self._pending_handoff_slots = set()
        self._pending_env_rebuild_pages = []
        if self.workspace is None or not any(isinstance(op, c.RestoreOp) for op in ops):
            return
        ws = self.workspace
        if ws.swa_state_pool is None or not ws.swa_state_pool.is_cuda:
            return
        pool = self._attached_pools.get(self._pool_by_kind.get(KIND_SWA_STATE))
        if pool is not None and pool.spec.packing == "swa_c2_host_v1":
            return
        has_draft = bool(self.enable_draft and self.cfg.num_draft_layers > 0)
        saved_offsets: set[int] = set()
        to_check: list[tuple[int, int, bool, bool | None]] = []
        seen_keys: set[tuple[int, int]] = set()
        for op in ops:
            if isinstance(op, c.SaveOp):
                for t in op.targets:
                    if t.kind == KIND_SWA_STATE:
                        saved_offsets.add(t.offset)
            elif (
                isinstance(op, c.RestoreOp)
                and op.snapshots
                and len(op.snapshots) == 1
                and op.snapshots[0].kind == KIND_SWA_STATE
                and op.handoff
            ):
                off = op.snapshots[0].offset
                if off in saved_offsets or not ws.has_snapshot_slot(off):
                    continue
                key = (off, op.cursor_c)
                if key not in seen_keys:
                    seen_keys.add(key)
                    to_check.append((off, op.cursor_c, bool(op.handoff), has_draft))
        # A save can separate two restores of the same (offset, cursor).
        # Validate mutable offsets in op order against the local save event.
        if saved_offsets:
            to_check = [item for item in to_check if item[0] not in saved_offsets]
        if len(to_check) >= 2:
            results = ws.snapshot_covers_batch(to_check)
            for (off, pos, _, _), ok in zip(to_check, results):
                self._prefetched_handoff_valid[(off, pos)] = ok

    def _flush_handoff_loads(self) -> None:
        loads = getattr(self, "_pending_handoff_loads", None)
        if not loads:
            return
        ws = self.workspace
        batch_items = [
            (slot, state_slot, pos, prev)
            for slot, state_slot, pos, prev, _, _, _, _ in loads
        ]
        ws.load_slot_states_batch(batch_items)
        _init_handoff_sampling(ws, loads)
        mtp_ex = self.mtp_executor
        for slot, _, _, _, _, _, _, pending_tok in loads:
            self._slot_gpu_last_sampled[slot] = pending_tok is not None
            self._slot_gpu_draft_valid[slot] = False
            self._slot_clean[slot] = False
            if mtp_ex:
                mtp_ex.clear_slot(slot)
        loads.clear()
        self._pending_handoff_slots.clear()

    def _schedule_restore_envelope_rebuild(self, st, ws) -> None:
        if not getattr(ws, "index_k_envelopes", None):
            return
        page_tokens = int(self.cfg.page_tokens)
        n_full = int(st.position) // page_tokens if page_tokens > 0 else 0
        if n_full <= 0:
            return
        idx_pages = st.page_phys_tables.get(KIND_INDEX_K, ())
        if idx_pages:
            full_pages = [int(p) for p in idx_pages[:n_full] if int(p) >= 0]
        else:
            slot = st.slot
            n_mapped = min(n_full, int(ws._slot_idx_len[slot]))
            full_pages = (
                [int(p) for p in ws._pin_slot_pt_idx[slot, :n_mapped].tolist() if int(p) >= 0]
                if n_mapped > 0
                else []
            )
        if not full_pages:
            return
        if getattr(self, "_batching_ops", False):
            pending = getattr(self, "_pending_env_rebuild_pages", None)
            if pending is None:
                self._pending_env_rebuild_pages = list(full_pages)
            else:
                pending.extend(full_pages)
        else:
            ws.rebuild_index_k_envelopes_async(full_pages, only_invalid=True)

    def _flush_pending_envelope_rebuilds(self) -> None:
        pending = getattr(self, "_pending_env_rebuild_pages", None)
        if not pending:
            return
        ws = self.workspace
        if ws is not None and getattr(ws, "index_k_envelopes", None):
            ws.rebuild_index_k_envelopes_async(pending, only_invalid=True)
        pending.clear()

    def _finish_ops_batch(self):
        try:
            self._flush_handoff_loads()
            self._flush_pending_envelope_rebuilds()
        finally:
            self._prefetched_handoff_valid = {}

    def flush_ops(self):
        if self.pending:
            pending_handoff_slots = getattr(self, "_pending_handoff_slots", None)
            if pending_handoff_slots and any(
                op.slot_ref.slot in pending_handoff_slots for op in self.pending
            ):
                self._flush_handoff_loads()
            # Flush any queued RestoreOp envelope rebuilds before MapPages/Release ops
            # run invalidations so earlier rebuilds never race with later page recycling.
            self._flush_pending_envelope_rebuilds()
            if _get_apply_ops_vectorized()(self, self.pending):
                raise RuntimeError("device slot initialization failed")
            self.pending.clear()
        if not getattr(self, "_batching_ops", False):
            self._flush_handoff_loads()
            self._flush_pending_envelope_rebuilds()

    def validate_ref(self, ref, write):
        spec = super().validate_ref(ref, write)
        if self._excluded_extents and isinstance(ref, c.MapPagesOp):
            extent = self._excluded_extents.get(ref.region_id)
            if extent and any(extent[0] <= page < extent[1] for page in ref.pages):
                raise ValueError("excluded KV extent")
        if isinstance(ref, c.MapPagesOp):
            active = getattr(self.workspace, "active_num_pages", None)
            if active is not None and max(ref.pages, default=-1) >= active:
                raise ValueError("page outside active KV extent")
        return spec

    def pending_step_touches(self, slot):
        entry = self._pipe_pending
        return entry is not None and slot in entry[4]

    def check_cut_ready(self, ref):
        super().check_cut_ready(ref)
        slot = ref.slot
        handle = self._last_pending_handle
        if (
            handle is not None and handle.result is None and slot in handle.active_slots
            or any(slot in h.active_slots for h in self._pending_prefills)
            or slot in self._overlapped_draft_slots
            or slot in self._overlapped_fused_slots
            or slot in self._verify_invalidated_draft_slots
            or slot in self._fused_invalidated_slots
            or self._prepared_draft is not None and slot in self._prepared_draft.slots
            or slot in getattr(self, "_pending_handoff_slots", ())
        ):
            raise ValueError("unretired slot producer")
        for job in self._inflight_constraint_aux.values():
            cmd = getattr(job, "_cmd", None)
            if (cmd is not None and len(cmd.metadata) == 16
                    and self.registry.lookup(cmd.task_schema_id, "aux")
                    == "std.constraint_prepare"
                    and struct.unpack_from("<I", cmd.metadata)[0] == slot):
                raise ValueError("unretired slot mask preparation")
        ring = self._mask_ring
        if ring is None or slot not in ring._layout or ring._layout[slot][0] != ref:
            return
        from vllm.keel.runtime.grammar import RING_MASK

        slot_idx = ring.sequence & RING_MASK
        buf = ring.slots[slot_idx]
        if (ring._pending is not None or ring._staged_sequences
                or buf.published is not None and not buf.published.query()):
            raise ValueError("unretired slot mask watcher")
        for job in (ring._slot_publications[slot_idx], buf.worker, buf.retired):
            if job is not None:
                if not job.done():
                    raise ValueError("unretired slot mask watcher")
                job.result()

    def _elastic_idle(self):
        super()._elastic_idle()
        handle = self._last_pending_handle
        if handle is not None and handle.result is None:
            raise ValueError("unretired device step")
        if (self._overlapped_draft_slots or self._overlapped_fused_slots
                or self._verify_invalidated_draft_slots or self._fused_invalidated_slots
                or self._prepared_draft is not None):
            raise ValueError("unretired speculative producer")
        ring = self._mask_ring
        if ring is not None:
            if ring._pending is not None or ring._staged_sequences:
                raise ValueError("unretired verify masks")
            for parity, buf in enumerate(ring.slots):
                for job in (buf.worker, buf.retired, ring.publication,
                            ring._slot_publications[parity]):
                    if job is not None:
                        job.result(timeout=30)
                if buf.published is not None:
                    buf.published.synchronize()
            ring.acknowledge_retired()
        if getattr(self, "_pending_handoff_slots", None) or getattr(
            self, "_pending_handoff_loads", None
        ) or getattr(self, "_pending_env_rebuild_pages", None):
            raise ValueError("unretired handoff")

    def _check_cut(self, st, header):
        if (
            set(header) != {
                "version", "seed", "counter", "layout", "lookback", "c2",
                "planes", "ranges", "late_from", "seed_from", "cursor",
            }
            or type(header["version"]) is not int or header["version"] != 1
            or type(header["cursor"]) is not int or header["cursor"] != st.position
            or type(header["seed"]) is not int or type(header["counter"]) is not int
            or not isinstance(header["c2"], list)
            or len(header["c2"]) != len(self.workspace.c2_layer_ids)
            or not isinstance(header["lookback"], list)
            or len(header["lookback"]) != self.workspace.lookback_depth
            or not isinstance(header["planes"], str)
            or any(
                v is not None and (type(v) is not int or not 0 <= v <= st.prompt_len)
                for v in (header["late_from"], header["seed_from"])
            )
            or (not self.dry_run and st.position % 2 and any(
                pos != st.position - 1 for pos in header["c2"]
            ))
        ):
            raise ValueError("unsupported DEEPSEEK_V41 continuation")
        if self.cfg.engram_layer_ids:
            padding = max(0, self.workspace.lookback_depth - st.position)
            if any(
                type(token) is not int
                or (
                    token != -1 if i < padding else not 0 <= token < self.cfg.vocab_size
                )
                for i, token in enumerate(header["lookback"])
            ):
                raise ValueError("incomplete Engram lookback")

    def prepare_cut_batch(self, cuts):
        for st, _ in cuts:
            if self._slot_gpu_draft_valid[st.slot]:
                raise ValueError("unverified draft")
        for (st, meta), (sample, record) in zip(
            cuts, self.workspace.export_cuts(cuts), strict=True
        ):
            pending = st.last_sampled_token
            if st.generated and self._slot_gpu_last_sampled[st.slot]:
                if pending is not None and sample != pending:
                    raise ValueError("pending device sample mismatch")
                pending = sample
            self._check_cut(st, record)
            self._check_lookback(st, record, meta["history"])
            yield pending, record

    def pending_at_cut(self, st):
        if st.generated and self._slot_gpu_last_sampled[st.slot]:
            pending = int(self.workspace.last_sampled_tokens[st.slot])
            if st.last_sampled_token is not None and pending != st.last_sampled_token:
                raise ValueError("pending device sample mismatch")
            return pending
        return st.last_sampled_token

    def save_state(self, st, op, *, cut_meta=None):
        if cut_meta is not None:
            from .sampling import portable_draw_position

            ws = self.workspace
            if self._slot_gpu_draft_valid[st.slot]:
                raise ValueError("unverified draft")
            record = dict(
                version=1, cursor=st.position, **ws.export_cut(
                    st,
                    late_from=cut_meta.get("late_from", st.custom_state.get("late_from")),
                    seed_from=cut_meta.get("seed_from", st.custom_state.get("seed_from")),
                    protected=cut_meta.get("protected"),
                ),
                **portable_draw_position(ws, st.slot),
            )
            self._check_cut(st, record)
            if "protected" not in cut_meta:
                self._check_lookback(st, record, cut_meta["history"])
            return record
        if (
            len(op.targets) != 1
            or op.targets[0].kind != KIND_SWA_STATE
            or not (op.handoff or self.reusable_frontier)
        ):
            raise ValueError("SWA snapshot required")
        pending_handoff_slots = getattr(self, "_pending_handoff_slots", None)
        if pending_handoff_slots and (
            st.slot in pending_handoff_slots
            or any(
                item[1] == op.targets[0].offset
                for item in getattr(self, "_pending_handoff_loads", ())
            )
        ):
            self._flush_handoff_loads()
        self.workspace.save_slot_state(
            st.slot, op.targets[0].offset, op.position, sync=False, zero_unused=True
        )
        return [self.workspace.snapshot_layout.total_bytes]

    def _check_lookback(self, st, model, history):
        if self.cfg.engram_layer_ids:
            depth = self.workspace.lookback_depth
            end = st.position
            expected = [-1] * max(0, depth - end) + list(history[max(0, end - depth):end])
            if expected != model["lookback"]:
                raise ValueError("Engram lookback does not end at the consumed cursor")

    @torch.inference_mode()
    def _restore_cut(self, st, data, *, inline=False):
        from vllm.keel.runtime.constraint_device import restore_plan_cursor
        from .sampling import u64_to_i64

        ws, slot = self.workspace, st.slot
        model = data["model"]
        self._check_cut(st, model)
        if not inline:
            self._check_lookback(st, model, data["history"])
        elif self.cfg.engram_layer_ids and st.generated > 1:
            consumed = data["history"][:-1][-ws.lookback_depth:]
            if consumed and model["lookback"][-len(consumed):] != consumed:
                raise ValueError("Engram retained suffix mismatch")
        if model["seed"] != data["rng_seed"] or model["counter"] != st.rng_state:
            raise ValueError("inconsistent draw cursor")
        views, raw = ws.prepare_cut(st, model, inline=inline)
        if not self._applying_batch:
            self.retire()
        restore_workspace = ws.backup_cut(st, views)
        flags = [
            (table, table[slot]) for table in (
                self._slot_gpu_last_sampled, self._slot_gpu_draft_valid, self._slot_clean
            )
        ]
        mtp = self.mtp_executor
        if mtp is not None:
            had_q = slot in mtp._slot_has_q_logits
            had_confidence = slot in mtp.confidence_slots
            logits = mtp._slot_q_logits.get(slot)

        @torch.inference_mode()
        def rollback():
            self.retire()
            restore_workspace()
            for table, value in flags:
                table[slot] = value
            if mtp is not None:
                if had_q:
                    mtp._slot_has_q_logits.add(slot)
                if had_confidence:
                    mtp.confidence_slots.add(slot)
                if logits is not None:
                    mtp._slot_q_logits[slot] = logits
            self.retire()

        try:
            ws.install_cut(st, model, views, raw)
            ws.rng_seed[slot] = u64_to_i64(model["seed"])
            ws.rng_counter[slot] = u64_to_i64(model["counter"])
            ws.last_sampled_tokens[slot] = st.last_sampled_token or 0
            restore_plan_cursor(ws, st)
            if self.mtp_executor is not None:
                self.mtp_executor.clear_slot(slot)
            self._slot_gpu_last_sampled[slot] = bool(st.generated)
            self._slot_gpu_draft_valid[slot] = False
            self._slot_clean[slot] = False
            st.custom_state.update(
                late_from=model["late_from"], seed_from=model["seed_from"]
            )
            if ws.index_k_envelopes:
                full = max(st.position, st.protected_r) // self.cfg.page_tokens
                pages = st.page_phys_tables.get(KIND_INDEX_K, ())
                ws.rebuild_index_k_envelopes_async(
                    pages[:full], only_invalid=not inline
                )
            if not self._applying_batch:
                self.retire()
        except BaseException:
            try:
                rollback()
            except BaseException:
                self._elastic_failed = True
                raise
            raise
        if self._elastic_undo is not None:
            self._elastic_undo.callback(rollback)

    def restore_state(self, st, op, ext):
        if "portable" in ext:
            return self._restore_cut(
                st, ext["portable"], inline=ext.get("retained_only", False)
            )
        ws = self.workspace
        slot = st.slot
        prev = ()
        has_draft = bool(self.enable_draft and self.cfg.num_draft_layers > 0)
        expected_c2_mask = (1 << len(ws.c2_layer_ids)) - 1
        if self.dry_run and op.handoff and ws.c2_layer_ids:
            # Synthetic P/D uses the node's three-group Replay wire contract
            # even when a tiny checkpoint allocates fewer physical C2 sources.
            expected_c2_mask = 0b111

        # 1. Decode and validate ALL restore extensions BEFORE mutating any slot/workspace state.
        if "vendor.deepseek_v41.engram_lookback" in ext:
            end, n, *ids = struct.unpack("<QI3I", ext["vendor.deepseek_v41.engram_lookback"])
            if (
                end != op.cursor_c
                or n != min(end, 3)
                or any(i >= self.cfg.vocab_size for i in ids[:n])
            ):
                raise ValueError("inconsistent Engram cut")
            prev = tuple(ids[:n])

        fr: FrontierRestoreExt | None = None
        if "vendor.deepseek_v41.frontier_restore" in ext:
            fr = decode_frontier_restore(ext["vendor.deepseek_v41.frontier_restore"])
            validate_frontier_restore(
                fr,
                prompt_len=op.prompt_len,
                cursor_c=op.cursor_c,
                protected_r=op.protected_r,
                handoff=bool(op.handoff),
                has_snapshot=bool(op.snapshots),
                sliding_window=self.cfg.sliding_window,
                expected_c2_mask=expected_c2_mask,
                has_draft=has_draft,
            )

        deferred_handoff_load = False
        if op.snapshots:
            snap = op.snapshots[0]
            if (
                len(op.snapshots) != 1
                or snap.kind != KIND_SWA_STATE
                or not (op.handoff or self.reusable_frontier)
            ):
                raise ValueError("incomplete SWA snapshot")
            # The mover fences remote writes. Local saves use a per-offset event.
            pool = self._attached_pools.get(self._pool_by_kind.get(KIND_SWA_STATE))
            host_slot = None
            if pool is not None and pool.spec.packing == "swa_c2_host_v1":
                host_slot = pool.slot_part_memoryview(0, snap.offset)
                source = fr.source_position if fr is not None else st.position
                if not ws.snapshot_covers(
                    snap.offset, source, require_full_window=bool(op.handoff),
                    check_draft=has_draft, host_slot=host_slot,
                    check_pending=source == st.position,
                ):
                    raise ValueError("invalid host SWA snapshot")
            if fr is not None and not fr.is_handoff:
                # Cross-request frontier restore: use host-validated bounds directly via the
                # fast 1-block frontier_load_meta_c2 kernel (zero synchronous D2H header reads!).
                if st.position and self.cfg.engram_layer_ids and not prev:
                    raise ValueError("missing Engram suffix")
                if slot in getattr(self, "_pending_handoff_slots", ()):
                    self._flush_handoff_loads()
                ws.load_frontier_state(
                    slot,
                    state_slot=snap.offset,
                    early_range=(fr.early_begin, fr.early_end),
                    late_range=(fr.late_begin, fr.late_end),
                    draft_range=(fr.draft_begin, fr.draft_end),
                    copy_c2_pending=fr.has_pending_c2,
                    expected_c2_pos=(fr.restore_cursor - 1 if fr.has_pending_c2 else -1),
                    prev_tokens=prev,
                )
            else:
                # A completed transfer proves visibility, not the identity of the cut.
                if host_slot is None:
                    prefetched = getattr(self, "_prefetched_handoff_valid", None)
                    prefetched_ok = (
                        prefetched.get((snap.offset, st.position))
                        if op.handoff and prefetched
                        else None
                    )
                    if prefetched_ok is None:
                        covered = ws.snapshot_covers(
                            snap.offset,
                            st.position,
                            require_full_window=bool(op.handoff),
                            check_draft=has_draft,
                        )
                    else:
                        covered = bool(prefetched_ok)
                    if not covered:
                        raise ValueError("incomplete SWA snapshot")
                if (
                    getattr(self, "_batching_ops", False)
                    and ws.swa_state_pool is not None
                    and ws.swa_state_pool.is_cuda
                ):
                    if slot in getattr(self, "_pending_handoff_slots", ()):
                        self._flush_handoff_loads()
                    deferred_handoff_load = True
                else:
                    ws.load_slot_state(slot, snap.offset, st.position, prev_tokens=prev)
        else:
            if slot in getattr(self, "_pending_handoff_slots", ()):
                self._flush_handoff_loads()
            if st.position and self.cfg.engram_layer_ids and not prev:
                raise ValueError("missing Engram suffix")
            ws.truncate_slot(slot, st.position, prev_tokens=prev)
            if fr is not None:
                ws.swa_early_valid_begin[slot : slot + 1].fill_(fr.early_begin)
                ws.swa_early_valid_end[slot : slot + 1].fill_(fr.early_end)
                ws.swa_late_valid_begin[slot : slot + 1].fill_(fr.late_begin)
                ws.swa_late_valid_end[slot : slot + 1].fill_(fr.late_end)
                ws.swa_draft_valid_begin[slot : slot + 1].fill_(fr.draft_begin)
                ws.swa_draft_valid_end[slot : slot + 1].fill_(fr.draft_end)
                for lid in ws.c2_layer_ids:
                    ws.c2_pending_pos[lid][slot : slot + 1].fill_(-1)
                    ws.c2_pending_scratch_pos[lid][slot : slot + 1].fill_(-1)
        ws.constraint_plan_state[slot : slot + 1].fill_(-1)
        ws.constraint_plan_stack[slot : slot + 1].fill_(0)
        if op.drop_stale_mappings:
            for k, lens, counts in [
                (0, ws._slot_mla_len, ws.slot_page_counts),
                (1, ws._slot_idx_len, ws.slot_page_counts_idx),
            ]:
                n = len(st.page_phys_tables.get(k, ()))
                table, mirror, host_counts = (
                    (
                        ws.slot_page_table_mla,
                        ws._pin_slot_pt_mla,
                        ws._pin_slot_pt_counts_mla,
                    )
                    if k == 0
                    else (
                        ws.slot_page_table_idx,
                        ws._pin_slot_pt_idx,
                        ws._pin_slot_pt_counts_idx,
                    )
                )
                if k == KIND_INDEX_K and n < lens[slot] and getattr(ws, "index_k_envelopes", None):
                    dropped_pages = [
                        int(p) for p in mirror[slot, n : lens[slot]].tolist() if int(p) >= 0
                    ]
                    if dropped_pages:
                        ws.invalidate_index_k_envelopes(pages=dropped_pages)
                mirror[slot, n : lens[slot]].fill_(-1)
                table[slot, n : lens[slot]].fill_(-1)
                lens[slot] = n
                host_counts[slot] = n
                counts[slot : slot + 1].fill_(n)
            # Truncation bypasses the incremental page writer.
            ws._slot_mla_eq_idx[slot] = st.page_phys_tables.get(
                0, []
            ) == st.page_phys_tables.get(1, [])
            if hasattr(ws, "_slot_eq_counts"):
                ws._slot_eq_counts[slot] = (0, 0)
        if fr is not None and not fr.is_handoff:
            # Empty Late and Draft rings can be anchored beyond the replay
            # cursor. Carry the validated boundary into any intervening cut.
            st.custom_state["late_from"] = fr.late_from
        if deferred_handoff_load:
            set_ctr = not (op.handoff and op.snapshots and st.rng_state == 0)
            self._pending_handoff_loads.append(
                (
                    slot,
                    op.snapshots[0].offset,
                    st.position,
                    prev,
                    st.rng_stream,
                    set_ctr,
                    st.rng_state,
                    op.pending_token,
                )
            )
            self._pending_handoff_slots.add(slot)
            self._slot_gpu_last_sampled[slot] = op.pending_token is not None
            self._slot_gpu_draft_valid[slot] = False
            self._slot_clean[slot] = False
            self._schedule_restore_envelope_rebuild(st, ws)
            return
        u64_to_i64 = _get_u64_to_i64()

        ws.rng_seed[slot : slot + 1].fill_(u64_to_i64(st.rng_stream))
        if not (op.handoff and op.snapshots and st.rng_state == 0):
            ws.rng_counter[slot : slot + 1].fill_(u64_to_i64(st.rng_state))
        # The outer restore owns pending input for handoff and retry alike.
        # Fresh requests have no predecessor, regardless of snapshot contents.
        ws.last_sampled_tokens[slot : slot + 1].fill_(op.pending_token or 0)
        self._slot_gpu_last_sampled[slot] = op.pending_token is not None
        self._slot_gpu_draft_valid[slot] = False
        self._slot_clean[slot] = False
        if hasattr(ws, "draft_tokens"):
            ws.draft_tokens[slot].zero_()
        if hasattr(ws, "draft_q_stats"):
            ws.draft_q_stats[slot].zero_()
        if hasattr(ws, "draft_confidence_probs"):
            ws.draft_confidence_probs[slot].fill_(1.0)
        if self.mtp_executor:
            self.mtp_executor.clear_slot(slot)
        self._schedule_restore_envelope_rebuild(st, ws)

    def _member(self, m, batch):
        m, st, ext = self._validate_member_core(m, batch, replace_pos=False)
        # Attention may read the whole restored prefix, including pages
        # before this chunk's first write.
        prefix = (st.position + self.page_tokens - 1) // self.page_tokens
        if prefix > st._fast_rw_pages:
            for kind in self._page_kinds_tuple:
                st.mappings.check_access(kind, 0, prefix, prefix)
        action = m.action
        if not ext and action != p.StepAction.PREFILL:
            if action == p.StepAction.VERIFY:
                source = (
                    InputSource.TOKENS
                    if m.chained is None
                    else InputSource.USE_DRAFT_BUFFER
                )
            elif m.chained is not None or action == p.StepAction.DECODE:
                source = InputSource.USE_LAST_SAMPLED
            else:
                source = InputSource.TOKENS
            flags = m.flags | (p.MEMBER_FLAG_SCORES if st.logprobs is not None else 0)
            if (
                m.chained is not None and not m.tokens_offset
                and action in (p.StepAction.DRAFT, p.StepAction.VERIFY)
            ):
                row = _SpecRow(st.slot, source, m.spec_width, st.position, flags)
                return m, st, row
            return (
                m,
                st,
                StepMember(
                    st.slot,
                    source,
                    m.spec_width,
                    st.position,
                    flags,
                    m.tokens_offset,
                    0 if source == InputSource.USE_LAST_SAMPLED else m.tokens_len,
                    None,
                    (),
                ),
            )
        late = seed = None
        if "vendor.deepseek_v41.prefill" in ext:
            flags_pf, res, a, b = struct.unpack("<IIQQ", ext["vendor.deepseek_v41.prefill"])
            if (
                flags_pf & ~3
                or res
                or action != p.StepAction.PREFILL
                or max(a, b) > st.prompt_len
            ):
                raise ValueError("invalid prefill boundary")
            late = a if flags_pf & 1 else None
            seed = b if flags_pf & 2 else None
        elif action == p.StepAction.PREFILL:
            late = st.custom_state.get("late_from")
            seed = st.custom_state.get("seed_from")
        spans: tuple[MediaSpanRef, ...] = ()
        if "std.artifact_span" in ext:
            if action != p.StepAction.PREFILL:
                raise ValueError("artifact outside prompt")
            span_list: list[MediaSpanRef] = []
            for span in c.decode_std_artifact_spans(ext["std.artifact_span"]):
                if (
                    span.token_len != span.row_len
                    or span.token_offset + span.token_len > m.tokens_len
                ):
                    raise ValueError("bad artifact window")
                span_list.append(
                    MediaSpanRef(
                        span.artifact_id,
                        span.token_offset,
                        span.token_len,
                        span.row_offset,
                    )
                )
            spans = tuple(span_list)
        pf = (
            StepMemberPrefillExt(late, seed, m.protected_prefix_end)
            if action == p.StepAction.PREFILL
            else None
        )
        source = (
            InputSource.TOKENS
            if (action == p.StepAction.VERIFY and m.chained is None)
            else InputSource.USE_DRAFT_BUFFER
            if action == p.StepAction.VERIFY
            else InputSource.USE_LAST_SAMPLED
            if m.chained or action == p.StepAction.DECODE
            else InputSource.TOKENS
        )
        flags = m.flags | (p.MEMBER_FLAG_SCORES if st.logprobs is not None else 0)
        return (
            m,
            st,
            StepMember(
                st.slot,
                source,
                m.spec_width,
                st.position,
                flags,
                m.tokens_offset,
                0 if source == InputSource.USE_LAST_SAMPLED else m.tokens_len,
                pf,
                spans,
            ),
        )

    def result_extension_budget(self, batch):
        if (
            batch.shape.spec_width
            and batch.shape.mode in (p.ExecMode.SPEC_VERIFY, p.ExecMode.DECODE)
            and ("result", CONFIDENCE_MASS_EXT_NAME) in self.registry.output_ids
        ):
            return c.ext_encoded_record_len(min(528, 8 + len(batch.members)))
        return 0

    def execute_members(self, batch, ext, valid, writes):
        step = _ExecutionBatch(
            batch.shape.mode,
            members=[x[-1] for x in valid],
            tokens=batch.tokens,
            verify_width=batch.verify_width,
        )
        if ext:
            if "vendor.deepseek_v41.engram" in ext:
                fmt, buf, gen, layers, cols, dim, n, res, off, size, mask, masklen = (
                    struct.unpack("<8I4Q", ext["vendor.deepseek_v41.engram"])
                )
                ref = StepEngramRef(
                    fmt, buf, layers, cols, dim, n, off, size, mask, masklen
                )
                if (
                    res
                    or size != layers * cols * n * ref.bytes_per_head()
                    or masklen != n
                    or len(valid) != len(batch.members)
                ):
                    raise ValueError("invalid Engram shape")
                for start, length in [(off, size), (mask, masklen)]:
                    self.buffer(c.BufferSlice(buf, gen, start, length), "engram-staging")
                step.engram = ref
            if "vendor.deepseek_v41.engram_async_worker" in ext:
                if step.mode != p.ExecMode.SPEC_VERIFY and not (
                    step.mode == p.ExecMode.DECODE
                    and ("step", "vendor.deepseek_v41.engram_async_decode") in self.registry.ids
                ):
                    raise ValueError("worker lookup not negotiated for this step mode")
                raw = ext["vendor.deepseek_v41.engram_async_worker"]
                depth, n = struct.unpack_from("<II", raw)
                if (
                    depth != 3
                    or n != len(batch.members)
                    or len(raw) != 8 + 16 * n
                    or step.engram
                ):
                    raise ValueError("invalid async lookup")
                ids = np.frombuffer(raw, dtype="<i4", offset=8)
                lookback = ids[: 3 * n].reshape(n, 3)
                first = ids[3 * n :]
                if len(valid) != n:
                    indices = [x[0] for x in valid]
                    lookback, first = lookback[indices], first[indices]
                step.lookup = depth, lookback, first
        self._flush_pending_envelope_rebuilds()
        if self.workspace is not None:
            self.workspace.wait_pending_envelope_rebuild()
        pending = self.submit_step_async(step)
        return self._finish_members(valid, pending, step)

    def _finish_members(self, valid, pending, step=None):
        return _DeferredMemberResults(self, valid, pending, step)

    def run_batch(self, submit):
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is None:
            return super().run_batch(submit)
        with gpu_idle:
            return super().run_batch(submit)

    def run_batches_raw_pipelined(self, raw, *, tracer=None):
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is None:
            return super().run_batches_raw_pipelined(raw, tracer=tracer)
        with gpu_idle:
            return super().run_batches_raw_pipelined(raw, tracer=tracer)

    def _constraint_aux_done(
        self, cmd, status, fault_code: int = 0, flags: int = 0
    ):
        return c.AuxDone(
            cmd.ticket,
            True,
            [
                c.AuxItemResult(k.artifact_id, status, fault_code, 0, 0, flags=flags)
                for k in cmd.artifact_keys
            ],
        )

    def _is_shared_grammar_follower(self) -> bool:
        arena = getattr(self.slots, "_arena", None)
        return arena is not None and arena.rank > 0

    def _is_shared_grammar_owner(self) -> bool:
        arena = getattr(self.slots, "_arena", None)
        return arena is not None and arena.rank == 0 and arena.spec.tp_size > 1

    def prefetch_replica(self, raw_constraint: bytes):
        """Link a replica Plan on the local compiler pool."""
        if not self._is_shared_grammar_follower():
            raise RuntimeError("replica grammar arena unavailable")
        source = None
        if raw_constraint.startswith(constraint_pool.MAGIC):
            # Legacy replica frames start with a standard constraint format.
            supported = self.plan["generation"]["supports_constraints"]
            if len(raw_constraint) < 5 or constraint_pool.CAPABILITY not in supported:
                raise ValueError("invalid replica program frame")
            size = raw_constraint[4]
            source = constraint_pool.ProgramSource.decode(raw_constraint[5 : 5 + size])
            raw_constraint = raw_constraint[5 + size :]
        constraint = _decode_constraint(
            raw_constraint,
            self.plan["identity"]["vocab_size"],
            self.plan["generation"]["supports_constraints"],
            self.constraint_plugins,
        )
        gm = self._ensure_grammar_manager()
        if gm is None:
            raise RuntimeError("replica grammar manager unavailable")
        if source is not None:
            return gm.prefetch_constraint_warm_status(
                constraint, source=source, follower=True
            )
        return gm.prefetch_device_plan(constraint)

    def _start_constraint_compile(self, cmd, replica_submit=None) -> Future:
        from vllm.keel.runtime.constraint_plan import Plan

        done_fut = _ConstraintReceipt(cmd)
        try:
            if (
                len(cmd.artifact_keys) != 1
                or cmd.input_slices
                or cmd.output_grants
                or cmd.ext
                or not 8 <= len(cmd.metadata) <= CONSTRAINT_COMPILE["max_bytes"]
            ):
                raise ValueError("invalid constraint_compile aux layout")
            replay_count, size = struct.unpack_from("<II", cmd.metadata, 0)
            start = 8 + 4 * replay_count
            if replay_count > 16 or len(cmd.metadata) < start + size:
                raise ValueError("invalid constraint_compile header")
            replay_tokens = (
                struct.unpack_from(f"<{replay_count}I", cmd.metadata, 8)
                if replay_count
                else ()
            )
            raw_constraint = cmd.metadata[start + size :]
            locator = cmd.metadata[start : start + size]
            source = constraint_pool.ProgramSource.decode(locator) if size else None
            vocab = self.plan["identity"]["vocab_size"]
            supported = self.plan["generation"]["supports_constraints"]
            if source and constraint_pool.CAPABILITY not in supported:
                raise ValueError("unnegotiated program locator")
            if any(token >= vocab for token in replay_tokens):
                raise ValueError("invalid replay token")
            constraint = _decode_constraint(
                raw_constraint, vocab, supported, self.constraint_plugins
            )
            gm = self._ensure_grammar_manager()
            if gm is None:
                raise ValueError("constraint compiler unavailable")
            follower = self._is_shared_grammar_follower()
            peers = []
            if source:
                if not follower and replica_submit is not None:
                    peers = replica_submit(
                        constraint_pool.MAGIC + bytes([size]) + locator + raw_constraint
                    )
                work = gm.prefetch_constraint_warm_status(
                    constraint, () if follower else replay_tokens,
                    source=source, follower=follower,
                )
            elif follower:
                work = gm.prefetch_device_plan(constraint)
                if work is None:
                    done_fut.set_result(self._constraint_aux_done(cmd, p.AuxItemStatus.OK))
                    return done_fut
            else:
                if replica_submit is not None:
                    peers = replica_submit(raw_constraint)
                work = gm.prefetch_constraint_warm_status(constraint, replay_tokens)
        except Exception as exc:
            logger.warning(
                "Constraint compile rejected rank=%s ticket=%s reason=%s",
                self.rank, cmd.ticket, _constraint_reason(exc),
            )
            done_fut.set_result(
                self._constraint_aux_done(
                    cmd, p.AuxItemStatus.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            )
            return done_fut

        remaining = 1 + len(peers)
        lock = threading.Lock()
        flags = 0

        def finish(error: bool, local_flags: int = 0) -> None:
            nonlocal remaining, flags
            with lock:
                if not remaining:
                    return
                flags |= local_flags
                remaining = 0 if error else remaining - 1
                if remaining:
                    return
            done_fut.work = None
            if not done_fut.set_running_or_notify_cancel():
                return
            if error:
                result = self._constraint_aux_done(
                    cmd, p.AuxItemStatus.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            else:
                result = self._constraint_aux_done(cmd, p.AuxItemStatus.OK, 0, flags)
            done_fut.set_result(result)

        def on_complete(future: Future) -> None:
            local_flags = 0
            try:
                value = future.result()
                if not follower and future is done_fut.work:
                    compiled, in_self_loop = value
                    if not isinstance(compiled, Plan):
                        local_flags = sc.CONSTRAINT_FLAGS_HOST_CURSOR
                        if in_self_loop:
                            local_flags |= sc.CONSTRAINT_FLAGS_IN_SELF_LOOP
                error = False
            except Exception as exc:
                error = True
                if not done_fut.done():
                    logger.warning(
                        "Constraint compile failed rank=%s ticket=%s reason=%s",
                        self.rank, cmd.ticket, _constraint_reason(exc),
                    )
            finish(error, local_flags)

        if not follower:
            done_fut.work = work
        for job in [*peers, work]:
            job.add_done_callback(on_complete)
        timeout = gm.timeout_for(constraint["type"])
        watch_compile(done_fut, timeout, lambda: finish(True))
        return done_fut

    def _start_constraint_prepare(self, cmd) -> Future:
        done_fut = _ConstraintReceipt(cmd)
        try:
            if (
                len(cmd.artifact_keys) != 1
                or cmd.input_slices
                or cmd.output_grants
                or cmd.ext
                or len(cmd.metadata) != 16
            ):
                raise ValueError("invalid constraint_prepare aux layout")
            slot, slot_gen, committed_pos = struct.unpack("<IIQ", cmd.metadata)
            if self._is_shared_grammar_follower():
                done_fut.set_result(self._constraint_aux_done(cmd, p.AuxItemStatus.OK))
                return done_fut
            st = self.slots.get(slot)
            if (
                st is None
                or st.position != committed_pos
                or (slot_gen and (st.ref is None or st.ref.generation != slot_gen))
                or st.frozen or st.staged_inactive
                or st.grammar_matcher is None
                or st.grammar_matcher.is_terminated()
                or not st.grammar_matcher.is_constrained()
            ):
                done_fut.set_result(self._constraint_aux_done(cmd, p.AuxItemStatus.OK))
                return done_fut
            gm = self._ensure_grammar_manager()
            if gm is None:
                done_fut.set_result(self._constraint_aux_done(cmd, p.AuxItemStatus.OK))
                return done_fut
            matcher = st.grammar_matcher
            expected_epoch = matcher.state_epoch
            work = gm.submit_prepare_mask(matcher, expected_epoch)
        except Exception as exc:
            logger.warning(
                "Constraint prepare rejected rank=%s ticket=%s reason=%s",
                self.rank, cmd.ticket, _constraint_reason(exc),
            )
            done_fut.set_result(
                self._constraint_aux_done(
                    cmd, p.AuxItemStatus.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                )
            )
            return done_fut

        def on_complete(f: Future) -> None:
            done_fut.work = None
            if not done_fut.set_running_or_notify_cancel():
                return
            try:
                prepared = bool(f.result())
                flags = (
                    sc.CONSTRAINT_FLAGS_IN_SELF_LOOP
                    if (prepared and matcher.is_in_self_loop(expected_epoch))
                    else 0
                )
                done_fut.set_result(
                    self._constraint_aux_done(cmd, p.AuxItemStatus.OK, 0, flags)
                )
            except Exception as exc:
                logger.warning(
                    "Constraint prepare failed rank=%s ticket=%s reason=%s",
                    self.rank, cmd.ticket, _constraint_reason(exc),
                )
                done_fut.set_result(
                    self._constraint_aux_done(
                        cmd, p.AuxItemStatus.FAILED, sc.FAULT_CODE_INVALID_ARGUMENT
                    )
                )

        done_fut.work = work
        work.add_done_callback(on_complete)
        return done_fut

    def submit_aux_async(self, cmd, cancelled=False, *, replica_submit=None) -> Future | None:
        """Start CPU-only constraint aux tasks off the event loop without GPU sync."""
        task = self.registry.lookup(cmd.task_schema_id, "aux")
        if task not in (
            "std.constraint_compile",
            "std.constraint_prepare",
        ):
            return None
        if cancelled:
            done: Future = Future()
            done.set_result(super().run_aux(cmd, True))
            return done
        if task == "std.constraint_compile":
            return self._start_constraint_compile(cmd, replica_submit)
        return self._start_constraint_prepare(cmd)

    def run_aux(self, cmd, cancelled=False, *, kickoff=False):
        task = self.registry.lookup(cmd.task_schema_id, "aux")
        if task in (
            "std.constraint_compile",
            "std.constraint_prepare",
        ):
            # Without an artifact there is no per-item result for the owner
            # to publish. Every rank can reject the empty command locally.
            if not cmd.artifact_keys:
                return super().run_aux(cmd, cancelled)
            inflight = getattr(self, "_inflight_constraint_aux", None)
            if inflight is None:
                inflight = self._inflight_constraint_aux = {}
            if cancelled:
                fut = inflight.pop(cmd.ticket, None)
                if isinstance(fut, _ConstraintReceipt):
                    fut.cancel_aux()
                elif fut is not None:
                    fut.cancel()
                return super().run_aux(cmd, True)
            if cmd.flags == 1:
                # Non-blocking kick-off for TP multi-rank coordination.
                if cmd.ticket not in inflight and (
                    task == "std.constraint_compile" or not self._is_shared_grammar_follower()
                ):
                    inflight[cmd.ticket] = self.submit_aux_async(cmd, False)
                return self._constraint_aux_done(cmd, p.AuxItemStatus.OK)
            if self._is_shared_grammar_follower():
                local = inflight.pop(cmd.ticket, None)
                if task == "std.constraint_compile" and local is None:
                    local = self.submit_aux_async(cmd, False)
                status_i, fault_i, flags_i = self.slots._arena.wait_aux_result(
                    cmd.ticket
                )
                if local is not None:
                    result = local.result()
                    if result.items[0].status != p.AuxItemStatus.OK:
                        return result
                return self._constraint_aux_done(
                    cmd, p.AuxItemStatus(status_i), fault_i, flags_i
                )
            try:
                fut = inflight.pop(cmd.ticket, None)
                if fut is None:
                    fut = self.submit_aux_async(cmd, False)
                done = fut.result()
            except BaseException:
                if self._is_shared_grammar_owner():
                    self.slots._arena.abort()
                raise
            if self._is_shared_grammar_owner():
                if done.items:
                    item = done.items[0]
                    self.slots._arena.publish_aux_result(
                        cmd.ticket,
                        int(item.status),
                        int(item.fault_code),
                        int(item.flags),
                    )
                else:
                    self.slots._arena.abort()
            return done
        gpu_idle = getattr(self, "_idle_gate", None)
        if gpu_idle is None:
            return self._run_aux_inner(cmd, cancelled=cancelled, kickoff=kickoff)
        gpu_idle.__enter__()
        try:
            res = self._run_aux_inner(cmd, cancelled=cancelled, kickoff=kickoff)
        except BaseException as exc:
            with contextlib.suppress(BaseException):
                gpu_idle.__exit__(type(exc), exc, exc.__traceback__)
            raise
        gpu_idle.__exit__(None, None, None)
        return res

    def _run_aux_inner(self, cmd, cancelled=False, *, kickoff=False):
        inflight = getattr(self, "_inflight_media_aux", None)
        if inflight is None:
            inflight = self._inflight_media_aux = {}
        vision = self._active_vision()
        if not kickoff and cmd.ticket in inflight:
            entry = inflight.pop(cmd.ticket)
            gpu_idle = getattr(self, "_idle_gate", None)
            first_exc: BaseException | None = None
            try:
                if vision is None:
                    raise RuntimeError("vision tower unavailable")
                vision.finish_prepare_batch(entry.pending, cancel=cancelled)
            except BaseException as exc:
                first_exc = exc
                if not entry.pending.finished:
                    with contextlib.suppress(BaseException):
                        if vision is not None and hasattr(
                            vision, "abort_prepare_batch_local"
                        ):
                            vision.abort_prepare_batch_local(entry.pending)
                        else:
                            entry.pending.finished = True
                            if hasattr(entry.pending, "outputs"):
                                entry.pending.outputs.clear()
                logging.getLogger(__name__).exception(
                    "Vision completion failed rank=%s ticket=%s images=%s",
                    self.rank, cmd.ticket, len(cmd.artifact_keys),
                )
                raise
            finally:
                if entry.idle_held:
                    entry.idle_held = False
                    if gpu_idle is not None:
                        if first_exc is not None:
                            with contextlib.suppress(BaseException):
                                gpu_idle.__exit__(
                                    type(first_exc),
                                    first_exc,
                                    first_exc.__traceback__,
                                )
                        else:
                            gpu_idle.__exit__(None, None, None)
            if cancelled:
                return super().run_aux(cmd, True)
            self.artifacts.update(entry.keys)
            return c.AuxDone(
                cmd.ticket,
                True,
                [
                    c.AuxItemResult(k.artifact_id, p.AuxItemStatus.OK, 0, 0, 0)
                    for k in cmd.artifact_keys
                ],
            )
        if cancelled:
            return super().run_aux(cmd, True)
        task = self.registry.lookup(cmd.task_schema_id, "aux")
        try:
            if (
                not vision
                or task != "vendor.deepseek_v41.media"
                or not cmd.artifact_keys
                or cmd.flags
                or cmd.output_grants
                or len(cmd.metadata) > 65536
            ):
                raise ValueError("unsupported vision task")
            # Encode has one slice and one RGB8 descriptor per key. Evict has keys only.
            if cmd.input_slices:
                items = []
                new_keys: dict[bytes, tuple[object, tuple[int, ...]]] = {}
                media_phase = (
                    vision.tp_phase_for_media("media descriptors")
                    if hasattr(vision, "tp_phase_for_media")
                    else self.vmm.tp_phase("media descriptors")
                )
                with media_phase:
                    known = dict(self.artifacts)
                    for pending_entry in inflight.values():
                        known.update(pending_entry.keys)
                    for key, s, dims in zip(
                        cmd.artifact_keys,
                        cmd.input_slices,
                        struct.iter_unpack("<IIII", cmd.metadata),
                        strict=True,
                    ):
                        if (
                            known.setdefault(key.artifact_id, (key, dims))
                            != (key, dims)
                        ):
                            raise ValueError("artifact identity conflict")
                        if s.byte_len != 3 * dims[0] * dims[1]:
                            raise ValueError("RGB8 extent")
                        new_keys[key.artifact_id] = (key, dims)
                        items.append(
                            (
                                PrefetchMediaOp(
                                    key.artifact_id,
                                    s.buffer_id,
                                    s.offset,
                                    s.byte_len,
                                    *dims,
                                ),
                                self.buffer(s, "media-input"),
                            )
                        )
                pending = vision.start_prepare_batch(items, async_stream=kickoff)
                if pending is not None:
                    wait_future: Future | None = None
                    gpu_idle = getattr(self, "_idle_gate", None)
                    idle_held = False
                    try:
                        if self.rank == 0:
                            pool = getattr(self, "_vision_wait_pool", None)
                            if pool is None:
                                pool = self._vision_wait_pool = ThreadPoolExecutor(
                                    max_workers=1,
                                    thread_name_prefix="keel-vision-wait",
                                )
                            wait_future = pool.submit(pending.wait_ready)
                        if gpu_idle is not None:
                            gpu_idle.__enter__()
                            idle_held = True
                        inflight[cmd.ticket] = _InflightMediaAux(
                            pending=pending,
                            keys=new_keys,
                            wait_future=wait_future,
                            idle_held=idle_held,
                        )
                    except BaseException:
                        if wait_future is not None:
                            with contextlib.suppress(BaseException):
                                wait_future.cancel()
                        if idle_held and gpu_idle is not None:
                            with contextlib.suppress(BaseException):
                                gpu_idle.__exit__(
                                    RuntimeError,
                                    RuntimeError("media_aux_kickoff_failed"),
                                    None,
                                )
                        with contextlib.suppress(BaseException):
                            if hasattr(vision, "abort_prepare_batch_local"):
                                vision.abort_prepare_batch_local(pending)
                            else:
                                pending.finished = True
                                if hasattr(pending, "outputs"):
                                    pending.outputs.clear()
                        raise
                    return c.AuxDone(
                        cmd.ticket,
                        False,
                        [
                            c.AuxItemResult(k.artifact_id, p.AuxItemStatus.OK, 0, 0, 0)
                            for k in cmd.artifact_keys
                        ],
                    )
                self.artifacts.update(new_keys)
                status = p.AuxItemStatus.OK
            elif not cmd.metadata:
                if any(
                    key.artifact_id in self.artifacts
                    and self.artifacts[key.artifact_id][0] != key
                    for key in cmd.artifact_keys
                ):
                    raise ValueError("artifact identity conflict")
                for key in cmd.artifact_keys:
                    vision.evict_media(key.artifact_id)
                    self.artifacts.pop(key.artifact_id, None)
                status = p.AuxItemStatus.EVICTED
            else:
                raise ValueError("invalid vision task")
        except (ValueError, KeyError, struct.error):
            logging.getLogger(__name__).exception(
                "Vision rejected rank=%s ticket=%s images=%s",
                self.rank, cmd.ticket, len(cmd.artifact_keys),
            )
            return super().run_aux(cmd)
        except Exception:
            logging.getLogger(__name__).exception(
                "Vision execution failed rank=%s ticket=%s images=%s",
                self.rank, cmd.ticket, len(cmd.artifact_keys),
            )
            raise
        return c.AuxDone(
            cmd.ticket,
            True,
            [
                c.AuxItemResult(k.artifact_id, status, 0, 0, 0)
                for k in cmd.artifact_keys
            ],
        )

    def record_save_ops(self):
        device = self.workspace.device if self.workspace is not None else self.device
        if device.type != "cuda":
            return None
        # An ops-only ticket can release pages to the mover at ACK without
        # ever entering execute_members. Fence helper reads in that ACK too.
        if self.workspace is not None:
            self.workspace.wait_pending_envelope_rebuild()
        evs = getattr(self, "_save_op_events", None)
        if evs is None:
            evs = tuple(torch.cuda.Event() for _ in range(16))
            self._save_op_events = evs
            self._save_op_ev_idx = 0
        idx = self._save_op_ev_idx & 15
        self._save_op_ev_idx = (idx + 1) & 15
        ev = evs[idx]
        ev.record(torch.cuda.current_stream(device))
        return ev

    def sync_save_ops(self, token):
        if token is not None:
            token.synchronize()
        else:
            self.retire()

    def retire(self):
        device = self.workspace.device if self.workspace is not None else self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
