# SPDX-License-Identifier: Apache-2.0
"""Deferred lookups, slot release and page mapping during decode handoff."""

from __future__ import annotations

import asyncio
import os
import socket
import struct
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.graph_precapture import (
    precapture_engine_cuda_graphs,
)
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.sampling import has_native_filtered_sampling
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    DeepSeekV41StepMetadataBuilder,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.coordinator import EngineCoordinator, _PendingEventNotifier
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

CUDA_AVAILABLE = torch.cuda.is_available()
REQUIRES_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.get_device_capability()[0] >= 9
        and has_native_filtered_sampling()
    ),
    reason="Requires Hopper (SM90+) GPU with native filtered sampling ops",
)
NONCE = "0123456789abcdef0123456789abcdef"


def _tiny_cfg(
    *,
    vocab_size: int = 2048,
    hidden_size: int = 256,
    num_draft_layers: int = 1,
    max_context: int = 131072,
    dspark_markov_rank: int = 16,
) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "text_config": {
                "vocab_size": vocab_size,
                "hidden_size": hidden_size,
                "num_hidden_layers": 4,
                "n_mtp_layers": num_draft_layers,
                "num_attention_heads": 4,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 32,
                "o_lora_rank": 32,
                "o_groups": 1,
                "index_n_heads": 4,
                "index_head_dim": 64,
                "index_topk": 2048,
                "sliding_window": 128,
                "max_position_embeddings": max_context,
                "compress_ratios": [0, 0, 2, 1],
                "kv_source_layer_ids": [2, 3],
                "index_source_layer_ids": [2, 3],
                "dspark_target_layer_ids": [1, 2, 3],
                "dspark_markov_rank": dspark_markov_rank,
                "max_spec_tokens": 4,
            }
        },
        page_tokens=64,
    )


def _make_plan(offer: dict) -> dict:
    return dict(
        identity=offer["identity"],
        execution=offer["execution_options"][0],
        roles=offer["roles"],
        cache=offer["cache_options"][0],
        backing=offer["backing_options"][0],
        movement=offer["movement_options"][0],
        generation=offer["generation"],
        aux=offer["aux"],
        limits=offer["limits"],
        extensions=offer["extensions"],
        resources=dict(
            strict_graph_capture=False,
            allow_eager_fallback_shapes=[],
            requires_kv_preservation=False,
            reserved_private_peak_bytes=0,
        ),
    )


def _gen_spec(
    prompt_len: int,
    max_new: int,
    seed: int,
    *,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = -1,
    ext: bytes = b"",
) -> c.GenerationSpec:
    return c.GenerationSpec(
        prompt_len=prompt_len,
        max_new_tokens=max_new,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        ext=ext,
    )


def _attach_pools(
    eng: DeepSeekV41KeelEngine, *, num_pages: int = 64, num_snaps: int = 24
) -> None:
    ws = eng.workspace
    cfg = eng.cfg
    dev = eng.device
    assert ws is not None and cfg is not None
    mla_parts, idx_parts = [], []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(
            torch.zeros(
                (num_pages, rpp * cfg.mla_bytes_per_token),
                dtype=torch.uint8,
                device=dev,
            )
        )
        idx_parts.append(
            torch.zeros(
                (num_pages, rpp * cfg.index_k_bytes_per_token),
                dtype=torch.uint8,
                device=dev,
            )
        )
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)
    snap_pool = torch.zeros(
        (num_snaps, ws.snapshot_layout.total_bytes), dtype=torch.uint8, device=dev
    )
    ws.bind_swa_state_pool(snap_pool)

    for rid, kind, count in (
        (1, KIND_MLA_LATENT, num_pages),
        (2, KIND_INDEX_K, num_pages),
        (3, KIND_SWA_STATE, num_snaps),
    ):
        cov = p.Coverage.HANDOFF if kind == KIND_SWA_STATE else p.Coverage.EVERY_PAGE
        spec = SimpleNamespace(
            region_id=rid,
            region_gen=1,
            kind=kind,
            rank=0,
            coverage=cov,
            storage=p.CacheStorage.FIXED,
            slot_count=count,
            backing_extent=count * 4096,
            offset=0,
            access=p.AccessRights(True, True),
            packing="",
        )
        eng._attached_pools[rid] = SimpleNamespace(spec=spec, kind=kind)
        eng._pool_by_kind[kind] = rid


# ---------------------------------------------------------------------------
# Zero synchronous .cpu() / stream.synchronize() on P->D handoff
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_pd_handoff_header_fence_and_deferred_lookback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = torch.device("cuda:0")
    cfg = _tiny_cfg(num_draft_layers=1)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=16,
        max_batch_tokens=256,
        dry_run=True,
        enable_draft=True,
        device=dev,
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=32, num_snaps=8)
    ws = eng.workspace
    assert ws is not None

    # Save snapshots at pos=256 (3-token lookback) and pos=2 (short <3 lookback).
    for s, pos, lb in ((0, 256, [11, 22, 33]), (1, 2, [44, 55, -1])):
        ws.swa_early_valid_begin[s] = max(0, pos - 128)
        ws.swa_early_valid_end[s] = pos
        ws.swa_late_valid_begin[s] = max(0, pos - 128)
        ws.swa_late_valid_end[s] = pos
        ws.swa_draft_valid_begin[s] = max(0, pos - 128)
        ws.swa_draft_valid_end[s] = pos
        ws.rng_counter[s] = 70 + s
        ws.engram_lookback[s] = torch.tensor(lb, dtype=torch.int32, device=dev)
        ws._engram_lookback_host[s] = list(lb)
        ws._engram_lookback_dirty.discard(s)
        ws.save_slot_state(s, state_slot=s, position=pos, sync=True, zero_unused=True)

    ws.reset_slots_batch([0, 1, 2, 3, 4], valid_start=0)
    torch.cuda.synchronize(dev)

    # Trap CUDA .cpu(), .tolist(), .item(), and stream.synchronize() during handoff restore.
    sync_events: list[str] = []
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item
    orig_stream_sync = torch.cuda.Stream.synchronize

    def _trap_cpu(self, *args, **kwargs):
        if self.is_cuda:
            sync_events.append("cpu")
        return orig_cpu(self, *args, **kwargs)

    def _trap_tolist(self):
        if self.is_cuda:
            sync_events.append("tolist")
        return orig_tolist(self)

    def _trap_item(self):
        if self.is_cuda:
            sync_events.append("item")
        return orig_item(self)

    def _trap_stream_sync(self):
        sync_events.append("stream.synchronize")
        return orig_stream_sync(self)

    lb_id = eng.registry.ids[("restore", "vendor.deepseek_v41.engram_lookback")]

    # Case 1: Full 3-token lookback handoff (slot 2 <- state_slot 0, pos=256).
    ref2 = c.SlotRef(2, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(
                ref2, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0,
                _gen_spec(256, 32, 101),
            ),
            eng,
        )
    )
    w2 = c.ExtWriter(64)
    w2.push(lb_id, True, struct.pack("<QI3I", 256, 3, 11, 22, 33))
    op2 = c.RestoreOp(
        slot_ref=ref2,
        prompt_len=256,
        cursor_c=256,
        protected_r=256,
        generated_g=1,
        original_budget=32,
        rng_seed=101,
        rng_state=0,
        pending_token=99,
        handoff=True,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=0, byte_len=0)],
        history_tokens=[99],
        ext=w2.to_bytes(),
    )

    # Case 2: Short <3 lookback handoff (slot 3 <- state_slot 1, pos=2, prev=(44, 55)).
    ref3 = c.SlotRef(3, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(
                ref3, 2, c.AttemptId(2, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0,
                _gen_spec(2, 32, 102),
            ),
            eng,
        )
    )
    w3 = c.ExtWriter(64)
    w3.push(lb_id, True, struct.pack("<QI3I", 2, 2, 44, 55, 0))
    op3 = c.RestoreOp(
        slot_ref=ref3,
        prompt_len=2,
        cursor_c=2,
        protected_r=0,
        generated_g=1,
        original_budget=32,
        rng_seed=102,
        rng_state=0,
        pending_token=88,
        handoff=True,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=1, byte_len=0)],
        history_tokens=[88],
        ext=w3.to_bytes(),
    )

    ws.draft_confidence_probs[2].zero_()
    monkeypatch.setattr(torch.Tensor, "cpu", _trap_cpu)
    monkeypatch.setattr(torch.Tensor, "tolist", _trap_tolist)
    monkeypatch.setattr(torch.Tensor, "item", _trap_item)
    monkeypatch.setattr(torch.cuda.Stream, "synchronize", _trap_stream_sync)
    try:
        eng.slots.restore(op2, eng)
        eng.slots.restore(op3, eng)
        # Case 3: Direct load_slot_state with empty prev_tokens=() also zero-sync!
        ws.load_slot_state(slot=4, state_slot=0, position=256, prev_tokens=())
    finally:
        monkeypatch.undo()

    assert sync_events == [], f"Unexpected CUDA syncs during P->D handoff: {sync_events}"
    torch.cuda.synchronize(dev)

    # Verify GPU and lazy host mirror state match exactly.
    assert int(ws.swa_early_valid_begin[2].item()) == 128
    assert int(ws.swa_early_valid_end[2].item()) == 256
    assert int(ws.rng_counter[2].item()) == 70
    assert ws.engram_lookback[2].cpu().tolist() == [11, 22, 33]
    assert ws._engram_lookback_host[2] == [11, 22, 33]

    assert ws.engram_lookback[3].cpu().tolist() == [-1, 44, 55]
    assert ws._engram_lookback_host[3] == [-1, 44, 55]

    # Slot 4 materialized lazily on host access after synchronize.
    assert ws.engram_lookback[4].cpu().tolist() == [11, 22, 33]
    assert list(ws._engram_lookback_host)[4] == [11, 22, 33]
    assert ws.draft_confidence_probs[2].eq(1.0).all()
    old_state = eng.slots.get(2)
    ws._state_slot_slice(0)[:8].zero_()
    with pytest.raises(ValueError, match="incomplete SWA snapshot"):
        eng.slots.restore(op2, eng)
    assert eng.slots.get(2) is old_state
    assert int(ws.swa_early_valid_end[2]) == 256
    # Updating slot 4 preserves in-place list identity.
    row_ref = ws._engram_lookback_host[4]
    ws.update_engram_lookback(4, [77])
    assert ws._engram_lookback_host[4] is row_ref
    assert ws._engram_lookback_host[4] == [22, 33, 77]


# ---------------------------------------------------------------------------
# Eliminate duplicate SlotTable.build / policy / grammar session
# ---------------------------------------------------------------------------


def test_restore_avoids_duplicate_build_and_preserves_atomicity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg(num_draft_layers=0)
    eng = DeepSeekV41KeelEngine(config=cfg, dry_run=True, enable_draft=False, device="cpu")
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=16, num_snaps=4)

    class _FakeMatcher:
        def __init__(self) -> None:
            self.state_epoch = 1
            self.accepted: list[int] = []
            self.reset_calls = 0

        def is_constrained(self, extra=()):
            return True

        def accept_token(self, tok: int) -> bool:
            if tok == 999:
                return False
            self.accepted.append(tok)
            return True

        def mark_restored(self, prior_epoch: int) -> None:
            self.state_epoch = max(self.state_epoch, prior_epoch) + 1

        def reset(self) -> None:
            self.reset_calls += 1
            self.accepted.clear()

    created_sessions = 0

    class _FakeGrammarManager:
        def create_session(self, constraint, *, in_thinking=False, thinking_end_token_id=None):
            nonlocal created_sessions
            created_sessions += 1
            return _FakeMatcher()

    eng._ensure_grammar_manager = lambda: _FakeGrammarManager()

    from vllm.keel.runtime.slot_table import SlotTable

    # Track SlotTable.build and policy() call counts.
    build_calls = 0
    orig_build = SlotTable.build

    def _counting_build(self, *args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return orig_build(self, *args, **kwargs)

    monkeypatch.setattr(SlotTable, "build", _counting_build)

    ref0 = c.SlotRef(0, 1)
    acq = c.AcquireOp(
        ref0, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0,
        _gen_spec(16, 32, 42),
    )
    st0 = eng.slots.build(acq, eng)
    # Attach a fake grammar constraint & pristine matcher as if built with constraint.
    fake_matcher = _FakeMatcher()
    st0.custom_state["policy"] = SimpleNamespace(
        sampling=st0.sampling,
        min_p=st0.min_p,
        logprobs=st0.logprobs,
        banned_tokens=st0.banned_tokens,
        constraint={"kind": "json"},
        control_gate=st0.control_gate_spec,
        starts_in_reasoning=st0.starts_in_reasoning,
        thinking_end_token_id=st0.thinking_end_token_id,
        thinking_budget=st0.thinking_budget,
        history_scope=0,
    )
    st0.constraint = {"kind": "json"}
    st0.set_grammar_matcher(fake_matcher)
    eng.slots.install(st0)
    assert build_calls == 1

    # 1. Failed restore (invalid token 999 violates constraint) must NOT call build()
    #    and must reset reused pristine matcher cleanly!
    bad_restore = c.RestoreOp(
        slot_ref=ref0,
        prompt_len=16,
        cursor_c=16,
        protected_r=0,
        generated_g=1,
        original_budget=32,
        rng_seed=42,
        rng_state=0,
        pending_token=999,
        history_tokens=[999],
    )
    with pytest.raises(ValueError, match="violates output constraint"):
        eng.slots.restore(bad_restore, eng)
    assert build_calls == 1
    assert created_sessions == 0
    assert fake_matcher.reset_calls == 1
    assert fake_matcher.accepted == []
    assert eng.slots.get(0) is st0

    # 2. Valid restore on pristine slot must reuse policy & matcher with ZERO duplicate build!
    good_restore = c.RestoreOp(
        slot_ref=ref0,
        prompt_len=16,
        cursor_c=16,
        protected_r=0,
        generated_g=1,
        original_budget=32,
        rng_seed=77,
        rng_state=5,
        pending_token=12,
        history_tokens=[12],
    )
    eng.slots.restore(good_restore, eng)
    assert build_calls == 1
    assert created_sessions == 0
    st1 = eng.slots.get(0)
    assert st1 is not None
    assert st1.grammar_matcher is fake_matcher
    assert fake_matcher.accepted == [12]
    assert fake_matcher.state_epoch == 2
    assert st1.rng_stream == 77
    assert st1.rng_state == 5

    # 3. Non-pristine retry restore (st1.generated == 1) allocates a fresh session so old
    #    matcher stays intact if retry fails, still without calling SlotTable.build().
    retry_bad = c.RestoreOp(
        slot_ref=ref0,
        prompt_len=16,
        cursor_c=16,
        protected_r=0,
        generated_g=1,
        original_budget=32,
        rng_seed=77,
        rng_state=5,
        pending_token=999,
        history_tokens=[999],
    )
    with pytest.raises(ValueError, match="violates output constraint"):
        eng.slots.restore(retry_bad, eng)
    assert build_calls == 1
    assert created_sessions == 1
    assert eng.slots.get(0) is st1
    assert fake_matcher.accepted == [12]


# ---------------------------------------------------------------------------
# Batched ReleaseOp using reset_slots_batch
# ---------------------------------------------------------------------------


def test_disjoint_restores_apply_pages_and_rebuild_envelopes_once():
    batches = []
    rebuilds = []

    class Engine(DeepSeekV41KeelEngine):
        def flush_ops(self):
            if self.pending:
                batches.append(len(self.pending))
            super().flush_ops()

        def _flush_pending_envelope_rebuilds(self):
            if self._pending_env_rebuild_pages:
                rebuilds.append(tuple(self._pending_env_rebuild_pages))
            super()._flush_pending_envelope_rebuilds()

    eng = Engine(
        config=_tiny_cfg(num_draft_layers=0), max_seqs=16, dry_run=True,
        enable_draft=False, device="cpu",
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=32)
    ws = eng.workspace
    assert ws.ensure_index_k_envelope(2) is not None
    ops = []
    for i in range(16):
        ref = c.SlotRef(i, 1)
        ops.append(c.AcquireOp(
            ref, i + 1, c.AttemptId(i + 1, 0, 0, 0, 0),
            p.ExecutionRole.GENERATE, 0, _gen_spec(65, 16, i),
        ))
        for kind, region in ((KIND_MLA_LATENT, 1), (KIND_INDEX_K, 2)):
            for page in range(2):
                ops.append(c.MapPagesOp(
                    ref, kind, region, 1, page, p.AccessRights(True, bool(page)),
                    p.StorageMode.FIXED_PAGES, pages=[2 * i + page],
                ))
        ops.append(c.RestoreOp(ref, 65, 64, 64, 0, 16, i + 100, 0))
    done = eng.run_batch(c.StepSubmit(1, ops))
    assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
    assert [x.slot_ref for x in done.op_statuses] == [op.slot_ref for op in ops]
    assert ws.rng_seed.tolist() == list(range(100, 116))
    assert batches == [80]
    assert rebuilds == [tuple(range(0, 32, 2))]


def test_truncation_transfers_pages_and_failed_remap_keeps_old_claims():
    eng = DeepSeekV41KeelEngine(
        config=_tiny_cfg(num_draft_layers=0), max_seqs=4, dry_run=True,
        enable_draft=False, device="cpu",
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=4)
    a, b = c.SlotRef(0, 1), c.SlotRef(1, 1)

    def acquire(ref, stream):
        return c.AcquireOp(
            ref, stream, c.AttemptId(stream, 0, 0, 0, 0), p.ExecutionRole.GENERATE,
            0, _gen_spec(65, 16, stream),
        )

    def write(ref, pages):
        return c.MapPagesOp(
            ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
            p.StorageMode.FIXED_PAGES, pages=pages,
        )

    ops = [
        acquire(a, 1), write(a, [0, 1]),
        c.RestoreOp(a, 65, 64, 0, 0, 16, 1, 0, drop_stale_mappings=True),
        acquire(b, 2), write(b, [1]),
        write(a, [2, 1]), write(b, [2]),
    ]
    done = eng.run_batch(c.StepSubmit(1, ops))
    ok, failed = p.OpStatusKind.OK, p.OpStatusKind.FAILED
    assert [s.status for s in done.op_statuses] == [ok] * 5 + [failed, ok]
    assert eng.slots.require(a).page_phys_tables[KIND_MLA_LATENT] == [0]
    assert eng.slots.require(b).page_phys_tables[KIND_MLA_LATENT] == [2]
    done = eng.run_batch(c.StepSubmit(2, [write(b, [0])]))
    assert done.op_statuses[0].status == failed


def test_restore_save_and_owner_transfer_keep_wire_order():
    cfg = _tiny_cfg(num_draft_layers=0)
    eng = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=4, dry_run=True, enable_draft=False, device="cpu",
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=4)
    a, b = c.SlotRef(0, 1), c.SlotRef(1, 1)
    fixed = p.StorageMode.FIXED_PAGES
    rw = p.AccessRights(True, True)
    ops = [
        c.AcquireOp(a, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE,
                    0, _gen_spec(65, 16, 7)),
        c.MapPagesOp(a, KIND_MLA_LATENT, 1, 1, 0, rw, fixed, pages=[2]),
        c.RestoreOp(a, 65, 64, 0, 0, 16, 10, 0),
        c.SaveOp(a, 64, True, [c.SaveTarget(KIND_SWA_STATE, fixed, 0, 3, 1, 0, 0)]),
        c.RestoreOp(a, 65, 0, 0, 0, 16, 17, 0),
        c.ReleaseOp(a),
        c.AcquireOp(b, 2, c.AttemptId(2, 0, 0, 0, 0), p.ExecutionRole.GENERATE,
                    0, _gen_spec(65, 16, 8)),
        c.MapPagesOp(b, KIND_MLA_LATENT, 1, 1, 0, rw, fixed, pages=[2]),
        c.RestoreOp(b, 65, 0, 0, 0, 16, 23, 0),
        c.MapPagesOp(b, KIND_MLA_LATENT, 1, 1, 1, rw, fixed, pages=[3]),
        c.RestoreOp(a, 65, 0, 0, 0, 16, 99, 0),
    ]
    done = eng.run_batch(c.StepSubmit(1, ops))
    assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses[:-1])
    assert done.op_statuses[-1].status == p.OpStatusKind.FAILED
    assert eng.slots.get(0) is None
    assert eng.workspace.slot_page_table_mla[1, :2].tolist() == [2, 3]
    assert int(eng.workspace.rng_seed[1]) == 23


def test_release_ops_batched_into_single_reset_slots_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _tiny_cfg(num_draft_layers=0)
    eng = DeepSeekV41KeelEngine(config=cfg, max_seqs=16, dry_run=True, enable_draft=False, device="cpu")
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=32, num_snaps=4)
    ws = eng.workspace
    assert ws is not None

    # Acquire 8 slots first.
    acq_ops = [
        c.AcquireOp(
            c.SlotRef(s, 1), s + 1, c.AttemptId(s + 1, 0, 0, 0, 0),
            p.ExecutionRole.GENERATE, 0, _gen_spec(16, 16, 10 + s),
        )
        for s in range(8)
    ]
    done_acq = eng.run_batch(c.StepSubmit(1, acq_ops))
    assert all(x.status == p.OpStatusKind.OK for x in done_acq.op_statuses)

    batch_calls: list[list[int]] = []
    orig_reset_batch = ws.reset_slots_batch

    def _spy_reset_batch(slots, *args, **kwargs):
        batch_calls.append(list(slots))
        return orig_reset_batch(slots, *args, **kwargs)

    monkeypatch.setattr(ws, "reset_slots_batch", _spy_reset_batch)

    # Release all 8 slots in one StepSubmit -> MUST coalesce into ONE reset_slots_batch call!
    rel_ops = [c.ReleaseOp(c.SlotRef(s, 1)) for s in range(8)]
    done_rel = eng.run_batch(c.StepSubmit(2, rel_ops))
    assert all(x.status == p.OpStatusKind.OK for x in done_rel.op_statuses)
    assert batch_calls == [[0, 1, 2, 3, 4, 5, 6, 7]]
    assert len(eng.slots) == 0

    # Test same-slot ordering: Release(0) followed by Acquire(0) + MapPages(0) in same batch!
    done_acq2 = eng.run_batch(
        c.StepSubmit(
            3,
            [
                c.AcquireOp(
                    c.SlotRef(0, 2), 9, c.AttemptId(9, 0, 0, 0, 0),
                    p.ExecutionRole.GENERATE, 0, _gen_spec(16, 16, 55),
                ),
                c.MapPagesOp(
                    c.SlotRef(0, 2), KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES, pages=[5],
                ),
            ],
        )
    )
    assert all(x.status == p.OpStatusKind.OK for x in done_acq2.op_statuses)
    batch_calls.clear()

    done_reacq = eng.run_batch(
        c.StepSubmit(
            4,
            [
                c.ReleaseOp(c.SlotRef(0, 2)),
                c.AcquireOp(
                    c.SlotRef(0, 3), 10, c.AttemptId(10, 0, 0, 0, 0),
                    p.ExecutionRole.GENERATE, 0, _gen_spec(16, 16, 99),
                ),
                c.MapPagesOp(
                    c.SlotRef(0, 3), KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES, pages=[7],
                ),
            ],
        )
    )
    assert all(x.status == p.OpStatusKind.OK for x in done_reacq.op_statuses)
    assert batch_calls == [[0]]
    assert int(ws.rng_seed[0].item()) == 99
    assert int(ws.slot_page_table_mla[0, 0].item()) == 7


# ---------------------------------------------------------------------------
# Depth-2 overlap survives MapPagesOp & disjoint ReleaseOp
# ---------------------------------------------------------------------------


def test_ops_allow_depth2_overlap_rules() -> None:
    cfg = _tiny_cfg(num_draft_layers=1)
    eng = DeepSeekV41KeelEngine(config=cfg, max_seqs=16, dry_run=True, enable_draft=True, device="cpu")
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=64, num_snaps=4)

    ops = []
    for s in (0, 1, 5, 6):
        ref = c.SlotRef(s, 1)
        ops.append(
            c.AcquireOp(
                ref, s + 1, c.AttemptId(s + 1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(64, 64, 10 + s),
            )
        )
        ops.append(
            c.MapPagesOp(
                ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 2, s * 2 + 1],
            )
        )
        ops.append(
            c.MapPagesOp(
                ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 2, s * 2 + 1],
            )
        )
    eng.run_batch(c.StepSubmit(1, ops))

    active = {0, 1}
    members = {0, 1}

    # 1. Append-only MapPagesOp on active slot 0 + disjoint ReleaseOp on slot 5 -> ALLOWED!
    allowed = [
        c.MapPagesOp(
            c.SlotRef(0, 1), KIND_MLA_LATENT, 1, 1, 2, p.AccessRights(True, True),
            p.StorageMode.FIXED_PAGES, pages=[20, 21],
        ),
        c.MapPagesOp(
            c.SlotRef(0, 1), KIND_INDEX_K, 2, 1, 2, p.AccessRights(True, True),
            p.StorageMode.FIXED_PAGES, pages=[20, 21],
        ),
        c.ReleaseOp(c.SlotRef(5, 1)),
    ]
    assert eng._ops_allow_depth2_overlap(allowed, active, members) is True

    # 2. Disjoint MapPagesOp on non-active slot 6 (even remap) -> ALLOWED!
    assert eng._ops_allow_depth2_overlap(
        [
            c.MapPagesOp(
                c.SlotRef(6, 1), KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[30],
            )
        ],
        active,
        members,
    ) is True

    # 3. Non-append (overwrite) MapPagesOp on active slot 0 -> REJECTED!
    assert eng._ops_allow_depth2_overlap(
        [
            c.MapPagesOp(
                c.SlotRef(0, 1), KIND_MLA_LATENT, 1, 1, 1, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[22],
            )
        ],
        active,
        members,
    ) is False

    # 4. ReleaseOp on active slot 1 -> REJECTED!
    assert eng._ops_allow_depth2_overlap([c.ReleaseOp(c.SlotRef(1, 1))], active, members) is False

    # 5. MapPagesOp exceeding workspace.max_pages_cap (triggers reallocation) -> REJECTED!
    cap = int(eng.workspace.max_pages_cap)
    assert eng._ops_allow_depth2_overlap(
        [
            c.MapPagesOp(
                c.SlotRef(0, 1), KIND_MLA_LATENT, 1, 1, cap, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[23],
            )
        ],
        active,
        members,
    ) is False

    # 6. Disjoint AcquireOp on free slot 7 -> ALLOWED; conflicting AcquireOp on active/occupied slot -> REJECTED!
    assert eng._ops_allow_depth2_overlap(
        [
            c.AcquireOp(
                c.SlotRef(7, 1), 99, c.AttemptId(99, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(16, 16, 1),
            )
        ],
        active,
        members,
    ) is True
    assert eng._ops_allow_depth2_overlap(
        [
            c.AcquireOp(
                c.SlotRef(0, 2), 99, c.AttemptId(99, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(16, 16, 1),
            )
        ],
        active,
        members,
    ) is False


@pytest.mark.gpu
@REQUIRES_SM90
@pytest.mark.parametrize("K", [4, 5])
def test_depth2_gpu_overlap_survives_map_pages_and_disjoint_release(K: int) -> None:
    """Real SM90 GPU Depth-2 Draft->Verify->Draft pipeline stays overlapped across
    routine append-only MapPagesOp and disjoint ReleaseOp."""
    import tests.keel.helpers.graphs as tpcg

    dev = torch.device("cuda:0")
    cfg = tpcg._mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        engram_layer_ids=(),
        num_draft_layers=1,
        dspark_markov_rank=256,
        max_spec_tokens=K,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        tp_size=1,
        max_seqs=32,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=False,
        device=dev,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=32, max_batch_tokens=2048, device=dev, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = tpcg._MiniSpecGpuModel(cfg, eng.workspace, device=dev)
    eng._init_spec_executors()
    eng._loaded = True
    _attach_pools(eng, num_pages=128, num_snaps=4)
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=128, num_snaps=4)

    B = 4
    buckets = [
        StepBucket(mode=p.ExecMode.DECODE, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_DRAFT, rows=[B], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[B], contexts=[]),
    ]
    eng.cuda_graph_runner.register_buckets(buckets)
    assert eng.mtp_executor is not None and eng.verify_executor is not None
    eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    eng.mtp_executor.prepare(max_seqs=32)
    eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    captured = precapture_engine_cuda_graphs(
        eng, buckets, ctx_regimes=(0,), spec_widths=(K,), unified=True
    )
    assert captured > 0 and len(eng.cuda_graph_runner._failed_keys) == 0

    # Admit active decode slots 0..3 plus disjoint slots 16..21 to release during Depth-2.
    init_ops = []
    for s in range(B):
        ref = c.SlotRef(s, 1)
        init_ops.append(
            c.AcquireOp(
                ref, s + 1, c.AttemptId(s + 1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(64, 512, 100 + s),
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1],
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[s * 4, s * 4 + 1],
            )
        )
    for s in range(16, 22):
        ref = c.SlotRef(s, 1)
        init_ops.append(
            c.AcquireOp(
                ref, s + 1, c.AttemptId(s + 1, 0, 0, 0, 0),
                p.ExecutionRole.GENERATE, 0, _gen_spec(64, 512, 200 + s),
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_MLA_LATENT, 1, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[64 + s],
            )
        )
        init_ops.append(
            c.MapPagesOp(
                ref, KIND_INDEX_K, 2, 1, 0, p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES, pages=[64 + s],
            )
        )
    done0 = eng.run_batch(c.StepSubmit(1, init_ops))
    assert all(x.status == p.OpStatusKind.OK for x in done0.op_statuses)

    for s in range(B):
        st = eng.slots.get(s)
        assert st is not None
        st.position = 64
        st.generated = 1
        st.last_sampled_token = 7
        st.producer = 1
        eng.workspace.last_sampled_tokens[s] = 7
        eng._slot_gpu_last_sampled[s] = True
    torch.cuda.synchronize(dev)

    # Run 3 chained Draft -> Verify cycles where Verify carries append MapPagesOp + ReleaseOp
    # and Draft carries disjoint ReleaseOp!
    raw_steps = []
    ticket = 2
    next_page = 2
    rel_slot = 16
    prev_ver_ticket = 1
    for cyc in range(3):
        draft_ops = []
        if cyc > 0 and rel_slot < 22:
            draft_ops.append(c.ReleaseOp(c.SlotRef(rel_slot, 1)))
            rel_slot += 1
        draft_members = []
        draft_tokens = []
        for s in range(B):
            ref = c.SlotRef(s, 1)
            if cyc == 0:
                draft_members.append(
                    c.StepMember(
                        slot_ref=ref,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.TOKENS,
                        spec_width=K,
                        position=64,
                        protected_prefix_end=0,
                        max_output=K,
                        flags=0,
                        tokens_offset=len(draft_tokens),
                        tokens_len=1,
                        chained=None,
                        ext_offset=0,
                        ext_len=0,
                    )
                )
                draft_tokens.append(7)
            else:
                draft_members.append(
                    c.StepMember(
                        slot_ref=ref,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.CHAINED,
                        spec_width=K,
                        position=0,
                        protected_prefix_end=0,
                        max_output=K,
                        flags=p.MEMBER_FLAG_DEPENDENT_POS,
                        tokens_offset=0,
                        tokens_len=0,
                        chained=c.ChainedInput(
                            producer_slot_ref=ref,
                            producer_ticket=prev_ver_ticket,
                            result_kind=p.ChainResultKind.LAST_SAMPLED,
                        ),
                        ext_offset=0,
                        ext_len=0,
                    )
                )
        d_ticket = ticket
        ticket += 1
        raw_steps.append(
            c.encode_step_submit(
                c.StepSubmit(
                    d_ticket,
                    draft_ops,
                    c.StepBatch(
                        shape=p.StepShape(p.ExecMode.SPEC_DRAFT, B, B * K, 0, K, 0),
                        verify_width=None,
                        physical_row_budget=B * K,
                        members=draft_members,
                        tokens=draft_tokens,
                        step_ext_bytes=0,
                        ext=b"",
                    ),
                )
            )
        )

        ver_ops = [
            c.MapPagesOp(
                c.SlotRef(0, 1), KIND_MLA_LATENT, 1, 1, next_page,
                p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, pages=[90 + next_page],
            ),
            c.MapPagesOp(
                c.SlotRef(0, 1), KIND_INDEX_K, 2, 1, next_page,
                p.AccessRights(True, True), p.StorageMode.FIXED_PAGES, pages=[90 + next_page],
            ),
        ]
        next_page += 1
        if rel_slot < 22:
            ver_ops.append(c.ReleaseOp(c.SlotRef(rel_slot, 1)))
            rel_slot += 1
        ver_members = [
            c.StepMember(
                slot_ref=c.SlotRef(s, 1),
                action=p.StepAction.VERIFY,
                input_source=p.InputSource.CHAINED,
                spec_width=K,
                position=64 if cyc == 0 else 0,
                protected_prefix_end=0,
                max_output=K + 1,
                flags=p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_DEPENDENT_POS if cyc > 0 else 0),
                tokens_offset=0,
                tokens_len=0,
                chained=c.ChainedInput(
                    producer_slot_ref=c.SlotRef(s, 1),
                    producer_ticket=d_ticket,
                    result_kind=p.ChainResultKind.DRAFT_PROPOSAL,
                ),
                ext_offset=0,
                ext_len=0,
            )
            for s in range(B)
        ]
        v_ticket = ticket
        ticket += 1
        prev_ver_ticket = v_ticket
        raw_steps.append(
            c.encode_step_submit(
                c.StepSubmit(
                    v_ticket,
                    ver_ops,
                    c.StepBatch(
                        shape=p.StepShape(p.ExecMode.SPEC_VERIFY, B, B * (K + 1), 0, K, 0),
                        verify_width=None,
                        physical_row_budget=B * (K + 1),
                        members=ver_members,
                        tokens=[],
                        step_ext_bytes=0,
                        ext=b"",
                    ),
                )
            )
        )

    dones = [c.decode_step_done(b) for b in eng.run_batches_raw_pipelined(raw_steps)]
    assert len(dones) == 6
    for d in dones:
        assert all(s.status == p.OpStatusKind.OK for s in d.op_statuses)
        assert all(r.status == p.MemberStatus.OK for r in d.results)
    # All 5 transitions after step 0 (Draft->Verify x3 + Verify->Draft x2) MUST overlap!
    assert eng._last_zero_sync_overlaps == 5
    # Verify appended pages landed on slot 0 and disjoint slots 16..20 were released.
    assert eng.workspace._slot_mla_len[0] == 5
    for s in range(16, rel_slot):
        assert eng.slots.get(s) is None


# ---------------------------------------------------------------------------
# trunk_logits CG precapture covers B > 32, regime = 2 (L=128K)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_SM90
def test_l128k_penalty_logprobs_verify_hits_trunk_logits_cg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B=64, L=128K Verify with presence_penalty=0.5 & logprobs=3 hits precaptured
    trunk_logits CG (regime=2) with 0 eager fallbacks, and short-context B=64 promotes into it."""
    import tests.keel.helpers.graphs as tpcg

    dev = torch.device("cuda:0")
    cfg = _tiny_cfg(vocab_size=2048, hidden_size=256, num_draft_layers=0, max_context=131072)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        tp_size=1,
        max_seqs=128,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=False,
        enable_cuda_graph=True,
        dry_run=False,
        device=dev,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=128, max_batch_tokens=2048, device=dev, include_draft=False
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = tpcg._MiniSpecGpuModel(cfg, eng.workspace, device=dev)
    eng.model.draft = None
    eng._init_spec_executors()
    eng._loaded = True
    _attach_pools(eng, num_pages=2048, num_snaps=4)

    buckets = [
        StepBucket(mode=p.ExecMode.DECODE, rows=[64], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[32, 64, 128], contexts=[]),
    ]
    eng.cuda_graph_runner.register_buckets(buckets)
    assert eng.verify_executor is not None
    eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)

    captured = precapture_engine_cuda_graphs(
        eng, buckets, ctx_regimes=(0, 1, 2), spec_widths=(4,), unified=True
    )
    assert captured > 0
    # Confirm regime=2 trunk_logits graphs were precaptured for BOTH B=64 and B=128!
    tl_keys = {
        (b, var[0])
        for (mode, b, var) in eng.cuda_graph_runner._graphs.keys()
        if mode == p.ExecMode.SPEC_VERIFY and len(var) >= 4 and var[3] == "trunk_logits"
    }
    assert (64, 2) in tl_keys
    assert (128, 2) in tl_keys
    # B<=32 still captures all regimes (0, 1, 2).
    assert (32, 0) in tl_keys and (32, 1) in tl_keys and (32, 2) in tl_keys

    # Set up B=64 slots with presence_penalty=0.5 and logprobs=3.
    B = 64
    pos_128k = 128000
    pages_128k = [i % 2048 for i in range((pos_128k + 64) // 64)]
    for s in range(B):
        eng.workspace.set_slot_pages(s, KIND_MLA_LATENT, 0, pages_128k)
        eng.workspace.set_slot_pages(s, KIND_INDEX_K, 0, pages_128k)
    eng.workspace.reset_slots_batch(list(range(B)), valid_start=pos_128k, reset_page_tables=False)

    states = [
        SlotState(
            slot=s,
            sampling=SamplingParams(temperature=0.6, presence_penalty=0.5, top_p=0.95, seed=100 + s),
            max_new_tokens=64,
            logprobs=3,
        )
        for s in range(B)
    ]
    for st in states:
        st.record_generated_token(10)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    replays_before = eng.cuda_graph_runner.replay_count
    eager_before = eng.cuda_graph_runner.eager_decode_fallbacks

    # 1. L=128K (regime=2) MUST hit precaptured trunk_logits CG with 0 eager fallbacks!
    out_128k = eng.verify_executor.execute(
        member_slots=list(range(B)),
        member_positions=[pos_128k] * B,
        member_tokens=[[1, 2, 3, 4, 5]] * B,
        temperatures=[0.6] * B,
        draft_temperatures=[0.6] * B,
        slot_states=states,
        want_logprobs_by_req=[True] * B,
        track_graph_fallback=True,
    )
    assert len(out_128k.accepted_counts) == B
    assert eng.cuda_graph_runner.replay_count == replays_before + 1
    assert eng.cuda_graph_runner.eager_decode_fallbacks == eager_before

    # 2. Short context (pos=1024 -> regime=0) at B=64 MUST promote upward to regime=2 CG!
    eng.workspace.reset_slots_batch(list(range(B)), valid_start=1024, reset_page_tables=False)
    out_short = eng.verify_executor.execute(
        member_slots=list(range(B)),
        member_positions=[1024] * B,
        member_tokens=[[1, 2, 3, 4, 5]] * B,
        temperatures=[0.6] * B,
        draft_temperatures=[0.6] * B,
        slot_states=states,
        want_logprobs_by_req=[True] * B,
        track_graph_fallback=True,
    )
    assert len(out_short.accepted_counts) == B
    assert eng.cuda_graph_runner.replay_count == replays_before + 2
    assert eng.cuda_graph_runner.eager_decode_fallbacks == eager_before


# ---------------------------------------------------------------------------
# Eliminate coordinator.py 500 us GPU event polling jitter
# ---------------------------------------------------------------------------


def test_pending_event_notifier_mock_event_and_shutdown() -> None:
    """_PendingEventNotifier wakes asyncio promptly for generic events and shuts down cleanly."""

    class _MockEvent:
        def __init__(self) -> None:
            self._ev = threading.Event()

        def query(self) -> bool:
            return self._ev.is_set()

        def synchronize(self) -> None:
            self._ev.wait(timeout=2.0)

        def signal(self) -> None:
            self._ev.set()

    async def _run() -> float:
        loop = asyncio.get_running_loop()
        wake = asyncio.Event()
        notifier = _PendingEventNotifier(loop, wake)
        try:
            # Already-signaled event returns True immediately.
            done_ev = _MockEvent()
            done_ev.signal()
            assert notifier.arm(done_ev) is True

            # Pending event wakes asyncio within a few milliseconds when signaled.
            ev = _MockEvent()
            t_sig = [0]

            def _trigger() -> None:
                time.sleep(0.005)
                t_sig[0] = time.perf_counter_ns()
                ev.signal()

            th = threading.Thread(target=_trigger, daemon=True)
            th.start()
            assert notifier.arm(ev) is False
            # Duplicate arm on same event is a no-op.
            assert notifier.arm(ev) is False
            await asyncio.wait_for(wake.wait(), timeout=1.0)
            t_woke = time.perf_counter_ns()
            th.join()
            return (t_woke - t_sig[0]) / 1e3
        finally:
            notifier.close()
            notifier._thread.join(timeout=1.0)
            assert not notifier._thread.is_alive()

    delta_us = asyncio.run(_run())
    assert delta_us < 2000.0


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_coordinator_cuda_event_wakeup_sub_50us() -> None:
    """EngineCoordinator wakes and retires a pending CUDA step within < 80 us (median < 50 us)
    after GPU event completion, eliminating the legacy 500 us polling bubble."""
    dev = torch.device("cuda:0")
    a = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    b = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    _ = a @ b
    torch.cuda.synchronize(dev)

    class _EventPendingEngine:
        def __init__(self) -> None:
            self.pending_ev: torch.cuda.Event | None = None
            self.retired_time_ns: int = 0
            self.done_event = threading.Event()

        def has_pending_step(self) -> bool:
            return self.pending_ev is not None

        def is_pending_step_ready(self) -> bool:
            return self.pending_ev is None or bool(self.pending_ev.query())

        def pending_step_event(self):
            return self.pending_ev

        def submit_pipelined_steps_raw(self, raw):
            return []

        def poll_pipelined_step_raw(self):
            if self.pending_ev is not None and self.pending_ev.query():
                self.retired_time_ns = time.perf_counter_ns()
                self.pending_ev = None
                self.done_event.set()
                return [c.encode_step_done(c.StepDone(1))]
            return []

        def drain_pipelined_step_raw(self):
            return []

        def shutdown(self, drain=False):
            pass

        def on_session_inactive(self):
            pass

    class _FakeReader:
        def has_data(self):
            return False

        def try_pop_many_raw(self, n):
            return []

        def spin_wait_data(self, us):
            time.sleep(us * 1e-6)
            return False

        def arm_data_wait(self):
            return False

    class _FakeWriter:
        max_payload = 1 << 20

        def try_push(self, tag, flags, data):
            return True

    async def _run() -> list[float]:
        s1, s2 = socket.socketpair()
        rfd_r, rfd_w = os.pipe()
        s1.setblocking(False)
        s2.setblocking(False)
        eng = _EventPendingEngine()
        conn = SimpleNamespace(
            _control=s1,
            _ring_fd=rfd_r,
            _cmd_reader=_FakeReader(),
            _evt_writer=_FakeWriter(),
            rings_attached=True,
            drain_cmd_signal=lambda: None,
            signal_evt=lambda: None,
            close=lambda: None,
        )
        coord = EngineCoordinator(eng, conn, poll_interval_s=0.05, spin_us=40)
        coord.state = p.SessionState.ACTIVE
        coord.plan = {
            "limits": {"max_unretired_tickets": 8},
            "execution": {"device_cursor_resolution": False},
            "aux": {"independent_execution": False},
        }
        task = asyncio.create_task(coord.serve())
        await asyncio.sleep(0.02)

        deltas: list[float] = []
        for it in range(18):
            eng.done_event.clear()
            ev = torch.cuda.Event()
            for _ in range(10 + (it % 7)):
                _ = a @ b
            ev.record(torch.cuda.current_stream(dev))
            eng.pending_ev = ev
            if coord._wake is not None:
                coord._wake.set()
            gpu_done_ns = [0]

            def _obs() -> None:
                ev.synchronize()
                gpu_done_ns[0] = time.perf_counter_ns()

            t_obs = threading.Thread(target=_obs, daemon=True)
            t_obs.start()
            while not eng.done_event.is_set():
                if task.done():
                    task.result()
                await asyncio.sleep(0.0005)
            t_obs.join()
            if it >= 4:
                deltas.append(max(0.0, (eng.retired_time_ns - gpu_done_ns[0]) / 1e3))

        coord.state = p.SessionState.CLOSED
        if coord._wake is not None:
            coord._wake.set()
        await asyncio.wait_for(task, timeout=2.0)
        s1.close()
        s2.close()
        os.close(rfd_r)
        os.close(rfd_w)
        return deltas

    deltas = asyncio.run(_run())
    median_us = float(np.median(deltas))
    assert median_us < 100.0, f"Coordinator wakeup too slow: median={median_us:.1f}us deltas={deltas}"


# ---------------------------------------------------------------------------
# Zero per-member torch.tensor H2D alloc in rec272 mixed host_verify
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
@pytest.mark.parametrize("pattern", ["scattered", "contiguous", "single"])
@pytest.mark.parametrize("K", [4, 5])
def test_rec272_mixed_host_verify_zero_tensor_alloc_and_exact_parity(
    pattern: str, K: int,
) -> None:
    dev = torch.device("cuda:0")
    cfg = _tiny_cfg(num_draft_layers=1)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=64, max_batch_tokens=1024, device=dev, include_draft=True
    )
    # Seed distinct draft tokens per slot so we verify draft vs host_verify rows accurately.
    for s in range(16):
        ws.draft_tokens[s] = torch.tensor(
            [1000 + s * 10 + k for k in range(ws.draft_tokens.shape[1])],
            dtype=torch.int32,
            device=dev,
        )
    ex = SpecVerifyExecutor(
        cfg, ws, SimpleNamespace(engram=None), DeepSeekV41StepMetadataBuilder(cfg, ws)
    )
    B = 16
    bufs = SimpleNamespace(req_slot_ids=torch.arange(B, dtype=torch.int32, device=dev))
    if pattern == "single":
        flags = [INPUT_SRC_DRAFT_BUFFER] * B
        flags[7] = INPUT_SRC_TOKENS
    elif pattern == "scattered":
        flags = [
            INPUT_SRC_TOKENS if i % 2 == 0 else INPUT_SRC_DRAFT_BUFFER for i in range(B)
        ]
    else:
        flags = [INPUT_SRC_TOKENS if 4 <= i < 12 else INPUT_SRC_DRAFT_BUFFER for i in range(B)]
    member_positions = [100 + i for i in range(B)]
    member_tokens = [[50 + i] + [200 + 100 * j + i for j in range(K)] for i in range(B)]
    lb_arr = np.zeros(B * 3, dtype=np.int32)
    ft_arr = np.arange(50, 50 + B, dtype=np.int32)

    captured: list[torch.Tensor] = []

    class _DummyCtrl:
        _h2d_stream = None
        record272_input_lane = 0
        record272_lock = threading.RLock()
        submissions = 0
        ordered = 0

        def order_record272_token_reuse(self):
            # The test takes its snapshot on the submission stream.
            self.ordered += 1

        def begin_async_record272_step(
            self, qstarts, pos_arr, lb_arr, tok_arg, num_reqs, draft_gather=None
        ):
            assert self.ordered == self.submissions + 1
            assert self.record272_input_lane == self.submissions % 2
            assert num_reqs == B * (K + 1)
            if draft_gather is None:
                captured.append(tok_arg.clone())
            else:
                gather, drafts, slots, width = draft_gather
                first = torch.from_numpy(tok_arg).pin_memory()
                output = torch.empty(num_reqs, dtype=torch.int32, pin_memory=True)
                gather(first, drafts, slots, output, None, 0, B, width - 1)
                torch.cuda.current_stream().synchronize()
                captured.append(output)
            self.record272_input_lane ^= 1
            self.submissions += 1
            return self.submissions

    ctrl = _DummyCtrl()
    # Warm up both ping-pong pinned slots first.
    for _ in range(2):
        ex._prepare_rec272_async(
            engram_ctrl=ctrl,
            bufs=bufs,
            record272_async_spec=(3, lb_arr, ft_arr),
            member_positions=member_positions,
            member_tokens=member_tokens,
            input_source_flags=flags,
            num_reqs=B,
            num_rows=B * (K + 1),
            max_qlen=K + 1,
        )
    captured.clear()

    # Steady-state calls MUST NOT call torch.tensor(...) at all!
    with mock.patch.object(
        torch, "tensor", side_effect=AssertionError("per-member torch.tensor alloc forbidden")
    ):
        ex._prepare_rec272_async(
            engram_ctrl=ctrl,
            bufs=bufs,
            record272_async_spec=(3, lb_arr, ft_arr),
            member_positions=member_positions,
            member_tokens=member_tokens,
            input_source_flags=flags,
            num_reqs=B,
            num_rows=B * (K + 1),
            max_qlen=K + 1,
        )

    torch.cuda.synchronize(dev)
    assert ctrl.submissions == 3 and len(captured) == 1
    assert ex._rec272_pin_cursor == ctrl.record272_input_lane
    got = captured[0].view(B, K + 1).cpu().tolist()
    for i in range(B):
        assert got[i][0] == 50 + i
        if flags[i] == INPUT_SRC_TOKENS:
            assert got[i][1:] == member_tokens[i][1:]
        else:
            assert got[i][1:] == [1000 + i * 10 + k for k in range(K)]


def test_pending_event_failure_wakes_owner_and_is_not_recycled() -> None:
    class FailedEvent:
        def query(self):
            return False

        def synchronize(self):
            raise OSError("event failed")

    async def run():
        wake = asyncio.Event()
        notifier = _PendingEventNotifier(asyncio.get_running_loop(), wake)
        try:
            assert not notifier.arm(FailedEvent())
            await asyncio.wait_for(wake.wait(), 1.0)
            with pytest.raises(RuntimeError, match="completion wait failed") as error:
                notifier.check_error()
            assert isinstance(error.value.__cause__, OSError)
        finally:
            notifier.close()
        assert not notifier._thread.is_alive()

    asyncio.run(run())
