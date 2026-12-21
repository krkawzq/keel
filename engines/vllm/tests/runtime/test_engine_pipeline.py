# SPDX-License-Identifier: Apache-2.0
"""Engine scheduling, slot recovery and overlapping prefill batches."""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from typing import Any

import pytest
import torch

from tests.keel.helpers.contracts import release_slot, restore
from tests.keel.helpers.coordinator import (
    NONCE,
    REF,
    SPEC,
    acquire,
    batch,
    member,
    plan,
)
from tests.keel.helpers.pipeline import (
    _mini_cfg,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.protocol import (
    ExecMode,
    FinishReason,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    _build_engram_row_indices,
)
from vllm.keel.models.deepseek_v41.graph_precapture import (
    _parse_precapture_spec_widths,
    _parse_precapture_temperatures,
    _reset_dummy_slots,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    StepEngramRef,
)
from vllm.keel.models.deepseek_v41.step_context import (
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_LAST_SAMPLED,
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.models.dummy import DummyModelEngine

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def test_dead_fields_removed_and_cross_track_buffers_present() -> None:
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=256, device=torch.device("cpu"))
    assert not hasattr(ws, "draft_probs")
    assert ws.topk_positions_buffer.shape == (256, cfg.index_topk)
    assert ws.topk_counts_buffer.shape == (256,)
    assert ws.draft_q_logits is None
    ql = ws.ensure_draft_q_logits(128)
    assert ql.shape == (8, ops.DRAFT_BLOCK_SIZE, 128)
    assert ws.draft_q_logits is ql

    eng = DeepSeekV41KeelEngine(config=cfg, max_seqs=8, dry_run=True, device="cpu")
    assert not hasattr(eng, "_slot_dspark_aux")


@pytest.mark.parametrize("enable_draft", [False, True])
def test_default_buckets_scaling_and_intermediate_sizes(enable_draft, monkeypatch) -> None:
    for key in (
        "KEEL_DEEPSEEK_V41_GRAPH_BUCKETS",
        "KEEL_DEEPSEEK_V41_GRAPH_LADDER",
        "KEEL_DEEPSEEK_V41_DECODE_DENSE_MAX_BUCKET",
        "KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = _mini_cfg()
    for max_seqs, expected_must_have in (
        (64, [1, 2, 4, 8, 16, 24, 32, 48, 64]),
        (128, [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128]),
        (512, [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512]),
        (600, [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 600]),
    ):
        eng = DeepSeekV41KeelEngine(
            config=cfg, max_seqs=max_seqs, max_batch_tokens=2048,
            enable_draft=enable_draft, dry_run=True, device="cpu",
        )
        buckets = eng._default_buckets()
        assert buckets[0].mode == ExecMode.DECODE
        rows = buckets[0].rows
        assert rows == sorted(set(rows))
        if enable_draft:
            assert [r for r in rows if 32 < r <= 64] == list(range(36, 65, 4))
            assert [r for r in rows if r > 64] == [
                r for r in (128, 256, 512, 600) if r <= max_seqs
            ]
            for bucket in buckets[1:]:
                assert [r for r in bucket.rows if 32 < r <= 48] == list(range(34, 49, 2))
        for milestone in expected_must_have:
            if not enable_draft or milestone <= 64:
                assert milestone in rows
        assert rows[-1] == max_seqs


def test_engram_row_indices_ob_fast_path_and_lookback_inplace() -> None:
    ref = StepEngramRef(
        format=1,
        buf_id=1,
        num_layers=1,
        n_hash_cols=2,
        head_dim=64,
        num_tokens=10,
        rows_offset=0,
        rows_byte_len=0,
        mask_offset=0,
        mask_byte_len=10,
    )
    # Exact identity returns None in O(B)
    spans_id = [(0, 0, 0, 4), (4, 4, 4, 6)]
    assert (
        _build_engram_row_indices(
            ref,
            ordered_spans=spans_id,
            total_acquired_tokens=10,
            total_all_tokens=10,
            total_valid_tokens=10,
        )
        is None
    )
    # Reordered spans return exact flat index mapping
    spans_reordered = [(6, 6, 0, 4), (0, 0, 4, 6)]
    assert _build_engram_row_indices(
        ref,
        ordered_spans=spans_reordered,
        total_acquired_tokens=10,
        total_all_tokens=10,
        total_valid_tokens=10,
    ) == [6, 7, 8, 9, 0, 1, 2, 3, 4, 5]

    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    buf_ref = ws._engram_lookback_host[0]
    ws.update_engram_lookback(0, [10])
    assert ws._engram_lookback_host[0] is buf_ref  # zero list allocation
    assert ws._engram_lookback_host[0] == [-1, -1, 10]
    ws.update_engram_lookback(0, [11, 12])
    assert ws._engram_lookback_host[0] == [10, 11, 12]
    ws.update_engram_lookback(0, [13])
    assert ws._engram_lookback_host[0] == [11, 12, 13]
    ws.update_engram_lookback(0, [20, 21, 22, 23, 24])
    assert ws._engram_lookback_host[0] == [22, 23, 24]


def test_retry_preserves_accepted_tail_and_restores_length_budget():
    engine = DummyModelEngine.from_kwargs(state_only=True, forced_tokens=[11, 12, 13])
    engine.select(plan(engine.offer(NONCE)))
    first = engine.run_batch(
        c.StepSubmit(
            1, [acquire(spec=replace(SPEC, max_new_tokens=2))], batch(member())
        )
    )
    assert first.results[0].tokens == [11]
    step = batch(member(p.StepAction.DECODE, pos=1), ExecMode.DECODE, [11])
    done = engine.run_batch(c.StepSubmit(2, [], step))
    assert done.results[0].finish_reason == FinishReason.LENGTH
    # Full replay re-establishes the private KV before restoring a retained token.
    replay = c.RestoreOp(REF, 1, 0, 0, 0, 2, 18, 0)
    assert engine.run_batch(c.StepSubmit(3, [replay], batch(member()))).results[
        0
    ].tokens == [11]
    op = c.RestoreOp(REF, 1, 1, 0, 1, 2, 18, 0, pending_token=11, history_tokens=[11])
    [resumed] = engine.run_batches_raw_pipelined(
        [c.encode_step_submit(c.StepSubmit(4, [op], step))]
    )
    assert c.decode_step_done(resumed).results[0].tokens == [12]
    assert engine.slots.get(0).generated == 2


def test_handoff_counts_first_token_once_and_can_replay_prompt():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    engine.slots.install(engine.slots.build(acquire(), engine))
    engine.restore_state = lambda *args: None
    first = restore(engine, [11])
    assert (first.generated, first.position, first.last_sampled_token) == (1, 1, 11)
    with pytest.raises(ValueError):
        restore(engine, [11], cursor=2)
    empty = restore(engine, [])
    assert (empty.generated, empty.position, empty.last_sampled_token) == (0, 0, None)


def test_dry_run_pipeline_collect_results_and_tlv_validation():
    engine = DummyModelEngine.from_kwargs(state_only=True)
    engine.select(plan(engine.offer(NONCE)))
    cmds = [
        c.StepSubmit(1, [acquire()], batch(member())),
        c.StepSubmit(
            2,
            [],
            batch(member(p.StepAction.DECODE, pos=1, producer=1), ExecMode.DECODE),
        ),
    ]
    replies = engine.run_batches_raw_pipelined(
        [c.encode_step_submit(cmd) for cmd in cmds]
    )
    assert [c.decode_step_done(b).results[0].committed_pos for b in replies] == [1, 2]
    writer = c.ExtWriter()
    writer.push(65535, True, b"unsupported")
    bad = replace(
        cmds[1].step, step_ext_bytes=len(writer.to_bytes()), ext=writer.to_bytes()
    )
    with pytest.raises(ValueError, match="unknown schema"):
        engine.run_batch(c.StepSubmit(3, [], bad))


@pytest.mark.gpu
@requires_cuda
def test_persistent_page_table_and_fused_gather_bit_exact() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg(max_pos=8192, page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=512, device=device)

    slots = [2, 5, 9]
    positions = [127, 255, 63]
    flat_tokens = [101, 202, 303]
    temps = [0.0, 0.7, 0.0]

    # Populate diverse per-slot workspace metadata & page tables (including incremental updates).
    page_tables: dict[tuple[int, int], list[int]] = {}
    for idx, s in enumerate(slots):
        pages = [10 + idx * 10 + p for p in range(6 + idx)]
        # Split into two incremental SetPageTableOp updates.
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, pages[:3])
        ws.set_slot_pages(s, KIND_MLA_LATENT, 3, pages[3:])
        ws.set_slot_pages(s, KIND_INDEX_K, 0, pages)
        page_tables[(s, KIND_MLA_LATENT)] = pages
        page_tables[(s, KIND_INDEX_K)] = pages
        ws.swa_early_valid_begin[s] = idx * 10
        ws.swa_early_valid_end[s] = positions[idx]
        ws.swa_late_valid_begin[s] = idx * 10 + 1
        ws.swa_late_valid_end[s] = positions[idx] - 1
        ws.swa_draft_valid_begin[s] = idx * 10 + 2
        ws.swa_draft_valid_end[s] = positions[idx] - 2
        ws.rng_seed[s] = 1000 + s
        ws.rng_counter[s] = 50 + s
        ws.draft_q_stats[s].fill_(float(idx + 1) * 0.25)

    assert ws.slots_have_identical_mla_idx(slots)

    # Compare Decode persistent GPU path (page_tables=None) vs explicit dict path.
    buf_ws = StaticGraphStepBuffers(mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0)
    buf_ex = StaticGraphStepBuffers(mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0)
    # Give buf_ex its own page_table slice so both can be compared side-by-side.
    buf_ex.page_table = torch.full_like(buf_ws.page_table, -1)

    assert buf_ws.populate_decode(
        member_slots=slots,
        member_positions=positions,
        flat_tokens=flat_tokens,
        temperatures=temps,
        page_tables=None,
    )
    buf_ws.gather_workspace_state()

    assert buf_ex.populate_decode(
        member_slots=slots,
        member_positions=positions,
        flat_tokens=flat_tokens,
        temperatures=temps,
        page_tables=page_tables,
    )
    buf_ex.gather_workspace_state()
    torch.cuda.synchronize(device)

    for b, s in enumerate(slots):
        n_pages = len(page_tables[(s, KIND_MLA_LATENT)])
        assert torch.equal(buf_ws.page_table[b, :n_pages], buf_ex.page_table[b, :n_pages])
        assert buf_ws.page_counts[b].item() == n_pages
    assert torch.equal(buf_ws.positions, buf_ex.positions)
    assert torch.equal(buf_ws.safe_slot_idx, buf_ex.safe_slot_idx)
    assert torch.equal(buf_ws.swa_early_valid_begin, buf_ex.swa_early_valid_begin)
    assert torch.equal(buf_ws.swa_early_valid_end, buf_ex.swa_early_valid_end)
    assert torch.equal(buf_ws.swa_late_valid_begin, buf_ex.swa_late_valid_begin)
    assert torch.equal(buf_ws.swa_late_valid_end, buf_ex.swa_late_valid_end)
    assert torch.equal(buf_ws.swa_draft_valid_begin, buf_ex.swa_draft_valid_begin)
    assert torch.equal(buf_ws.swa_draft_valid_end, buf_ex.swa_draft_valid_end)
    assert torch.equal(buf_ws.rng_seed, buf_ex.rng_seed)
    assert torch.equal(buf_ws.rng_counter, buf_ex.rng_counter)
    for cr in buf_ws.unique_crs:
        assert torch.equal(buf_ws.idx_slot_mapping_by_cr[cr], buf_ex.idx_slot_mapping_by_cr[cr])

    # Verify divergent MLA != IDX page tables are gathered into separate page tables
    # when the native gather kernel supports out_page_table_idx, and still rejected when not.
    ws.set_slot_pages(slots[0], KIND_INDEX_K, 0, [999])
    assert not ws.slots_have_identical_mla_idx(slots)
    if buf_ws._supports_separate_idx_pt:
        assert buf_ws.populate_decode(
            member_slots=slots,
            member_positions=positions,
            flat_tokens=flat_tokens,
            temperatures=temps,
            page_tables=None,
        )
        buf_ws.gather_workspace_state()
        torch.cuda.synchronize(device)
        assert buf_ws.page_table[0, 0].item() == page_tables[(slots[0], KIND_MLA_LATENT)][0]
        assert buf_ws.page_table_idx[0, 0].item() == 999
        for src_lid, idx_meta in buf_ws.step_meta.indexer_metadata_by_source.items():
            assert idx_meta.block_table is buf_ws.page_table_idx
            assert buf_ws.step_meta.mla_metadata_by_source[src_lid].block_table is buf_ws.page_table
        # Legacy guard: if separate index tables are unavailable, mismatch must still be rejected.
        buf_ws._supports_separate_idx_pt = False
        try:
            assert not buf_ws.populate_decode(
                member_slots=slots,
                member_positions=positions,
                flat_tokens=flat_tokens,
                temperatures=temps,
                page_tables=None,
            )
            assert buf_ws.decode_rejection == "decode_mla_index_mismatch"
        finally:
            buf_ws._supports_separate_idx_pt = True
    else:
        assert not buf_ws.populate_decode(
            member_slots=slots,
            member_positions=positions,
            flat_tokens=flat_tokens,
            temperatures=temps,
            page_tables=None,
        )


@pytest.mark.gpu
@requires_cuda
def test_gpu_resident_lookahead_and_draft_buffer_and_cg_determinism() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg(max_pos=4096, page_tokens=64, vocab_size=4096)
    ws = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=256, device=device)

    for s in range(8):
        pages = [s * 8 + p for p in range(8)]
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, pages)
        ws.set_slot_pages(s, KIND_INDEX_K, 0, pages)
        ws.last_sampled_tokens[s] = 500 + s
        ws.draft_tokens[s] = torch.tensor([600 + s, 700 + s, 800 + s, 900 + s], dtype=torch.int32, device=device)
        ws.swa_early_valid_end[s] = 100 + s
        ws.rng_seed[s] = 42 + s
        ws.rng_counter[s] = s
        ws.draft_q_stats[s].fill_(float(s + 1))

    # 1. Decode CUDA Graph with GPU-resident USE_LAST_SAMPLED (60 deterministic replays).
    dec_bufs = StaticGraphStepBuffers(mode="decode", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0)
    assert dec_bufs.populate_decode(
        member_slots=[1, 3],
        member_positions=[101, 103],
        flat_tokens=[0, 0],
        temperatures=[0.0, 0.0],
        page_tables=None,
        input_source_flags=[INPUT_SRC_LAST_SAMPLED, INPUT_SRC_LAST_SAMPLED],
    )
    dec_bufs.gather_workspace_state()
    torch.cuda.synchronize(device)

    g_dec = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_dec):
        dec_bufs.gather_workspace_state()

    for step_idx in range(60):
        s0 = step_idx % 4
        s1 = (step_idx + 2) % 8
        ws.last_sampled_tokens[s0] = 1000 + step_idx
        ws.last_sampled_tokens[s1] = 2000 + step_idx
        assert dec_bufs.populate_decode(
            member_slots=[s0, s1],
            member_positions=[63 + step_idx, 127 + step_idx],
            flat_tokens=[0, 0],
            temperatures=[0.0, 0.0],
            page_tables=None,
            input_source_flags=[INPUT_SRC_LAST_SAMPLED, INPUT_SRC_LAST_SAMPLED],
        )
        g_dec.replay()
        pin_out, ev = dec_bufs.enqueue_d2h_tokens(2)
        if ev is not None:
            ev.synchronize()
        assert dec_bufs.input_ids[:2].cpu().tolist() == [1000 + step_idx, 2000 + step_idx]
        assert dec_bufs.positions[:2].cpu().tolist() == [63 + step_idx, 127 + step_idx]
        assert dec_bufs.page_table[0, :8].cpu().tolist() == [s0 * 8 + p for p in range(8)]
        assert dec_bufs.page_table[1, :8].cpu().tolist() == [s1 * 8 + p for p in range(8)]
        assert dec_bufs.rng_seed[:2].cpu().tolist() == [42 + s0, 42 + s1]

    # 2. Verify CUDA Graph with GPU-resident USE_DRAFT_BUFFER (member_tokens=None!).
    ver_bufs = StaticGraphStepBuffers(mode="verify", bucket_reqs=4, cfg=cfg, workspace=ws, ctx_regime=0)
    assert ver_bufs.populate_verify(
        member_slots=[2, 5],
        member_positions=[102, 105],
        member_tokens=None,
        member_qlens=[5, 3],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        page_tables=None,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_DRAFT_BUFFER],
    )
    ver_bufs.gather_workspace_state(gather_q_stats=True)
    torch.cuda.synchronize(device)

    g_ver = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ver):
        ver_bufs.gather_workspace_state(gather_q_stats=True)

    for step_idx in range(60):
        s0, s1 = 2, 5
        ws.last_sampled_tokens[s0] = 300 + step_idx
        ws.last_sampled_tokens[s1] = 400 + step_idx
        ws.draft_tokens[s0] = torch.tensor(
            [step_idx + 1, step_idx + 2, step_idx + 3, step_idx + 4],
            dtype=torch.int32,
            device=device,
        )
        ws.draft_tokens[s1] = torch.tensor(
            [step_idx + 11, step_idx + 12, 0, 0],
            dtype=torch.int32,
            device=device,
        )
        assert ver_bufs.populate_verify(
            member_slots=[s0, s1],
            member_positions=[63 + step_idx, 127 + step_idx],
            member_tokens=None,
            member_qlens=[5, 3],
            temperatures=[0.0, 0.0],
            draft_temperatures=[0.0, 0.0],
            page_tables=None,
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER, INPUT_SRC_DRAFT_BUFFER],
        )
        g_ver.replay()
        torch.cuda.synchronize(device)
        assert ver_bufs.input_ids[:8].cpu().tolist() == [
            300 + step_idx,
            step_idx + 1,
            step_idx + 2,
            step_idx + 3,
            step_idx + 4,
            400 + step_idx,
            step_idx + 11,
            step_idx + 12,
        ]
        assert ver_bufs.draft_mat[0, :4].cpu().tolist() == [
            step_idx + 1,
            step_idx + 2,
            step_idx + 3,
            step_idx + 4,
        ]
        assert ver_bufs.draft_mat[1, :2].cpu().tolist() == [step_idx + 11, step_idx + 12]
        assert ver_bufs.q_stats[0, 0, 0].item() == pytest.approx(3.0)
        assert ver_bufs.q_stats[1, 0, 0].item() == pytest.approx(6.0)


def test_overlapping_prefill_batches_keep_their_own_tables() -> None:
    from vllm.keel.models.deepseek_v41.prefill import PrefillMetadataPacker

    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
        packer = PrefillMetadataPacker(device)
        batches = [
            packer.pack(
                member_slots=[3, 5],
                member_positions=[0, 0],
                member_query_lens=[1, 1],
                flat_tokens=[4, 5],
                page_tables={(3, KIND_MLA_LATENT): [page], (5, KIND_MLA_LATENT): [7, 8]},
            )
            for page in (19, 20)
        ]
        for packed, page in zip(batches, (19, 20), strict=True):
            assert packed.block_table is not None
            assert packed.block_table.tolist() == [[page, -1], [7, 8]]


def test_busy_gc_only_interrupts_for_pressure_or_ceiling(monkeypatch):
    from vllm.keel.runtime import worker_gc

    now = 0.0
    counts = (700, 0, 0)
    monkeypatch.setattr(worker_gc.time, "monotonic", lambda: now)
    monkeypatch.setattr(worker_gc.gc, "get_count", lambda: counts)
    policy = worker_gc.WorkerGC()
    try:
        assert policy.generation_due(pressure_only=False) == 0
        assert policy.generation_due(pressure_only=True) is None
        for now in (30.0, 60.0, 299.99):
            assert not policy.busy_due()
            assert policy.generation_due(pressure_only=True) == 2
        now = 300.0
        assert policy.busy_due()
        policy.collect_idle(pressure_only=True)
        assert not policy.busy_due()
        for counts in ((250_000, 0, 0), (0, 60, 0)):
            assert policy.busy_due()
            assert policy.generation_due(pressure_only=True) == 2
    finally:
        policy.restore()


def test_idle_gc_reclaims_surviving_cycles_before_full_scan():
    import gc
    import weakref

    from vllm.keel.runtime.worker_gc import MINOR_PASSES, WorkerGC

    class Cycle:
        pass

    policy = WorkerGC()
    try:
        gc.collect()
        node = Cycle()
        node.link = node
        ref = weakref.ref(node)
        for _ in range(MINOR_PASSES):
            gc.collect(0)
        del node
        full = gc.get_stats()[2]["collections"]
        policy.collect_idle(pressure_only=True)
        assert ref() is not None
        policy.collect_idle(pressure_only=False)
        assert ref() is None
        assert gc.get_stats()[2]["collections"] == full
    finally:
        policy.restore()


@pytest.mark.parametrize("enabled", [True, False])
def test_idle_gc_restores_process_policy_on_exception(enabled, monkeypatch):
    import gc

    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import FlatPageTable, SlotState
    from vllm.keel.runtime.worker_gc import WorkerGC, idle_gc_enabled

    monkeypatch.delenv("KEEL_WORKER_GC_IDLE", raising=False)
    assert idle_gc_enabled()
    monkeypatch.setenv("KEEL_WORKER_GC_IDLE", "off")
    assert not idle_gc_enabled()
    table = FlatPageTable()
    table.set_range(3, 0, list(range(1024)))
    slot = SlotState(1, SamplingParams(), 64)
    assert gc.is_tracked(slot)
    for ids in (table.phys, table.pools, slot.draft_tokens, slot.generated_tokens):
        assert not gc.is_tracked(ids)
    before = gc.isenabled()
    try:
        (gc.enable if enabled else gc.disable)()
        with pytest.raises(RuntimeError, match="shutdown"):
            policy = WorkerGC()
            try:
                assert not gc.isenabled()
                cycles = [[] for _ in range(1000)]
                for item in cycles:
                    item.append(item)
                young = gc.get_stats()[0]["collections"]
                policy.collect_idle(pressure_only=False)
                assert gc.get_stats()[0]["collections"] > young
                raise RuntimeError("shutdown")
            finally:
                policy.restore()
        assert gc.isenabled() == enabled
    finally:
        (gc.enable if before else gc.disable)()


@pytest.mark.parametrize("extended", [False, True])
def test_native_workspace_schema_dispatch(extended):
    class Kernel:
        def __init__(self, names):
            args = ", ".join(f"Tensor? {name}" for name in names.split())
            self._schema = torch._C.parse_schema(f"kernel({args}) -> ()")

        def __call__(self, *args):
            self.args = args

    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=32,
                              device=torch.device("cpu"))
    plan = Kernel(
        "input_source_flags out_conf_mass" + (" ws_draft_ve" if extended else "")
    )
    gather = Kernel(
        "out_page_table_idx out_page_counts_idx out_causal_lim_1 out_causal_lim_2 "
        "sentinel_req out_committed_tokens out_seq_lens out_anchor_positions vocab_size"
        + (
            " out_new_ends out_comp_seq_lens_c1 out_comp_seq_lens_c2"
            if extended else ""
        )
    )
    for mode in ("verify", "mtp"):
        buf = StaticGraphStepBuffers(
            mode=mode, bucket_reqs=2, cfg=cfg, workspace=ws
        )
        buf._bind_gather_ops(gather, plan)
        buf.gather_workspace_state()
        assert gather.args[-4 if extended else -1] == cfg.vocab_size
        if mode == "verify":
            assert plan.args[-2 if extended else -1] is buf.confidence_mass_out
            if extended:
                assert plan.args[-1] is ws.swa_draft_valid_end
                assert gather.args[-3] is buf.new_ends
                assert gather.args[-2] is buf.comp_seq_lens_by_cr[1]
                assert gather.args[-1] is buf.comp_seq_lens_by_cr[2]
        elif extended:
            assert gather.args[-3:] == (None, None, None)

    reset = Kernel("ws_confidence_probs" if extended else "slot_ids")
    ws.draft_confidence_probs.zero_()
    ws._reset_device_slots(reset, [1], 0, None, True)
    if extended:
        assert reset.args[-1] is ws.draft_confidence_probs
        assert not ws.draft_confidence_probs.any()
    else:
        assert reset.args[-1] is True
        assert ws.draft_confidence_probs[1].eq(1).all()
    assert not ws.draft_confidence_probs[0].any()


def test_handoff_sampling_preserves_snapshot_counter_and_unrelated_rows():
    from vllm.keel.models.deepseek_v41.contract import _init_handoff_sampling

    ws = DeepSeekV41Workspace(
        _mini_cfg(), max_seqs=3, max_batch_tokens=32, device=torch.device("cpu")
    )
    ws.rng_counter.fill_(17)
    ws.draft_confidence_probs.zero_()
    ws.draft_tokens.fill_(8)
    ws.draft_q_stats.fill_(4)
    _init_handoff_sampling(ws, [
        (2, 0, 9, (), 20, False, 0, 37),
        (0, 1, 8, (), 2**64 - 1, True, 2**63, None),
    ])
    assert ws.rng_seed.tolist() == [-1, 0, 20]
    assert ws.rng_counter.tolist() == [-(2**63), 17, 17]
    assert ws.last_sampled_tokens.tolist() == [0, 0, 37]
    assert ws.draft_confidence_probs[:, 0].tolist() == [1, 0, 1]
    assert ws.draft_tokens[:, 0].tolist() == [0, 8, 0]
    assert ws.draft_q_stats[:, 0, 0].tolist() == [0, 4, 0]


def test_reset_batch_validates_all_targets_before_mutating_slots() -> None:
    ws = DeepSeekV41Workspace(
        _mini_cfg(), max_seqs=3, max_batch_tokens=32, device=torch.device("cpu")
    )
    ws.rng_seed.fill_(123)
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, [7])
    for slots, seeds in (([0, -1], [1, 2]), ([0, 0], [1, 2]), ([0, 1], [1])):
        with pytest.raises(ValueError):
            ws.reset_slots_batch(slots, init_rng_seeds=seeds)
        assert ws.rng_seed.tolist() == [123, 123, 123]
        assert ws.slot_page_counts[0].item() == 1
    ws.reset_slots_batch([0, 2], init_rng_seeds=[10, 11])
    assert ws.rng_seed.tolist() == [10, 123, 11]
    assert ws.slot_page_counts[0].item() == 0


@pytest.mark.gpu
@requires_cuda
def test_reset_slots_batch_handoff_and_precapture_zero_pollution() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg(max_pos=4096, page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=256, device=device)
    ws_fresh = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=256, device=device)

    # Dirty slots 0..7 across all tensors including SWA rings, C2 ckpt, and page tables.
    for s in range(8):
        ws.swa_early_valid_begin[s] = 10 + s
        ws.swa_early_valid_end[s] = 138 + s
        ws.swa_late_valid_begin[s] = 12 + s
        ws.swa_late_valid_end[s] = 140 + s
        ws.swa_draft_valid_begin[s] = 14 + s
        ws.swa_draft_valid_end[s] = 142 + s
        ws.rng_seed[s] = 999 + s
        ws.rng_counter[s] = 77 + s
        ws.last_sampled_tokens[s] = 33 + s
        ws.draft_tokens[s].fill_(44 + s)
        ws.draft_q_stats[s].fill_(1.5)
        ws.update_engram_lookback(s, [1, 2, 3])
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, [s, s + 1, s + 2])
        ws.set_slot_pages(s, KIND_INDEX_K, 0, [s, s + 1, s + 2])
        for lid in ws.c2_layer_ids:
            ws.c2_pending_latent[lid][s].fill_(2.5)
            ws.c2_pending_gate[lid][s].fill_(3.5)
            ws.c2_pending_pos[lid][s] = 55 + s
            ws.c2_pending_scratch_latent[lid][s].fill_(4.5)
            ws.c2_pending_scratch_gate[lid][s].fill_(5.5)
            ws.c2_pending_scratch_pos[lid][s] = 66 + s
    for ring in ws.swa_rings:
        ring[:8].fill_(7)
    for lid in ws.c2_layer_ids:
        ws.c2_ckpt_latent[lid].fill_(8.0)
        ws.c2_ckpt_gate[lid].fill_(9.0)
        ws.c2_ckpt_pos[lid].fill_(10)

    # 1. Test fused GPU handoff save_slot_state / load_slot_state on slot 0 -> slot 10.
    snap_pool = torch.zeros((4, ws.snapshot_layout.total_bytes), dtype=torch.uint8, device=device)
    ws.bind_swa_state_pool(snap_pool)
    ws.save_slot_state(slot=0, state_slot=1, position=142)
    ws.load_slot_state(slot=10, state_slot=1, position=142)
    torch.cuda.synchronize(device)

    assert ws.swa_early_valid_begin[10].item() == 10
    assert ws.swa_early_valid_end[10].item() == 138
    assert ws.swa_late_valid_begin[10].item() == 12
    assert ws.swa_late_valid_end[10].item() == 140
    assert ws.swa_draft_valid_begin[10].item() == 14
    assert ws.swa_draft_valid_end[10].item() == 142
    assert ws.rng_counter[10].item() == 77
    assert ws.engram_lookback[10].cpu().tolist() == [1, 2, 3]
    assert ws._engram_lookback_host[10] == [1, 2, 3]
    for lid in ws.c2_layer_ids:
        assert torch.equal(ws.c2_pending_latent[lid][10], ws.c2_pending_latent[lid][0])
        assert torch.equal(ws.c2_pending_gate[lid][10], ws.c2_pending_gate[lid][0])
        assert ws.c2_pending_pos[lid][10].item() == 55
        assert ws.c2_pending_scratch_pos[lid][10].item() == -1

    # Position mismatch cleanly truncates SWA ranges & resets C2 pos to -1, preserving prev_tokens.
    ws.load_slot_state(slot=11, state_slot=1, position=200, prev_tokens=(81, 82, 83))
    torch.cuda.synchronize(device)
    assert ws.swa_early_valid_begin[11].item() == 200
    assert ws.swa_early_valid_end[11].item() == 200
    assert ws.engram_lookback[11].cpu().tolist() == [81, 82, 83]
    for lid in ws.c2_layer_ids:
        assert ws.c2_pending_pos[lid][11].item() == -1

    # 2. Test precapture zero-pollution: `_reset_dummy_slots(ws, 8)` == spotless fresh workspace!
    _reset_dummy_slots(ws, 8)
    torch.cuda.synchronize(device)

    assert torch.equal(ws.swa_early_valid_begin[:8], ws_fresh.swa_early_valid_begin[:8])
    assert torch.equal(ws.swa_early_valid_end[:8], ws_fresh.swa_early_valid_end[:8])
    assert torch.equal(ws.swa_late_valid_begin[:8], ws_fresh.swa_late_valid_begin[:8])
    assert torch.equal(ws.swa_late_valid_end[:8], ws_fresh.swa_late_valid_end[:8])
    assert torch.equal(ws.swa_draft_valid_begin[:8], ws_fresh.swa_draft_valid_begin[:8])
    assert torch.equal(ws.swa_draft_valid_end[:8], ws_fresh.swa_draft_valid_end[:8])
    assert torch.equal(ws.engram_lookback[:8], ws_fresh.engram_lookback[:8])
    assert torch.equal(ws.last_sampled_tokens[:8], ws_fresh.last_sampled_tokens[:8])
    assert torch.equal(ws.draft_tokens[:8], ws_fresh.draft_tokens[:8])
    assert torch.equal(ws.draft_q_stats[:8], ws_fresh.draft_q_stats[:8])
    assert torch.equal(ws.rng_seed[:8], ws_fresh.rng_seed[:8])
    assert torch.equal(ws.rng_counter[:8], ws_fresh.rng_counter[:8])
    assert torch.equal(ws.slot_page_counts[:8], ws_fresh.slot_page_counts[:8])
    assert torch.equal(ws.slot_page_counts_idx[:8], ws_fresh.slot_page_counts_idx[:8])
    assert torch.equal(ws.slot_page_table_mla[:8], ws_fresh.slot_page_table_mla[:8])
    assert torch.equal(ws.slot_page_table_idx[:8], ws_fresh.slot_page_table_idx[:8])
    for r_cur, r_ref in zip(ws.swa_rings, ws_fresh.swa_rings, strict=True):
        assert torch.equal(r_cur[:8], r_ref[:8])
    for lid in ws.c2_layer_ids:
        assert torch.equal(ws.c2_pending_latent[lid][:8], ws_fresh.c2_pending_latent[lid][:8])
        assert torch.equal(ws.c2_pending_gate[lid][:8], ws_fresh.c2_pending_gate[lid][:8])
        assert torch.equal(ws.c2_pending_pos[lid][:8], ws_fresh.c2_pending_pos[lid][:8])
        assert torch.equal(ws.c2_ckpt_latent[lid], ws_fresh.c2_ckpt_latent[lid])
        assert torch.equal(ws.c2_ckpt_gate[lid], ws_fresh.c2_ckpt_gate[lid])
        assert torch.equal(ws.c2_ckpt_pos[lid], ws_fresh.c2_ckpt_pos[lid])

    # 3. Test precapture config parsers.
    assert _parse_precapture_temperatures((0.0, 0.6)) == (0.0, 0.6)
    assert _parse_precapture_spec_widths((2, 4)) == (4, 2)


@pytest.mark.gpu
@requires_cuda
def test_prefill_cpp_packer_matches_explicit_fallback() -> None:
    device = torch.device("cuda:0")
    cfg = _mini_cfg(max_pos=4096, page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=2048, device=device)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    slots = [1, 3]
    positions = [0, 64]
    qlens = [200, 150]
    flat_tokens = [i % 500 for i in range(sum(qlens))]
    page_tables: dict[tuple[int, int], list[int]] = {}
    for idx, s in enumerate(slots):
        pages = [idx * 10 + p for p in range(6)]
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, pages)
        ws.set_slot_pages(s, KIND_INDEX_K, 0, pages)
        page_tables[(s, KIND_MLA_LATENT)] = pages
        page_tables[(s, KIND_INDEX_K)] = pages
    torch.cuda.synchronize(device)

    pre_ws = builder.build_page_table_tensors(slots, None)
    plan_ws = builder.build_prefill_stage_plan(
        member_slots=slots,
        member_positions=positions,
        member_query_lens=qlens,
        member_wants_sample=[True, True],
        page_tables=None,
        precomputed_page_tables=pre_ws,
    )
    ids_ws, pos_ws, meta_ws = builder.build_with_input_ids(
        mode="prefill",
        member_slots=slots,
        member_positions=positions,
        member_query_lens=qlens,
        flat_tokens=flat_tokens,
        page_tables=None,
        prefill_plan=plan_ws,
        precomputed_page_tables=pre_ws,
    )

    pre_ex = builder.build_page_table_tensors(slots, page_tables)
    plan_ex = builder.build_prefill_stage_plan(
        member_slots=slots,
        member_positions=positions,
        member_query_lens=qlens,
        member_wants_sample=[True, True],
        page_tables=page_tables,
        precomputed_page_tables=pre_ex,
    )
    pos_ex, meta_ex = builder.build(
        mode="prefill",
        member_slots=slots,
        member_positions=positions,
        member_query_lens=qlens,
        page_tables=page_tables,
        prefill_plan=plan_ex,
        precomputed_page_tables=pre_ex,
    )
    torch.cuda.synchronize(device)

    assert ids_ws.cpu().tolist() == flat_tokens
    assert torch.equal(pos_ws, pos_ex)
    assert torch.equal(meta_ws.swa_metadata.query_spans, meta_ex.swa_metadata.query_spans)
    assert torch.equal(meta_ws.swa_metadata.row_requests, meta_ex.swa_metadata.row_requests)
    assert torch.equal(meta_ws.swa_metadata.query_tiles, meta_ex.swa_metadata.query_tiles)
    assert torch.equal(meta_ws.swa_metadata.page_table, meta_ex.swa_metadata.page_table)
    assert torch.equal(meta_ws.swa_metadata.page_counts, meta_ex.swa_metadata.page_counts)
    assert plan_ws is not None and plan_ex is not None
    assert plan_ws.draft_seed_matches_late == plan_ex.draft_seed_matches_late
    assert torch.equal(plan_ws.late_row_indices, plan_ex.late_row_indices)
    for src_lid in cfg.kv_source_layer_ids:
        assert torch.equal(
            meta_ws.indexer_metadata_by_source[src_lid].slot_mapping,
            meta_ex.indexer_metadata_by_source[src_lid].slot_mapping,
        )


@pytest.mark.gpu
@requires_cuda
def test_engine_depth2_pipelined_decode_cg_bit_exact() -> None:
    """End-to-end GPU CUDA Graph Decode test comparing sequential vs Depth-2 pipelined."""
    device = torch.device("cuda:0")
    # Use vocab_size = 16160 (matching SM90 sample_decode_step tp=8 shard width?
    # For tp=1 sample_decode_step expects full vocab shard width == 129280).
    # We test with a lightweight mock model whose forward_trunk outputs deterministic
    # hidden state derived directly from input_ids + positions, verifying GPU-resident
    # USE_LAST_SAMPLED chaining across 6 consecutive Depth-2 pipelined Decode CG steps.
    vocab_tp1 = 129280
    cfg = dataclasses.replace(
        _mini_cfg(max_pos=4096, page_tokens=64),
        vocab_size=vocab_tp1,
        kv_source_layer_ids=(),
        index_source_layer_ids=(),
        engram_layer_ids=(),
    )

    class _MockDecodeModel:
        engram = None
        draft = None
        mla_backend = None

        def __init__(self, dev: torch.device) -> None:
            self.dev = dev
            self._one_hot_base = torch.arange(vocab_tp1, dtype=torch.int32, device=dev)

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: Any,
            **_kwargs: Any,
        ) -> tuple[torch.Tensor, None]:
            # Return [T, 2] int32 packed as float32 carrying next target token = (id + 1) % 1000.
            nxt = ((input_ids + 1) % 1000).to(torch.float32).unsqueeze(1)
            return nxt, None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            # Build [T, vocab_tp1] float32 logits peaking strictly at token `hidden[t, 0]`.
            t = hidden.shape[0]
            logits = torch.zeros((t, vocab_tp1), dtype=torch.float32, device=self.dev)
            idx = hidden[:, 0].to(torch.int64).unsqueeze(1)
            logits.scatter_(1, idx, 10.0)
            return logits

    def _run_sequence(pipelined: bool, collect: bool = True) -> list[list[int]]:
        eng = DeepSeekV41KeelEngine(
            config=cfg,
            max_seqs=8,
            max_batch_tokens=256,
            dry_run=True,
            device=device,
            enable_cuda_graph=True,
        )
        eng.load_weights()
        eng.select(plan(eng.offer(NONCE)))
        eng.dry_run = False
        eng.model = _MockDecodeModel(device)
        eng.prepare()
        refs = [c.SlotRef(i, 1) for i in [0, 2]]
        ops = [
            replace(acquire(r, replace(SPEC, seed=i, max_new_tokens=32)), stream_id=i)
            for i, r in enumerate(refs, 1)
        ]
        batches = []
        for j in range(7):
            ms = [
                replace(
                    member(
                        p.StepAction.DECODE if j else p.StepAction.PREFILL,
                        ref=r,
                        pos=j,
                        producer=9 + j if j else 0,
                    ),
                    tokens_offset=0 if j else i,
                )
                for i, r in enumerate(refs)
            ]
            shape = p.StepShape(
                ExecMode.DECODE if j else ExecMode.PREFILL, 2, 2, 0, 0, 0
            )
            batches.append(
                c.StepSubmit(
                    10 + j,
                    [] if j else ops,
                    c.StepBatch(shape, 2, None, ms, [] if j else [100, 200], 0, b""),
                )
            )
        if pipelined:
            comps = [
                c.decode_step_done(b)
                for b in eng.run_batches_raw_pipelined(
                    [c.encode_step_submit(x) for x in batches]
                )
            ]
        else:
            comps = [eng.run_batch(b) for b in batches]
        # Confirm CUDA Graph was actually captured and replayed.
        assert eng.cuda_graph_runner.has_graph(ExecMode.DECODE, 2, (0, False))
        # Verify final GPU last_sampled_tokens matches exact chain: 100 -> 101..107, 200 -> 201..207.
        torch.cuda.synchronize(device)
        assert eng.workspace.last_sampled_tokens[0].item() == 107
        assert eng.workspace.last_sampled_tokens[2].item() == 207
        # Test ReleaseOp + AcquireOp skips redundant reset cleanly.
        release_slot(eng, 0)
        assert eng._slot_clean[0] is True
        eng.run_batch(
            c.StepSubmit(
                20,
                [
                    replace(
                        acquire(c.SlotRef(0, 2), replace(SPEC, seed=99)), stream_id=3
                    )
                ],
            )
        )
        assert eng._slot_clean[0] is False
        assert eng.workspace.rng_seed[0].item() == 99

        if not collect:
            assert all(len(reply.results) == 2 for reply in comps)
            return []
        return [[r.tokens[0] for r in c.results] for c in comps]

    seq_out = _run_sequence(pipelined=False, collect=True)
    pipe_out = _run_sequence(pipelined=True, collect=True)
    _run_sequence(pipelined=True, collect=False)

    expected = [[101 + k, 201 + k] for k in range(7)]
    assert seq_out == expected
    assert pipe_out == expected


def test_prefill_rejects_incomplete_packed_members():
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=16, device=torch.device("cpu")
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    with pytest.raises(ValueError, match="packed member layout"):
        builder.build_with_input_ids(
            mode="prefill",
            member_slots=[3, 1],
            member_positions=[0, 0],
            member_query_lens=[3, 2],
            flat_tokens=[11, 12, 21, 22],
        )
    ids, positions, _ = builder.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[0],
        member_query_lens=[1], flat_tokens=[17], member_cached_tokens=[],
    )
    assert ids.tolist() == [17] and positions.tolist() == [0]


def test_verify_reused_rows_do_not_keep_previous_pages_or_proposals():
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=32, device=torch.device("cpu")
    )
    buf = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=2, cfg=cfg, workspace=ws, stochastic=True,
        local_vocab_width=4, verify_width=3,
    )
    for slots, length in (([3, 1], 3), ([1, 2], 1)):
        assert buf.populate_verify(
            member_slots=slots,
            member_positions=[64 * (length - 1)] * 2,
            member_tokens=[[10, 11, 12], [20, 21]],
            temperatures=[1.0, 1.0],
            draft_temperatures=[1.0, 0.0],
            page_tables={
                (s, k): [10 * s + k] * length for s in slots for k in (0, 1)
            },
            q_logits_by_slot={s: torch.full((2, 4), float(s)) for s in slots if s != 2},
        )
    assert buf.row_requests.tolist() == [0, 0, 0, 1, 1, 2]
    assert buf.req_slot_ids.tolist() == [1, 2, -1]
    assert buf.page_table[:, :3].tolist() == [[10, -1, -1], [20, -1, -1], [-1] * 3]
    assert buf.page_table_idx[:, :3].tolist() == [[11, -1, -1], [21, -1, -1], [-1] * 3]
    assert buf.q_logits_3d[0, :2].eq(1).all()
    assert buf.q_logits_3d[1].eq(0).all()
    assert buf.populate_verify(
        member_slots=[2], member_positions=[0], member_tokens=[[10, 11]],
        temperatures=[0.0], draft_temperatures=[0.0], page_tables={},
    )
    assert buf.q_logits_3d.eq(0).all()


@pytest.mark.parametrize("slots, lengths", [([2, 2], [2, 3]), ([2, 0], [3, 2])])
def test_verify_rejects_ambiguous_slot_or_token_boundaries(slots, lengths):
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=3, max_batch_tokens=16, device=torch.device("cpu")
    )
    buf = StaticGraphStepBuffers(mode="verify", bucket_reqs=2, cfg=cfg, workspace=ws)
    assert not buf.populate_verify(
        member_slots=slots,
        member_positions=[0, 0],
        member_tokens=[[11, 12], [21, 22, 23]],
        member_qlens=lengths,
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
    )
    assert buf.req_slot_ids.tolist() == [-1, -1, -1]
