# SPDX-License-Identifier: Apache-2.0
"""Packed prompt staging, planar wraparound, and page-table transfer sizing."""

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops, prefill
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace


def _builder(device="cpu", slots=32):
    cfg = DeepSeekV41Config.from_dict(
        dict(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            max_position_embeddings=65536,
            compress_ratios=[0, 1, 1],
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
        )
    )
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=slots, max_batch_tokens=16384, device=torch.device(device)
    )
    return DeepSeekV41StepMetadataBuilder(cfg, ws)


def _batch(builder, lengths, decode=0):
    batch = len(lengths)
    _, meta = builder.build(
        mode="mixed" if decode else "prefill",
        member_slots=list(reversed(range(batch))),
        member_positions=[127 + i for i in range(batch)],
        member_query_lens=lengths,
        num_decodes_override=decode,
        page_tables={(s, k): [0, 1] for s in range(batch) for k in (0, 1)},
    )
    swa = meta.swa_metadata
    return swa.prefill_view if decode else swa


def test_skewed_batch_uses_compact_reusable_storage():
    builder = _builder()
    lengths = [7168] + [256] * 14
    swa = _batch(builder, lengths)
    slab = swa.prefill_swa_staging_rings
    assert slab.numel() == sum(lengths) * ops.SWA_ROW_BYTES
    assert [run.cap for run in swa.staging_runs] == [7168, 256]
    assert (
        slab.data_ptr() == _batch(builder, lengths).prefill_swa_staging_rings.data_ptr()
    )


def test_uniform_short_turns_keep_one_native_stride():
    swa = _batch(_builder(), [200] * 32)
    assert swa.prefill_swa_staging_cap == 224
    assert swa.prefill_swa_staging_rings.shape == (32, 224 * ops.SWA_ROW_BYTES)
    assert swa.prefill_swa_staging_slot_ids.tolist() == list(range(32))


@pytest.mark.parametrize(
    "lengths, eligible",
    [
        ([140, 1], True),
        ([141], False),
        ([769, 1, 1, 1], False),
        ([1] * 65, False),
        ([128] * 32, True),
    ],
)
def test_late_staging_graph_bounds(lengths, eligible):
    from vllm.keel.models.deepseek_v41.stage2_graph import (
        _supports_stage2_staging,
        select_stage2_bucket,
    )

    b = len(lengths)
    builder = _builder(slots=b)
    plan = builder.build_prefill_stage_plan(
        member_slots=list(reversed(range(b))),
        member_positions=[0] * b,
        member_query_lens=[n + 1 for n in lengths],
        member_wants_sample=[True] * b,
        member_late_from=[1] * b,
        page_tables={(s, k): list(range(16)) for s in range(b) for k in (0, 1)},
    )
    swa = plan.late_step_meta.swa_metadata
    rows = sum(lengths)
    assert _supports_stage2_staging(swa, plan, rows, b) is eligible
    if rows == 4096:
        assert plan.late_row_indices.numel() == rows
        assert builder.workspace.topk_indices_buffer.shape[0] >= rows
        assert select_stage2_bucket(rows, max_t=512) is None
        assert select_stage2_bucket(rows, max_t=4096) == rows


def test_stage2_slab_budget_includes_all_context_tables(monkeypatch):
    from vllm.keel.models.deepseek_v41.stage2_graph import (
        _Stage2StaticSlab,
        stage2_slab_bytes,
    )

    cfg = _builder().cfg
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", "4096")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0")
    slab = _Stage2StaticSlab(cfg=cfg, device=torch.device("cpu"), dtype=torch.bfloat16)
    tensors = [v for v in vars(slab).values() if isinstance(v, torch.Tensor)]
    for cols in (16, 512, 2048, 4096, 16385):
        tensors.extend(slab.get_page_tables(cols))
    assert stage2_slab_bytes(cfg, 16384, 8) == sum(t.nbytes for t in tensors)
    assert stage2_slab_bytes(cfg, 16384, 1) == 0
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    assert stage2_slab_bytes(cfg, 16384, 8) == 0


def test_stage2_reuses_slab_with_independent_index_pages_and_padding():
    from vllm.keel.models.deepseek_v41.stage2_graph import _Stage2StaticSlab

    builder = _builder()
    cfg = builder.cfg
    slab = _Stage2StaticSlab(
        cfg=cfg, device=torch.device("cpu"), dtype=torch.bfloat16, max_t=32, max_b=2
    )
    slab.reset_for_readonly_capture(32, 16)
    for slots in ([7, 3], [5]):
        b = len(slots)
        plan = builder.build_prefill_stage_plan(
            member_slots=slots,
            member_positions=[0] * b,
            member_query_lens=[9] * b,
            member_wants_sample=[True] * b,
            late_tail_tokens=8,
            page_tables={(s, k): [s + 10 * k] for s in slots for k in (0, 1)},
        )
        meta = plan.late_step_meta
        rows = 8 * b
        h, hc = cfg.hidden_size, cfg.hc_mult
        slab.populate_from_live(
            bucket_t=32,
            pt_cols=16,
            hidden_states=torch.ones(rows, h),
            residual=torch.ones(rows, hc, h),
            post_mix=torch.ones(rows, hc),
            res_mix=torch.ones(rows, hc, hc),
            pre_mix=torch.ones(rows, hc),
            late_positions=plan.late_positions,
            late_meta=meta,
            live_idx_pt=meta.indexer_metadata_by_source[1].block_table,
            plan=plan,
            run_draft_seed=False,
        )
        mla, idx = slab.get_page_tables(16)
        assert mla[:b, 0].tolist() == slots
        assert idx[:b, 0].tolist() == [s + 10 for s in slots]
        assert torch.all(slab.req_slot_ids[b:] == -1)
        assert torch.all(slab.row_requests[rows:] == slab.sentinel_req)
        assert torch.all(slab.query_spans[b:] == 0)
        assert torch.all(mla[b:] == -1) and torch.all(idx[b:] == -1)


@pytest.mark.parametrize("decode", [0, 1])
@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_wrapped_staging_matches_rectangular_commit(decode, device):
    from vllm.keel.models.deepseek_v41.attention import (
        _commit_staging,
        _insert_prefill_swa,
    )

    builder = _builder(device)
    lengths = [65, 769, 127, 77, 49]
    meta = _batch(builder, [1] * decode + lengths, decode)
    assert [run.cap for run in meta.staging_runs] == [128, 800, 128]
    positions = torch.cat(
        [
            torch.arange(127 + i + decode, 127 + i + decode + n)
            for i, n in enumerate(lengths)
        ]
    ).to(device)
    kv = torch.randn((sum(lengths), 512), dtype=torch.bfloat16, device=device)
    cos_sin = torch.randn((1024, 64), dtype=torch.float32, device=device)
    q = kv.unsqueeze(1).clone()
    ref_q = q.clone()
    _insert_prefill_swa(meta, kv, q, positions, cos_sin)
    got = torch.zeros_like(builder.workspace.swa_rings[0])
    _commit_staging(meta, got)
    expected = torch.zeros_like(got)
    cap = 800
    stride = cap * ops.SWA_ROW_BYTES
    rings = torch.empty((len(lengths), stride), device=device, dtype=torch.uint8)
    ops.swa_rope_quant_insert(
        kv,
        ref_q,
        positions,
        cos_sin,
        rings,
        torch.arange(len(lengths), device=device, dtype=torch.int32),
        meta.row_requests,
        cap,
        stride,
    )
    ops.swa_prefill_commit(
        rings,
        expected,
        meta.req_slot_ids,
        meta.query_spans,
        cap,
        stride,
        meta.swa_ring_cap,
        meta.swa_ring_stride_bytes,
    )
    assert torch.equal(got, expected)
    assert torch.equal(q, ref_q)


@pytest.mark.parametrize("pages, copies", [(4, 4), (1024, 30)])
def test_sparse_slots_bound_padding_for_wide_page_tables(pages, copies):
    ws = _builder(slots=128).workspace
    updates = [(s, k, 0, list(range(pages))) for s in range(0, 126, 9) for k in (0, 1)]
    assert prefill.apply_set_page_table_batch(ws, updates) == copies
    for s in range(128):
        assert ws.slot_page_counts[s].item() == (pages if s % 9 == 0 and s < 126 else 0)
        assert ws._slot_mla_eq_idx[s]
    assert torch.equal(ws.slot_page_table_mla, ws.slot_page_table_idx)


def test_dense_64_turn_suffixes_publish_two_tables_without_count_rewrites():
    ws = _builder(slots=64).workspace
    full = [(s, k, 0, list(range(68))) for s in range(64) for k in (0, 1)]
    assert prefill.apply_set_page_table_batch(ws, full) == 4
    delta = [(s, k, 64, [s] * 4) for s in range(64) for k in (0, 1)]
    assert prefill.apply_set_page_table_batch(ws, delta) == 2
    expected = torch.arange(64, dtype=torch.int32)[:, None].expand(-1, 4)
    for table in (ws.slot_page_table_mla, ws.slot_page_table_idx):
        assert torch.equal(table[:, 64:68], expected)
        assert torch.all(table[:, 63] == 63)
    assert all(ws._slot_mla_eq_idx)


@pytest.mark.parametrize("depth2", [None, "1"])
def test_offer_keeps_tail_140_implicit_and_negotiates_128(monkeypatch, depth2):
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine

    if depth2 is None:
        monkeypatch.delenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", raising=False)
    else:
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_DEPTH2", depth2)
    cfg = _builder().cfg
    identities = []
    for rows in (140, 128):
        engine = DeepSeekV41KeelEngine(
            config=cfg,
            max_seqs=4,
            max_batch_tokens=256,
            dry_run=True,
            device="cpu",
            prefill_late_prune_tail=rows,
        )
        engine.load_weights()
        offer = engine.offer(list(range(16)))
        identities.append(offer["identity"])
        names = {d["name"] for d in offer["extensions"]}
        assert ("prefill_late_tail_128" in names) == (rows == 128)
        assert ("prefill_depth2" in names) == (depth2 == "1")
    for key in ("prefix_fingerprint", "handoff_fingerprint", "numerical_config"):
        assert identities[0][key] != identities[1][key]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native SM90 MLA")
def test_native_mla_current_views_point_to_each_planar_run():
    from vllm.keel.models.deepseek_v41.mla_kernels import (
        Sm90NativeSparseMlaBackend,
        _shared_write_range,
    )

    if (
        torch.cuda.get_device_capability()[0] != 9
        or not ops.has_native_batch_mla_views()
    ):
        pytest.skip("requires SM90 native batch views")
    builder = _builder("cuda")
    lengths = [65, 769, 127, 77, 49]
    meta = _batch(builder, lengths)
    backend = Sm90NativeSparseMlaBackend(tp_size=4)
    rings = builder.workspace.swa_rings[:2]
    backend.prepare_step_views(rings, meta, use_prefill_staging=True)
    buf, _, layers, shared = backend._active_batch_views[id(meta)]
    assert shared and layers == 2
    start, width = _shared_write_range(len(lengths), layers)
    assert width == 24
    views = buf[start : start + width * len(lengths)].view(torch.int64).view(-1, 3)
    expected = []
    for run in meta.staging_runs:
        for row in run.rings:
            base = row.data_ptr()
            expected.append([base, base + run.cap * ops.SWA_DATA_BYTES, run.cap])
    actual = views.cpu()
    actual[:, 2] &= 0xFFFF_FFFF
    assert actual.tolist() == expected


def test_chunk_page_fragments_publish_final_order_once():
    ws = _builder().workspace
    updates = [(3, k, i, [i + 256 * k]) for i in range(256) for k in (0, 1)]
    updates += [(3, 0, 154, [777, 778]), (3, 0, 155, [779])]
    copies = prefill.apply_set_page_table_batch(ws, updates)
    expected = torch.arange(256, dtype=torch.int32)
    assert torch.equal(ws.slot_page_table_idx[3, :256], expected + 256)
    expected[154:156] = torch.tensor([777, 779])
    assert torch.equal(ws.slot_page_table_mla[3, :256], expected)
    assert not ws.slots_have_identical_mla_idx([3])
    assert copies == 4


def test_prefill_graph_rebinds_ragged_slots_and_prefix_write_guards():
    from vllm.keel.models.deepseek_v41.stage2_graph import _PrefillSlab

    builder = _builder()
    slab = _PrefillSlab(builder.cfg, torch.device("cpu"), 1152)
    for slots, lengths in (([7, 2, 5, 1], [1056, 32, 32, 32]), ([3], [1152])):
        tables = {
            (s, k): list(range(64 * k + s, 64 * k + s + 24))
            for s in slots
            for k in (0, 1)
        }
        ids, positions, meta = builder.build_with_input_ids(
            mode="prefill",
            member_slots=slots,
            member_positions=[64] * len(slots),
            member_query_lens=lengths,
            member_cached_tokens=[80] * len(slots),
            flat_tokens=list(range(sum(lengths))),
            page_tables=tables,
        )
        slab.bind(ids, positions, meta, 1152, 32)
        b = len(slots)
        assert slab.prefill_swa_staging_slot_ids[:b].tolist() == list(range(b))
        assert slab.req_slot_ids[:b].tolist() == slots
        assert torch.all(slab.req_slot_ids[b:] == -1)
        assert torch.all(slab.req_cached_tokens[:b] == 80)
        assert torch.all(slab.index_slots[1][:16] == -1)
        assert slab.index_slots[1][16] == (64 + slots[0] + 1) * 64 + 16
        for kind, table in enumerate(slab.get_page_tables(32)):
            assert table[:b, 0].tolist() == [64 * kind + s for s in slots]
            assert torch.all(table[b:] == -1)
    slab.reset_for_readonly_capture(1152, 32)
    assert torch.all(slab.index_slots[1] == -1)
    assert torch.all(slab.req_slot_ids == -1)
