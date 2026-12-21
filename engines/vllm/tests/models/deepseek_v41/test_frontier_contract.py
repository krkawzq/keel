# SPDX-License-Identifier: Apache-2.0
"""vendor.deepseek_v41.frontier_restore contract, wire parity,
Draft-enabled reusable frontier, compatibility tag isolation, zero-sync CUDA
frontier load, snapshot_covers short/empty handoff, and Mixed-step splitting.
"""

from __future__ import annotations

import os
import struct
from dataclasses import replace

import pytest
import torch

from tests.keel.helpers.frontier import (
    _tiny_cfg,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41.contract import (
    FRONTIER_FLAG_DROP_LATE_DRAFT,
    FRONTIER_FLAG_HAS_PENDING_C2_MASK,
    FRONTIER_FLAG_HAS_PRIVATE_TAIL,
    FRONTIER_FLAG_IS_HANDOFF,
    FRONTIER_GROUP_DRAFT,
    FRONTIER_GROUP_EARLY,
    FRONTIER_GROUP_LATE,
    FRONTIER_RESTORE_BYTES,
    FRONTIER_RESTORE_DIGEST,
    FRONTIER_RESTORE_VERSION,
    FrontierRestoreExt,
    decode_frontier_restore,
    validate_frontier_restore,
)
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    _compute_compat_tags,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepMember,
    StepMemberPrefillExt,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    KIND_SWA_STATE,
    compute_frontier_group_bounds,
)

NONCE = "0123456789abcdef0123456789abcdef"


def _gen_spec(prompt_len: int, max_new_tokens: int, seed: int) -> c.GenerationSpec:
    return c.GenerationSpec(
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
        seed=seed,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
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


def _attach_pools(engine: DeepSeekV41KeelEngine, *, num_pages: int = 16, num_snaps: int = 4) -> None:
    ws = engine.workspace
    assert ws is not None
    dev = engine.device
    cfg = engine.cfg
    assert cfg is not None
    mla_parts = [
        torch.zeros(
            (num_pages, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.mla_bytes_per_token),
            dtype=torch.uint8,
            device=dev,
        )
        for lid in cfg.kv_source_layer_ids
    ]
    idx_parts = [
        torch.zeros(
            (num_pages, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.index_k_bytes_per_token),
            dtype=torch.uint8,
            device=dev,
        )
        for lid in cfg.kv_source_layer_ids
    ]
    swa_pool = torch.zeros(
        (num_snaps, ws.snapshot_layout.total_bytes),
        dtype=torch.uint8,
        device=dev,
    )
    ws.bind_mla_latent_pool(mla_parts)
    ws.bind_index_k_pool(idx_parts)
    ws.bind_swa_state_pool(swa_pool, ws.snapshot_layout.total_bytes)
    engine._pool_by_kind[KIND_MLA_LATENT] = 1
    engine._pool_by_kind[KIND_INDEX_K] = 2
    engine._pool_by_kind[KIND_SWA_STATE] = 3


def test_frontier_restore_size_and_digest() -> None:
    assert FRONTIER_RESTORE_BYTES == 96
    assert (
        FRONTIER_RESTORE_DIGEST
        == "40fdb8ad5718d81f09f4bc32b862dd77b54f431fcee2ef62bad70c75fbe01372"
    )


@pytest.mark.parametrize("generated", [0, 3])
def test_tp4_cut_rebinds_node_pages_and_preserves_rank_state(monkeypatch, generated):
    import json
    from contextlib import ExitStack
    from dataclasses import asdict

    from tests.keel.helpers.coordinator import NONCE, REF, RW, SPEC, acquire, plan
    from tests.keel.helpers.elastic import TARGET, bind_dsv_regions
    from tests.keel.helpers.rpc import freeze_request, manifest, sha
    from vllm.keel.runtime import elastic_ranks as ranks
    from vllm.keel.runtime.elastic_wire import standard_call
    from vllm.keel.runtime.tp_worker import merge_offers

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    cfg = replace(_tiny_cfg(), engram_layer_ids=(1,))
    prompt = 191 if generated else 320
    cursor = prompt + generated - 1 if generated else 129
    protected = 128 if generated else 256
    tokens = [10, 11, 12][:generated]
    spec = replace(SPEC, prompt_len=prompt)
    count = (max(cursor, protected) + cfg.page_tokens - 1) // cfg.page_tokens
    with ExitStack() as cleanup:
        engines, offers = [], []
        for rank in range(4):
            engine = DeepSeekV41KeelEngine(
                config=cfg,
                tp_size=4,
                rank=rank,
                max_seqs=2,
                max_batch_tokens=64,
                dry_run=True,
                device="cpu",
            )
            cleanup.callback(engine.shutdown)
            engine.load_weights()
            offers.append(engine.offer(NONCE))
            engines.append(engine)
        selected = plan(merge_offers(offers, 4))
        assert selected["generation"]["exact_resume"]
        frozen = []
        exported = []
        req = dict(
            freeze_request(prompt, tokens), kv_cursor=cursor, protected_end=protected
        )
        for engine, offer in zip(engines, offers, strict=True):
            engine.select(selected)
            bind_dsv_regions(engine, offer)
            engine.prepare()
            ws, rank = engine.workspace, engine.rank
            pages = list(range(count))
            ops = [acquire(spec=spec)]
            for kind in (KIND_MLA_LATENT, KIND_INDEX_K):
                ops.append(
                    c.MapPagesOp(
                        REF, kind, kind + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, pages
                    )
                )
            engine.run_batch(c.StepSubmit(1, ops))
            suffix = c.ExtWriter()
            suffix.push(
                engine.registry.ids["restore", "vendor.deepseek_v41.engram_lookback"],
                True,
                struct.pack("<QI3I", cursor, 3, 9, 10, 11),
            )
            engine.slots.restore(
                c.RestoreOp(
                    REF,
                    prompt,
                    cursor,
                    128,
                    generated,
                    spec.max_new_tokens,
                    spec.seed,
                    17,
                    pending_token=tokens[-1] if tokens else None,
                    history_tokens=tokens,
                    ext=suffix.to_bytes(),
                ),
                engine,
            )
            for group in ("early", "late", "draft"):
                ws.advance_swa_range(0, group, cursor - 128, cursor)
            for ring in ws.swa_rings:
                ring[0].fill_(rank + 1)
            for lid in ws.c2_layer_ids:
                ws.c2_pending_pos[lid][0] = cursor - 1
                ws.c2_pending_latent[lid][0].fill_(rank + 11)
                ws.c2_pending_gate[lid][0].fill_(rank + 21)
            ws.rng_seed[0] = -3
            ws.rng_counter[0] = 17
            frozen.append(
                engine.ext_call("std.slot_freeze", {"freeze_slot": req}, [])[0]
            )
            src = dict(slot=asdict(REF))
            exported.append(
                engine.ext_call("std.cut_receipt", {"export_slot_state": src}, [])[0]
            )
            for cache in (*ws.mla_latent_caches.values(), *ws.index_k_caches.values()):
                cache.fill_(rank + 31)

        group = ranks.collect("freeze_slot", frozen, asdict(REF))["frozen"]
        raw = ranks.collect("export_slot_state", exported, asdict(REF))["exported"][
            "state"
        ]
        assert sha(raw) == group["receipt"]["cut"]["state_digest"]
        assert len(raw) > 128 << 10
        targets = list(reversed(range(8 - count, 8)))
        maps = [
            dict(kind=i, region=i + 1, pages=targets)
            for i in (KIND_MLA_LATENT, KIND_INDEX_K)
        ]
        target = dict(slot=asdict(TARGET), owner_epoch=8)
        body = dict(
            **target,
            manifest=manifest(
                engines[0], group["receipt"], group["codec"], raw, spec, tokens
            ),
            state=raw,
            maps=maps,
            spec=dict(asdict(spec), ext=[]),
        )
        params = standard_call("resume_manifest", dict(import_slot_inactive=body))
        meta, pieces = ranks.scatter(params, 4)
        planes = set()
        agreements = set()
        for engine in engines:
            rank, ws = engine.rank, engine.workspace
            part = pieces[0][rank]
            data = json.loads(bytes(part))
            planes.add(data["model"]["planes"])
            expected = (
                len(ws.swa_rings) * cfg.sliding_window * cfg.swa_bytes_per_token
                + len(ws.c2_layer_ids) * cfg.head_dim * 8
            )
            assert len(data["model"]["planes"]) == 4 * ((expected + 2) // 3)
            if rank == 3:
                with pytest.raises(ValueError, match="invalid TP import"):
                    ranks.local_params(ranks.import_frame(meta, pieces, 0), rank)
                short = [maps[0], dict(maps[1], pages=targets[:-1])]
                incomplete = dict(meta, body=dict(meta["body"], maps=short))
                with pytest.raises((KeyError, ValueError)):
                    engine.elastic_control(
                        ranks.local_params(ranks.import_frame(incomplete, pieces, rank), rank)
                    )
                assert engine.slots.get(TARGET.slot) is None
                assert int(ws.rng_counter[TARGET.slot]) == 0
                occupied = [dict(maps[0], pages=[0, *targets[1:]]), maps[1]]
                conflict = dict(meta, body=dict(meta["body"], maps=occupied))
                packet = ranks.import_frame(conflict, pieces, rank)
                with pytest.raises(ValueError, match="page still owned"):
                    engine.elastic_control(ranks.local_params(packet, rank))
                assert engine.slots.get(TARGET.slot) is None
                assert engine.slots.require(REF).frozen
            local = ranks.local_params(ranks.import_frame(meta, pieces, rank), rank)
            agreements.add(engine.elastic_control(local)[0]["agreement"])
            st = engine.slots.require(TARGET)
            assert st.staged_inactive and st.position == cursor
            assert st.protected_r == protected
            assert int(ws.rng_seed[1]) == -3 and int(ws.rng_counter[1]) == 17
            assert ws.engram_lookback[1].tolist() == [9, 10, 11]
            assert int(ws.last_sampled_tokens[1]) == (12 if generated else 0)
            assert ws.slot_page_table_mla[1, :count].tolist() == targets
            assert ws.slot_page_table_idx[1, :count].tolist() == targets
            restored = ws.export_cut(st, protected=protected)
            assert restored["planes"] == data["model"]["planes"]
            assert restored["ranges"] == [cursor - 128, cursor] * 3
            assert restored["c2"] == [cursor - 1] * len(ws.c2_layer_ids)
            for cache in (*ws.mla_latent_caches.values(), *ws.index_k_caches.values()):
                assert (cache == rank + 31).all()
        assert len(planes) == 4
        assert len(agreements) == 1
        for engine in engines:
            engine.ext_call("std.slot_activate", {"activate_slot": target}, [])
            assert not engine.slots.require(TARGET).staged_inactive


def test_offer_enables_reusable_frontier_with_draft_and_isolates_truncation_policy() -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    # 1. Draft enabled + reusable_frontier=True (no-draft gate removed!)
    eng_draft_on = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device="cpu"
    )
    eng_draft_off = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=False, device="cpu"
    )
    eng_other_policy = DeepSeekV41KeelEngine(
        config=cfg,
        dry_run=True,
        enable_draft=True,
        reusable_frontier=True,
        truncation_policy="legacy_replay_v0",
        device="cpu",
    )
    for e in (eng_draft_on, eng_draft_off, eng_other_policy):
        e.load_weights()

    o_on = eng_draft_on.offer(NONCE)
    o_off = eng_draft_off.offer(NONCE)
    o_other = eng_other_policy.offer(NONCE)
    hints = o_on["execution_options"][0]["scheduling"]
    assert hints["fused_max_members"] == 8
    assert hints["promoted_width"] == 5
    assert hints["promotion_max_members"] == 12
    assert hints["unconditional_members"] == 4
    assert hints["adaptive_min_members"] == 32
    assert hints["costs"]["marginal_ppm"][-1] == [55000, 50000, 15000]
    assert hints["costs"]["promotion_ppm"] == 49200

    # vendor.deepseek_v41.frontier_restore advertised with exact digest & max_bytes=96.
    fr_descs = [
        d
        for d in o_on["extensions"]
        if d["namespace"] == "vendor.deepseek_v41" and d["name"] == "frontier_restore"
    ]
    assert len(fr_descs) == 1
    assert fr_descs[0]["schema_digest"] == FRONTIER_RESTORE_DIGEST
    assert fr_descs[0]["max_bytes"] == 96
    assert fr_descs[0]["scope"] == "restore"
    assert fr_descs[0]["required"] is True

    # Reusable frontier works WITH draft enabled (all Early + Late + Draft layers included!).
    swa_on = o_on["kv_kinds"][-1]
    assert swa_on["name"] == "swa_state"
    assert swa_on["schema"].get("reusable") is True
    assert eng_draft_on.workspace.snapshot_layout.num_swa_layers == cfg.total_layers

    # Optional reusable_frontier toggle does NOT change prefix/handoff storage compatibility tags.
    assert o_on["identity"]["prefix_fingerprint"] == o_off["identity"]["prefix_fingerprint"]
    assert o_on["identity"]["handoff_fingerprint"] == o_off["identity"]["handoff_fingerprint"]

    # Two incompatible truncation policies NEVER share a physical cache domain!
    assert o_on["identity"]["prefix_fingerprint"] != o_other["identity"]["prefix_fingerprint"]
    assert o_on["identity"]["handoff_fingerprint"] != o_other["identity"]["handoff_fingerprint"]
    assert _compute_compat_tags(
        cfg, 1, "m", True, True, "", truncation_policy="frontier_v1"
    ) != _compute_compat_tags(
        cfg, 1, "m", True, True, "", truncation_policy="legacy_replay_v0"
    )


def test_decode_and_reject_malformed_frontier_restore_before_mutation() -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device="cpu"
    )
    eng.load_weights()
    offer = eng.offer(NONCE)
    eng.select(_make_plan(offer))
    _attach_pools(eng)
    ws = eng.workspace
    assert ws is not None

    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]
    slot_ref = c.SlotRef(0, 1)
    spec = _gen_spec(200, 16, 42)
    eng.slots.install(eng.slots.build(c.AcquireOp(slot_ref, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, spec), eng))
    # Mark slot 0 with distinctive sentinel ranges to prove failed restores do NOT mutate workspace.
    ws.swa_early_valid_begin[0] = 17
    ws.swa_early_valid_end[0] = 33
    ws.swa_late_valid_begin[0] = 19
    ws.swa_late_valid_end[0] = 35

    good = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=0,
        source_position=128,
        restore_cursor=128,
        protected_end=128,
        late_from=128,
        early_begin=0,
        early_end=128,
        late_begin=0,
        late_end=128,
        draft_begin=0,
        draft_end=128,
        pending_c2_mask=0,
        selected_groups_mask=FRONTIER_GROUP_EARLY | FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT,
    )
    assert decode_frontier_restore(good.encode()) == good

    bad_cases = [
        # Wrong byte length
        b"\x00" * 32,
        # Wrong version
        replace(good, version=2).encode(),
        # Unknown flags
        replace(good, flags=0x80).encode(),
        # C > F
        replace(good, source_position=100).encode(),
        # Odd cursor without pending C2
        replace(
            good,
            flags=FRONTIER_FLAG_HAS_PRIVATE_TAIL,
            source_position=129,
            restore_cursor=129,
            late_from=129,
            early_end=129,
            late_end=129,
            draft_end=129,
        ).encode(),
        # Even cursor with pending C2 flag
        replace(good, flags=FRONTIER_FLAG_HAS_PENDING_C2_MASK, pending_c2_mask=0b11).encode(),
        # DROP_LATE_DRAFT with non-empty Late
        replace(good, flags=FRONTIER_FLAG_DROP_LATE_DRAFT).encode(),
        # Handoff flag mismatch with op.handoff=False
        replace(good, flags=FRONTIER_FLAG_IS_HANDOFF).encode(),
    ]

    for idx, raw_payload in enumerate(bad_cases):
        w = c.ExtWriter(160)
        w.push(fr_id, True, raw_payload)
        cur = 129 if idx == 4 else 128
        op = c.RestoreOp(
            slot_ref=slot_ref,
            prompt_len=200,
            cursor_c=cur,
            protected_r=128,
            generated_g=0,
            original_budget=16,
            rng_seed=42,
            rng_state=0,
            snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, 0, 0)],
            ext=w.to_bytes(),
        )
        with pytest.raises(ValueError):
            eng.slots.restore(op, eng)
        # Workspace & slot state MUST remain completely untouched after every rejected payload!
        assert int(ws.swa_early_valid_begin[0].item()) == 17
        assert int(ws.swa_early_valid_end[0].item()) == 33
        assert int(ws.swa_late_valid_begin[0].item()) == 19
        assert int(ws.swa_late_valid_end[0].item()) == 35
        assert eng.slots.get(0).position == 0


def test_snapshot_covers_accepts_short_and_empty_intervals_and_save_zeroes_unused() -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng)
    ws = eng.workspace
    assert ws is not None

    # Poison destination snapshot slot with 0xA5 before SaveOp.
    ws.swa_state_pool[0].fill_(0xA5)
    # Configure slot 0 with a short genuine interval [8192, 8224) (only 32 rows, NOT 128!)
    # and an explicitly empty Draft interval [8224, 8224).
    ws.swa_early_valid_begin[0] = 8192
    ws.swa_early_valid_end[0] = 8224
    ws.swa_late_valid_begin[0] = 8192
    ws.swa_late_valid_end[0] = 8224
    ws.swa_draft_valid_begin[0] = 8224
    ws.swa_draft_valid_end[0] = 8224
    for lid in ws.c2_layer_ids:
        ws.c2_pending_pos[lid][0] = -1

    slot_ref = c.SlotRef(0, 1)
    spec = _gen_spec(8224, 16, 11)
    st = eng.slots.build(
        c.AcquireOp(slot_ref, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.PRODUCE, 0, spec), eng
    )
    st.position = 8224
    eng.slots.install(st)

    save_op = c.SaveOp(
        slot_ref=slot_ref,
        position=8224,
        handoff=True,
        targets=[c.SaveTarget(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, 0, 0)],
    )
    eng.save_state(st, save_op)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # 1. Unused/disabled Draft ring region in snapshot MUST be zeroed (zero_unused=True)!
    layout = ws.snapshot_layout
    draft_layer_start = layout.swa_offset + cfg.num_hidden_layers * layout.swa_layer_bytes
    draft_layer_end = layout.swa_offset + layout.num_swa_layers * layout.swa_layer_bytes
    assert int(ws.swa_state_pool[0, draft_layer_start:draft_layer_end].sum().item()) == 0

    # 2. snapshot_covers MUST accept short genuine [8192, 8224) + explicitly empty Draft [8224, 8224)!
    assert ws.snapshot_covers(0, 8224, require_full_window=False, check_draft=True) is True
    assert ws.snapshot_covers(0, 8223, require_full_window=False, check_draft=True) is False

    # 3. Corrupt interval (non-empty end != F) MUST be rejected by snapshot_covers!
    ws.swa_early_valid_begin[0] = 8100
    ws.swa_early_valid_end[0] = 8220
    eng.save_state(st, save_op)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    assert ws.snapshot_covers(0, 8224, require_full_window=False, check_draft=True) is False


@pytest.mark.parametrize("n_val", [1, 32, 128, 139, 140, 141, 180, 255, 256, 257])
@pytest.mark.parametrize("offset", [0, 1, 63, 64, 127, 128, 129])
def test_cuda_frontier_restore_wire_sweep_zero_sync(
    n_val: int, offset: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng)
    ws = eng.workspace
    assert ws is not None

    # Save a frontier snapshot at F=8192 (full 128-row history [8064, 8192) across Early/Late/Draft).
    f_pos = 8192
    ws.swa_early_valid_begin[0] = f_pos - 128
    ws.swa_early_valid_end[0] = f_pos
    ws.swa_late_valid_begin[0] = f_pos - 128
    ws.swa_late_valid_end[0] = f_pos
    ws.swa_draft_valid_begin[0] = f_pos - 128
    ws.swa_draft_valid_end[0] = f_pos
    ws.rng_counter[0] = 999
    ws.save_slot_state(0, 0, f_pos, sync=True, zero_unused=True)

    # Cross-request frontier restore MUST NEVER call synchronous snapshot_covers!
    def _forbid_sync_header_read(*args, **kwargs):
        raise AssertionError("cross-request frontier restore must not call snapshot_covers!")

    monkeypatch.setattr(ws, "snapshot_covers", _forbid_sync_header_read)

    common = f_pos - offset
    c_pos = common - (common % 2)  # even cut (no odd pending at C < F or F=8192)
    r_pos = (c_pos // cfg.page_tokens) * cfg.page_tokens
    p_len = c_pos + n_val
    l_pos = max(c_pos, p_len - 140)
    early_rng, late_rng, draft_rng = compute_frontier_group_bounds(
        cut_pos=c_pos,
        prompt_len=p_len,
        saved_early=(f_pos - 128, f_pos),
        saved_late=(f_pos - 128, f_pos),
        saved_draft=(f_pos - 128, f_pos),
        source_matches=True,
        sliding_window=128,
        late_tail_tokens=140,
    )
    flags = 0
    if n_val > 140:
        flags |= FRONTIER_FLAG_DROP_LATE_DRAFT
    if c_pos > r_pos:
        flags |= FRONTIER_FLAG_HAS_PRIVATE_TAIL
    sel_mask = 0
    if early_rng[0] < early_rng[1]:
        sel_mask |= FRONTIER_GROUP_EARLY
    if late_rng[0] < late_rng[1]:
        sel_mask |= FRONTIER_GROUP_LATE
    if draft_rng[0] < draft_rng[1]:
        sel_mask |= FRONTIER_GROUP_DRAFT

    fr = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=flags,
        source_position=f_pos,
        restore_cursor=c_pos,
        protected_end=r_pos,
        late_from=l_pos,
        early_begin=early_rng[0],
        early_end=early_rng[1],
        late_begin=late_rng[0],
        late_end=late_rng[1],
        draft_begin=draft_rng[0],
        draft_end=draft_rng[1],
        pending_c2_mask=0,
        selected_groups_mask=sel_mask,
    )
    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]
    w = c.ExtWriter(160)
    w.push(fr_id, True, fr.encode())

    slot_ref = c.SlotRef(1, 1)
    spec = _gen_spec(p_len, 16, 777)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(slot_ref, 2, c.AttemptId(2, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, spec), eng
        )
    )
    ws.rng_counter[1] = 12345
    ws.last_sampled_tokens[1] = 88

    op = c.RestoreOp(
        slot_ref=slot_ref,
        prompt_len=p_len,
        cursor_c=c_pos,
        protected_r=r_pos,
        generated_g=0,
        original_budget=16,
        rng_seed=777,
        rng_state=0,
        handoff=False,
        snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, 0, 0)],
        ext=w.to_bytes(),
    )
    eng.slots.restore(op, eng)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    assert (int(ws.swa_early_valid_begin[1].item()), int(ws.swa_early_valid_end[1].item())) == early_rng
    assert (int(ws.swa_late_valid_begin[1].item()), int(ws.swa_late_valid_end[1].item())) == late_rng
    assert (int(ws.swa_draft_valid_begin[1].item()), int(ws.swa_draft_valid_end[1].item())) == draft_rng
    if c_pos == f_pos and l_pos > c_pos:
        # A second loan can happen before the first Late row. The anchor
        # must survive export without treating any future bytes as valid.
        slot = eng.slots.require(slot_ref)
        record = ws.export_cut(slot, late_from=slot.custom_state.get("late_from"))
        assert record["ranges"] == [*early_rng, l_pos, l_pos, l_pos, l_pos]
        assert record["late_from"] == l_pos
        views, raw = ws.prepare_cut(slot, record)
        assert sum(t.numel() for t in views) == len(raw)
        with pytest.raises(ValueError, match="invalid SWA coverage"):
            ws.prepare_cut(slot, dict(record, late_from=l_pos - 1))
        with pytest.raises(ValueError, match="invalid SWA coverage"):
            ws.prepare_cut(slot, dict(record, ranges=[*early_rng, l_pos - 1, l_pos, l_pos, l_pos]))
    # Cross-request frontier restore NEVER imports old RNG counter or old sampled predecessor!
    assert int(ws.rng_counter[1].item()) == 0
    assert int(ws.last_sampled_tokens[1].item()) == 0
    assert eng._slot_gpu_last_sampled[1] is False


def test_read_only_replay_below_r_and_mixed_batch_split() -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=140, num_snaps=4)
    ws = eng.workspace
    assert ws is not None

    # 1. R=P=8192, C=8190 (two read-only rows, zero writes to cached pages below R).
    # Fill MLA & Index K pages with deterministic bytes and verify RestoreOp(no snapshot) +
    # Prefill [8190, 8192) leaves cached pages below R untouched.
    for lid in cfg.kv_source_layer_ids:
        ws.mla_latent_caches[lid][:128].fill_(0x5A)
        ws.index_k_caches[lid][:128].fill_(0x3C)
    mla_before = {lid: ws.mla_latent_caches[lid][:128].clone() for lid in cfg.kv_source_layer_ids}
    idx_before = {lid: ws.index_k_caches[lid][:128].clone() for lid in cfg.kv_source_layer_ids}

    fr_ro = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=0,
        source_position=8190,
        restore_cursor=8190,
        protected_end=8192,
        late_from=8190,
        early_begin=8190,
        early_end=8190,
        late_begin=8190,
        late_end=8190,
        draft_begin=8190,
        draft_end=8190,
        pending_c2_mask=0,
        selected_groups_mask=0,
    )
    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]
    w = c.ExtWriter(160)
    w.push(fr_id, True, fr_ro.encode())
    ref0 = c.SlotRef(0, 1)
    spec0 = _gen_spec(8192, 8, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(ref0, 1, c.AttemptId(1, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, spec0), eng
        )
    )
    pages128 = list(range(128))
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, pages128)
    ws.set_slot_pages(0, KIND_INDEX_K, 0, pages128)
    eng.slots.set_page_table(0, KIND_MLA_LATENT, 1, 0, pages128)
    eng.slots.set_page_table(0, KIND_INDEX_K, 2, 0, pages128)

    ro_restore = c.RestoreOp(
        slot_ref=ref0,
        prompt_len=8192,
        cursor_c=8190,
        protected_r=8192,
        generated_g=0,
        original_budget=8,
        rng_seed=1,
        rng_state=0,
        handoff=False,
        snapshots=[],
        ext=w.to_bytes(),
    )
    eng.slots.restore(ro_restore, eng)
    assert (int(ws.swa_early_valid_begin[0].item()), int(ws.swa_early_valid_end[0].item())) == (8190, 8190)
    assert (int(ws.swa_late_valid_begin[0].item()), int(ws.swa_late_valid_end[0].item())) == (8190, 8190)
    assert (int(ws.swa_draft_valid_begin[0].item()), int(ws.swa_draft_valid_end[0].item())) == (8190, 8190)
    for lid in cfg.kv_source_layer_ids:
        assert torch.equal(ws.mla_latent_caches[lid][:128], mla_before[lid])
        assert torch.equal(ws.index_k_caches[lid][:128], idx_before[lid])

    # 2. Verify incompatible Mixed batch splits cleanly into pure Decode + pure Prefill
    # when a prefill member has explicit late_from > pos0 (simulated non-dry_run flag check).
    # Test the split routing by stubbing _execute_trunk_step recursive calls.
    calls: list[p.ExecMode] = []
    orig_exec = eng._execute_trunk_step

    def _spy_exec(step: StepBatch, **kwargs):
        calls.append(step.mode)
        if step.mode != p.ExecMode.MIXED:
            return [
                type("MR", (), {"slot": m.slot, "committed_pos": m.position + (1 if m.input_source == InputSource.USE_LAST_SAMPLED else m.tokens_len)})()
                for m in step.members
            ]
        return orig_exec(step, **kwargs)

    # Set up slot 1 (decode) and slot 2 (prefill with late_from=10 > pos0=0)
    ref1 = c.SlotRef(1, 1)
    st1 = eng.slots.build(
        c.AcquireOp(ref1, 2, c.AttemptId(2, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(4, 8, 2)),
        eng,
    )
    st1.position = 4
    st1.generated = 1
    st1.last_sampled_token = 5
    eng.slots.install(st1)
    eng.slots.set_page_table(1, KIND_MLA_LATENT, 1, 0, [130])
    eng.slots.set_page_table(1, KIND_INDEX_K, 2, 0, [130])

    ref2 = c.SlotRef(2, 1)
    st2 = eng.slots.build(
        c.AcquireOp(ref2, 3, c.AttemptId(3, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(200, 8, 3)),
        eng,
    )
    eng.slots.install(st2)
    eng.slots.set_page_table(2, KIND_MLA_LATENT, 1, 0, [131, 132, 133, 134])
    eng.slots.set_page_table(2, KIND_INDEX_K, 2, 0, [131, 132, 133, 134])

    mixed = StepBatch(
        mode=p.ExecMode.MIXED,
        flags=0,
        members=[
            StepMember(
                slot=1,
                input_source=InputSource.USE_LAST_SAMPLED,
                spec_width=0,
                position=4,
                flags=p.MEMBER_FLAG_SAMPLE,
                tokens_offset=0,
                tokens_len=0,
            ),
            StepMember(
                slot=2,
                input_source=InputSource.TOKENS,
                spec_width=0,
                position=0,
                flags=p.MEMBER_FLAG_SAMPLE,
                tokens_offset=0,
                tokens_len=20,
                prefill=StepMemberPrefillExt(late_from=10, seed_from=10, cached_tokens=0),
            ),
        ],
        tokens=[7] * 20,
    )
    eng.dry_run = False
    eng._execute_trunk_step = _spy_exec  # type: ignore[method-assign]
    out = orig_exec(mixed)
    assert calls == [p.ExecMode.DECODE, p.ExecMode.PREFILL]
    assert len(out) == 2
    assert out[0].slot == 1
    assert out[1].slot == 2


def test_partial_tail_export_import_and_sealed_fork_plane_isolation() -> None:
    """Plane-aware tail export/import and sealed-page fork copy only valid prefixes."""
    cfg = _tiny_cfg(num_draft_layers=3)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=16, num_snaps=4)
    ws = eng.workspace
    assert ws is not None

    # Populate source page 2 with unique per-row patterns and poison rows >= t=19.
    src_page = 2
    dst_page = 5
    fork_src_page = 6
    fork_dst_page = 7
    t_export = 19  # odd: C1=19 rows, C2=9 rows
    k_common = 13  # odd common branch cut: C1=13 rows, C2=6 rows
    k_fork = 27    # odd fork inside sealed full page: C1=27 rows, C2=13 rows

    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        q = cfg.page_tokens // cr
        mla = ws.mla_latent_caches[lid]
        idx = ws.index_k_caches[lid].view(mla.shape[0], -1)
        for r in range(q):
            mla[src_page, r * 256 : (r + 1) * 256] = (r + 1) & 0xFF
            mla[src_page, q * 256 + r * 32 : q * 256 + (r + 1) * 32] = (r + 101) & 0xFF
            idx[src_page, r * 64 : (r + 1) * 64] = (r + 31) & 0xFF
            idx[src_page, q * 64 + r * 4 : q * 64 + (r + 1) * 4] = (r + 131) & 0xFF
            # Distinct pattern for sealed full-page fork test.
            mla[fork_src_page, r * 256 : (r + 1) * 256] = (r + 51) & 0xFF
            mla[fork_src_page, q * 256 + r * 32 : q * 256 + (r + 1) * 32] = (r + 151) & 0xFF
            idx[fork_src_page, r * 64 : (r + 1) * 64] = (r + 71) & 0xFF
            idx[fork_src_page, q * 64 + r * 4 : q * 64 + (r + 1) * 4] = (r + 171) & 0xFF
        valid_exp = t_export // cr
        # Poison suffix rows past t_export in src_page (simulating discarded/speculative writes).
        if valid_exp < q:
            mla[src_page, valid_exp * 256 : q * 256] = 0xEE
            mla[src_page, q * 256 + valid_exp * 32 : q * 288] = 0xDD
            idx[src_page, valid_exp * 64 : q * 64] = 0xCC
            idx[src_page, q * 64 + valid_exp * 4 : q * 68] = 0xBB
        # Pre-fill destinations with sentinel 0xAA to prove divergent rows are never overwritten.
        mla[dst_page].fill_(0xAA)
        idx[dst_page].fill_(0xAA)
        mla[fork_dst_page].fill_(0xAA)
        idx[fork_dst_page].fill_(0xAA)

    mla_flat_bytes = sum(
        (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.mla_bytes_per_token
        for lid in cfg.kv_source_layer_ids
    )
    idx_flat_bytes = sum(
        (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.index_k_bytes_per_token
        for lid in cfg.kv_source_layer_ids
    )
    mla_flat = torch.full((mla_flat_bytes,), 0x99, dtype=torch.uint8, device=ws.device)
    idx_flat = torch.full((idx_flat_bytes,), 0x99, dtype=torch.uint8, device=ws.device)

    ws.export_private_tail_buffers(
        src_page, src_page, t_export, mla_flat, idx_flat, zero_unused=True
    )

    # Verify zero_unused=True cleared EVERY unused byte in BOTH data and scale planes.
    mla_off = 0
    idx_off = 0
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        q = cfg.page_tokens // cr
        v = t_export // cr
        mla_len = q * cfg.mla_bytes_per_token
        idx_len = q * cfg.index_k_bytes_per_token
        part_m = mla_flat[mla_off : mla_off + mla_len]
        part_i = idx_flat[idx_off : idx_off + idx_len]
        assert torch.all(part_m[v * 256 : q * 256] == 0)
        assert torch.all(part_m[q * 256 + v * 32 : q * 288] == 0)
        assert torch.all(part_i[v * 64 : q * 64] == 0)
        assert torch.all(part_i[q * 64 + v * 4 : q * 68] == 0)
        mla_off += mla_len
        idx_off += idx_len

    # Import only common branch prefix k_common into fresh private writable dst_page.
    ws.import_private_tail_buffers(
        mla_flat, idx_flat, k_common, dst_page, dst_page, zero_unused=False
    )
    # Sealed-page fork: clone only k_fork rows from fork_src_page into fresh private fork_dst_page.
    ws.copy_private_tail_pages(
        fork_src_page, fork_dst_page, fork_src_page, fork_dst_page, k_fork, zero_unused=False
    )

    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        q = cfg.page_tokens // cr
        vk = k_common // cr
        vf = k_fork // cr
        mla = ws.mla_latent_caches[lid]
        idx = ws.index_k_caches[lid].view(mla.shape[0], -1)
        # Private tail import: [0..vk) matches src exactly; [vk..q) kept sentinel 0xAA.
        assert torch.equal(mla[dst_page, : vk * 256], mla[src_page, : vk * 256])
        assert torch.equal(
            mla[dst_page, q * 256 : q * 256 + vk * 32],
            mla[src_page, q * 256 : q * 256 + vk * 32],
        )
        assert torch.all(mla[dst_page, vk * 256 : q * 256] == 0xAA)
        assert torch.all(mla[dst_page, q * 256 + vk * 32 : q * 288] == 0xAA)
        assert torch.equal(idx[dst_page, : vk * 64], idx[src_page, : vk * 64])
        assert torch.equal(
            idx[dst_page, q * 64 : q * 64 + vk * 4],
            idx[src_page, q * 64 : q * 64 + vk * 4],
        )
        assert torch.all(idx[dst_page, vk * 64 : q * 64] == 0xAA)
        assert torch.all(idx[dst_page, q * 64 + vk * 4 : q * 68] == 0xAA)
        # Sealed-page fork clone: [0..vf) matches fork_src; [vf..q) kept sentinel 0xAA.
        assert torch.equal(mla[fork_dst_page, : vf * 256], mla[fork_src_page, : vf * 256])
        assert torch.equal(
            mla[fork_dst_page, q * 256 : q * 256 + vf * 32],
            mla[fork_src_page, q * 256 : q * 256 + vf * 32],
        )
        assert torch.all(mla[fork_dst_page, vf * 256 : q * 256] == 0xAA)
        assert torch.all(mla[fork_dst_page, q * 256 + vf * 32 : q * 288] == 0xAA)
        assert torch.equal(idx[fork_dst_page, : vf * 64], idx[fork_src_page, : vf * 64])
        assert torch.equal(
            idx[fork_dst_page, q * 64 : q * 64 + vf * 4],
            idx[fork_src_page, q * 64 : q * 64 + vf * 4],
        )
        assert torch.all(idx[fork_dst_page, vf * 64 : q * 64] == 0xAA)
        assert torch.all(idx[fork_dst_page, q * 64 + vf * 4 : q * 68] == 0xAA)


@pytest.mark.gpu
def test_frontier_restore_zero_sync_d2h_reads_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cross-request frontier restore on CUDA executes with zero synchronous D2H header reads."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for zero-sync D2H frontier restore verification")
    cfg = _tiny_cfg(num_draft_layers=3)
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device="cuda:0"
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=16, num_snaps=4)
    ws = eng.workspace
    assert ws is not None

    # Save a valid odd-cursor frontier at F=193 with zero_unused=True.
    src_slot = 0
    ws.swa_early_valid_begin[src_slot] = 65
    ws.swa_early_valid_end[src_slot] = 193
    ws.swa_late_valid_begin[src_slot] = 65
    ws.swa_late_valid_end[src_slot] = 193
    ws.swa_draft_valid_begin[src_slot] = 65
    ws.swa_draft_valid_end[src_slot] = 193
    for lid in ws.c2_layer_ids:
        ws.c2_pending_latent[lid][src_slot].fill_(0.5)
        ws.c2_pending_gate[lid][src_slot].fill_(0.25)
        ws.c2_pending_pos[lid][src_slot] = 192
    ws.save_slot_state(src_slot, state_slot=0, position=193, sync=True, zero_unused=True)

    # Restore slot 1 at exact cut C=193 for P=225 (N=32) with D2H read traps armed.
    ref1 = c.SlotRef(1, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(ref1, 10, c.AttemptId(10, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(225, 8, 1)),
            eng,
        )
    )
    c2_mask = (1 << len(ws.c2_layer_ids)) - 1
    fr = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=FRONTIER_FLAG_HAS_PENDING_C2_MASK | FRONTIER_FLAG_HAS_PRIVATE_TAIL,
        source_position=193,
        restore_cursor=193,
        protected_end=192,
        late_from=193,
        early_begin=65,
        early_end=193,
        late_begin=65,
        late_end=193,
        draft_begin=65,
        draft_end=193,
        pending_c2_mask=c2_mask,
        selected_groups_mask=FRONTIER_GROUP_EARLY | FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT,
    )
    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]
    eng_id = eng.registry.ids[("restore", "vendor.deepseek_v41.engram_lookback")]
    w = c.ExtWriter(256)
    w.push(eng_id, True, struct.pack("<QI3I", 193, 3, 11, 22, 33))
    w.push(fr_id, True, fr.encode())

    d2h_calls: list[str] = []
    orig_cpu = torch.Tensor.cpu
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def _trap_cpu(self, *args, **kwargs):
        if self.is_cuda:
            d2h_calls.append("cpu")
        return orig_cpu(self, *args, **kwargs)

    def _trap_tolist(self):
        if self.is_cuda:
            d2h_calls.append("tolist")
        return orig_tolist(self)

    def _trap_item(self):
        if self.is_cuda:
            d2h_calls.append("item")
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "cpu", _trap_cpu)
    monkeypatch.setattr(torch.Tensor, "tolist", _trap_tolist)
    monkeypatch.setattr(torch.Tensor, "item", _trap_item)
    try:
        eng.slots.restore(
            c.RestoreOp(
                slot_ref=ref1,
                prompt_len=225,
                cursor_c=193,
                protected_r=192,
                generated_g=0,
                original_budget=8,
                rng_seed=7,
                rng_state=0,
                handoff=False,
                snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 0, 0, 0)],
                ext=w.to_bytes(),
            ),
            eng,
        )
    finally:
        monkeypatch.undo()

    assert d2h_calls == [], f"Unexpected synchronous D2H calls on CUDA frontier restore: {d2h_calls}"
    torch.cuda.synchronize()
    assert (int(ws.swa_early_valid_begin[1].item()), int(ws.swa_early_valid_end[1].item())) == (65, 193)
    assert (int(ws.swa_late_valid_begin[1].item()), int(ws.swa_late_valid_end[1].item())) == (65, 193)
    assert (int(ws.swa_draft_valid_begin[1].item()), int(ws.swa_draft_valid_end[1].item())) == (65, 193)
    for lid in ws.c2_layer_ids:
        assert int(ws.c2_pending_pos[lid][1].item()) == 192
    assert ws._engram_lookback_host[1] == [11, 22, 33]


def test_save_and_restore_roundtrip_140_vs_141_suffix_policy() -> None:
    """SaveState(zero_unused=True) -> RestoreOp retains Late/Draft at N=140 and drops them at N=141."""
    cfg = _tiny_cfg(num_draft_layers=3)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device=dev
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=16, num_snaps=4)
    ws = eng.workspace
    assert ws is not None

    # Save at F=200 (even, interior of page 3: R=192, tail=8).
    ws.swa_early_valid_begin[0] = 72
    ws.swa_early_valid_end[0] = 200
    ws.swa_late_valid_begin[0] = 72
    ws.swa_late_valid_end[0] = 200
    ws.swa_draft_valid_begin[0] = 72
    ws.swa_draft_valid_end[0] = 200
    ws.save_slot_state(0, state_slot=1, position=200, sync=True, zero_unused=True)

    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]
    eng_id = eng.registry.ids[("restore", "vendor.deepseek_v41.engram_lookback")]

    # Case A: N=140 (P=340, C=200) -> Late & Draft retained at [72, 200).
    ref1 = c.SlotRef(1, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(ref1, 21, c.AttemptId(21, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(340, 8, 1)),
            eng,
        )
    )
    fr_140 = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=FRONTIER_FLAG_HAS_PRIVATE_TAIL,
        source_position=200,
        restore_cursor=200,
        protected_end=192,
        late_from=200,
        early_begin=72,
        early_end=200,
        late_begin=72,
        late_end=200,
        draft_begin=72,
        draft_end=200,
        pending_c2_mask=0,
        selected_groups_mask=FRONTIER_GROUP_EARLY | FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT,
    )
    w1 = c.ExtWriter(256)
    w1.push(eng_id, True, struct.pack("<QI3I", 200, 3, 1, 2, 3))
    w1.push(fr_id, True, fr_140.encode())
    eng.slots.restore(
        c.RestoreOp(
            slot_ref=ref1,
            prompt_len=340,
            cursor_c=200,
            protected_r=192,
            generated_g=0,
            original_budget=8,
            rng_seed=1,
            rng_state=0,
            handoff=False,
            snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=1, byte_len=0)],
            ext=w1.to_bytes(),
        ),
        eng,
    )
    assert (int(ws.swa_early_valid_begin[1].item()), int(ws.swa_early_valid_end[1].item())) == (72, 200)
    assert (int(ws.swa_late_valid_begin[1].item()), int(ws.swa_late_valid_end[1].item())) == (72, 200)
    assert (int(ws.swa_draft_valid_begin[1].item()), int(ws.swa_draft_valid_end[1].item())) == (72, 200)

    # Case B: N=141 (P=341, C=200) -> Early retained [72, 200), Late & Draft dropped & empty at L=201.
    ref2 = c.SlotRef(2, 1)
    eng.slots.install(
        eng.slots.build(
            c.AcquireOp(ref2, 22, c.AttemptId(22, 0, 0, 0, 0), p.ExecutionRole.GENERATE, 0, _gen_spec(341, 8, 1)),
            eng,
        )
    )
    fr_141 = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=FRONTIER_FLAG_DROP_LATE_DRAFT | FRONTIER_FLAG_HAS_PRIVATE_TAIL,
        source_position=200,
        restore_cursor=200,
        protected_end=192,
        late_from=201,
        early_begin=72,
        early_end=200,
        late_begin=201,
        late_end=201,
        draft_begin=201,
        draft_end=201,
        pending_c2_mask=0,
        selected_groups_mask=FRONTIER_GROUP_EARLY,
    )
    w2 = c.ExtWriter(256)
    w2.push(eng_id, True, struct.pack("<QI3I", 200, 3, 1, 2, 3))
    w2.push(fr_id, True, fr_141.encode())
    eng.slots.restore(
        c.RestoreOp(
            slot_ref=ref2,
            prompt_len=341,
            cursor_c=200,
            protected_r=192,
            generated_g=0,
            original_budget=8,
            rng_seed=2,
            rng_state=0,
            handoff=False,
            snapshots=[c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, offset=1, byte_len=0)],
            ext=w2.to_bytes(),
        ),
        eng,
    )
    assert (int(ws.swa_early_valid_begin[2].item()), int(ws.swa_early_valid_end[2].item())) == (72, 200)
    assert (int(ws.swa_late_valid_begin[2].item()), int(ws.swa_late_valid_end[2].item())) == (201, 201)
    assert (int(ws.swa_draft_valid_begin[2].item()), int(ws.swa_draft_valid_end[2].item())) == (201, 201)


def test_retry_restores_pending_input_to_workspace() -> None:
    eng = DeepSeekV41KeelEngine(config=_tiny_cfg(), dry_run=True, device="cpu")
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    ref = c.SlotRef(0, 1)
    acquire = c.AcquireOp(
        ref,
        1,
        c.AttemptId(1, 0, 0, 0, 0),
        p.ExecutionRole.GENERATE,
        0,
        _gen_spec(4, 8, 1),
    )
    eng.slots.install(eng.slots.build(acquire, eng))
    eng.slots.restore(c.RestoreOp(ref, 4, 4, 0, 1, 8, 1, 3, pending_token=17), eng)
    assert eng.slots.get(0).last_sampled_token == 17
    assert int(eng.workspace.last_sampled_tokens[0]) == 17
    assert int(eng.workspace.rng_counter[0]) == 3


@pytest.mark.parametrize("collect", [False, True])
def test_mixed_pruning_keeps_staged_engram_rows_and_rank_faults(collect: bool) -> None:
    from vllm.keel.ipc.shm_ring import create_sealed_memfd
    from vllm.keel.models.deepseek_v41.kernel_types import StepEngramRef

    eng = DeepSeekV41KeelEngine(config=_tiny_cfg(), dry_run=True, device="cpu")
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng)
    for slot in (0, 1):
        ref = c.SlotRef(slot, 1)
        acquire = c.AcquireOp(
            ref,
            slot + 1,
            c.AttemptId(slot + 1, 0, 0, 0, 0),
            p.ExecutionRole.GENERATE,
            0,
            _gen_spec(4, 8, 1),
        )
        eng.slots.install(eng.slots.build(acquire, eng))
        for kind in (KIND_MLA_LATENT, KIND_INDEX_K):
            eng.slots.set_page_table(slot, kind, kind + 1, 0, [slot])
    eng.slots.restore(c.RestoreOp(ref, 4, 4, 0, 1, 8, 1, 0, pending_token=9), eng)

    # Two prefill rows, one unacquired member and one decode row share a memfd.
    fd = create_sealed_memfd("keel-mixed", 4096)
    os.pwrite(fd, bytes([1, 1, 0, 0]), 0)
    os.pwrite(fd, struct.pack("<4H", 0x3F80, 0x4000, 0x4080, 0x4100), 64)
    eng.attach_buffer(
        p.AuxBufferAttach(8, 1, "engram-staging", 4096, p.AccessRights(True, True)),
        fd,
    )
    try:
        mixed = StepBatch(
            mode=p.ExecMode.MIXED,
            members=[
                StepMember(
                    0,
                    InputSource.TOKENS,
                    0,
                    0,
                    0,
                    0,
                    2,
                    StepMemberPrefillExt(late_from=3, seed_from=3),
                ),
                StepMember(2, InputSource.USE_LAST_SAMPLED, 0, 4, 0, 0, 0),
                StepMember(
                    1, InputSource.USE_LAST_SAMPLED, 0, 4, p.MEMBER_FLAG_SAMPLE, 0, 0
                ),
            ],
            tokens=[2, 3],
            engram=StepEngramRef(1, 8, 1, 1, 1, 4, 64, 8, 0, 4),
        )
        out = eng.execute_step(mixed, collect_results=collect)
        assert [r.slot for r in out] == ([0, 2, 1] if collect else [2])
        assert [r.slot for r in out if r.fault] == [2]
        assert eng.slots.get(1).position == 5
        assert eng.slots.get(0).position == 2
        stats, _ = eng.ext_call("workspace_stats", {}, [])
        assert stats["engram_steps_consumed"] == 2
        assert stats["engram_last_tokens"] == 2
        assert stats["engram_last_active_mask_sum"] == 2
        assert stats["engram_last_rows_sum"] == 3.0
    finally:
        eng.detach_buffer(8)


def test_odd_handoff_requires_exact_c2_proof() -> None:
    fr = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=FRONTIER_FLAG_IS_HANDOFF | FRONTIER_FLAG_HAS_PRIVATE_TAIL,
        source_position=65, restore_cursor=65, protected_end=64, late_from=65,
        early_begin=65, early_end=65, late_begin=65, late_end=65,
        draft_begin=65, draft_end=65, pending_c2_mask=0, selected_groups_mask=0,
    )

    def validate(record: FrontierRestoreExt) -> None:
        validate_frontier_restore(
            record, prompt_len=65, cursor_c=65, protected_r=64, handoff=True,
            has_snapshot=True, sliding_window=128, expected_c2_mask=3, has_draft=True,
        )

    with pytest.raises(ValueError):
        validate(fr)
    pending = fr.flags | FRONTIER_FLAG_HAS_PENDING_C2_MASK
    with pytest.raises(ValueError):
        validate(replace(fr, flags=pending, pending_c2_mask=7))
    validate(replace(fr, flags=pending, pending_c2_mask=3))


def test_restore_intersects_short_snapshot_history_with_the_requested_cut() -> None:
    cfg = _tiny_cfg(num_draft_layers=3)
    engine = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True,
        device="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    engine.load_weights()
    engine.select(_make_plan(engine.offer(NONCE)))
    _attach_pools(engine)
    ws = engine.workspace
    assert ws is not None
    ws.swa_early_valid_begin[0], ws.swa_early_valid_end[0] = 192, 224
    ws.swa_late_valid_begin[0], ws.swa_late_valid_end[0] = 208, 224
    ws.swa_draft_valid_begin[0], ws.swa_draft_valid_end[0] = 224, 224
    ws.save_slot_state(0, 0, 224, sync=True, zero_unused=True)
    for cut in (200, 224):
        ws.load_frontier_state(
            1, state_slot=0, early_range=(96, cut),
            late_range=(96, cut), draft_range=(96, cut),
        )
        assert int(ws.swa_early_valid_begin[1]) == 192
        assert int(ws.swa_late_valid_begin[1]) == min(208, cut)
        assert int(ws.swa_draft_valid_begin[1]) == cut
        assert int(ws.swa_draft_valid_end[1]) == cut


def test_host_frontier_checks_c2_at_the_exact_cut_without_device_read():
    eng = DeepSeekV41KeelEngine(config=_tiny_cfg(), dry_run=True, device="cpu")
    eng.load_weights()
    ws = eng.workspace
    layout = ws.snapshot_layout
    host = memoryview(bytearray(layout.total_bytes))
    struct.pack_into("<Q6IqII", host, 0, 225, 192, 225, 192, 225, 225, 225, 0, 3, 0)
    assert not ws.snapshot_covers(0, 225, host_slot=host)
    assert ws.snapshot_covers(0, 225, host_slot=host, check_pending=False)
    for i in range(layout.num_c2_layers):
        offset = layout.c2_offset + i * layout.c2_layer_bytes
        struct.pack_into("<i", host, offset + layout.c2_latent_bytes + layout.c2_gate_bytes, 224)
    assert ws.snapshot_covers(0, 225, host_slot=host)
    assert not ws.snapshot_covers(0, 224, host_slot=host)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_swa_exchange_round_trip_through_shared_memfd(device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("requires CUDA mapped host access")
    from vllm.keel.ipc.shm_ring import create_sealed_memfd

    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(), dry_run=True, enable_draft=True, device=device
    )
    engine.load_weights()
    ws = engine.workspace
    size = ws.snapshot_layout.total_bytes
    spec = p.RegionBinding(
        region_id=3, region_gen=1, allocation_id=3, view_id=1,
        coverage=p.Coverage.HANDOFF, part_ids=["swa_state.state"],
        dtype="uint8", packing="swa_c2_host_v1", access=p.AccessRights(True, True),
        alignment=64, handle_kind=p.RegionHandleKind.SHARED_HOST_MEMFD,
        kind=KIND_SWA_STATE, rank=0, slot_count=2, backing_extent=size * 2,
        offset=0, placements=[p.PartPlacement(base=0, stride=size, len=size)],
        backing=p.RegionBacking(type="shared_host_memfd", len=size * 2),
    )
    engine.bind_region(spec, [create_sealed_memfd("swa-exchange", 2 * size)])
    try:
        ws.swa_early_valid_begin[0], ws.swa_early_valid_end[0] = 192, 224
        ws.swa_late_valid_begin[0], ws.swa_late_valid_end[0] = 208, 224
        ws.swa_draft_valid_begin[0], ws.swa_draft_valid_end[0] = 224, 224
        ws.swa_rings[0][0].fill_(19)
        ws.save_slot_state(0, 1, 224, sync=True, zero_unused=True)
        with engine._attached_pools[3].slot_part_memoryview(0, 1) as host:
            assert ws.snapshot_covers(1, 224, host_slot=host)
            assert host[ws.snapshot_layout.swa_offset + (192 % 128) * 512] == 19
        ws.load_frontier_state(
            1, state_slot=1, early_range=(192, 224),
            late_range=(208, 224), draft_range=(224, 224),
        )
        assert int(ws.swa_rings[0][1, (192 % ws.swa_ring_cap) * 512]) == 19
        assert int(ws.swa_early_valid_begin[1]) == 192
    finally:
        engine.unbind_region(3)


def test_consume_in_place_truncate_restore_and_spec_decode_retry() -> None:
    """In-place stream-retry RestoreOp(handoff=False, snapshots=[]) on a Consume slot:

    1. Rejects RestoreOp(handoff=True, snapshots=[]) with FAULT_CODE_INVALID_ARGUMENT (7).
    2. Accepts RestoreOp(handoff=False, snapshots=[]) mid-decode (keep > 0) after SpecDraft/SpecVerify:
       - preserves intact SWA ring suffix [beg, pos)
       - rewinds/clears C2 pending pos & scratch pos
       - updates engram_lookback + _engram_lookback_host
       - overwrites ws.last_sampled_tokens[slot] with op.pending_token (NOT discarded token!)
       - zeroes ws.draft_tokens[slot] and ws.draft_q_stats[slot], clears _slot_gpu_draft_valid
         and mtp_executor slot cache
       - resets rng_seed/rng_counter, st.position/st.generated/st.finished/st.draft_ticket/st.producer
       - runs subsequent SpecDraft -> SpecVerify and Decode steps cleanly from the rewound cut!
    3. Accepts full-output rewind (keep == 0) via Release + Acquire + MapPages + RestoreOp(handoff=False)
       with pending_token=None, clearing _slot_gpu_last_sampled and running Prefill cleanly.
    """
    from types import SimpleNamespace

    from vllm.keel.ipc import schema_constants as sc

    cfg = replace(_tiny_cfg(num_draft_layers=3), engram_layer_ids=(1,))
    eng = DeepSeekV41KeelEngine(
        config=cfg, dry_run=True, enable_draft=True, reusable_frontier=True, device="cpu"
    )
    eng.load_weights()
    eng.select(_make_plan(eng.offer(NONCE)))
    _attach_pools(eng, num_pages=16, num_snaps=4)
    ws = eng.workspace
    assert ws is not None
    for rid, kind, cov, count in (
        (1, KIND_MLA_LATENT, p.Coverage.EVERY_PAGE, 16),
        (2, KIND_INDEX_K, p.Coverage.EVERY_PAGE, 16),
        (3, KIND_SWA_STATE, p.Coverage.HANDOFF, 4),
    ):
        eng._attached_pools[rid] = SimpleNamespace(
            kind=kind,
            spec=p.RegionBinding(
                region_id=rid,
                region_gen=1,
                allocation_id=rid,
                view_id=1,
                coverage=cov,
                part_ids=["p0"],
                dtype="uint8",
                packing="flat",
                access=p.AccessRights(True, True),
                alignment=64,
                handle_kind=p.RegionHandleKind.SHARED_HOST_MEMFD,
                kind=kind,
                rank=0,
                slot_count=count,
                backing_extent=count * 4096,
                offset=0,
                placements=[p.PartPlacement(base=0, stride=4096, len=4096)],
                backing=p.RegionBacking(type="shared_host_memfd", len=count * 4096),
            ),
        )

    class _FakeMtp:
        def __init__(self) -> None:
            self.cleared: list[int] = []

        def clear_slot(self, slot: int) -> None:
            self.cleared.append(slot)

    fake_mtp = _FakeMtp()
    eng.mtp_executor = fake_mtp

    eng_id = eng.registry.ids[("restore", "vendor.deepseek_v41.engram_lookback")]
    fr_id = eng.registry.ids[("restore", "vendor.deepseek_v41.frontier_restore")]

    def _lb_ext(pos: int, prev: tuple[int, ...]) -> bytes:
        padded = list(prev) + [0] * (3 - len(prev))
        w = c.ExtWriter(64)
        w.push(eng_id, True, struct.pack("<QI3I", pos, len(prev), *padded[:3]))
        return w.to_bytes()

    # Save a valid handoff snapshot at prompt_len = 130 (even, 2 full pages + 2 tail tokens).
    for beg_t, end_t in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        beg_t[0] = 2
        end_t[0] = 130
    ws.save_slot_state(0, state_slot=0, position=130, sync=True, zero_unused=True)

    # Ticket 1: Consume Acquire + MapPages + Handoff Restore (handoff=True, snapshot=0).
    ref1 = c.SlotRef(1, 1)
    fr_handoff = FrontierRestoreExt(
        version=FRONTIER_RESTORE_VERSION,
        flags=FRONTIER_FLAG_IS_HANDOFF | FRONTIER_FLAG_HAS_PRIVATE_TAIL,
        source_position=130,
        restore_cursor=130,
        protected_end=128,
        late_from=130,
        early_begin=2,
        early_end=130,
        late_begin=2,
        late_end=130,
        draft_begin=2,
        draft_end=130,
        pending_c2_mask=0,
        selected_groups_mask=FRONTIER_GROUP_EARLY | FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT,
    )
    w_handoff = c.ExtWriter(256)
    w_handoff.push(eng_id, True, struct.pack("<QI3I", 130, 3, 10, 11, 12))
    w_handoff.push(fr_id, True, fr_handoff.encode())
    done1 = eng.run_batch(
        c.StepSubmit(
            ticket=1,
            ops=[
                c.AcquireOp(
                    ref1,
                    1,
                    c.AttemptId(1, 0, 0, 0, 0),
                    p.ExecutionRole.CONSUME,
                    0,
                    _gen_spec(130, 16, 100),
                ),
                c.MapPagesOp(
                    ref1,
                    KIND_MLA_LATENT,
                    1,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    pages=[0, 1, 2, 3],
                ),
                c.MapPagesOp(
                    ref1,
                    KIND_INDEX_K,
                    2,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    pages=[0, 1, 2, 3],
                ),
                c.RestoreOp(
                    slot_ref=ref1,
                    prompt_len=130,
                    cursor_c=130,
                    protected_r=128,
                    generated_g=1,
                    original_budget=16,
                    rng_seed=100,
                    rng_state=0,
                    pending_token=41,
                    handoff=True,
                    snapshots=[
                        c.SnapshotRef(KIND_SWA_STATE, p.StorageMode.FIXED_PAGES, 0, 3, 1, 0, 0)
                    ],
                    history_tokens=[41],
                    ext=w_handoff.to_bytes(),
                ),
            ],
            step=None,
        )
    )
    assert all(s.status == p.OpStatusKind.OK for s in done1.op_statuses)

    # Simulate having decoded 6 more tokens (positions 130..136, generated=7) + stale draft state
    # and a terminal finish state before stream-retry feedback arrives.
    st = eng.slots.require(ref1)
    for tok in (42, 43, 44, 45, 46, 47):
        st.record_generated_token(tok)
        st.generated += 1
        st.position += 1
        st.last_sampled_token = tok
    st.finished = True
    st.draft_ticket = 99
    st.draft_width = 3
    st.draft_tokens = [91, 92, 93]
    st.producer = 100
    for beg_t, end_t in (
        (ws.swa_early_valid_begin, ws.swa_early_valid_end),
        (ws.swa_late_valid_begin, ws.swa_late_valid_end),
        (ws.swa_draft_valid_begin, ws.swa_draft_valid_end),
    ):
        beg_t[1] = 8
        end_t[1] = 136
    ws.c2_pending_pos[1][1] = 134
    ws.c2_pending_pos[3][1] = 134
    ws.last_sampled_tokens[1] = 47
    ws.draft_tokens[1].fill_(88)
    ws.draft_q_stats[1].fill_(3.5)
    ws.rng_counter[1] = 55
    eng._slot_gpu_last_sampled[1] = True
    eng._slot_gpu_draft_valid[1] = True

    # Ticket 2: A handoff without snapshots must return fault code 7.
    done_bad = eng.run_batch(
        c.StepSubmit(
            ticket=2,
            ops=[
                c.RestoreOp(
                    slot_ref=ref1,
                    prompt_len=130,
                    cursor_c=132,
                    protected_r=128,
                    generated_g=3,
                    original_budget=16,
                    rng_seed=777,
                    rng_state=0,
                    pending_token=43,
                    handoff=True,
                    snapshots=[],
                    history_tokens=[41, 42, 43],
                    ext=_lb_ext(132, (12, 41, 42)),
                )
            ],
            step=None,
        )
    )
    assert done_bad.op_statuses[0].status == p.OpStatusKind.FAILED
    assert done_bad.op_statuses[0].fault_code == sc.FAULT_CODE_INVALID_ARGUMENT

    # Ticket 3: In-place stream-retry rewind (keep=3 -> position=132, pending_token=43)
    # with handoff=False, snapshots=[], engram_lookback only, paired with SpecDraft!
    fake_mtp.cleared.clear()
    done_retry = eng.run_batch(
        c.StepSubmit(
            ticket=3,
            ops=[
                c.RestoreOp(
                    slot_ref=ref1,
                    prompt_len=130,
                    cursor_c=132,
                    protected_r=128,
                    generated_g=3,
                    original_budget=16,
                    rng_seed=777,
                    rng_state=0,
                    pending_token=43,
                    handoff=False,
                    snapshots=[],
                    history_tokens=[41, 42, 43],
                    ext=_lb_ext(132, (12, 41, 42)),
                )
            ],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.SPEC_DRAFT, 1, 3, 136, 3, 0),
                physical_row_budget=3,
                verify_width=None,
                members=[
                    c.StepMember(
                        slot_ref=ref1,
                        action=p.StepAction.DRAFT,
                        input_source=p.InputSource.TOKENS,
                        chained=None,
                        spec_width=3,
                        max_output=3,
                        position=132,
                        protected_prefix_end=128,
                        flags=0,
                        tokens_offset=0,
                        tokens_len=1,
                        ext_offset=0,
                        ext_len=0,
                    )
                ],
                tokens=[43],
                step_ext_bytes=0,
                ext=b"",
            ),
        )
    )
    assert done_retry.op_statuses[0].status == p.OpStatusKind.OK
    assert done_retry.results[0].status == p.MemberStatus.OK
    assert len(done_retry.results[0].tokens) == 3

    st_after = eng.slots.require(ref1)
    assert st_after.position == 132
    assert st_after.generated == 3
    assert st_after.finished is False
    assert st_after.last_sampled_token == 43
    assert st_after.producer == 0
    assert st_after.draft_ticket == 3
    assert st_after.draft_width == 3
    # Live SWA ring suffix [8, 132) was preserved (clamped to [max(8, 136-ring_cap, 132-128), 132))!
    expected_beg = max(8, 136 - ws.swa_ring_cap, 132 - 128)
    assert (int(ws.swa_early_valid_begin[1]), int(ws.swa_early_valid_end[1])) == (expected_beg, 132)
    assert (int(ws.swa_late_valid_begin[1]), int(ws.swa_late_valid_end[1])) == (expected_beg, 132)
    assert (int(ws.swa_draft_valid_begin[1]), int(ws.swa_draft_valid_end[1])) == (expected_beg, 132)
    assert int(ws.c2_pending_pos[1][1]) == -1
    assert int(ws.c2_pending_pos[3][1]) == -1
    assert ws.engram_lookback[1].tolist() == [12, 41, 42]
    assert ws._engram_lookback_host[1] == [12, 41, 42]
    assert int(ws.last_sampled_tokens[1]) == 43
    assert eng._slot_gpu_last_sampled[1] is True
    assert int(ws.rng_seed[1]) == 777
    assert int(ws.rng_counter[1]) == 0
    assert 1 in fake_mtp.cleared
    assert torch.all(ws.draft_q_stats[1] == 0.0)
    # Dry-run SpecDraft wrote fresh draft tokens starting from anchor 43 (44, 45, 46), NOT stale 88!
    assert ws.draft_tokens[1, :3].tolist() == [44, 45, 46]
    assert int(ws.draft_tokens[1, 3]) == 0

    # Ticket 4: Chained SpecVerify immediately after SpecDraft succeeds from rewound position 132!
    done_verify = eng.run_batch(
        c.StepSubmit(
            ticket=4,
            ops=[],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 136, 3, 0),
                physical_row_budget=4,
                verify_width=None,
                members=[
                    c.StepMember(
                        slot_ref=ref1,
                        action=p.StepAction.VERIFY,
                        input_source=p.InputSource.CHAINED,
                        chained=c.ChainedInput(ref1, 3, p.ChainResultKind.DRAFT_PROPOSAL),
                        spec_width=3,
                        max_output=4,
                        position=132,
                        protected_prefix_end=128,
                        flags=p.MEMBER_FLAG_DEPENDENT_POS,
                        tokens_offset=0,
                        tokens_len=0,
                        ext_offset=0,
                        ext_len=0,
                    )
                ],
                tokens=[],
                step_ext_bytes=0,
                ext=b"",
            ),
        )
    )
    assert done_verify.results[0].status == p.MemberStatus.OK
    assert done_verify.results[0].committed_pos > 132

    # Ticket 5: Full-output rewind (keep=0) via Release + Acquire + MapPages + RestoreOp(handoff=False, pending_token=None)
    # followed by Prefill of the final prompt token at pos=129!
    ref2 = c.SlotRef(1, 2)
    done_keep0 = eng.run_batch(
        c.StepSubmit(
            ticket=5,
            ops=[
                c.ReleaseOp(ref1, 0),
                c.AcquireOp(
                    ref2,
                    2,
                    c.AttemptId(1, 0, 0, 0, 2),
                    p.ExecutionRole.CONSUME,
                    0,
                    _gen_spec(130, 16, 888),
                ),
                c.MapPagesOp(
                    ref2,
                    KIND_MLA_LATENT,
                    1,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    pages=[0, 1, 2, 3],
                ),
                c.MapPagesOp(
                    ref2,
                    KIND_INDEX_K,
                    2,
                    1,
                    0,
                    p.AccessRights(True, True),
                    p.StorageMode.FIXED_PAGES,
                    pages=[0, 1, 2, 3],
                ),
                c.RestoreOp(
                    slot_ref=ref2,
                    prompt_len=130,
                    cursor_c=129,
                    protected_r=128,
                    generated_g=0,
                    original_budget=16,
                    rng_seed=888,
                    rng_state=0,
                    pending_token=None,
                    handoff=False,
                    snapshots=[],
                    history_tokens=[],
                    ext=_lb_ext(129, (9, 10, 11)),
                ),
            ],
            step=c.StepBatch(
                shape=p.StepShape(p.ExecMode.PREFILL, 1, 1, 130, 0, 0),
                physical_row_budget=1,
                verify_width=None,
                members=[
                    c.StepMember(
                        slot_ref=ref2,
                        action=p.StepAction.PREFILL,
                        input_source=p.InputSource.TOKENS,
                        chained=None,
                        spec_width=0,
                        max_output=1,
                        position=129,
                        protected_prefix_end=128,
                        flags=p.MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=1,
                        ext_offset=0,
                        ext_len=0,
                    )
                ],
                tokens=[12],
                step_ext_bytes=0,
                ext=b"",
            ),
        )
    )
    assert all(s.status == p.OpStatusKind.OK for s in done_keep0.op_statuses)
    assert done_keep0.results[0].status == p.MemberStatus.OK
    assert done_keep0.results[0].committed_pos == 130
    assert len(done_keep0.results[0].tokens) == 1
    st2 = eng.slots.require(ref2)
    assert st2.position == 130
    assert st2.generated == 1
    assert st2.last_sampled_token == done_keep0.results[0].tokens[0]
    assert int(ws.last_sampled_tokens[1]) == st2.last_sampled_token
    assert eng._slot_gpu_last_sampled[1] is True
