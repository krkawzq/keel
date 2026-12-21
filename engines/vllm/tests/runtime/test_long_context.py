# SPDX-License-Identifier: Apache-2.0
"""Long-context page metadata, independent of model weights and native ops."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.keel.models.deepseek_v41 import prefill, workspace


def _mirrors(cap=16384, device="cpu"):
    ws = SimpleNamespace(
        max_seqs=12,
        max_pages_cap=cap,
        _slot_mla_len=[0] * 12,
        _slot_idx_len=[0] * 12,
        _slot_mla_eq_idx=[True] * 12,
        index_k_envelopes={},
    )
    for kind in ("mla", "idx"):
        table = torch.full((12, cap), -1, dtype=torch.int32)
        counts = torch.zeros(12, dtype=torch.int32)
        setattr(ws, "_pin_slot_pt_" + kind, table)
        setattr(ws, "_pin_slot_pt_counts_" + kind, counts)
        setattr(ws, "slot_page_table_" + kind, table.clone().to(device))
        name = "slot_page_counts" + ("_idx" if kind == "idx" else "")
        setattr(ws, name, counts.clone().to(device))
    return ws


def _check(ws):
    for kind in ("mla", "idx"):
        table = getattr(ws, "slot_page_table_" + kind)
        assert torch.equal(table.cpu(), getattr(ws, "_pin_slot_pt_" + kind))
        name = "slot_page_counts" + ("_idx" if kind == "idx" else "")
        counts = getattr(ws, name).cpu()
        assert torch.equal(counts, getattr(ws, "_pin_slot_pt_counts_" + kind))
        assert counts.tolist() == getattr(ws, "_slot_" + kind + "_len")
    for s, (m, i) in enumerate(zip(ws._slot_mla_len, ws._slot_idx_len)):
        assert ws._slot_mla_eq_idx[s] == (
            m == i
            and torch.equal(ws._pin_slot_pt_mla[s, :m], ws._pin_slot_pt_idx[s, :i])
        )


@pytest.mark.slow
def test_mixed_columns_and_disjoint_writes(monkeypatch):
    ws = _mirrors()
    pages = np.arange(16383, dtype=np.int32)
    prefill.apply_set_page_table_batch(ws, [(8, k, 0, pages) for k in (0, 1)])
    shapes = []
    diffs = []
    copy = workspace.copy_host_mirror
    diff = workspace._PageEquality._diff

    def record(dst, src):
        if src.ndim == 2:
            shapes.append(tuple(src.shape))
        copy(dst, src)

    def track(self, slot, lo, hi):
        diffs.append(hi - lo)
        return diff(self, slot, lo, hi)

    monkeypatch.setattr(prefill, "copy_host_mirror", record)
    monkeypatch.setattr(workspace._PageEquality, "_diff", track)
    updates = [(s, k, col, [42]) for k in (0, 1) for s, col in [(0, 0), (8, 16383)]]
    assert prefill.apply_set_page_table_batch(ws, updates) == 6
    assert shapes == [(1, 1)] * 4
    assert max(diffs) == 1
    shapes.clear()
    prefill.apply_set_page_table_batch(ws, [(8, 0, 0, [55]), (8, 0, 16383, [44])])
    assert shapes == [(1, 1)] * 2
    assert not ws._slot_mla_eq_idx[8]
    _check(ws)


@pytest.mark.slow
def test_equality_repairs_overwrites_and_catchup(monkeypatch):
    ws = _mirrors()
    monkeypatch.setattr(workspace, "_get_native_kv_op", lambda name: None)
    for updates in [
        [(1, 0, 0, [1, 2, 3]), (1, 1, 0, [8, 2, 9])],
        [(1, 0, 0, [8]), (1, 1, 2, [7]), (1, 1, 2, [3])],
        [(1, 0, 3, [11, 12])],
        [(1, 1, 4, [12])],
    ]:
        prefill.apply_set_page_table_batch(ws, updates)
        _check(ws)
    workspace.DeepSeekV41Workspace.set_slot_pages(ws, 1, 1, 3, [11])
    _check(ws)
    assert ws._slot_mla_eq_idx[1]
    prefill.apply_set_page_table_batch(ws, [(1, 1, 0, [0, 0, 0])])
    for name in ("mla", "idx"):
        getattr(ws, "_slot_" + name + "_len")[1] = 1
        getattr(ws, "_pin_slot_pt_counts_" + name)[1] = 1
        getattr(ws, "_pin_slot_pt_" + name)[1, 1:5] = -1
        getattr(ws, "slot_page_table_" + name)[1, 1:5] = -1
    ws.slot_page_counts[1] = ws.slot_page_counts_idx[1] = 1
    prefill.apply_set_page_table_batch(ws, [(1, 1, 0, [8])])
    _check(ws)


@pytest.mark.slow
def test_dense_and_random_updates():
    ws = _mirrors(128)
    dense = [(s, k, 0, [s, s]) for s in range(12) for k in (0, 1)]
    assert prefill.apply_set_page_table_batch(ws, dense) == 4
    rng = np.random.default_rng(15)
    for _ in range(100):
        updates = []
        for _ in range(9):
            s, k, col = map(int, rng.integers([12, 2, 120]))
            updates.append((s, k, col, rng.integers(16, size=8, dtype=np.int32)))
        prefill.apply_set_page_table_batch(ws, updates)
        _check(ws)


@pytest.mark.slow
def test_ring_fences_mutable_mirrors_and_reuses_storage(monkeypatch):
    pending = []
    completed = []

    class Event:
        def record(self, stream):
            self.buf = pending[-1]

        def query(self):
            return False

        def synchronize(self):
            completed.append(self.buf.clone())

    class Destination:
        device = "cuda:0"

        def copy_(self, snapshot, non_blocking):
            assert non_blocking
            pending.append(snapshot)

    empty = torch.empty

    def pinned(*args, **kwargs):
        assert kwargs.pop("pin_memory")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", pinned)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    ring = workspace._MirrorRing(2)
    src = torch.zeros((3, 6), dtype=torch.int32)[:, 1:3]
    for n in range(8):
        src.fill_(n)
        with torch.inference_mode(n % 4 < 2):
            ring.publish(Destination(), src)
        src.fill_(-1)
    assert len({p.data_ptr() for p in pending}) == 2
    assert len(completed) == 6
    for n, snapshot in enumerate(completed + pending[-2:]):
        assert (snapshot == n).all()
    ring.publish(Destination(), torch.arange(129, dtype=torch.int32))
    assert len(completed) == 7
    assert (completed[-1] == 6).all()
    assert pending[-1].tolist() == list(range(129))


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_async_cuda_parity_across_ring_wraps():
    ws = _mirrors(device="cuda")
    for n in range(80):
        prefill.apply_set_page_table_batch(
            ws, [(0, 0, 0, [n]), (8, 1, 16383, [n]), (8, 0, 16383, [n])]
        )
    _check(ws)


@pytest.mark.slow
def test_growth_reset_and_rebind_across_1m():
    cfg = workspace.DeepSeekV41Config.from_dict(
        dict(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4)
    )
    ws = workspace.DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    publish = prefill.apply_set_page_table_batch
    assert publish(ws, []) == 0
    assert publish(ws, [(0, 0, 16385, [])]) == 0
    publish(ws, [(0, 0, 16384, [5, 6]), (0, 1, 16384, [7, 8])])
    assert not ws.slots_have_identical_mla_idx([0])
    _check(ws)
    ws.reset_slot(0)
    _check(ws)
    publish(ws, [(0, 0, 0, [0, 1]), (0, 1, 0, [0, 1])])
    assert ws.slots_have_identical_mla_idx([0])
    publish(ws, [(0, 1, 1, [3])])
    assert not ws.slots_have_identical_mla_idx([0])
    ws.reset_slot(0, reset_page_tables=False)
    publish(ws, [(0, 0, 1, [3])])
    assert ws.slots_have_identical_mla_idx([0])
    _check(ws)


@pytest.mark.slow
def test_capture_rejects_mutable_host_input_before_ring_access(monkeypatch):
    class Destination:
        device = torch.device("cuda", 0)
        is_cuda = True

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="capture"):
        workspace.copy_host_mirror(Destination(), torch.arange(2, dtype=torch.int32))


@pytest.mark.slow
def test_negative_column_does_not_mutate_previous_mapping():
    ws = _mirrors(64)
    with pytest.raises(ValueError, match="first_page"):
        prefill.apply_set_page_table_batch(ws, [(0, 0, 1, [5]), (0, 1, -2, [3])])
    _check(ws)
    assert ws.slot_page_counts.sum() == 0


@pytest.mark.slow
def test_scratch_covers_small_verify_split_peaks(monkeypatch):
    cfg = workspace.DeepSeekV41Config.from_dict(
        dict(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            candidate_topk_blocks=2048,
        )
    )

    def split_size(rows, visible, candidates):
        slots = rows * min(32, 132 // rows)

        def aligned(n):
            return (n + 255) // 256 * 256

        return (
            aligned(slots * 512 * 8)
            + aligned(slots * candidates * 8)
            + 2 * aligned(slots * 4)
        )

    monkeypatch.setattr(workspace.ops, "indexer_full_scan_workspace_bytes", split_size)
    monkeypatch.setattr(
        workspace.ops, "indexer_c1_rescore_workspace_bytes", lambda *a: 0
    )
    scratch = workspace.DeepSeekV41Workspace._initial_shared_scratch_bytes(cfg, 32)
    assert scratch == max(split_size(r, 1048576, 2048) for r in range(1, 33))
