# SPDX-License-Identifier: Apache-2.0
"""Exercise the private part of a managed cut on independently allocated workspaces."""

import base64
from contextlib import nullcontext

import pytest
import torch

from tests.keel.helpers.coordinator import REF, RW
from tests.keel.helpers.frontier import _tiny_cfg
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import PageMappings, SlotState


def _scope(device):
    return torch.cuda.device(device) if device.type == "cuda" else nullcontext()


def _workspace(cfg, device, slot, position, pages):
    with _scope(device):
        ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=64, device=device)
        mappings = PageMappings()
        for kind, size, bind in (
            (0, cfg.mla_bytes_per_token, ws.bind_mla_latent_pool),
            (1, cfg.index_k_bytes_per_token, ws.bind_index_k_pool),
        ):
            bind(
                [
                    torch.zeros(
                        (
                            len(pages) + 1,
                            cfg.page_tokens // cfg.layer_compress_ratio(lid) * size,
                        ),
                        dtype=torch.uint8,
                        device=ws.device,
                    )
                    for lid in cfg.kv_source_layer_ids
                ]
            )
            mappings.map_pages(
                c.MapPagesOp(
                    REF, kind, kind + 1, 1, 0, RW, p.StorageMode.FIXED_PAGES, pages
                )
            )
            ws.set_slot_pages(slot, kind, 0, pages)
        state = SlotState(
            sampling=SamplingParams(),
            max_new_tokens=32,
            slot=slot,
            position=position,
            generated=9,
            protected_r=0,
            prompt_len=position - 8,
            mappings=mappings,
            page_phys_tables={0: pages, 1: pages},
        )
        return ws, state


def check_private_planes(cfg, source, target):
    # An odd cursor exercises an incomplete compressed pair and a partial
    # last KV page. Each layer uses a different pattern across the SWA wrap.
    position = cfg.swa_ring_capacity * 2 + 17
    count = (position + cfg.page_tokens - 1) // cfg.page_tokens
    src, old = _workspace(cfg, source, 0, position, list(range(count)))
    pages = list(range(count, 0, -1))
    dst, new = _workspace(cfg, target, 1, position, pages)
    with _scope(source):
        for group in ("early", "late", "draft"):
            src.advance_swa_range(0, group, position - cfg.sliding_window, position)
        src.update_engram_lookback(0, [11, 12, 13])
        for index, ring in enumerate(src.swa_rings):
            ring[0].copy_(
                torch.arange(ring.size(1), device=src.device, dtype=torch.int32)
                + index
                + 17 * (source.index or 0)
            )
        for layer in src.c2_layer_ids:
            src.c2_pending_pos[layer][0] = position - 1
            src.c2_pending_latent[layer][0].fill_((source.index or 0) + 1)
            src.c2_pending_gate[layer][0].fill_(layer + 2)
        record = src.export_cut(old, protected=0)

    with _scope(target):
        # The node owns every mapped page, including the private tail.
        arrays = [*dst.mla_latent_caches.values(), *dst.index_k_caches.values()]
        for tensor in arrays:
            tensor.fill_(97)
        views, raw = dst.prepare_cut(new, record, inline=True)
        assert base64.b64encode(raw).decode("ascii") == record["planes"]
        assert record["lookback"] == [11, 12, 13][-dst.lookback_depth:]
        assert record["c2"] == [position - 1] * len(dst.c2_layer_ids)
        damaged = dict(record, planes="!" + record["planes"][1:])
        with pytest.raises(ValueError):
            dst.prepare_cut(new, damaged, inline=True)
        rollback = dst.backup_cut(new, views)
        dst.install_cut(new, record, views, raw)
        assert dst.export_cut(new, protected=0) == record
        assert all(bool((tensor == 97).all()) for tensor in arrays)
        rollback()
        assert all(not bool(ring[1].any()) for ring in dst.swa_rings)
        assert all(not bool(ring[0].any()) for ring in dst.swa_rings)
        assert all(bool((tensor == 97).all()) for tensor in arrays)
        return len(raw)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_managed_cut_preserves_wrapped_private_planes(device):
    target = "cuda:1" if device != "cpu" and torch.cuda.device_count() > 1 else device
    assert (
        check_private_planes(_tiny_cfg(), torch.device(device), torch.device(target))
        > 0
    )
