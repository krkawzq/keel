# SPDX-License-Identifier: Apache-2.0
"""Shared session and kernel fixture construction."""

import json
import struct
from contextlib import ExitStack

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41.workspace import build_kv_kind_specs
from vllm.keel.runtime.engine_base import AttachedKvPool, limits
from vllm.keel.runtime.extensions import GENERATION, Registry


def init_graph_slots(eng, n):
    eng.kinds = build_kv_kind_specs(eng.cfg, ranks=[dict(rank=0)])
    eng.select(
        dict(
            execution=dict(page_tokens=eng.cfg.page_tokens),
            extensions=GENERATION,
            roles=["generate"],
            limits=limits(4096, eng.max_seqs),
            identity=dict(vocab_size=eng.cfg.vocab_size),
            generation=dict(supports_min_p=True, supports_token_filter=True),
        )
    )
    bind_graph_pools(eng, n)


def bind_graph_pools(eng, n):
    """Use the negotiated region layout for pre-bound workspace tensors."""
    for kind in eng.kinds[:2]:
        i = kind["id"]
        row = kind["ranks"][0]
        b = p.RegionBinding(
            i,
            1,
            i,
            0,
            0,
            i,
            p.Coverage.EVERY_PAGE,
            row["part_ids"],
            row["dtype"],
            row["packing"],
            n,
            n * row["slot_bytes"],
            0,
            [
                p.PartPlacement(n * x["offset"], x["len"], x["len"])
                for x in row["parts"]
            ],
            p.AccessRights(True, True),
            4,
            p.RegionHandleKind.CUDA_VMM_FD,
            p.RegionBacking("cuda_device"),
        )
        eng._attached_pools[i] = AttachedKvPool(b, ExitStack())


def admit_graph_slot(slot, sp, pages, budget, extra=b""):
    ext = c.ExtWriter()
    params = json.loads(extra or "{}")
    ids = Registry(GENERATION).ids
    if "min_p" in params:
        ext.push(
            ids["generation", "std.min_p"], True, c.encode_std_min_p(params["min_p"])
        )
    if "banned_tokens" in params:
        banned = params["banned_tokens"]
        n = len(banned)
        ext.push(
            ids["generation", "std.token_filter"],
            True,
            struct.pack(f"<II{n}I", n, 0, *banned) + bytes((n % 2) * 4),
        )
    ref = c.SlotRef(slot, 1)
    spec = c.GenerationSpec(
        1, sp.seed, budget, sp.temperature, sp.top_p, sp.top_k, ext=ext.to_bytes()
    )
    return [
        c.AcquireOp(
            ref,
            slot + 1,
            c.AttemptId(slot + 1, 1, 1, 1, 1),
            p.ExecutionRole.GENERATE,
            0,
            spec,
        ),
        *[
            c.MapPagesOp(
                ref,
                i,
                i,
                1,
                0,
                p.AccessRights(True, True),
                p.StorageMode.FIXED_PAGES,
                pages,
            )
            for i in range(2)
        ],
    ]


def slot_ops(engine, slot, sp, pages, budget):
    """Exercise the real acquire/map path on workspaces with pre-bound tensors."""
    from dataclasses import replace

    if engine.plan is None:
        init_graph_slots(engine, max(256, max(pages) + 1))
    ref = c.SlotRef(slot, engine.slots._generations[slot] + 1)
    ops = [
        replace(op, slot_ref=ref) for op in admit_graph_slot(slot, sp, pages, budget)
    ]
    ops[0] = replace(ops[0], stream_id=engine.last_stream + 1)
    for i, op in enumerate(ops):
        engine._op(op, i, [])
    engine.flush_ops()


def release_slot(engine, slot):
    engine._op(c.ReleaseOp(engine.slots.get(slot).ref), 0, [])


def extension(registry, scope, name, data):
    writer = c.ExtWriter()
    writer.push(registry.ids[scope, name], True, data)
    return writer.to_bytes()


def restore(engine, history, *, prompt=1, seed=42, budget=8, protected=0, cursor=None):
    ref = engine.slots.get(0).ref
    cut = prompt + len(history) - 1 if history else 0
    op = c.RestoreOp(
        ref,
        prompt,
        cut if cursor is None else cursor,
        protected,
        len(history),
        budget,
        seed,
        0,
        pending_token=history[-1] if history else None,
        history_tokens=history,
    )
    engine.slots.restore(op, engine)
    return engine.slots.require(ref)


def media_task(registry, count):
    keys = [
        c.ArtifactKey(bytes([i + 1]) * 16, bytes([i]) * 32, bytes(16), bytes(16))
        for i in range(count)
    ]
    slices = [c.BufferSlice(9, 1, i * 12, 12) for i in range(count)]
    return c.AuxSubmit(
        1,
        registry.ids["aux", "vendor.deepseek_v41.media"],
        0,
        slices,
        [],
        keys,
        [],
        struct.pack("<IIII", 2, 2, 1, 1) * count,
    )
