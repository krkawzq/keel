# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU runner for both scheduler owners."""

from __future__ import annotations

import asyncio
import os
import struct
from dataclasses import dataclass

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.protocol import KvLayout
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.runtime.elastic import EXTENSIONS
from vllm.keel.runtime.elastic_wire import STATE_LIMIT
from vllm.keel.runtime.engine_base import (
    host_memory,
    limits,
    make_offer,
    step_execution,
)
from vllm.keel.runtime.extensions import GENERATION, STEP, descriptor
from vllm.keel.runtime.portable import uint
from vllm.keel.runtime.slot_table import SlotTable
from vllm.keel.runtime.step import StepEngine
from vllm.keel.runtime.request_engine import RequestEngine

_MASK64 = 0xFFFF_FFFF_FFFF_FFFF
_U64 = struct.Struct("<Q")


def _mix_u64(values: tuple[int, ...]) -> int:
    """Deterministic 64-bit mixing hash (SplitMix64 finalizer)."""
    h = 0x9E37_79B9_7F4A_7C15
    for v in values:
        x = (v + 0x9E37_79B9_7F4A_7C15) & _MASK64
        x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & _MASK64
        x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & _MASK64
        x = (x ^ (x >> 31)) & _MASK64
        h = ((h ^ x) * 0xD6E8_FEB8_6659_FD93) & _MASK64
    return h ^ (h >> 32)


@dataclass
class DummyEngineConfig:
    model_id: str = "dummy-model"
    cache_compat: str = "112233445566778899aabbccddeeff01"
    page_tokens: int = 4
    vocab_size: int = 1024
    max_seqs: int = 16
    max_batch_tokens: int = 256
    max_queue_depth: int = 4
    rank: int = 0
    tp_size: int = 1
    slot_bytes: int = 128
    num_parts: int = 2
    layout: KvLayout = KvLayout.LAYER_MAJOR
    available_kv_bytes: int | None = 64 * 1024 * 1024
    has_boundary: bool = True
    has_handoff: bool = True
    state_only: bool = False
    variable_pages: bool = False
    variable_frontier: bool = False
    reusable_frontier: bool = False
    arena_bytes: int | None = None
    support_spec: bool = True
    gpu_ordinal: int | None = None
    numa: int | None = 0

    owner: str = "step"
    max_context: int = 4096
    export_slots: int = 64
    forced_tokens: tuple[int, ...] = ()
    accept_width: int = 4
    elastic_pd: bool = False


class DummyModelEngine(StepEngine, RequestEngine):
    def __init__(self, config=None):
        cfg = self.config = config or DummyEngineConfig()
        self.rank = cfg.rank
        self.tp_size = cfg.tp_size
        self.slots = SlotTable(cfg.max_seqs)
        if cfg.elastic_pd and cfg.owner == "step":
            self.elastic_phases = ("P", "D")
        self.kinds = []
        if (
            cfg.owner not in ("step", "request")
            or cfg.page_tokens < 1
            or cfg.slot_bytes < 16
        ):
            raise ValueError("invalid dummy configuration")
        if cfg.owner == "request":
            return
        for coverage, enable, span in [
            ("every_page", not cfg.state_only, cfg.variable_pages),
            ("boundary", cfg.has_boundary and not cfg.state_only, False),
            ("handoff", cfg.has_handoff, cfg.variable_frontier),
        ]:
            if not enable:
                continue
            n = 1 if span or coverage != "every_page" else cfg.num_parts
            if (
                cfg.slot_bytes % n
                or cfg.slot_bytes // n < 8
                or (span and cfg.slot_bytes < cfg.page_tokens * 8)
            ):
                raise ValueError("invalid slot geometry")
            size = cfg.slot_bytes // n
            row = dict(
                rank=self.rank,
                slot_bytes=cfg.slot_bytes,
                parts=[dict(offset=i * size, len=size) for i in range(n)],
                part_ids=[f"{coverage}.{i}" for i in range(n)],
                dtype="u8",
                packing="dummy",
                layout="slot_major" if span else KvLayout(cfg.layout).value,
            )
            schema = dict(storage="fixed", align=8)
            if span:
                schema.update(
                    storage="span",
                    max_object_bytes=cfg.slot_bytes,
                    arena_bytes=cfg.arena_bytes,
                )
            if coverage == "handoff":
                schema["reusable"] = cfg.reusable_frontier
            self.kinds.append(
                dict(
                    id=len(self.kinds),
                    name=coverage,
                    coverage=coverage,
                    schema=schema,
                    ranks=[row],
                )
            )

    @classmethod
    def from_kwargs(cls, **kw):
        return cls(
            DummyEngineConfig(
                **{
                    k: v
                    for k, v in kw.items()
                    if k in DummyEngineConfig.__dataclass_fields__
                }
            )
        )

    def offer(self, session_id):
        cfg = self.config
        request = cfg.owner == "request"
        ex = (
            dict(
                owner="request",
                max_active=cfg.max_seqs,
                max_queued=0,
                max_delta_tokens=1,
                resume="none",
            )
            if request
            else step_execution(
                list(p.ExecMode) if cfg.support_spec else list(p.ExecMode)[:4],
                cfg.page_tokens,
                cfg.max_seqs,
                cfg.max_batch_tokens,
                cfg.max_queue_depth,
                4 if cfg.support_spec else 0,
            )
        )
        ext = [x for x in GENERATION if x["name"] == "scores"]
        if self.elastic_phases:
            self._elastic_session = session_id
            ext = [*GENERATION, *EXTENSIONS]
        if not request:
            ext += STEP + [descriptor("vendor.dummy.media", "aux", 4096, "bytes")]
        offer = make_offer(
            session_id,
            engine="dummy",
            model=cfg.model_id,
            vocab=cfg.vocab_size,
            synthetic=True,
            world=self.tp_size,
            execution=ex,
            limits=limits(
                cfg.max_context, cfg.max_seqs, cfg.max_queue_depth, 0 if request else 4
            ),
            extensions=ext,
            memory=[] if request else [host_memory(self.rank)],
            kinds=self.kinds,
            roles=["generate"]
            if request or not cfg.has_handoff
            else ["generate", "produce", "consume"],
            handles=[] if request else ["shared_host_memfd"],
            export=not request,
            penalties=bool(self.elastic_phases),
            prefix=cfg.cache_compat,
            handoff=cfg.cache_compat,
            rng="splitmix64",
        )
        if self.elastic_phases:
            offer["generation"]["exact_resume"] = not cfg.variable_pages
        if not request and cfg.support_spec:
            offer["execution_options"].append(
                {
                    **ex,
                    "speculation": {"fused": dict(max_width=4)},
                    "modes": ex["modes"][:4],
                }
            )
        if not request:
            offer["aux"]["independent_execution"] = True
        return offer

    def select(self, plan):
        if self.config.owner == "step":
            super().select(plan)
            self._profile_execution = self.plan["execution"]
            self._profile_roles = self.plan["roles"]
            self._profile_generation = 0
            self._mapping_generation = 1
        else:
            RequestEngine.select(self, plan)

    def profile_control(self, action, params):
        if action == "profile":
            roles = self.plan["roles"]
            ex = self.plan["execution"]
            generation = self._profile_generation
        else:
            role = params["role"]
            if (uint(params["profile_generation"]) != self._profile_generation
                    or uint(params["mapping_generation"]) != self._mapping_generation
                    or params.get("require_graph") or params.get("require_vision")
                    or len(self.slots)):
                raise ValueError("unavailable dummy profile")
            roles = [role]
            base = self._profile_execution
            ex = self._role_execution(
                role,
                uint(params.get("max_rows", base["max_rows"]), 32),
                uint(params.get("max_members", base["max_members"]), 32),
            )
            generation = self._profile_generation + 1
            if action == "reconfigure_profile":
                self._elastic_undo.callback(
                    self._install_profile, self.plan["roles"], self.plan["execution"],
                    self._profile_generation,
                )
                self._install_profile(roles, ex, generation)
        caps = []
        if {"prefill", "chunked_prefill"}.intersection(ex["modes"]):
            caps.append("text_prefill")
        if "decode" in ex["modes"]:
            caps.append("decode")
        return dict(resident_profile=dict(
            roles=roles, profile_generation=generation, mapping_generation=1,
            ready_capabilities=caps, max_rows=ex["max_rows"],
            max_members=ex["max_members"], modes=ex["modes"],
        ))

    def export_region(self, region_id, region_gen, rank, kind):
        cfg = self.config
        k = self.kinds[kind]
        row = k["ranks"][0]
        count = cfg.export_slots
        size = count * cfg.slot_bytes
        placements = [
            p.PartPlacement(x["offset"] * count, x["len"], x["len"])
            if row["layout"] == "layer_major"
            else p.PartPlacement(x["offset"], cfg.slot_bytes, x["len"])
            for x in row["parts"]
        ]
        h = p.RegionHandleKind.SHARED_HOST_MEMFD
        spec = p.RegionBinding(
            region_id,
            region_gen,
            region_id,
            region_id,
            rank,
            kind,
            p.Coverage(k["coverage"]),
            row["part_ids"],
            row["dtype"],
            row["packing"],
            count,
            size,
            0,
            placements,
            p.AccessRights(True, True),
            8,
            h,
            p.RegionBacking(h.value, size),
            p.CacheStorage(k["schema"]["storage"]),
            sharding=p.binding_sharding(k["schema"]),
        )
        fd = create_sealed_memfd("keel-export", size)
        self._exports[region_id] = fd
        self.bind_region(spec, [os.dup(fd)])
        return spec, [os.dup(fd)]

    def _view(self, x):
        pool = self._attached_pools[x.region_id]
        if x.storage_mode == p.StorageMode.FIXED_PAGES:
            return pool.slot_part_memoryview(0, x.offset)
        start = pool.spec.offset + x.offset
        return pool.mapping.full_memoryview()[start : start + 16]

    def score_at_cut(self, st):
        return self._score(st.last_sampled_token, st.logprobs)

    def _cut_parts(self, st, protected):
        end = max(st.position, protected)
        count = (end + self.page_tokens - 1) // self.page_tokens
        if self.page_kinds and count * self.config.slot_bytes > STATE_LIMIT:
            raise ValueError("UnsupportedCut: fixed page budget")
        for kind in sorted(self.page_kinds):
            for i in range(count):
                region, physical, _ = st.mappings[kind, i]
                pool = self._attached_pools[region]
                rows = min(self.page_tokens, end - i * self.page_tokens)
                for part, placement in enumerate(pool.spec.placements):
                    # Only the prefix written by execute_members belongs to this slot.
                    stride = 8 if placement.len >= 8 * self.page_tokens else 1
                    yield pool, part, physical, min(rows * stride, placement.len)

    def save_state(self, st, op, *, cut_meta=None):
        if cut_meta is not None:
            pages = []
            if "protected" in cut_meta:
                for pool, part, page, size in self._cut_parts(st, cut_meta["protected"]):
                    with pool.slot_part_memoryview(part, page) as view:
                        pages.append(view[:size].hex())
            elif self.page_kinds:
                raise ValueError("UnsupportedCut: dummy pages require inline state")
            return dict(
                pages=pages,
                version=1, hash=st.custom_state.get("hash", 0),
                seed=st.sampling.seed, counter=st.rng_state,
                forced=list(self.config.forced_tokens),
                accept_width=self.config.accept_width,
            )
        for x in op.targets:
            with self._view(x) as v:
                struct.pack_into(
                    "<QQ", v, 0, st.position, st.custom_state.get("hash", 0)
                )
        return [16] * len(op.targets)

    def restore_state(self, st, op, ext):
        if "portable" in ext:
            model = ext["portable"]["model"]
            if (
                type(model["version"]) is not int or model["version"] != 1
                or type(model["hash"]) is not int or not 0 <= model["hash"] <= _MASK64
                or model["seed"] != ext["portable"]["rng_seed"]
                or model["forced"] != list(self.config.forced_tokens)
                or model.get("accept_width", self.config.accept_width)
                != self.config.accept_width
                or model["counter"] != st.rng_state or model["seed"] != st.sampling.seed
            ):
                raise ValueError("incompatible dummy state")
            if self.page_kinds and not ext.get("retained_only"):
                raise ValueError("UnsupportedCut: dummy pages require inline state")
            if ext.get("retained_only"):
                parts = self._cut_parts(st, st.protected_r)
                writes = []
                for (pool, part, page, size), value in zip(
                    parts, model["pages"], strict=True
                ):
                    raw = bytes.fromhex(value)
                    with pool.slot_part_memoryview(part, page) as view:
                        if len(raw) != size:
                            raise ValueError("invalid page length")
                        writes.append((pool, part, page, raw.ljust(len(view), b"\0")))

                def publish():
                    for pool, part, page, raw in writes:
                        with pool.slot_part_memoryview(part, page) as view:
                            view[:] = raw

                self._elastic_publish = publish
            st.custom_state["hash"] = model["hash"]
            return
        saved = set()
        for x in op.snapshots:
            with self._view(x) as v:
                saved.add(struct.unpack_from("<QQ", v))
        if len(saved) > 1 or (saved and next(iter(saved))[0] != op.cursor_c):
            raise ValueError("snapshot cut mismatch")
        if saved:
            st.custom_state["hash"] = saved.pop()[1]
        elif op.cursor_c:
            old = self.slots.require(st.ref)
            if old.position != op.cursor_c:
                raise ValueError("missing snapshot")
            st.custom_state["hash"] = old.custom_state.get("hash", 0)

    def _sample(self, h, seed, i):
        forced = self.config.forced_tokens
        return (
            forced[i]
            if i < len(forced)
            else _mix_u64((h, seed, i)) % self.config.vocab_size
        )

    def _score(self, tok, k):
        return c.ScoreEntry(
            0.0, [((tok + i) % self.config.vocab_size, -float(i)) for i in range(k)]
        )

    def execute_members(self, batch, step_ext, valid, writes):
        for _, m, st, ext in valid:
            h = st.custom_state.get("hash", 0)
            tokens = []
            scores = []
            draft = m.action == p.StepAction.DRAFT
            prompt = m.action == p.StepAction.PREFILL
            accepted = min(m.spec_width, self.config.accept_width)
            inputs = (
                batch.tokens[m.tokens_offset : m.tokens_offset + m.tokens_len]
                if prompt
                else [st.last_sampled_token] * (m.spec_width if draft else accepted + 1)
            )
            if prompt and st.needs_prompt_tracking:
                st.record_prompt_tokens(inputs, st.position + len(inputs))
            for j, tok in enumerate(inputs):
                pos = st.position + j if draft else st.position
                h = _mix_u64((h, tok if prompt or not j else tokens[-1], pos))
                if draft:
                    tokens.append(self._sample(h, st.rng_stream, st.generated + j))
                    continue
                if pos >= m.protected_prefix_end and self.page_kinds:
                    page, off = divmod(pos, self.page_tokens)
                    rid, target, _ = st.mappings[0, page]
                    pool = self._attached_pools[rid]
                    if isinstance(target, c.SpanEntry):
                        with pool.mapping.full_memoryview() as view:
                            _U64.pack_into(
                                view, pool.spec.offset + target.offset + off * 8, h
                            )
                        if off + 1 == self.page_tokens:
                            writes.append(
                                c.WriteReceipt(
                                    0xFFFFFFFF, st.ref, page, 0, 8 * self.page_tokens
                                )
                            )
                    else:
                        for part in range(len(pool.spec.placements)):
                            with pool.slot_part_memoryview(part, target) as view:
                                if len(view) >= 8 * self.page_tokens:
                                    _U64.pack_into(view, off * 8, h)
                                else:
                                    view[off % len(view)] = h & 255
                st.position += 1
                st.custom_state["hash"] = h
                if prompt and (
                    j + 1 < len(inputs) or not m.flags & p.MEMBER_FLAG_SAMPLE
                ):
                    continue
                token = self._sample(h, st.rng_stream, st.generated)
                tokens.append(token)
                if st.logprobs is not None:
                    scores.append(self._score(token, st.logprobs))
                st.last_sampled_token = token
                st.generated += 1
                st.record_generated_token(token)
                if st.check_finish_after_token(token):
                    break
            if draft:
                st.draft_tokens = tokens
            yield c.StepMemberResult(
                st.ref,
                st.position,
                0 if draft else min(accepted, len(tokens)),
                st.finish_reason,
                p.MemberStatus.OK,
                0,
                tokens,
                scores,
            )

    def parameters(self, req, pol):
        return None

    async def outputs(self, st, prompt, pol, params):
        h = 0
        for pos, tok in enumerate(prompt):
            h = _mix_u64((h, tok, pos))
        spec = st.req.spec
        for i in range(spec.max_new_tokens):
            await asyncio.sleep(0)
            tok = self._sample(h, spec.seed, i)
            scores = [] if pol.logprobs is None else [self._score(tok, pol.logprobs)]
            yield [tok], scores, None, i + 1 == spec.max_new_tokens
            h = _mix_u64((h, tok, len(prompt) + i))

    def run_aux(self, cmd, cancelled=False):
        status = p.AuxItemStatus.CANCELLED if cancelled else p.AuxItemStatus.OK
        return c.AuxDone(
            cmd.ticket,
            True,
            [
                c.AuxItemResult(k.artifact_id, status, 0, 0, 0)
                for k in cmd.artifact_keys
            ],
        )


DummyEngine = DummyModelEngine
