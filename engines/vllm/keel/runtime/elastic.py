# SPDX-License-Identifier: Apache-2.0
"""Cold, owner-loop continuation transactions. No ticket or device handle travels."""

from __future__ import annotations

import json
import math
from contextlib import ExitStack
from dataclasses import asdict, replace
from functools import partial

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p

from . import elastic_wire as wire
from .extensions import descriptor
from .portable import MAX_STATE, digest, encode, seal, uint, validate_history, verify
from .slot_table import SlotTable

CONTROL = "vendor.keel.elastic_cut"
CONTROL_LIMIT = 256 << 10
EXTENSION = dict(
    descriptor(CONTROL, "control", CONTROL_LIMIT, "elastic_pd_v1"),
    control_mutating=True, required=False,
)


EXTENSIONS = [EXTENSION, *wire.DESCRIPTORS.values()]

_BATCH_OPS = {
    "freeze_export_slots": ("freeze_slot", {"cut_meta", "grants"}),
    "import_slots_inactive": ("import_slot_inactive", {"manifests", "states"}),
    "activate_slots": ("activate_slot", {"owner_epoch"}),
    "thaw_slots": ("thaw_slot", set()),
}


def enabled(plan):
    return bool(plan and any(d in EXTENSIONS for d in plan.get("extensions", ())))


def transaction_limit(params):
    # The private phase envelope and JSON escaping are outside the RPC budget.
    if not isinstance(params, dict):
        raise ValueError("invalid control parameters")
    if params.get("op") == "standard":
        return wire.ranks.METADATA + 4096
    return CONTROL_LIMIT


def _spec(engine, spec):
    base = replace(spec, ext=b"")
    result = asdict(base)
    extensions = {}
    for record in c.iter_ext_records(spec.ext) if spec.ext else ():
        name = engine.registry.lookup(record.schema_id, "generation")
        desc = engine.registry.table[record.schema_id - 1]["descriptor"]
        if name in extensions:
            raise ValueError("duplicate policy")
        extensions[name] = [desc["schema_digest"], record.required,
                            bytes(record.payload).hex()]
    result["ext"] = extensions
    return result


def _local_spec(engine, record):
    args = record.copy()
    writer = c.ExtWriter()
    for name, (schema, required, payload) in args.pop("ext").items():
        idx = engine.registry.ids["generation", name]
        desc = engine.registry.table[idx - 1]["descriptor"]
        if (schema != desc["schema_digest"] or type(required) is not bool
                or not isinstance(payload, str) or len(payload) > desc["max_bytes"] * 2):
            raise ValueError("incompatible generation schema")
        writer.push(idx, required, bytes.fromhex(payload))
    return c.GenerationSpec(**args, ext=writer.to_bytes())


def _controls(st):
    tracker = st._constraint_tracker
    return dict(
        reasoning=[st.in_thinking, st.thinking_tokens_used, st.think_end_index],
        remaining=(
            None if st.thinking_budget is None
            else max(0, st.thinking_budget - st.thinking_tokens_used)
        ),
        gate=st.control_gate_state, forced_end=st.needs_forced_thinking_end(),
        banned=list(st.banned_tokens), dynamic=list(st.dynamic_banned_tokens()),
        counts=sorted([k, v] for k, v in st.generated_token_counts.items()),
        tracker=None if tracker is None else [
            tracker.trigger_progress, tracker.bound_fired, tracker.in_thinking,
            tracker.tokens_after_eos,
        ],
    )


def _set_inactive(slots, st, flag, value):
    if getattr(st, flag) == value:
        return
    if st.grammar_matcher is not None:
        st.grammar_matcher.pause_masks(value)
    setattr(st, flag, value)
    if value:
        slots._inactive[st.slot] = st
    else:
        slots._inactive.pop(st.slot, None)


def _validate(engine, data, *, retained_only=False, freezing=False):
    if set(data) - {
        "version", "digest", "P", "g", "C", "R", "pending", "score", "spec",
        "attempt", "flags", "history", "prompt_seen", "identity", "rank", "rng_algo",
        "rng_stream", "rng_seed", "rng_state", "sampling_seed", "controls", "grammar",
        "draft_greedy", "shared_owner", "restore_epoch", "owner_epoch", "model",
        "retained_digest", "plan_digest",
    }:
        raise ValueError("unknown continuation field")
    P, g, C, R = (uint(data[k]) for k in ("P", "g", "C", "R"))
    history = data["history"]
    vocab = engine.plan["identity"]["vocab_size"]
    generated = history if retained_only else history[P:]
    validate_history(history, vocab)
    validate_history(data["prompt_seen"], vocab)
    spec = data["spec"]
    uint(spec["max_new_tokens"], 32)
    uint(spec["seed"])
    uint(data["sampling_seed"])
    uint(data["flags"], 8)
    uint(spec["prompt_len"])
    if type(spec["top_k"]) is not int or not -1 <= spec["top_k"] < 2**31:
        raise ValueError("invalid top_k")
    for name in ("stop_token_ids", "eos_token_ids"):
        validate_history(spec[name], vocab)
    for name, value in data["attempt"].items():
        uint(value, 128 if name == "request_id" else 32)
    if g:
        uint(data["pending"], 32)
    terminal = set(spec["stop_token_ids"]) | set(spec["eos_token_ids"])
    if (
        P != spec["prompt_len"] or not P or R > P
        or type(data["draft_greedy"]) is not bool
        or type(data["shared_owner"]) is not bool
        or type(data["rank"]) is not int
        or terminal and not terminal.isdisjoint(generated)
        or not freezing and len(history) != (g if retained_only else P + g)
        or g >= data["spec"]["max_new_tokens"]
        or (C != P + g - 1 if g else C > P)
        or not freezing and data["pending"] != (history[-1] if g else None)
        or g and data["pending"] >= vocab
        or len(data["prompt_seen"]) > P
        or data["prompt_seen"] != sorted(set(data["prompt_seen"]))
        or not retained_only and data["prompt_seen"]
        and not set(data["prompt_seen"]).issubset(history[:P])
        or data["identity"] != engine.plan["identity"]
        or data["rng_algo"] != engine.plan["generation"]["rng_algo"]
    ):
        raise ValueError("invalid continuation cut or identity")
    for key in ("rng_stream", "rng_seed", "rng_state", "owner_epoch", "restore_epoch"):
        uint(data[key])
    score = data["score"]
    if score is not None:
        tops = score["top_scores"]
        if (
            set(score) != {"chosen_logprob", "top_scores"}
            or type(score["chosen_logprob"]) not in (int, float)
            or not g or not math.isfinite(score["chosen_logprob"])
            or len(tops) > engine.plan["generation"]["max_top_logprobs"]
            or any(uint(i) >= vocab or type(lp) not in (int, float)
                   or not math.isfinite(lp) for i, lp in tops)
            or len({i for i, _ in tops}) != len(tops)
        ):
            raise ValueError("invalid pending score")


def finish_restore(engine, st, op, data, *, retained_only=False, program=None):
    """SlotTable has replayed policy only. Bind a fresh, already replayed cursor."""
    from .grammar import GrammarSession, _spec as grammar_spec

    generated = data["history"] if retained_only else data["history"][data["P"]:]
    if st.finished or _controls(st) != data["controls"]:
        raise ValueError("terminal or inconsistent policy cursor")
    if st.needs_prompt_tracking and st.position and not st.prompt_token_ids:
        raise ValueError("missing prompt penalty state")
    if (
        (st.needs_gen_counts or st.retain_history) and st.generated_tokens != generated
        or retained_only and (generated or "retained_digest" in data)
        and data.get("retained_digest") != wire.sha(encode(generated))
    ):
        raise ValueError("inconsistent penalties or retained journal")
    checkpoint = data["grammar"]
    arena = engine.slots._arena
    replicated = "plan_digest" in data
    match = bool(st.constraint and (arena is None or arena.rank == 0 or replicated))
    if match != (checkpoint is not None):
        raise ValueError("grammar ownership mismatch")
    if match:
        if (
            checkpoint["compile_status"] != "ready"
            or checkpoint["spec"] != grammar_spec(st.constraint)
            or checkpoint["history"] != generated
            or checkpoint["initial_thinking"] != st.starts_in_reasoning
            or checkpoint["end_id"] != st.thinking_end_token_id
        ):
            raise ValueError("grammar policy mismatch")
        gm = engine._ensure_grammar_manager()
        if gm is None:
            raise ValueError("grammar unavailable")
        st.set_grammar_matcher(
            GrammarSession.import_portable(gm, checkpoint, program=program)
        )
        st.grammar_tokens_accepted = checkpoint["accepted"]
        if replicated:
            matcher = st.grammar_matcher
            if (matcher._plan is None or matcher._used_fallback
                    or gm.plan_digest(matcher._plan).hex() != data["plan_digest"]):
                raise ValueError("restored device plan mismatch")
            matcher._replica = engine.rank != 0 and arena is not None
            st.custom_state["replicated_cut"] = True
        elif arena is not None:
            # The portable cursor is owner-only. Seed no device-only Plan on
            # rank zero when followers will consume shared masks.
            st.grammar_matcher._shared_only = True
    score = data["score"]
    if (score is not None) != (bool(st.generated) and st.logprobs is not None):
        raise ValueError("missing or unexpected pending score")
    if score is not None:
        if len(score["top_scores"]) != st.logprobs:
            raise ValueError("pending score count differs from policy")
        entry = c.ScoreEntry(
            score["chosen_logprob"], [tuple(pair) for pair in score["top_scores"]]
        )
        st.custom_state["pending_score"] = (st.generated, entry)
    st.rng_stream = data["rng_stream"]
    st.sampling = replace(st.sampling, seed=data["sampling_seed"])
    st.restore_epoch = uint(data["restore_epoch"] + 1)
    st.owner_epoch = data["owner_epoch"]
    st.draft_greedy = data["draft_greedy"]
    st.staged_inactive = True
    if st.grammar_matcher is not None:
        st.grammar_matcher.pause_masks(True)
    engine.restore_state(st, op, {"portable": data, "retained_only": retained_only})


def _map_target(engine, table, st, mappings, data):
    page = engine.page_tokens
    maximum = (engine._max_context_tokens + page - 1) // page
    for item in mappings:
        if (set(item) != {"kind", "region_id", "region_gen", "first_page",
                          "write", "pages"}
                or not isinstance(item["pages"], list)):
            raise ValueError("invalid mapping fields")
        op = c.MapPagesOp(
            st.ref, uint(item["kind"], 16), uint(item["region_id"], 32),
            uint(item["region_gen"], 32), uint(item["first_page"], 32),
            p.AccessRights(True, item["write"]), p.StorageMode.FIXED_PAGES,
            [uint(i, 32) for i in item["pages"]],
        )
        if (
            type(item["write"]) is not bool or op.kind not in engine.page_kinds
            or op.first_page + len(op.pages) > maximum
            or any((op.kind, op.first_page + i) in st.mappings
                   for i in range(len(op.pages)))
        ):
            raise ValueError("invalid target mapping")
        if not op.pages:
            # A prompt cut can precede its first grant. Validate the binding
            # without submitting an empty page-table mutation.
            pool = engine._attached_pools[op.region_id]
            b = pool.spec
            if (data["C"] or data["R"] or op.first_page or pool.kind != op.kind
                    or b.region_gen != op.region_gen or not b.access.read
                    or (op.access.write and not b.access.write)
                    or b.coverage != p.Coverage.EVERY_PAGE
                    or b.storage != p.CacheStorage.FIXED):
                raise ValueError("invalid empty continuation map")
            continue
        binding = engine.validate_ref(op, op.access.write)
        if not binding.access.read:
            raise ValueError("unreadable target mapping")
        table.map_pages(st, op)
        table.set_page_table(st.slot, op.kind, op.region_id, op.first_page, op.pages)
    _check_pages(engine, st, data)


def _check_pages(engine, st, data):
    page = engine.page_tokens
    extent = (max(data["C"], data["R"]) + page - 1) // page
    for kind in engine.page_kinds:
        st.mappings.check_access(kind, 0, extent, extent)
    # Walk fixed runs once. Installed slots already own their pages. An
    # inactive import must also exclude incompatible claims in the live table.
    importing = engine.slots.get(st.slot) is not st
    used = {}
    count = 0
    for region, write, pages in st.mappings.fixed_ranges():
        count += len(pages)
        seen = used.setdefault(region, {})
        claims = engine.slots._claims.get(region) if importing else None
        for physical in pages:
            if seen.get(physical) or (write and physical in seen):
                raise ValueError("aliased writable page")
            seen[physical] = write
            claim = claims.get(physical, 0) if claims else 0
            if claim < 0 or (claim and write):
                raise ValueError("continuation page still owned")
    if count != len(st.mappings):
        raise ValueError("continuation requires fixed pages")


def _buffer(engine, grant, write):
    if set(grant) != {"offset", "byte_len", "buffer_id", "generation"}:
        raise ValueError("invalid grant fields")
    offset, size = uint(grant["offset"]), uint(grant["byte_len"])
    spec, mapping = engine._aux_buffers[uint(grant["buffer_id"], 32)]
    if (
        spec.generation != uint(grant["generation"], 32)
        or spec.purpose != "elastic-state-v1"
        or not (spec.access.write if write else spec.access.read)
        or not 0 < size <= MAX_STATE or offset + size > spec.byte_len
    ):
        raise ValueError("invalid continuation grant")
    return mapping.uint8_tensor().numpy()[offset:offset + size]


def _rank_item(items, engine):
    if not isinstance(items, (list, tuple)) or len(items) != engine.tp_size:
        raise ValueError("missing rank receipt")
    return items[engine.rank]


def _read(engine, value):
    if "grant" not in value:
        return value
    if set(value) != {"grant", "length"}:
        raise ValueError("invalid grant reference")
    view = _buffer(engine, value["grant"], False)
    length = uint(value["length"])
    if not 0 < length <= len(view):
        raise ValueError("invalid continuation length")
    return json.loads(view[:length].tobytes())


def _write(engine, state, grants):
    import numpy as np

    grant = _rank_item(grants, engine)
    view = _buffer(engine, grant, True)
    raw = encode(state)
    if len(raw) > len(view):
        raise ValueError("continuation grant too small")
    # Publish only after every rank reports enough space and the same cut.
    engine._elastic_publish = partial(
        np.copyto, view[:len(raw)], np.frombuffer(raw, np.uint8)
    )
    return dict(length=len(raw), digest=state["digest"])


def _agreement(data):
    common = data.copy()
    for name in ("model", "rank", "digest", "program"):
        common.pop(name, None)
    common["model_header"] = {
        k: v for k, v in data["model"].items() if k not in ("planes", "pages")
    }
    if "media" in common:
        common["media"] = [
            {key: value for key, value in row.items() if key != "data"}
            for row in common["media"]
        ]
    if data["shared_owner"] and "plan_digest" not in data:
        common.pop("grammar")
        common.pop("program_digest", None)
    return digest(common)


class ElasticEngine:
    """Provider opt-in. Only the serialized control owner may enter these ports."""

    elastic_phases = ()
    _elastic_undo = None
    _elastic_check = None
    _elastic_publish = None
    _elastic_failed = False
    _applying_batch = False

    def elastic_cut_support(self):
        active = enabled(self.plan)
        modes = self.plan["execution"].get("modes", ()) if active else ()
        phases = []
        prompt = {"prefill", "chunked_prefill"}.intersection(modes)
        roles = set(self.plan["roles"]) if active else set()
        if ("P" in self.elastic_phases and prompt
                and roles.intersection(("generate", "produce"))):
            phases.append("P")
        if ("D" in self.elastic_phases and "decode" in modes
                and roles.intersection(("generate", "consume"))):
            phases.append("D")
        exports = list(phases)
        if "P" in phases and "D" in self.elastic_phases and "D" not in exports:
            exports.append("D")
        return {
            "export": exports, "import": phases,
            "exact_resume": bool(active and self.plan["generation"]["exact_resume"]),
            "version": 1, "max_checkpoint_bytes": MAX_STATE,
        }

    def _elastic_idle(self):
        if (
            self._elastic_failed or self.has_pending_step()
            or self.pending or self._deferred_retry_ops
            or getattr(self, "_pending_prefills", None)
            or getattr(self, "_inflight_constraint_aux", None)
            or (self.slots._arena is not None and self.slots._arena._leased)
        ):
            raise ValueError("unretired producer at cut")

    def check_cut_ready(self, ref):
        slot = ref.slot
        if (
            self._elastic_failed or self.pending_step_touches(slot)
            or any(op.slot_ref.slot == slot for op in self.pending)
            or self._deferred_retry_ops and any(
                status.slot_ref.slot == slot for status in self._deferred_retry_ops[1]
            )
        ):
            raise ValueError("unretired producer at cut")

    def pending_step_touches(self, slot):
        return self.has_pending_step()

    def score_at_cut(self, st):
        saved = st.custom_state.get("cut_score")
        return saved[1] if saved and saved[0] == st.generated else st.pending_score

    def pending_at_cut(self, st):
        return st.last_sampled_token

    def _cut_payload(self, st, meta, *, protected=None, snapshot=None):
        if st.finished or st.staged_inactive or st.draft_ticket:
            raise ValueError("terminal, inactive or unverified draft")
        if ("D" if st.generated else "P") not in self.elastic_cut_support()["export"]:
            raise ValueError("unsupported export")
        if meta.keys() - {"history", "score", "owner_epoch", "late_from", "seed_from"}:
            raise ValueError("unsupported cut metadata")
        history = list(meta["history"])
        generated = history[st.prompt_len:] if protected is None else st.generated_tokens
        if (st.needs_gen_counts or st.retain_history) and (
            len(st.generated_tokens) != st.generated or generated != st.generated_tokens
        ):
            raise ValueError("inconsistent output journal")
        if st.generated and st.logprobs is not None:
            entry = self.score_at_cut(st)
            if (
                entry is None or meta.get("score") is None
                or wire._score(json.loads(encode(meta["score"])), self._vocab_size)
                != wire._score(json.loads(encode(asdict(entry))), self._vocab_size)
            ):
                raise ValueError("inconsistent pending score")
        # The slot fence retires its own producers. Mask workers compute
        # on private snapshots and pause_masks invalidates late publication.
        matcher = st.grammar_matcher
        replicated = (protected is not None and self.slots._arena is not None
                      and matcher is not None and matcher._plan is not None
                      and not matcher._shared_only and not matcher._used_fallback)
        grammar = None
        if matcher is not None:
            grammar = matcher.export_portable(generated, replicated_plan=replicated)
        if grammar is not None and grammar["accepted"] != st.grammar_tokens_accepted:
            raise ValueError("grammar acceptance count mismatch")
        acquire = st.custom_state["acquire"]
        pending = self.pending_at_cut(st) if snapshot is None else snapshot[0]
        data = dict(
            P=st.prompt_len, g=st.generated, C=st.position,
            R=st.protected_r if protected is None else protected,
            pending=pending, score=meta.get("score"),
            spec=_spec(self, st.spec), attempt=asdict(acquire.attempt),
            flags=acquire.flags,
            history=history, prompt_seen=sorted(st.prompt_token_ids),
            identity=self.plan["identity"], rank=self.rank,
            rng_algo=self.plan["generation"]["rng_algo"], rng_stream=st.rng_stream,
            sampling_seed=st.sampling.seed, rng_seed=st.sampling.seed,
            rng_state=st.rng_state,
            controls=_controls(st), grammar=grammar, draft_greedy=st.draft_greedy,
            shared_owner=bool(st.constraint and self.slots._arena is not None),
            restore_epoch=st.restore_epoch,
            owner_epoch=meta.get("owner_epoch", st.owner_epoch),
        )
        if (
            data["owner_epoch"] < st.owner_epoch
            or (data["score"] is not None
                and (st.logprobs is None
                     or len(data["score"]["top_scores"]) != st.logprobs))
            or (data["score"] is not None) != (
                bool(st.generated) and st.logprobs is not None
            )
        ):
            raise ValueError("invalid owner or pending score")
        if replicated:
            gm = self._ensure_grammar_manager()
            data["plan_digest"] = gm.plan_digest(matcher._plan).hex()
        if protected is not None:
            meta = dict(meta, protected=protected)
            if st.needs_gen_counts or st.retain_history:
                data["retained_digest"] = wire.sha(encode(st.generated_tokens))
            if grammar is not None:
                # The manifest carries the retained journal. Its inner digest
                # is verified after reattaching those exact IDs at import.
                grammar.pop("history")
        _validate(self, data, retained_only=protected is not None,
                  freezing=protected is not None)
        _check_pages(self, st, data)
        model = self.save_state(st, None, cut_meta=meta) if snapshot is None else snapshot[1]
        data.update(model=model, rng_state=model["counter"], rng_seed=model["seed"])
        uint(data["rng_seed"])
        uint(data["rng_state"])
        # Detach mutable policy and identity containers from the live engine.
        data["identity"] = json.loads(encode(data["identity"]))
        if data["score"] is not None:
            data["score"] = json.loads(encode(data["score"]))
        # Standard moves seal once after adding model-independent attachments.
        return seal(data) if protected is None else data

    def freeze_slot(self, slot_ref, cut_meta):
        self._elastic_idle()
        st = self.slots.require(slot_ref)
        if st.frozen:
            raise ValueError("already frozen")
        self.retire()
        data = self._cut_payload(st, cut_meta)
        return self._freeze_payload(st, data)

    def _freeze_payload(self, st, data):
        receipt = {k: data[k] for k in (
            "P", "g", "C", "R", "pending", "score", "digest", "owner_epoch",
        )}
        receipt["agreement"] = _agreement(data)
        undo = self._elastic_undo
        if undo is not None:
            undo.callback(setattr, st, "owner_epoch", st.owner_epoch)
            undo.callback(_set_inactive, self.slots, st, "frozen", False)
            undo.callback(st.custom_state.pop, "cut_digest", None)
            undo.callback(st.custom_state.pop, "cut_pending", None)
        st.custom_state["cut_digest"] = data["digest"]
        st.owner_epoch = data["owner_epoch"]
        st.custom_state["cut_pending"] = data["pending"]
        _set_inactive(self.slots, st, "frozen", True)
        return receipt

    def export_slot_state(self, slot_ref, cut_meta):
        self._elastic_idle()
        st = self.slots.require(slot_ref)
        if not st.frozen or "cut_digest" not in st.custom_state:
            raise ValueError("unfrozen source")
        data = self._cut_payload(st, cut_meta)
        if st.custom_state["cut_digest"] != data["digest"]:
            raise ValueError("source changed after freeze")
        return data

    def import_slot_inactive(self, target_slot_ref, manifest, state_payload, *,
                             retained_only=False, program=None):
        if not self._applying_batch:
            self._elastic_idle()
        data = state_payload
        verify(data)
        _validate(self, data, retained_only=retained_only)
        ref = target_slot_ref
        uint(ref.slot, 32)
        uint(ref.generation, 32)
        if (
            ("D" if data["g"] else "P") not in self.elastic_cut_support()["import"]
            or data["rank"] != self.rank or manifest["digest"] != data["digest"]
            or not ref.generation or ref.slot >= self.slots.max_seqs or ref.slot in self.slots
            or ref.generation <= self.slots._generations[ref.slot]
            or len(self.slots) >= self._max_active_requests
            or not retained_only and uint(manifest["stream_id"]) <= self.last_stream
            or manifest["role"] not in self._allowed_roles
            or manifest["role"] == ("produce" if data["g"] else "consume")
            or manifest.keys() - {"digest", "stream_id", "role", "mappings"}
        ):
            raise ValueError("invalid target or manifest")
        spec = _local_spec(self, data["spec"])
        acquire = c.AcquireOp(
            ref, manifest["stream_id"], c.AttemptId(**data["attempt"]),
            p.ExecutionRole.from_json(manifest["role"]), data["flags"], spec,
        )
        temp = SlotTable(self.slots.max_seqs)
        old = temp.build(acquire, self, defer_matcher=True)
        if data["shared_owner"] != bool(old.constraint and self.slots._arena is not None):
            raise ValueError("incompatible grammar ownership")
        temp.install(old)
        _map_target(self, temp, old, manifest.get("mappings", ()), data)
        op = c.RestoreOp(
            ref, data["P"], data["C"], data["R"], data["g"],
            spec.max_new_tokens, data["rng_seed"], data["rng_state"],
            pending_token=data["pending"], history_tokens=data["history"],
            pending_logprob=(data["score"] or {}).get("chosen_logprob"),
        )
        agreement = digest([
            _agreement(data), manifest["stream_id"], manifest["role"],
            sorted((kind, page, access.write)
                   for (kind, page), (_, _, access) in old.mappings.items()),
        ])
        temp.restore(
            op, self, portable_state=data, retained_only=retained_only, program=program
        )
        self.slots.install(temp.require(ref))
        if not retained_only:
            self.last_stream = acquire.stream_id
        return dict(agreement=agreement, digest=data["digest"])

    def activate_slot(self, slot_ref, owner_epoch):
        if not self._applying_batch:
            self._elastic_idle()
        st = self.slots.require(slot_ref)
        if (not st.staged_inactive or uint(owner_epoch) <= st.owner_epoch
                or st.custom_state.get("reserved_epoch", owner_epoch) != owner_epoch):
            raise ValueError("not staged or stale ownership")
        if not st.generated and st.position == st.prompt_len:
            raise ValueError("first sample requires a remaining prompt row")

        def activate():
            st.owner_epoch = owner_epoch
            st.custom_state.pop("reserved_epoch", None)
            _set_inactive(self.slots, st, "staged_inactive", False)

        if self._elastic_undo is None:
            activate()
        else:
            self._elastic_publish = activate
        return dict(owner_epoch=owner_epoch)

    def thaw_slot(self, slot_ref, *, owner_epoch=None):
        if owner_epoch is None and not self._applying_batch:
            self._elastic_idle()
        st = self.slots.require(slot_ref)
        if "wire_state" in st.custom_state:
            if owner_epoch is None or uint(owner_epoch) != st.owner_epoch:
                raise ValueError("stale source epoch")
        elif owner_epoch is not None:
            raise ValueError("missing standard freeze")
        if not st.frozen:
            raise ValueError("not frozen")

        def thaw():
            if owner_epoch is not None:
                st.last_sampled_token = st.custom_state.pop("wire_pending")
            else:
                st.last_sampled_token = st.custom_state.pop("cut_pending")
            st.producer = 0
            _set_inactive(self.slots, st, "frozen", False)
            st.custom_state.pop("cut_digest", None)
            st.custom_state.pop("wire_state", None)

        if self._elastic_undo is None:
            thaw()
        else:
            self._elastic_publish = thaw
        return dict(thawed=True)

    def _check_batch(self, params):
        op, fields = _BATCH_OPS[params["op"]]
        items = params["items"]
        if not isinstance(items, list) or not 1 <= len(items) <= 128:
            raise ValueError("invalid continuation batch size")
        seen, identities, regions = set(), [], {}
        for item in items:
            if set(item) != fields | {"slot_ref"}:
                raise ValueError("invalid continuation batch item")
            ref = c.SlotRef(**item["slot_ref"])
            if (uint(ref.slot, 32) >= self.slots.max_seqs
                    or not uint(ref.generation, 32) or ref.slot in seen):
                raise ValueError("invalid or duplicate batch slot")
            seen.add(ref.slot)
            if op == "import_slot_inactive":
                _rank_item(item["manifests"], self)
                _rank_item(item["states"], self)
                continue
            st = self.slots.require(ref)
            identities.append([
                st.stream_id, st.owner_epoch, st.restore_epoch, st.frozen,
                st.staged_inactive, st.position, st.generated,
                asdict(st.custom_state["acquire"].attempt),
            ])
            if op != "freeze_slot":
                continue
            if st.frozen or st.finished or st.staged_inactive or st.draft_ticket:
                raise ValueError("unsettled batch source")
            _rank_item(item["grants"], self)
            meta = item["cut_meta"].get("grant")
            for grant, write in ([(g, True) for g in item["grants"]]
                                 + ([(meta, False)] if meta is not None else [])):
                _buffer(self, grant, write)
                mapping = self._aux_buffers[grant["buffer_id"]][1]
                start = grant["offset"]
                regions.setdefault(mapping.backing_identity, []).append(
                    (start, start + grant["byte_len"], write)
                )
        for ranges in regions.values():
            end = write_end = 0
            for start, stop, write in sorted(ranges):
                if start < (end if write else write_end):
                    raise ValueError("overlapping rank grants")
                end = max(end, stop)
                if write:
                    write_end = stop
        return identities

    def _apply_batch(self, params):
        op, _ = _BATCH_OPS[params["op"]]
        items = params["items"]
        results, publications, agreements = [], [], []
        self._elastic_idle()
        if op in ("freeze_slot", "import_slot_inactive"):
            self.retire()
        if op == "freeze_slot":
            cuts = [(self.slots.require(c.SlotRef(**item["slot_ref"])),
                     _read(self, item["cut_meta"])) for item in items]
            if any(st.frozen for st, _ in cuts):
                raise ValueError("already frozen")
            prepare = getattr(self, "prepare_cut_batch", None)
            snapshots = prepare(cuts) if prepare else iter([None] * len(cuts))
        self._applying_batch = True
        try:
            for i, item in enumerate(items):
                if op == "freeze_slot":
                    st, meta = cuts[i]
                    data = self._cut_payload(st, meta, snapshot=next(snapshots))
                    result = self._freeze_payload(st, data)
                    result.update(_write(self, data, item["grants"]))
                else:
                    result = self._elastic_apply(dict(item, op=op))
                if self._elastic_publish is not None:
                    publications.append(self._elastic_publish)
                    self._elastic_publish = None
                agreements.append(result.pop("agreement") if "agreement" in result
                                  else digest(result))
                results.append(result)
            if op == "import_slot_inactive":
                self.retire()
        finally:
            self._applying_batch = False

        def publish():
            for publish_one in publications:
                publish_one()

        self._elastic_publish = publish
        return dict(agreement=digest(agreements), items=results)

    def _elastic_apply(self, params):
        action = params["op"]
        if action in _BATCH_OPS:
            return self._apply_batch(params)
        if action == "standard":
            return wire.apply(self, params)
        if action == "support":
            return self.elastic_cut_support()
        if action in ("exclude_extent", "include_extent"):
            if not hasattr(self, "extent_control"):
                raise ValueError("extent transition unsupported")
            return self.extent_control(params)
        if action in ("profile", "prepare_profile", "reconfigure_profile"):
            if not hasattr(self, "profile_control"):
                raise ValueError("profile transition unsupported")
            return self.profile_control(action, params)
        ref = c.SlotRef(**params["slot_ref"])
        uint(ref.slot, 32)
        uint(ref.generation, 32)
        undo = self._elastic_undo
        if action == "import_slot_inactive":
            manifest = _read(self, _rank_item(params["manifests"], self))
            data = _read(self, _rank_item(params["states"], self))
            previous_stream = self.last_stream
            previous_gen = self.slots._generations[ref.slot]
            result = self.import_slot_inactive(ref, manifest, data)
            undo.callback(setattr, self, "last_stream", previous_stream)
            undo.callback(self.slots._generations.__setitem__, ref.slot, previous_gen)
            undo.callback(self.slots.release, ref.slot)
            return result
        st = self.slots.require(ref)
        if action == "activate_slot":
            if "reserved_epoch" in st.custom_state:
                raise ValueError("standard import requires standard activation")
            return self.activate_slot(ref, params["owner_epoch"])
        if action == "thaw_slot":
            return self.thaw_slot(ref)
        meta = _read(self, params["cut_meta"])
        if action == "freeze_slot":
            return self.freeze_slot(ref, meta)
        if action == "export_slot_state":
            data = self.export_slot_state(ref, meta)
            result = _write(self, data, params["grants"])
            return dict(result, agreement=_agreement(data))
        raise ValueError("unsupported continuation operation")

    def elastic_phase(self, phase, params):
        if phase in ("abort", "commit"):
            if phase == "commit" and self._elastic_undo is None:
                raise ValueError("no applied continuation")
            self._elastic_check = None
            undo, self._elastic_undo = self._elastic_undo, None
            publish, self._elastic_publish = self._elastic_publish, None
            try:
                if undo is not None and phase == "abort":
                    undo.close()
                if self._elastic_failed:
                    raise RuntimeError("continuation rollback failed")
                if publish is not None and phase == "commit":
                    publish()
            except BaseException:
                self._elastic_failed = True
                raise
            return
        if (
            self._elastic_failed or not self.plan
            or not isinstance(params, dict) or type(params.get("version")) is not int
            or params.get("version") != 1
        ):
            raise ValueError("continuation control not negotiated")
        standard = params["op"] == "standard"
        desc = wire.DESCRIPTORS[params["schema"]] if standard else EXTENSION
        if desc not in self.plan["extensions"]:
            raise ValueError("continuation control not negotiated")
        limit = transaction_limit(params)
        if phase == "check":
            if not standard:
                self._elastic_idle()
            if self._elastic_undo is not None:
                raise ValueError("unfinished continuation transaction")
            self._elastic_check = None
            op = params["op"]
            fields = {
                **dict.fromkeys(_BATCH_OPS, {"items"}),
                "support": set(),
                "freeze_slot": {"slot_ref", "cut_meta"},
                "export_slot_state": {"slot_ref", "cut_meta", "grants"},
                "import_slot_inactive": {"slot_ref", "manifests", "states"},
                "activate_slot": {"slot_ref", "owner_epoch"},
                "thaw_slot": {"slot_ref"},
                "profile": set(),
            }
            if op in fields and set(params) != fields[op] | {"op", "version"}:
                raise ValueError("invalid control parameters")
            if op == "export_slot_state":
                grants = params["grants"]
                _rank_item(grants, self)
                reserved = []
                meta = params["cut_meta"].get("grant")
                if meta is not None:
                    _buffer(self, meta, False)
                    mapping = self._aux_buffers[meta["buffer_id"]][1]
                    reserved.append((mapping.backing_identity, meta))
                for grant in grants:
                    _buffer(self, grant, True)
                    start = grant["offset"]
                    mapping = self._aux_buffers[grant["buffer_id"]][1]
                    for backing, other in reserved:
                        if (
                            mapping.backing_identity == backing
                            and other["offset"] < start + grant["byte_len"]
                            and start < other["offset"] + other["byte_len"]
                        ):
                            raise ValueError("overlapping rank grants")
                    reserved.append((mapping.backing_identity, grant))
            slot_identity = wire.check(self, params) if standard else None
            if op in _BATCH_OPS:
                slot_identity = self._check_batch(params)
            if op in ("activate_slot", "thaw_slot", "freeze_slot", "export_slot_state"):
                st = self.slots.require(c.SlotRef(**params["slot_ref"]))
                slot_identity = [
                    st.stream_id, st.owner_epoch, st.restore_epoch, st.frozen,
                    st.staged_inactive, st.position, st.generated,
                    asdict(st.custom_state["acquire"].attempt),
                ]
            if op == "activate_slot":
                epoch = uint(params["owner_epoch"])
                if not st.staged_inactive or epoch <= st.owner_epoch:
                    raise ValueError("activation fence rejected")
            self._elastic_check = digest(params, limit)
            return digest([
                self._elastic_check, slot_identity, self.plan["identity"], self.last_ticket,
                self.last_stream, self.plan["roles"], self.plan["execution"],
                getattr(self, "_profile_generation", 0),
                getattr(self, "_mapping_generation", 0),
                getattr(self, "_prepared_mapping", None),
                getattr(self, "_excluded_extents", {}),
            ])
        if (phase != "apply" or self._elastic_undo is not None
                or self._elastic_check != digest(params, limit)):
            raise ValueError("invalid transaction phase")
        self._elastic_check = None
        self._elastic_undo = ExitStack()
        result = self._elastic_apply(params)
        if standard:
            wire.check_result(result)
        else:
            encode(result, limit)
        return result

    def elastic_control(self, params):
        limit = transaction_limit(params)
        encode(params, limit)
        self.elastic_phase("check", params)
        try:
            result = self.elastic_phase("apply", params)
            if params["op"] != "standard":
                encode([result], limit)
        except BaseException:
            self.elastic_phase("abort", {})
            raise
        self.elastic_phase("commit", {})
        return [result]

    def ext_call(self, name, params, fds):
        if not fds and name.removeprefix("std.") in wire.OPERATIONS:
            return self.elastic_control(wire.standard_call(name, params))[0], []
        if (name != CONTROL or fds or not isinstance(params, dict)
                or params.get("op") == "standard"):
            import os

            for fd in fds:
                os.close(fd)
            raise ValueError("unknown control or unexpected descriptors")
        return self.elastic_control(params), []
