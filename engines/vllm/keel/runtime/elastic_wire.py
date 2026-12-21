# SPDX-License-Identifier: Apache-2.0
"""Bounded JSON controls for keel_engine_protocol::elastic."""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import asdict

from vllm.keel.ipc import codec as c

from . import elastic_ranks as ranks
from .portable import MAX_STATE, decode_checkpoint, encode, uint, validate_history

CONTROL_LIMIT = 1 << 20
MANIFEST_LIMIT = 8 << 20
INLINE_LIMIT = 128 << 10
STATE_LIMIT = MAX_STATE
OPERATIONS = {
    "resume_manifest": ("import_slot_inactive",),
    "cut_receipt": ("export_slot_state",),
    "profile_activation": ("reconfigure_profile", "prepare_profile", "profile",
                           "exclude_extent", "include_extent"),
    "slot_freeze": ("freeze_slot",),
    "slot_activate": ("activate_slot",),
    "slot_thaw": ("thaw_slot", "abort_import"),
}
EXTENT_ACTIONS = {"kv_extent_unmap": "unmap_ext", "kv_extent_map": "map_ext"}
DESCRIPTORS = {
    name: dict(
        namespace="std", name=name,
        schema_digest=hashlib.sha256(
            f"std.{name}:elastic-json-v1".encode()
        ).hexdigest(),
        scope="control", direction="bidirectional", cardinality="singleton",
        required=True, max_bytes=CONTROL_LIMIT, control_mutating=name not in ("cut_receipt", "cut_receipt_fd"),
        control_fd_arity=[
            int(name in ("kv_extent_map", "resume_manifest_fd")),
            int(name == "cut_receipt_fd"),
        ],
    )
    for name in (*OPERATIONS, *EXTENT_ACTIONS, "cut_receipt_fd", "resume_manifest_fd")
}


def extent_request(name, params, fds):
    fields = "region_id region_gen rank mapping_gen"
    mapping = name == "kv_extent_map"
    if mapping:
        fields += " ext_alloc_len"
        if isinstance(params, dict) and "plane_index" in params:
            fields += " plane_index"
            uint(params["plane_index"], 32)
    body = _record(params, fields)
    if len(fds) != int(mapping) or any(fd < 0 for fd in fds):
        raise ValueError("invalid KV extent FD count")
    for key in ("region_id", "region_gen", "rank"):
        uint(body[key], 32)
    uint(body["mapping_gen"])
    if not body["region_gen"] or (mapping and not uint(body["ext_alloc_len"])):
        raise ValueError("invalid KV extent generation or size")
    return body


def apply_extent(engine, name, params, fds):
    """Apply a rank-local control while the caller owns the descriptors."""
    body = extent_request(name, params, fds)
    if body.pop("rank") != engine.rank:
        raise ValueError("incorrect extent rank")
    return engine.remap_kv_extent(
        **body, action=EXTENT_ACTIONS[name], ext_fd=fds[0] if fds else None
    )


def sha(raw):
    return list(hashlib.sha256(raw).digest())


def codec(engine):
    name = "vllm.keel." + engine.plan["identity"]["engine_name"]
    return dict(name=name, version=1, schema_digest=sha(f"{name}:state-v1".encode()),
                max_bytes=STATE_LIMIT)


def _bytes(values, limit):
    if not isinstance(values, list) or len(values) > limit:
        raise ValueError("invalid byte array")
    if not all(type(n) is int for n in values):
        raise ValueError("invalid byte array")
    try:
        return bytes(values)
    except OverflowError as exc:
        raise ValueError("invalid byte array") from exc


def _digest(values):
    if len(_bytes(values, 32)) != 32:
        raise ValueError("invalid digest")
    return values


def _record(value, fields):
    names = fields.split()
    if not isinstance(value, dict) or value.keys() != set(names):
        raise ValueError(f"expected fields {fields}")
    return {k: value[k] for k in names}


def _attempt(value):
    a = _record(
        value, "request_id dispatch_gen output_epoch replica_incarnation role_gen"
    )
    for k, v in a.items():
        uint(v, 128 if k == "request_id" else 32)
    return a


def _float(value):
    if type(value) not in (int, float) or not -3.403e38 <= value <= 3.403e38:
        raise ValueError("invalid float")
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as exc:
        raise ValueError("invalid f32") from exc


def _score(value, vocab):
    if value is None:
        return None
    score = _record(value, "chosen_logprob top_scores")
    score["chosen_logprob"] = _float(score["chosen_logprob"])
    if not isinstance(score["top_scores"], list):
        raise ValueError("invalid scores")
    pairs = []
    for pair in score["top_scores"]:
        if not isinstance(pair, list) or len(pair) != 2 or uint(pair[0], 32) >= vocab:
            raise ValueError("invalid top score")
        pairs.append([pair[0], _float(pair[1])])
    score["top_scores"] = pairs
    return score


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode()


def _serde(value):
    """serde_json hashes typed ScoreEntry floats as shortest f32 decimals."""
    if isinstance(value, float):
        import numpy as np

        f = np.float32(value)
        sci = np.format_float_scientific(f, trim="-", exp_digits=1)
        if -6 <= int(sci.split("e")[1]) <= 12:
            return np.format_float_positional(f, trim="0").encode()
        return sci.encode()
    if isinstance(value, dict):
        return b"{" + b",".join(_json(k) + b":" + _serde(v)
                                for k, v in value.items()) + b"}"
    if isinstance(value, list) and not all(type(v) is int for v in value):
        return b"[" + b",".join(_serde(v) for v in value) + b"]"
    return _json(value)


def _codec(value):
    d = _record(value, "name version schema_digest max_bytes")
    _digest(d["schema_digest"])
    if (not isinstance(d["name"], str) or not d["name"]
            or not uint(d["version"], 16)):
        raise ValueError("invalid state codec")
    uint(d["max_bytes"])
    return d


def _ordered_manifest(m):
    # ExtCall travels through serde_json::Value. Object iteration order is
    # independent of the declaration order used by CheckpointManifest::seal.
    m = _record(m, "version logical execution memory components output integrity")
    m["logical"] = _record(
        m["logical"], "job tier ingress deadline_ns billing service policy_digest"
    )
    e = m["execution"] = _record(
        m["execution"],
        "receipt model prompt_digest retained original_budget seed codec",
    )
    e["codec"] = _codec(e["codec"])
    _digest(e["prompt_digest"])
    e["model"] = _ordered_identity(e["model"])
    r = e["receipt"] = _record(
        e["receipt"],
        "attempt owner_epoch cut rng_algo rng_state lookback_includes_pending",
    )
    r["attempt"] = _attempt(r["attempt"])
    cut = r["cut"] = _record(
        r["cut"], "prompt_len generated_count kv_cursor protected_end pending_sample "
        "phase state_digest"
    )
    if cut["pending_sample"] is not None:
        sample = cut["pending_sample"] = _record(cut["pending_sample"], "token score")
        uint(sample["token"], 32)
        sample["score"] = _score(sample["score"], e["model"]["vocab_size"])
    m["memory"] = _record(
        m["memory"], "page_tokens kinds pages_per_kind tail_tokens ranks"
    )
    m["output"] = _record(
        m["output"], "epoch retained committed frame_seq retries_left sealed "
        "requires_attach checkpoint"
    )
    m["integrity"] = _record(
        m["integrity"],
        "id namespace readers expires_ns section_bytes state_bytes total_bytes",
    )
    if not isinstance(m["components"], list) or len(m["components"]) > 64:
        raise ValueError("invalid components")
    names = set()
    components = []
    for item in m["components"]:
        component = _record(item, "codec rebuild digest bytes")
        desc = component["codec"] = _codec(item["codec"])
        raw = _bytes(item["bytes"], desc["max_bytes"])
        if (type(item["rebuild"]) is not bool or item["rebuild"] and raw
                or desc["name"] in names or _digest(item["digest"]) != sha(raw)):
            raise ValueError("invalid component")
        names.add(desc["name"])
        components.append(component)
    m["components"] = components
    return m


def validate_manifest(engine, manifest, raw):
    length = raw["length"] if isinstance(raw, ranks.State) else len(raw)
    fingerprint = raw["digest"] if isinstance(raw, ranks.State) else sha(raw)
    if len(_json(manifest)) > MANIFEST_LIMIT or not 0 < length <= STATE_LIMIT:
        raise ValueError("checkpoint exceeds limit")
    m = _ordered_manifest(manifest)
    logical, e, mem, out, header = (m[k] for k in (
        "logical", "execution", "memory", "output", "integrity"
    ))
    r = e["receipt"]
    cut = r["cut"]
    prompt = uint(cut["prompt_len"])
    g = uint(cut["generated_count"], 32)
    cursor = uint(cut["kv_cursor"])
    protected = uint(cut["protected_end"])
    page = engine.page_tokens
    retained = e["retained"]
    validate_history(retained, engine._vocab_size)
    sample = cut["pending_sample"]
    _digest(logical["policy_digest"])
    _digest(header["namespace"])
    _digest(header["id"])
    for key in ("ingress", "billing", "service"):
        uint(logical[key])
    if logical["deadline_ns"] is not None:
        uint(logical["deadline_ns"])
    tier = logical["tier"]
    uint(e["seed"])
    uint(r["owner_epoch"])
    uint(r["rng_state"])
    uint(out["retries_left"], 32)
    uint(out["frame_seq"])
    _bytes(out["checkpoint"], MANIFEST_LIMIT)
    if not isinstance(mem["kinds"], list):
        raise ValueError("invalid memory kinds")
    kinds = [uint(k, 16) for k in mem["kinds"]]
    pages = (max(cursor, protected) + page - 1) // page
    if (
        uint(m["version"], 16) != 1 or e["codec"] != codec(engine)
        or _json(e["model"]) != _json(_ordered_identity(engine.plan["identity"]))
        or uint(logical["job"]) != r["attempt"]["request_id"]
        or type(tier) is not int or not -(1 << 31) <= tier < 1 << 31
        or r["rng_algo"] != engine.plan["generation"]["rng_algo"]
        or r["lookback_includes_pending"] is not False
        or not prompt or protected > prompt or protected % page
        or len(retained) != g or g > MANIFEST_LIMIT // 4
        or g >= uint(e["original_budget"], 32)
        or prompt + e["original_budget"] >= 1 << 64
        or cut["phase"] != ("generation" if g else "prompt")
        or (cursor != prompt + g - 1 if g else cursor >= prompt)
        or (not sample or retained[-1] != sample["token"] if g else sample is not None)
        or _digest(cut["state_digest"]) != fingerprint
        or uint(mem["ranks"], 32) != engine.tp_size
        or uint(mem["page_tokens"], 32) != page
        or uint(mem["tail_tokens"], 32) != cursor % page
        or uint(mem["pages_per_kind"], 32) != pages
        or len(kinds) > 64 or len(kinds) != len(engine.page_kinds)
        or set(kinds) != engine.page_kinds
        or out["sealed"] is not True or type(out["requires_attach"]) is not bool
        or uint(out["epoch"], 32) != r["attempt"]["output_epoch"]
        or uint(out["retained"], 32) != g or uint(out["committed"], 32) > g
        or not out["requires_attach"] and (out["committed"] != g or out["checkpoint"])
        or header["readers"] != [] or header["expires_ns"] is not None
    ):
        raise ValueError("invalid checkpoint semantics")
    parts = [_serde(section) for section in (logical, e, mem, m["components"], out)]
    sizes = list(map(len, parts))
    zero = dict(header, id=[0] * 32, section_bytes=sizes, state_bytes=length,
                total_bytes=sum(sizes) + length)
    payload = b"[1," + b",".join([*parts, _json(zero)]) + b"]"
    if (len(payload) > MANIFEST_LIMIT - 512
            or _json(header) != _json(dict(zero, id=sha(payload)))):
        raise ValueError("manifest digest or length")
    return m


def _ordered_identity(identity):
    return _record(
        identity, "engine_name build_id model_id model_revision weights_fingerprint "
        "tokenizer_id control_tokens_digest vocab_size numerical_config "
        + ("active_adapter " if "active_adapter" in identity else "")
        + "world_size tp_size pp_size synthetic prefix_fingerprint handoff_fingerprint"
    )


def check_result(result):
    if isinstance(result, bytes):
        if not 0 < len(result) <= STATE_LIMIT:
            raise ValueError("oversized binary rank reply")
        return
    if isinstance(result.get("exported", {}).get("state"), bytes):
        if not 0 < len(result["exported"]["state"]) <= STATE_LIMIT:
            raise ValueError("oversized checkpoint")
        return
    encode(result, CONTROL_LIMIT)


def standard_call(name, params):
    name = name.removeprefix("std.")
    if not isinstance(params, dict) or len(params) != 1:
        raise ValueError("expected one externally tagged control")
    action, body = next(iter(params.items()))
    if action not in OPERATIONS[name] or not isinstance(body, dict):
        raise ValueError("operation does not match descriptor")
    limit = CONTROL_LIMIT
    if action == "import_slot_inactive":
        state = body.get("state")
        if isinstance(state, bytes):
            body = ranks.for_import(body, state)
            limit = ranks.METADATA
        elif not isinstance(state, list) or len(state) > INLINE_LIMIT:
            raise ValueError("invalid inline state")
    if len(_json({action: body})) > limit:
        raise ValueError("oversized control")
    return dict(version=1, op="standard", schema=name, action=action, body=body)


def check(engine, params):
    if params["schema"] == "profile_activation":
        engine._elastic_idle()
        return None
    identity = engine.plan["identity"]
    if (
        identity["world_size"] != engine.tp_size
        or identity["tp_size"] != engine.tp_size
        or identity["pp_size"] != 1
        or not engine.plan["generation"]["exact_resume"]
    ):
        raise ValueError("UnsupportedCut: exact same-topology continuation required")
    body, action = params["body"], params["action"]
    if action in ("freeze_slot", "import_slot_inactive"):
        followup = "cut_receipt" if action == "freeze_slot" else "slot_activate"
        if any(DESCRIPTORS[k] not in engine.plan["extensions"]
               for k in (followup, "slot_thaw")):
            raise ValueError("UnsupportedCut: incomplete continuation bindings")
    fields = {
        "freeze_slot": "slot attempt owner_epoch prompt_len generated_count kv_cursor "
                       "protected_end pending scores",
        "export_slot_state": "slot",
        "import_slot_inactive": "slot owner_epoch spec maps manifest state",
    }
    if "media" in body and action in ("freeze_slot", "import_slot_inactive"):
        fields[action] += " media"
    _record(body, fields.get(action, "slot owner_epoch"))
    ref = c.SlotRef(**_record(body["slot"], "slot generation"))
    if uint(ref.slot, 32) >= engine.slots.max_seqs or not uint(ref.generation, 32):
        raise ValueError("invalid slot")
    if action != "export_slot_state":
        uint(body["owner_epoch"])
    if action in ("freeze_slot", "thaw_slot"):
        engine.check_cut_ready(ref)
    elif action != "export_slot_state":
        engine._elastic_idle()
    if action == "import_slot_inactive":
        if (hasattr(engine, "_prepared_mapping")
                and engine._prepared_mapping != engine._mapping_generation):
            raise ValueError("stale prepared mapping")
        return None
    st = engine.slots.require(ref)
    if action == "freeze_slot":
        if body["pending"] is not None:
            uint(body["pending"], 32)
        if bool(st.generated) != (body["pending"] is not None):
            raise ValueError("pending sample mismatch")
        if (
            _attempt(body["attempt"]) != asdict(st.custom_state["acquire"].attempt)
            or uint(body["prompt_len"]) != st.prompt_len
            or uint(body["generated_count"], 32) != st.generated
            or uint(body["kv_cursor"]) != st.position
            or not st.protected_r <= uint(body["protected_end"]) <= st.prompt_len
            or body["protected_end"] % engine.page_tokens
            or body["scores"] is not (st.logprobs is not None)
            or st.frozen
            or (
                (st.owner_epoch != 0 or st.custom_state.get("wire_owner"))
                and body["owner_epoch"] != st.owner_epoch
            )
        ):
            raise ValueError("freeze journal mismatch")
        if not st.generated and st.position == st.prompt_len:
            raise ValueError("UnsupportedCut: AlreadyComplete")
        if st.generated > MANIFEST_LIMIT // 4 or body["attempt"]["request_id"] >= 1 << 64:
            raise ValueError("UnsupportedCut: checkpoint bounds")
        if st.draft_ticket or st.finished or st.staged_inactive:
            raise ValueError("UnsupportedCut: unsettled or terminal slot")
    return [st.stream_id, st.owner_epoch, st.restore_epoch, st.frozen,
            st.staged_inactive, st.position, st.generated]


def _receipt(data, raw):
    sample = None
    if data["g"]:
        sample = dict(token=data["pending"], score=data["score"])
    cut = dict(
        prompt_len=data["P"], generated_count=data["g"], kv_cursor=data["C"],
        protected_end=data["R"], pending_sample=sample,
        phase="generation" if sample else "prompt", state_digest=sha(raw),
    )
    return dict(attempt=_attempt(data["attempt"]), owner_epoch=data["owner_epoch"], cut=cut,
                rng_algo=data["rng_algo"], rng_state=data["rng_state"],
                lookback_includes_pending=False)


def _freeze(engine, st, body):
    from .elastic import _set_inactive
    from .portable import seal

    if (st.constraint and st.grammar_matcher is None
            and (engine.slots._arena is None or engine.rank == 0)):
        raise ValueError("UnsupportedCut: missing local constraint cursor")
    if st.needs_prompt_tracking and st.position and not st.prompt_token_ids:
        raise ValueError("UnsupportedCut: missing prompt penalty state")
    score = None
    if st.generated and body["scores"]:
        entry = engine.score_at_cut(st)
        if entry is None:
            raise ValueError("UnsupportedCut: unavailable pending score")
        score = asdict(entry)
    meta = dict(history=[], score=score, owner_epoch=body["owner_epoch"])
    data = engine._cut_payload(st, meta, protected=body["protected_end"])
    if data["pending"] != body["pending"]:
        raise ValueError("pending input mismatch")
    if data["grammar"] is not None:
        from .grammar_codec import export_program

        program = export_program(st.grammar_matcher)
        data["program_digest"] = program["digest"]
        if not engine.rank:
            data["program"] = program
    if body.get("media"):
        from .elastic_media import export_media

        data["media"] = export_media(engine, body["media"])
        if engine.rank:
            # Each rank attests to the same bytes. Only rank zero carries
            # the embedding payload across the node boundary.
            for row in data["media"]:
                row.pop("data", None)
    data = seal(data)
    raw = encode(data)
    undo = engine._elastic_undo
    undo.callback(setattr, st, "owner_epoch", st.owner_epoch)
    undo.callback(_set_inactive, engine.slots, st, "frozen", False)
    undo.callback(st.custom_state.pop, "wire_state", None)
    undo.callback(st.custom_state.pop, "wire_pending", None)
    if "wire_owner" not in st.custom_state:
        undo.callback(st.custom_state.pop, "wire_owner", None)
    st.custom_state["wire_owner"] = True
    st.custom_state["wire_pending"] = data["pending"]
    st.custom_state["wire_state"] = raw
    st.owner_epoch = body["owner_epoch"]
    _set_inactive(engine.slots, st, "frozen", True)
    if engine.tp_size > 1:
        from .elastic import _agreement

        return ranks.frame(dict(
            slot=body["slot"], rank=engine.rank, agreement=_agreement(data),
            receipt=_receipt(data, b""), codec=codec(engine),
        ), raw)
    return dict(frozen=dict(slot=body["slot"], receipt=_receipt(data, raw),
                            codec=codec(engine)))


def _import(engine, ref, body):
    from .elastic import _spec
    from .portable import seal, verify

    state = body["state"]
    if isinstance(state, ranks.State):
        raw = state.raw
        m = validate_manifest(engine, body["manifest"], state)
    else:
        raw = _bytes(state, INLINE_LIMIT)
        m = validate_manifest(engine, body["manifest"], raw)
    e = m["execution"]
    try:
        data = decode_checkpoint(raw)
    except RecursionError as exc:
        raise ValueError("invalid checkpoint nesting") from exc
    verify(data)
    if not isinstance(body["spec"], dict):
        raise ValueError("invalid GenerationSpec")
    args = body["spec"].copy()
    args["ext"] = _bytes(args.get("ext", []), CONTROL_LIMIT)
    for field in ("temperature", "top_p"):
        args[field] = _float(args[field])
    spec = c.GenerationSpec(**args)
    expected = data["spec"].copy()
    for field in ("temperature", "top_p"):
        expected[field] = _float(expected[field])
    receipt = _receipt(data, raw if engine.tp_size == 1 else b"")
    if engine.tp_size > 1:
        if (not isinstance(state, ranks.State)
                or len(state.get("ranks", [])) != engine.tp_size):
            raise ValueError("missing TP rank commitment")
        receipt["cut"]["state_digest"] = state["digest"]
    if (
        receipt != e["receipt"] or data["history"] != []
        or body["owner_epoch"] <= data["owner_epoch"]
        or spec.seed != e["seed"] or spec.max_new_tokens != e["original_budget"]
        or encode(_spec(engine, spec)) != encode(expected)
    ):
        raise ValueError("checkpoint does not match generation or owner")
    data.pop("digest")
    if "media" in data or body.get("media"):
        from .elastic_media import import_media

        media = data.pop("media", [])
        if engine.rank:
            owner = state.shared
            if len(owner) != len(media):
                raise ValueError("missing owner embeddings")
            for row, content in zip(media, owner, strict=True):
                if "data" in row:
                    raise ValueError("duplicate embedding payload")
                row["data"] = content
        import_media(engine, media, body.get("media", []))
    program = data.pop("program", None)
    if engine.rank:
        if program is not None:
            raise ValueError("duplicate TP grammar program")
        program = state.program
    program_digest = data.pop("program_digest", None)
    data["history"] = e["retained"]
    if data["grammar"] is not None:
        if not isinstance(program, dict) or program.get("digest") != program_digest:
            raise ValueError("missing or mismatched compiled grammar")
        if "history" in data["grammar"]:
            raise ValueError("duplicate grammar journal")
        data["grammar"]["history"] = e["retained"]
    elif program is not None or program_digest is not None:
        raise ValueError("unexpected compiled grammar")
    data = seal(data)
    maps = []
    if not isinstance(body["maps"], list) or len(body["maps"]) > 64:
        raise ValueError("invalid local maps")
    for item in body["maps"]:
        _record(item, "kind region pages")
        region = uint(item["region"], 32)
        pool = engine._attached_pools[region]
        maps.append(dict(kind=item["kind"], region_id=region,
                         region_gen=pool.spec.region_gen, first_page=0,
                         write=True, pages=item["pages"]))
    if [x["kind"] for x in maps] != m["memory"]["kinds"]:
        raise ValueError("invalid destination kinds")
    # No StreamId is allocated by the journal for a control-plane import.
    role = "generate" if "generate" in engine._allowed_roles else (
        "consume" if data["g"] else "produce"
    )
    manifest = dict(digest=data["digest"], role=role, stream_id=0, mappings=maps)
    old = engine.slots._generations[ref.slot]
    restored = engine.import_slot_inactive(
        ref, manifest, data, retained_only=True, program=program
    )
    undo = engine._elastic_undo
    undo.callback(engine.slots._generations.__setitem__, ref.slot, old)
    undo.callback(engine.slots.release, ref.slot)
    st = engine.slots.require(ref)
    st.custom_state["reserved_epoch"] = body["owner_epoch"]
    for record in m["components"]:
        if record["codec"]["name"] != "std.constraint_cursor":
            continue
        expected_digest = sha(b"u8:host_cursor=1,in_self_loop=2")
        if (
            record["codec"]["version"] != 1 or record["codec"]["max_bytes"] != 1
            or record["codec"]["schema_digest"] != expected_digest
            or record["rebuild"] or len(record["bytes"]) != 1
        ):
            raise ValueError("invalid constraint cursor metadata")
        flags = record["bytes"][0]
        if flags not in (0, 1, 3) or st.constraint is None:
            raise ValueError("invalid constraint flags")
        matcher = st.grammar_matcher
        # An explicit fallback can be a finite Plan with owner-only masks.
        # Only the owner has a matcher in this mode and verifies its flags.
        if (matcher is None and engine.rank and data["shared_owner"]
                and "plan_digest" not in data):
            continue
        if (matcher is None or bool(flags & 1) != matcher.is_host_cursor
                or flags & 2 and not matcher.is_in_self_loop()):
            raise ValueError("incompatible constraint cursor")
    return restored["agreement"]


def required_aux_ids(body):
    ids = body.get("required_aux_ids", [])
    if not isinstance(ids, list) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError("invalid required_aux_ids")
    return ids


def _profile(engine, action, body):
    if "op" in body or "version" in body:
        raise ValueError("unexpected profile fields")
    args = dict(body, version=1, op=action)
    if action in ("exclude_extent", "include_extent"):
        if not hasattr(engine, "extent_control"):
            raise ValueError("no extent provider")
        return engine.extent_control(args)
    if action == "profile":
        if body:
            raise ValueError("unexpected profile query fields")
    else:
        if body.keys() - {
            "role", "profile_generation", "mapping_generation", "max_rows",
            "max_members", "require_graph", "required_aux_ids",
        } or type(body.get("require_graph")) is not bool or "required_aux_ids" not in body:
            raise ValueError("invalid profile activation fields")
        required_aux_ids(body)
        # ResidentProfile generations are nonzero, including the initial Plan.
        args["profile_generation"] = uint(body["profile_generation"]) - 1
    result = engine.profile_control(action, args)
    resident = result["resident_profile"]
    roles = resident["roles"]
    if not roles or (action != "profile" and roles != [body["role"]]):
        raise ValueError("unexpected resident role")
    ex, lim = engine.plan["execution"], engine.plan["limits"]
    modes = resident["modes"]
    rows, members = resident["max_rows"], resident["max_members"]
    shapes = [s for s in ex.get("shapes", ()) if s["mode"] in modes
              and s["member_count"] <= members and s["token_rows"] <= rows
              and s["context_class"] <= lim["max_context_tokens"]]
    limits = dict(rows=rows, members=members, context=lim["max_context_tokens"],
                  tickets=min(ex["max_tickets"], lim["max_unretired_tickets"]),
                  auxiliary=lim["max_aux_tasks"], modes=modes, shapes=shapes,
                  batch_policy="bounded")
    profile = dict(
        version=1,
        replica=sha(encode([engine._elastic_session, engine.plan["identity"]])),
        profile="+".join(roles),
        profile_generation=uint(resident["profile_generation"] + 1),
        mapping_generation=resident["mapping_generation"],
        limits=limits, ready=resident["ready_capabilities"],
    )
    required = required_aux_ids(body)
    if required and (
        not limits["auxiliary"] or not set(required).issubset(profile["ready"])
    ):
        raise ValueError("required auxiliary component not resident")
    if not profile["mapping_generation"] or not profile["ready"]:
        raise ValueError("unprepared profile")
    return dict(profile, receipt=sha(encode([profile, resident])))


def apply(engine, params):
    action, body = params["action"], params["body"]
    if params["schema"] == "profile_activation":
        return _profile(engine, action, body)
    ref = c.SlotRef(**body["slot"])
    if action == "import_slot_inactive":
        agreement = _import(engine, ref, body)
        if engine.tp_size > 1:
            return dict(
                applied=dict(slot=body["slot"], owner_epoch=body["owner_epoch"]),
                agreement=agreement,
            )
    else:
        st = engine.slots.require(ref)
        if action == "freeze_slot":
            return _freeze(engine, st, body)
        if action == "export_slot_state":
            if not st.frozen or "wire_state" not in st.custom_state:
                raise ValueError("missing frozen receipt")
            raw = st.custom_state["wire_state"]
            if engine.tp_size > 1:
                return ranks.frame(dict(slot=body["slot"], rank=engine.rank), raw)
            state = list(raw) if len(raw) <= INLINE_LIMIT else raw
            return dict(exported=dict(slot=body["slot"], state=state))
        epoch = body["owner_epoch"]
        if action == "thaw_slot":
            engine.thaw_slot(ref, owner_epoch=epoch)
        elif not st.staged_inactive or st.custom_state.get("reserved_epoch") != epoch:
            raise ValueError("stale target epoch")
        elif action == "activate_slot":
            engine.activate_slot(ref, epoch)
        elif action == "abort_import":
            def release():
                st.custom_state.pop("reserved_epoch")
                engine._op(c.ReleaseOp(ref), 0, [])
                engine.flush_ops()
                engine.retire()

            engine._elastic_publish = release
        else:
            raise ValueError("invalid slot transition")
    return dict(applied=dict(slot=body["slot"], owner_epoch=body["owner_epoch"]))
