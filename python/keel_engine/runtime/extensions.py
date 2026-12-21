# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Session-local extension dispatch and generation policy validation."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass, field
from functools import lru_cache

from keel_engine.ipc import codec as c
from keel_engine.ipc import schema_constants as sc


def descriptor(name, scope, size=None, layout=None):
    ns, key = name.rsplit(".", 1)
    if ns == "std":
        desc = next(
            dict(d)
            for d in sc.STD_EXTENSIONS
            if d["name"] == key and d["scope"] == scope
        )
        return dict(
            schema_digest=desc.pop("digest"),
            control_mutating=False,
            control_fd_arity=[0, 0],
            **desc,
        )
    digest = hashlib.sha256(f"{name}:{scope}:{layout}".encode()).hexdigest()
    return dict(
        namespace=ns,
        name=key,
        schema_digest=digest,
        scope=scope,
        direction="engine_to_node" if scope == "result" else "node_to_engine",
        cardinality="singleton",
        required=(key, scope) != ("scores", "result"),
        max_bytes=size,
        control_mutating=False,
        control_fd_arity=[0, 0],
    )


CONTROL_GATE = descriptor("std.control_gate", "generation")
GENERATION = [
    descriptor("std." + name, "generation")
    for name in ("penalties", "min_p", "token_filter", "scores")
] + [CONTROL_GATE]
STEP = [
    descriptor("std.gen_state", "restore"),
    descriptor("std.write_receipt", "result"),
]
CONSTRAINT = descriptor("std.constraint", "generation")
CONSTRAINT_COMPILE = descriptor("std.constraint_compile", "aux")
CONSTRAINT_PREPARE = descriptor("std.constraint_prepare", "aux")
CONSTRAINT_FORMATS = {
    sc.CONSTRAINT_FORMAT_JSON_OBJECT: "json_object",
    sc.CONSTRAINT_FORMAT_JSON_SCHEMA: "json_schema",
    sc.CONSTRAINT_FORMAT_REGEX: "regex",
    sc.CONSTRAINT_FORMAT_GRAMMAR: "grammar",
    sc.CONSTRAINT_FORMAT_STRUCTURAL_TAG: "structural_tag",
}


@dataclass(frozen=True, slots=True)
class StepExtension:
    """Local promise that adjacent tickets can overlap under the slot rules."""

    descriptor: dict
    pipelined_safe: bool = False


_DIRECTIONS = ("node_to_engine", "engine_to_node")


def checked_descriptor(raw):
    desc = {"control_mutating": False, "control_fd_arity": [0, 0], **raw}
    ns = desc["namespace"]
    arity = desc["control_fd_arity"]
    if (
        not isinstance(ns, str)
        or not (ns == "std" or (ns.startswith("vendor.") and len(ns) > 7))
        or not isinstance(desc["name"], str)
        or not desc["name"]
        or not isinstance(desc["schema_digest"], str)
        or not re.fullmatch("[0-9a-fA-F]{64}", desc["schema_digest"])
        or desc["scope"]
        not in (
            "generation",
            "restore",
            "operation",
            "step",
            "member",
            "result",
            "aux",
            "control",
        )
        or desc["direction"] not in (*_DIRECTIONS, "bidirectional")
        or desc["cardinality"] not in ("singleton", "repeated")
        or type(desc["required"]) is not bool
        or type(desc["max_bytes"]) is not int
        or not 0 <= desc["max_bytes"] < 1 << 32
        or type(desc["control_mutating"]) is not bool
        or not isinstance(arity, list)
        or len(arity) != 2
        or any(type(n) is not int or not 0 <= n <= sc.CTRL_MAX_FDS for n in arity)
    ):
        raise ValueError("invalid extension descriptor")
    if ns == "std" and desc["name"] in (
        "control_gate",
        "constraint",
        "constraint_compile",
        "constraint_prepare",
    ):
        scope = "aux" if desc["name"].startswith("constraint_") else "generation"
        if desc != descriptor("std." + desc["name"], scope):
            raise ValueError("invalid standard descriptor")
    return desc


def candidate_key(desc):
    return tuple(
        desc[k] for k in ("namespace", "name", "schema_digest", "scope", "direction")
    )


class Registry:
    def __init__(
        self,
        descriptors=(),
        *,
        step_extensions=(),
        constraint_plugins=None,
        generation_decoders=None,
    ):
        decoders = generation_decoders or {}
        self.generation_decoders = {}
        self.constraint_plugins = constraint_plugins or {}
        self._pipelined_ids = set()
        self.table = []
        self.ids = {}
        self.output_ids = {}
        self.by_direction = {}
        for raw in descriptors:
            desc = checked_descriptor(raw)
            ns, name, scope = desc["namespace"], desc["name"], desc["scope"]
            idx = len(self.table) + 1
            if idx > 65535:
                raise ValueError("excessive extension bindings")
            direction = desc["direction"]
            for side in _DIRECTIONS if direction == "bidirectional" else (direction,):
                key = (ns, name, scope, side)
                if key in self.by_direction:
                    raise ValueError("ambiguous extension binding")
                self.by_direction[key] = idx
                if side == "node_to_engine":
                    self.ids[scope, f"{ns}.{name}"] = idx
                else:
                    self.output_ids[scope, f"{ns}.{name}"] = idx
            if scope == "generation" and (decoder := decoders.get(f"{ns}.{name}")):
                self.generation_decoders[f"{ns}.{name}"] = decoder
            if scope == "step" and any(
                ext.pipelined_safe is True and ext.descriptor == desc
                for ext in step_extensions
            ):
                self._pipelined_ids.add(idx)
            self.table.append(dict(schema_id=idx, descriptor=desc))

    def lookup(self, idx, scope, direction="node_to_engine"):
        if type(idx) is not int or not 0 < idx <= len(self.table):
            raise ValueError("unknown schema id")
        desc = self.table[idx - 1]["descriptor"]
        if desc["scope"] != scope or desc["direction"] not in (
            direction,
            "bidirectional",
        ):
            raise ValueError("wrong extension scope or direction")
        return desc["namespace"] + "." + desc["name"]

    def prefill_safe(self, data) -> bool:
        try:
            self.decode(data, "step", require_pipelined=True)
        except (LookupError, ValueError, struct.error):
            return False
        return True

    def decode(
        self, data, scope, direction="node_to_engine", *, require_pipelined=False
    ):
        result = {}
        for record in c.iter_ext_records(data) if data else ():
            idx = record.schema_id
            if require_pipelined and idx not in self._pipelined_ids:
                raise ValueError("extension has no prefill overlap guarantee")
            if idx > len(self.table) and not record.required:
                continue
            name = self.lookup(idx, scope, direction)
            desc = self.table[idx - 1]["descriptor"]
            if (
                record.required != desc["required"]
                or len(record.payload) > desc["max_bytes"]
            ):
                raise ValueError("invalid flags or extension size")
            if desc["cardinality"] == "repeated":
                result.setdefault(name, []).append(record.payload)
            elif name in result:
                raise ValueError("duplicate singleton")
            else:
                result[name] = record.payload
        return result


@dataclass(frozen=True, slots=True)
class SamplingParams:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int = 0
    eos_token: int | None = None
    stop_token_ids: tuple[int, ...] = ()
    draft_greedy: bool = False


@dataclass(frozen=True, slots=True)
class ControlGateSpec:
    initial_state: int
    token_ids: tuple[int, ...]
    state_ban_masks: tuple[int, ...]
    transitions: tuple[tuple[int, int, int], ...]
    bans: tuple[tuple[int, ...], ...] = field(init=False, compare=False, repr=False)
    preview_bans: frozenset[int] = field(init=False, compare=False, repr=False)
    _edges: tuple[dict[int, int], ...] = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        edges = tuple({} for _ in self.state_ban_masks)
        for src, idx, dst in self.transitions:
            edges[src][self.token_ids[idx]] = dst
        object.__setattr__(self, "_edges", edges)
        object.__setattr__(
            self,
            "bans",
            tuple(
                tuple(t for i, t in enumerate(self.token_ids) if mask & (1 << i))
                for mask in self.state_ban_masks
            ),
        )

        # Graph hints are reused across a whole speculative window. The
        # exact gate still controls the committed prefix and re-anchoring.
        object.__setattr__(self, "preview_bans", frozenset().union(*self.bans))

    def advance(self, state: int, token: int) -> int:
        return self._edges[state].get(token, state)


def _decode_control_gate(raw: bytes, vocab: int) -> ControlGateSpec:
    offset = c.STD_CONTROL_GATE_HDR.size
    if not offset <= len(raw) <= CONTROL_GATE["max_bytes"]:
        raise ValueError("truncated control gate")
    initial, states, count, edges, reserved = c.STD_CONTROL_GATE_HDR.unpack_from(raw)
    masks_at = offset + 4 * count
    edges_at = masks_at + ((states + 3) & ~3)
    if (
        reserved
        or not initial < states <= 16
        or not 1 <= count <= 8
        or edges > 64
        or len(raw) != edges_at + c.STD_CONTROL_GATE_EDGE.size * edges
        or any(raw[masks_at + states : edges_at])
    ):
        raise ValueError("invalid control gate layout")
    tokens = struct.unpack_from(f"<{count}I", raw, offset)
    masks = tuple(raw[masks_at : masks_at + states])
    if len(set(tokens)) != count or max(tokens) >= vocab:
        raise ValueError("invalid control gate tokens")
    if any(m >> count for m in masks):
        raise ValueError("invalid control gate ban mask")
    transitions = []
    seen = set()
    for src, idx, dst, pad in c.STD_CONTROL_GATE_EDGE.iter_unpack(raw[edges_at:]):
        if pad or max(src, dst) >= states or idx >= count or (src, idx) in seen:
            raise ValueError("invalid or ambiguous control gate edge")
        seen.add((src, idx))
        transitions.append((src, idx, dst))
    return ControlGateSpec(initial, tokens, masks, tuple(transitions))


def _decode_constraint(
    raw: bytes, vocab: int, supported: list[str], plugins=None
) -> dict:
    value = c.decode_std_constraint(raw)
    if any(t >= vocab for t in value.trigger_token_ids) or (
        value.bound_token_id is not None and value.bound_token_id >= vocab
    ):
        raise ValueError("invalid constraint trigger or bound token")

    def decode_payload(fmt, payload, custom=None):
        if fmt == sc.CONSTRAINT_FORMAT_CUSTOM:
            assert custom is not None
            format_id, limit, schema = custom
            capability = f"custom:{format_id}:{schema.hex()}:{limit}"
            decoder = (plugins or {}).get(capability)
            if capability not in supported or decoder is None:
                raise ValueError("invalid or unregistered custom constraint")
            return decoder(payload)
        kind = CONSTRAINT_FORMATS.get(fmt)
        if kind is None or kind not in supported:
            raise ValueError("unsupported constraint format")
        return dict(type=kind, payload=payload)

    return dict(
        **decode_payload(value.format, value.payload, value.custom),
        activation=value.activation,
        trigger_token_ids=value.trigger_token_ids,
        bound_token_id=value.bound_token_id,
        digest=value.digest,
        fallback=(
            decode_payload(value.fallback[0], value.fallback[1])
            if value.fallback
            else None
        ),
    )


@dataclass
class Policy:
    sampling: SamplingParams
    history_scope: int = 1
    min_p: float = 0.0
    logprobs: int | None = None
    banned_tokens: tuple[int, ...] = ()
    biases: dict[int, float] = field(default_factory=dict)
    constraint: dict | None = None
    control_gate: ControlGateSpec | None = None
    starts_in_reasoning: bool = False
    thinking_end_token_id: int | None = None
    thinking_budget: int | None = None


@lru_cache(maxsize=64)
def _static_filter(raw: bytes, vocab: int) -> tuple[int, ...]:
    """Share validated, immutable control IDs across acquisitions of one vocab."""
    (n,) = struct.unpack_from("<I", raw)
    ids = struct.unpack_from(f"<{n}I", raw, 8)
    if len(set(ids)) != n or any(i >= vocab for i in ids):
        raise ValueError("invalid filter IDs or biases")
    return ids


def policy(spec, registry, vocab, capabilities):
    c._validate_gen_spec(spec)
    if not spec.max_new_tokens or any(
        i >= vocab or i < 0 for i in spec.eos_token_ids + spec.stop_token_ids
    ):
        raise ValueError("invalid generation budget or terminal IDs")
    ext = registry.decode(spec.ext, "generation")
    rep, pres, freq, scope = 1.0, 0.0, 0.0, 1
    if "std.penalties" in ext:
        rep, pres, freq, scope = c.decode_std_penalties(ext["std.penalties"])
        if not capabilities["supports_penalties"] or (scope and (pres or freq)):
            raise ValueError("unsupported penalty history")
    sp = SamplingParams(
        spec.temperature,
        spec.top_p,
        spec.top_k,
        rep,
        pres,
        freq,
        spec.seed,
        next(iter(spec.eos_token_ids), None),
        tuple(spec.stop_token_ids),
    )
    result = Policy(sp, scope)
    if "std.min_p" in ext:
        if not capabilities["supports_min_p"]:
            raise ValueError("min_p disabled")
        result.min_p = c.decode_std_min_p(ext["std.min_p"])
    if "std.scores" in ext:
        k, sem, flags, res = struct.unpack("<HBBI", ext["std.scores"])
        if (
            sem != 1
            or flags & ~1
            or res
            or k > min(vocab, capabilities["max_top_logprobs"])
        ):
            raise ValueError("unsupported scores")
        result.logprobs = k
    if "std.token_filter" in ext:
        raw = ext["std.token_filter"]
        n, b = struct.unpack_from("<II", raw)
        pos = 8 + ((n + 1) // 2) * 8
        if (
            not capabilities["supports_token_filter"]
            or pos + 8 * b != len(raw)
            or any(raw[8 + n * 4 : pos])
            or n >= vocab
        ):
            raise ValueError("invalid filter")
        # Keep large one-off lists and mutable biases out of the cache.
        if b == 0 and n <= 4096:
            result.banned_tokens = _static_filter(bytes(raw), vocab)
        else:
            result.banned_tokens = struct.unpack_from(f"<{n}I", raw, 8)
            result.biases = dict(struct.iter_unpack("<If", raw[pos:]))
            ids = set(result.banned_tokens).union(result.biases)
            if (
                len(ids) != n + b
                or any(i >= vocab for i in ids)
                or not all(map(math.isfinite, result.biases.values()))
            ):
                raise ValueError("invalid filter IDs or biases")
    if registry.generation_decoders:
        for name, decode in registry.generation_decoders.items():
            if name in ext:
                decode(result, ext[name], vocab)
    if "std.constraint" in ext:
        result.constraint = _decode_constraint(
            ext["std.constraint"],
            vocab,
            capabilities["supports_constraints"],
            registry.constraint_plugins,
        )
    if "std.control_gate" in ext:
        if not capabilities["supports_control_gate"]:
            raise ValueError("control gate disabled")
        result.control_gate = _decode_control_gate(ext["std.control_gate"], vocab)
    return result
