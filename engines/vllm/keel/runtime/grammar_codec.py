# SPDX-License-Identifier: Apache-2.0
"""Portable immutable grammar programs. Cursor state belongs to each session."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import portable
from .constraint_plan import BITMAP_EFFECT_FLAG, BitmapPlanExt, Plan

_PLAN_BYTES = 80 << 20
_XGRAMMAR_BYTES = 64 << 20
_TABLES = (
    "masks",
    "mask_ids",
    "offsets",
    "tokens",
    "targets",
    "defaults",
    "effects",
    "contexts",
)
_BITMAP = {
    "guards_m0": "<u8",
    "guards_m1": "<u8",
    "guards_a0": "<u8",
    "effects_clr": "<u8",
    "effects_set": "<u8",
    "edge_guards": "<i4",
    "g_offsets": "<i4",
    "g_words": "<i4",
    "g_bits": "<u4",
    "g_guards": "<i4",
}
_host_codecs = {}


def register_host(vocab_type, program_type, encode, decode):
    """Select a local decoder by vocabulary type, never by a remote class name."""
    _host_codecs[vocab_type] = (program_type, encode, decode)


def _host(vocab):
    for cls in type(vocab).__mro__:
        if cls in _host_codecs:
            return _host_codecs[cls]
    raise ValueError("no portable host grammar codec")


@lru_cache(maxsize=1)
def _abi():
    h = hashlib.sha256()
    for name in (
        "grammar_codec.py",
        "constraint_plan.py",
        "schema_plan.py",
        "json_plan.py",
        "schema_response.py",
        "schema_nodes.py",
    ):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def _identity(vocab, spec, kind, fallback):
    from .grammar import GrammarManager, _compiler_type_digest, _fingerprint, _XCompiled

    if kind == "plan":
        cls = Plan
    elif kind == "xgrammar":
        cls = _XCompiled
    elif kind == "host":
        cls = _host(vocab)[0]
    else:
        raise ValueError("unsupported portable grammar")
    if type(fallback) is not bool or (fallback and not spec.get("fallback")):
        raise ValueError("invalid grammar fallback")
    return dict(
        codec=_abi(),
        implementation=_compiler_type_digest(cls),
        vocabulary_build=_compiler_type_digest(type(vocab)),
        vocab=_fingerprint(vocab),
        vocabulary_type=f"{type(vocab).__module__}.{type(vocab).__qualname__}",
        marker=vocab.marker_id,
        adapter=getattr(vocab.grammar_backend, "plan_identity", None),
        xgrammar=importlib.metadata.version("xgrammar") if cls is _XCompiled else None,
        key=portable.digest(GrammarManager._compile_key(spec)),
        kind=kind,
        fallback=fallback,
    )


def _bytes(text, limit):
    if isinstance(text, bytes) and len(text) <= limit:
        return text
    if not isinstance(text, str) or len(text) > 4 * ((limit + 2) // 3):
        raise ValueError("invalid compiled grammar extent")
    raw = base64.b64decode(text, validate=True)
    if len(raw) > limit:
        raise ValueError("compiled grammar exceeds budget")
    return raw


def _encode_plan(plan, binary):
    left = _PLAN_BYTES

    def table(data, dtype):
        nonlocal left
        if data is None:
            return None
        left -= data.nbytes
        if left < 0:
            raise ValueError("compiled plan exceeds budget")
        data = data.astype(dtype, copy=False)
        if binary:
            return memoryview(data).cast("B")
        return base64.b64encode(data).decode("ascii")

    result = {name: table(getattr(plan, name), "<i4") for name in _TABLES}
    result["initial"] = int(plan.initial)
    result["bitmap"] = None
    if plan.bitmap is not None:
        result["bitmap"] = {
            name: table(getattr(plan.bitmap, name), dtype)
            for name, dtype in _BITMAP.items()
        }
    return result


def _range(a, lo, hi):
    if a.size and (int(a.min()) < lo or int(a.max()) >= hi):
        raise ValueError("compiled plan index out of bounds")


def _decode_plan(vocab, record):
    left = _PLAN_BYTES

    def table(text, dtype):
        nonlocal left
        raw = _bytes(text, left)
        left -= len(raw)
        return np.frombuffer(raw, dtype).astype(
            np.dtype(dtype).newbyteorder("="), copy=False
        )

    if not isinstance(record, dict) or record.keys() != {*_TABLES, "bitmap", "initial"}:
        raise ValueError("invalid compiled plan fields")
    arrays = {
        k: table(record[k], "<i4")
        for k in _TABLES
        if record[k] is not None or k not in ("contexts", "effects")
    }
    words = (vocab.vocab_size + 31) // 32
    arrays["masks"] = arrays["masks"].reshape(-1, words)
    states = len(arrays["mask_ids"])
    if not states or states > 1 << 20:
        raise ValueError("invalid compiled plan size")
    _range(arrays["tokens"], 0, vocab.vocab_size)
    _range(arrays["targets"], -1, states)
    _range(arrays["defaults"], -1, states)
    if "contexts" in arrays:
        ctx = arrays["contexts"]
        if (
            len(ctx) != states
            or np.any(ctx < 0)
            or np.any(ctx + np.arange(states) >= states)
        ):
            raise ValueError("invalid stack context")
    # Plan construction derives one loop mask per default row. Bound the
    # expanded work independently of the number of shared masks on the wire.
    if np.count_nonzero(arrays["defaults"] >= 0) * words * 4 > _PLAN_BYTES:
        raise ValueError("compiled loop expansion exceeds budget")
    bitmap = None
    bm = record["bitmap"]
    if bm is not None:
        if not isinstance(bm, dict) or bm.keys() != _BITMAP.keys():
            raise ValueError("invalid bitmap fields")
        bitmap = BitmapPlanExt(**{k: table(bm[k], dt) for k, dt in _BITMAP.items()})
        _range(bitmap.edge_guards, -1, len(bitmap.guards_m0))
        _range(bitmap.g_guards, 0, len(bitmap.guards_m0))
        _range(bitmap.g_words, 0, words)
    if "effects" in arrays:
        effects = arrays["effects"].view(np.uint32)
        edits = effects[(effects & BITMAP_EFFECT_FLAG) != 0]
        if edits.size:
            if bitmap is None:
                raise ValueError("missing bitmap effects")
            _range(((edits >> 16) << 15) | (edits & 0x7FFF), 0, len(bitmap.effects_set))
    plan = Plan(**arrays, initial=portable.uint(record["initial"], 32), bitmap=bitmap)
    # The native preview binary-searches each row. A token may repeat only
    # across distinct rows, never inside one row.
    if len(plan.tokens) > 1:
        unordered = plan.tokens[1:] <= plan.tokens[:-1]
        boundaries = plan.offsets[1:-1]
        internal = boundaries[(boundaries > 0) & (boundaries < len(plan.tokens))]
        unordered[internal - 1] = False
        if unordered.any():
            raise ValueError("unsorted compiled grammar transitions")
    return plan


def export_program(session):
    """Detach immutable tables from one live session without its token journal."""
    return portable.seal(
        _record(
            session._vocab,
            session._constraint,
            session._compiled,
            session._used_fallback,
            binary=False,
        )
    )


def export_compiled(vocab, spec, program, fallback):
    """Pool frames carry binary tables and a SHA-256 in the external locator."""
    import msgspec

    body = _record(vocab, spec, program, fallback, binary=True)
    raw = msgspec.msgpack.encode(dict(version=1, **body))
    if len(raw) > portable.MAX_STATE:
        raise ValueError("oversized compiled program")
    return raw


def _record(vocab, spec, program, fallback, *, binary):
    """Encode the immutable result without allocating a matcher or a slot."""
    from .grammar import _XCompiled

    if type(program) is Plan:
        kind, payload = "plan", _encode_plan(program, binary)
    elif type(program) is _XCompiled:
        raw = program.grammar.serialize_json().encode()
        if len(raw) > _XGRAMMAR_BYTES:
            raise ValueError("compiled XGrammar exceeds budget")
        kind, payload = (
            "xgrammar",
            raw if binary else base64.b64encode(raw).decode("ascii"),
        )
    else:
        cls, encode, _ = _host(vocab)
        if type(program) is not cls:
            raise ValueError("unsupported host program")
        kind, payload = "host", encode(program)
    identity = _identity(vocab, spec, kind, fallback)
    return dict(identity=identity, payload=payload)


def import_program(manager, record, spec):
    """Validate an embedded checkpoint before constructing local handles."""
    portable.verify(record)
    if record.keys() != {"version", "identity", "payload", "digest"}:
        raise ValueError("invalid compiled grammar fields")
    return _restore(manager, record, spec, follower=False)


def install_program(manager, source, spec, *, follower):
    """Only decode after checking the complete frame against its locator."""
    import msgspec

    record = msgspec.msgpack.decode(source.fetch())
    if (
        not isinstance(record, dict)
        or record.keys() != {"version", "identity", "payload"}
        or type(record["version"]) is not int
        or record["version"] != 1
    ):
        raise ValueError("invalid compiled program")
    return _restore(manager, record, spec, follower=follower)


def _restore(manager, record, spec, *, follower):
    from .grammar import _XCompiled

    try:
        identity = record["identity"]
        kind, fallback = identity["kind"], identity["fallback"]
        expected = _identity(manager.vocab, spec, kind, fallback)
        if portable.encode(identity) != portable.encode(expected):
            raise ValueError("incompatible compiled grammar")
        if follower and (kind != "plan" or fallback):
            # The shared mask owner is the only rank to bind a host matcher.
            return None, fallback
        payload = record["payload"]
        if kind == "plan":
            program = _decode_plan(manager.vocab, payload)
        elif kind == "xgrammar":
            program = _XCompiled.from_serialized(
                manager.vocab, _bytes(payload, _XGRAMMAR_BYTES)
            )
        else:
            program = _host(manager.vocab)[2](manager.vocab, payload)
        return program, fallback
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        RuntimeError,
    ) as exc:
        raise ValueError("malformed compiled grammar") from exc
