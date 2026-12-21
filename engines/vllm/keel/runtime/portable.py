# SPDX-License-Identifier: Apache-2.0
"""Bounded canonical records for cold continuation operations."""

import hashlib
import json

try:
    import msgspec
except ImportError:
    msgspec = None

MAX_STATE = 128 << 20
MAX_HISTORY = 1 << 21
MAX_GRAMMAR = 32 << 20


def _stdlib(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


_BULK = ("model", "payload", "program", "media")


def _canonical_ascii(value, depth=0):
    # Both encoders agree on this subset. Python also escapes DEL and
    # non-ASCII text and can format floating point exponents differently.
    if type(value) is str:
        return value.isascii() and "\x7f" not in value
    if value is None or type(value) in (bool, int):
        return True
    if depth >= 6 or type(value) not in (list, dict) or len(value) > 256:
        return False
    if type(value) is list:
        return all(_canonical_ascii(x, depth + 1) for x in value)
    return all(
        type(k) is str and _canonical_ascii(k) and _canonical_ascii(x, depth + 1)
        for k, x in value.items()
    )


def _encode(value):
    # Keep general policy fields on the canonical Python codec. Large
    # immutable state planes, media and compiled tables use a native writer.
    if (
        msgspec is None
        or type(value) is not dict
        or not any(k in value for k in _BULK)
        or not all(type(k) is str and _canonical_ascii(k) for k in value)
    ):
        return _stdlib(value)
    fields = {
        k: v if k in _BULK and _canonical_ascii(v) else msgspec.Raw(_stdlib(v))
        for k, v in value.items()
    }
    return msgspec.json.encode(fields, order="sorted")


def decode_checkpoint(raw):
    if msgspec is None:
        return json.loads(bytes(raw))
    return msgspec.json.decode(raw)


def encode(value, limit=MAX_STATE):
    raw = _encode(value)
    if len(raw) > limit:
        raise ValueError("portable record too large")
    return raw


def digest(value, limit=MAX_STATE):
    return hashlib.sha256(encode(value, limit)).hexdigest()


def seal(record, limit=MAX_STATE):
    body = dict(record, version=1)
    return dict(body, digest=digest(body, limit - 80))


def verify(record, limit=MAX_STATE):
    if not isinstance(record, dict) or type(record.get("version")) is not int:
        raise ValueError("invalid portable record")
    body = record.copy()
    expected = body.pop("digest", None)
    if body.get("version") != 1 or digest(body, limit - 80) != expected:
        raise ValueError("portable version or digest mismatch")


def uint(value, bits=64):
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError("unsigned integer out of range")
    return value


def validate_history(tokens, vocab):
    if not isinstance(tokens, (tuple, list)) or len(tokens) > MAX_HISTORY or any(
        type(t) is not int or not 0 <= t < vocab for t in tokens
    ):
        raise ValueError("invalid portable history")
