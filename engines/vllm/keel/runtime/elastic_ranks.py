# SPDX-License-Identifier: Apache-2.0
"""Authenticated-by-manifest rank order for standard TP slot transactions."""

from __future__ import annotations

import hashlib
import json
import struct

from .portable import MAX_STATE, decode_checkpoint, encode

MAGIC = b"KEELTP01"
_HEADER = struct.Struct("<8sI")
_PART = struct.Struct("<I32s")
METADATA = 16 << 20


def _segments(parts):
    size = _HEADER.size + _PART.size * len(parts) + sum(map(len, parts))
    if not parts or not all(parts) or size > MAX_STATE:
        raise ValueError("checkpoint rank set exceeds budget")
    table = [_PART.pack(len(raw), hashlib.sha256(raw).digest()) for raw in parts]
    return [_HEADER.pack(MAGIC, len(parts)), *table, *parts]


def pack(parts):
    return b"".join(_segments(parts))


def unpack(raw, world, *, views=False):
    if not _HEADER.size <= len(raw) <= MAX_STATE:
        raise ValueError("invalid checkpoint size")
    if _HEADER.unpack_from(raw) != (MAGIC, world):
        raise ValueError("invalid checkpoint topology")
    pos = _HEADER.size + world * _PART.size
    if pos > len(raw):
        raise ValueError("truncated rank table")
    hashes, slices = [], []
    source = memoryview(raw) if views else raw
    for i in range(world):
        length, expected = _PART.unpack_from(raw, _HEADER.size + i * _PART.size)
        end = pos + length
        if not length or end > len(raw):
            raise ValueError("invalid checkpoint partition")
        part = source[pos:end]
        if hashlib.sha256(part).digest() != expected:
            raise ValueError("corrupt rank state")
        hashes.append(expected.hex())
        slices.append(part)
        pos = end
    if pos != len(raw):
        raise ValueError("trailing rank state")
    return hashes, slices


def frame(header, data, *attachments):
    meta = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    if len(meta) > METADATA:
        raise ValueError("oversized TP header")
    return b"".join((struct.pack("<I", len(meta)), meta, data, *attachments))


def split(data):
    if type(data) is not bytes or len(data) < 4:
        raise ValueError("missing rank reply")
    n = struct.unpack_from("<I", data)[0]
    if not 0 < n <= METADATA or n + 4 >= len(data):
        raise ValueError("invalid rank reply header")
    return json.loads(data[4 : n + 4]), memoryview(data)[n + 4 :]


class State(dict):
    """Only the group commitment enters the common check/apply transcript."""

    def __init__(self, meta, raw, shared=(), program=None):
        super().__init__(meta)
        self.raw = raw
        self.shared = shared
        self.program = program


def for_import(params, raw):
    if not 0 < len(raw) <= MAX_STATE:
        raise ValueError("invalid checkpoint size")
    return dict(
        params,
        state=State(
            dict(length=len(raw), digest=list(hashlib.sha256(raw).digest())), raw
        ),
    )


def scatter(params, world):
    body = params["body"]
    state = body["state"]
    raw = state.raw if isinstance(state, State) else bytes(state)
    hashes, parts = unpack(raw, world, views=True)
    meta = dict(
        length=len(raw), digest=list(hashlib.sha256(raw).digest()), ranks=hashes
    )
    shared = b""
    if body.get("media") or body.get("spec", {}).get("ext"):
        owner = decode_checkpoint(parts[0])
        attachments = {}
        if body.get("media"):
            attachments["media"] = [row["data"] for row in owner["media"]]
        if "program" in owner and (not owner["shared_owner"] or "plan_digest" in owner):
            attachments["program"] = owner["program"]
        if attachments:
            shared = encode(attachments)
            meta["shared"] = hashlib.sha256(shared).hexdigest()
    params = dict(params, body=dict(body, state=meta))
    # Reject before waking a subset of the workers for a transaction.
    encode([params, MAX_STATE], METADATA)
    if any(len(chunk) + len(shared) > MAX_STATE for chunk in parts[1:]):
        raise ValueError("oversized shared rank state")
    return params, (parts, shared)


def import_frame(params, pieces, rank, *, check=False):
    if check:
        # The preflight agrees on a common commitment. Transfer each rank's
        # checked bytes only once, when its inactive slot is created.
        return frame(params, b"\0")
    chunks, shared = pieces
    part = chunks[rank]
    suffix = shared if rank else b""
    if len(part) + len(suffix) > MAX_STATE:
        raise ValueError("oversized TP import")
    return frame([params, len(part)], part, suffix)


def local_params(payload, rank, *, check=False):
    if check:
        params, marker = split(payload)
        if marker != b"\0":
            raise ValueError("invalid TP check")
        return params
    (params, length), data = split(payload)
    if type(length) is not int or not 0 < length <= len(data):
        raise ValueError("invalid TP import length")
    raw, suffix = bytes(data[:length]), data[length:]
    body = params["body"]
    meta = body["state"]
    if (
        params["op"] != "standard"
        or params["action"] != "import_slot_inactive"
        or hashlib.sha256(raw).hexdigest() != meta["ranks"][rank]
    ):
        raise ValueError("invalid TP import slice")
    shared = {}
    if rank and "shared" in meta:
        if hashlib.sha256(suffix).hexdigest() != meta["shared"]:
            raise ValueError("corrupt shared attachments")
        shared = decode_checkpoint(suffix)
    elif suffix:
        raise ValueError("unexpected shared state")
    state = State(meta, raw, shared.get("media", []), shared.get("program"))
    return dict(params, body=dict(body, state=state))


def collect(action, values, slot):
    parts = []
    common = None
    expected = encode(slot, METADATA)
    for rank, value in enumerate(values):
        header, data = split(value)
        if (not isinstance(header, dict) or type(header.get("rank")) is not int
                or header.pop("rank") != rank
                or encode(header.get("slot"), METADATA) != expected):
            raise ValueError("rank or slot disagreement")
        if common is None:
            common = header
            commitment = encode(header, METADATA)
        elif encode(header, METADATA) != commitment:
            raise ValueError("TP cut disagreement")
        parts.append(data)
    if action == "freeze_slot":
        # The receipt binds the exact future export. Hash the immutable reply
        # views in wire order without materializing another full checkpoint.
        group = hashlib.sha256()
        for segment in _segments(parts):
            group.update(segment)
        receipt = common["receipt"]
        receipt["cut"]["state_digest"] = list(group.digest())
        return dict(frozen=dict(slot=slot, receipt=receipt, codec=common["codec"]))
    return dict(exported=dict(slot=slot, state=pack(parts)))
