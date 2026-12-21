# SPDX-License-Identifier: Apache-2.0
"""Local, immutable cut attachments carried with SCM_RIGHTS."""

import fcntl
import json
import os

from vllm.keel.ipc import shm_ring as shm

MAX_STATE_BYTES = 128 << 20
MAX_METADATA_BYTES = 16 << 20
INLINE_STATE_BYTES = 128 << 10
_SEAL_WRITE = getattr(fcntl, "F_SEAL_WRITE", 0x0008)
_SEALS = shm.F_SEAL_SEAL | shm.F_SEAL_GROW | shm.F_SEAL_SHRINK | _SEAL_WRITE


def _size(value, limit):
    if type(value) is not int or not 0 < value <= limit:
        raise ValueError("invalid checkpoint length")
    return value


def _pread(fd, size, offset):
    data = os.pread(fd, size, offset)
    if len(data) != size:
        raise ValueError("truncated checkpoint")
    return data


def decode_import(params, fd):
    """Borrow the descriptor. The coordinator closes it after dispatch."""
    if not isinstance(params, dict) or params.keys() != {"import_fd"}:
        raise ValueError("invalid checkpoint header")
    header = params["import_fd"]
    if not isinstance(header, dict) or header.keys() != {
        "metadata_bytes",
        "state_bytes",
    }:
        raise ValueError("invalid import header")
    meta = _size(header["metadata_bytes"], MAX_METADATA_BYTES)
    size = _size(header["state_bytes"], MAX_STATE_BYTES)
    try:
        seals = fcntl.fcntl(fd, shm.F_GET_SEALS)
    except OSError as exc:
        raise ValueError("invalid checkpoint descriptor") from exc
    if seals & _SEALS != _SEALS:
        raise ValueError("mutable checkpoint descriptor")
    shm.verify_sealed_memfd(fd, meta + size, exact=True)
    try:
        body = json.loads(_pread(fd, meta, 0))
    except RecursionError as exc:
        raise ValueError("invalid checkpoint nesting") from exc
    if not isinstance(body, dict) or "state" in body:
        raise ValueError("invalid import metadata")
    manifest = body.get("manifest")
    integrity = manifest.get("integrity") if isinstance(manifest, dict) else None
    if not isinstance(integrity, dict) or integrity.get("state_bytes") != size:
        raise ValueError("checkpoint state length mismatch")
    # The engine verifies both section digests and rank identity before mutation.
    body["state"] = _pread(fd, size, meta)
    return {"import_slot_inactive": body}


def encode_export(result):
    """Return an owned sealed descriptor for the coordinator's reply path."""
    if not isinstance(result, dict) or result.keys() != {"exported"}:
        raise ValueError("invalid export receipt")
    body = result["exported"]
    if not isinstance(body, dict) or body.keys() != {"slot", "state"}:
        raise ValueError("invalid export fields")
    raw = body["state"]
    if isinstance(raw, list):
        _size(len(raw), INLINE_STATE_BYTES)
        if not all(type(x) is int and 0 <= x <= 255 for x in raw):
            raise ValueError("invalid inline checkpoint state")
        raw = bytes(raw)
    if not isinstance(raw, bytes):
        raise ValueError("invalid export storage")
    size = _size(len(raw), MAX_STATE_BYTES)
    header = {"exported_fd": {"slot": body["slot"], "state_bytes": size}}
    fd = shm.memfd_create("keel-cut")
    try:
        remaining = memoryview(raw)
        while remaining:
            n = os.write(fd, remaining)
            if n <= 0:
                raise OSError("short checkpoint write")
            remaining = remaining[n:]
        fcntl.fcntl(fd, shm.F_ADD_SEALS, _SEALS)
        return header, [fd]
    except BaseException:
        os.close(fd)
        raise
