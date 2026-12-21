# SPDX-License-Identifier: Apache-2.0
"""Bounded, request-independent embedding attachments for standard slot cuts."""

import base64
import hashlib
import sys

from .portable import MAX_STATE

_FIELDS = {"digest", "rows", "width", "dtype", "sha256", "data"}


def _items(items, width):
    if not isinstance(items, list) or type(width) is not int or width <= 0:
        raise ValueError("invalid embedding geometry")
    if sys.byteorder != "little":
        raise ValueError("unsupported embedding byte order")
    remaining = MAX_STATE
    previous = ""
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("invalid embedding request")
        digest, rows = item
        if (
            not isinstance(digest, str)
            or len(digest) != 32
            or digest <= previous
            or bytes.fromhex(digest).hex() != digest
            or type(rows) is not int
            or rows <= 0
        ):
            raise ValueError("invalid or duplicate embedding identity")
        previous = digest
        size = 2 * rows * width
        encoded = 4 * ((size + 2) // 3)
        remaining -= encoded
        if remaining < 0:
            raise ValueError("embedding checkpoint exceeds state budget")
        yield digest, rows, size, encoded


def export_media(engine, media):
    if not media:
        return []
    vision = engine._active_vision()
    if vision is None:
        raise ValueError("source vision unavailable")
    return export_rows(vision, media, include_data=engine.rank == 0)


def export_rows(vision, media, *, include_data=True):
    width = vision.cfg.hidden_size
    attachments = []
    for digest, rows, size, _ in _items(media, width):
        raw = vision.export_embedding(bytes.fromhex(digest), rows)
        if len(raw) != size:
            raise ValueError("wrong embedding size")
        item = dict(
            digest=digest,
            rows=rows,
            width=width,
            dtype="bf16-le",
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        if include_data:
            item["data"] = base64.b64encode(raw).decode("ascii")
        attachments.append(item)
    return attachments


def import_media(engine, payload, media):
    if not payload and not media:
        return
    vision = engine._active_vision()
    if vision is None:
        raise ValueError("target vision unavailable")
    import_rows(vision, payload, media, engine._elastic_undo)


def import_rows(vision, payload, media, undo):
    if (
        not isinstance(payload, list)
        or not isinstance(media, list)
        or len(payload) != len(media)
    ):
        raise ValueError("incomplete media attachment list")
    width = vision.cfg.hidden_size
    decoded = []
    for item, spec in zip(payload, _items(media, width), strict=True):
        digest, rows, size, encoded = spec
        if (
            not isinstance(item, dict)
            or item.keys() != _FIELDS
            or item["digest"] != digest
            or item["dtype"] != "bf16-le"
            or type(item["rows"]) is not int
            or item["rows"] != rows
            or type(item["width"]) is not int
            or item["width"] != width
            or not isinstance(item["data"], str)
            or len(item["data"]) != encoded
        ):
            raise ValueError("embedding metadata disagreement")
        raw = base64.b64decode(item["data"], validate=True)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("corrupt embedding payload")
        decoded.append((bytes.fromhex(digest), rows, raw))
    vision.install_embeddings(decoded, undo)
