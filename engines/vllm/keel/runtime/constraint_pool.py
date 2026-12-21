# SPDX-License-Identifier: Apache-2.0
"""Memory-only program exchange between prompt workers and engine ranks."""

from __future__ import annotations

import hashlib
import socket
import struct
from dataclasses import dataclass
from functools import lru_cache

from . import portable
from .compile_budget import CompileLimit, check_budget
from .extensions import CONSTRAINT, CONSTRAINT_FORMATS, _decode_constraint

MAGIC = b"KCP1"
CAPABILITY = "compiled_v1"
_SIZE = struct.Struct("<I")


@lru_cache(maxsize=1)
def pool_available():
    try:
        from msgspec import msgpack
    except (ImportError, OSError):
        return False
    return callable(getattr(msgpack, "encode", None)) and callable(
        getattr(msgpack, "decode", None)
    )


@lru_cache(maxsize=1)
def xgrammar_available():
    """Require both compilation and portable matcher construction."""
    try:
        import xgrammar as xgr
    except (ImportError, OSError):
        return False
    if not all(
        hasattr(xgr, name)
        for name in (
            "GrammarCompiler",
            "CompiledGrammar",
            "GrammarMatcher",
            "TokenizerInfo",
        )
    ):
        return False
    return all(
        callable(getattr(cls, method, None))
        for cls, method in (
            (xgr.GrammarCompiler, "compile_regex"),
            (xgr.GrammarCompiler, "compile_grammar"),
            (xgr.GrammarCompiler, "compile_structural_tag"),
            (xgr.CompiledGrammar, "serialize_json"),
            (xgr.CompiledGrammar, "deserialize_json"),
        )
    )


def serve(manager, plugins, reader, writer, *, ready=False):
    """Run a single framed compiler lane. Invalid framing retires the lane."""
    supported = [*CONSTRAINT_FORMATS.values(), *plugins]
    if ready:
        writer.write(MAGIC)
        writer.flush()
    while header := reader.read(_SIZE.size):
        (size,) = _SIZE.unpack(header)
        if not 0 < size <= CONSTRAINT["max_bytes"]:
            raise ValueError("invalid input frame length")
        declaration = reader.read(size)
        if len(declaration) != size:
            raise EOFError("truncated constraint")
        try:
            spec = _decode_constraint(
                declaration, manager.vocab_size, supported, plugins
            )
            program = manager.compile_program(spec)
        except CompileLimit as exc:
            if exc.args == ("grammar compilation timed out",):
                raise TimeoutError("compiler deadline exceeded") from None
            program = b""
        except (ValueError, OverflowError):
            # Zero is reserved for invalid declarations and deterministic
            # limits. Internal failures must retire this compiler lane.
            program = b""
        writer.write(_SIZE.pack(len(program)))
        writer.write(program)
        writer.flush()


@dataclass(frozen=True, slots=True)
class ProgramSource:
    digest: bytes
    address: bytes

    @classmethod
    def decode(cls, raw: bytes):
        name = raw[36:]
        if (
            not raw.startswith(MAGIC)
            or not 1 <= len(name) <= 107
            or b"\0" in name
            or not name.isascii()
        ):
            raise ValueError("invalid program locator")
        return cls(raw[4:36], b"\0" + name)

    def fetch(self):
        """Charge every read to the original admission deadline."""
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(check_budget(0))
            sock.connect(self.address)
            sock.settimeout(check_budget(0))
            sock.sendall(self.digest)

            def read(size):
                buf = bytearray(size)
                remaining = memoryview(buf)
                while remaining:
                    sock.settimeout(check_budget(0))
                    n = sock.recv_into(remaining)
                    if not n:
                        raise EOFError("truncated program")
                    remaining = remaining[n:]
                return buf

            (size,) = _SIZE.unpack(read(_SIZE.size))
            if not 0 < size <= portable.MAX_STATE:
                raise ValueError("unavailable or oversized program")
            body = read(size)
        if hashlib.sha256(body).digest() != self.digest:
            raise ValueError("program digest mismatch")
        check_budget()
        return body
