# SPDX-License-Identifier: Apache-2.0
"""Tests for async constraint compilation, native SchemaProgram VM, and host-cursor skip."""

from __future__ import annotations

import hashlib
import json
import socket
import struct
import threading
import time
from concurrent.futures import Future

import numpy as np
import pytest
import torch

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import schema_constants as sc
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    create_sealed_memfd,
)
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.contract import DeepSeekContract
from vllm.keel.models.deepseek_v41.schema_plan import (
    _WS,
    TOOLS_CAPABILITY,
    SchemaProgram,
    _Compiler,
    compile_schema,
)
from vllm.keel.models.dummy import DummyEngineConfig, DummyModelEngine
from vllm.keel.runtime.coordinator import EngineCoordinator, SlaveConn
from vllm.keel.runtime.engine_base import binding_digest, host_memory, limits
from vllm.keel.runtime.extensions import (
    CONSTRAINT,
    CONSTRAINT_COMPILE,
    CONSTRAINT_PREPARE,
    _decode_constraint,
)
from vllm.keel.runtime.grammar import GrammarManager, GrammarSession, SharedGrammarArena
from vllm.keel.runtime.tp_worker import TpEngineProxy


def _make_byte_vocab(extra: list[bytes] | None = None, align: int = 32) -> Vocab:
    control = "｜DSML｜".encode("utf-8")
    # 0..255: raw bytes; 256: <eos>; 257: DSML control marker; 258+: multi-byte merges.
    pieces = [bytes([i]) for i in range(256)] + [b"<eos>", control]
    pieces.extend(
        [
            b'{"',
            b'":',
            b'",',
            b'": ',
            b'"}',
            b"true",
            b"false",
            b"null",
            b"items",
            b"nested",
            b"value",
            b"score",
            b"active",
            b"tags",
            b"meta",
            b"alpha",
            b"beta",
            b"gamma",
            b"\\u0041",
            b"\\uD83D\\uDE00",
            "你好".encode("utf-8"),
            b" calls>\n",
            b' invoke name="',
            b'">\n',
            b' parameter name="',
            b'" string="true">',
            b'" string="false">',
            b" parameter>\n",
            b" invoke>\n",
            b" calls>",
        ]
    )
    if extra:
        pieces.extend(extra)
    while len(pieces) % align != 0:
        pieces.append(f"<extra_{len(pieces)}>".encode("ascii"))
    return Vocab(pieces, eos_id=256, dsml_id=257)


def _compile_program(vocab: Vocab, schema: dict, *, use_native: bool) -> SchemaProgram:
    rule = _Compiler(schema).build()
    return SchemaProgram(
        vocab, (_WS, ("value", rule, False), _WS), response=True, use_native=use_native
    )


def _greedy_encode(vocab: Vocab, text: bytes) -> list[int]:
    """Encode bytes into token IDs preferring longer matching tokens."""
    by_bytes: dict[bytes, int] = {}
    for tid, tok in enumerate(vocab.decoded_tokens):
        if tid != vocab.eos_id and tid != vocab.dsml_id and tok and tok not in by_bytes:
            by_bytes[tok] = tid
    max_len = max((len(k) for k in by_bytes), default=1)
    out: list[int] = []
    pos = 0
    while pos < len(text):
        matched = None
        for length in range(min(max_len, len(text) - pos), 0, -1):
            chunk = text[pos : pos + length]
            if chunk in by_bytes:
                matched = (by_bytes[chunk], length)
                break
        assert matched is not None, f"cannot encode byte {text[pos:pos+1]!r}"
        out.append(matched[0])
        pos += matched[1]
    return out


def _assert_native_matches_python(
    vocab: Vocab, py_prog: SchemaProgram, nat_prog: SchemaProgram, tokens: list[int]
) -> None:
    assert nat_prog._native_prog is not None
    assert py_prog._native_prog is None
    m_py = py_prog.session()
    m_nat = nat_prog.session()

    for step, tok in enumerate(tokens + [vocab.eos_id]):
        mask_py = m_py.mask()
        mask_nat = m_nat.mask()
        np.testing.assert_array_equal(mask_py, mask_nat, err_msg=f"bitmask mismatch at step {step}")
        assert m_py.is_terminated() == m_nat.is_terminated()
        if step < len(tokens):
            ok_py = m_py.accept_token(tok)
            ok_nat = m_nat.accept_token(tok)
            assert ok_py and ok_nat, f"token {tok} rejected at step {step}"
        else:
            ok_py = m_py.accept_token(vocab.eos_id)
            ok_nat = m_nat.accept_token(vocab.eos_id)
            assert ok_py == ok_nat
            assert m_py.is_terminated() == m_nat.is_terminated()


def test_native_branching_trie_and_concurrent_cursor_reuse():
    from concurrent.futures import ThreadPoolExecutor

    # Siblings at every depth revisit their parent after a deeper traversal.
    names = ["a" * n + "b" for n in range(1, 25)]
    pieces = [b'{"' + name.encode() + b'":' for name in names]
    vocab = _make_byte_vocab(pieces)
    schema = {
        "type": "object",
        "properties": {name: {"type": "integer"} for name in names},
        "additionalProperties": False,
    }
    native = _compile_program(vocab, schema, use_native=True)
    reference = _compile_program(vocab, schema, use_native=False)
    assert native._native_prog is not None
    expected = reference.session().mask()
    rows = np.empty((2, expected.size), dtype=np.int32)

    def exercise(piece):
        session = native.session()
        np.testing.assert_array_equal(session.mask(), expected)
        draft = np.asarray([vocab.decoded_tokens.index(piece), ord("1")], np.int32)
        masks = np.empty_like(rows)
        active = np.zeros(2, dtype=np.uint8)
        forced = np.empty(2, dtype=np.int32)
        assert session.preview_tail(
            draft, 2, 0, vocab.vocab_size, masks, active, forced
        ) == 2
        assert active.tolist() == [1, 1]
        for token, mask in zip(draft, masks, strict=True):
            assert session.accept_token(token)
            np.testing.assert_array_equal(session.mask(), mask)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(exercise, pieces * 4))


def test_native_schema_program_bit_exact_complex_json_anyof_wide_unicode():
    """a: C++20 SchemaProgram VM matches Python bit-for-bit across complex schemas."""
    vocab = _make_byte_vocab()

    # 1) Nested 12-field schema with bounded int, arrays, enums, nested object, and unicode escapes.
    nested_schema = {
        "type": "object",
        "properties": {
            "id": {"type": "integer", "minimum": -1000000000000, "maximum": 1000000000000},
            "name": {"type": "string"},
            "active": {"type": "boolean"},
            "status": {"type": "string", "enum": ["alpha", "beta", "gamma"]},
            "score": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
            "nested": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "string"},
                    "c": {"type": ["null", "boolean"]},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
            "meta": {"type": "object", "additionalProperties": {"type": "integer"}},
            "note": {"type": "string"},
            "rank": {"type": "integer", "minimum": 0, "maximum": 999},
            "flag": {"type": "boolean"},
            "extra": {"type": "null"},
        },
        "required": ["id", "name", "active", "status", "nested"],
        "additionalProperties": False,
    }
    py_p = _compile_program(vocab, nested_schema, use_native=False)
    nat_p = _compile_program(vocab, nested_schema, use_native=True)
    sample = (
        b'{"id":-42,"name":"\\u0041\\uD83D\\uDE00",'
        b'"active":true,"status":"beta","tags":["alpha"],'
        b'"nested":{"a":7,"b":"ok","c":null},"extra":null}'
    )
    _assert_native_matches_python(vocab, py_p, nat_p, _greedy_encode(vocab, sample))

    # 2) Wide 8-branch anyOf schema.
    anyof_schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {f"k{i}": {"type": "integer"}, "kind": {"const": f"b{i}"}},
                "required": ["kind", f"k{i}"],
                "additionalProperties": False,
            }
            for i in range(8)
        ]
    }
    _assert_native_matches_python(
        vocab,
        _compile_program(vocab, anyof_schema, use_native=False),
        _compile_program(vocab, anyof_schema, use_native=True),
        _greedy_encode(vocab, b'{"kind":"b5","k5":123}'),
    )

    # 3) Wide object with 72 fields (> 64 bits -> exercises multi-word property bitsets).
    wide_props = {f"f{i:02d}": {"type": "integer"} for i in range(72)}
    wide_schema = {
        "type": "object",
        "properties": wide_props,
        "required": ["f00", "f63", "f64", "f71"],
        "additionalProperties": False,
    }
    _assert_native_matches_python(
        vocab,
        _compile_program(vocab, wide_schema, use_native=False),
        _compile_program(vocab, wide_schema, use_native=True),
        _greedy_encode(vocab, b'{"f00":1,"f63":2,"f64":3,"f71":4}'),
    )


def test_native_schema_program_bit_exact_multi_tool_dsml(monkeypatch):
    """a: Native C++20 SchemaProgram matches Python on multi-tool DSML schemas."""
    from vllm.keel.models.deepseek_v41 import schema_plan as sp

    vocab = _make_byte_vocab()
    tools = [
        {
            "name": f"tool_{i}",
            "custom": False,
            "schema": {
                "type": "object",
                "properties": {
                    f"p{j}": {"type": "integer" if j % 2 == 0 else "string"}
                    for j in range(6)
                },
                "required": ["p0", "p1"],
                "additionalProperties": True,
            },
        }
        for i in range(6)
    ]
    payload = {"tools": tools, "parallel": True, "prefilled": False}
    nat_prog = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(nat_prog, SchemaProgram) and nat_prog._native_prog is not None
    monkeypatch.setattr(sp, "_build_native_program", lambda *a, **kw: None)
    py_prog = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(py_prog, SchemaProgram) and py_prog._native_prog is None
    dsml = vocab.dsml_id
    toks = (
        list(b" calls>\n")
        + [60, dsml, *b' invoke name="tool_3">\n']
        + [60, dsml, *b' parameter name="p0" string="false">42</', dsml, *b" parameter>\n"]
        + [60, dsml, *b' parameter name="p1" string="true">hello</', dsml, *b" parameter>\n"]
        + [*b"</", dsml, *b" invoke>\n</", dsml, *b" calls>"]
    )
    _assert_native_matches_python(vocab, py_prog, nat_prog, toks)


def test_native_schema_program_preview_tail_matches_step_by_step():
    """a: Single-call C++ preview_tail matches step-by-step Python across shards."""
    vocab = _make_byte_vocab(align=128)
    schema = {
        "type": "object",
        "properties": {"alpha": {"type": "integer"}, "beta": {"type": "boolean"}},
        "required": ["alpha", "beta"],
        "additionalProperties": False,
    }
    nat_prog = _compile_program(vocab, schema, use_native=True)
    py_prog = _compile_program(vocab, schema, use_native=False)
    sample = b'{"alpha":12,"beta":true}'
    toks = _greedy_encode(vocab, sample)
    draft_k = min(5, len(toks))

    tp = 4
    shard_w = vocab.vocab_size // tp
    shard_words = shard_w // 32

    for rank in range(tp):
        start = rank * shard_w
        nat_m = nat_prog.session()
        masks_out = np.zeros((draft_k, shard_words), dtype=np.int32)
        active_out = np.zeros((draft_k,), dtype=np.uint8)
        forced_out = np.full((draft_k,), -1, dtype=np.int32)
        nat_m.preview_tail(
            np.asarray(toks[:draft_k], dtype=np.int32),
            draft_k,
            start,
            shard_w,
            masks_out,
            active_out,
            forced_out,
        )

        # Reference step-by-step with Python matcher.
        py_s = GrammarSession(py_prog, vocab)
        ref_masks = np.zeros((draft_k, shard_words), dtype=np.int32)
        ref_active = np.zeros((draft_k,), dtype=np.uint8)
        ref_forced = np.full((draft_k,), -1, dtype=np.int32)
        for k in range(draft_k):
            assert py_s.accept_token(toks[k])
            full = py_s._next_mask()
            assert full is not None
            ref_masks[k] = full.numpy()[0, start // 32 : (start + shard_w) // 32]
            ref_active[k] = 1
            ref_forced[k] = py_s._anchor[3]

        np.testing.assert_array_equal(masks_out, ref_masks)
        np.testing.assert_array_equal(active_out, ref_active)
        np.testing.assert_array_equal(forced_out, ref_forced)

    # Also test early rejection inside preview_tail.
    bad_draft = np.asarray([toks[0], vocab.eos_id, toks[1]], dtype=np.int32)
    nat_m = nat_prog.session()
    masks_out = np.zeros((3, vocab.vocab_size // 32), dtype=np.int32)
    active_out = np.zeros((3,), dtype=np.uint8)
    forced_out = np.full((3,), -1, dtype=np.int32)
    nat_m.preview_tail(bad_draft, 3, 0, vocab.vocab_size, masks_out, active_out, forced_out)
    assert active_out.tolist() == [1, 0, 0]


def test_native_schema_program_releases_gil():
    """a: Native fill_mask_into executes in C++ without holding the Python GIL."""
    extra = [f"tok_{i:04d}".encode("ascii") for i in range(4096)]
    vocab = _make_byte_vocab(extra=extra, align=64)
    schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {f"k{i}": {"type": "string"} for i in range(12)},
                "additionalProperties": False,
            }
            for _ in range(4)
        ]
    }
    prog = _compile_program(vocab, schema, use_native=True)
    words = vocab.vocab_size // 32
    stop = threading.Event()
    work_done = [0] * 4

    def worker(idx: int) -> None:
        m = prog.session()
        buf = np.empty(words, dtype=np.int32)
        while not stop.is_set():
            m.fill_mask_into(buf)
            work_done[idx] += 1

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    try:
        # Measure pure-Python loop progress while 4 C++ threads hammer native masks.
        ticks = 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.15:
            ticks += 1
        assert ticks > 50_000, f"main thread stalled under GIL ({ticks} ticks)"
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
    assert all(c > 0 for c in work_done)


# ---------------------------------------------------------------------------
# Lightweight harness for & c E2E Coordinator + Contract tests
# ---------------------------------------------------------------------------

_ATT = c.AttemptId(1, 1, 1, 1, 1)
_RW = p.AccessRights(True, True)
_NONCE = list(range(16))


def _pack_constraint_wire(schema_json: str) -> bytes:
    payload = schema_json.encode("utf-8")
    digest = hashlib.sha256(payload).digest()[:16]
    return (
        c.STD_CONSTRAINT_HDR.pack(
            sc.CONSTRAINT_FORMAT_JSON_SCHEMA,
            sc.CONSTRAINT_ACTIVATION_IMMEDIATE,
            0,
            0,
            sc.UNKNOWN_COUNT_U32,
            len(payload),
            0,
            digest,
        )
        + payload
    )


def _encode_compile_aux_meta(schema_json: str, replay_tokens: tuple[int, ...] = ()) -> bytes:
    raw_c = _pack_constraint_wire(schema_json)
    hdr = struct.pack(f"<II{len(replay_tokens)}I", len(replay_tokens), 0, *replay_tokens)
    return hdr + raw_c


def _make_plan(offer: dict) -> dict:
    keys = ("identity", "roles", "generation", "aux", "limits", "extensions")
    obj = {k: offer[k] for k in keys}
    for key in ("execution", "cache", "backing", "movement"):
        obj[key] = offer[key + "_options"][0]
    obj["resources"] = dict(
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
        requires_kv_preservation=obj["backing"]["ownership"] == "node_allocation",
        reserved_private_peak_bytes=0,
    )
    return obj


def _make_acquire(slot: int, *, gen: int = 1, constraint_ext_id: int | None = None, schema_json: str | None = None) -> c.AcquireOp:
    ext_bytes = b""
    if constraint_ext_id is not None and schema_json is not None:
        w = c.ExtWriter()
        w.push(constraint_ext_id, True, _pack_constraint_wire(schema_json))
        ext_bytes = w.to_bytes()
    spec = c.GenerationSpec(1, 16, 128, 0.0, 1.0, -1, [], [], ext_bytes)
    return c.AcquireOp(c.SlotRef(slot, gen), gen, _ATT, p.ExecutionRole.GENERATE, 0, spec)


def _make_decode_batch(slots_and_pos: list[tuple[int, int]]) -> c.StepBatch:
    members = [
        c.StepMember(
            c.SlotRef(slot, 1),
            p.StepAction.DECODE,
            p.InputSource.TOKENS,
            None,
            0,
            1,
            pos,
            i,
            p.MEMBER_FLAG_SAMPLE,
            0,
            1,
            0,
            0,
        )
        for i, (slot, pos) in enumerate(slots_and_pos)
    ]
    n = len(members)
    return c.StepBatch(
        p.StepShape(p.ExecMode.DECODE, n, n, 0, 0, 0),
        max(1, n),
        None,
        members,
        [10] * n,
        0,
        b"",
    )


class _MasterWire:
    """Minimal Keel master driving EngineCoordinator over real socketpair + SharedRings."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        sock.setblocking(False)
        self.mux = p.ControlMux()
        self.resources = []
        self.bound = []
        self.fds = []
        self.ticket = 0
        self.offer = None
        self.plan = None
        self.tx = None
        self.rx = None

    def call(self, method: str, status: str, fds=(), **data) -> dict:
        idx = self.mux.send_request(self.sock, dict(method=method, **data), fds)
        reply, out = self.mux.wait_reply(self.sock, idx, timeout=15)
        self.fds.extend(out)
        assert reply.pop("status") == status, reply
        return reply

    def handshake(self) -> tuple[dict, dict]:
        self.offer = self.call(
            "hello",
            "offer",
            session_id=_NONCE,
            protocol_version=1,
            core_schema_digest=p.CORE_SCHEMA_DIGEST,
            limits=limits(32768, 512, 32, 16),
            build_id="test",
            node_name="test",
        )
        self.plan = _make_plan(self.offer)
        selected = self.call("select", "selected", plan_id=1, plan=self.plan)
        ext_ids = {
            (row["descriptor"]["scope"], f"{row['descriptor']['namespace']}.{row['descriptor']['name']}"): row["schema_id"]
            for row in selected["extension_table"]
        }
        size = 1 << 20
        rings, fd = SharedRings.create(size, size)
        self.fds.append(fd)
        cmd_ev = EventFd.create()
        evt_ev = EventFd.create()
        self.resources.extend([cmd_ev, evt_ev, rings])
        self.call(
            "attach_ring",
            "ring_attached",
            [fd, cmd_ev.fd, evt_ev.fd],
            plan_id=1,
            cmd_capacity=size,
            evt_capacity=size,
        )
        self.tx = RingWriter(rings, True, cmd_ev)
        self.rx = RingReader(rings, False, cmd_ev)
        # Bind KV regions.
        for kind in self.offer["kv_kinds"]:
            i = kind["id"]
            for row in kind["ranks"]:
                reg_size = 16 * row["slot_bytes"]
                mfd = create_sealed_memfd("test", reg_size)
                self.fds.append(mfd)
                b = p.RegionBinding(
                    i + 1,
                    1,
                    i + 1,
                    1,
                    row["rank"],
                    i,
                    p.Coverage(kind["coverage"]),
                    row["part_ids"],
                    row["dtype"],
                    row["packing"],
                    16,
                    reg_size,
                    0,
                    [
                        p.PartPlacement(16 * x["offset"], x["len"], x["len"])
                        for x in row["parts"]
                    ],
                    _RW,
                    kind["schema"]["align"],
                    p.RegionHandleKind.SHARED_HOST_MEMFD,
                    p.RegionBacking("shared_host_memfd", reg_size),
                    sharding=p.binding_sharding(kind["schema"]),
                )
                self.call("bind_region", "region_bound", [mfd], **b.to_dict())
                self.bound.append(b)
        self.call(
            "prepare",
            "prepared",
            plan_id=1,
            purpose="fresh",
            binding_digest=binding_digest(self.bound),
        )
        self.call("activate", "ready", plan_id=1)
        return self.offer, ext_ids

    def next_ticket(self) -> int:
        self.ticket += 1
        return self.ticket

    def send_cmd(self, msg) -> int:
        tag, raw = c.encode_ring_message(msg)
        assert self.tx.try_push(tag, 0, raw)
        return msg.ticket

    def poll_events(self, timeout_s: float = 0.05) -> list:
        out = []
        deadline = time.monotonic() + timeout_s
        while True:
            rec = self.rx.try_pop()
            if rec is not None:
                out.append(c.decode_ring_message(rec.tag, rec.data))
                continue
            if out or time.monotonic() >= deadline:
                return out
            time.sleep(0.0005)

    def close(self):
        try:
            self.call("shutdown", "shutdown_ack", drain=False)
        except Exception:
            pass
        self.sock.close()
        p.close_fds(self.fds)
        for res in self.resources:
            res.close()


class _SlowableGrammarManager(GrammarManager):
    """GrammarManager subclass with controllable compile & prepare latencies."""

    def __init__(self, vocab: Vocab, *, compile_delay_s: float = 0.0, prepare_delay_s: float = 0.0):
        super().__init__(vocab=vocab)
        self.compile_delay_s = compile_delay_s
        self.prepare_delay_s = prepare_delay_s
        self.compile_calls = 0
        self.prepare_calls = 0

    def _compile(self, kind: str, payload: str):
        self.compile_calls += 1
        if kind == "json_schema":
            schema = json.loads(payload)
            is_slow = bool(schema.pop("x-slow", False))
            is_dev = bool(schema.pop("x-device-plan", False))
            if is_slow:
                time.sleep(self.compile_delay_s)
            if is_dev:
                w = (self.vocab.vocab_size + 31) // 32
                masks = np.zeros((2, w), dtype=np.int32)
                masks[0, 0] = 1 << 2
                masks[1, self.vocab.eos_id >> 5] = 1 << (self.vocab.eos_id & 31)
                return Plan(
                    masks=masks,
                    mask_ids=np.asarray([0, 1], dtype=np.int32),
                    offsets=np.asarray([0, 1, 1], dtype=np.int32),
                    tokens=np.asarray([2], dtype=np.int32),
                    targets=np.asarray([1], dtype=np.int32),
                    defaults=np.asarray([-1, -1], dtype=np.int32),
                    effects=np.asarray([0], dtype=np.int32),
                    contexts=np.asarray([0, 0], dtype=np.int32),
                )
            return _compile_program(self.vocab, schema, use_native=True)
        return super()._compile(kind, payload)

    def submit_prepare_mask(self, session: GrammarSession, expected_epoch: int) -> Future:
        self.prepare_calls += 1
        delay = self.prepare_delay_s

        def _work() -> bool:
            if delay > 0:
                time.sleep(delay)
            return session.prepare_next_mask(expected_epoch)

        return self._prepare_pool.submit(_work)


class _FakeConstraintEngine(DeepSeekContract, DummyModelEngine):
    """StepEngine inheriting DeepSeekContract's real async constraint aux pipeline."""

    def __init__(
        self,
        vocab: Vocab,
        gm: _SlowableGrammarManager,
        *,
        rank: int = 0,
        tp_size: int = 1,
        max_seqs: int = 32,
    ):
        DummyModelEngine.__init__(
            self,
            DummyEngineConfig(
                vocab_size=vocab.vocab_size,
                max_seqs=max_seqs,
                rank=rank,
                tp_size=tp_size,
                support_spec=False,
                has_boundary=False,
                has_handoff=False,
            ),
        )
        self.vocab = vocab
        self._gm = gm
        self.device = torch.device("cpu")
        self.dry_run = False
        self.enable_vision = False
        self.step_count = 0
        self.step_member_history: list[list[int]] = []
        self._inflight_constraint_aux = {}
        self.artifacts = {}
        self._target_tokens: dict[int, list[int]] = {}

    def _ensure_grammar_manager(self):
        return self._gm

    def prepare_rank(self, purpose):
        return DummyModelEngine.prepare_rank(self, purpose)

    def offer(self, session_id):
        off = DummyModelEngine.offer(self, session_id)
        off["extensions"] = list(off["extensions"]) + [
            CONSTRAINT,
            CONSTRAINT_COMPILE,
            CONSTRAINT_PREPARE,
        ]
        off["generation"]["supports_constraints"] = [
            "json_object",
            "json_schema",
            TOOLS_CAPABILITY,
        ]
        off["limits"]["max_aux_tasks"] = 16
        off["aux"]["max_artifact_bytes"] = 524288
        return off

    def run_batch(self, submit: c.StepSubmit) -> c.StepDone:
        self.step_count += 1
        op_statuses = []
        for idx, op in enumerate(submit.ops):
            if isinstance(op, c.AcquireOp):
                st = self.slots.build(op, self)
                self.slots.install(st)
                op_statuses.append(c.OpStatus(idx, op.slot_ref, p.OpStatusKind.OK))
            elif isinstance(op, c.ReleaseOp):
                self.slots.release(op.slot_ref.slot)
                op_statuses.append(c.OpStatus(idx, op.slot_ref, p.OpStatusKind.OK))

        results = []
        if submit.step is not None:
            self.step_member_history.append([m.slot_ref.slot for m in submit.step.members])
            for m in submit.step.members:
                st = self.slots.require(m.slot_ref)
                st.position = m.position + 1
                if st.grammar_matcher is not None and st.grammar_matcher.is_constrained():
                    mask = st.grammar_matcher._next_mask()
                    assert mask is not None
                    arr = mask.numpy()[0]
                    preferred = self._target_tokens.get(m.slot_ref.slot, [])
                    chosen = None
                    while preferred:
                        cand = preferred[0]
                        if (int(arr[cand >> 5]) >> (cand & 31)) & 1:
                            chosen = preferred.pop(0)
                            break
                        preferred.pop(0)
                    if chosen is None:
                        for w_idx, word in enumerate(arr):
                            val = int(word) & 0xFFFFFFFF
                            if val:
                                chosen = w_idx * 32 + (val & -val).bit_length() - 1
                                break
                    assert chosen is not None
                    st.grammar_matcher.accept_token(chosen)
                    fin = p.FinishReason.EOS if chosen == self.vocab.eos_id else None
                    results.append(
                        c.StepMemberResult(
                            m.slot_ref, m.position + 1, 0, fin, p.MemberStatus.OK, 0, [chosen], []
                        )
                    )
                else:
                    tok = 10 + (self.step_count % 5)
                    results.append(
                        c.StepMemberResult(
                            m.slot_ref, m.position + 1, 0, None, p.MemberStatus.OK, 0, [tok], []
                        )
                    )
        return c.StepDone(submit.ticket, 0, op_statuses, [], results)

    def run_batches_raw_pipelined(self, raw_steps, *, tracer=None):
        out = []
        for raw in raw_steps:
            submit = c.decode_ring_message(sc.RING_TAG_STEP_SUBMIT, raw)
            done = self.run_batch(submit)
            _, encoded = c.encode_ring_message(done)
            out.append(encoded)
        return out


def test_cancelled_constraint_callback_does_not_publish_or_fail(caplog):
    class ControlledManager(_SlowableGrammarManager):
        def prefetch_constraint_warm_status(self, constraint, replay_tokens=()):
            return work

    work = Future()
    vocab = _make_byte_vocab()
    gm = ControlledManager(vocab)
    engine = _FakeConstraintEngine(vocab, gm)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        cmd = c.AuxSubmit(
            1, schema, 0, [], [], [key], [],
            _encode_compile_aux_meta('{"type":"string"}'),
        )
        receipt = engine.submit_aux_async(cmd)
        assert receipt.cancel()
        work.set_result((object(), True))
        assert receipt.cancelled()
        assert not [r for r in caplog.records if r.levelname == "ERROR"]
    finally:
        engine.shutdown(False)
        gm.close()


def test_shared_constraint_rejects_missing_key_before_follower_wait():
    vocab = _make_byte_vocab(align=128)
    gm = _SlowableGrammarManager(vocab)
    engine = _FakeConstraintEngine(vocab, gm, rank=1, tp_size=2)
    owner = SharedGrammarArena.create_owner(2, 1, vocab.vocab_size, pin_memory=False)
    follower = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        engine.slots.bind_grammar_arena(follower)
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        # A missing key leaves no result to broadcast. The next valid ticket
        # must consume the first publication independently.
        owner.publish_aux_result(2, int(p.AuxItemStatus.FAILED), 1, 0)
        empty = c.AuxSubmit(1, schema, 0, [], [], [], [], b"")
        assert not engine.run_aux(empty).items
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        valid = c.AuxSubmit(2, schema, 0, [], [], [key], [], b"")
        assert engine.run_aux(valid).items[0].status == p.AuxItemStatus.FAILED
    finally:
        engine.shutdown(False)
        follower.close()
        owner.close()
        gm.close()


@pytest.mark.parametrize("via_proxy", [False, True])
def test_cold_compile_nonblocking_mixed_batch_1_plus_15(via_proxy):
    """Slow cold constraint_compile never stalls 15 active Decode peers."""
    vocab = _make_byte_vocab()
    gm = _SlowableGrammarManager(vocab, compile_delay_s=0.14)
    engine = _FakeConstraintEngine(vocab, gm, max_seqs=32)
    if via_proxy:
        engine = TpEngineProxy("dummy", direct_engine=engine)
    engine.load_weights()

    a, b = socket.socketpair()
    coord = EngineCoordinator(engine, SlaveConn(b), poll_interval_s=0.001, spin_us=0)
    t = threading.Thread(target=coord.serve_forever, daemon=True)
    t.start()
    master = _MasterWire(a)
    try:
        _, ext_ids = master.handshake()
        compile_id = ext_ids[("aux", "std.constraint_compile")]

        # Acquire 15 plain peers (slots 1..15).
        t0 = master.next_ticket()
        master.send_cmd(
            c.StepSubmit(t0, [_make_acquire(i) for i in range(1, 16)], None)
        )
        evts = master.poll_events(timeout_s=2.0)
        assert len(evts) == 1 and isinstance(evts[0], c.StepDone)

        # Submit slow cold compile (140ms) for a complex SchemaProgram.
        slow_schema = json.dumps(
            {
                "x-slow": True,
                "type": "object",
                "properties": {"alpha": {"type": "integer"}, "beta": {"type": "boolean"}},
                "required": ["alpha", "beta"],
                "additionalProperties": False,
            }
        )
        compile_ticket = master.next_ticket()
        master.send_cmd(
            c.AuxSubmit(
                compile_ticket,
                compile_id,
                0,
                [],
                [],
                [c.ArtifactKey(b"1" * 16, b"2" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                _encode_compile_aux_meta(slow_schema),
            )
        )

        # Also submit a fast device-Plan compile and an invalid-JSON compile.
        plan_ticket = master.next_ticket()
        master.send_cmd(
            c.AuxSubmit(
                plan_ticket,
                compile_id,
                0,
                [],
                [],
                [c.ArtifactKey(b"3" * 16, b"4" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                _encode_compile_aux_meta(json.dumps({"x-device-plan": True})),
            )
        )
        bad_ticket = master.next_ticket()
        master.send_cmd(
            c.AuxSubmit(
                bad_ticket,
                compile_id,
                0,
                [],
                [],
                [c.ArtifactKey(b"5" * 16, b"6" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                _encode_compile_aux_meta("{not valid json"),
            )
        )

        # Immediately drive 10 Decode steps for the 15 healthy peers while slow compile runs.
        peer_steps_before_compile_done = 0
        compile_done_evt = None
        plan_done_evt = None
        bad_done_evt = None
        t_peers_start = time.monotonic()
        for step_idx in range(10):
            tk = master.next_ticket()
            batch = _make_decode_batch([(i, step_idx) for i in range(1, 16)])
            master.send_cmd(c.StepSubmit(tk, [], batch))
            got_step = False
            while not got_step:
                for ev in master.poll_events(timeout_s=2.0):
                    if isinstance(ev, c.StepDone) and ev.ticket == tk:
                        got_step = True
                        if compile_done_evt is None:
                            peer_steps_before_compile_done += 1
                    elif isinstance(ev, c.AuxDone):
                        if ev.ticket == compile_ticket:
                            compile_done_evt = ev
                        elif ev.ticket == plan_ticket:
                            plan_done_evt = ev
                        elif ev.ticket == bad_ticket:
                            bad_done_evt = ev
        peers_elapsed = time.monotonic() - t_peers_start

        deadline = time.monotonic() + 3.0
        while (
            compile_done_evt is None or plan_done_evt is None or bad_done_evt is None
        ) and time.monotonic() < deadline:
            for ev in master.poll_events(timeout_s=0.1):
                if isinstance(ev, c.AuxDone):
                    if ev.ticket == compile_ticket:
                        compile_done_evt = ev
                    elif ev.ticket == plan_ticket:
                        plan_done_evt = ev
                    elif ev.ticket == bad_ticket:
                        bad_done_evt = ev

        assert peer_steps_before_compile_done >= 8, (
            f"15 peers must run uninterrupted during 140ms compile "
            f"(only {peer_steps_before_compile_done}/10 steps completed before AuxDone)"
        )
        assert peers_elapsed < 0.12, f"peers were blocked by compile ({peers_elapsed:.3f}s)"
        assert compile_done_evt is not None
        assert compile_done_evt.items[0].status == p.AuxItemStatus.OK
        assert compile_done_evt.items[0].valid_bytes == 0
        assert compile_done_evt.items[0].flags == 1
        assert plan_done_evt is not None
        assert plan_done_evt.items[0].status == p.AuxItemStatus.OK
        assert plan_done_evt.items[0].valid_bytes == 0
        assert bad_done_evt is not None
        assert bad_done_evt.items[0].status == p.AuxItemStatus.FAILED

        # Cache is now warm: lookup hits GrammarManager cache with 0 extra compiles.
        prev_compiles = gm.compile_calls
        decoded_spec = _decode_constraint(
            _pack_constraint_wire(slow_schema),
            vocab.vocab_size,
            ["json_object", "json_schema", TOOLS_CAPABILITY],
        )
        assert gm.has_cached_constraint(decoded_spec)
        t_hit = time.perf_counter()
        sess = gm.create_session(decoded_spec)
        hit_us = (time.perf_counter() - t_hit) * 1e6
        assert sess is not None and sess.is_host_cursor
        assert gm.compile_calls == prev_compiles
        assert hit_us < 5_000, f"warm cache hit took {hit_us:.1f}us"
    finally:
        master.close()
        t.join(timeout=5)
        gm.close()


def test_steady_state_slow_host_cursor_skip_and_valid_json_e2e():
    """c: Slow host-cursor slot skips asynchronously while 15 peers advance; output is 100% valid JSON."""
    vocab = _make_byte_vocab()
    gm = _SlowableGrammarManager(vocab, compile_delay_s=0.05, prepare_delay_s=0.035)
    engine = _FakeConstraintEngine(vocab, gm, max_seqs=32)
    engine.load_weights()

    schema = {
        "x-slow": True,
        "type": "object",
        "properties": {
            "alpha": {"type": "integer"},
            "active": {"type": "boolean"},
            "nested": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
        "required": ["alpha", "active", "nested"],
        "additionalProperties": False,
    }
    schema_json = json.dumps(schema)
    target_json = b'{"alpha":7,"active":true,"nested":{"value":"ok"}}'
    engine._target_tokens[0] = _greedy_encode(vocab, target_json) + [vocab.eos_id]

    a, b = socket.socketpair()
    coord = EngineCoordinator(engine, SlaveConn(b), poll_interval_s=0.001, spin_us=0)
    t = threading.Thread(target=coord.serve_forever, daemon=True)
    t.start()
    master = _MasterWire(a)
    try:
        _, ext_ids = master.handshake()
        compile_id = ext_ids[("aux", "std.constraint_compile")]
        prepare_id = ext_ids[("aux", "std.constraint_prepare")]
        constraint_ext_id = ext_ids[("generation", "std.constraint")]

        # Phase 1: Admit 15 plain peers (slots 1..15) and start async cold compile for slot 0.
        t0 = master.next_ticket()
        master.send_cmd(
            c.StepSubmit(t0, [_make_acquire(i) for i in range(1, 16)], None)
        )
        assert isinstance(master.poll_events(2.0)[0], c.StepDone)

        compile_tk = master.next_ticket()
        master.send_cmd(
            c.AuxSubmit(
                compile_tk,
                compile_id,
                0,
                [],
                [],
                [c.ArtifactKey(b"c" * 16, b"d" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                _encode_compile_aux_meta(schema_json),
            )
        )

        slot0_compiled = False
        peer_pos = {i: 0 for i in range(1, 16)}
        while not slot0_compiled:
            tk = master.next_ticket()
            batch = _make_decode_batch([(i, peer_pos[i]) for i in range(1, 16)])
            master.send_cmd(c.StepSubmit(tk, [], batch))
            got_step = False
            while not got_step:
                for ev in master.poll_events(2.0):
                    if isinstance(ev, c.StepDone) and ev.ticket == tk:
                        got_step = True
                        for i in range(1, 16):
                            peer_pos[i] += 1
                    elif isinstance(ev, c.AuxDone) and ev.ticket == compile_tk:
                        assert ev.items[0].status == p.AuxItemStatus.OK
                        assert ev.items[0].flags == 1
                        slot0_compiled = True

        # Phase 2: Acquire slot 0 (hits warm cache) and run steady-state Decode with constraint_pending skip.
        acq_op = _make_acquire(0, constraint_ext_id=constraint_ext_id, schema_json=schema_json)
        slot0_pos = 0
        slot0_pending = False
        slot0_done = False
        slot0_tokens: list[int] = []
        pending_prepare_tk: int | None = None
        skipped_steps = 0
        slot0_steps = 0
        first_acquire = True

        while not slot0_done:
            for ev in master.poll_events(0.0):
                if isinstance(ev, c.AuxDone) and ev.ticket == pending_prepare_tk:
                    assert ev.items[0].status == p.AuxItemStatus.OK
                    slot0_pending = False
                    pending_prepare_tk = None

            ops = [acq_op] if first_acquire else []
            first_acquire = False
            pairs = [(i, peer_pos[i]) for i in range(1, 16)]
            if not slot0_pending:
                pairs.insert(0, (0, slot0_pos))
            else:
                skipped_steps += 1

            tk = master.next_ticket()
            master.send_cmd(c.StepSubmit(tk, ops, _make_decode_batch(pairs)))
            got_step = False
            while not got_step:
                for ev in master.poll_events(2.0):
                    if isinstance(ev, c.AuxDone) and ev.ticket == pending_prepare_tk:
                        assert ev.items[0].status == p.AuxItemStatus.OK
                        slot0_pending = False
                        pending_prepare_tk = None
                    elif isinstance(ev, c.StepDone) and ev.ticket == tk:
                        got_step = True
                        for r in ev.results:
                            if r.slot_ref.slot == 0:
                                slot0_steps += 1
                                slot0_pos = r.committed_pos
                                slot0_tokens.extend(r.tokens)
                                if r.finish_reason == p.FinishReason.EOS:
                                    slot0_done = True
                                else:
                                    slot0_pending = True
                                    pending_prepare_tk = master.next_ticket()
                                    pmeta = struct.pack("<IIQ", 0, 1, slot0_pos)
                                    master.send_cmd(
                                        c.AuxSubmit(
                                            pending_prepare_tk,
                                            prepare_id,
                                            0,
                                            [],
                                            [],
                                            [
                                                c.ArtifactKey(
                                                    pmeta,
                                                    b"p" * 32,
                                                    b"\x00" * 16,
                                                    b"\x00" * 16,
                                                )
                                            ],
                                            [],
                                            pmeta,
                                        )
                                    )
                            else:
                                peer_pos[r.slot_ref.slot] = r.committed_pos
            if slot0_pending:
                time.sleep(0.002)

        assert skipped_steps >= slot0_steps * 2, (
            f"expected peers to skip slow slot multiple times per token "
            f"(skipped={skipped_steps}, slot0_steps={slot0_steps})"
        )
        decoded = b"".join(vocab.decoded_tokens[tid] for tid in slot0_tokens if tid != vocab.eos_id)
        parsed = json.loads(decoded.decode("utf-8"))
        assert parsed == {"alpha": 7, "active": True, "nested": {"value": "ok"}}
    finally:
        master.close()
        t.join(timeout=5)
        gm.close()


class _StrictTp4Proxy:
    """4-rank proxy mirroring TpEngineProxy's lockstep broadcast & rank-agreement guard."""

    def __init__(self, engines: list[_FakeConstraintEngine]):
        assert len(engines) == 4
        self._engines = engines
        self._rank0_engine = engines[0]

    @property
    def registry(self):
        return self._rank0_engine.registry

    @property
    def plan(self):
        return self._rank0_engine.plan

    def load_weights(self):
        for e in self._engines:
            e.load_weights()

    def offer(self, session_id):
        off = self._rank0_engine.offer(session_id)
        off["memory"]["ranks"] = [host_memory(r) for r in range(4)]
        for kind in off["kv_kinds"]:
            base_row = dict(kind["ranks"][0])
            kind["ranks"] = [dict(base_row, rank=r) for r in range(4)]
        return off

    def select(self, plan):
        for e in self._engines:
            e.select(plan)

    def prepare_ranks(self, purpose):
        return [e.prepare_rank(purpose) for e in self._engines]

    def on_session_active(self):
        for e in self._engines:
            e.on_session_active()

    def on_session_inactive(self):
        for e in self._engines:
            e.on_session_inactive()

    def bind_region(self, binding, fds):
        self._engines[binding.rank].bind_region(binding, fds)

    def unbind_region(self, region_id):
        for e in self._engines:
            e.unbind_region(region_id)

    def set_output_limit(self, limit):
        for e in self._engines:
            e.set_output_limit(limit)

    def health(self):
        return self._rank0_engine.health()

    def shutdown(self, drain=False):
        for e in self._engines:
            e.shutdown(drain)

    def close(self):
        for e in self._engines:
            e.close()

    def run_batches_raw_pipelined(self, raw_steps, *, tracer=None):
        outs = [e.run_batches_raw_pipelined(raw_steps, tracer=tracer) for e in self._engines]
        for r in range(1, len(outs)):
            assert outs[r] == outs[0], f"TP rank {r} StepDone diverged from rank 0"
        return outs[0]

    def run_aux(self, cmd, cancelled=False):
        replies = [e.run_aux(cmd, cancelled=cancelled) for e in self._engines]
        encoded = [c.encode_ring_message(r) for r in replies]
        assert len(set(encoded)) == 1, f"TP4 AuxDone rank divergence: {replies}"
        return replies[0]


def test_tp4_async_constraint_aux_lockstep_no_deadlock():
    """/C2c TP4: 4-rank non-blocking kick-off + interleaved steps + lockstep finalize."""
    vocab = _make_byte_vocab()
    gms = [
        _SlowableGrammarManager(
            vocab, compile_delay_s=0.06 + 0.015 * r, prepare_delay_s=0.03 + 0.005 * r
        )
        for r in range(4)
    ]
    engines = [_FakeConstraintEngine(vocab, gms[r], rank=r, tp_size=4) for r in range(4)]
    proxy = _StrictTp4Proxy(engines)
    proxy.load_weights()

    a, b = socket.socketpair()
    coord = EngineCoordinator(proxy, SlaveConn(b), poll_interval_s=0.001, spin_us=0)
    t = threading.Thread(target=coord.serve_forever, daemon=True)
    t.start()
    master = _MasterWire(a)
    try:
        _, ext_ids = master.handshake()
        compile_id = ext_ids[("aux", "std.constraint_compile")]
        prepare_id = ext_ids[("aux", "std.constraint_prepare")]
        constraint_ext_id = ext_ids[("generation", "std.constraint")]

        t0 = master.next_ticket()
        master.send_cmd(
            c.StepSubmit(t0, [_make_acquire(i) for i in range(1, 5)], None)
        )
        assert isinstance(master.poll_events(2.0)[0], c.StepDone)

        schema_json = json.dumps(
            {
                "x-slow": True,
                "type": "object",
                "properties": {"alpha": {"type": "integer"}},
                "required": ["alpha"],
                "additionalProperties": False,
            }
        )
        compile_tk = master.next_ticket()
        master.send_cmd(
            c.AuxSubmit(
                compile_tk,
                compile_id,
                0,
                [],
                [],
                [c.ArtifactKey(b"t" * 16, b"p" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                _encode_compile_aux_meta(schema_json),
            )
        )

        steps_before_compile = 0
        compile_done = None
        for step_idx in range(6):
            tk = master.next_ticket()
            batch = _make_decode_batch([(i, step_idx) for i in range(1, 5)])
            master.send_cmd(c.StepSubmit(tk, [], batch))
            got_step = False
            while not got_step:
                for ev in master.poll_events(2.0):
                    if isinstance(ev, c.StepDone) and ev.ticket == tk:
                        got_step = True
                        if compile_done is None:
                            steps_before_compile += 1
                    elif isinstance(ev, c.AuxDone) and ev.ticket == compile_tk:
                        compile_done = ev

        deadline = time.monotonic() + 3.0
        while compile_done is None and time.monotonic() < deadline:
            for ev in master.poll_events(0.1):
                if isinstance(ev, c.AuxDone) and ev.ticket == compile_tk:
                    compile_done = ev

        assert steps_before_compile >= 4
        assert compile_done is not None
        assert compile_done.items[0].status == p.AuxItemStatus.OK
        assert compile_done.items[0].flags == 1

        # Acquire slot 0 on all 4 ranks, advance 1 token, then run async TP4 constraint_prepare.
        tk_s0 = master.next_ticket()
        master.send_cmd(
            c.StepSubmit(
                tk_s0,
                [_make_acquire(0, constraint_ext_id=constraint_ext_id, schema_json=schema_json)],
                _make_decode_batch([(0, 0)]),
            )
        )
        assert isinstance(master.poll_events(2.0)[0], c.StepDone)

        prep_tk = master.next_ticket()
        pmeta = struct.pack("<IIQ", 0, 1, 1)
        master.send_cmd(
            c.AuxSubmit(
                prep_tk,
                prepare_id,
                0,
                [],
                [],
                [c.ArtifactKey(pmeta, b"q" * 32, b"\x00" * 16, b"\x00" * 16)],
                [],
                pmeta,
            )
        )
        prep_done = None
        for step_idx in range(6, 9):
            tk = master.next_ticket()
            batch = _make_decode_batch([(i, step_idx) for i in range(1, 5)])
            master.send_cmd(c.StepSubmit(tk, [], batch))
            got_step = False
            while not got_step:
                for ev in master.poll_events(2.0):
                    if isinstance(ev, c.StepDone) and ev.ticket == tk:
                        got_step = True
                    elif isinstance(ev, c.AuxDone) and ev.ticket == prep_tk:
                        prep_done = ev
        deadline = time.monotonic() + 3.0
        while prep_done is None and time.monotonic() < deadline:
            for ev in master.poll_events(0.1):
                if isinstance(ev, c.AuxDone) and ev.ticket == prep_tk:
                    prep_done = ev
        assert prep_done is not None
        assert prep_done.items[0].status == p.AuxItemStatus.OK
        for r in range(1, 4):
            assert engines[r].step_member_history == engines[0].step_member_history
    finally:
        master.close()
        t.join(timeout=5)
        for gm in gms:
            gm.close()


def test_warming_a_pending_schema_leaves_a_worker_for_other_schemas():
    started = threading.Event()
    release = threading.Event()

    class GatedManager(_SlowableGrammarManager):
        def _compile(self, kind, payload):
            if payload == '{"type":"string"}':
                started.set()
                assert release.wait(10)
            return super()._compile(kind, payload)

    gm = GatedManager(_make_byte_vocab())
    try:
        spec = {"type": "json_schema", "payload": '{"type":"string"}'}
        slow = gm.prefetch_constraint_warm_status(spec)
        assert started.wait(2)
        duplicate = gm.prefetch_constraint_warm_status(spec)
        fast = gm.prefetch_constraint_warm_status(
            {"type": "json_schema", "payload": '{"x-device-plan":true}'}
        )
        assert isinstance(fast.result(timeout=2)[0], Plan)
        release.set()
        assert slow.result(timeout=2)[0] is duplicate.result(timeout=2)[0]
        assert gm.compile_calls == 2
    finally:
        release.set()
        gm.close()


def test_replay_warmup_shares_work_but_not_cancellation_or_activation():
    started = threading.Event()
    release = threading.Event()
    calls = []

    class Program:
        memory_size_bytes = 1024

        def warm_initial_mask(self, replay):
            calls.append(replay)
            if replay == (1,):
                started.set()
                assert release.wait(10)
            return True

    class Manager(GrammarManager):
        def _compile(self, kind, payload):
            return Program()

    manager = Manager(_make_byte_vocab())
    try:
        spec = {"type": "json_schema", "payload": "{}"}
        first = manager.prefetch_constraint_warm_status(spec, [1])
        assert started.wait(5)
        second = manager.prefetch_constraint_warm_status(spec, [1])
        triggered = manager.prefetch_constraint_warm_status(
            dict(spec, activation=sc.CONSTRAINT_ACTIVATION_TRIGGERED), [1]
        )
        assert first.cancel()
        assert manager.prefetch_constraint_warm_status(spec, [2]).result(5)[1]
        release.set()
        assert second.result(5)[1]
        assert not triggered.result(5)[1]
        assert calls == [(1,), (2,)]
    finally:
        release.set()
        manager.close()


def test_warm_cached_program_while_cold_compile_pool_is_full(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    class Manager(_SlowableGrammarManager):
        def _compile(self, kind, payload):
            if payload == '{"type":"boolean"}':
                started.set()
                assert release.wait(5)
            return super()._compile(kind, payload)

    monkeypatch.setenv("KEEL_GRAMMAR_COMPILE_WORKERS", "1")
    manager = Manager(_make_byte_vocab())
    try:
        cached = dict(type="json_schema", payload='{"type":"string"}')
        program = manager.prefetch_constraint(cached).result(5)
        cold = manager.prefetch_constraint(dict(type="json_schema", payload='{"type":"boolean"}'))
        assert started.wait(3)
        warmed = manager.prefetch_constraint_warm_status(cached)
        assert warmed.result(2)[0] is program
        assert not cold.done()
    finally:
        release.set()
        manager.close()


def test_lease_budget_includes_native_replay_masks(monkeypatch):
    vocab = _make_byte_vocab()
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
    program = _compile_program(vocab, schema, use_native=True)
    spec = dict(type="json_schema", payload=json.dumps(schema))
    size = GrammarManager._entry_size(GrammarManager._compile_key(spec), program)
    monkeypatch.setenv("KEEL_GRAMMAR_LEASE_BYTES", str(size))

    class Manager(GrammarManager):
        def _compile(self, kind, payload):
            return program

    manager = Manager(vocab)
    try:
        with pytest.raises(RuntimeError, match="lease capacity"):
            manager.prefetch_constraint_warm_status(spec, [123]).result(5)
        assert manager._lease_bytes == 0
    finally:
        manager.close()


def test_distinct_const_programs_and_same_key_sessions_are_isolated():
    manager = GrammarManager(_make_byte_vocab(), cache_capacity=1)
    try:
        specs = [
            dict(type="json_schema", payload=json.dumps({
                "type": "object", "properties": {"x": {"const": value}},
                "required": ["x"], "additionalProperties": False,
            }))
            for value in ("a", "b")
        ]
        jobs = [manager.prefetch_constraint_warm_status(spec) for spec in specs]
        for job in jobs:
            job.result(5)
        a, b, other = (manager.create_session(specs[i]) for i in (0, 1, 0))
        for tok in b'{"x":"':
            assert a.accept_token(tok) and b.accept_token(tok)
        assert not a.accept_token(ord("b"))
        assert not b.accept_token(ord("a"))
        assert a.accept_token(ord("a")) and b.accept_token(ord("b"))
        assert other.accept_token(ord("{"))
    finally:
        manager.close()


@pytest.mark.parametrize("disconnect", [False, True])
def test_pending_replica_ack_fails_on_shutdown_or_disconnect(disconnect):
    from multiprocessing.connection import Pipe

    from vllm.keel.runtime.tp_worker import _ReplicaCompiler

    parent, peer = Pipe()
    compiler = _ReplicaCompiler(parent)
    try:
        pending = compiler.submit(b"schema")
        assert peer.poll(5) and peer.recv_bytes().endswith(b"schema")
        if disconnect:
            peer.close()
        else:
            compiler.close()
        with pytest.raises(BrokenPipeError):
            pending.result(5)
        with pytest.raises(BrokenPipeError):
            compiler.submit(b"next")
    finally:
        compiler.close()
        peer.close()


def test_compiled_leases_survive_lru_pressure_without_sharing_cursors():
    vocab = _make_byte_vocab(align=128)
    first = dict(
        type="json_schema",
        payload=json.dumps({
            "type": "object", "properties": {"a": {"type": "boolean"}},
            "additionalProperties": False,
        }),
    )
    other = dict(type="json_schema", payload='{"type":"boolean"}')
    owner = GrammarManager(vocab, cache_capacity=1)
    peer = GrammarManager(vocab, cache_capacity=1)
    try:
        program, _ = owner.prefetch_constraint_warm_status(first).result(5)
        replica = peer.prefetch_device_plan(first).result(5)
        owner.prefetch_constraint_warm_status(other).result(5)
        peer.prefetch_device_plan(other).result(5)
        a = owner.create_session(first)
        b = peer.try_create_device_plan_session(first)
        assert a.device_plan()[0] is program
        assert b.device_plan()[0] is replica
        before = b.device_plan()
        assert a.accept_token(ord("{"))
        assert a.device_plan()[1:] != before[1:]
        assert b.device_plan() == before
        assert owner.create_session(other).accept_token(ord("t"))
        assert not b.accept_token(ord("t"))
    finally:
        owner.close()
        peer.close()


def test_replica_hint_overlaps_bind_and_never_compiles_host_matchers():
    vocab = _make_byte_vocab(align=128)
    started = threading.Event()
    release = threading.Event()
    calls = []

    class Manager(GrammarManager):
        def _compile_device_plan(self, kind, payload):
            calls.append(threading.get_ident())
            started.set()
            assert release.wait(10)
            return super()._compile_device_plan(kind, payload)

    gm = Manager(vocab)
    owner = SharedGrammarArena.create_owner(2, 1, vocab.vocab_size, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    engine = _FakeConstraintEngine(vocab, gm, rank=1, tp_size=2)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        engine.slots.bind_grammar_arena(peer)
        raw = _pack_constraint_wire('{"type":"object"}')
        spec = _decode_constraint(raw, vocab.vocab_size, ["json_schema"])
        job = engine.prefetch_replica(raw)
        assert started.wait(5)
        assert engine.prefetch_replica(raw) is job
        release.set()
        plan = job.result(5)
        assert isinstance(plan, Plan)
        assert gm.try_create_device_plan_session(spec).device_plan()[0] is plan
        assert engine.prefetch_replica(raw) is None
        bad = dict(spec, payload="{invalid")
        assert gm.prefetch_device_plan(bad).result(5) is None
        assert gm.try_create_device_plan_session(bad) is None
        assert len(calls) == 2 and threading.get_ident() not in calls
    finally:
        release.set()
        engine.shutdown(False)
        peer.close()
        owner.close()
        gm.close()


def test_owner_cache_hit_waits_for_replica_before_acquire():
    from multiprocessing.connection import Pipe

    from vllm.keel.runtime.grammar import HybridGrammarSlots
    from vllm.keel.runtime.tp_worker import _ReplicaCompiler, _serve_replica_compiles

    started = threading.Event()
    release = threading.Event()

    class PeerManager(GrammarManager):
        def _probe_plan(self, key):
            assert threading.current_thread() is not threading.main_thread()
            started.set()
            assert release.wait(5)
            return super()._probe_plan(key)

    vocab = _make_byte_vocab(align=128)
    owner = GrammarManager(vocab)
    peer = PeerManager(vocab)
    arena = SharedGrammarArena.create_owner(2, 1, vocab.vocab_size, pin_memory=False)
    replica = SharedGrammarArena.attach_follower(arena.spec, 1, pin_memory=False)
    engines = [
        _FakeConstraintEngine(vocab, manager, rank=rank, tp_size=2)
        for rank, manager in enumerate((owner, peer))
    ]
    engines[1].slots = HybridGrammarSlots(32)
    for engine, shared in zip(engines, (arena, replica), strict=True):
        engine.select(_make_plan(engine.offer([1] * 16)))
        engine.slots.bind_grammar_arena(shared)
    parent, child = Pipe()
    compiler = _ReplicaCompiler(parent)
    reader = threading.Thread(target=_serve_replica_compiles, args=(engines[1], child))
    reader.start()
    try:
        schema = engines[0].registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        meta = _encode_compile_aux_meta('{"type":"object"}')
        cmd = c.AuxSubmit(1, schema, 0, [], [], [key], [], meta)
        spec = _decode_constraint(meta[8:], vocab.vocab_size, ["json_schema"])
        owner.prefetch_constraint_warm_status(spec).result(5)
        receipt = engines[0].submit_aux_async(
            cmd, replica_submit=lambda raw: [compiler.submit(raw)]
        )
        assert started.wait(3)
        assert not receipt.done()
        release.set()
        assert receipt.result(5).items[0].status == p.AuxItemStatus.OK
        acquire = _make_acquire(
            0, constraint_ext_id=engines[1].registry.ids["generation", "std.constraint"],
            schema_json='{"type":"object"}',
        )
        start = time.thread_time_ns()
        engines[1].run_batch(c.StepSubmit(2, [acquire]))
        assert time.thread_time_ns() - start < 1_000_000
        assert engines[1].slots.require(acquire.slot_ref).grammar_matcher.device_plan()
    finally:
        release.set()
        compiler.close()
        reader.join(5)
        assert not reader.is_alive()
        replica.close()
        arena.close()
        owner.close()
        peer.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_broadcast_compile_failure_is_request_local(tmp_path, monkeypatch, cancel):
    import os

    (tmp_path / "sitecustomize.py").write_text(
        """
import os
import socket
from tests.keel.constraints.test_async_compile import (
    _FakeConstraintEngine, _make_byte_vocab, GrammarManager,
)
from vllm.keel.models.registry import register_engine

class PeerManager(GrammarManager):
    def _compile(self, kind, payload):
        with socket.create_connection(("127.0.0.1", int(os.environ["TEST_GATE"])), 10) as s:
            assert s.recv(1) == b"x"
        return super()._compile(kind, payload)

def peer(*, rank, tp_size, **kwargs):
    if rank and "TEST_GATE" not in os.environ:
        os.environ["KEEL_GRAMMAR_LEASE_BYTES"] = "1"
    vocab = _make_byte_vocab()
    cls = PeerManager if rank and "TEST_GATE" in os.environ else GrammarManager
    return _FakeConstraintEngine(vocab, cls(vocab), rank=rank, tp_size=tp_size)

register_engine("lease_peer", peer)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    if cancel:
        gate = socket.create_server(("127.0.0.1", 0))
        gate.settimeout(10)
        monkeypatch.setenv("TEST_GATE", str(gate.getsockname()[1]))
    proxy = TpEngineProxy("lease_peer", 2, in_process_rank0=False, use_shm=False)
    try:
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        meta = _encode_compile_aux_meta('{"type":"object"}')
        if cancel:
            a, b = socket.socketpair()
            coord = EngineCoordinator(proxy, SlaveConn(b), spin_us=0)
            thread = threading.Thread(target=coord.serve_forever, daemon=True)
            thread.start()
            master = _MasterWire(a)
            try:
                _, ids = master.handshake()
                schema = ids["aux", "std.constraint_compile"]
                master.send_cmd(c.AuxSubmit(1, schema, 0, [], [], [key], [], meta))
                with gate.accept()[0] as peer:
                    try:
                        master.send_cmd(c.AuxCancel(1, p.CancelReason.DRAIN))
                        events = master.poll_events(2)
                        assert [(e.ticket, e.items[0].status) for e in events] == [
                            (1, p.AuxItemStatus.CANCELLED)
                        ]
                    finally:
                        peer.sendall(b"x")
                master.send_cmd(c.AuxSubmit(2, schema, 0, [], [], [key], [], meta))
                assert [(e.ticket, e.items[0].status) for e in master.poll_events(5)] == [
                    (2, p.AuxItemStatus.OK)
                ]
            finally:
                gate.close()
                master.close()
                thread.join(5)
            return
        proxy.select(_make_plan(proxy.offer(_NONCE)))
        schema = proxy.registry.ids["aux", "std.constraint_compile"]
        cmd = c.AuxSubmit(1, schema, 0, [], [], [key], [], meta)
        result = proxy.run_aux(cmd)
        assert result.items[0].status == p.AuxItemStatus.FAILED
        assert result.ticket == cmd.ticket and result.readers_released
        proxy.health()
    finally:
        proxy.shutdown(drain=False)


def test_replica_compile_preserves_owner_receipts(tmp_path, monkeypatch):
    import os

    (tmp_path / "sitecustomize.py").write_text(
        """
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import register_engine
from vllm.keel.runtime.grammar import GrammarManager
from vllm.keel.runtime.extensions import _decode_constraint
from tests.keel.helpers.constraints import byte_vocab

class Peer(DummyModelEngine):
    def prefetch_replica(self, raw):
        if not hasattr(self, "manager"):
            self.manager = GrammarManager(byte_vocab())
        spec = _decode_constraint(raw, self.manager.vocab_size, ["json_schema"])
        return self.manager.prefetch_device_plan(spec)

register_engine("compile_peer", Peer.from_kwargs)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    vocab = _make_byte_vocab(align=128)
    gm = GrammarManager(vocab)
    engine = _FakeConstraintEngine(vocab, gm, rank=0, tp_size=2)
    engine.select(_make_plan(engine.offer([1] * 16)))
    arena = SharedGrammarArena.create_owner(2, 1, vocab.vocab_size, pin_memory=False)
    engine.slots.bind_grammar_arena(arena)
    proxy = TpEngineProxy(
        "compile_peer", 2, in_process_rank0=True, direct_engine=engine,
        use_shm=True,
    )
    try:
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        meta = _encode_compile_aux_meta('{"type":"object"}', (123,))
        proxy.health()
        for ticket in (1, 2):
            cmd = c.AuxSubmit(ticket, schema, 0, [], [], [key], [], meta)
            receipt = proxy.submit_aux_async(cmd)
            done = receipt.result(5)
            assert done.ticket == ticket
            assert done.items[0].status == p.AuxItemStatus.OK
    finally:
        proxy.shutdown(drain=False)
        arena.close()
        gm.close()


def test_cancelled_compile_retires_ticket_while_another_waiter_keeps_compiling():
    started = threading.Event()
    release = threading.Event()

    class GatedManager(_SlowableGrammarManager):
        def _compile(self, kind, payload):
            started.set()
            assert release.wait(10)
            return super()._compile(kind, payload)

    vocab = _make_byte_vocab()
    gm = GatedManager(vocab)
    engine = _FakeConstraintEngine(vocab, gm)
    engine.load_weights()
    a, b = socket.socketpair()
    coord = EngineCoordinator(engine, SlaveConn(b), poll_interval_s=0.001, spin_us=0)
    thread = threading.Thread(target=coord.serve_forever, daemon=True)
    thread.start()
    master = _MasterWire(a)
    try:
        _, ids = master.handshake()
        schema = ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        for _ in range(2):
            master.send_cmd(
                c.AuxSubmit(
                    master.next_ticket(), schema, 0, [], [], [key], [],
                    _encode_compile_aux_meta('{"type":"string"}'),
                )
            )
        assert started.wait(2)
        master.send_cmd(c.AuxCancel(1, p.CancelReason.DRAIN))
        cancelled = master.poll_events(timeout_s=2)
        assert [(e.ticket, e.items[0].status) for e in cancelled] == [
            (1, p.AuxItemStatus.CANCELLED)
        ]
        release.set()
        done = master.poll_events(timeout_s=2)
        assert [(e.ticket, e.items[0].status) for e in done] == [
            (2, p.AuxItemStatus.OK)
        ]
        assert gm.compile_calls == 1
    finally:
        release.set()
        master.close()
        thread.join(timeout=5)
        gm.close()


def test_tp_proxy_shared_grammar_owner_exposes_rank0_submit_aux_async():
    """Shared-grammar Rank 0 runs constraint aux locally without TP UDS broadcast."""
    from types import SimpleNamespace

    from vllm.keel.runtime.tp_worker import TpEngineProxy

    proxy = TpEngineProxy.__new__(TpEngineProxy)
    proxy._direct = None
    rank0_fn = lambda _cmd: None
    proxy._rank0_engine = SimpleNamespace(
        _is_shared_grammar_owner=lambda: True,
        submit_aux_async=rank0_fn,
    )
    assert proxy.submit_aux_async is rank0_fn

    proxy._rank0_engine = SimpleNamespace(
        _is_shared_grammar_owner=lambda: False,
        submit_aux_async=rank0_fn,
    )
    assert proxy.submit_aux_async is None


def test_failed_replica_compile_cannot_publish_success_during_pending_step(tmp_path, monkeypatch):
    import os

    (tmp_path / "sitecustomize.py").write_text(
        """
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.models.registry import register_engine

class Peer(DummyModelEngine):
    def prefetch_replica(self, raw):
        if self.rank == 2:
            raise RuntimeError("replica enqueue failed")

    def submit_pipelined_steps_raw_no_encode(self, raw):
        return None

register_engine("hint_peer", Peer.from_kwargs)
"""
    )

    class Owner(_FakeConstraintEngine):
        waiting = False

        def submit_pipelined_steps_raw(self, raw):
            self.waiting = True
            return []

        def has_pending_step(self):
            return self.waiting

    monkeypatch.setenv("PYTHONPATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("KEEL_TP_SWMR_DEFERRED_CONFIRM", "1")
    monkeypatch.setenv("KEEL_TP_VERIFY_DIGEST", "0")
    vocab = _make_byte_vocab(align=128)
    gm = GrammarManager(vocab)
    engine = Owner(vocab, gm, rank=0, tp_size=3)
    engine.select(_make_plan(engine.offer([1] * 16)))
    arena = SharedGrammarArena.create_owner(3, 1, 384, pin_memory=False)
    engine.slots.bind_grammar_arena(arena)
    proxy = TpEngineProxy(
        "hint_peer", 3, in_process_rank0=True, direct_engine=engine,
        use_shm=True, rpc_timeout_s=30,
    )
    try:
        step = c.encode_step_submit(c.StepSubmit(1, [c.ReleaseOp(c.SlotRef(0, 1))]))
        assert proxy.submit_pipelined_steps_raw([step]) == []
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        cmd = c.AuxSubmit(
            2, schema, 0, [], [], [key], [], _encode_compile_aux_meta('{"type":"object"}')
        )
        receipt = proxy.submit_aux_async(cmd)
        assert receipt.result(10).items[0].status == p.AuxItemStatus.FAILED
        assert proxy.has_pending_step()
    finally:
        proxy.shutdown(drain=False)
        arena.close()
        gm.close()


def test_replica_digest_checks_transitions_and_masks():
    vocab = _make_byte_vocab(align=128)
    gm = GrammarManager(vocab)
    try:
        spec = {"type": "json_schema", "payload": '{"type":"object"}'}
        from tests.keel.helpers.constraints import NameManager, names

        a = gm.try_create_device_plan_session(spec)
        b = gm.create_session(spec)
        digest = gm.plan_digest(a.device_plan()[0])
        assert digest == gm.plan_digest(b.device_plan()[0])
        other = NameManager()
        try:
            left = other.create_session(names("ab"))
            right = other.create_session(names("ac"))
            assert other.plan_digest(left.device_plan()[0]) != other.plan_digest(
                right.device_plan()[0]
            )
        finally:
            other.close()
    finally:
        gm.close()


@pytest.mark.parametrize("blocked", ["owner", "peer"])
def test_compile_deadline_rejects_only_waiting_ticket(monkeypatch, blocked):
    monkeypatch.setenv("KEEL_GRAMMAR_COMPILE_TIMEOUT_MS", "300")
    entered = threading.Event()
    release = threading.Event()
    peer = Future()

    class Manager(GrammarManager):
        def _compile(self, kind, payload):
            if blocked == "owner" and payload == "{}":
                entered.set()
                assert release.wait(5)
            return super()._compile(kind, payload)

    vocab = _make_byte_vocab()
    gm = Manager(vocab)
    engine = _FakeConstraintEngine(vocab, gm)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))

        def command(ticket, payload):
            return c.AuxSubmit(
                ticket, schema, 0, [], [], [key], [], _encode_compile_aux_meta(payload)
            )

        healthy = '{"type":"object"}'
        gm.prefetch_constraint_warm_status(
            dict(type="json_schema", payload=healthy)
        ).result(5)
        slow = engine.submit_aux_async(
            command(1, "{}"),
            replica_submit=(lambda raw: [peer]) if blocked == "peer" else None,
        )
        if blocked == "owner":
            assert entered.wait(2)
        fast = engine.submit_aux_async(command(2, healthy)).result(1)
        assert fast.items[0].status == p.AuxItemStatus.OK
        result = slow.result(2)
        assert result.ticket == 1 and result.readers_released
        assert result.items[0].status == p.AuxItemStatus.FAILED
        assert result.items[0].fault_code == sc.FAULT_CODE_INVALID_ARGUMENT
        peer.set_result(None)
        release.set()
        after = engine.submit_aux_async(command(3, healthy)).result(1)
        assert after.items == fast.items
    finally:
        release.set()
        engine.shutdown(False)
        gm.close()


def test_unleased_rank_rejects_only_its_acquire_before_slot_installation(caplog):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from vllm.keel.runtime.grammar import HybridGrammarSlots
    from vllm.keel.runtime.step import StepEngine

    class Engine(_FakeConstraintEngine):
        workspace = None
        flush_ops = StepEngine.flush_ops
        run_batch = StepEngine.run_batch

    with ExitStack() as stack:
        vocab = _make_byte_vocab(align=128)
        owner = SharedGrammarArena.create_owner(
            4, 2, vocab.vocab_size, pin_memory=False
        )
        stack.callback(owner.close)
        engines = []
        payload = '{"type":"object"}'
        spec = dict(type="json_schema", payload=payload)
        for rank in range(4):
            arena = owner
            if rank:
                arena = SharedGrammarArena.attach_follower(
                    owner.spec, rank, pin_memory=False
                )
                stack.callback(arena.close)
            gm = GrammarManager(vocab)
            stack.callback(gm.close)
            engine = Engine(vocab, gm, rank=rank, tp_size=4)
            engine.select(_make_plan(engine.offer([1] * 16)))
            engine.slots = HybridGrammarSlots(32)
            engine.slots.bind_grammar_arena(arena)
            engines.append(engine)
            if rank == 0:
                gm.prefetch_constraint_warm_status(spec).result(5)
            elif rank != 2:
                gm.prefetch_device_plan(spec).result(5)

        ext = engines[0].registry.ids["generation", "std.constraint"]
        first = _make_acquire(0, constraint_ext_id=ext, schema_json=payload)
        mixed = c.StepSubmit(1, [first, _make_acquire(1, gen=2)])
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
        jobs = [pool.submit(engine.run_batch, mixed) for engine in engines]
        for engine, job in zip(engines, jobs, strict=True):
            failed, healthy = job.result(5).op_statuses
            assert failed.status == p.OpStatusKind.FAILED
            assert failed.fault_code == sc.FAULT_CODE_INVALID_ARGUMENT
            assert healthy.status == p.OpStatusKind.OK
            assert engine.slots.get(0) is None and engine.slots.get(1) is not None

        assert "reason=lease_missing" in caplog.text
        assert "reason=tp_disagreement" in caplog.text
        assert payload not in caplog.text
        engines[2]._ensure_grammar_manager().prefetch_device_plan(spec).result(5)
        retry = _make_acquire(0, gen=3, constraint_ext_id=ext, schema_json=payload)
        jobs = [pool.submit(e.run_batch, c.StepSubmit(2, [retry])) for e in engines]
        for job in jobs:
            assert job.result(5).op_statuses[0].status == p.OpStatusKind.OK


def test_excessive_tool_and_schema_complexity_fail_without_fallback():
    from tests.keel.helpers.grammar import constraint

    vocab = _make_byte_vocab()
    gm = GrammarManager(vocab)
    engine = _FakeConstraintEngine(vocab, gm)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        tools = [
            dict(name=f"f{i}", custom=False, schema=None) for i in range(1025)
        ]
        payload = json.dumps(dict(tools=tools, parallel=False, prefilled=False))
        deep = '{"items":' * 70 + '{}' + '}' * 70
        for ticket, raw in enumerate(
            [
                constraint(6, payload.encode(), fallback=1),
                constraint(2, deep.encode(), fallback=1),
                constraint(2, b'{"enum":[' + b'0,' * 1100 + b'1]}', fallback=1),
                constraint(2, b'{"type":"integer"}'),
            ],
            1,
        ):
            cmd = c.AuxSubmit(ticket, schema, 0, [], [], [key], [], bytes(8) + raw)
            result = engine.submit_aux_async(cmd).result(5)
            assert result.ticket == ticket and result.readers_released
            if ticket < 4:
                assert result.items[0].status == p.AuxItemStatus.FAILED
                assert result.items[0].fault_code == sc.FAULT_CODE_INVALID_ARGUMENT
            else:
                assert result.items[0].status == p.AuxItemStatus.OK
    finally:
        engine.shutdown(False)
        gm.close()


@pytest.mark.parametrize("failure", ["hang", "exit", "startup"])
def test_xgrammar_worker_is_reaped_and_cannot_publish_fallback(
    monkeypatch, tmp_path, failure
):
    import os

    import xgrammar  # noqa: F401  # Load the real tokenizer in the parent.

    from vllm.keel.runtime.compile_budget import CompileLimit

    # Substitute the external compiler only in the isolated interpreter.
    pid_file = tmp_path / "worker.pid"
    (tmp_path / "xgrammar.py").write_text(
        f"""
import os
import signal
from pathlib import Path

class TokenizerInfo:
    @staticmethod
    def deserialize_json(data):
        Path({str(pid_file)!r}).write_text(str(os.getpid()))
        if {failure!r} == "hang":
            signal.pause()
        if {failure!r} == "startup":
            os._exit(2)
        os._exit(9)
"""
    )
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("KEEL_GRAMMAR_COMPILE_TIMEOUT_MS", "1000")
    gm = GrammarManager(_make_byte_vocab())
    healthy = dict(type="json_object")
    spec = dict(type="regex", payload="abc", fallback=healthy)
    try:
        with pytest.raises(CompileLimit):
            gm.prefetch_constraint(spec).result(5)
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
        assert not gm.has_cached_constraint(spec)
        assert gm.create_session(healthy).accept_token(ord("{"))
    finally:
        gm.close()


def test_group_deadline_fences_late_replica_receipt(monkeypatch):
    from vllm.keel.runtime.tp_worker import _GroupCompile

    monkeypatch.setenv("KEEL_GRAMMAR_COMPILE_TIMEOUT_MS", "50")
    key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
    cmd = c.AuxSubmit(4, 1, 0, [], [], [key], [], _encode_compile_aux_meta("{}"))
    local, peer = Future(), Future()
    local.set_result(0)
    pending = _GroupCompile(cmd, [local, peer])
    failed = pending.result(timeout=2)
    assert failed.readers_released and failed.items[0].status == p.AuxItemStatus.FAILED
    peer.set_result(None)
    assert pending.result() is failed
    fresh = _GroupCompile(cmd, [local, peer]).result(2)
    assert fresh.items[0].status == p.AuxItemStatus.OK


def test_compact_tool_reference_tree_exceeds_expansion_budget():
    from vllm.keel.runtime.compile_budget import CompileLimit

    definitions = {"0": {"type": "boolean"}}
    for i in range(1, 18):
        child = {"$ref": f"#/$defs/{i - 1}"}
        definitions[str(i)] = {
            "type": "object",
            "properties": {"left": child, "right": child},
            "additionalProperties": False,
        }
    schema = {**definitions["17"], "$defs": definitions}
    tool = dict(name="tree", custom=False, schema=schema)
    payload = json.dumps(dict(tools=[tool], parallel=False, prefilled=False))
    spec = dict(type="deepseek_v41_tools", payload=payload)
    gm = GrammarManager(_make_byte_vocab())
    try:
        with pytest.raises(CompileLimit, match="expansion"):
            gm.prefetch_constraint_warm_status(spec).result(5)
        assert not gm.has_cached_constraint(spec)
    finally:
        gm.close()


@pytest.mark.parametrize("complexity", ["references", "oneOf"])
def test_schema_work_limit_cannot_select_fallback(complexity):
    from vllm.keel.runtime.compile_budget import CompileLimit

    if complexity == "references":
        defs = {"0": {"type": "string"}}
        for i in range(1, 100):
            defs[str(i)] = {"$ref": f"#/$defs/{i - 1}"}
        schema = {"$defs": defs, "$ref": "#/$defs/99"}
    else:
        schema = {
            "oneOf": [
                {"enum": list(range(i, i + 1024))} for i in range(0, 4096, 1024)
            ]
        }
    spec = dict(
        type="json_schema",
        payload=json.dumps(schema),
        fallback=dict(type="json_object"),
    )
    gm = GrammarManager(_make_byte_vocab())
    try:
        with pytest.raises(CompileLimit):
            gm.prefetch_constraint_warm_status(spec).result(5)
        assert not gm.has_cached_constraint(spec)
    finally:
        gm.close()


def test_open_tool_key_charges_token_fanout_on_owner_and_replica(caplog):
    """A short key can revisit a broad token subtree at every byte."""
    from vllm.keel.runtime.compile_budget import CompileLimit

    vocab = _make_byte_vocab(extra=[f" word{i}".encode() for i in range(1024)])
    text = {"type": "string"}
    mapping = {"properties": {" " * 210: text}, "additionalProperties": text}
    schema = {"properties": {"x": mapping}, "additionalProperties": False}
    tool = dict(name="private_name", custom=False, schema=schema)
    payload = dict(tools=[tool], parallel=True, prefilled=False)
    spec = dict(
        type="deepseek_v41_tools",
        payload=json.dumps(payload),
        fallback=dict(type="json_object"),
    )
    gm = GrammarManager(vocab)
    try:
        for submit in (gm.prefetch_constraint_warm_status, gm.prefetch_device_plan):
            with pytest.raises(CompileLimit, match="expansion"):
                submit(spec).result(timeout=3)
            assert not gm.has_cached_constraint(spec)
        assert "stage=trie" in caplog.text
        assert "private_name" not in caplog.text
        tool["schema"] = None
        good = dict(spec, payload=json.dumps(payload))
        assert isinstance(gm.prefetch_constraint(good).result(3), Plan)
    finally:
        gm.close()


def test_stopped_tool_compiler_is_reaped_and_next_tool_can_bind():
    import signal

    from tests.keel.helpers.constraints import names
    from vllm.keel.models.deepseek_v41.tool_compiler import _compiler
    from vllm.keel.runtime.compile_budget import CompileLimit

    vocab = _make_byte_vocab()
    gm = GrammarManager(vocab)
    try:
        gm.warmup()
        gm.finish_warmup()
        child = _compiler(vocab).process
        child.send_signal(signal.SIGSTOP)
        spec = names("stalled", fallback=dict(type="json_object"))
        pending = gm.prefetch_constraint_warm_status(spec)
        assert gm.create_session(dict(type="json_object")).accept_token(ord("{"))
        with pytest.raises(CompileLimit):
            pending.result(timeout=3)
        assert child.poll() == -signal.SIGKILL
        assert not gm.has_cached_constraint(spec)
        assert isinstance(gm.prefetch_constraint(names("ready")).result(3), Plan)
    finally:
        gm.close()


@pytest.mark.parametrize("schema", [{"type": "integer"}, {"properties": {"x": True}}])
def test_tool_validation_error_preserves_explicit_schema_fallback(schema):
    gm = GrammarManager(_make_byte_vocab())
    try:
        spec = dict(
            type="deepseek_v41_tools",
            payload='{"tools":[]}',
            fallback=dict(type="json_schema", payload=json.dumps(schema)),
        )
        session = gm.create_session(spec)
        assert session.accept_token(ord("1" if "type" in schema else "{"))
    finally:
        gm.close()


def _pool_program(vocab, declaration):
    from io import BytesIO

    from vllm.keel.models.deepseek_v41.schema_plan import CONSTRAINT_PLUGINS
    from vllm.keel.runtime.constraint_pool import serve

    worker = GrammarManager(vocab)
    writer = BytesIO()
    reader = BytesIO(
        struct.pack("<I", 1) + b"?" + struct.pack("<I", len(declaration)) + declaration
    )
    try:
        serve(worker, CONSTRAINT_PLUGINS, reader, writer, ready=True)
    finally:
        worker.close()
    result = writer.getvalue()
    assert result[:8] == b"KCP1" + bytes(4)
    assert struct.unpack_from("<I", result, 8)[0] == len(result) - 12 > 0
    return result[12:]


def _pooled_submit(engine, server, body, declaration, *, ticket=1, replicas=None):
    source = b"KCP1" + hashlib.sha256(body).digest() + server.getsockname()[1:]
    schema = engine.registry.ids["aux", "std.constraint_compile"]
    key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
    meta = struct.pack("<II", 0, len(source)) + source + declaration
    cmd = c.AuxSubmit(ticket, schema, 0, [], [], [key], [], meta)
    return engine.submit_aux_async(cmd, replica_submit=replicas)


def _pool_reply(server, body, response):
    with server.accept()[0] as peer:
        peer.settimeout(5)
        assert peer.recv(32, socket.MSG_WAITALL) == hashlib.sha256(body).digest()
        peer.sendall(response)


def test_precompiled_plan_shared_tp4_waits_for_every_rank_without_compiling():
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from vllm.keel.runtime.grammar import HybridGrammarSlots
    from vllm.keel.runtime.step import StepEngine

    class Engine(_FakeConstraintEngine):
        workspace = None
        flush_ops = StepEngine.flush_ops
        run_batch = StepEngine.run_batch

    class Consumer(GrammarManager):
        def _compile_language(self, *args, **kwargs):
            raise AssertionError("unexpected compilation at the consumer")

    with ExitStack() as stack:
        vocab = _make_byte_vocab(align=128)
        primary = SharedGrammarArena.create_owner(
            4, 2, vocab.vocab_size, pin_memory=False
        )
        stack.callback(primary.close)
        engines = []
        payload = '{"type":"object"}'
        declaration = _pack_constraint_wire(payload)
        body = _pool_program(vocab, declaration)
        for rank in range(4):
            arena = primary
            if rank:
                arena = SharedGrammarArena.attach_follower(
                    primary.spec, rank, pin_memory=False
                )
                stack.callback(arena.close)
            manager = Consumer(vocab)
            stack.callback(manager.close)
            engine = Engine(vocab, manager, rank=rank, tp_size=4)
            plan = _make_plan(engine.offer([1] * 16))
            plan["generation"]["supports_constraints"].append("compiled_v1")
            engine.select(plan)
            engine.slots = HybridGrammarSlots(32)
            engine.slots.bind_grammar_arena(arena)
            engines.append(engine)

        server = stack.enter_context(socket.socket(socket.AF_UNIX))
        server.bind("")
        server.listen()
        server.settimeout(5)

        def replicas(raw):
            return [engine.prefetch_replica(raw) for engine in engines[1:]]

        receipt = _pooled_submit(
            engines[0], server, body, declaration, replicas=replicas
        )
        for _ in range(4):
            assert not receipt.done()
            _pool_reply(server, body, struct.pack("<I", len(body)) + body)
        assert receipt.result(5).items[0].status == p.AuxItemStatus.OK
        # An activated reservation renews the installed lease on every rank.
        server.shutdown(socket.SHUT_RDWR)
        second = _pooled_submit(
            engines[0], server, body, declaration, ticket=2, replicas=replicas
        )
        assert second.result(5).items[0].status == p.AuxItemStatus.OK
        ext = engines[0].registry.ids["generation", "std.constraint"]
        acquire = _make_acquire(0, constraint_ext_id=ext, schema_json=payload)
        batch = c.StepSubmit(3, [acquire])
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
        jobs = [pool.submit(engine.run_batch, batch) for engine in engines]
        for engine, job in zip(engines, jobs, strict=True):
            assert job.result(5).op_statuses[0].status == p.OpStatusKind.OK
            session = engine.slots.require(acquire.slot_ref).grammar_matcher
            assert session.device_plan() and session.accept_token(ord("{"))


@pytest.mark.parametrize(
    "fault", ["digest", "size", "truncated", "scope", "absent", "codec", "version"]
)
def test_pooled_failure_cannot_use_a_local_cache_hit(fault):
    vocab = _make_byte_vocab(align=128)
    manager = GrammarManager(vocab)
    engine = _FakeConstraintEngine(vocab, manager)
    try:
        plan = _make_plan(engine.offer([1] * 16))
        plan["generation"]["supports_constraints"].append("compiled_v1")
        engine.select(plan)
        declaration = _pack_constraint_wire('{"type":"object"}')
        spec = _decode_constraint(declaration, vocab.vocab_size, ["json_schema"])
        manager.prefetch_constraint_warm_status(spec).result(5)
        body = _pool_program(
            vocab,
            _pack_constraint_wire('{"type":"integer"}')
            if fault == "scope"
            else declaration,
        )
        if fault == "codec":
            body = b"\xc1"
        elif fault == "version":
            import msgspec

            record = msgspec.msgpack.decode(body)
            record["version"] = 2
            body = msgspec.msgpack.encode(record)
        response = {
            "digest": struct.pack("<I", 3) + b"bad",
            "size": struct.pack("<I", (128 << 20) + 1),
            "truncated": struct.pack("<I", 5) + b"bad",
            "absent": bytes(4),
        }.get(fault, struct.pack("<I", len(body)) + body)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind("")
            server.listen()
            server.settimeout(5)
            receipt = _pooled_submit(engine, server, body, declaration)
            _pool_reply(server, body, response)
            assert receipt.result(5).items[0].status == p.AuxItemStatus.FAILED
        assert manager.create_session(spec).accept_token(ord("{"))
    finally:
        engine.shutdown(False)
        manager.close()


def test_cancelled_request_releases_receipt_while_shared_import_completes():
    vocab = _make_byte_vocab(align=128)
    manager = GrammarManager(vocab)
    engine = _FakeConstraintEngine(vocab, manager)
    try:
        plan = _make_plan(engine.offer([1] * 16))
        plan["generation"]["supports_constraints"].append("compiled_v1")
        engine.select(plan)
        declaration = _pack_constraint_wire('{"type":"object"}')
        body = _pool_program(vocab, declaration)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind("")
            server.listen()
            server.settimeout(5)
            receipts = [
                _pooled_submit(engine, server, body, declaration, ticket=i)
                for i in range(1, 129)
            ]
            for receipt in receipts[::2]:
                assert receipt.cancel_aux().items[0].status == p.AuxItemStatus.CANCELLED
            _pool_reply(server, body, struct.pack("<I", len(body)) + body)
            for receipt in receipts[1::2]:
                assert receipt.result(5).items[0].status == p.AuxItemStatus.OK
    finally:
        engine.shutdown(False)
        manager.close()


def test_silent_program_server_expires_without_installing(monkeypatch):
    from vllm.keel.runtime.constraint_pool import ProgramSource

    monkeypatch.setenv("KEEL_GRAMMAR_COMPILE_TIMEOUT_MS", "250")
    manager = GrammarManager(_make_byte_vocab(align=128))
    try:
        spec = dict(type="json_object")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind("")
            server.listen()
            server.settimeout(5)
            source = ProgramSource(bytes(32), server.getsockname())
            future = manager.prefetch_constraint_warm_status(spec, source=source)
            with server.accept()[0] as peer:
                peer.settimeout(5)
                assert peer.recv(32, socket.MSG_WAITALL) == source.digest
                with pytest.raises(TimeoutError):
                    future.result(5)
                assert future.done()
                assert peer.recv(1) == b""
        assert not manager.has_cached_constraint(spec)
    finally:
        manager.close()


def test_pooled_host_dsml_and_declared_fallback_resume_the_same_cursor():
    from tests.keel.helpers.constraints import byte_vocab
    from vllm.keel.runtime.constraint_pool import ProgramSource
    from vllm.keel.runtime.grammar_codec import export_program

    vocab = byte_vocab()
    creator, owner, target = (GrammarManager(vocab) for _ in range(3))
    recursive = {
        "type": "object",
        "properties": {"children": {"type": "array", "items": {"$ref": "#"}}},
        "additionalProperties": False,
    }
    tool = dict(name="tree", custom=False, schema=recursive)
    dsml = dict(
        type="deepseek_v41_tools",
        payload=json.dumps(dict(tools=[tool], prefilled=True, parallel=False)),
    )
    fallback = dict(dsml, payload='{"tools":[]}', fallback=dict(type="json_object"))
    cases = [
        (dsml, [60, vocab.dsml_id], b' invoke name="tree">\n'),
        (fallback, b'{"', b'x":1}'),
    ]
    try:
        for spec, prefix, suffix in cases:
            body = creator.compile_program(spec)
            with socket.socket(socket.AF_UNIX) as server:
                server.bind("")
                server.listen()
                server.settimeout(5)
                source = ProgramSource(
                    hashlib.sha256(body).digest(), server.getsockname()
                )
                future = owner.prefetch_constraint_warm_status(spec, source=source)
                _pool_reply(server, body, struct.pack("<I", len(body)) + body)
                future.result(5)
            cursor = owner.create_session(spec)
            assert cursor.accept_tokens(prefix) == len(prefix)
            program = export_program(cursor)
            assert program["identity"]["fallback"] == (spec is fallback)
            restored = GrammarSession.import_portable(
                target, cursor.export_portable(list(prefix)), program=program
            )
            history = [*prefix, *suffix]
            for session in (cursor, restored):
                assert session.accept_tokens(suffix) == len(suffix)
            assert (
                cursor.export_portable(history)["cursor"]
                == restored.export_portable(history)["cursor"]
            )
    finally:
        creator.close()
        owner.close()
        target.close()


def test_preprocessing_lane_compiles_regex_without_weights(tmp_path):
    import subprocess
    import sys
    from dataclasses import asdict

    from tests.keel.helpers.frontier import _tiny_cfg
    from tests.keel.helpers.grammar import constraint
    from vllm.keel.runtime.constraint_pool import ProgramSource

    special = ("<｜end▁of▁sentence｜>", "｜DSML｜", "<think>", "</think>")
    tokenizer = {
        "decoder": {"type": "ByteLevel"},
        "model": {"vocab": {chr(i): i for i in range(33, 127)}},
        "added_tokens": [
            {"id": i, "content": text} for i, text in enumerate(special, 128)
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    (tmp_path / "config.json").write_text(json.dumps(asdict(_tiny_cfg())))
    raw = constraint(sc.CONSTRAINT_FORMAT_REGEX, b"a[0-9]", activation=0, trigger=())
    response = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm.keel.models.deepseek_v41.precompile",
            "--model",
            str(tmp_path),
            "--ready",
        ],
        input=struct.pack("<I", len(raw)) + raw,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    ).stdout
    assert response[:4] == b"KCP1"
    body = response[8:]
    assert struct.unpack_from("<I", response, 4)[0] == len(body) > 0
    manager = GrammarManager.from_model_dir(tmp_path, 256, vocab_type=Vocab)
    spec = _decode_constraint(raw, 256, ["regex"])
    try:
        with socket.socket(socket.AF_UNIX) as server:
            server.bind("")
            server.listen()
            server.settimeout(5)
            source = ProgramSource(hashlib.sha256(body).digest(), server.getsockname())
            future = manager.prefetch_constraint_warm_status(spec, source=source)
            _pool_reply(server, body, response[4:])
            future.result(5)
        assert manager.create_session(spec).accept_tokens(b"a1") == 2
        assert manager.create_session(spec).accept_tokens(b"ab") == 1
    finally:
        manager.close()


def test_compiler_lane_internal_failure_does_not_masquerade_as_bad_input():
    from io import BytesIO

    from vllm.keel.runtime.constraint_pool import serve

    declaration = _pack_constraint_wire('{"type":"boolean"}')
    frame = struct.pack("<I", len(declaration)) + declaration
    manager = GrammarManager(_make_byte_vocab())
    manager.close()
    wire = BytesIO()
    with pytest.raises(RuntimeError, match="grammar manager closed"):
        serve(manager, {}, BytesIO(frame), wire, ready=True)
    assert wire.getvalue() == b"KCP1"
    # A replacement compiler can safely process the very same declaration.
    assert _pool_program(_make_byte_vocab(), declaration)


def test_duplicate_admission_cannot_replace_an_active_cursor():
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    manager = GrammarManager(_make_byte_vocab())
    spec = dict(type="json_schema", payload='{"type":"boolean"}')
    try:
        manager.prefetch_constraint_warm_status(spec).result(5)
        slot = SlotState(0, SamplingParams(), 8, constraint=spec)
        manager.bind_admitted(slot, follower=False)
        assert slot.grammar_matcher.accept_token(ord("t"))
        with pytest.raises(ValueError, match="already bound"):
            manager.bind_admitted(slot, follower=False)
        assert slot.grammar_matcher.accept_tokens(b"rue") == 3
    finally:
        manager.close()


def test_lease_limit_recovery_preserves_renewed_and_bound_cursors(caplog):
    from concurrent.futures import ThreadPoolExecutor

    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    now = 0
    vocab = _make_byte_vocab()
    manager = GrammarManager(vocab, cache_capacity=2, lease_clock=lambda: now)
    engine = _FakeConstraintEngine(vocab, manager)

    def spec(i):
        return dict(type="json_schema", payload=json.dumps({"const": i}))

    def bind(i):
        st = SlotState(i, SamplingParams(), 8, constraint=spec(i))
        manager.bind_admitted(st, follower=False)
        return st.grammar_matcher

    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        schema_id = engine.registry.ids["generation", "std.constraint"]
        for i in range(1024):
            manager.prefetch_constraint_warm_status(spec(i)).result(5)
        with pytest.raises(RuntimeError, match="lease capacity"):
            manager.prefetch_constraint_warm_status(spec(1024)).result(5)
        old = bind(41)
        now = 119
        manager.prefetch_constraint_warm_status(spec(0)).result(5)
        with ThreadPoolExecutor(max_workers=4) as workers:
            sessions = list(workers.map(bind, [0] * 16))
        assert len(set(map(id, sessions))) == len(sessions)
        now = 120
        expired = _make_acquire(
            1, constraint_ext_id=schema_id, schema_json=spec(41)["payload"]
        )
        with pytest.raises(ValueError, match="admission failed"):
            engine._build_slot(expired)
        assert "reason=lease_expired" in caplog.text
        assert old.accept_tokens(b"41") == 2
        assert bind(0).accept_token(ord("0"))
        manager.prefetch_constraint_warm_status(spec(1024)).result(5)
        assert bind(1024).accept_tokens(b"1024") == 4
        manager.prefetch_constraint_warm_status(spec(41)).result(5)
        assert engine._build_slot(expired).grammar_matcher.accept_tokens(b"41") == 2
    finally:
        engine.shutdown(False)
        manager.close()


def test_compile_aux_internal_error_is_redacted(caplog):
    class Manager(GrammarManager):
        def _compile(self, kind, payload):
            raise RuntimeError("private_payload_12345")

    vocab = _make_byte_vocab()
    manager = Manager(vocab)
    engine = _FakeConstraintEngine(vocab, manager)
    try:
        engine.select(_make_plan(engine.offer([1] * 16)))
        schema = engine.registry.ids["aux", "std.constraint_compile"]
        key = c.ArtifactKey(b"1" * 16, b"2" * 32, bytes(16), bytes(16))
        meta = _encode_compile_aux_meta('{"type":"boolean"}')
        cmd = c.AuxSubmit(1, schema, 0, [], [], [key], [], meta)
        result = engine.submit_aux_async(cmd).result(5)
        assert result.items[0].status == p.AuxItemStatus.FAILED
        assert "private_payload_12345" not in caplog.text
        assert "reason=internal" in caplog.text
    finally:
        engine.shutdown(False)
        manager.close()
