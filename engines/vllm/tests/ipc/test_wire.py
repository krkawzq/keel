# SPDX-License-Identifier: Apache-2.0
"""wire parity, control-plane fault, C-extension parity, and zero-FD-leak tests."""

from __future__ import annotations

import array
import hashlib
import json
import os
import socket
import struct
import threading
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.codec import (
    ArtifactSpan,
    Credit,
    ExtError,
    ExtWriter,
    OpStatus,
    OpStatusKind,
    SlotRef,
    StepDone,
    WriteReceipt,
    decode_ring_message,
    decode_std_artifact_spans,
    decode_std_min_p,
    decode_std_penalties,
    decode_std_write_receipts,
    encode_ring_message,
    encode_std_artifact_spans,
    encode_std_min_p,
    encode_std_penalties,
    encode_std_write_receipts,
    iter_ext_records,
    validate_disjoint_exhaustive_ranges,
)
from vllm.keel.ipc.cuda_vmm import attach_region_mapping
from vllm.keel.ipc.protocol import (
    CORE_SCHEMA_DIGEST,
    CTRL_FD_MARKER,
    CTRL_KIND_REPLY,
    CTRL_KIND_REQUEST,
    CTRL_MAX_TOMBSTONES,
    PROTOCOL_VERSION,
    AccessRights,
    BackingOwnership,
    CacheAuthority,
    ControlFrameReader,
    ControlHeader,
    ControlMux,
    Coverage,
    PartPlacement,
    ProbeTimedOutError,
    RegionBacking,
    RegionBinding,
    RegionHandleKind,
    SchedulerOwner,
    SessionFatalError,
    close_fds,
    send_frame,
    validate_legal_combination,
    validate_non_overlapping_views,
)
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    create_sealed_memfd,
    get_fast_ipc,
)

if root := os.getenv("KEEL_REPO_ROOT"):
    protocol = Path(root) / "crates" / "keel-engine-protocol"
    SCHEMA_PATH = protocol / "schema" / "core_v1.json"
    GOLDEN_PATH = protocol / "tests" / "fixtures" / "golden_wire_v1.json"
else:
    protocol = Path(__file__).resolve().parents[1] / "fixtures" / "protocol"
    SCHEMA_PATH = protocol / "core_v1.json"
    GOLDEN_PATH = protocol / "golden_wire_v1.json"


def _count_open_fds() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_schema_digest_matches_canonical_file_and_golden_fixture() -> None:
    raw = SCHEMA_PATH.read_bytes()
    assert b"\r\n" not in raw
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == CORE_SCHEMA_DIGEST

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["core_schema_digest"] == CORE_SCHEMA_DIGEST
    assert golden["protocol_version"] == PROTOCOL_VERSION
    assert len(golden["positives"]) == 16
    assert len(golden["negatives"]) >= 8


def test_golden_positive_vectors_rust_python_and_fast_c_byte_parity() -> None:
    fast = get_fast_ipc()
    assert fast is not None, "_fast_ipc C extension must compile and load cleanly"

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    seen_tags: set[int] = set()
    for entry in golden["positives"]:
        name = entry["name"]
        tag = int(entry["tag"])
        rust_bytes = bytes.fromhex(entry["hex"])
        seen_tags.add(tag)

        # 1. Pure Python codec round-trip == exact Rust golden bytes
        py_msg = decode_ring_message(tag, rust_bytes, use_fast=False)
        py_tag, py_reencoded = encode_ring_message(py_msg, use_fast=False)
        assert py_tag == tag, name
        assert py_reencoded == rust_bytes, f"pure Python mismatch on {name}"

        # Fast dispatch uses native codecs for hot tags and shared codecs otherwise.
        c_msg = decode_ring_message(tag, rust_bytes, use_fast=True)
        assert c_msg == py_msg, f"C vs pure Python decoded object mismatch on {name}"
        c_tag, c_reencoded = encode_ring_message(c_msg, use_fast=True)
        assert c_tag == tag, name
        assert c_reencoded == rust_bytes, f"C encoder mismatch on {name}"

    assert seen_tags == set(range(1, 17))


def test_golden_negative_vectors_rejected_by_pure_python_and_fast_c() -> None:
    fast = get_fast_ipc()
    assert fast is not None

    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    for entry in golden["negatives"]:
        tag = int(entry["tag"])
        bad_bytes = bytes.fromhex(entry["hex"])

        with pytest.raises((ValueError, ExtError)):
            decode_ring_message(tag, bad_bytes, use_fast=False)

        with pytest.raises((ValueError, ExtError)):
            decode_ring_message(tag, bad_bytes, use_fast=True)


def test_extension_envelope_and_std_codecs_pure_and_fast_c_parity() -> None:
    w = ExtWriter()
    p1 = encode_std_penalties(1.15, 0.2, 0.3, 1)
    p2 = encode_std_min_p(0.05)
    spans = [ArtifactSpan(b"\x5a" * 16, 100, 32, 28, 32)]
    p3 = encode_std_artifact_spans(spans)
    receipts = [WriteReceipt(0, SlotRef(3, 2), 0, 1, 512)]
    p4 = encode_std_write_receipts(receipts)

    o1 = w.push(1, True, p1)
    o2 = w.push(2, True, p2)
    o3 = w.push(7, True, p3)
    o4 = w.push(8, False, p4)
    assert (o1, o2) == (0, 24)
    assert o3 % 8 == 0 and o4 % 8 == 0
    blob = w.to_bytes()

    py_recs = iter_ext_records(blob, use_fast=False)
    c_recs = iter_ext_records(blob, use_fast=True)
    assert py_recs == c_recs
    assert len(py_recs) == 4
    assert decode_std_penalties(py_recs[0].payload)[3] == 1
    assert abs(decode_std_min_p(py_recs[1].payload) - 0.05) < 1e-6
    assert decode_std_artifact_spans(py_recs[2].payload) == spans
    assert decode_std_write_receipts(py_recs[3].payload) == receipts

    # Invalid extension envelopes rejected by both pure Python and C:
    # 1. Zero schema_id
    bad_zero = bytearray(blob)
    bad_zero[0] = 0
    bad_zero[1] = 0
    for uf in (False, True):
        with pytest.raises((ValueError, ExtError)):
            iter_ext_records(bad_zero, use_fast=uf)

    # 2. Unsupported flag bit
    bad_flags = bytearray(blob)
    bad_flags[2] = 0x02
    for uf in (False, True):
        with pytest.raises((ValueError, ExtError)):
            iter_ext_records(bad_flags, use_fast=uf)

    # 3. Non-zero padding byte
    w_pad = ExtWriter()
    w_pad.push(1, True, b"\x01\x02\x03")
    bad_pad = bytearray(w_pad.to_bytes())
    bad_pad[11] = 0xFF
    for uf in (False, True):
        with pytest.raises((ValueError, ExtError)):
            iter_ext_records(bad_pad, use_fast=uf)

    # Disjoint exhaustive range validation
    validate_disjoint_exhaustive_ranges(48, 16, [(16, 16), (32, 16)])
    with pytest.raises(ExtError):
        validate_disjoint_exhaustive_ranges(48, 16, [(16, 24), (32, 16)])
    with pytest.raises(ExtError):
        validate_disjoint_exhaustive_ranges(48, 16, [(24, 24)])


def test_legal_combinations_and_region_binding_validation() -> None:
    # All legal rows pass
    validate_legal_combination(
        SchedulerOwner.REQUEST, CacheAuthority.PRIVATE, BackingOwnership.INTERNAL, "none"
    )
    validate_legal_combination(
        SchedulerOwner.REQUEST,
        CacheAuthority.LEASED,
        BackingOwnership.INTERNAL,
        "native_connector",
        "nixl",
    )
    validate_legal_combination(
        SchedulerOwner.REQUEST,
        CacheAuthority.LEASED,
        BackingOwnership.ENGINE_EXPORT,
        "fabric",
    )
    validate_legal_combination(
        SchedulerOwner.STEP,
        CacheAuthority.MANAGED,
        BackingOwnership.NODE_ALLOCATION,
        "fabric",
    )
    validate_legal_combination(
        SchedulerOwner.STEP,
        CacheAuthority.MANAGED,
        BackingOwnership.ENGINE_EXPORT,
        "none",
    )

    # Illegal rows rejected
    with pytest.raises(ValueError):
        validate_legal_combination(
            SchedulerOwner.REQUEST,
            CacheAuthority.MANAGED,
            BackingOwnership.NODE_ALLOCATION,
            "fabric",
        )
    with pytest.raises(ValueError):
        validate_legal_combination(
            SchedulerOwner.STEP,
            CacheAuthority.PRIVATE,
            BackingOwnership.INTERNAL,
            "none",
        )
    with pytest.raises(ValueError):
        validate_legal_combination(
            SchedulerOwner.REQUEST,
            CacheAuthority.LEASED,
            BackingOwnership.INTERNAL,
            "fabric",
        )

    # RegionBinding checked last-byte + non-overlapping writable views + sealed memfd mount
    fds_before = _count_open_fds()
    fd = create_sealed_memfd("keel-region-test", 16384)
    binding = RegionBinding(
        region_id=1,
        region_gen=1,
        allocation_id=10,
        view_id=1,
        rank=0,
        kind=0,
        coverage=Coverage.EVERY_PAGE,
        part_ids=["k", "v"],
        dtype="bf16",
        packing="contiguous",
        slot_count=4,
        backing_extent=16384,
        offset=0,
        placements=[
            PartPlacement(base=0, stride=4096, len=2048),
            PartPlacement(base=2048, stride=4096, len=2048),
        ],
        access=AccessRights(read=True, write=True),
        alignment=64,
        handle_kind=RegionHandleKind.SHARED_HOST_MEMFD,
        backing=RegionBacking(type="shared_host_memfd", len=16384),
    )
    binding.validate()
    overlap_binding = RegionBinding(
        **{**binding.__dict__, "view_id": 2, "offset": 4096, "backing_extent": 20480}
    )
    with pytest.raises(ValueError):
        validate_non_overlapping_views([binding, overlap_binding])

    mapping = attach_region_mapping(binding, [fd])
    mapping.close()
    assert _count_open_fds() == fds_before


def test_control_plane_split_reads_bad_fds_tombstones_and_zero_fd_leaks() -> None:
    fds_before = _count_open_fds()

    # 1. Split 24B header, JSON body, and 0x66 FD marker across 1-byte writes
    s_tx, s_rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s_rx.setblocking(False)
    ev1 = EventFd.create()
    ev2 = EventFd.create()
    body = json.dumps({"method": "health"}).encode("utf-8")
    hdr = ControlHeader(
        body_len=len(body), kind=CTRL_KIND_REQUEST, flags=0, rpc_id=11, fd_count=2
    ).encode()

    def _drip() -> None:
        for b in hdr:
            s_tx.sendall(bytes([b]))
            time.sleep(0.001)
        for i in range(0, len(body), 3):
            s_tx.sendall(body[i : i + 3])
            time.sleep(0.001)
        cmsg = (
            socket.SOL_SOCKET,
            socket.SCM_RIGHTS,
            array.array("i", [ev1.fileno(), ev2.fileno()]).tobytes(),
        )
        s_tx.sendmsg([bytes([CTRL_FD_MARKER])], [cmsg])

    t = threading.Thread(target=_drip)
    t.start()
    reader = ControlFrameReader(CTRL_KIND_REQUEST)
    rpc_id, msg, rx_fds = reader.recv_frame(s_rx, timeout=5.0)
    t.join()
    assert rpc_id == 11
    assert msg == {"method": "health"}
    assert len(rx_fds) == 2
    close_fds(rx_fds)
    ev1.close()
    ev2.close()
    s_tx.close()
    s_rx.close()

    # 2. Unexpected FD count (header=2, sent=1) -> error & FD closed cleanly
    s_tx, s_rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s_rx.setblocking(False)
    ev = EventFd.create()
    s_tx.sendall(hdr)
    s_tx.sendall(body)
    s_tx.sendmsg(
        [bytes([CTRL_FD_MARKER])],
        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [ev.fileno()]).tobytes())],
    )
    r2 = ControlFrameReader(CTRL_KIND_REQUEST)
    with pytest.raises(ValueError, match="FD count mismatch"):
        r2.recv_frame(s_rx, timeout=2.0)
    ev.close()
    s_tx.close()
    s_rx.close()

    # 3. Unexpected FD attached to header bytes -> error & FD closed cleanly
    s_tx, s_rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s_rx.setblocking(False)
    ev = EventFd.create()
    s_tx.sendmsg(
        [hdr],
        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [ev.fileno()]).tobytes())],
    )
    r3 = ControlFrameReader(CTRL_KIND_REQUEST)
    with pytest.raises(ValueError, match="unexpected file descriptors"):
        r3.recv_frame(s_rx, timeout=2.0)
    ev.close()
    s_tx.close()
    s_rx.close()

    # 4. Truncated control frame -> EOFError
    s_tx, s_rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    s_rx.setblocking(False)
    s_tx.sendall(hdr[:10])
    s_tx.close()
    r4 = ControlFrameReader(CTRL_KIND_REQUEST)
    with pytest.raises(EOFError):
        r4.recv_frame(s_rx, timeout=2.0)
    s_rx.close()

    # 5. ControlMux delayed probe reply tombstone, mutation timeout, unknown rpc_id, tombstone exhaustion
    n_sock, e_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    n_sock.setblocking(False)
    e_sock.setblocking(False)
    mux = ControlMux()

    p1 = mux.send_request(n_sock, {"method": "health"}, read_only=True, timeout=1.0)
    with pytest.raises(ProbeTimedOutError):
        mux.wait_reply(n_sock, p1, read_only=True, timeout=0.015)
    assert mux.tombstone_count == 1

    p2 = mux.send_request(n_sock, {"method": "health"}, read_only=True, timeout=1.0)
    # Engine replies to p1 (delayed) and p2
    send_frame(e_sock, CTRL_KIND_REPLY, p1, {"status": "health_ok", "detail": "late"}, timeout=1.0)
    send_frame(e_sock, CTRL_KIND_REPLY, p2, {"status": "health_ok", "detail": "fresh"}, timeout=1.0)
    rep2, rfds2 = mux.wait_reply(n_sock, p2, read_only=True, timeout=1.0)
    assert rep2["detail"] == "fresh"
    assert not rfds2
    assert mux.tombstone_count == 0

    # Mutation timeout -> SessionFatalError
    m1 = mux.send_request(n_sock, {"method": "shutdown", "drain": True}, read_only=False, timeout=1.0)
    with pytest.raises(SessionFatalError):
        mux.wait_reply(n_sock, m1, read_only=False, timeout=0.015)
    n_sock.close()
    e_sock.close()

    # Tombstone exhaustion (> CTRL_MAX_TOMBSTONES) -> SessionFatalError
    n_sock, e_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    n_sock.setblocking(False)
    mux2 = ControlMux()
    for i in range(CTRL_MAX_TOMBSTONES + 1):
        pid = mux2.send_request(n_sock, {"method": "health"}, read_only=True, timeout=1.0)
        if i < CTRL_MAX_TOMBSTONES:
            with pytest.raises(ProbeTimedOutError):
                mux2.wait_reply(n_sock, pid, read_only=True, timeout=0.001)
        else:
            with pytest.raises(SessionFatalError):
                mux2.wait_reply(n_sock, pid, read_only=True, timeout=0.001)
    n_sock.close()
    e_sock.close()

    assert _count_open_fds() == fds_before, "zero FD leaks across all Python control fault tests"


def test_shm_ring_wrap_padding_full_both_directions_and_fast_push_step_done() -> None:
    fds_before = _count_open_fds()
    rings_node, shm_fd = SharedRings.create(4096, 4096)
    rings_eng = SharedRings.attach(shm_fd, 4096, 4096, close_fd=True)
    cmd_sig = EventFd.create()
    evt_sig = EventFd.create()

    cmd_w = RingWriter(rings_node, True, cmd_sig)
    cmd_r = RingReader(rings_eng, True, evt_sig)
    evt_w = RingWriter(rings_eng, False, evt_sig)
    evt_r = RingReader(rings_node, False, cmd_sig)

    # Fill command ring until full (exercising wrap padding + backpressure)
    sent = 0
    saw_cmd_full = False
    while sent < 250:
        msg = Credit(stream_id=sent + 1, cumulative_tokens=64, cumulative_bytes=4096)
        tag, payload = encode_ring_message(msg, use_fast=True)
        if cmd_w.try_push(tag, 0, payload):
            sent += 1
        else:
            saw_cmd_full = True
            rec = cmd_r.try_pop_raw(arm_wait=False)
            assert rec is not None
            dec = decode_ring_message(rec[0], rec[2], use_fast=True)
            assert isinstance(dec, Credit)
    assert saw_cmd_full
    while cmd_r.try_pop_raw(arm_wait=False) is not None:
        pass

    # Fill event ring via zero-copy C ring_try_push_step_done until full
    sent_e = 0
    saw_evt_full = False
    while sent_e < 200:
        done = StepDone(
            ticket=sent_e + 1,
            flags=0,
            op_statuses=[OpStatus(0, SlotRef(1, 1), OpStatusKind.OK, 0)],
            writes=[],
            results=[],
            ext=b"",
        )
        if evt_w.try_push_step_done(done):
            sent_e += 1
        else:
            saw_evt_full = True
            rec = evt_r.try_pop_raw(arm_wait=False)
            assert rec is not None
            dec = decode_ring_message(rec[0], rec[2], use_fast=True)
            assert isinstance(dec, StepDone)
    assert saw_evt_full
    while evt_r.try_pop_raw(arm_wait=False) is not None:
        pass

    cmd_sig.close()
    evt_sig.close()
    rings_node.close()
    rings_eng.close()
    assert _count_open_fds() == fds_before


def test_duplicate_buffered_probe_reply_cannot_overwrite_result():
    node, engine = socket.socketpair()
    with node, engine:
        node.setblocking(False)
        engine.setblocking(False)
        mux = ControlMux()
        first = mux.send_request(node, {"method": "health"}, read_only=True)
        second = mux.send_request(node, {"method": "health"}, read_only=True)
        for rpc in (second, second, first):
            send_frame(engine, CTRL_KIND_REPLY, rpc, {"status": "health_ok"})
        with pytest.raises(SessionFatalError, match="duplicate"):
            mux.wait_reply(node, first, read_only=True, timeout=1)


def test_mutation_timeout_closes_unclaimed_probe_descriptors():
    node, engine = socket.socketpair()
    with node, engine:
        node.setblocking(False)
        engine.setblocking(False)
        mux = ControlMux()
        mutation = mux.send_request(node, {"method": "prepare"})
        probe = mux.send_request(node, {"method": "ext_call"}, read_only=True)
        before = _count_open_fds()
        send_frame(engine, CTRL_KIND_REPLY, probe, {"status": "ext_reply"}, [node.fileno()])
        try:
            with pytest.raises(SessionFatalError, match="timed out"):
                mux.wait_reply(node, mutation, timeout=0.05)
            assert _count_open_fds() == before
            with pytest.raises(SessionFatalError):
                mux.send_request(node, {"method": "health"}, read_only=True)
        finally:
            mux.close()


@pytest.mark.parametrize("delta,overlaps", [(128, True), (126, True), (136, False)])
def test_strided_planes_compare_distant_slots(delta, overlaps):
    from vllm.keel.ipc.protocol import _placement_ranges_overlap

    for a, b in ((0, delta), (delta, 0)):
        assert _placement_ranges_overlap(3, a, 64, 8, b, 64, 8) == overlaps


@pytest.mark.parametrize("fast", [False, True])
def test_explicit_verify_width_and_reserved_aux_bytes(fast):
    from tests.keel.helpers.coordinator import batch, member

    verify = member(p.StepAction.VERIFY, k=9, producer=1)
    step = batch(verify, p.ExecMode.SPEC_VERIFY)
    submit = c.StepSubmit(2, step=replace(step, verify_width=10))
    raw = c.encode_step_submit(submit, use_fast=fast)
    assert struct.unpack_from("<HH", raw, 24 + 28) == (1, 10)
    assert c.decode_step_submit(raw, use_fast=fast) == submit
    for flag, width in [(0, 2), (1, 0), (1, 1), (2, 3), (1, 11)]:
        bad = bytearray(raw)
        struct.pack_into("<HH", bad, 24 + 28, flag, width)
        with pytest.raises(ValueError):
            c.decode_step_submit(bad, use_fast=fast)
    with pytest.raises(ValueError):
        c.encode_step_submit(
            c.StepSubmit(2, step=replace(batch(member()), verify_width=2)),
            use_fast=fast,
        )

    item = c.AuxItemResult(bytes(range(16)), p.AuxItemStatus.OK, 0, 7, 31, flags=3)
    done = c.AuxDone(4, True, [item])
    raw = c.encode_aux_done(done, use_fast=fast)
    assert raw[24:] == struct.pack("<16sBB2xIQQ", item.artifact_id, 0, 3, 0, 7, 31)
    assert c.decode_aux_done(raw, use_fast=fast) == done
    for offset in (18, 19):
        bad = bytearray(raw)
        bad[24 + offset] = 1
        with pytest.raises(ValueError):
            c.decode_aux_done(bad, use_fast=fast)
    bad = bytearray(raw)
    struct.pack_into("<Q", bad, 24 + 24, 2**64 - 1)
    with pytest.raises(ValueError):
        c.decode_aux_done(bad, use_fast=fast)


def test_extension_container_count_limit():
    record = struct.pack("<HHI", 1, 0, 0)
    writer = ExtWriter()
    for _ in range(65535):
        writer.push(1, False, b"")
    with pytest.raises(ExtError):
        writer.push(1, False, b"")
    for fast in (False, True):
        with pytest.raises(ValueError):
            iter_ext_records(record * 65536, use_fast=fast)


def test_plan_candidates_direction_and_repeated_records():
    from tests.keel.helpers.coordinator import NONCE, plan
    from vllm.keel.models.dummy import DummyModelEngine
    from vllm.keel.runtime.engine_base import validate_plan
    from vllm.keel.runtime.extensions import Registry, descriptor

    offer = DummyModelEngine.from_kwargs(state_only=True).offer(NONCE)
    first = descriptor("vendor.demo.lines", "member", 4, "v1")
    repeated = dict(first, schema_digest="ab" * 32, cardinality="repeated")
    outbound = dict(first, direction="engine_to_node")
    offer["extensions"].extend([first, repeated, outbound])
    selected = plan(offer)
    selected["extensions"] = [repeated, outbound]
    validate_plan(selected, offer)
    for field in ("execution", "generation", "aux", "cache", "movement", "backing"):
        with pytest.raises(ValueError):
            validate_plan({**selected, field: {**selected[field], "unknown": 1}}, offer)
    with pytest.raises(ValueError):
        validate_plan(plan(offer), offer)
    with pytest.raises(ValueError):
        Registry([outbound, dict(first, direction="bidirectional")])
    offer["extensions"].append(dict(first, max_bytes=5))
    with pytest.raises(ValueError):
        validate_plan(selected, offer)
    registry = Registry(selected["extensions"])
    writer = ExtWriter()
    writer.push(1, True, b"one")
    writer.push(99, False, b"skip")
    writer.push(1, True, b"two")
    assert registry.decode(writer.to_bytes(), "member") == {
        "vendor.demo.lines": [b"one", b"two"]
    }
    for idx, required, data in [
        (1, False, b""),
        (1, True, b"large"),
        (2, True, b""),
        (99, True, b""),
    ]:
        bad = ExtWriter()
        bad.push(idx, required, data)
        with pytest.raises(ValueError):
            registry.decode(bad.to_bytes(), "member")
    writer = ExtWriter()
    writer.push(2, True, b"one")
    assert registry.decode(writer.to_bytes(), "member", direction="engine_to_node") == {
        "vendor.demo.lines": b"one"
    }
    writer.push(2, True, b"two")
    with pytest.raises(ValueError):
        registry.decode(writer.to_bytes(), "member", direction="engine_to_node")


def test_all_golden_payloads_cross_native_shm_ring():
    assert get_fast_ipc() is not None
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rings, fd = SharedRings.create(4096, 4096)
    os.close(fd)
    try:
        with closing(EventFd.create()) as signal, closing(EventFd.create()) as space:
            writer = RingWriter(rings, True, signal)
            reader = RingReader(rings, True, space)
            for entry in golden["positives"] + golden["negatives"]:
                raw = bytes.fromhex(entry["hex"])
                tag = entry["tag"]
                assert writer.try_push(tag, 0, raw)
                assert reader.try_pop_raw(arm_wait=False) == (
                    tag,
                    0,
                    raw + bytes(-len(raw) % 8),
                )
    finally:
        rings.close()


@pytest.mark.parametrize("fast", [False, True])
def test_step_extension_record_cannot_span_two_scopes(fast):
    from tests.keel.helpers.coordinator import batch, member

    ext = ExtWriter()
    ext.push(1, True, b"abcdefgh")
    step = batch(replace(member(), ext_offset=8, ext_len=8))
    split = replace(step, step_ext_bytes=8, ext=ext.to_bytes())
    with pytest.raises(ValueError):
        c.encode_step_submit(c.StepSubmit(1, step=split), use_fast=fast)
