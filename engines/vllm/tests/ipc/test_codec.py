# SPDX-License-Identifier: Apache-2.0
"""Control, ring and extension bounds against both decoders."""

import os
import socket
import struct
from dataclasses import replace

import pytest

from tests.keel.helpers.coordinator import (
    ATT,
    REF,
    RW,
    SPEC,
    acquire,
)
from tests.keel.helpers.messages import (
    rich_submit,
)
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd


def test_acquire_op_exact_wire_offsets():
    sid = 0x1122334455667788
    req = replace(ATT, request_id=(7 << 64) + 13)
    op = replace(acquire(), stream_id=sid, attempt=req)
    wire = c.encode_step_submit(c.StepSubmit(1, [op]))
    assert struct.unpack_from("<QIIII", wire) == (1, 1, 0, 0, 0)
    assert struct.unpack_from("<QQQIIII", wire, 40) == (sid, 13, 7, 1, 1, 1, 1)
    assert struct.unpack_from("<QQI", wire, 88) == (1, SPEC.seed, SPEC.max_new_tokens)


@pytest.mark.parametrize("fast", [False, True])
def test_submit_and_completion_round_trip_all_variants(fast):
    for obj in [
        rich_submit(),
        c.StepDone(
            8,
            results=[
                c.StepMemberResult(
                    REF, 128, 0, p.FinishReason.LENGTH, p.MemberStatus.OK, 0, [3]
                )
            ],
        ),
    ]:
        tag, raw = c.encode_ring_message(obj, use_fast=fast)
        assert c.decode_ring_message(tag, raw, use_fast=not fast) == obj


@pytest.mark.parametrize("fast", [False, True])
def test_codec_boundary_validation(fast):
    cmd = rich_submit()
    for invalid in [
        replace(cmd, ticket=0),
        replace(cmd, ops=[], step=None),
        replace(cmd, ext=b"short"),
    ]:
        with pytest.raises(ValueError):
            c.encode_step_submit(invalid, use_fast=fast)
    data = c.encode_step_submit(cmd)
    for stop in range(0, len(data), 7):
        with pytest.raises(ValueError):
            c.decode_step_submit(data[:stop], use_fast=fast)


def test_control_json_and_scm_rights_round_trip():
    fd = create_sealed_memfd("codec", 4096)
    received = []
    try:
        a, b = socket.socketpair()
        with a, b:
            msg = dict(method="attach_buffer", generation=1)
            p.send_frame(a, p.CTRL_KIND_REQUEST, 42, msg, [fd])
            idx, body, received = p.ControlFrameReader(p.CTRL_KIND_REQUEST).recv_frame(
                b
            )
            assert idx == 42 and body == msg and len(received) == 1
            assert not os.get_inheritable(received[0])
            assert os.fstat(received[0]).st_ino == os.fstat(fd).st_ino
    finally:
        os.close(fd)
        p.close_fds(received)


def test_extension_container_round_trip_and_strict_validation():
    w = c.ExtWriter()
    w.push(7, False, b"hello")
    w.push(8, True, b"tail")
    data = w.to_bytes()
    assert [(x.schema_id, x.required, x.payload) for x in c.iter_ext_records(data)] == [
        (7, False, b"hello"),
        (8, True, b"tail"),
    ]
    for invalid in [data[:-1], data[:-1] + bytes([1]), bytes(2) + data[2:]]:
        with pytest.raises(ValueError):
            c.iter_ext_records(invalid)


def test_member_logprobs_round_trip():
    scores = [c.ScoreEntry(-0.25, [(9, -0.25), (2, -2.5)])]
    result = c.StepMemberResult(REF, 1, 0, None, p.MemberStatus.OK, 0, [9], scores)
    done = c.StepDone(2, results=[result])
    assert c.decode_step_done(c.encode_step_done(done)) == done
    with pytest.raises(ValueError):
        c.encode_step_done(replace(done, results=[replace(result, scores=scores * 2)]))


def test_frontier_and_span_wire():
    span = p.StorageMode.BYTE_ARENA_SPANS
    ops = [
        c.MapPagesOp(REF, 1, 2, 1, 0, RW, span, spans=[c.SpanEntry(64, 32, 8)]),
        c.SaveOp(REF, 1, True, [c.SaveTarget(2, span, 0, 3, 1, 128, 256)]),
        c.RestoreOp(
            REF,
            1,
            1,
            0,
            1,
            8,
            16,
            0,
            pending_token=13,
            history_tokens=[13],
            snapshots=[c.SnapshotRef(2, span, 0, 3, 1, 128, 192)],
        ),
    ]
    cmd = c.StepSubmit(1, ops)
    assert c.decode_step_submit(c.encode_step_submit(cmd)) == cmd
