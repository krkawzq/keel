# SPDX-License-Identifier: Apache-2.0
"""Exercise local checkpoint descriptors on a CPU Step session."""

import fcntl
import os
from dataclasses import asdict

import pytest

from tests.keel.helpers.coordinator import REF, SPEC, acquire, batch, member, session
from tests.keel.helpers.elastic import TARGET
from tests.keel.helpers.rpc import compact, freeze_request, manifest, rpc, sha
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc import shm_ring as shm
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime import elastic_bulk


def test_import_checks_bounds_and_immutability_before_reading():
    raw = b"x" * ((1 << 20) + 19)
    meta = compact({"manifest": {"integrity": {"state_bytes": len(raw)}}})
    fd = shm.memfd_create("slot-image")
    try:
        os.write(fd, meta)
        os.write(fd, raw)
        lengths = dict(metadata_bytes=len(meta), state_bytes=len(raw))
        params = dict(import_fd=lengths)
        with pytest.raises(ValueError, match="mutable"):
            elastic_bulk.decode_import(params, fd)
        fcntl.fcntl(fd, shm.F_ADD_SEALS, elastic_bulk._SEALS)
        for value in (False, -1, 0, len(raw) - 1, len(raw) + 1, (128 << 20) + 1):
            with pytest.raises(ValueError):
                elastic_bulk.decode_import(
                    dict(import_fd=dict(lengths, state_bytes=value)), fd
                )
        body = elastic_bulk.decode_import(params, fd)["import_slot_inactive"]
        assert body["state"] == raw
    finally:
        os.close(fd)


def test_committed_cut_uses_sealed_descriptors_across_control_socket():
    engine = DummyModelEngine.from_kwargs(state_only=True, elastic_pd=True)
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        m.submit(c.StepSubmit(1, [acquire()], batch(member())))
        retained = m.pop().results[0].tokens
        frozen = rpc(
            m, "slot_freeze", "ext_reply", freeze_slot=freeze_request(1, retained)
        )["result"]["frozen"]
        ids = engine.registry.ids
        src = dict(slot=asdict(REF))
        exported = m.call(
            "ext_call",
            "ext_reply",
            schema_id=ids["control", "std.cut_receipt_fd"],
            mutating=False,
            params=dict(export_slot_state=src),
        )["result"]["exported_fd"]
        assert exported["slot"] == src["slot"]
        raw = os.pread(m.fds[-1], exported["state_bytes"], 0)
        assert sha(raw) == frozen["receipt"]["cut"]["state_digest"]
        with pytest.raises(PermissionError):
            os.pwrite(m.fds[-1], b"x", 0)
        target = dict(slot=asdict(TARGET), owner_epoch=8)
        metadata = compact(
            dict(
                **target,
                manifest=manifest(
                    engine, frozen["receipt"], frozen["codec"], raw, SPEC, retained
                ),
                maps=[],
                spec=dict(asdict(SPEC), ext=list(SPEC.ext)),
            )
        )
        options = dict(
            schema_id=ids["control", "std.resume_manifest_fd"],
            mutating=True,
            params=dict(
                import_fd=dict(metadata_bytes=len(metadata), state_bytes=len(raw))
            ),
        )
        fd = shm.memfd_create("slot-image")
        try:
            os.write(fd, metadata + raw)
            err = m.call("ext_call", "error", fds=[fd], **options)
            assert err["mutation_status"] == "unapplied"
            assert TARGET.slot not in engine.slots
            fcntl.fcntl(fd, shm.F_ADD_SEALS, elastic_bulk._SEALS)
            reply = m.call("ext_call", "ext_reply", fds=[fd], **options)
            assert reply["result"] == dict(applied=target)
        finally:
            os.close(fd)
        assert engine.slots.require(TARGET).staged_inactive
        rpc(m, "slot_activate", "ext_reply", activate_slot=target)
        step = batch(
            member(p.StepAction.DECODE, pos=1, ref=TARGET), p.ExecMode.DECODE, retained
        )
        m.submit(c.StepSubmit(2, [], step))
        assert m.pop().results[0].committed_pos == 2


def test_oversized_inline_export_can_retry_with_an_attachment():
    class BinaryExport(DummyModelEngine):
        def ext_call(self, name, params, fds):
            if name == "std.cut_receipt":
                slot = params["export_slot_state"]["slot"]
                size = elastic_bulk.INLINE_STATE_BYTES + int(slot["slot"] == 1)
                return dict(exported=dict(slot=slot, state=b"x" * size)), []
            return super().ext_call(name, params, fds)

    engine = BinaryExport.from_kwargs(state_only=True, elastic_pd=True)
    with session(engine) as m:
        m.select()
        m.bind()
        m.activate()
        small = rpc(
            m, "cut_receipt", "ext_reply", export_slot_state=dict(slot=asdict(REF))
        )
        assert (
            len(small["result"]["exported"]["state"]) == elastic_bulk.INLINE_STATE_BYTES
        )
        src = dict(slot=dict(slot=1, generation=2))
        err = rpc(m, "cut_receipt", "error", export_slot_state=src)
        assert err["mutation_status"] == "unapplied"
        assert m.call("health", "health_ok")["ready"]
        exported = m.call(
            "ext_call",
            "ext_reply",
            schema_id=engine.registry.ids["control", "std.cut_receipt_fd"],
            mutating=False,
            params=dict(export_slot_state=src),
        )["result"]["exported_fd"]
        assert exported["state_bytes"] == elastic_bulk.INLINE_STATE_BYTES + 1
        assert os.pread(m.fds[-1], 1, exported["state_bytes"] - 1) == b"x"
