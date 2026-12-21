# SPDX-License-Identifier: Apache-2.0
"""Unit and concurrency tests for Keel C11-atomic SHM SPSC rings and eventfd wakeups."""

from __future__ import annotations

import multiprocessing
import os
import select
import threading

import pytest

from tests.keel.helpers.coordinator import REF, batch, member
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import (
    TAG_STEP_DONE,
    TAG_STEP_SUBMIT,
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    memfd_create,
    verify_sealed_memfd,
)


def test_shm_ring_wraparound_and_padding_order():
    rings_m, memfd = SharedRings.create(4096, 4096)
    rings_s = SharedRings.attach(memfd, 4096, 4096, close_fd=True)
    sig = EventFd.create()
    try:
        writer = RingWriter(rings_m, commands=True, signal=sig)
        reader = RingReader(rings_s, commands=True, signal=sig)

        # Push variable-sized payloads so tail padding wraparound triggers repeatedly.
        for i in range(400):
            payload = bytes(((i + j) & 0xFF) for j in range((i % 97) + 1))
            while not writer.try_push(TAG_STEP_SUBMIT, i & 0xFFFF, payload):
                rec = reader.try_pop()
                assert rec is not None
            rec = reader.try_pop()
            assert rec is not None
            assert rec.tag == TAG_STEP_SUBMIT
            assert rec.flags == (i & 0xFFFF)
            # Ring pads to 8-byte boundary with zero bytes.
            assert rec.data[: len(payload)] == payload
            assert all(b == 0 for b in rec.data[len(payload) :])
    finally:
        sig.close()
        rings_m.close()
        rings_s.close()


def test_shm_ring_rejects_unsealed_memfd():
    fd = memfd_create("unsealed")
    try:
        os.ftruncate(fd, 4096)
        with pytest.raises(ValueError, match="F_SEAL_SHRINK"):
            verify_sealed_memfd(fd, 4096, exact=True)
    finally:
        os.close(fd)


@pytest.mark.slow
def test_shm_ring_multithread_eventfd_blocking_stress():
    rings_m, memfd = SharedRings.create(4096, 4096)
    rings_s = SharedRings.attach(memfd, 4096, 4096, close_fd=True)
    cmd_sig = EventFd.create()
    evt_sig = EventFd.create()
    count = 600
    errors: list[BaseException] = []

    def consumer() -> None:
        try:
            reader = RingReader(rings_s, commands=True, signal=evt_sig)
            writer = RingWriter(rings_s, commands=False, signal=evt_sig)
            poller = select.poll()
            poller.register(cmd_sig.fd, select.POLLIN)
            seen = 0
            while seen < count:
                rec = reader.try_pop()
                if rec is None:
                    assert poller.poll(5000), "command wake timed out"
                    cmd_sig.drain()
                    continue
                batch = c.decode_step_submit(rec.data)
                assert batch.ticket == seen + 1
                comp = c.StepDone(
                    ticket=batch.ticket,
                    results=[
                        c.StepMemberResult(
                            REF, batch.ticket, 0, None, p.MemberStatus.OK, 0, [seen]
                        )
                    ],
                )
                encoded = c.encode_step_done(comp)
                while not writer.try_push(TAG_STEP_DONE, 0, encoded):
                    assert poller.poll(5000), "completion space wake timed out"
                    cmd_sig.drain()
                seen += 1
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=consumer, daemon=True)
    thread.start()
    try:
        writer = RingWriter(rings_m, commands=True, signal=cmd_sig)
        reader = RingReader(rings_m, commands=False, signal=cmd_sig)
        evt_poll = select.poll()
        evt_poll.register(evt_sig.fd, select.POLLIN)

        sent = 0
        received = 0
        while received < count:
            while sent < count and (sent - received) < 32:
                ticket = sent + 1
                ext = c.ExtWriter()
                ext.push(7, False, bytes((sent % 17) + 1))
                step = batch(member())
                data = c.encode_step_submit(
                    c.StepSubmit(ticket, step=step, ext=ext.to_bytes())
                )
                if not writer.try_push(TAG_STEP_SUBMIT, 0, data):
                    break
                sent += 1

            progressed = False
            while True:
                rec = reader.try_pop()
                if rec is None:
                    break
                comp = c.decode_step_done(rec.data)
                assert comp.ticket == received + 1
                assert comp.results[0].tokens == [received]
                received += 1
                progressed = True

            if not progressed and received < count:
                assert evt_poll.poll(5000), "master wake timed out"
                evt_sig.drain()

        thread.join(timeout=10.0)
        assert not thread.is_alive()
        assert not errors
    finally:
        cmd_sig.close()
        evt_sig.close()
        rings_m.close()
        rings_s.close()


def _child_echo_ring(memfd: int, cmd_efd: int, evt_efd: int, total: int) -> None:
    rings = SharedRings.attach(memfd, 4096, 4096, close_fd=True)
    cmd_sig = EventFd(cmd_efd, owned=True)
    evt_sig = EventFd(evt_efd, owned=True)
    try:
        reader = RingReader(rings, commands=True, signal=evt_sig)
        writer = RingWriter(rings, commands=False, signal=evt_sig)
        poller = select.poll()
        poller.register(cmd_sig.fd, select.POLLIN)
        done = 0
        while done < total:
            rec = reader.try_pop()
            if rec is None:
                assert poller.poll(5000), "command wake timed out"
                cmd_sig.drain()
                continue
            batch = c.decode_step_submit(rec.data)
            comp = c.StepDone(
                ticket=batch.ticket,
                results=[
                    c.StepMemberResult(
                        REF, batch.ticket * 2, 0, None, p.MemberStatus.OK, 0
                    )
                ],
            )
            payload = c.encode_step_done(comp)
            while not writer.try_push(TAG_STEP_DONE, 0, payload):
                pass
            done += 1
    finally:
        cmd_sig.close()
        evt_sig.close()
        rings.close()


def test_shm_ring_cross_process_sync():
    rings_m, memfd = SharedRings.create(4096, 4096)
    cmd_sig = EventFd.create()
    evt_sig = EventFd.create()
    # Duplicate descriptors for child so parent keeps its own open copies.
    child_memfd = os.dup(memfd)
    child_cmd_fd = os.dup(cmd_sig.fd)
    child_evt_fd = os.dup(evt_sig.fd)
    os.close(memfd)

    total = 200
    ctx = multiprocessing.get_context("fork")
    proc = ctx.Process(
        target=_child_echo_ring,
        args=(child_memfd, child_cmd_fd, child_evt_fd, total),
    )
    proc.start()
    os.close(child_memfd)
    os.close(child_cmd_fd)
    os.close(child_evt_fd)

    try:
        writer = RingWriter(rings_m, commands=True, signal=cmd_sig)
        reader = RingReader(rings_m, commands=False, signal=cmd_sig)
        poller = select.poll()
        poller.register(evt_sig.fd, select.POLLIN)

        for i in range(1, total + 1):
            data = c.encode_step_submit(c.StepSubmit(i, [c.ReleaseOp(REF)]))
            while not writer.try_push(TAG_STEP_SUBMIT, 0, data):
                pass
            while True:
                rec = reader.try_pop()
                if rec is not None:
                    comp = c.decode_step_done(rec.data)
                    assert comp.ticket == i
                    assert comp.results[0].committed_pos == i * 2
                    break
                assert poller.poll(5000), "completion wake timed out"
                evt_sig.drain()

        proc.join(timeout=10.0)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
        cmd_sig.close()
        evt_sig.close()
        rings_m.close()
