# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from tests.keel.helpers.coordinator import (
    FIXED,
    REF,
    SPEC,
    acquire,
    batch,
    member,
    pages,
)
from vllm.keel.ipc import codec as c


def rich_submit(n=128):
    spec = replace(SPEC, prompt_len=n)
    ops = [
        acquire(spec=spec),
        pages(),
        c.RestoreOp(REF, n, 0, 0, 0, 8, 16, 0),
        c.SaveOp(REF, n, True, [c.SaveTarget(2, FIXED, 0, 3, 1, 4, 0)]),
        c.ReleaseOp(c.SlotRef(1, 2)),
    ]
    return c.StepSubmit(8, ops, batch(member(length=n)))
