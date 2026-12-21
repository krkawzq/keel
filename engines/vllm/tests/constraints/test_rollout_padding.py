# SPDX-License-Identifier: Apache-2.0
"""GPU tests for live_rows padding isolation and exact any_unforced in rollout."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.keel.models.deepseek_v41.constraint_plan import Plan

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[3]
CSRC_SPEC = REPO_ROOT / "vllm" / "keel" / "models" / "deepseek_v41" / "csrc" / "spec"
ROLLOUT_CU = CSRC_SPEC / "constraint_rollout.cu"


class RolloutExactLib:
    """Thin ctypes wrapper for the 15-arg keel_constraint_rollout C ABI."""

    def __init__(self, so_path: Path) -> None:
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.keel_constraint_rollout
        ptr, num = ctypes.c_void_p, ctypes.c_int
        self._fn.argtypes = [
            ptr,  # requests
            num,  # batch
            ptr,  # spans
            ptr,  # drafts
            num,  # draft_stride
            ptr,  # out_masks
            ptr,  # out_active
            ptr,  # out_forced
            num,  # row_cap
            num,  # shard_begin
            num,  # local_words
            ptr,  # forced_tables
            ptr,  # any_unforced
            ptr,  # stream
            ptr,  # live_rows
        ]
        self._fn.restype = num

    def __call__(
        self,
        requests: torch.Tensor | None,
        batch: int,
        spans: torch.Tensor | None,
        drafts: torch.Tensor | None,
        draft_stride: int,
        out_masks: torch.Tensor | None,
        out_active: torch.Tensor | None,
        out_forced: torch.Tensor | None,
        row_cap: int,
        shard_begin: int,
        local_words: int,
        *,
        forced_tables: torch.Tensor | None = None,
        any_unforced: torch.Tensor | None = None,
        live_rows: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> int:
        cuda_stream = (
            stream.cuda_stream
            if stream is not None
            else torch.cuda.current_stream().cuda_stream
        )
        return int(
            self._fn(
                0 if requests is None else requests.data_ptr(),
                int(batch),
                0 if spans is None else spans.data_ptr(),
                0 if drafts is None else drafts.data_ptr(),
                int(draft_stride),
                0 if out_masks is None else out_masks.data_ptr(),
                0 if out_active is None else out_active.data_ptr(),
                0 if out_forced is None else out_forced.data_ptr(),
                int(row_cap),
                int(shard_begin),
                int(local_words),
                0 if forced_tables is None else forced_tables.data_ptr(),
                0 if any_unforced is None else any_unforced.data_ptr(),
                cuda_stream,
                0 if live_rows is None else live_rows.data_ptr(),
            )
        )


@dataclass
class DevicePlanWithHints:
    masks: torch.Tensor
    mask_ids: torch.Tensor
    offsets: torch.Tensor
    tokens: torch.Tensor
    targets: torch.Tensor
    defaults: torch.Tensor
    forced: torch.Tensor

    @classmethod
    def from_plan(cls, plan: Plan, device: str = "cuda") -> DevicePlanWithHints:
        return cls(
            masks=torch.as_tensor(
                plan.masks, dtype=torch.int32, device=device
            ).contiguous(),
            mask_ids=torch.as_tensor(
                plan.mask_ids, dtype=torch.int32, device=device
            ).contiguous(),
            offsets=torch.as_tensor(
                plan.offsets, dtype=torch.int32, device=device
            ).contiguous(),
            tokens=torch.as_tensor(
                plan.tokens, dtype=torch.int32, device=device
            ).contiguous(),
            targets=torch.as_tensor(
                plan.targets, dtype=torch.int32, device=device
            ).contiguous(),
            defaults=torch.as_tensor(
                plan.defaults, dtype=torch.int32, device=device
            ).contiguous(),
            forced=torch.as_tensor(
                plan.forced, dtype=torch.int32, device=device
            ).contiguous(),
        )

    def make_request_row(self, initial_state: int = 0) -> np.ndarray:
        return np.array(
            [
                self.masks.data_ptr(),
                self.mask_ids.data_ptr(),
                self.offsets.data_ptr(),
                self.tokens.data_ptr() if self.tokens.numel() > 0 else 0,
                self.targets.data_ptr() if self.targets.numel() > 0 else 0,
                self.defaults.data_ptr(),
                0,
                0,
                int(initial_state),
                0,
                int(self.mask_ids.numel()),
                int(self.masks.shape[1]),
            ],
            dtype=np.int64,
        )


def _singleton_chain_plan() -> Plan:
    """Build a 4-state plan: 0->(tok 37)->1->(tok 70)->2(tok 1)->-1; state 3 multi."""
    masks = np.zeros((4, 4), dtype=np.int32)
    masks[0, 1] = np.int32(1 << 5)  # token 37
    masks[1, 2] = np.int32(1 << 6)  # token 70
    masks[2, 0] = np.int32(1 << 1)  # token 1 (EOS)
    masks[3, 0] = np.int32((1 << 1) | (1 << 2))  # non-singleton (tokens 1, 2)
    return Plan(
        masks=masks,
        mask_ids=np.array([0, 1, 2, 3], dtype=np.int32),
        offsets=np.array([0, 1, 2, 3, 3], dtype=np.int32),
        tokens=np.array([37, 70, 1], dtype=np.int32),
        targets=np.array([1, 2, -1], dtype=np.int32),
        defaults=np.array([-1, -1, -1, 3], dtype=np.int32),
        effects=None,
        contexts=None,
        initial=0,
    )


@pytest.fixture(scope="module")
def rollout_exact_lib() -> RolloutExactLib:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    tmpdir = Path(tempfile.mkdtemp(prefix="keel_rollout_padding_"))
    so_path = tmpdir / "libconstraint_rollout.so"
    try:
        major, minor = torch.cuda.get_device_capability()
        arch = "sm_90a" if (major, minor) == (9, 0) else f"sm_{major}{minor}"
        cmd = [
            "nvcc",
            "-std=c++20",
            "-O3",
            "--shared",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            f"-arch={arch}",
            str(ROLLOUT_CU),
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        yield RolloutExactLib(so_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_host_only_exact_any_unforced_ignores_padding_and_stale_spans(
    rollout_exact_lib: RolloutExactLib,
) -> None:
    """Host-only staged waves compute exact any_unforced over live rows only."""
    batch, row_cap, live, local_words = 4, 12, 5, 4
    requests = torch.zeros((batch, 12), dtype=torch.int64, device="cuda")
    # Deliberately stale/overlapping/OOB spans on all null-descriptor slots.
    spans = torch.tensor(
        [[0, 10, 0], [999, 50, 0], [-50, 99, 0], [2, 8, 0]],
        dtype=torch.int32,
        device="cuda",
    )
    drafts = torch.zeros((batch, 4), dtype=torch.int32, device="cuda")
    out_masks = torch.full(
        (row_cap, local_words), 0x1234, dtype=torch.int32, device="cuda"
    )
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.full((row_cap,), -1, dtype=torch.int32, device="cuda")
    out_active[:live] = 1
    out_forced[:live] = torch.tensor(
        [10, 20, 30, 40, 50], dtype=torch.int32, device="cuda"
    )
    # Pollute padding rows with inactive / unforced / stale tokens.
    out_active[live:] = torch.tensor(
        [0, 1, 0, 1, 0, 0, 1], dtype=torch.uint8, device="cuda"
    )
    out_forced[live:] = torch.tensor(
        [-1, -1, 77, -1, -1, 88, -1], dtype=torch.int32, device="cuda"
    )

    live_rows = torch.tensor([live], dtype=torch.int32, device="cuda")
    any_unforced = torch.tensor([1], dtype=torch.int32, device="cuda")

    rc = rollout_exact_lib(
        requests,
        batch,
        spans,
        drafts,
        4,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        local_words,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 0
    assert out_forced[:live].tolist() == [10, 20, 30, 40, 50]

    # Flip one live row to inactive with stale positive forced token -> unforced!
    out_active[2] = 0
    any_unforced.fill_(0)
    rc = rollout_exact_lib(
        requests,
        batch,
        spans,
        drafts,
        4,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        local_words,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 1

    # Restore active, flip one live row forced token to -1 -> unforced!
    out_active[2] = 1
    out_forced[4] = -1
    any_unforced.fill_(0)
    rc = rollout_exact_lib(
        requests,
        batch,
        spans,
        drafts,
        4,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        local_words,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 1


def test_mixed_host_device_exact_flag_and_padding_clip(
    rollout_exact_lib: RolloutExactLib,
) -> None:
    """Mixed host+device waves produce exact any_unforced and never write padding."""
    plan = _singleton_chain_plan()
    dev_plan = DevicePlanWithHints.from_plan(plan)

    batch, row_cap, live, local_words = 4, 10, 4, 4
    req_np = np.zeros((batch, 12), dtype=np.int64)
    req_np[0] = dev_plan.make_request_row(initial_state=0)
    # req 1 is host-staged (null descriptor), req 2-3 are padding (null descriptors).
    requests = torch.as_tensor(req_np, device="cuda")
    forced_tables = torch.tensor(
        [dev_plan.forced.data_ptr(), 0, 0, 0], dtype=torch.int64, device="cuda"
    )
    # req 0 spans rows [0, 3); req 1 host row is row 3; req 2-3 have stale spans.
    spans = torch.tensor(
        [[0, 3, 0], [3, 1, 0], [0, 6, 0], [4, 6, 0]],
        dtype=torch.int32,
        device="cuda",
    )
    drafts = torch.tensor(
        [[37, 70, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
        dtype=torch.int32,
        device="cuda",
    )
    out_masks = torch.full(
        (row_cap, local_words), 0x5A5A, dtype=torch.int32, device="cuda"
    )
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.full((row_cap,), -1, dtype=torch.int32, device="cuda")
    # Pre-stage host row 3 as forced singleton token 37; pollute padding 4..9.
    out_active[3] = 1
    out_forced[3] = 37
    out_active[4:] = 9
    out_forced[4:] = -1
    live_rows = torch.tensor([live], dtype=torch.int32, device="cuda")
    any_unforced = torch.tensor([1], dtype=torch.int32, device="cuda")

    rc = rollout_exact_lib(
        requests,
        batch,
        spans,
        drafts,
        3,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        local_words,
        forced_tables=forced_tables,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert out_active[:4].tolist() == [1, 1, 1, 1]
    assert out_forced[:4].tolist() == [37, 70, 1, 37]
    assert any_unforced.item() == 0
    # Padding rows untouched.
    assert out_active[4:].tolist() == [9] * 6
    assert torch.all(out_masks[4:] == 0x5A5A)

    # Device span past live_rows is clipped so padding rows are never written.
    spans[0, 1] = 6  # rows 0..5, but live_rows = 2 -> only rows 0..1 written
    live_rows.fill_(2)
    out_masks.fill_(0x5A5A)
    out_active.fill_(9)
    out_forced.fill_(88)
    any_unforced.fill_(1)
    rc = rollout_exact_lib(
        requests,
        batch,
        spans,
        drafts,
        3,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        local_words,
        forced_tables=forced_tables,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert out_active[:2].tolist() == [1, 1]
    assert out_forced[:2].tolist() == [37, 70]
    assert any_unforced.item() == 0
    assert out_active[2:].tolist() == [9] * 8
    assert out_forced[2:].tolist() == [88] * 8
    assert torch.all(out_masks[2:] == 0x5A5A)


def test_large_batch_over_256_rows_and_edge_cases(
    rollout_exact_lib: RolloutExactLib,
) -> None:
    """Exercise >256-row reduction, zero live_rows, batch=0, and null live_rows."""
    row_cap = 400
    live = 300
    requests = torch.zeros((2, 12), dtype=torch.int64, device="cuda")
    spans = torch.zeros((2, 3), dtype=torch.int32, device="cuda")
    drafts = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.full((row_cap,), -1, dtype=torch.int32, device="cuda")
    out_active[:live] = 1
    out_forced[:live] = 42
    live_rows = torch.tensor([live], dtype=torch.int32, device="cuda")
    any_unforced = torch.tensor([1], dtype=torch.int32, device="cuda")

    # All 300 live rows forced, padding 300..399 unforced -> exact 0.
    rc = rollout_exact_lib(
        requests,
        2,
        spans,
        drafts,
        1,
        None,
        out_active,
        out_forced,
        row_cap,
        0,
        0,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 0

    # Unforced row at index 299 (second phase > 256) -> exact 1.
    out_forced[299] = -1
    any_unforced.fill_(0)
    rc = rollout_exact_lib(
        requests,
        2,
        spans,
        drafts,
        1,
        None,
        out_active,
        out_forced,
        row_cap,
        0,
        0,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 1

    # Zero live_rows -> exact 1 (even if all rows forced).
    out_forced[299] = 42
    live_rows.fill_(0)
    any_unforced.fill_(0)
    rc = rollout_exact_lib(
        requests,
        2,
        spans,
        drafts,
        1,
        None,
        out_active,
        out_forced,
        row_cap,
        0,
        0,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 1

    # batch == 0 with live_rows != None still reduces host-staged live rows.
    live_rows.fill_(live)
    any_unforced.fill_(1)
    rc = rollout_exact_lib(
        None,
        0,
        None,
        None,
        0,
        None,
        out_active,
        out_forced,
        row_cap,
        0,
        0,
        any_unforced=any_unforced,
        live_rows=live_rows,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 0

    # A descriptor-only rollout preserves caller's initial any_unforced on null reqs.
    any_unforced.fill_(1)
    rc = rollout_exact_lib(
        requests,
        2,
        spans,
        drafts,
        1,
        None,
        out_active,
        out_forced,
        row_cap,
        0,
        0,
        any_unforced=any_unforced,
        live_rows=None,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert any_unforced.item() == 1


def test_cuda_graph_replay_plain_host_mixed_and_padding(
    rollout_exact_lib: RolloutExactLib,
) -> None:
    """Capture once with live_rows; replay mixed, host-only, plain, and unforced."""
    plan = _singleton_chain_plan()
    dev_plan = DevicePlanWithHints.from_plan(plan)

    batch, row_cap, local_words = 4, 12, 4
    req_buf = torch.zeros((batch, 12), dtype=torch.int64, device="cuda")
    forced_tbl_buf = torch.zeros((batch,), dtype=torch.int64, device="cuda")
    spans_buf = torch.zeros((batch, 3), dtype=torch.int32, device="cuda")
    drafts_buf = torch.zeros((batch, 3), dtype=torch.int32, device="cuda")
    out_masks = torch.zeros((row_cap, local_words), dtype=torch.int32, device="cuda")
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.full((row_cap,), -1, dtype=torch.int32, device="cuda")
    live_rows = torch.tensor([1], dtype=torch.int32, device="cuda")
    any_unforced = torch.tensor([1], dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rc = rollout_exact_lib(
            req_buf,
            batch,
            spans_buf,
            drafts_buf,
            3,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            0,
            local_words,
            forced_tables=forced_tbl_buf,
            any_unforced=any_unforced,
            live_rows=live_rows,
            stream=stream,
        )
        assert rc == 0
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        rc = rollout_exact_lib(
            req_buf,
            batch,
            spans_buf,
            drafts_buf,
            3,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            0,
            local_words,
            forced_tables=forced_tbl_buf,
            any_unforced=any_unforced,
            live_rows=live_rows,
            stream=stream,
        )
        assert rc == 0

    # mixed host+device, all 4 live rows forced, padding polluted.
    req_np = np.zeros((batch, 12), dtype=np.int64)
    req_np[0] = dev_plan.make_request_row(initial_state=0)
    req_buf.copy_(torch.as_tensor(req_np, device="cuda"))
    forced_tbl_buf.copy_(
        torch.tensor(
            [dev_plan.forced.data_ptr(), 0, 0, 0], dtype=torch.int64, device="cuda"
        )
    )
    spans_buf.copy_(
        torch.tensor(
            [[0, 3, 0], [3, 1, 0], [0, 8, 0], [4, 8, 0]],
            dtype=torch.int32,
            device="cuda",
        )
    )
    drafts_buf.copy_(
        torch.tensor(
            [[37, 70, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            dtype=torch.int32,
            device="cuda",
        )
    )
    out_active.zero_()
    out_forced.fill_(-1)
    out_active[3] = 1
    out_forced[3] = 37
    live_rows.fill_(4)
    any_unforced.fill_(1)
    graph.replay()
    torch.cuda.synchronize()
    assert out_forced[:4].tolist() == [37, 70, 1, 37]
    assert any_unforced.item() == 0

    # plain wave (all null descriptors, inactive rows, live_rows = 6).
    req_buf.zero_()
    forced_tbl_buf.zero_()
    out_active.zero_()
    out_forced.fill_(-1)
    live_rows.fill_(6)
    any_unforced.fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    assert any_unforced.item() == 1

    # host-only all forced (live_rows = 5, padding polluted).
    out_active[:5] = 1
    out_forced[:5] = 70
    out_active[5:] = 0
    out_forced[5:] = -1
    live_rows.fill_(5)
    any_unforced.fill_(1)
    graph.replay()
    torch.cuda.synchronize()
    assert any_unforced.item() == 0

    # mixed with device non-singleton state 3 -> unforced = 1.
    req_np[0] = dev_plan.make_request_row(initial_state=3)
    req_buf.copy_(torch.as_tensor(req_np, device="cuda"))
    forced_tbl_buf[0] = dev_plan.forced.data_ptr()
    live_rows.fill_(4)
    any_unforced.fill_(0)
    graph.replay()
    torch.cuda.synchronize()
    assert any_unforced.item() == 1
