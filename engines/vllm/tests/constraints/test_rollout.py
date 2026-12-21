# SPDX-License-Identifier: Apache-2.0
"""GPU correctness, CUDA Graph, and latency benchmark tests for keel_constraint_rollout."""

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
DEEPSEEK_V41_VOCAB = 129280
DEEPSEEK_V41_GLOBAL_WORDS = (DEEPSEEK_V41_VOCAB + 31) // 32  # 4040


class RolloutLib:
    """Thin ctypes wrapper for the standalone keel_constraint_rollout C ABI."""

    def __init__(self, so_path: Path) -> None:
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.keel_constraint_rollout
        self._fn.argtypes = [
            ctypes.c_void_p,  # requests
            ctypes.c_int,  # batch
            ctypes.c_void_p,  # spans
            ctypes.c_void_p,  # drafts
            ctypes.c_int,  # draft_stride
            ctypes.c_void_p,  # out_masks
            ctypes.c_void_p,  # out_active
            ctypes.c_void_p,  # out_forced
            ctypes.c_int,  # row_cap
            ctypes.c_int,  # shard_begin
            ctypes.c_int,  # local_words
            ctypes.c_void_p,  # per-request forced tables
            ctypes.c_void_p,  # any unforced
            ctypes.c_void_p,  # stream
            ctypes.c_void_p,  # live row count
        ]
        self._fn.restype = ctypes.c_int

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
                None,
                None,
                cuda_stream,
                None,
            )
        )


@dataclass
class DevicePlan:
    plan: Plan
    masks: torch.Tensor
    mask_ids: torch.Tensor
    offsets: torch.Tensor
    tokens: torch.Tensor
    targets: torch.Tensor
    defaults: torch.Tensor
    effects: torch.Tensor | None
    contexts: torch.Tensor | None

    @classmethod
    def from_plan(cls, plan: Plan, device: str = "cuda") -> DevicePlan:
        return cls(
            plan=plan,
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
            effects=(
                None
                if plan.effects is None
                else torch.as_tensor(
                    plan.effects, dtype=torch.int32, device=device
                ).contiguous()
            ),
            contexts=(
                None
                if plan.contexts is None
                else torch.as_tensor(
                    plan.contexts, dtype=torch.int32, device=device
                ).contiguous()
            ),
        )

    def make_request_row(self, initial_state: int, stack: int) -> np.ndarray:
        stack_u64 = np.uint64(stack & 0xFFFFFFFFFFFFFFFF)
        stack_i64 = int(stack_u64.view(np.int64))
        return np.array(
            [
                self.masks.data_ptr(),
                self.mask_ids.data_ptr(),
                self.offsets.data_ptr(),
                self.tokens.data_ptr() if self.tokens.numel() > 0 else 0,
                self.targets.data_ptr() if self.targets.numel() > 0 else 0,
                self.defaults.data_ptr(),
                0 if self.effects is None else self.effects.data_ptr(),
                0 if self.contexts is None else self.contexts.data_ptr(),
                int(initial_state),
                stack_i64,
                int(self.mask_ids.numel()),
                int(self.masks.shape[1]),
            ],
            dtype=np.int64,
        )


def _encode_effect(pop: int, push: int, pushed_bits: int) -> np.int32:
    val = (pop & 0xFF) | ((push & 0xFF) << 8) | ((pushed_bits & 0xFFFF) << 16)
    return np.uint32(val).view(np.int32)


def _slice_mask_cpu(
    global_row: np.ndarray, shard_begin: int, local_words: int
) -> np.ndarray:
    """Exact bit-level reference slice from global int32 mask row."""
    gwords = int(global_row.shape[0])
    out = np.zeros(local_words, dtype=np.uint32)
    u32 = global_row.view(np.uint32)
    w0 = shard_begin >> 5
    shift = shard_begin & 31
    if shift == 0:
        avail = max(0, min(local_words, gwords - w0))
        if avail > 0:
            out[:avail] = u32[w0 : w0 + avail]
    else:
        for i in range(local_words):
            gw = w0 + i
            lo = int(u32[gw]) if 0 <= gw < gwords else 0
            hi = int(u32[gw + 1]) if 0 <= gw + 1 < gwords else 0
            out[i] = np.uint32(((lo >> shift) | (hi << (32 - shift))) & 0xFFFFFFFF)
    return out.view(np.int32)


def _reference_rollout(
    plans: list[Plan | None],
    init_states: list[int],
    init_stacks: list[int],
    spans: np.ndarray,
    drafts: np.ndarray | None,
    init_masks: np.ndarray,
    init_active: np.ndarray,
    init_forced: np.ndarray,
    shard_begin: int,
    local_words: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU reference matching keel_constraint_rollout ABI."""
    out_masks = init_masks.copy()
    out_active = init_active.copy()
    out_forced = init_forced.copy()
    row_cap = out_active.shape[0]
    draft_stride = 0 if drafts is None else drafts.shape[1]

    for b, plan in enumerate(plans):
        if plan is None:
            continue
        row_begin = int(spans[b, 0])
        row_count = int(spans[b, 1])
        total_states = len(plan.mask_ids)
        state = int(init_states[b])
        stack = int(init_stacks[b]) & 0xFFFFFFFFFFFFFFFF
        if state < 0 or state >= total_states:
            state = -1

        for j in range(row_count):
            row = row_begin + j
            eff_row = -1
            if 0 <= state < total_states:
                cand = plan.row(state, stack)
                if 0 <= cand < total_states:
                    eff_row = cand

            if 0 <= row < row_cap:
                out_forced[row] = -1
                if eff_row >= 0 and int(plan.mask_ids[eff_row]) >= 0:
                    out_active[row] = 1
                    mid = int(plan.mask_ids[eff_row])
                    if local_words > 0:
                        out_masks[row] = _slice_mask_cpu(
                            plan.masks[mid], shard_begin, local_words
                        )
                else:
                    out_active[row] = 0

            if j + 1 < row_count:
                if eff_row >= 0 and drafts is not None and j < draft_stride:
                    tok = int(drafts[b, j])
                    nxt, stack = plan.step(state, stack, tok)
                    stack &= 0xFFFFFFFFFFFFFFFF
                    state = nxt if 0 <= nxt < total_states else -1
                else:
                    state = -1

    return out_masks, out_active, out_forced


def _build_pda_plan(
    rng: np.random.Generator,
    global_words: int = DEEPSEEK_V41_GLOBAL_WORDS,
    num_masks: int = 16,
) -> Plan:
    """Build a synthetic JSON-like PDA plan exercising contexts, stacks, and EOS."""
    # States:
    #   0: VALUE (context mask 0, 1 row)
    #      tok 10 ('{') -> push object (2) -> state 4 (OBJ_KEY)
    #      tok 11 ('[') -> push array  (1) -> state 0 (VALUE)
    #      tok 12 ('"') -> state 1 (STRING_BODY)
    #      tok 13 ('1') -> state 8 (AFTER_VALUE, context-sensitive!)
    #      default = -1
    #   1: STRING_BODY (context mask 0, self-loop default=1, tok 12 -> state 8)
    #   2: EOS_TERMINAL (only tok 1 (EOS) -> -1, default = -1)
    #   3: RESERVED_PAD
    #   4..7: OBJ_KEY (context mask 3, 4 rows depending on top 1 frame)
    #      row 4 (empty): invalid default -1
    #      row 5 (array): invalid default -1
    #      row 6 (object): tok 20 (key) -> state 0 (VALUE),
    #                      tok 21 ('}') pop 1 -> state 8
    #      row 7 (unused frame 3): default -1
    #   8..23: AFTER_VALUE (context mask 15 -> top 2 frames! 16 rows)
    #      top frame == 0 (empty): tok 1 (EOS) -> -1, tok 30 -> state 2 (EOS)
    #      top frame == 1 (array): tok 31 (',') -> state 0,
    #                              tok 32 (']') pop 1 -> state 8
    #      top frame == 2 (object): tok 31 (',') -> state 4,
    #                               tok 21 ('}') pop 1 -> state 8
    #      tok 40: pop 1, push 2 with bit 15 set (negative int32) -> state 8
    total_states = 24
    masks = rng.integers(
        -0x80000000, 0x7FFFFFFF, size=(num_masks, global_words), dtype=np.int32
    )
    # Mask 2 = EOS-only (token id 1)
    masks[2].fill(0)
    masks[2, 0] = np.int32(1 << 1)

    mask_ids = np.arange(total_states, dtype=np.int32) % num_masks
    mask_ids[2] = 2

    contexts = np.zeros(total_states, dtype=np.int32)
    contexts[4] = 3  # top 1 frame
    contexts[8] = 15  # top 2 frames

    defaults = np.full(total_states, -1, dtype=np.int32)
    defaults[1] = 1  # STRING_BODY self-loop

    rows_edges: list[list[tuple[int, int, np.int32]]] = [
        [] for _ in range(total_states)
    ]
    rows_edges[0] = [
        (10, 4, _encode_effect(0, 1, 2)),  # push object
        (11, 0, _encode_effect(0, 1, 1)),  # push array
        (12, 1, np.int32(0)),
        (13, 8, np.int32(0)),
    ]
    rows_edges[1] = [(12, 8, np.int32(0))]
    rows_edges[2] = [(1, -1, np.int32(0))]  # EOS -> -1
    rows_edges[6] = [
        (20, 0, np.int32(0)),
        (21, 8, _encode_effect(1, 0, 0)),  # pop 1
    ]
    for top2 in range(16):
        row = 8 + top2
        top1 = top2 & 3
        if top1 == 0:
            rows_edges[row] = [
                (1, -1, np.int32(0)),
                (30, 2, np.int32(0)),
            ]
        elif top1 == 1:
            rows_edges[row] = [
                (31, 0, np.int32(0)),
                (32, 8, _encode_effect(1, 0, 0)),
                # Exercise high-bit signed int32 effect (pushed = 0x8009 -> bit 31 = 1)
                (40, 8, _encode_effect(1, 2, 0x8009)),
            ]
        elif top1 == 2:
            rows_edges[row] = [
                (21, 8, _encode_effect(1, 0, 0)),
                (31, 4, np.int32(0)),
                (40, 8, _encode_effect(1, 2, 0x800A)),
            ]

    offsets = [0]
    tokens_list: list[int] = []
    targets_list: list[int] = []
    effects_list: list[np.int32] = []
    for edges in rows_edges:
        edges.sort(key=lambda x: x[0])
        for tok, tgt, eff in edges:
            tokens_list.append(tok)
            targets_list.append(tgt)
            effects_list.append(eff)
        offsets.append(len(tokens_list))

    return Plan(
        masks=masks,
        mask_ids=mask_ids,
        offsets=np.array(offsets, dtype=np.int32),
        tokens=np.array(tokens_list, dtype=np.int32),
        targets=np.array(targets_list, dtype=np.int32),
        defaults=defaults,
        effects=np.array(effects_list, dtype=np.int32),
        contexts=contexts,
        initial=0,
    )


@pytest.fixture(scope="module")
def rollout_lib() -> RolloutLib:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    tmpdir = Path(tempfile.mkdtemp(prefix="keel_constraint_rollout_"))
    so_path = tmpdir / "libconstraint_rollout.so"
    try:
        cmd = [
            "nvcc",
            "-std=c++20",
            "-O3",
            "--shared",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            "-arch=sm_90a",
            str(ROLLOUT_CU),
            "-o",
            str(so_path),
        ]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert res.returncode == 0
        yield RolloutLib(so_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_abi_argument_validation_and_empty_noop(rollout_lib: RolloutLib) -> None:
    """Validate C ABI error returns on bad args and safe no-op on zero batch/rows."""
    assert rollout_lib(None, 0, None, None, 0, None, None, None, 0, 0, 0) == 0
    assert rollout_lib(None, 0, None, None, 5, None, None, None, 16, 0, 1010) == 0
    assert rollout_lib(None, 4, None, None, 5, None, None, None, 0, 0, 1010) == 0
    assert rollout_lib(None, -1, None, None, 5, None, None, None, 8, 0, 1010) != 0
    assert rollout_lib(None, 2, None, None, 5, None, None, None, 8, 0, 1010) != 0


@pytest.mark.parametrize("degree", [0, 1, 2, 17, 32, 33, 64, 512, 4096, DEEPSEEK_V41_VOCAB])
def test_warp_csr_search_all_degrees(rollout_lib: RolloutLib, degree: int) -> None:
    """Verify warp 32-ary CSR search across tiny, boundary, and full-vocab degrees."""
    rng = np.random.default_rng(1000 + degree)
    global_words = DEEPSEEK_V41_GLOBAL_WORDS
    masks = rng.integers(
        -0x80000000, 0x7FFFFFFF, size=(4, global_words), dtype=np.int32
    )
    if degree == DEEPSEEK_V41_VOCAB:
        edge_toks = np.arange(DEEPSEEK_V41_VOCAB, dtype=np.int32)
    elif degree > 0:
        edge_toks = np.sort(
            rng.choice(DEEPSEEK_V41_VOCAB, size=degree, replace=False).astype(np.int32)
        )
    else:
        edge_toks = np.empty((0,), dtype=np.int32)

    # State 0 has `degree` edges mapping to states 1 or 2; default maps to state 3.
    edge_targets = (1 + (np.arange(degree, dtype=np.int32) & 1)).astype(np.int32)
    plan = Plan(
        masks=masks,
        mask_ids=np.array([0, 1, 2, 3], dtype=np.int32),
        offsets=np.array([0, degree, degree, degree, degree], dtype=np.int32),
        tokens=edge_toks,
        targets=edge_targets,
        defaults=np.array([3, -1, -1, -1], dtype=np.int32),
        effects=None,
        contexts=None,
        initial=0,
    )
    dev_plan = DevicePlan.from_plan(plan)

    probe_toks: list[int] = [-5, 0, DEEPSEEK_V41_VOCAB - 1, DEEPSEEK_V41_VOCAB + 7]
    if degree > 0:
        for idx in {0, min(1, degree - 1), degree // 2, max(0, degree - 2), degree - 1}:
            t = int(edge_toks[idx])
            probe_toks.extend([t - 1, t, t + 1])
    batch = len(probe_toks)
    row_cap = batch * 2

    req_np = np.stack([dev_plan.make_request_row(0, 0) for _ in range(batch)], axis=0)
    spans_np = np.array([[b * 2, 2, b * 10] for b in range(batch)], dtype=np.int32)
    drafts_np = np.array([[t] for t in probe_toks], dtype=np.int32)

    init_masks = np.full((row_cap, global_words), 0x5A5A5A5A, dtype=np.int32)
    init_active = np.full((row_cap,), 7, dtype=np.uint8)
    init_forced = np.full((row_cap,), 99, dtype=np.int32)

    out_masks = torch.as_tensor(init_masks, device="cuda")
    out_active = torch.as_tensor(init_active, device="cuda")
    out_forced = torch.as_tensor(init_forced, device="cuda")

    rc = rollout_lib(
        torch.as_tensor(req_np, device="cuda"),
        batch,
        torch.as_tensor(spans_np, device="cuda"),
        torch.as_tensor(drafts_np, device="cuda"),
        1,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        0,
        global_words,
    )
    assert rc == 0
    torch.cuda.synchronize()

    ref_m, ref_a, ref_f = _reference_rollout(
        [plan] * batch,
        [0] * batch,
        [0] * batch,
        spans_np,
        drafts_np,
        init_masks,
        init_active,
        init_forced,
        0,
        global_words,
    )
    assert np.array_equal(out_active.cpu().numpy(), ref_a)
    assert np.array_equal(out_forced.cpu().numpy(), ref_f)
    assert np.array_equal(out_masks.cpu().numpy(), ref_m)


@pytest.mark.parametrize(
    "shard_begin,local_words",
    [
        (0, 4040),  # TP1 full vocab (16B aligned)
        (64640, 2020),  # TP2 rank 1 (16B aligned)
        (0, 1010),  # TP4 rank 0 (8B aligned odd rows)
        (32320, 1010),  # TP4 rank 1 (8B aligned odd rows & src)
        (96960, 1010),  # TP4 rank 3
        (16160, 505),  # TP8 rank 1 (4B aligned!)
        (32320, 505),  # TP8 rank 2 (8B aligned)
        (48480, 505),  # TP8 rank 3 (12B aligned)
        (113120, 505),  # TP8 rank 7
        (1, 257),  # unaligned bit shift 1
        (13, 1010),  # unaligned bit shift 13
        (31, 505),  # unaligned bit shift 31
        (129248, 4),  # tail crossing global_mask_words -> zero-padded
    ],
)
def test_sharding_pda_stacks_and_mixed_batch(
    rollout_lib: RolloutLib, shard_begin: int, local_words: int
) -> None:
    """Test PDA stacks, context dispatch, rejections, EOS, mixed batch, and sharding."""
    rng = np.random.default_rng(20261216 + shard_begin + local_words)
    pda_plan = _build_pda_plan(rng)
    dev_pda = DevicePlan.from_plan(pda_plan)

    # Second distinct plan (no effects, no contexts, self-looping raw string)
    raw_masks = rng.integers(
        -0x80000000, 0x7FFFFFFF, size=(3, DEEPSEEK_V41_GLOBAL_WORDS), dtype=np.int32
    )
    raw_plan = Plan(
        masks=raw_masks,
        mask_ids=np.array([0, 1, 2], dtype=np.int32),
        offsets=np.array([0, 1, 2, 3], dtype=np.int32),
        tokens=np.array([500, 501, 1], dtype=np.int32),
        targets=np.array([1, 2, -1], dtype=np.int32),
        defaults=np.array([0, 0, -1], dtype=np.int32),
        effects=None,
        contexts=None,
        initial=0,
    )
    dev_raw = DevicePlan.from_plan(raw_plan)

    # Batch of 10 heterogeneous + CPU-skipped + padded requests:
    #   b=0: PDA deep push/pop + context switching (row_count=6)
    #   b=1: CPU-handled request (masks_ptr=0) -> pre-filled outputs MUST stay intact!
    #   b=2: PDA rejected draft at step 2 -> rows 0..2 active, 3..5 inactive
    #   b=3: PDA EOS terminal at step 1, EOS at draft[1] -> 0..1 active, 2..5 inactive
    #   b=4: PDA high-bit stack (bit 63 set!) + negative int32 effect (tok 40)
    #   b=5: Raw plan long multi-chunk self-loop (row_count=12 > kMaxChunkSteps=8!)
    #   b=6: Decode-style row_count=1 (no draft read)
    #   b=7: Invalid initial_state=-1 -> all rows inactive
    #   b=8: Span clipping past row_cap
    #   b=9: Padded garbage slot (masks_ptr=0, garbage pointers/spans)
    draft_stride = 11
    batch = 10
    row_cap = 54

    spans_np = np.array(
        [
            [0, 6, 100],  # b=0: rows 0..5
            [6, 5, 200],  # b=1: CPU-handled rows 6..10
            [11, 6, 300],  # b=2: rows 11..16
            [17, 6, 400],  # b=3: rows 17..22
            [23, 6, 500],  # b=4: rows 23..28
            [29, 12, 600],  # b=5: rows 29..40 (multi-chunk!)
            [41, 1, 700],  # b=6: row 41
            [42, 4, 800],  # b=7: rows 42..45
            [52, 5, 900],  # b=8: rows 52..53 valid, 54..56 clipped by row_cap=54
            [9999, 99, 0],  # b=9: padded garbage (skipped because masks_ptr=0)
        ],
        dtype=np.int32,
    )
    drafts_np = np.zeros((batch, draft_stride), dtype=np.int32)
    # b=0: '{' (push obj) -> key -> '[' (push arr) -> '1' -> ']' (pop arr)
    drafts_np[0, :5] = [10, 20, 11, 13, 32]
    # b=2: '{' -> key -> INVALID(999) -> 13 -> 21
    drafts_np[2, :5] = [10, 20, 999, 13, 21]
    # b=3: state 8, empty stack -> tok 30 -> EOS_TERMINAL(2) -> tok 1 (EOS) -> -1
    drafts_np[3, :5] = [30, 1, 10, 20, 13]
    # b=4: state 8, high-bit stack (top1=1): tok 40 (neg int32 eff) -> ',' -> '"' ->
    #      777 (self-loop) -> '"'
    drafts_np[4, :5] = [40, 31, 12, 777, 12]
    # b=5: raw self-loop 5x, then 500 -> state 1, 501 -> state 2, 1 (EOS) -> -1
    drafts_np[5, :11] = [42, 43, 44, 45, 46, 500, 501, 1, 42, 42, 42]

    high_bit_stack = (1 << 63) | (2 << 2) | 1  # bit 63 set, top2=object, top1=array
    plans: list[Plan | None] = [
        pda_plan,
        None,
        pda_plan,
        pda_plan,
        pda_plan,
        raw_plan,
        pda_plan,
        pda_plan,
        raw_plan,
        None,
    ]
    init_states = [0, 0, 0, 8, 8, 0, 0, -1, 0, 0]
    init_stacks = [0, 0, 0, 0, high_bit_stack, 0, 0, 0, 0, 0]

    req_rows = []
    for b in range(batch):
        if plans[b] is None:
            row = np.full(12, 0x12345678, dtype=np.int64)
            row[0] = 0  # null masks_ptr -> skip!
            req_rows.append(row)
        else:
            dp = dev_pda if plans[b] is pda_plan else dev_raw
            req_rows.append(dp.make_request_row(init_states[b], init_stacks[b]))
    req_np = np.stack(req_rows, axis=0)

    # Sentinel initial buffers verify CPU-handled & inactive mask rows stay untouched.
    init_masks = rng.integers(
        -0x80000000, 0x7FFFFFFF, size=(row_cap, local_words), dtype=np.int32
    )
    init_active = np.full((row_cap,), 0, dtype=np.uint8)
    init_active[6:11] = 1  # CPU-handled rows
    init_forced = np.full((row_cap,), 12345, dtype=np.int32)
    init_forced[6:11] = 777  # CPU-handled forced hints MUST survive untouched!

    out_masks = torch.as_tensor(init_masks, device="cuda")
    out_active = torch.as_tensor(init_active, device="cuda")
    out_forced = torch.as_tensor(init_forced, device="cuda")

    rc = rollout_lib(
        torch.as_tensor(req_np, device="cuda"),
        batch,
        torch.as_tensor(spans_np, device="cuda"),
        torch.as_tensor(drafts_np, device="cuda"),
        draft_stride,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        shard_begin,
        local_words,
    )
    assert rc == 0
    torch.cuda.synchronize()

    ref_m, ref_a, ref_f = _reference_rollout(
        plans,
        init_states,
        init_stacks,
        spans_np,
        drafts_np,
        init_masks,
        init_active,
        init_forced,
        shard_begin,
        local_words,
    )
    got_m = out_masks.cpu().numpy()
    got_a = out_active.cpu().numpy()
    got_f = out_forced.cpu().numpy()

    assert np.array_equal(got_a, ref_a)
    assert np.array_equal(got_f, ref_f)
    assert np.array_equal(got_m, ref_m)
    # Explicitly verify CPU-handled rows 6..10 were completely preserved
    assert np.all(got_a[6:11] == 1)
    assert np.all(got_f[6:11] == 777)
    assert np.array_equal(got_m[6:11], init_masks[6:11])


def test_decode_null_drafts_and_null_forced(rollout_lib: RolloutLib) -> None:
    """Verify row_count=1 works when drafts=None and out_forced=None."""
    rng = np.random.default_rng(77)
    plan = _build_pda_plan(rng)
    dev_plan = DevicePlan.from_plan(plan)

    batch = 4
    local_words = 1010
    shard_begin = 32320
    req_np = np.stack(
        [
            dev_plan.make_request_row(s, st)
            for s, st in [(0, 0), (1, 0), (4, 2), (8, 1)]
        ],
        axis=0,
    )
    spans_np = np.array([[b, 1, b] for b in range(batch)], dtype=np.int32)
    init_masks = np.zeros((batch, local_words), dtype=np.int32)
    init_active = np.zeros((batch,), dtype=np.uint8)
    init_forced = np.full((batch,), -1, dtype=np.int32)

    out_masks = torch.as_tensor(init_masks, device="cuda")
    out_active = torch.as_tensor(init_active, device="cuda")

    rc = rollout_lib(
        torch.as_tensor(req_np, device="cuda"),
        batch,
        torch.as_tensor(spans_np, device="cuda"),
        None,
        0,
        out_masks,
        out_active,
        None,
        batch,
        shard_begin,
        local_words,
    )
    assert rc == 0
    torch.cuda.synchronize()

    ref_m, ref_a, _ = _reference_rollout(
        [plan] * batch,
        [0, 1, 4, 8],
        [0, 0, 2, 1],
        spans_np,
        None,
        init_masks,
        init_active,
        init_forced,
        shard_begin,
        local_words,
    )
    assert np.array_equal(out_active.cpu().numpy(), ref_a)
    assert np.array_equal(out_masks.cpu().numpy(), ref_m)


def test_cuda_graph_capture_and_replay_mutations(rollout_lib: RolloutLib) -> None:
    """Verify static CUDA Graph capture and multi-wave replay with device mutations."""
    rng = np.random.default_rng(999)
    plan = _build_pda_plan(rng)
    dev_plan = DevicePlan.from_plan(plan)

    batch = 8
    qlen = 5
    row_cap = batch * qlen
    shard_begin = 32320  # TP4 rank 1
    local_words = 1010

    req_buf = torch.zeros((batch, 12), dtype=torch.int64, device="cuda")
    spans_buf = torch.tensor(
        [[b * qlen, qlen, b * 10] for b in range(batch)],
        dtype=torch.int32,
        device="cuda",
    )
    drafts_buf = torch.zeros((batch, qlen - 1), dtype=torch.int32, device="cuda")
    out_masks = torch.zeros((row_cap, local_words), dtype=torch.int32, device="cuda")
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.zeros((row_cap,), dtype=torch.int32, device="cuda")

    # Warmup before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        rc = rollout_lib(
            req_buf,
            batch,
            spans_buf,
            drafts_buf,
            qlen - 1,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            shard_begin,
            local_words,
            stream=s,
        )
        assert rc == 0
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        rc = rollout_lib(
            req_buf,
            batch,
            spans_buf,
            drafts_buf,
            qlen - 1,
            out_masks,
            out_active,
            out_forced,
            row_cap,
            shard_begin,
            local_words,
            stream=s,
        )
        assert rc == 0

    # Replay 3 waves with different states, stacks, mixed CPU skips, and draft paths
    waves = [
        (
            [plan if b % 2 == 0 else None for b in range(batch)],
            [0] * batch,
            [0] * batch,
            np.tile(np.array([10, 20, 12, 999], dtype=np.int32), (batch, 1)),
        ),
        (
            [plan] * batch,
            [8, 1, 0, 4, 8, 2, -1, 0],
            [1, 0, 0, 2, (1 << 63) | 2, 0, 0, 0],
            np.tile(np.array([31, 13, 21, 1], dtype=np.int32), (batch, 1)),
        ),
        (
            [None] * batch,  # All skipped wave!
            [0] * batch,
            [0] * batch,
            np.zeros((batch, qlen - 1), dtype=np.int32),
        ),
    ]

    for plans_w, states_w, stacks_w, drafts_w in waves:
        req_np = np.zeros((batch, 12), dtype=np.int64)
        for b, p in enumerate(plans_w):
            if p is not None:
                req_np[b] = dev_plan.make_request_row(states_w[b], stacks_w[b])
        req_buf.copy_(torch.as_tensor(req_np, device="cuda"))
        drafts_buf.copy_(torch.as_tensor(drafts_w, device="cuda"))

        init_m = rng.integers(
            -0x80000000, 0x7FFFFFFF, size=(row_cap, local_words), dtype=np.int32
        )
        init_a = np.full((row_cap,), 1, dtype=np.uint8)
        init_f = np.full((row_cap,), 42, dtype=np.int32)
        out_masks.copy_(torch.as_tensor(init_m, device="cuda"))
        out_active.copy_(torch.as_tensor(init_a, device="cuda"))
        out_forced.copy_(torch.as_tensor(init_f, device="cuda"))

        graph.replay()
        torch.cuda.synchronize()

        ref_m, ref_a, ref_f = _reference_rollout(
            plans_w,
            states_w,
            stacks_w,
            spans_buf.cpu().numpy(),
            drafts_w,
            init_m,
            init_a,
            init_f,
            shard_begin,
            local_words,
        )
        assert np.array_equal(out_active.cpu().numpy(), ref_a)
        assert np.array_equal(out_forced.cpu().numpy(), ref_f)
        assert np.array_equal(out_masks.cpu().numpy(), ref_m)


def test_edge_spans_zero_len_and_negative_row_begin(rollout_lib: RolloutLib) -> None:
    """Verify row_count=0, local_words=0, negative row_begin clipping, and OOB shard."""
    rng = np.random.default_rng(314)
    plan = _build_pda_plan(rng, global_words=16, num_masks=8)
    dev_plan = DevicePlan.from_plan(plan)

    batch = 3
    row_cap = 6
    local_words = 8
    req_np = np.stack(
        [
            dev_plan.make_request_row(0, 0),  # b=0: row_begin=-1, count=4 -> rows 0..2
            dev_plan.make_request_row(0, 0),  # b=1: row_count=0 -> no-op
            dev_plan.make_request_row(1, 0),  # b=2: row_begin=3, row_count=3
        ],
        axis=0,
    )
    spans_np = np.array(
        [[-1, 4, 0], [3, 0, 0], [3, 3, 10]],
        dtype=np.int32,
    )
    drafts_np = np.array(
        [[10, 20, 11], [0, 0, 0], [777, 12, 30]],
        dtype=np.int32,
    )

    init_masks = np.full((row_cap, local_words), 0x13572468, dtype=np.int32)
    init_active = np.full((row_cap,), 9, dtype=np.uint8)
    init_forced = np.full((row_cap,), 55, dtype=np.int32)

    out_masks = torch.as_tensor(init_masks, device="cuda")
    out_active = torch.as_tensor(init_active, device="cuda")
    out_forced = torch.as_tensor(init_forced, device="cuda")

    # Test shard_begin beyond global_words (16*32=512) -> all zero masks
    shard_begin = 512
    rc = rollout_lib(
        torch.as_tensor(req_np, device="cuda"),
        batch,
        torch.as_tensor(spans_np, device="cuda"),
        torch.as_tensor(drafts_np, device="cuda"),
        3,
        out_masks,
        out_active,
        out_forced,
        row_cap,
        shard_begin,
        local_words,
    )
    assert rc == 0
    torch.cuda.synchronize()
    ref_m, ref_a, ref_f = _reference_rollout(
        [plan, plan, plan],
        [0, 0, 1],
        [0, 0, 0],
        spans_np,
        drafts_np,
        init_masks,
        init_active,
        init_forced,
        shard_begin,
        local_words,
    )
    assert np.array_equal(out_active.cpu().numpy(), ref_a)
    assert np.array_equal(out_forced.cpu().numpy(), ref_f)
    assert np.array_equal(out_masks.cpu().numpy(), ref_m)

    # Also test local_words=0 with out_masks=None, out_active updated cleanly
    out_active_0 = torch.full((row_cap,), 9, dtype=torch.uint8, device="cuda")
    rc = rollout_lib(
        torch.as_tensor(req_np, device="cuda"),
        batch,
        torch.as_tensor(spans_np, device="cuda"),
        torch.as_tensor(drafts_np, device="cuda"),
        3,
        None,
        out_active_0,
        None,
        row_cap,
        0,
        0,
    )
    assert rc == 0
    torch.cuda.synchronize()
    assert np.array_equal(out_active_0.cpu().numpy(), ref_a)


@pytest.mark.slow
def test_sm90_b1_b64_latency_smoke(rollout_lib: RolloutLib) -> None:
    """Smoke-check CUDA Graph replay latency on an SM90a GPU for B=1 and B=64 (TP4)."""
    rng = np.random.default_rng(42)
    plan = _build_pda_plan(rng)
    dev_plan = DevicePlan.from_plan(plan)

    qlen = 5
    shard_begin = 32320
    local_words = 1010

    for batch in (1, 64):
        row_cap = batch * qlen
        req_np = np.stack(
            [dev_plan.make_request_row(0, 0) for _ in range(batch)], axis=0
        )
        req_buf = torch.as_tensor(req_np, device="cuda")
        spans_buf = torch.tensor(
            [[b * qlen, qlen, 128] for b in range(batch)],
            dtype=torch.int32,
            device="cuda",
        )
        drafts_buf = torch.tensor(
            [[10, 20, 11, 13]] * batch, dtype=torch.int32, device="cuda"
        )
        out_masks = torch.empty(
            (row_cap, local_words), dtype=torch.int32, device="cuda"
        )
        out_active = torch.empty((row_cap,), dtype=torch.uint8, device="cuda")
        out_forced = torch.empty((row_cap,), dtype=torch.int32, device="cuda")

        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for _ in range(10):
                assert (
                    rollout_lib(
                        req_buf,
                        batch,
                        spans_buf,
                        drafts_buf,
                        qlen - 1,
                        out_masks,
                        out_active,
                        out_forced,
                        row_cap,
                        shard_begin,
                        local_words,
                        stream=s,
                    )
                    == 0
                )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            assert (
                rollout_lib(
                    req_buf,
                    batch,
                    spans_buf,
                    drafts_buf,
                    qlen - 1,
                    out_masks,
                    out_active,
                    out_forced,
                    row_cap,
                    shard_begin,
                    local_words,
                    stream=s,
                )
                == 0
            )

        iters = 200
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(s)
        for _ in range(iters):
            graph.replay()
        end.record(s)
        s.synchronize()
        us_per_iter = start.elapsed_time(end) * 1000.0 / iters
        # Even under shared GPU utilization, B=1 and B=64 rollout must stay fast
        assert us_per_iter < 200.0, f"B={batch} rollout too slow: {us_per_iter:.2f} us"


def _make_bitmap_test_vocab(vocab_size: int = 1024):
    from vllm.keel.models.deepseek_v41.constraint_plan import Vocab

    pieces: list[bytes] = [bytes([i]) for i in range(256)]
    pieces.extend(
        [
            b"<eos>",
            "｜DSML｜".encode(),
            b"<think>",
            b"</think>",
            b'{"',
            b'":',
            b'",',
            b'"}',
            b"true",
            b"false",
            b"null",
            b"\\uD83D\\uDE00",
            "姓名".encode(),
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
    while len(pieces) < vocab_size:
        pieces.append(f"<pad_{len(pieces)}>".encode("ascii"))
    return Vocab(pieces, eos_id=256, dsml_id=257, think_start_id=258, think_end_id=259)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("shard_begin,local_words", [(0, 32), (256, 8), (17, 15)])
def test_bitmap_plan_16field_rollout_and_cuda_graph(shard_begin, local_words):
    """GPU rollout of 16-field seen-field bitmap Plan matches SchemaProgram bit-for-bit."""
    import json

    from vllm.keel.models.deepseek_v41.constraint_device import _native_rollout, _Tables
    from vllm.keel.models.deepseek_v41.schema_plan import (
        _WS,
        SchemaProgram,
        _Compiler,
        compile_schema,
    )

    rollout_fn = _native_rollout()
    if rollout_fn is None:
        pytest.skip("keel_constraint_rollout not available in _C.so")

    vocab = _make_bitmap_test_vocab(1024)
    props = {
        "a": {"type": "integer"},
        "ab": {"type": "string"},
        "abc": {"type": "boolean"},
        "姓名": {"type": "string"},
        "😀k": {"type": "integer"},
        "path/to": {"type": "string"},
        "nested": {
            "type": "object",
            "properties": {"x": {"type": "integer"}, "y": {"type": "boolean"}},
            "required": ["x"],
            "additionalProperties": False,
        },
        **{f"f{i}": {"type": "boolean" if i % 2 == 0 else "integer"} for i in range(9)},
    }
    schema = {
        "type": "object",
        "properties": props,
        "required": ["a", "ab", "姓名", "nested", "f0"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan) and plan.bitmap is not None
    ref_prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )

    tables = _Tables(plan, torch.device("cuda"))
    gw_packed = (int(tables.ext_offset_i32) << 32) | int(plan.masks.shape[1])

    valid_bytes = json.dumps(
        {
            "f0": True,
            "nested": {"x": 7, "y": False},
            "😀k": -3,
            "path/to": "a/b",
            "姓名": "测试",
            "ab": "ok",
            "a": 1,
        },
        ensure_ascii=False,
    ).encode()
    valid_bytes = valid_bytes.replace("😀k".encode(), rb"\uD83D\uDE00k")
    valid_toks = list(valid_bytes)
    dup_toks = list(b'{"a":1,"a":2}')

    def make_req_row(st: int, stk: int) -> list[int]:
        u64 = stk & ((1 << 64) - 1)
        i64 = u64 - (1 << 64) if u64 >= (1 << 63) else u64
        return [
            *tables.pointers,
            int(st),
            int(i64),
            int(plan.mask_ids.shape[0]),
            int(gw_packed),
        ]

    # Walk full valid sequence in 6-token speculative chunks + duplicate-key rejection batch.
    qlen = 6
    batch = 2
    row_cap = batch * qlen
    req_buf = torch.zeros((batch, 12), dtype=torch.int64, device="cuda")
    forced_ptrs = torch.tensor(
        [int(tables.forced.data_ptr()), int(tables.forced.data_ptr())],
        dtype=torch.int64,
        device="cuda",
    )
    spans_buf = torch.tensor(
        [[0, qlen, 0], [qlen, qlen, 0]], dtype=torch.int32, device="cuda"
    )
    drafts_buf = torch.zeros((batch, qlen - 1), dtype=torch.int32, device="cuda")
    out_masks = torch.zeros((row_cap, local_words), dtype=torch.int32, device="cuda")
    out_active = torch.zeros((row_cap,), dtype=torch.uint8, device="cuda")
    out_forced = torch.full((row_cap,), -1, dtype=torch.int32, device="cuda")
    any_unforced = torch.zeros((1,), dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()

    def _run_rollout():
        rc = rollout_fn(
            req_buf.data_ptr(),
            batch,
            spans_buf.data_ptr(),
            drafts_buf.data_ptr(),
            qlen - 1,
            out_masks.data_ptr(),
            out_active.data_ptr(),
            out_forced.data_ptr(),
            row_cap,
            shard_begin,
            local_words,
            forced_ptrs.data_ptr(),
            any_unforced.data_ptr(),
            stream.cuda_stream,
            None,
        )
        assert rc == 0

    # Capture once and replay across every 5-token chunk!
    req_buf[0] = torch.tensor(make_req_row(plan.initial, 0), dtype=torch.int64, device="cuda")
    req_buf[1] = torch.tensor(make_req_row(plan.initial, 0), dtype=torch.int64, device="cuda")
    with torch.cuda.stream(stream):
        _run_rollout()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run_rollout()

    st_v, stk_v = plan.initial, 0
    cur_v = ref_prog.session()
    st_d, stk_d = plan.initial, 0
    cur_d = ref_prog.session()

    for pos in range(0, len(valid_toks), qlen - 1):
        chunk_v = valid_toks[pos : pos + qlen - 1]
        chunk_d = dup_toks[pos : pos + qlen - 1] if pos < len(dup_toks) else []
        d_mat = np.zeros((batch, qlen - 1), dtype=np.int32)
        for i, t in enumerate(chunk_v):
            d_mat[0, i] = t
        for i, t in enumerate(chunk_d):
            d_mat[1, i] = t
        req_buf[0] = torch.tensor(make_req_row(st_v, stk_v), dtype=torch.int64, device="cuda")
        req_buf[1] = torch.tensor(
            make_req_row(st_d if st_d >= 0 else -1, stk_d),
            dtype=torch.int64,
            device="cuda",
        )
        drafts_buf.copy_(torch.from_numpy(d_mat), non_blocking=False)
        any_unforced.zero_()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()

        got_masks = out_masks.cpu().numpy()
        got_act = out_active.cpu().numpy()
        got_forced = out_forced.cpu().numpy()

        # Verify request 0 (valid 16-field sequence) bit-for-bit against SchemaProgram
        for step in range(len(chunk_v) + 1):
            assert got_act[step] == 1
            ref_bits = np.unpackbits(cur_v.mask().view(np.uint8), bitorder="little")
            got_bits = np.unpackbits(got_masks[step].view(np.uint8), bitorder="little")
            n_bits = min(local_words * 32, len(ref_bits) - shard_begin)
            np.testing.assert_array_equal(
                got_bits[:n_bits], ref_bits[shard_begin : shard_begin + n_bits]
            )
            if got_forced[step] >= 0:
                assert int(np.count_nonzero(ref_bits[: vocab.vocab_size])) == 1
                assert int(np.flatnonzero(ref_bits[: vocab.vocab_size])[0]) == int(got_forced[step])
            if step < len(chunk_v):
                tok = chunk_v[step]
                assert cur_v.accept_token(tok)
                st_v, stk_v = plan.step(st_v, stk_v, tok)
                assert st_v >= 0

        # Verify request 1 (duplicate key rejection -> inactive)
        for step in range(min(qlen, len(chunk_d) + 1)):
            if st_d >= 0:
                assert got_act[qlen + step] == 1
                ref_bits = np.unpackbits(cur_d.mask().view(np.uint8), bitorder="little")
                got_bits = np.unpackbits(
                    got_masks[qlen + step].view(np.uint8), bitorder="little"
                )
                n_bits = min(local_words * 32, len(ref_bits) - shard_begin)
                np.testing.assert_array_equal(
                    got_bits[:n_bits], ref_bits[shard_begin : shard_begin + n_bits]
                )
                if step < len(chunk_d):
                    tok = chunk_d[step]
                    ok_ref = cur_d.accept_token(tok)
                    st_d, stk_d = plan.step(st_d, stk_d, tok)
                    assert (st_d >= 0) == ok_ref
            else:
                assert got_act[qlen + step] == 0

    assert st_d < 0
    assert cur_v.accept_token(vocab.eos_id) and cur_v.is_terminated()
