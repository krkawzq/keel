# SPDX-License-Identifier: Apache-2.0
"""Rank-local IPC, graph precapture settings and Engram staging."""

from __future__ import annotations

import mmap
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn

from tests.keel.helpers.contracts import (
    admit_graph_slot,
    init_graph_slots,
)
from tests.keel.helpers.coordinator import (
    NONCE,
    acquire,
    plan,
)
from tests.keel.helpers.messages import rich_submit
from vllm.keel import cli as keel_cli
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.protocol import (
    AuxBufferAttach,
    ExecMode,
)
from vllm.keel.ipc.shm_ring import create_sealed_memfd, get_fast_ipc
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.engram import (
    ENGRAM_PAGE_BYTES,
    ENGRAM_RECORD272_BYTES,
    ENGRAM_RECORD272_HEAD_DIM,
    ENGRAM_RECORD272_PACKED_BYTES,
    ENGRAM_RECORD272_SCALE_COLS,
    ENGRAM_RECORDS_PER_PAGE,
    KeelEngramController,
    Record272Hasher,
    Record272LayoutConfig,
    Record272ShmLookup,
    async_static_h2d_enabled,
    dequant_packed_fp8_e8m0_to_bf16,
    engram_default_multipliers,
    packed_record272_bytes,
    record272_offset,
)
from vllm.keel.models.deepseek_v41.graph_precapture import (
    _parse_precapture_banned_count,
    _parse_precapture_stochastic_max_bucket,
    _parse_precapture_temperatures,
    _reset_dummy_slots,
    _temps_for_bucket,
    precapture_engine_cuda_graphs,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    StepBucket,
    StepEngramRef,
)
from vllm.keel.models.deepseek_v41.prefill import (
    PrefillMetadataPacker,
    apply_set_page_table_batch,
    coalesce_slot_spans,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.tp_worker import (
    TpEngineProxy,
    _default_in_process_rank0,
)


def _mini_cfg(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 64,
    page_tokens: int = 64,
    engram_layer_ids: tuple[int, ...] = (1, 14),
    engram_head_dim: int = 64,
    engram_n_heads: int = 2,
    engram_max_ngram_size: int = 4,
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=8192,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1, 2),
        kv_source_layer_ids=(0, 1),
        index_source_layer_ids=(0, 1),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=0,
        candidate_topk_blocks=16,
        candidate_block_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=engram_layer_ids,
        engram_raw_config={
            "engram_head_dim": engram_head_dim,
            "engram_n_heads": engram_n_heads,
            "engram_max_ngram_size": engram_max_ngram_size,
        }
        if engram_layer_ids
        else {},
        num_draft_layers=1,
        dspark_target_layer_ids=(0, 1),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=page_tokens,
        max_spec_tokens=4,
    )


# ---------------------------------------------------------------------------
# 1. In-Process Rank 0 Default ON + Lifecycle + Error Handling + Fast SWMR/Codec
# ---------------------------------------------------------------------------


def test_in_process_rank0_default_on_escape_hatch_and_cli_flags() -> None:
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("KEEL_TP_IN_PROCESS_RANK0", None)
        assert _default_in_process_rank0() is True

    for off_val in ("0", "false", "FALSE", "no", "off"):
        with mock.patch.dict(os.environ, {"KEEL_TP_IN_PROCESS_RANK0": off_val}):
            assert _default_in_process_rank0() is False

    for on_val in ("1", "true", "yes", "on"):
        with mock.patch.dict(os.environ, {"KEEL_TP_IN_PROCESS_RANK0": on_val}):
            assert _default_in_process_rank0() is True

    parser = keel_cli.build_parser()
    assert parser.parse_args([]).in_process_rank0 is None
    assert parser.parse_args(["--in-process-rank0"]).in_process_rank0 is True
    assert parser.parse_args(["--no-in-process-rank0"]).in_process_rank0 is False


def test_tp_proxy_in_process_rank0_lifecycle_and_env_restore() -> None:
    prev_port = os.environ.pop("MASTER_PORT", None)
    try:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KEEL_TP_IN_PROCESS_RANK0", None)
            proxy = TpEngineProxy(
                model_impl="dummy",
                tp_size=2,
                engine_kwargs={
                    "model_id": "ipc-inproc-default",
                    "page_tokens": 4,
                    "slot_bytes": 128,
                    "layout": "layer_major",
                    "has_boundary": False,
                    "has_handoff": False,
                },
            )
            try:
                assert proxy.in_process_rank0 is True
                assert proxy._swmr_start_rank == 1
                assert len(proxy._workers) == 1
                assert proxy._workers[0].rank == 1
                assert proxy._rank0_engine is not None

                proxy.load_weights()
                offer = proxy.offer(NONCE)
                assert [r["rank"] for r in offer["kv_kinds"][0]["ranks"]] == [0, 1]
                proxy.select(plan(offer))
                aux_fd = create_sealed_memfd("aux", 4096)
                proxy.attach_buffer(
                    AuxBufferAttach(
                        7, 1, "engram-staging", 4096, p.AccessRights(True, False)
                    ),
                    aux_fd,
                )
                proxy.detach_buffer(7)
                comp = proxy.run_batch(c.StepSubmit(101, [acquire()]))
                assert (
                    comp.ticket == 101
                    and comp.op_statuses[0].status == p.OpStatusKind.OK
                )
                fault = proxy.run_batch(
                    c.StepSubmit(102, [c.ReleaseOp(c.SlotRef(9, 7))])
                )
                assert fault.op_statuses[0].status != p.OpStatusKind.OK
            finally:
                proxy.shutdown(drain=True)
        # MASTER_PORT was absent prior to proxy init and must be restored on shutdown.
        assert "MASTER_PORT" not in os.environ
    finally:
        if prev_port is not None:
            os.environ["MASTER_PORT"] = prev_port


def test_tp_proxy_escape_hatch_spawns_all_ranks() -> None:
    with mock.patch.dict(os.environ, {"KEEL_TP_IN_PROCESS_RANK0": "0"}):
        proxy = TpEngineProxy(
            model_impl="dummy",
            tp_size=2,
            engine_kwargs={"model_id": "ipc-outproc", "has_boundary": False, "has_handoff": False},
        )
        try:
            assert proxy.in_process_rank0 is False
            assert proxy._swmr_start_rank == 0
            assert len(proxy._workers) == 2
            proxy.load_weights()
            ready, _ = proxy.health()
            assert ready is True
        finally:
            proxy.shutdown(drain=True)


def test_in_process_rank0_attach_buffer_error_preserves_fd_and_worker_sync() -> None:
    proxy = TpEngineProxy(
        model_impl="dummy",
        tp_size=2,
        in_process_rank0=True,
        engine_kwargs={
            "model_id": "ipc-fd-safe",
            "has_boundary": False,
            "has_handoff": False,
        },
    )
    try:
        proxy.load_weights()
        assert proxy._rank0_engine is not None
        proxy.select(plan(proxy.offer(NONCE)))
        orig_attach = proxy._rank0_engine.attach_buffer

        def _failing_r0_attach(spec: AuxBufferAttach, fd: int) -> None:
            os.close(fd)
            raise RuntimeError("simulated rank0 attach failure")

        proxy._rank0_engine.attach_buffer = _failing_r0_attach  # type: ignore[method-assign]
        aux_fd = create_sealed_memfd("ipc-aux-fail", 4096)
        spec = AuxBufferAttach(
            9, 1, "engram-staging", 4096, p.AccessRights(True, False)
        )
        with pytest.raises(RuntimeError, match="simulated rank0 attach failure"):
            proxy.attach_buffer(spec, aux_fd)

        # Remote worker UDS stream must remain synchronized after Rank-0 failure!
        proxy._rank0_engine.attach_buffer = orig_attach  # type: ignore[method-assign]
        ready, _ = proxy.health()
        assert ready is True
        assert 9 not in proxy._rank0_engine._aux_buffers
    finally:
        proxy.shutdown(drain=True)


def test_fast_ipc_c_encode_submit_and_swmr_start_rank():
    cmd = rich_submit(8192)
    fast = get_fast_ipc()
    assert fast is not None
    wire = fast.encode_step_submit(cmd)
    assert wire == c.encode_step_submit(cmd, use_fast=False)
    assert c.decode_step_submit(memoryview(wire)) == cmd


# ---------------------------------------------------------------------------
# 2. Default KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC=1 + Zero-Pollution Cleanup
# ---------------------------------------------------------------------------


def test_precapture_stochastic_default_on_and_overrides() -> None:
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC", None)
        assert _parse_precapture_temperatures(None) == (0.0, 0.6)

    for off_val in ("0", "false", "no", "off", "FALSE"):
        with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC": off_val}):
            assert _parse_precapture_temperatures(None) == (0.0,)

    for on_val in ("1", "true", "yes", "on"):
        with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC": on_val}):
            assert _parse_precapture_temperatures(None) == (0.0, 0.6)

    # Explicit temperatures argument always takes precedence.
    assert _parse_precapture_temperatures((0.0,)) == (0.0,)
    assert _parse_precapture_temperatures((0.0, 0.8)) == (0.0, 0.8)

    key = "KEEL_DEEPSEEK_V41_PRECAPTURE_BANNED_COUNT"
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(key, None)
        assert _parse_precapture_banned_count() == 0
    with mock.patch.dict(os.environ, {key: "128"}):
        assert _parse_precapture_banned_count() == 128
    with mock.patch.dict(os.environ, {key: "64"}):
        assert _parse_precapture_banned_count() == 64

    # Smart max stochastic bucket filter.
    with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET": "32"}):
        max_b = _parse_precapture_stochastic_max_bucket()
        assert max_b == 32
        assert _temps_for_bucket((0.0, 0.6), 32, max_b) == (0.0, 0.6)
        assert _temps_for_bucket((0.0, 0.6), 64, max_b) == (0.0,)


def test_reset_dummy_slots_zero_pollution_iron_rule_cpu() -> None:
    cfg = _mini_cfg(engram_layer_ids=(1,))
    ws = DeepSeekV41Workspace(cfg, max_seqs=12, max_batch_tokens=512, device=torch.device("cpu"))
    ws_fresh = DeepSeekV41Workspace(
        cfg, max_seqs=12, max_batch_tokens=512, device=torch.device("cpu")
    )

    # Pollute dummy slots 0..7 AND place sentinel data in untouched slot 9.
    for s in range(8):
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, [s + 1, s + 2])
        ws.set_slot_pages(s, KIND_INDEX_K, 0, [s + 10])
        ws.rng_seed[s] = 1000 + s
        ws.rng_counter[s] = 50 + s
        ws.last_sampled_tokens[s] = 77 + s
        ws.draft_tokens[s].fill_(42)
        ws.draft_q_stats[s].fill_(3.25)
        ws.engram_lookback[s].fill_(99)
        ws._engram_lookback_host[s] = [9, 8, 7]
        ws._engram_lookback_dirty.add(s)
        ws._pin_engram_lb[s].fill_(99)
        ws.swa_early_valid_begin[s] = 10
        ws.swa_early_valid_end[s] = 20
        ws.swa_late_valid_begin[s] = 11
        ws.swa_late_valid_end[s] = 21
        ws.swa_draft_valid_begin[s] = 12
        ws.swa_draft_valid_end[s] = 22
    for ring in ws.swa_rings:
        ring[:8].fill_(0x5A)
        ring[9].fill_(0xA5)
    for lid in ws.c2_layer_ids:
        ws.c2_pending_latent[lid][:8].fill_(1.5)
        ws.c2_pending_gate[lid][:8].fill_(2.5)
        ws.c2_pending_pos[lid][:8].fill_(33)
        ws.c2_pending_scratch_latent[lid][:8].fill_(4.5)
        ws.c2_pending_scratch_gate[lid][:8].fill_(5.5)
        ws.c2_pending_scratch_pos[lid][:8].fill_(44)
        ws.c2_ckpt_latent[lid].fill_(6.5)
        ws.c2_ckpt_gate[lid].fill_(7.5)
        ws.c2_ckpt_pos[lid].fill_(55)

    # Sentinel in slot 9 must stay untouched!
    ws.set_slot_pages(9, KIND_MLA_LATENT, 0, [77, 88])
    ws.rng_seed[9] = 99999

    _reset_dummy_slots(ws, 8)

    # Bit-exact parity with fresh workspace on [0..8).
    assert torch.equal(ws.swa_early_valid_begin[:8], ws_fresh.swa_early_valid_begin[:8])
    assert torch.equal(ws.swa_early_valid_end[:8], ws_fresh.swa_early_valid_end[:8])
    assert torch.equal(ws.swa_late_valid_begin[:8], ws_fresh.swa_late_valid_begin[:8])
    assert torch.equal(ws.swa_late_valid_end[:8], ws_fresh.swa_late_valid_end[:8])
    assert torch.equal(ws.swa_draft_valid_begin[:8], ws_fresh.swa_draft_valid_begin[:8])
    assert torch.equal(ws.swa_draft_valid_end[:8], ws_fresh.swa_draft_valid_end[:8])
    assert torch.equal(ws.engram_lookback[:8], ws_fresh.engram_lookback[:8])
    assert ws._engram_lookback_host[:8] == ws_fresh._engram_lookback_host[:8]
    assert not (ws._engram_lookback_dirty & set(range(8)))
    assert torch.equal(ws._pin_engram_lb[:8], ws_fresh._pin_engram_lb[:8])
    assert torch.equal(ws.draft_q_stats[:8], ws_fresh.draft_q_stats[:8])
    assert torch.equal(ws.rng_seed[:8], ws_fresh.rng_seed[:8])
    assert torch.equal(ws.rng_counter[:8], ws_fresh.rng_counter[:8])
    assert torch.equal(ws.last_sampled_tokens[:8], ws_fresh.last_sampled_tokens[:8])
    assert torch.equal(ws.draft_tokens[:8], ws_fresh.draft_tokens[:8])
    assert torch.equal(ws.slot_page_counts[:8], ws_fresh.slot_page_counts[:8])
    assert torch.equal(ws.slot_page_counts_idx[:8], ws_fresh.slot_page_counts_idx[:8])
    assert torch.equal(ws.slot_page_table_mla[:8], ws_fresh.slot_page_table_mla[:8])
    assert torch.equal(ws.slot_page_table_idx[:8], ws_fresh.slot_page_table_idx[:8])
    assert torch.equal(ws._pin_slot_pt_mla[:8], ws_fresh._pin_slot_pt_mla[:8])
    assert torch.equal(ws._pin_slot_pt_idx[:8], ws_fresh._pin_slot_pt_idx[:8])
    assert ws._slot_mla_len[:8] == [0] * 8
    assert ws._slot_idx_len[:8] == [0] * 8
    assert ws._slot_mla_eq_idx[:8] == [True] * 8
    for r_cur, r_ref in zip(ws.swa_rings, ws_fresh.swa_rings, strict=True):
        assert torch.equal(r_cur[:8], r_ref[:8])
        assert int(r_cur[9, 0].item()) == 0xA5
    for lid in ws.c2_layer_ids:
        assert torch.equal(ws.c2_pending_latent[lid][:8], ws_fresh.c2_pending_latent[lid][:8])
        assert torch.equal(ws.c2_pending_gate[lid][:8], ws_fresh.c2_pending_gate[lid][:8])
        assert torch.equal(ws.c2_pending_pos[lid][:8], ws_fresh.c2_pending_pos[lid][:8])
        assert torch.equal(
            ws.c2_pending_scratch_latent[lid][:8], ws_fresh.c2_pending_scratch_latent[lid][:8]
        )
        assert torch.equal(
            ws.c2_pending_scratch_gate[lid][:8], ws_fresh.c2_pending_scratch_gate[lid][:8]
        )
        assert torch.equal(
            ws.c2_pending_scratch_pos[lid][:8], ws_fresh.c2_pending_scratch_pos[lid][:8]
        )
        assert torch.equal(ws.c2_ckpt_latent[lid], ws_fresh.c2_ckpt_latent[lid])
        assert torch.equal(ws.c2_ckpt_gate[lid], ws_fresh.c2_ckpt_gate[lid])
        assert torch.equal(ws.c2_ckpt_pos[lid], ws_fresh.c2_ckpt_pos[lid])

    # Slot 9 sentinel intact!
    assert int(ws.rng_seed[9].item()) == 99999
    assert ws.slot_page_table_mla[9, :2].tolist() == [77, 88]


def test_precapture_driver_default_stochastic_and_mtp_cleanup_mock() -> None:
    cfg = _mini_cfg(engram_layer_ids=())
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=8, max_batch_tokens=256, device=torch.device("cpu")
    )
    ws.mla_latent_caches = {0: torch.zeros((4, 64), dtype=torch.uint8)}
    ws.index_k_caches = {0: torch.zeros((4, 64), dtype=torch.uint8)}

    recorded_verify: list[tuple[int, float, int]] = []
    recorded_draft: list[tuple[int, float, int]] = []
    cleared_mtp_slots: list[int] = []

    class _FakeVerify:
        def execute(self, **kw: object) -> None:
            slots = kw["member_slots"]
            temps = kw["temperatures"]
            toks = kw["member_tokens"]
            assert (
                isinstance(slots, list)
                and isinstance(temps, list)
                and isinstance(toks, list)
            )
            recorded_verify.append((len(slots), float(temps[0]), len(toks[0])))
            runner._graphs[
                (ExecMode.SPEC_VERIFY, len(slots), float(temps[0]), len(toks[0]))
            ] = True

    class _FakeMtp:
        def __init__(self) -> None:
            self._q_logits_slab = torch.ones((8, 4, 8), dtype=torch.float32)

        def execute(self, **kw: object) -> None:
            slots = kw["member_slots"]
            temps = kw["temperatures"]
            widths = kw["spec_widths"]
            assert (
                isinstance(slots, list)
                and isinstance(temps, list)
                and isinstance(widths, list)
            )
            recorded_draft.append((len(slots), float(temps[0]), int(widths[0])))
            runner._graphs[
                (ExecMode.SPEC_DRAFT, len(slots), float(temps[0]), int(widths[0]))
            ] = True

        def clear_slot(self, s: int) -> None:
            cleared_mtp_slots.append(s)

    runner = SimpleNamespace(_graphs={}, _static_buffers={})
    mtp = _FakeMtp()
    fake_device = SimpleNamespace(type="cuda")
    engine = SimpleNamespace(
        enable_cuda_graph=True,
        dry_run=False,
        device=fake_device,
        rank=0,
        tp_size=1,
        max_seqs=8,
        max_batch_tokens=256,
        cfg=cfg,
        workspace=ws,
        model=SimpleNamespace(
            engram=None, mla_backend=None, forward_trunk=lambda *a: None
        ),
        cuda_graph_runner=runner,
        verify_executor=_FakeVerify(),
        mtp_executor=mtp,
        _hx_handle=-1,
        _vllm_config=None,
        _slot_clean=[False] * 8,
    )

    # Prefill-only buckets should be a clean no-op returning 0.
    with (
        mock.patch("torch.cuda.synchronize", lambda _dev=None: None),
        mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_WARMUP_TP_ALLREDUCE": "0"}),
    ):
        assert (
            precapture_engine_cuda_graphs(
                engine, [StepBucket(mode=ExecMode.PREFILL, rows=[1, 4], contexts=[])]
            )
            == 0
        )

    buckets = [
        StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1, 4], contexts=[]),
        StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[1, 4], contexts=[]),
    ]
    with (
        mock.patch("torch.cuda.synchronize", lambda _dev=None: None),
        mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_WARMUP_TP_ALLREDUCE": "0"}),
    ):
        os.environ.pop("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC", None)
        captured = precapture_engine_cuda_graphs(
            engine, buckets, ctx_regimes=(0,), spec_widths=(3,)
        )

    # Descending order (4 before 1) and BOTH greedy 0.0 and stochastic 0.6 captured by default!
    assert [r for r, _t, _w in recorded_verify] == [4, 4, 1, 1]
    assert [t for _r, t, _w in recorded_verify] == [0.0, 0.6, 0.0, 0.6]
    assert [r for r, _t, _w in recorded_draft] == [4, 4, 1, 1]
    assert [t for _r, t, _w in recorded_draft] == [0.0, 0.6, 0.0, 0.6]
    assert captured == 8
    assert ws._precapture_readonly_kv is False
    assert cleared_mtp_slots == [0, 1, 2, 3]
    assert float(mtp._q_logits_slab[:4].abs().sum().item()) == 0.0
    assert float(mtp._q_logits_slab[4:].abs().sum().item()) > 0.0
    assert engine._slot_clean[:4] == [True] * 4


# ---------------------------------------------------------------------------
# 3. Engram Async H2D Overlap, Prefill Pipelining & Record272 Parity
# ---------------------------------------------------------------------------


def _make_mock_engram_layer(input_dim: int, hidden_size: int, hc_mult: int) -> nn.Module:
    mod = nn.Module()
    mod.wkv = nn.Linear(input_dim, hidden_size * (hc_mult + 1), bias=False, dtype=torch.bfloat16)
    torch.manual_seed(17)
    with torch.no_grad():
        mod.wkv.weight.normal_(0.0, 0.05)
    mod.q_weight = nn.Parameter(torch.ones((hc_mult, hidden_size), dtype=torch.bfloat16), requires_grad=False)
    mod.k_weight = nn.Parameter(torch.ones((hc_mult, hidden_size), dtype=torch.bfloat16), requires_grad=False)
    mod.qk_weight_f32 = torch.ones((hc_mult, hidden_size), dtype=torch.float32)
    mod.wkv_is_replicated = True
    return mod


def test_engram_prefill_per_layer_pipelining_order_and_exact_parity() -> None:
    cfg = _mini_cfg(engram_layer_ids=(1, 14), engram_head_dim=64, engram_n_heads=2, engram_max_ngram_size=4)
    ctrl_pipe = KeelEngramController(cfg, None, max_batch_tokens=256, device=torch.device("cpu"))
    ctrl_ref = KeelEngramController(cfg, None, max_batch_tokens=256, device=torch.device("cpu"))

    input_dim = ctrl_pipe.n_hash_cols * ctrl_pipe.head_dim
    for lid in (1, 14):
        m = _make_mock_engram_layer(input_dim, cfg.hidden_size, cfg.hc_mult)
        ctrl_pipe.layers[lid] = m  # type: ignore[assignment]
        ctrl_ref.layers[lid] = m  # type: ignore[assignment]

    num_tokens = 160
    bph = 64 + 2  # PackedFp8E8m0: 64 bytes weight + 2 bytes scale
    rows_bytes = 2 * num_tokens * ctrl_pipe.n_hash_cols * bph
    mask_bytes = num_tokens
    total_bytes = ((rows_bytes + mask_bytes + 4095) // 4096) * 4096
    fd = create_sealed_memfd("ipc-engram-pipe", total_bytes)
    try:
        mm = mmap.mmap(fd, total_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        rng = np.random.default_rng(42)
        packed = np.empty((2, num_tokens, ctrl_pipe.n_hash_cols, bph), dtype=np.uint8)
        packed[..., :64] = rng.integers(0x28, 0x3F, size=(2, num_tokens, ctrl_pipe.n_hash_cols, 64), dtype=np.uint8)
        packed[..., 64:] = 127  # UE8M0 = 1.0
        mask_arr = (np.arange(num_tokens) % 5 != 0).astype(np.uint8)
        mm[:rows_bytes] = packed.tobytes()
        mm[rows_bytes : rows_bytes + mask_bytes] = mask_arr.tobytes()
        mm.close()

        staging = AuxSharedBufferMapping(fd, total_bytes, readonly=True, pin_for_cuda=False, close_fd=True)
        fd = -1
        ref = StepEngramRef(
            format=0,
            buf_id=1,
            num_layers=2,
            n_hash_cols=ctrl_pipe.n_hash_cols,
            head_dim=64,
            num_tokens=num_tokens,
            rows_offset=0,
            rows_byte_len=rows_bytes,
            mask_offset=rows_bytes,
            mask_byte_len=mask_bytes,
        )
        try:
            # 1. Non-pipelined baseline
            ctrl_ref.begin_step_h2d(ref, staging, pipeline_layers=False)
            kv1_ref = ctrl_ref.layer_fused_inputs(1)
            kv14_ref = ctrl_ref.layer_fused_inputs(14)
            assert kv1_ref is not None and kv14_ref is not None

            # 2. Pipelined Prefill path (stages L1 -> wkv(L1) -> immediately stages L14 -> wkv(L14))
            ctrl_pipe.begin_step_h2d(ref, staging, pipeline_layers=True)
            assert ctrl_pipe._h2d_trace == [("h2d", 1)]
            assert 14 not in ctrl_pipe._layer_h2d_enqueued

            ctrl_pipe.launch_wkv_async(1)
            # Launching wkv(L1) must immediately enqueue deferred H2D for L14!
            assert ctrl_pipe._h2d_trace == [("h2d", 1), ("wkv", 1), ("h2d", 14)]
            kv1_pipe = ctrl_pipe.layer_fused_inputs(1)

            ctrl_pipe.launch_wkv_async(14)
            assert ctrl_pipe._h2d_trace == [("h2d", 1), ("wkv", 1), ("h2d", 14), ("wkv", 14)]
            kv14_pipe = ctrl_pipe.layer_fused_inputs(14)

            assert kv1_pipe is not None and kv14_pipe is not None
            assert torch.equal(kv1_pipe[0], kv1_ref[0])
            assert torch.equal(kv14_pipe[0], kv14_ref[0])
            assert kv1_pipe[3] is not None and kv1_ref[3] is not None
            assert torch.equal(kv1_pipe[3], kv1_ref[3])

            # 3. select_active_rows flushes deferred L14 safely if pruned before L14 runs!
            ctrl_pipe.begin_step_h2d(ref, staging, pipeline_layers=True)
            assert 14 not in ctrl_pipe._layer_h2d_enqueued
            sel = torch.tensor([0, 5, 10, 15], dtype=torch.long)
            ctrl_pipe.select_active_rows(sel)
            assert 14 in ctrl_pipe._layer_h2d_enqueued
            assert ctrl_pipe._active_rows is not None
            assert ctrl_pipe._active_rows.shape == (2, 4, input_dim)
        finally:
            staging.close()
    finally:
        if fd >= 0:
            os.close(fd)


def test_engram_async_static_h2d_external_event_ordering_mock() -> None:
    """Verify `_h2d_stream` overlap & `cudaEventWaitExternal` graph-capture ordering via mocks."""
    cfg = _mini_cfg(engram_layer_ids=(1, 14), engram_head_dim=64, engram_n_heads=2, engram_max_ngram_size=4)
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=32, device=torch.device("cpu"))
    input_dim = ctrl.n_hash_cols * ctrl.head_dim
    for lid in (1, 14):
        ctrl.layers[lid] = _make_mock_engram_layer(input_dim, cfg.hidden_size, cfg.hc_mult)  # type: ignore[assignment]

    events_log: list[tuple[str, str, str]] = []

    class _FakeEvent:
        def __init__(self, name: str) -> None:
            self.name = name
            self.cuda_event = hash(name) & 0xFFFF_FFFF or 1

        def record(self, stream: _FakeStream) -> None:
            events_log.append(("record", self.name, stream.name))

        def synchronize(self) -> None:
            events_log.append(("sync", self.name, "host"))

    class _FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name
            self.cuda_stream = hash(name) & 0xFFFF_FFFF or 2

        def wait_event(self, ev: _FakeEvent) -> None:
            events_log.append(("wait_normal", ev.name, self.name))

    cur_stream = _FakeStream("default")
    h2d_stream = _FakeStream("h2d")
    ctrl.device = SimpleNamespace(type="cuda")  # type: ignore[assignment]
    ctrl._h2d_stream = h2d_stream  # type: ignore[assignment]
    ctrl._h2d_done = _FakeEvent("h2d_done")  # type: ignore[assignment]
    ctrl._static_reuse_ev = _FakeEvent("static_reuse")  # type: ignore[assignment]
    ctrl._wkv_fork = {1: _FakeEvent("wkv1_fork"), 14: _FakeEvent("wkv14_fork")}  # type: ignore[assignment]
    ctrl._wkv_done = {1: _FakeEvent("wkv1_done"), 14: _FakeEvent("wkv14_done")}  # type: ignore[assignment]

    class _FakeStreamCtx:
        def __init__(self, stream: _FakeStream) -> None:
            self._s = stream

        def __enter__(self) -> None:
            events_log.append(("enter_stream", self._s.name, ""))

        def __exit__(self, *args: object) -> None:
            events_log.append(("exit_stream", self._s.name, ""))

    def _fake_ext_wait(stream: _FakeStream, ev: _FakeEvent) -> bool:
        events_log.append(("wait_external", ev.name, stream.name))
        return True

    static_rows = torch.zeros((2, 4, input_dim), dtype=torch.bfloat16)
    static_mask = torch.ones((4,), dtype=torch.bool)

    with (
        mock.patch("torch.cuda.current_stream", lambda _dev=None: cur_stream),
        mock.patch("torch.cuda.stream", lambda s: _FakeStreamCtx(s)),
        mock.patch("torch.cuda.is_current_stream_capturing", lambda: True),
        mock.patch(
            "vllm.keel.models.deepseek_v41.engram.async_static_h2d_enabled",
            lambda: True,
        ),
        mock.patch(
            "vllm.keel.models.deepseek_v41.engram._stream_wait_event_external",
            _fake_ext_wait,
        ),
    ):
        # Even during dummy precapture (_static_h2d_pending=False), bind_static_inputs leaves
        # _h2d_waited=False so the captured graph embeds wait_external(h2d_done) on the fork branch!
        ctrl.bind_static_inputs(static_rows, static_mask)
        assert ctrl._h2d_waited is False

        ctrl.launch_wkv_async(1)
        assert ctrl._h2d_waited is True

    # Verify Layer 0 (default stream) NEVER waited on h2d_done, while h2d fork branch waited externally!
    assert ("wait_external", "h2d_done", "h2d") in events_log
    assert ("wait_normal", "h2d_done", "default") not in events_log
    assert ("wait_external", "h2d_done", "default") not in events_log
    ext_idx = events_log.index(("wait_external", "h2d_done", "h2d"))
    wkv_enter_idx = events_log.index(("enter_stream", "h2d", ""))
    assert ext_idx < wkv_enter_idx

    # Env override KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_STATIC_H2D=0 cleanly disables async static H2D.
    with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_STATIC_H2D": "0"}):
        assert async_static_h2d_enabled() is False


def _scalar_rust_hash_token_layer(
    hasher: Record272Hasher,
    layer_idx: int,
    req_idx: int,
    tok_idx: int,
    chunk_start_pos: int,
    pos: int,
    tokens: list[int],
    lookback_tokens: list[int],
    token_map: list[int],
    dead_tokens: set[int],
) -> list[int]:
    """Direct 1:1 scalar translation of Rust `hash.rs::EngramHasher::hash_token_layer`."""
    mults = [int(x) for x in hasher.multipliers[layer_idx].tolist()]
    primes = [int(x) for x in hasher.primes[layer_idx].tolist()]
    offsets = [int(x) for x in hasher.offsets[layer_idx].tolist()]
    pad_c = hasher.pad_compressed_id
    lb_depth = hasher.lookback_depth
    mask64 = (1 << 64) - 1

    def comp_src(tok: int) -> int:
        if tok in dead_tokens:
            return -1
        return token_map[tok] if 0 <= tok < len(token_map) else pad_c

    blocked = False
    rolling_u64 = 0
    out = [0] * hasher.n_hash_cols
    for shift, mult in enumerate(mults):
        lb_pos = pos - shift
        if lb_pos >= chunk_start_pos:
            b_idx = max(0, tok_idx - shift)
            src = comp_src(tokens[b_idx])
        else:
            col = chunk_start_pos - 1 - lb_pos
            if 0 <= col < lb_depth:
                wtok = lookback_tokens[req_idx * lb_depth + col]
                src = comp_src(wtok) if wtok >= 0 else pad_c
            else:
                src = pad_c
        if lb_pos < 0 or src == -1:
            blocked = True
        val = pad_c if blocked else src
        rolling_u64 ^= ((val & mask64) * (mult & mask64)) & mask64
        if shift > 0:
            # Convert u64 back to signed i64 for Rust `rem_euclid`.
            rolling_i64 = rolling_u64 - (1 << 64) if rolling_u64 >= (1 << 63) else rolling_u64
            base_col = (shift - 1) * hasher.n_heads
            for h in range(hasher.n_heads):
                col = base_col + h
                p = primes[col]
                rem = rolling_i64 % p
                if rem < 0:
                    rem += p
                out[col] = rem + offsets[col]
    return out


def test_record272_binary_layout_hash_parity_and_direct_shm_lookup() -> None:
    # 1. Exact page-packing geometry matching Rust table.rs (15 records / 4096 B page, 272 B/record).
    assert ENGRAM_RECORD272_BYTES == 272
    assert ENGRAM_RECORDS_PER_PAGE == 15
    assert ENGRAM_PAGE_BYTES == 4096
    assert record272_offset(0) == 0
    assert record272_offset(1) == 272
    assert record272_offset(14) == 14 * 272
    assert record272_offset(15) == 4096
    assert record272_offset(16) == 4096 + 272
    assert record272_offset(30) == 2 * 4096
    assert packed_record272_bytes(1) == 4096
    assert packed_record272_bytes(15) == 4096
    assert packed_record272_bytes(16) == 8192
    assert packed_record272_bytes(45) == 3 * 4096

    # 2. Vectorized Record272Hasher bit-exact match against scalar Rust hash.rs logic.
    vocab_size = 256
    token_map = [(i * 3 + 5) % 128 for i in range(vocab_size)]
    dead_tokens = {99, 100}
    cfg = Record272LayoutConfig(
        layer_ids=(1, 14),
        num_embeddings=(4096, 4096),
        max_ngram_size=4,
        n_heads=4,
        head_dim=ENGRAM_RECORD272_HEAD_DIM,
        engram_vocab_size=128,
        compressed_vocab_size=128,
        pad_token_id=0,
        token_map=tuple(token_map),
        dead_token_ids=tuple(sorted(dead_tokens)),
    )
    hasher = Record272Hasher(cfg)
    # Multipliers are deterministic odd int64s matching default_multipliers.
    mults = engram_default_multipliers((1, 14), 4, 128)
    assert hasher.multipliers.tolist() == mults
    assert all((m & 1) == 1 for row in mults for m in row)

    # Multi-request batch exercising: pos=0 padding, lookback across chunk boundary, dead token, OOB token.
    query_starts = [0, 4, 7]
    positions = [0, 1, 2, 3, 10, 11, 12]
    tokens = [12, 34, 99, 56, 78, 100, 300]
    lookback_tokens = [-1, -1, -1, 41, 42, -1]  # req0 at pos=0, req1 has 2 lookback tokens

    row_ids, active_mask = hasher.hash_batch(query_starts, positions, lookback_tokens, tokens)
    assert row_ids.shape == (2, 7, hasher.n_hash_cols)
    assert active_mask.tolist() == [True, True, False, True, True, False, True]

    for l_idx in range(2):
        for r_idx in range(2):
            s = query_starts[r_idx]
            e = query_starts[r_idx + 1]
            cstart_pos = positions[s]
            for t_idx in range(s, e):
                expected = _scalar_rust_hash_token_layer(
                    hasher,
                    l_idx,
                    r_idx,
                    t_idx,
                    cstart_pos,
                    positions[t_idx],
                    tokens,
                    lookback_tokens,
                    token_map,
                    dead_tokens,
                )
                assert row_ids[l_idx, t_idx].tolist() == expected

    # 3. Direct zero-UDS Record272ShmLookup over sealed memfd AuxSharedBufferMapping!
    layer_mappings: dict[int, AuxSharedBufferMapping] = {}
    layer_raw_weights: dict[int, np.ndarray] = {}
    layer_raw_scales: dict[int, np.ndarray] = {}
    try:
        for l_idx, lid in enumerate(cfg.layer_ids):
            num_emb = cfg.num_embeddings[l_idx]
            byte_len = packed_record272_bytes(num_emb)
            fd = create_sealed_memfd(f"ipc-rec272-l{lid}", byte_len)
            mm = mmap.mmap(fd, byte_len, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            w = np.empty((num_emb, ENGRAM_RECORD272_HEAD_DIM), dtype=np.uint8)
            s = np.full((num_emb, ENGRAM_RECORD272_SCALE_COLS), 127, dtype=np.uint8)
            for row in range(num_emb):
                w[row] = 0x28 + ((row + lid + np.arange(ENGRAM_RECORD272_HEAD_DIM)) % 24).astype(np.uint8)
                off = record272_offset(row)
                mm[off : off + 256] = w[row].tobytes()
                mm[off + 256 : off + 264] = s[row].tobytes()
                mm[off + 264 : off + 272] = b"\x00" * 8
            mm.close()
            layer_raw_weights[lid] = w
            layer_raw_scales[lid] = s
            layer_mappings[lid] = AuxSharedBufferMapping(
                fd, byte_len, readonly=True, pin_for_cuda=False, close_fd=True
            )

        lookup = Record272ShmLookup.from_aux_buffers(cfg, layer_mappings)
        gathered_u8, mask_out = lookup.gather_packed_fp8(
            query_starts, positions, lookback_tokens, tokens
        )
        assert gathered_u8.shape == (2, 7, hasher.n_hash_cols, ENGRAM_RECORD272_PACKED_BYTES)
        assert mask_out.tolist() == active_mask.tolist()

        # Verify every gathered byte matches the exact row in the table!
        for l_idx, lid in enumerate(cfg.layer_ids):
            for t in range(7):
                for c in range(hasher.n_hash_cols):
                    rid = int(row_ids[l_idx, t, c])
                    assert np.array_equal(gathered_u8[l_idx, t, c, :256], layer_raw_weights[lid][rid])
                    assert np.array_equal(gathered_u8[l_idx, t, c, 256:], layer_raw_scales[lid][rid])

        # Verify KeelEngramController.lookup_from_record272_into_static produces exact BF16 + pad zeros!
        m_cfg = _mini_cfg(
            engram_layer_ids=(1, 14),
            engram_head_dim=256,
            engram_n_heads=4,
            engram_max_ngram_size=4,
        )
        ctrl = KeelEngramController(m_cfg, None, max_batch_tokens=16, device=torch.device("cpu"))
        bucket_rows = 10
        static_rows = torch.full(
            (2, bucket_rows, hasher.n_hash_cols * 256), 99.0, dtype=torch.bfloat16
        )
        static_mask = torch.ones((bucket_rows,), dtype=torch.bool)
        ctrl.lookup_from_record272_into_static(
            lookup,
            query_starts,
            positions,
            lookback_tokens,
            tokens,
            static_rows,
            static_mask,
            num_reqs=7,
        )
        ref_bf16 = dequant_packed_fp8_e8m0_to_bf16(torch.from_numpy(gathered_u8), 256).reshape(
            2, 7, -1
        )
        assert torch.equal(static_rows[:, :7], ref_bf16)
        assert torch.all(static_rows[:, 7:] == 0)
        assert static_mask[:7].tolist() == active_mask.tolist()
        assert static_mask[7:].tolist() == [False, False, False]
    finally:
        for m in layer_mappings.values():
            m.close()


# ---------------------------------------------------------------------------
# 4. Vectorized apply_ops Batching & PrefillMetadataPacker Equivalence
# ---------------------------------------------------------------------------


def test_apply_set_page_table_batch_coalescing_and_equivalence() -> None:
    assert coalesce_slot_spans([0, 1, 2, 3], max_gap=8) == [(0, 4)]
    assert coalesce_slot_spans([0, 1, 50, 51], max_gap=8) == [(0, 2), (50, 52)]
    assert coalesce_slot_spans([0, 5, 10], max_gap=8) == [(0, 11)]

    cfg = _mini_cfg(engram_layer_ids=())
    ws_seq = DeepSeekV41Workspace(cfg, max_seqs=80, max_batch_tokens=2048, device=torch.device("cpu"))
    ws_vec = DeepSeekV41Workspace(cfg, max_seqs=80, max_batch_tokens=2048, device=torch.device("cpu"))

    # Dense B=64 admission (2*64 = 128 SetPageTableOps): should coalesce into only 4 H2D copies!
    updates: list[tuple[int, int, int, list[int]]] = []
    for s in range(64):
        mla_pages = [s * 10 + p for p in range(6)]
        idx_pages = mla_pages if (s % 5 != 0) else [s * 10 + p + 1 for p in range(6)]
        updates.append((s, KIND_MLA_LATENT, 0, mla_pages))
        updates.append((s, KIND_INDEX_K, 0, idx_pages))
        ws_seq.set_slot_pages(s, KIND_MLA_LATENT, 0, mla_pages)
        ws_seq.set_slot_pages(s, KIND_INDEX_K, 0, idx_pages)

    h2d_copies = apply_set_page_table_batch(ws_vec, updates)
    assert h2d_copies == 4  # 1 MLA table + 1 MLA counts + 1 IDX table + 1 IDX counts (vs 256!)

    assert torch.equal(ws_vec.slot_page_table_mla, ws_seq.slot_page_table_mla)
    assert torch.equal(ws_vec.slot_page_table_idx, ws_seq.slot_page_table_idx)
    assert torch.equal(ws_vec.slot_page_counts, ws_seq.slot_page_counts)
    assert torch.equal(ws_vec.slot_page_counts_idx, ws_seq.slot_page_counts_idx)
    assert ws_vec._slot_mla_len == ws_seq._slot_mla_len
    assert ws_vec._slot_idx_len == ws_seq._slot_idx_len
    assert ws_vec._slot_mla_eq_idx == ws_seq._slot_mla_eq_idx

    # Test sparse updates + dynamic growth past initial max_pages_cap!
    grow_first = ws_seq.max_pages_cap - 2
    sparse_updates = [
        (2, KIND_MLA_LATENT, grow_first, [101, 102, 103, 104]),
        (75, KIND_MLA_LATENT, 0, [201, 202]),
        (75, KIND_INDEX_K, 0, [201, 202]),
    ]
    for s, k, fp, ps in sparse_updates:
        ws_seq.set_slot_pages(s, k, fp, ps)
    sparse_copies = apply_set_page_table_batch(ws_vec, sparse_updates)
    assert sparse_copies == 6  # 2 sparse MLA spans (table+cnt = 4) + 1 IDX span (table+cnt = 2)
    assert torch.equal(ws_vec.slot_page_table_mla, ws_seq.slot_page_table_mla)
    assert torch.equal(ws_vec.slot_page_table_idx, ws_seq.slot_page_table_idx)
    assert ws_vec._slot_mla_eq_idx == ws_seq._slot_mla_eq_idx


def test_apply_ops_vectorized_exact_equivalence_with_engine_apply_ops() -> None:
    cfg = _mini_cfg(engram_layer_ids=())
    eng_seq = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=64, max_batch_tokens=2048, dry_run=True, device="cpu"
    )
    eng_vec = DeepSeekV41KeelEngine(
        config=cfg, max_seqs=64, max_batch_tokens=2048, dry_run=True, device="cpu"
    )
    eng_seq.load_weights()
    eng_vec.load_weights()
    for engine in [eng_seq, eng_vec]:
        init_graph_slots(engine, 256)
    ops_stream = []
    for i in range(32):
        ops_stream.extend(
            admit_graph_slot(i, SamplingParams(seed=100 + i), [4 * i, 4 * i + 1], 64)
        )
    ops_stream.extend(
        [
            replace(ops_stream[1], region_id=999),
            replace(ops_stream[0], slot_ref=c.SlotRef(999, 1), stream_id=33),
            c.ReleaseOp(c.SlotRef(3, 1)),
            replace(ops_stream[9], slot_ref=c.SlotRef(3, 2), stream_id=34),
            replace(ops_stream[10], slot_ref=c.SlotRef(3, 2), pages=[177, 178, 179]),
            # Slot 19 still owns page 77. Reject the entire overlapping remap.
            replace(ops_stream[10], slot_ref=c.SlotRef(3, 2), pages=[77, 78, 79]),
        ]
    )
    sequential = []
    for ticket, op in enumerate(ops_stream, 1):
        sequential.extend(eng_seq.run_batch(c.StepSubmit(ticket, [op])).op_statuses)
    vector = eng_vec.run_batch(c.StepSubmit(1, ops_stream)).op_statuses
    assert [x.status for x in sequential] == [x.status for x in vector]
    assert sum(x.status != p.OpStatusKind.OK for x in vector[:-1]) == 2
    assert vector[-1].status == p.OpStatusKind.FAILED
    assert eng_vec.workspace.slot_page_table_mla[3, :3].tolist() == [177, 178, 179]
    ws_s = eng_seq.workspace
    ws_v = eng_vec.workspace
    assert ws_s is not None and ws_v is not None
    assert torch.equal(ws_v.slot_page_table_mla, ws_s.slot_page_table_mla)
    assert torch.equal(ws_v.slot_page_table_idx, ws_s.slot_page_table_idx)
    assert torch.equal(ws_v.slot_page_counts, ws_s.slot_page_counts)
    assert torch.equal(ws_v.slot_page_counts_idx, ws_s.slot_page_counts_idx)
    assert torch.equal(ws_v.rng_seed, ws_s.rng_seed)
    assert torch.equal(ws_v.rng_counter, ws_s.rng_counter)
    assert torch.equal(ws_v.last_sampled_tokens, ws_s.last_sampled_tokens)
    assert ws_v._slot_mla_eq_idx == ws_s._slot_mla_eq_idx
    assert eng_vec._slot_clean == eng_seq._slot_clean


def test_prefill_metadata_packer_p8192_equivalence() -> None:
    packer = PrefillMetadataPacker("cpu", initial_slab_ints=4096)
    rng = np.random.default_rng(2026)

    # Ragged B=64, total T=8192 batch (forces dynamic slab growth too!)
    num_reqs = 64
    member_slots = list(range(num_reqs))
    member_positions = [int(x) for x in rng.integers(0, 512, size=num_reqs).tolist()]
    member_qlens = [128] * num_reqs
    # Make lengths ragged while keeping sum == 8192.
    for i in range(0, num_reqs, 2):
        delta = int(rng.integers(1, 60))
        member_qlens[i] += delta
        member_qlens[i + 1] -= delta
    assert sum(member_qlens) == 8192
    flat_tokens = [int(x) for x in rng.integers(1, 50000, size=8192).tolist()]

    page_tables: dict[tuple[int, int], list[int]] = {}
    for s, pos0, qlen in zip(member_slots, member_positions, member_qlens, strict=True):
        npages = (pos0 + qlen + 63) // 64
        page_tables[(s, KIND_MLA_LATENT)] = [s * 32 + p for p in range(npages)]

    packed = packer.pack(
        member_slots=member_slots,
        member_positions=member_positions,
        member_query_lens=member_qlens,
        flat_tokens=flat_tokens,
        page_tables=page_tables,
        causal_mode="token",
    )
    assert packed.num_tokens == 8192
    assert packed.num_reqs == 64

    # Scalar reference verification
    exp_pos: list[int] = []
    exp_ridx: list[int] = []
    exp_qsl = [0]
    for r, (pos0, qlen) in enumerate(zip(member_positions, member_qlens, strict=True)):
        exp_qsl.append(exp_qsl[-1] + qlen)
        for off in range(qlen):
            exp_pos.append(pos0 + off)
            exp_ridx.append(r)

    assert packed.input_ids.tolist() == flat_tokens
    assert packed.positions.tolist() == exp_pos
    assert packed.token_req_idx.tolist() == exp_ridx
    assert packed.causal_limits.tolist() == [p + 1 for p in exp_pos]
    assert packed.query_start_loc.tolist() == exp_qsl
    assert packed.query_start_loc_cpu.tolist() == exp_qsl
    assert packed.req_slot_ids.tolist() == member_slots
    assert packed.committed_tokens.tolist() == member_positions
    assert packed.new_ends.tolist() == [p + q for p, q in zip(member_positions, member_qlens)]
    assert packed.seq_lens.tolist() == packed.new_ends.tolist()
    assert packed.block_table is not None
    max_p = max(len(v) for v in page_tables.values())
    assert packed.block_table.shape == (64, max_p)
    for r, s in enumerate(member_slots):
        ps = page_tables[(s, KIND_MLA_LATENT)]
        assert packed.block_table[r, : len(ps)].tolist() == ps
        if len(ps) < max_p:
            assert all(x == -1 for x in packed.block_table[r, len(ps) :].tolist())

    # Request-level causal mode check + workspace page table zero-H2D gather check.
    cfg = _mini_cfg(engram_layer_ids=())
    ws = DeepSeekV41Workspace(cfg, max_seqs=64, max_batch_tokens=8192, device=torch.device("cpu"))
    apply_set_page_table_batch(
        ws, [(s, KIND_MLA_LATENT, 0, page_tables[(s, KIND_MLA_LATENT)]) for s in member_slots]
    )
    packed_req = packer.pack(
        member_slots=member_slots,
        member_positions=member_positions,
        member_query_lens=member_qlens,
        flat_tokens=flat_tokens,
        workspace=ws,
        causal_mode="request",
    )
    assert packed_req.block_table is not None
    assert torch.equal(packed_req.block_table, packed.block_table)
    exp_req_clim: list[int] = []
    for pos0, qlen in zip(member_positions, member_qlens, strict=True):
        exp_req_clim.extend([pos0 + qlen] * qlen)
    assert packed_req.causal_limits.tolist() == exp_req_clim
