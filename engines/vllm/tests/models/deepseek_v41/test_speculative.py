# SPDX-License-Identifier: Apache-2.0
"""Closed-loop verification with confidence estimates and suffix drafts."""

from __future__ import annotations

import pytest
import torch

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.adaptive_verify import (
    ADAPTIVE_VERIFY_VW_FEATURE,
    CONFIDENCE_MASS_EXT_NAME,
    decode_confidence_mass_payload,
    encode_confidence_mass_payload,
    encode_optional_ext_record,
    reference_adaptive_verify_plan,
    reference_counterfactual_survival_masses,
    unpack_confidence_mass_words,
)
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import CudaGraphBucketRunner
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    GATHER_FLAG_ADAPTIVE_VERIFY,
    GATHER_FLAG_COMPUTE_CONF_MASS,
    INPUT_SRC_DRAFT_BUFFER,
    INPUT_SRC_TOKENS,
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState


def _has_native_ops() -> bool:
    if not (torch.cuda.is_available() and ops.has_native_ops()):
        return False
    ns = getattr(torch.ops, "keel_deepseek_v41", None)
    if ns is None or not hasattr(ns, "compute_adaptive_verify_plan"):
        return False
    op = ns.compute_adaptive_verify_plan
    schema = str(getattr(getattr(op, "default", op), "_schema", ""))
    return "out_conf_mass" in schema and "input_source_flags" in schema


def test_confidence_mass_codec_roundtrip() -> None:
    payload = encode_confidence_mass_payload(18234, 24910, 29100, 2715, [4, 2, 1, 0, 3])
    m3, m4, m5, s5, sel_k = decode_confidence_mass_payload(payload)
    assert (m3, m4, m5, s5) == (18234, 24910, 29100, 2715)
    assert sel_k == [4, 2, 1, 0, 3]

    payload_no_k = encode_confidence_mass_payload(12000, 15000, 16000, 140)
    assert len(payload_no_k) == 8
    assert decode_confidence_mass_payload(payload_no_k) == (12000, 15000, 16000, 140, [])

    rec = encode_optional_ext_record(17, payload)
    assert len(rec) % 8 == 0
    assert len(rec) == 8 + 16  # 13-byte payload padded to 16
    assert rec[2:4] == b"\x00\x00"  # required = False
    assert ADAPTIVE_VERIFY_VW_FEATURE == "vendor.keel.adaptive_verify_vw"
    assert CONFIDENCE_MASS_EXT_NAME == "vendor.deepseek_v41.confidence_mass"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_ops(), reason="native CUDA ops unavailable")
@pytest.mark.parametrize(
    "B,K,do_adaptive,row_budget,pattern",
    [
        (8, 4, False, 40, "high_entropy"),
        (8, 4, False, 40, "low_entropy"),
        (8, 5, False, 48, "low_entropy"),
        (32, 4, False, 160, "mixed"),
        (64, 4, True, 192, "mixed"),
        (64, 4, True, 256, "mixed_with_suffix"),
        (96, 4, True, 288, "heavy_ties"),
        (128, 4, True, 384, "mixed_with_suffix"),
    ],
)
def test_gpu_counterfactual_mass_and_mixed_suffix_exact_parity(
    B: int,
    K: int,
    do_adaptive: bool,
    row_budget: int,
    pattern: str,
) -> None:
    torch.manual_seed(2026 + B * 13 + K * 7 + int(do_adaptive))
    device = torch.device("cuda")
    max_seqs = 256
    req_cap = B + 1
    sentinel_req = B
    row_cap = max(row_budget, B * (K + 1))

    slots = torch.randperm(max_seqs, device=device, dtype=torch.int32)[:B]
    req_slot_ids = torch.full((req_cap,), -1, device=device, dtype=torch.int32)
    req_slot_ids[:B] = slots

    ws_conf = torch.ones((max_seqs, 5), device=device, dtype=torch.float32)
    if pattern == "high_entropy":
        probs_b = 0.20 + 0.25 * torch.rand((B, 5), device=device)
    elif pattern == "low_entropy":
        probs_b = 0.78 + 0.18 * torch.rand((B, 5), device=device)
    elif pattern == "heavy_ties":
        choices = torch.tensor([0.1, 0.5, 0.75, 1.0], device=device)
        probs_b = choices[torch.randint(0, len(choices), (B, 5), device=device)]
    else:
        probs_b = torch.empty((B, 5), device=device)
        probs_b[: B // 2] = 0.20 + 0.15 * torch.rand((B // 2, 5), device=device)
        probs_b[B // 2 :] = 0.80 + 0.15 * torch.rand((B - B // 2, 5), device=device)
    ws_conf[slots.long()] = probs_b

    src_flags_list = [INPUT_SRC_DRAFT_BUFFER] * B
    if pattern == "mixed_with_suffix":
        for b in range(0, B, 8):
            src_flags_list[b] = INPUT_SRC_TOKENS
            # Deliberately give tiny neural confidence to suffix slots: kernel must override to p=1.0!
            ws_conf[slots[b].long()].fill_(0.05)

    input_source_flags = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    input_source_flags[:B] = torch.tensor(src_flags_list, device=device, dtype=torch.int32)

    sched_qlens = [K + 1] * B
    committed = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    committed[:B] = torch.arange(100, 100 + B * 5, 5, device=device, dtype=torch.int32)
    query_spans = torch.zeros((req_cap, 3), device=device, dtype=torch.int32)
    for b in range(B):
        query_spans[b, 0] = b * (K + 1)
        query_spans[b, 1] = K + 1
        query_spans[b, 2] = int(committed[b].item())
    spans_orig = query_spans.clone()

    row_requests = torch.full((row_cap,), sentinel_req, device=device, dtype=torch.int32)
    positions_i32 = torch.zeros((row_cap,), device=device, dtype=torch.int32)
    device_rows = torch.tensor([B * (K + 1)], device=device, dtype=torch.int32)
    device_reqs = torch.tensor([B], device=device, dtype=torch.int32)
    seq_lens = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    new_ends = torch.zeros((req_cap,), device=device, dtype=torch.int32)
    query_start_loc = torch.zeros((req_cap + 1,), device=device, dtype=torch.int32)
    out_selected_k = torch.full((req_cap,), -1, device=device, dtype=torch.int32)
    out_conf_mass = torch.zeros((2,), device=device, dtype=torch.int32)

    gflags = GATHER_FLAG_COMPUTE_CONF_MASS | (GATHER_FLAG_ADAPTIVE_VERIFY if do_adaptive else 0)
    torch.ops.keel_deepseek_v41.compute_adaptive_verify_plan(
        req_slot_ids,
        device_reqs,
        torch.tensor([gflags], device=device, dtype=torch.int32),
        ws_conf,
        committed,
        torch.tensor([row_budget], device=device, dtype=torch.int32),
        torch.tensor([0.0], device=device, dtype=torch.float32),
        query_spans,
        row_requests,
        positions_i32,
        device_rows,
        seq_lens,
        new_ends,
        query_start_loc,
        None,
        None,
        None,
        out_selected_k,
        sentinel_req,
        input_source_flags,
        out_conf_mass,
    )

    w0, w1 = out_conf_mass.cpu().tolist()
    m3_q, m4_q, m5_q, s5_q = unpack_confidence_mass_words(w0, w1)
    ref_m3, ref_m4, ref_m5, ref_s5 = reference_counterfactual_survival_masses(
        probs_b,
        sched_qlens,
        input_source_flags=src_flags_list,
        draft_buffer_flag=INPUT_SRC_DRAFT_BUFFER,
    )
    assert abs(m3_q / 10000.0 - ref_m3) <= 2e-4
    assert abs(m4_q / 10000.0 - ref_m4) <= 2e-4
    assert abs(m5_q / 10000.0 - ref_m5) <= 2e-4
    assert abs(s5_q / 10000.0 - ref_s5) <= 2e-4

    if not do_adaptive:
        # Uniform path must NOT mutate query_spans and must report full cap_k.
        assert torch.equal(query_spans, spans_orig)
        assert out_selected_k[:B].cpu().tolist() == [K] * B
    else:
        ref_k, ref_origins = reference_adaptive_verify_plan(
            probs_b,
            sched_qlens,
            row_budget,
            input_source_flags=src_flags_list,
            draft_buffer_flag=INPUT_SRC_DRAFT_BUFFER,
        )
        got_k = out_selected_k[:B].cpu().tolist()
        assert got_k == ref_k
        assert int(device_rows.item()) == len(ref_origins)
        if pattern == "mixed_with_suffix":
            # Every suffix slot received p=1.0 and must keep all K drafts!
            for b in range(0, B, 8):
                assert got_k[b] == K


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_ops(), reason="native CUDA ops unavailable")
def test_mixed_suffix_and_draft_buffer_adaptive_verify_gather_tokens() -> None:
    """Mixed INPUT_SRC_TOKENS + INPUT_SRC_DRAFT_BUFFER populates exact compacted input_ids on GPU."""
    device = torch.device("cuda")
    cfg = DeepSeekV41Config.from_dict(
        {
            "vocab_size": 4096,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "n_mtp_layers": 1,
            "num_attention_heads": 4,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 64,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 8,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 2, 1, 1],
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "dspark_target_layer_ids": [2, 3],
            "dspark_markov_rank": 16,
            "enable_confidence_head": True,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=64,
        max_spec_tokens=4,
    )
    B = 32
    ws = DeepSeekV41Workspace(cfg, max_seqs=40, max_batch_tokens=256, device=device)
    for b in range(B):
        ws.reset_slot(b, valid_start=0)
        ws.set_slot_pages(b, KIND_MLA_LATENT, 0, [b])
        ws.set_slot_pages(b, KIND_INDEX_K, 0, [b])
        ws.last_sampled_tokens[b] = 100 + b
        ws.draft_tokens[b, :4] = torch.tensor(
            [200 + b, 300 + b, 400 + b, 500 + b], dtype=torch.int32, device=device
        )
        # Low neural probs for even slots, high for odd; slots 0, 4, 8 use host SuffixDrafter tokens!
        p = 0.2 if (b % 2 == 0) else 0.9
        ws.draft_confidence_probs[b, :4].fill_(p)

    bufs = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=B,
        cfg=cfg,
        workspace=ws,
        ctx_regime=0,
        stochastic=False,
        verify_width=3,
        ragged_verify=True,
    )
    src_flags = [INPUT_SRC_DRAFT_BUFFER] * B
    member_tokens = [[100 + b, 200 + b, 300 + b, 400 + b, 500 + b] for b in range(B)]
    for b in (0, 4, 8):
        src_flags[b] = INPUT_SRC_TOKENS
        # Distinct host anchor + host suffix drafts that differ from workspace GPU buffers!
        member_tokens[b] = [1000 + b, 1100 + b, 1200 + b, 1300 + b, 1400 + b]
        ws.draft_confidence_probs[b, :4].fill_(0.01)

    ok = bufs.populate_verify(
        member_slots=list(range(B)),
        member_positions=[10] * B,
        member_tokens=member_tokens,
        temperatures=[0.0] * B,
        draft_temperatures=[0.0] * B,
        input_source_flags=src_flags,
        adaptive_verify=True,
        adaptive_row_budget=B * 3,
        adaptive_min_survival=0.0,
        compute_conf_mass=True,
    )
    assert ok
    bufs.gather_workspace_state()
    torch.cuda.synchronize(device)

    spans = bufs.query_spans[:B].cpu().tolist()
    got_ids = bufs.input_ids[: int(bufs.device_rows.item())].cpu().tolist()
    got_k = bufs.adaptive_selected_k[:B].cpu().tolist()
    for b in (0, 4, 8):
        rb, rc, _p0 = spans[b]
        assert got_k[b] == 4
        assert rc == 5
        assert got_ids[rb : rb + 5] == [1000 + b, 1100 + b, 1200 + b, 1300 + b, 1400 + b]
        assert bufs.draft_mat[b, :4].cpu().tolist() == [1100 + b, 1200 + b, 1300 + b, 1400 + b]
    for b in range(B):
        if b in (0, 4, 8):
            continue
        rb, rc, _p0 = spans[b]
        assert rc == 1 + got_k[b]
        expected_ids = [100 + b, 200 + b, 300 + b, 400 + b, 500 + b][:rc]
        assert got_ids[rb : rb + rc] == expected_ids


@pytest.mark.gpu
@pytest.mark.skipif(not _has_native_ops(), reason="native CUDA ops unavailable")
def test_authoritative_target_vw_and_zero_sync_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """StepBatch target_vw drives ragged vw=3/4 vs uniform vw=5 with single-DMA telemetry."""
    from tests.keel.helpers.ragged import _GpuRaggedVerifyTestModel, _mini_gpu_cfg

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY", "auto")
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_WIDTH", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B", "32")

    torch.manual_seed(77)
    device = torch.device("cuda")
    cfg = _mini_gpu_cfg(vocab_size=ops.VOCAB_SIZE)
    B = 32
    ws = DeepSeekV41Workspace(cfg, max_seqs=40, max_batch_tokens=256, device=device)
    model = _GpuRaggedVerifyTestModel(cfg, ws, device=device)
    ws.bind_mla_latent_pool(
        [
            torch.zeros(
                (40, (cfg.page_tokens // cfg.compress_ratios[lid]) * 288),
                dtype=torch.uint8,
                device=device,
            )
            for lid in cfg.kv_source_layer_ids
        ]
    )
    for b in range(B):
        ws.reset_slot(b, valid_start=0)
        ws.set_slot_pages(b, KIND_MLA_LATENT, 0, [b])
        ws.set_slot_pages(b, KIND_INDEX_K, 0, [b])
        ws.swa_early_valid_end[b] = 4
        ws.swa_late_valid_end[b] = 4
        ws.last_sampled_tokens[b] = 5
        ws.draft_tokens[b, :4] = torch.tensor([6, 7, 8, 9], dtype=torch.int32, device=device)
        p = 0.9 if (b < B // 2) else 0.25
        ws.draft_confidence_probs[b, :4].fill_(p)

    runner = CudaGraphBucketRunner(device, rank=0, tp_size=1)
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[B], contexts=[1024])])
    exec_v = SpecVerifyExecutor(
        cfg,
        ws,
        model,
        DeepSeekV41StepMetadataBuilder(cfg, ws),
        rank=0,
        tp_size=1,
        cuda_graph_runner=runner,
    )
    toks = [[5, 6, 7, 8, 9] for _ in range(B)]
    states = [
        SlotState(slot=b, position=4, max_new_tokens=128, sampling=SamplingParams(temperature=0.0))
        for b in range(B)
    ]

    # Precapture (B=32, vw=3/4/5) Verify CUDA Graphs matching graph_precapture.
    slots = list(range(B))
    runner._precapturing = True
    for pre_vw in (3, 4, 5):
        snap = ws.snapshot_slots_for_capture(slots)
        exec_v.execute(
            member_slots=slots,
            member_positions=[4] * B,
            member_tokens=[toks[b][:pre_vw] for b in range(B)],
            temperatures=[0.0] * B,
            input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
            slot_states=states,
            update_engram_lookback=False,
        )
        ws.restore_slots_from_capture(snap)
    runner._precapturing = False
    assert len(runner._graphs) == 3

    # 1. Authoritative target_verify_width=3 -> ragged vw=3 + telemetry!
    out3 = exec_v.execute(
        member_slots=slots,
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
        target_verify_width=3,
        closed_loop_only=True,
    )
    assert len(runner._graphs) == 3
    assert out3.adaptive_verify_used is True
    assert out3.confidence_mass_words is not None
    assert out3.adaptive_selected_k_cpu is not None
    assert sum(out3.adaptive_selected_k_cpu) == 2 * B
    m3, m4, m5, s5 = unpack_confidence_mass_words(*out3.confidence_mass_words)
    assert 0 < m3 < m4 < m5

    # 2. Authoritative target_verify_width=5 -> full uniform vw=5 + telemetry still emitted!
    out5 = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
        target_verify_width=5,
        closed_loop_only=True,
    )
    assert out5.adaptive_verify_used is False
    assert out5.confidence_mass_words == out3.confidence_mass_words

    # 3. Async D2H single-DMA telemetry path!
    out3_async = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
        async_d2h=True,
        target_verify_width=3,
        closed_loop_only=True,
    )
    assert out3_async.adaptive_verify_used is True
    assert out3_async.d2h_pin_has_telemetry is True
    assert out3_async.d2h_pin is not None
    if out3_async.d2h_event is not None:
        out3_async.d2h_event.synchronize()
    slab = out3_async.d2h_pin.tolist()
    rc = out3_async.d2h_req_cap
    assert slab[2 * rc : 2 * rc + B] == out3.adaptive_selected_k_cpu
    assert (int(slab[3 * rc]), int(slab[3 * rc + 1])) == out3.confidence_mass_words

    # 4. Legacy Master (target_verify_width=None, closed_loop_only=True) under auto ->
    #    stays at full uniform vw=5 (0% low-entropy regression) while still emitting telemetry!
    out_legacy = exec_v.execute(
        member_slots=list(range(B)),
        member_positions=[4] * B,
        member_tokens=toks,
        temperatures=[0.0] * B,
        input_source_flags=[INPUT_SRC_DRAFT_BUFFER] * B,
        slot_states=states,
        update_engram_lookback=False,
        target_verify_width=None,
        closed_loop_only=True,
    )
    assert out_legacy.adaptive_verify_used is False
    assert out_legacy.confidence_mass_words == out3.confidence_mass_words


def test_feedback_preserves_member_order_across_pending_batches():
    from tests.keel.helpers.coordinator import member
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p
    from vllm.keel.models.deepseek_v41.adaptive_verify import CONFIDENCE_MASS_EXT_LAYOUT
    from vllm.keel.models.deepseek_v41.contract import _ExecutionBatch, vendor
    from vllm.keel.runtime.extensions import Registry

    desc = vendor("confidence_mass", "result", 528, CONFIDENCE_MASS_EXT_LAYOUT)
    desc["required"] = False
    assert desc["schema_digest"] == (
        "02b3f6747597e1b4dd734ffa409d68812057fff74159640124c3c8f43fdbac65"
    )
    registry = Registry([desc])
    first = _ExecutionBatch(ExecMode.SPEC_VERIFY, confidence=((10, 20), [3]))
    second = _ExecutionBatch(ExecMode.SPEC_VERIFY, confidence=((30, 40), None))
    verify = member(p.StepAction.VERIFY, k=4, producer=1)
    valid = [(1, verify, None, None)]
    results = [
        c.StepMemberResult(c.SlotRef(8, 2), 0, 0, None, p.MemberStatus.SKIPPED, 0),
        c.StepMemberResult(verify.slot_ref, 2, 2, None, p.MemberStatus.OK, 0),
    ]
    for batch, expected in [
        (second, (30, 0, 40, 0, [])),
        (first, (10, 0, 20, 0, [0, 3])),
    ]:
        raw = batch.feedback(registry, valid, results)
        records = registry.decode(raw, "result", direction="engine_to_node")
        assert (
            decode_confidence_mass_payload(records[CONFIDENCE_MASS_EXT_NAME])
            == expected
        )
    for selected in ([1], [5], [], [2, 2]):
        first.confidence = (10, 20), selected
        with pytest.raises(ValueError):
            first.feedback(registry, valid, results)
