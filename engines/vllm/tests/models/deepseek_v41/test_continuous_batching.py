# SPDX-License-Identifier: Apache-2.0
"""Continuous batch buckets, token bans and sampling buffers."""

from __future__ import annotations

import mmap
import os
import time
from unittest import mock

import pytest
import torch

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping
from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
)
from vllm.keel.models.deepseek_v41.engram import KeelEngramController
from vllm.keel.models.deepseek_v41.kernel_types import StepBucket, StepEngramRef
from vllm.keel.models.deepseek_v41.sampling import (
    BANNED_CAPS,
    BannedTokenBuffer,
    banned_capacity,
)
from vllm.keel.models.deepseek_v41.spec_mtp import MtpDraftExecutor
from vllm.keel.models.deepseek_v41.spec_verify import (
    SpecVerifyExecutor,
    _VerifyFilterAuxBuffers,
)
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState, intern_banned_tokens

CUDA_AVAILABLE = torch.cuda.is_available()


def _mini_cfg(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 64,
    page_tokens: int = 64,
    num_draft_layers: int = 1,
    engram_layer_ids: tuple[int, ...] = (),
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
        compress_ratios=(1, 1),
        kv_source_layer_ids=(0,),
        index_source_layer_ids=(0,),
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
        engram_raw_config=(
            {"engram_head_dim": 64, "engram_n_heads": 2, "engram_max_ngram_size": 4}
            if engram_layer_ids
            else {}
        ),
        num_draft_layers=num_draft_layers,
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


def test_continuous_bucket_ladder_eliminates_cliffs_and_bounds_padding_tax() -> None:
    cfg = _mini_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=512,
        max_batch_tokens=4096,
        dry_run=True,
        enable_draft=True,
        device="cpu",
    )
    eng.load_weights()
    offer = eng.offer(list(range(16)))
    assert offer["execution_options"][0]["supports_masked_padding"]

    by_mode = {b.mode: b.rows for b in eng._default_buckets()}
    decode_rows = by_mode[ExecMode.DECODE]
    draft_rows = by_mode[ExecMode.SPEC_DRAFT]
    verify_rows = by_mode[ExecMode.SPEC_VERIFY]

    assert decode_rows == sorted(set(decode_rows))
    assert decode_rows[0] == 1 and decode_rows[-1] == 512
    dense_decode = [*range(1, 9), *range(10, 33, 2), *range(36, 65, 4)]
    assert decode_rows == [*dense_decode, 128, 256, 512]
    assert draft_rows == verify_rows
    assert len(verify_rows) == 80

    # Speculative buckets include half steps through 48.
    eng_nodraft = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=512,
        max_batch_tokens=4096,
        dry_run=True,
        enable_draft=False,
        device="cpu",
    )
    assert eng_nodraft._default_buckets()[0].rows == [
        *dense_decode, *(n for n in verify_rows if n > 64)
    ]

    # Compute exact worst-case & mean padding tax across every continuous B in 1..512.
    taxes: list[float] = []
    worst_b = 1
    worst_tax = 0.0
    for b in range(1, 513):
        bucket = next(r for r in verify_rows if r >= b)
        tax = (bucket - b) / b
        taxes.append(tax)
        if b <= 8:
            assert tax == 0.0, f"B={b} should have 0% padding tax, got {tax:.3f}"
        if tax > worst_tax:
            worst_tax = tax
            worst_b = b

    mean_tax = sum(taxes) / len(taxes)
    assert worst_tax <= 0.125, (
        f"worst padding tax {worst_tax:.4f} at B={worst_b} exceeds 12.5%"
    )
    assert mean_tax <= 0.05, f"mean padding tax {mean_tax:.4f} exceeds 5%"

    # Respects max_batch_tokens for both Decode and SpecDraft/SpecVerify.
    eng_tight = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=512,
        max_batch_tokens=300,
        dry_run=True,
        enable_draft=True,
        device="cpu",
    )
    tight_by_mode = {b.mode: b.rows for b in eng_tight._default_buckets()}
    assert tight_by_mode[ExecMode.DECODE][-1] == 300
    assert tight_by_mode[ExecMode.SPEC_DRAFT][-1] == 150
    assert tight_by_mode[ExecMode.SPEC_VERIFY][-1] == 150

    # Honors explicit operator KEEL_DEEPSEEK_V41_GRAPH_BUCKETS override.
    with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_GRAPH_BUCKETS": "1,4,12,32"}):
        custom = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(40)
        assert custom == [1, 4, 12, 32, 40]


def test_banned_token_buffer_scaling_correctness_and_uniform_fast_path() -> None:
    dev = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
    banned_list = list(range(1000, 1000 + 1272))
    assert banned_capacity(len(banned_list)) == 2048
    assert BANNED_CAPS[-1] == 2048

    # SlotState.__post_init__ interns identical banned tuples to the exact same object.
    states_512 = [
        SlotState(
            slot=i,
            sampling=SamplingParams(temperature=0.0),
            max_new_tokens=32,
            banned_tokens=tuple(banned_list),
        )
        for i in range(512)
    ]
    assert states_512[0].banned_tokens is states_512[511].banned_tokens
    assert states_512[0].banned_tokens is intern_banned_tokens(banned_list)

    buf = BannedTokenBuffer(rows=513, width=2048, device=dev)

    # 1. Initial load at B=512 (1-row H2D + GPU broadcast): verify exact contents + sentinel row 512.
    buf.populate(states_512)
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    expected_row = torch.full((2048,), -1, dtype=torch.int32)
    expected_row[:1272] = torch.tensor(banned_list, dtype=torch.int32)
    ids_cpu = buf.ids.cpu()
    assert torch.equal(ids_cpu[0], expected_row)
    assert torch.equal(ids_cpu[255], expected_row)
    assert torch.equal(ids_cpu[511], expected_row)
    assert torch.all(ids_cpu[512] == -1), "sentinel row must stay -1"

    # 2. Steady-state hit at B=512: must be fast (< 0.5 ms per call on GPU/CPU).
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        buf.populate(states_512)
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    hit_us = (time.perf_counter() - t0) * 1e6 / iters
    assert hit_us < 500.0, f"uniform steady-state populate too slow: {hit_us:.1f} us"

    # 3. Shrink B=512 -> B=300: rows [300:512] cleared to -1, [0:300] intact (zero H2D).
    buf.populate(states_512[:300])
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    ids_cpu = buf.ids.cpu()
    assert torch.equal(ids_cpu[299], expected_row)
    assert torch.all(ids_cpu[300:] == -1)

    # 4. Grow B=300 -> B=480: rows [300:480] broadcast from row 0 (zero H2D), [480:] == -1.
    buf.populate(states_512[:480])
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    ids_cpu = buf.ids.cpu()
    assert torch.equal(ids_cpu[479], expected_row)
    assert torch.all(ids_cpu[480:] == -1)

    # 5. Heterogeneous batch (mixed deny lists across rows).
    alt_banned = (42, 99, 1234)
    hetero = [
        states_512[0],
        SlotState(slot=1, sampling=SamplingParams(), max_new_tokens=16, banned_tokens=alt_banned),
        SlotState(slot=2, sampling=SamplingParams(), max_new_tokens=16, banned_tokens=()),
    ]
    buf.populate(hetero)
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    ids_cpu = buf.ids.cpu()
    assert torch.equal(ids_cpu[0], expected_row)
    assert ids_cpu[1, :3].tolist() == [42, 99, 1234]
    assert torch.all(ids_cpu[1, 3:] == -1)
    assert torch.all(ids_cpu[2] == -1)
    assert torch.all(ids_cpu[3:] == -1)

    # 6. Transition back from heterogeneous -> uniform + empty + overflow error.
    buf.populate(states_512[:4])
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    ids_cpu = buf.ids.cpu()
    assert torch.equal(ids_cpu[3], expected_row)
    assert torch.all(ids_cpu[4:] == -1)

    buf.populate([])
    assert torch.all(buf.ids.cpu() == -1)

    with pytest.raises(ValueError, match="too small"):
        buf.populate(states_512 + [states_512[0], states_512[0]])


def test_verify_filter_aux_buffers_caches_unchanged_filters() -> None:
    dev = torch.device("cuda:0" if CUDA_AVAILABLE else "cpu")
    aux = _VerifyFilterAuxBuffers(req_cap=8, banned_cap=64, device=dev)
    states = [
        SlotState(
            slot=i,
            sampling=SamplingParams(temperature=0.6, top_k=20, top_p=0.9),
            max_new_tokens=16,
            min_p=0.05,
            banned_tokens=(10, 20),
        )
        for i in range(3)
    ]
    aux.populate(states, include_filters=True, include_banned=True)
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    assert aux.top_k_dev[:3].cpu().tolist() == [20, 20, 20]
    assert aux.top_k_dev[3:].cpu().tolist() == [0] * 5
    assert pytest.approx(aux.top_p_dev[0].item(), rel=1e-5) == 0.9
    assert pytest.approx(aux.min_p_dev[0].item(), rel=1e-5) == 0.05
    first_key = aux._filter_key
    assert first_key is not None

    # Second populate with identical params hits cache without changing key.
    aux.populate(states, include_filters=True, include_banned=True)
    assert aux._filter_key == first_key

    # Changing top_k refreshes GPU buffer.
    states[1].sampling = SamplingParams(temperature=0.6, top_k=5, top_p=0.8)
    aux.populate(states, include_filters=True, include_banned=True)
    if CUDA_AVAILABLE:
        torch.cuda.synchronize(dev)
    assert aux.top_k_dev[:3].cpu().tolist() == [20, 5, 20]
    assert pytest.approx(aux.top_p_dev[1].item(), rel=1e-5) == 0.8


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_prepare_warms_tp_all_reduce_before_precapture_and_ready() -> None:
    cfg = _mini_cfg(hidden_size=128, num_draft_layers=0)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        tp_size=4,
        rank=0,
        max_seqs=8,
        max_batch_tokens=2048,
        dry_run=False,
        enable_draft=False,
        enable_cuda_graph=False,
        device="cuda:0",
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=8, max_batch_tokens=2048, device=torch.device("cuda:0")
    )
    eng._pool_by_kind[KIND_MLA_LATENT] = 1
    eng._pool_by_kind[KIND_INDEX_K] = 2

    seen_shapes: list[tuple[tuple[int, ...], torch.dtype]] = []
    call_order: list[str] = []

    def _fake_ar(x: torch.Tensor) -> torch.Tensor:
        if not call_order or call_order[-1] != "all_reduce":
            call_order.append("all_reduce")
        seen_shapes.append((tuple(x.shape), x.dtype))
        return x

    with (
        mock.patch.object(eng, "_init_hx_exchange", lambda: call_order.append("hx")),
        mock.patch.object(eng, "_init_mhc_comm", lambda: call_order.append("mhc")),
        mock.patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        mock.patch(
            "vllm.distributed.tensor_model_parallel_all_reduce",
            side_effect=_fake_ar,
        ),
    ):
        res = eng.prepare()

    assert res.report is not None
    assert eng._prepared is True
    assert call_order == ["hx", "mhc", "all_reduce"]
    assert seen_shapes == [
        ((1, 128), torch.bfloat16),
        ((64, 128), torch.bfloat16),
        ((512, 128), torch.bfloat16),
        ((2048, 128), torch.bfloat16),
    ]

    # Respects max_batch_tokens clamping (no duplicate shapes).
    eng.max_batch_tokens = 256
    seen_shapes.clear()
    with (
        mock.patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        mock.patch(
            "vllm.distributed.tensor_model_parallel_all_reduce",
            side_effect=_fake_ar,
        ),
    ):
        warmed = eng._warmup_tp_all_reduce()
    assert warmed == [(1, 128), (64, 128), (256, 128)]

    # Respects KEEL_DEEPSEEK_V41_WARMUP_ALLREDUCE=0 opt-out.
    with (
        mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_WARMUP_ALLREDUCE": "0"}),
        mock.patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
    ):
        assert eng._warmup_tp_all_reduce() == []

    # Skipped for tp_size=1.
    eng.tp_size = 1
    assert eng._warmup_tp_all_reduce() == []


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_padded_bucket_safety_spec_draft_and_verify_with_1272_banned_tokens() -> None:
    """Verify padded_step_buckets_v1 (B=3 active inside bucket_rows=4) leaves inactive
    slot 3 untouched (RNG counter, SWA range, last_sampled_tokens, draft_tokens) and
    never emits any of the 1,272 banned tokens across SpecDraft & SpecVerify CG replay!
    """
    dev = torch.device("cuda:0")
    vocab = ops.VOCAB_SIZE
    cfg = _mini_cfg(vocab_size=vocab, hidden_size=32, num_draft_layers=1)
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=dev)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    # Seed sentinel state on inactive slot 3 so any unintended write is caught immediately.
    ws.rng_seed[3] = 777
    ws.rng_counter[3] = 42
    ws.last_sampled_tokens[3] = 9876
    ws.draft_tokens[3].fill_(5432)
    ws.swa_early_valid_begin[3] = 5
    ws.swa_early_valid_end[3] = 17
    ws.swa_late_valid_begin[3] = 5
    ws.swa_late_valid_end[3] = 17
    ws.swa_draft_valid_begin[3] = 5
    ws.swa_draft_valid_end[3] = 17

    # Active slots 0, 1, 2 at position 4; ban 1,272 tokens including peak logit tokens 10 & 11.
    banned_1272 = (*range(2000, 2000 + 1270), 10, 11)
    assert len(banned_1272) == 1272
    states = [
        SlotState(
            slot=s,
            sampling=SamplingParams(temperature=0.0),
            max_new_tokens=32,
            banned_tokens=banned_1272,
        )
        for s in (0, 1, 2)
    ]
    for s in (0, 1, 2):
        ws.reset_slot(s, valid_start=0)
        ws.rng_seed[s] = 100 + s
        ws.rng_counter[s] = 0

    class _DummyDraftModel:
        lm_head = True

        def __init__(self) -> None:
            self._w1 = torch.zeros(
                (vocab, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev
            )
            self._w2 = torch.zeros(
                (vocab, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev
            )

        def markov_w1_weight(self) -> torch.Tensor:
            return self._w1

        def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
            return self._w2

        def forward(self, input_ids, positions, step_meta):
            return torch.zeros(
                (input_ids.shape[0], 32), dtype=torch.bfloat16, device=dev
            )

        def compute_sharded_base_logits(self, h, *, block_size=None, active_steps=None):
            rows = (
                (h.shape[0] // block_size) * active_steps
                if (block_size is not None and active_steps is not None)
                else h.shape[0]
            )
            logits = torch.full((rows, vocab), -10.0, dtype=torch.float32, device=dev)
            logits[:, 11] = 20.0  # banned!
            logits[:, 25] = 15.0  # allowed winner
            return logits

    class _DummyTargetModel:
        engram = None
        draft = None

        def forward_trunk(
            self,
            input_ids,
            positions,
            step_meta,
            *,
            engram_ref=None,
            engram_staging=None,
            static_engram_inputs=None,
            member_media_spans=None,
            capture_dspark_aux=False,
        ):
            return torch.zeros(
                (input_ids.shape[0], 32), dtype=torch.bfloat16, device=dev
            ), None

        def compute_sharded_logits(self, hidden):
            logits = torch.full(
                (hidden.shape[0], vocab), -10.0, dtype=torch.float32, device=dev
            )
            logits[:, 10] = 20.0  # banned!
            logits[:, 25] = 15.0  # allowed winner
            return logits

    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets(
        [
            StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[4], contexts=[]),
            StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[4], contexts=[]),
        ]
    )

    # 1. SpecDraft: capture (during precapture) & replay B=3 inside bucket_rows=4.
    mtp = MtpDraftExecutor(
        cfg, ws, _DummyDraftModel(), meta_builder, cuda_graph_runner=runner
    )
    mtp.prepare(max_seqs=8)
    for step_i in range(3):
        runner._precapturing = step_i == 0
        try:
            d_out = mtp.execute(
                member_slots=[0, 1, 2],
                member_positions=[4, 4, 4],
                anchor_tokens=[1, 2, 3],
                spec_widths=[4, 4, 4],
                temperatures=[0.0, 0.0, 0.0],
                slot_states=states,
            )
        finally:
            runner._precapturing = False
        if step_i == 0:
            # Precapture skips host readback; replay steps verify exact output tokens.
            continue
        assert len(d_out.draft_tokens_per_req) == 3
        for toks in d_out.draft_tokens_per_req:
            assert toks == [25, 25, 25, 25], (
                f"banned token 11 leaked into draft: {toks}"
            )

    # 2. SpecVerify: capture (during precapture) & replay B=3 inside bucket_rows=4.
    ver = SpecVerifyExecutor(
        cfg, ws, _DummyTargetModel(), meta_builder, cuda_graph_runner=runner
    )
    page_tables = {(s, KIND_MLA_LATENT): [0] for s in (0, 1, 2)} | {
        (s, KIND_INDEX_K): [0] for s in (0, 1, 2)
    }
    for step_i in range(3):
        pos = 4 + step_i * 5
        runner._precapturing = step_i == 0
        try:
            v_out = ver.execute(
                member_slots=[0, 1, 2],
                member_positions=[pos, pos, pos],
                member_tokens=[[1, 25, 25, 25, 25]] * 3,
                temperatures=[0.0, 0.0, 0.0],
                page_tables=page_tables,
                slot_states=states,
            )
        finally:
            runner._precapturing = False
        if step_i == 0:
            continue
        assert v_out.accepted_counts == [4, 4, 4]
        assert v_out.next_tokens == [25, 25, 25]

    # Verify CUDA Graphs actually captured & replayed for bucket_rows=4!
    assert any(m == ExecMode.SPEC_DRAFT and r == 4 for m, r, _ in runner._graphs)
    assert any(m == ExecMode.SPEC_VERIFY and r == 4 for m, r, _ in runner._graphs)

    # 3. Also test Decode padded-bucket safety (B=3 active inside bucket_rows=4, 1,272 banned).
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=8,
        max_batch_tokens=64,
        dry_run=False,
        enable_draft=False,
        enable_cuda_graph=True,
        device=dev,
    )
    eng.workspace = ws
    eng.meta_builder = meta_builder
    eng.model = _DummyTargetModel()
    eng.cuda_graph_runner = runner
    runner.register_buckets(
        [
            StepBucket(mode=ExecMode.DECODE, rows=[4], contexts=[]),
            StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[4], contexts=[]),
            StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[4], contexts=[]),
        ]
    )
    from vllm.keel.ipc.codec import SlotRef

    for s in (0, 1, 2):
        eng.slots.install(SlotState(s, SamplingParams(), 64, ref=SlotRef(s, 1)))
        st = eng.slots.get(s)
        assert st is not None
        st.banned_tokens = intern_banned_tokens(banned_1272)
        st.last_sampled_token = 25
        eng.slots.set_page_table(s, KIND_MLA_LATENT, 0, 0, [0])
        eng.slots.set_page_table(s, KIND_INDEX_K, 0, 0, [0])
        ws.set_slot_pages(s, KIND_MLA_LATENT, 0, [0])
        ws.set_slot_pages(s, KIND_INDEX_K, 0, [0])

    from vllm.keel.ipc.protocol import MEMBER_FLAG_SAMPLE
    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBatch,
        StepMember,
    )

    for step_i in range(3):
        pos = 14 + step_i
        step = StepBatch(
            mode=ExecMode.DECODE,
            flags=0,
            members=[
                StepMember(
                    slot=s,
                    input_source=InputSource.USE_LAST_SAMPLED,
                    spec_width=0,
                    position=pos,
                    flags=MEMBER_FLAG_SAMPLE,
                    tokens_offset=0,
                    tokens_len=0,
                )
                for s in (0, 1, 2)
            ],
            tokens=[],
        )
        runner._precapturing = step_i == 0
        try:
            res = eng.execute_step(step)
        finally:
            runner._precapturing = False
        if step_i == 0:
            continue
        assert len(res) == 3
        for r in res:
            assert r.fault is None
            assert r.tokens == [25], f"banned token 10 leaked into decode: {r.tokens}"

    assert any(m == ExecMode.DECODE and r == 4 for m, r, _ in runner._graphs)

    # Inactive padded slot 3 must be 100% untouched across Decode + SpecDraft + SpecVerify!
    assert int(ws.rng_seed[3].item()) == 777
    assert int(ws.rng_counter[3].item()) == 42
    assert int(ws.last_sampled_tokens[3].item()) == 9876
    assert ws.draft_tokens[3].cpu().tolist() == [5432] * ws.draft_tokens.shape[1]
    assert int(ws.swa_early_valid_begin[3].item()) == 5
    assert int(ws.swa_early_valid_end[3].item()) == 17
    assert int(ws.swa_late_valid_begin[3].item()) == 5
    assert int(ws.swa_late_valid_end[3].item()) == 17
    assert int(ws.swa_draft_valid_begin[3].item()) == 5
    assert int(ws.swa_draft_valid_end[3].item()) == 17


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_engram_copy_into_static_buffers_all_and_cpu_gather_with_padding() -> None:
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(engram_layer_ids=(1,))
    ctrl = KeelEngramController(cfg, None, max_batch_tokens=32, device=dev)

    num_layers = 1
    num_tokens = 6
    n_cols = 2 * 3  # (max_ngram - 1) * n_heads = 3 * 2 = 6
    head_dim = 64
    bph = head_dim + head_dim // 32  # 66 bytes packed FP8+UE8M0
    rows_bytes = num_layers * num_tokens * n_cols * bph
    mask_offset = ((rows_bytes + 63) // 64) * 64
    total_bytes = mask_offset + num_tokens

    # Create a real sealed memfd-backed AuxSharedBufferMapping.
    fd = create_sealed_memfd("engram_test", total_bytes)
    mm = mmap.mmap(fd, total_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    # Fill token t with FP8 1.0 (0x38) and scale 2^0 (127) on token t, distinct per token.
    raw = bytearray(total_bytes)
    for t in range(num_tokens):
        for c in range(n_cols):
            base = (t * n_cols + c) * bph
            raw[base : base + head_dim] = bytes([0x38] * head_dim)  # 1.0 in fp8_e4m3fn
            raw[base + head_dim : base + bph] = bytes([127 + (t % 2)] * (head_dim // 32))
        raw[mask_offset + t] = 1 if (t % 2 == 0) else 0
    mm[:total_bytes] = raw
    mm.close()

    staging = AuxSharedBufferMapping(fd, total_bytes, readonly=True, pin_for_cuda=True, close_fd=True)
    try:
        ref = StepEngramRef(
            format=0,
            buf_id=1,
            num_layers=num_layers,
            n_hash_cols=n_cols,
            head_dim=head_dim,
            num_tokens=num_tokens,
            rows_offset=0,
            rows_byte_len=rows_bytes,
            mask_offset=mask_offset,
            mask_byte_len=num_tokens,
        )
        static_rows = torch.ones((num_layers, 8, n_cols * head_dim), dtype=torch.bfloat16, device=dev)
        static_mask = torch.ones((8,), dtype=torch.bool, device=dev)

        # 1. Identity copy of 5 tokens into bucket of 8 -> trailing 3 rows zeroed & mask False.
        ctrl.copy_into_static_buffers(ref, staging, static_rows, static_mask, num_reqs=5)
        torch.cuda.synchronize(dev)
        assert static_mask[:5].cpu().tolist() == [True, False, True, False, True]
        assert static_mask[5:].cpu().tolist() == [False, False, False]
        assert torch.all(static_rows[0, 5:] == 0)
        assert float(static_rows[0, 0, 0].item()) == pytest.approx(1.0, rel=1e-2)
        assert float(static_rows[0, 1, 0].item()) == pytest.approx(2.0, rel=1e-2)

        # 2. Non-contiguous CPU gather [4, 1, 3] into bucket of 8.
        ctrl.copy_into_static_buffers(
            ref, staging, static_rows, static_mask, num_reqs=3, row_indices=[4, 1, 3]
        )
        torch.cuda.synchronize(dev)
        assert static_mask[:3].cpu().tolist() == [True, False, False]
        assert static_mask[3:].cpu().tolist() == [False] * 5
        assert torch.all(static_rows[0, 3:] == 0)
        assert float(static_rows[0, 0, 0].item()) == pytest.approx(1.0, rel=1e-2)  # tok 4 (even)
        assert float(static_rows[0, 1, 0].item()) == pytest.approx(2.0, rel=1e-2)  # tok 1 (odd)
        assert float(static_rows[0, 2, 0].item()) == pytest.approx(2.0, rel=1e-2)  # tok 3 (odd)
    finally:
        staging.close()
