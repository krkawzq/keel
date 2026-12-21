# SPDX-License-Identifier: Apache-2.0
"""Sharded sampling, logprobs and speculative budget enforcement."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.engine import (
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
    _parse_precapture_variant_dims,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource as KtInputSource,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    StepBatch as KtStepBatch,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    StepBucket as KtStepBucket,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    StepMember as KtStepMember,
)
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM
from vllm.keel.models.deepseek_v41.sampling import (
    BannedTokenBuffer,
    NativePreprocessWorkspace,
    apply_logits_mask_penalties_sharded,
    build_local_banned_bitmask,
    compute_sampling_probs,
    compute_token_logprobs_batch,
    has_native_filtered_sampling,
    has_native_sharded_logprob,
    has_uniform_banned_tokens,
    needs_python_custom_sampling,
    sample_decode_filtered_step,
    verify_accept_filtered_step,
)
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace
from vllm.keel.runtime.extensions import SamplingParams, descriptor
from vllm.keel.runtime.grammar import GrammarSession
from vllm.keel.runtime.slot_table import SlotState, SlotTable
from vllm.keel.runtime.step import StepEngine
from vllm.keel.runtime.tp_worker import _tp_verify_digest_enabled

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_4_GPUS = CUDA_AVAILABLE and torch.cuda.device_count() >= 4
VOCAB_FULL = ops.VOCAB_SIZE


def _mini_cfg(
    *,
    vocab_size: int = 256,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_draft_layers: int = 0,
    engram_layer_ids: tuple[int, ...] = (),
    page_tokens: int = 16,
    max_pos: int = 256,
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=32,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=tuple(1 for _ in range(num_hidden_layers)),
        kv_source_layer_ids=tuple(range(num_hidden_layers)),
        index_source_layer_ids=tuple(range(num_hidden_layers)),
        index_n_heads=2,
        index_head_dim=64,
        index_topk=16,
        candidate_source_layer_id=0,
        candidate_topk_blocks=8,
        candidate_block_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp8",
        weight_block_size=(128, 128),
        engram_layer_ids=engram_layer_ids,
        engram_raw_config={},
        num_draft_layers=num_draft_layers,
        dspark_target_layer_ids=tuple(range(num_hidden_layers)),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=page_tokens,
        max_spec_tokens=4,
    )


def _create_hx_group(tp: int, row_cap: int) -> list[int]:
    if tp == 1:
        return [-1]
    handles: list[int] = []
    blobs: list[torch.Tensor] = []
    for r in range(tp):
        with torch.cuda.device(r):
            h = int(torch.ops.keel_deepseek_v41.hx_create(r, tp, int(row_cap), False))
            handles.append(h)
            blobs.append(torch.ops.keel_deepseek_v41.hx_export_blob(h))
    all_blobs = torch.cat(blobs, dim=0)
    for r, h in enumerate(handles):
        with torch.cuda.device(r):
            torch.ops.keel_deepseek_v41.hx_import_blobs(h, all_blobs)
            torch.ops.keel_deepseek_v41.hx_prepare(h)
    return handles


def _close_hx_group(handles: list[int]) -> None:
    for r, h in enumerate(handles):
        if h >= 0:
            with torch.cuda.device(r):
                torch.ops.keel_deepseek_v41.hx_close(h)


def _grammar(vocab_size: int, allowed_by_step: list[list[int]]) -> GrammarSession:
    """Allow a set of global token IDs at each depth, followed by EOS."""
    eos = vocab_size - 1
    vocab = Vocab([b""] * vocab_size, eos_id=eos)
    states = len(allowed_by_step) + 1
    masks = np.zeros((states, (vocab_size + 31) // 32), np.uint32)
    offsets = [0]
    tokens = []
    targets = []
    for step, row in enumerate([*allowed_by_step, [eos]]):
        for token in sorted(row):
            masks[step, token >> 5] |= 1 << (token & 31)
            tokens.append(token)
            targets.append(step + 1 if token != eos else -1)
        offsets.append(len(tokens))
    plan = Plan(
        masks=masks.view(np.int32),
        mask_ids=np.arange(states, dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int32),
        tokens=np.array(tokens, dtype=np.int32),
        targets=np.array(targets, dtype=np.int32),
        defaults=np.full(states, -1, dtype=np.int32),
    )
    return GrammarSession(plan, vocab)


# ---------------------------------------------------------------------------
# Native Grammar + Penalties + Sharded Logprobs (TP1 & TP4) + CG Hit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("top_k", [0, 2])
def test_collecting_tp_peers_return_identical_scores(top_k: int) -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, -2.0, 3.0]])
    expected = compute_token_logprobs_batch(logits, [0, 1], top_k)
    for rank in range(1, 4):
        scores = compute_token_logprobs_batch(
            logits, [0, 1], top_k, rank=rank, tp_size=4, collect_results=True
        )
        assert scores == expected


@pytest.mark.parametrize(
    "variant,width",
    [
        ((0, True, 3, "trunk_logits", "rec272"), 3),
        ((0, False, False, "gbmask"), 5),
        ((0, False, False, True, False, 0, 4, "gbmask", "rec272"), 4),
        ((0, True, True, 2, "dense_q"), 2),
    ],
)
def test_verify_graph_shape_tracks_bonus_rows(variant: tuple, width: int) -> None:
    rows, block, _ = _parse_precapture_variant_dims(p.ExecMode.SPEC_VERIFY, 8, variant)
    assert (rows, block) == (8 * width, width)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
def test_banned_count_excludes_inactive_ids_in_last_vector() -> None:
    logits = torch.zeros((1, 8), device="cuda")
    ids = torch.tensor([[1, 2, 3, 4]], device="cuda", dtype=torch.int32)
    count = torch.tensor([1], device="cuda", dtype=torch.int32)
    apply_logits_mask_penalties_sharded(
        logits, banned_tokens=ids, device_banned_count=count
    )
    assert logits.tolist() == [[0.0, float("-inf"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling() and has_native_sharded_logprob()),
    reason="CUDA + native filtered sampling & sharded logprob required",
)
@pytest.mark.parametrize("tp", [1, 4] if HAS_4_GPUS else [1])
def test_mixed_grammar_penalties_logprobs_verify_tp_parity(tp: int) -> None:
    """Mixed batch (grammar + penalties + logprobs=0 + logprobs=5 + normal) stays 100% GPU-native
    with bit-exact greedy parity and exact raw-logit logprobs across TP1 and TP4."""
    B = 64
    K = 3
    qlen = K + 1
    total_rows = B * qlen
    V = VOCAB_FULL
    W = V // tp
    torch.manual_seed(1502 + tp)

    # Full-vocab synthetic logits on CPU.
    logits_full = torch.randn((total_rows, V), dtype=torch.float32) * 1.5
    # Plant clear peaks for each row so greedy argmax is well separated.
    for r in range(total_rows):
        logits_full[r, (r * 37 + 11) % V] = 6.0

    # Build mixed SlotStates:
    # - req 0: active grammar restricting step 0..3 to specific allowed sets across shards!
    # - req 1: repetition_penalty=1.5, presence_penalty=0.8, frequency_penalty=0.4
    # - req 2: logprobs=0 (top_logprobs=0 -> sharded_token_logprob, ZERO AllGather!)
    # - req 3: logprobs=5 (top_logprobs=5 -> selective top-K on req 3 rows only)
    # - req 4..63: normal greedy with 1,272 control banned tokens
    control_banned = tuple(range(V - 1272, V))
    allowed_seq = [
        [5, 32325, 64645, 96965],
        [7, 32327, 64647, 96967],
        [9, 32329, 64649, 96969],
        [13, 32333, 64653, 96973],
    ]
    # Make grammar req 0 accept draft 0 and draft 1, reject draft 2.
    logits_full[0, 64645] = 12.0  # rank 2 on TP4
    logits_full[1, 32327] = 12.0  # rank 1 on TP4
    logits_full[2, 96969] = 12.0  # rank 3 on TP4 (draft will be 9 -> reject!)
    logits_full[3, 13] = 12.0

    # For penalty req 1: make original peak penalized below runner-up.
    r1_base = 1 * qlen
    logits_full[r1_base + 0, 100] = 8.0
    logits_full[r1_base + 0, 32400] = 6.5  # runner-up on rank 1
    # Row 1 of req 1 sees extra draft token 32400 -> penalizes 32400!
    logits_full[r1_base + 1, 32400] = 7.0
    logits_full[r1_base + 1, 64700] = 6.0

    def _make_states() -> list[SlotState]:
        sts: list[SlotState] = []
        for b in range(B):
            if b == 0:
                st = SlotState(
                    slot=b,
                    sampling=SamplingParams(temperature=0.0),
                    max_new_tokens=64,
                    banned_tokens=control_banned,
                )
                st.set_grammar_matcher(_grammar(V, allowed_seq))
            elif b == 1:
                st = SlotState(
                    slot=b,
                    sampling=SamplingParams(
                        temperature=0.0,
                        repetition_penalty=1.5,
                        presence_penalty=0.8,
                        frequency_penalty=0.4,
                    ),
                    max_new_tokens=64,
                    banned_tokens=control_banned,
                )
                st.prompt_token_ids = {100, 200}
                st.generated_token_counts = {100: 3}
                st.generated_tokens = [100, 100, 100]
                st._recorded_gen_count = 3
            elif b == 2:
                st = SlotState(
                    slot=b,
                    sampling=SamplingParams(temperature=0.0),
                    max_new_tokens=64,
                    logprobs=0,
                    banned_tokens=control_banned,
                )
            elif b == 3:
                st = SlotState(
                    slot=b,
                    sampling=SamplingParams(temperature=0.0),
                    max_new_tokens=64,
                    logprobs=5,
                    banned_tokens=control_banned,
                )
            else:
                st = SlotState(
                    slot=b,
                    sampling=SamplingParams(temperature=0.0),
                    max_new_tokens=64,
                    banned_tokens=control_banned,
                )
            sts.append(st)
        return sts

    member_tokens: list[list[int]] = []
    for b in range(B):
        if b == 0:
            member_tokens.append([1, 64645, 32327, 9])  # accept 0, accept 1, reject 2 -> next=96969
        elif b == 1:
            member_tokens.append([1, 32400, 64700, 50])
        else:
            r0 = b * qlen
            d0 = int(logits_full[r0].argmax().item())
            d1 = int(logits_full[r0 + 1].argmax().item())
            d2 = (int(logits_full[r0 + 2].argmax().item()) + 1) % (V - 2000)
            member_tokens.append([1, d0, d1, d2])

    # Confirm ZERO slots need Python custom sampling!
    ref_states = _make_states()
    for b, st in enumerate(ref_states):
        assert not needs_python_custom_sampling(
            st,
            lookahead_tokens=qlen,
            native_filtered=True,
            native_banned=True,
            member_tokens=member_tokens[b],
        ), f"req {b} should stay GPU-native!"

    # Reference CPU/Python greedy evaluation (exact semantics of spec_verify.py:1595-1695).
    ref_acc: list[int] = []
    ref_next: list[int] = []
    for b, st in enumerate(ref_states):
        drafts = member_tokens[b][1:]
        r0 = b * qlen
        acc_b = 0
        nxt_b = 0
        temp_steps = 0
        try:
            for k, dt in enumerate(drafts):
                probs = compute_sampling_probs(logits_full[r0 + k], st, extra_generated=drafts[:k])
                pred = int(probs.argmax().item())
                if pred == dt:
                    acc_b += 1
                    if st.is_grammar_active(drafts[:k]):
                        if st.grammar_matcher.accept_token(dt):
                            temp_steps += 1
                else:
                    nxt_b = pred
                    break
            else:
                probs = compute_sampling_probs(
                    logits_full[r0 + len(drafts)], st, extra_generated=drafts
                )
                nxt_b = int(probs.argmax().item())
        finally:
            if temp_steps > 0 and st.grammar_matcher is not None:
                st.grammar_matcher.rollback(temp_steps)
        ref_acc.append(acc_b)
        ref_next.append(nxt_b)

    assert ref_acc[0] == 2 and ref_next[0] == 96969
    assert ref_states[0].grammar_matcher.device_plan()[1:] == (0, 0)

    # Run native GPU preprocessing + verify_accept_filtered_step + sharded_token_logprob on TP ranks.
    spans_cpu = torch.stack(
        [
            torch.arange(0, total_rows, qlen, dtype=torch.int32),
            torch.full((B,), qlen, dtype=torch.int32),
            torch.full((B,), 20, dtype=torch.int32),
        ],
        dim=-1,
    )
    row_reqs_cpu = torch.arange(B, dtype=torch.int32).repeat_interleave(qlen)
    draft_mat_cpu = torch.tensor(
        [t[1:] + [0] for t in member_tokens], dtype=torch.int32
    )

    hx = _create_hx_group(tp, total_rows + 16)
    try:
        sh_raw_by_r: list[torch.Tensor] = []
        acc_devs: list[torch.Tensor] = []
        nxt_devs: list[torch.Tensor] = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                st_r = _make_states()
                sh_raw = logits_full[:, r * W : (r + 1) * W].contiguous().to(dev)
                sh_raw_by_r.append(sh_raw)
                sh_work = sh_raw.clone()
                bt_buf = BannedTokenBuffer(B, 2048, dev, vocab_begin=r * W, local_width=W)
                bt_buf.populate(st_r)
                # Verify local-shard pre-filtering: on TP4 only rank 3 holds [V-1272, V)!
                if tp == 4:
                    if r < 3:
                        assert int(bt_buf.active_count_dev.item()) == 0
                    else:
                        assert int(bt_buf.active_count_dev.item()) == 1272

                ws = NativePreprocessWorkspace(dev, V)
                ws.apply(
                    sh_work,
                    st_r,
                    vocab_begin=r * W,
                    device_row_count=torch.tensor([total_rows], dtype=torch.int32, device=dev),
                    row_requests=row_reqs_cpu.to(dev),
                    query_spans=spans_cpu.to(dev),
                    draft_tokens=draft_mat_cpu.to(dev),
                    member_tokens=member_tokens,
                    banned_tokens=bt_buf.ids,
                    device_banned_count=bt_buf.active_count_dev,
                )
                assert st_r[0].grammar_matcher.device_plan()[1:] == (0, 0)

                acc_out = torch.empty((B,), dtype=torch.int32, device=dev)
                nxt_out = torch.empty((B,), dtype=torch.int32, device=dev)
                verify_accept_filtered_step(
                    hx_handle=hx[r],
                    tp=tp,
                    target_logits=sh_work,
                    query_spans=spans_cpu.to(dev),
                    draft_tokens=draft_mat_cpu.to(dev),
                    device_req_count=torch.tensor([B], dtype=torch.int32, device=dev),
                    accepted_counts_out=acc_out,
                    next_tokens_out=nxt_out,
                )
                acc_devs.append(acc_out)
                nxt_devs.append(nxt_out)

        acc_ranks: list[list[int]] = []
        nxt_ranks: list[list[int]] = []
        for r in range(tp):
            torch.cuda.synchronize(r)
            acc_ranks.append(acc_devs[r].cpu().tolist())
            nxt_ranks.append(nxt_devs[r].cpu().tolist())

        for r in range(tp):
            assert acc_ranks[r] == ref_acc, f"rank {r} acc mismatch"
            assert nxt_ranks[r] == ref_next, f"rank {r} next mismatch"

        # Verify sharded_token_logprob (top_logprobs=0) on req 2 raw logits (launch all ranks before sync!).
        emitted2 = member_tokens[2][1 : 1 + ref_acc[2]] + [ref_next[2]]
        lp_outs: list[torch.Tensor] = []
        for r in range(tp):
            dev = torch.device(f"cuda:{r}")
            with torch.cuda.device(dev):
                tok_t = torch.tensor(emitted2, dtype=torch.int32, device=dev)
                lp_out = torch.empty((len(emitted2),), dtype=torch.float32, device=dev)
                torch.ops.keel_deepseek_v41.sharded_token_logprob(
                    int(hx[r]),
                    int(tp),
                    sh_raw_by_r[r][2 * qlen : 2 * qlen + len(emitted2)].contiguous(),
                    tok_t,
                    lp_out,
                )
                lp_outs.append(lp_out)
        for r in range(tp):
            torch.cuda.synchronize(r)
        lp2_r0 = lp_outs[0].cpu().tolist()
        for r in range(1, tp):
            assert torch.allclose(lp_outs[r].cpu(), lp_outs[0].cpu(), atol=1e-6)

        # Verify req 2 raw logprobs match exact FP32 log_softmax!
        ref_lp2 = F.log_softmax(logits_full[2 * qlen : 2 * qlen + len(emitted2)], dim=-1)
        for k, tok in enumerate(emitted2):
            expected = float(ref_lp2[k, tok].item())
            assert abs(lp2_r0[k] - expected) < 1e-4, (lp2_r0[k], expected)
    finally:
        _close_hx_group(hx)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling() and has_native_sharded_logprob()),
    reason="CUDA + native filtered sampling required",
)
def test_spec_verify_executor_trunk_logits_cuda_graph_hit(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed grammar+penalty+logprobs batch in SpecVerifyExecutor replays a CUDA Graph
    (replay_count increments, zero 40-layer eager fallback!) and produces exact results."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=64, device=dev)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets([KtStepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[4, 8], contexts=[256])])

    # Tiny mock model whose forward_trunk & compute_sharded_logits are 100% CUDA-graph capturable.
    torch.manual_seed(77)
    w_proj = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev) * 0.2
    emb = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)

    class _GraphModel:
        def __init__(self) -> None:
            self.engram = None
            self.draft = None
            self.aux_streams = [torch.cuda.Stream(dev) for _ in range(2)]
            self.lm_head = SimpleNamespace(weight=w_proj)
            self.trunk_calls = 0

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: Any,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, None]:
            self.trunk_calls += 1
            h = emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long))
            return h, None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ w_proj.t()

    model = _GraphModel()
    executor = SpecVerifyExecutor(
        cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )

    slots = [0, 1, 2, 3]
    positions = [10, 10, 10, 10]
    member_tokens = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]]

    def _make_batch_states() -> list[SlotState]:
        st0 = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=64)
        st0.set_grammar_matcher(
            _grammar(cfg.vocab_size, [[40, 41], [42, 43], [44, 45], [46, 47]])
        )
        st1 = SlotState(
            slot=1,
            sampling=SamplingParams(
                temperature=0.0, repetition_penalty=1.4, presence_penalty=0.5, frequency_penalty=0.2
            ),
            max_new_tokens=64,
        )
        st1.prompt_token_ids = {10, 20, 30}
        st1.generated_token_counts = {20: 2}
        st2 = SlotState(
            slot=2, sampling=SamplingParams(temperature=0.0), max_new_tokens=64, logprobs=0
        )
        st3 = SlotState(
            slot=3, sampling=SamplingParams(temperature=0.0), max_new_tokens=64, logprobs=3
        )
        return [st0, st1, st2, st3]

    states = _make_batch_states()
    # Step 1 captures + replays trunk_logits CUDA Graph.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out1 = executor.execute(
            member_slots=slots,
            member_positions=positions,
            member_tokens=member_tokens,
            temperatures=[0.0] * 4,
            slot_states=states,
            want_logprobs_by_req=[False, False, True, True],
        )
    assert runner.replay_count == 1
    assert out1.emitted_tokens_per_req[0][-1] in (40, 41)
    assert states[0].grammar_matcher.device_plan()[1:] == (0, 0)
    assert out1.logprobs_per_req is not None
    assert out1.logprobs_per_req[0] is None
    assert out1.logprobs_per_req[1] is None
    assert out1.logprobs_per_req[2] is not None and len(out1.logprobs_per_req[2][0].top_logprobs) == 0
    assert out1.logprobs_per_req[3] is not None and len(out1.logprobs_per_req[3][0].top_logprobs) == 3

    calls_after_capture = model.trunk_calls
    # Step 2 replays the captured CUDA Graph with ZERO Python forward_trunk calls!
    out2 = executor.execute(
        member_slots=slots,
        member_positions=positions,
        member_tokens=member_tokens,
        temperatures=[0.0] * 4,
        slot_states=states,
        want_logprobs_by_req=[False, False, True, True],
    )
    assert runner.replay_count == 2
    assert model.trunk_calls == calls_after_capture, "Expected pure CUDA Graph replay!"
    assert out2.accepted_counts == out1.accepted_counts
    assert out2.next_tokens == out1.next_tokens

    # The eager trunk must apply the same penalties and score raw logits.
    executor.cuda_graph_runner = None
    eager = executor.execute(
        member_slots=slots,
        member_positions=positions,
        member_tokens=member_tokens,
        temperatures=[0.0] * 4,
        slot_states=_make_batch_states(),
        want_logprobs_by_req=[False, False, True, True],
    )
    assert eager.accepted_counts == out2.accepted_counts
    assert eager.next_tokens == out2.next_tokens
    assert eager.logprobs_per_req == out2.logprobs_per_req


# ---------------------------------------------------------------------------
# verify_accept_filtered_step max_qlen across K=1..4 / vw=2..5
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
@pytest.mark.parametrize("verify_width", [2, 3, 4, 5])
@pytest.mark.parametrize("B", [1, 16, 64, 128])
def test_verify_filtered_max_qlen_tight_and_legacy_shapes(
    verify_width: int, B: int
) -> None:
    """Verify exact output for verify_width=2..5 (K=1..4) with both [B, vw] and legacy [B, K] draft_tokens."""
    dev = torch.device("cuda:0")
    vocab = 4096
    K = verify_width - 1
    total_rows = B * verify_width
    torch.manual_seed(1000 + B * 7 + verify_width)

    logits = torch.randn((total_rows, vocab), dtype=torch.float32, device=dev)
    row_argmax = logits.argmax(dim=-1).view(B, verify_width)

    draft_vw = torch.zeros((B, verify_width), dtype=torch.int32, device=dev)
    for b in range(B):
        target_acc = b % verify_width
        for j in range(K):
            if j < target_acc:
                draft_vw[b, j] = row_argmax[b, j]
            else:
                draft_vw[b, j] = (row_argmax[b, j] + 5) % vocab
    draft_legacy = draft_vw[:, :K].contiguous()

    spans = torch.stack(
        [
            torch.arange(0, total_rows, verify_width, dtype=torch.int32, device=dev),
            torch.full((B,), verify_width, dtype=torch.int32, device=dev),
            torch.full((B,), 32, dtype=torch.int32, device=dev),
        ],
        dim=-1,
    )
    req_cnt = torch.tensor([B], dtype=torch.int32, device=dev)

    acc_vw = torch.empty((B,), dtype=torch.int32, device=dev)
    nxt_vw = torch.empty((B,), dtype=torch.int32, device=dev)
    verify_accept_filtered_step(
        hx_handle=-1,
        tp=1,
        target_logits=logits,
        query_spans=spans,
        draft_tokens=draft_vw,
        draft_includes_bonus=True,
        device_req_count=req_cnt,
        accepted_counts_out=acc_vw,
        next_tokens_out=nxt_vw,
    )

    acc_leg = torch.empty((B,), dtype=torch.int32, device=dev)
    nxt_leg = torch.empty((B,), dtype=torch.int32, device=dev)
    verify_accept_filtered_step(
        hx_handle=-1,
        tp=1,
        target_logits=logits,
        query_spans=spans,
        draft_tokens=draft_legacy,
        device_req_count=req_cnt,
        accepted_counts_out=acc_leg,
        next_tokens_out=nxt_leg,
    )
    torch.cuda.synchronize(dev)

    expected_acc = [b % verify_width for b in range(B)]
    expected_nxt = [int(row_argmax[b, b % verify_width].item()) for b in range(B)]
    assert acc_vw.cpu().tolist() == expected_acc
    assert nxt_vw.cpu().tolist() == expected_nxt
    assert acc_leg.cpu().tolist() == expected_acc
    assert nxt_leg.cpu().tolist() == expected_nxt


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
def test_legacy_ragged_verify_includes_longest_bonus_row() -> None:
    # Two live requests with lengths 5 and 2, plus an inactive sentinel.
    dev = torch.device("cuda:0")
    logits = torch.zeros((7, 4096), device=dev)
    logits[torch.arange(7), torch.arange(7) + 1] = 1
    spans = torch.tensor(
        [[0, 5, 32], [5, 2, 32], [7, 0, 0]], device=dev, dtype=torch.int32
    )
    drafts = torch.tensor(
        [[1, 2, 3, 4], [6, 0, 0, 0], [0, 0, 0, 0]], device=dev, dtype=torch.int32
    )
    accepted = torch.full((3,), -1, device=dev, dtype=torch.int32)
    sampled = torch.full_like(accepted, -1)
    verify_accept_filtered_step(
        hx_handle=-1,
        tp=1,
        target_logits=logits,
        query_spans=spans,
        draft_tokens=drafts,
        device_req_count=torch.tensor([2], device=dev, dtype=torch.int32),
        accepted_counts_out=accepted,
        next_tokens_out=sampled,
    )
    assert accepted.tolist() == [4, 1, -1]
    assert sampled.tolist() == [5, 7, -1]


# ---------------------------------------------------------------------------
# Greedy + Static Control banned_tokens 4 KB Bitmask
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_greedy_static_banned_bitmask_4kb_and_hook(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify exact 4,040-byte local banned bitmask on TP4 and fused greedy hook selection."""
    dev = torch.device("cuda:0")
    local_w = VOCAB_FULL // 4  # 32320
    banned = tuple(range(VOCAB_FULL - 1272, VOCAB_FULL))

    bm_r0 = build_local_banned_bitmask(banned, 0, local_w, dev)
    bm_r3 = build_local_banned_bitmask(banned, 3 * local_w, local_w, dev)
    assert bm_r0.numel() * bm_r0.element_size() == 4040
    assert bm_r3.numel() * bm_r3.element_size() == 4040
    assert int(bm_r0.abs().sum().item()) == 0
    # Count set bits in bm_r3 == 1272!
    r3_cpu = bm_r3.cpu().tolist()
    set_bits = sum(bin(w & 0xFFFFFFFF).count("1") for w in r3_cpu)
    assert set_bits == 1272

    sts = [
        SlotState(slot=i, sampling=SamplingParams(temperature=0.0), max_new_tokens=32, banned_tokens=banned)
        for i in range(4)
    ]
    unif, canon = has_uniform_banned_tokens(sts)
    assert unif and canon == banned

    # Verify SpecVerifyExecutor selects fused greedy + passes banned_bitmask when model supports it!
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=dev)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets([KtStepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[4], contexts=[256])])

    w_proj = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    emb = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    small_banned = (0, 5, 17, 128, 255)

    class _GreedyBitmaskModel:
        def __init__(self) -> None:
            self.engram = None
            self.draft = None
            self.lm_head = SimpleNamespace(weight=w_proj)
            self.argmax_called_with_bm = False
            self.logits_called = False

        _native_bf16_lm_head_weight = (
            KeelDeepSeekV41ForCausalLM._native_bf16_lm_head_weight
        )

        def forward_trunk(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any, **kw: Any):
            return emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long)), None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            self.logits_called = True
            return hidden @ w_proj.t()

        def compute_sharded_greedy_argmax(
            self,
            hidden: torch.Tensor,
            *,
            vocab_begin: int = 0,
            banned_bitmask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            logits = hidden @ w_proj.t()
            if banned_bitmask is not None:
                self.argmax_called_with_bm = True
                cols = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.int32)
                bits = (banned_bitmask.index_select(0, (cols >> 5).to(torch.long)) >> (cols & 31)) & 1
                logits = logits.masked_fill(bits.bool().unsqueeze(0), float("-inf"))
            vals, ids = logits.max(dim=-1)
            return vals, ids.to(torch.int32) + int(vocab_begin)

    model = _GreedyBitmaskModel()
    executor = SpecVerifyExecutor(
        cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )
    assert executor._argmax_supports_banned_bitmask
    sts_small = [
        SlotState(slot=i, sampling=SamplingParams(temperature=0.0), max_new_tokens=32, banned_tokens=small_banned)
        for i in range(4)
    ]
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out = executor.execute(
            member_slots=[0, 1, 2, 3],
            member_positions=[5, 5, 5, 5],
            member_tokens=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
            temperatures=[0.0] * 4,
            slot_states=sts_small,
        )
    assert runner.replay_count == 1
    assert model.argmax_called_with_bm, "Should use fused greedy argmax with banned_bitmask!"
    assert not model.logits_called, "Should NOT materialize full FP32 logits!"
    for tok in out.next_tokens:
        assert tok not in small_banned


# ---------------------------------------------------------------------------
# kFastTopKMax=128 High-Entropy Support (TP1 + TP4)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling()),
    reason="CUDA + native filtered sampling required",
)
@pytest.mark.parametrize("tp", [1, 4] if HAS_4_GPUS else [1])
def test_fast_topk_128_high_entropy_tp_parity(tp: int) -> None:
    """High-entropy rows with 80..120 nucleus tokens (above old 64 cap) and top_k=128
    match TP1 bit-for-bit on TP4."""
    B = 32
    V = VOCAB_FULL
    W = V // tp
    torch.manual_seed(1510)

    # Construct high-entropy logits where ~100 tokens carry 95% probability mass!
    logits = torch.full((B, V), -12.0, dtype=torch.float32)
    for b in range(B):
        # Spread 105 high-logit tokens evenly across all 4 TP shards!
        idx = torch.arange(105, dtype=torch.long) * (V // 105) + (b * 3)
        logits[b, idx % V] = torch.linspace(2.5, 0.2, 105)

    temps = torch.full((B,), 0.85, dtype=torch.float32)
    top_k = torch.zeros((B,), dtype=torch.int32)
    top_k[0::3] = 100
    top_k[1::3] = 128
    top_p = torch.full((B,), 0.95, dtype=torch.float32)
    min_p = torch.zeros((B,), dtype=torch.float32)
    seeds = torch.arange(500, 500 + B, dtype=torch.int64)
    ctrs = torch.zeros((B,), dtype=torch.int64)
    pos = torch.full((B,), 42, dtype=torch.int32)

    # TP1 reference
    d0 = torch.device("cuda:0")
    tok_tp1 = torch.empty((B,), dtype=torch.int32, device=d0)
    sample_decode_filtered_step(
        hx_handle=-1,
        tp=1,
        logits=logits.to(d0),
        tokens_out=tok_tp1,
        temperatures=temps.to(d0),
        top_k=top_k.to(d0),
        top_p=top_p.to(d0),
        min_p=min_p.to(d0),
        rng_seed=seeds.to(d0),
        rng_counter=ctrs.to(d0),
        positions=pos.to(d0),
    )
    torch.cuda.synchronize(d0)
    ref = tok_tp1.cpu().tolist()

    if tp == 1:
        assert len(ref) == B
        return

    hx = _create_hx_group(tp, B + 8)
    try:
        outs = []
        for r in range(tp):
            dr = torch.device(f"cuda:{r}")
            with torch.cuda.device(dr):
                out_r = torch.empty((B,), dtype=torch.int32, device=dr)
                sample_decode_filtered_step(
                    hx_handle=hx[r],
                    tp=tp,
                    logits=logits[:, r * W : (r + 1) * W].contiguous().to(dr),
                    tokens_out=out_r,
                    temperatures=temps.to(dr),
                    top_k=top_k.to(dr),
                    top_p=top_p.to(dr),
                    min_p=min_p.to(dr),
                    rng_seed=seeds.to(dr),
                    rng_counter=ctrs.to(dr),
                    positions=pos.to(dr),
                )
                outs.append(out_r)
        for r in range(tp):
            torch.cuda.synchronize(r)
            assert outs[r].cpu().tolist() == ref, f"TP4 rank {r} diverged from TP1 at kFastTopKMax=128!"
    finally:
        _close_hx_group(hx)


# ---------------------------------------------------------------------------
# Markov Dynamic Tail BN (B=65..128) Bit-Exact Parity
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and ops.has_native_op("markov_draft_step")),
    reason="CUDA + native markov_draft_step required",
)
@pytest.mark.parametrize("B", [65, 72, 80, 96, 128])
@pytest.mark.parametrize("stochastic", [False, True])
def test_markov_dynamic_tail_bn_parity(B: int, stochastic: bool) -> None:
    """Markov draft dynamic tail BN (8/16/32/64) at B=65..128 matches single-batch reference bit-exact."""
    dev = torch.device("cuda:0")
    V = VOCAB_FULL
    R = 256
    torch.manual_seed(2026 + B)

    base = torch.randn((B, 5, V), dtype=torch.float32, device=dev) * 0.5
    w1 = torch.randn((V, R), dtype=torch.bfloat16, device=dev) * 0.05
    w2 = torch.randn((V, R), dtype=torch.bfloat16, device=dev) * 0.05
    anchors = torch.randint(0, V, (B,), dtype=torch.int32, device=dev)
    temps = torch.full((B,), 0.7 if stochastic else 0.0, dtype=torch.float32, device=dev)
    seeds = torch.arange(100, 100 + B, dtype=torch.int64, device=dev)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=dev)
    apos = torch.full((B,), 16, dtype=torch.int32, device=dev)

    plan = int(torch.ops.keel_deepseek_v41.markov_prepare(1, stochastic))
    q_ws_bytes = int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(B)) if stochastic else 0
    q_ws = torch.zeros((max(1, q_ws_bytes),), dtype=torch.uint8, device=dev) if stochastic else None

    draft_out = torch.empty((B, 5), dtype=torch.int32, device=dev)
    q_stats_out = torch.empty((B, 5, 3), dtype=torch.float32, device=dev) if stochastic else None
    torch.ops.keel_deepseek_v41.markov_draft_step(
        plan,
        -1,
        base,
        w1,
        w2,
        anchors,
        torch.tensor([B], dtype=torch.int32, device=dev),
        temps if stochastic else None,
        temps if stochastic else None,
        seeds if stochastic else None,
        ctrs if stochastic else None,
        apos if stochastic else None,
        False,
        draft_out,
        q_stats_out,
        None,
        q_ws,
        4,
        None,
    )
    torch.cuda.synchronize(dev)

    # Verify tail rows (64..B-1) match standalone small-batch execution bit-for-bit!
    rem = B - 64
    q_ws_t = (
        torch.zeros((max(1, int(torch.ops.keel_deepseek_v41.markov_q_workspace_bytes(rem))),), dtype=torch.uint8, device=dev)
        if stochastic
        else None
    )
    draft_tail = torch.empty((rem, 5), dtype=torch.int32, device=dev)
    q_stats_tail = torch.empty((rem, 5, 3), dtype=torch.float32, device=dev) if stochastic else None
    torch.ops.keel_deepseek_v41.markov_draft_step(
        plan,
        -1,
        base[64:].contiguous(),
        w1,
        w2,
        anchors[64:].contiguous(),
        torch.tensor([rem], dtype=torch.int32, device=dev),
        temps[64:].contiguous() if stochastic else None,
        temps[64:].contiguous() if stochastic else None,
        seeds[64:].contiguous() if stochastic else None,
        ctrs[64:].contiguous() if stochastic else None,
        apos[64:].contiguous() if stochastic else None,
        False,
        draft_tail,
        q_stats_tail,
        None,
        q_ws_t,
        4,
        None,
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(draft_out[64:, :4], draft_tail[:, :4])


# ---------------------------------------------------------------------------
# Batched flush_engram_lookback, TP SWMR digest flag, Decode KELB,
#        and R1 vendor.keel.spec_budget_truncation + engram_async_decode
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_batched_flush_engram_lookback() -> None:
    """Coalesced flush_engram_lookback updates single, contiguous, and non-contiguous slots accurately."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=32, max_batch_tokens=64, device=dev)

    # 1. Contiguous slots [2, 3, 4, 5]
    for s in (2, 3, 4, 5):
        ws.update_engram_lookback(s, [s * 10 + 1, s * 10 + 2, s * 10 + 3])
    ws.flush_engram_lookback()
    torch.cuda.synchronize(dev)
    for s in (2, 3, 4, 5):
        assert ws.engram_lookback[s].cpu().tolist() == [s * 10 + 1, s * 10 + 2, s * 10 + 3]
    assert ws.engram_lookback[1].cpu().tolist() == [-1, -1, -1]

    # 2. Non-contiguous slots [0, 7, 15, 31]
    for s in (0, 7, 15, 31):
        ws.update_engram_lookback(s, [s + 100, s + 200])
    ws.flush_engram_lookback()
    torch.cuda.synchronize(dev)
    for s in (0, 7, 15, 31):
        assert ws.engram_lookback[s].cpu().tolist() == [-1, s + 100, s + 200]
    # Untouched slot 2 remains intact
    assert ws.engram_lookback[2].cpu().tolist() == [21, 22, 23]


def test_tp_verify_digest_env_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """KEEL_TP_VERIFY_DIGEST defaults to disabled (0) and enables cleanly on 1."""
    monkeypatch.delenv("KEEL_TP_VERIFY_DIGEST", raising=False)
    assert not _tp_verify_digest_enabled()
    monkeypatch.setenv("KEEL_TP_VERIFY_DIGEST", "1")
    assert _tp_verify_digest_enabled()
    monkeypatch.setenv("KEEL_TP_VERIFY_DIGEST", "0")
    assert not _tp_verify_digest_enabled()


def test_spec_budget_truncation_and_engram_async_decode_negotiation() -> None:
    """Verify vendor.keel.spec_budget_truncation and vendor.deepseek_v41.engram_async_decode digests,
    StepEngine._member budget validation with/without negotiation, and Verify truncation."""
    expected_trunc_digest = hashlib.sha256(b"vendor.keel.spec_budget_truncation:step:v1").hexdigest()
    trunc_desc = descriptor("vendor.keel.spec_budget_truncation", "step", 0, "v1")
    assert trunc_desc["schema_digest"] == expected_trunc_digest
    assert trunc_desc["namespace"] == "vendor.keel"
    assert trunc_desc["name"] == "spec_budget_truncation"
    assert trunc_desc["scope"] == "step"
    assert trunc_desc["max_bytes"] == 0
    assert trunc_desc["required"] is True

    expected_dec_digest = hashlib.sha256(b"vendor.deepseek_v41.engram_async_decode:step:v1").hexdigest()
    dec_desc = descriptor("vendor.deepseek_v41.engram_async_decode", "step", 0, "v1")
    assert dec_desc["schema_digest"] == expected_dec_digest
    assert dec_desc["max_bytes"] == 0

    # Verify DeepSeekV41KeelEngine.offer() advertises vendor.keel.spec_budget_truncation
    # and vendor.deepseek_v41.engram_async_decode when engram_async_worker is advertised.
    cfg_r1 = _mini_cfg(num_draft_layers=1)
    eng = DeepSeekV41KeelEngine(config=cfg_r1, dry_run=True, max_seqs=8)
    eng.workspace = DeepSeekV41Workspace(cfg_r1, max_seqs=8, max_batch_tokens=64, device=torch.device("cpu"))
    eng._loaded = True
    offer = eng.offer("sess-r1-test")
    ext_map = {(e["namespace"], e["name"]): e for e in offer["extensions"]}
    assert ("vendor.keel", "spec_budget_truncation") in ext_map
    assert ext_map[("vendor.keel", "spec_budget_truncation")]["schema_digest"] == expected_trunc_digest

    # Verify StepEngine._member budget check WITH vs WITHOUT spec_budget_truncation negotiated.
    class _DummyStepEngine(StepEngine):
        def __init__(self) -> None:
            super().__init__()
            self.slots = SlotTable(8)
            self.kinds = []

    def _run_member_check(with_trunc: bool, *, generated: int, max_new: int, pos: int, max_ctx: int) -> None:
        se = _DummyStepEngine()
        exts = [trunc_desc] if with_trunc else []
        se.select(
            {
                "identity": {"vocab_size": 1000},
                "limits": {"max_context_tokens": max_ctx, "max_active_requests": 8},
                "roles": ["generate"],
                "execution": {
                    "page_tokens": 64,
                    "modes": ["SPEC_DRAFT", "SPEC_VERIFY"],
                    "max_members": 8,
                    "max_rows": 64,
                    "supports_masked_padding": True,
                    "max_chain_depth": 4,
                    "device_cursor_resolution": True,
                    "speculation": {"split": {"max_width": 4}},
                },
                "extensions": exts,
            }
        )
        ref = c.SlotRef(slot=0, generation=1)
        st = SlotState(slot=0, sampling=SamplingParams(), max_new_tokens=max_new, ref=ref)
        st.prompt_len = pos
        st.generated = generated
        st.position = pos
        st.last_sampled_token = 7
        st.producer = 1
        st.draft_ticket = 2
        st.draft_width = 4
        se.slots.install(st)
        m_draft = c.StepMember(
            slot_ref=ref,
            action=p.StepAction.DRAFT,
            input_source=p.InputSource.TOKENS,
            chained=None,
            spec_width=4,
            max_output=4,
            position=pos,
            protected_prefix_end=0,
            flags=p.MEMBER_FLAG_SAMPLE,
            tokens_offset=0,
            tokens_len=1,
            ext_offset=0,
            ext_len=0,
        )
        batch_d = c.StepBatch(
            shape=c.StepShape(p.ExecMode.SPEC_DRAFT, 1, 5, 0, spec_width=4),
            physical_row_budget=5,
            verify_width=None,
            step_ext_bytes=0,
            members=[m_draft],
            tokens=[7],
            ext=b"",
        )
        se._member(m_draft, batch_d)

        m_ver = c.StepMember(
            slot_ref=ref,
            action=p.StepAction.VERIFY,
            input_source=p.InputSource.CHAINED,
            chained=c.ChainedInput(ref, p.ChainResultKind.DRAFT_PROPOSAL, 2),
            spec_width=4,
            max_output=5,
            position=pos,
            protected_prefix_end=0,
            flags=p.MEMBER_FLAG_SAMPLE,
            tokens_offset=0,
            tokens_len=0,
            ext_offset=0,
            ext_len=0,
        )
        batch_v = c.StepBatch(
            shape=c.StepShape(p.ExecMode.SPEC_VERIFY, 1, 5, 0, spec_width=4),
            physical_row_budget=5,
            verify_width=None,
            step_ext_bytes=0,
            members=[m_ver],
            tokens=[],
            ext=b"",
        )
        se._member(m_ver, batch_v)

    # Without negotiation: remaining=1 with k=4 MUST raise ValueError!
    with pytest.raises(ValueError, match="invalid pending input or budget"):
        _run_member_check(False, generated=9, max_new=10, pos=20, max_ctx=128)

    # With negotiation: remaining=1 with k=4 SUCCEEDS for both Draft & Verify!
    _run_member_check(True, generated=9, max_new=10, pos=20, max_ctx=128)

    # With negotiation: exhausted budget (generated == max_new) STILL rejected!
    with pytest.raises(ValueError, match="invalid pending input or budget"):
        _run_member_check(True, generated=10, max_new=10, pos=20, max_ctx=128)

    # With negotiation: exceeding max_context_tokens for K+1 rows STILL rejected!
    with pytest.raises(ValueError, match="output or context limit"):
        _run_member_check(True, generated=9, max_new=10, pos=125, max_ctx=128)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (CUDA_AVAILABLE and has_native_filtered_sampling() and has_native_sharded_logprob()),
    reason="CUDA + native filtered sampling required",
)
def test_decode_trunk_logits_cuda_graph_hit_and_parity(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mixed grammar+penalty+logprobs DECODE batch replays Decode trunk_logits CUDA Graph
    with zero eager trunk calls on step 2 and exact tokens + logprobs."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(vocab_size=256, hidden_size=64, num_hidden_layers=2, page_tokens=16)
    torch.manual_seed(99)
    w_proj = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev) * 0.25
    emb = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)

    class _DecodeGraphModel:
        def __init__(self) -> None:
            self.engram = None
            self.draft = None
            self.aux_streams = [torch.cuda.Stream(dev) for _ in range(2)]
            self.lm_head = SimpleNamespace(weight=w_proj)
            self.trunk_calls = 0

        def forward_trunk(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any, **kw: Any):
            self.trunk_calls += 1
            return emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long)), None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ w_proj.t()

    model = _DecodeGraphModel()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        dry_run=False,
        max_seqs=16,
        max_batch_tokens=64,
        page_tokens=16,
        device=dev,
        enable_cuda_graph=True,
    )
    eng.model = model
    eng.workspace = DeepSeekV41Workspace(cfg, max_seqs=16, max_batch_tokens=64, device=dev)
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng._loaded = True
    eng.cuda_graph_runner.register_buckets([KtStepBucket(mode=p.ExecMode.DECODE, rows=[4, 8], contexts=[256])])

    # slot 0: grammar
    st0 = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=32, ref=c.SlotRef(0, 1))
    st0.set_grammar_matcher(_grammar(cfg.vocab_size, [[50, 51], [52, 53]]))
    # slot 1: penalties
    st1 = SlotState(
        slot=1,
        sampling=SamplingParams(temperature=0.0, repetition_penalty=1.5, presence_penalty=0.6, frequency_penalty=0.3),
        max_new_tokens=32,
        ref=c.SlotRef(1, 1),
    )
    st1.prompt_token_ids = {10, 20, 30}
    st1.generated_token_counts = {20: 2}
    # slot 2: top_logprobs=0
    st2 = SlotState(slot=2, sampling=SamplingParams(temperature=0.0), max_new_tokens=32, logprobs=0, ref=c.SlotRef(2, 1))
    # slot 3: top_logprobs=3
    st3 = SlotState(slot=3, sampling=SamplingParams(temperature=0.0), max_new_tokens=32, logprobs=3, ref=c.SlotRef(3, 1))
    states = [st0, st1, st2, st3]
    for st in states:
        st.position = 5
        eng.slots.install(st)

    def _run_decode_step(step_toks: list[int], pos: int) -> list[Any]:
        members = [
            KtStepMember(
                slot=i,
                input_source=KtInputSource.TOKENS,
                spec_width=0,
                position=pos,
                flags=p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_SCORES if i in (2, 3) else 0),
                tokens_offset=i,
                tokens_len=1,
            )
            for i in range(4)
        ]
        sb = KtStepBatch(mode=p.ExecMode.DECODE, members=members, tokens=step_toks)
        return eng.execute_step(sb)

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with eng.cuda_graph_runner.precapture_scope():
        out1 = _run_decode_step([11, 22, 33, 44], pos=5)
    assert eng.cuda_graph_runner.replay_count == 1
    assert out1[0].tokens[0] in (50, 51)
    assert len(out1[2].scores) == 1
    assert len(out1[3].scores) == 1
    ref_l2 = F.log_softmax((emb[33:34] @ w_proj.t()), dim=-1)
    assert abs(out1[2].scores[0].logprob - float(ref_l2[0, out1[2].tokens[0]].item())) < 1e-4

    calls_after = model.trunk_calls
    out2 = _run_decode_step([11, 22, 33, 44], pos=6)
    assert eng.cuda_graph_runner.replay_count == 2
    assert model.trunk_calls == calls_after, "Expected pure CUDA Graph replay on step 2!"
    assert out2[0].tokens[0] in (52, 53)
    assert out2[2].tokens == out1[2].tokens
    assert out2[3].tokens == out1[3].tokens


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_verify_aux_stream_draft_seeding_overlap_in_cg(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify combine_target_aux + seed_context_kv_planar execute on aux_streams[1]
    overlapped with LM head + sampling inside Verify CUDA Graph with zero race."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_draft_layers=1)
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=dev)
    meta_builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    runner = CudaGraphBucketRunner(dev)
    runner.register_buckets([KtStepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[4], contexts=[256])])

    w_proj = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    emb = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)

    class _DraftSeedModel:
        def __init__(self) -> None:
            self.engram = None
            self.aux_streams = [torch.cuda.Stream(dev) for _ in range(2)]
            self.lm_head = SimpleNamespace(weight=w_proj)
            self.seed_stream_ids: list[int] = []
            self.draft = self

        def forward_trunk(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any, **kw: Any):
            h = emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long))
            aux = [h * 0.5]
            return h, aux

        def combine_target_aux(self, aux_list: list[torch.Tensor]) -> torch.Tensor:
            self.seed_stream_ids.append(torch.cuda.current_stream(dev).cuda_stream)
            return aux_list[0] + 1.0

        def seed_context_kv_planar(
            self, x: torch.Tensor, pos: torch.Tensor, slots: torch.Tensor, row_reqs: torch.Tensor
        ) -> None:
            self.seed_stream_ids.append(torch.cuda.current_stream(dev).cuda_stream)
            # Touch a workspace tensor so CUDA graph tracks the side stream work
            ws.engram_lookback[:1].add_(0)

        _native_bf16_lm_head_weight = (
            KeelDeepSeekV41ForCausalLM._native_bf16_lm_head_weight
        )

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ w_proj.t()

        def compute_sharded_greedy_argmax(
            self, hidden: torch.Tensor, *, vocab_begin: int = 0
        ) -> tuple[torch.Tensor, torch.Tensor]:
            logits = hidden @ w_proj.t()
            vals, ids = logits.max(dim=-1)
            return vals, ids.to(torch.int32) + int(vocab_begin)

    model = _DraftSeedModel()
    executor = SpecVerifyExecutor(
        cfg, ws, model, meta_builder, rank=0, tp_size=1, hx_handle=-1, cuda_graph_runner=runner
    )
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "0")
    with runner.precapture_scope():
        out = executor.execute(
            member_slots=[0, 1],
            member_positions=[4, 4],
            member_tokens=[[1, 2], [3, 4]],
            temperatures=[0.0, 0.0],
        )
    assert runner.replay_count == 1
    assert len(model.seed_stream_ids) >= 2
    assert all(sid == model.aux_streams[1].cuda_stream for sid in model.seed_stream_ids)
    assert len(out.next_tokens) == 2


def test_step_engine_no_encode_skips_encode_step_done(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1..3 path run_batches_raw_pipelined_no_encode updates slot state without calling encode_step_done."""
    from vllm.keel.models.dummy import DummyEngineConfig, DummyModelEngine

    eng = DummyModelEngine(
        DummyEngineConfig(vocab_size=1024, max_context=512, max_seqs=8, page_tokens=16, state_only=True)
    )
    eng.select(
        {
            "identity": {"vocab_size": 1024},
            "limits": {"max_context_tokens": 512, "max_active_requests": 8, "max_result_bytes": 65536},
            "roles": ["generate"],
            "generation": {"max_top_logprobs": 20},
            "resources": {"strict_graph_capture": False},
            "execution": {
                "page_tokens": 16,
                "modes": ["prefill", "decode"],
                "max_members": 8,
                "max_rows": 64,
                "supports_masked_padding": True,
                "max_chain_depth": 4,
                "device_cursor_resolution": True,
                "speculation": "none",
            },
            "extensions": [],
        }
    )
    eng.kinds = []
    ref = c.SlotRef(slot=0, generation=1)
    st = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=16, ref=ref)
    st.prompt_len = 2
    eng.slots.install(st)

    sb = c.StepBatch(
        shape=c.StepShape(p.ExecMode.PREFILL, 1, 2, 0, spec_width=0),
        physical_row_budget=2,
        verify_width=None,
        step_ext_bytes=0,
        members=[
            c.StepMember(
                slot_ref=ref,
                action=p.StepAction.PREFILL,
                input_source=p.InputSource.TOKENS,
                chained=None,
                spec_width=0,
                max_output=1,
                position=0,
                protected_prefix_end=0,
                flags=p.MEMBER_FLAG_SAMPLE,
                tokens_offset=0,
                tokens_len=2,
                ext_offset=0,
                ext_len=0,
            )
        ],
        tokens=[10, 20],
        ext=b"",
    )
    raw = c.encode_step_submit(c.StepSubmit(ticket=1, ops=[], step=sb))

    encode_called = False
    orig_encode = c.encode_step_done

    def _trap_encode(*args: Any, **kwargs: Any) -> bytes:
        nonlocal encode_called
        encode_called = True
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(c, "encode_step_done", _trap_encode)
    eng.run_batches_raw_pipelined_no_encode([raw])
    assert not encode_called, "Rank 1..3 no-encode path must NOT call encode_step_done!"
    assert st.position == 2
    assert st.generated == 1


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_decode_kelb_async_lookback_and_offer(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify vendor.deepseek_v41.engram_async_decode is advertised with engram_async_worker
    and Decode step routes step.lookup through lookup_from_record272_into_static."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", "1")
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(vocab_size=256, hidden_size=64, num_hidden_layers=2, engram_layer_ids=(1,))
    w_proj = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    emb = torch.randn((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)

    class _FakeEngramCtrl:
        def __init__(self) -> None:
            self.enabled = True
            self.has_record272_lookup = True
            self._record272_lookup = object()
            self.n_hash_cols = 4
            self.head_dim = 16
            self.layer_ids = (1,)
            self.calls: list[tuple[int, Any]] = []

        def lookup_from_record272_into_static(
            self,
            table: Any,
            qstarts: Any,
            pos_arr: Any,
            lb_flat: Any,
            ft_arr: Any,
            dst_rows: torch.Tensor,
            dst_mask: torch.Tensor,
            *,
            num_reqs: int,
            async_h2d: bool | None = None,
        ) -> None:
            self.calls.append((int(num_reqs), ft_arr.tolist()))
            dst_mask[:num_reqs] = 1

    class _ModelWithEngram:
        def __init__(self) -> None:
            self.engram = _FakeEngramCtrl()
            self.draft = None
            self.aux_streams = [torch.cuda.Stream(dev) for _ in range(2)]
            self.lm_head = SimpleNamespace(weight=w_proj)
            self.got_static_engram = False

        def forward_trunk(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any, **kw: Any):
            if kw.get("static_engram_inputs") is not None:
                self.got_static_engram = True
            return emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long)), None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ w_proj.t()

    model = _ModelWithEngram()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        dry_run=False,
        max_seqs=8,
        max_batch_tokens=32,
        page_tokens=16,
        device=dev,
        enable_cuda_graph=False,
    )
    eng.model = model
    eng.workspace = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=32, device=dev)
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng._loaded = True
    # Check offer advertises vendor.deepseek_v41.engram_async_decode whenever engram_async_worker is advertised
    offer = eng.offer("sess-kelb-dec")
    ext_map = {(e["namespace"], e["name"]): e for e in offer["extensions"]}
    assert ("vendor.deepseek_v41", "engram_async_worker") in ext_map
    assert ("vendor.deepseek_v41", "engram_async_decode") in ext_map
    assert ext_map[("vendor.deepseek_v41", "engram_async_decode")]["schema_digest"] == hashlib.sha256(
        b"vendor.deepseek_v41.engram_async_decode:step:v1"
    ).hexdigest()

    st = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=16, ref=c.SlotRef(0, 1))
    st.position = 5
    eng.slots.install(st)

    m = KtStepMember(
        slot=0,
        input_source=KtInputSource.TOKENS,
        spec_width=0,
        position=5,
        flags=p.MEMBER_FLAG_SAMPLE,
        tokens_offset=0,
        tokens_len=1,
    )
    sb = KtStepBatch(
        mode=p.ExecMode.DECODE,
        members=[m],
        tokens=[12],
        lookup=(3, np.array([[1, 2, 3]], dtype=np.int32), np.array([12], dtype=np.int32)),
    )
    out = eng.execute_step(sb)
    assert len(model.engram.calls) == 1
    assert model.engram.calls[0] == (1, [12])
    assert model.got_static_engram
    assert len(out[0].tokens) == 1


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_verify_budget_truncation_exact_cut() -> None:
    """When vendor.keel.spec_budget_truncation allows K=4 Verify on a member with remaining=2,
    Verify truncates cleanly at 2 emitted tokens with exact accepted count, committed_pos,
    FinishReason.LENGTH, and truncated scores."""
    dev = torch.device("cuda:0")
    cfg = _mini_cfg(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_draft_layers=1, page_tokens=16)
    w_proj = torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    # Make logits strongly prefer tokens 10, 11, 12, 13, 14 for inputs 1, 10, 11, 12, 13!
    emb = torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=torch.float32, device=dev)
    for idx, (inp, tgt) in enumerate([(1, 10), (10, 11), (11, 12), (12, 13), (13, 14)]):
        emb[inp, idx] = 1.0
        w_proj[tgt, idx] = 10.0

    class _DetModel:
        def __init__(self) -> None:
            self.engram = None
            self.draft = None
            self.lm_head = SimpleNamespace(weight=w_proj)

        def forward_trunk(self, input_ids: torch.Tensor, positions: torch.Tensor, step_meta: Any, **kw: Any):
            return emb.index_select(0, input_ids.clamp(0, cfg.vocab_size - 1).to(torch.long)), None

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return hidden @ w_proj.t()

    eng = DeepSeekV41KeelEngine(
        config=cfg,
        dry_run=False,
        max_seqs=8,
        max_batch_tokens=64,
        page_tokens=16,
        device=dev,
        enable_cuda_graph=False,
    )
    eng.model = _DetModel()
    eng.workspace = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=dev)
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng._loaded = True

    st = SlotState(
        slot=0,
        sampling=SamplingParams(temperature=0.0),
        max_new_tokens=10,
        logprobs=0,
        ref=c.SlotRef(0, 1),
    )
    st.generated = 8  # remaining budget == 2, while spec_width == 4 (all 4 drafts would accept!)
    st.position = 20
    eng.slots.install(st)

    m = KtStepMember(
        slot=0,
        input_source=KtInputSource.TOKENS,
        spec_width=4,
        position=20,
        flags=p.MEMBER_FLAG_SAMPLE | p.MEMBER_FLAG_SCORES,
        tokens_offset=0,
        tokens_len=5,
    )
    sb = KtStepBatch(mode=p.ExecMode.SPEC_VERIFY, members=[m], tokens=[1, 10, 11, 12, 13])
    res = eng.execute_step(sb)
    mr = res[0]
    assert mr.tokens == [10, 11], f"Expected exact cut at remaining=2, got {mr.tokens}"
    assert mr.accepted_drafts == 2
    assert mr.committed_pos == 22
    assert mr.finish == p.FinishReason.LENGTH
    assert len(mr.scores) == 2


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("T", [1, 8, 16, 24, 64, 80, 128, 160, 256, 300])
def test_lm_head_local_argmax_banned_bitmask_exact(T: int) -> None:
    """Fused lm_head_local_argmax and rmsnorm_lm_head_local_argmax with banned_bitmask
    match masked full logits across small_t, Swap-AB, Swap-AB C2, and Normal-AB kernels."""
    from vllm.keel.models.deepseek_v41 import ops as _ops
    from vllm.keel.models.deepseek_v41.sampling import build_local_banned_bitmask

    if not _ops.has_native_lm_head_local_argmax():
        pytest.skip("native lm_head_local_argmax not built")

    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(15100 + T)
    K = _ops.HIDDEN_SIZE
    W = 32768
    vocab_begin = 32768

    x = torch.randn((T, K), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    w_head = torch.randn((W, K), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
    norm_w = (torch.randn((K,), dtype=torch.bfloat16, device=dev, generator=gen) * 0.1 + 1.0).contiguous()
    eps = 1e-6

    # Compute unmasked reference logits and ban the top-1 token of several rows + boundary indices.
    ref_logits = _ops.lm_head_forward(x, w_head)
    _, unmasked_top = ref_logits.max(dim=-1)
    ban_locals = sorted({int(unmasked_top[i].item()) for i in range(min(T, 12))} | {0, 1, 31, 32, W - 2, W - 1})
    ban_globals = tuple(vocab_begin + v for v in ban_locals) + (0, 5, vocab_begin + W + 7)
    bm = build_local_banned_bitmask(ban_globals, vocab_begin, W, dev)

    ref_masked = ref_logits.clone()
    ref_masked[:, ban_locals] = float("-inf")
    ref_vals, ref_local_ids = ref_masked.max(dim=-1)
    ref_ids = ref_local_ids.to(torch.int32) + vocab_begin

    got_vals, got_ids = _ops.lm_head_local_argmax(
        x, w_head, vocab_begin=vocab_begin, banned_bitmask=bm
    )
    assert torch.equal(got_ids, ref_ids), f"T={T} lm_head_local_argmax banned ids mismatch"
    torch.testing.assert_close(got_vals, ref_vals, rtol=1e-4, atol=1e-4)

    # Verify rmsnorm_lm_head_local_argmax with banned_bitmask too.
    ref_norm_logits = _ops.rmsnorm_lm_head(x, norm_w, eps, w_head)
    _, unmasked_norm_top = ref_norm_logits.max(dim=-1)
    ban_locals_n = sorted({int(unmasked_norm_top[i].item()) for i in range(min(T, 12))} | {0, 63, W - 1})
    bm_n = build_local_banned_bitmask(
        tuple(vocab_begin + v for v in ban_locals_n), vocab_begin, W, dev
    )
    ref_norm_masked = ref_norm_logits.clone()
    ref_norm_masked[:, ban_locals_n] = float("-inf")
    ref_nvals, ref_nlocal = ref_norm_masked.max(dim=-1)
    ref_nids = ref_nlocal.to(torch.int32) + vocab_begin

    got_nvals, got_nids = _ops.rmsnorm_lm_head_local_argmax(
        x, norm_w, eps, w_head, vocab_begin=vocab_begin, banned_bitmask=bm_n
    )
    assert torch.equal(got_nids, ref_nids), f"T={T} rmsnorm_lm_head_local_argmax banned ids mismatch"
    torch.testing.assert_close(got_nvals, ref_nvals, rtol=1e-4, atol=1e-4)
