# SPDX-License-Identifier: Apache-2.0
"""Unit tests for native SM90 ops, MTP/Verify speculative paths, and 3-stage Prefill pruning."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tests.keel.helpers.constraints import NameManager, names
from tests.keel.helpers.draft import (
    _FakeDraftModel,
    _FakeTargetModelForVerify,
    _make_rope_cache,
    _mini_cfg,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM
from vllm.keel.models.deepseek_v41.spec_mtp import (
    MtpDraftExecutor,
    build_mtp_block_tokens,
)
from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
    LayerStepMetadata,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)


def test_b1_nvfp4_and_planar_mxfp8_roundtrip_and_bit_layout() -> None:
    torch.manual_seed(42)
    x = torch.randn((4, 512), dtype=torch.float32) * 1.5

    # 1. B1 NVFP4 encode/decode accuracy & exact bit layout check.
    data_u8, scale_u8 = ops.encode_nvfp4_b1_row_512(x)
    assert data_u8.shape == (4, 256) and data_u8.dtype == torch.uint8
    assert scale_u8.shape == (4, 32) and scale_u8.dtype == torch.uint8
    recon_fp4 = ops.decode_nvfp4_b1_row_512(data_u8, scale_u8)
    assert recon_fp4.shape == (4, 512)
    cos_sim = torch.nn.functional.cosine_similarity(x, recon_fp4, dim=-1)
    assert (cos_sim > 0.96).all()

    # Exact grid values (e2m1 values with scale = 1.0) round-trip bit-for-bit.
    exact_grid = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0],
        dtype=torch.float32,
    ).repeat(32).unsqueeze(0)
    d_exact, s_exact = ops.encode_nvfp4_b1_row_512(exact_grid)
    assert torch.allclose(ops.decode_nvfp4_b1_row_512(d_exact, s_exact), exact_grid, atol=0.0)

    # Verify B1 byte-local packing on word 0 (channels 0..7):
    # channel 0 = 0.0 (code 0), channel 4 = 2.0 (code 4 -> e1=1, e0=0, m=0, sign=0).
    # In B1, slot 4 puts e1 at bit 6 -> byte 0 must have bit 6 set (= 0x40).
    assert int(d_exact[0, 0].item()) == 0x40

    # 2. Planar MXFP8 encode/decode + SWA insert & prefill commit.
    m_data, m_scale = ops.encode_mxfp8_row_512(x)
    assert m_data.shape == (4, 512) and m_scale.shape == (4, 16)
    recon_fp8 = ops.decode_mxfp8_row_512(m_data, m_scale)
    cos_fp8 = torch.nn.functional.cosine_similarity(x, recon_fp8, dim=-1)
    assert (cos_fp8 > 0.998).all()

    rope = _make_rope_cache(300)
    staging_cap = 160
    staging_stride = ops.align_up(staging_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    dst_cap = 136
    dst_stride = ops.align_up(dst_cap * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    staging_rings = torch.zeros((1, staging_stride), dtype=torch.uint8)
    dst_rings = torch.zeros((2, dst_stride), dtype=torch.uint8)

    kv_seq = torch.randn((150, 512), dtype=torch.bfloat16)
    q_seq = torch.randn((150, 8, 512), dtype=torch.bfloat16)
    q_orig = q_seq.clone()
    pos_seq = torch.arange(150, dtype=torch.int64)
    ops.swa_rope_quant_insert(
        kv=kv_seq,
        q=q_seq,
        positions=pos_seq,
        cos_sin_cache=rope,
        swa_rings=staging_rings,
        req_slot_ids=torch.tensor([0], dtype=torch.int32),
        row_requests=torch.zeros((150,), dtype=torch.int32),
        ring_cap=staging_cap,
        ring_stride_bytes=staging_stride,
    )
    # Q was rotated in-place with forward RoPE.
    expected_q = ops.apply_rope_512(q_orig, pos_seq, rope, inverse=False)
    assert torch.allclose(q_seq.float(), expected_q.float(), atol=1e-2)

    # Commit trailing 128 positions [22..149] into dst_rings[slot=1].
    ops.swa_prefill_commit(
        staging_rings=staging_rings,
        dst_rings=dst_rings,
        dst_slot_ids=torch.tensor([1], dtype=torch.int32),
        query_spans=torch.tensor([[0, 150, 0]], dtype=torch.int32),
        staging_cap=staging_cap,
        staging_stride_bytes=staging_stride,
        dst_cap=dst_cap,
        dst_stride_bytes=dst_stride,
    )
    for p in (22, 100, 149):
        src_r = p % staging_cap
        dst_r = p % dst_cap
        assert torch.equal(
            dst_rings[1, dst_r * 512 : (dst_r + 1) * 512],
            staging_rings[0, src_r * 512 : (src_r + 1) * 512],
        )
        assert torch.equal(
            dst_rings[1, dst_cap * 512 + dst_r * 16 : dst_cap * 512 + (dst_r + 1) * 16],
            staging_rings[0, staging_cap * 512 + src_r * 16 : staging_cap * 512 + (src_r + 1) * 16],
        )


def test_pack_indexer_topk() -> None:
    topk_in = torch.tensor(
        [
            [-1, 5, -1, 2, 9, -1],
            [-1, -1, -1, -1, -1, -1],
            [0, 1, 2, 3, -1, 7],
        ],
        dtype=torch.int32,
    )
    pos_out = torch.full((3, 6), -99, dtype=torch.int32)
    cnt_out = torch.zeros((3,), dtype=torch.int32)

    ops.pack_indexer_topk(topk_in, pos_out, cnt_out)
    assert cnt_out.tolist() == [3, 0, 5]
    assert pos_out[0, :3].tolist() == [5, 2, 9]
    assert pos_out[2, :5].tolist() == [0, 1, 2, 3, 7]


def test_sm90_native_mla_modes_verify_causal_and_mtp_noncausal() -> None:
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=32, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    backend = Sm90NativeSparseMlaBackend(tp_size=1)
    rope = _make_rope_cache(64)

    # Seed slot 0 draft SWA ring (layer 6) with 2 history rows at positions 0, 1.
    draft_lid = cfg.num_hidden_layers
    hist_kv = torch.zeros((2, 512), dtype=torch.bfloat16)
    hist_kv[0, 0] = 2.0
    hist_kv[1, 1] = 2.0
    ops.swa_rope_quant_insert(
        kv=hist_kv,
        q=None,
        positions=torch.tensor([0, 1], dtype=torch.int64),
        cos_sin_cache=rope,
        swa_rings=ws.swa_rings[draft_lid],
        req_slot_ids=torch.tensor([0], dtype=torch.int32),
        row_requests=torch.tensor([0, 0], dtype=torch.int32),
        ring_cap=ws.swa_ring_cap,
        ring_stride_bytes=ws.swa_ring_stride_bytes,
    )
    ws.advance_swa_range(0, "draft", 0, 2)
    ws.advance_swa_range(0, "early", 0, 2)

    # Write 5 block rows at positions [2, 3, 4, 5, 6] with distinct signal in channel 10 on row 4 (pos 6).
    block_kv = torch.zeros((5, 512), dtype=torch.bfloat16)
    block_kv[0, 2] = 2.0
    block_kv[4, 10] = 8.0
    ops.swa_rope_quant_insert(
        kv=block_kv,
        q=None,
        positions=torch.tensor([2, 3, 4, 5, 6], dtype=torch.int64),
        cos_sin_cache=rope,
        swa_rings=ws.swa_rings[draft_lid],
        req_slot_ids=torch.tensor([0], dtype=torch.int32),
        row_requests=torch.zeros((5,), dtype=torch.int32),
        ring_cap=ws.swa_ring_cap,
        ring_stride_bytes=ws.swa_ring_stride_bytes,
    )
    # Also copy into early ring layer 0 for Verify comparison.
    ws.swa_rings[0][0].copy_(ws.swa_rings[draft_lid][0])

    # Query with strong weight on channel 10 (only present in block row 4 at pos 6).
    q = torch.zeros((5, 8, 512), dtype=torch.bfloat16)
    q[:, :, 10] = 6.0
    sink = torch.full((8,), -1e4, dtype=torch.float32)

    # MTP mode: non-causal intra-block -> row 0 (pos 2) MUST see row 4 (pos 6)!
    _, mtp_meta = builder.build(
        mode="mtp",
        member_slots=[0],
        member_positions=[2],
        member_query_lens=[5],
        page_tables={},
    )
    out_mtp = torch.zeros((5, 8, 512), dtype=torch.bfloat16)
    backend.forward_mtp(
        q=q,
        swa_cache=ws.swa_rings[draft_lid],
        swa_metadata=mtp_meta.swa_metadata,
        scale=512.0**-0.5,
        attn_sink=sink,
        n_local_heads=8,
        output=out_mtp,
        rope=rope,
    )
    assert out_mtp[0, 0, 10].item() > 4.0

    # Verify mode: causal intra-block -> row 0 (pos 2) MUST NOT see row 4 (pos 6),
    # while row 4 (pos 6) DOES see itself!
    _, ver_meta = builder.build(
        mode="verify",
        member_slots=[0],
        member_positions=[2],
        member_query_lens=[5],
        page_tables={},
    )
    out_ver = torch.zeros((5, 8, 512), dtype=torch.bfloat16)
    backend.forward_verify(
        q=q,
        swa_cache=ws.swa_rings[0],
        mla_cache=None,
        swa_metadata=ver_meta.swa_metadata,
        mla_metadata=None,
        topk_indices=None,
        compress_ratio=0,
        scale=512.0**-0.5,
        attn_sink=sink,
        n_local_heads=8,
        output=out_ver,
        rope=rope,
        layer_group="early",
    )
    assert abs(out_ver[0, 0, 10].item()) < 1e-3
    assert out_ver[4, 0, 10].item() > 4.0


def test_mtp_executor_block_construction_greedy_and_stochastic() -> None:
    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    draft_model = _FakeDraftModel(cfg, ws)
    executor = MtpDraftExecutor(cfg, ws, draft_model, builder, rank=0, tp_size=1)
    executor.prepare(max_seqs=4)

    # Verify exact [anchor, 128799, 128799, 128799, 128799] block builder.
    block_ids = build_mtp_block_tokens([10, 25])
    assert block_ids == [
        10, 128799, 128799, 128799, 128799,
        25, 128799, 128799, 128799, 128799,
    ]

    ws.advance_swa_range(0, "draft", 0, 12)
    ws.advance_swa_range(1, "draft", 0, 20)

    # 1. Greedy 5-step Markov drafting (4 proposals requested -> skip_last=True).
    draft_model.base_peak_tokens = [
        [20, 21, 22, 23, 24],
        [30, 31, 32, 33, 34],
    ]
    out_greedy = executor.execute(
        member_slots=[0, 1],
        member_positions=[12, 20],
        anchor_tokens=[5, 7],
        spec_widths=[4, 4],
        temperatures=[0.0, 0.0],
    )
    assert draft_model.last_mode == "mtp"
    assert draft_model.last_input_ids is not None
    assert draft_model.last_input_ids.tolist() == [
        5, 128799, 128799, 128799, 128799,
        7, 128799, 128799, 128799, 128799,
    ]
    assert out_greedy.draft_tokens_per_req == [[20, 21, 22, 23], [30, 31, 32, 33]]
    assert out_greedy.q_logits is None
    # Draft SWA valid_end MUST NOT advance during MTP drafting (writes stay in rollback slots).
    assert int(ws.swa_draft_valid_end[0].item()) == 12
    assert int(ws.swa_draft_valid_end[1].item()) == 20

    # 2. Stochastic Markov drafting: deterministic under Philox rng_seed/rng_counter, stores q_stats & q_logits.
    draft_model.base_peak_tokens = None
    ws.rng_seed[0] = 12345
    ws.rng_counter[0] = 3
    out_s1 = executor.execute(
        member_slots=[0],
        member_positions=[12],
        anchor_tokens=[5],
        spec_widths=[4],
        temperatures=[0.8],
    )
    out_s2 = executor.execute(
        member_slots=[0],
        member_positions=[12],
        anchor_tokens=[5],
        spec_widths=[4],
        temperatures=[0.8],
    )
    assert out_s1.draft_tokens_per_req == out_s2.draft_tokens_per_req
    assert out_s1.q_logits is not None
    assert executor.get_slot_q_logits(0) is not None
    scaled = out_s2.q_logits[:4] / 0.8
    peak, total, selected = ws.draft_q_stats[0, :4].unbind(-1)
    torch.testing.assert_close(peak, scaled.amax(1))
    torch.testing.assert_close(total, (scaled - peak[:, None]).exp().sum(1))
    torch.testing.assert_close(
        selected, scaled[torch.arange(4), out_s2.draft_tokens_tensor[0, :4]]
    )
    probs = (selected - peak).exp() / total
    assert (probs > 0.0).all() and (probs <= 1.0).all()


def test_spec_verify_ragged_partial_accept_c2_rollback_and_draft_seed() -> None:
    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    # Bind planar B1 MLA latent caches for C2 layer 1 (32 rows/page) and C1 layer 3 (64 rows/page).
    ws.bind_mla_latent_pool(
        [
            torch.zeros((4, 32 * 288), dtype=torch.uint8),
            torch.zeros((4, 64 * 288), dtype=torch.uint8),
        ]
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    draft = _FakeDraftModel(cfg, ws)

    # Ragged Verify batch:
    # - Req 0 (slot 0, start pos L=10 [even], M=4 drafts [11, 12, 13, 14]):
    #   Target predicts [11, 12, 50, 99, 99] -> accepts a=2 drafts (rows 0, 1, 2 at pos 10, 11, 12);
    #   correction token = 50; committed_pos = 10 + 1 + 2 = 13.
    #   At row 2 (pos 12, even), C2 pending MUST be OPEN at pos 12 with latent == 13.0!
    # - Req 1 (slot 2, start pos L=20 [even], M=2 drafts [21, 22]):
    #   Target predicts [21, 60, 99] -> accepts a=1 draft (rows 0, 1 at pos 20, 21);
    #   correction token = 60; committed_pos = 20 + 1 + 1 = 22.
    #   At row 1 (pos 21, odd), pair (20, 21) closed -> C2 pending MUST be EMPTY (-1)!
    target_preds = [11, 12, 50, 1, 1, 21, 60, 1]
    model = _FakeTargetModelForVerify(cfg, ws, draft, target_preds)
    verifier = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1)

    ws.advance_swa_range(0, "early", 0, 10)
    ws.advance_swa_range(0, "late", 0, 10)
    ws.advance_swa_range(0, "draft", 0, 10)
    ws.advance_swa_range(2, "early", 0, 20)
    ws.advance_swa_range(2, "late", 0, 20)
    ws.advance_swa_range(2, "draft", 0, 20)

    out = verifier.execute(
        member_slots=[0, 2],
        member_positions=[10, 20],
        member_tokens=[[10, 11, 12, 13, 14], [20, 21, 22]],
        temperatures=[0.0, 0.0],
        page_tables={
            (0, KIND_MLA_LATENT): [0, 1],
            (0, KIND_INDEX_K): [0, 1],
            (2, KIND_MLA_LATENT): [2, 3],
            (2, KIND_INDEX_K): [2, 3],
        },
    )

    assert model.last_mode == "verify"
    assert out.accepted_counts == [2, 1]
    assert out.next_tokens == [50, 60]
    assert out.emitted_tokens_per_req == [[11, 12, 50], [21, 60]]
    assert out.committed_positions == [13, 22]

    # 1. SWA valid_end advanced to L + 1 + a (rejected rows outside valid range).
    assert int(ws.swa_early_valid_end[0].item()) == 13
    assert int(ws.swa_late_valid_end[0].item()) == 13
    assert int(ws.swa_draft_valid_end[0].item()) == 13
    assert int(ws.swa_early_valid_end[2].item()) == 22
    assert int(ws.swa_late_valid_end[2].item()) == 22
    assert int(ws.swa_draft_valid_end[2].item()) == 22

    # 2. C2 pending rolled back to exact Verify checkpoint row_begin + a!
    assert int(ws.c2_pending_pos[1][0].item()) == 12
    assert torch.allclose(ws.c2_pending_latent[1][0], torch.full((512,), 13.0))
    assert int(ws.c2_pending_pos[1][2].item()) == -1

    # 3. Engram lookback updated with accepted 1 + a tokens ([10, 11, 12] and [20, 21]).
    assert ws.engram_lookback[0].tolist() == [10, 11, 12]
    assert ws.engram_lookback[2].tolist() == [-1, 20, 21]

    # 4. Draft SWA rings immediately seeded with ALL M+1=8 rows of main_hidden!
    assert len(draft.seeded_calls) == 1
    assert draft.seeded_calls[0][0] == 8
    assert draft.seeded_calls[0][1] == [10, 11, 12, 13, 14, 20, 21, 22]

    # 5. RNG counter incremented for every verified request.
    assert int(ws.rng_counter[0].item()) == 1
    assert int(ws.rng_counter[2].item()) == 1


def test_spec_verify_stochastic_acceptance_and_rng_counter() -> None:
    cfg = _mini_cfg(vocab_size=32, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=32, device=torch.device("cpu"))
    ws.bind_mla_latent_pool(
        [
            torch.zeros((2, 32 * 288), dtype=torch.uint8),
            torch.zeros((2, 64 * 288), dtype=torch.uint8),
        ]
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    draft = _FakeDraftModel(cfg, ws)

    # Target puts overwhelming probability mass on drafted tokens [5, 6] + bonus 7 -> always accepted!
    model = _FakeTargetModelForVerify(cfg, ws, draft, [5, 6, 7])
    verifier = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1)

    ws.rng_seed[0] = 999
    ws.rng_counter[0] = 4
    ws.draft_q_stats[0, :2] = torch.tensor([0.0, 2.0, 0.0])

    out = verifier.execute(
        member_slots=[0],
        member_positions=[0],
        member_tokens=[[4, 5, 6]],
        temperatures=[0.7],
        page_tables={(0, KIND_MLA_LATENT): [0], (0, KIND_INDEX_K): [0]},
    )
    assert out.accepted_counts == [2]
    assert out.next_tokens == [7]
    assert int(ws.rng_counter[0].item()) == 5


def test_prefill_3stage_early_late_draft_seed_pruning() -> None:
    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=512, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    page_tables = {
        (0, KIND_MLA_LATENT): [0, 1, 2, 3],
        (0, KIND_INDEX_K): [0, 1, 2, 3],
        (1, KIND_MLA_LATENT): [4, 5, 6, 7],
        (1, KIND_INDEX_K): [4, 5, 6, 7],
    }

    # Case A: Intermediate ChunkedPrefill chunk (no sample) -> Late stage completely pruned (0 rows).
    plan_empty = builder.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[128],
        member_wants_sample=[False],
        page_tables=page_tables,
        late_tail_tokens=140,
    )
    assert plan_empty is not None
    assert plan_empty.cut_layer == 3
    assert plan_empty.late_row_indices.numel() == 0
    assert plan_empty.late_step_meta is None

    # Case B: Mixed prefill batch: req 0 (non-sampling, qlen=64) + req 1 (sampling, qlen=180).
    # Early processes all 244 rows; Late gathers ONLY req 1's last 140 rows (indices 104..243);
    # DraftSeed defaults to the exact same 140 rows (draft_seed_matches_late=True, no split)
    # with race-free tail guard req_min_write_pos=[52].
    plan_pruned = builder.build_prefill_stage_plan(
        member_slots=[0, 1],
        member_positions=[0, 0],
        member_query_lens=[64, 180],
        member_wants_sample=[False, True],
        page_tables=page_tables,
        late_tail_tokens=140,
        enable_draft_seed=True,
    )
    assert plan_pruned is not None
    assert plan_pruned.late_row_indices.shape == (140,)
    assert plan_pruned.late_row_indices[0].item() == 64 + 40
    assert plan_pruned.late_row_indices[-1].item() == 64 + 179
    assert plan_pruned.late_request_last_row == {1: 139}
    assert plan_pruned.draft_seed_matches_late is True
    assert plan_pruned.draft_seed_late_indices is None
    assert plan_pruned.draft_seed_positions is not None
    assert plan_pruned.draft_seed_positions[0].item() == 40
    assert plan_pruned.draft_seed_positions[-1].item() == 179
    assert plan_pruned.draft_seed_spans == [(1, 40, 180)]
    assert plan_pruned.draft_seed_min_write_pos is not None
    assert plan_pruned.draft_seed_min_write_pos.tolist() == [52]

    # Verify KeelDeepSeekV41ForCausalLM._forward_trunk_prefill_3stage runs Early on all T rows,
    # cut_layer.write_kv_only on all T rows, Late ONLY on late_row_indices (with skip_long_kv_write=True
    # at cut_layer), and unified DraftSeed over all 140 late rows without index_select!
    recorded: list[tuple[str, int, int, bool]] = []

    class _MockLayer:
        def __init__(self, lid: int) -> None:
            self.layer_id = lid

        def __call__(
            self,
            x: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            pre_mix=None,
            post_mix=None,
            res_mix=None,
            residual=None,
            engram_fn=None,
            capture_previous_aux: bool = False,
            skip_long_kv_write: bool = False,
        ):
            _ = (positions, step_meta, engram_fn)
            recorded.append(("fwd", self.layer_id, x.shape[0], skip_long_kv_write))
            t = x.shape[0]
            h = x.shape[1]
            if residual is None:
                residual = x.unsqueeze(1).repeat(1, 4, 1)
                post_mix = torch.ones((t, 4), dtype=torch.float32)
                res_mix = torch.ones((t, 4, 4), dtype=torch.float32)
                pre_mix = torch.ones((t, 4), dtype=torch.float32)
            aux = torch.ones((t, h), dtype=x.dtype) if capture_previous_aux else None
            return x, residual, post_mix, res_mix, pre_mix, aux

        def write_kv_only(
            self,
            x: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            pre_mix,
            post_mix,
            res_mix,
            residual,
        ) -> None:
            _ = (positions, step_meta, pre_mix, post_mix, res_mix, residual)
            recorded.append(("kv_only", self.layer_id, x.shape[0], False))

    class _MockEngram:
        enabled = False

        def layer_fn(self, _lid: int):
            return None

    # Build a lightweight shell invoking the real _forward_trunk_prefill_3stage method.
    shell = KeelDeepSeekV41ForCausalLM.__new__(KeelDeepSeekV41ForCausalLM)
    torch.nn.Module.__init__(shell)
    shell.cfg = cfg
    shell.vllm_config = None  # type: ignore[assignment]
    shell.workspace = ws
    shell.engram = _MockEngram()  # type: ignore[assignment]
    shell.vision = None
    shell.layers = [_MockLayer(i) for i in range(cfg.num_hidden_layers)]  # type: ignore[assignment]
    shell.norm = torch.nn.Identity()  # type: ignore[assignment]
    shell.draft = _FakeDraftModel(cfg, ws)  # type: ignore[assignment]
    shell._target_aux_set = set(cfg.dspark_target_layer_ids)

    # Monkeypatch mhc_final_collapse inside model module only if Triton unavailable on CPU.
    import vllm.keel.models.deepseek_v41.model as model_mod

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        # 1. Run empty-late plan: layers 4, 5 NEVER execute!
        recorded.clear()
        pos_empty, meta_empty = builder.build(
            mode="prefill",
            member_slots=[0],
            member_positions=[0],
            member_query_lens=[128],
            page_tables=page_tables,
            prefill_plan=plan_empty,
        )
        h_empty = torch.zeros((128, cfg.hidden_size), dtype=torch.bfloat16)
        normed_e, aux_e = shell._forward_trunk_prefill_3stage(
            h_empty, pos_empty, meta_empty, capture_dspark_aux=True
        )
        assert normed_e.shape == (0, cfg.hidden_size)
        assert aux_e is None
        assert recorded == [
            ("fwd", 0, 128, False),
            ("fwd", 1, 128, False),
            ("fwd", 2, 128, False),
            ("kv_only", 3, 128, False),
        ]

        # 2. Run pruned-tail plan: Early=244 rows, Late=140 rows (layer 3 skip_long_kv_write=True),
        #    unified DraftSeed=140 rows (no index_select split)!
        recorded.clear()
        pos_p, meta_p = builder.build(
            mode="prefill",
            member_slots=[0, 1],
            member_positions=[0, 0],
            member_query_lens=[64, 180],
            page_tables=page_tables,
            prefill_plan=plan_pruned,
        )
        h_full = torch.zeros((244, cfg.hidden_size), dtype=torch.bfloat16)
        normed_p, aux_p = shell._forward_trunk_prefill_3stage(
            h_full, pos_p, meta_p, capture_dspark_aux=True
        )
        assert normed_p.shape == (140, cfg.hidden_size)
        assert aux_p is not None and aux_p.shape == (140, 3 * cfg.hidden_size)
        assert recorded == [
            ("fwd", 0, 244, False),
            ("fwd", 1, 244, False),
            ("fwd", 2, 244, False),
            ("kv_only", 3, 244, False),
            ("fwd", 3, 140, True),
            ("fwd", 4, 140, False),
            ("fwd", 5, 140, False),
        ]
        assert len(shell.draft.seeded_calls) == 1
        assert shell.draft.seeded_calls[0][0] == 140
        assert int(ws.swa_draft_valid_begin[1].item()) == 52
        assert int(ws.swa_draft_valid_end[1].item()) == 180
    finally:
        model_mod.mhc_final_collapse = orig_collapse


def test_cross_chunk_half_prefill_and_cached_prefix_protection() -> None:
    import struct

    from tests.keel.helpers.contracts import extension
    from tests.keel.helpers.coordinator import member
    from vllm.keel.runtime.extensions import Registry, descriptor
    reg=Registry([descriptor("vendor.deepseek_v41.prefill","member",24,"<IIQQ:presence,reserved,late_from,seed_from")])
    raw=extension(reg,"member","vendor.deepseek_v41.prefill",struct.pack("<IIQQ",3,0,160,160))
    from dataclasses import replace
    entry=replace(member(),protected_prefix_end=64,ext_len=len(raw))
    assert struct.unpack("<IIQQ",reg.decode(raw,"member")["vendor.deepseek_v41.prefill"])==(3,0,160,160)
    assert entry.protected_prefix_end==64

    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=512, device=torch.device("cpu"))
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    page_tables = {
        (0, KIND_MLA_LATENT): [0, 1, 2, 3, 4],
        (0, KIND_INDEX_K): [0, 1, 2, 3, 4],
    }

    # Intermediate non-sampling chunk [128, 256) of a 300-token prompt with late_from=160:
    # must warm up Late + DraftSeed over [160, 256) even though wants_sample=False!
    plan = builder.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[128],
        member_query_lens=[128],
        member_wants_sample=[False],
        page_tables=page_tables,
        member_late_from=[160],
        member_seed_from=[160],
        member_cached_tokens=[160],
        enable_draft_seed=True,
    )
    assert plan is not None
    assert plan.late_row_indices.shape == (96,)
    assert plan.late_row_indices[0].item() == 32
    assert plan.late_req_spans == [(0, 160, 256)]
    assert plan.draft_seed_matches_late is True
    assert plan.draft_seed_spans == [(0, 160, 256)]

    # Verify cached_tokens masks index_k slot_mapping to -1 for pos < 160 and skips B1 write.
    _, meta = builder.build(
        mode="prefill",
        member_slots=[0],
        member_positions=[128],
        member_query_lens=[128],
        page_tables=page_tables,
        member_cached_tokens=[160],
    )
    assert meta.swa_metadata.req_cached_tokens is not None
    assert meta.swa_metadata.req_cached_tokens.tolist() == [160]
    c1_slots = meta.indexer_metadata_by_source[3].slot_mapping.tolist()
    assert all(s == -1 for s in c1_slots[:32])
    assert all(s >= 0 for s in c1_slots[32:])


def test_compact_128_swa_snapshot_cross_ring_cap_and_missing_truncate() -> None:
    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws_a = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=256, device=torch.device("cpu"))
    ws_b = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=256, device=torch.device("cpu"))
    # Simulate a receiver replica with a different swa_ring_cap (e.g. 224 vs 192).
    ws_b.swa_ring_cap = 224
    ws_b.swa_ring_stride_bytes = ops.align_up(224 * ops.SWA_ROW_BYTES, ops.SWA_RING_ALIGN)
    ws_b.swa_rings = [
        torch.zeros((2, ws_b.swa_ring_stride_bytes), dtype=torch.uint8)
        for _ in ws_b.swa_rings
    ]

    snap_pool = torch.zeros((2, ws_a.snapshot_layout.total_bytes), dtype=torch.uint8)
    ws_a.bind_swa_state_pool(snap_pool)
    ws_b.bind_swa_state_pool(snap_pool)

    # Populate early (layers 0..2) for positions [10, 170), leave late empty (missing SWA!).
    rope = _make_rope_cache(256)
    pos_t = torch.arange(10, 170, dtype=torch.int64)
    kv_t = torch.randn((160, 512), dtype=torch.bfloat16)
    for lid in range(3):
        ops.swa_rope_quant_insert(
            kv=kv_t,
            q=None,
            positions=pos_t,
            cos_sin_cache=rope,
            swa_rings=ws_a.swa_rings[lid],
            req_slot_ids=torch.tensor([0], dtype=torch.int32),
            row_requests=torch.zeros((160,), dtype=torch.int32),
            ring_cap=ws_a.swa_ring_cap,
            ring_stride_bytes=ws_a.swa_ring_stride_bytes,
        )
    ws_a.swa_early_valid_begin[0] = 10
    ws_a.swa_early_valid_end[0] = 170
    ws_a.swa_late_valid_begin[0] = 0
    ws_a.swa_late_valid_end[0] = 0  # missing late SWA

    ws_a.save_slot_state(slot=0, state_slot=1, position=170)
    ws_b.load_slot_state(slot=1, state_slot=1, position=170)

    # Missing late SWA cleanly truncates to [170, 170).
    assert int(ws_b.swa_early_valid_begin[1].item()) == 10
    assert int(ws_b.swa_early_valid_end[1].item()) == 170
    assert int(ws_b.swa_late_valid_begin[1].item()) == 170
    assert int(ws_b.swa_late_valid_end[1].item()) == 170

    # Trailing 128 positions [42, 170) match byte-for-byte across different ring_cap!
    for p in (42, 100, 169):
        a_slot = p % ws_a.swa_ring_cap
        b_slot = p % ws_b.swa_ring_cap
        a_data = ws_a.swa_rings[0][0, a_slot * 512 : (a_slot + 1) * 512]
        b_data = ws_b.swa_rings[0][1, b_slot * 512 : (b_slot + 1) * 512]
        assert torch.equal(a_data, b_data)


def test_advance_swa_ranges_batch_and_shadow_engram_lookback() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=6, max_batch_tokens=64, device=dev)

    # Seed slot 0 at [10, 130) (contiguous next first_pos=130 -> clamped by sliding_window=128),
    # slot 2 at [0, 50) (non-contiguous first_pos=70 -> resets begin=70),
    # slot 4 untouched sentinel (padded slot=-1 and beyond device_req_count).
    ws.swa_early_valid_begin[0] = 10
    ws.swa_early_valid_end[0] = 130
    ws.swa_late_valid_begin[0] = 10
    ws.swa_late_valid_end[0] = 130
    ws.swa_early_valid_begin[2] = 0
    ws.swa_early_valid_end[2] = 50
    ws.swa_early_valid_begin[4] = 5
    ws.swa_early_valid_end[4] = 9

    slots = torch.tensor([0, 2, -1, 4], dtype=torch.int32, device=dev)
    first_pos = torch.tensor([130, 70, 0, 9], dtype=torch.int32, device=dev)
    new_ends = torch.tensor([140, 75, 10, 20], dtype=torch.int32, device=dev)
    dev_cnt = torch.tensor([3], dtype=torch.int32, device=dev)
    toks_src = torch.tensor([41, 42, 99, 98], dtype=torch.int32, device=dev)
    rng_src = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=dev)

    ws.advance_swa_ranges_batch(
        slots,
        first_pos,
        new_ends,
        groups=("early", "late"),
        device_req_count=dev_cnt,
        rng_counter_src=rng_src,
        last_tokens_src=toks_src,
    )

    # Slot 0: contiguous [10, 140) clamped to [12, 140).
    assert int(ws.swa_early_valid_begin[0].item()) == 12
    assert int(ws.swa_early_valid_end[0].item()) == 140
    assert int(ws.swa_late_valid_begin[0].item()) == 12
    assert int(ws.swa_late_valid_end[0].item()) == 140
    # Slot 2: non-contiguous resets to [70, 75).
    assert int(ws.swa_early_valid_begin[2].item()) == 70
    assert int(ws.swa_early_valid_end[2].item()) == 75
    # Slot 4: index 3 >= device_req_count(3), untouched.
    assert int(ws.swa_early_valid_begin[4].item()) == 5
    assert int(ws.swa_early_valid_end[4].item()) == 9
    assert int(ws.rng_counter[0].item()) == 11
    assert int(ws.rng_counter[2].item()) == 22
    assert int(ws.rng_counter[4].item()) == 0
    assert int(ws.last_sampled_tokens[0].item()) == 41
    assert int(ws.last_sampled_tokens[2].item()) == 42

    # Verify accepted_counts mode over all 3 groups.
    acc = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device=dev)
    ws.advance_swa_ranges_batch(
        torch.tensor([0, 2, -1, 4], dtype=torch.int32, device=dev),
        torch.tensor([140, 75, 0, 9], dtype=torch.int32, device=dev),
        torch.tensor([0, 0, 0, 0], dtype=torch.int32, device=dev),
        groups=("early", "late", "draft"),
        device_req_count=dev_cnt,
        accepted_counts=acc,
    )
    assert int(ws.swa_early_valid_end[0].item()) == 143
    assert int(ws.swa_draft_valid_end[0].item()) == 143
    assert int(ws.swa_early_valid_end[2].item()) == 76
    assert int(ws.swa_early_valid_end[4].item()) == 9

    # Shadow host engram_lookback updates without D2H sync and persists through SaveState/LoadState.
    snap_pool = torch.zeros((2, ws.snapshot_layout.total_bytes), dtype=torch.uint8, device=dev)
    ws.bind_swa_state_pool(snap_pool)
    ws.update_engram_lookback(0, [10, 11])
    ws.update_engram_lookback(0, [12, 13])
    ws.save_slot_state(slot=0, state_slot=0, position=143)
    ws.reset_slot(0)
    ws.load_slot_state(slot=1, state_slot=0, position=143)
    assert ws.engram_lookback[1].cpu().tolist() == [11, 12, 13]


def test_spec_verify_custom_sampling_subset_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.keel.models.deepseek_v41.spec_verify as sv_mod
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=64, device=torch.device("cpu"))
    ws.bind_mla_latent_pool(
        [
            torch.zeros((4, 32 * 288), dtype=torch.uint8),
            torch.zeros((4, 64 * 288), dtype=torch.uint8),
        ]
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    draft = _FakeDraftModel(cfg, ws)

    # 3 requests: req 0 (5 rows, standard), req 1 (3 rows, banned token 21), req 2 (5 rows, standard).
    target_preds = [
        11, 12, 13, 14, 15,  # req 0 accepts all 4 + bonus 15
        21, 22, 23,          # req 1 predicts 21 at step 0, but 21 is banned -> rejects!
        31, 32, 40, 1, 1,    # req 2 accepts 2 + correction 40
    ]
    model = _FakeTargetModelForVerify(cfg, ws, draft, target_preds)
    verifier = SpecVerifyExecutor(cfg, ws, model, builder, rank=0, tp_size=1)

    gathered_row_counts: list[int] = []
    orig_gather = sv_mod.gather_full_logits

    def _spy_gather(sharded_logits: torch.Tensor, vocab_size: int, tp_size: int) -> torch.Tensor:
        gathered_row_counts.append(int(sharded_logits.shape[0]))
        return orig_gather(sharded_logits, vocab_size, tp_size)

    monkeypatch.setattr(sv_mod, "gather_full_logits", _spy_gather)

    st0 = SlotState(slot=0, sampling=SamplingParams(temperature=0.0), max_new_tokens=32)
    st1 = SlotState(
        slot=1,
        sampling=SamplingParams(temperature=0.0),
        max_new_tokens=32,
        banned_tokens=(21,),
    )
    st2 = SlotState(slot=2, sampling=SamplingParams(temperature=0.0), max_new_tokens=32)

    out = verifier.execute(
        member_slots=[0, 1, 2],
        member_positions=[10, 20, 30],
        member_tokens=[
            [10, 11, 12, 13, 14],
            [20, 21, 22],
            [30, 31, 32, 33, 34],
        ],
        temperatures=[0.0, 0.0, 0.0],
        page_tables={
            (0, KIND_MLA_LATENT): [0, 1],
            (0, KIND_INDEX_K): [0, 1],
            (1, KIND_MLA_LATENT): [0, 1],
            (1, KIND_INDEX_K): [0, 1],
            (2, KIND_MLA_LATENT): [2, 3],
            (2, KIND_INDEX_K): [2, 3],
        },
        slot_states=[st0, st1, st2],
    )

    # Only custom request 1's 3 rows were gathered — NOT the full 13-row batch!
    assert gathered_row_counts == [3]
    assert out.accepted_counts[0] == 4 and out.next_tokens[0] == 15
    assert out.accepted_counts[1] == 0 and out.next_tokens[1] != 21
    assert out.accepted_counts[2] == 2 and out.next_tokens[2] == 40


def test_full_prefill_draft_seed_slices_tail_rows() -> None:
    from tests.keel.helpers.contracts import slot_ops
    from vllm.keel.ipc.protocol import MEMBER_FLAG_SAMPLE, ExecMode
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBatch,
        StepMember,
    )
    from vllm.keel.runtime.extensions import SamplingParams

    cfg = _mini_cfg(vocab_size=64, hidden_size=32)
    engine = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=2,
        max_batch_tokens=512,
        page_tokens=64,
        dry_run=True,
        device="cpu",
        prefill_late_prune_tail=None,
    )
    engine.load_weights()
    assert engine.workspace is not None
    engine.workspace.bind_mla_latent_pool(
        [
            torch.zeros((8, 32 * 288), dtype=torch.uint8),
            torch.zeros((8, 64 * 288), dtype=torch.uint8),
        ]
    )
    engine.workspace.bind_index_k_pool(
        [
            torch.zeros((8, 32 * 68), dtype=torch.uint8),
            torch.zeros((8, 64 * 68), dtype=torch.uint8),
        ]
    )
    engine._attached_pools[1] = object()  # type: ignore[assignment]
    engine._attached_pools[2] = object()  # type: ignore[assignment]
    engine._pool_by_kind[KIND_MLA_LATENT] = 1
    engine._pool_by_kind[KIND_INDEX_K] = 2

    draft = _FakeDraftModel(cfg, engine.workspace)

    class _FakePrefillModel(torch.nn.Module):
        def __init__(self, draft_mod: _FakeDraftModel) -> None:
            super().__init__()
            self.draft = draft_mod

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            engram_ref: Any = None,
            engram_staging: Any = None,
            engram_row_indices: Any = None,
            static_engram_inputs: Any = None,
            member_media_spans: Any = None,
            capture_dspark_aux: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            _ = (
                step_meta,
                engram_ref,
                engram_staging,
                engram_row_indices,
                static_engram_inputs,
                member_media_spans,
            )
            n = int(input_ids.shape[0])
            normed = positions.to(torch.bfloat16).unsqueeze(-1).expand(n, cfg.hidden_size).contiguous()
            aux = (
                torch.cat([normed, normed, normed], dim=-1)
                if capture_dspark_aux
                else None
            )
            return normed, aux

        def compute_sharded_logits(self, normed: torch.Tensor) -> torch.Tensor:
            logits = torch.full((normed.shape[0], cfg.vocab_size), -10.0, dtype=torch.float32)
            logits[:, 5] = 10.0
            return logits

    model = _FakePrefillModel(draft)
    engine.model = model
    engine.dry_run = False
    engine.prepare()

    slot_ops(engine,0,SamplingParams(),list(range(6)),16)

    # Full-Prefill 300 tokens (prefill_late_prune_tail=None): DraftSeed must slice to last 128 rows!
    res = engine.execute_step(
        StepBatch(
            mode=ExecMode.PREFILL,
            members=[StepMember(0, InputSource.TOKENS, 0, 0, MEMBER_FLAG_SAMPLE, 0, 300)],
            tokens=[i % 64 for i in range(300)],
        )
    )
    assert res[0].committed_pos == 300
    assert len(draft.seeded_calls) == 1
    assert draft.seeded_calls[0][0] == 128
    assert draft.seeded_calls[0][1][0] == 172
    assert draft.seeded_calls[0][1][-1] == 299
    assert int(engine.workspace.swa_draft_valid_begin[0].item()) == 172
    assert int(engine.workspace.swa_draft_valid_end[0].item()) == 300


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_cuda_graph_50_iter_bit_exact_decode_mtp_verify() -> None:
    from tests.keel.helpers.contracts import slot_ops
    from vllm.keel.ipc.protocol import MEMBER_FLAG_SAMPLE, ExecMode
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.kernel_types import (
        InputSource,
        StepBatch,
        StepMember,
    )
    from vllm.keel.runtime.extensions import SamplingParams

    dev = torch.device("cuda:0")
    # Use full DeepSeek V4.1 vocab_size=129280 and markov_rank=256 so native CUDA
    # sample_decode_step / markov_draft_step / verify_accept_step kernels execute directly!
    cfg = DeepSeekV41Config.from_dict(
        {
            "vocab_size": ops.VOCAB_SIZE,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "n_mtp_layers": 2,
            "num_attention_heads": 8,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 2048,
            "compress_ratios": [0, 2, 1, 1],
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "dspark_target_layer_ids": [2, 3, 4],
            "dspark_markov_rank": ops.MARKOV_RANK,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=64,
        max_spec_tokens=4,
    )

    class _CudaGraphTestDraft(torch.nn.Module):
        def __init__(
            self,
            ws: DeepSeekV41Workspace,
            embed_w: torch.Tensor,
            lm_w: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            rope: torch.Tensor,
        ) -> None:
            super().__init__()
            self.ws = ws
            self.embed_w = embed_w
            self.lm_w = lm_w
            self.w1 = w1
            self.w2 = w2
            self.rope = rope

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
        ) -> torch.Tensor:
            h = torch.nn.functional.embedding(input_ids.to(torch.long), self.embed_w)
            pos_bias = ((positions % 37).to(torch.bfloat16) * 0.01).unsqueeze(-1)
            h = h + pos_bias
            kv = torch.zeros((h.shape[0], 512), dtype=torch.bfloat16, device=h.device)
            kv[:, : h.shape[1]] = h
            swa_meta = step_meta.swa_metadata
            ops.swa_rope_quant_insert(
                kv=kv,
                q=None,
                positions=positions,
                cos_sin_cache=self.rope,
                swa_rings=self.ws.swa_rings[cfg.num_hidden_layers],
                req_slot_ids=swa_meta.req_slot_ids,
                row_requests=swa_meta.row_requests,
                ring_cap=swa_meta.swa_ring_cap,
                ring_stride_bytes=swa_meta.swa_ring_stride_bytes,
            )
            return h

        def compute_sharded_base_logits(self, head_hidden: torch.Tensor) -> torch.Tensor:
            return torch.mm(head_hidden.contiguous(), self.lm_w.t(), out_dtype=torch.float32)

        def markov_w1_weight(self) -> torch.Tensor:
            return self.w1

        def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
            _ = (rank, tp_size)
            return self.w2

        def combine_target_aux(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
            return aux_hidden_states[:, : cfg.hidden_size].contiguous()

        def seed_context_kv_planar(
            self,
            main_x: torch.Tensor,
            positions: torch.Tensor,
            req_slot_ids: torch.Tensor,
            row_requests: torch.Tensor,
            *,
            req_min_write_pos: torch.Tensor | None = None,
        ) -> None:
            kv = torch.zeros((main_x.shape[0], 512), dtype=torch.bfloat16, device=main_x.device)
            kv[:, : main_x.shape[1]] = main_x
            for i in range(cfg.num_draft_layers):
                ops.swa_rope_quant_insert(
                    kv=kv,
                    q=None,
                    positions=positions,
                    cos_sin_cache=self.rope,
                    swa_rings=self.ws.swa_rings[cfg.num_hidden_layers + i],
                    req_slot_ids=req_slot_ids,
                    row_requests=row_requests,
                    ring_cap=self.ws.swa_ring_cap,
                    ring_stride_bytes=self.ws.swa_ring_stride_bytes,
                    req_min_write_pos=req_min_write_pos,
                )

    class _CudaGraphTestModel(torch.nn.Module):
        def __init__(self, ws: DeepSeekV41Workspace, weights: dict[str, torch.Tensor]) -> None:
            super().__init__()
            self.ws = ws
            self.embed_w = weights["embed_w"]
            self.proj_w = weights["proj_w"]
            self.lm_w = weights["lm_w"]
            self.c2_norm = weights["c2_norm"]
            self.rope = weights["rope"]
            self.draft = _CudaGraphTestDraft(
                ws, self.embed_w, self.lm_w, weights["w1"], weights["w2"], self.rope
            )

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            engram_ref: Any = None,
            engram_staging: Any = None,
            engram_row_indices: Any = None,
            static_engram_inputs: Any = None,
            member_media_spans: Any = None,
            capture_dspark_aux: bool = False,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            _ = (
                engram_ref,
                engram_staging,
                engram_row_indices,
                static_engram_inputs,
                member_media_spans,
            )
            h = torch.nn.functional.embedding(input_ids.to(torch.long), self.embed_w)
            pos_scale = (1.0 + (positions % 29).to(torch.bfloat16) * 0.02).unsqueeze(-1)
            normed = torch.mm(h * pos_scale, self.proj_w)
            swa_meta = step_meta.swa_metadata

            kv = torch.zeros((normed.shape[0], 512), dtype=torch.bfloat16, device=normed.device)
            kv[:, : normed.shape[1]] = normed
            ops.swa_rope_quant_insert(
                kv=kv,
                q=None,
                positions=positions,
                cos_sin_cache=self.rope,
                swa_rings=self.ws.swa_rings[0],
                req_slot_ids=swa_meta.req_slot_ids,
                row_requests=swa_meta.row_requests,
                ring_cap=swa_meta.swa_ring_cap,
                ring_stride_bytes=swa_meta.swa_ring_stride_bytes,
            )

            # Real C2 compress_norm_b1_insert + commit_c2_pending (Decode) / c2_ckpt (Verify).
            kv_score = torch.zeros((normed.shape[0], 1024), dtype=torch.bfloat16, device=normed.device)
            kv_score[:, : normed.shape[1]] = normed
            kv_score[:, 512 : 512 + normed.shape[1]] = normed * 0.5
            latent_out = torch.empty((normed.shape[0], 512), dtype=torch.bfloat16, device=normed.device)
            lid = 1
            is_verify = step_meta.mode == "verify"
            ops.compress_norm_b1_insert(
                compress_ratio=2,
                kv_score=kv_score,
                norm_weight=self.c2_norm,
                rms_eps=1e-6,
                positions=positions,
                cos_sin_cache=self.rope,
                query_spans=swa_meta.query_spans,
                row_requests=swa_meta.row_requests,
                req_slot_ids=swa_meta.req_slot_ids,
                page_table=swa_meta.page_table,
                tokens_per_page=swa_meta.tokens_per_page,
                latent_cache=self.ws.mla_latent_caches[lid],
                latent_page_stride_bytes=int(self.ws.mla_latent_caches[lid].stride(0)),
                c2_pending_in_latent=self.ws.c2_pending_latent[lid],
                c2_pending_in_gate=self.ws.c2_pending_gate[lid],
                c2_pending_in_pos=self.ws.c2_pending_pos[lid],
                c2_pending_out_latent=None if is_verify else self.ws.c2_pending_scratch_latent[lid],
                c2_pending_out_gate=None if is_verify else self.ws.c2_pending_scratch_gate[lid],
                c2_pending_out_pos=None if is_verify else self.ws.c2_pending_scratch_pos[lid],
                c2_ckpt_latent=self.ws.c2_ckpt_latent[lid] if is_verify else None,
                c2_ckpt_gate=self.ws.c2_ckpt_gate[lid] if is_verify else None,
                c2_ckpt_pos=self.ws.c2_ckpt_pos[lid] if is_verify else None,
                latent_out_bf16=latent_out,
            )
            if not is_verify:
                ops.commit_c2_pending(
                    swa_meta.req_slot_ids,
                    self.ws.c2_pending_scratch_latent[lid],
                    self.ws.c2_pending_scratch_gate[lid],
                    self.ws.c2_pending_scratch_pos[lid],
                    self.ws.c2_pending_latent[lid],
                    self.ws.c2_pending_gate[lid],
                    self.ws.c2_pending_pos[lid],
                )

            aux = (
                torch.cat([normed, normed, normed], dim=-1)
                if capture_dspark_aux
                else None
            )
            return normed, aux

        def compute_sharded_logits(self, normed: torch.Tensor) -> torch.Tensor:
            return torch.mm(normed.contiguous(), self.lm_w.t(), out_dtype=torch.float32)

    torch.manual_seed(2026)
    shared_weights = {
        "embed_w": torch.randn((ops.VOCAB_SIZE, 64), dtype=torch.bfloat16, device=dev) * 0.2,
        "proj_w": torch.randn((64, 64), dtype=torch.bfloat16, device=dev) * 0.2,
        "lm_w": torch.randn((ops.VOCAB_SIZE, 64), dtype=torch.bfloat16, device=dev) * 0.2,
        "w1": torch.randn((ops.VOCAB_SIZE, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev) * 0.1,
        "w2": torch.randn((ops.VOCAB_SIZE, ops.MARKOV_RANK), dtype=torch.bfloat16, device=dev) * 0.1,
        "c2_norm": torch.ones((512,), dtype=torch.bfloat16, device=dev),
        "rope": _make_rope_cache(2048).to(dev),
    }

    def _make_engine(enable_cg: bool) -> DeepSeekV41KeelEngine:
        eng = DeepSeekV41KeelEngine(
            config=cfg,
            max_seqs=4,
            max_batch_tokens=256,
            page_tokens=64,
            dry_run=True,
            device=dev,
            enable_cuda_graph=enable_cg,
        )
        eng.load_weights()
        assert eng.workspace is not None
        eng.workspace.bind_mla_latent_pool(
            [
                torch.zeros((32, 32 * 288), dtype=torch.uint8, device=dev),
                torch.zeros((32, 64 * 288), dtype=torch.uint8, device=dev),
            ]
        )
        eng.workspace.bind_index_k_pool(
            [
                torch.zeros((32, 32 * 68), dtype=torch.uint8, device=dev),
                torch.zeros((32, 64 * 68), dtype=torch.uint8, device=dev),
            ]
        )
        class _DummyPool:
            def __init__(self, kind: int) -> None:
                self.kind = kind

            def close(self) -> None:
                pass

        eng._attached_pools[1] = _DummyPool(KIND_MLA_LATENT)  # type: ignore[assignment]
        eng._attached_pools[2] = _DummyPool(KIND_INDEX_K)  # type: ignore[assignment]
        eng._pool_by_kind[KIND_MLA_LATENT] = 1
        eng._pool_by_kind[KIND_INDEX_K] = 2
        eng.model = _CudaGraphTestModel(eng.workspace, shared_weights)
        eng.dry_run = False
        eng._init_spec_executors()
        eng.prepare()

        for s in range(4):
            slot_ops(eng,s,SamplingParams(),list(range(s*8,s*8+8)),512)
        return eng

    eng_eager = _make_engine(False)
    eng_graph = _make_engine(True)
    try:
        # 50-iter bit-exact DECODE replay with variable batch sizes (3, 4, 3 -> bucket 4; 2 -> bucket 2).
        pos_map = {s: 0 for s in range(4)}
        tok_map = {s: 100 + s * 7 for s in range(4)}
        for step_idx in range(50):
            active_slots = [0, 1, 2] if (step_idx % 3 == 0) else ([0, 1, 2, 3] if (step_idx % 3 == 1) else [0, 2])
            members = [
                StepMember(
                    slot=s,
                    input_source=InputSource.TOKENS,
                    spec_width=0,
                    position=pos_map[s],
                    flags=MEMBER_FLAG_SAMPLE,
                    tokens_offset=i,
                    tokens_len=1,
                )
                for i, s in enumerate(active_slots)
            ]
            toks_in = [tok_map[s] for s in active_slots]
            batch = StepBatch(mode=ExecMode.DECODE, members=members, tokens=toks_in)
            r_e = eng_eager.execute_step(batch)
            r_g = eng_graph.execute_step(batch)
            assert [(r.slot, r.committed_pos, r.tokens) for r in r_g] == [
                (r.slot, r.committed_pos, r.tokens) for r in r_e
            ], f"Decode mismatch at step {step_idx}"
            for r in r_e:
                pos_map[r.slot] = r.committed_pos
                tok_map[r.slot] = r.tokens[0]

        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.DECODE, 4)
        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.DECODE, 2)
        assert eng_eager.workspace is not None and eng_graph.workspace is not None
        assert torch.equal(eng_graph.workspace.swa_early_valid_begin, eng_eager.workspace.swa_early_valid_begin)
        assert torch.equal(eng_graph.workspace.swa_early_valid_end, eng_eager.workspace.swa_early_valid_end)
        assert torch.equal(eng_graph.workspace.c2_pending_pos[1], eng_eager.workspace.c2_pending_pos[1])
        assert torch.equal(eng_graph.workspace.swa_rings[0], eng_eager.workspace.swa_rings[0])

        # 50-iter bit-exact SPEC_DRAFT (MTP) + SPEC_VERIFY replay with padded batch size B=3 -> bucket 4!
        for rnd in range(50):
            active_slots = [0, 1, 2] if (rnd % 2 == 0) else [0, 1, 2, 3]
            draft_batch = StepBatch(
                mode=ExecMode.SPEC_DRAFT,
                members=[
                    StepMember(
                        slot=s,
                        input_source=InputSource.USE_LAST_SAMPLED,
                        spec_width=4,
                        position=pos_map[s],
                        flags=0,
                        tokens_offset=0,
                        tokens_len=0,
                    )
                    for s in active_slots
                ],
            )
            eng_eager.execute_step(draft_batch)
            eng_graph.execute_step(draft_batch)
            for s in active_slots:
                st_e = eng_eager.slots.get(s)
                st_g = eng_graph.slots.get(s)
                assert st_e is not None and st_g is not None
                assert st_g.draft_tokens == st_e.draft_tokens, f"MTP draft mismatch at round {rnd} slot {s}"

            ver_batch = StepBatch(
                mode=ExecMode.SPEC_VERIFY,
                members=[
                    StepMember(
                        slot=s,
                        input_source=InputSource.USE_DRAFT_BUFFER,
                        spec_width=4,
                        position=pos_map[s],
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=0,
                    )
                    for s in active_slots
                ],
            )
            vr_e = eng_eager.execute_step(ver_batch)
            vr_g = eng_graph.execute_step(ver_batch)
            assert [(r.slot, r.committed_pos, r.accepted_drafts, r.tokens) for r in vr_g] == [
                (r.slot, r.committed_pos, r.accepted_drafts, r.tokens) for r in vr_e
            ], f"Verify mismatch at round {rnd}"
            for r in vr_e:
                pos_map[r.slot] = r.committed_pos

        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.SPEC_DRAFT, 4)
        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.SPEC_VERIFY, 4)
        assert torch.equal(eng_graph.workspace.swa_early_valid_end, eng_eager.workspace.swa_early_valid_end)
        assert torch.equal(eng_graph.workspace.swa_draft_valid_end, eng_eager.workspace.swa_draft_valid_end)
        assert torch.equal(eng_graph.workspace.c2_pending_pos[1], eng_eager.workspace.c2_pending_pos[1])
        assert torch.equal(eng_graph.workspace.rng_counter, eng_eager.workspace.rng_counter)

        # Also verify stochastic (temperature > 0) MTP + VERIFY CUDA Graph capture/replay
        # with q_stats, q_logits, rng_seed, rng_counter, and padded batch B=3 -> bucket 4.
        for eng in (eng_eager, eng_graph):
            for s in range(4):
                st = eng.slots.get(s)
                assert st is not None
                st.sampling = SamplingParams(temperature=0.8, seed=100 + s)
                st.rng_stream = 100 + s
        for rnd in range(15):
            active_slots = [0, 1, 2] if (rnd % 2 == 0) else [0, 1, 2, 3]
            draft_batch = StepBatch(
                mode=ExecMode.SPEC_DRAFT,
                members=[
                    StepMember(
                        slot=s,
                        input_source=InputSource.USE_LAST_SAMPLED,
                        spec_width=4,
                        position=pos_map[s],
                        flags=0,
                        tokens_offset=0,
                        tokens_len=0,
                    )
                    for s in active_slots
                ],
            )
            eng_eager.execute_step(draft_batch)
            eng_graph.execute_step(draft_batch)
            for s in active_slots:
                st_e = eng_eager.slots.get(s)
                st_g = eng_graph.slots.get(s)
                assert st_e is not None and st_g is not None
                assert st_g.draft_tokens == st_e.draft_tokens, f"Stochastic MTP mismatch at round {rnd} slot {s}"

            ver_batch = StepBatch(
                mode=ExecMode.SPEC_VERIFY,
                members=[
                    StepMember(
                        slot=s,
                        input_source=InputSource.USE_DRAFT_BUFFER,
                        spec_width=4,
                        position=pos_map[s],
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=0,
                    )
                    for s in active_slots
                ],
            )
            vr_e = eng_eager.execute_step(ver_batch)
            vr_g = eng_graph.execute_step(ver_batch)
            assert [(r.slot, r.committed_pos, r.accepted_drafts, r.tokens) for r in vr_g] == [
                (r.slot, r.committed_pos, r.accepted_drafts, r.tokens) for r in vr_e
            ], f"Stochastic Verify mismatch at round {rnd}"
            for r in vr_e:
                pos_map[r.slot] = r.committed_pos

        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.SPEC_DRAFT, 4, variant=(True, 4, False, 2048))
        assert eng_graph.cuda_graph_runner.has_graph(ExecMode.SPEC_VERIFY, 4, variant=(0, True, True, False, False, 2048))
        # The largest bucket also needs a sentinel row in long-context graphs.
        assert eng_graph.cuda_graph_runner.has_graph(
            ExecMode.DECODE, 4, variant=(1, False)
        )
        assert eng_graph.cuda_graph_runner.has_graph(
            ExecMode.SPEC_VERIFY, 4, variant=(1, True, True, False, False, 2048)
        )
        assert torch.equal(eng_graph.workspace.rng_counter, eng_eager.workspace.rng_counter)
        assert torch.equal(eng_graph.workspace.swa_early_valid_end, eng_eager.workspace.swa_early_valid_end)
    finally:
        eng_eager.shutdown()
        eng_graph.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("stochastic", [False, True])
def test_markov_dspark2_active_steps_and_packed_logits(stochastic: bool) -> None:
    """Verify active_steps=2 (DSpark-2) packed base_logits parity and mixed dspark4/dspark2 replay."""
    if not ops.has_native_ops():
        pytest.skip("Native spec kernels not built")

    device = torch.device("cuda:0")
    tp = 4
    w_shard = ops.VOCAB_SIZE // tp
    batch = 8
    gen = torch.Generator(device=device).manual_seed(20261211 + int(stochastic))

    w1 = torch.randn((ops.VOCAB_SIZE, ops.MARKOV_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    w2 = torch.randn((w_shard, ops.MARKOV_RANK), dtype=torch.bfloat16, device=device, generator=gen) * 0.05
    base_full = torch.randn((batch, ops.DRAFT_BLOCK_SIZE, w_shard), dtype=torch.float32, device=device, generator=gen)
    base_packed2 = base_full[:, :2, :].contiguous().view(batch * 2, w_shard)
    base_packed4 = base_full[:, :4, :].contiguous().view(batch * 4, w_shard)
    anchors = torch.randint(0, w_shard, (batch,), dtype=torch.int32, device=device, generator=gen)
    dev_reqs = torch.tensor([batch], dtype=torch.int32, device=device)

    temps = torch.full((batch,), 0.7 if stochastic else 0.0, dtype=torch.float32, device=device)
    dtemps = torch.full((batch,), 0.7 if stochastic else 0.0, dtype=torch.float32, device=device)
    seeds = torch.arange(100, 100 + batch, dtype=torch.int64, device=device)
    ctrs = torch.full((batch,), 7, dtype=torch.int64, device=device)
    anchor_pos = torch.arange(32, 32 + batch, dtype=torch.int32, device=device)
    q_ws = torch.empty(ops.markov_q_workspace_bytes(batch), dtype=torch.uint8, device=device) if stochastic else None

    plan = ops.markov_prepare(tp=tp, temperature=stochastic)

    def _run(base_t: torch.Tensor, active_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        draft_out = torch.full((batch, ops.DRAFT_BLOCK_SIZE), -1, dtype=torch.int32, device=device)
        q_stats = torch.zeros((batch, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=device)
        q_logits = (
            torch.zeros((batch * ops.DRAFT_BLOCK_SIZE, w_shard), dtype=torch.float32, device=device)
            if stochastic
            else None
        )
        ops.markov_draft_step(
            plan_handle=plan,
            hx_handle=-1,
            base_logits=base_t,
            w1=w1,
            w2=w2,
            anchors=anchors,
            device_req_count=dev_reqs,
            temperatures=temps if stochastic else None,
            draft_temperatures=dtemps if stochastic else None,
            rng_seed=seeds if stochastic else None,
            rng_counter=ctrs if stochastic else None,
            anchor_positions=anchor_pos if stochastic else None,
            skip_last_proposal=False,
            draft_tokens_out=draft_out,
            q_stats_out=q_stats,
            q_logits_out=q_logits,
            q_workspace=q_ws,
            active_steps=active_steps,
        )
        return draft_out, q_stats, q_logits

    ref_tok, ref_qs, ref_ql = _run(base_full.view(batch * ops.DRAFT_BLOCK_SIZE, w_shard), active_steps=5)
    d2_tok, d2_qs, d2_ql = _run(base_packed2, active_steps=2)
    d4_tok, d4_qs, d4_ql = _run(base_packed4, active_steps=4)

    # First 2 steps of DSpark-2 and first 4 steps of DSpark-4 must match full 5-step bit-for-bit.
    assert torch.equal(d2_tok[:, :2], ref_tok[:, :2])
    assert torch.equal(d2_tok[:, 2:], anchors.unsqueeze(1).expand(-1, 3))
    assert torch.equal(d4_tok[:, :4], ref_tok[:, :4])
    if stochastic:
        assert torch.equal(d2_qs[:, :2], ref_qs[:, :2])
        assert torch.equal(d4_qs[:, :4], ref_qs[:, :4])
        assert ref_ql is not None and d2_ql is not None and d4_ql is not None
        ref_ql_3d = ref_ql.view(batch, ops.DRAFT_BLOCK_SIZE, w_shard)
        d2_ql_3d = d2_ql.view(batch, ops.DRAFT_BLOCK_SIZE, w_shard)
        d4_ql_3d = d4_ql.view(batch, ops.DRAFT_BLOCK_SIZE, w_shard)
        assert torch.equal(d2_ql_3d[:, :2], ref_ql_3d[:, :2])
        assert torch.equal(d4_ql_3d[:, :4], ref_ql_3d[:, :4])

    # Alternating dspark4 (active_steps=4) and dspark2 (active_steps=2) in CUDA Graphs must keep
    # HX epoch counters in lockstep across 20 replays.
    tok2_g = torch.zeros((batch, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=device)
    qs2_g = torch.zeros((batch, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=device)
    tok4_g = torch.zeros((batch, ops.DRAFT_BLOCK_SIZE), dtype=torch.int32, device=device)
    qs4_g = torch.zeros((batch, ops.DRAFT_BLOCK_SIZE, 3), dtype=torch.float32, device=device)
    g2, g4 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g2):
        ops.markov_draft_step(
            plan_handle=plan, hx_handle=-1, base_logits=base_packed2, w1=w1, w2=w2,
            anchors=anchors, device_req_count=dev_reqs,
            temperatures=temps if stochastic else None, draft_temperatures=dtemps if stochastic else None,
            rng_seed=seeds if stochastic else None, rng_counter=ctrs if stochastic else None,
            anchor_positions=anchor_pos if stochastic else None, skip_last_proposal=False,
            draft_tokens_out=tok2_g, q_stats_out=qs2_g, q_logits_out=None,
            q_workspace=q_ws, active_steps=2,
        )
    with torch.cuda.graph(g4):
        ops.markov_draft_step(
            plan_handle=plan, hx_handle=-1, base_logits=base_packed4, w1=w1, w2=w2,
            anchors=anchors, device_req_count=dev_reqs,
            temperatures=temps if stochastic else None, draft_temperatures=dtemps if stochastic else None,
            rng_seed=seeds if stochastic else None, rng_counter=ctrs if stochastic else None,
            anchor_positions=anchor_pos if stochastic else None, skip_last_proposal=False,
            draft_tokens_out=tok4_g, q_stats_out=qs4_g, q_logits_out=None,
            q_workspace=q_ws, active_steps=4,
        )
    for _ in range(20):
        g2.replay()
        g4.replay()
    torch.cuda.synchronize()
    assert torch.equal(tok2_g[:, :2], ref_tok[:, :2])
    assert torch.equal(tok4_g[:, :4], ref_tok[:, :4])
    if stochastic:
        assert torch.equal(qs2_g[:, :2], ref_qs[:, :2])
        assert torch.equal(qs4_g[:, :4], ref_qs[:, :4])


@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("sharded", [True, False])
def test_markov_projected_q_and_empty_intersection(stochastic, sharded):
    logits = torch.tensor(
        [[[8.0, 1.0, 2.0, 9.0], [3.0, 2.0, 1.0, 0.0], [0.0, 4.0, 5.0, 1.0]]]
    )
    out = torch.full((1, 5), -1, dtype=torch.int32)
    q = torch.full((2, 5, 4), 42.0)
    stats = torch.zeros(1, 5, 3)
    sample = ops.markov_sample if stochastic else ops.markov_greedy
    sample(
        tp=1,
        hx_handle=-1,
        base_logits=logits,
        w1=torch.zeros(4, 2),
        w2=torch.zeros(4, 2),
        anchors=torch.tensor([3]),
        active_steps=3,
        temperatures=torch.tensor([0.5 if stochastic else 0.0]),
        draft_tokens_out=out,
        q_stats_out=stats,
        q_logits_out=q,
        q_logits_slot_ids=torch.tensor([1]),
        step0_grammar_bitmask=torch.tensor([[[6], [8], [0]]], dtype=torch.int32),
        step0_grammar_active=torch.tensor([[1, 1, 0]], dtype=torch.uint8),
        step0_bitmask_is_sharded=sharded,
        grammar_bitmask_steps=3,
        dynamic_banned_tokens=torch.tensor([[3, -1, -1, -1]]),
    )
    first = int(out[0, 0])
    assert first in (1, 2) and out[0, 1] == first
    if not stochastic:
        assert first == 2 and out[0, 2] == 2
        assert q.eq(42).all() and stats.eq(0).all()
        return
    assert q[0].eq(42).all()
    assert q[1, 0].tolist() == [-torch.inf, 1.0, 2.0, -torch.inf]
    assert q[1, 1, first] == 0 and q[1, 1].isneginf().sum() == 3
    assert q[1, 2].tolist() == [0.0, 4.0, 5.0, -torch.inf]
    scaled = q[1, :3] * 2
    peak = scaled.amax(1)
    torch.testing.assert_close(stats[0, :3, 0], peak)
    torch.testing.assert_close(stats[0, :3, 1], (scaled - peak[:, None]).exp().sum(1))
    torch.testing.assert_close(stats[0, :3, 2], scaled[torch.arange(3), out[0, :3]])


def test_mtp_ragged_anchor_projection_and_mask_retirement():
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    manager = NameManager()
    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=32, device=torch.device("cpu")
    )
    model = _FakeDraftModel(cfg, ws)
    model.base_peak_tokens = [[11, 12], [11, 12]]
    executor = MtpDraftExecutor(cfg, ws, model, DeepSeekV41StepMetadataBuilder(cfg, ws))
    ring = VerifyMaskRing(2, 128, pin_memory=False)
    executor.so_mask_ring = ring
    session = manager.create_session(names("ac", "bc"))
    states = [
        SlotState(0, SamplingParams(), 8),
        SlotState(1, SamplingParams(), 8, grammar_matcher=session),
    ]
    args = dict(
        member_slots=[0, 1],
        member_positions=[1, 1],
        anchor_tokens=[7, 7],
        spec_widths=[2, 1],
        temperatures=[0.0, 1.0],
    )
    try:
        for seq in (1, 2):
            out = executor.execute(**args, slot_states=states)
            token = out.draft_tokens_per_req[1][0]
            assert token in (97, 98)
            assert out.draft_tokens_per_req[0] == [11, 12]
            q = executor.get_slot_q_logits(1)
            assert q[0].isfinite().nonzero().flatten().tolist() == [97, 98]
            slot = ring.slot_for(seq)
            slot.worker.result(timeout=5)
            assert slot.draft_ready_seq.item() == seq
            assert slot.pinned_draft_in[1, 0] == token
            assert slot.forced_tokens_pin[4] == 99
        assert session.accept_token(token)
        assert not ring.stage(states, [[7, 11, 12], [7, token]])
        session.rollback(1)
        assert not ring.stage(states, [[7, 11, 12], [7, token]])
        restored = executor.execute(**args, slot_states=states)
        assert restored.draft_tokens_per_req[1][0] in (97, 98)
        assert executor.get_slot_q_logits(1)[0].isfinite().sum() == 2
        plain = executor.execute(**args)
        assert plain.draft_tokens_per_req[1] == [11]
        assert not ring.stage(states, [[7, 11, 12], [7, 11]])
    finally:
        ring.close()
        manager.close()


def test_publish_draft_ring_preserves_padding_and_other_slot():
    ring = torch.full((2, 3, 5), -1, dtype=torch.int32)
    ready = torch.zeros((2, 8), dtype=torch.int64)
    slot = torch.zeros(1, dtype=torch.int32)
    for seq in (1, 2, 3):
        data = torch.full((2, 5), seq, dtype=torch.int32)
        slot.fill_(seq)
        ops.publish_draft_ready_ring(
            data, torch.tensor([1]), ring, 3, ready, 8, slot, 2, torch.tensor([seq])
        )
        assert ready[seq % 2, 0] == seq
        assert ring[seq % 2, 0].eq(seq).all()
        assert ring[:, 1:].eq(-1).all() and ready[:, 1:].eq(0).all()
    assert ready[:, 0].tolist() == [2, 3]
    assert ring[:, 0, 0].tolist() == [2, 3]


def test_stage_and_indirect_filtered_sample_verify():
    masks = torch.tensor([[1], [2], [4]], dtype=torch.int32)
    dst = torch.full_like(masks, -1)
    active = torch.zeros(3, dtype=torch.uint8)
    forced = torch.full((3,), 33, dtype=torch.int32)
    flag = torch.zeros(1, dtype=torch.int32)
    ops.stage_grammar_bitmask_to_device(
        -1,
        1,
        masks,
        None,
        torch.tensor([0, -1, -1]),
        dst,
        active,
        forced,
        row_index_map=torch.tensor([2, -1, 0]),
        bitmask_ready_seq=torch.tensor([7]),
        bitmask_expected_seq_dev=torch.tensor([7]),
        any_grammar_active_dst=flag,
    )
    assert dst[:, 0].tolist() == [4, -1, 1]
    assert active.tolist() == [1, 0, 1] and forced.tolist() == [-1, -1, 0]
    assert flag.item() == 1
    ops.wait_grammar_bitmask_ready(
        -1, 1, torch.tensor([0]), 8, any_grammar_active_dev=torch.tensor([0])
    )
    controls = dict(
        hx_handle=-1,
        tp=1,
        grammar_bitmask=dst,
        grammar_active=active,
        forced_tokens=forced,
        any_grammar_active_dev=flag,
        grammar_row_map=torch.tensor([2, 0, -1]),
    )
    logits = torch.tensor([[1.0, 8.0, 2.0]]).repeat(3, 1)
    tokens = torch.empty(3, dtype=torch.int32)
    ops.sample_rows_filtered(logits=logits, tokens_out=tokens, **controls)
    assert tokens.tolist() == [0, 2, 1]
    accepted = torch.zeros(1, dtype=torch.int32)
    ops.verify_accept_filtered(
        target_logits=logits,
        query_spans=torch.tensor([[0, 3, 0]]),
        draft_tokens=torch.tensor([[0, 2]]),
        accepted_counts_out=accepted,
        next_tokens_out=tokens[:1],
        **controls,
    )
    assert accepted.item() == 2 and tokens[0] == 1


def test_masked_lm_head_forced_rows_sparse_and_topk_lse():
    x = torch.ones(3, 2, dtype=torch.bfloat16)
    w = torch.arange(8, dtype=torch.bfloat16).view(4, 2)
    norm = torch.ones(2, dtype=torch.bfloat16)
    out = torch.full((3, 4), 99.0)
    controls = dict(
        forced_tokens=torch.tensor([1, 3, 2]), any_unforced_row_dev=torch.tensor([0])
    )
    assert ops.rmsnorm_lm_head(x, norm, 0.0, w, out=out, **controls) is out
    assert out.eq(99).all()
    vals, ids = ops.lm_head_local_argmax(x, w, **controls)
    assert ids.tolist() == [1, 3, 2] and vals.eq(torch.finfo(torch.float32).max).all()
    controls = dict(
        grammar_bitmask=torch.tensor([[6], [8], [1]], dtype=torch.int32),
        grammar_active=torch.tensor([1, 1, 0], dtype=torch.uint8),
        dynamic_banned_tokens=torch.tensor([[2, -1, -1, -1], [3, -1, -1, -1]]),
        row_requests=torch.tensor([0, 0, 1]),
    )
    vals, ids = ops.rmsnorm_lm_head_local_argmax(x, norm, 0.0, w, **controls)
    assert ids.tolist() == [1, 3, 2] and vals.tolist() == [5.0, 13.0, 9.0]
    for result in (
        ops.lm_head_local_topk_lse(x, w, top_k=2, **controls),
        ops.rmsnorm_lm_head_local_topk_lse(x, norm, 0.0, w, top_k=2, **controls),
    ):
        top, tokens, peak, mass = result
        assert tokens.tolist() == [[1, -1], [3, -1], [2, 1]]
        torch.testing.assert_close(peak, vals)
        torch.testing.assert_close(top[:, 0], vals)
        torch.testing.assert_close(
            mass,
            torch.tensor(
                [
                    1.0,
                    1.0,
                    1.0 + torch.exp(torch.tensor(-4.0)) + torch.exp(torch.tensor(-8.0)),
                ]
            ),
        )
    allowed = torch.tensor([3, 0, -1, 2], dtype=torch.int32)
    sparse = ops.lm_head_sparse_vocab(
        x, w, allowed, allowed_count_dev=torch.tensor([3])
    )
    assert sparse[0].tolist() == [13.0, 1.0, -torch.inf, -torch.inf]
    compact = ops.lm_head_forward(
        x,
        w,
        block_size=3,
        active_steps=2,
        forced_tokens=torch.tensor([-1, 2]),
        out=out[:2],
    )
    assert compact[0].tolist() == [1.0, 5.0, 9.0, 13.0] and compact[1].eq(99).all()


def test_empty_grammar_reports_no_support():
    tokens = torch.empty(1, dtype=torch.int32)
    probs = torch.empty(1, 3)
    ops.sample_rows_filtered(
        hx_handle=-1,
        tp=1,
        logits=torch.tensor([[1.0, 9.0, 5.0]]),
        tokens_out=tokens,
        filtered_probs_out=probs,
        temperatures=torch.ones(1),
        grammar_bitmask=torch.tensor([[2]], dtype=torch.int32),
        forced_tokens=torch.tensor([1]),
        dynamic_banned_tokens=torch.tensor([[1, -1, -1, -1]]),
    )
    assert tokens.item() == -1
    assert not probs.any()


def test_markov_single_step_projection_and_strided_publication():
    ring = torch.full((2, 3, 5), -1, dtype=torch.int32)
    ready = torch.zeros(9, dtype=torch.int64)
    drafts = torch.zeros((1, 5), dtype=torch.int32)
    ops.markov_greedy(
        tp=1,
        hx_handle=-1,
        base_logits=torch.tensor([[5.0, 3.0], [5.0, 3.0]]),
        w1=torch.zeros(2, 1),
        w2=torch.zeros(2, 1),
        anchors=torch.tensor([0]),
        active_steps=2,
        draft_tokens_out=drafts,
        step0_grammar_bitmask=torch.tensor([[2]], dtype=torch.int32),
        pinned_draft_out=ring,
        pinned_draft_ready_seq=ready,
        draft_step_seq_dev=torch.tensor([5]),
        pinned_draft_ring_slots=2,
        pinned_draft_ring_slot_idx_dev=torch.tensor([1]),
        pinned_draft_ready_seq_slot_stride=8,
    )
    assert drafts[0].tolist() == [1, 0, 0, 0, 0]
    assert torch.equal(ring[1, 0], drafts[0])
    assert ready[8] == 5 and not ready[:8].any() and ring[0].eq(-1).all()


def test_global_mask_request_mapping_and_non_owner_forced_row():
    x = torch.ones(3, 1)
    w = torch.arange(4.0).view(-1, 1)
    vals, ids = ops.lm_head_local_argmax(
        x,
        w,
        vocab_begin=32,
        grammar_bitmask=torch.tensor([[0, 2], [0, 4]], dtype=torch.int32),
        bitmask_is_sharded=False,
        bitmask_per_row=False,
        row_requests=torch.tensor([1, 0, 1]),
        forced_tokens=torch.tensor([5, -1]),
    )
    assert vals.tolist() == [2.0, -torch.inf, 2.0] and ids.tolist() == [34, -1, 34]


def test_verify_trigger_cuts_an_otherwise_accepted_draft():
    accepted = torch.full((1,), -1, dtype=torch.int32)
    correction = accepted.clone()
    fired = torch.zeros(1, dtype=torch.uint8)
    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        query_spans=torch.tensor([[0, 2, 0]]),
        draft_tokens=torch.tensor([[1]]),
        accepted_counts_out=accepted,
        next_tokens_out=correction,
        trigger_guard_tokens=torch.tensor([1]),
        trigger_fired_out=fired,
        grammar_row_map=torch.tensor([-1, -1]),
        grammar_active=torch.tensor([1]),
        forced_tokens=torch.tensor([0]),
    )
    assert accepted.item() == 0 and correction.item() == 1 and fired.item() == 1


def test_argmax_verification_ragged_ban_and_bonus():
    from vllm.keel.models.deepseek_v41.sampling import (
        NativePreprocessWorkspace,
        verify_greedy_from_argmax,
    )
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    gm = NameManager()
    try:
        states = [
            SlotState(
                i,
                SamplingParams(temperature=0.0),
                8,
                grammar_matcher=gm.create_session(names(*options)),
                banned_tokens=(98,) if i == 0 else (),
            )
            for i, options in enumerate((("acd", "bcd"), ("ef",)))
        ]
        epochs = [st.grammar_matcher.state_epoch for st in states]
        ws = NativePreprocessWorkspace(torch.device("cpu"), 128)
        controls, overflow = ws.prepare_constraints(
            states, [[0, 97, 99], [0, 100]], 0, 128, 2, 5
        )
        assert not overflow and not controls.has_guard
        vals, ids = ops.rmsnorm_lm_head_local_argmax(
            torch.ones(5, 1),
            torch.ones(1),
            0.0,
            torch.arange(128.0).view(-1, 1),
            **controls.head_args(torch.tensor([0, 0, 0, 1, 1])),
        )
        counts = torch.zeros(2, dtype=torch.int32)
        out = torch.zeros_like(counts)
        ctr = torch.tensor([1, 7])
        verify_greedy_from_argmax(
            hx_handle=-1,
            tp=1,
            local_vals=vals,
            local_ids=ids,
            query_spans=torch.tensor([[0, 3, 2], [3, 2, 6]]),
            draft_tokens=torch.tensor([[97, 99], [100, 0]]),
            accepted_counts_out=counts,
            next_tokens_out=out,
            rng_counter=ctr,
        )
        assert counts.tolist() == [2, 0] and out.tolist() == [100, 101]
        assert ctr.tolist() == [2, 8]
        assert [st.grammar_matcher.state_epoch for st in states] == epochs
    finally:
        gm.close()


def test_speculation_rejects_permuted_sampling_state_before_dispatch():
    from vllm.keel.runtime.extensions import SamplingParams
    from vllm.keel.runtime.slot_table import SlotState

    cfg = _mini_cfg()
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=16, device=torch.device("cpu")
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    args = dict(
        member_slots=[3, 1],
        member_positions=[10, 20],
        temperatures=[0.0, 0.0],
        slot_states=[SlotState(s, SamplingParams(), 8) for s in (1, 3)],
    )
    with pytest.raises(ValueError, match="slot layout"):
        MtpDraftExecutor(cfg, ws, None, builder).execute(
            **args, anchor_tokens=[10, 20], spec_widths=[1, 1]
        )
    with pytest.raises(ValueError, match="slot layout"):
        SpecVerifyExecutor(cfg, ws, None, builder).execute(
            **args, member_tokens=[[10, 11], [20, 21]]
        )


@pytest.mark.parametrize(
    "limits", [[], [(2, 8)], [(3, 9), (0, 5), (2, 13)], [(1, 4), (1, 8)]]
)
def test_swa_batch_clamps_independent_contiguous_planes(limits):
    ws = DeepSeekV41Workspace(
        _mini_cfg(), max_seqs=5, max_batch_tokens=32, device=torch.device("cpu")
    )
    views = [
        getattr(ws, f"swa_{group}_valid_{edge}")
        for group in ("early", "late", "draft")
        for edge in ("begin", "end")
    ]
    for i, view in enumerate(views):
        assert view.is_contiguous() and view.stride() == (1,)
        assert view.dtype == torch.int32
        assert view.data_ptr() == views[0].data_ptr() + 5 * i * view.element_size()
        view.copy_(torch.arange(5) + i * 3)
    expected = torch.stack(views)
    for slot, end in limits:
        expected[:, slot].clamp_(max=end)
    ws.clamp_swa_ranges_batch(limits)
    assert torch.equal(torch.stack(views), expected)


def test_verify_empty_support_keeps_anchor_rng_and_c2_atomic():
    ws = DeepSeekV41Workspace(
        _mini_cfg(), max_seqs=2, max_batch_tokens=32, device=torch.device("cpu")
    )
    slots = torch.arange(2, dtype=torch.int32)
    accepted = torch.zeros_like(slots)
    tokens = torch.tensor([-1, 9], dtype=torch.int32)
    spans = torch.tensor([[0, 1, 8], [1, 1, 8]], dtype=torch.int32)
    ckpt = torch.ones(2, 512)
    pending = torch.zeros_like(ckpt)
    pos = torch.full_like(slots, 7)
    ops.commit_verify_c2_pending(
        accepted, spans, slots, ckpt, ckpt, pos + 1, pending,
        torch.zeros_like(pending), pos, next_tokens=tokens,
    )
    ws.rng_counter.fill_(4)
    ws.last_sampled_tokens.fill_(3)
    ws.advance_swa_ranges_batch(
        slots, spans[:, 2], slots, accepted_counts=accepted,
        last_tokens_src=tokens, rng_counter_src=torch.tensor([5, 5]),
    )
    assert pos.tolist() == [7, 8]
    assert pending[:, 0].tolist() == [0, 1]
    assert ws.rng_counter.tolist() == [4, 5]
    assert ws.last_sampled_tokens.tolist() == [3, 9]
    assert ws.swa_early_valid_end.tolist() == [0, 9]


def test_verify_truncation_recovers_only_contiguous_unoverwritten_rows():
    ws = DeepSeekV41Workspace(
        _mini_cfg(), max_seqs=2, max_batch_tokens=32, device=torch.device("cpu")
    )
    for slot in (0, 1):
        ws.advance_swa_range(slot, "early", 72, 200)
        ws.advance_swa_range(slot, "late", 150, 200)
    slots = torch.arange(2, dtype=torch.int32)
    ws.advance_swa_ranges_batch(
        slots, torch.full_like(slots, 200), slots, accepted_counts=slots + 3,
    )
    ws.clamp_swa_ranges_batch(
        [(0, 201, 204), (1, 201, ws.swa_ring_cap + 80)], verify=True,
    )
    assert ws.swa_early_valid_begin.tolist() == [73, 80]
    assert ws.swa_late_valid_begin.tolist() == [150, 150]
    assert ws.swa_early_valid_end.tolist() == [201, 201]
