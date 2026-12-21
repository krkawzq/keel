# SPDX-License-Identifier: Apache-2.0
"""Prefill overlap, graph buckets and ragged K5 attention."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from tests.keel.helpers.distributed import free_port
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.attention import _insert_prefill_swa
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.stage2_graph import (
    PREFILL_TRUNK_DEFAULT_MAX_T,
    STAGE2_COMPACT_STAGING_CAP,
    STAGE2_DEFAULT_MAX_T,
    STAGE2_STAGING_CAP,
    STAGE2_T_BUCKETS,
    prefill_trunk_cuda_graph_max_t,
    select_stage2_bucket,
    stage2_cuda_graph_max_t,
    stage2_precapture_max_t,
)
from vllm.keel.models.deepseek_v41.step_context import (
    DEFAULT_PREFILL_DRAFT_SEED_TAIL_TOKENS,
    DEFAULT_PREFILL_LATE_TAIL_TOKENS,
    DeepSeekV41StepMetadataBuilder,
    choose_prefill_tbo_split,
    split_prefill_step_metadata,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)


def _is_sm90() -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 9
        and ops.has_native_ops()
        and ops.has_native_mhc()
    )


requires_sm90 = pytest.mark.skipif(
    not _is_sm90(), reason="Requires SM90a (Hopper) GPU with native keel_deepseek_v41 ops"
)
requires_4gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 4),
    reason="Requires >=4 SM90a GPUs for TP4 tests",
)
requires_8gpu_sm90 = pytest.mark.skipif(
    not (_is_sm90() and torch.cuda.device_count() >= 8),
    reason="Requires >=8 SM90a GPUs for TP8 tests",
)


def _make_comm(kops, rank: int, world: int, max_rows: int) -> int:
    kops.mhc_prepare()
    handle = int(kops.mhc_comm_create(rank, world, max_rows, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(handle, kind)
            blobs = [None] * world
            dist.all_gather_object(blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
            if int(kops.mhc_comm_import_blobs(handle, kind, packed)) == 0:
                break
    dist.barrier()
    return handle


# ---------------------------------------------------------------------------
# 1. Unit Tests: Default 140 Preservation & Stage-2 CG Buckets
# ---------------------------------------------------------------------------


def test_default_late_tail_is_140() -> None:
    assert DEFAULT_PREFILL_LATE_TAIL_TOKENS == 140
    assert DEFAULT_PREFILL_DRAFT_SEED_TAIL_TOKENS == 140
    assert STAGE2_DEFAULT_MAX_T == 512
    assert STAGE2_STAGING_CAP == 160
    assert STAGE2_COMPACT_STAGING_CAP == 128


def test_stage2_cg_buckets_cover_140_and_128_multiples() -> None:
    assert STAGE2_T_BUCKETS == tuple(sorted(set(STAGE2_T_BUCKETS)))
    # Exact zero-padding hits for the default late_tail=140 packed batches.
    for mult in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16):
        t_late = mult * 140
        assert select_stage2_bucket(t_late, max_t=4096) == t_late
    # Exact zero-padding hits for opt-in late_tail=128 packed batches.
    for mult in (1, 2, 3, 4, 6, 8, 10, 12, 16):
        t_late = mult * 128
        assert select_stage2_bucket(t_late, max_t=4096) == t_late
    # Default max_t stays 512 unless overridden by env.
    if not os.environ.get("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T"):
        assert stage2_cuda_graph_max_t() == 512


def test_stage2_and_trunk_capture_limits_are_decoupled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trunk_env = "KEEL_DEEPSEEK_V41_PREFILL_TRUNK_CUDA_GRAPH_MAX_T"
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", "4096")
    monkeypatch.delenv(trunk_env, raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STAGE2_PRECAPTURE_MAX_T", raising=False)
    assert stage2_cuda_graph_max_t() == 4096
    assert prefill_trunk_cuda_graph_max_t() == PREFILL_TRUNK_DEFAULT_MAX_T
    assert stage2_precapture_max_t() == 4096

    monkeypatch.setenv(trunk_env, "1024")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_PRECAPTURE_MAX_T", "1960")
    assert prefill_trunk_cuda_graph_max_t() == 1024
    assert stage2_precapture_max_t() == 1960

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", "256")
    monkeypatch.delenv(trunk_env, raising=False)
    assert prefill_trunk_cuda_graph_max_t() == 256
    assert stage2_precapture_max_t() == 256


def test_late_image_mask_cpu_interval_intersection() -> None:
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM

    fn = KeelDeepSeekV41ForCausalLM._row_ranges_intersect
    # Packed 2x517: late ranges are [377, 517) and [894, 1034).
    late = ((377, 517), (894, 1034))
    assert not fn([(0, 200), (517, 700)], late)
    assert not fn([(0, 377), (517, 894)], late)
    assert fn([(376, 378)], late)
    assert fn([(900, 950)], late)
    assert not fn([], late)
    assert not fn([(10, 10)], late)

    # Verify build_prefill_stage_plan records exact CPU late_row_ranges.
    cfg = DeepSeekV41Config.from_dict(
        dict(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            head_dim=64,
            qk_rope_head_dim=32,
            index_n_heads=4,
            index_head_dim=32,
            index_topk=16,
            kv_source_layer_ids=[1, 2],
            index_source_layer_ids=[1, 2],
            compress_ratios=[0, 1, 1, 1],
            engram_layer_ids=[],
        ),
        page_tokens=64,
    )
    ws = DeepSeekV41Workspace(
        cfg,
        max_seqs=4,
        max_batch_tokens=2048,
        device=torch.device("cpu"),
        include_draft=False,
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    plan = builder.build_prefill_stage_plan(
        member_slots=[0, 1],
        member_positions=[0, 0],
        member_query_lens=[517, 517],
        member_wants_sample=[True, True],
        late_tail_tokens=140,
    )
    assert plan.late_row_ranges == ((377, 517), (894, 1034))


def test_tbo_late_image_overlap_forward_no_unbound_local() -> None:
    """TBO resolves contig_slice before branching for contiguous and scatter masks."""
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM

    cfg = DeepSeekV41Config.from_dict(
        dict(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            head_dim=16,
            qk_rope_head_dim=8,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=8,
            kv_source_layer_ids=[2],
            index_source_layer_ids=[2],
            compress_ratios=[0, 0, 1, 1],
            engram_layer_ids=[],
        ),
        page_tokens=64,
    )
    ws = DeepSeekV41Workspace(
        cfg,
        max_seqs=4,
        max_batch_tokens=256,
        device=torch.device("cpu"),
        include_draft=False,
    )
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    def _run_tbo_case(
        qlens: list[int],
        image_ranges: list[tuple[int, int]],
        expect_late_mask: bool,
    ) -> None:
        total_t = sum(qlens)
        plan = builder.build_prefill_stage_plan(
            member_slots=list(range(len(qlens))),
            member_positions=[0] * len(qlens),
            member_query_lens=qlens,
            member_wants_sample=[True] * len(qlens),
            late_tail_tokens=4,
        )
        positions, step_meta = builder.build(
            mode="prefill",
            member_slots=list(range(len(qlens))),
            member_positions=[0] * len(qlens),
            member_query_lens=qlens,
            page_tables={(s, k): [0] for s in range(len(qlens)) for k in (0, 1)},
            prefill_plan=plan,
        )
        late_n = int(plan.late_row_indices.numel())
        seen_masks: list[torch.Tensor | None] = []

        class _StubRunner:
            def try_run(self, **kwargs):
                seen_masks.append(kwargs["late_image_mask"])
                return torch.zeros((late_n, cfg.hidden_size)), None

        class _DummyCutLayer:
            mhc_comm_handle = -1

        stub = SimpleNamespace(
            cfg=cfg,
            workspace=ws,
            layers=[_DummyCutLayer() for _ in range(4)],
            engram=SimpleNamespace(enabled=False, layer_ids=()),
            mla_backend=None,
            vllm_config=None,
            _mhc_comm_handle=-1,
            _target_aux_set=set(),
            _stage2_graph_runner=_StubRunner(),
            _resolve_contiguous_late_slice=KeelDeepSeekV41ForCausalLM._resolve_contiguous_late_slice,
            _row_ranges_intersect=KeelDeepSeekV41ForCausalLM._row_ranges_intersect,
            _try_stage1_tbo=lambda **_kw: (
                torch.zeros((late_n, cfg.hidden_size)),
                torch.zeros((late_n, cfg.hc_mult, cfg.hidden_size)),
                torch.zeros((late_n, cfg.hc_mult)),
                torch.zeros((late_n, cfg.hc_mult, cfg.hc_mult)),
                torch.zeros((late_n, cfg.hc_mult)),
                False,
            ),
        )
        image_mask = torch.zeros((total_t,), dtype=torch.bool)
        for lo, hi in image_ranges:
            image_mask[lo:hi] = True
        out, aux = KeelDeepSeekV41ForCausalLM._forward_trunk_prefill_3stage(
            stub,
            torch.zeros((total_t, cfg.hidden_size)),
            positions,
            step_meta,
            capture_dspark_aux=False,
            apply_final_norm=False,
            embed_already_reduced=False,
            image_mask=image_mask,
            image_row_ranges=image_ranges,
        )
        assert out.shape == (late_n, cfg.hidden_size)
        assert aux is None
        assert len(seen_masks) == 1
        if expect_late_mask:
            assert seen_masks[0] is not None
            expected = image_mask.index_select(0, plan.late_row_indices)
            assert torch.equal(seen_masks[0], expected)
        else:
            assert seen_masks[0] is None

    # Contiguous single-request TBO + Late image overlap.
    _run_tbo_case([12], [(6, 10)], expect_late_mask=True)
    # Non-contiguous 2-request TBO + Late image overlap.
    _run_tbo_case([12, 12], [(18, 22)], expect_late_mask=True)
    # Early-only image under TBO keeps late_image_mask=None for Stage-2 CG.
    _run_tbo_case([12, 12], [(0, 4), (12, 16)], expect_late_mask=False)


def test_stage2_runtime_vram_headroom_and_unified_slab_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified slab covers trunk max_t; runtime capture honors 4 GiB headroom."""
    from vllm.keel.models.deepseek_v41.stage2_graph import (
        Stage2PrefillCudaGraphRunner,
        _stage2_slab_rows,
    )
    from vllm.keel.runtime.vmm_offload import RoleVmmManager

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T", "512")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_TRUNK_CUDA_GRAPH_MAX_T", "1024")
    assert _stage2_slab_rows(4096) == 1024

    vmm = RoleVmmManager(enabled=False)
    vmm.tp_cpu_group = object()
    votes: list[int] = []

    def fake_tp_min(val: int) -> int:
        votes.append(val)
        return 0  # Peer rank reports < 4 GiB free VRAM.

    monkeypatch.setattr(vmm, "tp_min", fake_tp_min)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: (12 * 1024**3, 140 * 1024**3)
    )
    runner = Stage2PrefillCudaGraphRunner(
        SimpleNamespace(
            cfg=SimpleNamespace(hc_mult=4, hidden_size=64),
            workspace=SimpleNamespace(max_seqs=4, max_batch_tokens=4096),
            mla_backend=SimpleNamespace(outputs_post_inv_rope=True, tp_size=4),
            layers=[],
            draft=None,
        ),
        vmm=vmm,
    )
    assert runner._has_capture_vram_headroom(torch.device("cuda", 0)) is False
    assert votes == [1]

    # When local free memory is below 4 GiB, vote is 0 and admission rejects.
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _dev: (2 * 1024**3, 140 * 1024**3)
    )
    assert runner._has_capture_vram_headroom(torch.device("cuda", 0)) is False
    assert votes == [1, 0]


def test_tbo_split_determinism() -> None:
    # Packed 8x1K -> exact request boundary 4096.
    spans_8x1k = tuple((i * 1024, 1024, 0) for i in range(8))
    assert choose_prefill_tbo_split(spans_8x1k, 8192) == 4096
    # Packed 16x512 -> exact request boundary 4096.
    spans_16x512 = tuple((i * 512, 512, 0) for i in range(16))
    assert choose_prefill_tbo_split(spans_16x512, 8192) == 4096
    # Packed 4x2K -> exact request boundary 4096.
    spans_4x2k = tuple((i * 2048, 2048, 0) for i in range(4))
    assert choose_prefill_tbo_split(spans_4x2k, 8192) == 4096
    # Packed 2x4K -> exact request boundary 4096.
    spans_2x4k = ((0, 4096, 0), (4096, 4096, 0))
    assert choose_prefill_tbo_split(spans_2x4k, 8192) == 4096
    # Single request 1x8K & 1x16K -> even page-aligned mid-request split.
    assert choose_prefill_tbo_split(((0, 8192, 0),), 8192) == 4096
    assert choose_prefill_tbo_split(((0, 16384, 0),), 16384) == 8192
    # Chunked 1x16K starting at odd position 48001 -> split sequence position is even!
    split_odd = choose_prefill_tbo_split(((0, 16384, 48001),), 16384)
    assert split_odd is not None
    assert (48001 + split_odd) % 2 == 0
    assert 6000 <= split_odd <= 10000
    # Ragged batch -> splits cleanly near middle.
    ragged_lens = [3072, 2048, 1024, 1024, 512, 256, 128, 128]
    rb = 0
    spans_ragged = []
    for ql in ragged_lens:
        spans_ragged.append((rb, ql, 0))
        rb += ql
    sp_rag = choose_prefill_tbo_split(tuple(spans_ragged), rb)
    assert sp_rag == 3072 or sp_rag == 5120


def test_tbo_auto_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM

    resolve = KeelDeepSeekV41ForCausalLM._resolve_stage1_tbo_config
    dummy = SimpleNamespace()
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PREFILL_TBO", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PREFILL_TBO_MIN_T", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PREFILL_TBO_COMM_CTAS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PREFILL_TBO_RESERVE_SMS", raising=False)

    # Auto mode: enabled only for TP8 T >= 12288, off on TP4 and TP8 8K.
    assert resolve(dummy, 16384, 8) == ("full", 128, 0)
    assert resolve(dummy, 12288, 8) == ("full", 128, 0)
    assert resolve(dummy, 8192, 8) is None
    assert resolve(dummy, 16384, 4) is None
    assert resolve(dummy, 8192, 4) is None

    # Explicit opt-in works on both TP4 and TP8.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_TBO", "full")
    assert resolve(dummy, 8192, 4) == ("full", 96, 0)
    assert resolve(dummy, 16384, 8) == ("full", 128, 0)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_TBO", "attn")
    assert resolve(dummy, 8192, 4) == ("attn", 96, 0)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PREFILL_TBO", "0")
    assert resolve(dummy, 16384, 8) is None


# ---------------------------------------------------------------------------
# 2. Ragged staging_runs K5+SWA Fusion Bit-Exact Parity (1 GPU)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@requires_sm90
@pytest.mark.parametrize(
    "req_lens",
    [
        [32, 512, 32, 32],  # multi-run ragged T=608
        [128, 128, 1024, 128, 2048, 256],  # ragged prefill T=3712
        [3072, 2048, 1024, 1024, 512, 256, 128, 128],  # ragged prefill T=8192
    ],
)
def test_ragged_k5_swa_fusion_bitexact(req_lens: list[int]) -> None:
    dev = torch.device("cuda:0")
    cfg = _make_tbo_cfg(num_layers=4, enable_engram=False)
    total_t = sum(req_lens)
    ws = DeepSeekV41Workspace(cfg, max_seqs=32, max_batch_tokens=max(4096, total_t), device=dev)
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    num_reqs = len(req_lens)
    member_slots = list(range(num_reqs))
    member_positions = [i * 17 for i in range(num_reqs)]
    page_tables = {}
    for s in member_slots:
        page_tables[(s, KIND_MLA_LATENT)] = list(range(64))
        page_tables[(s, KIND_INDEX_K)] = list(range(64))

    positions, step_meta = builder.build(
        mode="prefill",
        member_slots=member_slots,
        member_positions=member_positions,
        member_query_lens=req_lens,
        page_tables=page_tables,
    )
    swa = step_meta.swa_metadata
    assert len(swa.staging_runs) > 1, "Expected ragged batch to trigger staging_runs"
    assert swa.prefill_swa_staging_req_byte_offsets is not None
    assert swa.prefill_swa_staging_req_caps is not None

    torch.manual_seed(1807 + total_t)
    t_aligned = ((total_t + 127) // 128) * 128
    K = 5120
    q_dim = 1280
    kv_dim = 512
    N = q_dim + kv_dim

    x_bf16 = (torch.randn((total_t, K), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
    # Quantize x_bf16 to 1x128 FP8 + transposed [K/128, T_aligned] scales matching mHC epilogue.
    x_f32 = x_bf16.float().view(total_t, K // 128, 128)
    amax = x_f32.abs().amax(dim=-1).clamp_min(1e-10)
    scales = (amax / 448.0).contiguous()  # [T, K/128]
    x_fp8 = (x_f32 / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(total_t, K).contiguous()
    x_scale_t = torch.zeros((K // 128, t_aligned), dtype=torch.float32, device=dev)
    x_scale_t[:, :total_t] = scales.t()

    w_fp8 = (torch.randn((N, K), device=dev) * 0.05).to(torch.float8_e4m3fn).contiguous()
    w_scale = torch.full((N // 128, K // 128), 0.05, dtype=torch.float32, device=dev)
    q_norm_w = (torch.ones((q_dim,), dtype=torch.bfloat16, device=dev) + 0.1 * torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)).contiguous()
    kv_norm_w = (torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev) + 0.1 * torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)).contiguous()
    max_pos = int(positions.max().item()) + 16
    angles = torch.randn((max_pos, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

    # Reference: unfused K5 + _insert_prefill_swa into zeroed staging slab.
    swa.prefill_swa_staging_rings.zero_()
    qr_ref, kv_ref = torch.ops.keel_deepseek_v41.mhc_attn_k5_from_fp8(
        x_fp8.view(torch.uint8),
        x_scale_t.view(torch.int32),
        w_fp8,
        w_scale,
        q_norm_w,
        kv_norm_w,
        1e-6,
    )
    _insert_prefill_swa(swa, kv_ref, None, positions, cos_sin)
    slab_ref = swa.prefill_swa_staging_rings.clone()

    # Fused ragged K5 + SWA into fresh zeroed staging slab.
    swa.prefill_swa_staging_rings.zero_()
    qr_fused, kv_fused = torch.ops.keel_deepseek_v41.mhc_attn_k5_from_fp8_swa(
        x_fp8.view(torch.uint8),
        x_scale_t.view(torch.int32),
        w_fp8,
        w_scale,
        q_norm_w,
        kv_norm_w,
        1e-6,
        positions,
        cos_sin,
        swa.prefill_swa_staging_rings,
        swa.prefill_swa_staging_slot_ids,
        swa.row_requests,
        int(swa.prefill_swa_staging_cap),
        int(swa.prefill_swa_staging_stride_bytes),
        None,
        swa.prefill_swa_staging_req_byte_offsets,
        swa.prefill_swa_staging_req_caps,
    )
    torch.cuda.synchronize(dev)

    assert torch.equal(qr_ref, qr_fused), "qr mismatch in ragged K5+SWA fusion"
    assert torch.equal(kv_ref, kv_fused), "kv mismatch in ragged K5+SWA fusion"
    assert torch.equal(slab_ref, swa.prefill_swa_staging_rings), (
        "staging slab mismatch in ragged K5+SWA fusion"
    )


# ---------------------------------------------------------------------------
# 3. Real 4-GPU TP4 & 8-GPU TP8 Multi-Layer Stage-1 TBO + Stage-2 CG Parity
# ---------------------------------------------------------------------------


def _make_tbo_cfg(*, num_layers: int = 22, enable_engram: bool = True) -> DeepSeekV41Config:
    """Build realistic DeepSeek-V4.1 config with Stage-1 L0..L19 + cut L20 + Stage-2.

    Layer topology:
    - L0, L1: SWA-only (compress_ratio=0)
    - L2..L7: C2 (source L2), L8..L13: C2 (source L8), L14..L19: C2 (source L14)
    - L20..L(N-1): C1 (source L20, cut_layer=20)
    - Engram on L1 and L14 when ``enable_engram=True``.
    """
    assert num_layers >= 4
    if num_layers >= 21:
        compress_ratios = [0, 0] + [2] * 18 + [1] * (num_layers - 20)
        kv_sources = [2, 8, 14, 20]
        idx_sources = [2, 6, 8, 12, 14, 18, 20]
        cand_src = 20
        dspark_targets = [20, 21, num_layers]
        engram_layers = [1, 14] if enable_engram else []
    else:
        compress_ratios = [0, 0] + [1] * (num_layers - 2)
        kv_sources = [2]
        idx_sources = [2]
        cand_src = 2
        dspark_targets = [2, num_layers]
        engram_layers = []

    raw = {
        "model_type": "deepseek_v4",
        "vocab_size": 4096,
        "hidden_size": 5120,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "sliding_window": 128,
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "hc_mult": 4,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "compress_ratios": compress_ratios,
        "kv_source_layer_ids": kv_sources,
        "index_source_layer_ids": idx_sources,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_source_layer_id": cand_src,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 2304,
        "n_shared_experts": 1,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": True,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "n_mtp_layers": 3,
        "dspark_target_layer_ids": dspark_targets,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3,
        "dspark_markov_rank": 256,
        "enable_confidence_head": False,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": None,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    if engram_layers:
        raw["engram_layer_ids"] = engram_layers
        raw["engram_vocab_size"] = [1024, 1024]
        raw["engram_max_ngram_size"] = 3
        raw["engram_n_embed_per_ngram"] = 128
        raw["engram_n_head_per_ngram"] = 8
        raw["engram_kernel_size"] = 4
        raw["engram_hc_mult"] = 4
    return DeepSeekV41Config.from_dict(raw, page_tokens=64, max_spec_tokens=4)


def _init_synthetic_tp_model(rank: int, world: int, port: int, cfg: DeepSeekV41Config, max_batch_tokens: int):
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.keel.models.deepseek_v41.model import KeelDeepSeekV41ForCausalLM
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
    from vllm.v1.worker.workspace import init_workspace_manager

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["VLLM_DISABLED_KERNELS"] = "MarlinMxfp8LinearKernel,HummingMxfp8LinearKernel"
    os.environ["VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD"] = "1"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")
    _ = torch.zeros((1024, 1024), device=dev)
    torch.cuda.synchronize(dev)

    qcfg = DeepseekV4FP8Config.from_config(cfg.raw_text_config["quantization_config"])
    vcfg = VllmConfig(quant_config=qcfg, parallel_config=ParallelConfig(tensor_parallel_size=world))
    hf_cfg = SimpleNamespace(**cfg.raw_text_config)
    vcfg.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        head_dtype=torch.bfloat16,
        quant_config=qcfg,
        quantization="deepseek_v4_fp8",
        hf_config=hf_cfg,
        architectures=["DeepseekV4ForCausalLM"],
        max_model_len=cfg.max_position_embeddings,
        enforce_eager=True,
        sleep_mode_offload_cudagraph=False,
        enable_sleep_mode=False,
        word_embeddings_untied_by_checkpoint=False,
        tie_word_embeddings=False,
        is_attention_free=False,
        use_mla=True,
        is_moe=True,
        is_deepseek_mla=True,
        is_hybrid=False,
        disable_cascade_attn=False,
    )
    vcfg.kernel_config.set_platform_defaults(vcfg)
    vcfg.kernel_config.ir_op_priority.set_default()

    ws = DeepSeekV41Workspace(cfg, max_seqs=64, max_batch_tokens=max_batch_tokens, device=dev)
    pages_per_src = 2048
    mla_pools = [
        torch.zeros(
            (
                pages_per_src,
                ops.align_up(
                    (cfg.page_tokens // cfg.layer_compress_ratio(src_lid))
                    * cfg.mla_bytes_per_token,
                    512,
                ),
            ),
            dtype=torch.uint8,
            device=dev,
        )
        for src_lid in cfg.kv_source_layer_ids
    ]
    idx_pools = [
        torch.zeros(
            (
                pages_per_src,
                ops.align_up(
                    (cfg.page_tokens // cfg.layer_compress_ratio(src_lid))
                    * cfg.index_k_bytes_per_token,
                    512,
                ),
            ),
            dtype=torch.uint8,
            device=dev,
        )
        for src_lid in cfg.kv_source_layer_ids
    ]
    ws.bind_mla_latent_pool(mla_pools)
    ws.bind_index_k_pool(idx_pools)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with set_current_vllm_config(vcfg):
        init_distributed_environment(
            world_size=world, rank=rank, distributed_init_method="env://", local_rank=rank
        )
        initialize_model_parallel(tensor_model_parallel_size=world)
        init_workspace_manager(dev)
        with torch.device(dev):
            model = KeelDeepSeekV41ForCausalLM(
                cfg, vcfg, workspace=ws, enable_draft=True, enable_vision=False
            )
        model.eval()
        g_w = torch.Generator(device=dev).manual_seed(1810 + rank)
        g_shared = torch.Generator(device=dev).manual_seed(1810)
        with torch.no_grad():
            for name, p in model.named_parameters():
                is_replicated = (
                    "norm" in name
                    or "mhc." in name
                    or "gate." in name
                    or "attn_sink" in name
                    or "compressor." in name
                    or "indexer." in name
                    or "wqa_wkv" in name
                    or "engram" in name
                    or "embed_tokens" in name
                )
                gen = g_shared if is_replicated else g_w
                if p.dtype == torch.bfloat16:
                    p.fill_(1.0) if "norm" in name else p.normal_(0.0, 0.004, generator=gen)
                elif p.dtype == torch.float32:
                    if "scale" in name or "norm" in name:
                        p.fill_(0.05)
                    elif "attn_sink" in name:
                        p.fill_(0.0)
                    else:
                        p.normal_(0.0, 0.004, generator=gen)
                elif p.dtype == torch.float8_e4m3fn:
                    p.copy_((torch.randn(p.shape, device=dev, generator=gen) * 0.02).to(torch.float8_e4m3fn))
                elif p.dtype == torch.uint8:
                    p.fill_(122 if "scale" in name else 0x11)
            for name, b in model.named_buffers():
                if b.dtype == torch.float32 and "scale" in name:
                    b.fill_(0.05)
        model.snapshot_small_t_fp8_weights()
        process_weights_after_loading(model, vcfg.model_config, dev)
        for lyr in list(model.layers) + (list(model.draft.layers) if model.draft else []):
            se = getattr(getattr(lyr, "ffn", None), "shared_experts", None)
            if se is not None and hasattr(se, "finalize_weights"):
                se.finalize_weights()
            if hasattr(lyr.mhc, "finalize_broadcast_weights"):
                lyr.mhc.finalize_broadcast_weights()
            if hasattr(lyr.mhc, "prepare_bf16_split_weights"):
                lyr.mhc.prepare_bf16_split_weights()

    torch.set_default_dtype(old_dtype)
    handle = _make_comm(torch.ops.keel_deepseek_v41, rank, world, max_batch_tokens)
    model.set_mhc_comm_handle(handle)
    return model, ws, mla_pools, idx_pools, handle


def _reset_workspace_for_case(
    ws: DeepSeekV41Workspace,
    mla_pools: list[torch.Tensor],
    idx_pools: list[torch.Tensor],
    member_slots: list[int],
    member_positions: list[int],
    seed_prefix: int,
    dev: torch.device,
) -> dict[tuple[int, int], list[int]]:
    for p in mla_pools:
        p.zero_()
    for p in idx_pools:
        p.zero_()
    for r in ws.swa_rings:
        r.zero_()
    ws.swa_early_valid_begin.zero_()
    ws.swa_early_valid_end.zero_()
    ws.swa_late_valid_begin.zero_()
    ws.swa_late_valid_end.zero_()
    ws.swa_draft_valid_begin.zero_()
    ws.swa_draft_valid_end.zero_()
    for lid in getattr(ws, "c2_pending_pos", {}):
        ws.c2_pending_pos[lid].fill_(-1)
        ws.c2_pending_latent[lid].zero_()
        ws.c2_pending_gate[lid].zero_()

    # Assign disjoint pages per slot; populate prefix pages deterministically if pos0 > 0.
    page_tables: dict[tuple[int, int], list[int]] = {}
    cursor = 0
    g_pref = torch.Generator(device=dev).manual_seed(seed_prefix)
    for slot, pos0 in zip(member_slots, member_positions, strict=True):
        n_pages = 320 if len(member_slots) <= 2 else 64
        pages = list(range(cursor, cursor + n_pages))
        cursor += n_pages
        assert all(cursor <= pool.size(0) for pool in (*mla_pools, *idx_pools))
        page_tables[(slot, KIND_MLA_LATENT)] = pages
        page_tables[(slot, KIND_INDEX_K)] = pages
        if pos0 > 0:
            cfg = ws.cfg
            pref_pages = (pos0 + cfg.page_tokens - 1) // cfg.page_tokens
            assert pref_pages <= n_pages
            # Preserve views into the actual prefix storage. Page stride includes
            # alignment padding, so derive the scale plane from logical rows.
            prefix = slice(pages[0], pages[0] + pref_pages)
            for src, mp_t, ip_t in zip(
                cfg.kv_source_layer_ids, mla_pools, idx_pools, strict=True
            ):
                rows = cfg.page_tokens // cfg.layer_compress_ratio(src)
                mp_t[prefix, : rows * cfg.mla_bytes_per_token].random_(
                    1, 50, generator=g_pref
                )
                ip_t[prefix, : rows * 64].random_(1, 50, generator=g_pref)
                ip_t[prefix, rows * 64 : rows * cfg.index_k_bytes_per_token] = 125
            ws.swa_early_valid_begin[slot] = max(0, pos0 - 128)
            ws.swa_early_valid_end[slot] = pos0
            for r in ws.swa_rings[:20]:
                r[slot].random_(1, 40, generator=g_pref)
    return page_tables


def test_seeded_prefill_prefix_accepts_aligned_c1_and_c2_pages() -> None:
    cfg = _make_tbo_cfg(enable_engram=False)
    dev = torch.device("cpu")
    ws = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=16, device=dev)
    rows = [
        cfg.page_tokens // cfg.layer_compress_ratio(lid)
        for lid in cfg.kv_source_layer_ids
    ]
    mla = [
        torch.zeros((640, n * cfg.mla_bytes_per_token), dtype=torch.uint8)
        for n in rows
    ]
    idx = [
        torch.zeros(
            (640, ops.align_up(n * cfg.index_k_bytes_per_token, 512)),
            dtype=torch.uint8,
        )
        for n in rows
    ]
    tables = _reset_workspace_for_case(ws, mla, idx, [0, 1], [0, 128], 777, dev)
    first = tables[1, KIND_INDEX_K][0]
    for n, latent, index in zip(rows, mla, idx, strict=True):
        assert latent[first : first + 2].all()
        assert index[first : first + 2, : n * 64].all()
        assert (index[first : first + 2, n * 64 : n * 68] == 125).all()
        assert not index[first : first + 2, n * 68 :].any()
        for pool in (index, latent):
            assert not pool[first - 1].any()
            assert not pool[first + 2].any()


def _check_parity(
    tag: str, ref: torch.Tensor, got: torch.Tensor, min_cos: float = 0.9999
) -> None:
    assert ref.shape == got.shape, f"{tag}: shape mismatch {ref.shape} vs {got.shape}"
    for kind, tensor in (("serial", ref), ("overlap", got)):
        finite = torch.isfinite(tensor)
        if not finite.all():
            index = (~finite).flatten().int().argmax().item()
            raise AssertionError(f"{tag}: first non-finite {kind} value at {index}")
    cos = float(F.cosine_similarity(ref.float().reshape(-1), got.float().reshape(-1), dim=0).item())
    max_abs = float((ref.float() - got.float()).abs().max().item())
    assert cos >= min_cos, f"{tag}: cosine {cos:.6f} < {min_cos} (max_abs={max_abs:.5f})"


def _live_swa(
    ws: DeepSeekV41Workspace,
    slots: list[int],
    starts: list[int],
    lengths: list[int],
) -> dict[int, torch.Tensor]:
    # Each microbatch commits its own tail. The persistent ring can contain
    # older rows outside the final readable window after a mid-request split.
    cap = ws.swa_ring_cap
    rows = [
        (slot, pos % cap)
        for slot, start, length in zip(slots, starts, lengths, strict=True)
        for pos in range(max(0, start + length - ops.SLIDING_WINDOW), start + length)
    ]
    slot_idx, ring_idx = torch.tensor(rows, device=ws.device).unbind(1)
    planes = {}
    for lid in (0, 1, 2, 19):
        ring = ws.swa_rings[lid]
        data = ring[:, : cap * ops.SWA_DATA_BYTES]
        scales = ring[:, cap * ops.SWA_DATA_BYTES : cap * ops.SWA_ROW_BYTES]
        planes[lid] = torch.cat(
            (
                data.view(len(ring), cap, ops.SWA_DATA_BYTES)[slot_idx, ring_idx],
                scales.view(len(ring), cap, ops.SWA_SCALE_BYTES)[slot_idx, ring_idx],
            ),
            dim=1,
        )
    return planes


def test_split_swa_commit_keeps_the_same_readable_window() -> None:
    cfg = _make_tbo_cfg(enable_engram=False)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=2, max_batch_tokens=16, device=torch.device("cpu")
    )
    ring = ws.swa_rings[0]
    window = ops.SLIDING_WINDOW
    staging = torch.arange(window * ops.SWA_ROW_BYTES, dtype=torch.uint8)[None, :]
    for slot, end in [(0, 8192), (1, 4096), (1, 8192)]:
        ops.swa_prefill_commit(
            staging,
            ring,
            torch.tensor([slot]),
            torch.tensor([[0, window, end - window]]),
            window,
            staging.size(1),
            ws.swa_ring_cap,
            ws.swa_ring_stride_bytes,
        )
    assert not torch.equal(ring[0], ring[1])
    live = _live_swa(ws, [0, 1], [0, 0], [8192, 8192])[0]
    assert torch.equal(live[:window], live[window:])
    assert torch.equal(live[:window, : ops.SWA_DATA_BYTES].flatten(),
                       staging[0, : window * ops.SWA_DATA_BYTES])
    assert torch.equal(live[:window, ops.SWA_DATA_BYTES :].flatten(),
                       staging[0, window * ops.SWA_DATA_BYTES :])


def _tp_parity_worker(rank: int, world: int, port: int, cases_subset: str) -> None:
    cfg = _make_tbo_cfg(num_layers=22, enable_engram=True)
    max_t = 16384
    model, ws, mla_pools, idx_pools, handle = _init_synthetic_tp_model(
        rank, world, port, cfg, max_batch_tokens=max_t
    )
    dev = torch.device(f"cuda:{rank}")
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)

    try:
        # Disable Stage-2 CG during Stage-1 TBO parity check so Stage-1 is isolated cleanly.
        os.environ["KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH"] = "0"
        os.environ["KEEL_DEEPSEEK_V41_PREFILL_TBO_MIN_T"] = "256"

        if cases_subset == "tp4_full":
            cases = [
                ("1x8K", [0], [0], [8192], False),
                ("1x16K", [0], [0], [16384], False),
                ("chunked_8K_at_4K", [0], [4096], [8192], False),
                ("8x1K", list(range(8)), [0] * 8, [1024] * 8, False),
                ("16x512", list(range(16)), [0] * 16, [512] * 16, False),
                ("4x2K", list(range(4)), [0] * 4, [2048] * 4, False),
                ("2x4K", [0, 1], [0, 0], [4096, 4096], False),
                ("ragged_8K", list(range(8)), [0] * 8, [3072, 2048, 1024, 1024, 512, 256, 128, 128], False),
                ("engram_1x8K", [0], [0], [8192], True),
                ("engram_8x1K", list(range(8)), [0] * 8, [1024] * 8, True),
            ]
        else:
            cases = [
                ("1x8K", [0], [0], [8192], False),
                ("1x16K", [0], [0], [16384], False),
                ("8x1K", list(range(8)), [0] * 8, [1024] * 8, False),
                ("ragged_8K", list(range(8)), [0] * 8, [3072, 2048, 1024, 1024, 512, 256, 128, 128], False),
            ]

        orig_engram_set = set(model._engram_layer_set)
        orig_engram_args = model._engram_args
        orig_launch_wkv = model.engram.launch_wkv_async
        orig_select_rows = model.engram.select_active_rows

        for name, slots, pos_list, qlens, use_engram in cases:
            total_t = sum(qlens)
            g_in = torch.Generator(device=dev).manual_seed(4200 + total_t + len(slots))
            input_ids = torch.randint(1, 2048, (total_t,), dtype=torch.int32, device=dev, generator=g_in)
            eg_kv_l1 = eg_kv_l14 = eg_mask = None
            if use_engram:
                eg_kv_l1 = (torch.randn((total_t, 4 * 5120 + 5120), dtype=torch.bfloat16, device=dev, generator=g_in) * 0.02).contiguous()
                eg_kv_l14 = (torch.randn((total_t, 4 * 5120 + 5120), dtype=torch.bfloat16, device=dev, generator=g_in) * 0.02).contiguous()
                eg_mask = torch.ones((total_t,), dtype=torch.bool, device=dev)
                eg_mask[::5] = False

            def _run_mode(
                tbo_env: str, slots: list[int], pos_list: list[int], qlens: list[int]
            ):
                os.environ["KEEL_DEEPSEEK_V41_PREFILL_TBO"] = tbo_env
                page_tables = _reset_workspace_for_case(
                    ws, mla_pools, idx_pools, slots, pos_list, seed_prefix=777, dev=dev
                )
                plan = builder.build_prefill_stage_plan(
                    member_slots=slots,
                    member_positions=pos_list,
                    member_query_lens=qlens,
                    member_wants_sample=[True] * len(slots),
                    page_tables=page_tables,
                    late_tail_tokens=DEFAULT_PREFILL_LATE_TAIL_TOKENS,
                    draft_seed_tail_tokens=DEFAULT_PREFILL_LATE_TAIL_TOKENS,
                )
                positions, step_meta = builder.build(
                    mode="prefill",
                    member_slots=slots,
                    member_positions=pos_list,
                    member_query_lens=qlens,
                    page_tables=page_tables,
                    prefill_plan=plan,
                )
                if use_engram:
                    model._engram_layer_set = orig_engram_set
                    model.engram.launch_wkv_async = lambda _lid: None
                    l1_mod = model.engram.layers[1]
                    l14_mod = model.engram.layers[14]
                    q1 = l1_mod.q_weight if hasattr(l1_mod, "q_weight") else torch.ones((4, 5120), dtype=torch.bfloat16, device=dev) * 0.02
                    k1 = l1_mod.k_weight if hasattr(l1_mod, "k_weight") else torch.ones((4, 5120), dtype=torch.bfloat16, device=dev) * 0.02
                    q14 = l14_mod.q_weight if hasattr(l14_mod, "q_weight") else q1
                    k14 = l14_mod.k_weight if hasattr(l14_mod, "k_weight") else k1
                    model._engram_args = lambda lid: (
                        (None, (eg_kv_l1, q1, k1, eg_mask))
                        if lid == 1
                        else ((None, (eg_kv_l14, q14, k14, eg_mask)) if lid == 14 else (None, None))
                    )
                    model.engram.select_active_rows = lambda _idx: None
                else:
                    model._engram_layer_set = set()
                    model._engram_args = orig_engram_args
                    model.engram.launch_wkv_async = lambda _lid: None
                    model.engram.select_active_rows = lambda _idx: None
                with torch.no_grad():
                    out, aux = model.forward_trunk(
                        input_ids,
                        positions,
                        step_meta,
                        capture_dspark_aux=True,
                        apply_final_norm=True,
                    )
                model._engram_args = orig_engram_args
                model.engram.launch_wkv_async = orig_launch_wkv
                model.engram.select_active_rows = orig_select_rows
                torch.cuda.synchronize(dev)
                return (
                    out.clone(),
                    aux.clone() if aux is not None else None,
                    _live_swa(ws, slots, pos_list, qlens),
                )

            out_ref, aux_ref, swa_ref = _run_mode("0", slots, pos_list, qlens)
            for mode_name in ("full", "attn"):
                out_got, aux_got, swa_got = _run_mode(
                    mode_name, slots, pos_list, qlens
                )
                _check_parity(f"TP{world} {name} [{mode_name}] out", out_ref, out_got, min_cos=0.9999)
                if aux_ref is not None and aux_got is not None:
                    _check_parity(f"TP{world} {name} [{mode_name}] aux", aux_ref, aux_got, min_cos=0.9999)
                # Cross-rank bitwise equality on output!
                out_r0 = out_got.clone()
                dist.broadcast(out_r0, src=0)
                assert torch.equal(out_got, out_r0), f"TP{world} {name} [{mode_name}] cross-rank mismatch!"
                # Verify SWA ring final state matches serial (within tiny FP8/BF16 tolerance).
                for lid in swa_ref:
                    diff_bytes = (swa_ref[lid] != swa_got[lid]).float().mean().item()
                    assert diff_bytes < 0.05, f"TP{world} {name} [{mode_name}] SWA L{lid} byte diff={diff_bytes:.4f}"

        # Also verify Stage-2 CG parity on TP4 for BOTH default 140 (bucket 1120) and opt-in 128 (bucket 1024)!
        if cases_subset == "tp4_full":
            os.environ["KEEL_DEEPSEEK_V41_PREFILL_TBO"] = "0"
            slots_8 = list(range(8))
            qlens_8 = [1024] * 8
            pos_8 = [0] * 8
            g_in = torch.Generator(device=dev).manual_seed(9991)
            ids_8 = torch.randint(1, 2048, (8192,), dtype=torch.int32, device=dev, generator=g_in)
            model._engram_layer_set = set()
            model.engram.launch_wkv_async = lambda _lid: None
            model.engram.select_active_rows = lambda _idx: None

            for tail_len, expected_bucket in ((140, 1120), (128, 1024)):
                os.environ["KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T"] = "2240"
                # Eager reference
                os.environ["KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH"] = "0"
                pt = _reset_workspace_for_case(ws, mla_pools, idx_pools, slots_8, pos_8, 555, dev)
                plan_e = builder.build_prefill_stage_plan(
                    member_slots=slots_8,
                    member_positions=pos_8,
                    member_query_lens=qlens_8,
                    member_wants_sample=[True] * 8,
                    page_tables=pt,
                    late_tail_tokens=tail_len,
                    draft_seed_tail_tokens=tail_len,
                )
                pos_e, meta_e = builder.build(
                    mode="prefill",
                    member_slots=slots_8,
                    member_positions=pos_8,
                    member_query_lens=qlens_8,
                    page_tables=pt,
                    prefill_plan=plan_e,
                )
                with torch.no_grad():
                    out_e, aux_e = model.forward_trunk(ids_8, pos_e, meta_e, capture_dspark_aux=True)

                # CUDA Graph replay
                os.environ["KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH"] = "1"
                model.clear_stage2_cuda_graphs()
                pt = _reset_workspace_for_case(ws, mla_pools, idx_pools, slots_8, pos_8, 555, dev)
                plan_g = builder.build_prefill_stage_plan(
                    member_slots=slots_8,
                    member_positions=pos_8,
                    member_query_lens=qlens_8,
                    member_wants_sample=[True] * 8,
                    page_tables=pt,
                    late_tail_tokens=tail_len,
                    draft_seed_tail_tokens=tail_len,
                )
                pos_g, meta_g = builder.build(
                    mode="prefill",
                    member_slots=slots_8,
                    member_positions=pos_8,
                    member_query_lens=qlens_8,
                    page_tables=pt,
                    prefill_plan=plan_g,
                )
                with torch.no_grad():
                    out_g, aux_g = model.forward_trunk(ids_8, pos_g, meta_g, capture_dspark_aux=True)
                torch.cuda.synchronize(dev)
                runner = model._stage2_graph_runner
                assert runner is not None and runner.replay_count >= 1
                assert any(k[0] == expected_bucket for k in runner.captured_keys), (
                    f"Expected Stage-2 CG bucket {expected_bucket} for late_tail={tail_len}, got {runner.captured_keys}"
                )
                _check_parity(f"Stage2-CG tail={tail_len} out", out_e, out_g, min_cos=0.9999)
                if aux_e is not None and aux_g is not None:
                    _check_parity(f"Stage2-CG tail={tail_len} aux", aux_e, aux_g, min_cos=0.9999)
    finally:
        model.clear_stage2_cuda_graphs()
        torch.ops.keel_deepseek_v41.mhc_comm_close(handle)
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@requires_4gpu_sm90
def test_tp4_parity() -> None:
    port = free_port()
    mp.spawn(_tp_parity_worker, args=(4, port, "tp4_full"), nprocs=4, join=True)


@pytest.mark.gpu
@pytest.mark.tp8
@pytest.mark.slow
@requires_8gpu_sm90
def test_tp8_parity() -> None:
    port = free_port()
    mp.spawn(_tp_parity_worker, args=(8, port, "tp8_core"), nprocs=8, join=True)


def test_tbo_indexer_reuse_preserves_both_halves() -> None:
    """Interleaved A/B index sources must survive until the next reuse layer."""
    cfg = _make_tbo_cfg(num_layers=4, enable_engram=False)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=16, device=torch.device("cpu")
    )
    _, meta = DeepSeekV41StepMetadataBuilder(cfg, ws).build(
        mode="prefill",
        member_slots=[3, 1],
        member_positions=[0, 0],
        member_query_lens=[7, 9],
        page_tables={(s, k): [10 * s + k] for s in (3, 1) for k in (0, 1)},
    )
    a, b = split_prefill_step_metadata(meta, cfg, 7, [None, None])
    assert a.swa_metadata.req_slot_ids.tolist() == [3]
    assert b.swa_metadata.req_slot_ids.tolist() == [1]
    for buf in (
        ws.topk_indices_buffer,
        ws.topk_positions_buffer,
        ws.topk_counts_buffer,
        ws.candidate_block_buffer,
    ):
        assert buf is not None
        a.indexer_view(buf).fill_(3)
        b.indexer_view(buf).fill_(1)
        assert torch.all(buf[:7] == 3)
        assert torch.all(buf[7:] == 1)
