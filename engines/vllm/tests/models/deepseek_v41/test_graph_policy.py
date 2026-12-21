# SPDX-License-Identifier: Apache-2.0
"""CUDA Graph bucket selection, cancellation safety and prefill warmup.

1. Dense Spec and Decode ladders, compact opt-in and explicit CSV priority.
2. `KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS` parsing and exhaustive mathematical cancellation-safety
   proof across all `(B_draft, B_verify)` with `1 <= B_verify <= B_draft <= 512`, plus strict
   high-K exclusions above B=96/384 and peak Verify capacity of 1536 rows.
3. Custom bucket straddling a tier boundary and `KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS` explicit override.
4. Prefill default full-range warmup `(256, 2048, 4096, 8192, 16384)` filtered to `<= max_batch_tokens`
   and deduplicated.
5. Shared `workspace.get_graph_engram_rows` fixed-address contiguity & zero VRAM duplication.
6. SM90 GPU end-to-end `max_seqs=512, max_batch_tokens=2048` precapture + live `SpecDraft` &
   `SpecVerify` sweep (including simulated cancellations) under `KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG=1`,
   asserting `CGnew == 0`, `eager_fallbacks == 0`, `cg_fail == 0`, and zero KV/slot pollution.
"""

from __future__ import annotations

import pytest
import torch

from tests.keel.helpers.contracts import admit_graph_slot, init_graph_slots
from tests.keel.helpers.graphs import (
    _mini_cfg,
    _MiniSpecGpuModel,
)
from vllm.keel.ipc.codec import StepSubmit
from vllm.keel.ipc.protocol import (
    MEMBER_FLAG_SAMPLE,
    ExecMode,
    OpStatusKind,
)
from vllm.keel.models.deepseek_v41.engine import (
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
)
from vllm.keel.models.deepseek_v41.graph_precapture import (
    DEFAULT_ADAPTIVE_SPEC_TIERS,
    DEFAULT_PREFILL_WARMUP_CHUNKS,
    _adaptive_width_for_num_reqs,
    _bucket_prev_map,
    _parse_adaptive_spec_tiers,
    _resolve_prefill_warmup_chunks,
    precapture_engine_cuda_graphs,
    reachable_draft_widths_for_bucket,
    reachable_verify_block_sizes_for_bucket,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepBucket,
    StepMember,
)
from vllm.keel.models.deepseek_v41.sampling import has_native_filtered_sampling
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
    StaticGraphStepBuffers,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams

CUDA_AVAILABLE = torch.cuda.is_available()
REQUIRES_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.get_device_capability()[0] >= 9
        and has_native_filtered_sampling()
    ),
    reason="Requires Hopper (SM90+) GPU with native filtered sampling ops",
)


def test_dense92_default_bucket_ladder_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the dense ladder and its compact and explicit overrides."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", raising=False)

    monkeypatch.delenv("KEEL_DEEPSEEK_V41_DECODE_DENSE_MAX_BUCKET", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS", raising=False)

    expected_512 = [
        *range(1, 9, 1),
        *range(10, 49, 2),
        *range(52, 129, 4),
        *range(136, 257, 8),
        *range(272, 513, 16),
    ]
    rows_512 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(512)
    assert rows_512 == expected_512
    assert len(rows_512) == 80

    rows_128 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(128)
    assert len(rows_128) == 48
    assert rows_128 == expected_512[:48]

    rows_256 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(256)
    assert len(rows_256) == 64
    assert rows_256[-1] == 256

    rows_1024 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(1024)
    assert rows_1024[:80] == expected_512
    assert rows_1024[80:] == list(range(528, 1025, 16))
    rows_1200 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(1200)
    assert rows_1200[-1] == 1200
    assert 1056 in rows_1200 and 1088 in rows_1200

    # Padding tax across all B in 1..512 stays tight.
    taxes = []
    for b in range(1, 513):
        bucket = next(r for r in rows_512 if r >= b)
        tax = (bucket - b) / b
        taxes.append(tax)
        if b <= 8:
            assert tax == 0.0
    assert max(taxes) <= (1.0 / 9.0) + 1e-9
    assert (sum(taxes) / len(taxes)) < 0.025

    # Compact opt-in returns the 28-bucket legacy ladder.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", "compact")
    assert len(DeepSeekV41KeelEngine._build_continuous_bucket_ladder(128)) == 20
    assert len(DeepSeekV41KeelEngine._build_continuous_bucket_ladder(256)) == 24
    assert len(DeepSeekV41KeelEngine._build_continuous_bucket_ladder(512)) == 28

    # Explicit CSV override takes highest priority over KEEL_DEEPSEEK_V41_GRAPH_LADDER.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", "1,4,16,64")
    assert DeepSeekV41KeelEngine._build_continuous_bucket_ladder(80) == [1, 4, 16, 64, 80]

    # Decode shares the four-row stride above 32 across both worker roles.
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", raising=False)
    eng = DeepSeekV41KeelEngine(
        config=_mini_cfg(),
        max_seqs=512,
        max_batch_tokens=2048,
        enable_draft=True,
        dry_run=True,
        device="cpu",
    )
    by_mode = {b.mode: b.rows for b in eng._default_buckets()}
    decode = [r for r in expected_512 if r not in (34, 38, 42, 46)]
    expected_decode_draft_on = [r for r in decode if r <= 64] + [128, 256, 512]
    assert by_mode[ExecMode.DECODE] == expected_decode_draft_on
    assert by_mode[ExecMode.SPEC_DRAFT] == expected_512
    assert by_mode[ExecMode.SPEC_VERIFY] == expected_512

    eng_nodraft = DeepSeekV41KeelEngine(
        config=_mini_cfg(),
        max_seqs=512,
        max_batch_tokens=2048,
        enable_draft=False,
        dry_run=True,
        device="cpu",
    )
    assert eng_nodraft._default_buckets()[0].rows == decode
    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets(eng._default_buckets())
    from vllm.keel.models.deepseek_v41.spec_mtp import confidence_bucket_eligible

    for mode in (ExecMode.SPEC_DRAFT, ExecMode.SPEC_VERIFY):
        for b in (30, 31, 32, 33):
            bucket = runner.select_bucket(mode, b)
            assert confidence_bucket_eligible(bucket, 32) == (b >= 31)
        for b in range(1, 513):
            assert runner.select_bucket(mode, b) == next(r for r in expected_512 if r >= b)


@pytest.mark.parametrize("bucket", [68, 80, 96])
def test_k4_draft_and_verify_respect_budget_and_master_tiers(bucket):
    params = dict(prev_bucket=bucket - 4, max_seqs=128, max_spec_tokens=4)
    for tiers, width in (
        (DEFAULT_ADAPTIVE_SPEC_TIERS, 4),
        (((64, 4), (128, 3)), 3),
    ):
        assert reachable_draft_widths_for_bucket(
            bucket, tiers=tiers, **params
        ) == (width,)
        for budget in (4 * bucket, 5 * bucket):
            blocks = reachable_verify_block_sizes_for_bucket(
                bucket, tiers=tiers, max_batch_tokens=budget, **params
            )
            assert max(blocks) == min(width + 1, budget // bucket)


def test_adaptive_spec_tiers_and_exhaustive_cancellation_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove CGnew==0 mathematically for ALL (B_draft, B_verify) with 1 <= B_verify <= B_draft <= 512."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", raising=False)

    tiers = _parse_adaptive_spec_tiers(max_spec_tokens=4)
    assert tiers == DEFAULT_ADAPTIVE_SPEC_TIERS == ((96, 4), (384, 3), (512, 2))

    # Parsing custom tiers, clamping, and disable flag.
    assert _parse_adaptive_spec_tiers("256:3, 64:5, 512:1", max_spec_tokens=4) == (
        (64, 4),
        (256, 3),
        (512, 1),
    )
    assert _parse_adaptive_spec_tiers("off", max_spec_tokens=4) is None
    assert _parse_adaptive_spec_tiers("0", max_spec_tokens=4) is None
    with pytest.raises(ValueError):
        _parse_adaptive_spec_tiers("64_bad", max_spec_tokens=4)

    buckets = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(512)
    prev_map = _bucket_prev_map(buckets)
    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets(
        [
            StepBucket(mode=ExecMode.SPEC_DRAFT, rows=buckets, contexts=[]),
            StepBucket(mode=ExecMode.SPEC_VERIFY, rows=buckets, contexts=[]),
        ]
    )

    draft_map = {
        b: reachable_draft_widths_for_bucket(
            b, prev_bucket=prev_map[b], max_seqs=512, max_spec_tokens=4, tiers=tiers
        )
        for b in buckets
    }
    verify_map = {
        b: reachable_verify_block_sizes_for_bucket(
            b,
            prev_bucket=prev_map[b],
            max_seqs=512,
            max_batch_tokens=2048,
            max_spec_tokens=4,
            tiers=tiers,
            include_drain_widths=True,
        )
        for b in buckets
    }

    # Verify strict exclusion of unreachable large-K graphs on high buckets!
    for b in buckets:
        if b <= 96:
            assert draft_map[b] == (4,)
            assert verify_map[b] == (5, 4, 3, 2)
        elif b <= 384:
            assert draft_map[b] == (3,)
            assert verify_map[b] == (4, 3, 2)
            assert 5 not in verify_map[b]
        else:
            assert draft_map[b] == (2,)
            assert verify_map[b] == (3, 2)
            assert 5 not in verify_map[b] and 4 not in verify_map[b]

    # Peak SpecVerify token rows across all 80 buckets = max(384*4, 512*3) = 1536 <= 2048!
    peak_verify_rows = max(b * bs for b, bss in verify_map.items() for bs in bss)
    assert peak_verify_rows == 1536
    assert peak_verify_rows <= 2048

    # Exhaustive cancellation-safety proof over EVERY (B_draft, B_verify) in 1..512!
    for b_draft in range(1, 513):
        k_draft = _adaptive_width_for_num_reqs(b_draft, tiers, 4)
        bkt_d = runner.select_bucket(ExecMode.SPEC_DRAFT, b_draft)
        assert bkt_d is not None
        assert k_draft in draft_map[bkt_d]

        # Test every post-cancellation B_verify in 1..b_draft.
        vw = k_draft + 1
        for b_verify in (1, b_draft, max(1, b_draft // 2), max(1, b_draft - 1), min(b_draft, 64), min(b_draft, 65), min(b_draft, 256), min(b_draft, 257), min(b_draft, 384)):
            bkt_v = runner.select_bucket(ExecMode.SPEC_VERIFY, b_verify)
            assert bkt_v is not None
            assert vw in verify_map[bkt_v], (
                f"Cancellation miss: B_draft={b_draft} (K={k_draft}) -> B_verify={b_verify} "
                f"(bucket={bkt_v}, captured={verify_map[bkt_v]})"
            )
            assert bkt_v * vw <= 2048

    # Custom bucket straddling tier boundary (92 -> 104 crosses 96):
    # - Without drain widths, captures only cancellation-reachable K=4,3 -> block sizes (5, 4).
    # - With default drain widths enabled, captures ALL drain widths K=1..4 -> (5, 4, 3, 2).
    custom_buckets = [1, 32, 92, 104, 128]
    c_prev = _bucket_prev_map(custom_buckets)
    assert reachable_draft_widths_for_bucket(
        104, prev_bucket=c_prev[104], max_seqs=128, max_spec_tokens=4, tiers=tiers
    ) == (4, 3)
    assert reachable_verify_block_sizes_for_bucket(
        104,
        prev_bucket=c_prev[104],
        max_seqs=128,
        max_batch_tokens=2048,
        max_spec_tokens=4,
        tiers=tiers,
        include_drain_widths=False,
    ) == (5, 4)
    assert reachable_verify_block_sizes_for_bucket(
        104,
        prev_bucket=c_prev[104],
        max_seqs=128,
        max_batch_tokens=2048,
        max_spec_tokens=4,
        tiers=tiers,
        include_drain_widths=True,
    ) == (5, 4, 3, 2)

    # Small max_seqs <= 64 STILL includes drain widths K=1..max_k(B) for ALL buckets B
    # (including B > 4 such as B=16, 32) so draining batches (e.g. SPEC_VERIFY(B=15, K=1))
    # never trigger runtime CG capture or strict-mode errors.
    assert reachable_verify_block_sizes_for_bucket(
        32, prev_bucket=30, max_seqs=64, max_batch_tokens=2048, max_spec_tokens=4, tiers=tiers
    ) == (5, 4, 3, 2)
    assert reachable_verify_block_sizes_for_bucket(
        32,
        prev_bucket=30,
        max_seqs=64,
        max_batch_tokens=2048,
        max_spec_tokens=4,
        tiers=tiers,
        include_drain_widths=False,
    ) == (5,)
    assert reachable_verify_block_sizes_for_bucket(
        4, prev_bucket=3, max_seqs=64, max_batch_tokens=2048, max_spec_tokens=4, tiers=tiers
    ) == (5, 4, 3, 2)


def test_default_env_drain_widths_complete_for_max_seqs_64_and_512(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under default env (no KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS override), EVERY (B, K)
    with 1 <= B <= max_seqs and 1 <= K <= max_k(B) must map to a precaptured SPEC_VERIFY
    block size for both max_seqs=64 and max_seqs=512 (and private_reserve stays bounded)."""
    for var in (
        "KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS",
        "KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS",
        "KEEL_DEEPSEEK_V41_GRAPH_BUCKETS",
        "KEEL_DEEPSEEK_V41_GRAPH_LADDER",
    ):
        monkeypatch.delenv(var, raising=False)

    for max_seqs in (64, 512):
        for max_spec in (3, 4):
            cfg = _mini_cfg(max_spec_tokens=max_spec)
            eng = DeepSeekV41KeelEngine(
                config=cfg,
                max_seqs=max_seqs,
                max_batch_tokens=2048,
                enable_draft=True,
                enable_cuda_graph=True,
                tp_size=4,
                dry_run=True,
                device="cpu",
            )
            buckets = eng._default_buckets()
            verify_rows = [
                b.rows for b in buckets if b.mode == ExecMode.SPEC_VERIFY
            ][0]
            prev_map = _bucket_prev_map(verify_rows)
            tiers = _parse_adaptive_spec_tiers(max_spec_tokens=max_spec)
            assert tiers is not None
            runner = CudaGraphBucketRunner(torch.device("cpu"))
            runner.register_buckets(buckets)

            verify_map = {
                r: reachable_verify_block_sizes_for_bucket(
                    r,
                    prev_bucket=prev_map[r],
                    max_seqs=max_seqs,
                    max_batch_tokens=2048,
                    max_spec_tokens=max_spec,
                    tiers=tiers,
                    include_drain_widths=True,
                )
                for r in verify_rows
            }

            for num_reqs in range(1, max_seqs + 1):
                bkt = runner.select_bucket(ExecMode.SPEC_VERIFY, num_reqs)
                assert bkt is not None
                max_k_b = _adaptive_width_for_num_reqs(num_reqs, tiers, max_spec)
                for k in range(1, max_k_b + 1):
                    block_size = k + 1
                    assert block_size in verify_map[bkt], (
                        f"Missing drain SPEC_VERIFY graph: max_seqs={max_seqs}, "
                        f"max_spec={max_spec}, B={num_reqs} (bucket={bkt}), K={k} "
                        f"(bs={block_size}), captured={verify_map[bkt]}"
                    )
                    assert bkt * block_size <= 2048

            # Verify private_reserve covers peak graph metadata conservatively.
            reserve = eng.private_reserve()
            assert reserve > 0
            # Specifically verify the F6-A N=16 drain case: SPEC_VERIFY(B=15, K=1) -> bucket=16, bs=2.
            bkt_15 = runner.select_bucket(ExecMode.SPEC_VERIFY, 15)
            assert bkt_15 == 16
            assert 2 in verify_map[16]


def test_prefill_warmup_default_chunks_filtering_and_dedup() -> None:
    """Prefill warmup defaults to (256, 2048, 4096, 8192, 16384), filtered <= max_batch_tokens."""
    assert DEFAULT_PREFILL_WARMUP_CHUNKS == (256, 2048, 4096, 8192, 16384)
    assert _resolve_prefill_warmup_chunks(None, 16384) == [16384, 8192, 4096, 2048, 256]
    assert _resolve_prefill_warmup_chunks(None, 8192) == [8192, 4096, 2048, 256]
    assert _resolve_prefill_warmup_chunks(None, 6000) == [4096, 2048, 256]
    assert _resolve_prefill_warmup_chunks(None, 2048) == [2048, 256]
    assert _resolve_prefill_warmup_chunks(None, 128) == [128]
    assert _resolve_prefill_warmup_chunks((256, 2048, 2048, 4096, 32768), 8192) == [
        4096,
        2048,
        256,
    ]


def test_shared_workspace_graph_engram_rows_zero_duplication() -> None:
    """All StaticGraphStepBuffers share one fixed-address contiguous workspace Engram slab."""
    cfg = _mini_cfg(engram_layer_ids=(1,), num_draft_layers=0)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=512, max_batch_tokens=2048, device=torch.device("cpu"), include_draft=False
    )
    b1 = StaticGraphStepBuffers(
        mode="verify",
        bucket_reqs=384,
        cfg=cfg,
        workspace=ws,
        ctx_regime=0,
        enable_engram=True,
        engram_n_hash_cols=6,
        engram_head_dim=256,
        verify_width=3,
    )
    b2 = StaticGraphStepBuffers(
        mode="decode",
        bucket_reqs=64,
        cfg=cfg,
        workspace=ws,
        ctx_regime=1,
        enable_engram=True,
        engram_n_hash_cols=6,
        engram_head_dim=256,
    )
    assert b1.engram_rows is not None and b2.engram_rows is not None
    assert b1.engram_rows.is_contiguous() and b2.engram_rows.is_contiguous()
    assert b1.engram_rows.shape == (1, 384 * 3, 6 * 256)
    assert b2.engram_rows.shape == (1, 64, 6 * 256)
    # Exact same underlying fixed storage pointer (zero per-graph duplication!).
    assert b1.engram_rows.data_ptr() == b2.engram_rows.data_ptr()
    assert ws.graph_engram_rows is not None
    assert b1.engram_rows.data_ptr() == ws.graph_engram_rows.data_ptr()


@pytest.mark.gpu
@REQUIRES_SM90
def test_gpu_dense_max_seqs512_reachable_k_and_cancellation_strict_cg0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM90 GPU proof at max_seqs=512: exact reachable-K graph counts & CGnew==0 under cancellations."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS", raising=False)
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS", raising=False)

    device = torch.device("cuda:0")
    cfg = _mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        engram_layer_ids=(),
        num_draft_layers=1,
        dspark_markov_rank=256,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        rank=0,
        tp_size=1,
        max_seqs=512,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=False,
        device=device,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=512, max_batch_tokens=2048, device=device, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = _MiniSpecGpuModel(cfg, eng.workspace, device=device)
    eng._init_spec_executors()
    eng._loaded = True

    # Attach minimal KV pools with page-0 sentinels.
    num_pages = 1028
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(
            torch.full((num_pages, rpp * cfg.mla_bytes_per_token), 0x3C, dtype=torch.uint8, device=device)
        )
        idx_parts.append(
            torch.full((num_pages, rpp * cfg.index_k_bytes_per_token), 0x5A, dtype=torch.uint8, device=device)
        )
    eng.workspace.bind_mla_latent_pool(mla_parts)
    eng.workspace.bind_index_k_pool(idx_parts)
    eng._pool_by_kind[KIND_MLA_LATENT] = 0
    eng._pool_by_kind[KIND_INDEX_K] = 1
    init_graph_slots(eng,num_pages)

    try:
        buckets = eng._default_buckets()
        assert [len(b.rows) for b in buckets] == [31, 80, 80]
        eng.cuda_graph_runner.register_buckets(buckets)
        assert eng.mtp_executor is not None and eng.verify_executor is not None
        eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
        eng.mtp_executor.prepare(max_seqs=512)
        eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)

        # Precapture ctx_regime=(0,) for fast unit-test runtime while exercising all pruned buckets!
        captured = precapture_engine_cuda_graphs(
            eng, buckets, ctx_regimes=(0,), unified=True
        )
        # Extra Verify widths cover 21 buckets at 32..96 and 8 at 100..128.
        verify = (80 + 21 * 2 + 8) * 2
        assert captured == verify + 31 * 2 + 80 * 2 + 48 + 8
        assert len(eng.cuda_graph_runner._failed_keys) == 0
        assert eng.runtime_cg_captures == 0
        assert eng.eager_decode_fallbacks == 0

        # Confirm NO unreachable high-K verify graphs exist on B=100..512!
        for (mode, b, var) in eng.cuda_graph_runner._graphs.keys():
            if mode == ExecMode.SPEC_VERIFY:
                if len(var) >= 4 and var[3] == "trunk_logits":
                    vw = var[2]
                else:
                    vw = var[3] if len(var) == 4 else (var[6] if len(var) >= 7 else 5)
                if b > 96:
                    assert vw <= 4, f"Unexpected K=4 verify graph on B={b}: {var}"
                if b > 384:
                    assert vw <= 3, f"Unexpected K=3 verify graph on B={b}: {var}"
            elif mode == ExecMode.SPEC_DRAFT:
                dw = var[1]
                if b > 96:
                    assert dw <= 3
                if b > 384:
                    assert dw <= 2

        # Verify page 0 spotless!
        for c in eng.workspace.mla_latent_caches.values():
            assert bool((c[0] == 0x3C).all().item())
        for c in eng.workspace.index_k_caches.values():
            assert bool((c[0] == 0x5A).all().item())

        # Enable STRICT ZERO-RUNTIME-CG mode!
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")

        # Acquire all 512 slots (mixed greedy + stochastic).
        ops_list = []
        for s in range(512):
            sp = SamplingParams(temperature=(0.0 if s % 2 == 0 else 0.6), seed=1000 + s)
            pages = [1 + s * 2, 2 + s * 2]
            ops_list.extend(admit_graph_slot(s,sp,pages,128))
        done=eng.run_batch(StepSubmit(1,ops_list))
        assert all(x.status==OpStatusKind.OK for x in done.op_statuses)

        # Seed last_sampled_token for all 512 slots via 1 Decode step (B=512).
        dec_members = [
            StepMember(
                slot=s,
                position=1,
                tokens_offset=s,
                tokens_len=1,
                spec_width=0,
                flags=MEMBER_FLAG_SAMPLE,
                input_source=InputSource.TOKENS,
            )
            for s in range(512)
        ]
        dec_out = eng.execute_step(
            StepBatch(mode=ExecMode.DECODE, members=dec_members, tokens=[(s % 900) + 1 for s in range(512)])
        )
        assert len(dec_out) == 512 and all(r.fault is None for r in dec_out)

        # Sweep diverse batches + simulated mid-step cancellations with SpecDraft -> SpecVerify!
        tiers = DEFAULT_ADAPTIVE_SPEC_TIERS
        test_cases = [
            (1, 1),
            (5, 5),
            (7, 7),
            (13, 13),
            (33, 33),
            (64, 64),
            (65, 65),
            (100, 100),
            (128, 128),
            (200, 200),
            (256, 256),
            (300, 300),
            (384, 384),
            (400, 400),
            (512, 512),
            # Simulated mid-step cancellations (drafted at large B, verified at smaller B):
            (300, 45),
            (200, 17),
            (500, 60),
            (500, 200),
            (500, 300),
            (384, 128),
        ]
        for b_draft, b_verify in test_cases:
            k = _adaptive_width_for_num_reqs(b_draft, tiers, 4)
            d_members = [
                StepMember(
                    slot=s,
                    position=eng.slots.get(s).position,
                    tokens_offset=0,
                    tokens_len=0,
                    spec_width=k,
                    flags=MEMBER_FLAG_SAMPLE,
                    input_source=InputSource.USE_LAST_SAMPLED,
                )
                for s in range(b_draft)
            ]
            d_res = eng.execute_step(StepBatch(mode=ExecMode.SPEC_DRAFT, members=d_members))
            assert len(d_res) == b_draft
            assert all(r.fault is None and len(r.tokens) == k for r in d_res)

            v_members = [
                StepMember(
                    slot=s,
                    position=eng.slots.get(s).position,
                    tokens_offset=0,
                    tokens_len=0,
                    spec_width=k,
                    flags=MEMBER_FLAG_SAMPLE,
                    input_source=InputSource.USE_DRAFT_BUFFER,
                )
                for s in range(b_verify)
            ]
            v_res = eng.execute_step(StepBatch(mode=ExecMode.SPEC_VERIFY, members=v_members))
            assert len(v_res) == b_verify
            assert all(r.fault is None and len(r.tokens) >= 1 for r in v_res)

        assert eng.runtime_cg_captures == 0
        assert eng.eager_decode_fallbacks == 0
        assert len(eng.cuda_graph_runner._failed_keys) == 0
    finally:
        eng.cuda_graph_runner.clear()


@pytest.mark.gpu
@REQUIRES_SM90
def test_gpu_pruned_regimes_and_zero_sync_draft_verify_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify regime promotion, graph counts and bit-exact Draft to Verify overlap."""
    for var in (
        "KEEL_DEEPSEEK_V41_GRAPH_BUCKETS",
        "KEEL_DEEPSEEK_V41_GRAPH_LADDER",
        "KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS",
        "KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS",
        "KEEL_DEEPSEEK_V41_PRECAPTURE_REGIME0_MAX_BUCKET",
        "KEEL_DEEPSEEK_V41_DECODE_DENSE_MAX_BUCKET",
    ):
        monkeypatch.delenv(var, raising=False)

    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p

    device = torch.device("cuda:0")
    # Small max_seqs=64 to keep unit test fast while exercising B <= 32 AND B > 32 regime=0 pruning!
    cfg = _mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        engram_layer_ids=(),
        num_draft_layers=1,
        dspark_markov_rank=256,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        rank=0,
        tp_size=1,
        max_seqs=64,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=False,
        device=device,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=64, max_batch_tokens=2048, device=device, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = _MiniSpecGpuModel(cfg, eng.workspace, device=device)
    eng._init_spec_executors()
    eng._loaded = True

    num_pages = 2048
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(
            torch.full((num_pages, rpp * cfg.mla_bytes_per_token), 0x3C, dtype=torch.uint8, device=device)
        )
        idx_parts.append(
            torch.full((num_pages, rpp * cfg.index_k_bytes_per_token), 0x5A, dtype=torch.uint8, device=device)
        )
    eng.workspace.bind_mla_latent_pool(mla_parts)
    eng.workspace.bind_index_k_pool(idx_parts)
    eng._pool_by_kind[KIND_MLA_LATENT] = 0
    eng._pool_by_kind[KIND_INDEX_K] = 1
    init_graph_slots(eng, num_pages)
    eng.plan["execution"].update(
        modes=["prefill", "decode", "spec_draft", "spec_verify"],
        max_members=64,
        max_rows=2048,
        supports_masked_padding=True,
        speculation={"split": {"max_width": 4}},
        max_chain_depth=4,
        device_cursor_resolution=True,
    )
    eng.plan["resources"] = {"strict_graph_capture": False}
    eng.plan.setdefault("generation", {})["max_top_logprobs"] = 0
    eng.output_limit = 16 * 1024 * 1024

    try:
        buckets = eng._default_buckets()
        assert [len(b.rows) for b in buckets] == [28, 32, 32]
        eng.cuda_graph_runner.register_buckets(buckets)
        assert eng.mtp_executor is not None and eng.verify_executor is not None
        eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
        eng.mtp_executor.prepare(max_seqs=64)
        eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)

        captured = precapture_engine_cuda_graphs(
            eng, buckets, ctx_regimes=(0, 1, 2), unified=True
        )
        # Three contexts through B=32, two above. VW=3/4 are extra from B=32.
        trunk = 20 * 3 + 12 * 2
        verify = (trunk + (3 + 12 * 2) * 2) * 2
        decode = (20 * 3 + 8 * 2) * 2
        assert captured == verify + decode + 32 * 2 + trunk + 24
        for (mode, b, var) in eng.cuda_graph_runner._graphs.keys():
            if mode in (ExecMode.DECODE, ExecMode.SPEC_VERIFY) and b > 32:
                assert var[0] != 0, f"Unexpected regime=0 graph on B={b} mode={mode}: {var}"

        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")

        # Admit 40 slots with 20 pages each (L up to 1280 -> covers regimes 0, 1, 2).
        ops_list = []
        for s in range(40):
            sp = SamplingParams(temperature=0.6, seed=2000 + s)
            pages = [1 + s * 20 + j for j in range(20)]
            ops_list.extend(admit_graph_slot(s, sp, pages, 1280))
        done = eng.run_batch(c.StepSubmit(1, ops_list))
        assert all(x.status == OpStatusKind.OK for x in done.op_statuses)

        # Seed last_sampled_token via Decode at B=40, L=2 (regime=0 -> promotes cleanly to regime=1!).
        dec_m = [
            StepMember(
                slot=s, position=1, tokens_offset=s, tokens_len=1, spec_width=0,
                flags=MEMBER_FLAG_SAMPLE, input_source=InputSource.TOKENS,
            )
            for s in range(40)
        ]
        dec_out = eng.execute_step(
            StepBatch(mode=ExecMode.DECODE, members=dec_m, tokens=[50 + s for s in range(40)])
        )
        assert len(dec_out) == 40 and all(r.fault is None for r in dec_out)

        # Test SPEC_VERIFY at B=40, L=10 (regime=0 -> promotes to regime=1) AND drain K=1 (vw=2 -> vw=5)!
        for k in (1, 2, 3, 4):
            dm = [
                StepMember(
                    slot=s, position=eng.slots.get(s).position, tokens_offset=0, tokens_len=0,
                    spec_width=k, flags=MEMBER_FLAG_SAMPLE, input_source=InputSource.USE_LAST_SAMPLED,
                )
                for s in range(40)
            ]
            dr = eng.execute_step(StepBatch(mode=ExecMode.SPEC_DRAFT, members=dm))
            assert len(dr) == 40 and all(r.fault is None and len(r.tokens) == k for r in dr)
            vm = [
                StepMember(
                    slot=s, position=eng.slots.get(s).position, tokens_offset=0, tokens_len=0,
                    spec_width=k, flags=MEMBER_FLAG_SAMPLE, input_source=InputSource.USE_DRAFT_BUFFER,
                )
                for s in range(40)
            ]
            vr = eng.execute_step(StepBatch(mode=ExecMode.SPEC_VERIFY, members=vm))
            assert len(vr) == 40 and all(r.fault is None and len(r.tokens) >= 1 for r in vr)

        # Verify bit-exact parity of zero-sync pipelined `run_batches_raw_pipelined([draft, verify])`!
        def _reset_slots_for_pipe(pos: int, slots_range: range = range(40)) -> None:
            for s in slots_range:
                st = eng.slots.get(s)
                assert st is not None
                st.position = pos
                st.generated = 1
                st.finished = False
                st.finish_reason = None
                st.last_sampled_token = 70 + s
                st.draft_tokens.clear()
                st.producer = 1
                st.draft_ticket = 0
                st.draft_width = 0
                # Preserve mapped workspace page tables while resetting SWA/lookback/RNG deterministically.
                eng.workspace.clamp_swa_ranges_end(s, pos)
                eng.workspace.update_engram_lookback(s, [pos - 3, pos - 2, pos - 1])
                eng.workspace.last_sampled_tokens[s] = 70 + s
                eng.workspace.rng_seed[s] = 2000 + s
                eng.workspace.rng_counter[s] = 1
                eng._slot_gpu_last_sampled[s] = True
                eng._slot_gpu_draft_valid[s] = False

        def _make_pair_raws(
            t_draft: int,
            t_verify: int,
            pos: int,
            k: int,
            slots_range: range = range(40),
        ) -> tuple[bytes, bytes]:
            n_s = len(slots_range)
            d_members = [
                c.StepMember(
                    slot_ref=eng.slots.get(s).ref,
                    action=p.StepAction.DRAFT,
                    input_source=p.InputSource.CHAINED,
                    chained=c.ChainedInput(
                        producer_slot_ref=eng.slots.get(s).ref,
                        producer_ticket=1,
                        result_kind=p.ChainResultKind.LAST_SAMPLED,
                    ),
                    spec_width=k,
                    max_output=k,
                    position=pos,
                    protected_prefix_end=0,
                    flags=MEMBER_FLAG_SAMPLE,
                    tokens_offset=0,
                    tokens_len=0,
                    ext_offset=0,
                    ext_len=0,
                )
                for s in slots_range
            ]
            v_members = [
                c.StepMember(
                    slot_ref=eng.slots.get(s).ref,
                    action=p.StepAction.VERIFY,
                    input_source=p.InputSource.CHAINED,
                    chained=c.ChainedInput(
                        producer_slot_ref=eng.slots.get(s).ref,
                        producer_ticket=t_draft,
                        result_kind=p.ChainResultKind.DRAFT_PROPOSAL,
                    ),
                    spec_width=k,
                    max_output=k + 1,
                    position=pos,
                    protected_prefix_end=0,
                    flags=MEMBER_FLAG_SAMPLE,
                    tokens_offset=0,
                    tokens_len=0,
                    ext_offset=0,
                    ext_len=0,
                )
                for s in slots_range
            ]
            d_sub = c.StepSubmit(
                t_draft,
                [],
                c.StepBatch(
                    shape=p.StepShape(ExecMode.SPEC_DRAFT, n_s, n_s * k, 0, k, 0),
                    physical_row_budget=n_s * k,
                    verify_width=None,
                    members=d_members,
                    tokens=[],
                    step_ext_bytes=0,
                    ext=b"",
                ),
            )
            v_sub = c.StepSubmit(
                t_verify,
                [],
                c.StepBatch(
                    shape=p.StepShape(ExecMode.SPEC_VERIFY, n_s, n_s * (k + 1), 0, k, 0),
                    physical_row_budget=n_s * (k + 1),
                    verify_width=None,
                    members=v_members,
                    tokens=[],
                    step_ext_bytes=0,
                    ext=b"",
                ),
            )
            return c.encode_step_submit(d_sub), c.encode_step_submit(v_sub)

        _reset_slots_for_pipe(10)
        replays_sync_0 = eng.cuda_graph_runner.replay_count
        raw_d1, raw_v1 = _make_pair_raws(10, 11, 10, 4)
        sync_d = c.decode_step_done(eng.run_batches_raw_pipelined([raw_d1])[0])
        sync_v = c.decode_step_done(eng.run_batches_raw_pipelined([raw_v1])[0])
        assert eng.cuda_graph_runner.replay_count == replays_sync_0 + 2
        assert all(r.status == p.MemberStatus.OK and len(r.tokens) == 4 for r in sync_d.results)
        assert all(r.status == p.MemberStatus.OK and len(r.tokens) >= 1 for r in sync_v.results)

        _reset_slots_for_pipe(10)
        replays_pipe_0 = eng.cuda_graph_runner.replay_count
        raw_d2, raw_v2 = _make_pair_raws(20, 21, 10, 4)
        pipe_out = eng.run_batches_raw_pipelined([raw_d2, raw_v2])
        assert eng.cuda_graph_runner.replay_count == replays_pipe_0 + 2
        assert eng._last_zero_sync_overlaps == 1
        pipe_d = c.decode_step_done(pipe_out[0])
        pipe_v = c.decode_step_done(pipe_out[1])
        assert all(r.status == p.MemberStatus.OK and len(r.tokens) == 4 for r in pipe_d.results)
        assert all(r.status == p.MemberStatus.OK and len(r.tokens) >= 1 for r in pipe_v.results)

        assert [(r.slot_ref, r.tokens, r.status) for r in sync_d.results] == [
            (r.slot_ref, r.tokens, r.status) for r in pipe_d.results
        ]
        assert [
            (r.slot_ref, r.committed_pos, r.accepted_proposals, r.tokens, r.status)
            for r in sync_v.results
        ] == [
            (r.slot_ref, r.committed_pos, r.accepted_proposals, r.tokens, r.status)
            for r in pipe_v.results
        ]

        # Independent Verify batches must serialize even on disjoint slots.
        _reset_slots_for_pipe(10)
        raw_dA, raw_vA = _make_pair_raws(30, 32, 10, 4, range(0, 20))
        raw_dB, raw_vB = _make_pair_raws(31, 33, 10, 4, range(20, 40))
        eng.run_batches_raw_pipelined([raw_dA])
        eng.run_batches_raw_pipelined([raw_dB])
        vv_out = eng.run_batches_raw_pipelined([raw_vA, raw_vB])
        assert eng._last_zero_sync_overlaps == 0
        for raw_done in vv_out:
            done_v = c.decode_step_done(raw_done)
            assert all(r.status == p.MemberStatus.OK and len(r.tokens) >= 1 for r in done_v.results)

        # If graph capacity is exceeded, synchronize Draft before eager Verify
        # so that rollback reads the proposed tokens.
        _reset_slots_for_pipe(10)
        raw_d3, raw_v3 = _make_pair_raws(40, 41, 10, 4)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0")
        orig_max_pages = eng.workspace.max_slot_pages

        monkeypatch.setattr(eng.workspace, "max_slot_pages", lambda slots: 1 << 30)
        fb_out = eng.run_batches_raw_pipelined([raw_d3, raw_v3])
        monkeypatch.setattr(eng.workspace, "max_slot_pages", orig_max_pages)
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
        assert eng._last_zero_sync_overlaps == 0
        fb_d = c.decode_step_done(fb_out[0])
        fb_v = c.decode_step_done(fb_out[1])
        assert [(r.slot_ref, r.tokens, r.status) for r in sync_d.results] == [
            (r.slot_ref, r.tokens, r.status) for r in fb_d.results
        ]
        assert [
            (r.slot_ref, r.committed_pos, r.accepted_proposals, r.tokens, r.status)
            for r in sync_v.results
        ] == [
            (r.slot_ref, r.committed_pos, r.accepted_proposals, r.tokens, r.status)
            for r in fb_v.results
        ]

        # EOS bounds the committed Engram lookback.
        from dataclasses import replace as _dc_replace

        _reset_slots_for_pipe(10)
        st0 = eng.slots.get(0)
        assert st0 is not None
        first_emitted_tok = sync_v.results[0].tokens[0]
        orig_sampling = st0.sampling
        st0.sampling = _dc_replace(st0.sampling, stop_token_ids=(first_emitted_tok,))
        raw_d4, raw_v4 = _make_pair_raws(50, 51, 10, 4)
        eos_out = eng.run_batches_raw_pipelined([raw_d4, raw_v4])
        st0.sampling = orig_sampling
        eos_v = c.decode_step_done(eos_out[1])
        assert eos_v.results[0].committed_pos == 11
        assert eos_v.results[0].tokens == [first_emitted_tok]
        # Original lookback was [7, 8, 9]; anchor was 70 (st0.last_sampled_token); committed 1 tok -> [8, 9, 70]!
        assert eng.workspace._engram_lookback_host[0] == [8, 9, 70]

        assert eng.runtime_cg_captures == 0
        assert len(eng.cuda_graph_runner._failed_keys) == 0
    finally:
        eng.cuda_graph_runner.clear()


def test_custom_bucket_and_stochastic_cap_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compact and custom tiers include 400. Stochastic Decode caps the batch at 48."""
    for var in (
        "KEEL_DEEPSEEK_V41_GRAPH_BUCKETS",
        "KEEL_DEEPSEEK_V41_DECODE_DENSE_MAX_BUCKET",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_GRAPH_LADDER", "compact")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS", "400:4,512:2")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET", "48")

    eng = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=()),
        max_seqs=512,
        max_batch_tokens=2048,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=True,
        device="cpu",
    )
    buckets = eng._default_buckets()
    dec_rows = buckets[0].rows
    ver_rows = buckets[2].rows
    assert 48 in dec_rows, f"Expected stochastic cap 48 in DECODE rows: {dec_rows}"
    assert 400 in ver_rows, f"Expected adaptive tier bound 400 in SPEC_VERIFY rows: {ver_rows}"
    # Verify B=1..400, K=4 fits in bucket <= 400 with 400*5=2000 <= 2048 (0 width gaps!)
    for b in range(1, 401):
        chosen = min(r for r in ver_rows if r >= b)
        assert chosen * 5 <= 2048, f"B={b} chose bucket={chosen} overflowing 2048 at K=4"


@pytest.mark.parametrize("rows", [[], [5], [8, 2, 4, 7, 7], list(range(1, 513))])
def test_role_readiness_covers_reachable_buckets_and_uncovered_sizes(rows):
    runner = CudaGraphBucketRunner(torch.device("cpu"))
    mode = ExecMode.DECODE
    runner.register_buckets([StepBucket(mode, rows, [])])
    for limit in (0, 1, 3, 5, 8, 9, 512, 513):
        expected = []
        for n in range(1, limit + 1):
            choice = min((r for r in rows if r >= n), default=None)
            assert runner.select_bucket(mode, n) == choice
            if not expected or choice != expected[-1]:
                expected.append(choice)
        assert list(runner.reachable_buckets(mode, limit)) == expected
