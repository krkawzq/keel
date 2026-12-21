# SPDX-License-Identifier: Apache-2.0
"""Graph replay, bucket selection and eager fallback policy."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from tests.keel.helpers.constraints import NameManager, names
from tests.keel.helpers.contracts import admit_graph_slot, init_graph_slots
from tests.keel.helpers.replay import (
    _mini_cfg,
)
from vllm.keel.ipc.codec import StepSubmit
from vllm.keel.ipc.protocol import (
    MEMBER_FLAG_SAMPLE,
    ExecMode,
    OpStatusKind,
    PreparePurpose,
)
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.engine import (
    _UNIFIED_BANNED_CAP,
    _UNIFIED_BANNED_PAD_LEN,
    _UNIFIED_EMPTY_BANNED,
    _UNIFIED_FILTER_MIN_P,
    CudaGraphBucketRunner,
    DeepSeekV41KeelEngine,
    _UnifiedSlotStateProxy,
    _unify_banned_tuple,
    _unify_draft_slot_states,
)
from vllm.keel.models.deepseek_v41.graph_precapture import (
    precapture_engine_cuda_graphs,
    prefill_warmup_enabled,
    warmup_prefill_kernels,
)
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepBucket,
    StepEngramRef,
    StepMember,
)
from vllm.keel.models.deepseek_v41.sampling import (
    BANNED_CAPS,
    banned_capacity,
    has_native_filtered_sampling,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

CUDA_AVAILABLE = torch.cuda.is_available()
REQUIRES_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.get_device_capability()[0] >= 9
        and has_native_filtered_sampling()
    ),
    reason="Requires Hopper (SM90+) GPU with native filtered sampling ops",
)


def test_compact_bucket_ladder_and_intermediate_mapping() -> None:
    """Default dense ladder (48/64/80) and compact opt-in (20/24/28) map every B cleanly."""
    with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_GRAPH_LADDER": "compact"}):
        rows_128 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(128)
        assert rows_128 == [
            1, 2, 3, 4, 6, 8,
            12, 16, 20, 24, 28, 32,
            40, 48, 56, 64,
            80, 96, 112, 128,
        ]
        assert len(rows_128) == 20

        rows_256 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(256)
        assert len(rows_256) == 24
        assert rows_256[-4:] == [160, 192, 224, 256]

        rows_512 = DeepSeekV41KeelEngine._build_continuous_bucket_ladder(512)
        assert len(rows_512) == 28
        assert rows_512[-4:] == [320, 384, 448, 512]

    ladder = DeepSeekV41KeelEngine._build_continuous_bucket_ladder
    assert [len(ladder(n)) for n in (128, 256, 512)] == [48, 64, 80]
    assert ladder(264)[-2:] == [256, 264]
    assert ladder(512)[-16:] == list(range(272, 513, 16))

    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets([StepBucket(mode=ExecMode.DECODE, rows=rows_128, contexts=[])])
    expected_map = {
        1: 1, 3: 3, 5: 6, 7: 8, 13: 16, 17: 20, 30: 32, 31: 32,
        33: 40, 35: 40, 63: 64, 81: 96, 85: 96, 106: 112,
        125: 128, 126: 128, 127: 128, 128: 128,
    }
    for b, exp in expected_map.items():
        assert runner.select_bucket(ExecMode.DECODE, b) == exp

    with mock.patch.dict(os.environ, {"KEEL_DEEPSEEK_V41_GRAPH_BUCKETS": "1,4,16,64"}):
        assert DeepSeekV41KeelEngine._build_continuous_bucket_ladder(80) == [1, 4, 16, 64, 80]


def test_engram_async_worker_capability_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """`engram_async_worker` auto-advertises when Engram Record272 (head_dim=256) is supported."""
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", raising=False)

    # Record272-compatible Engram (head_dim=256) -> auto-on.
    eng_on = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=(1,), engram_head_dim=256),
        dry_run=True,
        device="cpu",
    )
    eng_on.load_weights()
    def features(eng):
        return [d["name"] for d in eng.offer([1]*16)["extensions"]]
    caps_on = eng_on.offer([1]*16)
    assert caps_on["execution_options"][0]["supports_masked_padding"]
    assert "engram_async_worker" in features(eng_on)

    # Non-256 head_dim -> off by default.
    eng_wrong_hd = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=(1,), engram_head_dim=64),
        dry_run=True,
        device="cpu",
    )
    eng_wrong_hd.load_weights()
    assert "engram_async_worker" not in features(eng_wrong_hd)

    # No Engram layers -> off by default.
    eng_no_engram = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=()),
        dry_run=True,
        device="cpu",
    )
    eng_no_engram.load_weights()
    assert "engram_async_worker" not in features(eng_no_engram)

    # Explicit env disable overrides auto-on.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", "0")
    assert "engram_async_worker" not in features(eng_on)

    # Explicit env enable overrides auto-off.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ENGRAM_ASYNC_WORKER", "1")
    assert "engram_async_worker" in features(eng_no_engram)


def test_unified_dispatch_helpers_and_float32_exactness() -> None:
    """Verify unified banned-token padding, float64->float32 min_p sentinel, and proxy immutability."""
    assert _UNIFIED_BANNED_CAP == BANNED_CAPS[-1] == 2048
    assert len(_UNIFIED_EMPTY_BANNED) == _UNIFIED_BANNED_PAD_LEN
    assert banned_capacity(len(_UNIFIED_EMPTY_BANNED)) == _UNIFIED_BANNED_CAP
    assert all(x == -1 for x in _UNIFIED_EMPTY_BANNED)

    # Empty -> canonical interned tuple; short -> padded & cached; >=257 -> untouched.
    assert _unify_banned_tuple(()) is _UNIFIED_EMPTY_BANNED
    short = (10, 20, 30)
    padded_a = _unify_banned_tuple(short)
    padded_b = _unify_banned_tuple(short)
    assert padded_a is padded_b
    assert len(padded_a) == _UNIFIED_BANNED_PAD_LEN
    assert padded_a[:3] == short
    assert all(x == -1 for x in padded_a[3:])
    assert banned_capacity(len(padded_a)) == _UNIFIED_BANNED_CAP

    long_bt = tuple(range(1, 1273))
    assert _unify_banned_tuple(long_bt) is long_bt

    # Python float64 sentinel triggers any_filtered_cand in Python yet rounds to exact 0.0f in fp32!
    assert 0.0 < _UNIFIED_FILTER_MIN_P < 1.0
    assert float(torch.tensor(_UNIFIED_FILTER_MIN_P, dtype=torch.float32).item()) == 0.0

    # Proxy leaves original SlotState completely untouched.
    orig = SlotState(slot=3, sampling=SamplingParams(temperature=0.6), max_new_tokens=32)
    proxy = _UnifiedSlotStateProxy(
        orig, banned_tokens=_UNIFIED_EMPTY_BANNED, min_p=_UNIFIED_FILTER_MIN_P
    )
    assert orig.banned_tokens == ()
    assert orig.min_p == 0.0
    assert proxy.banned_tokens is _UNIFIED_EMPTY_BANNED
    assert proxy.min_p == _UNIFIED_FILTER_MIN_P
    assert proxy.slot == 3
    assert proxy.max_new_tokens == 32

    # _unify_draft_slot_states fast-paths already-large uniform deny lists with zero wrapping.
    st_large = [
        SlotState(slot=i, sampling=SamplingParams(), max_new_tokens=16, banned_tokens=long_bt)
        for i in range(4)
    ]
    assert _unify_draft_slot_states(st_large) is st_large


def test_strict_no_runtime_cg_telemetry_and_enforcement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict env raises on runtime capture or eager fallback while precapture_scope succeeds."""
    runner = CudaGraphBucketRunner(torch.device("cuda:0" if CUDA_AVAILABLE else "cpu"))
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_DRAFT, rows=[1, 4, 8], contexts=[])])
    # Populate a fake captured draft graph at width=4 to verify find_captured_draft_width.
    runner._graphs[(ExecMode.SPEC_DRAFT, 4, (True, 4, True, 2048))] = mock.MagicMock()
    assert runner.find_captured_draft_width(4, True, 1, 4, banned_cap=2048) == 4
    assert runner.find_captured_draft_width(4, True, 4, 4, banned_cap=2048) == 4
    assert runner.find_captured_draft_width(4, False, 1, 4, banned_cap=2048) is None

    # Non-strict mode tracks eager_decode_fallbacks without raising.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0")
    runner.record_eager_fallback(ExecMode.DECODE, 5, "test_fallback")
    assert runner.eager_decode_fallbacks == 1
    assert runner.eager_fallback_events[-1]["reason"] == "test_fallback"

    # Strict mode raises immediately on both eager fallback and runtime capture attempt.
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    with pytest.raises(RuntimeError, match="KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG"):
        runner.record_eager_fallback(ExecMode.DECODE, 5, "forbidden")

    with pytest.raises(RuntimeError, match="KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG"):
        runner.try_capture_bucket(ExecMode.DECODE, 4, lambda: None, variant=(0, False))

    # Inside precapture_scope(), strict mode does NOT block capture.
    with runner.precapture_scope():
        assert runner._precapturing is True
        runner.record_eager_fallback(ExecMode.DECODE, 4, "allowed_in_precapture")
    assert runner._precapturing is False


def test_prepare_prefill_purpose_and_workspace_stats_telemetry() -> None:
    """`prepare(purpose='fresh')` and `ext_call('workspace_stats')` expose telemetry."""
    cfg = _mini_cfg(engram_layer_ids=(1,), engram_head_dim=256)
    eng = DeepSeekV41KeelEngine(config=cfg, dry_run=True, device="cpu", max_seqs=16)
    eng.load_weights()
    eng._pool_by_kind[KIND_MLA_LATENT] = 0
    eng._pool_by_kind[KIND_INDEX_K] = 1

    eng.plan={"roles":["produce"]}
    res = eng.prepare(purpose="fresh")
    assert res.report is not None
    assert res.report.purpose == PreparePurpose.FRESH
    assert res.report.preserved_kv is True
    assert eng._last_capture_audit["roles"] == ["produce"]
    assert eng.runtime_cg_captures == 0
    assert eng.eager_decode_fallbacks == 0

    stats, fds = eng.ext_call("workspace_stats", {}, [])
    assert fds == []
    assert stats["runtime_cg_captures"] == 0
    assert stats["eager_decode_fallbacks"] == 0
    assert stats["precapture_cg_captures"] == 0
    assert stats["runtime_cg_capture_keys"] == []
    assert prefill_warmup_enabled() is True


class _MiniUnifiedGpuModel(torch.nn.Module):
    """Lightweight deterministic GPU model supporting unified DECODE + SPEC_VERIFY + PREFILL CG."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        ws: DeepSeekV41Workspace,
        *,
        enable_engram: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.workspace = ws
        self.device = device
        g = torch.Generator(device=device)
        g.manual_seed(20261213)
        self._embed = torch.randn(
            (cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g
        ) * 0.1
        self._lm_w = torch.randn(
            (cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device, generator=g
        ) * 0.25
        self.lm_head = SimpleNamespace(weight=self._lm_w)
        self._native_bf16_lm_head_weight = self._lm_w
        self.engram = _MiniEngramCtrl(cfg, enabled=enable_engram, device=device)
        self.draft = None
        self.mla_backend = None

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: object,
        *,
        engram_ref: object = None,
        engram_staging: object = None,
        static_engram_inputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        member_media_spans: object = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (step_meta, engram_ref, engram_staging, member_media_spans, capture_dspark_aux, apply_final_norm)
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.001).unsqueeze(-1).to(torch.bfloat16)
        h = self._embed.index_select(0, ids) + pos_f
        if static_engram_inputs is not None and self.engram.enabled:
            rows, mask = static_engram_inputs
            # Bit-exact mask==False no-op matching `_fused_engram_post_wkv_kernel`.
            delta = rows[0, : h.shape[0], : h.shape[1]] * mask[: h.shape[0]].to(torch.bfloat16).unsqueeze(-1)
            h = h + delta
        return h, None

    def compute_sharded_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.matmul(hidden.float(), self._lm_w.float().t())

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_sharded_logits_from_hidden(hidden)

    def compute_sharded_greedy_argmax_from_hidden(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_sharded_logits_from_hidden(hidden)
        vals, ids = logits.max(dim=-1)
        return vals.contiguous(), (ids.to(torch.int32) + int(vocab_begin)).contiguous()

    def compute_sharded_greedy_argmax(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compute_sharded_greedy_argmax_from_hidden(hidden, vocab_begin=vocab_begin)


class _MiniEngramCtrl:
    """Minimal GPU Engram controller exercising static-buffer copy + zero-token fast path."""

    def __init__(self, cfg: DeepSeekV41Config, *, enabled: bool, device: torch.device) -> None:
        self.enabled = bool(enabled)
        self.device = device
        self.n_hash_cols = 2
        self.head_dim = 256
        self.layers: tuple[object, ...] = ()

    def copy_into_static_buffers(
        self,
        engram_ref: StepEngramRef,
        staging: object,
        static_rows: torch.Tensor,
        static_mask: torch.Tensor | None,
        *,
        num_reqs: int,
        row_indices: object = None,
    ) -> None:
        _ = (staging, row_indices)
        if engram_ref.num_tokens == 0 or num_reqs <= 0:
            if static_mask is not None:
                static_mask.zero_()
            return
        static_rows[:, :num_reqs].fill_(0.05)
        if num_reqs < static_rows.shape[1]:
            static_rows[:, num_reqs:].zero_()
        if static_mask is not None:
            static_mask[:num_reqs].fill_(True)
            if num_reqs < static_mask.shape[0]:
                static_mask[num_reqs:].zero_()


@pytest.mark.gpu
@REQUIRES_SM90
def test_gpu_unified_precapture_zero_runtime_cg_and_padded_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end SM90 GPU proof: `CGnew == 0`, `eager == 0`, strict mode, padded parity, zero pollution."""
    device = torch.device("cuda:0")
    cfg = _mini_cfg(vocab_size=1024, hidden_size=256, engram_layer_ids=(1,), num_draft_layers=0)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        rank=0,
        tp_size=1,
        max_seqs=32,
        max_batch_tokens=2048,
        page_tokens=64,
        enable_draft=False,
        enable_cuda_graph=True,
        dry_run=False,
        device=device,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=32, max_batch_tokens=2048, device=device, include_draft=False
    )
    from vllm.keel.models.deepseek_v41.step_context import (
        DeepSeekV41StepMetadataBuilder,
    )

    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = _MiniUnifiedGpuModel(cfg, eng.workspace, enable_engram=True, device=device)
    eng._init_spec_executors()
    eng._loaded = True

    # Attach dummy KV pools with known sentinel on page 0 to assert zero precapture mutation.
    num_pages = 128
    mla_parts = []
    idx_parts = []
    for lid in cfg.kv_source_layer_ids:
        cr = cfg.layer_compress_ratio(lid)
        rpp = cfg.page_tokens // cr
        mla_parts.append(torch.full((num_pages, rpp * cfg.mla_bytes_per_token), 0x3C, dtype=torch.uint8, device=device))
        idx_parts.append(torch.full((num_pages, rpp * cfg.index_k_bytes_per_token), 0x5A, dtype=torch.uint8, device=device))
    eng.workspace.bind_mla_latent_pool(mla_parts)
    eng.workspace.bind_index_k_pool(idx_parts)
    eng._pool_by_kind[KIND_MLA_LATENT] = 0
    eng._pool_by_kind[KIND_INDEX_K] = 1
    init_graph_slots(eng,num_pages)

    try:
        buckets = eng._default_buckets()
        eng.cuda_graph_runner.register_buckets(buckets)
        captured = precapture_engine_cuda_graphs(eng, buckets, unified=True)
        # Dense ladder up to max_seqs=32: 20 buckets (1..8 step 1, 10..32 step 2) * 3 regimes * 2 = 120
        assert len(buckets[0].rows) == 20
        assert captured == 20 * 3 * 2
        assert eng.precapture_cg_captures == captured
        assert eng.runtime_cg_captures == 0
        assert eng.eager_decode_fallbacks == 0

        warmed = warmup_prefill_kernels(eng, chunk_sizes=(256,))
        assert warmed == [256]

        # Verify page 0 was NEVER mutated during precapture or prefill warmup.
        for c in eng.workspace.mla_latent_caches.values():
            assert bool((c[0] == 0x3C).all().item())
        for c in eng.workspace.index_k_caches.values():
            assert bool((c[0] == 0x5A).all().item())
        assert eng.workspace.slot_page_counts[:32].sum().item() == 0

        # Enable STRICT ZERO-RUNTIME-CG mode! Any runtime capture or eager fallback will FAIL!
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")

        # Acquire 32 slots with mixed greedy, stochastic, filtered (top_p/top_k/min_p), and banned!
        import json

        ops_list = []
        for s in range(32):
            if s % 4 == 0:
                sp = SamplingParams(temperature=0.0, seed=100 + s)
                extra = b""
            elif s % 4 == 1:
                sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=50, seed=100 + s)
                extra = json.dumps({"banned_tokens": [0, 1, 2, 3, 4], "min_p": 0.05}).encode()
            elif s % 4 == 2:
                sp = SamplingParams(temperature=0.0, seed=100 + s)
                extra = json.dumps({"banned_tokens": list(range(10, 310))}).encode()
            else:
                sp = SamplingParams(temperature=0.7, seed=100 + s)
                extra = b""
            pages = [1 + s * 2, 2 + s * 2]
            ops_list.extend(admit_graph_slot(s,sp,pages,64,extra))
        done=eng.run_batch(StepSubmit(1,ops_list))
        assert all(x.status==OpStatusKind.OK for x in done.op_statuses)

        # Sweep ALL intermediate non-bucket B values + EOS shrink!
        sweep_bs = [1, 3, 5, 7, 13, 17, 25, 30, 31, 32, 16, 15, 11, 9, 5, 2, 1]
        for step_i, b in enumerate(sweep_bs):
            members = [
                StepMember(
                    slot=s,
                    position=10 + step_i,
                    tokens_offset=s,
                    tokens_len=1,
                    spec_width=0,
                    flags=MEMBER_FLAG_SAMPLE,
                    input_source=InputSource.TOKENS,
                )
                for s in range(b)
            ]
            toks = [(17 + s * 13 + step_i) % cfg.vocab_size for s in range(b)]
            res = eng.execute_step(StepBatch(mode=ExecMode.DECODE, members=members, tokens=toks))
            assert len(res) == b
            assert all(r.fault is None and len(r.tokens) == 1 for r in res)

        assert eng.runtime_cg_captures == 0
        assert eng.eager_decode_fallbacks == 0

        # Bit-exact padded-bucket vs unpadded-bucket parity + zero contamination of inactive slots!
        # Run slots [0..4] (B=5 -> padded into bucket 6) and compare against B=4 (unpadded bucket 4)
        # for slots [0..3], while asserting slot 5's workspace state is 100% untouched!
        slot5_before_swa = int(eng.workspace.swa_early_valid_end[5].item())
        slot5_before_tok = int(eng.workspace.last_sampled_tokens[5].item())
        slot5_before_rng = int(eng.workspace.rng_counter[5].item())

        # Capture deterministic greedy outputs on slots [0, 4, 8, 12, 16] (all pure greedy)
        greedy_slots = [0, 4, 8, 12, 16]
        m_pad = [
            StepMember(
                slot=s, position=50, tokens_offset=i, tokens_len=1,
                spec_width=0, flags=MEMBER_FLAG_SAMPLE, input_source=InputSource.TOKENS,
            )
            for i, s in enumerate(greedy_slots)
        ]
        t_pad = [11, 22, 33, 44, 55]
        out_pad = eng.execute_step(StepBatch(mode=ExecMode.DECODE, members=m_pad, tokens=t_pad))

        # Slot 5 was NOT in the batch (even though B=5 padded to bucket 6!): must be spotless!
        assert int(eng.workspace.swa_early_valid_end[5].item()) == slot5_before_swa
        assert int(eng.workspace.last_sampled_tokens[5].item()) == slot5_before_tok
        assert int(eng.workspace.rng_counter[5].item()) == slot5_before_rng

        # Compare first 4 greedy slots against exact unpadded bucket B=4!
        m_unpad = [
            StepMember(
                slot=s, position=50, tokens_offset=i, tokens_len=1,
                spec_width=0, flags=MEMBER_FLAG_SAMPLE, input_source=InputSource.TOKENS,
            )
            for i, s in enumerate(greedy_slots[:4])
        ]
        out_unpad = eng.execute_step(StepBatch(mode=ExecMode.DECODE, members=m_unpad, tokens=t_pad[:4]))
        assert [r.tokens for r in out_pad[:4]] == [r.tokens for r in out_unpad]
        assert eng.runtime_cg_captures == 0
        assert eng.eager_decode_fallbacks == 0
    finally:
        eng.cuda_graph_runner.clear()


def test_step_contract_cpu_reattach_prefill_scores_restore_and_decode():
    import struct
    from dataclasses import replace

    from tests.keel.helpers.coordinator import (
        REF,
        SPEC,
        acquire,
        batch,
        member,
        pages,
        session,
    )
    from vllm.keel.ipc import codec as c
    from vllm.keel.ipc import protocol as p

    eng = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=()),
        dry_run=True,
        device="cpu",
        max_seqs=2,
        max_batch_tokens=32,
        enable_draft=False,
    )
    with session(eng) as master:
        master.select()
        master.bind()
        master.activate("reattach")
        ext = c.ExtWriter()
        ext.push(
            eng.registry.ids["generation", "std.scores"],
            True,
            struct.pack("<HBBI", 2, 1, 1, 0),
        )
        ext.push(
            eng.registry.ids["generation", "vendor.deepseek_v41.reasoning"],
            True,
            struct.pack("<III", 0, 8, 4),
        )
        op = acquire(spec=replace(SPEC, ext=ext.to_bytes()))
        pf = c.ExtWriter()
        pf.push(
            eng.registry.ids["member", "vendor.deepseek_v41.prefill"],
            True,
            struct.pack("<IIQQ", 3, 0, 0, 0),
        )
        b = replace(batch(replace(member(), ext_len=len(pf))), ext=pf.to_bytes())
        master.submit(
            c.StepSubmit(1, [op, pages(), replace(pages(), kind=1, region_id=2)], b)
        )
        done = master.pop()
        assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)
        assert (
            done.results[0].tokens == [11]
            and len(done.results[0].scores[0].top_scores) == 2
        )
        fixed = p.StorageMode.FIXED_PAGES
        master.submit(
            c.StepSubmit(
                2, [c.SaveOp(REF, 1, True, [c.SaveTarget(2, fixed, 0, 3, 1, 0, 0)])]
            )
        )
        assert master.pop().op_statuses[0].status == p.OpStatusKind.OK
        restore = c.ExtWriter()
        restore.push(
            eng.registry.ids["restore", "std.gen_state"],
            True,
            struct.pack("<QIIQQII", 1, 1, 8, 0, 3, 0, 0),
        )
        restore.push(
            eng.registry.ids["restore", "vendor.deepseek_v41.engram_lookback"],
            True,
            struct.pack("<QI3I", 1, 1, 10, 0, 0),
        )
        cmd = c.RestoreOp(
            REF,
            1,
            1,
            0,
            1,
            8,
            0,
            3,
            11,
            handoff=True,
            snapshots=[c.SnapshotRef(2, fixed, 0, 3, 1, 0, 0)],
            history_tokens=[11],
            ext=restore.to_bytes(),
        )
        master.submit(c.StepSubmit(3, [cmd]))
        result = master.pop()
        assert result.op_statuses[0].status == p.OpStatusKind.OK
        assert eng.workspace.last_sampled_tokens[0].item() == 11
        assert (
            eng.workspace.rng_seed[0].item() == 0
            and eng.workspace.rng_counter[0].item() == 3
        )
        master.submit(
            c.StepSubmit(
                4,
                [],
                batch(member(p.StepAction.DECODE, pos=1), p.ExecMode.DECODE, [11]),
            )
        )
        assert master.pop().results[0].tokens == [12]
        master.call("shutdown", "shutdown_ack", drain=True)


@pytest.mark.gpu
@REQUIRES_SM90
def test_reattach_real_vmm_mapping_preserves_every_part():
    from cuda.bindings import driver as cu

    from tests.keel.helpers.coordinator import NONCE, plan
    from vllm.keel.ipc import protocol as p
    from vllm.keel.ipc.cuda_vmm import IpcDesc, IpcKind, attach_region_mapping
    from vllm.keel.ipc.shm_ring import create_sealed_memfd
    from vllm.keel.models.deepseek_v41.workspace import KIND_SWA_STATE

    eng = DeepSeekV41KeelEngine(
        config=_mini_cfg(engram_layer_ids=()),
        dry_run=True,
        device="cuda:0",
        max_seqs=2,
        max_batch_tokens=32,
        enable_draft=False,
        enable_cuda_graph=True,
    )
    eng.load_weights()
    offer = eng.offer(NONCE)
    memory = offer["memory"]["ranks"][0]
    assert (
        len(memory["gpu_uuid"]) == 16
        and 0 < memory["post_attach_live_peak_bytes"] < memory["free_bytes"]
    )
    assert all(
        "available_kv_bytes" not in row for k in offer["kv_kinds"] for row in k["ranks"]
    )
    eng.select(plan(offer))
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = 0
    handle = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    prop.requestedHandleTypes = handle
    mappings = []
    mapped = 0
    try:
        for k in offer["kv_kinds"]:
            row = k["ranks"][0]
            gran = memory["alloc_granularity"]
            length = 2 * row["slot_bytes"]
            alloc = (length + gran - 1) // gran * gran
            host = k["id"] == KIND_SWA_STATE
            if host:
                fd = create_sealed_memfd("swa-exchange", length)
                hk = p.RegionHandleKind.SHARED_HOST_MEMFD
                backing = p.RegionBacking("shared_host_memfd", length)
            else:
                rc, h = cu.cuMemCreate(alloc, prop, 0)
                assert not rc
                try:
                    rc, fd = cu.cuMemExportToShareableHandle(h, handle, 0)
                    assert not rc
                finally:
                    cu.cuMemRelease(h)
                desc = IpcDesc(IpcKind.VMM, os.getpid(), 0, bytes(64), alloc, 0, length, "")
                hk = p.RegionHandleKind.CUDA_VMM_FD
                backing = p.RegionBacking("cuda_device", desc_hex=desc.to_hex(), handle_kind=hk)
            binding = p.RegionBinding(
                k["id"] + 1,
                1,
                k["id"] + 1,
                1,
                0,
                k["id"],
                p.Coverage(k["coverage"]),
                row["part_ids"],
                row["dtype"],
                row["packing"],
                2,
                length,
                0,
                [
                    p.PartPlacement(x["offset"] * 2, x["len"], x["len"])
                    for x in row["parts"]
                ],
                p.AccessRights(True, True),
                4,
                hk,
                backing,
                gpu_uuid=None if host else memory["gpu_uuid"],
            )
            try:
                owner = attach_region_mapping(binding, [os.dup(fd)])
                mappings.append(owner)
                for part in owner.part_tensors():
                    part.fill_(0x6B)
                torch.cuda.synchronize()
                eng.bind_region(binding, [os.dup(fd)])
                mapped += length
            finally:
                os.close(fd)
        rec = eng.prepare_rank(p.PreparePurpose.REATTACH)
        assert rec["preserved_kv"] and rec["mapped_region_bytes"] == mapped
        for mapping in mappings:
            for part in mapping.part_tensors():
                assert (part == 0x6B).all().item()
    finally:
        eng.shutdown()
        for mapping in mappings:
            mapping.close()


def _verify_workspace():
    return DeepSeekV41Workspace(
        _mini_sep_pt_cfg(), max_seqs=1, max_batch_tokens=16, device=torch.device("cpu")
    )


def test_verify_fallback_reports_once_and_strict_is_opt_in(monkeypatch):
    from vllm.keel.models.deepseek_v41.spec_verify import (
        SpecVerifyExecutor,
        _VerifyRequiresDraftSyncError,
    )

    runner = CudaGraphBucketRunner(torch.device("cpu"))
    executor = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    executor.cfg = SimpleNamespace(vocab_size=1024)
    executor.cuda_graph_runner = runner
    executor.workspace = _verify_workspace()
    executor.model = SimpleNamespace()
    executor.device = torch.device("cuda")
    executor._native_filt_avail = True
    kwargs = dict(
        member_slots=[0],
        member_positions=[64],
        member_tokens=[[1, 2]],
        temperatures=[1.0],
        track_graph_fallback=True,
    )
    monkeypatch.delenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", raising=False)

    class EagerReached(Exception):
        pass

    with mock.patch.object(torch, "tensor", side_effect=EagerReached):
        with pytest.raises(EagerReached):
            executor.execute(**kwargs)
        assert runner.eager_decode_fallbacks == 1
        assert runner.eager_fallback_events[0]["reason"] == "verify_no_bucket"
        with pytest.raises(_VerifyRequiresDraftSyncError):
            executor.execute(require_gpu_draft_cg=True, **kwargs)
        assert runner.eager_decode_fallbacks == 1
        monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
        with pytest.raises(RuntimeError, match="verify_no_bucket"):
            executor.execute(**kwargs)


def test_verify_rejection_distinguishes_page_layout_and_capacity():
    from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers

    bufs = StaticGraphStepBuffers.__new__(StaticGraphStepBuffers)
    bufs.bucket_reqs = 1
    bufs.verify_width = bufs.row_cap = bufs.draft_mat_stride = 5
    bufs.max_pages_cap = 100
    bufs._use_gpu_gather = True
    bufs.workspace = SimpleNamespace(
        max_seqs=1,
        slot_page_table_mla=object(),
        slots_have_identical_mla_idx=lambda slots: False,
        max_slot_pages=lambda slots: 101,
    )
    kwargs = dict(
        member_slots=[0],
        member_positions=[64],
        member_tokens=[[1, 2]],
        temperatures=[1.0],
        draft_temperatures=[1.0],
    )
    assert not bufs.populate_verify(**kwargs)
    assert bufs.verify_rejection == "verify_mla_index_mismatch"
    bufs.workspace.slots_have_identical_mla_idx = lambda slots: True
    assert not bufs.populate_verify(**kwargs)
    assert bufs.verify_rejection == "verify_page_capacity"


def _mini_sep_pt_cfg(max_pos: int = 1024, page_tokens: int = 64):
    from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config

    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "head_dim": 64,
            "qk_rope_head_dim": 16,
            "sliding_window": 32,
            "max_position_embeddings": max_pos,
            "compress_ratios": [0, 0, 2, 2, 1, 1],
            "kv_source_layer_ids": [2, 4],
            "index_source_layer_ids": [2, 4],
            "index_n_heads": 4,
            "index_head_dim": 32,
            "index_topk": 64,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "n_shared_experts": 1,
            "n_mtp_layers": 1,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [32, 32],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=page_tokens,
    )


def test_separate_mla_and_indexer_page_tables_verify_and_decode():
    """Verify & Decode static buffers support independent non-contiguous MLA vs Indexer page IDs."""
    from vllm.keel.models.deepseek_v41.step_context import (
        GATHER_FLAG_READONLY_KV,
        StaticGraphStepBuffers,
    )
    from vllm.keel.models.deepseek_v41.workspace import (
        KIND_INDEX_K,
        KIND_MLA_LATENT,
        DeepSeekV41Workspace,
    )

    cfg = _mini_sep_pt_cfg(max_pos=1024, page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=8, max_batch_tokens=64, device=torch.device("cpu"))

    # Assign non-contiguous, divergent physical page IDs and differing lengths across slots.
    mla_s0 = [17, 3, 42]
    idx_s0 = [101, 55, 88, 99]
    mla_s2 = [9, 64]
    idx_s2 = [204, 12]
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, mla_s0)
    ws.set_slot_pages(0, KIND_INDEX_K, 0, idx_s0)
    ws.set_slot_pages(2, KIND_MLA_LATENT, 0, mla_s2)
    ws.set_slot_pages(2, KIND_INDEX_K, 0, idx_s2)

    assert not ws.slots_have_identical_mla_idx([0, 2])
    # max_slot_pages must cover both MLA and Indexer lengths (idx_s0 has 4 > mla_s0's 3).
    assert ws.max_slot_pages([0, 2]) == 4

    ver_bufs = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=2, cfg=cfg, workspace=ws, ctx_regime=1, verify_width=3
    )
    assert ver_bufs._supports_separate_idx_pt
    assert ver_bufs.page_table_idx is not ver_bufs.page_table
    for lid in cfg.kv_source_layer_ids:
        assert ver_bufs.step_meta.mla_metadata_by_source[lid].block_table is ver_bufs.page_table
        assert ver_bufs.step_meta.indexer_metadata_by_source[lid].block_table is ver_bufs.page_table_idx
    assert ver_bufs.step_meta.swa_metadata.page_table is ver_bufs.page_table

    assert ver_bufs.populate_verify(
        member_slots=[0, 2],
        member_positions=[130, 70],
        member_tokens=[[10, 11, 12], [20, 21]],
        temperatures=[0.0, 0.0],
        draft_temperatures=[0.0, 0.0],
        page_tables=None,
    )
    assert ver_bufs.page_table[0, :3].tolist() == mla_s0
    assert ver_bufs.page_table[1, :2].tolist() == mla_s2
    assert ver_bufs.page_table_idx[0, :4].tolist() == idx_s0
    assert ver_bufs.page_table_idx[1, :2].tolist() == idx_s2
    assert ver_bufs.page_counts[:2].tolist() == [3, 2]
    assert ver_bufs.page_counts_idx is not None
    assert ver_bufs.page_counts_idx[:2].tolist() == [4, 2]

    # idx_slot_mapping_by_cr must index through idx_s0 / idx_s2 (NOT mla_s0 / mla_s2).
    # Row 0: slot 0, pos 130 -> cr=1 page 2 -> idx_s0[2]=88 -> 88*64 + 2 = 5634.
    # Row 1: slot 0, pos 131 -> cr=1 page 2 -> 88*64 + 3 = 5635; cr=2 comp_pos=65 -> page 2 -> 88*32 + 1 = 2817.
    # Row 3: slot 2, pos 70 -> cr=1 page 1 -> idx_s2[1]=12 -> 12*64 + 6 = 774.
    assert ver_bufs.idx_slot_mapping_by_cr[1][0].item() == 88 * 64 + 2
    assert ver_bufs.idx_slot_mapping_by_cr[1][1].item() == 88 * 64 + 3
    assert ver_bufs.idx_slot_mapping_by_cr[2][0].item() == -1
    assert ver_bufs.idx_slot_mapping_by_cr[2][1].item() == 88 * 32 + 1
    assert ver_bufs.idx_slot_mapping_by_cr[1][3].item() == 12 * 64 + 6

    # Decode mode must likewise accept divergent MLA vs Indexer tables.
    dec_bufs = StaticGraphStepBuffers(
        mode="decode", bucket_reqs=2, cfg=cfg, workspace=ws, ctx_regime=1
    )
    assert dec_bufs.populate_decode(
        member_slots=[0, 2],
        member_positions=[131, 71],
        flat_tokens=[10, 20],
        temperatures=[0.0, 0.0],
        page_tables=None,
    )
    assert dec_bufs.page_table[0, :3].tolist() == mla_s0
    assert dec_bufs.page_table_idx[0, :4].tolist() == idx_s0
    assert dec_bufs.idx_slot_mapping_by_cr[1][0].item() == 88 * 64 + 3
    assert dec_bufs.idx_slot_mapping_by_cr[2][0].item() == 88 * 32 + 1

    # Lossless precapture readonly flag must set GATHER_FLAG_READONLY_KV and emit -1 idx_slot_mapping
    # while still keeping page_table_idx populated with valid read-only page IDs.
    ws._precapture_readonly_kv = True
    try:
        assert ver_bufs.populate_verify(
            member_slots=[0],
            member_positions=[130],
            member_tokens=[[10, 11]],
            temperatures=[0.0],
            draft_temperatures=[0.0],
            page_tables=None,
        )
        assert int(ver_bufs.gather_flags.item()) & GATHER_FLAG_READONLY_KV
        assert (ver_bufs.idx_slot_mapping_by_cr[1] == -1).all().item()
        assert (ver_bufs.idx_slot_mapping_by_cr[2] == -1).all().item()
        assert ver_bufs.page_table_idx[0, :4].tolist() == idx_s0
    finally:
        ws._precapture_readonly_kv = False


def test_page_capacity_and_reallocation_version_guard():
    """Verify & Decode reject Indexer-only capacity overflow and post-grow stale workspace pointers."""
    from vllm.keel.models.deepseek_v41.step_context import StaticGraphStepBuffers
    from vllm.keel.models.deepseek_v41.workspace import (
        KIND_INDEX_K,
        KIND_MLA_LATENT,
        DeepSeekV41Workspace,
    )

    cfg = _mini_sep_pt_cfg(max_pos=1024, page_tokens=64)
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=32, device=torch.device("cpu"))
    ver_bufs = StaticGraphStepBuffers(
        mode="verify", bucket_reqs=2, cfg=cfg, workspace=ws, ctx_regime=0, verify_width=3
    )
    assert ver_bufs.max_pages_cap == 64

    # MLA fits (<= 64) while Indexer exceeds max_pages_cap (65 > 64) -> must reject!
    ws.set_slot_pages(0, KIND_MLA_LATENT, 0, list(range(10)))
    ws.set_slot_pages(0, KIND_INDEX_K, 0, list(range(65)))
    assert ws.max_slot_pages([0]) == 65
    assert ws._slot_pt_version == 1
    assert not ver_bufs.populate_verify(
        member_slots=[0],
        member_positions=[64],
        member_tokens=[[1, 2]],
        temperatures=[0.0],
        draft_temperatures=[0.0],
        page_tables=None,
    )
    assert ver_bufs.verify_rejection == "verify_explicit_page_table"

    # Simulate GPU-gather buffer created before workspace grew: even for a short slot (slot 1),
    # version mismatch must reject use_ws_pt so a captured CUDA Graph never dereferences freed memory.
    ws.set_slot_pages(1, KIND_MLA_LATENT, 0, [0, 1])
    ws.set_slot_pages(1, KIND_INDEX_K, 0, [5, 6])
    ver_bufs._use_gpu_gather = True
    assert not ver_bufs.populate_verify(
        member_slots=[1],
        member_positions=[64],
        member_tokens=[[1, 2]],
        temperatures=[0.0],
        draft_temperatures=[0.0],
        page_tables=None,
    )
    assert ver_bufs.verify_rejection == "verify_page_table_reallocated"


def test_strict_mode_custom_verify_does_not_crash_on_trunk_logits(monkeypatch):
    """Under KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG=1, custom-sampling Verify skips un-precaptured
    trunk_logits runtime capture and falls back cleanly to eager without raising."""
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor

    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1], contexts=[])])
    executor = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    executor.cfg = SimpleNamespace(vocab_size=1024, index_topk=512)
    executor.cuda_graph_runner = runner
    executor.workspace = _verify_workspace()
    executor.model = SimpleNamespace()
    executor.device = torch.device("cuda")
    executor._native_filt_avail = True
    executor._trunk_supports_static_engram = False
    executor._precapture_async_record272 = False

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    st = SlotState(0, SamplingParams(temperature=0.0, repetition_penalty=1.2), 64)

    class EagerReached(Exception):
        pass

    with mock.patch.object(torch, "tensor", side_effect=EagerReached):
        with pytest.raises(EagerReached):
            executor.execute(
                member_slots=[0],
                member_positions=[64],
                member_tokens=[[1, 2]],
                temperatures=[0.0],
                slot_states=[st],
                track_graph_fallback=False,
            )
    assert runner.eager_decode_fallbacks == 0
    assert runner.runtime_cg_captures == 0


def test_shared_scratch_and_pin_buffers_retire_old_allocations_on_growth():
    """Growing workspace.shared_scratch or Engram Record272 pinned buffers keeps replaced
    tensors alive in retired lists until explicitly cleared so captured graphs never UAF."""
    from vllm.keel.models.deepseek_v41.engram import KeelEngramController
    from vllm.keel.models.deepseek_v41.workspace import DeepSeekV41Workspace

    cfg = _mini_sep_pt_cfg()
    ws = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=16, device=torch.device("cpu"))
    b1 = ws.ensure_shared_scratch(256)
    b2 = ws.ensure_shared_scratch(1024)
    assert b2 is not b1
    assert any(t is b1 for t in ws._retired_scratch_refs)
    ws.clear_retired_scratch()
    assert ws._retired_scratch_refs == []

    ctrl = KeelEngramController(
        cfg, None, max_batch_tokens=8, device=torch.device("cpu")
    )
    ctrl._ensure_rec272_pin_buffers(8)
    old_rows = ctrl._rec272_rows_pin
    old_mask = ctrl._rec272_mask_pin
    ctrl._ensure_rec272_pin_buffers(8192)
    assert ctrl._rec272_rows_pin is not old_rows
    assert any(t is old_rows for t in ctrl._retired_pin_refs)
    assert any(t is old_mask for t in ctrl._retired_pin_refs)
    ctrl.clear_retired_pin_refs()
    assert ctrl._retired_pin_refs == []


def test_unbind_and_rebind_kv_region_invalidates_captured_graphs():
    """Unbinding/rebinding KV pools clears cuda_graph_runner and retired scratch refs."""
    from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
    from vllm.keel.models.deepseek_v41.workspace import KIND_MLA_LATENT

    eng = DeepSeekV41KeelEngine(
        config=_mini_sep_pt_cfg(), device="cpu", dry_run=True
    )
    eng.cuda_graph_runner._graphs[(ExecMode.DECODE, 1, (0, False))] = object()  # type: ignore[assignment]
    cleared = {"ws": 0, "mla": 0, "mtp": 0, "engram": 0}
    eng.workspace = SimpleNamespace(
        mla_latent_caches={2: object()},
        index_k_caches={},
        swa_state_pool=None,
        clear_retired_scratch=lambda: cleared.__setitem__("ws", cleared["ws"] + 1),
    )
    eng.model = SimpleNamespace(
        mla_backend=SimpleNamespace(
            clear_retired_buffers=lambda: cleared.__setitem__("mla", cleared["mla"] + 1)
        ),
        engram=SimpleNamespace(
            clear_retired_pin_refs=lambda: cleared.__setitem__("engram", cleared["engram"] + 1)
        ),
    )
    eng.mtp_executor = SimpleNamespace(
        clear_retired_workspaces=lambda: cleared.__setitem__("mtp", cleared["mtp"] + 1)
    )
    eng._gpu_idle = SimpleNamespace(deactivate=lambda: None)
    closed = {"n": 0}
    attached = SimpleNamespace(
        kind=KIND_MLA_LATENT,
        close=lambda: closed.__setitem__("n", closed["n"] + 1),
    )
    eng._attached_pools = {7: attached}
    eng._pool_by_kind = {KIND_MLA_LATENT: 7}

    eng.unbind_region(7)
    assert len(eng.cuda_graph_runner._graphs) == 0
    assert cleared == {"ws": 1, "mla": 1, "mtp": 1, "engram": 1}
    assert closed["n"] == 1


def test_verify_zero_lookup_routes_to_precaptured_rec272_graph():
    """When rec272 Verify graphs are precaptured and a step arrives with step.lookup=None
    (zero-token engram_ref), SpecVerify routes onto the precaptured rec272 graph via
    reset_async_record272_for_capture() instead of missing every precaptured variant."""
    from vllm.keel.models.deepseek_v41.spec_verify import SpecVerifyExecutor

    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets([StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1], contexts=[])])
    rec272_variant = (0, False, False, True, False, 0, 2, "rec272")
    replayed: list[tuple[object, ...]] = []
    runner._graphs[(ExecMode.SPEC_VERIFY, 1, rec272_variant)] = SimpleNamespace(
        replay=lambda: replayed.append(rec272_variant)
    )

    reset_calls = {"n": 0}
    engram_ctrl = SimpleNamespace(
        enabled=True,
        has_record272_lookup=True,
        n_hash_cols=2,
        head_dim=16,
        reset_async_record272_for_capture=lambda: reset_calls.__setitem__(
            "n", reset_calls["n"] + 1
        ),
        sync_pending_static_h2d_on_current_stream=lambda: None,
        record272_reads_submitted=lambda: None,
    )
    fake_bufs = SimpleNamespace(
        adaptive_engram_row_map=None,
        engram_rows=torch.ones((1, 2, 32)),
        engram_mask=torch.ones((2,), dtype=torch.bool),
        verify_out=torch.zeros((2, 1), dtype=torch.int32),
        populate_verify=lambda **kw: True,
    )
    runner._static_buffers[(ExecMode.SPEC_VERIFY, 1, rec272_variant)] = fake_bufs  # type: ignore[assignment]

    executor = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    executor.cfg = SimpleNamespace(vocab_size=1024, index_topk=512)
    executor.cuda_graph_runner = runner
    executor.workspace = _verify_workspace()
    executor.model = SimpleNamespace(engram=engram_ctrl)
    executor.device = torch.device("cuda")
    executor._native_filt_avail = True
    executor._trunk_supports_static_engram = True
    executor._precapture_async_record272 = True
    executor._has_fast_engram_lb = False
    executor._d2h_verify_out = lambda t: ([0], [42])

    out = executor.execute(
        member_slots=[0],
        member_positions=[10],
        member_tokens=[[5, 6]],
        temperatures=[0.0],
        draft_temperatures=[0.0],
        engram_ref=SimpleNamespace(num_tokens=0),
        engram_staging=SimpleNamespace(),
        record272_async_spec=None,
        track_graph_fallback=True,
    )
    assert replayed == [rec272_variant]
    assert reset_calls["n"] == 1
    assert not bool(fake_bufs.engram_mask.any())
    assert out.next_tokens == [42]
    assert runner.eager_decode_fallbacks == 0


def test_engram_layer_fused_inputs_waits_for_non_direct_fp8_rec272(monkeypatch):
    """Non-direct-FP8 rec272 path (e.g. bucket_rows<=16) invokes WAIT_DEQUANT in
    layer_fused_inputs when launch_wkv_async did not run for that layer."""
    import vllm.keel.models.deepseek_v41.engram as engram_mod

    waits: list[int] = []
    monkeypatch.setattr(engram_mod, "_ensure_native_engram_ops", lambda: None)
    monkeypatch.setattr(
        engram_mod,
        "_NATIVE_ENGRAM_WAIT_DEQUANT",
        lambda *args: waits.append(int(args[-1])),
    )

    ctrl = engram_mod.KeelEngramController.__new__(engram_mod.KeelEngramController)
    ctrl.device = torch.device("cpu")
    ctrl.layer_ids = [1]
    ctrl.layer_index = {1: 0}
    ctrl.layers = {
        1: SimpleNamespace(
            q_weight=torch.zeros((16,)),
            k_weight=torch.zeros((16,)),
            qk_weight_f32=None,
        )
    }
    ctrl.head_dim = 256
    ctrl._active_rows = torch.zeros((1, 8, 256))
    ctrl._active_mask = torch.zeros((8,), dtype=torch.bool)
    ctrl._active_fp8_rows = {}
    ctrl._wkv_outputs = {}
    ctrl._wkv_done = {}
    ctrl._layers_consumed = set()
    ctrl._deferred_layer_state = None
    ctrl._tp_shard_state = None
    ctrl._static_async_rec272 = True
    ctrl._static_direct_fp8_active = False
    ctrl._rec272_waited_layers = set()
    ctrl._rec272_rows_pin = torch.zeros((1, 8, 1, 264), dtype=torch.uint8)
    ctrl._rec272_mask_pin = torch.zeros((8,), dtype=torch.bool)
    ctrl._rec272_ready_flags_pin = torch.zeros((1,), dtype=torch.int32)
    ctrl._rec272_target_seq_pin = torch.zeros((1,), dtype=torch.int32)
    ctrl._rec272_num_active_pin = torch.zeros((1,), dtype=torch.int32)
    ctrl._compute_layer_wkv = lambda mod, l_idx, max_ctas=0: torch.zeros((8, 16))
    ctrl._wait_h2d_for_layer = lambda lid: None

    res = ctrl.layer_fused_inputs(1)
    assert res is not None
    kv, _qw, _kw, mask, _qkw = res
    assert waits == [0]
    assert 0 in ctrl._rec272_waited_layers
    assert kv is not None and mask is ctrl._active_mask


def test_mhc_combine_slots_fallback_skips_host_sync_under_capture(monkeypatch):
    """_combine_slots_fallback must not call valid.all() / host-sync during CUDA Graph capture."""
    from vllm.keel.models.deepseek_v41 import mhc as mhc_mod

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    slots = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float32)
    topk = torch.tensor([[2, -1, 0]], dtype=torch.int32)
    shared = torch.tensor([[0.5, 0.5]], dtype=torch.bfloat16)
    out = mhc_mod._combine_slots_fallback(slots, topk, shared)
    expected = torch.tensor([[6.5, 8.5]], dtype=torch.bfloat16)
    assert torch.equal(out, expected)


def test_mla_backend_retires_buffers_and_guards_capture(monkeypatch):
    """MLA backend retires replaced workspace/topk buffers on growth and never caches
    graph-pool tensors when is_current_stream_capturing() is True."""
    from vllm.keel.models.deepseek_v41 import mla_kernels as mla_mod

    backend = mla_mod.Sm90NativeSparseMlaBackend(tp_size=4)
    old_ws = torch.zeros((256,), dtype=torch.uint8)
    backend._workspaces_by_flag_bytes[256] = old_ws
    backend._breakpoints[(0, 0, 0, 0)] = ([1], [512])
    monkeypatch.setattr(mla_mod, "_sparse_mla_workspace_info", lambda *a, **kw: (1024, 256))
    ws_new, _ = backend._ensure_workspace(
        mode=0, long_kv=0, max_rows=1, max_visible=512, ctx_form=0, device=torch.device("cpu")
    )
    assert ws_new is not old_ws
    assert any(t is old_ws for t in backend._retired_buffers)
    backend.clear_retired_buffers()
    assert backend._retired_buffers == []


def test_batch_masks_sparse_decode_and_trigger_dispatch():
    from vllm.keel.models.deepseek_v41.sampling import (
        FusedSamplingBuffers,
        can_fuse_masked_greedy,
        sparse_greedy_head,
    )

    gm = NameManager()
    try:

        def state(i, *options, **spec):
            matcher = gm.create_session(names(*options, **spec))
            return SlotState(
                i, SamplingParams(temperature=0.0), 8, grammar_matcher=matcher
            )

        states = [state(0, "ab"), state(1, "bd", "cd")]
        buf = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 128, 2, 2)
        buf.prepare_controls(states, verify=False)
        buf.fill_masks(states, manager=gm, sparse_cap=128)
        assert buf.grammar_active_dev.tolist() == [1, 1]
        assert buf.forced_tokens_dev.tolist() == [97, -1]
        assert buf.sparse_ids[:, :2].tolist() == [[97, -1], [98, 99]]
        assert can_fuse_masked_greedy(states, verify=True)
        hidden = torch.ones(2, 2, dtype=torch.bfloat16)
        norm = torch.ones(2, dtype=torch.bfloat16)
        weight = torch.arange(128, dtype=torch.bfloat16)[:, None].repeat(1, 2)
        values, ids = sparse_greedy_head(hidden, norm, 0.0, weight, buf)
        assert ids.tolist() == [97, 99] and values.tolist() == [194.0, 198.0]
        buf.sparse_ids[1, 1] = -1
        assert sparse_greedy_head(hidden, norm, 0.0, weight, buf) is None
        states[1].record_generated_token(98)
        buf.fill_masks(states, manager=gm)
        assert buf.forced_tokens_dev.tolist() == [97, 100]
        assert buf.any_unforced_row_dev.item() == 0
        assert sparse_greedy_head(hidden, norm, 0.0, weight, buf) is None
        pending = state(0, "ab", activation=2, trigger_token_ids=(10,))
        assert not can_fuse_masked_greedy([pending], verify=True)
        assert buf.prepare_controls([pending], verify=True) is False
        assert buf.has_guard and buf.trigger_guard_dev[0] == 10
        buf.fill_masks([pending], manager=gm)
        assert not buf.grammar_active_dev.any() and buf.any_unforced_row_dev.item()
    finally:
        gm.close()


def test_tp_singleton_requires_shared_grammar():
    from vllm.keel.ipc.codec import SlotRef
    from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
    from vllm.keel.runtime.grammar import SharedGrammarArena

    gm = NameManager()
    owner = SharedGrammarArena.create_owner(2, 1, 128, pin_memory=False)
    peer = SharedGrammarArena.attach_follower(owner.spec, 1, pin_memory=False)
    try:
        st = SlotState(
            0,
            SamplingParams(),
            8,
            ref=SlotRef(0, 1),
            grammar_matcher=gm.create_session(names("ab")),
        )
        buf = FusedSamplingBuffers(torch.device("cpu"), 128, 64, 64, 1, 1)
        buf.fill_masks([st], manager=gm)
        assert buf.sample_args()["forced_tokens"] is None
        owner.publish(1, [st])
        batch = peer.wait(1, [st.ref])
        buf.fill_masks([st], shared_batch=batch)
        assert buf.sample_args()["forced_tokens"].item() == 97
        assert buf.grammar_bitmask_dev.tolist() == [[0, 2]]
        peer.release(1)
        owner.release(1)
    finally:
        peer.close()
        owner.close()
        gm.close()


def test_shared_hints_cannot_skip_projection_for_invalid_or_banned_rows():
    from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
    from vllm.keel.runtime.grammar import classify_masks

    states = [
        SlotState(i, SamplingParams(), 8, banned_tokens=(1,) if i == 1 else ())
        for i in range(5)
    ]
    buf = FusedSamplingBuffers(torch.device("cpu"), 32, 0, 32, 5, 5)
    buf.prepare_controls(states, verify=False)
    batch = classify_masks(torch.tensor([[2], [2], [2], [0], [6]], dtype=torch.int32), 32)
    batch.forced.copy_(torch.tensor([1, 1, 32, 1, 1]))
    buf.fill_masks(states, shared_batch=batch)
    assert buf.forced_tokens_dev.tolist() == [1, -1, -1, -1, -1]
    assert buf.any_unforced_row_dev.item() == 1
    assert batch.forced.tolist() == [1, 1, 32, 1, 1]


def test_tp_decode_keeps_consensus_when_local_matcher_is_unavailable():
    from vllm.keel.models.deepseek_v41.sampling import (
        FusedSamplingBuffers,
        can_fuse_masked_greedy,
    )

    buf = FusedSamplingBuffers(torch.device("cpu"), 128, 0, 64, 1, 1)
    args = buf.sample_args(bind_shared=True)
    st = SlotState(
        0, SamplingParams(), 8, constraint=names("a"),
        banned_tokens=(97,),
    )
    assert not can_fuse_masked_greedy([st], tp_size=2)
    buf.fill_masks([st])
    assert args["any_grammar_active_dev"].item() == 1
    assert args["grammar_active"].item() == 0
    assert args["forced_tokens"].item() == -1
    buf.fill_masks([SlotState(0, SamplingParams(), 8)])
    assert args["any_grammar_active_dev"].item() == 0


def test_greedy_head_respects_score_penalty_and_reasoning_requirements():
    from vllm.keel.models.deepseek_v41.sampling import can_fuse_masked_greedy

    for st in (
        SlotState(0, SamplingParams(), 8, logprobs=0),
        SlotState(0, SamplingParams(presence_penalty=0.5), 8),
        SlotState(
            0, SamplingParams(), 8, thinking_budget=1,
            thinking_tokens_used=1, in_thinking=True, thinking_end_token_id=9,
        ),
    ):
        assert not can_fuse_masked_greedy([st])
        assert not can_fuse_masked_greedy([st], verify=True)


def test_verify_stage_reorders_promoted_rows_without_rebinding_graph():
    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.sampling import FusedSamplingBuffers
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing

    gm = NameManager()
    ring = VerifyMaskRing(2, 128, pin_memory=False)
    controls = FusedSamplingBuffers(
        torch.device("cpu"), 128, 0, 128, 2, 6, mask_ring=ring
    )
    states = [
        SlotState(
            i,
            SamplingParams(),
            8,
            grammar_matcher=gm.create_session(names(text)),
        )
        for i, text in enumerate(("abc", "cd"))
    ]

    def pointers():
        return {
            k: v.data_ptr()
            for k, v in controls.verify_args().items()
            if isinstance(v, torch.Tensor)
        }

    before = pointers()
    try:
        for seq in (1, 2, 3):
            src = ring.arm_verify_overlap(seq, states, [3, 2], 0, 128)
            ops.publish_draft_ready(
                torch.tensor([[97, 98, 0, 0, 0], [99, 0, 0, 0, 0]]),
                None,
                **src.draft_args(),
            )
            assert ring.stage(states[::-1], [[0, 99], [0, 97]]) == seq
            controls.prepare_stage(seq, 4)
            controls.stage_verify(-1, 1, torch.tensor([4]))
            ring.publication.result(timeout=5)
            assert controls.verify_args()["bitmask_ready_seq"] is None
            assert pointers() == before
            assert controls.forced_tokens_dev[:4].tolist() == [99, 100, 97, 98]
            assert controls.any_unforced_row_dev.item() == 0
        controls.set_active(False)
        controls.stage_verify(-1, 1, torch.tensor([1]))
        assert not controls.any_grammar_active_dev.item()
        assert controls.any_unforced_row_dev.item() == 1
    finally:
        ring.close()
        gm.close()


def test_verify_worker_error_releases_ready_in_submission_order():
    from vllm.keel.models.deepseek_v41 import ops
    from vllm.keel.models.deepseek_v41.spec_verify import VerifyMaskRing

    gm = NameManager()
    ring = VerifyMaskRing(1, 128, pin_memory=False)
    try:
        states = [SlotState(
            0, SamplingParams(), 8,
            grammar_matcher=gm.create_session(names("ab")),
        )]
        src = ring.arm_verify_overlap(1, states, [2], 0, 128)
        assert ring.stage(states, [[0, 97]]) == 1
        first = ring.publication
        ring.arm_verify_overlap(2, states, [1], 0, 128)
        assert ring.stage(states, [[0]]) == 2
        assert ring.ready.item() == 0
        ops.publish_draft_ready(
            torch.zeros((1, 5), dtype=torch.int32),
            None,
            src.pinned_draft_in,
            src.draft_ready_seq,
            torch.tensor([3]),
        )
        with pytest.raises(RuntimeError, match="stale grammar sequence"):
            first.result(timeout=5)
        ring.publication.result(timeout=5)
        assert ring.ready.item() == 2
    finally:
        ring.close()
        gm.close()


def test_verify_cached_buffer_rejects_offloaded_runner():
    """Cached verify static buffers must check runner.resident before metadata H2D."""
    from vllm.keel.models.deepseek_v41.graph_runner import CudaGraphBucketRunner
    from vllm.keel.models.deepseek_v41.kernel_types import ExecMode, StepBucket
    from vllm.keel.models.deepseek_v41.spec_verify import (
        SpecVerifyExecutor,
        _make_verify_variant,
    )
    from vllm.keel.models.deepseek_v41.step_context import context_regime_for_max_seq

    cfg = _mini_sep_pt_cfg(max_pos=1024, page_tokens=64)
    runner = CudaGraphBucketRunner(torch.device("cpu"))
    runner.register_buckets(
        [StepBucket(mode=ExecMode.SPEC_VERIFY, rows=[1], contexts=[1024])]
    )
    ctx_regime = context_regime_for_max_seq(cfg, 66)
    variant = _make_verify_variant(
        ctx_regime,
        2,
        any_stochastic=False,
        has_q_logits=False,
        engram_active=False,
        variant_filtered=False,
        banned_cap=0,
        use_direct_slab=False,
        use_greedy_banned_bitmask=False,
        use_fused_logits_banned_bitmask=False,
        use_local_topk_fast_path=False,
        topk_fast_k=0,
        use_async_rec272=False,
    )
    key = (ExecMode.SPEC_VERIFY, 1, variant)
    populate_called = [False]

    def fail_populate(**_kwargs):
        populate_called[0] = True
        return True

    fake_buf = SimpleNamespace(
        _use_gpu_gather=True,
        ragged_verify=False,
        populate_verify=fail_populate,
    )
    buffers_read = [False]

    class _GuardedBuffers(dict):
        def get(self, k, default=None):
            buffers_read[0] = True
            return super().get(k, default)

        def __getitem__(self, k):
            buffers_read[0] = True
            return super().__getitem__(k)

    runner._graphs[key] = object()
    runner._static_buffers = _GuardedBuffers({key: fake_buf})
    runner.resident = False

    executor = SpecVerifyExecutor.__new__(SpecVerifyExecutor)
    executor.cfg = cfg
    executor.cuda_graph_runner = runner
    executor.workspace = _verify_workspace()
    executor.model = SimpleNamespace()
    executor.device = torch.device("cuda")
    executor._native_filt_avail = True
    executor.mask_ring = None
    executor._filter_aux_bufs = {}
    executor._fused_greedy_argmax_ok = True
    executor.engram_controller = None
    executor.constraint_eos_id = -1

    with pytest.raises(RuntimeError, match="decode buffers are offloaded"):
        executor.execute(
            member_slots=[0],
            member_positions=[64],
            member_tokens=[[1, 2]],
            temperatures=[0.0],
        )
    assert not buffers_read[0]
    assert not populate_called[0]
