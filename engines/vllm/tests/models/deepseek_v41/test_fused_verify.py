# SPDX-License-Identifier: Apache-2.0
"""Single-graph draft and verification for small batches."""

from __future__ import annotations

import hashlib
import os
from typing import Any

import pytest
import torch
import torch.multiprocessing as mp

from tests.keel.helpers.contracts import admit_graph_slot, bind_graph_pools
from tests.keel.helpers.distributed import free_port
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.contract import (
    FUSED_SPEC_FAST_FEATURE,
    FUSED_SPEC_FAST_MAX_BATCH,
    fused_spec_fast_enabled,
)
from vllm.keel.models.deepseek_v41.engine import (
    DeepSeekV41KeelEngine,
    _parse_precapture_variant_dims,
)
from vllm.keel.models.deepseek_v41.graph_precapture import precapture_engine_cuda_graphs
from vllm.keel.models.deepseek_v41.sampling import has_native_filtered_sampling
from vllm.keel.models.deepseek_v41.step_context import DeepSeekV41StepMetadataBuilder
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
REQUIRES_TP4_SM90 = pytest.mark.skipif(
    not (
        CUDA_AVAILABLE
        and torch.cuda.device_count() >= 4
        and torch.cuda.get_device_capability()[0] >= 9
        and has_native_filtered_sampling()
    ),
    reason="Requires 4x Hopper (SM90+) GPUs with native filtered sampling ops",
)


def _mini_cfg(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 256,
    num_draft_layers: int = 1,
    max_spec_tokens: int = 5,
    dspark_markov_rank: int = 16,
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=4,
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
        compress_ratios=(0, 0, 2, 1),
        kv_source_layer_ids=(2, 3),
        index_source_layer_ids=(2, 3),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=2,
        candidate_topk_blocks=16,
        candidate_block_size=8,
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
        engram_layer_ids=(),
        engram_raw_config={},
        num_draft_layers=num_draft_layers,
        dspark_target_layer_ids=(2, 3),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=dspark_markov_rank,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
        max_spec_tokens=max_spec_tokens,
    )


def _make_plan(offer: dict[str, Any]) -> dict[str, Any]:
    return dict(
        identity=offer["identity"],
        execution=offer["execution_options"][0],
        roles=offer["roles"],
        cache=offer["cache_options"][0],
        backing=offer["backing_options"][0],
        movement=offer["movement_options"][0],
        generation=offer["generation"],
        aux=offer["aux"],
        limits=offer["limits"],
        extensions=offer["extensions"],
        resources=dict(
            strict_graph_capture=False,
            allow_eager_fallback_shapes=[],
            requires_kv_preservation=False,
            reserved_private_peak_bytes=0,
        ),
    )


class _DeterministicSpecModel:
    """Deterministic toy GPU model with trunk + Markov draft for exact split vs fused tests."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        device: torch.device,
        *,
        rank: int = 0,
        tp_size: int = 1,
        seed: int = 20261219,
    ) -> None:
        self.cfg = cfg
        self.workspace = workspace
        self.device = device
        self.rank = rank
        self.tp_size = tp_size
        self.engram = None
        self.aux_streams = None

        g = torch.Generator(device=device)
        g.manual_seed(seed)
        h = cfg.hidden_size
        v = cfg.vocab_size
        assert v % tp_size == 0
        local_v = v // tp_size
        v_beg = rank * local_v
        v_end = v_beg + local_v

        embed_full = (
            torch.randn((v, h), generator=g, dtype=torch.bfloat16, device=device) * 0.15
        )
        lm_w_full = (
            torch.randn((v, h), generator=g, dtype=torch.bfloat16, device=device) * 0.15
        )
        w1_full = (
            torch.randn(
                (v, cfg.dspark_markov_rank), generator=g, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )
        w2_full = (
            torch.randn(
                (v, cfg.dspark_markov_rank), generator=g, dtype=torch.bfloat16, device=device
            )
            * 0.1
        )

        self._embed = embed_full
        self._lm_w = lm_w_full[v_beg:v_end].contiguous()
        self.lm_head = type("_LmHead", (), {"weight": self._lm_w})()
        self._native_bf16_lm_head_weight = self._lm_w
        self.draft = _DeterministicDraft(
            cfg, self._embed, self._lm_w, w1_full, w2_full[v_beg:v_end].contiguous()
        )

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
        *,
        engram_ref: Any = None,
        engram_staging: Any = None,
        member_media_spans: Any = None,
        capture_dspark_aux: bool = False,
        static_engram_inputs: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (step_meta, engram_ref, engram_staging, member_media_spans, static_engram_inputs)
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.002).unsqueeze(-1).to(torch.bfloat16)
        h = self._embed.index_select(0, ids) + pos_f
        aux = h if capture_dspark_aux else None
        return h, aux

    def compute_sharded_logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.matmul(hidden.float(), self._lm_w.float().t())

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.compute_sharded_logits_from_hidden(hidden)

    def compute_sharded_greedy_argmax_from_hidden(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0, **_kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.compute_sharded_logits_from_hidden(hidden)
        vals, idx = logits.max(dim=-1)
        return vals.to(torch.float32).contiguous(), (idx.to(torch.int32) + int(vocab_begin)).contiguous()

    def compute_sharded_greedy_argmax(
        self, hidden: torch.Tensor, *, vocab_begin: int = 0, **_kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.compute_sharded_greedy_argmax_from_hidden(hidden, vocab_begin=vocab_begin)


class _DeterministicDraft:
    def __init__(
        self,
        cfg: DeepSeekV41Config,
        embed: torch.Tensor,
        lm_w: torch.Tensor,
        w1: torch.Tensor,
        w2_local: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self._embed = embed
        self._lm_w = lm_w
        self._w1 = w1
        self._w2_local = w2_local

    def markov_w1_weight(self) -> torch.Tensor:
        return self._w1

    def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
        _ = (rank, tp_size)
        return self._w2_local

    def combine_target_aux(self, main_h: torch.Tensor) -> torch.Tensor:
        return main_h

    def seed_context_kv_planar(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        req_slot_ids: torch.Tensor,
        row_requests: torch.Tensor,
    ) -> None:
        _ = (main_x, positions, req_slot_ids, row_requests)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: Any,
    ) -> torch.Tensor:
        _ = step_meta
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.002).unsqueeze(-1).to(torch.bfloat16)
        return self._embed.index_select(0, ids) + pos_f

    def compute_sharded_base_logits(
        self,
        head_hidden: torch.Tensor,
        *,
        block_size: int | None = None,
        active_steps: int | None = None,
    ) -> torch.Tensor:
        if block_size is not None and active_steps is not None and 0 < active_steps < block_size:
            b = head_hidden.shape[0] // block_size
            head_hidden = (
                head_hidden.view(b, block_size, -1)[:, :active_steps, :]
                .reshape(b * active_steps, -1)
            )
        return torch.matmul(head_hidden.float(), self._lm_w.float().t())


def _build_gpu_engine(
    *,
    device: torch.device,
    max_spec_tokens: int = 5,
    max_seqs: int = 16,
    num_pages: int = 64,
    rank: int = 0,
    tp_size: int = 1,
    eng_seed: int = 20261219,
    enable_fused_precapture: bool = True,
    hx_handle: int = -1,
    markov_hx_handle: int = -1,
) -> DeepSeekV41KeelEngine:
    cfg = _mini_cfg(
        vocab_size=129280,
        hidden_size=256,
        num_draft_layers=1,
        max_spec_tokens=max_spec_tokens,
        dspark_markov_rank=256,
    )
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        rank=rank,
        tp_size=tp_size,
        max_seqs=max_seqs,
        max_batch_tokens=256,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=True,
        dry_run=False,
        device=device,
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=max_seqs, max_batch_tokens=256, device=device, include_draft=True
    )
    eng.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, eng.workspace)
    eng.model = _DeterministicSpecModel(
        cfg, eng.workspace, device=device, rank=rank, tp_size=tp_size, seed=eng_seed
    )
    if hx_handle >= 0:
        eng._hx_handle = hx_handle
    if markov_hx_handle >= 0:
        eng._markov_hx_handle = markov_hx_handle
    eng._init_spec_executors()
    eng._loaded = True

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

    offer = eng.offer("0123456789abcdef0123456789abcdef")
    eng.select(_make_plan(offer))
    bind_graph_pools(eng, num_pages)

    from vllm.keel.models.deepseek_v41.kernel_types import StepBucket

    buckets = [
        StepBucket(mode=p.ExecMode.DECODE, rows=[1, 2, 4, 8], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_DRAFT, rows=[1, 2, 4, 8], contexts=[]),
        StepBucket(mode=p.ExecMode.SPEC_VERIFY, rows=[1, 2, 4, 8], contexts=[]),
    ]
    eng.cuda_graph_runner.register_buckets(buckets)
    assert eng.mtp_executor is not None and eng.verify_executor is not None
    eng.mtp_executor.set_cuda_graph_runner(eng.cuda_graph_runner)
    eng.mtp_executor.prepare(max_seqs=max_seqs)
    eng.verify_executor.set_cuda_graph_runner(eng.cuda_graph_runner)

    prev_env = os.environ.get("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST")
    os.environ["KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST"] = "1" if enable_fused_precapture else "0"
    try:
        captured = precapture_engine_cuda_graphs(
            eng,
            buckets,
            ctx_regimes=(0,),
            spec_widths=(4, 5) if max_spec_tokens >= 5 else (max_spec_tokens,),
            unified=True,
        )
        assert captured > 0 and len(eng.cuda_graph_runner._failed_keys) == 0, (
            f"Precapture failed: captured={captured}, failed={eng.cuda_graph_runner._failed_keys}"
        )
    finally:
        if prev_env is None:
            os.environ.pop("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", None)
        else:
            os.environ["KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST"] = prev_env
    return eng


def _admit_slots_and_seed(
    eng: DeepSeekV41KeelEngine,
    num_reqs: int,
    *,
    temperature: float,
    top_p: float = 1.0,
    max_new_tokens: int = 128,
    pages_per_req: int = 4,
    start_ticket: int = 1,
) -> int:
    ops_list: list[Any] = []
    for s in range(num_reqs):
        sp = SamplingParams(temperature=temperature, top_p=top_p, top_k=-1, seed=1000 + s)
        pages = [1 + s * pages_per_req + j for j in range(pages_per_req)]
        ops_list.extend(admit_graph_slot(s, sp, pages, max_new_tokens))
    done = eng.run_batch(c.StepSubmit(start_ticket, ops_list))
    assert all(x.status == p.OpStatusKind.OK for x in done.op_statuses)

    # Seed position 0 -> 1 and last_sampled_token via 1 Prefill step on all slots.
    prefill_members = [
        c.StepMember(
            c.SlotRef(s, 1),
            p.StepAction.PREFILL,
            p.InputSource.TOKENS,
            None,
            0,
            1,
            0,
            0,
            p.MEMBER_FLAG_SAMPLE,
            s,
            1,
            0,
            0,
        )
        for s in range(num_reqs)
    ]
    prefill_batch = c.StepBatch(
        p.StepShape(p.ExecMode.PREFILL, num_reqs, num_reqs, 1, 0, 0),
        num_reqs,
        None,
        prefill_members,
        [20 + s for s in range(num_reqs)],
        0,
        b"",
    )
    pf_done = eng.run_batch(c.StepSubmit(start_ticket + 1, [], prefill_batch))
    assert all(r.status == p.MemberStatus.OK for r in pf_done.results)
    return start_ticket + 1


# ---------------------------------------------------------------------------
# 1. Pure CPU / protocol tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [4, 5])
def test_fused_capture_shape_counts_anchor_and_keeps_context(k: int) -> None:
    variant = ("fused_spec", 2, True, k, k < 5, True, True)
    rows, block, flags = _parse_precapture_variant_dims(p.ExecMode.DECODE, 8, variant)
    assert (rows, block, flags[0]) == (8 * (k + 1), k + 1, 2)


def test_fused_spec_fast_capability_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _mini_cfg(max_spec_tokens=5)
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        rank=0,
        tp_size=1,
        max_seqs=16,
        max_batch_tokens=256,
        page_tokens=64,
        enable_draft=True,
        enable_cuda_graph=False,
        dry_run=True,
        device=torch.device("cpu"),
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=16, max_batch_tokens=256, device=torch.device("cpu"), include_draft=True
    )
    eng._loaded = True
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    assert fused_spec_fast_enabled()
    offer_on = eng.offer("0123456789abcdef0123456789abcdef")
    ext_map = {f"{d['namespace']}.{d['name']}": d for d in offer_on["extensions"]}
    assert FUSED_SPEC_FAST_FEATURE in ext_map
    desc = ext_map[FUSED_SPEC_FAST_FEATURE]
    expected_digest = hashlib.sha256(
        b"vendor.keel.fused_spec_fast:step:v1"
    ).hexdigest()
    assert desc["schema_digest"] == expected_digest
    assert desc["scope"] == "step"
    assert desc["max_bytes"] == 0

    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "0")
    assert not fused_spec_fast_enabled()
    offer_off = eng.offer("0123456789abcdef0123456789abcdef")
    ext_names_off = {f"{d['namespace']}.{d['name']}" for d in offer_off["extensions"]}
    assert FUSED_SPEC_FAST_FEATURE not in ext_names_off
    assert FUSED_SPEC_FAST_MAX_BATCH == 8


def test_step_engine_dry_run_fused_spec_parity_and_budget_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    cfg = _mini_cfg(max_spec_tokens=5)

    def _make_dry_engine() -> DeepSeekV41KeelEngine:
        e = DeepSeekV41KeelEngine(
            config=cfg,
            rank=0,
            tp_size=1,
            max_seqs=8,
            max_batch_tokens=128,
            page_tokens=64,
            enable_draft=True,
            enable_cuda_graph=False,
            dry_run=True,
            device=torch.device("cpu"),
        )
        e.workspace = DeepSeekV41Workspace(
            cfg, max_seqs=8, max_batch_tokens=128, device=torch.device("cpu"), include_draft=True
        )
        e.meta_builder = DeepSeekV41StepMetadataBuilder(cfg, e.workspace)
        e._loaded = True
        offer = e.offer("0123456789abcdef0123456789abcdef")
        e.select(_make_plan(offer))
        bind_graph_pools(e, 32)
        return e

    eng_split = _make_dry_engine()
    eng_fused = _make_dry_engine()
    t_s = _admit_slots_and_seed(eng_split, 2, temperature=0.0, max_new_tokens=7)
    t_f = _admit_slots_and_seed(eng_fused, 2, temperature=0.0, max_new_tokens=7)

    # Compare 3 steps (including budget truncation near max_new_tokens=7).
    split_toks = [[], []]
    fused_toks = [[], []]
    for _ in range(3):
        live_s = [s for s in range(2) if not eng_split.slots.get(s).finished]
        if not live_s:
            break
        d_members = [
            c.StepMember(
                c.SlotRef(s, 1),
                p.StepAction.DRAFT,
                p.InputSource.CHAINED,
                c.ChainedInput(c.SlotRef(s, 1), eng_split.slots.get(s).producer, p.ChainResultKind.LAST_SAMPLED),
                4,
                4,
                eng_split.slots.get(s).position,
                0,
                0,
                0,
                0,
                0,
                0,
            )
            for s in live_s
        ]
        t_s += 1
        d_done = eng_split.run_batch(
            c.StepSubmit(
                t_s,
                [],
                c.StepBatch(
                    p.StepShape(p.ExecMode.SPEC_DRAFT, len(live_s), len(live_s) * 4, 64, 4, 0),
                    len(live_s) * 4,
                    None,
                    d_members,
                    [],
                    0,
                    b"",
                ),
            )
        )
        assert all(r.status == p.MemberStatus.OK for r in d_done.results)
        v_members = [
            c.StepMember(
                c.SlotRef(s, 1),
                p.StepAction.VERIFY,
                p.InputSource.CHAINED,
                c.ChainedInput(c.SlotRef(s, 1), t_s, p.ChainResultKind.DRAFT_PROPOSAL),
                4,
                5,
                eng_split.slots.get(s).position,
                0,
                p.MEMBER_FLAG_SAMPLE,
                0,
                0,
                0,
                0,
            )
            for s in live_s
        ]
        t_s += 1
        v_done = eng_split.run_batch(
            c.StepSubmit(
                t_s,
                [],
                c.StepBatch(
                    p.StepShape(p.ExecMode.SPEC_VERIFY, len(live_s), len(live_s) * 5, 64, 4, 0),
                    len(live_s) * 5,
                    None,
                    v_members,
                    [],
                    0,
                    b"",
                ),
            )
        )
        for s, r in zip(live_s, v_done.results, strict=True):
            split_toks[s].extend(r.tokens)

        f_members = [
            c.StepMember(
                c.SlotRef(s, 1),
                p.StepAction.DECODE,
                p.InputSource.CHAINED,
                c.ChainedInput(c.SlotRef(s, 1), eng_fused.slots.get(s).producer, p.ChainResultKind.LAST_SAMPLED),
                4,
                5,
                eng_fused.slots.get(s).position,
                0,
                p.MEMBER_FLAG_SAMPLE,
                0,
                0,
                0,
                0,
            )
            for s in live_s
        ]
        t_f += 1
        f_done = eng_fused.run_batch(
            c.StepSubmit(
                t_f,
                [],
                c.StepBatch(
                    p.StepShape(p.ExecMode.DECODE, len(live_s), len(live_s) * 5, 64, 4, 0),
                    len(live_s) * 5,
                    None,
                    f_members,
                    [],
                    0,
                    b"",
                ),
            )
        )
        assert all(r.status == p.MemberStatus.OK for r in f_done.results)
        for s, r in zip(live_s, f_done.results, strict=True):
            fused_toks[s].extend(r.tokens)

    assert fused_toks == split_toks
    assert all(len(t) == 6 for t in fused_toks)  # 1 from prefill + 6 from decode = max_new_tokens=7


# ---------------------------------------------------------------------------
# 2. SM90 GPU single-graph equivalence, Depth-2 overlap, EOS/fallback tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@REQUIRES_SM90
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
@pytest.mark.parametrize("spec_k", [4, 5])
@pytest.mark.parametrize("temperature", [0.0, 0.6])
def test_gpu_fused_spec_bit_exact_parity_greedy_and_stochastic(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    spec_k: int,
    temperature: float,
) -> None:
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    device = torch.device("cuda:0")
    eng_split = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=False)
    eng_fused = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=True)
    try:
        top_p = 0.95 if temperature > 0.0 else 1.0
        t_s = _admit_slots_and_seed(eng_split, batch_size, temperature=temperature, top_p=top_p)
        t_f = _admit_slots_and_seed(eng_fused, batch_size, temperature=temperature, top_p=top_p)

        for step_idx in range(6):
            # Split Draft + Verify
            d_members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.DRAFT,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), eng_split.slots.get(s).producer, p.ChainResultKind.LAST_SAMPLED),
                    spec_k,
                    spec_k,
                    eng_split.slots.get(s).position,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            t_s += 1
            d_done = eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_DRAFT, batch_size, batch_size * spec_k, 1024, spec_k, 0),
                        batch_size * spec_k,
                        None,
                        d_members,
                        [],
                        0,
                        b"",
                    ),
                )
            )
            assert all(r.status == p.MemberStatus.OK for r in d_done.results)

            v_members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.VERIFY,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), t_s, p.ChainResultKind.DRAFT_PROPOSAL),
                    spec_k,
                    spec_k + 1,
                    eng_split.slots.get(s).position,
                    0,
                    p.MEMBER_FLAG_SAMPLE,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            t_s += 1
            v_done = eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_VERIFY, batch_size, batch_size * (spec_k + 1), 1024, spec_k, 0),
                        batch_size * (spec_k + 1),
                        None,
                        v_members,
                        [],
                        0,
                        b"",
                    ),
                )
            )

            # Single-graph FusedSpec
            f_members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.DECODE,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), eng_fused.slots.get(s).producer, p.ChainResultKind.LAST_SAMPLED),
                    spec_k,
                    spec_k + 1,
                    eng_fused.slots.get(s).position,
                    0,
                    p.MEMBER_FLAG_SAMPLE,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            t_f += 1
            f_done = eng_fused.run_batch(
                c.StepSubmit(
                    t_f,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.DECODE, batch_size, batch_size * (spec_k + 1), 1024, spec_k, 0),
                        batch_size * (spec_k + 1),
                        None,
                        f_members,
                        [],
                        0,
                        b"",
                    ),
                )
            )

            for s in range(batch_size):
                rs = v_done.results[s]
                rf = f_done.results[s]
                assert rf.status == p.MemberStatus.OK
                assert rf.tokens == rs.tokens, f"step={step_idx} slot={s} tokens mismatch"
                assert rf.accepted_proposals == rs.accepted_proposals
                assert rf.committed_pos == rs.committed_pos
                assert rf.finish_reason == rs.finish_reason

        assert eng_fused._fused_spec_cg_replays == 6
        assert eng_fused._fused_spec_fallbacks == 0
        assert eng_fused.runtime_cg_captures == 0
        assert eng_fused.eager_decode_fallbacks == 0

        # Exact workspace SWA / RNG / last_sampled_tokens parity!
        ws_s = eng_split.workspace
        ws_f = eng_fused.workspace
        assert ws_s is not None and ws_f is not None
        for attr in (
            "swa_early_valid_begin",
            "swa_early_valid_end",
            "swa_late_valid_begin",
            "swa_late_valid_end",
            "swa_draft_valid_begin",
            "swa_draft_valid_end",
            "rng_counter",
            "last_sampled_tokens",
        ):
            assert torch.equal(
                getattr(ws_f, attr)[:batch_size],
                getattr(ws_s, attr)[:batch_size],
            ), f"workspace.{attr} mismatch"
    finally:
        eng_split.shutdown()
        eng_fused.shutdown()


@pytest.mark.gpu
@REQUIRES_SM90
def test_fused_fault_discards_dependent_result() -> None:
    eng = _build_gpu_engine(device=torch.device("cuda:0"))
    try:
        ticket = _admit_slots_and_seed(eng, 1, temperature=0.6)
        # Empty target support at the producer must fence the queued consumer.
        eng.model.lm_head.weight.fill_(float("nan"))
        ref = c.SlotRef(0, 1)
        pair = []
        for i in range(2):
            member = c.StepMember(
                ref, p.StepAction.DECODE, p.InputSource.CHAINED,
                c.ChainedInput(ref, ticket + i, p.ChainResultKind.LAST_SAMPLED),
                4, 5, 1 + 5 * i, 0,
                p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_DEPENDENT_POS if i else 0),
                0, 0, 0, 0,
            )
            batch = c.StepBatch(
                p.StepShape(p.ExecMode.DECODE, 1, 5, 1024, 4, 0),
                5, None, [member], [], 0, b"",
            )
            pair.append(c.encode_step_submit(c.StepSubmit(ticket + i + 1, [], batch)))
        first, second = map(c.decode_step_done, eng.run_batches_raw_pipelined(pair))
        assert first.results[0].status == p.MemberStatus.FAULT
        assert second.results[0].status == p.MemberStatus.SKIPPED
        assert second.results[0].tokens == []
    finally:
        eng.shutdown()


@pytest.mark.gpu
@REQUIRES_SM90
@pytest.mark.parametrize("batch_size,spec_k,temperature", [(1, 5, 0.6), (4, 4, 0.0), (8, 5, 0.6)])
def test_gpu_fused_spec_depth2_overlap_and_eos_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    spec_k: int,
    temperature: float,
) -> None:
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    device = torch.device("cuda:0")
    eng_ref = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=True)
    eng_d2 = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=True)
    try:
        top_p = 0.95 if temperature > 0.0 else 1.0
        t_ref = _admit_slots_and_seed(eng_ref, batch_size, temperature=temperature, top_p=top_p)
        t_d2 = _admit_slots_and_seed(eng_d2, batch_size, temperature=temperature, top_p=top_p)

        # Reference: 6 non-overlapped FusedSpec steps.
        ref_tokens = [[] for _ in range(batch_size)]
        for _ in range(6):
            members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.DECODE,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), t_ref, p.ChainResultKind.LAST_SAMPLED),
                    spec_k,
                    spec_k + 1,
                    eng_ref.slots.get(s).position,
                    0,
                    p.MEMBER_FLAG_SAMPLE,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            t_ref += 1
            done = eng_ref.run_batch(
                c.StepSubmit(
                    t_ref,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.DECODE, batch_size, batch_size * (spec_k + 1), 1024, spec_k, 0),
                        batch_size * (spec_k + 1),
                        None,
                        members,
                        [],
                        0,
                        b"",
                    ),
                )
            )
            for s, r in enumerate(done.results):
                ref_tokens[s].extend(r.tokens)

        # Depth-2 overlapped chain: submit all 6 dependent FusedSpec tickets in one raw pipeline call!
        raw_submits = []
        prev_t = t_d2
        for step_i in range(6):
            cur_t = prev_t + 1
            flags = p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_DEPENDENT_POS if step_i > 0 else 0)
            members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.DECODE,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), prev_t, p.ChainResultKind.LAST_SAMPLED),
                    spec_k,
                    spec_k + 1,
                    1 + step_i * (spec_k + 1),
                    0,
                    flags,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            sub = c.StepSubmit(
                cur_t,
                [],
                c.StepBatch(
                    p.StepShape(p.ExecMode.DECODE, batch_size, batch_size * (spec_k + 1), 1024, spec_k, 0),
                    batch_size * (spec_k + 1),
                    None,
                    members,
                    [],
                    0,
                    b"",
                ),
            )
            raw_submits.append(c.encode_step_submit(sub))
            prev_t = cur_t

        raw_dones = eng_d2.run_batches_raw_pipelined(raw_submits)
        assert len(raw_dones) == 6
        assert eng_d2._last_zero_sync_overlaps == 5
        assert eng_d2._fused_spec_cg_replays == 6
        assert eng_d2._fused_spec_fallbacks == 0
        assert eng_d2.runtime_cg_captures == 0
        assert eng_d2.eager_decode_fallbacks == 0

        d2_tokens = [[] for _ in range(batch_size)]
        for raw_d in raw_dones:
            done = c.decode_step_done(raw_d)
            for s, r in enumerate(done.results):
                assert r.status == p.MemberStatus.OK
                d2_tokens[s].extend(r.tokens)
        assert d2_tokens == ref_tokens

        # Exact workspace parity after 6 Depth-2 overlapped steps!
        for attr in ("swa_early_valid_end", "swa_late_valid_end", "swa_draft_valid_end", "rng_counter", "last_sampled_tokens"):
            assert torch.equal(
                getattr(eng_d2.workspace, attr)[:batch_size],
                getattr(eng_ref.workspace, attr)[:batch_size],
            ), f"Depth-2 workspace.{attr} mismatch"

        # Verify EOS / max_new_tokens invalidation during Depth-2 overlap!
        # Lower slot 0's max_new_tokens so the very next step finishes it while step+1 is already queued.
        st0 = eng_d2.slots.get(0)
        assert st0 is not None
        st0.max_new_tokens = st0.generated + 1
        pair_raw = []
        for i in range(2):
            cur_t = prev_t + 1
            flags = p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_DEPENDENT_POS if i > 0 else 0)
            members = [
                c.StepMember(
                    c.SlotRef(s, 1),
                    p.StepAction.DECODE,
                    p.InputSource.CHAINED,
                    c.ChainedInput(c.SlotRef(s, 1), prev_t, p.ChainResultKind.LAST_SAMPLED),
                    spec_k,
                    spec_k + 1,
                    eng_d2.slots.get(s).position + i * (spec_k + 1),
                    0,
                    flags,
                    0,
                    0,
                    0,
                    0,
                )
                for s in range(batch_size)
            ]
            pair_raw.append(
                c.encode_step_submit(
                    c.StepSubmit(
                        cur_t,
                        [],
                        c.StepBatch(
                            p.StepShape(p.ExecMode.DECODE, batch_size, batch_size * (spec_k + 1), 1024, spec_k, 0),
                            batch_size * (spec_k + 1),
                            None,
                            members,
                            [],
                            0,
                            b"",
                        ),
                    )
                )
            )
            prev_t = cur_t

        pair_dones = [c.decode_step_done(b) for b in eng_d2.run_batches_raw_pipelined(pair_raw)]
        assert pair_dones[0].results[0].finish_reason == p.FinishReason.LENGTH
        assert len(pair_dones[0].results[0].tokens) == 1
        assert pair_dones[1].results[0].status == p.MemberStatus.SKIPPED
        assert st0.generated == st0.max_new_tokens
        assert st0.position == pair_dones[0].results[0].committed_pos
        if batch_size > 1:
            assert pair_dones[1].results[1].status == p.MemberStatus.OK
    finally:
        eng_ref.shutdown()
        eng_d2.shutdown()


def _make_tp4_hx(rank: int, world_size: int, row_cap: int = 256) -> int:
    import torch.distributed as dist

    handle = int(ops.hx_create(rank, world_size, row_cap, use_ipc=True))
    blob = ops.hx_export_blob(handle).detach().cpu().contiguous()
    blobs = [None] * world_size
    dist.all_gather_object(blobs, bytes(blob.tolist()))
    all_blobs = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8).contiguous()
    ops.hx_import_blobs(handle, all_blobs)
    ops.hx_prepare(handle)
    dist.barrier()
    return handle


def _tp4_fused_worker(rank: int, world_size: int, port: int, out_q: Any) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG"] = "1"
    os.environ["KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST"] = "1"

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    eng_split = None
    eng_fused = None
    try:
        hx_split = _make_tp4_hx(rank, world_size, row_cap=256)
        mhx_split = _make_tp4_hx(rank, world_size, row_cap=256)
        hx_fused = _make_tp4_hx(rank, world_size, row_cap=256)
        mhx_fused = _make_tp4_hx(rank, world_size, row_cap=256)
        eng_split = _build_gpu_engine(
            device=device,
            max_spec_tokens=5,
            rank=rank,
            tp_size=world_size,
            enable_fused_precapture=False,
            hx_handle=hx_split,
            markov_hx_handle=mhx_split,
        )
        eng_fused = _build_gpu_engine(
            device=device,
            max_spec_tokens=5,
            rank=rank,
            tp_size=world_size,
            enable_fused_precapture=True,
            hx_handle=hx_fused,
            markov_hx_handle=mhx_fused,
        )
        os.environ["KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST"] = "1"

        t_s = _admit_slots_and_seed(eng_split, 4, temperature=0.6, top_p=0.95)
        t_f = _admit_slots_and_seed(eng_fused, 4, temperature=0.6, top_p=0.95)

        split_toks = [[] for _ in range(4)]
        for _ in range(4):
            t_s += 1
            d_sub = c.StepSubmit(
                t_s,
                [],
                c.StepBatch(
                    p.StepShape(p.ExecMode.SPEC_DRAFT, 4, 20, 1024, 5, 0),
                    20,
                    None,
                    [
                        c.StepMember(
                            c.SlotRef(s, 1),
                            p.StepAction.DRAFT,
                            p.InputSource.CHAINED,
                            c.ChainedInput(c.SlotRef(s, 1), eng_split.slots.get(s).producer, p.ChainResultKind.LAST_SAMPLED),
                            5,
                            5,
                            eng_split.slots.get(s).position,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        )
                        for s in range(4)
                    ],
                    [],
                    0,
                    b"",
                ),
            )
            eng_split.run_batch(d_sub)
            t_s += 1
            v_done = eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_VERIFY, 4, 24, 1024, 5, 0),
                        24,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.VERIFY,
                                p.InputSource.CHAINED,
                                c.ChainedInput(c.SlotRef(s, 1), t_s - 1, p.ChainResultKind.DRAFT_PROPOSAL),
                                5,
                                6,
                                eng_split.slots.get(s).position,
                                0,
                                p.MEMBER_FLAG_SAMPLE,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(4)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            for s, r in enumerate(v_done.results):
                split_toks[s].extend(r.tokens)

        raw_fused = []
        prev_t = t_f
        for i in range(4):
            cur_t = prev_t + 1
            flags = p.MEMBER_FLAG_SAMPLE | (p.MEMBER_FLAG_DEPENDENT_POS if i > 0 else 0)
            raw_fused.append(
                c.encode_step_submit(
                    c.StepSubmit(
                        cur_t,
                        [],
                        c.StepBatch(
                            p.StepShape(p.ExecMode.DECODE, 4, 24, 1024, 5, 0),
                            24,
                            None,
                            [
                                c.StepMember(
                                    c.SlotRef(s, 1),
                                    p.StepAction.DECODE,
                                    p.InputSource.CHAINED,
                                    c.ChainedInput(c.SlotRef(s, 1), prev_t, p.ChainResultKind.LAST_SAMPLED),
                                    5,
                                    6,
                                    1 + i * 6,
                                    0,
                                    flags,
                                    0,
                                    0,
                                    0,
                                    0,
                                )
                                for s in range(4)
                            ],
                            [],
                            0,
                            b"",
                        ),
                    )
                )
            )
            prev_t = cur_t

        fused_dones = [c.decode_step_done(b) for b in eng_fused.run_batches_raw_pipelined(raw_fused)]
        fused_toks = [[] for _ in range(4)]
        for done in fused_dones:
            for s, r in enumerate(done.results):
                fused_toks[s].extend(r.tokens)

        out_q.put(
            (
                rank,
                fused_toks == split_toks,
                fused_toks,
                eng_fused._fused_spec_cg_replays,
                eng_fused._fused_spec_fallbacks,
                eng_fused._last_zero_sync_overlaps,
                eng_fused.runtime_cg_captures,
                eng_fused.eager_decode_fallbacks,
            )
        )
    finally:
        if eng_split is not None:
            eng_split.shutdown()
        if eng_fused is not None:
            eng_fused.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.tp4
@pytest.mark.slow
@REQUIRES_TP4_SM90
def test_gpu_tp4_fused_spec_fast_parity() -> None:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port = free_port()
    mp.spawn(_tp4_fused_worker, args=(4, port, out_q), nprocs=4, join=True)
    results = [out_q.get(timeout=30) for _ in range(4)]
    results.sort(key=lambda x: x[0])
    ref_toks = results[0][2]
    for rank, eq, toks, replays, fallbacks, overlaps, rt_cg, eager_fb in results:
        assert eq, f"rank {rank} FusedSpec diverged from split Draft+Verify"
        assert toks == ref_toks, f"rank {rank} tokens diverged from rank 0"
        assert replays == 4
        assert fallbacks == 0
        assert overlaps == 3
        assert rt_cg == 0
        assert eager_fb == 0


@pytest.mark.gpu
@REQUIRES_SM90
@pytest.mark.parametrize("batch_size", [3, 5, 7])
def test_gpu_fused_spec_unaligned_batch_padding_parity(
    monkeypatch: pytest.MonkeyPatch, batch_size: int
) -> None:
    """B=3, 5, 7 pad cleanly into fused CUDA Graph buckets (4, 8) with bit-exact parity."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "1")
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    device = torch.device("cuda:0")
    eng_split = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=False)
    eng_fused = _build_gpu_engine(device=device, max_spec_tokens=5, enable_fused_precapture=True)
    try:
        t_s = _admit_slots_and_seed(eng_split, batch_size, temperature=0.6, top_p=0.95)
        t_f = _admit_slots_and_seed(eng_fused, batch_size, temperature=0.6, top_p=0.95)
        for _ in range(3):
            t_s += 1
            eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_DRAFT, batch_size, batch_size * 5, 1024, 5, 0),
                        batch_size * 5,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.DRAFT,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    eng_split.slots.get(s).producer,
                                    p.ChainResultKind.LAST_SAMPLED,
                                ),
                                5,
                                5,
                                eng_split.slots.get(s).position,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(batch_size)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            t_s += 1
            v_done = eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_VERIFY, batch_size, batch_size * 6, 1024, 5, 0),
                        batch_size * 6,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.VERIFY,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    t_s - 1,
                                    p.ChainResultKind.DRAFT_PROPOSAL,
                                ),
                                5,
                                6,
                                eng_split.slots.get(s).position,
                                0,
                                p.MEMBER_FLAG_SAMPLE,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(batch_size)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            t_f += 1
            f_done = eng_fused.run_batch(
                c.StepSubmit(
                    t_f,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.DECODE, batch_size, batch_size * 6, 1024, 5, 0),
                        batch_size * 6,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.DECODE,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    eng_fused.slots.get(s).producer,
                                    p.ChainResultKind.LAST_SAMPLED,
                                ),
                                5,
                                6,
                                eng_fused.slots.get(s).position,
                                0,
                                p.MEMBER_FLAG_SAMPLE,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(batch_size)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            for s in range(batch_size):
                assert f_done.results[s].tokens == v_done.results[s].tokens
                assert f_done.results[s].committed_pos == v_done.results[s].committed_pos
        assert eng_fused._fused_spec_cg_replays == 3
        assert eng_fused._fused_spec_fallbacks == 0
        assert eng_fused.runtime_cg_captures == 0
    finally:
        eng_split.shutdown()
        eng_fused.shutdown()


@pytest.mark.gpu
@REQUIRES_SM90
def test_gpu_fused_spec_fallback_on_penalties_preserves_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When repetition_penalty != 1.0, FusedSpec cleanly falls back to sequential Draft+Verify."""
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_FUSED_SPEC_FAST", "1")
    device = torch.device("cuda:0")
    eng_split = _build_gpu_engine(device=device, max_spec_tokens=4, enable_fused_precapture=False)
    eng_fused = _build_gpu_engine(device=device, max_spec_tokens=4, enable_fused_precapture=True)
    try:
        t_s = _admit_slots_and_seed(eng_split, 2, temperature=0.6, top_p=0.95)
        t_f = _admit_slots_and_seed(eng_fused, 2, temperature=0.6, top_p=0.95)
        from dataclasses import replace

        for s in range(2):
            eng_split.slots.get(s).sampling = replace(
                eng_split.slots.get(s).sampling, repetition_penalty=1.15
            )
            eng_fused.slots.get(s).sampling = replace(
                eng_fused.slots.get(s).sampling, repetition_penalty=1.15
            )
        for _ in range(2):
            t_s += 1
            eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_DRAFT, 2, 8, 1024, 4, 0),
                        8,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.DRAFT,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    eng_split.slots.get(s).producer,
                                    p.ChainResultKind.LAST_SAMPLED,
                                ),
                                4,
                                4,
                                eng_split.slots.get(s).position,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(2)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            t_s += 1
            v_done = eng_split.run_batch(
                c.StepSubmit(
                    t_s,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.SPEC_VERIFY, 2, 10, 1024, 4, 0),
                        10,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.VERIFY,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    t_s - 1,
                                    p.ChainResultKind.DRAFT_PROPOSAL,
                                ),
                                4,
                                5,
                                eng_split.slots.get(s).position,
                                0,
                                p.MEMBER_FLAG_SAMPLE,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(2)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            t_f += 1
            f_done = eng_fused.run_batch(
                c.StepSubmit(
                    t_f,
                    [],
                    c.StepBatch(
                        p.StepShape(p.ExecMode.DECODE, 2, 10, 1024, 4, 0),
                        10,
                        None,
                        [
                            c.StepMember(
                                c.SlotRef(s, 1),
                                p.StepAction.DECODE,
                                p.InputSource.CHAINED,
                                c.ChainedInput(
                                    c.SlotRef(s, 1),
                                    eng_fused.slots.get(s).producer,
                                    p.ChainResultKind.LAST_SAMPLED,
                                ),
                                4,
                                5,
                                eng_fused.slots.get(s).position,
                                0,
                                p.MEMBER_FLAG_SAMPLE,
                                0,
                                0,
                                0,
                                0,
                            )
                            for s in range(2)
                        ],
                        [],
                        0,
                        b"",
                    ),
                )
            )
            for s in range(2):
                assert f_done.results[s].tokens == v_done.results[s].tokens
                assert f_done.results[s].committed_pos == v_done.results[s].committed_pos
        assert eng_fused._fused_spec_fallbacks == 2
        assert eng_fused._fused_spec_cg_replays == 0
    finally:
        eng_split.shutdown()
        eng_fused.shutdown()


def test_fused_spec_fast_not_advertised_when_engram_enabled():
    """Models with active Engram layers omit vendor.keel.fused_spec_fast."""
    from types import SimpleNamespace

    cfg = _mini_cfg()
    eng = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=16,
        max_batch_tokens=256,
        enable_draft=True,
        enable_cuda_graph=False,
        dry_run=True,
        device=torch.device("cpu"),
    )
    eng.workspace = DeepSeekV41Workspace(
        cfg, max_seqs=16, max_batch_tokens=256, device=torch.device("cpu"), include_draft=True
    )
    eng._loaded = True
    try:
        eng.model = SimpleNamespace(engram=SimpleNamespace(enabled=True), draft=None)
        offer_on = eng.offer("0123456789abcdef0123456789abcdef")
        names_on = {f"{d['namespace']}.{d['name']}" for d in offer_on["extensions"]}
        assert FUSED_SPEC_FAST_FEATURE not in names_on

        eng.model = SimpleNamespace(engram=SimpleNamespace(enabled=False), draft=None)
        offer_off = eng.offer("0123456789abcdef0123456789abcdef")
        names_off = {f"{d['namespace']}.{d['name']}" for d in offer_off["extensions"]}
        assert FUSED_SPEC_FAST_FEATURE in names_off
    finally:
        eng.shutdown()


def test_dspark_lm_head_skips_fp8_scaled_mm_for_single_row(monkeypatch):
    """t_out == 1 must bypass torch._scaled_mm where (1, 1) x_scale is rejected."""
    from types import SimpleNamespace

    from vllm.keel.models.deepseek_v41 import dspark as dspark_mod

    called = {"scaled_mm": 0, "rmsnorm_lm_head": 0}

    def _boom(*args, **kwargs):
        called["scaled_mm"] += 1
        raise RuntimeError("rowwise scaled_mm rejects (1, 1) scale_a")

    def _fake_rmsnorm_lm_head(flat_hidden, norm_w, eps, weight, out=None, *args):
        called["rmsnorm_lm_head"] += 1
        return torch.zeros((flat_hidden.shape[0], weight.shape[0]), dtype=torch.float32)

    monkeypatch.setattr(torch, "_scaled_mm", _boom)
    monkeypatch.setattr(dspark_mod, "draft_lm_head_fp8_enabled", lambda: True)
    monkeypatch.setattr(dspark_mod, "_NATIVE_RMSNORM_QUANT_FP8", lambda *a, **kw: (None, None))
    monkeypatch.setattr(dspark_mod, "_NATIVE_RMSNORM_LM_HEAD", _fake_rmsnorm_lm_head)
    monkeypatch.setattr(dspark_mod, "_NATIVE_EDGE_CHECKED", True)

    h_dim = ops.HIDDEN_SIZE
    norm_w = torch.ones((h_dim,), dtype=torch.bfloat16)
    lm_w = torch.randn((32, h_dim), dtype=torch.bfloat16)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    class _DummyDraft:
        norm = SimpleNamespace(
            weight=norm_w.as_subclass(_FakeCudaTensor), variance_epsilon=1e-6
        )
        lm_head = SimpleNamespace(weight=lm_w.as_subclass(_FakeCudaTensor))

        def _get_fp8_lm_head_weight(self, w):
            return (w.to(torch.float8_e4m3fn).t(), torch.ones((1, w.shape[0])))

    dummy = _DummyDraft()
    hidden = torch.randn((1, h_dim), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    out = dspark_mod.KeelDSparkDraftModel.compute_sharded_base_logits(dummy, hidden)
    assert out.shape == (1, 32)
    assert called["scaled_mm"] == 0
    assert called["rmsnorm_lm_head"] == 1


def test_verify_filter_aux_buffers_double_buffers_trigger_fired_pin():
    """_VerifyFilterAuxBuffers allocates two distinct trigger_fired_pin slots for Depth-2."""
    from vllm.keel.models.deepseek_v41.spec_verify import _VerifyFilterAuxBuffers

    aux = _VerifyFilterAuxBuffers(req_cap=8, banned_cap=0, device=torch.device("cpu"))
    assert len(aux._trigger_fired_pins) == 2
    assert aux._trigger_fired_pins[0].data_ptr() != aux._trigger_fired_pins[1].data_ptr()
    assert aux.trigger_fired_pin is aux._trigger_fired_pins[0]


def test_apply_banned_bitmask_to_logits_honors_vocab_begin_for_global_mask():
    """Global banned bitmask on TP rank > 0 must index with vocab_begin offset."""
    logits = torch.zeros((2, 64), dtype=torch.float32)
    global_bm = torch.zeros((4,), dtype=torch.int32)  # 128 global tokens
    # Ban global token 3 (rank 0) and global token 67 (rank 1, local index 3).
    global_bm[0] = 1 << 3
    global_bm[2] = 1 << 3

    masked_r0 = ops._apply_banned_bitmask_to_logits(logits, global_bm, vocab_begin=0)
    masked_r1 = ops._apply_banned_bitmask_to_logits(logits, global_bm, vocab_begin=64)

    assert torch.isneginf(masked_r0[:, 3]).all()
    assert (masked_r0[:, 4] == 0.0).all()
    assert torch.isneginf(masked_r1[:, 3]).all()
    assert (masked_r1[:, 0] == 0.0).all()
    # Local token 3 on rank 1 must NOT be masked when only global token 3 is banned.
    global_bm_r0_only = torch.zeros((4,), dtype=torch.int32)
    global_bm_r0_only[0] = 1 << 3
    masked_r1_clean = ops._apply_banned_bitmask_to_logits(
        logits, global_bm_r0_only, vocab_begin=64
    )
    assert (masked_r1_clean == 0.0).all()


def test_rec272_pin_buffers_presize_and_reject_growth_when_locked():
    """Record272 pinned buffers must pre-size >= 6144 for max_batch_tokens=2048."""
    from vllm.keel.models.deepseek_v41.engram import KeelEngramController

    ctrl = KeelEngramController(
        _mini_cfg(),
        None,
        max_batch_tokens=2048,
        device=torch.device("cpu"),
    )
    ctrl._ensure_rec272_pin_buffers(64)
    assert ctrl._rec272_rows_pin is not None
    assert ctrl._rec272_rows_pin.shape[1] >= 6144
