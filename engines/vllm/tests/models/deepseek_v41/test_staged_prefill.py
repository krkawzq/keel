# SPDX-License-Identifier: Apache-2.0
"""Half prefill, full tail processing and MTP seeding."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from tests.keel.helpers.contracts import release_slot, slot_ops
from vllm.keel.ipc.protocol import (
    MEMBER_FLAG_SAMPLE,
    ExecMode,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.dspark import KeelDSparkDraftModel
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.kernel_types import (
    InputSource,
    StepBatch,
    StepMember,
    StepMemberPrefillExt,
)
from vllm.keel.models.deepseek_v41.model import (
    KeelDeepSeekV41DecoderLayer,
    KeelDeepSeekV41ForCausalLM,
)
from vllm.keel.models.deepseek_v41.step_context import (
    DeepSeekV41StepMetadataBuilder,
    LayerStepMetadata,
)
from vllm.keel.models.deepseek_v41.workspace import (
    KIND_INDEX_K,
    KIND_MLA_LATENT,
    DeepSeekV41Workspace,
)
from vllm.keel.runtime.extensions import SamplingParams

CUDA_OK = torch.cuda.is_available()


def _mini_cfg(
    *,
    num_layers: int = 6,
    hidden_size: int = 32,
    vocab_size: int = 64,
    num_draft_layers: int = 3,
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        q_lora_rank=16,
        o_lora_rank=16,
        o_groups=2,
        head_dim=32,
        qk_rope_head_dim=8,
        sliding_window=128,
        max_position_embeddings=32768,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=4,
        compress_ratios=(0, 0, 2, 1, 1, 1)[:num_layers],
        kv_source_layer_ids=(2, 3),
        index_source_layer_ids=(2, 3),
        index_n_heads=2,
        index_head_dim=16,
        index_topk=16,
        candidate_source_layer_id=3,
        candidate_topk_blocks=8,
        candidate_block_size=16,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        n_shared_experts=1,
        routed_scaling_factor=1.0,
        swiglu_limit=None,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        topk_method="noaux_tc",
        expert_dtype="fp4",
        weight_block_size=(32, 32),
        engram_layer_ids=(),
        engram_raw_config={},
        num_draft_layers=num_draft_layers,
        dspark_target_layer_ids=(num_layers - 3, num_layers - 2, num_layers),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=1,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=64,
    )


class _DeterministicParityLayer:
    """Deterministic position-local layer writing real KV/SWA tensors for exact parity checks."""

    def __init__(
        self,
        lid: int,
        cfg: DeepSeekV41Config,
        ws: DeepSeekV41Workspace,
        recorded: list[tuple[str, int, int, bool]],
    ) -> None:
        self.layer_id = lid
        self.cfg = cfg
        self.ws = ws
        self.recorded = recorded
        g = torch.Generator().manual_seed(1000 + lid)
        self.w = torch.randn((cfg.hidden_size, cfg.hidden_size), generator=g, dtype=torch.float32) * 0.1
        self.ffn = SimpleNamespace(reduce_results=True)

    def _write_long_kv(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
    ) -> None:
        if self.layer_id not in self.cfg.kv_source_layer_ids:
            return
        src_idx = self.cfg.kv_source_layer_ids.index(self.layer_id)
        if not self.ws.mla_latent_caches or not self.ws.index_k_caches:
            return
        mla_cache = self.ws.mla_latent_caches[self.layer_id]
        idx_cache = self.ws.index_k_caches[self.layer_id]
        bt = step_meta.swa_metadata.page_table
        row_reqs = step_meta.swa_metadata.row_requests
        cr = self.cfg.layer_compress_ratio(self.layer_id)
        for row_i in range(x.shape[0]):
            pos = int(positions[row_i].item())
            req_i = int(row_reqs[row_i].item())
            page_i = pos // self.cfg.page_tokens
            phys_p = int(bt[req_i, page_i].item())
            slot_in_p = (pos % self.cfg.page_tokens) // cr
            sig = int(torch.round(x[row_i].float().abs().sum() * 100.0).item()) & 0xFF
            off_m = slot_in_p * self.cfg.mla_bytes_per_token
            mla_cache[phys_p, off_m] = sig
            mla_cache[phys_p, off_m + 1] = (pos + src_idx) & 0xFF
            if idx_cache.ndim == 3:
                idx_cache[phys_p, slot_in_p, 0] = sig
                idx_cache[phys_p, slot_in_p, 1] = (pos ^ (src_idx + 1)) & 0xFF
            else:
                off_k = slot_in_p * self.cfg.index_k_bytes_per_token
                idx_cache[phys_p, off_k] = sig
                idx_cache[phys_p, off_k + 1] = (pos ^ (src_idx + 1)) & 0xFF

    def _write_swa(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
    ) -> None:
        ring = self.ws.swa_rings[self.layer_id]
        row_reqs = step_meta.swa_metadata.row_requests
        req_slots = step_meta.swa_metadata.req_slot_ids
        cap = self.ws.swa_ring_cap
        for row_i in range(x.shape[0]):
            pos = int(positions[row_i].item())
            slot = int(req_slots[int(row_reqs[row_i].item())].item())
            r_off = (pos % cap) * ops.SWA_ROW_BYTES
            sig = int(torch.round(x[row_i].float().abs().sum() * 100.0).item()) & 0xFF
            ring[slot, r_off] = sig
            ring[slot, r_off + 1] = (pos + self.layer_id) & 0xFF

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
        **kwargs: Any,
    ):
        _ = (engram_fn, kwargs)
        self.recorded.append(("fwd", self.layer_id, int(x.shape[0]), bool(skip_long_kv_write)))
        t, h = x.shape
        if residual is None:
            residual = x.unsqueeze(1).repeat(1, 4, 1)
            post_mix = torch.ones((t, 4), dtype=torch.float32, device=x.device)
            res_mix = torch.ones((t, 4, 4), dtype=torch.float32, device=x.device)
            pre_mix = torch.ones((t, 4), dtype=torch.float32, device=x.device)
        aux = x.clone() if capture_previous_aux else None
        aux_out = kwargs.get("aux_out")
        if aux is not None and aux_out is not None:
            aux_out.copy_(aux)
        if not skip_long_kv_write:
            self._write_long_kv(x, positions, step_meta)
        self._write_swa(x, positions, step_meta)
        w = self.w.to(device=x.device, dtype=torch.float32)
        y = (x.float() @ w).to(x.dtype) + x
        residual = residual + y.unsqueeze(1) * 0.25
        return y, residual, post_mix, res_mix, pre_mix, aux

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
        _ = (pre_mix, post_mix, res_mix, residual)
        self.recorded.append(("kv_only", self.layer_id, int(x.shape[0]), False))
        self._write_long_kv(x, positions, step_meta)


class _DeterministicDraftModel:
    """Deterministic draft model recording seeded rows and writing draft SWA rings."""

    def __init__(self, cfg: DeepSeekV41Config, ws: DeepSeekV41Workspace) -> None:
        self.cfg = cfg
        self.ws = ws
        self.seeded_calls: list[tuple[int, list[int]]] = []

    def combine_target_aux(self, aux: torch.Tensor) -> torch.Tensor:
        return aux[:, : self.cfg.hidden_size].contiguous()

    def seed_context_kv_planar(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        req_slot_ids: torch.Tensor,
        row_requests: torch.Tensor,
        *,
        req_min_write_pos: torch.Tensor | None = None,
    ) -> None:
        self.seeded_calls.append((int(main_x.shape[0]), positions.detach().cpu().tolist()))
        cap = self.ws.swa_ring_cap
        for row_i in range(main_x.shape[0]):
            req_i = int(row_requests[row_i].item())
            pos = int(positions[row_i].item())
            if req_min_write_pos is not None and pos < int(req_min_write_pos[req_i].item()):
                continue
            slot = int(req_slot_ids[req_i].item())
            r_off = (pos % cap) * ops.SWA_ROW_BYTES
            sig = int(torch.round(main_x[row_i].float().abs().sum() * 100.0).item()) & 0xFF
            for d_idx in range(self.cfg.num_draft_layers):
                ring = self.ws.swa_rings[self.cfg.num_hidden_layers + d_idx]
                ring[slot, r_off] = sig
                ring[slot, r_off + 1] = (pos + d_idx) & 0xFF


def _build_shell_model(
    cfg: DeepSeekV41Config,
    ws: DeepSeekV41Workspace,
    device: torch.device,
) -> tuple[KeelDeepSeekV41ForCausalLM, list[tuple[str, int, int, bool]], _DeterministicDraftModel]:
    recorded: list[tuple[str, int, int, bool]] = []
    shell = KeelDeepSeekV41ForCausalLM.__new__(KeelDeepSeekV41ForCausalLM)
    nn.Module.__init__(shell)
    shell.cfg = cfg
    shell.vllm_config = None  # type: ignore[assignment]
    shell.workspace = ws
    shell.engram = SimpleNamespace(enabled=False, layer_fn=lambda _lid: None)  # type: ignore[assignment]
    shell.vision = None
    shell.mla_backend = None  # type: ignore[assignment]
    g_emb = torch.Generator().manual_seed(77)
    emb_w = torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g_emb, dtype=torch.bfloat16)
    emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16)
    emb.weight.data.copy_(emb_w)
    shell.embed_tokens = emb.to(device)  # type: ignore[assignment]
    shell.layers = [
        _DeterministicParityLayer(i, cfg, ws, recorded) for i in range(cfg.num_hidden_layers)
    ]  # type: ignore[assignment]
    shell.norm = nn.Identity().to(device)  # type: ignore[assignment]
    g_lm = torch.Generator().manual_seed(88)
    lm_w = torch.randn((cfg.vocab_size, cfg.hidden_size), generator=g_lm, dtype=torch.bfloat16)
    shell.lm_head = SimpleNamespace(weight=lm_w.to(device), bias=None, quant_method=None)  # type: ignore[assignment]
    draft = _DeterministicDraftModel(cfg, ws)
    shell.draft = draft  # type: ignore[assignment]
    shell._target_aux_set = set(cfg.dspark_target_layer_ids)
    shell._target_aux_slot = {
        lid: pos for pos, lid in enumerate(cfg.dspark_target_layer_ids)
    }
    shell._engram_layer_set = set()
    shell._mhc_comm_handle = -1
    return shell, recorded, draft


def _bind_pools(cfg: DeepSeekV41Config, ws: DeepSeekV41Workspace, num_pages: int = 256) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    mla = [
        torch.zeros(
            (num_pages, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.mla_bytes_per_token),
            dtype=torch.uint8,
            device=ws.device,
        )
        for lid in cfg.kv_source_layer_ids
    ]
    idx = [
        torch.zeros(
            (num_pages, (cfg.page_tokens // cfg.layer_compress_ratio(lid)) * cfg.index_k_bytes_per_token),
            dtype=torch.uint8,
            device=ws.device,
        )
        for lid in cfg.kv_source_layer_ids
    ]
    ws.bind_mla_latent_pool(mla)
    ws.bind_index_k_pool(idx)
    return mla, idx


def test_pure_half_prefill_kv_bit_exact_and_skips_late_layers() -> None:
    """Pure Half-Prefill (early chunk) skips L4..5 + LM Head + DraftSeed and matches Full KV bit-exact."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    cfg = _mini_cfg()
    device = torch.device("cpu")
    ws_full = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=1024, device=device, include_draft=True)
    ws_half = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=1024, device=device, include_draft=True)
    mla_full, idx_full = _bind_pools(cfg, ws_full)
    mla_half, idx_half = _bind_pools(cfg, ws_half)

    shell_full, rec_full, _ = _build_shell_model(cfg, ws_full, device)
    shell_half, rec_half, draft_half = _build_shell_model(cfg, ws_half, device)

    seq_len = 512
    n_pages = (seq_len + 63) // 64
    pt = {(0, KIND_MLA_LATENT): list(range(n_pages)), (0, KIND_INDEX_K): list(range(n_pages))}
    toks = [i % cfg.vocab_size for i in range(seq_len)]

    b_full = DeepSeekV41StepMetadataBuilder(cfg, ws_full)
    ids_f, pos_f, meta_f = b_full.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        flat_tokens=toks,
        page_tables=pt,
        prefill_plan=None,
    )

    b_half = DeepSeekV41StepMetadataBuilder(cfg, ws_half)
    plan_half = b_half.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        member_wants_sample=[False],
        page_tables=pt,
        member_late_from=[seq_len + 1024],
        member_seed_from=[seq_len + 1024],
        enable_draft_seed=True,
    )
    assert plan_half is not None
    assert plan_half.late_row_indices.numel() == 0
    assert plan_half.late_step_meta is None
    ids_h, pos_h, meta_h = b_half.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        flat_tokens=toks,
        page_tables=pt,
        prefill_plan=plan_half,
    )

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False, **kw: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        out_f, _ = shell_full.forward_trunk(ids_f, pos_f, meta_f, capture_dspark_aux=True)
        out_h, aux_h = shell_half.forward_trunk(ids_h, pos_h, meta_h, capture_dspark_aux=True)
    finally:
        model_mod.mhc_final_collapse = orig_collapse

    assert out_f.shape == (seq_len, cfg.hidden_size)
    assert out_h.shape == (0, cfg.hidden_size)
    assert aux_h is None
    assert draft_half.seeded_calls == []
    # Only layers 0, 1, 2 forward + layer 3 write_kv_only execute; layers 4, 5 are 100% skipped.
    assert rec_half == [
        ("fwd", 0, seq_len, False),
        ("fwd", 1, seq_len, False),
        ("fwd", 2, seq_len, False),
        ("kv_only", 3, seq_len, False),
    ]
    assert len(rec_full) == cfg.num_hidden_layers
    # Long-KV caches (mla_latent + index_k) and early SWA rings are 100% bit-exact!
    for a, b in zip(mla_full, mla_half, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(idx_full, idx_half, strict=True):
        assert torch.equal(a, b)
    for lid in range(cfg.last_kv_source_layer_id):
        assert torch.equal(ws_full.swa_rings[lid][0], ws_half.swa_rings[lid][0])


@pytest.mark.parametrize("seq_len", [512, 2048])
def test_tail_full_3stage_single_req_contiguous_slice_and_parity(seq_len: int) -> None:
    """Single-req Tail-Full uses zero-copy contiguous slice and matches Full logits/KV/Draft bit-exact."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    cfg = _mini_cfg()
    device = torch.device("cpu")
    ws_full = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=seq_len, device=device, include_draft=True)
    ws_tail = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=seq_len, device=device, include_draft=True)
    mla_full, idx_full = _bind_pools(cfg, ws_full)
    mla_tail, idx_tail = _bind_pools(cfg, ws_tail)

    shell_full, _, draft_full = _build_shell_model(cfg, ws_full, device)
    shell_tail, rec_tail, draft_tail = _build_shell_model(cfg, ws_tail, device)

    n_pages = (seq_len + 63) // 64
    pt = {(0, KIND_MLA_LATENT): list(range(n_pages)), (0, KIND_INDEX_K): list(range(n_pages))}
    toks = [(i * 7 + 3) % cfg.vocab_size for i in range(seq_len)]

    b_full = DeepSeekV41StepMetadataBuilder(cfg, ws_full)
    ids_f, pos_f, meta_f = b_full.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        flat_tokens=toks,
        page_tables=pt,
    )

    b_tail = DeepSeekV41StepMetadataBuilder(cfg, ws_tail)
    plan_tail = b_tail.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        member_wants_sample=[True],
        page_tables=pt,
        late_tail_tokens=140,
        draft_seed_tail_tokens=140,
        enable_draft_seed=True,
    )
    assert plan_tail is not None
    ids_t, pos_t, meta_t = b_tail.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        flat_tokens=toks,
        page_tables=pt,
        prefill_plan=plan_tail,
    )

    # Verify CPU contiguous-slice detection (no index_select needed for single-req suffix!).
    assert shell_tail._resolve_contiguous_late_slice(plan_tail, meta_t, seq_len) == (
        seq_len - 140,
        seq_len,
    )

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False, **kw: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        out_f, aux_f = shell_full.forward_trunk(ids_f, pos_f, meta_f, capture_dspark_aux=True)
        assert aux_f is not None
        # Seed draft rings on Full baseline over trailing 128 positions.
        tail128_pos = pos_f[seq_len - 128 :]
        draft_full.seed_context_kv_planar(
            draft_full.combine_target_aux(aux_f[seq_len - 128 :]),
            tail128_pos,
            meta_f.swa_metadata.req_slot_ids,
            meta_f.swa_metadata.row_requests[seq_len - 128 :],
        )

        # Ensure index_select is NEVER called on Stage 2 gather for single-req Tail-Full!
        orig_index_select = torch.Tensor.index_select
        index_select_calls = 0

        def _counting_index_select(self_t, dim, index):
            nonlocal index_select_calls
            index_select_calls += 1
            return orig_index_select(self_t, dim, index)

        with patch.object(torch.Tensor, "index_select", _counting_index_select):
            out_t, aux_t = shell_tail.forward_trunk(ids_t, pos_t, meta_t, capture_dspark_aux=True)
    finally:
        model_mod.mhc_final_collapse = orig_collapse

    assert index_select_calls == 0, "Expected zero-copy slice without index_select for single-req Tail-Full"
    assert out_t.shape == (140, cfg.hidden_size)
    assert aux_t is not None and aux_t.shape == (140, 3 * cfg.hidden_size)
    # Final-token hidden state & logits 100% bit-exact vs Full Prefill!
    assert torch.equal(out_t[-1], out_f[-1])
    logits_f = shell_full.compute_sharded_logits(out_f[-1:])
    logits_t = shell_tail.compute_sharded_logits(out_t[-1:])
    assert torch.equal(logits_f, logits_t)
    # Long-KV caches 100% bit-exact!
    for a, b in zip(mla_full, mla_tail, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(idx_full, idx_tail, strict=True):
        assert torch.equal(a, b)
    # Draft SWA rings 100% bit-exact over trailing 128 slots!
    for d_idx in range(cfg.num_draft_layers):
        lid = cfg.num_hidden_layers + d_idx
        assert torch.equal(ws_full.swa_rings[lid][0], ws_tail.swa_rings[lid][0])
    assert int(ws_tail.swa_draft_valid_begin[0].item()) == seq_len - 128
    assert int(ws_tail.swa_draft_valid_end[0].item()) == seq_len
    assert rec_tail == [
        ("fwd", 0, seq_len, False),
        ("fwd", 1, seq_len, False),
        ("fwd", 2, seq_len, False),
        ("kv_only", 3, seq_len, False),
        ("fwd", 3, 140, True),
        ("fwd", 4, 140, False),
        ("fwd", 5, 140, False),
    ]


def test_mixed_multi_request_half_and_tail_batch_parity() -> None:
    """Mixed 4-req batch (2 Half-Prefill + 2 Tail-Full) matches Full Prefill per request."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    cfg = _mini_cfg()
    device = torch.device("cpu")
    ws_full = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=2048, device=device, include_draft=True)
    ws_mix = DeepSeekV41Workspace(cfg, max_seqs=4, max_batch_tokens=2048, device=device, include_draft=True)
    mla_full, idx_full = _bind_pools(cfg, ws_full, num_pages=256)
    mla_mix, idx_mix = _bind_pools(cfg, ws_mix, num_pages=256)

    shell_full, _, _ = _build_shell_model(cfg, ws_full, device)
    shell_mix, rec_mix, draft_mix = _build_shell_model(cfg, ws_mix, device)

    qlens = [256, 300, 192, 260]
    total_t = sum(qlens)
    pt: dict[tuple[int, int], list[int]] = {}
    p_cur = 0
    for s, q in enumerate(qlens):
        np_s = (q + 63) // 64
        pages_s = list(range(p_cur, p_cur + np_s))
        pt[(s, KIND_MLA_LATENT)] = pages_s
        pt[(s, KIND_INDEX_K)] = pages_s
        p_cur += np_s
    toks = [(i * 11 + 5) % cfg.vocab_size for i in range(total_t)]

    # Requests 0 & 2: Pure Half-Prefill (non-final chunks); Requests 1 & 3: Tail-Full (last 140).
    late_froms = [4096, 300 - 140, 4096, 260 - 140]
    wants = [False, True, False, True]

    b_full = DeepSeekV41StepMetadataBuilder(cfg, ws_full)
    ids_f, pos_f, meta_f = b_full.build_with_input_ids(
        mode="prefill",
        member_slots=[0, 1, 2, 3],
        member_positions=[0, 0, 0, 0],
        member_query_lens=qlens,
        flat_tokens=toks,
        page_tables=pt,
    )

    b_mix = DeepSeekV41StepMetadataBuilder(cfg, ws_mix)
    plan_mix = b_mix.build_prefill_stage_plan(
        member_slots=[0, 1, 2, 3],
        member_positions=[0, 0, 0, 0],
        member_query_lens=qlens,
        member_wants_sample=wants,
        page_tables=pt,
        member_late_from=late_froms,
        member_seed_from=late_froms,
        enable_draft_seed=True,
    )
    assert plan_mix is not None
    assert plan_mix.late_row_indices.shape == (280,)
    assert plan_mix.late_request_last_row == {1: 139, 3: 279}
    ids_m, pos_m, meta_m = b_mix.build_with_input_ids(
        mode="prefill",
        member_slots=[0, 1, 2, 3],
        member_positions=[0, 0, 0, 0],
        member_query_lens=qlens,
        flat_tokens=toks,
        page_tables=pt,
        prefill_plan=plan_mix,
    )
    # Non-contiguous (reqs 1 and 3 separated by req 2) -> cleanly falls back to index_select.
    assert shell_mix._resolve_contiguous_late_slice(plan_mix, meta_m, total_t) is None

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False, **kw: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        out_f, _ = shell_full.forward_trunk(ids_f, pos_f, meta_f, capture_dspark_aux=True)
        out_m, aux_m = shell_mix.forward_trunk(ids_m, pos_m, meta_m, capture_dspark_aux=True)
    finally:
        model_mod.mhc_final_collapse = orig_collapse

    assert out_m.shape == (280, cfg.hidden_size)
    assert aux_m is not None and aux_m.shape == (280, 3 * cfg.hidden_size)
    # Stage 1 ran on all 1008 rows, Stage 2 ran on ONLY 280 rows!
    assert rec_mix == [
        ("fwd", 0, total_t, False),
        ("fwd", 1, total_t, False),
        ("fwd", 2, total_t, False),
        ("kv_only", 3, total_t, False),
        ("fwd", 3, 280, True),
        ("fwd", 4, 280, False),
        ("fwd", 5, 280, False),
    ]
    # Exact final-token parity for both sampling requests (req 1 and req 3)!
    full_last_1 = qlens[0] + qlens[1] - 1
    full_last_3 = total_t - 1
    assert torch.equal(out_m[139], out_f[full_last_1])
    assert torch.equal(out_m[279], out_f[full_last_3])
    # All 4 requests' Long-KV caches 100% bit-exact!
    for a, b in zip(mla_full, mla_mix, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(idx_full, idx_mix, strict=True):
        assert torch.equal(a, b)
    # Only req 1 & 3 seeded draft SWA ranges; req 0 & 2 remain untouched (0, 0).
    assert int(ws_mix.swa_draft_valid_end[0].item()) == 0
    assert int(ws_mix.swa_draft_valid_begin[1].item()) == 300 - 128
    assert int(ws_mix.swa_draft_valid_end[1].item()) == 300
    assert int(ws_mix.swa_draft_valid_end[2].item()) == 0
    assert int(ws_mix.swa_draft_valid_begin[3].item()) == 260 - 128
    assert int(ws_mix.swa_draft_valid_end[3].item()) == 260
    assert len(draft_mix.seeded_calls) == 1 and draft_mix.seeded_calls[0][0] == 280


def test_engine_skips_3stage_when_all_full_late_and_handles_cross_chunk() -> None:
    """Short prompts (<=140) and explicit late_from=0 skip 3-stage split; cross-chunk preserves SWA."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    cfg = _mini_cfg()
    engine = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=4,
        max_batch_tokens=1024,
        enable_draft=True,
        dry_run=True,
        device="cpu",
        prefill_late_prune_tail=140,
    )
    engine.load_weights()
    assert engine.workspace is not None
    _bind_pools(cfg, engine.workspace)
    shell, recorded, draft = _build_shell_model(
        cfg, engine.workspace, torch.device("cpu")
    )
    engine.model = shell
    engine.dry_run = False

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False, **kw: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        # 1. Short prompt P128 (<= 140): must bypass 3-stage completely (zero write_kv_only!).
        slot_ops(engine, 0, SamplingParams(temperature=0.0), [0, 1, 2], 16)
        recorded.clear()
        draft.seeded_calls.clear()
        res128 = engine.execute_step(
            StepBatch(
                mode=ExecMode.PREFILL,
                members=[
                    StepMember(
                        slot=0,
                        input_source=InputSource.TOKENS,
                        spec_width=0,
                        position=0,
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=128,
                    )
                ],
                tokens=[i % cfg.vocab_size for i in range(128)],
            )
        )
        assert len(res128) == 1 and len(res128[0].tokens) == 1
        assert all(kind == "fwd" for kind, _, _, _ in recorded), (
            f"Expected no kv_only: {recorded}"
        )
        assert len(recorded) == cfg.num_hidden_layers
        assert draft.seeded_calls == [(128, list(range(128)))]
        assert int(engine.workspace.swa_draft_valid_begin[0].item()) == 0
        assert int(engine.workspace.swa_draft_valid_end[0].item()) == 128
        release_slot(engine, 0)

        # 2. Short prompt P136 (128 < qlen <= 140): bypasses 3-stage and projects all 136 rows
        #    (no 128-row pre-projection shortcut), while committing the latest 128 valid rows [8, 136).
        slot_ops(engine, 0, SamplingParams(temperature=0.0), [0, 1, 2], 16)
        recorded.clear()
        draft.seeded_calls.clear()
        engine.execute_step(
            StepBatch(
                mode=ExecMode.PREFILL,
                members=[
                    StepMember(
                        slot=0,
                        input_source=InputSource.TOKENS,
                        spec_width=0,
                        position=0,
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=136,
                    )
                ],
                tokens=[i % cfg.vocab_size for i in range(136)],
            )
        )
        assert all(kind == "fwd" for kind, _, _, _ in recorded)
        assert draft.seeded_calls == [(136, list(range(136)))]
        assert int(engine.workspace.swa_draft_valid_begin[0].item()) == 8
        assert int(engine.workspace.swa_draft_valid_end[0].item()) == 136
        release_slot(engine, 0)

        # 3. Cross-chunk 300-token prompt: chunk 0 [0..256) with late_from=160 (partial tail=96)
        #    followed by chunk 1 [256..300) (44 tokens <= 140 -> unified 40L, contiguous SWA advance!).
        slot_ops(engine, 1, SamplingParams(temperature=0.0), [10, 11, 12, 13, 14], 16)
        recorded.clear()
        draft.seeded_calls.clear()
        res_c0 = engine.execute_step(
            StepBatch(
                mode=ExecMode.CHUNKED_PREFILL,
                members=[
                    StepMember(
                        slot=1,
                        input_source=InputSource.TOKENS,
                        spec_width=0,
                        position=0,
                        flags=0,
                        tokens_offset=0,
                        tokens_len=256,
                        prefill=StepMemberPrefillExt(160, 160),
                    )
                ],
                tokens=[i % cfg.vocab_size for i in range(256)],
            )
        )
        assert res_c0[0].committed_pos == 256 and res_c0[0].tokens == []
        assert ("kv_only", 3, 256, False) in recorded
        assert ("fwd", 4, 96, False) in recorded
        assert int(engine.workspace.swa_late_valid_begin[1].item()) == 160
        assert int(engine.workspace.swa_late_valid_end[1].item()) == 256
        assert int(engine.workspace.swa_draft_valid_begin[1].item()) == 160
        assert int(engine.workspace.swa_draft_valid_end[1].item()) == 256

        # Chunk 1: [256..300), late_from=160 -> keep=44 == qlen -> bypasses 3-stage!
        recorded.clear()
        draft.seeded_calls.clear()
        res_c1 = engine.execute_step(
            StepBatch(
                mode=ExecMode.CHUNKED_PREFILL,
                members=[
                    StepMember(
                        slot=1,
                        input_source=InputSource.TOKENS,
                        spec_width=0,
                        position=256,
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=44,
                        prefill=StepMemberPrefillExt(160, 160),
                    )
                ],
                tokens=[i % cfg.vocab_size for i in range(256, 300)],
            )
        )
        assert res_c1[0].committed_pos == 300 and len(res_c1[0].tokens) == 1
        assert all(kind == "fwd" for kind, _, _, _ in recorded)
        assert int(engine.workspace.swa_early_valid_begin[1].item()) == 300 - 128
        assert int(engine.workspace.swa_early_valid_end[1].item()) == 300
        assert int(engine.workspace.swa_late_valid_begin[1].item()) == 300 - 128
        assert int(engine.workspace.swa_late_valid_end[1].item()) == 300
        assert int(engine.workspace.swa_draft_valid_begin[1].item()) == 300 - 128
        assert int(engine.workspace.swa_draft_valid_end[1].item()) == 300
    finally:
        model_mod.mhc_final_collapse = orig_collapse
        engine.shutdown()


def test_stage3_real_draft_model_140_tail_bit_exact() -> None:
    """When draft is KeelDSparkDraftModel, single-req 140-row Tail-Full feeds all 140 rows with req_min_write_pos."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    cfg = _mini_cfg()
    device = torch.device("cpu")
    ws_trim = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=512, device=device, include_draft=True)
    ws_ref = DeepSeekV41Workspace(cfg, max_seqs=2, max_batch_tokens=512, device=device, include_draft=True)
    _bind_pools(cfg, ws_trim)
    _bind_pools(cfg, ws_ref)

    shell_trim, _, _ = _build_shell_model(cfg, ws_trim, device)
    shell_ref, _, draft_ref = _build_shell_model(cfg, ws_ref, device)

    class _FakeRealDraft(KeelDSparkDraftModel):
        """Subclass of KeelDSparkDraftModel to exercise the real-draft trim branch on CPU."""

        def __init__(self, c: DeepSeekV41Config, w: DeepSeekV41Workspace) -> None:
            nn.Module.__init__(self)
            self._inner = _DeterministicDraftModel(c, w)

        def combine_target_aux(self, aux: torch.Tensor) -> torch.Tensor:
            return self._inner.combine_target_aux(aux)

        def seed_context_kv_planar(
            self,
            main_x: torch.Tensor,
            positions: torch.Tensor,
            req_slot_ids: torch.Tensor,
            row_requests: torch.Tensor,
            *,
            req_min_write_pos: torch.Tensor | None = None,
        ) -> None:
            self._inner.seed_context_kv_planar(
                main_x, positions, req_slot_ids, row_requests, req_min_write_pos=req_min_write_pos
            )

    fake_real = _FakeRealDraft(cfg, ws_trim)
    shell_trim.draft = fake_real

    seq_len = 256
    pt = {(0, KIND_MLA_LATENT): [0, 1, 2, 3], (0, KIND_INDEX_K): [0, 1, 2, 3]}
    toks = [i % cfg.vocab_size for i in range(seq_len)]

    b1 = DeepSeekV41StepMetadataBuilder(cfg, ws_trim)
    p1 = b1.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        member_wants_sample=[True],
        page_tables=pt,
        late_tail_tokens=140,
        draft_seed_tail_tokens=140,
        enable_draft_seed=True,
    )
    ids1, pos1, meta1 = b1.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[0], member_query_lens=[seq_len],
        flat_tokens=toks, page_tables=pt, prefill_plan=p1,
    )

    b2 = DeepSeekV41StepMetadataBuilder(cfg, ws_ref)
    p2 = b2.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        member_wants_sample=[True],
        page_tables=pt,
        late_tail_tokens=140,
        draft_seed_tail_tokens=140,
        enable_draft_seed=True,
    )
    ids2, pos2, meta2 = b2.build_with_input_ids(
        mode="prefill", member_slots=[0], member_positions=[0], member_query_lens=[seq_len],
        flat_tokens=toks, page_tables=pt, prefill_plan=p2,
    )

    orig_collapse = model_mod.mhc_final_collapse
    model_mod.mhc_final_collapse = lambda x, r, pm, rm, prm, capture_aux=False, **kw: (
        x,
        x.clone() if capture_aux else None,
    )
    try:
        shell_trim.forward_trunk(ids1, pos1, meta1, capture_dspark_aux=True)
        shell_ref.forward_trunk(ids2, pos2, meta2, capture_dspark_aux=True)
    finally:
        model_mod.mhc_final_collapse = orig_collapse

    # Both real draft and ref receive all 140 Tail140 rows (no pre-projection 128-row
    # truncation), while req_min_write_pos commits only the latest 128 valid rows bit-exact.
    assert fake_real._inner.seeded_calls[0][0] == 140
    assert fake_real._inner.seeded_calls[0][1][0] == seq_len - 140
    assert draft_ref.seeded_calls[0][0] == 140
    for d_idx in range(cfg.num_draft_layers):
        lid = cfg.num_hidden_layers + d_idx
        assert torch.equal(ws_trim.swa_rings[lid][0], ws_ref.swa_rings[lid][0])
    assert int(ws_trim.swa_draft_valid_begin[0].item()) == int(ws_ref.swa_draft_valid_begin[0].item()) == seq_len - 128
    assert int(ws_trim.swa_draft_valid_end[0].item()) == int(ws_ref.swa_draft_valid_end[0].item()) == seq_len


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_OK, reason="CUDA required for fused mHC/LMHead/filtered Prefill checks"
)
def test_cuda_3stage_fused_mhc_flags_zero_gpu_syncs_and_native_filtered_prefill() -> (
    None
):
    """Verify fused mHC kwargs in Stage 1 & 2, zero GPU .item() syncs, and native filtered Prefill."""
    import vllm.keel.models.deepseek_v41.model as model_mod

    device = torch.device("cuda:0")
    cfg = _mini_cfg(num_layers=6, hidden_size=ops.HIDDEN_SIZE, vocab_size=128)
    ws = DeepSeekV41Workspace(
        cfg, max_seqs=4, max_batch_tokens=512, device=device, include_draft=True
    )
    _bind_pools(cfg, ws)

    captured_calls: list[dict[str, Any]] = []

    class _SpyNativeLayer(KeelDeepSeekV41DecoderLayer):
        def __init__(self, lid: int) -> None:
            nn.Module.__init__(self)
            self.layer_id = lid
            self.mhc_comm_handle = 7
            self.mhc_reduce_attn_entry = True
            self.mhc_reduce_ffn_entry = True
            self.ffn = SimpleNamespace(reduce_results=False)

        def forward(
            self,
            x: torch.Tensor | None,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            pre_mix=None,
            post_mix=None,
            res_mix=None,
            residual=None,
            engram_fn=None,
            engram_fused=None,
            capture_previous_aux: bool = False,
            aux_out=None,
            skip_long_kv_write: bool = False,
            split_mixes: bool = False,
            reduce_attn_entry: bool | None = None,
            reduce_ffn: bool | None = None,
            mhc_ping_pong=None,
            combine_inputs=None,
            allow_uncombined_ffn: bool = False,
        ):
            _ = (positions, step_meta, engram_fn, engram_fused, aux_out)
            base_x = x if x is not None else combine_inputs[0]
            captured_calls.append(
                {
                    "lid": self.layer_id,
                    "t": int(base_x.shape[0]),
                    "skip_long_kv_write": skip_long_kv_write,
                    "split_mixes": split_mixes,
                    "reduce_attn_entry": reduce_attn_entry,
                    "reduce_ffn": reduce_ffn,
                    "has_ping_pong": mhc_ping_pong is not None,
                    "allow_uncombined_ffn": allow_uncombined_ffn,
                    "got_combine_inputs": combine_inputs is not None,
                }
            )
            t, h = base_x.shape
            if residual is None:
                residual = torch.zeros(
                    (t, 4, h), dtype=base_x.dtype, device=base_x.device
                )
                post_mix = torch.ones((t, 4), dtype=torch.float32, device=base_x.device)
                res_mix = torch.ones(
                    (t, 4, 4), dtype=torch.float32, device=base_x.device
                )
                pre_mix = torch.ones((t, 4), dtype=torch.float32, device=base_x.device)
            out_val: Any = (base_x, None, None) if allow_uncombined_ffn else base_x
            return out_val, residual, post_mix, res_mix, pre_mix, None

        def write_kv_only(
            self,
            x,
            positions,
            step_meta,
            *,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            reduce_results: bool = True,
            combine_inputs: Any = None,
            reduced_y_spec: Any = None,
        ) -> None:
            _ = (
                positions,
                step_meta,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                reduce_results,
                reduced_y_spec,
            )
            base_x = x if x is not None else combine_inputs[0]
            captured_calls.append(
                {
                    "lid": self.layer_id,
                    "kv_only": True,
                    "t": int(base_x.shape[0]),
                    "reduce_results": reduce_results,
                    "got_combine_inputs": combine_inputs is not None,
                }
            )

    shell = KeelDeepSeekV41ForCausalLM.__new__(KeelDeepSeekV41ForCausalLM)
    nn.Module.__init__(shell)
    shell.cfg = cfg
    shell.vllm_config = None  # type: ignore[assignment]
    shell.workspace = ws
    shell.engram = SimpleNamespace(enabled=False, layer_fn=lambda _lid: None)  # type: ignore[assignment]
    shell.vision = None
    shell.mla_backend = None  # type: ignore[assignment]
    shell.embed_tokens = nn.Embedding(
        cfg.vocab_size, cfg.hidden_size, dtype=torch.bfloat16, device=device
    )  # type: ignore[assignment]
    shell.layers = [_SpyNativeLayer(i) for i in range(cfg.num_hidden_layers)]  # type: ignore[assignment]
    shell.norm = nn.Identity().to(device)  # type: ignore[assignment]
    shell.lm_head = SimpleNamespace(
        weight=torch.randn(
            (cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16, device=device
        ),
        bias=None,
        quant_method=None,
    )  # type: ignore[assignment]
    shell.draft = SimpleNamespace(
        combine_target_aux=lambda aux: aux[:, : cfg.hidden_size].contiguous(),
        seed_context_kv_planar=lambda *a, **kw: None,
    )  # type: ignore[assignment]
    shell._target_aux_set = set(cfg.dspark_target_layer_ids)
    shell._target_aux_slot = {
        lid: p for p, lid in enumerate(cfg.dspark_target_layer_ids)
    }
    shell._engram_layer_set = set()
    shell._mhc_comm_handle = 7

    seq_len = 256
    pt = {(0, KIND_MLA_LATENT): [0, 1, 2, 3], (0, KIND_INDEX_K): [0, 1, 2, 3]}
    toks = [i % cfg.vocab_size for i in range(seq_len)]
    builder = DeepSeekV41StepMetadataBuilder(cfg, ws)
    plan = builder.build_prefill_stage_plan(
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        member_wants_sample=[True],
        page_tables=pt,
        late_tail_tokens=140,
        draft_seed_tail_tokens=140,
        enable_draft_seed=True,
    )
    ids, pos, meta = builder.build_with_input_ids(
        mode="prefill",
        member_slots=[0],
        member_positions=[0],
        member_query_lens=[seq_len],
        flat_tokens=toks,
        page_tables=pt,
        prefill_plan=plan,
    )

    orig_collapse = model_mod.mhc_final_collapse
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    gpu_sync_calls = 0

    def _forbid_gpu_item(self_t):
        nonlocal gpu_sync_calls
        if self_t.is_cuda:
            gpu_sync_calls += 1
        return orig_item(self_t)

    def _forbid_gpu_tolist(self_t):
        nonlocal gpu_sync_calls
        if self_t.is_cuda:
            gpu_sync_calls += 1
        return orig_tolist(self_t)

    model_mod.mhc_final_collapse = (
        lambda x, r, pm, rm, prm, capture_aux=False, combine_inputs=None, **kw: (
            (x if x is not None else combine_inputs[0]),
            None,
        )
    )
    try:
        with (
            patch.object(torch.Tensor, "item", _forbid_gpu_item),
            patch.object(torch.Tensor, "tolist", _forbid_gpu_tolist),
        ):
            out, _ = shell.forward_trunk(
                ids, pos, meta, capture_dspark_aux=True, apply_final_norm=False
            )
    finally:
        model_mod.mhc_final_collapse = orig_collapse

    assert gpu_sync_calls == 0, (
        f"Unexpected GPU->CPU syncs in _forward_trunk_prefill_3stage: {gpu_sync_calls}"
    )
    assert out.shape == (140, cfg.hidden_size)
    # Verify Stage 1 (L0..L2) & Stage 2 (L3..L5) activate ping-pong, split_mixes, and allow_uncombined_ffn!
    fwd_calls = [c for c in captured_calls if not c.get("kv_only")]
    assert [c["lid"] for c in fwd_calls] == [0, 1, 2, 3, 4, 5]
    assert [c["t"] for c in fwd_calls] == [256, 256, 256, 140, 140, 140]
    for c in fwd_calls:
        assert c["has_ping_pong"] is True
        assert c["split_mixes"] is True
    # Stage 1 L0..L2 allow uncombined FFN -> L1, L2, and cut_layer write_kv_only receive combine_inputs.
    assert fwd_calls[0]["allow_uncombined_ffn"] is True
    assert fwd_calls[1]["got_combine_inputs"] is True
    assert fwd_calls[1]["allow_uncombined_ffn"] is True
    assert fwd_calls[2]["got_combine_inputs"] is True
    assert fwd_calls[2]["allow_uncombined_ffn"] is True
    kv_calls = [c for c in captured_calls if c.get("kv_only")]
    assert len(kv_calls) == 1 and kv_calls[0]["got_combine_inputs"] is True and kv_calls[0]["reduce_results"] is True
    # Stage 2 L3, L4, L5 allow uncombined FFN (fused mHC junction + final collapse combine!).
    assert fwd_calls[3]["skip_long_kv_write"] is True
    assert fwd_calls[3]["reduce_attn_entry"] is False
    assert fwd_calls[3]["allow_uncombined_ffn"] is True
    assert fwd_calls[4]["got_combine_inputs"] is True
    assert fwd_calls[4]["allow_uncombined_ffn"] is True
    assert fwd_calls[5]["got_combine_inputs"] is True
    assert fwd_calls[5]["allow_uncombined_ffn"] is True

    # Now verify Engine Prefill fast-sampling paths on CUDA:
    # (a) Greedy Prefill calls compute_sharded_greedy_argmax_from_hidden (skip_trunk_norm=True!)
    # (b) Stochastic Prefill (temp=0.6, top_p=0.95, top_k=40) stays on native filtered path
    #     WITHOUT calling gather_full_logits!
    engine = DeepSeekV41KeelEngine(
        config=cfg,
        max_seqs=4,
        max_batch_tokens=512,
        enable_draft=False,
        dry_run=True,
        device=device,
        prefill_late_prune_tail=140,
    )
    engine.load_weights()
    assert engine.workspace is not None
    _bind_pools(cfg, engine.workspace)

    norm_flags_seen: list[bool] = []
    greedy_argmax_calls = 0
    logits_from_hidden_calls = 0

    class _FastPathModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = SimpleNamespace(
                weight=torch.randn(
                    (cfg.vocab_size, cfg.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                ),
                bias=None,
                quant_method=None,
            )

        def _native_bf16_lm_head_weight(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.lm_head.weight

        def forward_trunk(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            step_meta: LayerStepMetadata,
            *,
            apply_final_norm: bool = True,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, None]:
            _ = (positions, kwargs)
            norm_flags_seen.append(apply_final_norm)
            n_out = (
                int(step_meta.prefill_plan.late_row_indices.shape[0])
                if step_meta.prefill_plan is not None
                else int(input_ids.shape[0])
            )
            h = torch.zeros(
                (n_out, cfg.hidden_size), dtype=torch.bfloat16, device=device
            )
            h[:, 0] = 1.0
            return h, None

        def compute_sharded_greedy_argmax_from_hidden(
            self, hidden: torch.Tensor, *, vocab_begin: int = 0
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal greedy_argmax_calls
            greedy_argmax_calls += 1
            t = hidden.shape[0]
            return (
                torch.full((t,), 9.0, dtype=torch.float32, device=device),
                torch.full((t,), vocab_begin + 42, dtype=torch.int32, device=device),
            )

        def compute_sharded_logits_from_hidden(
            self, hidden: torch.Tensor
        ) -> torch.Tensor:
            nonlocal logits_from_hidden_calls
            logits_from_hidden_calls += 1
            logits = torch.full(
                (hidden.shape[0], cfg.vocab_size),
                -10.0,
                dtype=torch.float32,
                device=device,
            )
            logits[:, 17] = 12.0
            return logits

        def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
            return self.compute_sharded_logits_from_hidden(hidden)

    engine.model = _FastPathModel()
    engine.dry_run = False
    try:
        # (a) Greedy Prefill
        slot_ops(engine, 0, SamplingParams(temperature=0.0), [0, 1, 2, 3], 16)
        res_g = engine.execute_step(
            StepBatch(
                mode=ExecMode.PREFILL,
                members=[
                    StepMember(
                        slot=0,
                        input_source=InputSource.TOKENS,
                        spec_width=0,
                        position=0,
                        flags=MEMBER_FLAG_SAMPLE,
                        tokens_offset=0,
                        tokens_len=200,
                    )
                ],
                tokens=[i % cfg.vocab_size for i in range(200)],
            )
        )
        assert res_g[0].tokens == [42]
        assert norm_flags_seen[-1] is False
        assert greedy_argmax_calls == 1
        release_slot(engine, 0)

        # (b) Stochastic Prefill (temp=0.6, top_p=0.95, top_k=40) -> native filtered, ZERO gather_full_logits!
        slot_ops(
            engine,
            0,
            SamplingParams(temperature=0.6, top_p=0.95, top_k=40),
            [0, 1, 2, 3],
            16,
        )
        import vllm.keel.models.deepseek_v41.engine as engine_mod

        with patch.object(
            engine_mod,
            "gather_full_logits",
            side_effect=AssertionError("Must not call gather_full_logits"),
        ):
            res_s = engine.execute_step(
                StepBatch(
                    mode=ExecMode.PREFILL,
                    members=[
                        StepMember(
                            slot=0,
                            input_source=InputSource.TOKENS,
                            spec_width=0,
                            position=0,
                            flags=MEMBER_FLAG_SAMPLE,
                            tokens_offset=0,
                            tokens_len=200,
                        )
                    ],
                    tokens=[i % cfg.vocab_size for i in range(200)],
                )
            )
        assert res_s[0].tokens == [17]
        assert norm_flags_seen[-1] is False
        assert logits_from_hidden_calls == 1
        release_slot(engine, 0)
    finally:
        engine.shutdown()
