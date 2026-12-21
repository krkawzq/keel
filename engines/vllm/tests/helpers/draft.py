# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.step_context import (
    LayerStepMetadata,
)
from vllm.keel.models.deepseek_v41.workspace import (
    DeepSeekV41Workspace,
)


def _mini_cfg(
    *, page_tokens: int = 64, vocab_size: int = 128, hidden_size: int = 32
) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": 6,
            "n_mtp_layers": 3,
            "num_attention_heads": 8,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 1,
            "index_n_heads": 4,
            "index_head_dim": 128,
            "index_topk": 16,
            "candidate_source_layer_id": 1,
            "candidate_block_size": 16,
            "candidate_topk_blocks": 4,
            "sliding_window": 128,
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 2, 2, 1, 1, 1],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [4, 5, 6],
            "dspark_markov_rank": 16,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=page_tokens,
        max_spec_tokens=4,
    )


def _make_rope_cache(max_pos: int = 512, rope_dim: int = 64) -> torch.Tensor:
    half = rope_dim // 2
    pos = torch.arange(max_pos, dtype=torch.float32).unsqueeze(1)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
    angles = pos * inv_freq.unsqueeze(0)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()


class _FakeDraftModel:
    """Lightweight deterministic draft model exercising MtpDraftExecutor & SpecVerifyExecutor."""

    def __init__(self, cfg: DeepSeekV41Config, workspace: DeepSeekV41Workspace) -> None:
        self.cfg = cfg
        self.workspace = workspace
        self.vocab_size = cfg.vocab_size
        self.markov_rank = cfg.dspark_markov_rank
        self.last_input_ids: torch.Tensor | None = None
        self.last_mode: str | None = None
        self.seeded_calls: list[tuple[int, list[int], list[int]]] = []

        # Deterministic Markov tables: w1[prev] @ w2[next] peaks at next = (prev + 3) % V.
        torch.manual_seed(7)
        self.w1 = torch.zeros((self.vocab_size, self.markov_rank), dtype=torch.bfloat16)
        self.w2 = torch.zeros((self.vocab_size, self.markov_rank), dtype=torch.bfloat16)
        for tok in range(self.vocab_size):
            self.w1[tok, tok % self.markov_rank] = 2.0
            self.w2[(tok + 3) % self.vocab_size, tok % self.markov_rank] = 3.0

        self.base_peak_tokens: list[list[int]] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
    ) -> torch.Tensor:
        self.last_input_ids = input_ids.clone()
        self.last_mode = step_meta.mode
        # Return token positions encoded into hidden so compute_sharded_base_logits is deterministic.
        h = torch.zeros(
            (input_ids.shape[0], self.cfg.hidden_size), dtype=torch.bfloat16
        )
        h[:, 0] = input_ids.to(torch.bfloat16)
        h[:, 1] = positions.to(torch.bfloat16)
        return h

    def compute_sharded_base_logits(self, head_hidden: torch.Tensor) -> torch.Tensor:
        num_rows = head_hidden.shape[0]
        logits = torch.zeros((num_rows, self.vocab_size), dtype=torch.float32)
        if self.base_peak_tokens is not None:
            for b, peaks in enumerate(self.base_peak_tokens):
                for s, tok in enumerate(peaks):
                    logits[b * ops.DRAFT_BLOCK_SIZE + s, tok] = 12.0
        else:
            for r in range(num_rows):
                logits[r, (r * 5 + 1) % self.vocab_size] = 1.0
        return logits

    def markov_w1_weight(self) -> torch.Tensor:
        return self.w1

    def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
        _ = (rank, tp_size)
        return self.w2

    def combine_target_aux(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return aux_hidden_states[:, : self.cfg.hidden_size].contiguous()

    def seed_context_kv_planar(
        self,
        main_x: torch.Tensor,
        positions: torch.Tensor,
        req_slot_ids: torch.Tensor,
        row_requests: torch.Tensor,
        *,
        req_min_write_pos: torch.Tensor | None = None,
    ) -> None:
        self.seeded_calls.append(
            (main_x.shape[0], positions.cpu().tolist(), req_slot_ids.cpu().tolist())
        )
        # Write recognizable non-zero bytes into the 3 draft SWA rings via ops.swa_rope_quant_insert.
        rope = _make_rope_cache(512)
        kv = torch.zeros((main_x.shape[0], 512), dtype=torch.bfloat16)
        kv[:, : main_x.shape[1]] = main_x.to(torch.bfloat16)
        for i in range(self.cfg.num_draft_layers):
            lid = self.cfg.num_hidden_layers + i
            ops.swa_rope_quant_insert(
                kv=kv,
                q=None,
                positions=positions,
                cos_sin_cache=rope,
                swa_rings=self.workspace.swa_rings[lid],
                req_slot_ids=req_slot_ids,
                row_requests=row_requests,
                ring_cap=self.workspace.swa_ring_cap,
                ring_stride_bytes=self.workspace.swa_ring_stride_bytes,
                req_min_write_pos=req_min_write_pos,
            )


class _FakeTargetModelForVerify:
    """Target model stub driving C2 compress_norm_b1_insert (Verify checkpoints) + controlled logits."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        draft: _FakeDraftModel,
        target_predictions: list[int],
    ) -> None:
        self.cfg = cfg
        self.workspace = workspace
        self.draft = draft
        self.target_predictions = target_predictions
        self.rope = _make_rope_cache(512)
        self.last_mode: str | None = None
        self.c2_norm_weight = torch.ones((512,), dtype=torch.bfloat16)

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: LayerStepMetadata,
        *,
        engram_ref: Any = None,
        engram_staging: Any = None,
        static_engram_inputs: Any = None,
        member_media_spans: Any = None,
        capture_dspark_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (engram_ref, engram_staging, static_engram_inputs, member_media_spans)
        self.last_mode = step_meta.mode
        num_rows = input_ids.shape[0]
        swa_meta = step_meta.swa_metadata

        # Exercise real C2 compress_norm_b1_insert in Verify mode (populates c2_ckpt_*).
        for lid in self.cfg.c2_kv_source_layer_ids:
            kv_score = torch.zeros((num_rows, 1024), dtype=torch.float32)
            for t in range(num_rows):
                kv_score[t, :512] = float(positions[t].item() + 1)
                kv_score[t, 512:] = 0.5
            latent_out = torch.empty((num_rows, 512), dtype=torch.bfloat16)
            ops.compress_norm_b1_insert(
                compress_ratio=2,
                kv_score=kv_score,
                norm_weight=self.c2_norm_weight,
                rms_eps=1e-6,
                positions=positions,
                cos_sin_cache=self.rope,
                query_spans=swa_meta.query_spans,
                row_requests=swa_meta.row_requests,
                req_slot_ids=swa_meta.req_slot_ids,
                page_table=swa_meta.page_table,
                tokens_per_page=swa_meta.tokens_per_page,
                latent_cache=self.workspace.mla_latent_caches[lid],
                latent_page_stride_bytes=int(
                    self.workspace.mla_latent_caches[lid].stride(0)
                ),
                c2_pending_in_latent=self.workspace.c2_pending_latent[lid],
                c2_pending_in_gate=self.workspace.c2_pending_gate[lid],
                c2_pending_in_pos=self.workspace.c2_pending_pos[lid],
                c2_pending_out_latent=None,
                c2_pending_out_gate=None,
                c2_pending_out_pos=None,
                c2_ckpt_latent=self.workspace.c2_ckpt_latent[lid],
                c2_ckpt_gate=self.workspace.c2_ckpt_gate[lid],
                c2_ckpt_pos=self.workspace.c2_ckpt_pos[lid],
                latent_out_bf16=latent_out,
            )

        normed = (
            torch.arange(num_rows, dtype=torch.bfloat16)
            .unsqueeze(1)
            .repeat(1, self.cfg.hidden_size)
        )
        aux = (
            torch.ones(
                (
                    num_rows,
                    len(self.cfg.dspark_target_layer_ids) * self.cfg.hidden_size,
                ),
                dtype=torch.bfloat16,
            )
            if capture_dspark_aux
            else None
        )
        return normed, aux

    def compute_sharded_logits(self, normed: torch.Tensor) -> torch.Tensor:
        num_rows = normed.shape[0]
        logits = torch.zeros((num_rows, self.cfg.vocab_size), dtype=torch.float32)
        for r in range(num_rows):
            logits[r, self.target_predictions[r]] = 20.0
        return logits
