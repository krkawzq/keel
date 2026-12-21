# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import torch

from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.workspace import (
    DeepSeekV41Workspace,
)


def _mini_cfg(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 256,
    engram_layer_ids: tuple[int, ...] = (1,),
    num_draft_layers: int = 1,
    max_spec_tokens: int = 4,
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
        engram_layer_ids=engram_layer_ids,
        engram_raw_config=(
            {
                "engram_head_dim": 256,
                "engram_n_heads": 2,
                "engram_max_ngram_size": 4,
            }
            if engram_layer_ids
            else {}
        ),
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


class _MiniSpecGpuModel(torch.nn.Module):
    """Lightweight deterministic GPU model supporting DECODE, SPEC_DRAFT, and SPEC_VERIFY CG."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        ws: DeepSeekV41Workspace,
        *,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.workspace = ws
        self.device = device
        g = torch.Generator(device=device)
        g.manual_seed(20261213)
        self._embed = (
            torch.randn(
                (cfg.vocab_size, cfg.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=g,
            )
            * 0.1
        )
        self._lm_w = (
            torch.randn(
                (cfg.vocab_size, cfg.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=g,
            )
            * 0.2
        )
        self.lm_head = SimpleNamespace(weight=self._lm_w)
        self._native_bf16_lm_head_weight = self._lm_w
        self.engram = SimpleNamespace(
            enabled=False, n_hash_cols=0, head_dim=0, layers=()
        )
        self.mla_backend = None
        self.draft = _MiniDraftGpuModel(cfg, self._embed, self._lm_w, device=device)

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        step_meta: object,
        *,
        engram_ref: object = None,
        engram_staging: object = None,
        static_engram_inputs: object = None,
        member_media_spans: object = None,
        capture_dspark_aux: bool = False,
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (
            step_meta,
            engram_ref,
            engram_staging,
            static_engram_inputs,
            member_media_spans,
            apply_final_norm,
        )
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.001).unsqueeze(-1).to(torch.bfloat16)
        h = self._embed.index_select(0, ids) + pos_f
        aux = h if capture_dspark_aux else None
        return h, aux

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
        return self.compute_sharded_greedy_argmax_from_hidden(
            hidden, vocab_begin=vocab_begin
        )


class _MiniDraftGpuModel(torch.nn.Module):
    """Minimal GPU draft model supporting MTP CUDA Graph capture up to max_seqs=512."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        embed: torch.Tensor,
        lm_w: torch.Tensor,
        *,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self._embed = embed
        self._lm_w = lm_w
        self.lm_head = SimpleNamespace(weight=lm_w)
        g = torch.Generator(device=device)
        g.manual_seed(98765)
        self._w1 = (
            torch.randn(
                (cfg.vocab_size, cfg.dspark_markov_rank),
                dtype=torch.bfloat16,
                device=device,
                generator=g,
            )
            * 0.05
        )
        self._w2 = (
            torch.randn(
                (cfg.vocab_size, cfg.dspark_markov_rank),
                dtype=torch.bfloat16,
                device=device,
                generator=g,
            )
            * 0.05
        )

    def markov_w1_weight(self) -> torch.Tensor:
        return self._w1

    def markov_w2_weight_shard(self, rank: int, tp_size: int) -> torch.Tensor:
        _ = (rank, tp_size)
        return self._w2

    def combine_target_aux(self, aux: torch.Tensor) -> torch.Tensor:
        return aux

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
        step_meta: object,
    ) -> torch.Tensor:
        _ = step_meta
        ids = input_ids.clamp(0, self.cfg.vocab_size - 1).to(torch.long)
        pos_f = (positions.to(torch.float32) * 0.001).unsqueeze(-1).to(torch.bfloat16)
        return self._embed.index_select(0, ids) + pos_f

    def compute_sharded_base_logits(
        self,
        head_hidden: torch.Tensor,
        *,
        block_size: int | None = None,
        active_steps: int | None = None,
    ) -> torch.Tensor:
        if (
            block_size is not None
            and active_steps is not None
            and 0 < active_steps < block_size
        ):
            b = head_hidden.shape[0] // block_size
            head_hidden = head_hidden.view(b, block_size, -1)[
                :, :active_steps, :
            ].reshape(b * active_steps, -1)
        return torch.matmul(head_hidden.float(), self._lm_w.float().t())
