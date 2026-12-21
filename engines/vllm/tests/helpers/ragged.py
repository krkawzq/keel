# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config
from vllm.keel.models.deepseek_v41.mla_kernels import Sm90NativeSparseMlaBackend
from vllm.keel.models.deepseek_v41.step_context import (
    LayerStepMetadata,
)
from vllm.keel.models.deepseek_v41.workspace import (
    DeepSeekV41Workspace,
)


def _mini_gpu_cfg(
    *, vocab_size: int = 256, hidden_size: int = 128
) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": 6,
            "n_mtp_layers": 3,
            "num_attention_heads": 64,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 64,
            "o_lora_rank": 64,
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
            "dspark_markov_rank": 32,
            "enable_confidence_head": True,
            "quantization_config": {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "expert_dtype": "fp4",
            },
        },
        page_tokens=64,
        max_spec_tokens=4,
    )


def _make_rope(
    max_pos: int = 1024, device: torch.device | str = "cuda"
) -> torch.Tensor:
    half = 32
    pos = torch.arange(max_pos, dtype=torch.float32, device=device).unsqueeze(1)
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    angles = pos * inv_freq.unsqueeze(0)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()


class _GpuRaggedVerifyTestModel(torch.nn.Module):
    """CUDA-Graph-capturable GPU model driving real SWA/SparseMLA/C2 + deterministic logits."""

    def __init__(
        self,
        cfg: DeepSeekV41Config,
        workspace: DeepSeekV41Workspace,
        *,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.workspace = workspace
        self.device = device
        self.rope = _make_rope(2048, device=device)
        self.c2_norm_weight = torch.ones((512,), dtype=torch.bfloat16, device=device)
        self.attn_sink = torch.zeros((16,), dtype=torch.float32, device=device)
        self.mla_backend = Sm90NativeSparseMlaBackend(tp_size=4)
        self.mla_backend.prepare(
            max_rows=512,
            max_visible=256,
            device=device,
            num_layers=cfg.num_hidden_layers,
        )
        # Position+token deterministic embedding -> hidden -> lm_head so output logits depend
        # ONLY on (token_id, position, SWA attention output) with zero batch cross-talk!
        g = torch.Generator(device=device)
        g.manual_seed(2026)
        self._tok_table_size = min(cfg.vocab_size, 256)
        self.tok_kv = (
            torch.randn(
                (self._tok_table_size, 512),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.25
        ).contiguous()
        self.tok_q = (
            torch.randn(
                (self._tok_table_size, 16, 512),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.25
        ).contiguous()
        self.proj_h = (
            torch.randn(
                (16 * 512, cfg.hidden_size),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.05
        ).contiguous()
        self.tok_emb = (
            torch.randn(
                (self._tok_table_size, cfg.hidden_size),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.3
        ).contiguous()
        self.pos_emb = (
            torch.randn(
                (2048, cfg.hidden_size),
                generator=g,
                device=device,
                dtype=torch.bfloat16,
            )
            * 0.2
        ).contiguous()
        self.lm_head = SimpleNamespace(
            weight=(
                torch.randn(
                    (cfg.vocab_size, cfg.hidden_size),
                    generator=g,
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.5
            ).contiguous(),
            bias=None,
            quant_method=None,
        )
        self.norm = SimpleNamespace(
            weight=torch.ones((cfg.hidden_size,), device=device, dtype=torch.bfloat16),
            variance_epsilon=1e-6,
        )
        # Expose draft with valid loaded confidence_head so SpecVerify enables adaptive verify.
        conf_w = (
            torch.randn(
                (1, cfg.hidden_size + cfg.dspark_markov_rank),
                generator=g,
                device=device,
                dtype=torch.float32,
            )
            * 0.1
        )
        self.draft = SimpleNamespace(
            confidence_head=SimpleNamespace(
                proj=SimpleNamespace(weight=conf_w, bias=None), with_markov=True
            ),
            confidence_head_loaded=True,
        )
        self.engram = SimpleNamespace(enabled=False)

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
        apply_final_norm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = (
            engram_ref,
            engram_staging,
            static_engram_inputs,
            member_media_spans,
            capture_dspark_aux,
            apply_final_norm,
        )
        swa = step_meta.swa_metadata
        tok_idx = input_ids.long().clamp(min=0) % self._tok_table_size
        pos_idx = positions.long().clamp(0, 2047)
        kv = self.tok_kv.index_select(0, tok_idx)
        q = self.tok_q.index_select(0, tok_idx).clone()

        # 1. Exercise real SWA insert + real SM90 SparseMLA Verify (SWA-only, incl. SwapMr<5> / RowsS16!).
        ops.swa_rope_quant_insert(
            kv=kv,
            q=q,
            positions=positions,
            cos_sin_cache=self.rope,
            swa_rings=self.workspace.swa_rings[0],
            req_slot_ids=swa.req_slot_ids,
            row_requests=swa.row_requests,
            ring_cap=swa.swa_ring_cap,
            ring_stride_bytes=swa.swa_ring_stride_bytes,
        )
        attn_out = torch.zeros(
            (input_ids.shape[0], 16, 512), dtype=torch.bfloat16, device=self.device
        )
        self.mla_backend.forward_verify(
            q=q,
            swa_cache=self.workspace.swa_rings[0],
            mla_cache=None,
            swa_metadata=swa,
            mla_metadata=None,
            topk_indices=None,
            compress_ratio=0,
            scale=512.0**-0.5,
            attn_sink=self.attn_sink,
            n_local_heads=16,
            output=attn_out,
            rope=self.rope,
            layer_group="early",
        )

        # 2. Exercise real C2 compress_norm_b1_insert in Verify mode (populates c2_ckpt_*).
        for lid in self.cfg.c2_kv_source_layer_ids:
            kv_score = torch.cat(
                [
                    kv,
                    torch.full(
                        (kv.shape[0], 512), 0.25, dtype=kv.dtype, device=self.device
                    ),
                ],
                dim=-1,
            ).contiguous()
            latent_out = torch.empty(
                (kv.shape[0], 512), dtype=torch.bfloat16, device=self.device
            )
            ops.compress_norm_b1_insert(
                compress_ratio=2,
                kv_score=kv_score,
                norm_weight=self.c2_norm_weight,
                rms_eps=1e-6,
                positions=positions,
                cos_sin_cache=self.rope,
                query_spans=swa.query_spans,
                row_requests=swa.row_requests,
                req_slot_ids=swa.req_slot_ids,
                page_table=swa.page_table,
                tokens_per_page=swa.tokens_per_page,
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
                req_cached_tokens=swa.req_cached_tokens,
            )

        hidden = (
            self.tok_emb.index_select(0, tok_idx)
            + self.pos_emb.index_select(0, pos_idx)
            + torch.matmul(attn_out.reshape(input_ids.shape[0], -1), self.proj_h)
        ).contiguous()
        return hidden, None

    def compute_sharded_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.matmul(
            hidden.float(), self.lm_head.weight.float().t()
        ).contiguous()
