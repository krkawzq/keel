# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config


def _mini_cfg(
    *, max_pos: int = 8192, page_tokens: int = 64, vocab_size: int = 1024
) -> DeepSeekV41Config:
    return DeepSeekV41Config(
        vocab_size=vocab_size,
        hidden_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        q_lora_rank=64,
        o_lora_rank=64,
        o_groups=1,
        head_dim=512,
        qk_rope_head_dim=64,
        sliding_window=128,
        max_position_embeddings=max_pos,
        rms_norm_eps=1e-6,
        hc_mult=4,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        compress_ratios=(1, 1, 2, 1, 2, 1),
        kv_source_layer_ids=(0, 2, 4),
        index_source_layer_ids=(0, 2, 4),
        index_n_heads=4,
        index_head_dim=64,
        index_topk=512,
        candidate_source_layer_id=0,
        candidate_topk_blocks=16,
        candidate_block_size=64,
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
        engram_layer_ids=(1,),
        engram_raw_config={},
        num_draft_layers=2,
        dspark_target_layer_ids=(3, 4, 5),
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
        dspark_markov_rank=16,
        enable_confidence_head=False,
        rope_theta=10000.0,
        rope_parameters=None,
        page_tokens=page_tokens,
        max_spec_tokens=4,
    )
