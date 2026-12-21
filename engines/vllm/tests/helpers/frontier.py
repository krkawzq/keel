# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config


def _tiny_cfg(*, num_draft_layers: int = 3) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        {
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 64,
                "num_hidden_layers": 6,
                "n_mtp_layers": num_draft_layers,
                "num_attention_heads": 4,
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
                "max_position_embeddings": 16384,
                "compress_ratios": [0, 2, 0, 2, 1, 0],
                "kv_source_layer_ids": [1, 3, 4],
                "index_source_layer_ids": [1, 3, 4],
                "dspark_target_layer_ids": [2, 4, 6],
                "dspark_markov_rank": 16,
                "max_spec_tokens": 4,
            }
        },
        page_tokens=64,
    )
