# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from vllm.keel.models.deepseek_v41.config import DeepSeekV41Config


def _tiny_cfg(*, vocab_size: int = 256) -> DeepSeekV41Config:
    return DeepSeekV41Config.from_dict(
        dict(
            vocab_size=vocab_size,
            hidden_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            max_position_embeddings=256,
            page_tokens=4,
            sliding_window=16,
            compress_ratios=[0, 1, 1],
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            num_draft_layers=1,
            max_spec_tokens=4,
            engram_layer_ids=[],
        )
    )
