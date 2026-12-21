# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from tests.keel.helpers.coordinator import (
    FIXED,
    REF,
    RW,
)
from vllm.keel.ipc import codec as c
from vllm.keel.models.deepseek_v41.config import (
    DeepSeekV41Config,
)
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine


def _mini_v41_config(*, page_tokens: int = 64) -> DeepSeekV41Config:
    """Compact DeepSeek V4.1 topology preserving C1/C2 KV sharing, SWA, and DSpark draft."""
    return DeepSeekV41Config.from_dict(
        {
            "vocab_size": 256,
            "hidden_size": 64,
            "num_hidden_layers": 6,
            "n_mtp_layers": 2,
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
            "max_position_embeddings": 4096,
            "compress_ratios": [0, 1, 1, 2, 2, 2],
            "kv_source_layer_ids": [1, 3],
            "index_source_layer_ids": [1, 3],
            "dspark_target_layer_ids": [2, 4, 6],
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


def mapped_pages(ref=REF, pages=(0, 1, 2, 3)):
    return [c.MapPagesOp(ref, i, i + 1, 1, 0, RW, FIXED, list(pages)) for i in range(2)]


def dry_engine(**settings):
    return DeepSeekV41KeelEngine(
        config=_mini_v41_config(),
        max_seqs=4,
        max_batch_tokens=256,
        dry_run=True,
        device="cpu",
        **settings,
    )
