# SPDX-License-Identifier: Apache-2.0
"""Configuration and layer topology for Keel-native DeepSeek V4.1 (FP8 + FP4 KV)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vllm.keel.runtime.env import env_int, env_str

# Paged record widths for V4.1 FP4-KV + MXFP8-SWA deployment:
# - Compressed MLA latent: 256 B packed E2M1 + 32 B E4M3 scales (16 dims/scale).
# - SWA working ring: 512 B E4M3 (including RoPE dims) + 16 B UE8M0 scales (32 dims/scale).
# - Index K cache: 64 B packed E2M1 + 4 B UE8M0 scales (32 dims/scale).
MLA_NVFP4_BYTES_PER_TOKEN = 288
SWA_MXFP8_BYTES_PER_TOKEN = 528
INDEX_K_MXFP4_BYTES_PER_TOKEN = 68

SWA_BLOCK_SIZE = 32
KV_PAGE_ALIGNMENT = 512

# Default DeepSeek V4.1 topology values when omitted from minimal configs.
DEFAULT_KV_SOURCE_LAYERS = (2, 6, 10, 14, 18, 20)
DEFAULT_INDEX_SOURCE_LAYERS = (2, 6, 10, 14, 18, 20, 24, 28, 32, 36)


def strict_no_runtime_cg_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_STRICT_NO_RUNTIME_CG", "0").lower()
    return raw not in ("", "0", "false", "no", "off")


def default_max_spec_tokens() -> int:
    """Resolve default maximum speculative draft width ``K`` (single-pass DSpark supports up to 5)."""
    return max(1, min(env_int("KEEL_DEEPSEEK_V41_MAX_SPEC_TOKENS", 5), 5))


def default_max_host_verify_tokens() -> int:
    """Resolve default maximum host-supplied Verify width ``K_host`` (default 5, opt-in up to 7)."""
    return max(default_max_spec_tokens(), min(env_int("KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS", 5), 7))


@dataclass(frozen=True)
class DeepSeekV41Config:
    """Flattened text-only configuration for DeepSeek V4.1 FP8 + FP4-KV deployment."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    head_dim: int
    qk_rope_head_dim: int
    sliding_window: int
    max_position_embeddings: int
    rms_norm_eps: float

    # Hyper-connection (mHC) parameters
    hc_mult: int
    hc_eps: float
    hc_sinkhorn_iters: int

    # Sparse MLA / Compressor / Indexer topology
    compress_ratios: tuple[int, ...]
    kv_source_layer_ids: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int

    # MoE parameters
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    n_shared_experts: int
    routed_scaling_factor: float
    swiglu_limit: float | None
    norm_topk_prob: bool
    scoring_func: str
    topk_method: str
    expert_dtype: str
    weight_block_size: tuple[int, int]

    # Engram parameters
    engram_layer_ids: tuple[int, ...]
    engram_raw_config: dict[str, Any]

    # MTP / DSpark draft parameters
    num_draft_layers: int
    dspark_target_layer_ids: tuple[int, ...]
    dspark_n_routed_experts: int
    dspark_num_experts_per_tok: int
    dspark_markov_rank: int
    enable_confidence_head: bool

    # RoPE parameters
    rope_theta: float
    rope_parameters: dict[str, Any] | None

    # Runtime deployment choices (FP8 + FP4 KV fixed)
    page_tokens: int = 64
    max_spec_tokens: int = field(default_factory=default_max_spec_tokens)
    max_host_verify_tokens: int = field(default_factory=default_max_host_verify_tokens)
    mla_bytes_per_token: int = MLA_NVFP4_BYTES_PER_TOKEN
    swa_bytes_per_token: int = SWA_MXFP8_BYTES_PER_TOKEN
    index_k_bytes_per_token: int = INDEX_K_MXFP4_BYTES_PER_TOKEN

    # Raw flattened HF dict for constructing vLLM sub-components when needed
    raw_text_config: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if not 0 <= self.max_spec_tokens <= 5:
            raise ValueError("neural draft width must be in [0, 5]")
        if not 0 <= self.max_host_verify_tokens <= 7:
            raise ValueError("host Verify width must be in [0, 7]")

    @property
    def nope_head_dim(self) -> int:
        return self.head_dim - self.qk_rope_head_dim

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.hidden_size

    @property
    def total_layers(self) -> int:
        return self.num_hidden_layers + self.num_draft_layers

    @property
    def max_verify_spec_tokens(self) -> int:
        return max(self.max_spec_tokens, self.max_host_verify_tokens)

    @property
    def swa_blocks_per_slot(self) -> int:
        # Hold the full sliding window plus one speculative verify block and one
        # safety block so circular overwrite never clobbers in-step reads.
        min_tokens = self.sliding_window + self.max_verify_spec_tokens + SWA_BLOCK_SIZE
        return math.ceil(min_tokens / SWA_BLOCK_SIZE)

    @property
    def swa_ring_capacity(self) -> int:
        return self.swa_blocks_per_slot * SWA_BLOCK_SIZE

    @property
    def compressor_ring_capacity(self) -> int:
        rows_per_step = self.max_verify_spec_tokens + 2
        return max(8, 1 << (rows_per_step - 1).bit_length())

    @property
    def c2_kv_source_layer_ids(self) -> tuple[int, ...]:
        return tuple(
            lid for lid in self.kv_source_layer_ids if self.layer_compress_ratio(lid) == 2
        )

    @property
    def last_kv_source_layer_id(self) -> int:
        return max(self.kv_source_layer_ids) if self.kv_source_layer_ids else -1

    def layer_compress_ratio(self, layer_id: int) -> int:
        if layer_id < len(self.compress_ratios):
            return self.compress_ratios[layer_id]
        return 0

    def is_kv_source(self, layer_id: int) -> bool:
        return layer_id < self.num_hidden_layers and layer_id in self.kv_source_layer_ids

    def is_index_source(self, layer_id: int) -> bool:
        return layer_id < self.num_hidden_layers and layer_id in self.index_source_layer_ids

    def kv_source_of(self, layer_id: int) -> int | None:
        if self.layer_compress_ratio(layer_id) == 0:
            return None
        return max(s for s in self.kv_source_layer_ids if s <= layer_id)

    def kv_source_index(self, layer_id: int) -> int | None:
        src = self.kv_source_of(layer_id)
        if src is None:
            return None
        return self.kv_source_layer_ids.index(src)

    def index_source_of(self, layer_id: int) -> int | None:
        if self.layer_compress_ratio(layer_id) == 0:
            return None
        return max(s for s in self.index_source_layer_ids if s <= layer_id)

    @classmethod
    def from_model_dir(
        cls,
        model_path: str | Path,
        *,
        page_tokens: int = 64,
        max_spec_tokens: int | None = None,
    ) -> DeepSeekV41Config:
        cfg_file = Path(model_path) / "config.json"
        with cfg_file.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(
            raw, page_tokens=page_tokens, max_spec_tokens=max_spec_tokens
        )

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        *,
        page_tokens: int = 64,
        max_spec_tokens: int | None = None,
    ) -> DeepSeekV41Config:
        eff_max_spec = (
            default_max_spec_tokens()
            if max_spec_tokens is None
            else max(1, min(int(max_spec_tokens), 5))
        )
        # Flatten text_config onto top-level keys just like DeepseekV41Config in vLLM.
        merged: dict[str, Any] = dict(raw)
        text_cfg = raw.get("text_config")
        if isinstance(text_cfg, dict):
            for k, v in text_cfg.items():
                if k != "model_type":
                    merged[k] = v

        quant_cfg = merged.get("quantization_config") or {}
        quant_method = quant_cfg.get("quant_method", "fp8")
        if quant_method not in ("fp8", "deepseek_v4_fp8"):
            raise ValueError(
                f"Keel DeepSeek V4.1 only supports FP8 deployment; got quant_method={quant_method!r}"
            )
        expert_dtype = merged.get("expert_dtype") or quant_cfg.get("expert_dtype", "fp4")
        if expert_dtype not in ("fp4", "fp8"):
            raise ValueError(
                f"Unsupported DeepSeek V4.1 expert_dtype={expert_dtype!r}; expected 'fp4' or 'fp8'"
            )
        block_size = tuple(quant_cfg.get("weight_block_size") or (32, 32))
        if len(block_size) != 2:
            raise ValueError(f"Expected 2D weight_block_size, got {block_size!r}")

        num_hidden_layers = int(merged["num_hidden_layers"])
        compress_ratios = tuple(
            int(r) for r in (merged.get("compress_ratios") or ([0] * num_hidden_layers))
        )
        kv_source_layers = tuple(
            int(i) for i in (merged.get("kv_source_layer_ids") or ())
        )
        index_source_layers = tuple(
            int(i) for i in (merged.get("index_source_layer_ids") or ())
        )

        for r in compress_ratios:
            if r not in (0, 1, 2):
                raise ValueError(f"Unsupported compress_ratio={r}; expected 0, 1, or 2")
        if page_tokens <= 0 or page_tokens % 2 != 0:
            raise ValueError(f"page_tokens must be a positive even integer, got {page_tokens}")

        num_draft_layers = int(
            merged.get("n_mtp_layers")
            or merged.get("num_nextn_predict_layers")
            or 3
        )
        dspark_targets = tuple(
            int(i)
            for i in (
                merged.get("dspark_target_layer_ids")
                or tuple(range(max(0, num_hidden_layers - 3), num_hidden_layers))
            )
        )
        engram_layers = tuple(int(i) for i in (merged.get("engram_layer_ids") or ()))

        rope_params = merged.get("rope_parameters") or merged.get("rope_scaling")
        engram_raw = {
            k: v for k, v in merged.items() if k.startswith("engram_")
        }

        return cls(
            vocab_size=int(merged["vocab_size"]),
            hidden_size=int(merged["hidden_size"]),
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=int(merged["num_attention_heads"]),
            q_lora_rank=int(merged.get("q_lora_rank", 1280)),
            o_lora_rank=int(merged.get("o_lora_rank", 1024)),
            o_groups=int(merged.get("o_groups", 8)),
            head_dim=int(merged.get("head_dim", 512)),
            qk_rope_head_dim=int(merged.get("qk_rope_head_dim", 64)),
            sliding_window=int(merged.get("sliding_window", 128)),
            max_position_embeddings=int(merged.get("max_position_embeddings", 1048576)),
            rms_norm_eps=float(merged.get("rms_norm_eps", 1e-20)),
            hc_mult=int(merged.get("hc_mult", 4)),
            hc_eps=float(merged.get("hc_eps", 1e-20)),
            hc_sinkhorn_iters=int(merged.get("hc_sinkhorn_iters", 20)),
            compress_ratios=compress_ratios,
            kv_source_layer_ids=kv_source_layers,
            index_source_layer_ids=index_source_layers,
            index_n_heads=int(merged.get("index_n_heads", 32)),
            index_head_dim=int(merged.get("index_head_dim", 128)),
            index_topk=int(merged.get("index_topk", 512)),
            candidate_source_layer_id=int(merged.get("candidate_source_layer_id", -1)),
            candidate_topk_blocks=int(merged.get("candidate_topk_blocks", 0)),
            candidate_block_size=int(merged.get("candidate_block_size", 0)),
            n_routed_experts=int(merged.get("n_routed_experts", 384)),
            num_experts_per_tok=int(merged.get("num_experts_per_tok", 6)),
            moe_intermediate_size=int(merged.get("moe_intermediate_size", 2304)),
            n_shared_experts=int(merged.get("n_shared_experts", 1)),
            routed_scaling_factor=float(merged.get("routed_scaling_factor", 1.5)),
            swiglu_limit=merged.get("swiglu_limit"),
            norm_topk_prob=bool(merged.get("norm_topk_prob", True)),
            scoring_func=str(merged.get("scoring_func", "sqrtsoftplus")),
            topk_method=str(merged.get("topk_method", "noaux_tc")),
            expert_dtype=str(expert_dtype),
            weight_block_size=(int(block_size[0]), int(block_size[1])),
            engram_layer_ids=engram_layers,
            engram_raw_config=engram_raw,
            num_draft_layers=num_draft_layers,
            dspark_target_layer_ids=dspark_targets,
            dspark_n_routed_experts=int(
                merged.get("dspark_n_routed_experts") or merged.get("n_routed_experts", 128)
            ),
            dspark_num_experts_per_tok=int(
                merged.get("dspark_num_experts_per_tok") or 3
            ),
            dspark_markov_rank=int(merged.get("dspark_markov_rank", 256)),
            enable_confidence_head=bool(merged.get("enable_confidence_head", True)),
            rope_theta=float(merged.get("rope_theta", 10000.0)),
            rope_parameters=rope_params,
            page_tokens=page_tokens,
            max_spec_tokens=eff_max_spec,
            max_host_verify_tokens=max(eff_max_spec, default_max_host_verify_tokens()),
            raw_text_config=merged,
        )
