# SPDX-License-Identifier: Apache-2.0
"""GPU identity and cache compatibility fingerprints for DeepSeek V4.1."""

from __future__ import annotations

import hashlib
import json
import os

import torch

from .config import DeepSeekV41Config

B1_KV_LAYOUT = "b1-planar-v1"


def _gpu_uuid_bytes(device_idx: int) -> list[int] | None:
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device_idx)
    uuid_obj = getattr(props, "uuid", None)
    if uuid_obj is None:
        return None
    raw = getattr(uuid_obj, "bytes", None)
    if raw is not None and len(raw) == 16:
        return list(raw)
    return None


def _normalized_vision_precision() -> str:
    raw = os.environ.get("KEEL_VISION_PRECISION", "bf16").strip().lower()
    return raw or "bf16"


def _effective_prefill_attn_proj(
    cfg: DeepSeekV41Config, prefill_bf16_attn_proj: bool
) -> str:
    # MXFP8 + FP4-expert checkpoints dequantize linear weights to BF16 at load time
    # regardless of --prefill-bf16-attn-proj.
    if cfg.weight_block_size == (32, 32) and cfg.expert_dtype == "fp4":
        return "bf16_dequant_at_load"
    return "bf16" if prefill_bf16_attn_proj else "fp8"


def _compute_compat_tags(
    cfg: DeepSeekV41Config,
    tp_size: int,
    model_id: str,
    draft: bool,
    dry_run: bool,
    snapshot: str,
    *,
    vision_precision: str | None = None,
    prefill_bf16_attn_proj: bool = False,
    truncation_policy: str = "frontier_v1",
) -> tuple[str, str]:
    """Compute `(prefix_cache_compat, handoff_compat)` 32-hex compatibility fingerprints.

    - Both tags use the normalized deployment-domain `vision_precision` identically on P
      (with ViT) and pure D (without ViT) so pure D can cleanly receive KV from P within
      the same precision domain while isolating BF16-ViT vs FP8-ViT domains.
    - `prefix_cache_compat` covers EveryPage (`mla_latent` + `index_k`) prefix semantics
      and is independent of `draft_layers`.
    - `handoff_compat` (also used as `cache_compat`) additionally binds `draft_layers`
      because `swa_state` Handoff snapshots include draft SWA rings when draft is enabled.
    """
    eff_vis_prec = (
        str(vision_precision).strip().lower()
        if vision_precision is not None
        else _normalized_vision_precision()
    )
    prefix_payload = {
        "arch": "deepseek_v41_fp8_fp4kv",
        "model_id": model_id,
        "dry_run": dry_run,
        "checkpoint": snapshot,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "num_attention_heads": cfg.num_attention_heads,
        "head_dim": cfg.head_dim,
        "qk_rope_head_dim": cfg.qk_rope_head_dim,
        "q_lora_rank": cfg.q_lora_rank,
        "o_lora_rank": cfg.o_lora_rank,
        "o_groups": cfg.o_groups,
        "sliding_window": cfg.sliding_window,
        "rms_norm_eps": cfg.rms_norm_eps,
        "hc_mult": cfg.hc_mult,
        "hc_eps": cfg.hc_eps,
        "hc_sinkhorn_iters": cfg.hc_sinkhorn_iters,
        "rope_theta": cfg.rope_theta,
        "rope_parameters": cfg.rope_parameters,
        "expert_dtype": cfg.expert_dtype,
        "weight_block_size": list(cfg.weight_block_size),
        "layout": B1_KV_LAYOUT,
        "truncation_policy": str(truncation_policy),
        "layers": cfg.num_hidden_layers,
        "kv_sources": list(cfg.kv_source_layer_ids),
        "index_sources": list(cfg.index_source_layer_ids),
        "index_n_heads": cfg.index_n_heads,
        "index_head_dim": cfg.index_head_dim,
        "index_topk": cfg.index_topk,
        "candidate_source_layer_id": cfg.candidate_source_layer_id,
        "candidate_block_size": cfg.candidate_block_size,
        "candidate_topk_blocks": cfg.candidate_topk_blocks,
        "compress_ratios": [cfg.layer_compress_ratio(i) for i in cfg.kv_source_layer_ids],
        "engram_layers": list(cfg.engram_layer_ids),
        "mla_bytes": cfg.mla_bytes_per_token,
        "index_k_bytes": cfg.index_k_bytes_per_token,
        "swa_bytes": cfg.swa_bytes_per_token,
        "page_tokens": cfg.page_tokens,
        "vision_precision": eff_vis_prec,
        "prefill_attn_proj": _effective_prefill_attn_proj(cfg, prefill_bf16_attn_proj),
        "tp": tp_size,
    }
    prefix_tag = hashlib.sha256(
        json.dumps(prefix_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:32]
    handoff_payload = dict(prefix_payload)
    handoff_payload["draft_layers"] = cfg.num_draft_layers if draft else 0
    handoff_payload["max_spec_tokens"] = cfg.max_spec_tokens if draft else 0
    handoff_tag = hashlib.sha256(
        json.dumps(handoff_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:32]
    return prefix_tag, handoff_tag


def _compute_cache_compat(
    cfg: DeepSeekV41Config, tp_size: int, model_id: str, draft: bool,
    dry_run: bool, snapshot: str,
    *,
    vision_precision: str | None = None,
    prefill_bf16_attn_proj: bool = False,
    truncation_policy: str = "frontier_v1",
) -> str:
    _, handoff_tag = _compute_compat_tags(
        cfg,
        tp_size,
        model_id,
        draft,
        dry_run,
        snapshot,
        vision_precision=vision_precision,
        prefill_bf16_attn_proj=prefill_bf16_attn_proj,
        truncation_policy=truncation_policy,
    )
    return handoff_tag
