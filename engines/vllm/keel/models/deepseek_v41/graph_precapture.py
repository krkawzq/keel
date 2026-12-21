# SPDX-License-Identifier: Apache-2.0
"""Startup CUDA Graph pre-capture driver for DeepSeek V4.1 Keel engine.

Captures the exact registered bucket list in descending size order (largest
bucket first) on a single reused capture stream so PyTorch's shared graph pool
pre-allocates peak activation blocks once and all smaller buckets reuse them.

Lossless KV preservation (`preserve_kv_v1`):
During warmup and capture, `workspace._precapture_readonly_kv` is enabled so:
1. `StaticGraphStepBuffers.req_cached_tokens` is set to `0x3FFFFFFF`, inhibiting
   all physical `mla_latent` page writes inside `compress_norm_b1_insert`.
2. `GATHER_FLAG_READONLY_KV` causes `gather_step_workspace_state` (and the CPU
   fallback) to emit `-1` into `idx_slot_mapping`, inhibiting all physical
   `index_k` writes inside `produce_mxfp4_k` while keeping `page_table_idx`
   populated with read-only page `0` for Indexer read kernels. Without separate
   Indexer page tables, dummy slots keep Index-K mappings empty.
3. `swa_state_pool` is never accessed during precapture.

Master's attached physical KV pages (including page 0) are therefore 100%
read-only throughout `AttachKvPool` -> `Prepare` even if a rank crashes mid-capture.
All Engine-private dummy workspace slots (SWA rings, C2 checkpoints, page tables)
are reset cleanly before returning.
"""

from __future__ import annotations

import contextlib
import logging
import time
import warnings
from typing import Any

import torch

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.env import env_str
from vllm.keel.runtime.extensions import SamplingParams
from vllm.keel.runtime.slot_table import SlotState

from . import ops
from .contract import FUSED_SPEC_FAST_MAX_BATCH, fused_spec_fast_enabled
from .graph_planner import (
    DEFAULT_ADAPTIVE_SPEC_TIERS as DEFAULT_ADAPTIVE_SPEC_TIERS,
    DEFAULT_PREFILL_WARMUP_CHUNKS as DEFAULT_PREFILL_WARMUP_CHUNKS,
    DEFAULT_REGIME0_MAX_BUCKET as DEFAULT_REGIME0_MAX_BUCKET,
    _adaptive_width_for_num_reqs as _adaptive_width_for_num_reqs,
    _bucket_prev_map,
    _effective_ctx_regimes_for_bucket,
    _fast_k5_max_batch,
    _parse_adaptive_spec_tiers,
    _parse_precapture_regime0_max_bucket,
    _parse_precapture_spec_widths,
    _parse_precapture_stochastic_max_bucket,
    _parse_precapture_temperatures,
    _resolve_prefill_warmup_chunks,
    _should_precapture_engram,
    _temps_for_bucket,
    plan_adaptive_widths,
    precapture_banned_count,
    reachable_draft_widths_for_bucket,
    reachable_verify_block_sizes_for_bucket,
)
from .kernel_types import StepBucket
from .sampling import (
    BANNED_CAPS,
    apply_logits_mask_penalties_sharded,
    banned_capacity,
    has_native_filtered_sampling,
    has_native_hx_argmax_merge,
    reduce_sharded_greedy_argmax,
    sample_decode_filtered_step,
)
from .step_context import (
    StaticGraphStepBuffers,
    _gather_op_supports_separate_idx,
)
from .workspace import KIND_INDEX_K, KIND_MLA_LATENT

logger = logging.getLogger(__name__)

_UNIFIED_BANNED_CAP: int = int(BANNED_CAPS[-1])
_UNIFIED_BANNED_IDS: tuple[int, ...] = (
    (-1,) * (int(BANNED_CAPS[-2]) + 1) if len(BANNED_CAPS) >= 2 else (-1,)
)
_UNIFIED_FILTER_MIN_P: float = 1e-50


def _parse_precapture_banned_count() -> int:
    """Support direct callers of the two-name parser outside graph planning."""
    alias = env_str("KEEL_DEEPSEEK_V41_GRAPH_CAPTURE_BANNED_COUNT")
    if alias and not env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_BANNED_COUNT"):
        warnings.warn(
            "Use KEEL_DEEPSEEK_V41_PRECAPTURE_BANNED_COUNT for graph planning",
            DeprecationWarning,
            stacklevel=2,
        )
        return max(0, int(alias))
    return precapture_banned_count()


def precapture_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_CUDA_GRAPHS", "1").lower()
    return raw not in ("0", "false", "no", "off")


def prefill_warmup_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_WARMUP_PREFILL", "1").lower()
    return raw not in ("0", "false", "no", "off")


def tp_allreduce_warmup_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_WARMUP_TP_ALLREDUCE", "1").lower()
    return raw not in ("0", "false", "no", "off")


@torch.inference_mode()
def warmup_tp_allreduce_backend(
    engine: Any,
    *,
    token_counts: tuple[int, ...] | None = None,
    force: bool = False,
) -> bool:
    """Warm up vLLM TP AllReduce (including FlashInfer MNNVL cold JIT) before ``ready``.

    Prefill nodes typically run with ``enable_cuda_graph=False`` (skipping graph
    precapture), while Decode/Verify CUDA Graphs use native ``mhc_comm_handle``
    instead of ``tensor_model_parallel_all_reduce``. Warming representative 2D
    ``[T, hidden_size]`` BF16 shapes during ``prepare()`` compiles & caches
    ``trtllm_mnnvl_comm`` (both ``T <= 16`` and ``T > 16`` PDL modes plus large-T
    fallback) before serving begins, eliminating the ~52s cold-JIT TTFT stall.
    """
    if not tp_allreduce_warmup_enabled():
        return False
    if (
        engine.dry_run
        or engine.device.type != "cuda"
        or engine.cfg is None
        or int(getattr(engine, "tp_size", 1)) <= 1
    ):
        return False
    if not force and getattr(engine, "_tp_allreduce_warmed", False):
        return False

    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    if not model_parallel_is_initialized():
        return False

    hidden_size = int(engine.cfg.hidden_size)
    max_bt = max(1, int(getattr(engine, "max_batch_tokens", 2048)))
    if token_counts is None:
        shapes = sorted({1, min(32, max_bt), min(2048, max_bt)})
    else:
        shapes = sorted({max(1, int(t)) for t in token_counts})

    t0 = time.perf_counter()

    def _run_shapes() -> None:
        for n_tok in shapes:
            buf = torch.zeros((n_tok, hidden_size), dtype=torch.bfloat16, device=engine.device)
            _ = tensor_model_parallel_all_reduce(buf)
        torch.cuda.synchronize(engine.device)

    vllm_cfg = getattr(engine, "_vllm_config", None)
    if vllm_cfg is not None:
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(vllm_cfg):
            _run_shapes()
    else:
        _run_shapes()

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()

    engine._tp_allreduce_warmed = True
    if getattr(engine, "rank", 0) == 0:
        logger.info(
            "[rank0] warmed TP AllReduce backend (tp=%d, hidden=%d, shapes=%s) in %.2fs",
            int(engine.tp_size),
            hidden_size,
            shapes,
            time.perf_counter() - t0,
        )
    return True


def _reset_dummy_slots(workspace: Any, count: int) -> None:
    """Zero-pollution cleanup of all touched dummy slots, rings, C2 checkpoints, and page tables."""
    if count <= 0:
        return
    if hasattr(workspace, "reset_slots_batch"):
        workspace.reset_slots_batch(
            list(range(count)),
            valid_start=0,
            reset_page_tables=True,
        )
    else:
        for slot in range(count):
            workspace.reset_slot(slot, valid_start=0)
    for ring in getattr(workspace, "swa_rings", ()):
        if ring.ndim >= 2 and ring.shape[0] > 0:
            ring[:count].zero_()
    for attr in (
        "swa_early_valid_begin",
        "swa_early_valid_end",
        "swa_late_valid_begin",
        "swa_late_valid_end",
        "swa_draft_valid_begin",
        "swa_draft_valid_end",
    ):
        t = getattr(workspace, attr, None)
        if t is not None:
            t[:count].zero_()
    for attr in ("c2_pending_latent", "c2_pending_gate", "c2_pending_scratch_latent", "c2_pending_scratch_gate"):
        for buf in getattr(workspace, attr, {}).values():
            buf[:count].zero_()
    for attr in ("c2_pending_pos", "c2_pending_scratch_pos"):
        for buf in getattr(workspace, attr, {}).values():
            buf[:count].fill_(-1)
    for buf in getattr(workspace, "c2_ckpt_latent", {}).values():
        buf.zero_()
    for buf in getattr(workspace, "c2_ckpt_gate", {}).values():
        buf.zero_()
    for buf in getattr(workspace, "c2_ckpt_pos", {}).values():
        buf.fill_(-1)
    if hasattr(workspace, "engram_lookback"):
        workspace.engram_lookback[:count].fill_(-1)
    if hasattr(workspace, "_engram_lookback_host"):
        lb_host = workspace._engram_lookback_host
        lb_dirty = getattr(workspace, "_engram_lookback_dirty", None)
        for s in range(min(count, len(lb_host))):
            lb_host[s] = [-1] * len(lb_host[s])
            if lb_dirty is not None:
                lb_dirty.discard(s)
    if hasattr(workspace, "_pin_engram_lb"):
        workspace._pin_engram_lb[:count].fill_(-1)
    if hasattr(workspace, "draft_q_stats"):
        workspace.draft_q_stats[:count].zero_()
    if hasattr(workspace, "draft_confidence_probs"):
        workspace.draft_confidence_probs[:count].fill_(1.0)
    if hasattr(workspace, "rng_seed"):
        workspace.rng_seed[:count].zero_()
    if hasattr(workspace, "rng_counter"):
        workspace.rng_counter[:count].zero_()
    if hasattr(workspace, "last_sampled_tokens"):
        workspace.last_sampled_tokens[:count].zero_()
    if hasattr(workspace, "draft_tokens"):
        workspace.draft_tokens[:count].zero_()
    if hasattr(workspace, "slot_page_counts"):
        workspace.slot_page_counts[:count].zero_()
    if hasattr(workspace, "slot_page_counts_idx"):
        workspace.slot_page_counts_idx[:count].zero_()
    if hasattr(workspace, "slot_page_table_mla"):
        workspace.slot_page_table_mla[:count].fill_(-1)
    if hasattr(workspace, "slot_page_table_idx"):
        workspace.slot_page_table_idx[:count].fill_(-1)
    if hasattr(workspace, "_pin_slot_pt_mla"):
        workspace._pin_slot_pt_mla[:count].fill_(-1)
    if hasattr(workspace, "_pin_slot_pt_idx"):
        workspace._pin_slot_pt_idx[:count].fill_(-1)
    if hasattr(workspace, "_pin_slot_pt_counts_mla"):
        workspace._pin_slot_pt_counts_mla[:count].zero_()
    if hasattr(workspace, "_pin_slot_pt_counts_idx"):
        workspace._pin_slot_pt_counts_idx[:count].zero_()
    if hasattr(workspace, "_slot_mla_len"):
        for s in range(min(count, len(workspace._slot_mla_len))):
            workspace._slot_mla_len[s] = 0
    if hasattr(workspace, "_slot_idx_len"):
        for s in range(min(count, len(workspace._slot_idx_len))):
            workspace._slot_idx_len[s] = 0
    if hasattr(workspace, "_slot_mla_eq_idx"):
        for s in range(min(count, len(workspace._slot_mla_eq_idx))):
            workspace._slot_mla_eq_idx[s] = True
            if hasattr(workspace, "_slot_eq_counts"):
                workspace._slot_eq_counts[s] = (0, 0)


def _dummy_pos_and_pages(
    cfg: Any, ctx_regime: int, *, num_tokens_per_req: int = 1
) -> tuple[int, list[int]]:
    """Return a valid (position, page_list) pair that hits ``ctx_regime`` using page 0."""
    topk = max(1, int(cfg.index_topk))
    page_tokens = max(1, int(cfg.page_tokens))
    if ctx_regime == 0:
        pos = 1
    elif ctx_regime == 1:
        pos = topk + 1
    else:
        pos = 2 * topk + 1
    total_len = pos + num_tokens_per_req
    num_pages = max(1, (total_len + page_tokens - 1) // page_tokens)
    return pos, [0] * num_pages


def _seed_dummy_slot_pages(
    ws: Any,
    member_slots: list[int],
    dummy_pages: list[int],
) -> dict[tuple[int, int], list[int]] | None:
    """Populate read-only MLA (and Index-K when supported) page tables for lossless precapture.

    When separate Indexer page tables and ``GATHER_FLAG_READONLY_KV`` are supported,
    both ``KIND_MLA_LATENT`` and ``KIND_INDEX_K`` are seeded with read-only physical
    page 0 so ``mla_forward``, ``indexer_full_scan``, and ``indexer_c1_rescore`` read
    valid page 0 while ``GATHER_FLAG_READONLY_KV`` emits ``-1`` for every
    ``idx_slot_mapping`` row (zero writes to ``index_k_caches``).
    Without ``GATHER_FLAG_READONLY_KV``, Index-K tables stay empty (``-1``).
    """
    dev = getattr(ws, "device", None)
    is_cuda_ws = getattr(dev, "type", None) == "cuda"
    supports_sep_readonly = (not is_cuda_ws) or _gather_op_supports_separate_idx()
    if hasattr(ws, "set_slot_pages"):
        for s in member_slots:
            ws.set_slot_pages(s, KIND_MLA_LATENT, 0, dummy_pages)
            if supports_sep_readonly:
                ws.set_slot_pages(s, KIND_INDEX_K, 0, dummy_pages)
            else:
                if hasattr(ws, "slot_page_counts_idx"):
                    ws.slot_page_counts_idx[s] = 0
                if hasattr(ws, "slot_page_table_idx"):
                    ws.slot_page_table_idx[s].fill_(-1)
                if hasattr(ws, "_slot_idx_len"):
                    old_i = ws._slot_idx_len[s]
                    if old_i > 0 and hasattr(ws, "_pin_slot_pt_idx"):
                        ws._pin_slot_pt_idx[s, :old_i].fill_(-1)
                    ws._slot_idx_len[s] = 0
                if hasattr(ws, "_pin_slot_pt_counts_idx"):
                    ws._pin_slot_pt_counts_idx[s] = 0
                if hasattr(ws, "_slot_mla_eq_idx"):
                    ws._slot_mla_eq_idx[s] = False
                if hasattr(ws, "_slot_eq_counts"):
                    ws._slot_eq_counts[s] = (0, 0)
        return None
    page_tables: dict[tuple[int, int], list[int]] = {}
    for s in member_slots:
        page_tables[(s, KIND_MLA_LATENT)] = dummy_pages
        page_tables[(s, KIND_INDEX_K)] = dummy_pages if supports_sep_readonly else []
    return page_tables


def _fast_precapture_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "1").lower()
    return raw not in ("0", "false", "no", "off")


def _precapture_decode_bucket(
    engine: Any,
    bucket_rows: int,
    ctx_regime: int,
    *,
    enable_engram: bool = False,
    temperature: float = 0.0,
    any_filtered: bool = False,
    banned_cap: int = 0,
    page_tables_arg: dict[tuple[int, int], list[int]] | None = None,
    pages_preseeded: bool = False,
    trunk_supports_norm_flag: bool | None = None,
) -> bool:
    runner = engine.cuda_graph_runner
    any_stochastic = float(temperature) > 0.0
    use_fused_greedy = (
        (not any_stochastic)
        and (not any_filtered)
        and not banned_cap
        and has_native_hx_argmax_merge()
        and hasattr(engine.model, "_native_bf16_lm_head_weight")
        and hasattr(engine.model, "lm_head")
        and hasattr(engine.model, "compute_sharded_greedy_argmax_from_hidden")
    )
    variant: tuple[Any, ...] = (
        (ctx_regime, bool(enable_engram), any_stochastic, bool(any_filtered), banned_cap)
        if any_stochastic or any_filtered or banned_cap
        else (ctx_regime, bool(enable_engram))
    )
    if runner.has_graph(ExecMode.DECODE, bucket_rows, variant) or runner.is_failed(
        ExecMode.DECODE, bucket_rows, variant
    ):
        return False

    cfg = engine.cfg
    ws = engine.workspace
    pos, dummy_pages = _dummy_pos_and_pages(cfg, ctx_regime, num_tokens_per_req=1)
    member_slots = list(range(bucket_rows))
    member_positions = [pos] * bucket_rows
    flat_tokens = [0] * bucket_rows
    temperatures = [float(temperature)] * bucket_rows
    if not pages_preseeded:
        page_tables_arg = _seed_dummy_slot_pages(ws, member_slots, dummy_pages)

    engram_ctrl = getattr(engine.model, "engram", None) if engine.model is not None else None
    engram_cols = (
        int(engram_ctrl.n_hash_cols)
        if enable_engram and engram_ctrl is not None
        else 0
    )
    engram_hdim = (
        int(engram_ctrl.head_dim)
        if enable_engram and engram_ctrl is not None
        else 0
    )

    bufs: StaticGraphStepBuffers = runner.get_or_create_buffers(
        ExecMode.DECODE,
        bucket_rows,
        variant,
        lambda: StaticGraphStepBuffers(
            mode="decode",
            bucket_reqs=bucket_rows,
            cfg=cfg,
            workspace=ws,
            ctx_regime=ctx_regime,
            enable_engram=enable_engram,
            engram_n_hash_cols=engram_cols,
            engram_head_dim=engram_hdim,
        ),
    )
    if not bufs.populate_decode(
        member_slots=member_slots,
        member_positions=member_positions,
        flat_tokens=flat_tokens,
        temperatures=temperatures,
        page_tables=page_tables_arg,
    ):
        return False

    aux = None
    if any_filtered or banned_cap:
        key = (bucket_rows, banned_cap)
        aux = engine._decode_filter_aux_bufs.get(key)
        if aux is None:
            aux = runner.make_filter_aux(bufs.req_cap, banned_cap, engine.device)
            engine._decode_filter_aux_bufs[key] = aux
        if any_filtered:
            aux.top_k_dev.zero_()
            aux.top_p_dev.fill_(1.0)
            aux.min_p_dev.zero_()
            aux._filter_key = None

    static_engram_pair = (
        (bufs.engram_rows, bufs.engram_mask)
        if (enable_engram and bufs.engram_rows is not None and bufs.engram_mask is not None)
        else None
    )
    if static_engram_pair is not None:
        static_engram_pair[0].zero_()
        static_engram_pair[1].zero_()
        bufs._engram_mask_dirty = False

    effective_hx = (
        engine._hx_handle
        if engine.tp_size > 1
        else (engine._hx_handle if engine._hx_handle >= 0 else -1)
    )
    snap = ws.snapshot_slots_for_capture(member_slots)

    def _restore() -> None:
        ws.restore_slots_from_capture(snap)

    if trunk_supports_norm_flag is None:
        import inspect as _inspect

        trunk_supports_norm_flag = (
            "apply_final_norm" in _inspect.signature(engine.model.forward_trunk).parameters
        )
    use_fused_norm_head = trunk_supports_norm_flag and (
        (
            use_fused_greedy
            and hasattr(engine.model, "compute_sharded_greedy_argmax_from_hidden")
        )
        or (
            not use_fused_greedy
            and hasattr(engine.model, "compute_sharded_logits_from_hidden")
        )
    )

    decode_draft_model = (
        getattr(engine.model, "draft", None)
        if (getattr(engine, "enable_draft", False) and cfg.num_draft_layers > 0)
        else None
    )

    def _body() -> None:
        bufs.gather_workspace_state()
        trunk_kw: dict[str, Any] = {
            "engram_ref": None,
            "engram_staging": None,
            "static_engram_inputs": static_engram_pair,
            "member_media_spans": None,
            "capture_dspark_aux": decode_draft_model is not None,
        }
        if use_fused_norm_head:
            trunk_kw["apply_final_norm"] = False
        if engine._vllm_config is not None:
            from vllm.forward_context import set_forward_context

            with set_forward_context(
                attn_metadata=bufs.indexer_attn_meta,
                vllm_config=engine._vllm_config,
            ):
                hidden_g, dspark_aux_g = engine.model.forward_trunk(
                    bufs.input_ids,
                    bufs.positions,
                    bufs.step_meta,
                    **trunk_kw,
                )
        else:
            hidden_g, dspark_aux_g = engine.model.forward_trunk(
                bufs.input_ids,
                bufs.positions,
                bufs.step_meta,
                **trunk_kw,
            )
        seeded_draft_g = False
        if decode_draft_model is not None and dspark_aux_g is not None:
            main_x_g = decode_draft_model.combine_target_aux(dspark_aux_g)
            decode_draft_model.seed_context_kv_planar(
                main_x_g,
                bufs.positions,
                bufs.req_slot_ids,
                bufs.row_requests,
            )
            seeded_draft_g = True
        assert bufs.tokens_out is not None
        if use_fused_greedy:
            lm_w_local = int(engine.model.lm_head.weight.shape[0])
            v_begin = engine.rank * lm_w_local
            if use_fused_norm_head:
                l_vals, l_ids = engine.model.compute_sharded_greedy_argmax_from_hidden(
                    hidden_g, vocab_begin=v_begin
                )
            else:
                l_vals, l_ids = engine.model.compute_sharded_greedy_argmax(
                    hidden_g, vocab_begin=v_begin
                )
            reduce_sharded_greedy_argmax(
                l_vals,
                l_ids,
                tp_size=engine.tp_size,
                hx_handle=effective_hx,
                device_row_count=bufs.device_rows,
                out=bufs.tokens_out,
            )
        else:
            if use_fused_norm_head:
                sh_logits = engine.model.compute_sharded_logits_from_hidden(hidden_g)
            else:
                sh_logits = engine.model.compute_sharded_logits(hidden_g)
            if aux is not None and aux.banned_dev is not None:
                apply_logits_mask_penalties_sharded(
                    sh_logits,
                    vocab_begin=engine.rank * int(sh_logits.shape[-1]),
                    device_row_count=bufs.device_rows,
                    row_requests=bufs.row_requests,
                    banned_tokens=aux.banned_dev,
                    banned_fill_value=float("-inf"),
                )
            if any_filtered and aux is not None:
                sample_decode_filtered_step(
                    hx_handle=effective_hx,
                    tp=engine.tp_size,
                    logits=sh_logits,
                    device_row_count=bufs.device_rows,
                    row_requests=bufs.row_requests,
                    temperatures=bufs.temperatures[:bucket_rows],
                    top_k=aux.top_k_dev,
                    top_p=aux.top_p_dev,
                    min_p=aux.min_p_dev,
                    rng_seed=bufs.rng_seed[:bucket_rows],
                    rng_counter=bufs.rng_counter[:bucket_rows],
                    positions=bufs.positions_i32,
                    tokens_out=bufs.tokens_out,
                )
            else:
                ops.sample_decode_step(
                    hx_handle=effective_hx,
                    tp=engine.tp_size,
                    logits=sh_logits,
                    device_row_count=bufs.device_rows,
                    temperatures=bufs.temperatures[:bucket_rows],
                    rng_seed=bufs.rng_seed[:bucket_rows],
                    rng_counter=bufs.rng_counter[:bucket_rows],
                    positions=bufs.positions_i32,
                    tokens_out=bufs.tokens_out,
                )
        ws.advance_swa_ranges_batch(
            bufs.req_slot_ids[:bucket_rows],
            bufs.committed_tokens[:bucket_rows],
            bufs.new_ends[:bucket_rows],
            groups=("early", "late", "draft") if seeded_draft_g else ("early", "late"),
            device_req_count=bufs.device_requests,
            rng_counter_src=bufs.rng_counter[:bucket_rows],
            last_tokens_src=bufs.tokens_out,
        )

    ok = runner.try_capture_bucket(
        ExecMode.DECODE,
        bucket_rows,
        _body,
        before_iter=_restore,
        variant=variant,
    )
    if ok and not _fast_precapture_enabled():
        # Execute one upload/warmup replay during prepare() so the first live replay has zero upload stall.
        _restore()
        runner.replay(ExecMode.DECODE, bucket_rows, variant=variant)
    _restore()
    return ok


@torch.inference_mode()
def precapture_stage2(engine: Any) -> None:
    """Exercise the pruned trunk on packed, write-protected dummy slots."""
    from .stage2_graph import (
        STAGE2_MAX_B,
        STAGE2_T_BUCKETS,
        stage2_cuda_graph_enabled,
        stage2_precapture_max_t,
    )
    from .step_context import DEFAULT_PREFILL_LATE_TAIL_TOKENS

    tail = engine.prefill_late_prune_tail
    if (not stage2_cuda_graph_enabled() or engine.tp_size not in (4, 8)
            or not tail or tail <= 0):
        return
    tail = min(tail, DEFAULT_PREFILL_LATE_TAIL_TOKENS)
    precapture_max_t = stage2_precapture_max_t()
    if precapture_max_t <= 0:
        return
    ws = engine.workspace
    runner = engine.model._stage2_graph_runner
    builder = engine.meta_builder
    draft = engine.enable_draft and engine.cfg.num_draft_layers > 0
    touched = 0
    readonly = ws._precapture_readonly_kv
    ws._precapture_readonly_kv = True
    try:
        for rows in reversed(STAGE2_T_BUCKETS):
            count = (rows + tail - 1) // tail
            if (
                rows > precapture_max_t
                or rows + count > engine.max_batch_tokens
                or count > min(engine.max_seqs, STAGE2_MAX_B)
            ):
                continue
            if not runner._has_capture_vram_headroom(engine.device):
                if engine.rank == 0:
                    logger.info(
                        "[rank0] Skipping Stage-2 precapture bucket=%d "
                        "(VRAM headroom)",
                        rows,
                    )
                continue
            # One extra early row per request forces the same split as live
            # chunked prefill. The late and draft windows are identical.
            lens = [1 + (rows + i) // count for i in range(count)]
            slots = list(range(count))
            touched = max(touched, count)
            _reset_dummy_slots(ws, count)
            pages = [0] * ((max(lens) + engine.page_tokens - 1) // engine.page_tokens)
            tables = _seed_dummy_slot_pages(ws, slots, pages)
            common = dict(
                member_slots=slots, member_positions=[0] * count,
                member_query_lens=lens, page_tables=tables,
                member_cached_tokens=[0x3FFF_FFFF] * count,
                precomputed_page_tables=builder.build_page_table_tensors(slots, tables),
            )
            plan = builder.build_prefill_stage_plan(
                **common, member_wants_sample=[True] * count,
                member_late_from=[1] * count, member_seed_from=[1] * count,
                enable_draft_seed=draft,
            )
            ids, positions, meta = builder.build_with_input_ids(
                **common, mode="prefill", flat_tokens=[0] * sum(lens),
                prefill_plan=plan,
            )
            engine._run_model_trunk(
                ids, positions, meta, engram_ref=None, engram_staging=None,
                member_media_spans=None, capture_dspark_aux=draft,
                apply_final_norm=not engine._model_supports_skip_trunk_norm(),
            )
    finally:
        ws._precapture_readonly_kv = readonly
        _reset_dummy_slots(ws, touched)
        torch.cuda.synchronize(engine.device)
        torch.cuda.empty_cache()
    if engine.rank == 0:
        logger.info("[rank0] Stage-2 captured buckets=%s", runner.captured_keys)


@torch.inference_mode()
def warmup_prefill_kernels(
    engine: Any,
    *,
    chunk_sizes: tuple[int, ...] | None = None,
    force: bool = False,
) -> list[int]:
    """Warm up Prefill trunk, draft-seed, Engram Triton, and sampling kernels before ``ready``.

    Runs under ``workspace._precapture_readonly_kv = True`` so attached physical KV pages
    (including page 0) remain 100% read-only and dummy slot 0 is reset spotless afterward.
    """
    if not prefill_warmup_enabled():
        return []
    if (
        engine.dry_run
        or engine.device.type != "cuda"
        or engine.model is None
        or engine.workspace is None
        or engine.meta_builder is None
        or engine.cfg is None
    ):
        return []

    cfg = engine.cfg
    ws = engine.workspace
    if cfg.kv_source_layer_ids:
        if not ws.mla_latent_caches or not ws.index_k_caches:
            return []
        min_pages = min(
            min(c.shape[0] for c in ws.mla_latent_caches.values()),
            min(c.shape[0] for c in ws.index_k_caches.values()),
        )
        if min_pages <= 0:
            return []

    max_bt = max(1, int(getattr(engine, "max_batch_tokens", 2048)))
    resolved: list[int] = _resolve_prefill_warmup_chunks(chunk_sizes, max_bt)
    if not resolved:
        return []

    prev_warmed: set[int] = getattr(engine, "_prefill_warmed_chunks", set())
    if not force:
        todo = [c for c in resolved if c not in prev_warmed]
        if not todo:
            return []
    else:
        todo = resolved

    warmup_tp_allreduce_backend(engine)

    t0 = time.perf_counter()
    page_tokens = max(1, int(cfg.page_tokens))
    max_chunk = todo[0]
    num_pages = max(1, (max_chunk + page_tokens - 1) // page_tokens)
    dummy_pages = [0] * num_pages
    page_tables_arg = _seed_dummy_slot_pages(ws, [0], dummy_pages)

    engram_ctrl = getattr(engine.model, "engram", None)
    engram_enabled = bool(engram_ctrl is not None and getattr(engram_ctrl, "enabled", False))

    prev_readonly_kv = getattr(ws, "_precapture_readonly_kv", False)
    ws._precapture_readonly_kv = True
    try:
        # Warm Engram fused weights and both Triton kernel variants (HAS_MASK=False/True).
        if engram_enabled and engram_ctrl is not None:
            raw_layers_e = getattr(engram_ctrl, "layers", ())
            layers_e = (
                list(raw_layers_e.values())
                if isinstance(raw_layers_e, dict)
                else list(raw_layers_e)
            )
            for lyr in layers_e:
                if hasattr(lyr, "prepare_fused_weight"):
                    lyr.prepare_fused_weight()
            if layers_e:
                l0 = layers_e[0]
                h_dummy = torch.zeros(
                    (1, int(cfg.hc_mult), int(cfg.hidden_size)),
                    dtype=torch.bfloat16,
                    device=engine.device,
                )
                r_dummy = torch.zeros(
                    (1, int(engram_ctrl.n_hash_cols) * int(engram_ctrl.head_dim)),
                    dtype=torch.bfloat16,
                    device=engine.device,
                )
                m_dummy = torch.zeros((1,), dtype=torch.bool, device=engine.device)
                _ = l0(h_dummy, r_dummy, None)
                _ = l0(h_dummy, r_dummy, m_dummy)

        capture_aux = bool(
            getattr(engine, "enable_draft", False)
            and cfg.num_draft_layers > 0
            and getattr(engine.model, "draft", None) is not None
        )
        skip_norm = bool(
            hasattr(engine, "_model_supports_skip_trunk_norm")
            and engine._model_supports_skip_trunk_norm()
        )
        effective_hx = (
            engine._hx_handle
            if engine.tp_size > 1
            else (engine._hx_handle if engine._hx_handle >= 0 else -1)
        )

        for n_tok in todo:
            ws.reset_slot(0, valid_start=0)
            if page_tables_arg is None:
                _seed_dummy_slot_pages(ws, [0], dummy_pages)
            input_ids, positions, step_meta = engine.meta_builder.build_with_input_ids(
                mode="prefill",
                member_slots=[0],
                member_positions=[0],
                member_query_lens=[n_tok],
                flat_tokens=[0] * n_tok,
                page_tables=page_tables_arg,
                member_cached_tokens=[0x3FFF_FFFF],
            )
            hidden, dspark_aux = engine._run_model_trunk(
                input_ids,
                positions,
                step_meta,
                engram_ref=None,
                engram_staging=None,
                member_media_spans=None,
                capture_dspark_aux=capture_aux,
                apply_final_norm=(not skip_norm),
            )
            if capture_aux and dspark_aux is not None and getattr(engine.model, "draft", None) is not None:
                tail = min(n_tok, ops.SLIDING_WINDOW)
                seed_aux = dspark_aux[-tail:]
                seed_pos = positions[-tail:]
                seed_row_reqs = step_meta.swa_metadata.row_requests[-tail:]
                main_x = engine.model.draft.combine_target_aux(seed_aux)
                engine.model.draft.seed_context_kv_planar(
                    main_x,
                    seed_pos,
                    step_meta.swa_metadata.req_slot_ids,
                    seed_row_reqs,
                )
            if hidden.shape[0] > 0:
                last_h = hidden[-1:]
                out_tok = torch.zeros((1,), dtype=torch.int32, device=engine.device)
                row_cnt = torch.ones((1,), dtype=torch.int32, device=engine.device)
                if (
                    has_native_hx_argmax_merge()
                    and hasattr(engine.model, "_native_bf16_lm_head_weight")
                    and hasattr(engine.model, "lm_head")
                    and hasattr(engine.model, "compute_sharded_greedy_argmax_from_hidden")
                ):
                    lm_w_local = int(engine.model.lm_head.weight.shape[0])
                    v_begin = engine.rank * lm_w_local
                    l_vals, l_ids = (
                        engine.model.compute_sharded_greedy_argmax_from_hidden(
                            last_h, vocab_begin=v_begin
                        )
                        if skip_norm
                        else engine.model.compute_sharded_greedy_argmax(
                            last_h, vocab_begin=v_begin
                        )
                    )
                    reduce_sharded_greedy_argmax(
                        l_vals,
                        l_ids,
                        tp_size=engine.tp_size,
                        hx_handle=effective_hx,
                        device_row_count=row_cnt,
                        out=out_tok,
                    )
                if has_native_filtered_sampling() and hasattr(
                    engine.model, "compute_sharded_logits_from_hidden"
                ):
                    sh_l = (
                        engine.model.compute_sharded_logits_from_hidden(last_h)
                        if skip_norm
                        else engine.model.compute_sharded_logits(last_h)
                    )
                    rr = torch.zeros((1,), dtype=torch.int32, device=engine.device)
                    bt = torch.full((1, 16), -1, dtype=torch.int32, device=engine.device)
                    apply_logits_mask_penalties_sharded(
                        sh_l,
                        vocab_begin=engine.rank * int(sh_l.shape[-1]),
                        device_row_count=row_cnt,
                        row_requests=rr,
                        banned_tokens=bt,
                        banned_fill_value=float("-inf"),
                    )
                    sample_decode_filtered_step(
                        hx_handle=effective_hx,
                        tp=engine.tp_size,
                        logits=sh_l,
                        device_row_count=row_cnt,
                        row_requests=rr,
                        temperatures=torch.full((1,), 0.6, dtype=torch.float32, device=engine.device),
                        top_k=torch.zeros((1,), dtype=torch.int32, device=engine.device),
                        top_p=torch.ones((1,), dtype=torch.float32, device=engine.device),
                        min_p=torch.zeros((1,), dtype=torch.float32, device=engine.device),
                        rng_seed=torch.zeros((1,), dtype=torch.int64, device=engine.device),
                        rng_counter=torch.zeros((1,), dtype=torch.int64, device=engine.device),
                        positions=torch.zeros((1,), dtype=torch.int32, device=engine.device),
                        tokens_out=out_tok,
                    )
    finally:
        ws._precapture_readonly_kv = prev_readonly_kv
        _reset_dummy_slots(ws, 1)
        mtp_exec = getattr(engine, "mtp_executor", None)
        if mtp_exec is not None and hasattr(mtp_exec, "clear_slot"):
            mtp_exec.clear_slot(0)
        if hasattr(engine, "_slot_clean") and len(engine._slot_clean) > 0:
            engine._slot_clean[0] = True
        if hasattr(engine, "_slot_gpu_last_sampled") and len(engine._slot_gpu_last_sampled) > 0:
            engine._slot_gpu_last_sampled[0] = False
        if hasattr(engine, "_slot_gpu_draft_valid") and len(engine._slot_gpu_draft_valid) > 0:
            engine._slot_gpu_draft_valid[0] = False
        torch.cuda.synchronize(engine.device)
        torch.cuda.empty_cache()

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()

    warmed_set = set(prev_warmed)
    warmed_set.update(todo)
    engine._prefill_warmed_chunks = warmed_set
    engine._prefill_warmed = True
    if getattr(engine, "rank", 0) == 0:
        logger.info(
            "[rank0] warmed Prefill kernels for chunks=%s in %.2fs",
            todo,
            time.perf_counter() - t0,
        )
    return todo


@torch.inference_mode()
def precapture_engine_cuda_graphs(
    engine: Any,
    buckets: list[StepBucket],
    *,
    ctx_regimes: tuple[int, ...] = (0, 1, 2),
    temperatures: tuple[float, ...] | None = None,
    include_engram: bool | None = None,
    spec_widths: tuple[int, ...] | None = None,
    unified: bool | None = None,
) -> int:
    """Pre-capture registered CUDA Graph buckets in descending order during ``prepare()``.

    Returns the number of newly captured graphs. Leaves all workspace slots,
    persistent page tables, SWA rings, C2 checkpoints, and dummy KV page 0
    entries spotless upon completion.
    """
    if not precapture_enabled():
        return 0
    if (
        not engine.enable_cuda_graph
        or engine.dry_run
        or engine.device.type != "cuda"
        or engine.model is None
        or engine.workspace is None
        or engine.cfg is None
    ):
        return 0

    warmup_tp_allreduce_backend(engine)

    ws = engine.workspace
    cfg = engine.cfg
    # Verify physical page 0 exists in attached pools when KV sources exist.
    if cfg.kv_source_layer_ids:
        if not ws.mla_latent_caches or not ws.index_k_caches:
            return 0
        min_pages = min(
            min(c.shape[0] for c in ws.mla_latent_caches.values()),
            min(c.shape[0] for c in ws.index_k_caches.values()),
        )
        if min_pages <= 0:
            return 0

    t0 = time.perf_counter()
    before_count = len(engine.cuda_graph_runner._graphs)
    max_touched = 0

    rows_by_mode: dict[ExecMode, list[int]] = {}
    for b in buckets:
        mode = ExecMode(b.mode)
        if mode not in (ExecMode.DECODE, ExecMode.SPEC_DRAFT, ExecMode.SPEC_VERIFY):
            continue
        rows_by_mode[mode] = sorted({int(r) for r in b.rows if int(r) > 0}, reverse=True)
        if rows_by_mode[mode]:
            max_touched = max(max_touched, rows_by_mode[mode][0])

    max_touched = min(max_touched, ws.max_seqs)
    if max_touched <= 0:
        return 0

    precapture_temps = _parse_precapture_temperatures(temperatures)
    max_stoch_bucket = _parse_precapture_stochastic_max_bucket()
    max_spec_tokens_cfg = max(1, int(cfg.max_spec_tokens))
    raw_adaptive_env = env_str("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS")
    adaptive_explicit_on = bool(raw_adaptive_env) and raw_adaptive_env.lower() not in (
        "0",
        "false",
        "no",
        "off",
        "none",
    )
    # Honor Master-provided adaptive_spec_widths from engine.plan when present and
    # no explicit env override was supplied so Master and Engine tiers never drift.
    plan_adaptive_raw = plan_adaptive_widths(engine)
    use_adaptive_widths = spec_widths is None and (
        adaptive_explicit_on
        or plan_adaptive_raw is not None
        or not env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS")
    )
    adaptive_tiers = (
        _parse_adaptive_spec_tiers(plan_adaptive_raw, max_spec_tokens=max_spec_tokens_cfg)
        if use_adaptive_widths
        else None
    )
    precapture_widths = _parse_precapture_spec_widths(
        spec_widths, max_spec_tokens=max_spec_tokens_cfg
    )
    verify_widths = tuple(
        sorted(
            {max(2, min(int(w) + 1, ops.DRAFT_BLOCK_SIZE + 1)) for w in precapture_widths},
            reverse=True,
        )
    )
    max_verify_width = verify_widths[0] if verify_widths else ops.DRAFT_BLOCK_SIZE

    engram_precapture = _should_precapture_engram(engine, include_engram)
    use_unified = (
        bool(unified) and has_native_filtered_sampling()
        if unified is not None
        else bool(
            temperatures is None
            and spec_widths is None
            and has_native_filtered_sampling()
            and hasattr(engine, "_decode_filter_aux_bufs")
        )
    )

    max_bt = max(
        1,
        int(getattr(ws, "max_batch_tokens", getattr(engine, "max_batch_tokens", 2048))),
    )
    decode_limits = getattr(engine, "_role_limits", {}).get("consume")
    if decode_limits is not None:
        max_bt = min(max_bt, decode_limits[0])
    verify_rows = [
        r for r in rows_by_mode.get(ExecMode.SPEC_VERIFY, []) if r <= ws.max_seqs and r * 2 <= max_bt
    ]
    verify_prev_map = _bucket_prev_map(verify_rows)
    verify_widths_by_bucket: dict[int, tuple[int, ...]] = {}
    for r in verify_rows:
        if use_adaptive_widths and adaptive_tiers is not None:
            if use_unified:
                # Pruned unified Verify capture: capture each bucket's exact steady-state
                # adaptive width(s) plus the maximum cancellation-reachable width (if larger).
                # Smaller drain/cancellation widths promote cleanly at runtime into the
                # tightest captured verify_width >= max_qlen with 0 runtime captures!
                own_draft_ws = reachable_draft_widths_for_bucket(
                    r,
                    prev_bucket=verify_prev_map[r],
                    max_seqs=ws.max_seqs,
                    max_spec_tokens=max_spec_tokens_cfg,
                    tiers=adaptive_tiers,
                )
                cand_vws = {max(2, min(w + 1, ops.DRAFT_BLOCK_SIZE + 1)) for w in own_draft_ws}
                cancel_vws = reachable_verify_block_sizes_for_bucket(
                    r,
                    prev_bucket=verify_prev_map[r],
                    max_seqs=ws.max_seqs,
                    max_batch_tokens=max_bt,
                    max_spec_tokens=max_spec_tokens_cfg,
                    tiers=adaptive_tiers,
                    include_drain_widths=False,
                    max_host_verify_tokens=int(
                        getattr(cfg, "max_host_verify_tokens", max_spec_tokens_cfg)
                    ),
                )
                if cancel_vws:
                    cand_vws.add(max(cancel_vws))
                # Precapture lower verify widths vw in {3, 4} on B in [32, 128] so both
                # uniform Dyn-K downshifts and confidence-driven ragged Verify hit captured
                # graphs without promoting back to the widest verify block.
                if 32 <= r <= 128 and cand_vws:
                    top_vw = max(cand_vws)
                    for extra_vw in (3, 4):
                        if extra_vw < top_vw and r * extra_vw <= max_bt:
                            cand_vws.add(extra_vw)
                valid_vw = sorted((bs for bs in cand_vws if r * bs <= max_bt), reverse=True)
                dropped_vw = sorted(bs for bs in cand_vws if r * bs > max_bt)
                if dropped_vw:
                    logger.warning(
                        "SPEC_VERIFY bucket=%d dropped reachable verify_widths=%s exceeding "
                        "max_batch_tokens=%d (custom bucket ladder straddles adaptive tier "
                        "boundaries; strict CG mode may miss for smaller B in this bucket)",
                        r,
                        dropped_vw,
                        max_bt,
                    )
                if not valid_vw:
                    valid_vw = [max(2, min(max_verify_width, max_bt // r))]
                verify_widths_by_bucket[r] = tuple(valid_vw)
            else:
                verify_widths_by_bucket[r] = reachable_verify_block_sizes_for_bucket(
                    r,
                    prev_bucket=verify_prev_map[r],
                    max_seqs=ws.max_seqs,
                    max_batch_tokens=max_bt,
                    max_spec_tokens=max_spec_tokens_cfg,
                    tiers=adaptive_tiers,
                    include_drain_widths=False,
                    max_host_verify_tokens=int(
                        getattr(cfg, "max_host_verify_tokens", max_spec_tokens_cfg)
                    ),
                )
        else:
            cand_set = set(verify_widths)
            # Fixed K=4 schedules can expand on small batches just like adaptive tiers.
            if (
                spec_widths is None
                and max_spec_tokens_cfg >= 5
                and 4 in precapture_widths
                and r * 6 <= max_bt
                and verify_prev_map[r] < _fast_k5_max_batch()
            ):
                cand_set.add(6)
            host_max_k = int(getattr(cfg, "max_host_verify_tokens", max_spec_tokens_cfg))
            if host_max_k > max_spec_tokens_cfg and r <= 8:
                host_vw = min(host_max_k + 1, ops.MAX_VERIFY_WIDTH)
                if r * host_vw <= max_bt:
                    cand_set.add(host_vw)
            if use_unified and cand_set and spec_widths is None:
                cand_set = {max(cand_set)}
            valid_vw = sorted((bs for bs in cand_set if r * bs <= max_bt), reverse=True)
            if not valid_vw:
                valid_vw = [max(2, min(max_verify_width, max_bt // r))]
            verify_widths_by_bucket[r] = tuple(valid_vw)

    regime0_max_bucket = _parse_precapture_regime0_max_bucket()

    draft_rows = [r for r in rows_by_mode.get(ExecMode.SPEC_DRAFT, []) if r <= ws.max_seqs]
    draft_prev_map = _bucket_prev_map(draft_rows)
    draft_widths_by_bucket: dict[int, tuple[int, ...]] = {}
    for r in draft_rows:
        if use_adaptive_widths and adaptive_tiers is not None:
            # Draft and Verify share a ladder. Reserve one anchor per request
            # so every default draft width fits a subsequent full Verify.
            draft_widths_by_bucket[r] = reachable_draft_widths_for_bucket(
                r,
                prev_bucket=draft_prev_map[r],
                max_seqs=ws.max_seqs,
                max_spec_tokens=min(max_spec_tokens_cfg, max_bt // r - 1),
                tiers=adaptive_tiers,
            )
        else:
            widths = precapture_widths
            if (
                spec_widths is None
                and max_spec_tokens_cfg >= 5
                and 4 in widths
                and r * 6 <= max_bt
                and draft_prev_map[r] < _fast_k5_max_batch()
            ):
                widths = tuple(sorted({*widths, 5}, reverse=True))
            draft_widths_by_bucket[r] = widths

    # Ensure all Sparse MLA plan templates and workspaces covering every precapture
    # bucket and context regime are warmed before stream capture begins.
    mla_backend = getattr(engine.model, "mla_backend", None)
    if mla_backend is not None and hasattr(mla_backend, "prepare"):
        peak_verify_rows = max(
            (r * bs for r, bss in verify_widths_by_bucket.items() for bs in bss),
            default=0,
        )
        req_rows = max(
            peak_verify_rows,
            max(rows_by_mode.get(ExecMode.DECODE, [0])),
            int(getattr(engine, "max_batch_tokens", 1)),
            1,
        )
        req_vis = max(
            1024,
            ops.SLIDING_WINDOW + ops.DRAFT_BLOCK_SIZE,
            2 * max(1, int(cfg.index_topk)) + 1 + ops.DRAFT_BLOCK_SIZE,
        )
        prepared_rows = int(getattr(mla_backend, "_prepared_max_rows", 0))
        prepared_vis = int(getattr(mla_backend, "_prepared_max_visible", 0))
        prepared_dev = getattr(mla_backend, "_prepared_device", None)
        if prepared_rows < req_rows or prepared_vis < req_vis or prepared_dev != engine.device:
            mla_backend.prepare(
                max_rows=req_rows,
                max_visible=req_vis,
                device=engine.device,
                num_layers=max(40, int(cfg.num_hidden_layers)),
            )
    # Proactively initialize the TP-sharded Indexer NVLink channel outside stream capture so
    # fast precapture (eff_warmup=0) never freezes tp_handle=0 into captured graphs.
    if int(getattr(engine, "tp_size", 1)) > 1:
        try:
            from .attention import _ensure_indexer_tp_handle

            _ensure_indexer_tp_handle(ws, engine.device)
        except Exception:
            pass
    if use_unified and hasattr(engine, "_unified_engram_graphs"):
        engine._unified_engram_graphs = bool(engram_precapture)

    # Pre-warm Engram fused weights & async static-buffer H2D/dequant path before graph capture.
    if engram_precapture:
        engram_ctrl = getattr(engine.model, "engram", None)
        raw_layers_e = getattr(engram_ctrl, "layers", ())
        iter_layers_e = (
            raw_layers_e.values() if isinstance(raw_layers_e, dict) else raw_layers_e
        )
        for lyr in iter_layers_e:
            if hasattr(lyr, "prepare_fused_weight"):
                lyr.prepare_fused_weight()
        if engram_ctrl is not None and hasattr(engram_ctrl, "copy_into_static_buffers"):
            try:
                from .kernel_types import StepEngramRef

                n_layers_e = max(1, len(cfg.engram_layer_ids))
                n_cols_e = max(1, int(getattr(engram_ctrl, "n_hash_cols", 1)))
                h_dim_e = max(32, int(getattr(engram_ctrl, "head_dim", 256)))
                bph_e = h_dim_e + h_dim_e // 32
                warm_toks = min(max(1, ops.DRAFT_BLOCK_SIZE), max_touched * ops.DRAFT_BLOCK_SIZE)
                rows_bytes_e = n_layers_e * warm_toks * n_cols_e * bph_e
                mask_off_e = (rows_bytes_e + 63) & ~63
                warm_buf = torch.zeros(
                    (mask_off_e + warm_toks + 64,),
                    dtype=torch.uint8,
                    pin_memory=(engine.device.type == "cuda"),
                )

                class _WarmEngramStaging:
                    __slots__ = ("_t",)

                    def __init__(self, t: torch.Tensor) -> None:
                        self._t = t

                    def uint8_tensor(self) -> torch.Tensor:
                        return self._t

                warm_ref = StepEngramRef(
                    format=0,
                    buf_id=0,
                    num_layers=n_layers_e,
                    n_hash_cols=n_cols_e,
                    head_dim=h_dim_e,
                    num_tokens=warm_toks,
                    rows_offset=0,
                    rows_byte_len=rows_bytes_e,
                    mask_offset=mask_off_e,
                    mask_byte_len=warm_toks,
                )
                warm_rows = torch.zeros(
                    (n_layers_e, warm_toks, n_cols_e * h_dim_e),
                    dtype=torch.bfloat16,
                    device=engine.device,
                )
                warm_mask = torch.zeros((warm_toks,), dtype=torch.bool, device=engine.device)
                engram_ctrl.copy_into_static_buffers(
                    warm_ref,
                    _WarmEngramStaging(warm_buf),
                    warm_rows,
                    warm_mask,
                    num_reqs=warm_toks,
                )
                if getattr(engram_ctrl, "_h2d_done", None) is not None:
                    torch.cuda.current_stream(engine.device).wait_event(engram_ctrl._h2d_done)
                torch.cuda.synchronize(engine.device)
                engram_ctrl._static_h2d_pending = False
                engram_ctrl._h2d_waited = True
            except Exception as exc:
                logger.debug("Engram static H2D warmup skipped: %s", exc)

    engram_variants = (
        (True,) if (use_unified and engram_precapture)
        else ((False, True) if engram_precapture else (False,))
    )
    # Keep the intended coverage separate from the graphs that actually succeed.
    engine._capture_requirements = {}
    for mode, widths in (
        (ExecMode.DECODE, {r: (1,) for r in rows_by_mode.get(ExecMode.DECODE, ())}),
        (ExecMode.SPEC_DRAFT, draft_widths_by_bucket),
        (ExecMode.SPEC_VERIFY, verify_widths_by_bucket),
    ):
        for r, sizes in widths.items():
            regimes = (None,) if mode == ExecMode.SPEC_DRAFT else (
                _effective_ctx_regimes_for_bucket(ctx_regimes, r, regime0_max_bucket)
            )
            temperatures_for_row = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
            engine._capture_requirements[mode, r] = {
                (width, regime, temp > 0.0, engram)
                for width in sizes
                for regime in regimes
                for temp in temperatures_for_row
                for engram in (engram_variants if mode == ExecMode.DECODE else (None,))
            }

    # Pre-allocate & zero q_logits_slab so stochastic SPEC_VERIFY precaptures with
    # `has_q_logits=True` (matching live MTP -> Verify direct slab gather!).
    q_logits_slab: torch.Tensor | None = None
    if (
        use_unified
        and getattr(engine, "mtp_executor", None) is not None
        and getattr(engine.model, "draft", None) is not None
    ):
        w2 = engine.model.draft.markov_w2_weight_shard(engine.rank, engine.tp_size)
        q_logits_slab = engine.mtp_executor._ensure_q_logits_slab(int(w2.shape[0]))
        q_logits_slab.zero_()

    # The count sizes the graph only. Live batches supply their own token IDs.
    count = precapture_banned_count()
    cap = banned_capacity(count) if (count > 0 and has_native_filtered_sampling()) else 0
    states = None
    if cap:
        ids = tuple(range(1, count + 1))
        states = [
            SlotState(
                slot=i, sampling=SamplingParams(), max_new_tokens=32, banned_tokens=ids
            )
            for i in range(max_touched)
        ]
    engram_verify_states = (
        [
            SlotState(slot=i, sampling=SamplingParams(), max_new_tokens=32)
            for i in range(max_touched)
        ]
        if (engram_precapture and states is None)
        else None
    )
    unified_verify_stoch_states = (
        [
            SlotState(
                slot=i,
                sampling=SamplingParams(temperature=0.6),
                max_new_tokens=32,
                banned_tokens=_UNIFIED_BANNED_IDS,
                min_p=_UNIFIED_FILTER_MIN_P,
            )
            for i in range(max_touched)
        ]
        if use_unified
        else None
    )
    unified_draft_states = (
        [
            SlotState(
                slot=i,
                sampling=SamplingParams(temperature=0.0),
                max_new_tokens=32,
                banned_tokens=_UNIFIED_BANNED_IDS,
            )
            for i in range(max_touched)
        ]
        if use_unified
        else None
    )

    def _batch_reset_valid_start(slots: list[int], pos: int) -> None:
        if hasattr(ws, "reset_slots_batch"):
            ws.reset_slots_batch(slots, valid_start=pos, reset_page_tables=False)
        else:
            for s in slots:
                ws.reset_slot(s, valid_start=pos)

    # Release transient weight-loading allocator cache before creating CUDA Graph private pools.
    torch.cuda.empty_cache()

    all_slots = list(range(max_touched))
    seeded_pages_len = -1
    cached_page_tables: dict[tuple[int, int], list[int]] | None = None

    def _ensure_seeded_pages(dummy_pages: list[int]) -> dict[tuple[int, int], list[int]] | None:
        nonlocal seeded_pages_len, cached_page_tables
        need = len(dummy_pages)
        if need > seeded_pages_len or not hasattr(ws, "set_slot_pages"):
            cached_page_tables = _seed_dummy_slot_pages(ws, all_slots, dummy_pages)
            seeded_pages_len = need
        return cached_page_tables

    prev_readonly_kv = getattr(ws, "_precapture_readonly_kv", False)
    ws._precapture_readonly_kv = True
    scope_ctx = (
        engine.cuda_graph_runner.precapture_scope()
        if hasattr(engine.cuda_graph_runner, "precapture_scope")
        else contextlib.nullcontext()
    )
    try:
        with scope_ctx:
            # Capture order: largest effective token count (r * block_size) first across
            # Verify -> Decode -> Draft so PyTorch's shared graph pool sizes peak activation
            # blocks once on the very first capture (zero pool fragmentation).
            if verify_rows and engine.verify_executor is not None:
                _prev_precap_rec272 = bool(
                    getattr(engine.verify_executor, "_precapture_async_record272", False)
                )
                engram_ctrl_p = getattr(engine.model, "engram", None)
                engine.verify_executor._precapture_async_record272 = bool(
                    hasattr(engine, "_should_advertise_engram_async_worker")
                    and engine._should_advertise_engram_async_worker()
                    and (
                        engram_ctrl_p is None
                        or getattr(engram_ctrl_p, "has_record272_lookup", True)
                    )
                )
                verify_pairs = sorted(
                    (
                        (r, block_size)
                        for r in verify_rows
                        for block_size in verify_widths_by_bucket.get(r, ())
                    ),
                    key=lambda rb: (rb[0] * rb[1], rb[0], rb[1]),
                    reverse=True,
                )
                if use_unified:
                    for r, block_size in verify_pairs:
                        member_slots = list(range(r))
                        row_temps = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
                        want_greedy = any(float(t) <= 0.0 for t in row_temps)
                        want_stoch = any(float(t) > 0.0 for t in row_temps)
                        member_tokens = [[0] * block_size for _ in range(r)]
                        row_regimes = _effective_ctx_regimes_for_bucket(
                            ctx_regimes, r, regime0_max_bucket
                        )
                        for regime in row_regimes:
                            pos, dummy_pages = _dummy_pos_and_pages(
                                cfg, regime, num_tokens_per_req=block_size
                            )
                            page_tables_arg = _ensure_seeded_pages(dummy_pages)
                            if want_greedy:
                                _batch_reset_valid_start(member_slots, pos)
                                engine.verify_executor.execute(
                                    member_slots=member_slots,
                                    member_positions=[pos] * r,
                                    member_tokens=member_tokens,
                                    slot_states=(
                                        engram_verify_states[:r]
                                        if engram_verify_states is not None
                                        else None
                                    ),
                                    temperatures=[0.0] * r,
                                    draft_temperatures=[0.0] * r,
                                    page_tables=page_tables_arg,  # type: ignore[arg-type]
                                    vllm_config=engine._vllm_config,
                                )
                            if want_stoch and unified_verify_stoch_states is not None:
                                is_wide_host = block_size > ops.DRAFT_BLOCK_SIZE + 1
                                _batch_reset_valid_start(member_slots, pos)
                                engine.verify_executor.execute(
                                    member_slots=member_slots,
                                    member_positions=[pos] * r,
                                    member_tokens=member_tokens,
                                    slot_states=unified_verify_stoch_states[:r],
                                    temperatures=[0.6] * r,
                                    draft_temperatures=[0.0] * r if is_wide_host else [0.6] * r,
                                    q_logits_slab=None if is_wide_host else q_logits_slab,
                                    page_tables=page_tables_arg,  # type: ignore[arg-type]
                                    vllm_config=engine._vllm_config,
                                )
                            # Share one trunk per context and bucket across all
                            # penalty combinations and requested score widths.
                            # Narrow Verify waves promote to the widest captured
                            # block, and shorter contexts promote upward to the
                            # longest captured regime so long-context traffic
                            # (regime=2) stays in CUDA Graphs with bounded VRAM.
                            if (
                                (r <= 64 or (r <= 128 and regime == max(row_regimes)))
                                and block_size == max(verify_widths_by_bucket[r])
                                and unified_verify_stoch_states is not None
                                and getattr(engine.verify_executor, "_native_filt_avail", False)
                            ):
                                is_wide_host = block_size > ops.DRAFT_BLOCK_SIZE + 1
                                _batch_reset_valid_start(member_slots, pos)
                                engine.verify_executor.execute(
                                    member_slots=member_slots,
                                    member_positions=[pos] * r,
                                    member_tokens=member_tokens,
                                    slot_states=unified_verify_stoch_states[:r],
                                    want_logprobs_by_req=[True] * r,
                                    temperatures=[0.6] * r,
                                    draft_temperatures=[0.0] * r if is_wide_host else [0.6] * r,
                                    q_logits_slab=None if is_wide_host else q_logits_slab,
                                    page_tables=page_tables_arg,
                                    vllm_config=engine._vllm_config,
                                )
                else:
                    verify_state_variants: list[list[SlotState] | None] = (
                        [states]
                        if states is not None
                        else ([None, engram_verify_states] if engram_verify_states is not None else [None])
                    )
                    for r, block_size in verify_pairs:
                        member_slots = list(range(r))
                        row_temps = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
                        member_tokens = [[0] * block_size for _ in range(r)]
                        row_regimes = _effective_ctx_regimes_for_bucket(
                            ctx_regimes, r, regime0_max_bucket
                        )
                        for regime in row_regimes:
                            pos, dummy_pages = _dummy_pos_and_pages(
                                cfg, regime, num_tokens_per_req=block_size
                            )
                            page_tables_arg = _ensure_seeded_pages(dummy_pages)
                            for st_list in verify_state_variants:
                                for temp in row_temps:
                                    _batch_reset_valid_start(member_slots, pos)
                                    engine.verify_executor.execute(
                                        member_slots=member_slots,
                                        member_positions=[pos] * r,
                                        member_tokens=member_tokens,
                                        slot_states=st_list[:r] if st_list is not None else None,
                                        temperatures=[temp] * r,
                                        page_tables=page_tables_arg,  # type: ignore[arg-type]
                                        vllm_config=engine._vllm_config,
                                    )
                engine.verify_executor._precapture_async_record272 = _prev_precap_rec272

            decode_rows = rows_by_mode.get(ExecMode.DECODE, [])
            if decode_rows:
                import inspect

                trunk_supports_norm_flag = (
                    "apply_final_norm"
                    in inspect.signature(engine.model.forward_trunk).parameters
                )
            for r in decode_rows:
                if r > ws.max_seqs:
                    continue
                member_slots = list(range(r))
                row_temps = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
                row_regimes = _effective_ctx_regimes_for_bucket(
                    ctx_regimes, r, regime0_max_bucket
                )
                for regime in row_regimes:
                    pos, dummy_pages = _dummy_pos_and_pages(cfg, regime, num_tokens_per_req=1)
                    dec_pt = _ensure_seeded_pages(dummy_pages)
                    for engram_flag in engram_variants:
                        if use_unified:
                            want_greedy = any(float(t) <= 0.0 for t in row_temps)
                            want_stoch = any(float(t) > 0.0 for t in row_temps)
                            if want_greedy:
                                _batch_reset_valid_start(member_slots, pos)
                                _precapture_decode_bucket(
                                    engine,
                                    r,
                                    regime,
                                    enable_engram=engram_flag,
                                    temperature=0.0,
                                    any_filtered=False,
                                    banned_cap=0,
                                    page_tables_arg=dec_pt,
                                    pages_preseeded=True,
                                    trunk_supports_norm_flag=trunk_supports_norm_flag,
                                )
                            if want_stoch:
                                _batch_reset_valid_start(member_slots, pos)
                                _precapture_decode_bucket(
                                    engine,
                                    r,
                                    regime,
                                    enable_engram=engram_flag,
                                    temperature=0.6,
                                    any_filtered=True,
                                    banned_cap=_UNIFIED_BANNED_CAP,
                                    page_tables_arg=dec_pt,
                                    pages_preseeded=True,
                                    trunk_supports_norm_flag=trunk_supports_norm_flag,
                                )
                        else:
                            for temp in row_temps:
                                _batch_reset_valid_start(member_slots, pos)
                                _precapture_decode_bucket(
                                    engine,
                                    r,
                                    regime,
                                    enable_engram=engram_flag,
                                    temperature=temp,
                                    banned_cap=cap,
                                    page_tables_arg=dec_pt,
                                    pages_preseeded=True,
                                    trunk_supports_norm_flag=trunk_supports_norm_flag,
                                )

            if draft_rows and engine.mtp_executor is not None:
                for r in draft_rows:
                    member_slots = list(range(r))
                    row_temps = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
                    draft_widths = draft_widths_by_bucket.get(r, precapture_widths)
                    if use_unified:
                        draft_st = unified_draft_states[:r] if unified_draft_states is not None else None
                    else:
                        draft_st = states[:r] if states else None
                    for spec_w in draft_widths:
                        for temp in row_temps:
                            _batch_reset_valid_start(member_slots, 1)
                            engine.mtp_executor.execute(
                                member_slots=member_slots,
                                member_positions=[1] * r,
                                anchor_tokens=[0] * r,
                                spec_widths=[spec_w] * r,
                                slot_states=draft_st,
                                temperatures=[temp] * r,
                                draft_temperatures=[temp] * r,
                                vllm_config=engine._vllm_config,
                            )

            if (
                use_unified
                and fused_spec_fast_enabled()
                and verify_rows
                and draft_rows
                and engine.mtp_executor is not None
                and engine.verify_executor is not None
                and hasattr(engine, "precapture_fused_spec_bucket")
            ):
                verify_rows_set = set(verify_rows)
                fused_buckets = [
                    r
                    for r in (8, 4, 2, 1)
                    if r <= FUSED_SPEC_FAST_MAX_BATCH
                    and r <= ws.max_seqs
                    and r in verify_rows_set
                ]
                for r in fused_buckets:
                    member_slots = list(range(r))
                    row_temps = _temps_for_bucket(precapture_temps, r, max_stoch_bucket)
                    want_greedy = any(float(t) <= 0.0 for t in row_temps)
                    want_stoch = any(float(t) > 0.0 for t in row_temps)
                    row_regimes = _effective_ctx_regimes_for_bucket(
                        ctx_regimes, r, regime0_max_bucket
                    )
                    fused_ks = sorted(
                        {
                            w
                            for w in draft_widths_by_bucket.get(r, precapture_widths)
                            if 1 <= w <= ops.DRAFT_BLOCK_SIZE and r * (w + 1) <= max_bt
                        },
                        reverse=True,
                    )
                    for spec_w in fused_ks:
                        for regime in row_regimes:
                            pos, dummy_pages = _dummy_pos_and_pages(
                                cfg, regime, num_tokens_per_req=spec_w + 1
                            )
                            page_tables_arg = _ensure_seeded_pages(dummy_pages)
                            if want_greedy:
                                _batch_reset_valid_start(member_slots, pos)
                                engine.precapture_fused_spec_bucket(
                                    bucket_rows=r,
                                    spec_width=spec_w,
                                    ctx_regime=regime,
                                    pos=pos,
                                    any_stochastic=False,
                                    slot_states=(
                                        engram_verify_states[:r]
                                        if engram_verify_states is not None
                                        else None
                                    ),
                                    page_tables=page_tables_arg,  # type: ignore[arg-type]
                                )
                            if want_stoch and unified_verify_stoch_states is not None:
                                _batch_reset_valid_start(member_slots, pos)
                                engine.precapture_fused_spec_bucket(
                                    bucket_rows=r,
                                    spec_width=spec_w,
                                    ctx_regime=regime,
                                    pos=pos,
                                    any_stochastic=True,
                                    slot_states=unified_verify_stoch_states[:r],
                                    page_tables=page_tables_arg,  # type: ignore[arg-type]
                                )
    finally:
        ws._precapture_readonly_kv = prev_readonly_kv
        for bufs in engine.cuda_graph_runner._static_buffers.values():
            if getattr(bufs, "req_cached_tokens", None) is not None:
                bufs.req_cached_tokens.zero_()
                bufs._req_cached_nonzero = False
            if getattr(bufs, "engram_mask", None) is not None:
                bufs.engram_mask.zero_()
                bufs._engram_mask_dirty = False
        _reset_dummy_slots(ws, max_touched)
        mtp_exec = getattr(engine, "mtp_executor", None)
        if mtp_exec is not None and hasattr(mtp_exec, "clear_slot"):
            for s in range(max_touched):
                mtp_exec.clear_slot(s)
            for q_slab in (
                getattr(mtp_exec, "_q_logits_slab", None),
                getattr(ws, "_draft_q_logits_slab", None),
            ):
                if q_slab is not None and q_slab.shape[0] > 0:
                    q_slab[:max_touched].zero_()
        # Clear any filter-aux caches populated with precapture sentinel values.
        ver_exec = getattr(engine, "verify_executor", None)
        if ver_exec is not None:
            for aux_b in getattr(ver_exec, "_filter_aux_bufs", {}).values():
                aux_b._filter_key = None
        for aux_b in getattr(engine, "_decode_filter_aux_bufs", {}).values():
            aux_b._filter_key = None
        if hasattr(engine, "_slot_clean"):
            for s in range(max_touched):
                engine._slot_clean[s] = True
        if hasattr(engine, "_slot_gpu_last_sampled"):
            for s in range(max_touched):
                engine._slot_gpu_last_sampled[s] = False
        if hasattr(engine, "_slot_gpu_draft_valid"):
            for s in range(max_touched):
                engine._slot_gpu_draft_valid[s] = False
        if hasattr(engine.cuda_graph_runner, "reset_runtime_counters"):
            engine.cuda_graph_runner.reset_runtime_counters()
        torch.cuda.synchronize(engine.device)

    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.barrier()

    captured = len(engine.cuda_graph_runner._graphs) - before_count
    elapsed = time.perf_counter() - t0
    if engine.rank == 0:
        logger.info(
            "[rank0] precaptured %d CUDA Graphs across %d buckets (unified=%s) in %.2fs",
            captured,
            sum(len(v) for v in rows_by_mode.values()),
            use_unified,
            elapsed,
        )
        if env_str("KEEL_DEEPSEEK_V41_STARTUP_PROFILE", "0") not in ("", "0", "false"):
            runner = engine.cuda_graph_runner
            logger.info(
                f"[startup-profile rank0] precapture: total={elapsed:.2f}s captured={captured} "
                f"failed={len(runner._failed_keys)} warmups={getattr(runner, 'precapture_warmup_runs', 0)} "
                f"warmup_s={getattr(runner, 'precapture_warmup_s', 0.0):.2f}s "
                f"capture_s={getattr(runner, 'precapture_capture_s', 0.0):.2f}s",
            )
    return captured
