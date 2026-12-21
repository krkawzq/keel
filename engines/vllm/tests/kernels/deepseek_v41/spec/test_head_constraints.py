# SPDX-License-Identifier: Apache-2.0
"""Dedicated GPU correctness tests for DEEPSEEK_V41 LM Head and filtered sampler constraints.

Guards against:
1. Underestimated ``dropped_max_raw_ord`` in ``try_fast_filtered_support`` when tokens
   below ``cur_tau`` are skipped during streaming scans (silently dropping valid
   ``min_p`` or ``top_p`` candidates instead of falling back to exact search).
2. Mixed-rank empty local grammar support on TP4 (only one shard has allowed tokens;
   other shards have zero allowed bits) across greedy argmax head, filtered greedy,
   and filtered stochastic Verify / Decode.
3. Global empty grammar failure on TP4 respecting ``dynamic_banned_tokens`` across
   both fused LM Head argmax (small-T and WGMMA) and filtered Verify/Decode.
4. TP4 forced-token consensus (agreeing forced/unforced mix, rank-local disagreement
   without HX stall/deadlock, and sharded ``banned_bitmask`` banning a forced token on
   its owning shard without causing non-owner ranks to emit ``-inf``).
5. Hopper PDL coherence from ``stage_grammar_bitmask_to_device`` into
   ``lm_head_local_argmax`` / ``rmsnorm_lm_head_local_argmax`` inside a CUDA Graph.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.keel.models.deepseek_v41 import ops

pytestmark = pytest.mark.gpu

VOCAB = 129280
HIDDEN = 5120
TP4 = 4
W_TP4 = VOCAB // TP4  # 32320
WORDS_TP4 = (W_TP4 + 31) // 32  # 1010

HAS_CUDA = torch.cuda.is_available()
HAS_NATIVE = (
    HAS_CUDA
    and ops.has_native_lm_head_local_argmax()
    and ops.has_native_op("verify_accept_filtered_step")
)


def _wait_gpu_ready(device: torch.device) -> None:
    _ = torch.empty((1,), device=device)
    torch.cuda.synchronize(device)


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
def test_fast_filtered_support_exact_dropped_max_minp_and_topp() -> None:
    """Verify try_fast_filtered_support never silently drops valid min_p or top_p
    tokens when streaming chunks skip candidates below cur_tau."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    words = WORDS_TP4

    # Case 1: Exactly M=128 finite tokens in Pass 1a (first 512 cols of CTA 0's slice)
    # with score 0.0, and 200 finite tokens later in CTA 0's slice with score -0.05.
    # For T=1.0, exp(-0.05) ~= 0.951 >> min_p=0.5, so ALL 328 tokens must remain in
    # the support and receive Gumbel noise.
    logits = torch.full((2, W), float("-inf"), dtype=torch.float32, device=device)
    # Row 0: exact M=128 in seed_v.x/y (cols 0,1,4,5,...,508,509 -> first 128 cols of
    # seed_v.x/y), plus 200 high-value tokens at cols 1200..1399 (in Pass 1b).
    seed_xy_cols = []
    for t in range(256):
        if len(seed_xy_cols) < 128:
            seed_xy_cols.append(4 * t)
    logits[0, seed_xy_cols] = 0.0
    logits[0, 1200:1400] = -0.05

    # Row 1: 129 tokens in seed_v.x/y (128 at 0.0, 1 dropped at -20.0 -> nonzero
    # dropped_max_raw_ord = -20.0), plus 200 tokens at cols 1200..1399 with -0.05
    # (below cur_tau = ord(0.0) - 1, so skipped in Pass 1b!).
    logits[1, seed_xy_cols] = 0.0
    logits[1, 4 * 128] = -20.0
    logits[1, 1200:1400] = -0.05

    # Full-allow grammar bitmask so all finite logits are eligible.
    gm = torch.full((2, words), -1, dtype=torch.int32, device=device)
    ga = torch.ones((2,), dtype=torch.uint8, device=device)

    # Test min_p=0.5 across multiple seeds; must match exact CPU reference bit-for-bit!
    for seed_val in (11, 23, 37, 51, 79, 103):
        seeds = torch.full((2,), seed_val, dtype=torch.int64, device=device)
        ctrs = torch.zeros((2,), dtype=torch.int64, device=device)
        temps = torch.ones((2,), dtype=torch.float32, device=device)
        min_p = torch.full((2,), 0.5, dtype=torch.float32, device=device)
        out_gpu = torch.empty((2,), dtype=torch.int32, device=device)

        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits,
            temperatures=temps,
            min_p=min_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out_gpu,
            grammar_bitmask=gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga,
        )

        out_cpu = torch.empty((2,), dtype=torch.int32)
        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits.cpu(),
            temperatures=temps.cpu(),
            min_p=min_p.cpu(),
            rng_seed=seeds.cpu(),
            rng_counter=ctrs.cpu(),
            tokens_out=out_cpu,
            grammar_bitmask=gm.cpu(),
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga.cpu(),
        )
        assert out_gpu.cpu().tolist() == out_cpu.tolist(), (
            f"min_p mismatch at seed={seed_val}: gpu={out_gpu.cpu().tolist()} "
            f"vs cpu={out_cpu.tolist()}"
        )

    # Case 2: top_p=0.95 with flat logits (328 tokens -> top 128 hold only ~39% mass!).
    # Must fall back to exact search and match CPU reference across seeds.
    for seed_val in (7, 19, 43, 61, 89, 127):
        seeds = torch.full((2,), seed_val, dtype=torch.int64, device=device)
        ctrs = torch.zeros((2,), dtype=torch.int64, device=device)
        temps = torch.ones((2,), dtype=torch.float32, device=device)
        top_p = torch.full((2,), 0.95, dtype=torch.float32, device=device)
        out_gpu = torch.empty((2,), dtype=torch.int32, device=device)

        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits,
            temperatures=temps,
            top_p=top_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out_gpu,
            grammar_bitmask=gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga,
        )

        out_cpu = torch.empty((2,), dtype=torch.int32)
        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits.cpu(),
            temperatures=temps.cpu(),
            top_p=top_p.cpu(),
            rng_seed=seeds.cpu(),
            rng_counter=ctrs.cpu(),
            tokens_out=out_cpu,
            grammar_bitmask=gm.cpu(),
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga.cpu(),
        )
        assert out_gpu.cpu().tolist() == out_cpu.tolist(), (
            f"top_p mismatch at seed={seed_val}: gpu={out_gpu.cpu().tolist()} "
            f"vs cpu={out_cpu.tolist()}"
        )


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
def test_pdl_coherence_stage_to_lm_head_argmax() -> None:
    """Verify stage_grammar_bitmask_to_device -> (rmsnorm_)lm_head_local_argmax reads
    fresh bitmasks and forced tokens across PDL boundaries inside a CUDA Graph."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    T = 5
    W = 4096
    words = (W + 31) // 32
    gen = torch.Generator(device=device).manual_seed(77)
    x = torch.randn((T, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
    norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    w_head = (
        torch.randn((W, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.05
    )

    ref_logits = ops.rmsnorm_lm_head(x, norm_w, 1e-6, w_head).float()

    src_gm = torch.zeros((T, words), dtype=torch.int32).pin_memory()
    src_ga = torch.ones((T,), dtype=torch.uint8).pin_memory()
    src_ft = torch.full((T,), -1, dtype=torch.int32).pin_memory()
    ready_seq = torch.tensor([1], dtype=torch.int64).pin_memory()
    exp_seq = torch.tensor([1], dtype=torch.int64, device=device)
    any_act = torch.tensor([1], dtype=torch.int32, device=device)
    row_cnt = torch.tensor([T], dtype=torch.int32, device=device)

    dst_gm = torch.zeros((T, words), dtype=torch.int32, device=device)
    dst_ga = torch.zeros((T,), dtype=torch.uint8, device=device)
    dst_ft = torch.full((T,), -1, dtype=torch.int32, device=device)
    vals_out = torch.empty((T,), dtype=torch.float32, device=device)
    ids_out = torch.empty((T,), dtype=torch.int32, device=device)

    def _step() -> None:
        ops.stage_grammar_bitmask_to_device(
            -1,
            1,
            src_gm,
            src_ga,
            src_ft,
            dst_gm,
            dst_ga,
            dst_ft,
            row_count=row_cnt,
            bitmask_ready_seq=ready_seq,
            bitmask_expected_seq_dev=exp_seq,
            any_grammar_active_dev=any_act,
        )
        ops.rmsnorm_lm_head_local_argmax(
            x,
            norm_w,
            1e-6,
            w_head,
            vocab_begin=0,
            out_vals=vals_out,
            out_ids=ids_out,
            grammar_bitmask=dst_gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=dst_ga,
            forced_tokens=dst_ft,
        )

    # Warmup & capture
    src_gm[:, 0] = 0x0000000F
    _step()
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    torch.cuda.synchronize(device)

    # Replay 40 times alternating disjoint bitmasks & forced tokens!
    for step_idx in range(40):
        src_gm.zero_()
        src_ft.fill_(-1)
        word_idx = (step_idx * 3) % words
        bit_mask = 0x000000F0 if (step_idx & 1) else 0x0000000F
        src_gm[:, word_idx] = bit_mask
        if step_idx % 5 == 0:
            src_ft[2] = (word_idx * 32 + 1) % W
        ready_seq.fill_(step_idx + 2)
        exp_seq.fill_(step_idx + 2)

        g.replay()
        torch.cuda.synchronize(device)

        got_ids = ids_out.cpu().tolist()
        for r in range(T):
            if src_ft[r].item() >= 0:
                assert got_ids[r] == src_ft[r].item(), (
                    f"PDL forced mismatch step={step_idx} row={r}: "
                    f"got={got_ids[r]} exp={src_ft[r].item()}"
                )
            else:
                base = word_idx * 32
                allowed = [base + b for b in range(32) if (bit_mask >> b) & 1]
                row_scores = ref_logits[r, allowed]
                exp_id = allowed[int(row_scores.argmax().item())]
                assert got_ids[r] == exp_id, (
                    f"PDL bitmask mismatch step={step_idx} row={r}: "
                    f"got={got_ids[r]} exp={exp_id}"
                )


def _tp4_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    _wait_gpu_ready(device)
    time.sleep(0.3)

    dist.init_process_group(backend="gloo", rank=rank, world_size=TP4)
    hx = -1
    try:
        assert ops.has_native_lm_head_local_argmax()
        torch.ops.keel_deepseek_v41.lm_head_prepare()
        hx = torch.ops.keel_deepseek_v41.hx_create(rank, TP4, 64, True)
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx).cpu()
        all_blobs = [torch.empty_like(blob) for _ in range(TP4)]
        dist.all_gather(all_blobs, blob)
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, torch.cat(all_blobs, dim=0))
        dist.barrier()
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        dist.barrier()

        v_beg = rank * W_TP4

        # ------------------------------------------------------------------
        # 1. Mixed-rank empty local support (ONLY rank 2 has allowed tokens!)
        # ------------------------------------------------------------------
        B = 2
        T = B * 5  # 10 rows (K=4)
        gen = torch.Generator(device="cpu").manual_seed(2026)
        full_logits_cpu = torch.randn((T, VOCAB), dtype=torch.float32, generator=gen)
        # Put highest global logits on rank 0 (MUST be masked!) and moderate on rank 2
        full_logits_cpu[:, 10] = 25.0
        full_logits_cpu[:, 2 * W_TP4 + 7] = 10.0
        full_logits_cpu[:, 2 * W_TP4 + 8] = 9.2
        full_logits_cpu[:, 2 * W_TP4 + 9] = 8.7

        full_gm_cpu = torch.zeros((T, VOCAB // 32), dtype=torch.int32)
        # Allow ONLY tokens [2*W+5 .. 2*W+20] (16 tokens, all on rank 2!)
        w_start = (2 * W_TP4) // 32
        full_gm_cpu[:, w_start] = 0x001FFFE0

        local_logits = full_logits_cpu[:, v_beg : v_beg + W_TP4].contiguous().to(device)
        local_gm = (
            full_gm_cpu[:, (v_beg // 32) : ((v_beg + W_TP4) // 32)]
            .contiguous()
            .to(device)
        )
        ga = torch.ones((T,), dtype=torch.uint8, device=device)
        ft_neg1 = torch.full((T,), -1, dtype=torch.int32, device=device)
        any_act = torch.ones((1,), dtype=torch.int32, device=device)
        qspans = torch.tensor(
            [[0, 5, 10], [5, 5, 20]], dtype=torch.int32, device=device
        )
        req_cnt = torch.tensor([B], dtype=torch.int32, device=device)
        dyn_bans = torch.full((B, 4), -1, dtype=torch.int32, device=device)
        dyn_bans[0, 0] = 2 * W_TP4 + 7  # dynamically ban rank 2's top token for req 0!

        # Request 0 repeats the post-ban argmax on rank 2,
        # req 1 has [2*W+7, 2*W+7, 2*W+9, 2*W+7] (rejects at j=2 on greedy).
        drafts = torch.tensor(
            [
                [2 * W_TP4 + 8, 2 * W_TP4 + 8, 2 * W_TP4 + 8, 2 * W_TP4 + 8, 0],
                [2 * W_TP4 + 7, 2 * W_TP4 + 7, 2 * W_TP4 + 9, 2 * W_TP4 + 7, 0],
            ],
            dtype=torch.int32,
            device=device,
        )

        for mode_name, kw in [
            (
                "greedy_tk1_forced",
                dict(
                    temperatures=torch.ones(B, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.ones(B, dtype=torch.int32, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "temp_topp_forced",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "temp_tk16_topp_forced",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.full((B,), 16, dtype=torch.int32, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "temp_unfilt_forced",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
        ]:
            acc_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            tok_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            seeds = torch.tensor([101, 202], dtype=torch.int64, device=device)
            ctr_gpu = torch.zeros((B,), dtype=torch.int64, device=device)
            ops.verify_accept_filtered(
                hx_handle=hx,
                tp=TP4,
                target_logits=local_logits,
                query_spans=qspans,
                draft_tokens=drafts,
                device_req_count=req_cnt,
                rng_seed=seeds,
                rng_counter=ctr_gpu,
                accepted_counts_out=acc_gpu,
                next_tokens_out=tok_gpu,
                grammar_bitmask=local_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                dynamic_banned_tokens=dyn_bans,
                any_grammar_active_dev=any_act,
                **kw,
            )

            acc_cpu = torch.empty((B,), dtype=torch.int32)
            tok_cpu = torch.empty((B,), dtype=torch.int32)
            ctr_cpu = torch.zeros((B,), dtype=torch.int64)
            cpu_kw = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
            }
            ops.verify_accept_filtered(
                hx_handle=-1,
                tp=1,
                target_logits=full_logits_cpu,
                query_spans=qspans.cpu(),
                draft_tokens=drafts.cpu(),
                device_req_count=req_cnt.cpu(),
                rng_seed=seeds.cpu(),
                rng_counter=ctr_cpu,
                accepted_counts_out=acc_cpu,
                next_tokens_out=tok_cpu,
                grammar_bitmask=full_gm_cpu,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga.cpu(),
                dynamic_banned_tokens=dyn_bans.cpu(),
                any_grammar_active_dev=any_act.cpu(),
                **cpu_kw,
            )
            torch.cuda.synchronize(device)
            assert acc_gpu.cpu().tolist() == acc_cpu.tolist(), (
                f"{rank=} {mode_name} {acc_gpu=} {acc_cpu=}"
            )
            assert tok_gpu.cpu().tolist() == tok_cpu.tolist(), (
                f"{rank=} {mode_name} {tok_gpu=} {tok_cpu=}"
            )

        # ------------------------------------------------------------------
        # 2. Global empty grammar failure on TP4 + dynamic bans
        # ------------------------------------------------------------------
        empty_gm = torch.zeros((T, WORDS_TP4), dtype=torch.int32, device=device)
        # Rank 3 has the best legal logit. Rank 0 has a higher banned logit.
        fb_logits_cpu = torch.randn((T, VOCAB), dtype=torch.float32, generator=gen)
        fb_logits_cpu[:, 10] = 30.0  # banned!
        fb_logits_cpu[:, 3 * W_TP4 + 123] = 20.0  # best unbanned globally!
        fb_local = fb_logits_cpu[:, v_beg : v_beg + W_TP4].contiguous().to(device)
        fb_bans = torch.full((B, 4), -1, dtype=torch.int32, device=device)
        fb_bans[:, 0] = 10

        for mode_name, kw in [
            (
                "empty_greedy",
                dict(
                    temperatures=torch.ones(B, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.ones(B, dtype=torch.int32, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "empty_topp",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "empty_unfilt",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
        ]:
            acc_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            tok_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            ctr_gpu = torch.zeros((B,), dtype=torch.int64, device=device)
            ops.verify_accept_filtered(
                hx_handle=hx,
                tp=TP4,
                target_logits=fb_local,
                query_spans=qspans,
                draft_tokens=torch.zeros((B, 5), dtype=torch.int32, device=device),
                device_req_count=req_cnt,
                rng_seed=torch.tensor([1, 2], dtype=torch.int64, device=device),
                rng_counter=ctr_gpu,
                accepted_counts_out=acc_gpu,
                next_tokens_out=tok_gpu,
                grammar_bitmask=empty_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                dynamic_banned_tokens=fb_bans,
                any_grammar_active_dev=any_act,
                **kw,
            )
            torch.cuda.synchronize(device)
            assert tok_gpu.cpu().tolist() == [-1, -1], (
                f"TP4 rank {rank} {mode_name} expected empty support: {tok_gpu.cpu().tolist()}"
            )

        # ------------------------------------------------------------------
        # 3. TP4 forced-token consensus & rank-local disagreement (no stall!)
        # ------------------------------------------------------------------
        # 3A: Mixed forced/unforced rows agreeing across all 4 ranks
        ft_mix = torch.tensor(
            [W_TP4 + 3, -1, 3 * W_TP4 + 9, -1, 7, 2 * W_TP4 + 11, -1, -1, -1, 5],
            dtype=torch.int32,
            device=device,
        )
        drafts_mix = torch.tensor(
            [
                [W_TP4 + 3, 2 * W_TP4 + 8, 3 * W_TP4 + 9, 2 * W_TP4 + 8, 0],
                [2 * W_TP4 + 11, 2 * W_TP4 + 7, 2 * W_TP4 + 7, 2 * W_TP4 + 7, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        for mode_name, kw in [
            (
                "mix_greedy",
                dict(
                    temperatures=torch.ones(B, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.ones(B, dtype=torch.int32, device=device),
                ),
            ),
            (
                "mix_topp",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                ),
            ),
            (
                "mix_unfilt",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                ),
            ),
        ]:
            acc_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            tok_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            ctr_gpu = torch.zeros((B,), dtype=torch.int64, device=device)
            seeds = torch.tensor([55, 66], dtype=torch.int64, device=device)
            ops.verify_accept_filtered(
                hx_handle=hx,
                tp=TP4,
                target_logits=local_logits,
                query_spans=qspans,
                draft_tokens=drafts_mix,
                device_req_count=req_cnt,
                rng_seed=seeds,
                rng_counter=ctr_gpu,
                accepted_counts_out=acc_gpu,
                next_tokens_out=tok_gpu,
                grammar_bitmask=local_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                forced_tokens=ft_mix,
                dynamic_banned_tokens=dyn_bans,
                any_grammar_active_dev=any_act,
                **kw,
            )
            acc_cpu = torch.empty((B,), dtype=torch.int32)
            tok_cpu = torch.empty((B,), dtype=torch.int32)
            ctr_cpu = torch.zeros((B,), dtype=torch.int64)
            cpu_kw = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
            }
            ops.verify_accept_filtered(
                hx_handle=-1,
                tp=1,
                target_logits=full_logits_cpu,
                query_spans=qspans.cpu(),
                draft_tokens=drafts_mix.cpu(),
                device_req_count=req_cnt.cpu(),
                rng_seed=seeds.cpu(),
                rng_counter=ctr_cpu,
                accepted_counts_out=acc_cpu,
                next_tokens_out=tok_cpu,
                grammar_bitmask=full_gm_cpu,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga.cpu(),
                forced_tokens=ft_mix.cpu(),
                dynamic_banned_tokens=dyn_bans.cpu(),
                any_grammar_active_dev=any_act.cpu(),
                **cpu_kw,
            )
            torch.cuda.synchronize(device)
            assert acc_gpu.cpu().tolist() == acc_cpu.tolist(), (
                f"{rank=} {mode_name} {acc_gpu=} {acc_cpu=}"
            )
            assert tok_gpu.cpu().tolist() == tok_cpu.tolist(), (
                f"{rank=} {mode_name} {tok_gpu=} {tok_cpu=}"
            )

        # Rank 3 votes -1 while the other ranks vote for a forced token.
        ft_disagree = ft_mix.clone()
        if rank == 3:
            ft_disagree.fill_(-1)
        for mode_name, kw in [
            (
                "disagree_greedy",
                dict(
                    temperatures=torch.ones(B, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.ones(B, dtype=torch.int32, device=device),
                ),
            ),
            (
                "disagree_topp",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                ),
            ),
            (
                "disagree_unfilt",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                ),
            ),
        ]:
            acc_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            tok_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            ctr_gpu = torch.zeros((B,), dtype=torch.int64, device=device)
            seeds = torch.tensor([77, 88], dtype=torch.int64, device=device)
            ops.verify_accept_filtered(
                hx_handle=hx,
                tp=TP4,
                target_logits=local_logits,
                query_spans=qspans,
                draft_tokens=drafts,
                device_req_count=req_cnt,
                rng_seed=seeds,
                rng_counter=ctr_gpu,
                accepted_counts_out=acc_gpu,
                next_tokens_out=tok_gpu,
                grammar_bitmask=local_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                forced_tokens=ft_disagree,
                dynamic_banned_tokens=dyn_bans,
                any_grammar_active_dev=any_act,
                **kw,
            )
            # Must match unforced CPU reference identically and never hang!
            acc_cpu = torch.empty((B,), dtype=torch.int32)
            tok_cpu = torch.empty((B,), dtype=torch.int32)
            ctr_cpu = torch.zeros((B,), dtype=torch.int64)
            cpu_kw = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
            }
            ops.verify_accept_filtered(
                hx_handle=-1,
                tp=1,
                target_logits=full_logits_cpu,
                query_spans=qspans.cpu(),
                draft_tokens=drafts.cpu(),
                device_req_count=req_cnt.cpu(),
                rng_seed=seeds.cpu(),
                rng_counter=ctr_cpu,
                accepted_counts_out=acc_cpu,
                next_tokens_out=tok_cpu,
                grammar_bitmask=full_gm_cpu,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga.cpu(),
                forced_tokens=None,
                dynamic_banned_tokens=dyn_bans.cpu(),
                any_grammar_active_dev=any_act.cpu(),
                **cpu_kw,
            )
            torch.cuda.synchronize(device)
            assert acc_gpu.cpu().tolist() == acc_cpu.tolist(), (
                f"{rank=} {mode_name} {acc_gpu=} {acc_cpu=}"
            )
            assert tok_gpu.cpu().tolist() == tok_cpu.tolist(), (
                f"{rank=} {mode_name} {tok_gpu=} {tok_cpu=}"
            )

        # ------------------------------------------------------------------
        # 4. LM Head local argmax + verify_greedy_from_argmax on TP4:
        #    - small_t (T=5) AND WGMMA Swap-AB (T=20)
        #    - mixed-rank empty grammar support
        #    - global empty grammar failure
        #    - sharded banned_bitmask banning a forced_token on its owning rank!
        # ------------------------------------------------------------------
        for T_head in (5, 20):
            B_h = T_head // 5
            x_h = torch.ones((T_head, HIDDEN), dtype=torch.bfloat16, device=device)
            norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
            # Construct deterministic W_head where dot(x_norm, w[v]) is known exactly:
            # x_norm = 1.0 everywhere, so dot = sum(w[v, :])
            w_local = torch.zeros((W_TP4, HIDDEN), dtype=torch.bfloat16, device=device)
            # Rank 0 token 15 has highest score (20.0), rank 1 token W+42 has 15.0,
            # rank 2 token 2*W+8 has 10.0, rank 3 token 3*W+99 has 18.0
            if rank == 0:
                w_local[15, :20] = 1.0
            elif rank == 1:
                w_local[42, :15] = 1.0
            elif rank == 2:
                w_local[8, :10] = 1.0
            elif rank == 3:
                w_local[99, :18] = 1.0

            # 4A: Sharded banned_bitmask bans forced token (W + 42) on rank 1!
            # Non-owner ranks must still compete for global argmax.
            sban = torch.zeros((WORDS_TP4,), dtype=torch.int32, device=device)
            if rank == 1:
                sban[42 // 32] = 1 << (42 % 32)
            ft_banned = torch.full(
                (T_head,), W_TP4 + 42, dtype=torch.int32, device=device
            )
            au_zero = torch.zeros((1,), dtype=torch.int32, device=device)

            vals, ids = ops.rmsnorm_lm_head_local_argmax(
                x_h,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                banned_bitmask=sban,
                forced_tokens=ft_banned,
                any_unforced_row_dev=au_zero,
            )
            qspans_h = torch.tensor(
                [[b * 5, 5, 0] for b in range(B_h)], dtype=torch.int32, device=device
            )
            req_cnt_h = torch.tensor([B_h], dtype=torch.int32, device=device)
            drafts_h = torch.full((B_h, 5), 15, dtype=torch.int32, device=device)
            acc_h = torch.empty((B_h,), dtype=torch.int32, device=device)
            tok_h = torch.empty((B_h,), dtype=torch.int32, device=device)
            ctr_h = torch.zeros((B_h,), dtype=torch.int64, device=device)
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals, ids, qspans_h, drafts_h, req_cnt_h, ctr_h, acc_h, tok_h
            )
            torch.cuda.synchronize(device)
            assert acc_h.cpu().tolist() == [4] * B_h, (
                f"T={T_head} rank={rank} banned forced_token acc={acc_h.cpu().tolist()}"
            )
            assert tok_h.cpu().tolist() == [15] * B_h, (
                f"{T_head=} {rank=} banned forced token {tok_h=}"
            )

            # No rank may relax a globally empty mask.
            gm_empty_h = torch.zeros(
                (T_head, WORDS_TP4), dtype=torch.int32, device=device
            )
            ga_h = torch.ones((T_head,), dtype=torch.uint8, device=device)
            row_reqs_h = torch.arange(
                B_h, dtype=torch.int32, device=device
            ).repeat_interleave(5)
            dban_h = torch.full((B_h, 4), -1, dtype=torch.int32, device=device)
            dban_h[:, 0] = 15
            vals, ids = ops.rmsnorm_lm_head_local_argmax(
                x_h,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                grammar_bitmask=gm_empty_h,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga_h,
                dynamic_banned_tokens=dban_h,
                row_requests=row_reqs_h,
            )
            drafts_fb = torch.full(
                (B_h, 5), 3 * W_TP4 + 99, dtype=torch.int32, device=device
            )
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals, ids, qspans_h, drafts_fb, req_cnt_h, ctr_h, acc_h, tok_h
            )
            torch.cuda.synchronize(device)
            assert acc_h.cpu().tolist() == [0] * B_h
            assert tok_h.cpu().tolist() == [-1] * B_h, (
                f"{T_head=} {rank=} empty mask {tok_h=}"
            )

            # A dense grammar can skip the second pass. Exercise all
            # rejection positions and full acceptance.
            gm_dense_h = torch.full(
                (T_head, WORDS_TP4), -1, dtype=torch.int32, device=device
            )
            # Mask out rank 0 tok 15 so rank 3 tok 3*W+99 wins on primary pass!
            if rank == 0:
                gm_dense_h[:, 0] = ~(1 << 15)
            vals, ids = ops.rmsnorm_lm_head_local_argmax(
                x_h,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                grammar_bitmask=gm_dense_h,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga_h,
            )
            winner_4c = 3 * W_TP4 + 99
            drafts_rej = torch.full(
                (B_h, 5), winner_4c, dtype=torch.int32, device=device
            )
            exp_acc = []
            for b_idx in range(B_h):
                rej_pos = (
                    b_idx % 5
                )  # 0, 1, 2, 3 -> reject at j=rej_pos; 4 -> accept all 4
                if rej_pos < 4:
                    drafts_rej[b_idx, rej_pos] = 7
                exp_acc.append(rej_pos)
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals, ids, qspans_h, drafts_rej, req_cnt_h, ctr_h, acc_h, tok_h
            )
            torch.cuda.synchronize(device)
            assert acc_h.cpu().tolist() == exp_acc, (
                f"{T_head=} {rank=} {acc_h=} {exp_acc=}"
            )
            assert tok_h.cpu().tolist() == [winner_4c] * B_h, (
                f"T={T_head} rank={rank} partial-reject tok={tok_h.cpu().tolist()}"
            )

        # ------------------------------------------------------------------
        # 5. Dense peaked logits (96% allowed): top_p=0.95 (M=128 no-overflow),
        #    top_k=50+top_p=0.95, and sample_rows_filtered TP4 forced + disagree
        # ------------------------------------------------------------------
        gen_d = torch.Generator(device="cpu").manual_seed(9001)
        dense_logits_cpu = (
            torch.randn((T, VOCAB), dtype=torch.float32, generator=gen_d) * 1.2
        )
        for r in range(T):
            top_ids = torch.randint(0, VOCAB, (16,), generator=gen_d)
            dense_logits_cpu[r, top_ids] = torch.linspace(11.0, 7.5, 16)
        dense_gm_cpu = torch.full((T, VOCAB // 32), -1, dtype=torch.int32)
        dense_gm_cpu[:, ::25] = 0  # ~96% allowed
        dense_local = dense_logits_cpu[:, v_beg : v_beg + W_TP4].contiguous().to(device)
        dense_gm = (
            dense_gm_cpu[:, (v_beg // 32) : ((v_beg + W_TP4) // 32)]
            .contiguous()
            .to(device)
        )

        for mode_name, kw in [
            (
                "dense_topp95",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "dense_tk50_topp95",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    top_k=torch.full((B,), 50, dtype=torch.int32, device=device),
                    top_p=torch.full((B,), 0.95, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
            (
                "dense_minp05",
                dict(
                    temperatures=torch.full((B,), 0.6, device=device),
                    draft_temperatures=torch.zeros(B, device=device),
                    min_p=torch.full((B,), 0.05, device=device),
                    forced_tokens=ft_neg1,
                ),
            ),
        ]:
            acc_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            tok_gpu = torch.empty((B,), dtype=torch.int32, device=device)
            ctr_gpu = torch.zeros((B,), dtype=torch.int64, device=device)
            seeds = torch.tensor([313, 419], dtype=torch.int64, device=device)
            ops.verify_accept_filtered(
                hx_handle=hx,
                tp=TP4,
                target_logits=dense_local,
                query_spans=qspans,
                draft_tokens=drafts,
                device_req_count=req_cnt,
                rng_seed=seeds,
                rng_counter=ctr_gpu,
                accepted_counts_out=acc_gpu,
                next_tokens_out=tok_gpu,
                grammar_bitmask=dense_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                any_grammar_active_dev=any_act,
                **kw,
            )
            acc_cpu = torch.empty((B,), dtype=torch.int32)
            tok_cpu = torch.empty((B,), dtype=torch.int32)
            ctr_cpu = torch.zeros((B,), dtype=torch.int64)
            cpu_kw = {
                k: (v.cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
            }
            ops.verify_accept_filtered(
                hx_handle=-1,
                tp=1,
                target_logits=dense_logits_cpu,
                query_spans=qspans.cpu(),
                draft_tokens=drafts.cpu(),
                device_req_count=req_cnt.cpu(),
                rng_seed=seeds.cpu(),
                rng_counter=ctr_cpu,
                accepted_counts_out=acc_cpu,
                next_tokens_out=tok_cpu,
                grammar_bitmask=dense_gm_cpu,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga.cpu(),
                any_grammar_active_dev=any_act.cpu(),
                **cpu_kw,
            )
            torch.cuda.synchronize(device)
            assert acc_gpu.cpu().tolist() == acc_cpu.tolist(), (
                f"{rank=} {mode_name} {acc_gpu=} {acc_cpu=}"
            )
            assert tok_gpu.cpu().tolist() == tok_cpu.tolist(), (
                f"{rank=} {mode_name} {tok_gpu=} {tok_cpu=}"
            )

        # Mixed forced votes with disagreement across TP ranks.
        for s_name, ft_dev, ft_ref, t_val, tp_v in [
            ("sample_mix_greedy", ft_mix, ft_mix.cpu(), 0.0, 1.0),
            ("sample_mix_topp", ft_mix, ft_mix.cpu(), 0.6, 0.95),
            ("sample_disagree_greedy", ft_disagree, None, 0.0, 1.0),
            ("sample_disagree_topp", ft_disagree, None, 0.6, 0.95),
        ]:
            out_gpu = torch.empty((T,), dtype=torch.int32, device=device)
            seeds_r = torch.arange(100, 100 + T, dtype=torch.int64, device=device)
            ctrs_r = torch.zeros((T,), dtype=torch.int64, device=device)
            temps_r = torch.full((T,), t_val, dtype=torch.float32, device=device)
            topp_r = torch.full((T,), tp_v, dtype=torch.float32, device=device)
            ops.sample_rows_filtered(
                hx_handle=hx,
                tp=TP4,
                logits=dense_local,
                temperatures=temps_r,
                top_p=topp_r,
                rng_seed=seeds_r,
                rng_counter=ctrs_r,
                tokens_out=out_gpu,
                grammar_bitmask=dense_gm,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga,
                forced_tokens=ft_dev,
                any_grammar_active_dev=any_act,
            )
            out_cpu = torch.empty((T,), dtype=torch.int32)
            ops.sample_rows_filtered(
                hx_handle=-1,
                tp=1,
                logits=dense_logits_cpu,
                temperatures=temps_r.cpu(),
                top_p=topp_r.cpu(),
                rng_seed=seeds_r.cpu(),
                rng_counter=ctrs_r.cpu(),
                tokens_out=out_cpu,
                grammar_bitmask=dense_gm_cpu,
                bitmask_is_sharded=True,
                bitmask_per_row=True,
                grammar_active=ga.cpu(),
                forced_tokens=ft_ref,
                any_grammar_active_dev=any_act.cpu(),
            )
            torch.cuda.synchronize(device)
            assert out_gpu.cpu().tolist() == out_cpu.tolist(), (
                f"{rank=} {s_name} {out_gpu=} {out_cpu=}"
            )

        dist.barrier()
    finally:
        if hx >= 0:
            torch.ops.keel_deepseek_v41.hx_close(hx)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_NATIVE and torch.cuda.device_count() >= 4),
    reason="Requires 4 CUDA GPUs and SM90a native _C.so",
)
def test_tp4_mixed_rank_empty_failure_forced_and_head_argmax() -> None:
    """Check filtered Verify and the fused head on four NVLink peers."""
    mp.spawn(_tp4_worker, args=(29653,), nprocs=TP4, join=True)
