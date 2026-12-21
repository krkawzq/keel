# SPDX-License-Identifier: Apache-2.0
"""Distribution and multi-rank replay checks for constrained DEEPSEEK_V41 Verify."""

from __future__ import annotations

import math

import pytest
import torch

from tests.keel.helpers.sampling import (
    VOCAB_FULL,
    _close_hx_group,
    _create_hx_group,
    _ref_filtered_probs_fp64,
)
from vllm.keel.models.deepseek_v41 import ops
from vllm.keel.models.deepseek_v41.sampling import verify_greedy_from_argmax

pytestmark = pytest.mark.gpu

_BATCH = 512
_REPLAYS = 64
_TARGET_TEMP = 0.6
_DRAFT_TEMP = 1.3


@pytest.fixture(params=[1, 2, 8], ids=lambda tp: f"tp{tp}")
def exchange(request):
    tp = request.param
    if torch.cuda.device_count() < tp or not ops.has_native_op(
        "verify_accept_filtered_step"
    ):
        pytest.skip(f"Requires DEEPSEEK_V41 native sampling and {tp} CUDA devices")
    handles = _create_hx_group(tp, _BATCH * 4)
    try:
        yield handles
    finally:
        _close_hx_group(handles)


def _check_tv(observed, expected):
    """Bound TV by Hoeffding over every event in a small categorical space."""
    expected = expected.flatten()
    counts = torch.bincount(observed.flatten(), minlength=expected.numel())
    assert counts.shape == expected.shape
    assert not counts[expected == 0].any()
    # TV = max_A (empirical(A) - P(A)). Each event has tail exp(-2 n t²).
    n = observed.numel()
    limit = math.sqrt((expected.numel() * math.log(2) + math.log(1e8)) / (2 * n))
    tv = (counts.double() / n - expected).abs().sum().item() / 2
    assert tv < limit, (tv, limit, counts, expected)


def _check_distribution(drafts, accepted, sampled, p, q):
    """Check the joint law of accept length and correction or bonus token."""
    k = q.shape[0]
    assert ((accepted >= 0) & (accepted <= k)).all()
    assert ((sampled >= 0) & (sampled < p.size(1))).all()
    # Conditional on reaching step j, the accepted proposal mass is min(P,Q)
    # and the unconditional correction mass is (P-Q)+. The bonus is drawn
    # from the final target row only if every proposal was accepted.
    common = torch.minimum(p[:-1], q)
    reach = torch.cat((torch.ones(1), common.sum(1).cumprod(0)))
    expected = p.clone()
    expected[:-1] -= common
    expected *= reach[:, None]
    _check_tv(accepted * p.size(1) + sampled, expected)
    for j in range(k):
        # In particular, check which proposals were accepted. An incorrect
        # accept rule can preserve the total rate while biasing the output.
        emitted = torch.where(accepted > j, drafts[..., j], sampled)
        _check_tv(emitted[accepted >= j], p[j])


def _inputs(rank, handles, ids, proposals, p_logits, q_logits, filters):
    tp = len(handles)
    width = VOCAB_FULL // tp
    k = q_logits.size(0)
    rows = _BATCH * (k + 1)
    at = torch.device("cuda", rank)
    local_ids = ids - rank * width
    own = (local_ids >= 0) & (local_ids < width)
    columns = local_ids[own]
    # High finite distractors and nonfinite masked scores must not leak
    # through the grammar. Some TP8 shards have no legal token at all.
    logits = torch.full((k + 1, width), 42.0, device=at)
    logits[:, 2:4] = torch.tensor([torch.nan, torch.inf], device=at)
    mask = torch.zeros((rows, width // 32), dtype=torch.int32, device=at)
    for col in columns.tolist():
        mask[:, col // 32] |= (1 << (col % 32)) if col % 32 != 31 else -(1 << 31)
    logits[:, columns] = p_logits[:, own].to(at)

    # Proposals use a shared nonzero slab slot. q_stats contains rank-local
    # scaled max, exp sum and selected logit, including empty peer shards.
    slab = torch.full((2, k, width), -torch.inf, device=at)
    slab[1, :, columns] = q_logits[:, own].to(at)
    scaled = q_logits / _DRAFT_TEMP
    scaled[:, ~own] = -torch.inf
    peak = scaled.amax(1)
    mass = (scaled - peak[:, None]).exp().nan_to_num().sum(1)
    selected = scaled[torch.arange(k), proposals]
    stats = torch.stack(torch.broadcast_tensors(peak, mass, selected), dim=-1)
    spans = torch.tensor(
        [[b * (k + 1), k + 1, b + 12] for b in range(_BATCH)],
        dtype=torch.int32,
        device=at,
    )
    kw = dict(
        hx_handle=handles[rank],
        tp=tp,
        target_logits=logits.repeat(_BATCH, 1),
        query_spans=spans,
        draft_tokens=torch.empty((_BATCH, k), dtype=torch.int32, device=at),
        q_stats=torch.empty((_BATCH, k, 3), device=at),
        q_logits=slab,
        q_logits_slot_ids=torch.ones(_BATCH, dtype=torch.int32, device=at),
        device_req_count=torch.tensor([_BATCH], dtype=torch.int32, device=at),
        temperatures=torch.full((_BATCH,), _TARGET_TEMP, device=at),
        draft_temperatures=torch.full((_BATCH,), _DRAFT_TEMP, device=at),
        grammar_bitmask=mask,
        grammar_active=torch.ones(rows, dtype=torch.uint8, device=at),
        rng_seed=torch.arange(1, _BATCH + 1, dtype=torch.int64, device=at),
        rng_counter=torch.zeros(_BATCH, dtype=torch.int64, device=at),
        accepted_counts_out=torch.empty(_BATCH, dtype=torch.int32, device=at),
        next_tokens_out=torch.empty(_BATCH, dtype=torch.int32, device=at),
    )
    for name, value in filters.items():
        kw[name] = torch.full(
            (_BATCH,),
            value,
            dtype=torch.int32 if name == "top_k" else torch.float32,
            device=at,
        )
    return kw, ids[proposals].to(at, torch.int32), stats.to(at)


@pytest.mark.parametrize(
    ("k", "filters"), [(2, dict(top_k=5, top_p=0.85, min_p=0.1)), (3, {})]
)
def test_constrained_stochastic_verify_graph(exchange, k, filters):
    """Sample genuine Q proposals independently of the native Philox sampler."""
    # Include word and shard boundaries. Rotations change the row-specific
    # correction distribution while retaining enough probability to reach K.
    ids = torch.tensor([0, 1, 64639, 64640, VOCAB_FULL - 2, VOCAB_FULL - 1])
    p_base = torch.tensor([40, 28, 17, 8, 5, 2]).log() * _TARGET_TEMP
    q_base = torch.tensor([6, 44, 5, 20, 10, 15]).log() * _DRAFT_TEMP
    p_logits = torch.stack([p_base.roll(i) for i in range(k + 1)])
    q_logits = torch.stack([q_base.roll(i) for i in range(k)])
    p = torch.stack(
        [
            _ref_filtered_probs_fp64(row, temperature=_TARGET_TEMP, **filters)
            for row in p_logits
        ]
    )
    q = (q_logits.double() / _DRAFT_TEMP).softmax(-1)
    draws = torch.multinomial(
        q,
        _BATCH * _REPLAYS,
        replacement=True,
        generator=torch.Generator().manual_seed(2329),
    )
    proposals = draws.T.reshape(_REPLAYS, _BATCH, k)
    inputs = [
        _inputs(r, exchange, ids, proposals, p_logits, q_logits, filters)
        for r in range(len(exchange))
    ]
    # Allocate all rank-local buffers before a peer can block on exchange.
    for kw, tokens, stats in inputs:
        kw["draft_tokens"].copy_(tokens[0])
        kw["q_stats"].copy_(stats[0])
    for kw, _, _ in inputs:
        ops.verify_accept_filtered(**kw)
    for r in range(len(inputs)):
        torch.cuda.synchronize(r)
    graphs = []
    outputs = []
    for r, (kw, _, _) in enumerate(inputs):
        with torch.cuda.device(r):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
                ops.verify_accept_filtered(**kw)
            graphs.append(graph)
            outputs.append(
                torch.empty((2, _REPLAYS, _BATCH), dtype=torch.int32, device=r)
            )
            kw["rng_counter"].zero_()
    for i in range(_REPLAYS):
        for r, (kw, tokens, stats) in enumerate(inputs):
            with torch.cuda.device(r):
                kw["draft_tokens"].copy_(tokens[i])
                kw["q_stats"].copy_(stats[i])
                graphs[r].replay()
                outputs[r][0, i].copy_(kw["accepted_counts_out"])
                outputs[r][1, i].copy_(kw["next_tokens_out"])

    result = outputs[0].cpu()
    for out, (kw, _, _) in zip(outputs, inputs):
        assert torch.equal(out.cpu(), result)
        assert (kw["rng_counter"].cpu() == _REPLAYS).all()
    accepted, tokens = result.long()
    assert torch.isin(tokens, ids).all()
    _check_distribution(proposals, accepted, torch.searchsorted(ids, tokens), p, q)


def test_greedy_exchange_ties_across_warp_boundary(exchange):
    """Ties resolve to the lowest global id even in the second warp iteration."""
    tp = len(exchange)
    width = VOCAB_FULL // tp
    m = 34
    stops = [0, 31, 32, 33, m]
    batch = len(stops)
    rows = batch * (m + 1)
    drafts = torch.full((batch, m), width - 1, dtype=torch.int32)
    for b, stop in enumerate(stops[:-1]):
        drafts[b, stop] = 0
    spans = torch.tensor(
        [[i * (m + 1), m + 1, 0] for i in range(batch)], dtype=torch.int32
    )
    inputs = [
        dict(
            hx_handle=h,
            tp=tp,
            local_vals=torch.ones(rows, device=r),
            local_ids=torch.full(
                (rows,), (r + 1) * width - 1, dtype=torch.int32, device=r
            ),
            query_spans=spans.to(r),
            draft_tokens=drafts.to(r),
            accepted_counts_out=torch.empty(batch, dtype=torch.int32, device=r),
            next_tokens_out=torch.empty(batch, dtype=torch.int32, device=r),
            device_req_count=torch.tensor([batch], dtype=torch.int32, device=r),
        )
        for r, h in enumerate(exchange)
    ]
    for kw in inputs:
        verify_greedy_from_argmax(**kw)
    for kw in inputs:
        assert kw["accepted_counts_out"].tolist() == stops
        assert kw["next_tokens_out"].tolist() == [width - 1] * batch
