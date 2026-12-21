# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
import torch

from vllm.keel.models.deepseek_v41 import ops

requires_4gpu_sm90 = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 4
        and torch.cuda.get_device_capability()[0] >= 9
        and ops.has_native_op("indexer_full_scan_tp_sharded")
        and ops.has_native_op("indexer_c1_rescore_tp_sharded")
    ),
    reason="Requires >=4 Hopper (SM90+) GPUs with native TP indexer ops",
)


def _make_realkv_pool(
    num_bank_reqs: int,
    pages_per_req: int,
    rows_per_page: int,
    device: str,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    total_pages = num_bank_reqs * pages_per_req
    data = torch.randint(
        0,
        256,
        (total_pages, rows_per_page, 64),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    scales = torch.randint(
        124,
        131,
        (total_pages, rows_per_page, 4),
        dtype=torch.uint8,
        device=device,
        generator=g,
    )
    return (
        torch.cat(
            [data.reshape(total_pages, -1), scales.reshape(total_pages, -1)], dim=1
        )
        .view(total_pages, rows_per_page, 68)
        .contiguous()
    )
