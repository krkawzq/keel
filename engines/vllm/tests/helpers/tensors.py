# SPDX-License-Identifier: Apache-2.0
import torch


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-12))
