# SPDX-License-Identifier: Apache-2.0
"""Locate the DeepSeek extension without loading CUDA on CPU workers."""

import os
from pathlib import Path

import torch

MODEL_DIR = Path(__file__).resolve().parents[3] / "vllm/keel/models/deepseek_v41"


def native_library() -> Path | None:
    override = os.getenv("KEEL_DEEPSEEK_V41_TEST_LIB", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    candidates = (
        MODEL_DIR / "_C.abi3.so",
        MODEL_DIR / "_C.so",
        *sorted(MODEL_DIR.glob("_C*.so")),
    )
    return next((path for path in candidates if path.is_file()), None)


def has_native_ops(*names: str) -> bool:
    if not torch.cuda.is_available():
        return False
    ns = torch.ops.keel_deepseek_v41
    if all(hasattr(ns, name) for name in names):
        return True
    path = native_library()
    if path is None:
        return False
    torch.ops.load_library(str(path))
    return all(hasattr(ns, name) for name in names)
