# SPDX-License-Identifier: Apache-2.0
"""Module entrypoint for `python -m vllm.keel`."""

import os
import sys

# Default to VMM-backed expandable segments before importing torch so weight
# packing does not pin ~18 GiB/GPU of unreturnable caching-allocator slabs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Engine ranks are pinned to narrow per-rank CPU slices via KEEL_RANK_CPUSETS;
# cap CPU thread pools before importing torch/numpy so libgomp never spawns a
# host-wide thread pool onto a few cores and stalls hot-path tensor copies.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from vllm.keel.cli import main

if __name__ == "__main__":
    sys.exit(main())
