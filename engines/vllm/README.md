# Keel vLLM Engine Integration

This directory packages Keel's high-performance vLLM backend as an **overlay + minimal patch set** against upstream [vLLM](https://github.com/vllm-project/vllm) rather than vendoring a full vLLM fork.

It provides:

- **Engine IPC v1 (`keel/ipc/`)**: Zero-copy shared-memory rings, binary protocol codec, and optional C fast paths matching [core_v1.json](../../crates/keel-engine-protocol/schema/core_v1.json).
- **Step & Elastic Runtime (`keel/runtime/`)**: Step-level execution coordinator, elastic Prefill/Decode role switching, GPU-native constrained decoding, CUDA VMM offloading, and a native `AsyncLLM` request adapter.
- **DeepSeek-V4.1 Hopper Engine (`keel/models/deepseek_v41/`)**: Full SM90a (`sm_90a`) CUDA/C++20 operator suite (Sparse MLA, Lightning Indexer, native FP4 MoE, mHC NVLink exchange, Engram lookup/WKV, and Markov speculative decoding).
- **Upstream Patches (`patches/`)**: Minimal, auditable patches against upstream vLLM.
- **Test Suite (`tests/`)**: IPC wire tests, runtime tests, constraint tests, and kernel parity tests.

> [!NOTE]
> If you only need generic request-level integration with unmodified upstream vLLM or SGLang (without DeepSeek-V4.1 step-level kernels or elastic VMM), use the standalone zero-patch SDK in [python/](../../python/README.md).

## Upstream Baseline

Pinned in [UPSTREAM](UPSTREAM):

- Repository: `https://github.com/vllm-project/vllm.git`
- Tag: `v0.34.0`
- Commit: `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`

### Included Upstream Patches

| Patch | Target File | Purpose |
| --- | --- | --- |
| `0001-cumem-allocator-elastic-vmm.patch` | `csrc/cumem_allocator.cpp` | Thread-local error state and safe handle/mapping ownership tracking for segmented dynamic KV VMM during elastic P↔D transitions |

## Setup

### 1. Clone and prepare upstream vLLM

```sh
git clone https://github.com/vllm-project/vllm.git /path/to/vllm
cd /path/to/vllm
git checkout v0.34.0
```

### 2. Apply Keel's patches and overlay

Run `apply.sh` from this repository:

```sh
# Optional dry-run check first
engines/vllm/apply.sh --vllm-dir /path/to/vllm --check

# Apply patches and symlink vllm/keel/ and tests/keel/
engines/vllm/apply.sh --vllm-dir /path/to/vllm
```

Use `--mode copy` instead of symlinks when building inside container images or isolated environments.

### 3. Build native components

1. **Install / rebuild vLLM with the patched `cumem_allocator`** (required for elastic P/D VMM):

   ```sh
   cd /path/to/vllm
   uv pip install --no-build-isolation -e .
   ```

2. **Build the DeepSeek-V4.1 Hopper (`sm_90a`) CUDA extension** (requires CUDA 13.0+ and Hopper GPUs such as H100/H200):

   ```sh
   cd /path/to/vllm
   PY="$(which python3)"
   TORCH_PREFIX="$("$PY" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
   cmake -S vllm/keel/models/deepseek_v41/csrc -B build_keel_deepseek_v41 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DPython3_EXECUTABLE="$PY" \
     -DCMAKE_PREFIX_PATH="$TORCH_PREFIX" \
     -DCMAKE_CUDA_ARCHITECTURES=90a
   ninja -C build_keel_deepseek_v41
   ```

   See [keel/models/deepseek_v41/csrc/README.md](keel/models/deepseek_v41/csrc/README.md) for subsystem build flags, PDL guidelines, and CUDA Graph capture invariants.

## Running with Keel

Point Keel at the patched vLLM checkout via `--vllm-keel-dir` (or the `KEEL_VLLM_REPO` environment variable):

```sh
keel-deepseek-v41-serve all-in-one \
  --model-path /path/to/DeepSeek-V4.1 \
  --vllm-keel-dir /path/to/vllm \
  --python-bin /path/to/vllm/.venv/bin/python
```

For full cluster deployment, P/D disaggregation, and Engram host configuration, see the [Deployment Guide](../../docs/operations/deployment.md).

## Architecture & Runtime Docs

- [vLLM Worker Runtime](../../docs/engines/vllm-runtime.md) — process model, `EngineDescriptor` registration, ring/eventfd loop, TP SWMR transport, and runtime flags.
- [vLLM Cache Arenas & Handoff](../../docs/engines/vllm-cache-and-handoff.md) — fixed/byte-arena KV addressing, CUDA VMM, sealed host memfd, packed SWA storage, and elastic P/D moves.
- [DeepSeek-V4.1 Hopper Engine](../../docs/engines/deepseek-v41-engine.md) — step capability markers, SM90a CUDA subsystems, adaptive Verify, and CUDA Graph capture/replay.
- [DeepSeek-V4.1 Structured Decoding](../../docs/engines/deepseek-v41-constraints.md) — DSML tool plans, pooled `precompile` (`KCP1`), `compiled_v1` locators, migration, and `VerifyMaskRing`.

## Running Engine Tests

From the patched vLLM checkout:

```sh
# CPU-only IPC and protocol tests
pytest tests/keel/ipc/

# Runtime and constraint unit tests
pytest tests/keel/runtime/ tests/keel/constraints/

# GPU / Hopper kernel parity tests (requires Hopper GPU)
pytest tests/keel/kernels/
```

## License

Everything in `engines/vllm/` is licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)), matching upstream vLLM.
