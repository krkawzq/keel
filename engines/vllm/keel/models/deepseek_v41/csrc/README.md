# Keel DeepSeek-V4.1 SM90a Native CUDA Extension (`_C.so`)

Custom Hopper (`sm_90a`) CUDA/C++20 operator library registered under `torch.ops.keel_deepseek_v41.*`.

## Directory Layout

```text
csrc/
├── CMakeLists.txt          # Explicit per-module target & sm_90a build configuration
├── common/                 # Minimal shared headers (no external vendor dependencies)
│   ├── keel_deepseek_v41_contract.h  # Fixed model geometry constants & op registration hooks
│   ├── macros.h               # HOST_DEVICE qualifier macro
│   ├── sm90_tma.cuh           # Shared-memory addressing, TMA barriers/loads, PDL, timeline
│   ├── sm90_wgmma.cuh         # Hopper SM90a WGMMA descriptors, fences & MMA intrinsics
│   ├── batch_context.h        # Pure C++20 host/device model, cache & batch context views
│   ├── kv_format.cuh          # Device-side planar NVFP4 B1 & MXFP8 SWA KV codecs
│   └── mhc_wait.h             # Bounded NVLink spin-wait fault page shared by mHC & Spec
├── bindings/               # PyTorch C++ custom-op registrations (one file per subsystem)
│   ├── module.cpp             # TORCH_LIBRARY(keel_deepseek_v41, ...) + PyInit__C
│   ├── attn_proj.cpp
│   ├── engram.cpp            # TORCH_LIBRARY_FRAGMENT for Record272 and WKV
│   ├── indexer.cpp
│   ├── kv.cpp
│   ├── lm_head.cpp
│   ├── mhc.cpp
│   ├── mla.cpp
│   ├── moe.cpp
│   └── spec.cpp
├── attn_proj/              # Fused FP8/MXFP8 dense attention projections (K5/DualNorm, WQB+RoPE, WO)
├── engram/                 # Pinned lookup, dequantization and WKV kernels
├── indexer/                # Lightning Indexer (MXFP4 quant, Full-Scan MR5/Prefill G32, C1 rescore, TP)
├── kv_ops/                 # SWA/MLA KV cache insert, commit, step-state & host-pack ops
├── lm_head/                # Streaming FP32 LM head & DSpark edge fusion ops
├── mhc/                    # Multi-head hyper-connection local mixes & NVLink P2P/Oneshot exchange
├── mla/                    # SM90a Sparse MLA (RowsS16, SwapS16, SwapMR, SwapRD, views, top-k pack)
├── moe/                    # Router, combine, SharedMLP & native FP4 B1 routed experts
│   ├── moe_ops.h
│   ├── router.cu / router_common.cuh
│   ├── combine.cu
│   ├── shared_mlp.cu / shared_mlp_tc.cu
│   ├── fp4_moe_dispatch.cu    # Form dispatch, scratch layout & CUDA Graph preparation
│   ├── fp4_moe_low_lat.cu     # Resident low-latency path (T <= 8)
│   ├── fp4_moe_high_t.cu      # High-T B1->FP8 & BF16 WGMMA path (T >= 512)
│   ├── fp4_moe_pack.cu        # Load-time B1 weight packing & routing/quant prep
│   └── fp4_experts/           # SM90a W4A8 / B1->FP8 / B1->BF16 expert kernel templates
└── spec/                   # Speculative decoding sampling, Markov draft & NVLink head exchange
```

## Contributing kernels

### Programmatic Dependent Launch (PDL)

Review the producer and consumer launch sites together. Enable
`PDL_TRIGGER` only when the dependent consumer executes `pdl_wait()` before
its first dependent read. Check every dispatch branch, including short inputs,
empty tiles and early exits. Keep the producer trigger reachable on all
participating paths. If a branch has no matching wait, disable PDL for that pair
and preserve stream ordering.

After `griddepcontrol.wait`, load producer outputs with coherent `ld.global`
and an inline-assembly `"memory"` clobber to prevent compiler reordering.
`__ldg` and `ld.global.nc` can return stale values through the non-coherent
read-only cache. Inspect generated instructions when changing load helpers.
Compare repeated launches with and without PDL on Hopper, including partial
tiles and back-to-back batches with distinct inputs.

### CUDA Graph capture and replay

Size scratch space for each supported bucket before capture. Prepare plans,
handles and communication buffers during warmup. Pass caller-owned
`shared_scratch` or use preallocated storage with stable addresses through the
last replay. Keep overlapping tickets in disjoint storage until retirement.

Keep device allocation, host synchronization and lazy initialization out of
capture and the replay path. Record cross-stream dependencies with events.
Test eager execution, capture and repeated replay with changing input contents
at fixed addresses. Check output parity and confirm that replay does not
allocate, recapture or wait on the host.

## Building (Hopper `sm_90a`)

The release build enables all modules. For focused builds,
`KEEL_DEEPSEEK_V41_ENABLE_SPEC=ON` requires `KEEL_DEEPSEEK_V41_ENABLE_LM_HEAD=ON`.
The sampling bindings use the LM head row-max cache. Set `KEEL_DEEPSEEK_V41_OUTPUT_DIR` to the target model package directory for an
installed environment, and provide the Torch and CUDA library directories
through `LD_LIBRARY_PATH` when loading the extension.

```bash
TORCH_PREFIX="$("$PY" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake -S vllm/keel/models/deepseek_v41/csrc -B /tmp/build_keel_deepseek_v41 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PY" \
  -DCMAKE_PREFIX_PATH="$TORCH_PREFIX" \
  -DCMAKE_CUDA_ARCHITECTURES=90a
ninja -C /tmp/build_keel_deepseek_v41 -j48
```
