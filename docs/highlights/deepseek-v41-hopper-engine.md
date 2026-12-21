# DeepSeek-V4.1 Hopper (`sm_90a`) Engine: Native NVFP4 & Low-Level Kernel Craft

Achieving **1,200+ tokens/s on H200 TP8 in coding workloads** requires more
than a single fast attention or GEMM kernel—at sub-millisecond per-token
decode latencies, every memory layout choice, NVLink collective launch, Python
GC pause, and weight-loading bottleneck directly impacts either roofline
bandwidth or tail latency.

Keel's DeepSeek-V4.1 engine
([`engines/vllm/keel/models/deepseek_v41/`](../../engines/vllm/keel/models/deepseek_v41/))
pairs an 8-subsystem custom SM90a C++20/CUDA operator library (`_C.so`) with
zero-bubble host/TP orchestration. Below are the key low-level techniques that
close the gap to Hopper hardware limits.

## 1. Native NVFP4 KV cache & MoE weights on Hopper via staggered `B1` bit-packing

Hopper (`sm_90a`) has no native FP4 tensor-core instruction—only hardware
FP8→FP16 converters (`cvt.rn.f16x2.e4m3x2`). Naive nibble-packed 4-bit storage
requires heavy bit-twiddling per element to unpack into registers, turning
decode attention and MoE into ALU-bound kernels.

Keel introduces **Planar NVFP4 `B1` staggered bit-packing**
([`csrc/common/kv_format.cuh`](../../engines/vllm/keel/models/deepseek_v41/csrc/common/kv_format.cuh)
and [`csrc/moe/fp4_moe_pack.cu`](../../engines/vllm/keel/models/deepseek_v41/csrc/moe/fp4_moe_pack.cu)):

- **Half the KV HBM footprint**: Each 512-channel MLA latent row packs into 64
  32-bit data words (`256 B`) plus 32 E4M3 group scales (`32 B`, group size 16,
  with nonzero floor `6.0 / 512.0` to keep all-zero groups well-conditioned)—
  cutting long-range KV cache memory roughly **in half** versus FP8.
- **Byte-local staggered interleaving (`codec::B1`)**: Instead of placing two
  4-bit E2M1 codes in adjacent nibbles, byte `j` of each 32-bit word places:
  - `slot j` directly at `sign = bit 7, magnitude = bits 4..2` (already in
    exact hardware E4M3 bit positions!), and
  - `slot 4 + j` into the unused gaps at `sign = bit 5, e1 = bit 6, e0 = bit 1, m = bit 0`.
- **5 integer ops to unpack 8 NVFP4 values**: Decoding all 8 elements of a
  32-bit word into four `f16x2` registers takes just two masked bit-extracts
  and four hardware `cvt.rn.f16x2.e4m3x2` instructions (exact scaling $2^{-6}$):
  ```cpp
  r0 = w & 0x9c9c9c9cu;
  r1 = ((w << 2) & 0x8c8c8c8cu) | ((w >> 2) & 0x10101010u);
  // Four hardware cvt.rn.f16x2.e4m3x2 read r0.lo, r0.hi, r1.lo, r1.hi
  ```
- **Dual-pipe (`Mix::fma`) instruction scheduling**: Because `cvt` and scale
  multiplies leave the integer FMA pipe idle, Keel can selectively emit shifts
  and right-shift merges as `IMAD` / `IMAD.HI` (`mad.lo.u32` / `mad.hi.u32`)
  to balance ALU and FMA pipe pressure.

## 2. Swap-AB register-direct Sparse MLA (`SwapRD` / `SwapS16` / `SwapMR`)

To turn the 2× KV memory reduction into real attention bandwidth speedup,
Keel's [`sparse_mla_swap_rd.cuh`](../../engines/vllm/keel/models/deepseek_v41/csrc/mla/sparse_mla_swap_rd.cuh)
avoids ever materializing decompressed FP16 KV tiles in shared memory:

- **Swap-AB WGMMA orientation**: Places keys along the WGMMA `M` dimension (64
  per tile) and heads along `N`, decoding `K` and `V^T` A-fragments **directly
  from raw NVFP4 `B1` records in SMEM into registers** via `codec::B1`, while
  `Q^T` and `P^T` act as B descriptors.
- **Warp-group specialization & Split-KV epilogue fusion**: One producer
  warpgroup gathers raw records via bulk copies / 16B `cp.async`; consumer
  warpgroups alternate tiles and split the 512 channels, merging Split-KV
  partials on the last CTA to arrive (`E3`) and fusing inverse RoPE +
  activation quantization straight into the downstream `wo_a` layout.
- **`ptxas` WGMMA pipeline hygiene**: Explicitly ensures no WGMMA group stays
  in flight across a loop back-edge, avoiding a known `ptxas` codegen hazard
  that serializes every WGMMA in the function.

## 3. Hierarchical Page-Envelope coarse-to-fine Lightning Indexer pruning

At 128K–256K+ context lengths, even MXFP4 full-scan sparse indexing becomes a
major cost. [`indexer_page_envelope.h`](../../engines/vllm/keel/models/deepseek_v41/csrc/indexer/indexer_page_envelope.h)
adds a workspace-resident bounding-box accelerator without modifying the shared
Keel `index_k` pool layout:

- Each physical KV page maintains a 256-byte E4M3FN envelope (`mid_q[128]`,
  `rad_q[128]`, `mid_scale`, `rad_scale`) plus `env_valid` where `rad_q` is
  **rounded strictly upward**, guaranteeing
  $\text{mid}_d - \text{rad}_d \le k_{j,d} \le \text{mid}_d + \text{rad}_d$
  for every row $j$ and channel $d$.
- Supports **Mode 1 (`kEnvelopeModeStrict`)**—100% mathematically lossless
  upper-bound pruning—and **Mode 2 (`kEnvelopeModeTopM`)** coarse-to-fine
  pruning that always preserves the newest local pages and invalid/partial
  pages, with batch envelope rebuild right after P→D handoff/restore.

## 4. Custom Verify/MTP kernels, PDL, pinned draft ring & single-RTT NVLink TP

To keep speculative decode bubbles `<5%` inside static CUDA Graphs:

- **Single-RTT NVLink TP sampling & bulk Top-K (`SampleExchange`)**:
  [`sample_exchange.h`](../../engines/vllm/keel/models/deepseek_v41/csrc/spec/sample_exchange.h)
  replaces host-launched NCCL collectives in the sampling/Verify loop with an
  IPC/P2P NVLink arena baked directly into CUDA Graphs, computing global
  log-sum-exp, chosen-token logprobs, and up to `top_k <= 128` candidates
  across TP ranks in a **single NVLink round-trip** (resolving emitted Verify
  rows on device from `accepted_counts` and `next_tokens` before the single
  D2H sync).
- **Custom mHC NVLink TP exchange + `WaitFaultPage` sticky-error diagnostics**:
  `csrc/mhc/` implements Oneshot Lamport, Two-Step Exchange, and NVLS multicast
  directly inside graphs. Every spin-wait arena maps a 4 KiB
  `cudaHostAllocMapped | cudaHostAllocPortable`
  [`WaitFaultPage`](../../engines/vllm/keel/models/deepseek_v41/csrc/common/mhc_wait.h):
  if any peer stalls and triggers a device trap, the exact
  `(tag, rank, cta, thread, peer, slot, waited_ns)` record remains readable in
  host memory even after a sticky CUDA error!
- **Programmatic Dependent Launch (PDL) & `< 2 µs` ring-indexed pinned draft publish**:
  Producer/consumer kernel pairs overlap via Hopper `griddepcontrol`
  (enforcing coherent `ld.global` + `"memory"` clobber after `pdl_wait` to
  avoid stale read-only cache loads). Inside the Draft CUDA Graph itself,
  [`publish_draft_ready_ring`](../../engines/vllm/keel/models/deepseek_v41/csrc/spec/sample_markov.h)
  resolves the ping-pong slot index on device, copies draft tokens into a
  UVA-mapped pinned host ring, issues `__threadfence_system()` +
  `st.release.sys.global.u64`, and launches downstream kernels via PDL—no
  recapture, no CUDA event sync.

## 5. Additional engine-side craft that eliminates hidden overhead

| Technique | Location | What it eliminates |
| --- | --- | --- |
| **Three-regime native FP4 MoE + dual-half `Dyn256`/`Dyn192` & Stage-1 TBO** | `csrc/moe/fp4_moe_dispatch.cu`, `fp4_moe_low_lat.cu`, `fp4_moe_high_t.cu`, `fp4_experts/experts_high_t_fp8.cuh` | Dispatches specialized SM90a kernels for low-latency (`T <= 8`), MXFP8 block (`G8`), and high-T (`B1→FP8`/`BF16` WGMMA) regimes with BF16 routed slots (`T >= 160`) and Stage-1 Two-Batch Overlap (TBO). At high token counts, dual-half `W13Dyn256Cfg` (`BM_MAX ∈ {192, 256}`) and `W2Dyn192Cfg` (`BM_MAX = 192`, `kSubG = 6`, `STAGES = 4`) reuse each decoded `B1` weight tile across two half-tiles (`acc0`, `acc1`), cutting `B1` LUT decodes and weight TMA up to 2× within the 227 KiB SMEM budget with zero register spills. |
| **TP8 single-stream GPU replay & `B=1` Verify critical path** | `csrc/engram/record272_lookup.cpp`, `csrc/kv_ops/step_state_ops.cu`, `spec_verify.py`, `fused_spec_engram.py`, `mhc.py` | Keeps low-T (`T <= 64`) mHC on single-stream contiguous FP32 to avoid dual DRAM row-buffer contention with concurrent FFN. On the `B=1` Verify hot path, `_b1_verify_cache` skips per-step Python dispatch checks, `engram_record272_submit_b1_async` runs zero-GIL C++20 Record272 lookups directly from pinned/device draft tokens, and `commit_verify_engram_lookback` shifts committed tokens into `workspace.engram_lookback` on device inside the Verify graph without waiting for host D2H. |
| **1-pass `32×32 UE8M0 → 32×128` E4M3 alignment** | `csrc/attn_proj/attn_proj_k5.cu` | Aligns four 32-element `UE8M0` weight sub-blocks to a 128-element K-block in one coalesced 128B pass with zero SMEM, zero `__syncthreads()`, and a 10 MiB static L2-resident scratch (100% CUDA-Graph safe). |
| **Multi-layer DSpark DraftSeed & Engram edge fusion** | `csrc/lm_head/edge_ops.cu` | Fuses 3-layer DSpark DraftSeed (`RMSNorm + GPT-J RoPE + MXFP8 quant + planar SWA ring insert`) into **1 kernel** (replacing 6 kernels and 3 temporary allocations per step), and fuses Engram FP8+UE8M0 dequant + row gather + zero-padding directly into static graph buffers. |
| **Async Vision stream & decoupled Stage-2 CUDA Graph ceilings** | `vision.py`, `stage2_graph.py`, `vllm-cache-and-handoff.md` | Launches packed ViT/Aligner encoding on a dedicated `_vision_stream` (`async_stream=True`) with per-batch completion events and deferred cache publication to overlap multimodal work with text execution. Captures Late trunk + DraftSeed suffix into static Prefill CUDA Graphs (`B <= 64`, default `T <= 512`, opt-in up to `4096`) while decoupling `KEEL_DEEPSEEK_V41_PREFILL_TRUNK_CUDA_GRAPH_MAX_T` and `KEEL_DEEPSEEK_V41_STAGE2_PRECAPTURE_MAX_T` from `KEEL_DEEPSEEK_V41_STAGE2_CUDA_GRAPH_MAX_T` so raising Stage-2 coverage neither bloats whole-trunk graph slab memory nor stalls startup capture; mismatched Prefill SWA batches split into length-similar runs. |
| **Pipelined `mmap` + ping-pong pinned H2D fast loader** | [`fast_loader.py`](../../engines/vllm/keel/models/deepseek_v41/fast_loader.py) | Replaces ~94,000 tiny single-threaded unpinned synchronous H2D expert copies with `mmap` + `MADV_WILLNEED` lookahead, GIL-free parallel NumPy TP slicing, a 2-slot ping-pong pinned host staging buffer, and an overlapped non-blocking CUDA copy stream. |
| **Two-lane SWMR SHM TP + in-process rank 0 + C IPC** | `tp_worker.py`, `ipc/_fast_ipc.c` | Folds rank 0 into the coordinator process, broadcasts steps over lock-free SWMR shared memory with SHA-256 follower reply attestation, and encodes/decodes IPC rings in compiled C. |
| **TP-coordinated Idle GC (`WorkerGC`)** | [`worker_gc.py`](../../engines/vllm/keel/runtime/worker_gc.py) | Freezes the static Python heap once after model preparation, disables automatic cyclic GC on the hot path, and runs full GC only at coordinated drained idle boundaries across all TP ranks—eradicating Python GC tail-latency spikes across TP8. |
| **Request-free runtime failure diagnostics** | [`diagnostics.py`](../../engines/vllm/keel/runtime/diagnostics.py) | `emit_failure_diagnostic` writes single-line JSON telemetry to stderr on step or CUDA Graph failures—recording verified `CudaGraphError (cuda_api, cuda_code)`, safe `[filename, lineno, funcname]` frames without locals or prompt data, stale-safe CUDA memory samples, `vmm_tag_stats`, captured/instantiated graph counts, and secondary `cleanup_errors` without ever masking the primary exception. |

## Related code & documentation

- [DeepSeek-V4.1 Hopper Engine](../engines/deepseek-v41-engine.md) · [SM90a Native Extension README](../../engines/vllm/keel/models/deepseek_v41/csrc/README.md)
- [vLLM Worker Runtime](../engines/vllm-runtime.md) · [vLLM Cache Arenas & Handoff](../engines/vllm-cache-and-handoff.md)
- [Hybrid Speculative Decoding & Depth-2 Pipelining](hybrid-speculative-decoding.md)
