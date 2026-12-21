#pragma once

#include "common/keel_deepseek_v41_contract.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace keel_deepseek_v41::attn_proj {

inline constexpr int kMaxSmallT = 32;
inline constexpr int kWarpSize = 32;
inline constexpr int kPooledScratchMaxT = 16384;
inline constexpr int kMaxScratchDevices = 16;

// Runtime toggle for 2x1 TMA Cluster Multicast on High-T (T >= 4096) dense projections.
// Supports global KEEL_DEEPSEEK_V41_ATTN_PROJ_MCAST_A=0|1 and per-op override (e.g. KEEL_DEEPSEEK_V41_MCAST_K5).
// Opt-in 2x1 cluster TMA-multicast-A toggle (default OFF because A is L2-hot
// at T <= 16384 and the 2x1 cluster overhead reduces throughput; enable via KEEL_DEEPSEEK_V41_ATTN_PROJ_MCAST_A=1
// or per-op KEEL_DEEPSEEK_V41_MCAST_{K5,WQB,WO_A,WO_B}=1).
inline bool attn_proj_mcast_a_enabled(const char* op_env, bool default_on = false) {
    if (op_env != nullptr) {
        if (const char* v = std::getenv(op_env); v != nullptr && v[0] != '\0') {
            return std::atoi(v) != 0;
        }
    }
    if (const char* g = std::getenv("KEEL_DEEPSEEK_V41_ATTN_PROJ_MCAST_A"); g != nullptr && g[0] != '\0') {
        return std::atoi(g) != 0;
    }
    return default_on;
}

// Per-device reusable scratch pool for High-T (512 < T <= 16384) FP8 activations & scales.
// Respects CUDA Graph pointer-stability rules:
// - Never caches or grows allocations during CUDA stream capture.
// - Retires previous allocations rather than freeing immediately on growth.
// - Guards against cross-stream aliasing by binding to the first primary stream per device.
struct AttnProjScratchSlot {
    std::mutex mu;
    bool primary_stream_bound = false;
    cudaStream_t primary_stream = nullptr;
    at::Tensor buf;
    std::vector<at::Tensor> retired;
    std::size_t cap_bytes = 0;
};

struct StaticScratchOwner {
    std::mutex mu;
    bool bound = false;
    cudaStream_t primary_stream = nullptr;
};

inline bool allow_static_scratch_for_stream(StaticScratchOwner& owner, cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    const std::lock_guard<std::mutex> lock(owner.mu);
    if (!owner.bound) {
        owner.primary_stream = stream;
        owner.bound = true;
        return true;
    }
    return owner.primary_stream == stream;
}

inline int apply_tbo_reserve_sms_cap(int eff_cap, int kClusterX, int ctas_per_sm = 1) {
    const int res = keel_deepseek_v41::get_tbo_reserve_sms();
    if (res <= 0) return eff_cap;
    const int drop = (res * ctas_per_sm + kClusterX - 1) / kClusterX;
    const int min_units = std::max(1, 16 / kClusterX);
    return std::max(min_units, eff_cap - drop);
}

struct RopeCacheArg {
    const float* ptr = nullptr;
    std::int64_t rows = 0;

    __host__ __device__ constexpr RopeCacheArg() = default;
    __host__ __device__ constexpr RopeCacheArg(std::nullptr_t) : ptr(nullptr), rows(0) {}
    __host__ __device__ constexpr RopeCacheArg(const float* p, std::int64_t r) : ptr(p), rows(r) {}
};

inline std::size_t align_up_size(std::size_t n, std::size_t a) {
    return (n + a - 1u) & ~(a - 1u);
}

inline void alloc_or_reuse_fp8_scratch(
    std::array<AttnProjScratchSlot, kMaxScratchDevices>& pool,
    int device,
    int T,
    int K,
    int T_aligned,
    int max_k,
    cudaStream_t stream,
    const at::TensorOptions& opts,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out,
    at::Tensor& fp8_owner_out,
    at::Tensor& scales_owner_out) {
    const std::size_t fp8_bytes = align_up_size(
        static_cast<std::size_t>(T) * static_cast<std::size_t>(K), 256u);
    const std::size_t sc_bytes = align_up_size(
        static_cast<std::size_t>(K / 128) * static_cast<std::size_t>(T_aligned) * sizeof(std::uint32_t), 256u);
    const std::size_t need_bytes = fp8_bytes + sc_bytes;

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
         cap_status != cudaStreamCaptureStatusNone);

    bool use_pool = (!is_capturing && device >= 0 && device < kMaxScratchDevices &&
                     T <= kPooledScratchMaxT && T_aligned <= kPooledScratchMaxT && K <= max_k);
    if (use_pool) {
        auto& st = pool[device];
        const std::lock_guard<std::mutex> lock(st.mu);
        if (!st.primary_stream_bound) {
            st.primary_stream = stream;
            st.primary_stream_bound = true;
        } else if (st.primary_stream != stream) {
            use_pool = false;
        }
        if (use_pool) {
            if (st.cap_bytes < need_bytes || !st.buf.defined()) {
                if (st.buf.defined()) {
                    st.retired.push_back(std::move(st.buf));
                }
                st.buf = at::empty({static_cast<std::int64_t>(need_bytes)}, opts.dtype(at::kByte));
                st.cap_bytes = need_bytes;
            }
            auto* base = st.buf.data_ptr<std::uint8_t>();
            fp8_out = base;
            scales_out = reinterpret_cast<std::uint32_t*>(base + fp8_bytes);
            fp8_owner_out = at::Tensor();
            scales_owner_out = at::Tensor();
            return;
        }
    }

    fp8_owner_out = at::empty({T, K}, opts.dtype(at::kByte));
    scales_owner_out = at::empty({K / 128, T_aligned}, opts.dtype(at::kInt));
    fp8_out = reinterpret_cast<std::uint8_t*>(fp8_owner_out.data_ptr());
    scales_out = reinterpret_cast<std::uint32_t*>(scales_owner_out.data_ptr());
}

struct CaptureFp8Buf {
    std::uint8_t* ptr = nullptr;
    std::size_t bytes = 0;
    std::uintptr_t stream_key = 0;
};

struct CaptureFp8PoolState {
    std::mutex mu;
    std::unordered_map<unsigned long long, std::vector<CaptureFp8Buf>> active_by_cap;
    std::vector<CaptureFp8Buf> free_list;
};

struct CaptureFp8ReleaseToken {
    CaptureFp8PoolState* pool;
    unsigned long long cap_id;
};

inline void CUDART_CB capture_fp8_release_cb(void* user_data) {
    auto* tok = static_cast<CaptureFp8ReleaseToken*>(user_data);
    if (tok == nullptr) return;
    CaptureFp8PoolState* pool = tok->pool;
    const unsigned long long cid = tok->cap_id;
    delete tok;
    if (pool == nullptr) return;
    const std::lock_guard<std::mutex> lock(pool->mu);
    auto it = pool->active_by_cap.find(cid);
    if (it != pool->active_by_cap.end()) {
        for (auto b : it->second) {
            b.stream_key = 0;
            pool->free_list.push_back(b);
        }
        pool->active_by_cap.erase(it);
    }
}

// Allocate per-(graph-capture, stream) FP8 handoff scratch outside PyTorch's
// CUDACachingAllocator graph pool, tied to the captured graph's lifetime via
// cudaGraphRetainUserObject so standalone captures never leak graph-pool blocks
// and concurrent forked-stream or multi-graph replays never alias.
inline bool acquire_capture_fp8_scratch(
    std::array<CaptureFp8PoolState, kMaxScratchDevices>& pools,
    int device,
    int T,
    int K,
    int T_aligned,
    cudaStream_t stream,
    std::uint8_t*& fp8_out,
    std::uint32_t*& scales_out) {
    if (device < 0 || device >= kMaxScratchDevices) return false;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    cudaGraph_t cap_graph = nullptr;
    if (cudaStreamGetCaptureInfo(stream, &cap_status, &cap_id, &cap_graph) != cudaSuccess ||
        cap_status != cudaStreamCaptureStatusActive || cap_graph == nullptr) {
        return false;
    }
    const std::size_t fp8_bytes = align_up_size(
        static_cast<std::size_t>(T) * static_cast<std::size_t>(K), 256u);
    const std::size_t sc_bytes = align_up_size(
        static_cast<std::size_t>(K / 128) * static_cast<std::size_t>(T_aligned) * sizeof(std::uint32_t), 256u);
    const std::size_t need_bytes = fp8_bytes + sc_bytes;
    const std::uintptr_t skey = reinterpret_cast<std::uintptr_t>(stream);

    auto& st = pools[device];
    bool need_attach = false;
    bool has_cand = false;
    CaptureFp8Buf cand{};
    {
        const std::lock_guard<std::mutex> lock(st.mu);
        auto it = st.active_by_cap.find(cap_id);
        if (it != st.active_by_cap.end()) {
            for (const auto& b : it->second) {
                if (b.stream_key == skey && b.bytes >= need_bytes) {
                    fp8_out = b.ptr;
                    scales_out = reinterpret_cast<std::uint32_t*>(b.ptr + fp8_bytes);
                    return true;
                }
            }
        } else {
            need_attach = true;
        }
        std::size_t best_idx = st.free_list.size();
        for (std::size_t i = 0; i < st.free_list.size(); ++i) {
            if (st.free_list[i].bytes >= need_bytes &&
                (best_idx == st.free_list.size() ||
                 st.free_list[i].bytes < st.free_list[best_idx].bytes)) {
                best_idx = i;
            }
        }
        if (best_idx < st.free_list.size()) {
            cand = st.free_list[best_idx];
            st.free_list[best_idx] = st.free_list.back();
            st.free_list.pop_back();
            has_cand = true;
        }
    }
    if (!has_cand) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) return false;
        void* raw = nullptr;
        const cudaError_t merr = cudaMalloc(&raw, need_bytes);
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (merr != cudaSuccess || raw == nullptr) return false;
        cand = CaptureFp8Buf{static_cast<std::uint8_t*>(raw), need_bytes, 0};
    }
    if (need_attach) {
        auto* tok = new CaptureFp8ReleaseToken{&st, cap_id};
        cudaUserObject_t uo = nullptr;
        if (cudaUserObjectCreate(&uo, tok, capture_fp8_release_cb, 1u, cudaUserObjectNoDestructorSync) != cudaSuccess) {
            delete tok;
            const std::lock_guard<std::mutex> lock(st.mu);
            cand.stream_key = 0;
            st.free_list.push_back(cand);
            return false;
        }
        if (cudaGraphRetainUserObject(cap_graph, uo, 1u, cudaGraphUserObjectMove) != cudaSuccess) {
            tok->pool = nullptr;
            (void)cudaUserObjectRelease(uo, 1u);
            const std::lock_guard<std::mutex> lock(st.mu);
            cand.stream_key = 0;
            st.free_list.push_back(cand);
            return false;
        }
    }
    {
        const std::lock_guard<std::mutex> lock(st.mu);
        cand.stream_key = skey;
        st.active_by_cap[cap_id].push_back(cand);
    }
    fp8_out = cand.ptr;
    scales_out = reinterpret_cast<std::uint32_t*>(cand.ptr + fp8_bytes);
    return true;
}

// Unified descriptor for block-quantized FP8 weight scales.
// Supports UE8M0 (uint8 / float8_e8m0fnu) and FP32 scales across block_n in
// {1, 32, 128} and block_k in {32, 128} using shift indexing.
struct ScaleDesc {
    const void* ptr;
    int stride_n;  // K / block_k (or N / 32 when is_transposed_k128 == true)
    int bn_shift;  // 0 (1), 5 (32), or 7 (128)
    int bk_shift;  // 5 (32) or 7 (128)
    bool is_transposed_k128 = false;
};

// Per-TU device workspace pointers passed as kernel arguments so translation
// units compile in parallel without relocatable device code (-rdc).
struct ScratchPtrs {
    float* splitk_buf;
    std::uint32_t* splitk_counters;
    float* k5_sq_partials;
    std::uint32_t* k5_norm_counters;
};

__device__ __forceinline__ float decode_e8m0(std::uint8_t scale) {
    return scale == 0 ? 0x1p-127f : __uint_as_float(static_cast<std::uint32_t>(scale) << 23);
}

template <bool IS_E8M0>
__device__ __forceinline__ float load_weight_scale(const ScaleDesc& sd, int n, int k) {
    if constexpr (IS_E8M0) {
        const int idx = (n >> sd.bn_shift) * sd.stride_n + (k >> sd.bk_shift);
        return decode_e8m0(__ldg(static_cast<const std::uint8_t*>(sd.ptr) + idx));
    } else {
        const int idx = sd.is_transposed_k128
            ? ((k >> 7) * sd.stride_n + (n >> 5))
            : ((n >> sd.bn_shift) * sd.stride_n + (k >> sd.bk_shift));
        return __ldg(static_cast<const float*>(sd.ptr) + idx);
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t bits) {
    return __uint_as_float(static_cast<std::uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf16_low_to_f32(std::uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_high_to_f32(std::uint32_t pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const std::uint16_t*>(&b);
}

__device__ __forceinline__ std::uint32_t f32x2_to_bf16x2_bits(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

// Pure (non-volatile) exact E4M3 -> FP32x2 conversion so ptxas freely overlaps loads & FMAs.
__device__ __forceinline__ float2 cvt_e4m3x2_to_f32x2(std::uint16_t fp8x2) {
    std::uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Pure (non-volatile) exact E4M3 -> BF16x2 conversion.
__device__ __forceinline__ std::uint32_t cvt_e4m3x2_to_bf16x2(std::uint16_t fp8x2) {
    std::uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const __nv_bfloat162 bf2 = __float22bfloat162_rn(f2);
    return *reinterpret_cast<const std::uint32_t*>(&bf2);
}

// Exact MXFP8 UE8M0 scale encoding from group amax: smallest power of two >= max(amax, 1e-4) / 448.
__device__ __forceinline__ std::uint8_t encode_mxfp8_e8m0(float amax, float& inv_scale) {
    const float clamped = fmaxf(amax, 1e-4f);
    const float ratio = clamped * (1.0f / 448.0f);
    const std::uint32_t bits = __float_as_uint(ratio);
    int exp_u = static_cast<int>((bits + 0x007fffffu) >> 23);
    exp_u = exp_u < 1 ? 1 : (exp_u > 253 ? 253 : exp_u);
    inv_scale = __uint_as_float(static_cast<std::uint32_t>(254 - exp_u) << 23);
    return static_cast<std::uint8_t>(exp_u);
}

// Convert (lo, hi) FP32 values to packed E4M3x2 (lo in bits 7:0, hi in bits 15:8).
__device__ __forceinline__ std::uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    std::uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ std::uint32_t cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    const std::uint16_t p0 = cvt_f32x2_to_e4m3x2(v0, v1);
    const std::uint16_t p1 = cvt_f32x2_to_e4m3x2(v2, v3);
    return static_cast<std::uint32_t>(p0) | (static_cast<std::uint32_t>(p1) << 16);
}

// Exact FP16x2 representation of 2^(-d) for d >= 1 (normal for 1..14, subnormal for 15..24, 0 for >=25).
__device__ __forceinline__ std::uint32_t make_fp16x2_pow2_neg(int d) {
    const std::uint32_t h = (d < 15)
        ? (static_cast<std::uint32_t>(15 - d) << 10)
        : ((d < 25) ? (0x0200u >> (d - 15)) : 0u);
    return h | (h << 16);
}

// Hardware-exact power-of-2 downscaling of 4 packed E4M3 values using SM90a F16x2 conversions.
__device__ __forceinline__ std::uint32_t rescale_e4m3x4_pow2(std::uint32_t w4, std::uint32_t hmult2) {
    const std::uint16_t lo_in = static_cast<std::uint16_t>(w4);
    const std::uint16_t hi_in = static_cast<std::uint16_t>(w4 >> 16);
    std::uint32_t h_lo, h_hi;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_lo) : "h"(lo_in));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_hi) : "h"(hi_in));
    const __half2 hm = *reinterpret_cast<const __half2*>(&hmult2);
    const __half2 p_lo = __hmul2(*reinterpret_cast<const __half2*>(&h_lo), hm);
    const __half2 p_hi = __hmul2(*reinterpret_cast<const __half2*>(&h_hi), hm);
    std::uint16_t lo_out, hi_out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo_out) : "r"(*reinterpret_cast<const std::uint32_t*>(&p_lo)));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi_out) : "r"(*reinterpret_cast<const std::uint32_t*>(&p_hi)));
    return static_cast<std::uint32_t>(lo_out) | (static_cast<std::uint32_t>(hi_out) << 16);
}

// SM90a Programmatic Dependent Launch (PDL) primitives.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ std::uint32_t smem_u32(const void* ptr) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(ptr));
}

// Hopper 128-byte swizzle address for 128-byte-wide rows (8 chunks of 16 B).
__device__ __forceinline__ int swizzle_128b(int row, int col_byte) {
    return row * 128 + (col_byte ^ ((row & 7) << 4));
}

// Hopper WGMMA shared-memory descriptor for K-major 128-byte swizzled tiles.
__device__ __forceinline__ std::uint32_t make_wgmma_desc_lo_128b(const void* tile) {
    return ((smem_u32(tile) & 0x3ffffu) >> 4) | (1u << 16);
}

__device__ __forceinline__ std::uint64_t make_wgmma_desc_from_lo_128b(std::uint32_t desc_lo) {
    return static_cast<std::uint64_t>(desc_lo) | (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ std::uint64_t make_wgmma_desc_128b(const void* tile) {
    return make_wgmma_desc_from_lo_128b(make_wgmma_desc_lo_128b(tile));
}

__device__ __forceinline__ void wgmma_fence_operand(float& reg) {
    asm volatile("" : "+f"(reg) :: "memory");
}

template <int N_ELEMS>
__device__ __forceinline__ void wgmma_fence_operands(float (&regs)[N_ELEMS]) {
#pragma unroll
    for (int i = 0; i < N_ELEMS; ++i) {
        wgmma_fence_operand(regs[i]);
    }
}

__device__ __forceinline__ void mbarrier_init_cta(std::uint64_t* bar, std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(arrivals) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx_cta(std::uint64_t* bar, std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_cta(std::uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity_cta(std::uint64_t* bar, std::uint32_t parity) {
    asm volatile(
        "{ .reg .pred p; "
        "MBW%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; "
        "@!p bra MBW%=; }"
        :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d_cta(
    void* dst, const CUtensorMap* map, std::uint64_t* bar, int col, int row) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_u32(dst)), "l"(map), "r"(col), "r"(row), "r"(smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ void tma_bulk_1d_cta(
    void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ std::uint32_t cluster_cta_rank() {
    std::uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}

__device__ __forceinline__ void cluster_arrive_wait() {
    asm volatile(
        "barrier.cluster.arrive.aligned;\n"
        "barrier.cluster.wait.aligned;"
        ::: "memory");
}

__device__ __forceinline__ std::uint32_t mapa_shared_cluster(
    std::uint32_t smem_addr, std::uint32_t peer_rank) {
    std::uint32_t peer_addr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;"
                 : "=r"(peer_addr) : "r"(smem_addr), "r"(peer_rank));
    return peer_addr;
}

__device__ __forceinline__ void mbarrier_arrive_cluster(
    std::uint64_t* bar, std::uint32_t peer_rank) {
    const std::uint32_t peer_bar = mapa_shared_cluster(smem_u32(bar), peer_rank);
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(peer_bar) : "memory");
}

__device__ __forceinline__ void tma_load_2d_multicast(
    void* dst, const CUtensorMap* map, std::uint64_t* bar, int col, int row, std::uint16_t cta_mask) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(smem_u32(dst)), "l"(map), "r"(col), "r"(row), "r"(smem_u32(bar)), "h"(cta_mask)
        : "memory");
}

__device__ __forceinline__ void tma_bulk_1d_multicast(
    void* dst, const void* src, std::uint32_t bytes, std::uint64_t* bar, std::uint16_t cta_mask) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"(cta_mask)
        : "memory");
}

template <int REGS>
__device__ __forceinline__ void setmaxnreg_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(REGS));
}

template <int REGS>
__device__ __forceinline__ void setmaxnreg_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(REGS));
}

// ---------------------------------------------------------------------------
// SM90a Hopper QGMMA.E4M3 SMEM x SMEM instructions (overwrite mode, scale_d=0).
// Paired with wgmma_fence_operands() and intra-chunk waits, "+f" preserves
// clean register-live ranges across back-to-back async QGMMA groups.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void wgmma_e4m3_overwrite_8(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[4]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3}, %4, %5, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_overwrite_16(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[8]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_overwrite_32(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[16]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_overwrite_64(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[32]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_overwrite_128(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[64]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_acc_64(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[32]) {
    asm volatile(
        "{ .reg .pred p; setp.eq.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

__device__ __forceinline__ void wgmma_e4m3_acc_128(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[64]) {
    asm volatile(
        "{ .reg .pred p; setp.eq.b32 p, 0, 0;"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15]),
          "+f"(c[16]), "+f"(c[17]), "+f"(c[18]), "+f"(c[19]),
          "+f"(c[20]), "+f"(c[21]), "+f"(c[22]), "+f"(c[23]),
          "+f"(c[24]), "+f"(c[25]), "+f"(c[26]), "+f"(c[27]),
          "+f"(c[28]), "+f"(c[29]), "+f"(c[30]), "+f"(c[31]),
          "+f"(c[32]), "+f"(c[33]), "+f"(c[34]), "+f"(c[35]),
          "+f"(c[36]), "+f"(c[37]), "+f"(c[38]), "+f"(c[39]),
          "+f"(c[40]), "+f"(c[41]), "+f"(c[42]), "+f"(c[43]),
          "+f"(c[44]), "+f"(c[45]), "+f"(c[46]), "+f"(c[47]),
          "+f"(c[48]), "+f"(c[49]), "+f"(c[50]), "+f"(c[51]),
          "+f"(c[52]), "+f"(c[53]), "+f"(c[54]), "+f"(c[55]),
          "+f"(c[56]), "+f"(c[57]), "+f"(c[58]), "+f"(c[59]),
          "+f"(c[60]), "+f"(c[61]), "+f"(c[62]), "+f"(c[63])
        : "l"(a_desc), "l"(b_desc)
        : "memory");
}

template <int N_MMA>
__device__ __forceinline__ void wgmma_e4m3_acc(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[N_MMA / 2]) {
    if constexpr (N_MMA == 64) {
        wgmma_e4m3_acc_64(a_desc, b_desc, c);
    } else {
        static_assert(N_MMA == 128);
        wgmma_e4m3_acc_128(a_desc, b_desc, c);
    }
}

template <int N_MMA>
__device__ __forceinline__ void wgmma_e4m3_overwrite(
    std::uint64_t a_desc, std::uint64_t b_desc, float (&c)[N_MMA / 2]) {
    if constexpr (N_MMA == 8) {
        wgmma_e4m3_overwrite_8(a_desc, b_desc, c);
    } else if constexpr (N_MMA == 16) {
        wgmma_e4m3_overwrite_16(a_desc, b_desc, c);
    } else if constexpr (N_MMA == 32) {
        wgmma_e4m3_overwrite_32(a_desc, b_desc, c);
    } else if constexpr (N_MMA == 64) {
        wgmma_e4m3_overwrite_64(a_desc, b_desc, c);
    } else {
        static_assert(N_MMA == 128);
        wgmma_e4m3_overwrite_128(a_desc, b_desc, c);
    }
}

// Register-sourced A, SMEM-sourced B Hopper WGMMA (m64n{8,16,32}k16 BF16 -> FP32).
template <int ADD>
__device__ __forceinline__ void wgmma_rs_bf16_8(
    const std::uint32_t (&a)[4], std::uint64_t b_desc, float (&c)[4]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %9, 0;"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b_desc), "n"(ADD)
        : "memory");
}

template <int ADD>
__device__ __forceinline__ void wgmma_rs_bf16_16(
    const std::uint32_t (&a)[4], std::uint64_t b_desc, float (&c)[8]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %13, 0;"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b_desc), "n"(ADD)
        : "memory");
}

template <int ADD>
__device__ __forceinline__ void wgmma_rs_bf16_32(
    const std::uint32_t (&a)[4], std::uint64_t b_desc, float (&c)[16]) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %21, 0;"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
          "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]),
          "+f"(c[8]), "+f"(c[9]), "+f"(c[10]), "+f"(c[11]),
          "+f"(c[12]), "+f"(c[13]), "+f"(c[14]), "+f"(c[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b_desc), "n"(ADD)
        : "memory");
}

// Coherent global memory loads with "memory" clobber so ptxas never emits
// non-coherent ld.global.nc or hoists loads above PDL/GPU-scope acquire barriers.
__device__ __forceinline__ uint4 ld_global_u4_coherent(const void* addr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_global_u2_coherent(const void* addr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float ld_global_f32_coherent(const float* addr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ std::uint32_t ld_global_u32_coherent(const std::uint32_t* addr) {
    std::uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(addr)
                 : "memory");
    return v;
}

// Fast fused BF16 -> MXFP8 E4M3 activation quantization kernel for wide-T WS GEMM.
// Writes:
// x_fp8[T, K] (row-major E4M3, 128B-aligned K)
// x_scales[K / 128, T_aligned] (packed 4 x UE8M0 bytes per 128B chunk, coalesced along T)
template <bool PDL_TRIGGER, bool PDL_WAIT = false>
__global__ void __launch_bounds__(256) mxfp8_quant_act_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int T,
    int K,
    int T_aligned) {
    const int chunk = static_cast<int>(blockIdx.x);   // 0 .. K/128 - 1
    const int warp_id = threadIdx.x >> 5;             // 0 .. 7 -> 8 tokens/CTA
    const int lane = threadIdx.x & 31;                // 0 .. 31 -> 4 elems/lane = 128 elems/warp
    const int tok = static_cast<int>(blockIdx.y) * 8 + warp_id;

    if (tok >= T_aligned) {
        return;
    }

    if (tok >= T) {
        if (lane == 0) {
            x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] = 0u;
        }
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const int k_base = chunk * 128;
    const std::uint16_t* src = x_bf16 + static_cast<std::int64_t>(tok) * K + k_base + lane * 4;
    const uint2 raw = PDL_WAIT ? ld_global_u2_coherent(src) : __ldg(reinterpret_cast<const uint2*>(src));

    const float v0 = bf16_low_to_f32(raw.x);
    const float v1 = bf16_high_to_f32(raw.x);
    const float v2 = bf16_low_to_f32(raw.y);
    const float v3 = bf16_high_to_f32(raw.y);

    // 8 consecutive lanes cover one 32-element MXFP8 quantization group.
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    float inv_scale;
    const std::uint8_t e8 = encode_mxfp8_e8m0(amax, inv_scale);
    const std::uint32_t packed_fp8 = cvt_f32x4_to_e4m3x4(
        v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);

    *reinterpret_cast<std::uint32_t*>(
        x_fp8 + static_cast<std::int64_t>(tok) * K + k_base + lane * 4) = packed_fp8;

    const std::uint32_t g0 = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(e8), 0);
    const std::uint32_t g1 = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(e8), 8);
    const std::uint32_t g2 = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(e8), 16);
    const std::uint32_t g3 = __shfl_sync(0xffffffffu, static_cast<std::uint32_t>(e8), 24);
    if (lane == 0) {
        x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] =
            g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);
    }
}

// High-T vectorized 1x128 FP32-scale activation quantization kernel for BLK128 WGMMA.
// 256 threads = 16 half-warps (16 tokens/CTA), 2 consecutive K-chunks (256 elems) per CTA
// for 2x memory-level parallelism and 2x fewer CTAs. Requires (K % 256) == 0.
template <bool PDL_TRIGGER, bool PDL_WAIT = false>
__global__ void __launch_bounds__(256) fp8_quant_act_128_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int T,
    int K,
    int T_aligned) {
    // 256 threads = 32 x 8-lane sub-warps = 16 tokens x 2 K-chunks (256 elems/row).
    // Each thread reads 2 x uint4 (16 BF16), reduces across 8 lanes (3 shuffles),
    // and writes 1 x uint4 (16 FP8 -> 128B exact coalesced cache line per 8 lanes).
    const int grp = threadIdx.x >> 3;          // 0..31
    const int sub_lane = threadIdx.x & 7;      // 0..7
    const int tok = static_cast<int>(blockIdx.y) * 16 + (grp >> 1);
    const int chunk = static_cast<int>(blockIdx.x) * 2 + (grp & 1);

    if (tok >= T_aligned) {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if (tok >= T) {
        if (sub_lane == 0) {
            x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] = 0u;
        }
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const std::int64_t row_off = static_cast<std::int64_t>(tok) * K;
    const int k_off = chunk * 128 + sub_lane * 16;
    const std::uint16_t* src = x_bf16 + row_off + k_off;
    const uint4 r0 = PDL_WAIT ? ld_global_u4_coherent(src) : __ldg(reinterpret_cast<const uint4*>(src));
    const uint4 r1 = PDL_WAIT ? ld_global_u4_coherent(src + 8) : __ldg(reinterpret_cast<const uint4*>(src + 8));

    const float v0 = bf16_low_to_f32(r0.x);
    const float v1 = bf16_high_to_f32(r0.x);
    const float v2 = bf16_low_to_f32(r0.y);
    const float v3 = bf16_high_to_f32(r0.y);
    const float v4 = bf16_low_to_f32(r0.z);
    const float v5 = bf16_high_to_f32(r0.z);
    const float v6 = bf16_low_to_f32(r0.w);
    const float v7 = bf16_high_to_f32(r0.w);
    const float v8 = bf16_low_to_f32(r1.x);
    const float v9 = bf16_high_to_f32(r1.x);
    const float v10 = bf16_low_to_f32(r1.y);
    const float v11 = bf16_high_to_f32(r1.y);
    const float v12 = bf16_low_to_f32(r1.z);
    const float v13 = bf16_high_to_f32(r1.z);
    const float v14 = bf16_low_to_f32(r1.w);
    const float v15 = bf16_high_to_f32(r1.w);

    float amax0 = fmaxf(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
        fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    float amax1 = fmaxf(
        fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
        fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
    float amax = fmaxf(amax0, amax1);

    const unsigned sub_mask = 0xffu << (threadIdx.x & 24);
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    const float inv_scale = __fdividef(1.0f, scale);

    uint4 packed_fp8;
    packed_fp8.x = cvt_f32x4_to_e4m3x4(v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
    packed_fp8.y = cvt_f32x4_to_e4m3x4(v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);
    packed_fp8.z = cvt_f32x4_to_e4m3x4(v8 * inv_scale, v9 * inv_scale, v10 * inv_scale, v11 * inv_scale);
    packed_fp8.w = cvt_f32x4_to_e4m3x4(v12 * inv_scale, v13 * inv_scale, v14 * inv_scale, v15 * inv_scale);

    *reinterpret_cast<uint4*>(x_fp8 + row_off + k_off) = packed_fp8;

    if (sub_lane == 0) {
        x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] = __float_as_uint(scale);
    }
}

// Mid-T high-occupancy 1x128 FP32-scale activation quantization kernel (128 threads = 8 tokens/CTA,
// 1 K-chunk = 128 elems/CTA -> 4x more CTAs than fp8_quant_act_128_kernel for T <= 256 / small K).
template <bool PDL_TRIGGER, bool PDL_WAIT = false>
__global__ void __launch_bounds__(128) fp8_quant_act_128_mid_t_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int T,
    int K,
    int T_aligned) {
    const int chunk = static_cast<int>(blockIdx.x);   // 0 .. K/128 - 1
    const int hw_id = threadIdx.x >> 4;               // 0 .. 7 -> 8 tokens/CTA
    const int hw_lane = threadIdx.x & 15;             // 0 .. 15 -> 8 elems/lane = 128 elems/half-warp
    const int tok = static_cast<int>(blockIdx.y) * 8 + hw_id;

    if (tok >= T_aligned) {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if (tok >= T) {
        if (hw_lane == 0) {
            x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] = 0u;
        }
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const std::int64_t row_off = static_cast<std::int64_t>(tok) * K;
    const int k_base = chunk * 128;
    const std::uint16_t* src = x_bf16 + row_off + k_base + hw_lane * 8;
    const uint4 raw = PDL_WAIT ? ld_global_u4_coherent(src) : __ldg(reinterpret_cast<const uint4*>(src));
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;

    const float v0 = bf16_low_to_f32(raw.x);
    const float v1 = bf16_high_to_f32(raw.x);
    const float v2 = bf16_low_to_f32(raw.y);
    const float v3 = bf16_high_to_f32(raw.y);
    const float v4 = bf16_low_to_f32(raw.z);
    const float v5 = bf16_high_to_f32(raw.z);
    const float v6 = bf16_low_to_f32(raw.w);
    const float v7 = bf16_high_to_f32(raw.w);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
        fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    const float inv_scale = __fdividef(1.0f, scale);

    uint2 packed_fp8;
    packed_fp8.x = cvt_f32x4_to_e4m3x4(
        v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
    packed_fp8.y = cvt_f32x4_to_e4m3x4(
        v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);

    *reinterpret_cast<uint2*>(x_fp8 + row_off + k_base + hw_lane * 8) = packed_fp8;

    if (hw_lane == 0) {
        x_scales[static_cast<std::int64_t>(chunk) * T_aligned + tok] = __float_as_uint(scale);
    }
}

// High-T vectorized 1x32 MXFP8 UE8M0 activation quantization kernel (16 tokens/CTA, 2 K-chunks/CTA).
template <bool PDL_TRIGGER, bool PDL_WAIT = false>
__global__ void __launch_bounds__(256) mxfp8_quant_act_wide_kernel(
    const std::uint16_t* __restrict__ x_bf16,
    std::uint8_t* __restrict__ x_fp8,
    std::uint32_t* __restrict__ x_scales,
    int T,
    int K,
    int T_aligned) {
    const int chunk0 = static_cast<int>(blockIdx.x) * 2;
    const int hw_id = threadIdx.x >> 4;
    const int hw_lane = threadIdx.x & 15;
    const int tok = static_cast<int>(blockIdx.y) * 16 + hw_id;

    if (tok >= T_aligned) {
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if (tok >= T) {
        if (hw_lane == 0) {
            x_scales[static_cast<std::int64_t>(chunk0) * T_aligned + tok] = 0u;
            x_scales[static_cast<std::int64_t>(chunk0 + 1) * T_aligned + tok] = 0u;
        }
        if constexpr (PDL_TRIGGER) {
            pdl_trigger();
        }
        return;
    }

    if constexpr (PDL_WAIT) {
        pdl_wait();
    }

    if constexpr (PDL_TRIGGER) {
        pdl_trigger();
    }

    const std::int64_t row_off = static_cast<std::int64_t>(tok) * K;
    const int k_base0 = chunk0 * 128;
    const int k_base1 = k_base0 + 128;
    const std::uint16_t* src0 = x_bf16 + row_off + k_base0 + hw_lane * 8;
    const std::uint16_t* src1 = x_bf16 + row_off + k_base1 + hw_lane * 8;
    const uint4 raw0 = PDL_WAIT ? ld_global_u4_coherent(src0) : __ldg(reinterpret_cast<const uint4*>(src0));
    const uint4 raw1 = PDL_WAIT ? ld_global_u4_coherent(src1) : __ldg(reinterpret_cast<const uint4*>(src1));
    const unsigned hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const int base_lane = (threadIdx.x & 16);

    auto quant_store = [&](const uint4& raw, int chunk_idx, int k_base) {
        const float v0 = bf16_low_to_f32(raw.x);
        const float v1 = bf16_high_to_f32(raw.x);
        const float v2 = bf16_low_to_f32(raw.y);
        const float v3 = bf16_high_to_f32(raw.y);
        const float v4 = bf16_low_to_f32(raw.z);
        const float v5 = bf16_high_to_f32(raw.z);
        const float v6 = bf16_low_to_f32(raw.w);
        const float v7 = bf16_high_to_f32(raw.w);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
            fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

        float inv_scale;
        const std::uint8_t e8 = encode_mxfp8_e8m0(amax, inv_scale);

        uint2 packed_fp8;
        packed_fp8.x = cvt_f32x4_to_e4m3x4(
            v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
        packed_fp8.y = cvt_f32x4_to_e4m3x4(
            v4 * inv_scale, v5 * inv_scale, v6 * inv_scale, v7 * inv_scale);

        *reinterpret_cast<uint2*>(x_fp8 + row_off + k_base + hw_lane * 8) = packed_fp8;

        const std::uint32_t g0 = __shfl_sync(hw_mask, static_cast<std::uint32_t>(e8), base_lane + 0);
        const std::uint32_t g1 = __shfl_sync(hw_mask, static_cast<std::uint32_t>(e8), base_lane + 4);
        const std::uint32_t g2 = __shfl_sync(hw_mask, static_cast<std::uint32_t>(e8), base_lane + 8);
        const std::uint32_t g3 = __shfl_sync(hw_mask, static_cast<std::uint32_t>(e8), base_lane + 12);
        if (hw_lane == 0) {
            x_scales[static_cast<std::int64_t>(chunk_idx) * T_aligned + tok] =
                g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);
        }
    };

    quant_store(raw0, chunk0, k_base0);
    quant_store(raw1, chunk0 + 1, k_base1);
}

// Self-resetting GPU-scope grid barrier for guaranteed-resident persistent kernels.
// Uses a monotonic generation counter so back-to-back CUDA Graph replays need zero memset.
__device__ __forceinline__ void grid_barrier_gpu(
    std::uint32_t* counter, std::uint32_t* gen_ptr, std::uint32_t num_ctas) {
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint32_t cur_gen;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(cur_gen) : "l"(gen_ptr) : "memory");
        const std::uint32_t target_gen = cur_gen + 1u;
        std::uint32_t old;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(old) : "l"(counter) : "memory");
        if (old == num_ctas - 1u) {
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(counter) : "memory");
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(gen_ptr), "r"(target_gen) : "memory");
        } else {
            std::uint32_t seen;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(gen_ptr) : "memory");
            } while (seen != target_gen);
        }
    }
    __syncthreads();
}

// Self-resetting GPU-scope arrival counter. Returns true only to the final CTA.
__device__ __forceinline__ bool arrive_last_cta(
    std::uint32_t* counter, std::uint32_t expected, std::uint32_t* smem_flag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        std::uint32_t old;
        asm volatile(
            "atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n"
            : "=r"(old) : "l"(counter) : "memory");
        const bool is_last = (old == expected - 1);
        if (is_last) {
            *counter = 0;
        }
        *smem_flag = is_last ? 1u : 0u;
    }
    __syncthreads();
    return *smem_flag != 0u;
}

// In-place deterministic RMSNorm over [T, seg_dim] BF16 performed by the final
// CTA of a K5 segment (used for ultra-small T in a single kernel launch).
template <int THREADS>
__device__ __forceinline__ void k5_finish_segment_rmsnorm(
    std::uint16_t* __restrict__ seg_out,
    const std::uint16_t* __restrict__ norm_weight,
    const float* __restrict__ sq_partials,
    int T,
    int seg_dim,
    int tile_begin,
    int num_seg_tiles,
    float rms_eps,
    float* __restrict__ smem_inv_rms) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr int kNumWarps = THREADS >> 5;
    const float inv_dim = 1.0f / static_cast<float>(seg_dim);

    // Parallelize reduction across warps: each warp reduces one token row t at a time.
    for (int t = warp_id; t < T; t += kNumWarps) {
        float sum_sq = 0.0f;
        for (int tile = lane_id; tile < num_seg_tiles; tile += 32) {
            sum_sq += ld_global_f32_coherent(&sq_partials[(tile_begin + tile) * kMaxSmallT + t]);
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        if (lane_id == 0) {
            smem_inv_rms[t] = rsqrtf(sum_sq * inv_dim + rms_eps);
        }
    }
    __syncthreads();

    const int vec_cols = seg_dim >> 3;
    const int total_vecs = T * vec_cols;
    for (int idx = tid; idx < total_vecs; idx += THREADS) {
        const int t = idx / vec_cols;
        const int vc = idx - t * vec_cols;
        const float rrms = smem_inv_rms[t];

        const uint4 x_vec = ld_global_u4_coherent(seg_out + static_cast<std::int64_t>(t) * seg_dim + vc * 8);
        const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(norm_weight + vc * 8));

        const std::uint32_t xw[4] = {x_vec.x, x_vec.y, x_vec.z, x_vec.w};
        const std::uint32_t ww[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
        std::uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x0 = bf16_low_to_f32(xw[i]);
            const float x1 = bf16_high_to_f32(xw[i]);
            const float w0 = bf16_low_to_f32(ww[i]);
            const float w1 = bf16_high_to_f32(ww[i]);
            ow[i] = f32x2_to_bf16x2_bits((x0 * rrms) * w0, (x1 * rrms) * w1);
        }
        *reinterpret_cast<uint4*>(seg_out + static_cast<std::int64_t>(t) * seg_dim + vc * 8) =
            make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

// Host utilities shared across all three translation units.
inline int log2_block_n(int N, int scale_n) {
    TORCH_CHECK(scale_n > 0 && (N % scale_n) == 0,
                "weight_scale dim0 (", scale_n, ") must divide weight N (", N, ")");
    const int bn = N / scale_n;
    if (bn == 1) return 0;
    if (bn == 32) return 5;
    if (bn == 128) return 7;
    TORCH_CHECK(false, "Unsupported weight_scale block_n=", bn, " (expected 1, 32, or 128)");
}

inline int log2_block_k(int K, int scale_k) {
    TORCH_CHECK(scale_k > 0 && (K % scale_k) == 0,
                "weight_scale dim1 (", scale_k, ") must divide weight K (", K, ")");
    const int bk = K / scale_k;
    if (bk == 32) return 5;
    if (bk == 128) return 7;
    TORCH_CHECK(false, "Unsupported weight_scale block_k=", bk, " (expected 32 or 128)");
}

inline bool parse_scale_desc(const at::Tensor& weight_scale, int N, int K, ScaleDesc& out_desc) {
    TORCH_CHECK(weight_scale.is_cuda(), "weight_scale must be a CUDA tensor");
    TORCH_CHECK(weight_scale.is_contiguous(), "weight_scale must be contiguous");
    const auto dt = weight_scale.scalar_type();
    const bool is_e8m0 = (dt == at::kByte || dt == at::kFloat8_e8m0fnu);
    const bool is_f32 = (dt == at::kFloat);
    TORCH_CHECK(is_e8m0 || is_f32,
                "weight_scale dtype must be uint8, float8_e8m0fnu, or float32; got ", dt);

    // Unambiguously detect load-time pre-aligned [K/128, N/32] FP32 transposed scales.
    // Element count N*K/4096 is strictly distinct from [N/128, K/128] (N*K/16384),
    // [N/32, K/32] (N*K/1024), and [N, K/32] (N*K/32) for every positive (N, K).
    if (is_f32 && weight_scale.dim() == 2 && (K % 128 == 0) && (N % 32 == 0) &&
        weight_scale.size(0) == (K / 128) && weight_scale.size(1) == (N / 32)) {
        out_desc.ptr = weight_scale.data_ptr();
        out_desc.stride_n = N / 32;
        out_desc.bn_shift = 5;
        out_desc.bk_shift = 7;
        out_desc.is_transposed_k128 = true;
        return false;
    }

    int scale_n = 0;
    int scale_k = 0;
    if (weight_scale.dim() == 2) {
        scale_n = static_cast<int>(weight_scale.size(0));
        scale_k = static_cast<int>(weight_scale.size(1));
    } else if (weight_scale.dim() == 3) {
        scale_n = static_cast<int>(weight_scale.size(0) * weight_scale.size(1));
        scale_k = static_cast<int>(weight_scale.size(2));
    } else {
        TORCH_CHECK(false, "weight_scale must be 2D or 3D, got ", weight_scale.dim(), "D");
    }

    out_desc.ptr = weight_scale.data_ptr();
    out_desc.stride_n = scale_k;
    out_desc.bn_shift = log2_block_n(N, scale_n);
    out_desc.bk_shift = log2_block_k(K, scale_k);
    out_desc.is_transposed_k128 = false;
    return is_e8m0;
}

// Build a 2D TMA descriptor for a row-major UINT8/FP8 matrix [rows, cols] with
// (box_rows x box_cols) 128-byte-swizzled boxes. OOB rows zero-fill cleanly.
inline CUtensorMap make_fp8_tma_map(
    const void* ptr, int rows, int cols, int box_rows = 64, int box_cols = 128) {
    CUtensorMap map{};
    const std::uint64_t gdim[2] = {static_cast<std::uint64_t>(cols), static_cast<std::uint64_t>(rows)};
    const std::uint64_t gstr[1] = {static_cast<std::uint64_t>(cols)};
    const std::uint32_t bdim[2] = {static_cast<std::uint32_t>(box_cols), static_cast<std::uint32_t>(box_rows)};
    const std::uint32_t estr[2] = {1u, 1u};
    const CUresult res = cuTensorMapEncodeTiled(
        &map,
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        const_cast<void*>(ptr),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with CUresult=", static_cast<int>(res));
    return map;
}

inline CUtensorMap make_weight_tma_map(const void* w_ptr, int N, int K) {
    return make_fp8_tma_map(w_ptr, N, K, 64, 128);
}

struct KernelAttrCacheKey {
    std::uintptr_t fn;
    int device;
    int a;
    int b;
    std::size_t smem;

    bool operator==(const KernelAttrCacheKey& o) const {
        return fn == o.fn && device == o.device && a == o.a && b == o.b && smem == o.smem;
    }
};

struct KernelAttrCacheKeyHash {
    std::size_t operator()(const KernelAttrCacheKey& k) const {
        std::size_t h = std::hash<std::uintptr_t>{}(k.fn);
        h ^= static_cast<std::size_t>(k.device) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<std::size_t>(k.a) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<std::size_t>(k.b) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= k.smem + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct KernelAttrCache {
    std::mutex mu;
    std::unordered_map<KernelAttrCacheKey, int, KernelAttrCacheKeyHash> values;
};

inline KernelAttrCache& smem_config_cache() {
    static auto* c = new KernelAttrCache();
    return *c;
}

inline KernelAttrCache& occupancy_cache() {
    static auto* c = new KernelAttrCache();
    return *c;
}

template <typename KernelFn>
inline void configure_max_smem_once(KernelFn fn, std::size_t smem_bytes, cudaStream_t stream, bool& /*unused*/) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    const KernelAttrCacheKey key{reinterpret_cast<std::uintptr_t>(fn), dev, 0, 0, smem_bytes};
    auto& cache = smem_config_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.values.find(key) != cache.values.end()) return;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return;
    }
    std::lock_guard<std::mutex> lock(cache.mu);
    if (cache.values.find(key) != cache.values.end()) return;
    const cudaError_t e1 = cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    TORCH_CHECK(e1 == cudaSuccess, "cudaFuncSetAttribute(MaxDynamicSmem) failed: ", cudaGetErrorString(e1));
    cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cache.values.emplace(key, 1);
}

template <typename KernelFn>
inline int cached_max_resident_ctas(
    KernelFn fn, int block_threads, std::size_t smem_bytes, int max_blocks_per_sm, int& /*unused*/) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 132;
    const KernelAttrCacheKey key{reinterpret_cast<std::uintptr_t>(fn), dev, block_threads, max_blocks_per_sm, smem_bytes};
    auto& cache = occupancy_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.values.find(key);
        if (it != cache.values.end()) return it->second;
    }
    int sm_count = 132;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    int bps = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, block_threads, smem_bytes) != cudaSuccess || bps < 1) {
        bps = 1;
    }
    if (bps > max_blocks_per_sm) bps = max_blocks_per_sm;
    const int res = sm_count * bps;
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.values[key] = res;
    return res;
}

template <typename KernelFn>
inline int cached_max_resident_clusters(
    KernelFn fn, int block_threads, std::size_t smem_bytes, int cluster_x, int& cached_clusters) {
    if (cluster_x <= 1) {
        return cached_max_resident_ctas(fn, block_threads, smem_bytes, 1, cached_clusters);
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    const KernelAttrCacheKey key{
        reinterpret_cast<std::uintptr_t>(fn), dev, block_threads, -cluster_x, smem_bytes};
    auto& cache = occupancy_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.values.find(key);
        if (it != cache.values.end()) return it->second;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned int>(cluster_x), 1, 1);
    config.blockDim = dim3(static_cast<unsigned int>(block_threads), 1, 1);
    config.dynamicSmemBytes = smem_bytes;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<unsigned int>(cluster_x), 1u, 1u};
    config.attrs = &attr;
    config.numAttrs = 1;
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, fn, &config) != cudaSuccess || clusters < 1) {
        clusters = 1;
    }
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.values[key] = clusters;
    return clusters;
}

template <typename KernelFn, typename... Args>
inline void launch_sm90_kernel(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    std::size_t smem_bytes,
    cudaStream_t stream,
    int cluster_x,
    bool use_pdl,
    Args... args) {
    if (cluster_x > 1 || use_pdl) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = smem_bytes;
        config.stream = stream;

        cudaLaunchAttribute attrs[2];
        int num_attrs = 0;
        if (cluster_x > 1) {
            attrs[num_attrs].id = cudaLaunchAttributeClusterDimension;
            attrs[num_attrs].val.clusterDim.x = static_cast<unsigned int>(cluster_x);
            attrs[num_attrs].val.clusterDim.y = 1;
            attrs[num_attrs].val.clusterDim.z = 1;
            ++num_attrs;
        }
        if (use_pdl) {
            attrs[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attrs[num_attrs].val.programmaticStreamSerializationAllowed = 1;
            ++num_attrs;
        }
        config.attrs = attrs;
        config.numAttrs = num_attrs;

        const cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
        TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    } else {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        const cudaError_t err = cudaGetLastError();
        TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err));
    }
}

// Fast 1-Pass E8M0 Weight Alignment (32x32 UE8M0 -> 32x128 FP32 scale + aligned E4M3).
// Implemented once in attn_proj_k5.cu with static 10.5 MiB scratch (zero malloc, 100% CG-safe).
std::pair<const void*, ScaleDesc> align_e8m0_weight_k128(
    const void* w_in_ptr,
    const ScaleDesc& sd_in,
    int N,
    int K,
    const at::TensorOptions& opts,
    at::Tensor& w_dyn,
    at::Tensor& sc_dyn,
    cudaStream_t stream);

template <typename KernelFn, typename... Args>
inline void launch_maybe_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    std::size_t smem_bytes,
    cudaStream_t stream,
    bool use_pdl,
    Args... args) {
    launch_sm90_kernel(kernel, grid, block, smem_bytes, stream, 1, use_pdl, args...);
}

}  // namespace keel_deepseek_v41::attn_proj
